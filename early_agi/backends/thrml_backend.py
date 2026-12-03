"""Optional real THRML Ising sampling with compatible rank-capped relaxation.

The bounded-χ implementation lives in ``bounded_chi.py``. This module gives the
manifest's ``thrml_backend.py`` name a stable import target while keeping JAX
and THRML strictly optional.
"""

from __future__ import annotations

from .bounded_chi import (
    BlockGibbsSchedule,
    BoundedChiBackend,
    FactorizationResult,
    GibbsSample,
    THRMLAdapter,
    ThrmlUnavailableError,
    available_thrml_adapter,
)

__all__ = [
    "BlockGibbsSchedule",
    "BoundedChiBackend",
    "FactorizationResult",
    "GibbsSample",
    "THRMLAdapter",
    "ThrmlBackend",
    "ThrmlUnavailableError",
    "available_thrml_adapter",
]


class ThrmlBackend(BoundedChiBackend):
    """Lazy THRML sampler; inherited relaxation remains NumPy/rank-capped."""

    name = "thrml_informed"

    def block_gibbs(
        self, couplings, biases=None, *, beta=1.0, initial_state=None, schedule=None, adapter=None
    ):
        """Sample E=-sᵀJs/2-hᵀs using THRML, never a relabelled NumPy fallback.

        Singleton sequential blocks are valid for arbitrary dense graphs, unlike
        a fixed even/odd colouring. Energies returned here exclude beta; the
        target distribution is proportional to exp(-beta * energy).
        Rank-capped measurement/truncation remain the inherited NumPy operations.
        """
        import operator
        from dataclasses import replace

        import numpy as np

        raw_matrix = np.asarray(couplings, dtype=float)
        if raw_matrix.ndim != 2 or raw_matrix.shape[0] != raw_matrix.shape[1]:
            raise ValueError("couplings must be a square N×N matrix")
        if not np.all(np.isfinite(raw_matrix)):
            raise ValueError("couplings must be finite")
        matrix = raw_matrix * 0.5 + raw_matrix.T * 0.5
        np.fill_diagonal(matrix, 0.0)
        n = len(matrix)
        field = np.zeros(n) if biases is None else np.asarray(biases, dtype=float).reshape(-1)
        beta = float(beta)
        if field.size != n or not np.all(np.isfinite(field)):
            raise ValueError("biases must be finite with one value per node")
        if not np.isfinite(beta) or beta < 0:
            raise ValueError("beta must be finite and non-negative")

        def count(value, label, minimum=0):
            try:
                if isinstance(value, (bool, np.bool_)):
                    raise TypeError
                number = operator.index(value)
            except TypeError as exc:
                raise ValueError(f"{label} must be an integer") from exc
            if number < minimum:
                raise ValueError(f"{label} must be >= {minimum}")
            return number

        raw = schedule if isinstance(schedule, BlockGibbsSchedule) else dict(schedule or {})
        # Validate before constructing BlockGibbsSchedule, whose legacy validator
        # coerces floats/strings and can leak OverflowError for infinity.
        values = {
            key: getattr(raw, key)
            if isinstance(raw, BlockGibbsSchedule)
            else raw.get(key, getattr(BlockGibbsSchedule(), key))
            for key in ("n_warmup", "n_samples", "thinning", "seed")
        }
        for key in ("n_warmup", "n_samples", "thinning"):
            values[key] = count(values[key], key, 1 if key == "thinning" else 0)
        seed = 17 if values["seed"] is None else count(values["seed"], "seed")
        if seed > 2**32 - 1:
            raise ValueError("seed must fit an unsigned 32-bit integer")
        values["seed"] = seed
        options = (
            replace(raw, **values)
            if isinstance(raw, BlockGibbsSchedule)
            else BlockGibbsSchedule(**{**raw, **values})
        )
        if isinstance(adapter, THRMLAdapter):
            if adapter.module != "thrml":
                raise ValueError("ThrmlBackend only supports the thrml adapter")
        elif adapter not in (None, "thrml", "require", "auto", "optional"):
            raise ValueError(f"unknown thermodynamic adapter {adapter!r}")
        state = None if initial_state is None else np.asarray(initial_state, dtype=float).reshape(-1)
        if state is not None and (state.size != n or not np.all(np.isin(state, [-1, 1]))):
            raise ValueError("initial_state must contain one -1/+1 spin per node")
        try:
            import jax
            import jax.numpy as jnp
            from thrml import Block, SamplingSchedule, SpinNode, sample_states
            from thrml.models import IsingEBM, IsingSamplingProgram
        except ImportError as exc:
            raise ThrmlUnavailableError("Real sampling requires pip install 'early-agi[thrml]'") from exc
        # Default JAX float32 can silently turn finite NumPy inputs into inf.
        dtype = np.float64 if jax.config.x64_enabled else np.float32
        with np.errstate(over="ignore", invalid="ignore"):
            representable = [matrix.astype(dtype), field.astype(dtype), np.asarray(beta, dtype=dtype)]
            effective = [beta * matrix, beta * field]
        if any(not np.all(np.isfinite(x)) for x in representable + effective):
            raise ValueError("Ising parameters overflow the active JAX precision")
        with np.errstate(over="ignore", invalid="ignore"):
            if any(not np.all(np.isfinite(np.asarray(x, dtype=dtype))) for x in effective):
                raise ValueError("Ising parameters overflow the active JAX precision")
        if n == 0 or options.n_samples == 0:
            states = np.empty((options.n_samples, n))
        else:
            nodes = [SpinNode() for _ in range(n)]
            pairs = [(i, j) for i in range(n) for j in range(i + 1, n) if matrix[i, j] != 0]
            model_type = IsingEBM
            if not pairs:
                # THRML 0.1.4 constructs an invalid empty pair factor. Omit it
                # for independent spins; retain its real bias Gibbs conditional.
                from thrml.models.discrete_ebm import SpinEBMFactor

                class BiasOnlyIsing(IsingEBM):
                    @property
                    def factors(self):
                        return [SpinEBMFactor([Block(self.nodes)], self.beta * self.biases)]

                model_type = BiasOnlyIsing
            model = model_type(
                nodes,
                [(nodes[i], nodes[j]) for i, j in pairs],
                jnp.asarray(field),
                jnp.asarray([matrix[i, j] for i, j in pairs]),
                jnp.asarray(beta),
            )
            blocks = [Block([node]) for node in nodes]
            program = IsingSamplingProgram(model, blocks, clamped_blocks=[])
            key, init_key = jax.random.split(jax.random.key(options.seed))
            state = np.asarray(jax.random.bernoulli(init_key, shape=(n,))) if state is None else state > 0
            initial = [jnp.asarray(state[i : i + 1], dtype=jnp.bool_) for i in range(n)]
            # THRML observes immediately after warmup, then steps_per_sample.
            frames = sample_states(
                key,
                program,
                SamplingSchedule(options.n_warmup, options.n_samples, options.thinning),
                initial,
                [],
                [Block(nodes)],
            )[0]
            states = np.where(np.asarray(frames), 1.0, -1.0)
        energies = -0.5 * np.einsum("bi,ij,bj->b", states, matrix, states) - states @ field
        return GibbsSample(
            states,
            energies,
            beta,
            backend="thrml.ising_ebm",
            adapter="thrml",
            metadata={
                "schedule": "sequential_singleton",
                "seed": options.seed,
                "energy_convention": "unscaled; probability proportional to exp(-beta*E)",
            },
        )
