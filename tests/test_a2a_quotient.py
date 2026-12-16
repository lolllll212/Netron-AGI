"""A2A JCS/JWS, quotient export, and L1 quarantine tests."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from early_agi.a2a.delegate import A2ADelegateOperator, validate_quotient_capabilities
from early_agi.a2a.signing import (
    SignatureError,
    b64url_encode,
    jcs_dumps,
    sign_artifact,
    sign_detached,
    verify_artifact,
    verify_detached,
)
from early_agi.core.cold_sink import ColdSink
from early_agi.memory.ast_schema import (
    ProofCarryingMetadata,
    anti_unify,
    export_quotient_agent,
    verify_quotient_export,
)
from early_agi.memory.mera_graph import MeraGraph
from early_agi.operators.registry import OperatorRegistry
from early_agi.verify import Certificate, Obligation, Verdict

KEY = b"pillar-5-hmac-test-key"


def _certificate() -> Certificate:
    return Certificate(
        status=Verdict.PROVED,
        obligations=(
            Obligation(
                kind="div_by_zero",
                status=Verdict.PROVED,
                subject="schema:f",
                detail="locally verified",
                validator="V0",
            ),
        ),
    )


def test_jcs_canonical_determinism_and_number_handling() -> None:
    assert jcs_dumps({"z": 1, "a": {"x": True, "y": None}}) == '{"a":{"x":true,"y":null},"z":1}'
    assert jcs_dumps([1e-7, 1e-6, 1.0, -0.0]) == "[1e-7,0.000001,1,0]"
    assert jcs_dumps({"é": "✓", "a": "é"}) == '{"a":"é","é":"✓"}'
    assert jcs_dumps({chr(0xE000): 1, "😀": 2}) == '{"😀":2,"' + chr(0xE000) + '":1}'


def test_jws_roundtrip_tamper_alg_kid_and_noncanonical_fail_closed() -> None:
    artifact = {"source": "def fn0(arg0):\n    return arg0\n", "candidate": True}
    package = sign_artifact(artifact, key=KEY, kid="netron-local")
    assert verify_artifact(package, key=KEY, kid="netron-local") == artifact

    tampered = dict(package)
    tampered["payload"] = package["payload"].replace("arg0", "arg1", 1)
    with pytest.raises(SignatureError):
        verify_artifact(tampered, key=KEY, kid="netron-local")
    with pytest.raises(SignatureError):
        verify_artifact(package, key=KEY, kid="wrong-kid")
    with pytest.raises(SignatureError):
        verify_detached(
            package["payload"].encode(),
            {"protected": package["jws"]["protected"] + "=", "signature": package["jws"]["signature"]},
            key=KEY,
            kid="netron-local",
        )

    protected = b64url_encode(jcs_dumps({"alg": "none", "kid": "netron-local"}).encode())
    with pytest.raises(SignatureError):
        verify_detached(
            package["payload"].encode(),
            {"protected": protected, "signature": package["jws"]["signature"]},
            key=KEY,
            kid="netron-local",
        )

    payload = b'{"a":1} '
    envelope = sign_detached(payload, key=KEY, kid="netron-local")
    with pytest.raises(SignatureError, match="canonical JCS"):
        verify_artifact({"payload": payload.decode(), "jws": envelope}, key=KEY, kid="netron-local")


def test_ed25519_detached_roundtrip() -> None:
    pytest.importorskip("cryptography")
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    private = Ed25519PrivateKey.generate()
    private_bytes = private.private_bytes_raw()
    public_bytes = private.public_key().public_bytes_raw()
    payload = b'{"kind":"a2a_quotient_agent"}'
    envelope = sign_detached(payload, key=private_bytes, kid="ed-peer", alg="EdDSA")
    verify_detached(payload, envelope, key=public_bytes, kid="ed-peer")
    with pytest.raises(SignatureError):
        verify_detached(payload + b" ", envelope, key=public_bytes, kid="ed-peer")


def _schema():
    schema = anti_unify(
        [
            (
                "",
                "def secret_calc(secret_arg):\n"
                '    """ACME proprietary docstring"""\n'
                "    options = dict(secret_option=secret_arg)\n"
                "    try:\n"
                "        total = secret_arg * 7\n"
                "    except ValueError as secret_error:\n"
                "        total = len([secret_error])\n"
                "    return len([total, options]) + 1\n",
            ),
            (
                "",
                "def other_calc(other_arg):\n"
                '    """ACME proprietary docstring"""\n'
                "    options = dict(secret_option=other_arg)\n"
                "    try:\n"
                "        total = other_arg * 7\n"
                "    except ValueError as secret_error:\n"
                "        total = len([secret_error])\n"
                "    return len([total, options]) + 2\n",
            ),
        ],
        assumptions=("pure_builtin:len", "signature:secret_calc/1", "precondition:secret_arg > 0"),
    )
    assert schema is not None
    proof = ProofCarryingMetadata.from_certificate(
        _certificate(),
        predicate="can_commit",
        assumptions=schema.assumptions,
        eta_cog_gain=0.25,
        regression_bounds={"min_eta_gain": 0.1},
    )
    return replace(schema, proof=proof)


def test_quotient_export_has_zero_source_leakage() -> None:
    artifact = export_quotient_agent(_schema())
    encoded = json.dumps(artifact, sort_keys=True)
    assert "secret_calc" not in encoded
    assert "secret_arg" not in encoded
    assert "other_calc" not in encoded
    assert "other_arg" not in encoded
    assert "secret_option" not in encoded
    assert "secret_error" not in encoded
    assert "ValueError" not in encoded
    assert "/repo/private" not in encoded
    assert "ACME proprietary docstring" not in encoded
    assert "docstring" not in encoded
    assert "fn0" in artifact["source"]
    assert "arg0" in artifact["source"]
    assert "LIT_INT_" in artifact["source"]
    assert "return len" in artifact["source"]
    assert artifact["assumptions"][0] == "pure_builtin:len"
    assert artifact["assumptions"][1] == "signature:*/1"
    assert artifact["proof"]["cert_digest"] == _certificate().digest
    assert verify_quotient_export(artifact)
    package = sign_artifact(artifact, key=KEY, kid="netron-local")
    assert verify_artifact(package, key=KEY, kid="netron-local") == artifact


def test_quotient_export_rejects_unproved_schema() -> None:
    with pytest.raises(ValueError, match="proof-carrying"):
        export_quotient_agent(replace(_schema(), proof=None))


def test_consolidator_exports_signed_l2_quotient(tmp_path) -> None:
    from early_agi.core.consolidator import export_latest_quotient, graph_path

    sink_path = str(tmp_path / "cold-sink.sqlite3")
    with (
        ColdSink(sink_path) as sink,
        MeraGraph(sink, graph_path(sink_path)) as graph,
    ):
        graph.put_ast_schema(_schema(), scale=2, eta_cog=0.25)
    package = export_latest_quotient(sink_path, key=KEY, kid="netron-local")
    artifact = verify_artifact(package, key=KEY, kid="netron-local")
    assert artifact["kind"] == "a2a_quotient_agent"
    assert artifact["proof"]["cert_digest"] == _certificate().digest


def test_l1_quarantine_capability_rejection_and_local_promotion(tmp_path) -> None:
    artifact = export_quotient_agent(_schema())
    package = sign_artifact(artifact, key=KEY, kid="netron-local")
    delegate = A2ADelegateOperator(tmp_path, allowed_urls=[], quotient_keys={"netron-local": KEY})
    with ColdSink(":memory:") as sink:
        graph = MeraGraph(sink, ":memory:", use_decc=True)
        node_hash = delegate.import_quotient(package, graph, registry=OperatorRegistry())
        node = next(
            node for node, _ in graph.ast_schemas(include_quarantined=True) if node["hash"] == node_hash
        )
        assert node["payload"]["quarantined"] is True
        assert node["payload"]["candidate"] is True
        assert node["payload"]["decc_conductance"] == 0.0
        assert graph.match_ast_schema(artifact["source"], target_types={"arg0": 1, "LIT_INT_2": 0}) is None
        probabilities, _, _ = graph._decc_router.probabilities([node_hash])
        assert probabilities == {}
        assert sink.records(kinds=("ast_schema_quarantine_import",))

        promoted = delegate.promote_quotient(
            node_hash,
            _certificate(),
            graph,
            target_src=artifact["source"],
            target_types={"arg0": 1, "LIT_INT_2": 0},
        )
        assert promoted is not None
        assert sink.records(kinds=("ast_schema_quarantine_promotion",))
        assert (
            graph.match_ast_schema(artifact["source"], target_types={"arg0": 1, "LIT_INT_2": 0}) is not None
        )

        rejected = delegate.promote_quotient(
            node_hash,
            _certificate(),
            graph,
            target_src=artifact["source"],
            target_types={"arg0": 0, "LIT_INT_2": 0},
        )
        assert rejected is None
        assert sink.records(kinds=("ast_schema_quarantine_rejected",))
        graph.close()


def test_forbidden_quotient_capability_is_rejected(tmp_path) -> None:
    malicious = {
        "kind": "a2a_quotient_agent",
        "source": "def fn0(arg0):\n    return eval(arg0)\n",
        "holes": [],
    }
    package = sign_artifact(malicious, key=KEY, kid="netron-local")
    delegate = A2ADelegateOperator(tmp_path, allowed_urls=[], quotient_keys={"netron-local": KEY})
    with pytest.raises(ValueError, match="forbidden quotient capability"):
        delegate.import_quotient(package, object(), registry=OperatorRegistry())
    with pytest.raises(ValueError, match=r"eval|forbidden"):
        validate_quotient_capabilities(malicious, OperatorRegistry())


def test_agent_card_detached_jws_headers(tmp_path) -> None:
    pytest.importorskip("a2a")
    httpx = pytest.importorskip("httpx")
    import asyncio

    from early_agi.a2a.server import create_app

    app = create_app(tmp_path, signing_key=KEY, signing_kid="netron-local")

    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as http:
            response = await http.get("/.well-known/agent-card.json")
            assert response.status_code == 200
            envelope = {
                "protected": response.headers["X-JWS-Protected"],
                "signature": response.headers["X-JWS-Signature"],
            }
            verify_detached(response.content, envelope, key=KEY, kid="netron-local")
            with pytest.raises(SignatureError):
                verify_detached(response.content + b" ", envelope, key=KEY, kid="netron-local")

    asyncio.run(run())
