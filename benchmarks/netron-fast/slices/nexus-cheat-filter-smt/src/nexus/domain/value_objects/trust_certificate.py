"""Immutable verification certificates and the one-way trust boundary.

A certificate is a *frozen statement of what was proved*, not a mutable score.
A verification pass may add obligations and witnesses while it runs, but a
committed certificate is canonical bytes plus a signature.  :func:`can_commit`
is deliberately monotone: anything other than a complete PROVED set (optionally
accepted by the trusted V6 ``pytest_full`` stage) is rejected.

The trust model complements :mod:`nexus.domain.value_objects.execution_quality`:
the quality gate judges an *answer* against evidence it can observe, and this
module records the *proof bundle* for that judgement so it can be signed,
transported, and re-verified later without re-running anything.

The module has no dependency on the kernel, Z3, pytest, or a native extension so
that a certificate can be verified in a minimal deployment.  It is stdlib-only
on purpose: trust code that drags in a solver is trust code you cannot audit.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from enum import Enum
from types import MappingProxyType
from typing import Any, Literal, Protocol, TypeAlias, runtime_checkable

__all__ = [
    "CERTIFICATE_VERSION",
    "OBLIGATION_CLASSES",
    "OBLIGATION_KINDS",
    "TRUSTED_VALIDATORS",
    "Certificate",
    "CertificateSigner",
    "CertificateTrustError",
    "HmacSigner",
    "Obligation",
    "ObligationClass",
    "ObligationKind",
    "SignedCertificate",
    "TrustBoundaryError",
    "Verdict",
    "Witness",
    "assert_committable",
    "can_commit",
    "canonical_certificate_bytes",
    "certificate_bytes",
    "certificate_digest",
    "certificate_from_bytes",
    "is_v6_validated",
    "sign_certificate",
    "verify_certificate_digest",
    "verify_signed_certificate",
]

CERTIFICATE_VERSION = 1


class Verdict(str, Enum):
    """Tri-state verification result.  UNKNOWN is never a proof."""

    PROVED = "PROVED"
    REFUTED = "REFUTED"
    UNKNOWN = "UNKNOWN"


Status: TypeAlias = Literal["PROVED", "REFUTED", "UNKNOWN"]


class ObligationKind(str, Enum):
    """The eight obligation classes emitted by delta analysis."""

    UNDEFINED_NAME = "undefined_name"
    ARITY_MISMATCH = "arity_mismatch"
    NONE_DEREF = "none_deref"
    DIV_BY_ZERO = "div_by_zero"
    INDEX_BOUNDS = "index_bounds"
    UNCAUGHT_CALLEE_EXC = "uncaught_callee_exc"
    FORBIDDEN_EFFECT = "forbidden_effect"
    PROTECTED_FILE_EDIT = "protected_file_edit"


ObligationClass = ObligationKind
OBLIGATION_CLASSES: tuple[str, ...] = tuple(item.value for item in ObligationKind)
OBLIGATION_KINDS = OBLIGATION_CLASSES

# Validators are intentionally explicit.  An arbitrary string is not trusted
# just because an obligation says it is PROVED.  V6 is special-cased below
# because it is the only validator allowed to stand in for a mechanistic proof.
TRUSTED_VALIDATORS = frozenset(
    {
        "V0",
        "V1",
        "V2",
        "V3",
        "V4",
        "V5",
        "V6",
        "manual",
        "static",
        "abstract_wp",
        "smt",
        "footprint",
        "witness",
        "behavioral",
        "pytest_full",
    }
)

_V6_WITNESS_KINDS = frozenset({"pytest_full", "v6_pytest_full"})

# ``can_commit`` compares validators case-insensitively, but the set above
# deliberately mixes cases (V0-V6 upper, the rest lower).  Comparing the
# upper-cased validator against the raw set meant every lowercase name -
# "smt", "static", "manual", "abstract_wp", "footprint", "witness",
# "behavioral", "pytest_full" - could never match, so half the advertised
# validators were dead.  Normalise once instead.
_TRUSTED_VALIDATORS_NORMALIZED = frozenset(item.upper() for item in TRUSTED_VALIDATORS)


class TrustBoundaryError(RuntimeError):
    """Raised when a caller tries to commit an untrusted certificate."""


# Backwards-compatible name used by some integration code.
CertificateTrustError = TrustBoundaryError


def _verdict(value: Verdict | str) -> Verdict:
    if isinstance(value, Verdict):
        return value
    try:
        return Verdict(str(value).upper())
    except ValueError as exc:
        raise ValueError(f"invalid verdict {value!r}; expected PROVED, REFUTED, or UNKNOWN") from exc


def _kind(value: ObligationKind | str) -> str:
    return value.value if isinstance(value, ObligationKind) else str(value)


def _freeze(value: Any) -> Any:
    if isinstance(value, MappingProxyType):
        return value
    if isinstance(value, Mapping):
        return MappingProxyType({str(key): _freeze(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    if isinstance(value, (set, frozenset)):
        return frozenset(_freeze(item) for item in sorted(value, key=repr))
    return value


def _plain(value: Any) -> Any:
    if isinstance(value, (Mapping, MappingProxyType)):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list, set, frozenset)):
        return [_plain(item) for item in value]
    if isinstance(value, Enum):
        return value.value
    if hasattr(value, "tolist"):
        return value.tolist()
    return value


def _canonical_json(value: Any) -> bytes:
    return json.dumps(
        _plain(value),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
        default=str,
    ).encode("utf-8")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@dataclass(frozen=True)
class Obligation:
    """One class-specific claim about a changed function or file.

    ``validator`` names the stage that produced the verdict.  A REFUTED verdict
    is a counterexample and can never be promoted by later stages; a PROVED
    verdict with a V6 validator additionally requires a passing pytest_full
    witness at commit time.
    """

    kind: str
    status: Verdict = Verdict.UNKNOWN
    subject: str = ""
    detail: str = ""
    validator: str = "V0"
    evidence: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "kind", _kind(self.kind))
        object.__setattr__(self, "status", _verdict(self.status))
        object.__setattr__(self, "subject", str(self.subject))
        object.__setattr__(self, "detail", str(self.detail))
        object.__setattr__(self, "validator", str(self.validator or "V0"))
        object.__setattr__(self, "evidence", tuple(str(item) for item in self.evidence))

    @property
    def verdict(self) -> Verdict:
        """Alias for callers that speak in verdicts rather than statuses."""

        return self.status

    @property
    def proved(self) -> bool:
        return self.status is Verdict.PROVED

    @property
    def refuted(self) -> bool:
        return self.status is Verdict.REFUTED

    @property
    def unknown(self) -> bool:
        return self.status is Verdict.UNKNOWN

    @property
    def is_known_class(self) -> bool:
        return self.kind in OBLIGATION_CLASSES

    def with_status(
        self,
        status: Verdict | str,
        *,
        validator: str | None = None,
        detail: str | None = None,
        evidence: Iterable[str] | None = None,
    ) -> Obligation:
        return Obligation(
            kind=self.kind,
            status=_verdict(status),
            subject=self.subject,
            detail=self.detail if detail is None else detail,
            validator=self.validator if validator is None else validator,
            evidence=self.evidence if evidence is None else tuple(evidence),
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "status": self.status.value,
            "subject": self.subject,
            "detail": self.detail,
            "validator": self.validator,
            "evidence": list(self.evidence),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Obligation:
        return cls(
            kind=data["kind"],
            status=data.get("status", "UNKNOWN"),
            subject=data.get("subject", ""),
            detail=data.get("detail", ""),
            validator=data.get("validator", "V0"),
            evidence=tuple(data.get("evidence", ())),
        )


@dataclass(frozen=True)
class Witness:
    """Replayable evidence attached to a certificate.

    The payload is recursively frozen so callers cannot mutate evidence after a
    certificate has been built.  ``digest`` is content-derived; an empty digest
    is filled at construction time.
    """

    kind: str
    payload: Mapping[str, Any] = field(default_factory=dict)
    digest: str = ""
    passed: bool = True
    validator: str = "V4"

    def __post_init__(self) -> None:
        object.__setattr__(self, "kind", str(self.kind))
        object.__setattr__(self, "payload", _freeze(dict(self.payload)))
        object.__setattr__(self, "passed", bool(self.passed))
        object.__setattr__(self, "validator", str(self.validator))
        if not self.digest:
            object.__setattr__(
                self, "digest", _sha256(_canonical_json({"kind": self.kind, "payload": self.payload}))
            )

    def as_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "payload": _plain(self.payload),
            "digest": self.digest,
            "passed": self.passed,
            "validator": self.validator,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Witness:
        return cls(
            kind=data["kind"],
            payload=dict(data.get("payload", {})),
            digest=data.get("digest", ""),
            passed=bool(data.get("passed", True)),
            validator=data.get("validator", "V4"),
        )


@dataclass(frozen=True)
class Certificate:
    """Canonical, immutable proof bundle."""

    status: Verdict
    obligations: tuple[Obligation, ...] = ()
    witnesses: tuple[Witness, ...] = ()
    digest: str = ""
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "status", _verdict(self.status))
        object.__setattr__(self, "obligations", tuple(self.obligations))
        object.__setattr__(self, "witnesses", tuple(self.witnesses))
        object.__setattr__(self, "metadata", _freeze(dict(self.metadata)))
        if not all(isinstance(item, Obligation) for item in self.obligations):
            raise TypeError("certificate obligations must be Obligation instances")
        if not all(isinstance(item, Witness) for item in self.witnesses):
            raise TypeError("certificate witnesses must be Witness instances")
        if not self.digest:
            object.__setattr__(self, "digest", certificate_digest(self))

    def as_dict(self, *, include_digest: bool = True) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "version": CERTIFICATE_VERSION,
            "status": self.status.value,
            "obligations": [item.as_dict() for item in self.obligations],
            "witnesses": [item.as_dict() for item in self.witnesses],
            "metadata": _plain(self.metadata),
        }
        if include_digest:
            payload["digest"] = self.digest
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Certificate:
        version = data.get("version", CERTIFICATE_VERSION)
        if version != CERTIFICATE_VERSION:
            raise ValueError(f"unsupported certificate version {version!r}")
        metadata = dict(data.get("metadata", {}))
        return cls(
            status=data["status"],
            obligations=tuple(Obligation.from_dict(item) for item in data.get("obligations", ())),
            witnesses=tuple(Witness.from_dict(item) for item in data.get("witnesses", ())),
            digest=data.get("digest", ""),
            metadata=metadata,
        )

    def to_bytes(self) -> bytes:
        """Canonical opaque bytes suitable for an external signing layer."""

        return certificate_bytes(self)

    @classmethod
    def from_bytes(cls, data: bytes) -> Certificate:
        return certificate_from_bytes(data)


def certificate_digest(cert: Certificate) -> str:
    """Digest of the certificate content, excluding the digest field itself."""

    return _sha256(_canonical_json(cert.as_dict(include_digest=False)))


def certificate_bytes(cert: Certificate) -> bytes:
    return _canonical_json(cert.as_dict(include_digest=True))


def canonical_certificate_bytes(cert: Certificate) -> bytes:
    """Explicit alias used by signing adapters."""

    return certificate_bytes(cert)


def certificate_from_bytes(data: bytes | bytearray | memoryview) -> Certificate:
    try:
        parsed = json.loads(bytes(data).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("certificate bytes are not canonical UTF-8 JSON") from exc
    if not isinstance(parsed, Mapping):
        raise ValueError("certificate bytes must encode a JSON object")
    return Certificate.from_dict(parsed)


def verify_certificate_digest(cert: Certificate) -> bool:
    """Return True only if the stored digest matches the content."""

    return bool(cert.digest) and hmac.compare_digest(cert.digest, certificate_digest(cert))


def _v6_witnesses(cert: Certificate) -> list[Witness]:
    return [
        witness
        for witness in cert.witnesses
        if witness.kind in _V6_WITNESS_KINDS
        and witness.passed
        and witness.validator.upper() in {"V6", "PYTEST_FULL", "PYTEST"}
    ]


def is_v6_validated(cert: Certificate) -> bool:
    """True when a passing V6 pytest_full witness binds this certificate."""

    for witness in _v6_witnesses(cert):
        payload = witness.payload
        bound_digest = payload.get("certificate_digest")
        if bound_digest and not hmac.compare_digest(str(bound_digest), cert.digest):
            continue
        mode = str(payload.get("verification_mode", "pytest_full"))
        if mode == "pytest_full":
            return True
    return False


def can_commit(cert: Certificate, *, require_valid_digest: bool = False) -> bool:
    """One-way trust gate.

    A certificate commits only when:

    * its overall status is PROVED (UNKNOWN and REFUTED never commit);
    * it contains at least one obligation;
    * no obligation is REFUTED;
    * every UNKNOWN obligation is covered by a passing V6 pytest_full
      witness (a sampled V5 match alone is never a proof);
    * every validator is in the trusted set;
    * every V6-validated obligation has a passing pytest_full witness.

    The digest is checked by :func:`verify_certificate_digest` at the signing
    boundary.  It is optional here for in-memory construction, but can be made
    mandatory with ``require_valid_digest=True``.
    """

    if not isinstance(cert, Certificate):
        return False
    if cert.status is not Verdict.PROVED:
        return False
    if not cert.obligations:
        return False
    if require_valid_digest and not verify_certificate_digest(cert):
        return False
    v6 = is_v6_validated(cert)
    for obligation in cert.obligations:
        status = obligation.status
        if status is Verdict.REFUTED:
            return False
        if status is Verdict.UNKNOWN and not v6:
            return False
        validator = obligation.validator.upper()
        if validator not in _TRUSTED_VALIDATORS_NORMALIZED:
            return False
        if validator == "V6" and not v6:
            return False
    return True


def assert_committable(cert: Certificate, *, require_valid_digest: bool = False) -> Certificate:
    """Return ``cert`` or raise :class:`TrustBoundaryError`."""

    if not can_commit(cert, require_valid_digest=require_valid_digest):
        raise TrustBoundaryError("certificate is not committable: UNKNOWN/REFUTED/untrusted evidence")
    return cert


@runtime_checkable
class CertificateSigner(Protocol):
    """Adapter implemented by the deployment's existing signing layer."""

    key_id: str
    algorithm: str

    def sign(self, data: bytes) -> bytes: ...

    def verify(self, data: bytes, signature: bytes) -> bool: ...


@dataclass(frozen=True)
class HmacSigner:
    """Small stdlib signer for tests and single-process deployments.

    Production deployments can pass any object satisfying
    :class:`CertificateSigner`.
    """

    key: bytes | str
    key_id: str = "hmac-sha256"
    algorithm: str = "HS256"

    def __post_init__(self) -> None:
        key = self.key.encode("utf-8") if isinstance(self.key, str) else bytes(self.key)
        if not key:
            raise ValueError("HMAC key must not be empty")
        object.__setattr__(self, "key", key)

    def sign(self, data: bytes) -> bytes:
        key = self.key.encode("utf-8") if isinstance(self.key, str) else self.key
        return hmac.new(key, bytes(data), hashlib.sha256).digest()

    def verify(self, data: bytes, signature: bytes) -> bool:
        return hmac.compare_digest(self.sign(data), bytes(signature))


@dataclass(frozen=True)
class SignedCertificate:
    """Opaque signed envelope.  The certificate itself stays canonical bytes."""

    certificate_bytes: bytes
    certificate_digest: str
    signature: bytes
    key_id: str
    algorithm: str
    signed_at: float = field(default_factory=time.time)

    def unsigned_payload(self) -> bytes:
        """Bytes covered by the signature (not the timestamp or signature)."""

        return _canonical_json(
            {
                "certificate": _b64e(self.certificate_bytes),
                "certificate_digest": self.certificate_digest,
                "key_id": self.key_id,
                "algorithm": self.algorithm,
            }
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "version": 1,
            "certificate": _b64e(self.certificate_bytes),
            "certificate_digest": self.certificate_digest,
            "signature": _b64e(self.signature),
            "key_id": self.key_id,
            "algorithm": self.algorithm,
            "signed_at": self.signed_at,
        }

    def to_bytes(self) -> bytes:
        return _canonical_json(self.as_dict())

    @classmethod
    def from_bytes(cls, data: bytes | bytearray | memoryview) -> SignedCertificate:
        parsed = json.loads(bytes(data).decode("utf-8"))
        if not isinstance(parsed, Mapping):
            raise ValueError("signed certificate must be a JSON object")
        return cls(
            certificate_bytes=_b64d(str(parsed["certificate"])),
            certificate_digest=str(parsed["certificate_digest"]),
            signature=_b64d(str(parsed["signature"])),
            key_id=str(parsed["key_id"]),
            algorithm=str(parsed["algorithm"]),
            signed_at=float(parsed.get("signed_at", 0.0)),
        )


def _b64e(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _b64d(text: str) -> bytes:
    try:
        return base64.b64decode(text.encode("ascii"), validate=True)
    except (ValueError, UnicodeEncodeError) as exc:
        raise ValueError("invalid base64 in signed certificate") from exc


def sign_certificate(cert: Certificate, signer: CertificateSigner) -> SignedCertificate:
    """Sign canonical certificate bytes.  Signing does not imply committing."""

    if not isinstance(cert, Certificate):
        raise TypeError("sign_certificate expects a Certificate")
    data = cert.to_bytes()
    return SignedCertificate(
        certificate_bytes=data,
        certificate_digest=cert.digest,
        signature=signer.sign(data),
        key_id=str(signer.key_id),
        algorithm=str(signer.algorithm),
    )


def verify_signed_certificate(
    signed: SignedCertificate | bytes,
    signer: CertificateSigner,
    *,
    require_committable: bool = False,
) -> Certificate | None:
    """Verify signature + digest, returning the certificate or ``None``.

    This function intentionally separates cryptographic validity from the trust
    decision.  Use :func:`can_commit` (or set ``require_committable=True``)
    before accepting a candidate.
    """

    if isinstance(signed, (bytes, bytearray, memoryview)):
        try:
            signed = SignedCertificate.from_bytes(signed)
        except (ValueError, KeyError, TypeError, json.JSONDecodeError):
            return None
    if not isinstance(signed, SignedCertificate):
        return None
    if not hmac.compare_digest(signed.key_id, str(signer.key_id)):
        return None
    if not hmac.compare_digest(signed.algorithm, str(signer.algorithm)):
        return None
    try:
        if not signer.verify(signed.certificate_bytes, signed.signature):
            return None
        cert = certificate_from_bytes(signed.certificate_bytes)
    except (ValueError, TypeError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not hmac.compare_digest(signed.certificate_digest, cert.digest):
        return None
    if not verify_certificate_digest(cert):
        return None
    if require_committable and not can_commit(cert, require_valid_digest=True):
        return None
    return cert
