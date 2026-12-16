"""RFC 8785 JCS and RFC 7515 detached JWS for A2A quotient artifacts.

No optional package is required for HMAC-SHA256.  Ed25519 uses the installed
``cryptography`` backend when available and otherwise fails closed.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import math
import re
from collections.abc import Mapping
from decimal import Decimal
from typing import Any

__all__ = [
    "SignatureError",
    "b64url_decode",
    "b64url_encode",
    "jcs_bytes",
    "jcs_dumps",
    "sign_artifact",
    "sign_detached",
    "verify_artifact",
    "verify_detached",
]


class SignatureError(ValueError):
    """Malformed, non-canonical, or cryptographically invalid signed data."""


def _string(value: str) -> str:
    try:
        value.encode("utf-16-be", "strict")
        encoded = value.encode("utf-8", "strict")
    except UnicodeError as exc:
        raise SignatureError("JCS string contains invalid surrogate data") from exc
    return json.dumps(encoded.decode("utf-8"), ensure_ascii=False, separators=(",", ":"))


def _number(value: int | float) -> str:
    if isinstance(value, bool):
        raise TypeError("bool is not a JSON number")
    if isinstance(value, int):
        return str(value)
    if not math.isfinite(value):
        raise SignatureError("JCS rejects NaN and infinity")
    if value == 0.0:
        return "0"
    absolute = abs(value)
    text = repr(value)
    if 1e-6 <= absolute < 1e21:
        text = format(Decimal(text), "f")
        if "." in text:
            text = text.rstrip("0").rstrip(".")
        return text
    mantissa, exponent = text.split("e")
    if "." in mantissa:
        mantissa = mantissa.rstrip("0").rstrip(".")
    exponent = str(int(exponent))
    return f"{mantissa}e{exponent}"


def _canonical(value: Any) -> str:
    if value is None:
        return "null"
    if value is True:
        return "true"
    if value is False:
        return "false"
    if isinstance(value, str):
        return _string(value)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return _number(value)
    if isinstance(value, Mapping):
        items = []
        for key in value:
            if not isinstance(key, str):
                raise SignatureError("JCS object keys must be strings")
            items.append((key.encode("utf-16-be", "strict"), key, _canonical(value[key])))
        items.sort(key=lambda item: item[0])
        return "{" + ",".join(f"{_string(key)}:{item}" for _, key, item in items) + "}"
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(_canonical(item) for item in value) + "]"
    raise SignatureError(f"unsupported JCS value: {type(value).__name__}")


def jcs_dumps(value: Any) -> str:
    """Serialize JSON using RFC 8785 canonical ordering and primitives."""

    return _canonical(value)


def jcs_bytes(value: Any) -> bytes:
    return jcs_dumps(value).encode("utf-8", "strict")


def b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def b64url_decode(text: str) -> bytes:
    if not isinstance(text, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", text) or len(text) % 4 == 1:
        raise SignatureError("invalid base64url field")
    try:
        decoded = base64.b64decode(text + "=" * (-len(text) % 4), altchars=b"-_", validate=True)
    except (ValueError, TypeError) as exc:
        raise SignatureError("invalid base64url field") from exc
    if b64url_encode(decoded) != text:
        raise SignatureError("non-canonical base64url field")
    return decoded


def _protected_bytes(alg: str, kid: str) -> bytes:
    return jcs_bytes({"alg": alg, "cty": "application/json", "kid": kid, "typ": "JWS"})


def _sign_bytes(data: bytes, key: bytes, alg: str) -> bytes:
    if alg == "HS256":
        if not key:
            raise SignatureError("HMAC key must not be empty")
        return hmac.new(key, data, hashlib.sha256).digest()
    if alg == "EdDSA":
        try:
            from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
        except ImportError as exc:
            raise SignatureError("Ed25519 backend is unavailable") from exc
        if len(key) != 32:
            raise SignatureError("Ed25519 private key must contain 32 bytes")
        return Ed25519PrivateKey.from_private_bytes(key).sign(data)
    raise SignatureError(f"unsupported JWS algorithm {alg!r}")


def _verify_bytes(data: bytes, signature: bytes, key: bytes, alg: str) -> None:
    if alg == "HS256":
        expected = _sign_bytes(data, key, alg)
        if not hmac.compare_digest(expected, signature):
            raise SignatureError("invalid JWS signature")
        return
    if alg == "EdDSA":
        try:
            from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
        except ImportError as exc:
            raise SignatureError("Ed25519 backend is unavailable") from exc
        if len(key) != 32:
            raise SignatureError("Ed25519 public key must contain 32 bytes")
        try:
            Ed25519PublicKey.from_public_bytes(key).verify(signature, data)
        except Exception as exc:
            raise SignatureError("invalid JWS signature") from exc
        return
    raise SignatureError(f"unsupported JWS algorithm {alg!r}")


def sign_detached(payload: bytes, *, key: bytes, kid: str, alg: str = "HS256") -> dict[str, str]:
    """Return ``protected``/``signature`` for a detached JWS payload."""

    if alg not in {"HS256", "EdDSA"}:
        raise SignatureError(f"unsupported JWS algorithm {alg!r}")
    if not isinstance(kid, str) or not kid:
        raise SignatureError("JWS kid must not be empty")
    protected = _protected_bytes(alg, kid)
    encoded_protected = b64url_encode(protected)
    encoded_payload = b64url_encode(bytes(payload))
    signing_input = f"{encoded_protected}.{encoded_payload}".encode("ascii")
    return {
        "protected": encoded_protected,
        "signature": b64url_encode(_sign_bytes(signing_input, key, alg)),
    }


def verify_detached(
    payload: bytes,
    envelope: Mapping[str, Any],
    *,
    key: bytes,
    kid: str,
) -> None:
    """Verify a detached JWS before parsing or using the payload."""

    if not isinstance(envelope, Mapping) or set(envelope) != {"protected", "signature"}:
        raise SignatureError("detached JWS requires exactly protected and signature")
    protected = b64url_decode(envelope["protected"])
    signature = b64url_decode(envelope["signature"])
    try:
        header = json.loads(protected.decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise SignatureError("malformed JWS protected header") from exc
    if not isinstance(header, Mapping):
        raise SignatureError("JWS protected header must be an object")
    if header.get("alg") not in {"HS256", "EdDSA"}:
        raise SignatureError("unsupported JWS algorithm; 'none' is forbidden")
    if header.get("kid") != kid:
        raise SignatureError("JWS key id mismatch")
    if jcs_bytes(header) != protected:
        raise SignatureError("JWS protected header is not canonical JCS")
    signing_input = f"{envelope['protected']}.{b64url_encode(bytes(payload))}".encode("ascii")
    _verify_bytes(signing_input, signature, key, str(header["alg"]))


def sign_artifact(value: Any, *, key: bytes, kid: str, alg: str = "HS256") -> dict[str, Any]:
    """Canonicalize and detached-sign a JSON artifact."""

    payload = jcs_bytes(value)
    return {"payload": payload.decode("utf-8"), "jws": sign_detached(payload, key=key, kid=kid, alg=alg)}


def verify_artifact(package: Mapping[str, Any], *, key: bytes, kid: str) -> Any:
    """Verify signature before JSON deserialization, then require canonical JCS."""

    if not isinstance(package, Mapping) or set(package) != {"payload", "jws"}:
        raise SignatureError("signed artifact requires exactly payload and jws")
    payload_text = package["payload"]
    if not isinstance(payload_text, str):
        raise SignatureError("signed payload must be canonical JSON text")
    try:
        payload = payload_text.encode("utf-8", "strict")
    except UnicodeError as exc:
        raise SignatureError("signed payload is not canonical UTF-8") from exc
    verify_detached(payload, package["jws"], key=key, kid=kid)
    try:
        value = json.loads(payload.decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise SignatureError("signed payload is not valid JSON") from exc
    if jcs_bytes(value) != payload:
        raise SignatureError("signed payload is not canonical JCS")
    return value
