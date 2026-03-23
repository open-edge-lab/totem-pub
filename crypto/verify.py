"""Ed25519 signature verification."""

import hashlib

from nacl.signing import VerifyKey


def verify_signature(
    manifest_json_bytes: bytes,
    signature_bytes: bytes,
    public_key_bytes: bytes,
) -> bool:
    """Verify Ed25519 signature over SHA256 hash of manifest.

    Args:
        manifest_json_bytes: Raw manifest JSON bytes.
        signature_bytes: Ed25519 signature bytes.
        public_key_bytes: Ed25519 public key bytes (32 bytes raw).

    Returns:
        True if signature is valid.
    """
    digest = hashlib.sha256(manifest_json_bytes).digest()

    try:
        verify_key = VerifyKey(public_key_bytes)
        verify_key.verify(digest, signature_bytes)
        return True
    except Exception:
        return False
