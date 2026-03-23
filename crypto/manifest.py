"""Model Manifest creation, signing, and loading."""

import hashlib
import json
import os
import uuid
from datetime import datetime, timedelta, timezone

from nacl.signing import SigningKey, VerifyKey


def create_manifest(
    probes_data: list[dict],
    model_name: str,
    backend: str = "custom",
    expiry_days: int = 90,
) -> dict:
    """Create a Model Manifest JSON structure.

    Args:
        probes_data: List of probe dicts with calibration results.
        model_name: Name of the model being calibrated.
        backend: Backend type identifier.
        expiry_days: Days until manifest expires.

    Returns:
        Manifest dict.
    """
    now = datetime.now(timezone.utc)

    manifest = {
        "version": "1.0",
        "model_identity": {
            "model_name": model_name,
            "backend": backend,
            "calibration_date": now.isoformat(),
            "expiry_date": (now + timedelta(days=expiry_days)).isoformat(),
            "calibration_id": str(uuid.uuid4()),
        },
        "probes": probes_data,
        "trigger_registry": {
            "trigger_hashes": [p.get("trigger_hash", "") for p in probes_data if p.get("trigger_hash")],
        },
    }

    return manifest


def sign_manifest(
    manifest: dict,
    private_key_path: str,
    manifest_path: str = "baselines/manifest.json",
    signature_path: str = "baselines/manifest.sig",
) -> tuple[str, str]:
    """Sign manifest with Ed25519 and save both files.

    Returns (manifest_path, signature_path).
    """
    # Serialize manifest to canonical JSON
    manifest_json = json.dumps(manifest, indent=2, sort_keys=True)
    manifest_bytes = manifest_json.encode("utf-8")

    # Hash with SHA256
    digest = hashlib.sha256(manifest_bytes).digest()

    # Load private key
    with open(private_key_path) as f:
        priv_hex = f.read().strip()
    signing_key = SigningKey(bytes.fromhex(priv_hex))

    # Sign the SHA256 digest
    signed = signing_key.sign(digest)
    signature = signed.signature

    # Save
    os.makedirs(os.path.dirname(manifest_path) or ".", exist_ok=True)

    with open(manifest_path, "w") as f:
        f.write(manifest_json)

    with open(signature_path, "w") as f:
        f.write(signature.hex())

    return manifest_path, signature_path


def load_manifest(
    manifest_path: str,
    signature_path: str,
    public_key_path: str,
) -> tuple[dict | None, bool, str]:
    """Load manifest and verify signature.

    Returns (manifest_dict, signature_valid, error_message).
    """
    if not os.path.exists(manifest_path):
        return None, False, "Manifest file not found"

    if not os.path.exists(signature_path):
        return None, False, "Signature file not found"

    if not os.path.exists(public_key_path):
        return None, False, "Public key file not found"

    # Load manifest
    with open(manifest_path) as f:
        manifest_json = f.read()

    manifest_bytes = manifest_json.encode("utf-8")
    manifest = json.loads(manifest_json)

    # Load signature
    with open(signature_path) as f:
        sig_hex = f.read().strip()
    signature = bytes.fromhex(sig_hex)

    # Load public key
    with open(public_key_path) as f:
        pub_hex = f.read().strip()
    verify_key = VerifyKey(bytes.fromhex(pub_hex))

    # Verify: SHA256(manifest) signed with Ed25519
    digest = hashlib.sha256(manifest_bytes).digest()

    try:
        verify_key.verify(digest, signature)
        return manifest, True, ""
    except Exception as e:
        return manifest, False, f"Signature verification failed: {e}"
