"""Ed25519 keypair generation."""

import os
import sys

from nacl.signing import SigningKey


def generate_keypair(
    private_path: str = "baselines/publisher.key",
    public_path: str = "baselines/publisher.pub",
    force: bool = False,
) -> tuple[bytes, bytes]:
    """Generate Ed25519 keypair and save to disk in hex format.

    Returns (private_key_hex, public_key_hex).
    """
    if not force and os.path.exists(private_path) and os.path.exists(public_path):
        print(f"[!] Key files already exist at {private_path} / {public_path}")
        print("    Use --force to overwrite.")
        # Load and return existing
        with open(private_path) as f:
            priv_hex = f.read().strip().encode()
        with open(public_path) as f:
            pub_hex = f.read().strip().encode()
        return priv_hex, pub_hex

    signing_key = SigningKey.generate()
    verify_key = signing_key.verify_key

    priv_hex = signing_key.encode().hex()
    pub_hex = verify_key.encode().hex()

    os.makedirs(os.path.dirname(private_path) or ".", exist_ok=True)

    with open(private_path, "w") as f:
        f.write(priv_hex)
    with open(public_path, "w") as f:
        f.write(pub_hex)

    print(f"[+] Private key saved to {private_path}")
    print(f"[+] Public key saved to {public_path}")

    return priv_hex.encode(), pub_hex.encode()


if __name__ == "__main__":
    force = "--force" in sys.argv
    generate_keypair(force=force)
