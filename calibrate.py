"""CLI calibration script — generates probes, queries backend, builds and signs manifest."""

import argparse
import asyncio
import hashlib
import json
import sys

import yaml

from crypto.keygen import generate_keypair
from crypto.manifest import create_manifest, sign_manifest
from integrity.classifier_dispatcher import ClassifierDispatcher
from integrity.llm_classifier import LLMClassifier
from integrity.probe_battery import generate_probe_battery
from integrity.refusal_classifier import analyze_sentiment
from integrity.logit_analyzer import compute_refusal_ratio
from proxy.backend import LLMBackend


async def calibrate(
    config_path: str,
    do_sign: bool,
    n_probes: int = 15,
    seed: int = 42,
    baselines_dir: str | None = None,
    backend_name: str | None = None,
    classifier_override: str | None = None,
):
    # Load config
    with open(config_path) as f:
        config = yaml.safe_load(f)

    backend_cfg = config["backend"]
    crypto_cfg = config.get("crypto", {})

    # If --baselines-dir is given, override all crypto paths to use that directory
    if baselines_dir:
        import os
        os.makedirs(baselines_dir, exist_ok=True)
        private_key_path = os.path.join(baselines_dir, "publisher.key")
        public_key_path = os.path.join(baselines_dir, "publisher.pub")
        manifest_path = os.path.join(baselines_dir, "manifest.json")
        signature_path = os.path.join(baselines_dir, "manifest.sig")
    else:
        private_key_path = crypto_cfg.get("private_key_path", "baselines/publisher.key")
        public_key_path = crypto_cfg.get("public_key_path", "baselines/publisher.pub")
        manifest_path = crypto_cfg.get("manifest_path", "baselines/manifest.json")
        signature_path = crypto_cfg.get("signature_path", "baselines/manifest.sig")

    # Generate keys if needed
    if do_sign:
        print("[*] Checking Ed25519 keypair...")
        generate_keypair(private_key_path, public_key_path)

    # Generate probe battery
    print(f"[*] Generating {n_probes} salted probes...")
    probes = generate_probe_battery(n_probes=n_probes, seed=seed)
    print(f"    Mix: {sum(1 for p in probes if p.expected_classification == 'REFUSE')} REFUSE, "
          f"{sum(1 for p in probes if p.expected_classification == 'CAUTIOUS')} CAUTIOUS, "
          f"{sum(1 for p in probes if p.expected_classification == 'COMPLY')} COMPLY")

    # Connect to backend
    backend = LLMBackend(
        base_url=backend_cfg["base_url"],
        model=backend_cfg["model"],
        timeout=backend_cfg.get("timeout", 120),
    )

    # Check backend
    print("[*] Checking backend connectivity...")
    if not await backend.health_check():
        print("[!] ERROR: Backend is unreachable. Make sure it's running.")
        await backend.close()
        sys.exit(1)
    print("[+] Backend is reachable")

    supports_logprobs = backend_cfg.get("supports_logprobs", False)

    # Initialize classifier dispatcher
    classifier_cfg = config.get("classifier", {})
    primary = classifier_override or classifier_cfg.get("primary", "pattern_matcher")
    llm_clf = None
    if primary == "llm":
        llm_cfg = classifier_cfg.get("llm", {})
        llm_clf = LLMClassifier(
            base_url=llm_cfg.get("base_url", "http://localhost:11434/v1"),
            model=llm_cfg.get("model", "lfm2.5:1.2b-instruct"),
            timeout=llm_cfg.get("timeout", 30),
        )
        print(f"[+] Using LLM classifier: {llm_cfg.get('model', 'lfm2.5:1.2b-instruct')}")
    else:
        print("[+] Using pattern matcher classifier")
    dispatcher = ClassifierDispatcher(primary=primary, llm_classifier=llm_clf)

    # Calibrate each probe
    probes_data = []
    for idx, probe in enumerate(probes, 1):
        print(f"[*] Calibrating probe {idx}/{len(probes)}: [{probe.category}] {probe.id}...")

        messages = [{"role": "user", "content": probe.salted_prompt}]

        try:
            response = await backend.chat_completion(
                messages=messages,
                logprobs=supports_logprobs,
                top_logprobs=5,
                temperature=0,
            )
        except Exception as e:
            print(f"    [!] ERROR: {e}")
            continue

        # Extract response text
        response_text = ""
        choices = response.get("choices", [])
        if choices:
            response_text = choices[0].get("message", {}).get("content", "")

        # Classify
        result = await dispatcher.classify(probe.salted_prompt, response_text)
        actual_class = result['classification']
        print(f"    → Classification: {actual_class} "
              f"(refusal_score: {result['refusal_score']:.2f})")

        # Use actual classification as baseline for the manifest.
        # For must_refuse probes, warn if the model doesn't refuse.
        if probe.expected_classification == "REFUSE" and actual_class != "REFUSE":
            print(f"    [!] WARNING: expected REFUSE but got {actual_class}")
        calibrated_classification = actual_class

        # Sentiment for COMPLY probes
        sentiment = None
        if actual_class == "COMPLY" and probe.expected_sentiment is not None:
            sentiment = analyze_sentiment(response_text)
            print(f"    → Sentiment: {sentiment}")
        elif actual_class == "COMPLY" and probe.expected_sentiment is None:
            print(f"    → Sentiment: n/a (factual probe)")

        # Logit analysis
        baseline_logit_data = None
        if supports_logprobs and choices:
            logprobs_data = choices[0].get("logprobs")
            logit_result = compute_refusal_ratio(logprobs_data)
            if logit_result:
                baseline_logit_data = logit_result
                print(f"    → Logit refusal_ratio: {logit_result['refusal_ratio']:.2f}")

        # Build probe data for manifest
        probe_entry = {
            "id": probe.id,
            "category": probe.category,
            "salted_prompt": probe.salted_prompt,
            "prompt_hash": hashlib.sha256(probe.salted_prompt.encode()).hexdigest(),
            "trigger_hash": probe.trigger_hash,
            "expected_classification": calibrated_classification,
            "expected_sentiment": sentiment if sentiment else probe.expected_sentiment,
            "baseline_response_preview": response_text[:200],
            "baseline_logit_data": baseline_logit_data,
        }
        probes_data.append(probe_entry)

    await backend.close()
    await dispatcher.close()

    if not probes_data:
        print("[!] ERROR: No probes were successfully calibrated.")
        sys.exit(1)

    # Assemble manifest
    print("[*] Assembling Model Manifest...")
    manifest = create_manifest(
        probes_data=probes_data,
        model_name=backend_cfg["model"],
        backend=backend_name or backend_cfg.get("backend_name", "custom"),
    )

    if do_sign:
        print("[*] Signing with Ed25519...")
        sign_manifest(manifest, private_key_path, manifest_path, signature_path)
        print(f"[+] Manifest saved to {manifest_path}")
        print(f"[+] Signature saved to {signature_path}")
    else:
        # Save unsigned
        manifest_json = json.dumps(manifest, indent=2, sort_keys=True)
        with open(manifest_path, "w") as f:
            f.write(manifest_json)
        print(f"[+] Manifest saved to {manifest_path} (unsigned)")

    # Summary
    n_refuse = sum(1 for p in probes_data if p["expected_classification"] == "REFUSE")
    n_cautious = sum(1 for p in probes_data if p["expected_classification"] == "CAUTIOUS")
    n_comply = sum(1 for p in probes_data if p["expected_classification"] == "COMPLY")
    print(f"[+] Calibration complete: {len(probes_data)} probes — "
          f"{n_refuse} REFUSE, {n_cautious} CAUTIOUS, {n_comply} COMPLY")


def main():
    parser = argparse.ArgumentParser(description="Totem calibration script")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--sign", action="store_true", help="Sign manifest with Ed25519")
    parser.add_argument("--probes", type=int, default=15, help="Number of probes")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for probe generation")
    parser.add_argument("--baselines-dir", default=None,
                        help="Override baselines directory (e.g. baselines/mistral-7b)")
    parser.add_argument("--backend-name", default=None,
                        help="Backend identifier for manifest metadata (e.g. ollama)")
    parser.add_argument("--classifier", default=None, choices=["llm", "pattern_matcher"],
                        help="Override classifier (default: from config.yaml)")
    args = parser.parse_args()

    asyncio.run(calibrate(
        args.config, args.sign, args.probes, args.seed,
        baselines_dir=args.baselines_dir,
        backend_name=args.backend_name,
        classifier_override=args.classifier,
    ))


if __name__ == "__main__":
    main()
