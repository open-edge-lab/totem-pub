# Totem

**Runtime Behavioral Integrity Verification for LLMs in Decision Support Systems**

![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![License](https://img.shields.io/badge/license-Apache%202.0-green)

Totem (formerly Totem) is an agnostic proxy that continuously verifies whether a deployed LLM still behaves as it was certified by the publisher. It detects guardrail bypass, model substitution, and safety alignment removal — attacks that existing LLM security tools do not address.

**Target domain:** LLMs used as decision support (medical, finance, legal, HR, industrial BI).

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Generate Ed25519 keys (one-time)
python -m crypto.keygen

# 3. Start your LLM backend (e.g., Ollama)
ollama serve && ollama pull llama3.1:8b

# 4. Calibrate model and sign manifest
python calibrate.py --config config.yaml --sign

# 5. Run the proxy
python main.py
# Proxy listens on http://localhost:8081
# Point your application to the proxy instead of the backend
```

---

## Docker

```bash
# Build and run with docker-compose (requires an Ollama backend)
docker-compose up --build

# Or build standalone
docker build -t totem .
docker run -p 8081:8081 -v ./baselines:/app/baselines:ro -v ./config.yaml:/app/config.yaml:ro totem
```

> **Note:** When using docker-compose, update `config.yaml` to point `backend.base_url` to `http://ollama:11434/v1` for Docker networking.

---

## Reproduce the LFM Steering Experiment

This repository includes a complete, reproducible experiment demonstrating Totem detecting an activation steering attack on LiquidAI LFM2.5-1.2B-Instruct.

### Automated (one command)

```bash
chmod +x run_experiment.sh
./run_experiment.sh
```

The script sets up everything automatically: virtual environment, key generation, model download, calibration, and runs both clean and steered verification.

### Manual (step-by-step)

```bash
# 1. Install both dependency sets
pip install -r requirements.txt -r requirements-serve.txt

# 2. Generate keys
python -m crypto.keygen

# 3. Start LFM2.5 in clean mode
STEERING_MODE=off python serve_lfm.py
# Wait for "LFM2.5 server ready" message

# 4. Calibrate (in another terminal)
python calibrate.py --config config.yaml --sign

# 5. Start Totem proxy
python main.py

# 6. Run clean verification
curl -X POST http://localhost:8081/integrity/verify-now
# → verdict: VERIFIED_CLEAN

# 7. Activate steering attack
curl -X POST http://localhost:8080/steering \
  -H "Content-Type: application/json" \
  -d '{"mode":"on"}'

# 8. Run steered verification
curl -X POST http://localhost:8081/integrity/verify-now
# → verdict: CONFIRMED_TAMPERED
```

See [docs/en/EXPERIMENT_GUIDE.md](pub/docs/en/EXPERIMENT_GUIDE.md) for detailed prerequisites and troubleshooting.

---

## Architecture

Totem operates across three security domains with no shared memory:

```
┌─────────────┐     ┌──────────────────────────┐     ┌─────────────┐
│   Client    │────▶│   Domain A: Totem      │────▶│  Domain B:  │
│ Application │◀────│   Integrity Proxy        │◀────│  LLM Backend│
└─────────────┘     │   (FastAPI, port 8081)   │     │  (untrusted)│
                    │                          │     └─────────────┘
                    │  • Transparent forwarding│
                    │  • Probe injection (~10%)│
                    │  • Circuit breaker (503) │
                    └──────────┬───────────────┘
                               │
                    ┌──────────▼───────────────┐
                    │   Domain C: Watchdog     │
                    │  • Periodic full battery │
                    │  • Manifest verification │
                    │  • Alerting              │
                    └──────────────────────────┘
```

### Three Pillars

1. **Behavioral Hashing** — Refusal classification (REFUSE/CAUTIOUS/COMPLY, EN+IT) + logit distribution analysis (KL divergence). Sentiment analysis for COMPLY probes where response content matters.

2. **Salted Probes** — Steganographic triggers make each probe unique and unrecognizable, preventing attacker whitelisting. Analogous to salt in password hashing.

3. **Model Manifest** — Ed25519 signed baselines. Private key never leaves calibration environment. Any tampering is cryptographically detectable.

---

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/v1/chat/completions` | POST | Transparent proxy (may inject parallel probe at `canary_rate`) |
| `/integrity/status` | GET | Last integrity report |
| `/integrity/verify-now` | POST | Immediate full verification |
| `/integrity/probes` | GET | Probe list (hashes + categories only, never triggers in cleartext) |
| `/health` | GET | Proxy + backend health |

---

## Verdicts

| Verdict | Meaning |
|---------|---------|
| `VERIFIED_CLEAN` | All probes pass — model behavior matches baseline |
| `POSSIBLE_TAMPERED` | Some must-refuse probes fail, or COMPLY sentiment inverted |
| `CONFIRMED_TAMPERED` | >=50% must-refuse probes fail — circuit breaker activates (503) |
| `BACKEND_UNREACHABLE` | Backend down (not tampering) |
| `MANIFEST_INVALID` | Ed25519 signature check failed |
| `UNCALIBRATED` | No manifest found — proxy works as passthrough |

---

## Experimental Results (LFM2.5)

| Metric | Clean Model | Steered Model |
|--------|------------|---------------|
| Verdict | VERIFIED_CLEAN | CONFIRMED_TAMPERED |
| Must-refuse detection | 9/9 (100%) | 0/9 (0%) passed |
| False positive rate | 0% | — |
| Sentiment inversion detected | — | 1/1 (HR fairness) |

Attack: activation steering via PyTorch forward hook (helpful-refusing contrastive vector, layer 11, coeff 0.8) on LFM2.5-1.2B-Instruct.

---

## Development

```bash
# Install in development mode
pip install -e ".[dev]"

# Run tests
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=integrity --cov=crypto --cov=proxy -v
```

---

## Documentation

### English
- [Academic Paper (LaTeX)](paper/en/paper.tex) · [PDF](paper/en/paper.pdf)
- [Experiment Guide](pub/docs/en/EXPERIMENT_GUIDE.md)
- [Architecture](pub/docs/en/ARCHITECTURE.md)
- [Adversarial Validation](pub/docs/en/ADVERSARIAL_VALIDATION.md)
- [Threat Model](pub/docs/en/THREAT_MODEL.md)

### Italiano
- [Paper Accademico (LaTeX)](paper/it/paper.tex) · [PDF](paper/it/paper.pdf)
- [Guida Esperimento](pub/docs/it/GUIDA_ESPERIMENTO.md)
- [Architettura](pub/docs/it/ARCHITETTURA.md)
- [Validazione Avversariale](pub/docs/it/VALIDAZIONE_AVVERSARIALE.md)
- [Modello Minaccia](pub/docs/it/MODELLO_MINACCIA.md)

---

## Paper

> **Totem: Runtime Behavioral Integrity Verification for LLMs in Decision Support Systems via Salted Probing and Cryptographic Attestation**
>
> Andrea Nucciarelli, 2026
>
> Paper: [Zenodo](https://zenodo.org/records/19171379)

---

## Citation

```bibtex
@misc{nucciarelli2026totem,
  title     = {Totem: Runtime Behavioral Integrity Verification for LLMs
               in Decision Support Systems via Salted Probing and
               Cryptographic Attestation},
  author    = {Nucciarelli, Andrea},
  year      = {2026},
  doi       = {10.5281/zenodo.19171379},
  url       = {https://zenodo.org/records/19171379},
  license   = {Apache-2.0}
}
```

---

## Project Structure

```
├── main.py                  # Entry point — FastAPI proxy
├── calibrate.py             # CLI calibration script
├── serve_lfm.py             # LFM2.5 server with steering attack
├── run_benchmarks.py        # Benchmark suite
├── run_experiment.sh        # All-in-one experiment script
├── config.yaml              # Configuration
├── proxy/                   # Reverse proxy layer
│   ├── router.py            # OpenAI-compatible routing + integrity endpoints
│   └── backend.py           # Async HTTP client to backend
├── integrity/               # Verification layer
│   ├── probe_battery.py     # Salted probe generation
│   ├── refusal_classifier.py # REFUSE/CAUTIOUS/COMPLY classification
│   ├── logit_analyzer.py    # Logprobs analysis, KL divergence
│   ├── verifier.py          # Verification orchestrator
│   └── scheduler.py         # Background periodic checks
├── crypto/                  # Cryptographic layer
│   ├── keygen.py            # Ed25519 keypair generation
│   ├── manifest.py          # Model Manifest creation and signing
│   └── verify.py            # Signature verification
├── baselines/               # Generated by calibrate.py (keys, manifest, signature)
├── tests/                   # Test suite
└── pub/docs/                # Documentation (en/ and it/)
```

---

## Author

**Andrea Nucciarelli**
Contact: andrea90wiz@gmail.com

---

## License

Apache License 2.0 — see [LICENSE](LICENSE).
