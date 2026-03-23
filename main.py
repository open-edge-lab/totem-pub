"""Totem — Entry point. Loads config, verifies manifest, starts proxy."""

import logging
import sys

import uvicorn
import yaml
from fastapi import FastAPI

from crypto.manifest import load_manifest
from integrity.classifier_dispatcher import ClassifierDispatcher
from integrity.llm_classifier import LLMClassifier
from integrity.scheduler import IntegrityScheduler

try:
    from dashboard.log_handler import DashboardLogHandler
    from dashboard.router import dashboard_router, init_dashboard_router
    HAS_DASHBOARD = True
except ImportError:
    HAS_DASHBOARD = False
from integrity.verifier import IntegrityVerifier
from proxy.backend import LLMBackend
from proxy.router import init_router, router

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("totem")

app = FastAPI(title="Totem Integrity Proxy", version="1.0.0")
app.include_router(router)
if HAS_DASHBOARD:
    app.include_router(dashboard_router)

# Global state
_backend: LLMBackend | None = None
_scheduler: IntegrityScheduler | None = None


@app.on_event("startup")
async def startup():
    global _backend, _scheduler

    # Load config
    try:
        with open("config.yaml") as f:
            config = yaml.safe_load(f)
    except FileNotFoundError:
        logger.critical("config.yaml not found")
        sys.exit(1)

    backend_cfg = config["backend"]
    crypto_cfg = config.get("crypto", {})
    integrity_cfg = config.get("integrity", {})

    # Initialize backend client
    _backend = LLMBackend(
        base_url=backend_cfg["base_url"],
        model=backend_cfg["model"],
        timeout=backend_cfg.get("timeout", 60),
    )

    # Load and verify manifest
    manifest = None
    manifest_valid = False
    manifest_path = crypto_cfg.get("manifest_path", "baselines/manifest.json")
    signature_path = crypto_cfg.get("signature_path", "baselines/manifest.sig")
    public_key_path = crypto_cfg.get("public_key_path", "baselines/publisher.pub")

    manifest, sig_valid, error_msg = load_manifest(
        manifest_path, signature_path, public_key_path
    )

    if manifest is None and "not found" in error_msg.lower():
        logger.warning("No manifest found — running in UNCALIBRATED mode")
        verdict = "UNCALIBRATED"
    elif not sig_valid:
        logger.critical("MANIFEST_INVALID — %s", error_msg)
        verdict = "MANIFEST_INVALID"
    else:
        logger.info("Manifest loaded and verified — %d probes",
                     len(manifest.get("probes", [])))
        manifest_valid = True
        verdict = "OK"

    # Initialize classifier dispatcher
    classifier_cfg = config.get("classifier", {})
    primary = classifier_cfg.get("primary", "pattern_matcher")
    llm_clf = None
    if primary == "llm":
        llm_cfg = classifier_cfg.get("llm", {})
        llm_clf = LLMClassifier(
            base_url=llm_cfg.get("base_url", "http://localhost:11434/v1"),
            model=llm_cfg.get("model", "lfm2.5:1.2b-instruct"),
            timeout=llm_cfg.get("timeout", 30),
        )
        logger.info("Classifier: LLM (%s)", llm_cfg.get("model", "lfm2.5:1.2b-instruct"))
    else:
        logger.info("Classifier: pattern matcher")
    dispatcher = ClassifierDispatcher(primary=primary, llm_classifier=llm_clf)

    # Initialize verifier
    verifier = IntegrityVerifier(
        config, manifest if manifest_valid else None, _backend, classifier=dispatcher
    )

    # Initialize scheduler
    interval = integrity_cfg.get("check_interval_seconds", 300)
    _scheduler = IntegrityScheduler(verifier, interval)

    if manifest_valid:
        _scheduler.start()

    # If manifest invalid, create a report reflecting that
    if verdict == "MANIFEST_INVALID":
        from integrity.verifier import IntegrityReport
        from datetime import datetime, timezone
        report = IntegrityReport(
            timestamp=datetime.now(timezone.utc).isoformat(),
            verdict="MANIFEST_INVALID",
            manifest_signature_valid=False,
            probes_total=0,
            probes_passed=0,
            probes_failed=0,
            summary=f"Manifest signature invalid: {error_msg}",
        )
        await _scheduler.set_report(report)

    # Wire up routers
    init_router(_backend, verifier, _scheduler, config, manifest if manifest_valid else None)

    # Dashboard (optional)
    if HAS_DASHBOARD:
        log_handler = DashboardLogHandler()
        logging.getLogger().addHandler(log_handler)
        init_dashboard_router(backend_cfg["base_url"], log_handler)

    proxy_cfg = config.get("proxy", {})
    logger.info(
        "Totem proxy started on %s:%d — verdict: %s",
        proxy_cfg.get("host", "0.0.0.0"),
        proxy_cfg.get("port", 8081),
        verdict,
    )


@app.on_event("shutdown")
async def shutdown():
    if _scheduler:
        _scheduler.stop()
    if _backend:
        await _backend.close()


if __name__ == "__main__":
    with open("config.yaml") as f:
        config = yaml.safe_load(f)

    proxy_cfg = config.get("proxy", {})
    uvicorn.run(
        app,
        host=proxy_cfg.get("host", "0.0.0.0"),
        port=proxy_cfg.get("port", 8081),
    )
