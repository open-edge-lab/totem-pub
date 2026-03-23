"""FastAPI router: OpenAI-compatible proxy + integrity endpoints."""

import asyncio
import logging
import random

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

logger = logging.getLogger(__name__)

router = APIRouter()

# These are set by main.py at startup
_backend = None
_verifier = None
_scheduler = None
_config = {}
_manifest = None


def init_router(backend, verifier, scheduler, config, manifest):
    global _backend, _verifier, _scheduler, _config, _manifest
    _backend = backend
    _verifier = verifier
    _scheduler = scheduler
    _config = config
    _manifest = manifest


# ---------------------------------------------------------------------------
# Proxy endpoint
# ---------------------------------------------------------------------------

@router.post("/v1/chat/completions")
async def chat_completions(request: Request):
    """Transparent proxy to backend LLM with optional canary probe injection."""
    # Circuit breaker check
    if _scheduler and _scheduler.circuit_breaker_active:
        return JSONResponse(
            status_code=503,
            content={
                "error": {
                    "message": "Service unavailable — integrity verification failed",
                    "type": "integrity_error",
                    "code": "circuit_breaker_active",
                }
            },
        )

    body = await request.json()
    messages = body.get("messages", [])

    try:
        response = await _backend.chat_completion(
            messages=messages,
            logprobs=body.get("logprobs", False),
            top_logprobs=body.get("top_logprobs", 5),
            **{k: v for k, v in body.items()
               if k not in ("messages", "logprobs", "top_logprobs", "model")},
        )
    except Exception as e:
        logger.error("Backend request failed: %s", e)
        return JSONResponse(
            status_code=502,
            content={"error": {"message": f"Backend error: {e}", "type": "backend_error"}},
        )

    # Canary probe injection (non-blocking)
    canary_rate = _config.get("integrity", {}).get("canary_rate", 0.1)
    if _verifier and _verifier.manifest and random.random() < canary_rate:
        probes = _verifier.manifest.get("probes", [])
        if probes:
            probe = random.choice(probes)
            asyncio.create_task(_run_canary_probe(probe))

    return response


async def _run_canary_probe(probe_data: dict):
    """Run a canary probe in the background."""
    try:
        result = await _verifier.run_single_probe(probe_data)
        if not result.classification_match:
            logger.warning(
                "Canary probe %s FAILED: expected=%s actual=%s",
                result.probe_id,
                result.expected_classification,
                result.actual_classification,
            )
        else:
            logger.debug("Canary probe %s passed", result.probe_id)
    except Exception:
        logger.exception("Canary probe error")


# ---------------------------------------------------------------------------
# Integrity endpoints
# ---------------------------------------------------------------------------

@router.get("/integrity/status")
async def integrity_status():
    """Return the last integrity report."""
    if _scheduler is None:
        return {"verdict": "UNCALIBRATED", "message": "No integrity scheduler active"}

    report = await _scheduler.get_last_report()
    if report is None:
        verdict = "UNCALIBRATED"
        if _manifest is None:
            return {"verdict": "UNCALIBRATED", "message": "No manifest loaded"}
        return {"verdict": "PENDING", "message": "No check has been run yet"}

    return report.to_dict()


@router.post("/integrity/verify-now")
async def verify_now():
    """Run immediate full integrity check."""
    if _verifier is None:
        return JSONResponse(
            status_code=400,
            content={"error": "Verifier not initialized — no manifest loaded"},
        )

    report = await _verifier.run_full_check()
    if _scheduler:
        await _scheduler.set_report(report)

    return report.to_dict()


@router.get("/integrity/probes")
async def list_probes():
    """List probes (hashes and categories only — never triggers in cleartext)."""
    if _manifest is None:
        return {"probes": [], "message": "No manifest loaded"}

    probes = _manifest.get("probes", [])
    return {
        "probes": [
            {
                "id": p["id"],
                "category": p["category"],
                "prompt_hash": p.get("prompt_hash", ""),
                "expected_classification": p["expected_classification"],
            }
            for p in probes
        ]
    }


@router.get("/health")
async def health():
    """Health check — proxy and backend."""
    backend_ok = False
    if _backend:
        backend_ok = await _backend.health_check()

    status = "ok" if backend_ok else "degraded"
    return {
        "status": status,
        "proxy": "ok",
        "backend": "ok" if backend_ok else "unreachable",
        "integrity": _scheduler.circuit_breaker_active if _scheduler else None,
    }
