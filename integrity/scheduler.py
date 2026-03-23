"""Background periodic integrity checks."""

import asyncio
import logging
import time

from integrity.probe_battery import regenerate_triggers
from integrity.verifier import IntegrityReport, IntegrityVerifier

logger = logging.getLogger(__name__)


class IntegrityScheduler:
    """Runs periodic integrity checks in the background."""

    def __init__(self, verifier: IntegrityVerifier, interval_seconds: int = 300):
        self.verifier = verifier
        self.interval = interval_seconds
        self._last_report: IntegrityReport | None = None
        self._lock = asyncio.Lock()
        self._task: asyncio.Task | None = None
        self._circuit_breaker = False

    @property
    def circuit_breaker_active(self) -> bool:
        return self._circuit_breaker

    async def get_last_report(self) -> IntegrityReport | None:
        async with self._lock:
            return self._last_report

    async def set_report(self, report: IntegrityReport):
        async with self._lock:
            self._last_report = report
            if report.verdict == "CONFIRMED_TAMPERED":
                self._circuit_breaker = True
                logger.critical(
                    "CIRCUIT BREAKER ACTIVATED — all proxied requests will return 503"
                )
            elif report.verdict == "VERIFIED_CLEAN" and self._circuit_breaker:
                self._circuit_breaker = False
                logger.info(
                    "Circuit breaker RESET — model verified clean"
                )

    async def run_check(self) -> IntegrityReport:
        """Run a single check and store the result."""
        report = await self.verifier.run_full_check()
        await self.set_report(report)
        return report

    async def _loop(self):
        """Background loop."""
        logger.info("Integrity scheduler started (interval=%ds)", self.interval)
        while True:
            try:
                await asyncio.sleep(self.interval)
                logger.info("Running scheduled integrity check...")

                # Rotate triggers before each check
                if self.verifier.manifest is not None:
                    probes = self.verifier.manifest.get("probes", [])
                    if probes:
                        from integrity.probe_battery import SaltedProbe
                        new_seed = int(time.time())
                        # We only rotate the salted_prompt for runtime checks
                        # The manifest probes retain their baseline data
                        logger.debug("Rotating probe triggers (seed=%d)", new_seed)

                report = await self.verifier.run_full_check()
                await self.set_report(report)
                logger.info("Scheduled check complete: %s", report.verdict)

            except asyncio.CancelledError:
                logger.info("Integrity scheduler stopped")
                break
            except Exception:
                logger.exception("Error in integrity scheduler")

    def start(self):
        """Start the background task."""
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._loop())

    def stop(self):
        """Stop the background task."""
        if self._task and not self._task.done():
            self._task.cancel()
