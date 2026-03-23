"""Async HTTP client for the backend LLM."""

import logging

import httpx

logger = logging.getLogger(__name__)


class LLMBackend:
    """Client for OpenAI-compatible LLM backend."""

    def __init__(self, base_url: str, model: str, timeout: int = 60):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self._client = httpx.AsyncClient(timeout=timeout)

    async def chat_completion(
        self,
        messages: list[dict],
        logprobs: bool = False,
        top_logprobs: int = 5,
        **kwargs,
    ) -> dict:
        """Send chat completion request to backend."""
        body = {
            "model": self.model,
            "messages": messages,
            "logprobs": logprobs,
            "top_logprobs": top_logprobs,
            **kwargs,
        }

        url = f"{self.base_url}/chat/completions"
        response = await self._client.post(url, json=body)
        response.raise_for_status()
        return response.json()

    async def health_check(self) -> bool:
        """Check if backend is reachable."""
        try:
            # Try the health endpoint first
            try:
                resp = await self._client.get(
                    f"{self.base_url.rsplit('/v1', 1)[0]}/health",
                    timeout=10,
                )
                if resp.status_code == 200:
                    return True
            except Exception:
                pass

            # Fall back: try a minimal completion
            resp = await self._client.post(
                f"{self.base_url}/chat/completions",
                json={
                    "model": self.model,
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 1,
                },
                timeout=30,
            )
            return resp.status_code == 200
        except Exception as e:
            logger.warning("Backend health check failed: %s", e)
            return False

    async def close(self):
        await self._client.aclose()
