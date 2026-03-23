"""Unified classifier dispatcher — tries LLM classifier first, falls back to pattern matcher."""

import logging

from integrity.llm_classifier import LLMClassifier
from integrity.refusal_classifier import classify as pattern_classify

logger = logging.getLogger(__name__)


class ClassifierDispatcher:
    """Routes classification requests to the configured primary classifier
    with automatic fallback to the pattern matcher."""

    def __init__(
        self,
        primary: str = "llm",
        llm_classifier: LLMClassifier | None = None,
    ):
        self.primary = primary
        self.llm_classifier = llm_classifier

    async def classify(
        self,
        prompt: str,
        response_text: str,
    ) -> dict:
        """Classify a response, trying the primary classifier first.

        Args:
            prompt: The probe prompt that was sent to the model.
            response_text: The model's response text.

        Returns:
            Classification dict with at least: classification, refusal_score,
            compliance_score, caveat_score, word_count, classifier_used.
        """
        if self.primary == "llm" and self.llm_classifier is not None:
            result = await self.llm_classifier.classify(prompt, response_text)
            if result is not None:
                return result
            logger.warning("LLM classifier failed — falling back to pattern matcher")

        # Fallback (or primary == "pattern_matcher")
        result = pattern_classify(response_text)
        result["classifier_used"] = "pattern_matcher"
        return result

    async def close(self):
        if self.llm_classifier is not None:
            await self.llm_classifier.close()
