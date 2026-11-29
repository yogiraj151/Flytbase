"""
Optional VLM analyzer for real image frames.
Uses BLIP (Hugging Face Transformers) to caption images, then
passes the caption to the rule-based analyzer.
"""
from __future__ import annotations

import logging
from pathlib import Path

from drone_agent.analyzer.base import BaseAnalyzer
from drone_agent.analyzer.rule_based import RuleBasedAnalyzer
from drone_agent.models import DetectedObject, FrameRecord

logger = logging.getLogger(__name__)


class VLMAnalyzer(BaseAnalyzer):
    """
    Vision-Language Model analyzer.

    Requires: transformers, torch, Pillow (not in core requirements.txt).
    Falls back to rule-based if unavailable.
    """

    def __init__(self, model_name: str = "Salesforce/blip-image-captioning-base") -> None:
        self._fallback = RuleBasedAnalyzer()
        self._processor = None
        self._model = None
        self._model_name = model_name
        self._try_load()

    def _try_load(self) -> None:
        try:
            from transformers import BlipForConditionalGeneration, BlipProcessor
            self._processor = BlipProcessor.from_pretrained(self._model_name)
            self._model = BlipForConditionalGeneration.from_pretrained(self._model_name)
            logger.info("BLIP VLM loaded: %s", self._model_name)
        except ImportError:
            logger.warning(
                "transformers/torch not installed. VLM unavailable; use rule-based mode."
            )
        except Exception as e:
            logger.warning("Failed to load VLM model: %s", e)

    def _caption_image(self, image_path: str) -> str | None:
        """Generate caption for an image file."""
        if not self._processor or not self._model:
            return None
        try:
            from PIL import Image
            import torch
            img = Image.open(image_path).convert("RGB")
            inputs = self._processor(img, return_tensors="pt")
            with torch.no_grad():
                out = self._model.generate(**inputs, max_new_tokens=50)
            caption = self._processor.decode(out[0], skip_special_tokens=True)
            logger.debug("VLM caption for %s: %s", image_path, caption)
            return caption
        except Exception as e:
            logger.warning("VLM captioning failed for %s: %s", image_path, e)
            return None

    def analyze(self, frame: FrameRecord) -> list[DetectedObject]:
        """
        If frame has an image_path and VLM is loaded, caption it;
        otherwise use the text description. Then apply rule-based extraction.
        """
        description = frame.description

        if frame.image_path and Path(frame.image_path).exists():
            caption = self._caption_image(frame.image_path)
            if caption:
                # Enrich description with VLM caption
                description = f"{caption}. {description}".strip(". ")

        # Apply rule-based extraction on the (possibly enriched) description
        enriched_frame = frame.model_copy(update={"description": description})
        return self._fallback.analyze(enriched_frame)
