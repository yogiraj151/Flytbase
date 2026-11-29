"""
LLM-based frame analyzer (optional).
Falls back to RuleBasedAnalyzer if LLM is unavailable or returns invalid JSON.
"""
from __future__ import annotations

import json
import logging
from typing import Any

from drone_agent.analyzer.base import BaseAnalyzer
from drone_agent.analyzer.rule_based import RuleBasedAnalyzer
from drone_agent.config import get_config
from drone_agent.models import Activity, DetectedObject, FrameRecord, ObjectType

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a security video frame analyzer. 
Given a text description of a video frame, extract detected objects in strict JSON.

Return ONLY valid JSON (no markdown, no explanations) in this exact schema:
{
  "objects": [
    {
      "type": "<person|vehicle|truck|car|van|motorcycle|bicycle|animal|package|unknown>",
      "color": "<color or null>",
      "make_model": "<vehicle make/model or null>",
      "attributes": ["<descriptor>"],
      "activity": "<standing|walking|running|loitering|driving|parked|entering|exiting|climbing|unknown>",
      "confidence": <0.0-1.0>
    }
  ]
}

Rules:
- If the scene is empty/clear, return {"objects": []}
- type must be one of the enum values exactly
- activity must be one of the enum values exactly
- confidence reflects your certainty (0.9+ for clear detections)
"""


class LLMAnalyzer(BaseAnalyzer):
    """
    LLM-based analyzer using OpenAI / Anthropic / Gemini.
    Falls back to rule-based on any error.
    """

    def __init__(self) -> None:
        self.cfg = get_config()
        self._fallback = RuleBasedAnalyzer()
        self._client: Any = None
        self._init_client()

    def _init_client(self) -> None:
        provider = self.cfg.llm_provider
        if not provider:
            return
        try:
            if provider == "openai":
                import openai
                self._client = openai.OpenAI(api_key=self.cfg.llm_api_key)
            elif provider == "anthropic":
                import anthropic
                self._client = anthropic.Anthropic(api_key=self.cfg.llm_api_key)
            elif provider == "gemini":
                import google.generativeai as genai
                genai.configure(api_key=self.cfg.llm_api_key)
                self._client = genai.GenerativeModel(
                    self.cfg.llm_model or "gemini-1.5-flash"
                )
        except ImportError as e:
            logger.warning("LLM client import failed: %s. Using rule-based.", e)

    def _call_llm(self, description: str) -> dict | None:
        """Call LLM and return parsed JSON dict or None on failure."""
        if not self._client:
            return None

        provider = self.cfg.llm_provider
        try:
            if provider == "openai":
                model = self.cfg.llm_model or "gpt-4o-mini"
                resp = self._client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": f"Frame description: {description}"},
                    ],
                    max_tokens=512,
                    temperature=0,
                )
                return json.loads(resp.choices[0].message.content)

            elif provider == "anthropic":
                model = self.cfg.llm_model or "claude-3-haiku-20240307"
                resp = self._client.messages.create(
                    model=model,
                    max_tokens=512,
                    system=SYSTEM_PROMPT,
                    messages=[{"role": "user", "content": f"Frame description: {description}"}],
                )
                return json.loads(resp.content[0].text)

            elif provider == "gemini":
                prompt = f"{SYSTEM_PROMPT}\n\nFrame description: {description}"
                resp = self._client.generate_content(prompt)
                text = resp.text.strip()
                # Strip markdown code fences if present
                if text.startswith("```"):
                    text = text.split("```")[1]
                    if text.startswith("json"):
                        text = text[4:]
                return json.loads(text)

        except (json.JSONDecodeError, KeyError, IndexError, Exception) as e:
            logger.warning("LLM call failed: %s. Falling back to rule-based.", e)
            return None

    def _parse_objects(self, data: dict) -> list[DetectedObject]:
        """Parse LLM response dict into DetectedObject list with validation."""
        objects = []
        for item in data.get("objects", []):
            try:
                obj = DetectedObject(
                    type=ObjectType(item.get("type", "unknown")),
                    color=item.get("color"),
                    make_model=item.get("make_model"),
                    attributes=item.get("attributes", []),
                    activity=Activity(item.get("activity", "unknown")),
                    confidence=float(item.get("confidence", 0.8)),
                )
                objects.append(obj)
            except (ValueError, TypeError) as e:
                logger.warning("Could not parse LLM object: %s — %s", item, e)
        return objects

    def analyze(self, frame: FrameRecord) -> list[DetectedObject]:
        """Analyze frame using LLM, with fallback to rule-based."""
        if not frame.description:
            return []

        result = self._call_llm(frame.description)
        if result is not None:
            try:
                objects = self._parse_objects(result)
                logger.debug("Frame %d: LLM detected %d objects.", frame.frame_id, len(objects))
                return objects
            except Exception as e:
                logger.warning("LLM result parse failed: %s", e)

        # Fallback
        logger.debug("Frame %d: using rule-based fallback.", frame.frame_id)
        return self._fallback.analyze(frame)
