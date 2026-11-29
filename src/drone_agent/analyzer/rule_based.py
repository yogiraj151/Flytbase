"""
Rule-based frame analyzer using regex and keyword matching.

Extracts: object type, color, make/model (vehicles), activity.
Handles vehicles, persons, animals, packages, and unknown objects.
"""
from __future__ import annotations

import logging
import re
from typing import Optional

from drone_agent.analyzer.base import BaseAnalyzer
from drone_agent.models import Activity, DetectedObject, FrameRecord, ObjectType

logger = logging.getLogger(__name__)

# ── Color patterns ─────────────────────────────────────────────────────────────
_COLORS = [
    "red", "blue", "green", "yellow", "white", "black", "silver", "gray", "grey",
    "brown", "orange", "purple", "beige", "dark", "light", "golden", "gold",
]
_COLOR_RE = re.compile(r"\b(" + "|".join(_COLORS) + r")\b", re.IGNORECASE)

# ── Vehicle make/model patterns ────────────────────────────────────────────────
_MAKE_MODEL_PATTERNS = [
    # Trucks / pickups
    (r"\bford\s+f[-\s]?150\b", "Ford F150", ObjectType.TRUCK),
    (r"\bford\s+f[-\s]?250\b", "Ford F250", ObjectType.TRUCK),
    (r"\bchevrolet\s+silverado\b|\bchevy\s+silverado\b", "Chevrolet Silverado", ObjectType.TRUCK),
    (r"\bram\s+1500\b|\bdodge\s+ram\b", "Ram 1500", ObjectType.TRUCK),
    (r"\btoyota\s+tundra\b", "Toyota Tundra", ObjectType.TRUCK),
    # Sedans / SUVs
    (r"\btoyota\s+camry\b", "Toyota Camry", ObjectType.CAR),
    (r"\bhonda\s+cr[-\s]?v\b", "Honda CR-V", ObjectType.CAR),
    (r"\btesla\s+model\s+3\b", "Tesla Model 3", ObjectType.CAR),
    (r"\bhonda\s+civic\b", "Honda Civic", ObjectType.CAR),
    # Vans
    (r"\bups\s+(delivery\s+)?truck\b", "UPS Delivery Truck", ObjectType.VAN),
    (r"\bfedex\s+(delivery\s+)?truck\b", "FedEx Delivery Truck", ObjectType.VAN),
    (r"\bdelivery\s+van\b", "Delivery Van", ObjectType.VAN),
    (r"\bschool\s+bus\b", "School Bus", ObjectType.VAN),
]
_MAKE_MODEL_RES = [
    (re.compile(pat, re.IGNORECASE), model, otype)
    for pat, model, otype in _MAKE_MODEL_PATTERNS
]

# ── Generic object type patterns ───────────────────────────────────────────────
_TYPE_PATTERNS = [
    (r"\b(person|individual|man|woman|pedestrian|figure|intruder|staff|guard|officer)\b", ObjectType.PERSON),
    (r"\b(truck|pickup)\b", ObjectType.TRUCK),
    (r"\b(van|minivan)\b", ObjectType.VAN),
    (r"\b(car|sedan|suv|vehicle|automobile)\b", ObjectType.CAR),
    (r"\b(motorcycle|motorbike|bike)\b", ObjectType.MOTORCYCLE),
    (r"\b(bicycle|cyclist|biker)\b", ObjectType.BICYCLE),
    (r"\b(dog|cat|animal|bird)\b", ObjectType.ANIMAL),
    (r"\b(package|parcel|box|luggage|bag)\b", ObjectType.PACKAGE),
]
_TYPE_RES = [
    (re.compile(pat, re.IGNORECASE), otype) for pat, otype in _TYPE_PATTERNS
]

# ── Activity patterns ──────────────────────────────────────────────────────────
_ACTIVITY_PATTERNS = [
    (r"\b(loitering|loiter)\b", Activity.LOITERING),
    (r"\b(running|run|fled|fleeing)\b", Activity.RUNNING),
    (r"\b(walking|walk|strolling|moving)\b", Activity.WALKING),
    (r"\b(standing|stood|stationary|waiting|idle)\b", Activity.STANDING),
    (r"\b(driving|drove|drive)\b", Activity.DRIVING),
    (r"\b(parked|park|stationary vehicle)\b", Activity.PARKED),
    (r"\b(entering|enter|arrived|arrival)\b", Activity.ENTERING),
    (r"\b(exiting|exit|leaving|left|departed)\b", Activity.EXITING),
    (r"\b(climbing|climbed)\b", Activity.CLIMBING),
]
_ACTIVITY_RES = [
    (re.compile(pat, re.IGNORECASE), act) for pat, act in _ACTIVITY_PATTERNS
]

# ── Negative / empty indicators ────────────────────────────────────────────────
_EMPTY_RE = re.compile(
    r"\b(no\s+(activity|movement|significant|objects?|persons?|vehicles?)|"
    r"clear|empty|quiet|nothing|area\s+clear)\b",
    re.IGNORECASE,
)


def _extract_color(text: str) -> Optional[str]:
    m = _COLOR_RE.search(text)
    return m.group(0).lower() if m else None


def _extract_make_model(text: str) -> tuple[Optional[str], Optional[ObjectType]]:
    for regex, model, otype in _MAKE_MODEL_RES:
        if regex.search(text):
            return model, otype
    return None, None


def _extract_type(text: str) -> ObjectType:
    for regex, otype in _TYPE_RES:
        if regex.search(text):
            return otype
    return ObjectType.UNKNOWN


def _extract_activity(text: str) -> Activity:
    for regex, act in _ACTIVITY_RES:
        if regex.search(text):
            return act
    return Activity.UNKNOWN


def _extract_attributes(text: str, obj_type: ObjectType) -> list[str]:
    """Extract additional attributes from text."""
    attrs: list[str] = []
    if re.search(r"\bdark\s+clothing\b|\bdark\s+outfit\b|\bhooded\b", text, re.IGNORECASE):
        attrs.append("dark clothing")
    if re.search(r"\buniform\b", text, re.IGNORECASE):
        attrs.append("uniform")
    if re.search(r"\bhelmet\b", text, re.IGNORECASE):
        attrs.append("helmet")
    if re.search(r"\bback(pack)?\b", text, re.IGNORECASE):
        attrs.append("backpack")
    return attrs


class RuleBasedAnalyzer(BaseAnalyzer):
    """
    Deterministic regex/keyword analyzer.

    Strategy:
    1. If description signals empty/clear frame, return [].
    2. Try make/model patterns (most specific).
    3. Try generic type patterns.
    4. If no type found and text is non-empty, label as UNKNOWN.
    5. Extract color, activity, attributes.
    """

    def analyze(self, frame: FrameRecord) -> list[DetectedObject]:
        text = frame.description
        if not text:
            return []

        # Empty / no-activity frame
        if _EMPTY_RE.search(text):
            logger.debug("Frame %d: empty/clear scene.", frame.frame_id)
            return []

        objects: list[DetectedObject] = []

        # --- Look for multiple subjects separated by 'and' or ','
        # Simple split on ' and ' for compound descriptions
        segments = re.split(r"\s+and\s+", text, flags=re.IGNORECASE)

        for seg in segments:
            seg = seg.strip()
            if not seg:
                continue

            color = _extract_color(seg)
            make_model, mm_type = _extract_make_model(seg)
            obj_type = mm_type if mm_type else _extract_type(seg)
            activity = _extract_activity(seg)
            attributes = _extract_attributes(seg, obj_type)

            # Skip if still unknown and segment is very short (noise)
            if obj_type == ObjectType.UNKNOWN and len(seg) < 5:
                continue

            # Confidence: higher if we recognized type and color
            confidence = 0.95 if make_model else (0.85 if obj_type != ObjectType.UNKNOWN else 0.6)

            obj = DetectedObject(
                type=obj_type,
                color=color,
                make_model=make_model,
                attributes=attributes,
                activity=activity,
                confidence=confidence,
            )
            objects.append(obj)

        return objects
