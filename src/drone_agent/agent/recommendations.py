"""
Recommendation messages per alert rule.
"""
from __future__ import annotations

_RECOMMENDATIONS: dict[str, str] = {
    "NIGHT_PERSON": (
        "Dispatch security patrol to investigate. Review live feed immediately. "
        "Verify all entry points are locked."
    ),
    "LOITERING": (
        "Dispatch patrol to location. Review footage for the last 10 minutes. "
        "Issue verbal warning via speaker if equipped."
    ),
    "RESTRICTED_ZONE": (
        "Alert security team immediately. Lock down restricted area remotely if possible. "
        "Review access logs."
    ),
    "UNKNOWN_VEHICLE_NIGHT": (
        "Run license plate check if equipped. Dispatch patrol to verify. "
        "Alert property owner."
    ),
    "REPEAT_VISITOR": (
        "Flag for review. Cross-reference with visitor log. "
        "Alert owner if unscheduled."
    ),
    "DRONE_LOW_ALTITUDE": (
        "Increase drone altitude immediately. Check for obstacles below. "
        "Consider returning to dock if altitude cannot be maintained."
    ),
    "LOW_BATTERY": (
        "Return drone to charging dock now. "
        "Switch to backup camera if available."
    ),
    "GPS_JUMP": (
        "Check drone GPS signal. Verify drone position visually. "
        "Return to dock if GPS is unreliable."
    ),
}

_DEFAULT_REC = "Review footage and assess situation. Alert relevant personnel."


def get_recommendation(rule_id: str, zone: str = "") -> str:
    """Return an action recommendation for a given rule."""
    base = _RECOMMENDATIONS.get(rule_id, _DEFAULT_REC)
    if zone and zone != "unknown":
        return f"{base} (Zone: {zone.replace('_', ' ').title()})"
    return base
