"""
Scenario simulator: loads JSON scenario files and generates synthetic long scenarios.
"""
from __future__ import annotations

import json
import logging
import random
from pathlib import Path
from typing import Iterator

from drone_agent.models import RawFrame, ScenarioData

logger = logging.getLogger(__name__)

# ── Known objects for synthetic generation ─────────────────────────────────────
_VEHICLES = [
    "Blue Ford F150 truck",
    "White Toyota Camry sedan",
    "Red Chevrolet Silverado truck",
    "Black Honda CR-V SUV",
    "Silver delivery van",
    "Yellow school bus",
    "Gray Tesla Model 3",
    "Brown UPS delivery truck",
]
_PERSONS = [
    "Person in dark clothing",
    "Staff member in uniform",
    "Person wearing red jacket",
    "Security guard",
    "Unknown individual",
    "Person in blue hoodie",
]
_ZONES = ["main_gate", "garage", "perimeter", "backyard", "restricted_area", "rooftop", "unknown"]
_NORMAL_ZONES = ["main_gate", "garage", "perimeter", "backyard"]
_ACTIVITIES = ["walking", "standing", "driving", "parked", "entering", "exiting"]
_NORMAL_ACTIVITIES = ["walking", "standing", "driving", "entering", "exiting"]


def load_scenario(path: str | Path) -> ScenarioData:
    """Load a JSON scenario file and return ScenarioData."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Scenario file not found: {path}")
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    return ScenarioData(**raw)


def generate_synthetic_scenario(
    num_frames: int = 1000,
    seed: int = 42,
    inject_events: bool = True,
) -> ScenarioData:
    """
    Generate a large synthetic scenario with realistic random traffic.

    Parameters
    ----------
    num_frames : int
        Total number of frames to generate.
    seed : int
        Random seed for reproducibility.
    inject_events : bool
        Whether to inject known security events (truck at garage 12:00, etc.)

    Returns
    -------
    ScenarioData
        The generated scenario.
    """
    rng = random.Random(seed)
    frames: list[RawFrame] = []

    # Time runs from 06:00 to 06:00+num_frames*0.5min  (wrap at 23:59)
    base_hour, base_minute = 6, 0
    minutes_per_frame = max(1, 24 * 60 // num_frames)  # spread over a day

    # Injected events (approximate frame indices)
    injected: dict[int, str] = {}
    if inject_events and num_frames >= 20:
        # ~12:00 -> frame at 12*60/minutes_per_frame
        f_noon = int(6 * 60 / minutes_per_frame) if minutes_per_frame > 0 else 72
        f_noon = min(f_noon, num_frames - 20)
        injected[f_noon] = "Blue Ford F150 truck parked at garage near main entrance"
        # ~15:00
        f_afternoon = int(9 * 60 / minutes_per_frame)
        f_afternoon = min(f_afternoon, num_frames - 15)
        injected[f_afternoon] = "Blue Ford F150 truck at main gate again"
        # ~midnight (00:01)
        f_night = int(18 * 60 / minutes_per_frame)
        f_night = min(f_night, num_frames - 10)
        for offset in range(7):  # loitering span
            injected[f_night + offset] = "Person in dark clothing standing at main gate"

    for i in range(num_frames):
        total_minutes = base_minute + i * minutes_per_frame
        hour = (base_hour + total_minutes // 60) % 24
        minute = total_minutes % 60
        ts = f"{hour:02d}:{minute:02d}"
        is_night = hour >= 22 or hour < 6

        if i in injected:
            desc = injected[i]
            zone = "main_gate" if "main gate" in desc else "garage"
        else:
            # Random normal activity
            if is_night:
                choices = [
                    "Empty perimeter, no movement detected",
                    "Quiet backyard, motion sensor clear",
                    "No activity at main gate",
                ]
                desc = rng.choice(choices)
                zone = rng.choice(["perimeter", "backyard", "main_gate"])
            else:
                r = rng.random()
                if r < 0.4:
                    desc = f"{rng.choice(_PERSONS)} {rng.choice(_NORMAL_ACTIVITIES)} near {rng.choice(_NORMAL_ZONES).replace('_', ' ')}"
                    zone = rng.choice(_NORMAL_ZONES)
                elif r < 0.7:
                    desc = f"{rng.choice(_VEHICLES)} {rng.choice(['parked', 'driving', 'entering'])} at {rng.choice(_NORMAL_ZONES).replace('_', ' ')}"
                    zone = rng.choice(_NORMAL_ZONES)
                else:
                    desc = "No significant activity detected, area clear"
                    zone = rng.choice(_NORMAL_ZONES)

        altitude = rng.uniform(25.0, 45.0) if i not in injected else 30.0
        battery = max(5.0, 100.0 - i * 100.0 / (num_frames + 1))

        frames.append(RawFrame(
            frame_id=i + 1,
            timestamp=ts,
            description=desc,
            zone=zone,
            altitude_m=round(altitude, 1),
            battery_pct=round(battery, 1),
        ))

    return ScenarioData(
        name=f"synthetic_{num_frames}",
        description=f"Synthetic scenario with {num_frames} frames (seed={seed})",
        frames=frames,
    )


def scenario_stream(scenario: ScenarioData) -> Iterator[RawFrame]:
    """Yield frames from a scenario one at a time."""
    for frame in scenario.frames:
        yield frame
