"""
Drone Security Analyst Agent - Data Models

Pydantic models and dataclasses for all core data structures.
"""
from __future__ import annotations

from datetime import datetime, time
from enum import Enum
from typing import Optional
from pydantic import BaseModel, Field, field_validator


class Severity(str, Enum):
    """Alert severity levels."""
    INFO = "INFO"
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    SAFETY = "SAFETY"


class ObjectType(str, Enum):
    """Detected object types."""
    PERSON = "person"
    VEHICLE = "vehicle"
    TRUCK = "truck"
    CAR = "car"
    VAN = "van"
    MOTORCYCLE = "motorcycle"
    BICYCLE = "bicycle"
    ANIMAL = "animal"
    PACKAGE = "package"
    UNKNOWN = "unknown"


class Activity(str, Enum):
    """Observed activities."""
    STANDING = "standing"
    WALKING = "walking"
    RUNNING = "running"
    LOITERING = "loitering"
    DRIVING = "driving"
    PARKED = "parked"
    ENTERING = "entering"
    EXITING = "exiting"
    CLIMBING = "climbing"
    UNKNOWN = "unknown"


class Telemetry(BaseModel):
    """Drone telemetry data for a single timestep."""
    timestamp: str = Field(..., description="HH:MM or ISO datetime string")
    zone: str = Field(default="unknown", description="Zone/location name")
    altitude_m: float = Field(default=30.0, ge=0.0, description="Drone altitude in meters")
    position_x: Optional[float] = Field(default=None, description="X coordinate or longitude")
    position_y: Optional[float] = Field(default=None, description="Y coordinate or latitude")
    battery_pct: Optional[float] = Field(default=None, ge=0.0, le=100.0, description="Battery percentage")

    @field_validator("timestamp")
    @classmethod
    def validate_timestamp(cls, v: str) -> str:
        """Normalize timestamp format."""
        v = v.strip()
        if len(v) == 5 and v[2] == ":":
            # Already HH:MM
            try:
                hour, minute = int(v[:2]), int(v[3:])
                if 0 <= hour <= 23 and 0 <= minute <= 59:
                    return v
            except ValueError:
                pass
        # Try ISO parse
        try:
            dt = datetime.fromisoformat(v)
            return dt.strftime("%H:%M")
        except ValueError:
            return "00:00"  # graceful fallback for malformed timestamps


class DetectedObject(BaseModel):
    """An object detected within a video frame."""
    type: ObjectType = Field(default=ObjectType.UNKNOWN)
    color: Optional[str] = Field(default=None, description="Color description e.g. 'blue', 'dark'")
    make_model: Optional[str] = Field(default=None, description="Vehicle make/model e.g. 'Ford F150'")
    attributes: list[str] = Field(default_factory=list, description="Additional descriptors")
    activity: Activity = Field(default=Activity.UNKNOWN)
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)

    @property
    def display_name(self) -> str:
        """Human-readable object label."""
        parts = []
        if self.color:
            parts.append(self.color.capitalize())
        if self.make_model:
            parts.append(self.make_model)
        elif self.type != ObjectType.UNKNOWN:
            parts.append(self.type.value.capitalize())
        else:
            parts.append("Unknown object")
        return " ".join(parts)


class FrameRecord(BaseModel):
    """A processed video frame with telemetry and detected objects."""
    frame_id: int = Field(..., description="Unique frame identifier")
    timestamp: str = Field(..., description="HH:MM timestamp")
    zone: str = Field(default="unknown")
    altitude_m: float = Field(default=30.0)
    position_x: Optional[float] = None
    position_y: Optional[float] = None
    battery_pct: Optional[float] = None
    description: str = Field(default="", description="Raw frame text description")
    objects: list[DetectedObject] = Field(default_factory=list)
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)
    image_path: Optional[str] = Field(default=None, description="Path to real image frame if available")

    @property
    def time_obj(self) -> time:
        """Return time object for comparison."""
        try:
            h, m = map(int, self.timestamp.split(":"))
            return time(h, m)
        except (ValueError, AttributeError):
            return time(0, 0)

    @property
    def is_night(self) -> bool:
        """Rough night check: 22:00-06:00."""
        h = self.time_obj.hour
        return h >= 22 or h < 6


class Track(BaseModel):
    """Persistent identity track for an object across frames."""
    track_id: str = Field(..., description="Unique track identifier e.g. 'person_0', 'truck_1'")
    object_type: ObjectType
    color: Optional[str] = None
    make_model: Optional[str] = None
    attributes: list[str] = Field(default_factory=list)
    first_seen: str = Field(...)
    last_seen: str = Field(...)
    visit_count: int = Field(default=1, description="Number of distinct visits today")
    zone_history: list[str] = Field(default_factory=list)
    frame_ids: list[int] = Field(default_factory=list)
    consecutive_zone_frames: dict[str, int] = Field(
        default_factory=dict,
        description="Consecutive frame count per zone for loitering detection"
    )
    loitering_alerted: bool = Field(default=False)

    @property
    def current_zone(self) -> str:
        return self.zone_history[-1] if self.zone_history else "unknown"

    @property
    def display_name(self) -> str:
        parts = []
        if self.color:
            parts.append(self.color.capitalize())
        if self.make_model:
            parts.append(self.make_model)
        elif self.object_type != ObjectType.UNKNOWN:
            parts.append(self.object_type.value.capitalize())
        else:
            parts.append("Unknown object")
        return " ".join(parts)


class Event(BaseModel):
    """A logged security/activity event."""
    event_id: int = Field(default=0)
    frame_id: int
    timestamp: str
    zone: str
    description: str
    objects: list[DetectedObject] = Field(default_factory=list)
    track_ids: list[str] = Field(default_factory=list)
    visit_counts: dict[str, int] = Field(default_factory=dict)
    log_message: str = Field(default="")


class Alert(BaseModel):
    """A security alert."""
    alert_id: int = Field(default=0)
    rule_id: str
    severity: Severity
    timestamp: str
    zone: str
    message: str
    frame_ids: list[int] = Field(default_factory=list)
    track_id: Optional[str] = None
    recommendation: str = Field(default="")

    def formatted(self) -> str:
        """Return colored alert string."""
        return f"[{self.severity.value}] {self.message}"


class RawFrame(BaseModel):
    """Raw input frame before processing."""
    frame_id: int
    timestamp: str
    description: str
    zone: Optional[str] = None
    altitude_m: Optional[float] = None
    battery_pct: Optional[float] = None
    position_x: Optional[float] = None
    position_y: Optional[float] = None
    image_path: Optional[str] = None


class ScenarioData(BaseModel):
    """Full scenario input data."""
    name: str
    description: str = ""
    frames: list[RawFrame]
