"""
Base analyzer interface.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

from drone_agent.models import DetectedObject, FrameRecord


class BaseAnalyzer(ABC):
    """Abstract base for frame analyzers."""

    @abstractmethod
    def analyze(self, frame: FrameRecord) -> list[DetectedObject]:
        """
        Analyze a frame's description and return detected objects.

        Parameters
        ----------
        frame : FrameRecord
            The ingested frame (description field populated).

        Returns
        -------
        list[DetectedObject]
            Detected objects with type, color, make/model, activity, attributes.
        """

    def analyze_batch(self, frames: list[FrameRecord]) -> list[FrameRecord]:
        """Analyze a batch of frames and populate their objects field."""
        for frame in frames:
            frame.objects = self.analyze(frame)
        return frames
