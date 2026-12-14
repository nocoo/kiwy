from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class DiarizedSegment:
    start_ms: int
    end_ms: int
    local_speaker: int
    global_speaker: str
    overlap: bool = False


class DiarizationTurnTracker:
    """Converts streaming diarization segments into debounced speaker_active and speaker_change events."""

    def __init__(self, min_switch_ms: int = 450) -> None:
        self.min_switch_ms = max(100, min_switch_ms)
        self.active_speaker: str | None = None
        self._pending_speaker: str | None = None
        self._pending_ms: int = 0
        self._pending_start_ms: int = 0

    def remap_speaker(self, from_speaker: str, into_speaker: str) -> None:
        if self.active_speaker == from_speaker:
            self.active_speaker = into_speaker
        if self._pending_speaker == from_speaker:
            self._pending_speaker = into_speaker

    def ingest(self, segments: list[DiarizedSegment]) -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = []
        ordered = sorted(segments, key=lambda s: (s.start_ms, s.end_ms))

        for seg in ordered:
            dur_ms = max(0, seg.end_ms - seg.start_ms)
            if dur_ms <= 0:
                continue

            events.append(
                {
                    "type": "diar_segment",
                    "startMs": seg.start_ms,
                    "endMs": seg.end_ms,
                    "localSpeaker": seg.local_speaker,
                    "globalSpeaker": seg.global_speaker,
                    "overlap": seg.overlap,
                }
            )

            if self.active_speaker is None:
                self.active_speaker = seg.global_speaker
                self._pending_speaker = None
                self._pending_ms = 0
                events.append(
                    {
                        "type": "speaker_active",
                        "atMs": seg.end_ms,
                        "localSpeaker": seg.local_speaker,
                        "globalSpeaker": seg.global_speaker,
                        "overlap": seg.overlap,
                    }
                )
                continue

            if seg.global_speaker == self.active_speaker:
                self._pending_speaker = None
                self._pending_ms = 0
                events.append(
                    {
                        "type": "speaker_active",
                        "atMs": seg.end_ms,
                        "localSpeaker": seg.local_speaker,
                        "globalSpeaker": seg.global_speaker,
                        "overlap": seg.overlap,
                    }
                )
                continue

            if seg.overlap:
                continue

            if self._pending_speaker == seg.global_speaker:
                self._pending_ms += dur_ms
            else:
                self._pending_speaker = seg.global_speaker
                self._pending_ms = dur_ms
                self._pending_start_ms = seg.start_ms

            if self._pending_ms >= self.min_switch_ms:
                prev_speaker = self.active_speaker
                self.active_speaker = seg.global_speaker
                switch_at = self._pending_start_ms
                self._pending_speaker = None
                self._pending_ms = 0
                events.append(
                    {
                        "type": "speaker_change",
                        "atMs": switch_at,
                        "fromSpeaker": prev_speaker,
                        "toSpeaker": self.active_speaker,
                    }
                )
                events.append(
                    {
                        "type": "speaker_active",
                        "atMs": seg.end_ms,
                        "localSpeaker": seg.local_speaker,
                        "globalSpeaker": self.active_speaker,
                        "overlap": seg.overlap,
                    }
                )

        return events
