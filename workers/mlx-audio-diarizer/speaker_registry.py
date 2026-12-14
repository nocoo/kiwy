from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Sequence


@dataclass(frozen=True)
class SpeakerMergeEvent:
    from_speaker: str
    into_speaker: str
    similarity: float


def _to_float_list(vec: Sequence[float]) -> list[float]:
    return [float(x) for x in vec]


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _l2_normalize(vec: Sequence[float]) -> list[float] | None:
    arr = _to_float_list(vec)
    if not arr:
        return None
    norm = math.sqrt(sum(x * x for x in arr))
    if norm <= 1e-8 or not math.isfinite(norm):
        return None
    return [x / norm for x in arr]


@dataclass
class _SpeakerRecord:
    global_id: str
    order: int
    prototypes: list[list[float]] = field(default_factory=list)
    frame_count: int = 0

    @property
    def mean_embedding(self) -> list[float]:
        if not self.prototypes:
            return [0.0]
        dim = len(self.prototypes[0])
        count = float(len(self.prototypes))
        mean = [sum(p[i] for p in self.prototypes) / count for i in range(dim)]
        normed = _l2_normalize(mean)
        return normed if normed is not None else mean


class GlobalSpeakerRegistry:
    """Maps ephemeral local diarization slot IDs to stable session-long speaker labels.

    Respects Nemotron's active neural slot separation within a single streaming window:
    - Active slots mapped inside the same window are only merged at very high raw +
      session-centered similarity (>= 2 speakers established), preventing anisotropic
      Conformer encoder embeddings from collapsing distinct speakers into one label.
    - After a local state reset (45-min recycle), unmapped global speakers are
      re-associated using standard dual raw + centered cosine matching.
    """

    def __init__(
        self,
        prefix: str = "speaker",
        raw_threshold: float = 0.89,
        single_speaker_raw_threshold: float = 0.92,
        centered_threshold: float = 0.35,
        in_window_raw_threshold: float = 0.965,
        in_window_centered_threshold: float = 0.72,
        min_frames: int = 12,
        max_prototypes: int = 4,
    ) -> None:
        self.prefix = prefix
        self.raw_threshold = raw_threshold
        self.single_speaker_raw_threshold = single_speaker_raw_threshold
        self.centered_threshold = centered_threshold
        self.in_window_raw_threshold = in_window_raw_threshold
        self.in_window_centered_threshold = in_window_centered_threshold
        self.min_frames = min_frames
        self.max_prototypes = max(1, max_prototypes)
        self._next_seq = 1
        self._local_to_global: dict[int, str] = {}
        self._records: dict[str, _SpeakerRecord] = {}
        self._provisional_ids: set[str] = set()

    def resolve_local(self, local_id: int) -> str:
        existing = self._local_to_global.get(local_id)
        if existing is not None:
            return existing
        global_id = f"{self.prefix}-{self._next_seq}"
        order = self._next_seq
        self._next_seq += 1
        self._local_to_global[local_id] = global_id
        self._records[global_id] = _SpeakerRecord(global_id=global_id, order=order)
        self._provisional_ids.add(global_id)
        return global_id

    def reset_local_map(self) -> None:
        self._local_to_global.clear()

    def global_speaker_ids(self) -> list[str]:
        return [r.global_id for r in sorted(self._records.values(), key=lambda r: r.order)]

    def _best_match(
        self,
        emb: list[float],
        exclude_global_id: str | None = None,
        only_earlier_than_order: int | None = None,
    ) -> tuple[_SpeakerRecord | None, float]:
        populated = [
            rec
            for rec in self._records.values()
            if rec.prototypes
            and rec.global_id != exclude_global_id
            and (only_earlier_than_order is None or rec.order < only_earlier_than_order)
        ]
        if not populated:
            return None, -1.0

        active_global_ids = set(self._local_to_global.values())
        all_populated = [rec for rec in self._records.values() if rec.prototypes]
        use_centered = len(all_populated) >= 2
        session_mean: list[float] | None = None
        if use_centered:
            means = [rec.mean_embedding for rec in all_populated]
            dim = len(means[0])
            cnt = float(len(means))
            session_mean = [sum(m[i] for m in means) / cnt for i in range(dim)]

        best_rec: _SpeakerRecord | None = None
        best_score = -1.0
        for rec in populated:
            is_active_in_window = rec.global_id in active_global_ids
            raw_cos = max(_dot(emb, proto) for proto in rec.prototypes)
            if not use_centered:
                if is_active_in_window:
                    continue
                if raw_cos >= self.single_speaker_raw_threshold and raw_cos > best_score:
                    best_rec = rec
                    best_score = raw_cos
                continue

            assert session_mean is not None
            c_emb = _l2_normalize([e - m for e, m in zip(emb, session_mean)])
            if c_emb is None:
                continue

            centered_cos = -1.0
            for proto in rec.prototypes:
                c_proto = _l2_normalize([p - m for p, m in zip(proto, session_mean)])
                if c_proto is None:
                    continue
                score = _dot(c_emb, c_proto)
                if score > centered_cos:
                    centered_cos = score

            req_raw = self.in_window_raw_threshold if is_active_in_window else self.raw_threshold
            req_centered = (
                self.in_window_centered_threshold
                if is_active_in_window
                else self.centered_threshold
            )
            if raw_cos >= req_raw and centered_cos >= req_centered:
                if raw_cos > best_score:
                    best_rec = rec
                    best_score = raw_cos

        return best_rec, best_score

    def _update_record_prototypes(
        self, rec: _SpeakerRecord, emb: list[float], frames_count: int
    ) -> None:
        if not rec.prototypes:
            rec.prototypes.append(list(emb))
        else:
            sims = [_dot(emb, p) for p in rec.prototypes]
            best_idx = max(range(len(sims)), key=lambda i: sims[i])
            if sims[best_idx] < 0.965 and len(rec.prototypes) < self.max_prototypes:
                rec.prototypes.append(list(emb))
            else:
                blended = [
                    0.96 * p + 0.04 * e for p, e in zip(rec.prototypes[best_idx], emb)
                ]
                normed = _l2_normalize(blended)
                if normed is not None:
                    rec.prototypes[best_idx] = normed
        rec.frame_count += frames_count

    def observe_local_speaker(
        self,
        local_id: int,
        embedding: Sequence[float],
        frames_count: int,
    ) -> tuple[str, SpeakerMergeEvent | None]:
        emb = _l2_normalize(embedding)
        if emb is None or frames_count < self.min_frames:
            return self.resolve_local(local_id), None

        current_id = self._local_to_global.get(local_id)
        if current_id is None:
            matched, _ = self._best_match(emb)
            if matched is not None:
                self._local_to_global[local_id] = matched.global_id
                self._update_record_prototypes(matched, emb, frames_count)
                return matched.global_id, None
            new_id = self.resolve_local(local_id)
            self._provisional_ids.discard(new_id)
            self._update_record_prototypes(self._records[new_id], emb, frames_count)
            return new_id, None

        current_rec = self._records[current_id]
        matched, sim = self._best_match(
            emb,
            exclude_global_id=current_id,
            only_earlier_than_order=current_rec.order,
        )
        if matched is not None:
            for lid, gid in list(self._local_to_global.items()):
                if gid == current_id:
                    self._local_to_global[lid] = matched.global_id
            self._update_record_prototypes(matched, emb, frames_count)
            self._records.pop(current_id, None)
            self._provisional_ids.discard(current_id)
            return matched.global_id, SpeakerMergeEvent(
                from_speaker=current_id,
                into_speaker=matched.global_id,
                similarity=round(sim, 4),
            )
        self._provisional_ids.discard(current_id)

        self._update_record_prototypes(current_rec, emb, frames_count)
        return current_id, None
