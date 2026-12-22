from __future__ import annotations

from dataclasses import dataclass, field
import math
import os
from pathlib import Path
from typing import Callable, Iterable, Optional, Sequence

DEFAULT_ECAPA_SAMPLE_RATE = 16000
DEFAULT_MIN_EXCERPT_SAMPLES = 24_000  # 1.5s at 16 kHz
DEFAULT_MAX_EXCERPT_SAMPLES = 48_000  # 3.0s at 16 kHz
DEFAULT_SIM_THRESHOLD = 0.62
DEFAULT_MARGIN_THRESHOLD = 0.08
DEFAULT_NEW_VOICE_MAX_SIM = 0.56
DEFAULT_MAX_PROTOTYPES = 4

EmbedFn = Callable[[Sequence[float], int], Optional[Sequence[float]]]


def _l2_normalize(vec: Sequence[float]) -> list[float] | None:
    arr = [float(x) for x in vec]
    if not arr:
        return None
    sq_sum = 0.0
    for x in arr:
        if not math.isfinite(x):
            return None
        sq_sum += x * x
    norm = math.sqrt(sq_sum)
    if norm <= 1e-8 or not math.isfinite(norm):
        return None
    return [x / norm for x in arr]


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _resolve_local_ecapa_checkpoint(ecapa_weight_dir: str | None = None) -> Path | None:
    candidates: list[Path] = []
    if ecapa_weight_dir and ecapa_weight_dir.strip():
        candidates.append(Path(ecapa_weight_dir.strip()).expanduser())
    env_dir = os.environ.get("KIWY_ECAPA_WEIGHT_DIR", "").strip()
    if env_dir:
        candidates.append(Path(env_dir).expanduser())

    kiwy_home = Path(os.environ.get("KIWY_HOME", str(Path.home() / ".kiwy"))).expanduser()
    snapshots = kiwy_home / "weights" / "snapshots"
    for slug in (
        "ecapa-voxceleb-mlx",
        "mlx-ecapa-tdnn-voxceleb",
        "speechbrain-ecapa-voxceleb-20m-mlx",
    ):
        candidates.append(snapshots / slug)

    for cand in candidates:
        if cand.is_file() and cand.suffix == ".safetensors":
            return cand
        if cand.is_dir():
            direct = cand / "model.safetensors"
            if direct.is_file():
                return direct
            # Support HF snapshot layout (<dir>/<rev>/model.safetensors)
            for child in sorted(cand.iterdir()):
                if child.is_dir() and (child / "model.safetensors").is_file():
                    return child / "model.safetensors"
    return None


def load_ecapa_embed_fn(ecapa_weight_dir: str | None = None) -> EmbedFn | None:
    """Load local Kiwy-managed ECAPA-TDNN weights without ever initiating network downloads."""
    ckpt = _resolve_local_ecapa_checkpoint(ecapa_weight_dir)
    if ckpt is None:
        return None
    try:
        from mlx_audio.codec.models.ecapa_tdnn.speaker import (  # type: ignore[import-not-found]
            EcapaSpeakerEmbeddingExtractor,
        )
    except Exception:
        return None

    extractor = EcapaSpeakerEmbeddingExtractor.from_pretrained(ckpt)

    def _encode(audio: Sequence[float], sample_rate: int) -> list[float] | None:
        if sample_rate != extractor.sample_rate or len(audio) < 1600:
            return None
        try:
            emb = extractor.encode(audio, sample_rate=sample_rate)
            return [float(x) for x in emb.tolist()]
        except Exception:
            return None

    return _encode


@dataclass
class _VoiceCentroid:
    voice_id: str
    order: int
    prototypes: list[list[float]] = field(default_factory=list)
    contributions: list[tuple[str, list[float]]] = field(default_factory=list)
    excerpt_count: int = 0


class VoiceVerifier:
    """Session-scoped ECAPA-TDNN voice verifier shared across realtime WS and batch file paths.

    Properties:
    - Runs are immutable epoch-scoped Nemotron slot IDs (`e0:s0`, `e1:s2`, ...).
    - Never mints unverified sequential voice IDs when ECAPA weights are missing or ambiguous.
    - Enforces symmetric cannot-link constraints between runs observed speaking simultaneously,
      revoking conflicting assignments and quarantining polluted prototype contributions.
    - Requires both similarity >= sim_threshold and runner-up margin >= margin_threshold across
      all voices (including blocked competitors) to match.
    - Never trains centroids on ambiguous, simultaneous, or quarantined speech.
    """

    def __init__(
        self,
        prefix: str = "speaker",
        *,
        embed_fn: EmbedFn | None = None,
        sim_threshold: float = DEFAULT_SIM_THRESHOLD,
        margin_threshold: float = DEFAULT_MARGIN_THRESHOLD,
        new_voice_max_sim: float = DEFAULT_NEW_VOICE_MAX_SIM,
        min_excerpt_samples: int = DEFAULT_MIN_EXCERPT_SAMPLES,
        max_excerpt_samples: int = DEFAULT_MAX_EXCERPT_SAMPLES,
        max_prototypes: int = DEFAULT_MAX_PROTOTYPES,
    ) -> None:
        self.prefix = prefix.strip() or "speaker"
        self._embed_fn = embed_fn
        self.sim_threshold = sim_threshold
        self.margin_threshold = margin_threshold
        self.new_voice_max_sim = min(new_voice_max_sim, sim_threshold)
        self.min_excerpt_samples = max(1600, int(min_excerpt_samples))
        self.max_excerpt_samples = max(self.min_excerpt_samples, int(max_excerpt_samples))
        self.max_prototypes = max(1, int(max_prototypes))

        self._next_seq = 1
        self._voices: dict[str, _VoiceCentroid] = {}
        self._run_to_voice: dict[str, str | None] = {}
        self._cannot_link: dict[str, set[str]] = {}
        self._quarantined_runs: set[str] = set()

    @property
    def has_verifier(self) -> bool:
        return self._embed_fn is not None

    def reset(self) -> None:
        self._next_seq = 1
        self._voices.clear()
        self._run_to_voice.clear()
        self._cannot_link.clear()
        self._quarantined_runs.clear()

    def _rebuild_prototypes(self, rec: _VoiceCentroid) -> None:
        rec.prototypes = []
        rec.excerpt_count = 0
        for _, emb in rec.contributions:
            if not rec.prototypes:
                rec.prototypes.append(list(emb))
            else:
                sims = [_dot(emb, p) for p in rec.prototypes]
                best_idx = max(range(len(sims)), key=lambda i: sims[i])
                if sims[best_idx] < 0.92 and len(rec.prototypes) < self.max_prototypes:
                    rec.prototypes.append(list(emb))
                else:
                    blended = [0.85 * p + 0.15 * e for p, e in zip(rec.prototypes[best_idx], emb)]
                    normed = _l2_normalize(blended)
                    if normed is not None:
                        rec.prototypes[best_idx] = normed
            rec.excerpt_count += 1

    def _quarantine_run_from_voice(self, run: str, voice_id: str) -> None:
        self._quarantined_runs.add(run)
        rec = self._voices.get(voice_id)
        if rec is None:
            return
        remaining = [(r, emb) for r, emb in rec.contributions if r != run]
        if len(remaining) != len(rec.contributions):
            rec.contributions = remaining
            self._rebuild_prototypes(rec)
            if not rec.prototypes:
                del self._voices[voice_id]

    def record_simultaneous(self, runs: Iterable[str]) -> list[str]:
        distinct = sorted({r for r in runs if r})
        if len(distinct) < 2:
            return []
        # Snapshot non-null voice groups BEFORE mutating so 3+ way conflicts revoke every member deterministically
        by_voice: dict[str, list[str]] = {}
        for r in distinct:
            v = self._run_to_voice.get(r)
            if v is not None:
                by_voice.setdefault(v, []).append(r)

        for i, r1 in enumerate(distinct):
            s1 = self._cannot_link.setdefault(r1, set())
            for r2 in distinct[i + 1 :]:
                s1.add(r2)
                self._cannot_link.setdefault(r2, set()).add(r1)

        revoked: set[str] = set()
        for voice_id, members in by_voice.items():
            if len(members) < 2:
                continue
            for r in members:
                self._run_to_voice[r] = None
                self._quarantine_run_from_voice(r, voice_id)
                revoked.add(r)
        return sorted(revoked)

    def assignment_for(self, run: str) -> str | None:
        return self._run_to_voice.get(run)

    def voice_ids(self) -> list[str]:
        return [v.voice_id for v in sorted(self._voices.values(), key=lambda x: x.order)]

    def _disallowed_voices(self, run: str) -> set[str]:
        blocked: set[str] = set()
        for peer in self._cannot_link.get(run, ()):
            v = self._run_to_voice.get(peer)
            if v is not None:
                blocked.add(v)
        return blocked

    def _score_voice(self, emb: list[float], rec: _VoiceCentroid) -> float:
        return max(_dot(emb, proto) for proto in rec.prototypes)

    def _record_contribution(self, rec: _VoiceCentroid, run: str, emb: list[float]) -> None:
        if run in self._quarantined_runs:
            return
        rec.contributions.append((run, list(emb)))
        # Cap total stored contributions per voice while keeping deterministic replay
        if len(rec.contributions) > 32:
            rec.contributions = rec.contributions[-32:]
        self._rebuild_prototypes(rec)

    def observe_clean_excerpt(
        self,
        run: str,
        audio_f32: Sequence[float],
        sample_rate: int = DEFAULT_ECAPA_SAMPLE_RATE,
    ) -> str | None:
        if not run:
            return None
        if self._embed_fn is None:
            self._run_to_voice.setdefault(run, None)
            return None
        if len(audio_f32) < self.min_excerpt_samples:
            self._run_to_voice.setdefault(run, None)
            return self._run_to_voice.get(run)

        excerpt = (
            audio_f32[-self.max_excerpt_samples :]
            if len(audio_f32) > self.max_excerpt_samples
            else audio_f32
        )
        raw_emb = self._embed_fn(excerpt, sample_rate)
        if raw_emb is None:
            self._run_to_voice.setdefault(run, None)
            return self._run_to_voice.get(run)
        emb = _l2_normalize(raw_emb)
        if emb is None:
            self._run_to_voice.setdefault(run, None)
            return self._run_to_voice.get(run)

        disallowed = self._disallowed_voices(run)
        existing_voice = self._run_to_voice.get(run)
        if existing_voice is not None:
            if existing_voice in disallowed or existing_voice not in self._voices:
                self._run_to_voice[run] = None
            else:
                own_rec = self._voices[existing_voice]
                own_sim = self._score_voice(emb, own_rec)
                other_max = max(
                    (
                        self._score_voice(emb, rec)
                        for vid, rec in self._voices.items()
                        if vid != existing_voice and rec.prototypes
                    ),
                    default=-1.0,
                )
                if own_sim >= self.sim_threshold and own_sim - other_max >= self.margin_threshold:
                    self._record_contribution(own_rec, run, emb)
                return existing_voice

        allowed_scores: list[tuple[float, _VoiceCentroid]] = []
        blocked_max_sim = -1.0
        overall_max_sim = -1.0
        active_voice_count = 0
        for vid, rec in self._voices.items():
            if not rec.prototypes:
                continue
            active_voice_count += 1
            sim = self._score_voice(emb, rec)
            if sim > overall_max_sim:
                overall_max_sim = sim
            if vid in disallowed:
                if sim > blocked_max_sim:
                    blocked_max_sim = sim
            else:
                allowed_scores.append((sim, rec))

        allowed_scores.sort(key=lambda pair: pair[0], reverse=True)
        best_sim, best_rec = allowed_scores[0] if allowed_scores else (-1.0, None)
        second_allowed_sim = allowed_scores[1][0] if len(allowed_scores) >= 2 else -1.0
        # Include BOTH other allowed voices and ALL blocked competitors in margin check
        best_competitor_sim = max(second_allowed_sim, blocked_max_sim)

        if blocked_max_sim >= self.sim_threshold and blocked_max_sim >= best_sim:
            self._run_to_voice[run] = None
            return None

        if best_rec is not None and best_sim >= self.sim_threshold:
            has_competitor = active_voice_count >= 2
            margin_ok = not has_competitor or (best_sim - best_competitor_sim) >= self.margin_threshold
            if margin_ok:
                self._run_to_voice[run] = best_rec.voice_id
                self._record_contribution(best_rec, run, emb)
                return best_rec.voice_id
            # Ambiguous match against a close allowed or blocked competitor -> abstain cleanly
            self._run_to_voice[run] = None
            return None

        # Novelty check respects both blocked competitors and quarantine policy:
        # quarantined runs may never seed a new shared centroid prototype.
        if (
            run not in self._quarantined_runs
            and (active_voice_count == 0 or overall_max_sim < self.new_voice_max_sim)
        ):
            voice_id = f"{self.prefix}-{self._next_seq}"
            order = self._next_seq
            self._next_seq += 1
            rec = _VoiceCentroid(
                voice_id=voice_id,
                order=order,
                prototypes=[list(emb)],
                contributions=[(run, list(emb))],
                excerpt_count=1,
            )
            self._voices[voice_id] = rec
            self._run_to_voice[run] = voice_id
            return voice_id

        # Gray-zone similarity [new_voice_max_sim, sim_threshold) -> abstain without minting duplicate
        self._run_to_voice[run] = None
        return None
