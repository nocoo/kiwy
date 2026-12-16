from __future__ import annotations

import ast
import asyncio
import importlib.util
import io
import sys
import threading
import unittest
from unittest import mock
import wave
from pathlib import Path
from types import ModuleType, SimpleNamespace

WORKERS_ROOT = Path(__file__).resolve().parent.parent


def load_worker_module(folder: str):
    path = WORKERS_ROOT / folder / "worker.py"
    name = f"kiwy_worker_{folder.replace('-', '_')}"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class StandardizedWorkersTest(unittest.TestCase):
    def test_mlx_whisper_worker_contract(self) -> None:
        mod = load_worker_module("mlx-whisper")
        args = mod.build_arg_parser().parse_args(
            ["--port", "18180", "--weight-dir", "/tmp/w", "--model-id", "whisper-large-v3-turbo"]
        )
        self.assertEqual(args.host, "127.0.0.1")
        self.assertEqual(args.port, 18180)
        self.assertIsNone(mod.normalize_whisper_language("zh-en"))
        self.assertEqual(mod.normalize_whisper_language("zh-CN"), "zh")

        state = mod.WorkerState(weight_dir="/tmp/w", model_id="whisper-large-v3-turbo")
        self.assertEqual(state.health_payload()["loadedModels"], [])

        def fake_transcribe(_audio: str, **kwargs):
            self.assertEqual(kwargs["language"], "zh")
            self.assertEqual(kwargs["initial_prompt"], "Kiwy")
            return {
                "text": "你好 Kiwy",
                "language": "zh",
                "segments": [
                    {
                        "end": 1.2,
                        "words": [{"word": "你好", "start": 0.1, "end": 0.5}],
                    }
                ],
            }

        payload, decode_ms = mod.transcribe_file(
            state,
            "/tmp/fake.wav",
            language="zh-CN",
            prompt="Kiwy",
            backend_fn=fake_transcribe,
        )
        self.assertEqual(payload["text"], "你好 Kiwy")
        self.assertEqual(len(payload["words"]), 1)
        self.assertGreaterEqual(decode_ms, 0.0)
        self.assertEqual(state.health_payload()["loadedModels"], ["whisper-large-v3-turbo"])

        state.unload()
        self.assertEqual(state.health_payload()["loadedModels"], [])

    def test_mlx_audio_stt_cohere_and_qwen_contract(self) -> None:
        mod = load_worker_module("mlx-audio-stt")
        self.assertIsNone(mod.normalize_stt_language("multi"))
        self.assertEqual(mod.normalize_stt_language("en-US"), "en")

        calls: list[bool] = []

        class FakeCohereModel:
            def generate(self, _audio: str, *, word_timestamps: bool = True, **kwargs):
                calls.append(word_timestamps)
                self.assert_no_prompt = "system_prompt" not in kwargs
                if word_timestamps:
                    raise RuntimeError("short clip alignment failed")
                return {"text": "short clip ok", "words": []}

        state = mod.MlxAudioSttState(
            weight_dir="/tmp/cohere",
            model_id="cohere-transcribe-2.0",
            family="cohere-transcribe",
        )
        payload, _ = mod.transcribe_audio(
            state,
            "/tmp/a.wav",
            language="zh-en",
            prompt="ignored",
            loader_fn=lambda _d: FakeCohereModel(),
        )
        self.assertEqual(calls, [True, False])
        self.assertEqual(payload["text"], "short clip ok")
        state.unload()
        self.assertEqual(state.loaded_models, {})

    def test_fish_drama_worker_pin_and_native_44100_wav(self) -> None:
        pyproject = (WORKERS_ROOT / "fish-drama" / "pyproject.toml").read_text(encoding="utf-8")
        self.assertIn("mlx-audio==0.6.3", pyproject)

        mod = load_worker_module("fish-drama")
        state = mod.FishDramaState(weight_dir="/tmp/fish", model_id="fish-drama-3")

        seen_seeds: list[int] = []
        seen_kwargs: list[dict] = []

        class FakeFishModel:
            def generate(self, **kwargs):
                seen_kwargs.append(dict(kwargs))
                assert kwargs["ref_audio"] == "/tmp/ref.wav"
                assert kwargs["ref_text"] == "参考文本"
                yield SimpleNamespace(audio=[0.0, 0.5, -0.5, 0.0], sample_rate=44100, token_count=48)

        res = mod.synthesize_speech(
            state,
            {
                "input": "测试合成",
                "reference_audio_path": "/tmp/ref.wav",
                "reference_text": "参考文本",
                "speed": 1.0,
                "seed": 42,
                "max_tokens": 512,
            },
            loader_fn=lambda _d: FakeFishModel(),
            seed_fn=lambda s: seen_seeds.append(s),
        )
        self.assertGreaterEqual(res.decode_ms, 0.0)
        self.assertEqual(seen_seeds, [42])
        self.assertEqual(seen_kwargs[0]["max_tokens"], 512)
        self.assertFalse(res.hit_max_tokens)
        self.assertEqual(res.generated_frames, 48)
        with wave.open(io.BytesIO(res.wav_bytes), "rb") as wf:
            self.assertEqual(wf.getframerate(), 44100)
            self.assertEqual(wf.getnchannels(), 1)
            self.assertEqual(wf.getnframes(), 4)

        # Explicit chunks mode: overrides drama3.split_text, tracks hit_max_tokens across chunks, restores on exit & error
        state.unload()
        original_split_calls: list[str] = []

        def orig_split(text: str):
            original_split_calls.append(text)
            return ["fallback"]

        fake_drama3 = SimpleNamespace(split_text=orig_split)

        class MultiChunkModel:
            def generate(self, **kwargs):
                assert "max_tokens" not in kwargs or kwargs["max_tokens"] == 300
                resolved = fake_drama3.split_text(kwargs["text"])
                assert resolved == ["第一段内容。", "第二段内容。"]
                # Verify non-matching text delegates to original_split_text
                assert fake_drama3.split_text("other text") == ["fallback"]
                yield SimpleNamespace(audio=[0.1, 0.2], sample_rate=44100, token_count=120)
                yield SimpleNamespace(audio=[0.3, 0.4], sample_rate=44100, token_count=300)

        chunk_res = mod.synthesize_speech(
            state,
            {
                "chunks": ["第一段内容。", "第二段内容。"],
                "max_tokens": 300,
                "seed": 7,
            },
            loader_fn=lambda _d: MultiChunkModel(),
            seed_fn=lambda s: seen_seeds.append(s),
            drama3_module=fake_drama3,
        )
        self.assertIs(fake_drama3.split_text, orig_split)
        self.assertEqual(original_split_calls, ["other text"])
        self.assertTrue(chunk_res.hit_max_tokens)
        self.assertEqual(chunk_res.generated_frames, 420)
        self.assertEqual(seen_seeds, [42, 7])

        # Verify split_text is restored even when model.generate raises
        class FailingModel:
            def generate(self, **kwargs):
                raise RuntimeError("boom")

        state.unload()
        with self.assertRaises(RuntimeError):
            mod.synthesize_speech(
                state,
                {"chunks": ["第一段", "第二段"]},
                loader_fn=lambda _d: FailingModel(),
                drama3_module=fake_drama3,
            )
        self.assertIs(fake_drama3.split_text, orig_split)

        # Speakable-character & parameter guards
        for bad_payload in (
            {"input": ""},
            {"input": "   。！？…  "},
            {"chunks": []},
            {"chunks": ["有效文本", "。"]},
            {"input": "ok", "seed": True},
            {"input": "ok", "max_tokens": 0},
            {"input": "ok", "max_tokens": -5},
        ):
            with self.assertRaises(ValueError):
                mod.validate_speech_payload(bad_payload)

        state.unload()
        self.assertEqual(state.health_payload()["vramMb"], 0.0)

    def test_mlx_audio_tts_worker_contract(self) -> None:
        pyproject = (WORKERS_ROOT / "mlx-audio-tts" / "pyproject.toml").read_text(encoding="utf-8")
        self.assertIn("mlx-audio==0.6.3", pyproject)

        mod = load_worker_module("mlx-audio-tts")
        state = mod.MlxAudioTtsState(weight_dir="/tmp/s2-pro", model_id="fish-s2-pro")

        class FakeTtsModel:
            sample_rate = 44100

            def generate(self, **kwargs):
                assert kwargs["voice"] == "lizheng"
                assert kwargs["ref_audio"] == ["loaded", "/tmp/ref.wav", 44100]
                assert kwargs["ref_text"] == "参考音频文本"
                assert kwargs["instruct"] == "warm"
                yield SimpleNamespace(audio=[0.1, -0.1, 0.2, 0.0], sample_rate=44100)

        wav_bytes, decode_ms = mod.synthesize_tts(
            state,
            {
                "input": "Hello S2 Pro",
                "voice": "lizheng",
                "reference_audio_path": "/tmp/ref.wav",
                "reference_text": "参考音频文本",
                "instructions": "warm",
                "speed": 1.0,
            },
            loader_fn=lambda _d: FakeTtsModel(),
            audio_loader_fn=lambda p, sr: ["loaded", p, sr],
        )
        self.assertGreaterEqual(decode_ms, 0.0)
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            self.assertEqual(wf.getframerate(), 44100)
            self.assertEqual(wf.getnframes(), 4)
        self.assertEqual(state.health_payload()["loadedModels"], ["fish-s2-pro"])
        state.unload()
        self.assertIsNone(state.model_obj)
        self.assertEqual(state.health_payload()["vramMb"], 0.0)

    def test_mlx_audio_aligner_units_text_diagnostics_and_guards(self) -> None:
        mod = load_worker_module("mlx-audio-aligner")
        args = mod.build_arg_parser().parse_args(
            [
                "--port",
                "18184",
                "--weight-dir",
                "/tmp/aligner",
                "--model-id",
                "qwen3-forced-aligner-0.6b",
            ]
        )
        self.assertEqual(args.host, "127.0.0.1")
        self.assertEqual(args.port, 18184)
        self.assertEqual(args.max_duration_sec, 300.0)

        self.assertEqual(mod.normalize_align_language("zh-CN"), "chinese")
        self.assertEqual(mod.normalize_align_language("yue"), "chinese")
        self.assertEqual(mod.normalize_align_language("ja-JP"), "japanese")
        self.assertEqual(mod.normalize_align_language("ko"), "korean")
        self.assertIsNone(mod.normalize_align_language("auto"))

        class FakeProcessor:
            def __init__(self) -> None:
                self.encode_called = False

            def encode_timestamp(self, *_args, **_kwargs):
                self.encode_called = True
                raise AssertionError("units mode must bypass encode_timestamp")

            def tokenize_chinese_mixed(self, text: str) -> list[str]:
                tokens: list[str] = []
                buf: list[str] = []
                for ch in text:
                    if mod.is_cjk_char(ch):
                        if buf:
                            tokens.append("".join(buf))
                            buf = []
                        tokens.append(ch)
                    elif ch.isalnum() or ch == "'":
                        buf.append(ch)
                    else:
                        if buf:
                            tokens.append("".join(buf))
                            buf = []
                if buf:
                    tokens.append("".join(buf))
                return tokens

            def tokenize_space_lang(self, text: str) -> list[str]:
                return [w.strip(".,!?") for w in text.split() if w.strip(".,!?")]

            def tokenize_japanese(self, _text: str) -> list[str]:
                raise ImportError("nagisa missing")

            def tokenize_korean(self, _text: str) -> list[str]:
                raise ImportError("soynlp missing")

        proc = FakeProcessor()
        fake_aligner = SimpleNamespace(aligner_processor=proc, sample_rate=16000)
        wrapped_model = SimpleNamespace(_model=fake_aligner)
        state = mod.MlxAudioAlignerState(
            weight_dir="/tmp/aligner",
            model_id="qwen3-forced-aligner-0.6b",
        )
        self.assertEqual(state.health_payload()["loadedModels"], [])

        seen_templates: list[str] = []

        def fake_forward(_aligner, _samples, template: str):
            seen_templates.append(template)
            # 4 units -> 8 timestamp points; point index 4 is non-monotonic (repaired 960 -> 800)
            # and unit index 2 collapses to zero duration (800 -> 800)
            raw_ms = [160, 480, 480, 800, 960, 800, 880, 1200]
            fixed_ms = [160, 480, 480, 800, 800, 800, 880, 1200]
            return raw_ms, fixed_ms, 80

        payload, decode_ms = mod.align_audio(
            state,
            "/tmp/fake.wav",
            units_raw='["hello","speedo","世","界"]',
            language="ja",
            loader_fn=lambda _d: wrapped_model,
            audio_loader_fn=lambda _p: [0.0] * 32000,
            forward_fn=fake_forward,
            probe_duration_fn=lambda _p: 2.0,
        )
        self.assertFalse(proc.encode_called)
        self.assertGreaterEqual(decode_ms, 0.0)
        self.assertEqual(
            seen_templates[-1],
            "<|audio_start|><|audio_pad|><|audio_end|>hello<timestamp><timestamp>speedo<timestamp><timestamp>世<timestamp><timestamp>界<timestamp><timestamp>",
        )
        self.assertEqual(payload["task"], "align")
        self.assertEqual(payload["model"], "qwen3-forced-aligner-0.6b")
        self.assertEqual(payload["duration"], 2.0)
        self.assertEqual(payload["resolutionMs"], 80)
        self.assertEqual(payload["speechOnsetMs"], 160)
        self.assertEqual(payload["speechOffsetMs"], 1200)
        self.assertEqual([w["unit"] for w in payload["words"]], ["hello", "speedo", "世", "界"])
        self.assertEqual(
            payload["diagnostics"],
            {
                "unitCount": 4,
                "zeroDurationCount": 1,
                "clampedCount": 1,
                "monotonicRepaired": True,
                "healthScore": 0.75,
            },
        )
        self.assertEqual(state.health_payload()["loadedModels"], ["qwen3-forced-aligner-0.6b"])

        # Text mode: mixed zh/en auto-routes to tokenize_chinese_mixed
        text_payload, _ = mod.align_audio(
            state,
            "/tmp/fake.wav",
            text="hello 世界",
            loader_fn=lambda _d: wrapped_model,
            audio_loader_fn=lambda _p: [0.0] * 16000,
            forward_fn=lambda _a, _s, _t: ([80, 240, 240, 480, 480, 720], [80, 240, 240, 480, 480, 720], 80),
            probe_duration_fn=lambda _p: 1.0,
        )
        self.assertEqual([w["unit"] for w in text_payload["words"]], ["hello", "世", "界"])
        self.assertEqual(text_payload["diagnostics"]["healthScore"], 1.0)
        self.assertFalse(text_payload["diagnostics"]["monotonicRepaired"])

        # Text mode: Japanese/Korean missing optional deps -> clear 501 error (no crash)
        for lang_code in ("ja", "ko"):
            with self.assertRaises(mod.AlignerHttpError) as ctx:
                mod.align_audio(
                    state,
                    "/tmp/fake.wav",
                    text="テスト",
                    language=lang_code,
                    loader_fn=lambda _d: wrapped_model,
                    audio_loader_fn=lambda _p: [0.0] * 16000,
                    probe_duration_fn=lambda _p: 1.0,
                )
            self.assertEqual(ctx.exception.status_code, 501)
            self.assertEqual(ctx.exception.code, "tokenizer_dependency_missing")

        # >300s audio guard -> HTTP 400 audio_too_long with maxDurationSec: 300
        with self.assertRaises(mod.AlignerHttpError) as too_long_ctx:
            mod.align_audio(
                state,
                "/tmp/too_long.wav",
                units_raw='["hello"]',
                loader_fn=lambda _d: wrapped_model,
                probe_duration_fn=lambda _p: 305.5,
            )
        self.assertEqual(too_long_ctx.exception.status_code, 400)
        self.assertEqual(too_long_ctx.exception.code, "audio_too_long")
        self.assertEqual(too_long_ctx.exception.extra["maxDurationSec"], 300)

        # Invalid units rejected cleanly
        with self.assertRaises(mod.AlignerHttpError) as bad_units_ctx:
            mod.parse_units_json('["ok", "<timestamp>"]')
        self.assertEqual(bad_units_ctx.exception.status_code, 400)
        self.assertEqual(bad_units_ctx.exception.code, "invalid_units")

        state.unload()
        self.assertEqual(state.loaded_models, {})

    def test_mlx_audio_jev_worker_contract_and_guards(self) -> None:
        mod = load_worker_module("mlx-audio-jev")
        args = mod.build_arg_parser().parse_args(
            [
                "--port",
                "18185",
                "--weight-dir",
                "/tmp/jev",
                "--model-id",
                "qwen-audio-3.1-jev-4bit",
            ]
        )
        self.assertEqual(args.port, 18185)
        self.assertEqual(args.max_duration_sec, 30.0)

        seen_calls: list[dict[str, object]] = []

        class FakeJevModel:
            def predict(
                self, *, audio: str, task: str, question: str, criteria=None, score_values=None
            ):
                assert audio == "/tmp/clip.wav"
                seen_calls.append(
                    {
                        "task": task,
                        "question": question,
                        "criteria": criteria,
                        "score_values": score_values,
                    }
                )
                if task == "choice":
                    keys = list(criteria.keys()) if isinstance(criteria, dict) else list(criteria)
                    return {
                        "answers": {
                            "q1": {
                                "choice": keys[0],
                                "probabilities": {keys[0]: 0.91, keys[1]: 0.09},
                            }
                        }
                    }
                if task == "noul":
                    return {"answers": {"q1": {"noul": 0.12}}}
                if score_values is not None:
                    return {
                        "answers": {
                            "q1": {
                                "score": 3.2,
                                "mapped_score": 4.2,
                                "probabilities": {"3": 0.8, "4": 0.2},
                            }
                        }
                    }
                return {"answers": {"q1": {"score": 1.4, "probabilities": {"1": 0.6, "2": 0.4}}}}

        state = mod.MlxAudioJevState(weight_dir="/tmp/jev", model_id="qwen-audio-3.1-jev-4bit")
        self.assertEqual(state.health_payload()["loadedModels"], [])

        queries = (
            '[{"id":"emotion","task":"choice","question":"Tone?","criteria":["Calm","Angry"]},'
            '{"id":"intent","task":"choice","question":"Intent?","criteria":{"ask":"Asking","inform":null}},'
            '{"id":"conflict","task":"noul","question":"Arguing?"},'
            '{"id":"urgency","task":"noul","question":"Urgent?","criteria":{"true":"Urgent","false":"Relaxed"}},'
            '{"id":"quality","task":"score","question":"Clarity?","criteria":["Unintelligible","Muffled","Acceptable","Clear","Crisp"],"scoreValues":[1,2,3,4,5]},'
            '{"id":"pace","task":"score","question":"Pace?","criteria":["Slow","Medium","Fast"]}]'
        )
        payload, decode_ms = mod.decide_audio(
            state,
            "/tmp/clip.wav",
            queries_raw=queries,
            loader_fn=lambda _d: FakeJevModel(),
            probe_duration_fn=lambda _p: 4.5,
        )
        self.assertGreaterEqual(decode_ms, 0.0)
        self.assertEqual(payload["task"], "audio_decision")
        self.assertEqual(payload["duration"], 4.5)
        self.assertEqual(len(payload["results"]), 6)
        self.assertEqual(payload["results"][0]["choice"], "Calm")
        self.assertEqual(payload["results"][1]["choice"], "ask")
        self.assertAlmostEqual(payload["results"][2]["noul"], 0.12)
        self.assertAlmostEqual(payload["results"][3]["noul"], 0.12)
        self.assertAlmostEqual(payload["results"][4]["score"], 4.2)
        self.assertAlmostEqual(payload["results"][5]["score"], 1.4)
        self.assertEqual(seen_calls[1]["criteria"], {"ask": "Asking", "inform": None})
        self.assertIsNone(seen_calls[2]["criteria"])
        self.assertEqual(seen_calls[3]["criteria"], {"true": "Urgent", "false": "Relaxed"})
        self.assertEqual(
            seen_calls[4]["criteria"],
            ["Unintelligible", "Muffled", "Acceptable", "Clear", "Crisp"],
        )
        self.assertEqual(seen_calls[4]["score_values"], [1, 2, 3, 4, 5])
        self.assertEqual(seen_calls[5]["criteria"], ["Slow", "Medium", "Fast"])
        self.assertIsNone(seen_calls[5]["score_values"])
        self.assertEqual(state.health_payload()["loadedModels"], ["qwen-audio-3.1-jev-4bit"])

        with self.assertRaises(mod.JevHttpError) as too_long:
            mod.decide_audio(
                state,
                "/tmp/long.wav",
                queries_raw='[{"task":"noul","question":"Arguing?"}]',
                loader_fn=lambda _d: FakeJevModel(),
                probe_duration_fn=lambda _p: 45.0,
            )
        self.assertEqual(too_long.exception.status_code, 400)
        self.assertEqual(too_long.exception.code, "audio_too_long")

        invalid_queries = [
            '[{"task":"choice","question":"Tone?","criteria":["only-one"]}]',
            '[{"task":"choice","question":"Tone?","criteria":["A","A"]}]',
            '[{"task":"choice","question":"Tone?","criteria":{"a":"","b":null}}]',
            '[{"task":"choice","question":"Tone?","criteria":["A","B"],"scoreValues":[1,2]}]',
            '[{"task":"noul","question":"Arguing?","criteria":null}]',
            '[{"task":"noul","question":"Arguing?","criteria":[0,2]}]',
            '[{"task":"noul","question":"Arguing?","criteria":{"true":"Yes"}}]',
            '[{"task":"noul","question":"Arguing?","criteria":{"true":"Yes","false":" "}}]',
            '[{"task":"score","question":"Clarity?"}]',
            '[{"task":"score","question":"Clarity?","criteria":["One"]}]',
            '[{"task":"score","question":"Clarity?","criteria":["1","2","3","4","5","6","7","8","9","10","11"]}]',
            '[{"task":"score","question":"Clarity?","criteria":["Low","Low"]}]',
            '[{"task":"score","question":"Clarity?","criteria":["Low","High"],"scoreValues":[1,2,3]}]',
            '[{"task":"score","question":"Clarity?","criteria":["Low","High"],"scoreValues":[2,2]}]',
            '[{"task":"score","question":"Clarity?","criteria":["Low","High"],"scoreValues":[true,false]}]',
        ]
        for raw in invalid_queries:
            with self.assertRaises(mod.JevHttpError) as bad_q:
                mod.parse_queries_json(raw)
            self.assertEqual(bad_q.exception.status_code, 400)
            self.assertEqual(bad_q.exception.code, "invalid_queries")

        state.unload()
        self.assertEqual(state.loaded_models, {})

    def test_mlx_audio_diarizer_streaming_registry_and_batch_contract(self) -> None:
        mod = load_worker_module("mlx-audio-diarizer")
        args = mod.build_arg_parser().parse_args(
            [
                "--port",
                "18186",
                "--weight-dir",
                "/tmp/nemotron",
                "--model-id",
                "nemotron-3-diarization-8bit",
            ]
        )
        self.assertEqual(args.port, 18186)
        self.assertEqual(args.preset, "very_low")

        # Binary PCM frame codec
        import struct

        frame = struct.pack("<Q2h", 1200, 16384, -16384)
        decoded = mod.decode_pcm_binary_frame(frame)
        self.assertIsNotNone(decoded)
        assert decoded is not None
        self.assertEqual(decoded[0], 1200)
        self.assertAlmostEqual(decoded[1][0], 0.5, places=3)
        self.assertAlmostEqual(decoded[1][1], -0.5, places=3)
        self.assertIsNone(mod.decode_pcm_binary_frame(b"short"))

        # Registry re-association & turn tracker debounce
        reg = mod.GlobalSpeakerRegistry(prefix="speaker")
        g0, m0 = reg.observe_local_speaker(0, [1.0, 0.0, 0.0, 0.0], 16)
        g1, m1 = reg.observe_local_speaker(1, [0.0, 1.0, 0.0, 0.0], 16)
        self.assertEqual((g0, g1), ("speaker-1", "speaker-2"))
        self.assertIsNone(m0)
        self.assertIsNone(m1)
        g2, m2 = reg.observe_local_speaker(2, [0.999, 0.01, 0.0, 0.0], 16)
        self.assertEqual(g2, "speaker-1")
        self.assertIsNone(m2)
        reg.reset_local_map()
        g_after, _ = reg.observe_local_speaker(5, [0.02, 0.998, 0.0, 0.0], 16)
        self.assertEqual(g_after, "speaker-2")

        class FakeDiarBackend:
            loaded = True

            def create_session(self, sample_rate: int = 16000, weight_dir=None):
                return SimpleNamespace(sample_rate=sample_rate, idx=0)

            def feed_pcm(self, session, pcm, offset_ms: int):
                session.idx += 1
                spk = 0 if session.idx == 1 else 1
                emb = [1.0, 0.0, 0.0, 0.0] if spk == 0 else [0.0, 1.0, 0.0, 0.0]
                return mod.EngineFeedResult(
                    segments=[mod.RawDiarSegment(offset_ms, offset_ms + 500, spk, False)],
                    embeddings=[mod.SpeakerEmbeddingSample(spk, emb, 16)],
                )

            def flush(self, _session):
                return mod.EngineFeedResult()

            def unload(self):
                self.loaded = False

        state = mod.MlxAudioDiarizerState(
            weight_dir="/tmp/nemotron",
            model_id="nemotron-3-diarization-8bit",
            backend=FakeDiarBackend(),
        )
        payload, decode_ms = mod.diarize_audio_file(
            state,
            "/tmp/meeting.wav",
            prefix="speaker",
            audio_loader_fn=lambda _p: ([0.1] * 16000, 16000),
        )
        self.assertGreaterEqual(decode_ms, 0.0)
        self.assertEqual(payload["task"], "diarization")
        self.assertEqual(payload["speakers"], ["speaker-1", "speaker-2"])
        self.assertEqual(len(payload["segments"]), 3)
        state.unload()
        self.assertEqual(state.health_payload()["loadedModels"], [])

    def test_mlx_fish_thinker_worker_contract(self) -> None:
        import base64
        import json

        pyproject = (WORKERS_ROOT / "mlx-fish-thinker" / "pyproject.toml").read_text(encoding="utf-8")
        self.assertIn("mlx-lm>=0.32.0", pyproject)

        mod = load_worker_module("mlx-fish-thinker")
        args = mod.build_arg_parser().parse_args(
            [
                "--port",
                "18188",
                "--weight-dir",
                "/tmp/thinker",
                "--model-id",
                "realtime1-mini-thinker-4bit",
            ]
        )
        self.assertEqual(args.host, "127.0.0.1")
        self.assertEqual(args.port, 18188)
        self.assertGreater(mod.out_len_for_pcm_len(16000), 0)

        wav_buf = io.BytesIO()
        with wave.open(wav_buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(b"\x00\x00" * 8000)
        audio_b64 = base64.b64encode(wav_buf.getvalue()).decode("ascii")

        with self.assertRaises(mod.ThinkerHttpError) as bad_ctx:
            mod.prepare_messages_and_audio([])
        self.assertEqual(bad_ctx.exception.code, "invalid_messages")

        with self.assertRaises(mod.ThinkerHttpError) as long_ctx:
            mod.prepare_messages_and_audio(
                [
                    {
                        "role": "user",
                        "content": [
                            {"type": "input_audio", "input_audio": {"data": audio_b64, "format": "wav"}}
                        ],
                    }
                ],
                max_audio_duration_sec=0.1,
            )
        self.assertEqual(long_ctx.exception.code, "audio_too_long")

        class FakeTokenizer:
            eos_token_id = mod.EOS_TOKEN_ID

            def apply_chat_template(self, messages, **kwargs):
                self.last_kwargs = kwargs
                return " ".join(str(m.get("content", "")) for m in messages)

            def __call__(self, text, add_special_tokens=False):
                return {"input_ids": [1, 2, 3, 4]}

            def decode(self, ids, skip_special_tokens=False):
                mapping = {10: "Hello", 11: " ", 12: "Thinker"}
                return "".join(mapping.get(i, "") for i in ids)

        fake_tok = FakeTokenizer()
        state = mod.MlxFishThinkerState(
            weight_dir="/tmp/thinker",
            model_id="realtime1-mini-thinker-4bit",
        )
        bundle = mod.LoadedThinkerBundle(model=object(), tokenizer=fake_tok, encoder=object())
        payload = {
            "model": "realtime1-mini-thinker-4bit",
            "messages": [
                {"role": "system", "content": "Be brief."},
                {
                    "role": "user",
                    "content": [
                        {"type": "input_audio", "input_audio": {"data": audio_b64, "format": "wav"}},
                        {"type": "text", "text": "What did I say?"},
                    ],
                },
            ],
            "chat_template_kwargs": {"enable_thinking": False},
            "max_tokens": 32,
            "temperature": 0.0,
        }
        resp, decode_ms, dur = mod.run_chat_completion(
            state,
            payload,
            loader_fn=lambda _d: bundle,
            generator_fn=lambda *_a, **_kw: iter([10, 11, 12]),
        )
        self.assertGreaterEqual(decode_ms, 0.0)
        self.assertAlmostEqual(dur, 0.5, places=2)
        self.assertEqual(resp["choices"][0]["message"]["content"], "Hello Thinker")
        self.assertEqual(fake_tok.last_kwargs["enable_thinking"], False)
        self.assertEqual(state.health_payload()["loadedModels"], ["realtime1-mini-thinker-4bit"])

        sse_lines = list(
            mod.stream_chat_completion(
                state,
                payload,
                loader_fn=lambda _d: bundle,
                generator_fn=lambda *_a, **_kw: iter([10, 11, 12]),
            )
        )
        self.assertTrue(sse_lines[-1].strip() == "data: [DONE]")
        content_deltas = [
            json.loads(line[6:])["choices"][0]["delta"].get("content", "")
            for line in sse_lines
            if line.startswith("data: {")
        ]
        self.assertEqual("".join(content_deltas), "Hello Thinker")

        state.unload()
        self.assertEqual(state.health_payload()["loadedModels"], [])

    def test_mlx_fish_atd_worker_contract(self) -> None:
        pyproject = (WORKERS_ROOT / "mlx-fish-atd" / "pyproject.toml").read_text(encoding="utf-8")
        self.assertIn("mlx-lm>=0.32.0", pyproject)

        mod = load_worker_module("mlx-fish-atd")
        args = mod.build_arg_parser().parse_args(
            [
                "--port",
                "18189",
                "--weight-dir",
                "/tmp/atd",
                "--model-id",
                "realtime1-mini-atd-8bit",
            ]
        )
        self.assertEqual(args.host, "127.0.0.1")
        self.assertEqual(args.port, 18189)
        self.assertEqual(mod.decode_pcm16_bytes(b"\x00\x40\x00\xc0"), [0.5, -0.5])

        # Exercise decode_chain state machine & TurnEvents directly (stdlib only)
        from decode_chain import (
            BG_SILENT,
            BG_SPEAK,
            EV_EAGER,
            EV_RESUMED,
            EV_TAKEN,
            EV_TURN_END,
            TURN_TOKEN_ORDER,
            TurnEvents,
            TurnStateMachine,
            TwoChunkAggregator,
        )

        agg = TwoChunkAggregator(TURN_TOKEN_ORDER)
        sm = TurnStateMachine()
        ev = TurnEvents()

        probs_taken = [0.0] * 8
        probs_taken[TURN_TOKEN_ORDER.index(EV_TAKEN)] = 0.9
        tok, _ = agg.step(EV_TAKEN, probs_taken)
        dec, rule = sm.step(tok)
        evs = ev.step(0, "taken", rule, False)
        self.assertEqual(dec, EV_TAKEN)
        self.assertEqual(evs[0]["type"], "turn_start")

        probs_eager = [0.0] * 8
        probs_eager[TURN_TOKEN_ORDER.index(EV_EAGER)] = 0.85
        tok, _ = agg.step(EV_EAGER, probs_eager)
        dec, rule = sm.step(tok)
        self.assertEqual(dec, EV_EAGER)
        self.assertEqual(ev.step(1, "eager", rule, False)[0]["type"], "eager")

        probs_res = [0.0] * 8
        probs_res[TURN_TOKEN_ORDER.index(EV_RESUMED)] = 0.9
        tok, _ = agg.step(EV_RESUMED, probs_res)
        dec, rule = sm.step(tok)
        self.assertEqual(dec, EV_RESUMED)
        self.assertEqual(ev.step(2, "resumed", rule, False)[0]["type"], "resumed")

        probs_end = [0.0] * 8
        probs_end[TURN_TOKEN_ORDER.index(EV_TURN_END)] = 0.95
        tok, _ = agg.step(EV_TURN_END, probs_end)
        dec, rule = sm.step(tok)
        self.assertEqual(dec, EV_TURN_END)
        self.assertEqual(ev.step(3, "turn_end", rule, False)[0]["type"], "turn_end")
        self.assertEqual(ev.context_reset("quiet", 910)["type"], "context_reset")

        # Batch WAV analysis contract with mock session
        wav_buf = io.BytesIO()
        with wave.open(wav_buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(b"\x00\x00" * 16000)

        class FakeAtdSession:
            def feed_pcm(self, pcm, playing=False):
                return [
                    SimpleNamespace(
                        chunk=0,
                        end_ms=320,
                        raw_short="taken",
                        decoded_short="taken",
                        state_machine_rule=None,
                        p_eot=0.01,
                        p_speak=0.98,
                        step_ms=18.5,
                        events=[{"type": "turn_start", "start_ms": 0, "how": "taken"}],
                    ),
                    SimpleNamespace(
                        chunk=1,
                        end_ms=640,
                        raw_short="turn_end",
                        decoded_short="turn_end",
                        state_machine_rule=None,
                        p_eot=0.95,
                        p_speak=0.02,
                        step_ms=19.0,
                        events=[{"type": "turn_end", "trigger": "model"}],
                    ),
                ]

        state = mod.MlxFishAtdState(weight_dir="/tmp/atd", model_id="realtime1-mini-atd-8bit")
        payload, decode_ms = mod.analyze_turn_detection_bytes(
            state,
            wav_buf.getvalue(),
            loader_fn=lambda _d: object(),
            session_factory=lambda _m, preroll_chunks=4: FakeAtdSession(),
        )
        self.assertGreaterEqual(decode_ms, 0.0)
        self.assertEqual(payload["task"], "turn_detection")
        self.assertEqual(len(payload["chunks"]), 2)
        self.assertEqual(len(payload["events"]), 2)
        self.assertEqual(state.health_payload()["loadedModels"], ["realtime1-mini-atd-8bit"])
        state.unload()
        self.assertEqual(state.health_payload()["loadedModels"], [])

    def test_all_workers_pin_mlx_to_single_thread_executor(self) -> None:
        worker_files = sorted(WORKERS_ROOT.glob("*/worker.py"))
        self.assertGreaterEqual(len(worker_files), 9)

        for path in worker_files:
            source = path.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=str(path))
            rel = path.relative_to(WORKERS_ROOT)

            has_single_worker_executor = False
            unload_uses_run_mlx = False

            for node in ast.walk(tree):
                # Never allow asyncio.to_thread (default multi-thread pool breaks MLX thread-local GPU streams)
                if (
                    isinstance(node, ast.Attribute)
                    and node.attr == "to_thread"
                    and isinstance(node.value, ast.Name)
                    and node.value.id == "asyncio"
                ):
                    self.fail(f"{rel} must not use asyncio.to_thread; pin MLX calls to ThreadPoolExecutor(max_workers=1)")

                if isinstance(node, ast.Call):
                    func = node.func
                    is_tpe = (isinstance(func, ast.Name) and func.id == "ThreadPoolExecutor") or (
                        isinstance(func, ast.Attribute) and func.attr == "ThreadPoolExecutor"
                    )
                    if is_tpe:
                        for kw in node.keywords:
                            if (
                                kw.arg == "max_workers"
                                and isinstance(kw.value, ast.Constant)
                                and kw.value.value == 1
                            ):
                                has_single_worker_executor = True

                if isinstance(node, ast.AsyncFunctionDef) and node.name == "unload":
                    for sub in ast.walk(node):
                        if isinstance(sub, ast.Call):
                            if isinstance(sub.func, ast.Name) and sub.func.id == "run_mlx":
                                unload_uses_run_mlx = True

            self.assertTrue(
                has_single_worker_executor,
                f"{rel} must create ThreadPoolExecutor(max_workers=1) for MLX stream affinity",
            )
            self.assertTrue(
                unload_uses_run_mlx,
                f"{rel} async def unload() must execute state.unload via run_mlx",
            )

    def test_mlx_fish_atd_realtime_and_unload_stay_on_single_worker_thread(self) -> None:
        mod = load_worker_module("mlx-fish-atd")

        # Build lightweight stdlib stubs for fastapi & numpy so this test runs without worker venvs
        routes: dict[str, object] = {}
        ws_routes: dict[str, object] = {}

        class FakeFastAPI:
            def __init__(self, **_kwargs):
                pass

            def get(self, path: str):
                def _dec(fn):
                    routes[("GET", path)] = fn
                    return fn

                return _dec

            def post(self, path: str):
                def _dec(fn):
                    routes[("POST", path)] = fn
                    return fn

                return _dec

            def add_api_route(self, path: str, fn, methods=None):
                for m in methods or ["POST"]:
                    routes[(m, path)] = fn

            def add_api_websocket_route(self, path: str, fn):
                ws_routes[path] = fn

        class FakeWebSocketDisconnect(Exception):
            pass

        fake_fastapi = ModuleType("fastapi")
        fake_fastapi.FastAPI = FakeFastAPI  # type: ignore[attr-defined]
        fake_fastapi.File = lambda *a, **kw: None  # type: ignore[attr-defined]
        fake_fastapi.Form = lambda *a, **kw: None  # type: ignore[attr-defined]
        fake_fastapi.UploadFile = object  # type: ignore[attr-defined]
        fake_fastapi.WebSocket = object  # type: ignore[attr-defined]
        fake_fastapi.WebSocketDisconnect = FakeWebSocketDisconnect  # type: ignore[attr-defined]

        fake_responses = ModuleType("fastapi.responses")
        fake_responses.JSONResponse = lambda content=None, status_code=200, headers=None: SimpleNamespace(  # type: ignore[attr-defined]
            content=content, status_code=status_code, headers=headers or {}
        )

        class FakeArray:
            def __init__(self, vals):
                self._vals = vals

            def astype(self, _dtype):
                return self

            def __truediv__(self, denom):
                return [v / denom for v in self._vals]

        fake_numpy = ModuleType("numpy")
        fake_numpy.float32 = float  # type: ignore[attr-defined]
        fake_numpy.frombuffer = lambda buf, dtype=None: FakeArray([0] * (len(buf) // 2))  # type: ignore[attr-defined]

        created_executors = []
        real_tpe = mod.ThreadPoolExecutor

        def tracking_tpe(*args, **kwargs):
            ex = real_tpe(*args, **kwargs)
            created_executors.append(ex)
            return ex

        observed_tids: list[tuple[str, int]] = []

        class TrackingSession:
            def feed_pcm(self, _pcm, _playing=False):
                observed_tids.append(("feed_pcm", threading.get_ident()))
                return [SimpleNamespace(to_ws_payload=lambda: {"type": "tick", "k": len(observed_tids)})]

            def reset(self):
                observed_tids.append(("reset", threading.get_ident()))

        class TrackingState(mod.MlxFishAtdState):
            def create_session(self, **_kwargs):
                observed_tids.append(("create_session", threading.get_ident()))
                return TrackingSession()

            def unload(self):
                observed_tids.append(("unload", threading.get_ident()))
                super().unload()

        class FakeWebSocket:
            def __init__(self, messages):
                self.query_params = {"sr": "16000", "preroll_chunks": "4"}
                self._messages = list(messages)
                self.sent = []
                self.closed = None

            async def accept(self):
                pass

            async def receive(self):
                return self._messages.pop(0)

            async def send_json(self, payload):
                self.sent.append(payload)

            async def close(self, code=1000, reason=""):
                self.closed = (code, reason)

        prev_loop = None
        if sys.version_info < (3, 10):
            prev_loop = asyncio.get_event_loop_policy().get_event_loop()
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            state = TrackingState(weight_dir="/tmp/atd", model_id="realtime1-mini-atd-8bit")
            with mock.patch.dict(
                sys.modules,
                {"fastapi": fake_fastapi, "fastapi.responses": fake_responses, "numpy": fake_numpy},
            ), mock.patch.object(mod, "ThreadPoolExecutor", side_effect=tracking_tpe):
                mod.create_app(state)
                ws_handler = ws_routes["/v1/audio/turn-detection/realtime"]
                unload_handler = routes[("POST", "/internal/unload")]

                messages = [{"bytes": b"\x00\x00" * 160} for _ in range(60)]
                messages.append({"text": '{"type":"reset"}'})
                messages.extend({"bytes": b"\x00\x00" * 160} for _ in range(10))
                messages.append({"type": "websocket.disconnect"})

                async def run_flow():
                    ws = FakeWebSocket(messages)
                    await ws_handler(ws)  # type: ignore[operator]
                    await unload_handler()  # type: ignore[operator]
                    return ws

                try:
                    main_tid = threading.get_ident()
                    ws = loop.run_until_complete(run_flow())
                finally:
                    for ex in created_executors:
                        ex.shutdown(wait=True)
        finally:
            loop.close()
            asyncio.set_event_loop(prev_loop)

        self.assertIsNone(ws.closed)
        self.assertIn({"type": "reset_ok"}, ws.sent)
        self.assertEqual(len(observed_tids), 1 + 60 + 1 + 10 + 1)
        unique_tids = {tid for _, tid in observed_tids}
        self.assertEqual(len(unique_tids), 1)
        self.assertNotIn(main_tid, unique_tids)


if __name__ == "__main__":
    unittest.main()
