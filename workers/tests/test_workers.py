from __future__ import annotations

import importlib.util
import io
import sys
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace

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

        class FakeFishModel:
            def generate(self, **kwargs):
                assert kwargs["ref_audio"] == "/tmp/ref.wav"
                assert kwargs["ref_text"] == "参考文本"
                yield SimpleNamespace(audio=[0.0, 0.5, -0.5, 0.0], sample_rate=44100)

        wav_bytes, decode_ms = mod.synthesize_speech(
            state,
            {
                "input": "测试合成",
                "reference_audio_path": "/tmp/ref.wav",
                "reference_text": "参考文本",
                "speed": 1.0,
            },
            loader_fn=lambda _d: FakeFishModel(),
        )
        self.assertGreaterEqual(decode_ms, 0.0)
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            self.assertEqual(wf.getframerate(), 44100)
            self.assertEqual(wf.getnchannels(), 1)
            self.assertEqual(wf.getnframes(), 4)
        state.unload()
        self.assertEqual(state.health_payload()["vramMb"], 0.0)

    def test_mlx_audio_tts_worker_contract(self) -> None:
        mod = load_worker_module("mlx-audio-tts")
        state = mod.MlxAudioTtsState(weight_dir="/tmp/kokoro", model_id="kokoro-82m")

        class FakeTtsModel:
            def generate(self, **kwargs):
                assert kwargs["voice"] == "af_heart"
                yield SimpleNamespace(audio=[0.1, -0.1, 0.2], sample_rate=24000)

        wav_bytes, _ = mod.synthesize_tts(
            state,
            {"input": "Hello world", "voice": "af_heart", "speed": 1.0},
            loader_fn=lambda _d: FakeTtsModel(),
        )
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            self.assertEqual(wf.getframerate(), 24000)
            self.assertEqual(wf.getnframes(), 3)
        state.unload()
        self.assertIsNone(state.model_obj)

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

        class FakeJevModel:
            def predict(self, *, audio: str, task: str, question: str, criteria=None, score_values=None):
                assert audio == "/tmp/clip.wav"
                if task == "choice":
                    return {
                        "answers": {
                            "q1": {
                                "choice": criteria[0],
                                "probabilities": {criteria[0]: 0.91, criteria[1]: 0.09},
                            }
                        }
                    }
                if task == "noul":
                    return {"answers": {"q1": {"noul": 0.12}}}
                return {"answers": {"q1": {"score": 4.2, "probabilities": {"4": 0.8}}}}

        state = mod.MlxAudioJevState(weight_dir="/tmp/jev", model_id="qwen-audio-3.1-jev-4bit")
        self.assertEqual(state.health_payload()["loadedModels"], [])

        queries = (
            '[{"id":"emotion","task":"choice","question":"Tone?","criteria":["Calm","Angry"]},'
            '{"id":"conflict","task":"noul","question":"Arguing?"},'
            '{"id":"quality","task":"score","question":"Clarity?","scoreValues":[1,2,3,4,5]}]'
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
        self.assertEqual(len(payload["results"]), 3)
        self.assertEqual(payload["results"][0]["choice"], "Calm")
        self.assertAlmostEqual(payload["results"][1]["noul"], 0.12)
        self.assertAlmostEqual(payload["results"][2]["score"], 4.2)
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

        with self.assertRaises(mod.JevHttpError) as bad_q:
            mod.parse_queries_json('[{"task":"choice","question":"Tone?","criteria":["only-one"]}]')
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


if __name__ == "__main__":
    unittest.main()
