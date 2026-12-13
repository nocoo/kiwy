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


if __name__ == "__main__":
    unittest.main()
