from __future__ import annotations

import sys
import types

import pytest

from audioanalytic.config import SttConfig
from audioanalytic.stt import _accelerate_diarization, transcribe
from audioanalytic.server.demo_audio import generate_demo_lecture_wav


def test_diarization_window_step_only_changes_compatible_cpu_pipeline():
    inference = types.SimpleNamespace(duration=10.0, step=1.0)
    pipeline = types.SimpleNamespace(model=types.SimpleNamespace(_segmentation=inference, segmentation_step=0.1))
    messages = []
    assert _accelerate_diarization(pipeline, "cpu", 0.2, messages.append)
    assert inference.step == 2.0
    assert pipeline.model.segmentation_step == 0.2
    assert not _accelerate_diarization(pipeline, "cpu", 0.2, messages.append)
    assert not _accelerate_diarization(pipeline, "cuda", 0.4, messages.append)
    assert not _accelerate_diarization(object(), "cpu", 0.2, messages.append)
    assert not _accelerate_diarization(pipeline, "cpu", 0.9, messages.append)


def test_cpu_alignment_retry_boundaries_and_explicit_one_speaker(tmp_path, monkeypatch):
    import audioanalytic.stt as stt
    audio = generate_demo_lecture_wav(tmp_path / "sample.wav", duration_sec=11, sr=16000)
    wx = types.ModuleType("whisperx")
    calls = {"asr": 0, "align": [], "load_align": 0}

    class Model:
        def transcribe(self, audio, **kwargs):
            i = calls["asr"]
            calls["asr"] += 1
            if i == 0:
                # Пересекает границу между двумя 5-секундными окнами.
                seg = {"start": 4.8, "end": 5.2, "text": "Одна фраза", "words": [{"word": "фраза", "start": 4.9, "end": 5.1}]}
            elif i == 1:
                seg = {"start": 0.3, "end": 1.0, "text": "Вторая фраза", "words": [{"word": "Вторая", "start": 0.3, "end": 0.6}]}
            else:
                return {"segments": []}
            return {"segments": [seg]}

    wx.load_model = lambda *a, **k: Model()
    wx.load_audio = lambda path, **kw: __import__("soundfile").read(path, dtype="float32")[0]
    def load_align_model(**kw):
        calls["load_align"] += 1
        return "fp32", {"type": "huggingface"}
    wx.load_align_model = load_align_model

    def align(segments, model, meta, audio, device, **kwargs):
        calls["align"].append((model, [dict(s) for s in segments], len(audio) / 16000))
        if model == "int8":
            # Повтор не должен использовать изменённый вызываемой библиотекой список.
            segments[0]["start"] = 123
            raise RuntimeError("unsupported quantized operation")
        for s in segments:
            assert 0 <= s["start"] <= s["end"] <= len(audio) / 16000 + 0.001
        return {"segments": segments}
    wx.align = align
    monkeypatch.setitem(sys.modules, "whisperx", wx)
    monkeypatch.setattr(stt, "_quantize_align_model", lambda model, meta, device, enabled, say: ("int8", True))

    cfg = SttConfig(device="cpu", preprocess=False, diarize=True, num_speakers=1,
                    hf_token=None, chunk_duration=5, checkpoint_path=str(tmp_path / "c.json"))
    messages = []
    tr = transcribe(audio, cfg, messages.append)
    assert calls["load_align"] == 2
    assert [s.speaker for s in tr.segments] == ["Спикер 1", "Спикер 1"]
    assert tr.segments[0].start == pytest.approx(4.8)
    assert tr.segments[0].end == pytest.approx(5.2)
    assert tr.segments[0].words[0].start == pytest.approx(4.9)
    assert tr.segments[1].start == pytest.approx(5.3)
    assert calls["align"][1][1][0]["start"] == pytest.approx(0.0)
    assert any("INT8" in msg and "повторяю" in msg for msg in messages)
    assert tr.meta["stage_timings_sec"]["diarization_sec"] == 0
    assert any("Один спикер указан пользователем" in item["note"] for item in tr.meta["checkpoint_history"])


def test_quantized_alignment_capability_and_graceful_fallback(monkeypatch):
    from audioanalytic.stt import _quantize_align_model
    class Module:
        pass
    class Linear:
        pass
    fp = Module()
    qt = object()
    calls = []
    def quantize(model, layers, *, dtype, inplace):
        calls.append((model, layers, dtype, inplace))
        return qt
    torch = types.SimpleNamespace(
        nn=types.SimpleNamespace(Module=Module, Linear=Linear),
        ao=types.SimpleNamespace(quantization=types.SimpleNamespace(quantize_dynamic=quantize)),
        qint8="qint8",
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    optimized, enabled = _quantize_align_model(fp, {"type": "huggingface"}, "cpu", True, lambda _: None)
    assert (optimized, enabled) == (qt, True)
    assert calls[0] == (fp, {Linear}, "qint8", False)
    assert _quantize_align_model(fp, {"type": "huggingface"}, "cuda", True, lambda _: None) == (fp, False)
    assert _quantize_align_model(fp, {"type": "torchaudio"}, "cpu", True, lambda _: None) == (fp, False)
    def fail(*args, **kwargs):
        raise RuntimeError("unavailable")
    torch.ao.quantization.quantize_dynamic = fail
    assert _quantize_align_model(fp, {"type": "huggingface"}, "cpu", True, lambda _: None) == (fp, False)


def test_optional_alignment_skips_inference_and_can_resume_or_reenable(tmp_path, monkeypatch):
    import audioanalytic.stt as stt
    audio = generate_demo_lecture_wav(tmp_path / "sample.wav", duration_sec=2, sr=16000)
    wx = types.ModuleType("whisperx")
    calls = {"asr": 0, "align": 0}

    class Model:
        def transcribe(self, audio, **kwargs):
            calls["asr"] += 1
            return {"segments": [{"start": 0.2, "end": 1.2, "text": "Одна реплика", "words": [{"word": "Одна"}]}]}

    wx.load_model = lambda *a, **k: Model()
    wx.load_audio = lambda path, **kw: __import__("soundfile").read(path, dtype="float32")[0]
    wx.load_align_model = lambda **kw: (object(), {})
    def align(segments, model, meta, audio, device, **kwargs):
        calls["align"] += 1
        return {"segments": segments}
    wx.align = align
    monkeypatch.setitem(sys.modules, "whisperx", wx)
    monkeypatch.setattr(stt, "_quantize_align_model", lambda model, meta, device, enabled, say: (model, False))
    cfg = SttConfig(device="cpu", preprocess=False, diarize=True, num_speakers=1,
                    align_words=False, checkpoint_path=str(tmp_path / "checkpoint.json"))
    tr = transcribe(audio, cfg)
    assert calls == {"asr": 1, "align": 0}
    assert tr.segments[0].text == "Одна реплика"
    assert tr.segments[0].words == []
    assert tr.segments[0].speaker == "Спикер 1"
    assert tr.meta["alignment_mode"] == "disabled"
    assert tr.meta["stage_timings_sec"]["alignment_sec"] == 0
    assert "asr_sec" in tr.meta["stage_timings_sec"]
    resumed = transcribe(audio, cfg)
    assert calls == {"asr": 1, "align": 0}
    assert resumed.meta["alignment_mode"] == "disabled_checkpoint"
    assert "asr_sec" not in resumed.meta["stage_timings_sec"]
    cfg.align_words = True
    aligned = transcribe(audio, cfg)
    assert calls == {"asr": 1, "align": 1}
    assert aligned.meta["alignment_mode"] == "fp32"


def test_alignment_can_be_skipped_with_multiple_speaker_diarization(tmp_path, monkeypatch):
    import audioanalytic.stt as stt
    audio = generate_demo_lecture_wav(tmp_path / "sample.wav", duration_sec=2, sr=16000)
    wx = types.ModuleType("whisperx")
    diarize_module = types.ModuleType("whisperx.diarize")
    class Model:
        def transcribe(self, audio, **kwargs):
            return {"segments": [{"start": 0, "end": 1, "text": "Фраза"}]}
    wx.load_model = lambda *a, **k: Model()
    wx.load_audio = lambda path, **kw: __import__("soundfile").read(path, dtype="float32")[0]
    def forbidden(**kw):
        raise AssertionError("alignment must not be loaded")
    wx.load_align_model = forbidden
    class Pipeline:
        def __init__(self, **kwargs):
            pass
        def __call__(self, audio, **kwargs):
            return "diarization"
    diarize_module.DiarizationPipeline = Pipeline
    def assign(diar, result):
        assert diar == "diarization"
        assert result["segments"][0]["words"] == []
        result["segments"][0]["speaker"] = "SPEAKER_00"
        return result
    wx.assign_word_speakers = assign
    monkeypatch.setitem(sys.modules, "whisperx", wx)
    monkeypatch.setitem(sys.modules, "whisperx.diarize", diarize_module)
    monkeypatch.setattr(stt, "_torchcodec_ok", lambda: False)
    cfg = SttConfig(device="cpu", preprocess=False, diarize=True, hf_token="fake", align_words=False)
    transcript = transcribe(audio, cfg)
    assert transcript.segments[0].speaker == "Спикер 1"
    assert transcript.segments[0].words == []
