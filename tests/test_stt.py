import numpy as np
import pytest

from speech_eval.stt import (
    MlxWhisperBackend,
    build_stt_result,
    create_stt_backend,
    get_rss_mb,
    resolve_mlx_repo,
)


def test_resolve_mlx_repo():
    assert resolve_mlx_repo("tiny.en") == "mlx-community/whisper-tiny.en-mlx"
    assert resolve_mlx_repo("base.en") == "mlx-community/whisper-base.en-mlx"
    assert resolve_mlx_repo("small.en") == "mlx-community/whisper-small.en-mlx"
    assert resolve_mlx_repo("org/custom-model") == "org/custom-model"
    with pytest.raises(ValueError):
        resolve_mlx_repo("nonexistent")


def test_build_stt_result_and_empty_audio():
    res = build_stt_result("  hello world  ", 0.25, 2.5, "mlx-whisper", "tiny.en", "fp16")
    assert res.text == "hello world"
    assert pytest.approx(res.rtf, rel=1e-6) == 0.1

    empty = build_stt_result("", 0.0, 0.0, "faster-whisper", "tiny.en", "int8")
    assert empty.rtf == 0.0

    backend = MlxWhisperBackend(model_name="tiny.en")
    out = backend.transcribe(np.empty(0, dtype=np.float32), sample_rate=16000)
    assert out.text == ""
    assert out.rtf == 0.0


def test_create_stt_backend_invalid_engine_and_rss():
    with pytest.raises(ValueError):
        create_stt_backend("unknown-engine")
    assert get_rss_mb() > 0.0
