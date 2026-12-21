"""Browsers upload WebM/Opus: speech metrics must be measured from it, never made up."""
import pytest

from app.services.audio_analysis_service import audio_analysis_service

TRANSCRIPT = "Em chọn kiến trúc phân tầng vì dễ kiểm thử và thay đổi từng phần"


def test_webm_opus_recording_is_measured(tmp_path):
    av = pytest.importorskip("av")
    pytest.importorskip("librosa")
    pytest.importorskip("faster_whisper")
    np = pytest.importorskip("numpy")

    rate = 48000
    t = np.arange(rate * 6) / rate
    signal = 0.5 * np.sin(2 * np.pi * 220 * t)
    signal[(t >= 2.0) & (t < 4.0)] = 0.0  # one 2-second hesitation
    pcm = (signal * 32767).astype(np.int16).reshape(1, -1)

    path = tmp_path / "answer.webm"
    with av.open(str(path), "w", format="webm") as container:
        stream = container.add_stream("libopus", rate=rate, layout="mono")
        frame = av.AudioFrame.from_ndarray(pcm, format="s16", layout="mono")
        frame.sample_rate = rate
        for packet in stream.encode(frame):
            container.mux(packet)
        for packet in stream.encode(None):
            container.mux(packet)

    metrics = audio_analysis_service.analyze_speech(str(path), TRANSCRIPT)

    assert "error" not in metrics
    assert metrics["total_duration_seconds"] == pytest.approx(6.0, abs=0.2)
    assert metrics["silence_duration_seconds"] == pytest.approx(2.0, abs=0.4)
    assert metrics["hesitation_pauses_count"] == 1
    assert metrics["speaking_rate_wpm"] > 0
    assert metrics["fluency_score"] is not None


def test_unreadable_recording_reports_no_numbers_and_no_server_path(tmp_path):
    path = tmp_path / "broken.webm"
    path.write_bytes(b"not audio")
    metrics = audio_analysis_service.analyze_speech(str(path), TRANSCRIPT)
    assert metrics["error"] == "audio_analysis_failed"
    assert metrics["speaking_rate_wpm"] is None
    assert metrics["fluency_score"] is None
    assert str(tmp_path) not in str(metrics)
