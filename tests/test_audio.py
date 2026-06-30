"""Pure-logic tests for audio preprocessing + quality gate — no model loaded."""

import wave

import numpy as np
import pytest

import audio
from audio import AudioQualityError, prepare


def sine(seconds, sr, freq=220.0, amp=0.3):
    t = np.linspace(0, seconds, int(seconds * sr), endpoint=False)
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def test_none_rejected():
    with pytest.raises(AudioQualityError):
        prepare(None)


def test_silent_clip_rejected():
    silent = np.zeros(int(2 * audio.SAMPLE_RATE), dtype=np.float32)
    with pytest.raises(AudioQualityError):
        prepare((audio.SAMPLE_RATE, silent))


def test_too_short_rejected():
    short = sine(0.5, audio.SAMPLE_RATE)   # < MIN_DURATION_S
    with pytest.raises(AudioQualityError):
        prepare((audio.SAMPLE_RATE, short))


def test_valid_clip_passes():
    ok = sine(2.0, audio.SAMPLE_RATE)
    out = prepare((audio.SAMPLE_RATE, ok))
    assert out.dtype == np.float32
    assert out.ndim == 1
    assert len(out) / audio.SAMPLE_RATE >= audio.MIN_DURATION_S


def test_valid_filepath_passes(tmp_path):
    path = tmp_path / "voice.wav"
    ok = sine(2.0, audio.SAMPLE_RATE)
    pcm = (ok * np.iinfo(np.int16).max).astype(np.int16)
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(audio.SAMPLE_RATE)
        f.writeframes(pcm.tobytes())
    out = prepare(path)
    assert out.dtype == np.float32
    assert out.ndim == 1
    assert len(out) / audio.SAMPLE_RATE >= audio.MIN_DURATION_S


def test_quiet_browser_mic_recording_passes_with_gain_normalization():
    clip = np.zeros(int(12 * audio.SAMPLE_RATE), dtype=np.float32)
    speech = sine(0.95, audio.SAMPLE_RATE, amp=0.06)
    start = 5 * audio.SAMPLE_RATE
    clip[start : start + len(speech)] = speech

    out = prepare((audio.SAMPLE_RATE, clip))

    assert len(out) / audio.SAMPLE_RATE >= audio.MIN_DURATION_S
    assert np.sqrt(np.mean(out ** 2)) == pytest.approx(audio.TARGET_RMS, rel=0.05)


def test_resamples_48k_to_16k():
    out = prepare((48000, sine(2.0, 48000)))
    # ~2s at 16kHz regardless of input rate (trimming may shave a hair).
    assert abs(len(out) - 2 * audio.SAMPLE_RATE) < 0.1 * audio.SAMPLE_RATE


def test_stereo_downmixed_to_mono():
    mono = sine(2.0, audio.SAMPLE_RATE)
    stereo = np.stack([mono, mono], axis=1)   # (time, 2)
    out = prepare((audio.SAMPLE_RATE, stereo))
    assert out.ndim == 1


def test_nan_audio_rejected():
    bad = sine(2.0, audio.SAMPLE_RATE).copy()
    bad[100] = np.nan
    with pytest.raises(AudioQualityError):
        prepare((audio.SAMPLE_RATE, bad))


def test_invalid_sample_rate_rejected():
    with pytest.raises(AudioQualityError):
        prepare((0, sine(2.0, audio.SAMPLE_RATE)))


def test_uint8_pcm_centered_on_midpoint():
    # uint8 silence is 128, not 0 — must center, else it reads as full-scale DC.
    silent_u8 = np.full(int(2 * audio.SAMPLE_RATE), 128, dtype=np.uint8)
    with pytest.raises(AudioQualityError):   # centered -> ~0 -> rejected as silence
        prepare((audio.SAMPLE_RATE, silent_u8))


def test_long_clip_capped():
    out = prepare((audio.SAMPLE_RATE, sine(40.0, audio.SAMPLE_RATE)))
    assert len(out) <= audio.MAX_DURATION_S * audio.SAMPLE_RATE + 1


def test_int16_pcm_scaled_before_gate():
    # int16 sine at amp ~0.3 full-scale -> must scale to [-1,1] before RMS,
    # otherwise the raw int RMS (~thousands) trivially passes for the wrong reason.
    f = sine(2.0, audio.SAMPLE_RATE, amp=0.3)
    pcm = (f * np.iinfo(np.int16).max).astype(np.int16)
    out = prepare((audio.SAMPLE_RATE, pcm))
    assert np.max(np.abs(out)) <= 1.0
