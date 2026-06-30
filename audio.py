"""Audio preprocessing + quality gate.

  gr.Audio(type="numpy") -> (sr, ndarray)
        │  None guard
        ▼
  int16/PCM -> float[-1,1]  ──▶  stereo -> mono  ──▶  resample to 16kHz
        │
        ▼
  trim leading/trailing silence  ──▶  normalize browser-mic gain
        │
        ▼  gate: too short OR near-silent?  ── yes ─▶ AudioQualityError
        ▼ no
  mono float32 @ 16kHz, normalized
"""

import os

import numpy as np
import torch
import torchaudio.functional as AF
from gradio import processing_utils

SAMPLE_RATE = 16000
MIN_DURATION_S = 0.75     # after trimming; browser mic captures can be low-level
MAX_DURATION_S = 30.0     # cap so a huge upload can't tie up a worker
RMS_FLOOR = 0.0015        # mean energy below this (on float[-1,1]) ~ silence
PEAK_FLOOR = 0.02         # reject tiny clicks/noise that only briefly cross RMS
TRIM_FLOOR = 0.0005       # low enough for quiet Brave/Chromium mic recordings
TARGET_RMS = 0.05         # normalize accepted quiet clips before embedding
MAX_GAIN = 30.0           # avoid amplifying barely-audible noise without bound


class AudioQualityError(Exception):
    """Raised when the clip is too short or too quiet to embed reliably."""


def _to_float_mono(sr: int, data: np.ndarray):
    arr = np.asarray(data)
    # Gradio numpy audio may be PCM int -> scale to [-1, 1] BEFORE any RMS math,
    # or the silence floor is meaningless.
    if np.issubdtype(arr.dtype, np.unsignedinteger):
        # Unsigned PCM (e.g. uint8 WAV): silence sits at the midpoint, not 0.
        info = np.iinfo(arr.dtype)
        mid = (float(info.max) + 1.0) / 2.0
        arr = (arr.astype(np.float32) - mid) / mid
    elif np.issubdtype(arr.dtype, np.integer):
        arr = arr.astype(np.float32) / float(np.iinfo(arr.dtype).max)
    else:
        arr = arr.astype(np.float32)
    if arr.ndim == 2:  # (time, channels) -> mono
        arr = arr.mean(axis=1)
    return sr, arr


def _resample(sr: int, arr: np.ndarray) -> np.ndarray:
    if sr == SAMPLE_RATE:
        return arr
    # torchaudio.functional.resample expects time as the last dim.
    t = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)).unsqueeze(0)
    out = AF.resample(t, sr, SAMPLE_RATE)
    return out.squeeze(0).numpy()


def _trim_silence(arr: np.ndarray) -> np.ndarray:
    if arr.size == 0:
        return arr
    above = np.abs(arr) > TRIM_FLOOR
    if not above.any():
        return arr[:0]
    first = int(np.argmax(above))
    last = len(above) - int(np.argmax(above[::-1]))
    return arr[first:last]


def _rms(arr: np.ndarray) -> float:
    return float(np.sqrt(np.mean(arr ** 2))) if arr.size else 0.0


def _peak(arr: np.ndarray) -> float:
    return float(np.max(np.abs(arr))) if arr.size else 0.0


def _normalize_gain(arr: np.ndarray) -> np.ndarray:
    rms = _rms(arr)
    peak = _peak(arr)
    if rms <= 0.0 or peak <= 0.0:
        return arr
    gain = min(TARGET_RMS / rms, 0.95 / peak, MAX_GAIN)
    if gain <= 1.0:
        return arr
    return arr * gain


def prepare(audio_in) -> np.ndarray:
    """audio_in: gr.Audio -> filepath, (sr, ndarray), or None.

    Returns mono float32 @ 16kHz. Raises AudioQualityError if empty/short/quiet.
    """
    if audio_in is None:
        raise AudioQualityError("No audio — record or upload a clip first.")
    if isinstance(audio_in, (str, os.PathLike)):
        try:
            sr, data = processing_utils.audio_from_file(str(audio_in))
        except Exception as e:
            raise AudioQualityError("Could not read audio file.") from e
    else:
        sr, data = audio_in
    if not isinstance(sr, (int, float)) or sr <= 0:
        raise AudioQualityError("Invalid audio sample rate.")
    sr, arr = _to_float_mono(int(sr), data)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        raise AudioQualityError("Audio is empty or corrupted.")
    arr = _resample(sr, arr)
    raw_rms = _rms(arr)
    arr = _trim_silence(arr)
    if len(arr) > MAX_DURATION_S * SAMPLE_RATE:        # cap runaway uploads
        arr = arr[: int(MAX_DURATION_S * SAMPLE_RATE)]
    duration = len(arr) / SAMPLE_RATE
    rms = _rms(arr)
    peak = _peak(arr)
    if (
        not np.isfinite(rms)
        or not np.isfinite(raw_rms)
        or duration < MIN_DURATION_S
        or raw_rms < RMS_FLOOR
        or peak < PEAK_FLOOR
    ):
        raise AudioQualityError(
            "Speech too short or too quiet — record a bit longer and louder."
        )
    arr = _normalize_gain(arr)
    return np.ascontiguousarray(arr, dtype=np.float32)
