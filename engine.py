"""ECAPA-TDNN speaker embedding engine.

  audio (mono float32 @16kHz)
        │
        ▼
  EncoderClassifier.encode_batch  ──▶  [1, 1, 192]
        │ reshape(-1) + L2-normalize
        ▼
  192-d unit vector (cosine == dot product)
"""

import logging
import threading
import time

import numpy as np
import torch
from speechbrain.inference import EncoderClassifier

log = logging.getLogger("voicematch.engine")

MODEL_SOURCE = "speechbrain/spkrec-ecapa-voxceleb"
# Bump this whenever the model / preprocessing / normalization changes so old
# voiceprints in the DB are skipped instead of silently compared against a
# different embedding space.
MODEL_VERSION = "ecapa-voxceleb-v1"
SAMPLE_RATE = 16000
EMB_DIM = 192

_classifier = None
_load_lock = threading.Lock()


def load_model(savedir: str = "data/pretrained") -> EncoderClassifier:
    """Load ECAPA once and pre-warm it (the first real inference is slow).

    Double-checked locking so concurrent first requests don't load twice.
    """
    global _classifier
    if _classifier is not None:
        return _classifier
    with _load_lock:
        if _classifier is not None:
            return _classifier
        t0 = time.time()
        _classifier = EncoderClassifier.from_hparams(
            source=MODEL_SOURCE,
            savedir=savedir,
            run_opts={"device": "cpu"},
        )
        log.info("model loaded in %.1fs", time.time() - t0)
        # Pre-warm: one dummy inference so the first user click isn't a
        # multi-second "is it broken?" pause.
        extract_embedding(np.zeros(SAMPLE_RATE, dtype=np.float32))
        log.info("model warmed")
    return _classifier


def extract_embedding(wav: np.ndarray) -> np.ndarray:
    """wav: mono float32 @ 16kHz. Returns an L2-normalized 192-d float32 vector."""
    if _classifier is None:
        load_model()
    # SpeechBrain treats 2D input as [batch, time] -> pass [1, time].
    x = torch.from_numpy(np.ascontiguousarray(wav, dtype=np.float32)).unsqueeze(0)
    t0 = time.time()
    with torch.inference_mode():
        # normalize=False: SpeechBrain's `normalize` is mean/variance embedding
        # normalization, NOT L2. We do our own L2 below. Do not "fix" this.
        emb = _classifier.encode_batch(x, normalize=False)
    emb = emb.reshape(-1).detach().cpu().float().numpy()
    # Explicit checks (not assert — assert is stripped under `python -O`).
    if emb.shape != (EMB_DIM,):
        raise ValueError(f"unexpected embedding shape {emb.shape}")
    if not np.all(np.isfinite(emb)):
        raise ValueError("model produced a non-finite embedding")
    norm = float(np.linalg.norm(emb))
    if norm == 0.0:
        raise ValueError("model produced a zero embedding")
    emb = emb / norm
    log.info("embedding in %.0fms", (time.time() - t0) * 1000)
    return emb.astype(np.float32)
