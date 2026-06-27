"""Slow shape-contract test for the ECAPA engine. Run: uv run pytest -m slow

Loads the model (needs it cached). Asserts the embedding contract the rest of
the system relies on: a finite float32 (192,) unit vector.
"""

import numpy as np
import pytest


@pytest.mark.slow
def test_extract_embedding_contract():
    import engine
    try:
        engine.load_model()
    except Exception as e:  # model not downloaded / offline
        pytest.skip(f"model unavailable: {e}")

    wav = (0.3 * np.sin(
        2 * np.pi * 220 * np.linspace(0, 2, 2 * engine.SAMPLE_RATE, endpoint=False)
    )).astype(np.float32)

    emb = engine.extract_embedding(wav)
    assert emb.shape == (engine.EMB_DIM,)
    assert emb.dtype == np.float32
    assert np.all(np.isfinite(emb))
    assert np.linalg.norm(emb) == pytest.approx(1.0, abs=1e-4)  # L2-normalized
