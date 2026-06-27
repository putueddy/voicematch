"""Pure-logic tests for the SQLite store — synthetic vectors, no model loaded."""

import numpy as np
import pytest

import store

DIM = store.EMB_DIM
VER = "test-v1"


def unit(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(DIM).astype(np.float32)
    return v / np.linalg.norm(v)


@pytest.fixture
def db(tmp_path):
    p = str(tmp_path / "t.db")
    store.init_db(p)
    return p


def test_enroll_new_then_append(db):
    a = unit(1)
    assert store.enroll("Budi", a, VER, db) == 1
    assert store.enroll("Budi", unit(2), VER, db) == 2   # duplicate name appends
    assert store.enroll("Sari", unit(3), VER, db) == 1
    names = {s["name"]: s["samples"] for s in store.list_speakers(db)}
    assert names == {"Budi": 2, "Sari": 1}


def test_identify_ranks_closest_first(db):
    budi = unit(10)
    store.enroll("Budi", budi, VER, db)
    store.enroll("Sari", unit(20), VER, db)
    res = store.identify(budi, VER, top_k=5, db_path=db)   # probe == Budi's sample
    assert res[0]["name"] == "Budi"
    assert res[0]["score"] == pytest.approx(1.0, abs=1e-5)
    assert res[0]["score"] >= res[1]["score"]


def test_identify_uses_max_over_samples(db):
    # A noisy first sample shouldn't sink a clean second one.
    target = unit(30)
    store.enroll("Budi", unit(31), VER, db)   # noisy
    store.enroll("Budi", target, VER, db)     # clean, == probe
    res = store.identify(target, VER, top_k=1, db_path=db)
    assert res[0]["score"] == pytest.approx(1.0, abs=1e-5)


def test_identify_empty_db_returns_list(db):
    assert store.identify(unit(1), VER, db_path=db) == []


def test_identify_skips_version_mismatch_no_crash(db):
    store.enroll("Budi", unit(40), "old-version", db)
    # Only sample is an incompatible version -> speaker skipped, never max([]).
    assert store.identify(unit(40), VER, db_path=db) == []


def test_verify(db):
    v = unit(50)
    store.enroll("Budi", v, VER, db)
    assert store.verify("Budi", v, VER, db) == pytest.approx(1.0, abs=1e-5)
    assert store.verify("Ghost", v, VER, db) is None          # unknown name
    assert store.verify("Budi", v, "old-version", db) is None  # no compatible samples


def test_delete_and_clear(db):
    store.enroll("Budi", unit(1), VER, db)
    store.enroll("Sari", unit(2), VER, db)
    store.delete_speaker("Budi", db)
    assert [s["name"] for s in store.list_speakers(db)] == ["Sari"]
    store.clear_all(db)
    assert store.list_speakers(db) == []


def test_enroll_blank_name_rejected(db):
    with pytest.raises(ValueError):
        store.enroll("  ", unit(1), VER, db)


def test_malformed_blob_skipped_not_crash(db):
    import sqlite3
    store.enroll("Budi", unit(1), VER, db)
    # Inject a corrupt (wrong-length) blob directly.
    with sqlite3.connect(db) as conn:
        sid = conn.execute("SELECT id FROM speakers WHERE name='Budi'").fetchone()[0]
        conn.execute(
            "INSERT INTO samples(speaker_id, embedding, model_version) VALUES (?,?,?)",
            (sid, b"\x00\x01\x02", VER),
        )
        conn.commit()
    # identify must skip the bad blob and still score the good one, no crash.
    res = store.identify(unit(1), VER, db_path=db)
    assert res and res[0]["name"] == "Budi"
