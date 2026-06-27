"""Bulk-enroll speakers from a folder of audio clips.

Layout:
    samples/
      Budi/   1.wav  2.wav
      Sari/   1.wav  2.wav
      unknown/ 1.wav        # for the imposter-rejection demo (don't enroll this one)

Usage:
    uv run python scripts/enroll_dir.py samples/
    uv run python scripts/enroll_dir.py samples/ --skip unknown
"""

import argparse
import glob
import os
import sys

import torchaudio

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import engine  # noqa: E402
import store  # noqa: E402
from audio import AudioQualityError, prepare  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", help="folder with one subdir per speaker")
    ap.add_argument("--skip", nargs="*", default=["unknown"],
                    help="subdir names to NOT enroll (default: unknown)")
    args = ap.parse_args()

    engine.load_model()
    store.init_db()

    for name in sorted(os.listdir(args.root)):
        d = os.path.join(args.root, name)
        if not os.path.isdir(d) or name in args.skip:
            continue
        clips = sorted(glob.glob(os.path.join(d, "*.wav"))
                       + glob.glob(os.path.join(d, "*.mp3"))
                       + glob.glob(os.path.join(d, "*.flac")))
        for path in clips:
            wave, sr = torchaudio.load(path)        # [channels, time]
            mono = wave.mean(dim=0).numpy()         # [time]
            try:
                wav = prepare((sr, mono))
            except AudioQualityError as e:
                print(f"  skip {os.path.basename(path)}: {e}")
                continue
            emb = engine.extract_embedding(wav)
            n = store.enroll(name, emb, engine.MODEL_VERSION)
            print(f"enrolled {name} <- {os.path.basename(path)} ({n} samples)")


if __name__ == "__main__":
    main()
