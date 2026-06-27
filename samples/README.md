# Sample clips for the demo

Drop short recordings here, one subfolder per speaker, then bulk-enroll:

```
samples/
  Budi/    1.wav  2.wav
  Sari/    1.wav  2.wav
  unknown/ 1.wav        # imposter clip — NOT enrolled (used for the rejection demo)
```

```bash
uv run python scripts/enroll_dir.py samples/   # 'unknown/' is skipped by default
```

Audio files (`*.wav`, `*.mp3`, `*.flac`) are gitignored — record your own.
3–5 seconds of clear speech per clip works well.
