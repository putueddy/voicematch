# VoiceMatch — Speaker Recognition demo

Audio → ECAPA embedding → SQLite vector store → cosine similarity → decision.
A small Gradio app to show **voice biometrics**: enroll a few voices, then
identify (1:N) or verify (1:1) a clip.

- **Engine:** SpeechBrain ECAPA-TDNN (`speechbrain/spkrec-ecapa-voxceleb`), 192-d
  embeddings, CPU PyTorch.
- **UI:** Gradio (mic + file upload).
- **Storage:** SQLite (`data/voicematch.db`), survives restarts.

## Setup (do this on real internet, before demo day)

```bash
cd voicematch
uv sync                       # installs deps + downloads the ~80MB ECAPA model on first run
uv run python -c "import engine; engine.load_model()"   # pre-download/cache the model
```

Verify `data/pretrained/` is populated. **Never download on conference wifi.**

## Run

```bash
uv run python app.py          # wait for "model loaded" + "model warmed" in the log
```

Open the printed local URL (e.g. http://127.0.0.1:7860).

## Demo runbook

1. **Enroll** 2–3 speakers, 2 samples each (mic or upload). Or bulk-enroll from files:
   ```bash
   # samples/Budi/1.wav 2.wav, samples/Sari/1.wav 2.wav, samples/unknown/1.wav
   uv run python scripts/enroll_dir.py samples/      # 'unknown/' is skipped by default
   ```
2. **Identify** a held-out clip of an enrolled speaker → big green **✅ MATCH**, high score.
3. **Imposter moment:** Identify the `unknown` clip → amber **⬜ NO CONFIDENT MATCH ·
   correctly rejected**. Slide the threshold to show the accept/reject boundary move.
4. Note expected scores on your mic so the slider isn't guesswork (same-speaker cosine
   usually ~0.5–0.8, different-speaker ~0.0–0.4; default threshold 0.5).

### Say these caveats aloud
- 2–3 cooperative voices is a capability demo, not a reliability benchmark.
- Same-room/same-mic enroll+test partly shows channel match — prerecorded cross-clips help.
- No anti-spoofing: a played-back recording can pass.

## Test

```bash
uv run pytest             # fast pure-logic suite (store + audio), no model load
uv run pytest -m slow     # model shape-contract smoke test (needs model cached)
```

## Scaling notes
Brute-force cosine over a handful of speakers is instant. For thousands of
speakers, swap `store.identify` for a FAISS/Milvus index. To use the GPU, point
the `pytorch-cpu` index in `pyproject.toml` at a CUDA wheel and set
`device="cuda"` in `engine.load_model`.
