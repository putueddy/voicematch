"""VoiceMatch — Speaker Recognition demo (Gradio + ECAPA).

Cold-open path:  1. Enroll a few voices  →  2. Identify a clip
Tabs: Enroll → Identify → Verify. Defaults to Identify once speakers exist.
"""

import html
import base64
import logging
import os
import tempfile

import gradio as gr

import engine
import store
from audio import AudioQualityError, prepare

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
log = logging.getLogger("voicematch.app")

THRESHOLD_DEFAULT = 0.5  # cosine; tune on your mic before a demo (see README)
FOOTER_CSS = """
footer > .divider {
    display: none !important;
}

.vm-recorder {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    align-items: center;
    margin: 8px 0 12px;
}
.vm-recorder button {
    border: 1px solid var(--border-color-primary);
    border-radius: 8px;
    cursor: pointer;
    font-weight: 700;
    padding: 9px 14px;
}
.vm-recorder button:disabled {
    cursor: not-allowed;
    opacity: 0.55;
}
.vm-recorder audio {
    flex: 1 1 260px;
    min-width: 220px;
}
.vm-recorder-status {
    color: var(--body-text-color-subdued);
    min-width: 170px;
}
"""
RECORDER_JS = """
(() => {
  const mimeTypes = [
    "audio/webm;codecs=opus",
    "audio/webm",
    "audio/mp4"
  ];
  const sessions = new Map();

  function supportedMimeType() {
    if (!window.MediaRecorder) return "";
    return mimeTypes.find((type) => MediaRecorder.isTypeSupported(type)) || "";
  }

  function setStatus(key, text) {
    const el = document.getElementById(`${key}-status`);
    if (el) el.textContent = text;
  }

  function setButtonState(key, recording) {
    const start = document.getElementById(`${key}-start`);
    const stop = document.getElementById(`${key}-stop`);
    if (start) start.disabled = recording;
    if (stop) stop.disabled = !recording;
  }

  function setTextboxValue(id, value) {
    const root = document.getElementById(id);
    const input = root?.querySelector("textarea, input");
    if (!input) return;
    const proto = input instanceof HTMLTextAreaElement
      ? HTMLTextAreaElement.prototype
      : HTMLInputElement.prototype;
    const setter = Object.getOwnPropertyDescriptor(proto, "value")?.set;
    setter ? setter.call(input, value) : input.value = value;
    input.dispatchEvent(new InputEvent("input", { bubbles: true, data: value }));
    input.dispatchEvent(new Event("change", { bubbles: true }));
  }

  async function startRecording(key) {
    if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder) {
      setStatus(key, "Microphone recording is not supported in this browser.");
      return;
    }
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true
      }
    });
    const mimeType = supportedMimeType();
    const recorder = mimeType
      ? new MediaRecorder(stream, { mimeType })
      : new MediaRecorder(stream);
    const chunks = [];
    recorder.addEventListener("dataavailable", (event) => {
      if (event.data?.size) chunks.push(event.data);
    });
    recorder.addEventListener("stop", () => {
      stream.getTracks().forEach((track) => track.stop());
      const blob = new Blob(chunks, { type: recorder.mimeType || "audio/webm" });
      const preview = document.getElementById(`${key}-preview`);
      if (preview) {
        preview.src = URL.createObjectURL(blob);
        preview.hidden = false;
      }
      const reader = new FileReader();
      reader.addEventListener("loadend", () => {
        setTextboxValue(`${key}-data`, String(reader.result || ""));
        setStatus(key, `Recorded ${(blob.size / 1024).toFixed(0)} KB`);
      });
      reader.readAsDataURL(blob);
      setButtonState(key, false);
    });
    sessions.set(key, { recorder, stream });
    setTextboxValue(`${key}-data`, "");
    setStatus(key, "Recording...");
    setButtonState(key, true);
    recorder.start(1000);
  }

  function stopRecording(key) {
    const session = sessions.get(key);
    if (!session) return;
    if (session.recorder.state !== "inactive") session.recorder.stop();
    sessions.delete(key);
    setStatus(key, "Preparing recording...");
  }

  function clearRecording(key) {
    const session = sessions.get(key);
    if (session) {
      if (session.recorder.state !== "inactive") session.recorder.stop();
      session.stream.getTracks().forEach((track) => track.stop());
      sessions.delete(key);
    }
    const preview = document.getElementById(`${key}-preview`);
    if (preview) {
      preview.removeAttribute("src");
      preview.hidden = true;
    }
    setTextboxValue(`${key}-data`, "");
    setStatus(key, "Ready");
    setButtonState(key, false);
  }

  document.addEventListener("click", (event) => {
    const button = event.target.closest("[data-vm-recorder]");
    if (!button) return;
    event.preventDefault();
    const key = button.dataset.vmRecorder;
    if (button.dataset.vmAction === "start") {
      startRecording(key).catch((error) => {
        setButtonState(key, false);
        setStatus(key, error?.message || "Could not start microphone.");
      });
    } else if (button.dataset.vmAction === "stop") {
      stopRecording(key);
    } else if (button.dataset.vmAction === "clear") {
      clearRecording(key);
    }
  });
})();
"""


def _recorder_html(key: str) -> str:
    return f"""
    <div class="vm-recorder" aria-label="Microphone recorder">
        <button type="button" id="{key}-start" data-vm-recorder="{key}" data-vm-action="start">Record</button>
        <button type="button" id="{key}-stop" data-vm-recorder="{key}" data-vm-action="stop" disabled>Stop</button>
        <button type="button" id="{key}-clear" data-vm-recorder="{key}" data-vm-action="clear">Clear</button>
        <span id="{key}-status" class="vm-recorder-status">Ready</span>
        <audio id="{key}-preview" controls hidden></audio>
    </div>
    """


def _audio_input(label: str, key: str):
    gr.Markdown(f"**{html.escape(label)}**")
    gr.HTML(_recorder_html(key))
    upload = gr.File(
        label="Upload audio file",
        file_types=["audio"],
        type="filepath",
    )
    recorded = gr.Textbox(value="", visible="hidden", elem_id=f"{key}-data")
    return upload, recorded


def _decode_recorded_audio(data_url: str | None) -> str | None:
    if not data_url:
        return None
    header, sep, payload = data_url.partition(",")
    if sep != "," or ";base64" not in header:
        raise AudioQualityError("Recorded audio could not be decoded.")
    mime = header.removeprefix("data:").split(";", 1)[0]
    ext = {
        "audio/mp4": ".m4a",
        "audio/webm": ".webm",
        "audio/ogg": ".ogg",
        "audio/wav": ".wav",
    }.get(mime, ".webm")
    try:
        raw = base64.b64decode(payload, validate=True)
    except Exception as e:
        raise AudioQualityError("Recorded audio could not be decoded.") from e
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=ext)
    try:
        tmp.write(raw)
        return tmp.name
    finally:
        tmp.close()


def _prepare_audio(uploaded_audio, recorded_audio: str | None):
    recorded_path = _decode_recorded_audio(recorded_audio)
    try:
        return prepare(recorded_path or uploaded_audio)
    finally:
        if recorded_path:
            try:
                os.unlink(recorded_path)
            except OSError:
                pass


# ── verdict / state rendering ────────────────────────────────────────────────
def _banner(html_color: str, icon: str, headline: str, sub: str = "") -> str:
    sub_html = f"<div style='font-size:0.95rem;opacity:0.85'>{sub}</div>" if sub else ""
    return (
        f"<div style='padding:18px 22px;border-radius:12px;background:{html_color};"
        f"color:#0b0b0b;font-weight:700'>"
        f"<div style='font-size:1.6rem'>{icon}&nbsp;{headline}</div>{sub_html}</div>"
    )


def _empty_banner(msg: str) -> str:
    return (
        "<div style='padding:18px 22px;border-radius:12px;background:#eef0f2;"
        f"color:#333'>{msg}</div>"
    )


def _speaker_md() -> str:
    sp = store.list_speakers()
    if not sp:
        return "_No speakers enrolled yet._"
    # Escape names — they are user input rendered into Markdown/HTML.
    return "\n".join(
        f"- **{html.escape(s['name'])}** — {s['samples']} sample(s)" for s in sp
    )


# ── handlers ─────────────────────────────────────────────────────────────────
def do_enroll(name, uploaded_audio, recorded_audio):
    if not name or not name.strip():
        return "⚠️ Enter a name first.", _speaker_md()
    try:
        wav = _prepare_audio(uploaded_audio, recorded_audio)
    except AudioQualityError as e:
        return f"⚠️ {e}", _speaker_md()
    emb = engine.extract_embedding(wav)
    n = store.enroll(name, emb, engine.MODEL_VERSION)
    return f"✓ Enrolled **{html.escape(name.strip())}** ({n} sample(s)).", _speaker_md()


def do_identify(uploaded_audio, recorded_audio, threshold):
    if not store.list_speakers():
        return _empty_banner("Enroll a voice first → (Enroll tab)"), {}
    try:
        wav = _prepare_audio(uploaded_audio, recorded_audio)
    except AudioQualityError as e:
        return _empty_banner(f"⚠️ {e}"), {}
    emb = engine.extract_embedding(wav)
    results = store.identify(emb, engine.MODEL_VERSION, top_k=5)
    if not results:
        return _empty_banner("Enroll a voice first → (Enroll tab)"), {}
    best = results[0]
    best_name = html.escape(best["name"])
    bars = {r["name"]: max(0.0, r["score"]) for r in results}  # gr.Label renders text-safe
    if best["score"] >= threshold:
        banner = _banner("#7ee787", "✅", f"MATCH: {best_name}",
                         f"score {best['score']:.2f}  (threshold {threshold:.2f})")
    else:
        banner = _banner("#ffd866", "⬜", "NO CONFIDENT MATCH",
                         f"closest: {best_name} {best['score']:.2f}  ·  "
                         f"correctly rejected — not enrolled / below threshold")
    return banner, bars


def do_verify(name, uploaded_audio, recorded_audio, threshold):
    if not name or not name.strip():
        return _empty_banner("Enter the name to verify against.")
    try:
        wav = _prepare_audio(uploaded_audio, recorded_audio)
    except AudioQualityError as e:
        return _empty_banner(f"⚠️ {e}")
    emb = engine.extract_embedding(wav)
    score = store.verify(name, emb, engine.MODEL_VERSION)
    safe_name = html.escape(name.strip())
    if score is None:
        return _empty_banner(f"No samples enrolled for “{safe_name}” yet.")
    if score >= threshold:
        return _banner("#7ee787", "✅", f"VERIFIED: {safe_name}",
                       f"score {score:.2f}  (threshold {threshold:.2f})")
    return _banner("#ff6b6b", "❌", f"REJECTED: not {safe_name}",
                   f"score {score:.2f}  (threshold {threshold:.2f})")


def do_clear():
    store.clear_all()
    return "All enrollments cleared.", _speaker_md()


def do_delete(name):
    if name and name.strip():
        store.delete_speaker(name)
    return _speaker_md()


# ── UI ───────────────────────────────────────────────────────────────────────
def build() -> gr.Blocks:
    store.init_db()
    has_speakers = bool(store.list_speakers())

    with gr.Blocks(title="VoiceMatch") as demo:
        gr.Markdown(
            "# 🎙️ VoiceMatch — Speaker Recognition\n"
            "**1. Enroll a few voices  →  2. Identify a clip.**  "
            "_Records voiceprints for demo use only. No liveness/anti-spoofing — "
            "a recording can pass._"
        )

        with gr.Tabs(selected=("identify" if has_speakers else "enroll")):
            with gr.Tab("1 · Enroll", id="enroll"):
                en_name = gr.Textbox(label="Speaker name", placeholder="e.g. Budi")
                en_audio, en_recorded = _audio_input(
                    "Record or upload (add 2+ samples per person)", "en-audio"
                )
                en_btn = gr.Button("Enroll voice", variant="primary")
                en_status = gr.Markdown()

            with gr.Tab("2 · Identify", id="identify"):
                id_audio, id_recorded = _audio_input("Whose voice is this?", "id-audio")
                id_thresh = gr.Slider(0.0, 1.0, value=THRESHOLD_DEFAULT, step=0.01,
                                      label="Decision threshold (cosine)")
                id_btn = gr.Button("Identify", variant="primary")
                id_verdict = gr.HTML()
                id_bars = gr.Label(label="Ranked candidates", num_top_classes=5)

            with gr.Tab("Verify (1:1)", id="verify"):
                vf_name = gr.Textbox(label="Claimed name")
                vf_audio, vf_recorded = _audio_input("Is this that person?", "vf-audio")
                vf_thresh = gr.Slider(0.0, 1.0, value=THRESHOLD_DEFAULT, step=0.01,
                                      label="Decision threshold (cosine)")
                vf_btn = gr.Button("Verify", variant="primary")
                vf_verdict = gr.HTML()

        with gr.Accordion("Enrolled speakers & controls", open=True):
            sp_list = gr.Markdown(_speaker_md())
            with gr.Row():
                del_name = gr.Textbox(label="Delete speaker by name", scale=3)
                del_btn = gr.Button("Delete", scale=1)
            clear_btn = gr.Button("⚠️ Clear all enrollments", variant="stop")
            clear_status = gr.Markdown()

        # wiring
        en_btn.click(do_enroll, [en_name, en_audio, en_recorded], [en_status, sp_list])
        id_btn.click(do_identify, [id_audio, id_recorded, id_thresh], [id_verdict, id_bars])
        vf_btn.click(do_verify, [vf_name, vf_audio, vf_recorded, vf_thresh], [vf_verdict])
        del_btn.click(do_delete, [del_name], [sp_list])
        clear_btn.click(do_clear, None, [clear_status, sp_list])
        demo.load(_speaker_md, None, [sp_list])

    return demo


if __name__ == "__main__":
    log.info("loading model…")
    engine.load_model()
    build().launch(
        theme=gr.themes.Soft(),
        footer_links=["settings"],
        css=FOOTER_CSS,
        js=RECORDER_JS,
    )
