"""GGF Spokesman — talking avatars powered by local LTX 2.5 inference."""

from __future__ import annotations

import os
import shutil
import threading
import uuid
from pathlib import Path
from urllib.request import Request, urlopen

import gradio as gr

from audio_tools import audio_info, parse_time, read_selection
from network_settings import read_settings, save_settings, verify_login, launch_access_servers, install_upload_disconnect_handling
from runtime import MODEL_ROOT, OUTPUT_ROOT, WORKER, model_status
from matte_tools import ALPHA_REPO, adapter_ready, adapter_status, check_adapter_access, download_adapter
from server_controls import ServerControls, add_server_controls, register_servers


TITLE = "GGF Spokesman"
SERVER_CONTROLS = ServerControls(lambda: [WORKER.lock], WORKER.stop)
LOCAL_VERSION = (Path(__file__).with_name("VERSION")).read_text(encoding="utf-8").strip()
VERSION_URLS = (
    "https://codeberg.org/Cognibuild/LTX25-Core-Studio/raw/branch/main/VERSION",
    "https://raw.githubusercontent.com/gjnave/LTX25-Core-Studio/main/VERSION",
)
ACTIVE_MODE = "local"
ACTIVE_URL = ""
ACTIVE_LOCAL_URL = ""
SIZES = {
    "Fast · 768 × 512": (768, 512),
    "Fast portrait · 512 × 768": (512, 768),
    "Landscape · 1024 × 576": (1024, 576),
    "Landscape · 1152 × 640": (1152, 640),
    "Landscape · 1280 × 704": (1280, 704),
    "Portrait · 768 × 1152": (768, 1152),
}
DURATIONS = {
    "2 seconds · 49 frames": 49,
    "4 seconds · 97 frames": 97,
    "5 seconds · 121 frames": 121,
    "6 seconds · 145 frames": 145,
    "8 seconds · 193 frames": 193,
    "10 seconds · 241 frames": 241,
    "15 seconds · 361 frames (experimental)": 361,
    "20 seconds · 481 frames (experimental)": 481,
    "30 seconds · 721 frames (experimental)": 721,
    "45 seconds · 1081 frames (experimental)": 1081,
    "60 seconds · 1441 frames (experimental)": 1441,
}
DURATION_HELP = "Choose a preset or type seconds (90) or minutes:seconds (2:00). Longer clips need more memory and time."


def duration_frames(duration):
    """Accept existing presets or a custom duration; align to LTX's 8*k+1 frames."""
    if duration in DURATIONS:
        return DURATIONS[duration]
    try:
        seconds = parse_time(duration, "Clip length")
        if seconds is None or seconds < 1:
            raise ValueError("Clip length must be at least one second.")
        return round(seconds * 3) * 8 + 1
    except (ValueError, OverflowError) as error:
        raise gr.Error(str(error)) from error


def lora_choices():
    root = MODEL_ROOT / "loras"
    return [("Off · base model", "")] + [
        (path.name, path.name) for path in sorted(root.glob("*.safetensors")) if path.is_file()
    ]


def refresh_loras(selected):
    choices = lora_choices()
    return gr.update(choices=choices, value=selected if selected in dict(choices).values() else "")


def import_lora(upload):
    if not upload:
        raise gr.Error("Choose an LTX 2.5 LoRA .safetensors file first.")
    source = Path(upload)
    if source.suffix.lower() != ".safetensors":
        raise gr.Error("Only .safetensors LoRAs are supported.")
    try:
        from safetensors import safe_open
        with safe_open(str(source), framework="pt", device="cpu") as weights:
            if not any("lora" in key.lower() for key in weights.keys()):
                raise ValueError("This file does not contain recognizable LoRA weights.")
        root = MODEL_ROOT / "loras"
        root.mkdir(parents=True, exist_ok=True)
        destination = root / f"{source.stem}-{uuid.uuid4().hex[:8]}.safetensors"
        with source.open("rb") as src, destination.open("xb") as dst:
            shutil.copyfileobj(src, dst)
    except Exception as error:
        raise gr.Error(f"Could not import LoRA: {error}") from error
    return gr.update(choices=lora_choices(), value=destination.name), "LoRA imported and selected. Add any required trigger words to your generation prompt."


def audio_description(path):
    if not path:
        return "Upload a song, then type a start and end time below."
    try:
        _, seconds = audio_info(path)
        return f"Uploaded audio: **{seconds:.2f} seconds**. Times accept `12.5` or `1:12.5`."
    except Exception as error:
        return f"Could not read the uploaded audio: {error}"


def preview_audio(path, start, end):
    if not path:
        raise gr.Error("Upload an audio file first.")
    try:
        samples, sample_rate, (first, last, _) = read_selection(path, start, end)
    except Exception as error:
        raise gr.Error(str(error)) from error
    return gr.update(value=(sample_rate, samples), visible=True), f"Previewing {first:.2f}–{last:.2f} seconds."


def duration_advice(duration):
    try:
        frames = duration_frames(duration)
    except gr.Error:
        return "Enter clip length in seconds (90) or minutes:seconds (2:00)."
    if frames > 241:
        return (
            "**Long clip (one continuous pass).** Longer videos use more GPU "
            "and system memory than a 10-second clip, take several minutes, "
            "or fail. Try Fast size and turn off the detail pass first. "
            "A memory error releases the worker so you can retry."
        )
    return "Choose a preset through one minute, or type your own longer duration."


def generate(image, audio, audio_start, audio_end, prompt, size, duration, detail_pass, seed, lora_name="", lora_strength=1.0, progress=gr.Progress()):
    if not image:
        raise gr.Error("Upload a first-frame image.")
    width, height = SIZES[size]
    frames = duration_frames(duration)
    progress(0.02, desc="Starting app-local LTX core")
    stages = {
        "Loading": 0.08, "Encoding": 0.2, "Generating": 0.3,
        "Upscaling": 0.65, "Decoding": 0.9,
    }

    def on_event(message):
        value = next((amount for key, amount in stages.items() if message.startswith(key)), 0.15)
        progress(value, desc=message)

    try:
        result = WORKER.request({
            "image_path": image,
            "lora_name": lora_name or "",
            "lora_strength": lora_strength,
            "audio_path": audio or "",
            "audio_start": audio_start,
            "audio_end": audio_end,
            "prompt": (prompt or "").strip(),
            "width": width,
            "height": height,
            "frames": frames,
            "fps": 24,
            "seed": int(seed),
            "detail_pass": bool(detail_pass),
            "output_dir": str(OUTPUT_ROOT),
        }, on_event)
    except Exception as error:
        raise gr.Error(str(error)) from error
    progress(1, desc="Saved")
    source = "uploaded audio" if result["used_uploaded_audio"] else "model-generated audio"
    details = (
        f"Saved: {result['output']}\n"
        f"{result['width']} × {result['height']} · {result['frames']} frames at {result['fps']} fps · {source}\n"
        f"Seed: {result['seed']} · Total: {result['total_seconds']:.1f} s "
        f"(initial model load: {result['load_seconds']:.1f} s)"
    )
    return result["output"], details


def _generate_new_mode(mode, image, audio, audio_start, audio_end, prompt,
                       size, duration, detail_pass, seed, progress, lora_name="", lora_strength=1.0):
    if mode == "text_video" and not (prompt or "").strip():
        raise gr.Error("Describe the video you want to create.")
    if mode == "audio_video" and not audio:
        raise gr.Error("Upload an audio track.")
    width, height = SIZES[size]
    frames = duration_frames(duration)
    progress(0.02, desc="Starting app-local LTX core")
    stages = {
        "Loading": 0.08, "Encoding": 0.2, "Generating": 0.3,
        "Upscaling": 0.65, "Decoding": 0.9,
    }

    def on_event(message):
        value = next((amount for key, amount in stages.items() if message.startswith(key)), 0.15)
        progress(value, desc=message)

    try:
        result = WORKER.request({
            "mode": mode,
            "lora_name": lora_name or "",
            "lora_strength": lora_strength,
            "image_path": image or "",
            "audio_path": audio or "",
            "audio_start": audio_start,
            "audio_end": audio_end,
            "prompt": (prompt or "").strip(),
            "width": width,
            "height": height,
            "frames": frames,
            "fps": 24,
            "seed": int(seed),
            "detail_pass": bool(detail_pass),
            "output_dir": str(OUTPUT_ROOT),
        }, on_event)
    except Exception as error:
        raise gr.Error(str(error)) from error
    progress(1, desc="Saved")
    source = "uploaded audio" if result["used_uploaded_audio"] else "model-generated audio"
    details = (
        f"Saved: {result['output']}\n"
        f"{result['width']} × {result['height']} · {result['frames']} frames at {result['fps']} fps · {source}\n"
        f"Seed: {result['seed']} · Total: {result['total_seconds']:.1f} s "
        f"(initial model load: {result['load_seconds']:.1f} s)"
    )
    return result["output"], details


def generate_text(prompt, size, duration, detail_pass, seed, lora_name="", lora_strength=1.0, progress=gr.Progress()):
    return _generate_new_mode("text_video", "", "", "0", "", prompt,
                              size, duration, detail_pass, seed, progress, lora_name, lora_strength)


def generate_audio_only(audio, audio_start, audio_end, prompt,
                        size, duration, detail_pass, seed, lora_name="", lora_strength=1.0, progress=gr.Progress()):
    return _generate_new_mode("audio_video", "", audio, audio_start, audio_end,
                              prompt, size, duration, detail_pass, seed, progress, lora_name, lora_strength)


def generate_image_only(image, prompt, size, duration, detail_pass, seed,
                        lora_name="", lora_strength=1.0, progress=gr.Progress()):
    if not image:
        raise gr.Error("Upload a first-frame image.")
    return _generate_new_mode("image_audio", image, "", "0", "", prompt,
                              size, duration, detail_pass, seed, progress, lora_name, lora_strength)


def send_to_background(video):
    if isinstance(video, (tuple,list)):
        video = video[0]
    if not video or not Path(video).is_file():
        raise gr.Error('Generate a video first, then send it to Background Removal.')
    return video, gr.update(selected='background-removal')


def download_background_adapter(token):
    yield 'Checking access and downloading the optional adapter… partial downloads resume automatically.', '',gr.update(interactive=False)
    try:
        message = download_adapter(MODEL_ROOT,token)
    except Exception as error:
        yield str(error),'',gr.update(interactive=False)
        return
    yield message, '',gr.update(interactive=False)


def check_background_access(token):
    if adapter_ready(MODEL_ROOT):
        return 'Background Removal adapter already installed. No login is needed to use it.',gr.update(interactive=False)
    access=check_adapter_access(token)
    return access['message'],gr.update(interactive=access['allowed'])


def refresh_background_status():
    return adapter_status(MODEL_ROOT),gr.update(interactive=False)


def background_login_changed():
    return 'Click Check access to verify this account before downloading.',gr.update(interactive=False)


def generate_background(video, background, size, start, duration, seed, transparent, progress=gr.Progress()):
    if not video or not Path(video).is_file():
        raise gr.Error('Upload a video and wait for its preview first.')
    if not adapter_ready(MODEL_ROOT):
        raise gr.Error('Download the optional adapter in this tab first.')
    yield None,gr.update(value=None,visible=False),gr.update(value=None,visible=False),'Starting background removal…'
    def on_event(message):
        try:
            progress(0,desc=message)
        except Exception:
            pass
    try:
        result = WORKER.request({
            'mode':'alpha_matte','video_path':video,'background_path':background,
            'short_edge':int(size),'start':float(start),'duration':float(duration),
            'seed':int(seed),'transparent':bool(transparent),'output_dir':str(OUTPUT_ROOT),
        },on_event)
    except Exception as error:
        raise gr.Error(str(error)) from None
    message = (f"Saved to outputs · {result['width']} × {result['height']} · "
               f"{result['frames']} frames · {result['total_seconds']:.1f} s. "
               'Original audio retained. Checkerboard indicates transparency when no background image is supplied.')
    yield result['preview'],gr.update(value=result.get('transparent'),visible=bool(result.get('transparent'))),gr.update(value=result['mask'],visible=True),message


def release_models():
    WORKER.stop()
    return "Models released from GPU memory. Saved videos remain on disk."


def check_for_updates():
    from update_app import check_update
    return check_update()


def update_and_restart():
    from update_app import start_restart
    if not WORKER.lock.acquire(blocking=False):
        return 'Finish the current generation before updating.'
    try:
        WORKER.stop()
        start_restart()
    except Exception as error:
        WORKER.lock.release()
        return f'Update could not start: {error}'
    timer=threading.Timer(3,lambda: os._exit(0))
    timer.daemon=True
    timer.start()
    return 'Updating and restarting. The local app will reopen; temporary public phone links may change.'


def save_network_mode(mode, username, password):
    try:
        saved = save_settings(mode, username, password)
    except ValueError as error:
        raise gr.Error(str(error)) from error
    label = {"local": "Local only", "lan": "Local network", "public": "Temporary public link"}[saved["mode"]]
    login_note = f"Remote login: **{saved['username']}**." if saved["digest"] else "**No login required.**"
    return f"Saved **{label}**. {login_note} Close this server and start `run.bat` again to apply it. The current link stays unchanged until restart.", ""


def active_network_status():
    label = {"local": "Local only", "lan": "Local network", "public": "Temporary public link"}[ACTIVE_MODE]
    return (f"**Running mode:** {label}  \n**Local app (no login):** {ACTIVE_LOCAL_URL or 'Starting...'}  \n"
            f"**Shared address:** {ACTIVE_URL if ACTIVE_MODE != 'local' and ACTIVE_URL != ACTIVE_LOCAL_URL else 'Not active'}")


CSS = """
body, .gradio-container { background: #071020 !important; color: #e9f1ff !important; }
.gradio-container { max-width: 1440px !important; }
.ggf-hero { padding: 26px 32px; border: 1px solid #37516e; border-radius: 18px;
  background: linear-gradient(110deg,#0d1c32,#192451); margin: 8px 0 22px; }
.ggf-kicker { color: #ffbf42; letter-spacing: .15em; font-size: 12px; font-weight: 800; }
.ggf-title { color: #ffb536; font-size: 42px; font-weight: 800; margin: 5px 0; }
.ggf-sub { color: #dce9ff; font-size: 16px; margin: 6px 0 16px; }
.ggf-links a { color: #89caff !important; margin-right: 23px; font-weight: 650; }
.ggf-powered, .ggf-powered p { color: #9fb1cb !important; font-size: 12px; }
#generate, #generate-matte { background: #ffbb40 !important; color: #081321 !important; font-weight: 800 !important; }
#studio-tabs [role="tablist"] { gap: 6px; padding: 8px 0 12px; border-color: #37516e; }
#studio-tabs button[role="tab"] {
  color: #e9f1ff !important; background: #172842 !important;
  border: 1px solid #45607f !important; border-radius: 8px;
  padding: 10px 16px; min-height: 44px; font-weight: 650; opacity: 1;
}
#studio-tabs button[role="tab"][aria-selected="true"] {
  color: #081321 !important; background: #ffbb40 !important; border-color: #ffbb40 !important;
}
#studio-tabs button[role="tab"]:hover { border-color: #ffbb40 !important; }
#studio-tabs button[role="tab"]:focus-visible { outline: 2px solid #89caff; outline-offset: 2px; }
#studio-tabs .overflow-menu > button,
#studio-tabs .overflow-dropdown button {
  color: #e9f1ff !important; background: #172842 !important;
  min-height: 44px; border-radius: 6px; padding: 10px 12px;
}
#studio-tabs .overflow-dropdown { background: #172842 !important; border: 1px solid #45607f !important; }
#studio-tabs .overflow-dropdown button:hover { background: #284365 !important; }
.ggf-intro, .ggf-intro h3, .ggf-intro p { color: #e9f1ff !important; }
#studio-tabs > .tabitem { border-color: #37516e; }
@media (max-width: 600px) {
  #studio-tabs button[role="tab"] { padding: 10px 12px; font-size: 14px; }
  .ggf-hero { padding: 18px; margin-bottom: 12px; }
  .ggf-title { font-size: 30px; }
}
"""


import base64,sys,json,hashlib
CSS += '\n.ggf3{background:linear-gradient(135deg,#0b1220,#172554);border:1px solid #334a6b;border-radius:18px;display:grid;grid-template-columns:1.4fr 1fr auto;gap:20px;align-items:center;padding:25px 28px;color:#dbeafe}\n.ggf3 small,.ggf3 h1,.ggf3 span{color:#f5b942!important;font-weight:800}.ggf3 small{letter-spacing:.14em}.ggf3 h1{font-size:clamp(28px,4vw,44px);margin:.15em 0}.ggf3 p{color:#dbeafe!important;margin-bottom:.7em}\n.ggf3 strong{text-align:center;color:#f4f7fc!important;font-size:1.6rem;line-height:1.25}.ggf3 img{width:120px;aspect-ratio:1;object-fit:contain}.ggf3 a{color:#9dcbff!important;text-decoration:underline;margin-right:12px;display:inline-block}.ggf3 a:focus-visible{outline:2px solid #f5b942}\n@media(max-width:900px){.ggf3{grid-template-columns:1fr auto}.ggf3 img{grid-area:1/2;width:96px}.ggf3 strong{grid-column:1/-1}}\n@media(max-width:680px){.ggf3{padding:18px;gap:12px}.ggf3>div{grid-column:1/-1}.ggf3 img{grid-area:2/2;width:72px}.ggf3 strong{grid-column:1;font-size:1.25rem}}\n'
def get_models(token,progress=gr.Progress()):
    from huggingface_hub import hf_hub_download
    if not WORKER.lock.acquire(blocking=False):
        return 'Finish generation first.', ''
    try:
        WORKER.stop()
        for item in json.loads(Path(__file__).with_name('models.json').read_bytes()):
            path=MODEL_ROOT/item['path']
            if not path.exists():
                progress(0,desc='Downloading '+path.name)
                hf_hub_download(item['repo'], item['filename'], revision=item['revision'],
                                local_dir=MODEL_ROOT, token=(token or '').strip() or None)
            progress(0,desc='Verifying '+path.name)
            h=hashlib.sha256()
            with path.open('rb') as stream:
                for block in iter(lambda:stream.read(4*1024**2),b''):h.update(block)
            if h.hexdigest()!=item['sha256']:
                return 'Checksum failed. The file was preserved for inspection. '+path.name, ''
        return model_status(), ''
    except Exception as exc:
        return 'Check LTX-2.5 access, your network and disk space. Retry to resume. '+type(exc).__name__, ''
    finally:
        WORKER.lock.release()

def build_demo(public_preview=False):
    install_upload_disconnect_handling()
    with gr.Blocks(title=f"Get Going Fast · {TITLE}") as demo:
        logo=base64.b64encode(Path(__file__).with_name("ggf-brain-logo.png").read_bytes()).decode()
        gr.HTML(f"""<header class="ggf3"><div><small>GET GOING FAST · LOCAL AI</small>
            <h1>LTX Spokesman</h1><p>Create a talking avatar from a photo and a voice.</p>
            <a href="https://getgoingfast.pro/tools/spokesman/" target="_blank" rel="noopener">GetGoingFast.pro ↗</a>
            <a href="https://youtube.com/@TheAIHobbyGuy" target="_blank" rel="noopener">TheAIHobbyGuy ↗</a></div>
            <strong>Your Time Is Limited.<br><span>Get Going Fast.</span></strong>
            <img src="data:image/png;base64,{logo}" alt="Get Going Fast brain logo"></header>""")
        if public_preview:
            gr.Markdown("**Temporary public preview:** no login is required. Do not upload private media to this shared test link.")
        with gr.Tabs(selected="lip-sync", elem_id="studio-tabs") as tabs:
          with gr.Tab("Lip Sync", id="lip-sync", elem_id="tab-lip-sync"):
            gr.Markdown("### Lip Sync\nAnimate a person or character using a reference image and speech or music. Use only media you have the right and consent to edit.", elem_classes="ggf-intro")
            with gr.Row():
                with gr.Column(scale=1):
                    image = gr.Image(label="Person or character · reference image", type="filepath", sources=["upload", "clipboard"], height=320)
                with gr.Column(scale=1):
                    audio = gr.Audio(label="Speech or music · leave blank to generate sound", type="filepath", sources=["upload"], format="wav", editable=False)
                    audio_details = gr.Markdown(audio_description(None))
                    with gr.Row():
                        audio_start = gr.Textbox(label="Start time", value="0", placeholder="0 or 1:12.5")
                        audio_end = gr.Textbox(label="End time · blank = file end", value="", placeholder="e.g. 1:17.5")
                    with gr.Row():
                        preview_button = gr.Button("Preview selected audio")
                        audio_preview_note = gr.Markdown("")
                    audio_preview = gr.Audio(label="Selected audio preview", interactive=False, visible=False)
            with gr.Row():
                size = gr.Dropdown(label="Output size", choices=list(SIZES), value="Fast · 768 × 512")
                duration = gr.Dropdown(label="Clip length", choices=list(DURATIONS), value="4 seconds · 97 frames", allow_custom_value=True, info=DURATION_HELP)
            with gr.Accordion("Motion and quality (optional)", open=False):
                prompt = gr.Textbox(label="Motion and sound prompt · optional", lines=3,
                                placeholder="Blank lets the model choose motion from your reference image.")
                detail_pass = gr.Checkbox(label="High-detail second pass (slower, full selected size)", value=True)
                seed = gr.Number(label="Seed (-1 = random)", value=-1, precision=0)
                duration_note = gr.Markdown(duration_advice("4 seconds · 97 frames"))
            duration.change(duration_advice, inputs=duration, outputs=duration_note)
            generate_button = gr.Button("Generate lip-sync video", variant="primary", elem_id="generate")
            output = gr.Video(label="Output", interactive=False)
            send_lip = gr.Button('Send to Background Removal', variant='secondary')
            audio.change(audio_description, inputs=audio, outputs=audio_details)
            preview_button.click(preview_audio, [audio, audio_start, audio_end], [audio_preview, audio_preview_note])
          with gr.Tab("Audio to Video", id="audio-video", elem_id="tab-audio-video"):
            gr.Markdown("### Audio to Video\nUpload audio and describe the visuals. The original audio is kept in the result.", elem_classes="ggf-intro")
            audio_only = gr.Audio(label="Audio track", type="filepath", sources=["upload"], format="wav", editable=False)
            audio_only_prompt = gr.Textbox(label="What should the video show?", lines=3,
                placeholder="A singer performs on a warmly lit stage, moving in time with the music.")
            with gr.Accordion("Trim audio (optional)", open=False):
                with gr.Row():
                    audio_only_start = gr.Textbox(label="Start time", value="0", placeholder="0 or 1:12.5")
                    audio_only_end = gr.Textbox(label="End time · blank = file end", value="")
                audio_only_preview_button = gr.Button("Preview selected audio")
                audio_only_preview = gr.Audio(label="Selected audio preview", interactive=False, visible=False)
                audio_only_preview_note = gr.Markdown("")
            with gr.Row():
                audio_only_size = gr.Dropdown(label="Shape and size", choices=list(SIZES), value="Fast · 768 × 512")
                audio_only_duration = gr.Dropdown(label="Clip length", choices=list(DURATIONS), value="4 seconds · 97 frames", allow_custom_value=True, info=DURATION_HELP)
            with gr.Accordion("Optional quality and seed", open=False):
                audio_only_detail = gr.Checkbox(label="Full-size detail pass (turn off for a half-size quick preview)", value=True)
                audio_only_seed = gr.Number(label="Seed (-1 = random)", value=-1, precision=0)
            audio_only_generate = gr.Button("Create video from audio", variant="primary", elem_id="generate-audio")
            audio_only_output = gr.Video(label="Your video", interactive=False)
            send_audio = gr.Button('Send to Background Removal', variant='secondary')
            audio_only_preview_button.click(preview_audio, [audio_only, audio_only_start, audio_only_end],
                                            [audio_only_preview, audio_only_preview_note])
          with gr.Tab("Text to Video", id="text-video", elem_id="tab-text-video"):
            gr.Markdown("### Text to Video\nDescribe a short scene; the app creates video and sound. No reference image is needed.", elem_classes="ggf-intro")
            text_prompt = gr.Textbox(label="What should happen?", lines=4,
                placeholder="A golden retriever runs through a sunny meadow. The camera follows at ground level. Birds chirp softly.")
            with gr.Row():
                text_size = gr.Dropdown(label="Shape and size", choices=list(SIZES), value="Fast · 768 × 512")
                text_duration = gr.Dropdown(label="Clip length", choices=list(DURATIONS), value="4 seconds · 97 frames", allow_custom_value=True, info=DURATION_HELP)
            with gr.Accordion("Optional quality and seed", open=False):
                text_detail = gr.Checkbox(label="Full-size detail pass (turn off for a half-size quick preview)", value=True)
                text_seed = gr.Number(label="Seed (-1 = random)", value=-1, precision=0)
            text_generate = gr.Button("Create video", variant="primary", elem_id="generate-text")
            text_output = gr.Video(label="Your video", interactive=False)
            send_text = gr.Button('Send to Background Removal', variant='secondary')
          with gr.Tab("Image to Video", id="image-video", elem_id="tab-image-video"):
            gr.Markdown("### Image to Video\nUpload a still image and describe how it should move. Sound is generated automatically.", elem_classes="ggf-intro")
            image_only = gr.Image(label="Starting image", type="filepath", sources=["upload", "clipboard"], height=320)
            image_prompt = gr.Textbox(label="Motion (optional)", lines=3,
                placeholder="The subject turns toward the camera while a light breeze moves their hair.")
            with gr.Row():
                image_size = gr.Dropdown(label="Shape and size", choices=list(SIZES), value="Fast · 768 × 512")
                image_duration = gr.Dropdown(label="Clip length", choices=list(DURATIONS), value="4 seconds · 97 frames", allow_custom_value=True, info=DURATION_HELP)
            with gr.Accordion("Optional quality and seed", open=False):
                image_detail = gr.Checkbox(label="Full-size detail pass (turn off for a half-size quick preview)", value=True)
                image_seed = gr.Number(label="Seed (-1 = random)", value=-1, precision=0)
            image_generate = gr.Button("Animate image", variant="primary", elem_id="generate-image")
            image_output = gr.Video(label="Your video", interactive=False)
            send_image = gr.Button('Send to Background Removal', variant='secondary')
          with gr.Tab('Background Removal', id='background-removal', elem_id='tab-background-removal'):
            gr.Markdown('### Background Removal\nUpload a video or send one from another tab. The model automatically isolates the foreground; no prompt or painted mask is needed.',elem_classes='ggf-intro')
            with gr.Accordion('Optional adapter download · 1.3 GB',open=not adapter_ready(MODEL_ROOT)):
                matte_install_status = gr.Markdown(adapter_status(MODEL_ROOT))
                gr.Markdown(f'**One-time access setup**\n\n'
                            f'1. [Open the Alpha Gen model page](https://huggingface.co/{ALPHA_REPO}), sign in, and choose **Agree and access** or request access.\n'
                            '2. [Create a read token](https://huggingface.co/settings/tokens) using **the same account**. Paste it below, or leave blank to use a Hugging Face login already saved on this PC.\n'
                            '3. Click **Check access**. Download becomes available after Hugging Face confirms permission. If approval is pending, check again once approved.\n\n'
                            'Signing in through your phone/browser alone does not sign this PC app in. The adapter reuses your existing LTX models.')
                matte_token = gr.Textbox(label='Hugging Face read token · blank uses this PC’s saved login',type='password',value='',info='The app does not save this token. Fine-grained tokens must allow reading this gated model.')
                matte_check_access = gr.Button('Check access',variant='secondary')
                matte_download = gr.Button('Download Background Removal adapter',variant='secondary',interactive=False)
                matte_refresh = gr.Button('Refresh adapter status',variant='secondary')
            with gr.Row():
                matte_video = gr.Video(label='Your video',sources=['upload'],height=320)
                matte_background = gr.Image(label='New background · optional',type='filepath',sources=['upload','clipboard'],height=320)
            matte_size = gr.Dropdown(label='Processing size · keeps the video shape',choices=[('Fast · 384 short edge',384),('Balanced · 512 short edge',512),('Larger · 768 short edge',768),('Original size',0)],value=384)
            with gr.Accordion('Clip range and downloads (optional)',open=False):
                with gr.Row():
                    matte_start = gr.Number(label='Start (seconds)',value=0,minimum=0)
                    matte_duration = gr.Number(label='Duration (seconds) · 0 = to end',value=0,minimum=0)
                matte_seed = gr.Number(label='Seed (-1 = random)',value=-1,precision=0)
                matte_transparent = gr.Checkbox(label='Also save transparent WebM video',value=True)
            gr.Markdown('Longer clips are processed in short sections. Fast size is recommended for a first try. Section joins may need review.')
            matte_generate = gr.Button('Remove background',variant='primary',elem_id='generate-matte')
            matte_output = gr.Video(label='Preview · original audio retained',interactive=False,height=360)
            with gr.Row():
                matte_webm = gr.DownloadButton('Download transparent video',visible=False)
                matte_mask = gr.DownloadButton('Download mask video',visible=False)
            matte_result = gr.Markdown('Upload a video or send over a generated result.')
          with gr.Tab("Settings", id="settings", elem_id="tab-settings"):
            gr.Markdown("### Settings\nOptional LoRA, app updates, network access, and GPU status.", elem_classes="ggf-intro")
            with gr.Accordion("LoRA (optional · creation tabs)", open=True):
                gr.Markdown("Use an **LTX 2.5-compatible model LoRA**. Off keeps the original model unchanged. Your selection applies to the four creation tabs. Background Removal uses its own adapter and restores your selection afterward. Add the LoRA's trigger words to your prompt if required; other model families are not supported.")
                lora_name = gr.Dropdown(label="LoRA", choices=lora_choices(), value="")
                lora_strength = gr.Slider(label="LoRA strength · 0 disables it", minimum=-2, maximum=2, value=1.0, step=0.05)
                gr.Button("Refresh LoRA list").click(refresh_loras, lora_name, lora_name)
                gr.Markdown("Upload a .safetensors file below, or copy it into the app's `models/loras` folder and refresh the list. LoRAs can increase memory use and change quality.")
                lora_upload = gr.File(label="Upload LoRA", file_types=[".safetensors"], type="filepath")
                lora_note = gr.Markdown("")
                gr.Button("Import and select LoRA").click(import_lora, lora_upload, [lora_name, lora_note], concurrency_limit=1)
            with gr.Accordion("Models",open=True):
                gr.Markdown("Request [LTX-2.5 access](https://huggingface.co/Lightricks/LTX-2.5) first. The five model files total about 40 GB.")
                access_token=gr.Textbox(label="Hugging Face read token if needed",type="password")
                model_result=gr.Textbox(label="Installation",interactive=False)
                gr.Button("Download and verify models").click(get_models,access_token,[model_result,access_token],api_name=False)
            with gr.Accordion("Generation details and GPU memory", open=False):
                details = gr.Textbox(label="Last saved file and timing", lines=3, interactive=False)
                status = gr.Textbox(label="Model status", value=model_status, lines=7, interactive=False)
                with gr.Row():
                    gr.Button("Refresh model status").click(model_status, outputs=status)
            add_server_controls(SERVER_CONTROLS)
            with gr.Accordion("App updates", open=False):
                update_result = gr.Markdown(f"Installed version: **{LOCAL_VERSION}**")
                gr.Button("Check for updates").click(check_for_updates, outputs=update_result)
                gr.Button("Update and restart").click(update_and_restart, outputs=update_result, queue=False)
            if not public_preview:
                with gr.Accordion("Network access", open=False):
                    gr.Markdown("Saving a change requires a server restart. Leave the password blank to turn login off.")
                    current_network = gr.Markdown(active_network_status())
                    gr.Button("Refresh current address").click(active_network_status, outputs=current_network)
                    settings = read_settings()
                    network_mode = gr.Dropdown(label="Access mode", choices=[("This computer only", "local"), ("Local network (LAN)", "lan"), ("Temporary public link", "public")], value=settings["mode"])
                    network_user = gr.Textbox(label="Username for LAN or public access", value=settings["username"], max_lines=1)
                    network_password = gr.Textbox(label="Password · blank means no login", type="password", value="", max_lines=1)
                    gr.Markdown("The local app always opens without a login. LAN/public access uses a separate address with your saved login. LAN access may prompt for a Windows Firewall rule. Public access uses a temporary Gradio share link. Remote passwords are stored locally as salted hashes, not included in the ZIP.")
                    network_saved = gr.Markdown("")
                    gr.Button("Save network settings").click(save_network_mode, [network_mode, network_user, network_password], [network_saved, network_password])
        gr.Markdown("Powered by **LTX 2.5** from Lightricks. Bundled inference components retain their upstream licenses; model weights download separately. Outputs are saved locally in `outputs`.", elem_classes="ggf-powered")
        generate_button.click(generate, [image, audio, audio_start, audio_end, prompt, size, duration, detail_pass, seed, lora_name, lora_strength], [output, details], concurrency_limit=1)
        text_generate.click(generate_text, [text_prompt, text_size, text_duration, text_detail, text_seed, lora_name, lora_strength], [text_output, details], concurrency_limit=1)
        image_generate.click(generate_image_only, [image_only, image_prompt, image_size, image_duration, image_detail, image_seed, lora_name, lora_strength], [image_output, details], concurrency_limit=1)
        audio_only_generate.click(generate_audio_only,
            [audio_only, audio_only_start, audio_only_end, audio_only_prompt, audio_only_size,
             audio_only_duration, audio_only_detail, audio_only_seed, lora_name, lora_strength], [audio_only_output, details], concurrency_limit=1)
        for button,source in [(send_lip,output),(send_audio,audio_only_output),(send_text,text_output),(send_image,image_output)]:
            button.click(send_to_background,source,[matte_video,tabs],queue=False)
        matte_check_access.click(check_background_access,matte_token,[matte_install_status,matte_download],concurrency_limit=1)
        matte_token.input(background_login_changed,outputs=[matte_install_status,matte_download],queue=False)
        matte_download.click(download_background_adapter,matte_token,[matte_install_status,matte_token,matte_download],concurrency_limit=1)
        matte_refresh.click(refresh_background_status,outputs=[matte_install_status,matte_download],queue=False)
        matte_generate.click(generate_background,[matte_video,matte_background,matte_size,matte_start,matte_duration,matte_seed,matte_transparent],
                             [matte_output,matte_webm,matte_mask,matte_result],concurrency_limit=1)
        if not public_preview:
            demo.load(active_network_status, outputs=current_network)
    return demo


if __name__ == "__main__":
    Path(__file__).with_name('app.lock').write_text(str(os.getpid()))
    settings = read_settings()
    ACTIVE_MODE = settings["mode"]
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    port = int(sys.argv[sys.argv.index("--port")+1]) if "--port" in sys.argv else int(os.environ.get("GRADIO_SERVER_PORT") or "7861")
    auth = None if ACTIVE_MODE == "local" or not settings["digest"] else lambda username, password: verify_login(username, password, settings)
    local_demo, remote_demo, local_url, remote_url = launch_access_servers(
        lambda: build_demo().queue(), mode=ACTIVE_MODE, preferred_port=port,
        inbrowser="--no-browser" not in sys.argv, auth=auth, show_error=True,
        prevent_thread_lock=True, css=CSS, theme=gr.themes.Base(),
        allowed_paths=[str(OUTPUT_ROOT.resolve())],
    )
    ACTIVE_LOCAL_URL = local_url
    register_servers(local_demo, remote_demo)
    ACTIVE_URL = remote_url or local_url
    print(f"{TITLE} running in {ACTIVE_MODE} mode at {ACTIVE_URL}", flush=True)
    timeout = int(os.environ.get("LTX_PUBLIC_MAX_SECONDS", "0")) if ACTIVE_MODE == "public" else 0
    if timeout > 0 and remote_demo is not None:
        threading.Timer(timeout, remote_demo.close).start()
    threading.Event().wait()
