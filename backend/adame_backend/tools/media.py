from __future__ import annotations

import base64
import json
import mimetypes
import threading
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any

from concurrent.futures import ThreadPoolExecutor, as_completed

from .filesystem import clamp_int, resolve_read_path, require_string
from .registry import ToolContext, ToolRegistry
from ..rate_limit import get_limiter


OPENAI_RESPONSES_URL = "https://api.openai.com/v1/responses"
OPENAI_IMAGES_URL = "https://api.openai.com/v1/images/generations"
OPENAI_IMAGES_EDIT_URL = "https://api.openai.com/v1/images/edits"
IMAGE_MODEL = "gpt-image-2"
IMAGE_MAX_COUNT = 500
IMAGE_THUMB_PX = 256
IMAGE_REQUEST_TIMEOUT = 180
# While a batch runs, ping the renderer this often so the main-process inactivity
# watchdog (180s of silence) never trips during slow waves or rate-limit waits.
IMAGE_HEARTBEAT_SECONDS = 20.0
OPENAI_SPEECH_URL = "https://api.openai.com/v1/audio/speech"
OPENAI_TRANSCRIPTIONS_URL = "https://api.openai.com/v1/audio/transcriptions"

_SSL_CONTEXT = None


def ssl_context():
    """The CA-bundle-backed SSL context, shared with the chat provider so media
    requests verify TLS the same way (certifi / SSL_CERT_FILE / system store).
    Without this, a non-system Python on macOS raises CERTIFICATE_VERIFY_FAILED."""
    global _SSL_CONTEXT
    if _SSL_CONTEXT is None:
        from ..providers.openai import create_ssl_context

        _SSL_CONTEXT = create_ssl_context()
    return _SSL_CONTEXT


def register_media_tools(registry: ToolRegistry) -> None:
    registry.register(
        name="vision_analyze",
        description="Analyze an image file from the workspace or uploaded attachments using OpenAI vision.",
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "prompt": {"type": "string", "default": "Describe this image and extract relevant details."},
            },
            "required": ["path"],
        },
        handler=vision_analyze,
        category="media",
        availability_check=openai_available,
    )
    registry.register(
        name="image_generate",
        description=(
            "Generate one or more images with OpenAI and save them as Adame artifacts. "
            "To make multiple images or variations, pass 'count' (e.g. count=20) — they run "
            "as a single rate-limited batch with progress, not as many separate calls. Use the "
            "same prompt for variations; generation variance does the work."
        ),
        parameters={
            "type": "object",
            "properties": {
                "prompt": {"type": "string"},
                "size": {"type": "string", "default": "1024x1024"},
                "count": {
                    "type": "integer",
                    "default": 1,
                    "description": f"How many images to generate (1-{IMAGE_MAX_COUNT}). Rate-limited automatically.",
                },
            },
            "required": ["prompt"],
        },
        handler=image_generate,
        category="media",
        mutating=True,
        approval="never",
        availability_check=openai_available,
        parallel_safe=True,
    )
    registry.register(
        name="image_edit",
        description=(
            "Edit an EXISTING image with OpenAI: pass the source image's path (an uploaded "
            "attachment or a workspace/output file) plus a prompt describing the change "
            "(e.g. 'add a cowboy hat', 'change the background to a beach'). Returns a new "
            "edited-image artifact. Use this whenever the user wants to modify, add to, "
            "remove from, or restyle an image that already exists — never redraw or composite "
            "images yourself with code."
        ),
        parameters={
            "type": "object",
            "properties": {
                "image": {
                    "type": "string",
                    "description": "Path to the source image (uploaded attachment or workspace file).",
                },
                "prompt": {"type": "string", "description": "What to change about the image."},
                "size": {"type": "string", "default": "1024x1024"},
            },
            "required": ["image", "prompt"],
        },
        handler=image_edit,
        category="media",
        mutating=True,
        approval="never",
        availability_check=openai_available,
    )
    registry.register(
        name="text_to_speech",
        description="Convert text to speech with OpenAI and save the audio as an Adame artifact.",
        parameters={
            "type": "object",
            "properties": {
                "text": {"type": "string"},
                "voice": {"type": "string", "default": "alloy"},
            },
            "required": ["text"],
        },
        handler=text_to_speech,
        category="media",
        mutating=True,
        approval="never",
        availability_check=openai_available,
    )
    registry.register(
        name="transcribe_audio",
        description="Transcribe an audio file from the workspace or uploaded attachments with OpenAI.",
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "prompt": {"type": "string"},
            },
            "required": ["path"],
        },
        handler=transcribe_audio,
        category="media",
        availability_check=openai_available,
    )


def _media_api_key(context: ToolContext) -> str | None:
    # Direct-API media tools (api.openai.com) need a real OpenAI key. Prefer the dedicated
    # image_api_key (present even on an OAuth login) and fall back to the legacy api_key.
    return context.image_api_key or context.api_key


def openai_available(context: ToolContext) -> tuple[bool, str | None]:
    if _media_api_key(context):
        return (True, None)
    return (
        False,
        "Image and audio tools need an OpenAI API key. Your ChatGPT (Sign in with "
        "ChatGPT) login can't access these endpoints — add an OpenAI API key in Settings.",
    )


def vision_analyze(args: dict[str, Any], context: ToolContext) -> dict[str, Any]:
    path = resolve_read_path(require_string(args, "path"), context)
    prompt = str(args.get("prompt") or "Describe this image and extract relevant details.")
    mime_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    payload = {
        "model": "gpt-5.5",
        "input": [
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": prompt},
                    {"type": "input_image", "image_url": f"data:{mime_type};base64,{encoded}"},
                ],
            }
        ],
    }
    response = openai_json(OPENAI_RESPONSES_URL, payload, context)
    return {"path": str(path), "analysis": response.get("output_text") or extract_openai_text(response)}


def image_generate(args: dict[str, Any], context: ToolContext) -> dict[str, Any]:
    prompt = require_string(args, "prompt")
    size = str(args.get("size") or "1024x1024")
    count = clamp_int(args.get("count", 1), 1, IMAGE_MAX_COUNT)
    if count == 1:
        result = _generate_one(prompt, size, context, 0, 1, 1)
        if result.get("cancelled"):
            return {"cancelled": True, "prompt": prompt}
        if result.get("error"):
            return {"error": result["error"], "prompt": prompt}
        return {"artifact": result["artifact"], "prompt": prompt, "size": size}
    return _generate_batch(prompt, size, count, context)


def _generate_batch(prompt: str, size: str, count: int, context: ToolContext) -> dict[str, Any]:
    """Run `count` N=1 generations as explicit waves of `wave_size` parallel calls
    (wave_size = the model's per-minute rate). Each image acquires a slot from the
    GLOBAL rate limiter, which both paces successive waves ~60s apart and keeps the
    key-wide rate correct across every session — so the pacing is not a per-batch
    timer. Failures are retried then recorded (the batch continues); an interrupt
    drops remaining waves and lets the current wave's in-flight calls finish.
    """
    interrupt = context.interrupt_check
    limiter = get_limiter(IMAGE_MODEL)
    wave_size = max(1, getattr(limiter, "max_starts", 4) or 4)
    # Announce the batch up front so the gallery appears at "wave 1" with loading
    # placeholders the instant the first wave's calls are made (not on first image).
    _emit_batch_ping(context, count, wave_size)
    generated: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    cancelled = False
    index = 0

    # Heartbeat: a long batch is dominated by rate-limit waits and per-image
    # generation, which can exceed the 180s inactivity watchdog. A periodic ping
    # proves the backend is alive even when no image has landed for a while.
    heartbeat_stop = threading.Event()

    def _heartbeat() -> None:
        while not heartbeat_stop.wait(IMAGE_HEARTBEAT_SECONDS):
            _emit_batch_ping(context, count, wave_size)

    heartbeat = threading.Thread(target=_heartbeat, name="image-batch-heartbeat", daemon=True)
    heartbeat.start()
    try:
        while index < count and not cancelled:
            wave = list(range(index, min(index + wave_size, count)))
            with ThreadPoolExecutor(max_workers=len(wave)) as pool:
                futures = [pool.submit(_generate_one, prompt, size, context, i, count, wave_size) for i in wave]
                for future in as_completed(futures):
                    result = future.result()
                    if result.get("cancelled"):
                        cancelled = True
                    elif result.get("error"):
                        failures.append({"index": result.get("index"), "error": result["error"]})
                    else:
                        generated.append(result["artifact"])
            index += len(wave)
            if interrupt is not None and interrupt():
                cancelled = True
    finally:
        heartbeat_stop.set()
    generated.sort(key=lambda artifact: artifact.get("index", 0))
    return {
        "requested": count,
        "succeeded": len(generated),
        "failed": len(failures),
        "cancelled": cancelled,
        "artifacts": generated,
        "failures": failures,
        "prompt": prompt,
        "size": size,
    }


def _generate_one(prompt: str, size: str, context: ToolContext, index: int, total: int, wave_size: int = 1) -> dict[str, Any]:
    interrupt = context.interrupt_check
    if interrupt is not None and interrupt():
        return {"cancelled": True, "index": index}
    # Acquire a global rate-limit slot (shared across all sessions/subagents).
    if not get_limiter(IMAGE_MODEL).acquire(interrupt_check=interrupt):
        return {"cancelled": True, "index": index}
    outcome = _request_image_with_retry(prompt, size, context)
    if outcome.get("cancelled"):
        return {"cancelled": True, "index": index}
    if outcome.get("error"):
        return {"error": outcome["error"], "index": index}
    data = outcome["data"].get("data")
    if not isinstance(data, list) or not data or not isinstance(data[0], dict) or not isinstance(data[0].get("b64_json"), str):
        return {"error": "OpenAI image response did not contain base64 image data.", "index": index}
    raw = base64.b64decode(data[0]["b64_json"])
    path = save_artifact(context, "image", "png", raw)
    artifact = artifact_payload(path, "image/png")
    artifact["index"] = index
    thumb = _save_thumbnail(path, raw)
    if thumb is not None:
        artifact["thumbPath"] = str(thumb)
    _emit_image_progress(context, artifact, index, total, wave_size)
    return {"artifact": artifact, "index": index}


def _request_image_with_retry(prompt: str, size: str, context: ToolContext, max_attempts: int = 3) -> dict[str, Any]:
    interrupt = context.interrupt_check
    payload = {"model": IMAGE_MODEL, "prompt": prompt, "size": size}
    body = json.dumps(payload).encode("utf-8")
    delay = 2.0
    last_error: str | None = None
    for _attempt in range(max_attempts):
        if interrupt is not None and interrupt():
            return {"cancelled": True}
        request = urllib.request.Request(
            OPENAI_IMAGES_URL,
            data=body,
            headers={"Authorization": f"Bearer {_media_api_key(context)}", "Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=IMAGE_REQUEST_TIMEOUT, context=ssl_context()) as response:
                return {"data": json.loads(response.read().decode("utf-8"))}
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")[:200]
            last_error = f"OpenAI HTTP {error.code}: {detail}"
            # Retry transient throttling / server errors; surface anything else.
            if error.code == 429 or 500 <= error.code < 600:
                retry_after = error.headers.get("retry-after") if error.headers else None
                wait = float(retry_after) if retry_after and retry_after.replace(".", "", 1).isdigit() else delay
                if not _sleep_interruptible(wait, interrupt):
                    return {"cancelled": True}
                delay = min(delay * 2, 30.0)
                continue
            return {"error": last_error}
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            last_error = str(error)
            if not _sleep_interruptible(delay, interrupt):
                return {"cancelled": True}
            delay = min(delay * 2, 30.0)
    return {"error": last_error or "image generation failed"}


def image_edit(args: dict[str, Any], context: ToolContext) -> dict[str, Any]:
    """Edit an existing image via OpenAI's images/edits endpoint (source image + prompt,
    plus an optional `mask`: a PNG whose transparent areas mark where to edit)."""
    source = resolve_read_path(require_string(args, "image"), context)
    prompt = require_string(args, "prompt")
    size = str(args.get("size") or "1024x1024")
    if not source.is_file():
        return {"error": f"Source image not found: {source}", "prompt": prompt}
    mask_bytes: bytes | None = None
    mask_name: str | None = None
    mask_mime: str | None = None
    mask_arg = args.get("mask")
    if mask_arg:
        mask_path = resolve_read_path(str(mask_arg), context)
        if mask_path.is_file():
            mask_bytes = mask_path.read_bytes()
            mask_name = mask_path.name
            mask_mime = mimetypes.guess_type(mask_path.name)[0] or "image/png"
    interrupt = context.interrupt_check
    if interrupt is not None and interrupt():
        return {"cancelled": True, "prompt": prompt}
    # Share the image rate limiter with generation (same model, same key-wide budget).
    if not get_limiter(IMAGE_MODEL).acquire(interrupt_check=interrupt):
        return {"cancelled": True, "prompt": prompt}
    mime_type = mimetypes.guess_type(source.name)[0] or "image/png"
    # The primary image plus any additional reference images (args["images"]) are all sent
    # as inputs; OpenAI takes a single "image" or an "image[]" array.
    image_files: list[tuple[str, str, bytes]] = [(source.name, mime_type, source.read_bytes())]
    for extra in args.get("images") or []:
        extra_path = resolve_read_path(str(extra), context)
        if extra_path.is_file():
            extra_mime = mimetypes.guess_type(extra_path.name)[0] or "image/png"
            image_files.append((extra_path.name, extra_mime, extra_path.read_bytes()))
    outcome = _request_image_edit_with_retry(image_files, prompt, size, context, mask_bytes, mask_name, mask_mime)
    if outcome.get("cancelled"):
        return {"cancelled": True, "prompt": prompt}
    if outcome.get("error"):
        return {"error": outcome["error"], "prompt": prompt}
    data = outcome["data"].get("data")
    if not isinstance(data, list) or not data or not isinstance(data[0], dict) or not isinstance(data[0].get("b64_json"), str):
        return {"error": "OpenAI image edit response did not contain base64 image data.", "prompt": prompt}
    raw = base64.b64decode(data[0]["b64_json"])
    path = save_artifact(context, "image", "png", raw)
    artifact = artifact_payload(path, "image/png")
    artifact["index"] = 0
    thumb = _save_thumbnail(path, raw)
    if thumb is not None:
        artifact["thumbPath"] = str(thumb)
    _emit_image_progress(context, artifact, 0, 1, 1)
    return {"artifact": artifact, "prompt": prompt, "size": size, "source": str(source)}


def _multipart_body(fields: dict[str, str], files: list[tuple[str, str, str, bytes]]) -> tuple[str, bytes]:
    """Encode multipart/form-data for the images/edits upload (no requests dep)."""
    boundary = f"----adame{uuid.uuid4().hex}"
    line = b"\r\n"
    chunks: list[bytes] = []
    for name, value in fields.items():
        chunks.append(b"--" + boundary.encode())
        chunks.append(f'Content-Disposition: form-data; name="{name}"'.encode())
        chunks.append(b"")
        chunks.append(str(value).encode("utf-8"))
    for field, filename, mime, data in files:
        chunks.append(b"--" + boundary.encode())
        chunks.append(
            f'Content-Disposition: form-data; name="{field}"; filename="{filename}"'.encode("utf-8")
        )
        chunks.append(f"Content-Type: {mime}".encode())
        chunks.append(b"")
        chunks.append(data)
    chunks.append(b"--" + boundary.encode() + b"--")
    chunks.append(b"")
    return f"multipart/form-data; boundary={boundary}", line.join(chunks)


def _request_image_edit_with_retry(
    image_files: list[tuple[str, str, bytes]],
    prompt: str,
    size: str,
    context: ToolContext,
    mask_bytes: bytes | None = None,
    mask_name: str | None = None,
    mask_mime: str | None = None,
    max_attempts: int = 3,
) -> dict[str, Any]:
    interrupt = context.interrupt_check
    # One image → "image"; several → "image[]" (OpenAI's array form for multi-image edits).
    field = "image" if len(image_files) == 1 else "image[]"
    files = [(field, name or "image.png", mime, data) for (name, mime, data) in image_files]
    if mask_bytes is not None:
        files.append(("mask", mask_name or "mask.png", mask_mime or "image/png", mask_bytes))
    content_type, body = _multipart_body({"model": IMAGE_MODEL, "prompt": prompt, "size": size}, files)
    delay = 2.0
    last_error: str | None = None
    for _attempt in range(max_attempts):
        if interrupt is not None and interrupt():
            return {"cancelled": True}
        request = urllib.request.Request(
            OPENAI_IMAGES_EDIT_URL,
            data=body,
            headers={"Authorization": f"Bearer {_media_api_key(context)}", "Content-Type": content_type},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=IMAGE_REQUEST_TIMEOUT, context=ssl_context()) as response:
                return {"data": json.loads(response.read().decode("utf-8"))}
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")[:200]
            last_error = f"OpenAI HTTP {error.code}: {detail}"
            if error.code == 429 or 500 <= error.code < 600:
                retry_after = error.headers.get("retry-after") if error.headers else None
                wait = float(retry_after) if retry_after and retry_after.replace(".", "", 1).isdigit() else delay
                if not _sleep_interruptible(wait, interrupt):
                    return {"cancelled": True}
                delay = min(delay * 2, 30.0)
                continue
            return {"error": last_error}
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            last_error = str(error)
            if not _sleep_interruptible(delay, interrupt):
                return {"cancelled": True}
            delay = min(delay * 2, 30.0)
    return {"error": last_error or "image edit failed"}


def _sleep_interruptible(seconds: float, interrupt: Any, poll: float = 0.2) -> bool:
    """Sleep up to `seconds`, returning False if interrupted partway."""
    slept = 0.0
    while slept < seconds:
        if interrupt is not None and interrupt():
            return False
        step = min(poll, seconds - slept)
        time.sleep(step)
        slept += step
    return True


def _save_thumbnail(image_path: Path, data: bytes, max_px: int = IMAGE_THUMB_PX) -> Path | None:
    """Write a small thumbnail next to the full image so the gallery can lazy-load
    tiny previews instead of shipping full-res data URLs. Degrades gracefully if
    Pillow isn't installed (gallery falls back to the full image)."""
    try:
        import io

        from PIL import Image

        with Image.open(io.BytesIO(data)) as img:
            img = img.convert("RGB")
            img.thumbnail((max_px, max_px))
            thumb_path = image_path.with_name(f"{image_path.stem}-thumb.png")
            img.save(thumb_path, format="PNG")
        return thumb_path
    except Exception:
        return None


def _emit_batch_ping(context: ToolContext, total: int, wave_size: int) -> None:
    """A no-image batch notification: announces the batch (gallery appears at wave 1)
    and doubles as the heartbeat that keeps the inactivity watchdog from tripping."""
    notify = getattr(context.graph, "notify", None)
    if not callable(notify):
        return
    try:
        notify(
            "session/update",
            {
                "sessionId": context.session_id,
                "update": {
                    "type": "artifact_created",
                    "event": {
                        "sessionId": context.session_id,
                        "turnId": context.turn_id,
                        "artifact": None,
                        "total": total,
                        "waveSize": wave_size,
                    },
                },
            },
        )
    except Exception:
        pass


def _emit_image_progress(context: ToolContext, artifact: dict[str, Any], index: int, total: int, wave_size: int) -> None:
    """Push a per-image event so the gallery can append live and the inactivity
    watchdog stays fed during a long batch."""
    notify = getattr(context.graph, "notify", None)
    if not callable(notify):
        return
    try:
        notify(
            "session/update",
            {
                "sessionId": context.session_id,
                "update": {
                    "type": "artifact_created",
                    "event": {
                        "sessionId": context.session_id,
                        "turnId": context.turn_id,
                        "artifact": artifact,
                        "index": index,
                        "total": total,
                        "waveSize": wave_size,
                    },
                },
            },
        )
    except Exception:
        pass


def text_to_speech(args: dict[str, Any], context: ToolContext) -> dict[str, Any]:
    text = require_string(args, "text")
    voice = str(args.get("voice") or "alloy")
    payload = {"model": "gpt-4o-mini-tts", "voice": voice, "input": text}
    audio = openai_bytes(OPENAI_SPEECH_URL, payload, context)
    path = save_artifact(context, "speech", "mp3", audio)
    return {"artifact": artifact_payload(path, "audio/mpeg"), "voice": voice, "textChars": len(text)}


def transcribe_audio(args: dict[str, Any], context: ToolContext) -> dict[str, Any]:
    path = resolve_read_path(require_string(args, "path"), context)
    prompt = str(args.get("prompt") or "")
    boundary = f"----AdameBoundary{uuid.uuid4().hex}"
    file_bytes = path.read_bytes()
    parts: list[bytes] = [
        form_field(boundary, "model", "gpt-4o-transcribe"),
    ]
    if prompt:
        parts.append(form_field(boundary, "prompt", prompt))
    parts.append(file_field(boundary, "file", path.name, mimetypes.guess_type(path.name)[0] or "application/octet-stream", file_bytes))
    parts.append(f"--{boundary}--\r\n".encode("utf-8"))
    request = urllib.request.Request(
        OPENAI_TRANSCRIPTIONS_URL,
        data=b"".join(parts),
        headers={
            "Authorization": f"Bearer {_media_api_key(context)}",
            "Content-Type": f"multipart/form-data; boundary={boundary}",
        },
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=120, context=ssl_context()) as response:
        result = json.loads(response.read().decode("utf-8"))
    return {"path": str(path), "text": result.get("text", ""), "response": result}


def openai_json(url: str, payload: dict[str, Any], context: ToolContext) -> dict[str, Any]:
    raw = openai_bytes(url, payload, context)
    return json.loads(raw.decode("utf-8"))


def openai_bytes(url: str, payload: dict[str, Any], context: ToolContext) -> bytes:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {_media_api_key(context)}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=120, context=ssl_context()) as response:
            return response.read()
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"OpenAI HTTP {error.code}: {detail}") from error


def save_artifact(context: ToolContext, prefix: str, extension: str, data: bytes) -> Path:
    root = Path(context.data_dir or ".").resolve() / "artifacts" / context.session_id
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{prefix}-{int(time.time())}-{uuid.uuid4().hex[:8]}.{extension}"
    path.write_bytes(data)
    return path


def artifact_payload(path: Path, mime_type: str) -> dict[str, Any]:
    return {"path": str(path), "name": path.name, "mimeType": mime_type, "size": path.stat().st_size}


def extract_openai_text(response: dict[str, Any]) -> str:
    parts: list[str] = []
    for item in response.get("output") or []:
        if not isinstance(item, dict):
            continue
        for content in item.get("content") or []:
            if isinstance(content, dict) and isinstance(content.get("text"), str):
                parts.append(content["text"])
    return "".join(parts)


def form_field(boundary: str, name: str, value: str) -> bytes:
    return f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n".encode("utf-8")


def file_field(boundary: str, name: str, filename: str, mime_type: str, data: bytes) -> bytes:
    header = (
        f"--{boundary}\r\n"
        f"Content-Disposition: form-data; name=\"{name}\"; filename=\"{filename}\"\r\n"
        f"Content-Type: {mime_type}\r\n\r\n"
    )
    return header.encode("utf-8") + data + b"\r\n"
