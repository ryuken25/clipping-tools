"""One place for every AI call: any OpenAI-compatible endpoint (base URL + API key + model name).

Settings live in <repo>/settings.json (git-ignored) and are edited in the web app.  Without a base URL in that file these environment variables are used:
AI_BASE_URL, AI_API_KEY, AI_TEXT_MODEL, AI_VIDEO_MODEL, AI_AUDIO_MODEL, AI_VISION_MODEL, AI_IMAGE_MODEL.  Address and key always come from the same place, so a
key is never sent to an address it was not entered for.

A model does not have to accept video.  Before the first video call the router asks the model for the colour of a one-second test video:
  * it sees the video       -> clips are sent as video (picture + sound)
  * it only sees pictures   -> clips are sent as evenly spaced frames
  * it sees neither         -> the call fails cleanly and the clip is judged on its transcript
"""
from __future__ import annotations

import base64
import contextlib
import hashlib
import ipaddress
import json
import os
import re
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "ai_out"
SETTINGS_FILE = Path(os.environ.get("CLIPPER_SETTINGS") or ROOT / "settings.json")
CAPS_FILE = OUT / "model_caps.json"
COST_LOG = OUT / "cost_log.jsonl"

TASKS = ("text_json", "video_review", "audio_listen", "vision_image", "image_gen")
TASK_KEY = {"text_json": "model", "video_review": "video_model", "audio_listen": "audio_model", "vision_image": "vision_model", "image_gen": "image_model"}
PRESETS = [
    {"id": "openai", "name": "OpenAI", "base_url": "https://api.openai.com/v1"},
    {"id": "gemini", "name": "Google Gemini", "base_url": "https://generativelanguage.googleapis.com/v1beta/openai"},
    {"id": "anthropic", "name": "Anthropic", "base_url": "https://api.anthropic.com/v1"},
    {"id": "deepseek", "name": "DeepSeek", "base_url": "https://api.deepseek.com"},
    {"id": "openrouter", "name": "OpenRouter", "base_url": "https://openrouter.ai/api/v1"},
    {"id": "ollama", "name": "Ollama (lokal)", "base_url": "http://localhost:11434/v1"},
    {"id": "lmstudio", "name": "LM Studio (lokal)", "base_url": "http://localhost:1234/v1"},
    {"id": "custom", "name": "Custom", "base_url": ""},
]
HEADROOM = 6000          # extra output tokens: reasoning models spend part of the limit before they answer
MAX_FRAMES = 24

_lock = threading.RLock()
_probe_lock = threading.Lock()
_tls = threading.local()
_RUN = {"id": ""}


class RouterAuthError(RuntimeError):
    pass


# ----------------------------------------------------------------------------------------------- settings
def is_local(url: str) -> bool:
    host = (urllib.parse.urlparse(url).hostname or "").lower()
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    return ip.is_loopback or ip.is_private


def clean_base_url(url: str) -> str:
    """Normalised base URL, or ValueError.  http is only accepted for this computer / the local network, so a key never travels in clear text."""
    u = str(url or "").strip().rstrip("/")
    for tail in ("/chat/completions", "/models"):
        if u.endswith(tail):
            u = u[: -len(tail)]
    p = urllib.parse.urlparse(u)
    if p.scheme not in ("http", "https") or not p.hostname or p.username or p.query or p.fragment:
        raise ValueError("Base URL tidak valid. Contoh: https://api.openai.com/v1")
    if p.scheme == "http" and not is_local(u):
        raise ValueError("Base URL harus https, kecuali server lokal.")
    return u


def load_settings() -> dict:
    try:
        d = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def save_settings(d: dict) -> None:
    with _lock:
        tmp = SETTINGS_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, SETTINGS_FILE)


def _conf() -> dict:
    s = load_settings()
    if s.get("base_url"):
        return s
    env = {k: os.environ.get(v, "") for k, v in (("base_url", "AI_BASE_URL"), ("api_key", "AI_API_KEY"), ("model", "AI_TEXT_MODEL"), ("video_model", "AI_VIDEO_MODEL"),
                                                 ("audio_model", "AI_AUDIO_MODEL"), ("vision_model", "AI_VISION_MODEL"), ("image_model", "AI_IMAGE_MODEL"))}
    return {**s, **{k: v for k, v in env.items() if v}}


def base_url() -> str:
    return clean_base_url(_conf().get("base_url") or "")


def _key() -> str:
    return str(_conf().get("api_key") or "").strip()


def ready() -> tuple[bool, str]:
    try:
        b = base_url()
    except ValueError:
        return False, "Base URL belum diisi."
    if not _key() and not is_local(b):
        return False, "API key belum diisi."
    if not model_for("text_json"):
        return False, "Model belum dipilih."
    return True, ""


def _load_key() -> str:
    """The key when the connection is complete, else ''.  A local server without a key returns 'local'."""
    return (_key() or "local") if ready()[0] else ""


def load_config() -> dict:
    return load_settings()


def _cfg_list(cfg: dict, key: str, task: str) -> list[str]:
    d = cfg.get(key) or {}
    return list(d.get(task, [])) if isinstance(d, dict) else []


def model_for(task: str) -> str:
    s = _conf()
    own = str(s.get(TASK_KEY[task]) or "").strip()
    if own or task == "image_gen":                  # pictures need an image model: never guess it from the chat model
        return own
    return str(s.get("model") or "").strip()


@contextlib.contextmanager
def force_model(model: str):
    prev = getattr(_tls, "forced", None)
    _tls.forced = model
    try:
        yield
    finally:
        _tls.forced = prev


def chain(task: str, prefer: str | None = None, include_bad: bool = False, measure: bool = True) -> list[str]:
    """Model names to try, in order: the model of the task, then the user's optional backup model (never for pictures)."""
    forced = getattr(_tls, "forced", None)
    if forced:
        return [forced]
    out = [model_for(task)]
    if task != "image_gen":
        out.append(str(load_settings().get("backup_model") or "").strip())
    return [m for i, m in enumerate(out) if m and m not in out[:i]]


# ----------------------------------------------------------------------------------------------- logs
def log_cost(rec: dict) -> None:
    try:
        OUT.mkdir(parents=True, exist_ok=True)
        with _lock, open(COST_LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except OSError:
        pass


@contextlib.contextmanager
def run_context(video_id: str):
    prev = _RUN["id"]
    _RUN["id"] = video_id
    try:
        yield
    finally:
        _RUN["id"] = prev


def current_run() -> str:
    return _RUN["id"]


def cost_summary(video_id: str | None = None, since: float | None = None, until: float | None = None) -> dict:
    """Calls, tokens and cost (only when the provider reports one) from the log, for one video or a time window."""
    out = {"video_id": video_id, "calls": 0, "cached_calls": 0, "failed_calls": 0, "total_cost": 0.0, "prompt_tokens": 0, "completion_tokens": 0,
           "by_task": {}, "by_tag": {}, "by_model": {}, "by_ladder_step": [], "fallbacks_fired": [], "window": [since, until]}
    try:
        lines = COST_LOG.read_text(encoding="utf-8").splitlines()
    except OSError:
        lines = []
    for ln in lines:
        try:
            r = json.loads(ln)
        except ValueError:
            continue
        ts = r.get("ts", 0)
        if (video_id and r.get("source") != video_id) or (since is not None and ts < since) or (until is not None and ts > until):
            continue
        if r.get("cached"):
            out["cached_calls"] += 1
            continue
        cost = float(r.get("cost") or 0)
        out["calls"] += 1
        out["failed_calls"] += r.get("ok") is False
        out["total_cost"] += cost
        out["prompt_tokens"] += int(r.get("prompt_tokens") or 0)
        out["completion_tokens"] += int(r.get("completion_tokens") or 0)
        for k, name in (("by_task", r.get("task") or "?"), ("by_tag", r.get("tag") or "?"), ("by_model", r.get("model") or "?")):
            b = out[k].setdefault(name, {"calls": 0, "cost": 0.0})
            b["calls"] += 1
            b["cost"] = round(b["cost"] + cost, 6)
        if r.get("fallback"):
            out["fallbacks_fired"].append({"tag": r.get("tag"), "model": r.get("model"), **r["fallback"]})
    out["total_cost"] = round(out["total_cost"], 6)
    return out


# ----------------------------------------------------------------------------------------------- HTTP
class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **k):            # a redirect would carry the API key to another address
        return None


_opener = urllib.request.build_opener(_NoRedirect)


def _error_text(raw: str) -> str:
    try:
        e = json.loads(raw)
        e = e[0] if isinstance(e, list) and e else e
        e = e.get("error", e) if isinstance(e, dict) else e
        msg = str(e.get("message") or e) if isinstance(e, dict) else str(e)
    except (ValueError, AttributeError):
        msg = re.sub(r"<[^>]+>", " ", raw)
    k = _key()
    if len(k) > 6:
        msg = msg.replace(k, "***")
    return " ".join(msg.split())[:300]


def http(method: str, path: str, body: dict | None = None, timeout: int = 150) -> dict:
    """-> {ok, status, json, emsg, latency}"""
    b = base_url()
    headers = {"Content-Type": "application/json", "User-Agent": "clipping-tools"}
    if _key():
        headers["Authorization"] = "Bearer " + _key()
        if urllib.parse.urlparse(b).hostname == "api.anthropic.com" and path == "/models":      # the model list is not part of its OpenAI layer
            headers.pop("Authorization")
            headers.update({"x-api-key": _key(), "anthropic-version": "2023-06-01"})
    data = json.dumps(body, ensure_ascii=False).encode("utf-8") if body is not None else None
    t0 = time.time()
    res = {"ok": False, "status": 0, "json": None, "emsg": ""}
    try:
        with _opener.open(urllib.request.Request(b + path, data=data, method=method, headers=headers), timeout=timeout) as r:
            res["status"] = r.status
            res["json"] = json.loads(r.read().decode("utf-8"))
            res["ok"] = isinstance(res["json"], (dict, list))
    except urllib.error.HTTPError as e:
        res["status"] = e.code
        try:
            res["emsg"] = _error_text(e.read().decode("utf-8", "replace"))
        except OSError:
            pass
    except ValueError:
        res["emsg"] = "balasan server bukan JSON (cek base URL)"
    except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
        res["emsg"] = "timeout" if isinstance(e, TimeoutError) or isinstance(getattr(e, "reason", None), TimeoutError) else f"tidak bisa tersambung ({type(e).__name__})"
    res["latency"] = round(time.time() - t0, 2)
    return res


def list_models() -> list[str]:
    r = http("GET", "/models", None, 30)
    if not r["ok"]:
        raise RuntimeError(f"Daftar model tidak bisa diambil (HTTP {r['status']}). {r['emsg']}".strip())
    d = r["json"]
    rows = (d.get("data") or d.get("models") or []) if isinstance(d, dict) else d
    ids = {str(m.get("id") or m.get("name") or "") if isinstance(m, dict) else str(m) for m in rows}
    return sorted(re.sub(r"^models/", "", i) for i in ids if i)


# ----------------------------------------------------------------------------------------------- replies and message parts
def usage_of(js: dict | None) -> dict:
    u = (js or {}).get("usage")
    u = u if isinstance(u, dict) else {}
    pt, ct = u.get("prompt_tokens", u.get("input_tokens")), u.get("completion_tokens", u.get("output_tokens"))
    cost = u.get("cost")
    d = u.get("prompt_tokens_details") if isinstance(u.get("prompt_tokens_details"), dict) else {}
    return {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": u.get("total_tokens"),
            "cost": float(cost) if isinstance(cost, (int, float)) else None, "video_tokens": d.get("video_tokens")}


def content_of(js: dict | None) -> str:
    try:
        c = js["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        return ""
    if isinstance(c, list):
        c = "\n".join(str(p.get("text", "")) for p in c if isinstance(p, dict))
    return c if isinstance(c, str) else ""


def parse_json_obj(text: str) -> dict:
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.I)
    try:
        v = json.loads(text)
    except json.JSONDecodeError:
        a, b = text.find("{"), text.rfind("}")
        if a < 0 or b <= a:
            raise ValueError("no JSON in reply") from None
        v = json.loads(text[a:b + 1])
    if not isinstance(v, dict):
        raise ValueError("reply is not an object")
    return v


def chat_body(messages: list, max_tokens: int = 1500, temperature: float = 0.2, json_mode: bool = True) -> dict:
    b = {"messages": messages, "max_tokens": max_tokens, "temperature": temperature}
    if json_mode:
        b["response_format"] = {"type": "json_object"}
    return b


def _b64(p: Path) -> str:
    return base64.b64encode(Path(p).read_bytes()).decode("ascii")


def audio_part(path: Path) -> dict:
    return {"type": "input_audio", "input_audio": {"data": _b64(path), "format": Path(path).suffix.lstrip(".").lower() or "wav"}}


def image_part(raw: bytes, mime: str = "image/jpeg") -> dict:
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64," + base64.b64encode(raw).decode("ascii")}}


def _has(body: dict, kind: str) -> bool:
    return any(isinstance(p, dict) and p.get("type") == kind for m in body.get("messages", []) if isinstance(m.get("content"), list) for p in m["content"])


# ----------------------------------------------------------------------------------------------- video as frames
_frames_cache: dict[str, list] = {}


def _frames(data_url: str) -> list[dict]:
    raw = base64.b64decode(data_url.split(",", 1)[1])
    key = hashlib.sha1(raw).hexdigest()
    if key in _frames_cache:
        return _frames_cache[key]
    flags = getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)
    with tempfile.TemporaryDirectory(prefix="clipper-") as td:
        src = Path(td) / "v.mp4"
        src.write_bytes(raw)
        dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(src)],
                                   capture_output=True, text=True, timeout=30, creationflags=flags, check=True).stdout.strip())
        step = max(1.0, dur / MAX_FRAMES)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-threads", "2", "-i", str(src), "-vf", f"fps=1/{step:.4f},scale=512:512:force_original_aspect_ratio=decrease",
                        "-q:v", "5", str(Path(td) / "%03d.jpg")], capture_output=True, timeout=120, creationflags=flags, check=True)
        parts = [{"type": "text", "text": "Video ini diberikan sebagai potongan gambar berurutan TANPA suara. Jangan mengarang bunyi: nilai suara hanya dari teks ucapan yang ada."}]
        for i, f in enumerate(sorted(Path(td).glob("*.jpg"))[:MAX_FRAMES]):
            parts += [{"type": "text", "text": f"detik {min(dur, (i + 0.5) * step):.1f}:"}, image_part(f.read_bytes())]
    if len(parts) < 3:
        raise RuntimeError("frame video tidak bisa dibuat")
    if len(_frames_cache) > 8:
        _frames_cache.clear()
    _frames_cache[key] = parts
    return parts


def video_to_frames(body: dict) -> dict:
    b = json.loads(json.dumps(body))
    for m in b["messages"]:
        if isinstance(m.get("content"), list):
            m["content"] = [x for p in m["content"] for x in (_frames(p["video_url"]["url"]) if p.get("type") == "video_url" else [p])]
    return b


# ----------------------------------------------------------------------------------------------- what a model accepts
def _caps_all() -> dict:
    try:
        return json.loads(CAPS_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _caps_key(model: str) -> str:
    return f"{base_url()}|{model}"


def caps(model: str) -> dict:
    return _caps_all().get(_caps_key(model), {})


def set_caps(model: str, **kw) -> None:
    with _lock:
        d = _caps_all()
        d.setdefault(_caps_key(model), {}).update(kw)
        OUT.mkdir(parents=True, exist_ok=True)
        tmp = CAPS_FILE.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(d, indent=1), encoding="utf-8")
        os.replace(tmp, CAPS_FILE)


def _params(body: dict, model: str) -> dict:
    """The body in the shape this model is known to accept (learned from its 400 replies)."""
    b = {k: v for k, v in body.items() if k not in ("thinking", "custom_params", "reasoning")}
    limit = b.pop("max_completion_tokens", None) or b.pop("max_tokens", None) or 1500
    b.pop("max_tokens", None)
    c = caps(model)
    b["thinking"] = {"type": "disabled"}            # long hidden thinking makes a scan minutes slower; a provider that does not know the switch says so once (_learn)
    limit = min(int(limit) + HEADROOM, int(c.get("max_out") or 10 ** 9))
    b["max_completion_tokens" if c.get("completion_tokens") else "max_tokens"] = limit
    for k in c.get("drop", []):
        b.pop(k, None)
    if c.get("plain_video"):
        b = json.loads(json.dumps(b))
        for m in b["messages"]:
            if isinstance(m.get("content"), list):
                for p in m["content"]:
                    if p.get("type") == "video_url":
                        p.pop("fps", None)
                        p.pop("media_resolution", None)
    return b


def _learn(model: str, body: dict, msg: str) -> bool:
    """Read a 400 / 422 message, remember what to change.  True = worth sending again."""
    low, c = msg.lower(), caps(model)
    drop = list(c.get("drop", []))
    if "max_completion_tokens" in low and "max_tokens" in body:
        set_caps(model, completion_tokens=True)
        return True
    if "thinking" in body and re.search(r"thinking|unknown|unrecogni[sz]ed|unexpected|extra (inputs|fields)|not permitted|additional propert", low):
        set_caps(model, drop=drop + ["thinking"])
        return True
    limit = body.get("max_tokens") or body.get("max_completion_tokens") or 0
    if limit and re.search(r"max_(completion_)?tokens|output tokens|maximum.*tokens", low):
        nums = [int(n) for n in re.findall(r"\d{3,7}", low.replace(",", "")) if 256 <= int(n) < limit]
        new = max(nums) if nums else limit // 2
        if new >= 512:
            set_caps(model, max_out=new)
            return True
    if _has(body, "video_url") and not c.get("plain_video") and re.search(r"fps|media_resolution|extra|unknown|unrecognized|not permitted", low):
        set_caps(model, plain_video=True)
        return True
    for k, pat in (("temperature", r"temperature"), ("response_format", r"response_format|json_object|json mode|json_schema")):
        if k in body and k not in drop and re.search(pat, low):
            set_caps(model, drop=drop + [k])
            return True
    if not (_has(body, "video_url") or _has(body, "image_url") or _has(body, "input_audio")):
        for k in ("thinking", "response_format", "temperature"):          # vague message: try without the optional parameters
            if k in body and k not in drop:
                set_caps(model, drop=drop + [k])
                return True
    return False


def _send(model: str, body: dict, timeout: int, endpoint: str = "/chat/completions") -> dict:
    r = {}
    for _ in range(6):
        b = _params(body, model) if endpoint == "/chat/completions" else dict(body)
        b["model"] = model
        r = http("POST", endpoint, b, timeout)
        if r["ok"] or r["status"] not in (400, 422) or endpoint != "/chat/completions" or not _learn(model, b, r["emsg"]):
            break
    return r


def _probe_media(kind: str) -> dict:
    ff = ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=0x00A000:s=256x256:d=2:r=10"]
    with tempfile.TemporaryDirectory(prefix="clipper-") as td:
        if kind == "video":
            f = Path(td) / "p.mp4"
            subprocess.run(ff + ["-f", "lavfi", "-i", "sine=f=660:d=2", "-shortest", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-movflags", "+faststart", str(f)],
                           check=True, capture_output=True, timeout=60)
            return {"type": "video_url", "video_url": {"url": "data:video/mp4;base64," + _b64(f)}}
        f = Path(td) / "p.jpg"
        subprocess.run(ff + ["-frames:v", "1", str(f)], check=True, capture_output=True, timeout=60)
        return image_part(f.read_bytes())


def sees(model: str, kind: str, refresh: bool = False) -> bool:
    """Does the model really see a `video` / `image`?  Asked once with a plain green test file, then remembered.  A network or quota error is not remembered."""
    with _probe_lock:
        known = caps(model).get(kind)
        if known is not None and not refresh:
            return bool(known)
        body = {"messages": [{"role": "user", "content": [_probe_media(kind), {"type": "text", "text": "What single colour fills this " + kind + "? If you cannot see any " + kind + ", answer NONE. One word."}]}], "max_tokens": 50}
        r = _send(model, body, 120)
        if r["status"] in (401, 403):
            raise RouterAuthError(f"API key ditolak (HTTP {r['status']}). {r['emsg']}".strip())
        if not r["ok"] and (r["status"] in (0, 402, 408, 409, 429) or r["status"] >= 500):
            raise RuntimeError(f"{model}: tidak bisa dites sekarang (HTTP {r['status']}). {r['emsg']}".strip())
        ok = r["ok"] and bool(re.search(r"green|hijau|verde", content_of(r["json"]), re.I))
        set_caps(model, **{kind: ok})
        return ok


def video_mode(model: str) -> str:
    """'video' | 'frames' | 'none'"""
    if sees(model, "video"):
        return "video"
    return "frames" if sees(model, "image") else "none"


def test_connection() -> dict:
    """What the settings page shows after 'Tes koneksi'."""
    ok, why = ready()
    if not ok:
        raise RuntimeError(why)
    m, vm = model_for("text_json"), model_for("video_review")
    r = _send(m, chat_body([{"role": "user", "content": 'Balas persis JSON ini: {"ok": true}'}], 50, 0), 90)
    if not r["ok"]:
        raise RuntimeError(f"{m}: HTTP {r['status']}. {r['emsg']}".strip())
    try:
        parse_json_obj(content_of(r["json"]))
    except ValueError:
        raise RuntimeError(f"{m} tersambung, tapi balasannya bukan JSON. Coba model lain.") from None
    set_caps(vm, video=None, image=None)              # ask again: the model behind a name can change
    return {"model": m, "latency_s": r["latency"], "video_model": vm, "video_mode": video_mode(vm)}


# ----------------------------------------------------------------------------------------------- the call helper
def call_with_fallback(task: str, build_request, parse, *, tag: str = "", source_id: str = "", timeout: int | None = None, attempts_per_model: int = 2,
                       max_models: int = 5, endpoint: str | None = None, prefer: str | None = None, log_cost_line: bool = True):
    """build_request(model) -> body; parse(response, model) -> value (ValueError / KeyError / IndexError / TypeError = bad reply).  Returns (value, meta)."""
    endpoint = endpoint or ("/images/generations" if task == "image_gen" else "/chat/completions")
    timeout = timeout or (300 if task in ("video_review", "audio_listen") else 180)
    source_id = source_id or current_run()
    models = chain(task, prefer)[:max_models]
    if not models:
        raise RuntimeError(f"{tag or task}: model belum dipilih di Pengaturan")
    errors: list[str] = []
    t0 = time.time()
    for mi, model in enumerate(models):
        body = dict(build_request(model))
        if _has(body, "video_url"):
            try:
                mode = video_mode(model)
                if mode == "none":
                    errors.append(f"{model}: tidak menerima video atau gambar")
                    continue
                body = video_to_frames(body) if mode == "frames" else body
            except RouterAuthError:
                raise
            except (RuntimeError, subprocess.SubprocessError, OSError, ValueError) as e:
                errors.append(f"{model}: {str(e)[:160]}")
                continue
        if _has(body, "input_audio") and caps(model).get("audio") is False:
            errors.append(f"{model}: tidak menerima audio")
            continue
        for attempt in range(attempts_per_model):
            r = _send(model, body, timeout, endpoint)
            if r["ok"]:
                u = usage_of(r["json"])
                try:
                    val = parse(r["json"], model)
                except (ValueError, KeyError, IndexError, TypeError) as e:
                    fin = ""
                    with contextlib.suppress(KeyError, IndexError, TypeError):
                        fin = str(r["json"]["choices"][0].get("finish_reason") or "")
                    errors.append(f"{model}: balasan tidak sesuai ({type(e).__name__}{', ' + fin if fin else ''})")
                    if fin == "length":                         # ran out of room while thinking: give it more
                        k = "max_completion_tokens" if "max_completion_tokens" in body else "max_tokens"
                        body[k] = int(body.get(k) or 1500) * 2 + HEADROOM
                    continue
                meta = {"task": task, "tag": tag, "model": model, "latency_s": round(time.time() - t0, 1), "attempts": attempt + 1, "model_index": mi,
                        "cost": u["cost"], "prompt_tokens": u["prompt_tokens"], "completion_tokens": u["completion_tokens"], "video_tokens": u["video_tokens"], "cached": False}
                if mi:
                    meta["fallback"] = {"from": models[0], "to": model, "why": "; ".join(errors)[:200]}
                if log_cost_line:
                    log_cost({**meta, "ok": True, "source": source_id, "ts": int(time.time())})
                return val, meta
            errors.append(f"{model}: HTTP {r['status']} {r['emsg'][:160]}".strip())
            if r["status"] in (401, 403):
                raise RouterAuthError(f"API key ditolak (HTTP {r['status']}). {r['emsg']}".strip())
            if _has(body, "input_audio") and r["status"] in (400, 404, 415, 422):
                set_caps(model, audio=False)
            if not (r["status"] in (0, 408, 409, 429) or r["status"] >= 500):
                break
            if attempt + 1 < attempts_per_model:
                time.sleep((4, 12, 30)[min(attempt, 2)] * (2 if r["status"] == 429 else 1))
    if log_cost_line:
        log_cost({"task": task, "tag": tag, "model": models[0], "ok": False, "error": "; ".join(errors)[:300], "source": source_id, "ts": int(time.time())})
    raise RuntimeError(f"{tag or task}: {'; '.join(errors)[:400]}")


def post_image(body: dict, timeout: int = 180) -> tuple[dict | None, dict]:
    r = _send(str(body.get("model") or ""), body, timeout, "/images/generations")
    return (r["json"], {"attempts": 1, "latency_s": r["latency"]}) if r["ok"] else (None, {"attempts": 1, "error": f"HTTP {r['status']}", "http": r["status"]})


def ladder_refresh_async(task: str) -> None:
    """Nothing to refresh: the user picks the model."""


def _ladder_surprise(task: str, model: str, u: dict) -> None:
    """Nothing to check: the user picks the model."""


def router_status() -> dict:
    ok, why = ready()
    return {"ready": ok, "message": why, "tasks": {t: {"primary": {"id": model_for(t)} if model_for(t) else None} for t in TASKS}}


def apply_env() -> None:
    """The engine's modules check os.environ['AI_API_KEY'] before they start, and child processes inherit the language."""
    k = _load_key()
    if k:
        os.environ["AI_API_KEY"] = k
    lang = str(load_settings().get("language") or "").strip().lower()
    if re.fullmatch(r"[a-z]{2,3}|auto", lang):
        os.environ["CLIPPER_LANG"] = lang


apply_env()
