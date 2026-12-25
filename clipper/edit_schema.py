"""edit_schema: loader + small validator for edit_schema.json, the ONE contract of the editor draft (backend and frontend read the same file).

    load()                      -> the schema dict (re-read when the file changes)
    edit_keys()                 -> keys of an edits object, from definitions.edits.properties   (edit_core.EDIT_KEYS comes from here)
    validate(x, ref, path)      -> [{"code","path","message"}]   x checked against #/definitions/<ref> ("edits", "render_body", ...), "" = the root (draft body)
    extract_draft(body)         -> (edits_raw, form, errors)     body of PUT .../edit/draft: {"edits":{}} | {"edits_json":{}} (alias) | the bare edits object | {}
    extract_render(body)        -> (edits_raw | None, errors)    body of POST .../edit/render
    sentence(errors)            -> ONE readable sentence for the HTTP `error` field

No `jsonschema` dependency: the validator below implements the subset the schema file uses (type, enum, const, properties, additionalProperties, required,
items, min/max Items / Length / imum, pattern, $ref to #/definitions, allOf / anyOf / oneOf, if / then / else).  tests/test_edit_schema.py cross-checks it
against the jsonschema package when that is installed.  Codes: unknown_key, wrong_type, bad_enum, missing_key, too_short, too_long, too_small, too_big, bad_value, bad_body.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

SCHEMA_PATH = Path(__file__).resolve().parent / "edit_schema.json"
_cache: dict = {"mtime": None, "schema": None}

TYPE_NAMES = {"object": "object", "array": "list", "string": "teks", "number": "angka", "integer": "bilangan bulat", "boolean": "true/false", "null": "null"}
WRAPPERS = ("edits", "edits_json")


def load() -> dict:
    mt = SCHEMA_PATH.stat().st_mtime
    if _cache["schema"] is None or _cache["mtime"] != mt:
        _cache["schema"] = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
        _cache["mtime"] = mt
    return _cache["schema"]


def definition(ref: str) -> dict:
    return load()["definitions"][ref] if ref else load()


def edit_keys() -> tuple[str, ...]:
    return tuple(definition("edits")["properties"])


# ------------------------------------------------------------------ validator
def _jtype(v) -> str:
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "boolean"
    if isinstance(v, int):
        return "integer"
    if isinstance(v, float):
        return "number"
    if isinstance(v, str):
        return "string"
    if isinstance(v, list):
        return "array"
    if isinstance(v, dict):
        return "object"
    return type(v).__name__


def _is_type(v, t: str) -> bool:
    if t == "number":
        return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
    if t == "integer":
        return (isinstance(v, int) and not isinstance(v, bool)) or (isinstance(v, float) and math.isfinite(v) and v.is_integer())
    return _jtype(v) == t


def _same(a, b) -> bool:
    """JSON equality: True != 1, 1 == 1.0."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    return a == b


def _resolve(ref: str, root: dict) -> dict:
    if not ref.startswith("#/"):
        raise ValueError(f"only local $ref is supported: {ref}")
    node = root
    for part in ref[2:].split("/"):
        node = node[part.replace("~1", "/").replace("~0", "~")]
    return node


def _join(path: str, key) -> str:
    if isinstance(key, int):
        return f"{path}[{key}]"
    return f"{path}.{key}" if path else str(key)


def _check(x, schema: dict, path: str, root: dict, errs: list) -> None:
    if "$ref" in schema:                                   # draft-07: siblings of $ref are ignored
        _check(x, _resolve(schema["$ref"], root), path, root, errs)
        return
    where = path or "body"
    if "type" in schema:
        types = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
        if not any(_is_type(x, t) for t in types):
            errs.append({"code": "wrong_type", "path": path, "message": f"{where} harus {' atau '.join(TYPE_NAMES.get(t, t) for t in types)}, bukan {TYPE_NAMES.get(_jtype(x), _jtype(x))}"})
            return
    if "enum" in schema and not any(_same(x, e) for e in schema["enum"]):
        shown = ", ".join(json.dumps(e, ensure_ascii=False) for e in schema["enum"])
        errs.append({"code": "bad_enum", "path": path, "message": f"{where} harus salah satu dari {shown}"})
        return
    if "const" in schema and not _same(x, schema["const"]):
        errs.append({"code": "bad_enum", "path": path, "message": f"{where} harus {json.dumps(schema['const'])}"})
        return
    if isinstance(x, str):
        if "minLength" in schema and len(x) < schema["minLength"]:
            errs.append({"code": "too_short", "path": path, "message": f"{where} terlalu pendek (minimal {schema['minLength']} karakter)"})
        if "maxLength" in schema and len(x) > schema["maxLength"]:
            errs.append({"code": "too_long", "path": path, "message": f"{where} terlalu panjang (maksimal {schema['maxLength']} karakter)"})
        if "pattern" in schema and not re.search(schema["pattern"], x):
            errs.append({"code": "bad_value", "path": path, "message": f"{where} formatnya salah"})
    if _is_type(x, "number") and not isinstance(x, bool):
        if "minimum" in schema and x < schema["minimum"]:
            errs.append({"code": "too_small", "path": path, "message": f"{where} minimal {schema['minimum']}"})
        if "maximum" in schema and x > schema["maximum"]:
            errs.append({"code": "too_big", "path": path, "message": f"{where} maksimal {schema['maximum']}"})
    if isinstance(x, list):
        if "minItems" in schema and len(x) < schema["minItems"]:
            errs.append({"code": "too_short", "path": path, "message": f"{where} minimal {schema['minItems']} isi"})
        if "maxItems" in schema and len(x) > schema["maxItems"]:
            errs.append({"code": "too_long", "path": path, "message": f"{where} maksimal {schema['maxItems']} isi"})
        if isinstance(schema.get("items"), dict):
            for i, it in enumerate(x):
                _check(it, schema["items"], _join(path, i), root, errs)
    if isinstance(x, dict):
        props = schema.get("properties") or {}
        for k in schema.get("required") or []:
            if k not in x:
                errs.append({"code": "missing_key", "path": path, "message": f'{where} wajib punya field "{k}"'})
        extra = [k for k in x if k not in props]
        ap = schema.get("additionalProperties", True)
        if extra and ap is False:
            allowed = ", ".join(props) or "(tidak ada)"
            for k in extra:
                errs.append({"code": "unknown_key", "path": _join(path, k), "message": f'field "{k}" tidak dikenal di {where} (yang boleh: {allowed})'})
        elif extra and isinstance(ap, dict):
            for k in extra:
                _check(x[k], ap, _join(path, k), root, errs)
        for k, sub in props.items():
            if k in x:
                _check(x[k], sub, _join(path, k), root, errs)
    for sub in schema.get("allOf") or []:
        _check(x, sub, path, root, errs)
    if "anyOf" in schema:
        if not any(not _errors_of(x, s, path, root) for s in schema["anyOf"]):
            errs.append({"code": "bad_value", "path": path, "message": f"{where} tidak cocok dengan bentuk mana pun yang diizinkan"})
    if "oneOf" in schema:
        n = sum(1 for s in schema["oneOf"] if not _errors_of(x, s, path, root))
        if n != 1:
            errs.append({"code": "bad_value", "path": path, "message": f"{where} harus cocok dengan tepat satu bentuk yang diizinkan"})
    if "if" in schema:
        branch = "then" if not _errors_of(x, schema["if"], path, root) else "else"
        if branch in schema:
            _check(x, schema[branch], path, root, errs)


def _errors_of(x, schema, path, root) -> list:
    e: list = []
    _check(x, schema, path, root, e)
    return e


def validate(x, ref: str = "", path: str = "") -> list[dict]:
    """Check x against #/definitions/<ref> (ref "" = the root = the draft body). `path` prefixes every reported path."""
    root = load()
    errs: list = []
    _check(x, definition(ref), path, root, errs)
    return errs


def sentence(errors: list[dict], what: str = "Draft") -> str:
    """ONE readable sentence out of the error list (the full list stays in `errors`)."""
    if not errors:
        return ""
    first = errors[0]["message"]
    more = len(errors) - 1
    head = f"{what} ditolak, tidak ada yang disimpan" if what == "Draft" else f"{what} ditolak"
    return f"{head}: {first}" + (f" (+{more} masalah lain)" if more > 0 else "") + "."


# ------------------------------------------------------------------ bodies
def _has_content(v) -> bool:
    if isinstance(v, dict):
        return any(_has_content(x) for x in v.values())
    if isinstance(v, (list, tuple)):
        return len(v) > 0
    return v not in (None, False, "", 0)


def has_content(edits: dict | None) -> bool:
    """True when an edits object carries anything (a trim of {in:null,out:null} or an empty sfx block is nothing)."""
    return _has_content(edits) if isinstance(edits, dict) else False


def _wrapper_edits(body: dict, errors: list) -> tuple[dict | None, str]:
    """The edits object of a body that may carry `edits` and / or `edits_json`.  Returns (edits | None, key used)."""
    have = [k for k in WRAPPERS if k in body]
    if not have:
        return None, ""
    if len(have) == 2 and body["edits"] != body["edits_json"]:
        errors.append({"code": "bad_body", "path": "", "message": 'body punya "edits" DAN "edits_json" yang isinya beda; kirim salah satu saja ("edits_json" = alias "edits")'})
        return None, ""
    key = have[0]
    return body[key], key


def extract_draft(body) -> tuple[dict, str, list[dict]]:
    """Body of PUT /api/clips/<id>/edit/draft -> (raw edits object, form, errors).  form = 'empty' | 'edits' | 'edits_json' | 'bare'.
    Nothing is ever dropped silently: unknown keys, a non-object body, or a wrapper that is not an object are errors."""
    errors: list[dict] = []
    if body is None or body == {}:
        return {}, "empty", []
    if not isinstance(body, dict):
        return {}, "", [{"code": "bad_body", "path": "", "message": f"body harus object JSON seperti {{\"edits\": {{...}}}}, bukan {TYPE_NAMES.get(_jtype(body), _jtype(body))}"}]
    ek = set(edit_keys())
    wrappers = [k for k in WRAPPERS if k in body]
    bare = [k for k in body if k in ek]
    unknown = [k for k in body if k not in WRAPPERS and k not in ek]
    if wrappers and bare:
        errors.append({"code": "bad_body", "path": "", "message": f'body mencampur "{wrappers[0]}" dengan field edits langsung ({", ".join(bare)}); pakai salah satu bentuk saja'})
    allowed = ", ".join(WRAPPERS)
    for k in unknown:
        errors.append({"code": "unknown_key", "path": k, "message": f'field "{k}" tidak dikenal di body draft (yang boleh: {allowed}, atau field edits langsung)'})
    if errors:
        return {}, "", errors
    if wrappers:
        raw, key = _wrapper_edits(body, errors)
        if errors:
            return {}, "", errors
        errors += validate(raw, "edits", key)
        return (raw if isinstance(raw, dict) else {}), key, errors
    errors += validate(body, "edits", "")
    return body, "bare", errors


def extract_render(body) -> tuple[dict | None, list[dict]]:
    """Body of POST /api/clips/<id>/edit/render -> (raw edits object or None when the UI did not send one, errors)."""
    if body is None:
        return None, []
    if not isinstance(body, dict):
        return None, [{"code": "bad_body", "path": "", "message": f"body harus object JSON seperti {{\"mode\": \"final\"}}, bukan {TYPE_NAMES.get(_jtype(body), _jtype(body))}"}]
    errors = validate(body, "render_body", "")
    if errors:
        return None, errors
    raw, _key = _wrapper_edits(body, errors)
    return raw, errors
