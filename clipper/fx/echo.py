"""echo: thin echo on one word of the source audio.  params: decay (0.35), delay_ms (180).  The renderer sets ev["t_out_range"] = output seconds of the word
(word_ts in source seconds come from the transcript)."""
KIND = "audio"


def audio(sig, sr, ev, ctx):
    p = ev.get("params") or {}
    a, b = ev.get("t_out_range") or (None, None)
    if a is None:
        return sig
    d = int(float(p.get("delay_ms", 180)) / 1000.0 * sr)
    decay = float(p.get("decay", 0.35))
    i0, i1 = int(a * sr), min(len(sig), int((b + 0.8) * sr))
    seg = sig[i0:i1].copy()
    out = seg.copy()
    for k in (1, 2, 3):
        sh = d * k
        if sh < len(seg):
            out[sh:] += seg[:-sh] * (decay ** k)
    sig[i0:i1] = out
    return sig
