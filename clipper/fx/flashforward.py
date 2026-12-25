"""flashforward: hook visual = a short piece of the clip's own future (hook.visual {src_t, dur, effects[bw, slow_zoom]}) played under the TTS, then the clip starts from its beginning.
Contract implemented in sheet_render (hook segment): source at src_t.., grayscale if 'bw', slow zoom if 'slow_zoom', source audio ducked under the narrator."""
KIND = "segment"
