"""fx package: one module per effect of the spec catalogue (section 5).  REGISTRY[name] -> module (KIND tells the renderer when to call it)."""
import importlib

NAMES = ("quick_zoom", "slow_zoom", "camera_shake", "bw_flash", "freeze_frame", "flashforward", "split_v", "popup_text", "keyword_caption",
         "echo", "zoom_blur", "vignette_pulse", "meme_cutaway", "meme_overlay", "pip_bubble", "reaction_cutaway", "wide_reveal")
_ALIAS = {"meme_cutaway": "meme_overlay"}
REGISTRY = {n: importlib.import_module(f".{_ALIAS.get(n, n)}", __name__) for n in NAMES}
