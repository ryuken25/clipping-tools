"""split_v: layout contract (implemented in sheet_render.compose_split): top = speaker A close-up, bottom = second face or the wide shot; both 1080 wide
with a divider.  The source timecode stays visible (native in the wide half, otherwise the timecode strip).
beat.layout = {type: "split_v", top: "speaker:*", bottom: "speaker:*", keeps_timecode: true}."""
KIND = "layout"
