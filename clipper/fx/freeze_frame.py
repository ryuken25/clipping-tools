"""freeze_frame: show the frame of the event time for `dur` seconds (video only; audio keeps running so sync is untouched).  params: dur (0.4)."""
KIND = "hold"


def hold(ev, t):
    return 0 <= t <= float((ev.get("params") or {}).get("dur", 0.4))
