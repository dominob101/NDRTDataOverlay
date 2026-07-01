# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Generates a **transparent telemetry overlay** from a raw ACS flight-log CSV, for compositing over NDRT flight footage in Adobe Premiere (or any NLE). The overlay is rendered as a PNG image sequence and, when ffmpeg is present, muxed into a single **ProRes 4444 clip with an alpha channel** — so it drops onto a track above the footage with no keying.

Note: the README mentions an After Effects *plugin*, but the chosen architecture is a pre-rendered overlay asset produced by a standalone Python script (`ndrt_overlay.py`). Premiere is a compositor, not a calculator — all data→pixels work happens upstream in the script.

## Run

```bash
pip install -r requirements.txt          # numpy, pandas, pillow + bundled ffmpeg
python3 ndrt_overlay.py                   # full render -> ~/Downloads/ndrt_overlay/
```

`requirements.txt` is the dependency manifest (pure pip, no conda). It includes `imageio-ffmpeg`, which ships a prebuilt ffmpeg binary — `find_ffmpeg()` prefers a system ffmpeg but falls back to that bundled one, so the ProRes 4444 alpha mux works with no separate install.

All tunables live in the `CONFIG` block at the top of `ndrt_overlay.py`. Notably:
- `CSV_FILENAME` — located automatically in the user's Downloads folder (cross-platform via `Path.home()`).
- `RESOLUTION` / `FRAME_RATE` — **indices** into the `RESOLUTIONS` / `FRAME_RATES` option vectors declared just above them (this "vector + index" pattern is the intended config style; keep it).
- `INCLUDE_STATES`, `LEAD_TIME_BEFORE_BURN`, `CUTOFF_AFTER_LANDING` — define the render window.
- `PREVIEW_FRAMES` — set >0 to render only N evenly-spaced sample frames for fast design iteration. To preview without editing the file: `python3 -c "import ndrt_overlay as o; o.PREVIEW_FRAMES=6; o.main()"`.

## ACS flight-log data notes (learned from the sample `output.csv`)

These drive the event-detection logic in `detect_events()` and are easy to get wrong:
- **~1,810 Hz** sample rate (164k rows / ~91 s). Must be resampled down to the video frame rate.
- **Liftoff (T-0) is detected from acceleration, not `flight_status`.** On the pad `|accel|` is a rock-steady ~1 g (9.17 m/s², σ≈0.015); at ignition it jumps to ~4 g. The `flight_status` field flips to `burn` ~0.32 s *late*, so relying on it places T-0 a third of a second off.
- **Pad-altitude baseline must be computed from pre-ignition samples only.** Coast is ~0 g and descent ~1 g, so a whole-flight "calm" median is wildly wrong (gave 2164 ft instead of the true ~657 ft). AGL = altitude − pad baseline.
- **The log never returns to `ground` status after launch** — it ends in `descent`. Touchdown must be detected from data (altitude flat near the pad + `|accel|` settled to ~1 g), not from a status flag. The `down` (landed) phase is synthesized in `resample()` for frames at/after detected touchdown.
- **The ACS state enum is `burn(1) · coast(2) · overshoot(3) · descent(4)` plus ground/down.** The sample log has a *gap at raw code 3* — `overshoot` (air-brake/apogee-correction) is a real state that simply didn't trigger on this flight. `PHASE_ORDER`/`PHASE_COLORS` cover all five so the overlay works on flights that do hit it.
- **Vertical speed is derived from altitude** (no clean velocity channel) and needs a ~1 s smoothing window (`VSPEED_SMOOTH_S`): under parachute the altimeter swings ±60 ft in ~0.3 s, enough to flip a shorter-window derivative positive during a steady descent.
- `sensor_altitude_feet` is MSL feet; `state_apogee_estimate` appears to be meters AGL (max ~1535 m ≈ the ~4,383 ft altitude gain). Prefer deriving AGL/peak from `sensor_altitude_feet` directly.
