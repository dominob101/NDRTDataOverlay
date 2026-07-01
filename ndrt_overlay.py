#!/usr/bin/env python3
"""NDRT Data Overlay
=================
Turns a raw ACS flight log (CSV) into a transparent telemetry overlay that
drops straight onto a track above the flight footage in Premiere (or any NLE).

The overlay is rendered as an image sequence and, if ffmpeg is available,
muxed into a single ProRes 4444 clip WITH an alpha channel (transparent
background) so it composites over the video with no keying required.

Author: @dominob101 and Claude

Everything you normally need to change lives in the CONFIG block below.

Setup (macOS / Windows / Linux):
    pip install -r requirements.txt     # numpy, pandas, pillow + bundled ffmpeg
    python3 ndrt_overlay.py
The ProRes mux uses a system ffmpeg if present, else the one bundled by the
imageio-ffmpeg package -- so no separate ffmpeg install is required.
"""

# ============================================================================
#                                  CONFIG
# ============================================================================

# --- Input --------------------------------------------------------------------
# Just the file NAME. It is located automatically in your Downloads folder
# (cross-platform). If it isn't there, the script also checks its own folder.
CSV_FILENAME = "output.csv"

# --- Flight window ------------------------------------------------------------
# Seconds of footage to keep BEFORE motor ignition (measured from real liftoff,
# which is detected from acceleration -- not from the log's lagging status flag).
LEAD_TIME_BEFORE_BURN = 3.0

# Seconds to keep AFTER touchdown is detected. Only matters if "descent" is in
# INCLUDE_STATES below (otherwise the video ends when the last included phase does).
CUTOFF_AFTER_LANDING = 5.0

# Which flight phases count as "the actual flight" to render.
# Any subset of: "ground", "burn", "coast", "descent".
INCLUDE_STATES = ["burn", "coast", "descent"]

# --- Output video format ------------------------------------------------------
# Standard resolution options (width, height). Pick ONE by its index below.
RESOLUTIONS = [
    (1920, 1080),   # 0  1080p   Full HD          16:9
    (2560, 1440),   # 1  1440p   QHD              16:9
    (2704, 1520),   # 2  2.7K    GoPro / action   16:9
    (3840, 2160),   # 3  4K UHD                   16:9
    (4096, 2160),   # 4  4K DCI                   17:9
]
RESOLUTION = 2      # -> index into RESOLUTIONS.  2 = 2.7K (2704 x 1520)

# Standard frame-rate options (fps). Pick ONE by its index below.
# Match this to your flight footage so the overlay stays in sync.
FRAME_RATES = [23.976, 24, 25, 29.97, 30, 50, 59.94, 60, 120]
FRAME_RATE = 7      # -> index into FRAME_RATES.  7 = 60 fps

# --- Detection tuning (rarely needs changing) ---------------------------------
LIFTOFF_G = 1.6          # ignition = first sustained |accel| above this many g
LANDING_SETTLE_S = 0.5   # touchdown = |accel| back near 1 g and altitude flat
                         #             for at least this many seconds
VSPEED_SMOOTH_S = 1.0    # moving-average window for vertical speed; larger =
                         #   steadier readout, smaller = more responsive/noisy

# --- Dev / preview ------------------------------------------------------------
# 0        -> render the whole flight window.
# N (> 0)  -> render only N evenly-spaced sample frames into a preview folder
#             and exit. Great for iterating on the overlay design fast.
PREVIEW_FRAMES = 0

# ============================================================================
#                          (implementation below)
# ============================================================================

import shutil
import subprocess
import sys
from pathlib import Path

try:
    import numpy as np
    import pandas as pd
    from PIL import Image, ImageDraw, ImageFont
except ImportError as e:
    sys.exit(f"Missing dependency: {e.name}. Run:  pip install pandas numpy pillow")

G0 = 9.80665  # standard gravity, m/s^2

# --- resolved config ----------------------------------------------------------
WIDTH, HEIGHT = RESOLUTIONS[RESOLUTION]
FPS = FRAME_RATES[FRAME_RATE]
S = HEIGHT / 1080.0  # global UI scale factor, so the HUD looks the same at any res

# --- palette ------------------------------------------------------------------
WHITE   = (240, 244, 248, 255)
DIM     = (150, 165, 180, 255)
CYAN    = (60, 210, 235, 255)
PANEL   = (10, 16, 24, 150)      # translucent dark panel
PANEL_LN = (90, 110, 130, 120)

# The ACS flight-state machine, in flight order. This drives the phase strip
# and the per-phase accent colors. Note: a given log may not exercise every
# state (e.g. the sample never enters "overshoot"), and "down" is synthesized
# from the detected touchdown when the log has no explicit landed status.
PHASE_ORDER = ["burn", "coast", "overshoot", "descent", "down"]
PHASE_COLORS = {
    "ground":    (150, 160, 170, 255),   # pre-launch pad (not shown in the strip)
    "burn":      (255, 140, 40, 255),    # motor thrusting
    "coast":     (70, 200, 235, 255),    # unpowered ascent
    "overshoot": (255, 205, 60, 255),    # ACS air-brake / apogee correction
    "descent":   (90, 220, 130, 255),    # under parachute
    "down":      (150, 160, 170, 255),   # landed
}


# ----------------------------------------------------------------------------
# Fonts
#
# We don't ship a font file with the repo; instead we probe the well-known
# system font locations on each OS and use whatever is present. Each of the
# three lists below is ordered best-first, so the preferred face wins when it
# exists. This keeps the script self-contained and cross-platform.
# ----------------------------------------------------------------------------
def _first_existing(paths):
    """Return the first path in the list that exists on disk, else None."""
    for p in paths:
        if Path(p).exists():
            return p
    return None

# Regular / bold / monospace faces, resolved once at import time.
_FONT_REG = _first_existing([
    "/System/Library/Fonts/Supplemental/Arial.ttf",   # macOS
    "/System/Library/Fonts/Helvetica.ttc",
    "C:/Windows/Fonts/arial.ttf",                      # Windows
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", # Linux
])
_FONT_BOLD = _first_existing([
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "C:/Windows/Fonts/arialbd.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
])
_FONT_MONO = _first_existing([  # numeric readouts use mono so digits don't jitter
    "/System/Library/Fonts/Menlo.ttc",
    "C:/Windows/Fonts/consola.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
])

_font_cache = {}  # (px, kind) -> ImageFont, so we build each size only once
def font(px, kind="reg"):
    """Return a cached truetype font at the given pixel size.

    `kind` is one of "reg", "bold", "mono". Sizes are clamped to a sane
    minimum and rounded to an int (Pillow wants integer pixel sizes). Falls
    back to Pillow's built-in bitmap font if no system font was found.
    """
    px = max(8, int(round(px)))
    key = (px, kind)
    if key not in _font_cache:
        path = {"reg": _FONT_REG, "bold": _FONT_BOLD, "mono": _FONT_MONO}[kind]
        try:
            _font_cache[key] = ImageFont.truetype(path, px) if path else ImageFont.load_default()
        except Exception:
            _font_cache[key] = ImageFont.load_default()
    return _font_cache[key]


# ----------------------------------------------------------------------------
# Locate + load the flight log
# ----------------------------------------------------------------------------
def locate_csv():
    """Find CSV_FILENAME. Checks the user's Downloads folder first (the whole
    point of the config), then the script's own folder and the CWD as
    fallbacks. Exits with a clear message listing where it looked.
    """
    candidates = [
        Path.home() / "Downloads" / CSV_FILENAME,   # cross-platform: ~/Downloads
        Path(__file__).resolve().parent / CSV_FILENAME,
        Path.cwd() / CSV_FILENAME,
    ]
    for c in candidates:
        if c.exists():
            return c
    tried = "\n  ".join(str(c) for c in candidates)
    sys.exit(f"Could not find '{CSV_FILENAME}'. Looked in:\n  {tried}")


def load_log(path):
    """Read the ACS log into a dict of numpy arrays keyed by channel name.

    Only the columns we actually render are loaded (via usecols) so the ~100 MB
    file parses fast. Rows are sorted by timestamp defensively. Returns a plain
    dict rather than a DataFrame because everything downstream is array math.
    """
    # The subset of the log's 43 columns that the overlay needs.
    cols = [
        "flight_status", "sensor_timestamp", "sensor_altitude_feet",
        "sensor_accel_bno_x", "sensor_accel_bno_y", "sensor_accel_bno_z",
        "sensor_icm_yaw_deg", "sensor_icm_pitch_deg", "sensor_icm_roll_deg",
        "state_apogee_estimate",
    ]
    print(f"Loading {path} ...")
    df = pd.read_csv(path, usecols=lambda c: c in cols)
    df = df.sort_values("sensor_timestamp").reset_index(drop=True)

    t = df["sensor_timestamp"].to_numpy(float)
    log = {
        "t":       t,                                    # seconds, log clock
        "status":  df["flight_status"].to_numpy(str),    # ground/burn/coast/descent
        "alt_ft":  df["sensor_altitude_feet"].to_numpy(float),   # MSL feet
        # Total proper acceleration magnitude from the BNO IMU, converted to g.
        # On the pad this reads ~1 g (just gravity); it's the cleanest liftoff cue.
        "accel_g": np.sqrt(df["sensor_accel_bno_x"]**2 +
                           df["sensor_accel_bno_y"]**2 +
                           df["sensor_accel_bno_z"]**2).to_numpy(float) / G0,
        "yaw":     df["sensor_icm_yaw_deg"].to_numpy(float),     # degrees
        "pitch":   df["sensor_icm_pitch_deg"].to_numpy(float),   # degrees
        "roll":    df["sensor_icm_roll_deg"].to_numpy(float),    # degrees
        "apogee":  df["state_apogee_estimate"].to_numpy(float),  # onboard estimate
    }

    # Vertical speed (ft/s): the log has no clean velocity channel, so we
    # differentiate altitude w.r.t. time. Raw d(alt)/dt is very noisy -- under
    # parachute the altimeter swings +/-60 ft within ~0.3 s, which is fast
    # enough to flip the instantaneous derivative positive during a steady
    # descent. So we smooth with a ~1 s boxcar, long enough to average those
    # swings out and report the true rate. `np.where` guards the rare dt == 0.
    dt = np.gradient(t)
    vspeed = np.gradient(log["alt_ft"]) / np.where(dt == 0, 1e-6, dt)
    win = max(1, int(VSPEED_SMOOTH_S * _median_rate(t)))
    kernel = np.ones(win) / win
    log["vspeed"] = np.convolve(vspeed, kernel, mode="same")
    return log


def _median_rate(t):
    """Estimate the log's sample rate (Hz) from the median timestamp spacing.
    Robust to occasional gaps/duplicates; defaults to 1 kHz if timing is odd.
    """
    d = np.diff(t)
    d = d[d > 0]
    return 1.0 / np.median(d) if len(d) else 1000.0


# ----------------------------------------------------------------------------
# Event detection: real liftoff (T-0), apogee, touchdown
# ----------------------------------------------------------------------------
def detect_events(log):
    """Find the three timeline anchors the overlay needs: real liftoff (T-0),
    apogee, and touchdown. All are derived from the sensor data, NOT from the
    log's `flight_status` field, which lags physical events by ~0.3 s.

    Returns a dict with pad altitude and the timestamps of each event.
    """
    t, g, alt = log["t"], log["accel_g"], log["alt_ft"]
    rate = _median_rate(t)

    # --- Ignition (T-0) ---
    # First sample where |accel| crosses LIFTOFF_G *and stays above* for a short
    # window (~0.05 s). The sustained check rejects single-sample noise spikes.
    # On the pad |accel| sits at a rock-steady ~1 g, so a 1.6 g threshold is
    # unambiguous. Fallback: the global accel peak, if nothing ever sustains.
    hold = max(1, int(0.05 * rate))
    above = g > LIFTOFF_G
    i_ignition = None
    for i in range(len(g) - hold):
        if above[i] and above[i:i + hold].all():
            i_ignition = i
            break
    if i_ignition is None:
        i_ignition = int(np.argmax(g))
    t_ignition = t[i_ignition]

    # --- Pad baseline altitude ---
    # Median altitude of the pre-launch samples ONLY. This must be measured
    # before ignition: coast is ~0 g and descent ~1 g, so a whole-flight
    # "calm" median would land somewhere mid-air (a real bug we hit -> it
    # read 2164 ft instead of the true ~657 ft). AGL = altitude - pad_alt.
    pre = alt[:i_ignition] if i_ignition > 0 else alt[:1]
    pad_alt = float(np.median(pre))

    # --- Apogee ---
    # Simply the peak altitude sample.
    i_apogee = int(np.argmax(alt))
    t_apogee = t[i_apogee]

    # --- Touchdown ---
    # The log never returns to "ground" status, so landing is inferred: after
    # apogee, the first sample where the vehicle is back near the pad AND has
    # settled to ~1 g, and STAYS that way for LANDING_SETTLE_S continuously
    # (so a momentary calm patch under parachute doesn't trigger it early).
    settle = max(1, int(LANDING_SETTLE_S * rate))
    calm = np.abs(g - 1.0) < 0.25                # acceleration back to rest
    near_ground = np.abs(alt - pad_alt) < 30.0   # within 30 ft of the pad
    landed = calm & near_ground
    t_landing = None
    for i in range(i_apogee, len(g) - settle):
        if landed[i] and landed[i:i + settle].all():
            t_landing = t[i]
            break
    if t_landing is None:
        t_landing = t[-1]   # never clearly settled -> use end of log

    return {
        "pad_alt": pad_alt,
        "t_ignition": t_ignition,
        "t_apogee": t_apogee,
        "alt_apogee": alt[i_apogee],
        "t_landing": t_landing,
    }


# ----------------------------------------------------------------------------
# Build the render window from the config knobs
# ----------------------------------------------------------------------------
def build_window(log, ev):
    """Turn the config knobs into a concrete [start, end] time window (seconds
    on the log clock) to render.

    The window spans the phases in INCLUDE_STATES, but the two ends are anchored
    to the *detected* events rather than the status labels:
      - if "burn" is included, extend the start LEAD_TIME_BEFORE_BURN before the
        real ignition (so the pad hold / liftoff is on screen);
      - if "descent" is included, extend the end CUTOFF_AFTER_LANDING past the
        detected touchdown.
    Otherwise the end in question is just the first/last sample of the included
    phases. Finally clamp to the data we actually have.
    """
    t, status = log["t"], log["status"]
    included = np.isin(status, INCLUDE_STATES)
    if not included.any():
        sys.exit(f"No samples match INCLUDE_STATES={INCLUDE_STATES}. "
                 f"Present statuses: {sorted(set(status))}")

    t_first = t[included].min()
    t_last = t[included].max()

    start = ev["t_ignition"] - LEAD_TIME_BEFORE_BURN if "burn" in INCLUDE_STATES else t_first
    end = ev["t_landing"] + CUTOFF_AFTER_LANDING if "descent" in INCLUDE_STATES else t_last

    start = max(start, t[0])   # never ask for time before the log starts
    end = min(end, t[-1])      # ...or after it ends
    return start, end


# ----------------------------------------------------------------------------
# Resample every channel onto the video's frame timeline
# ----------------------------------------------------------------------------
def resample(log, ev, start, end):
    """Resample every channel from the ~1.8 kHz log onto the video's frame
    timeline (one value per output frame at FPS). This is the step that bridges
    the sensor rate and the video rate.

    Returns a dict of per-frame arrays, all length n, ready for render_frame().
    """
    # Evenly spaced frame timestamps across the window, at exactly FPS.
    n = int(round((end - start) * FPS)) + 1
    frame_t = start + np.arange(n) / FPS

    def interp(y):
        """Linearly interpolate a scalar channel onto the frame timestamps."""
        return np.interp(frame_t, log["t"], y)

    # Flight status is categorical, so we can't interpolate it -- take the value
    # in effect at each frame (nearest sample at or before the frame time).
    idx = np.searchsorted(log["t"], frame_t, side="right") - 1
    idx = np.clip(idx, 0, len(log["t"]) - 1)
    status = log["status"][idx].copy()

    # The ACS never returns to a landed status -- it stays "descent" through
    # touchdown to the end of the log. So we synthesize the "down" phase
    # ourselves: any frame at/after the detected touchdown becomes "down".
    status[frame_t >= ev["t_landing"]] = "down"

    alt = interp(log["alt_ft"])
    return {
        "t": frame_t,
        "mission_t": frame_t - ev["t_ignition"],       # T+/- seconds for the clock
        "status": status,
        "alt_agl": alt - ev["pad_alt"],                 # height above the pad
        "max_agl": np.maximum.accumulate(alt - ev["pad_alt"]),  # peak so far
        "accel_g": interp(log["accel_g"]),
        "vspeed": interp(log["vspeed"]),
        # Attitude angles are interpolated on the circle (via sin/cos) so the
        # -180/+180 wrap doesn't produce a spurious full-swing between frames.
        "pitch": interp_wrapped(log["t"], log["pitch"], frame_t),
        "roll": interp_wrapped(log["t"], log["roll"], frame_t),
        "yaw": interp_wrapped(log["t"], log["yaw"], frame_t),
    }


def interp_wrapped(xp, deg, x):
    """Interpolate an angle series (degrees) at points `x`, correctly handling
    the wrap at +/-180 deg. Works by interpolating the sine and cosine
    components separately and recombining with atan2.
    """
    s = np.interp(x, xp, np.sin(np.deg2rad(deg)))
    c = np.interp(x, xp, np.cos(np.deg2rad(deg)))
    return np.rad2deg(np.arctan2(s, c))


# ----------------------------------------------------------------------------
# HUD drawing
# ----------------------------------------------------------------------------
# All drawing is done in a resolution-independent way: coordinates and sizes
# are multiplied by the global scale factor S (= HEIGHT / 1080), so the same
# layout code produces a proportional HUD at 1080p or 4K.

def panel(d, box, radius=None):
    """Draw one of the translucent rounded background panels behind readouts."""
    radius = radius if radius is not None else int(14 * S)
    d.rounded_rectangle(box, radius=radius, fill=PANEL, outline=PANEL_LN, width=max(1, int(2 * S)))


def readout(d, x, y, label, value, unit="", color=WHITE, vsize=64, align="left"):
    """Draw a corner readout: a small dim caption with a big mono value under
    it, plus an optional unit. `align` is "left" or "right" (right-aligns the
    whole block to x, for the right side of the screen).
    """
    vfont = font(vsize * S, "mono")
    lfont = font(22 * S, "bold")
    ufont = font(26 * S, "bold")
    vw = d.textlength(value, font=vfont)
    anchor = "l" if align == "left" else "r"
    lx = x if align == "left" else x - vw          # left edge of the value text
    d.text((x, y), label, font=lfont, fill=DIM, anchor=f"{anchor}a")
    d.text((x, y + 26 * S), value, font=vfont, fill=color, anchor=f"{anchor}a")
    if unit:
        ux = (lx + vw + 12 * S) if align == "left" else (x + 12 * S)
        d.text((ux, y + 26 * S + (vsize - 26) * S), unit, font=ufont, fill=DIM, anchor="la")


def _nice_step(span, target=6):
    """Pick a round tick spacing (1/2/5 x 10^n) that yields ~`target` ticks."""
    if span <= 0:
        return 1
    raw = span / target
    mag = 10 ** np.floor(np.log10(raw))
    for mult in (1, 2, 2.5, 5, 10):
        if raw <= mult * mag:
            return mult * mag
    return 10 * mag


def _nice_ceil(v, step):
    """Round v up to the next multiple of step."""
    return float(np.ceil(v / step) * step) if step else v


def draw_vtape(img, cx, top, height, value, vmin, vmax, unit, color,
               bipolar=False, edge="left"):
    """Draw a vertical slider/tape: a track with a fill proportional to `value`,
    a round tick scale, and a moving pointer (the 'slider handle').

    `edge` says which screen edge this tape hugs. Ticks are drawn toward screen
    center (away from the edge) so their labels never fall off-screen; the
    pointer triangle sits on the edge side.
    """
    d = ImageDraw.Draw(img)
    tw = int(16 * S)
    x0, x1 = int(cx - tw / 2), int(cx + tw / 2)
    span = float(vmax - vmin)

    def y_of(v):
        frac = min(1.0, max(0.0, (v - vmin) / span))
        return top + (1 - frac) * height

    # track
    d.rounded_rectangle([x0, top, x1, top + height], radius=int(8 * S),
                        fill=(10, 16, 24, 170), outline=PANEL_LN, width=max(1, int(1.5 * S)))
    # fill (from the baseline -- bottom for a normal tape, the zero line for a
    # bipolar one -- up/down to the current value)
    yv = y_of(value)
    yb = y_of(0 if bipolar else vmin)
    d.rounded_rectangle([x0, min(yv, yb), x1, max(yv, yb)], radius=int(8 * S),
                        fill=color[:3] + (90,))

    # ticks + numeric labels, on the center-facing side
    ticks_right = (edge == "left")
    step = _nice_step(span)
    tick = np.ceil(vmin / step) * step
    while tick <= vmax + 1e-6:
        yy = y_of(tick)
        if ticks_right:
            d.line([x1, yy, x1 + 8 * S, yy], fill=DIM, width=max(1, int(1.5 * S)))
            d.text((x1 + 14 * S, yy), f"{tick:,.0f}", font=font(20 * S, "mono"),
                   fill=DIM, anchor="lm")
        else:
            d.line([x0 - 8 * S, yy, x0, yy], fill=DIM, width=max(1, int(1.5 * S)))
            d.text((x0 - 14 * S, yy), f"{tick:,.0f}", font=font(20 * S, "mono"),
                   fill=DIM, anchor="rm")
        tick += step

    if bipolar:  # emphasize the zero line
        d.line([x0 - 6 * S, yb, x1 + 6 * S, yb], fill=WHITE, width=max(1, int(2 * S)))

    # pointer: bright bar across the track + a triangle on the edge side
    d.rectangle([x0 - 6 * S, yv - 2 * S, x1 + 6 * S, yv + 2 * S], fill=color)
    tri = 11 * S
    if edge == "left":
        d.polygon([(x0 - 6 * S - tri, yv - tri), (x0 - 6 * S - tri, yv + tri),
                   (x0 - 6 * S, yv)], fill=color)
    else:
        d.polygon([(x1 + 6 * S + tri, yv - tri), (x1 + 6 * S + tri, yv + tri),
                   (x1 + 6 * S, yv)], fill=color)

    # unit caption under the track
    d.text((cx, top + height + 18 * S), unit, font=font(20 * S, "bold"),
           fill=DIM, anchor="ma")


def draw_phase_strip(d, cx, cy, total_w, active):
    """Draw the flight-phase progression as a row of segments (PHASE_ORDER),
    with the current phase lit in its accent color and the rest dimmed.
    """
    n = len(PHASE_ORDER)
    gap = 10 * S
    seg_w = (total_w - gap * (n - 1)) / n
    h = 46 * S
    x = cx - total_w / 2
    y0 = cy - h / 2
    active_idx = PHASE_ORDER.index(active) if active in PHASE_ORDER else -1
    for i, phase in enumerate(PHASE_ORDER):
        color = PHASE_COLORS[phase]
        is_active = (i == active_idx)
        is_past = (active_idx >= 0 and i < active_idx)
        box = [x, y0, x + seg_w, y0 + h]
        if is_active:
            d.rounded_rectangle(box, radius=int(8 * S), fill=color)
            txt_fill = (10, 14, 20, 255)
        else:
            # past phases keep a hint of their color; future ones stay grey
            outline = color if is_past else PANEL_LN
            d.rounded_rectangle(box, radius=int(8 * S), fill=PANEL,
                                outline=outline, width=max(1, int(2 * S)))
            txt_fill = color if is_past else DIM
        d.text((x + seg_w / 2, y0 + h / 2), phase.upper(),
               font=font(22 * S, "bold"), fill=txt_fill, anchor="mm")
        x += seg_w + gap


def fmt_mission_time(sec):
    """Format seconds-since-liftoff as a mission clock: T+M:SS.s / T-M:SS.s."""
    sign = "+" if sec >= 0 else "-"
    sec = abs(sec)
    m = int(sec // 60)
    s = sec - 60 * m
    return f"T{sign}{m:01d}:{s:04.1f}"


def draw_attitude(base, cx, cy, R, pitch, roll):
    """Draw an artificial-horizon (attitude) instrument centered at (cx, cy)
    with radius R, showing the vehicle's pitch and roll.

    Technique: render the moving sky/ground/ladder onto its own square layer,
    rotate that whole layer by the roll angle, then paste it through a circular
    mask so only the disc shows. The fixed aircraft reference and bezel are
    drawn on top afterwards (they don't move with the vehicle).
    """
    size = 2 * R
    ai = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    ad = ImageDraw.Draw(ai)

    # Pitch shifts the horizon vertically; 45 deg maps to the disc radius.
    px_per_deg = R / 45.0
    horizon_y = R + pitch * px_per_deg
    # Sky (top) then ground (bottom), drawn oversized so that when the layer is
    # rotated for roll, the corners never expose empty transparent pixels.
    ad.rectangle([-size, -size, 2 * size, horizon_y], fill=(40, 90, 140, 220))
    ad.rectangle([-size, horizon_y, 2 * size, 2 * size], fill=(120, 80, 45, 220))
    ad.line([-size, horizon_y, 2 * size, horizon_y], fill=WHITE, width=max(2, int(3 * S)))
    # Pitch ladder: tick marks every 10 deg (longer ticks every 20 deg).
    for deg in range(-30, 31, 10):
        if deg == 0:
            continue   # the horizon line already marks 0
        yy = R + (pitch - deg) * px_per_deg
        half = R * 0.28 if deg % 20 == 0 else R * 0.16
        ad.line([R - half, yy, R + half, yy], fill=WHITE, width=max(1, int(2 * S)))

    # Roll the entire instrument face about its center.
    ai = ai.rotate(roll, resample=Image.BICUBIC, center=(R, R))

    # Clip the square layer to a circle and stamp it onto the frame.
    mask = Image.new("L", (size, size), 0)
    ImageDraw.Draw(mask).ellipse([0, 0, size, size], fill=255)
    base.paste(ai, (int(cx - R), int(cy - R)), mask)

    # Fixed overlay (drawn on the frame, not the rotating layer):
    d = ImageDraw.Draw(base)
    d.ellipse([cx - R, cy - R, cx + R, cy + R], outline=WHITE, width=max(2, int(3 * S)))  # bezel
    # Aircraft reference: two wings and a center dot marking the airframe.
    w = R * 0.5
    d.line([cx - w, cy, cx - w * 0.35, cy], fill=CYAN, width=max(3, int(4 * S)))
    d.line([cx + w * 0.35, cy, cx + w, cy], fill=CYAN, width=max(3, int(4 * S)))
    d.ellipse([cx - 4 * S, cy - 4 * S, cx + 4 * S, cy + 4 * S], fill=CYAN)


def render_frame(fr, i, scene):
    """Draw the full HUD for frame index `i` and return an RGBA image with a
    fully transparent background (only the HUD elements carry alpha).

    `scene` holds the static tape scales (altitude ceiling, vertical-speed
    range) computed once over the whole flight so the sliders don't rescale
    frame to frame.
    """
    img = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))   # transparent canvas
    d = ImageDraw.Draw(img)
    m = int(64 * S)  # uniform screen margin (a bit roomier for cleaner spacing)

    status = str(fr["status"][i])
    pcolor = PHASE_COLORS.get(status, WHITE)   # phase drives several accent colors

    # ---------- top-center: mission clock ----------
    clock = fmt_mission_time(fr["mission_t"][i])
    cfont = font(60 * S, "mono")
    cw = d.textlength(clock, font=cfont)
    panel(d, [WIDTH / 2 - cw / 2 - 34 * S, m - 12 * S,
              WIDTH / 2 + cw / 2 + 34 * S, m + 74 * S])
    d.text((WIDTH / 2, m + 31 * S), clock, font=cfont, fill=WHITE, anchor="mm")

    # ---------- top-left: altitude readout ----------
    readout(d, m, m, "ALTITUDE  AGL", f"{fr['alt_agl'][i]:,.0f}", "ft",
            color=CYAN, vsize=104, align="left")
    readout(d, m, m + 150 * S, "PEAK", f"{fr['max_agl'][i]:,.0f}", "ft",
            color=DIM, vsize=44, align="left")

    # ---------- top-right: vertical speed + g readouts ----------
    rx = WIDTH - m
    readout(d, rx, m, "VERTICAL SPEED", f"{fr['vspeed'][i]:+,.0f}", "ft/s",
            color=WHITE, vsize=104, align="right")
    readout(d, rx, m + 150 * S, "ACCEL", f"{fr['accel_g'][i]:.1f}", "g",
            color=pcolor, vsize=44, align="right")

    # ---------- vertical tapes (sliders), hugging each edge ----------
    tape_top = int(320 * S)
    tape_h = HEIGHT - tape_top - int(240 * S)
    draw_vtape(img, m + 8 * S, tape_top, tape_h, float(fr["alt_agl"][i]),
               0, scene["alt_ceiling"], "ft AGL", CYAN, edge="left")
    draw_vtape(img, WIDTH - m - 8 * S, tape_top, tape_h, float(fr["vspeed"][i]),
               -scene["vspd_range"], scene["vspd_range"], "ft/s", WHITE,
               bipolar=True, edge="right")

    # ---------- bottom-center: flight-phase strip ----------
    draw_phase_strip(d, WIDTH / 2, HEIGHT - m - 24 * S, WIDTH * 0.5, status)

    # ---------- attitude indicator, above the phase strip (centered) ----------
    R = int(120 * S)
    ax, ay = WIDTH / 2, HEIGHT - m - 24 * S - 46 * S - R - 40 * S
    draw_attitude(img, ax, ay, R, float(fr["pitch"][i]), float(fr["roll"][i]))
    d.text((ax, ay - R - 26 * S), "ATTITUDE", font=font(20 * S, "bold"),
           fill=DIM, anchor="mm")

    return img


def build_scene(fr):
    """Compute the static tape scales once, from the full flight, so the
    sliders keep a fixed scale across every frame.
    """
    alt_step = _nice_step(float(fr["max_agl"][-1]) or 1)
    vspd_step = _nice_step(float(np.max(np.abs(fr["vspeed"]))) or 1)
    return {
        "alt_ceiling": max(_nice_ceil(float(fr["max_agl"][-1]), alt_step), alt_step),
        "vspd_range": max(_nice_ceil(float(np.max(np.abs(fr["vspeed"]))), vspd_step), vspd_step),
    }


# ----------------------------------------------------------------------------
# Output: image sequence + optional ProRes 4444 (alpha) mux
# ----------------------------------------------------------------------------
def output_dir():
    """Where everything is written: ~/Downloads/ndrt_overlay/ (frames go in a
    subfolder, the final .mov sits at the top).
    """
    return Path.home() / "Downloads" / "ndrt_overlay"


def find_ffmpeg():
    """Prefer a system ffmpeg; otherwise fall back to the one bundled by
    the imageio-ffmpeg pip package, so no separate install is needed.
    """
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def mux_prores(frames_dir, out_path):
    """Assemble the PNG frame sequence into a single ProRes 4444 QuickTime clip
    that preserves the alpha channel, via ffmpeg.

    Key flags: profile 4444 + pixel format yuva444p10le is the combination that
    actually carries transparency (the 'a' in yuva). That's what lets the clip
    composite over the footage in Premiere with no chroma keying.
    """
    ffmpeg = find_ffmpeg()
    cmd = [
        ffmpeg or "ffmpeg", "-y",                        # -y: overwrite existing .mov
        "-framerate", str(FPS),
        "-i", str(frames_dir / "frame_%06d.png"),        # the zero-padded sequence
        "-c:v", "prores_ks", "-profile:v", "4444",
        "-pix_fmt", "yuva444p10le", "-alpha_bits", "16",  # <- alpha-preserving
        str(out_path),
    ]
    if not ffmpeg:
        print("\nffmpeg not found -> frames rendered but not muxed.")
        print("Fix:  pip install -r requirements.txt   (installs a bundled ffmpeg)")
        print("Then run this to build the ProRes 4444 (alpha) clip:\n  " + " ".join(cmd))
        return False
    print("Muxing ProRes 4444 (alpha) ...")
    subprocess.run(cmd, check=True)
    print(f"Wrote {out_path}")
    return True


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    """Run the full pipeline: load the log, detect events, resample to the
    frame rate, render the HUD frames, and mux the ProRes overlay clip."""
    # Pipeline: locate & load the log -> detect the flight events -> compute the
    # render window -> resample to the frame rate -> render frames -> mux.
    csv_path = locate_csv()
    log = load_log(csv_path)
    ev = detect_events(log)
    start, end = build_window(log, ev)

    # Echo what was detected so the numbers can be sanity-checked at a glance.
    print("\n--- flight events (log clock) ---")
    print(f"  liftoff  T-0 : {ev['t_ignition']:.3f} s")
    print(f"  apogee       : {ev['t_apogee']:.3f} s  ({ev['alt_apogee'] - ev['pad_alt']:,.0f} ft AGL)")
    print(f"  touchdown    : {ev['t_landing']:.3f} s")
    print(f"  pad altitude : {ev['pad_alt']:,.1f} ft MSL")
    print(f"  render window: {start:.3f} -> {end:.3f} s  ({end - start:.1f} s)")
    print(f"  format       : {WIDTH}x{HEIGHT} @ {FPS} fps  (states: {INCLUDE_STATES})")

    fr = resample(log, ev, start, end)
    n = len(fr["t"])
    scene = build_scene(fr)   # fixed tape scales for the whole flight

    # Prepare a clean output folder (wipe stale PNGs from a previous run so an
    # old, longer render can't leave orphan frames that ffmpeg would pick up).
    out = output_dir()
    preview = PREVIEW_FRAMES > 0
    frames_dir = out / ("preview" if preview else "frames")
    frames_dir.mkdir(parents=True, exist_ok=True)
    for old in frames_dir.glob("*.png"):
        old.unlink()

    # Preview mode: render just a handful of evenly-spaced frames and stop, for
    # fast iteration on the HUD design without a multi-minute full render.
    if preview:
        idxs = np.linspace(0, n - 1, min(PREVIEW_FRAMES, n)).astype(int)
        print(f"\nPREVIEW: rendering {len(idxs)} sample frames -> {frames_dir}")
        for k, i in enumerate(idxs):
            render_frame(fr, i, scene).save(frames_dir / f"preview_{k:03d}.png")
        print("Done. Open the PNGs to check the design, then set PREVIEW_FRAMES=0.")
        return

    # Full render: one PNG per frame, zero-padded so ffmpeg's %06d glob orders
    # them correctly. Progress is printed on one rewritten line.
    print(f"\nRendering {n} frames -> {frames_dir}")
    for i in range(n):
        render_frame(fr, i, scene).save(frames_dir / f"frame_{i:06d}.png")
        if i % 100 == 0 or i == n - 1:
            print(f"  {i + 1}/{n}", end="\r", flush=True)
    print()

    mux_prores(frames_dir, out / "ndrt_overlay.mov")


if __name__ == "__main__":
    main()
