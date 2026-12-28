
"""
HOW IT WORKS
    Your RIGHT hand draws glowing lines in the air (pinch = pen down).
  A white playhead sweeps left to right, over and over. Every time it touches a line, that line
  plays a note: the HIGHER the line is on the screen, the HIGHER the note. So your scribbles are
  both a picture and a piece of sheet music. Your LEFT hand opens a menu to choose the instrument.
 
CODE MAP (sections in this file, top to bottom)
  1. CONFIG            - settings you can change
  2. INSTRUMENTS       - the sound recipes and the note scale
  3. AUDIO             - the sound engine that plays the notes with reverb
  4. STROKE SMOOTHING  - turns shaky hand movement into clean curves
  5. HANDS             - reads pinch / open palm / left or right from the camera
  6. DRAWING           - everything you see: glass lines, grid, charms, menu
  7. MAIN LOOP         - runs ~30 times per second and ties everything together
 
Install:   pip install mediapipe opencv-python numpy pygame
Run:       python scribble_synth.py
 
RIGHT hand: pinch thumb + index to draw (or to drop a gold charm when CHARM is selected).
LEFT hand : hold an open palm for 0.5 s to open the instrument menu,
            point your index finger at a slice, then pinch to pick it.
Keys      : 1-7 pick instrument (7 = charm) | U show/hide UI | Z undo | C clear | Q or ESC quit
"""


import math
import os
import time
import threading
import urllib.request

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import pygame

# ---------------- CONFIG ----------------
LOOP_SECONDS = 4.8          # one playhead sweep (measured from the video)
SR, CHUNK = 44100, 1024     # audio sample rate / block size
W, H = 960, 720             # display size (4:3)
SHOW_SCALE = 0.7           # window size: 1.0 = full, 0.7 = smaller, 0.5 = tiny
FLIP_HANDS = False          # set True if your left/right hands are swapped
HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, "hand_landmarker.task")
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/1/hand_landmarker.task")

# Soft tones like the video: strong fundamental, a little 2nd/3rd partial, nothing harsh above.
# parts = (partial ratio, amount); det = detune in cents; att/rel = fade in/out seconds; o = octave offset in semitones
INST = [
    dict(n="PIANO",   c=(198, 122, 255), sh="sin", parts=[(1, 1), (2, .18), (3, .05)],           det=0, att=.06, rel=1.4, g=.20, o=0),
    dict(n="SAW",     c=(100, 229, 155), sh="saw", parts=[(1, 1), (2, .30), (3, .12), (4, .05)], det=0, att=.20, rel=1.2, g=.15, o=0),
    dict(n="BELL",    c=(255, 209, 90),  sh="sin", parts=[(1, 1), (2, .20), (4, .08)],           det=0, att=.04, rel=1.6, g=.20, o=0),
    dict(n="MARIMBA", c=(63, 210, 255),  sh="sin", parts=[(1, 1), (3, .15), (4, .06)],           det=0, att=.05, rel=1.0, g=.20, o=0),
    dict(n="STRINGS", c=(67, 159, 255),  sh="saw", parts=[(1, 1), (2, .25), (3, .10)],           det=0, att=.45, rel=1.8, g=.15, o=0),
    dict(n="BASS",    c=(255, 255, 255), sh="sin", parts=[(1, 1), (2, .30)],                     det=0, att=.10, rel=.8,  g=.24, o=-12),
    dict(n="CHARM",   c=(0, 215, 255),   sh="sin", charm=True),
]
PING = dict(parts=[(1, 1), (2, .2), (3, .07)], det=0, g=.22)      # soft music-box ping for charms

LOW, SPAN = 57, 24                      # screen height = A3 .. A5
SCALE = {0, 2, 4, 7, 9}                 # C major pentatonic (gentle pull toward these notes)


def mtof(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def pitch(I, y):
    """Height (0 top .. 1 bottom) -> midi note, always on the pentatonic scale so it never clashes."""
    m = LOW + (1 - y) * SPAN
    near = min((q for q in range(LOW - 1, LOW + SPAN + 2) if q % 12 in SCALE), key=lambda q: abs(q - m))
    return near + I.get("o", 0)


# ---------------- AUDIO ----------------
class Synth(threading.Thread):
    """Streams audio in a background thread. Each (stroke, crossing) is one gliding voice."""

    def __init__(self):
        super().__init__(daemon=True)
        self.lock = threading.Lock()
        self.v = {}
        self.alive = True
        self.cnt = 0
        self.COMB = (1557, 1617, 1491, 1422, 1277, 1356)      # reverb delay lines (samples)
        self.AP = (1103, 1307)
        self.cb = [np.zeros(d, np.float32) for d in self.COMB]
        self.cp = [0] * len(self.COMB)
        self.ab = [np.zeros(d, np.float32) for d in self.AP]
        self.ap = [0] * len(self.AP)

    def set(self, key, inst, hz):
        with self.lock:
            v = self.v.get(key)
            if v is None:
                v = self.v[key] = dict(i=inst, f=hz, a=0.0, p=[0.0, 0.0], hz=hz, t=0.0)
            v["hz"] = hz
            v["t"] = time.time()

    def ping(self, hz):
        with self.lock:
            self.cnt += 1
            self.v[("ping", self.cnt)] = dict(i=-1, f=hz, hz=hz, a=PING["g"], p=[0.0, 0.0], t=0.0, new=True)

    def kill(self, sid):
        with self.lock:
            for k in [k for k in self.v if k[0] == sid]:
                del self.v[k]

    def clear(self):
        with self.lock:
            self.v.clear()

    def render(self):
        n = CHUNK
        out = np.zeros(n, np.float32)
        now = time.time()
        with self.lock:
            for key in list(self.v):
                v = self.v[key]
                if v["i"] < 0:                                   # charm ping: instant start, exponential fade
                    I = PING
                    amps = v["a"] * np.exp(-np.arange(n) / SR / .6)
                    if v.pop("new", False):
                        amps = amps * np.minimum(1.0, np.arange(n) / 60.0)
                    v["a"] = float(amps[-1])
                    freqs = np.full(n, v["hz"])
                    if v["a"] < 1e-3:
                        del self.v[key]
                else:
                    I = INST[v["i"]]
                    alive = now - v["t"] < .12
                    tgt = I["g"] if alive else 0.0
                    tau = I["att"] if alive else I["rel"] / 3
                    a0 = v["a"]
                    a1 = a0 + (tgt - a0) * (1 - math.exp(-n / SR / tau))
                    f0 = v["f"]
                    f1 = f0 + (v["hz"] - f0) * (1 - math.exp(-n / SR / .08))     # soft slide between notes
                    v["a"], v["f"] = a1, f1
                    if not alive and a1 < 1e-4:
                        del self.v[key]
                        continue
                    freqs = np.linspace(f0, f1, n, endpoint=False)
                    amps = np.linspace(a0, a1, n, endpoint=False)
                dets = [-I["det"], I["det"]] if I["det"] else [0]
                w = np.zeros(n)
                for j, d in enumerate(dets):
                    ph = v["p"][j] + np.cumsum(2 * np.pi * freqs * 2 ** (d / 1200) / SR)
                    v["p"][j] = ph[-1]
                    for r, amp in I["parts"]:
                        w += amp * np.sin(r * ph)
                out += (amps * w / len(dets)).astype(np.float32)
        out *= .75
        y = out + self.reverb(out) * .5
        s = (np.tanh(y) * 30000).astype(np.int16)
        return pygame.sndarray.make_sound(np.ascontiguousarray(np.column_stack([s, s])))

    def reverb(self, x):
        """Soft hall reverb (parallel combs + allpasses): the dreamy 'cave/forest' tail."""
        n = len(x)
        ar = np.arange(n)
        wet = np.zeros(n, np.float32)
        for i, d in enumerate(self.COMB):
            idx = (self.cp[i] + ar) % d
            y = x + self.cb[i][idx] * .9
            self.cb[i][idx] = y
            self.cp[i] = (self.cp[i] + n) % d
            wet += y
        wet /= len(self.COMB)
        for j, d in enumerate(self.AP):
            idx = (self.ap[j] + ar) % d
            v = wet + self.ab[j][idx] * .5
            wet = -.5 * v + self.ab[j][idx]
            self.ab[j][idx] = v
            self.ap[j] = (self.ap[j] + n) % d
        return (wet + np.roll(wet, 1)) * .5 * .35         # slight darkening

    def run(self):
        ch = pygame.mixer.Channel(0)
        while self.alive:
            if ch.get_queue() is None:
                snd = self.render()
                if ch.get_busy():
                    ch.queue(snd)
                else:
                    ch.play(snd)
            else:
                time.sleep(.002)


# ---------------- STROKE SMOOTHING ----------------
def resample(P, step):
    R, acc = [P[0]], 0.0
    for i in range(1, len(P)):
        a, b = P[i - 1], P[i]
        d = math.hypot(b[0] - a[0], b[1] - a[1])
        if d == 0:
            continue
        while acc + d >= step:
            t = (step - acc) / d
            a = (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)
            R.append(a)
            d = math.hypot(b[0] - a[0], b[1] - a[1])
            acc = 0.0
        acc += d
    R.append(P[-1])
    return R


def blur(P, w):
    out = []
    for i, p in enumerate(P):
        if i == 0 or i == len(P) - 1:
            out.append(p)
            continue
        k = min(w, i, len(P) - 1 - i)
        xs = sum(P[i + j][0] for j in range(-k, k + 1)) / (2 * k + 1)
        ys = sum(P[i + j][1] for j in range(-k, k + 1)) / (2 * k + 1)
        out.append((xs, ys))
    return out


def chaikin(P):
    R = [P[0]]
    for a, b in zip(P, P[1:]):
        R.append((a[0] * .75 + b[0] * .25, a[1] * .75 + b[1] * .25))
        R.append((a[0] * .25 + b[0] * .75, a[1] * .25 + b[1] * .75))
    R.append(P[-1])
    return R


def finish(P):
    R = resample(P, .012)
    if len(R) < 4:
        return R
    return chaikin(chaikin(blur(blur(R, 3), 3)))


def crossings(pts, px):
    """Every place the playhead crosses the stroke (a circle crosses twice): (x, y, dx, index)."""
    c, li = [], -9
    for i, p in enumerate(pts):
        dx = abs(p[0] - px)
        if dx >= .016:
            continue
        if c and i - li <= 2:
            if dx < c[-1][2]:
                c[-1] = (p[0], p[1], dx, i)
        else:
            c.append((p[0], p[1], dx, i))
        li = i
    return sorted(c, key=lambda q: q[1])[:4]


# ---------------- HANDS ----------------
def analyze(result):
    hands = []
    for lms, hd in zip(result.hand_landmarks, result.handedness):
        def d(a, b):
            return math.hypot(lms[a].x - lms[b].x, lms[a].y - lms[b].y)
        size = d(0, 9)
        pinch = d(4, 8) < size * .35
        palm = (not pinch) and all(lms[a].y < lms[b].y - .02 for a, b in ((8, 6), (12, 10), (16, 14), (20, 18)))
        left = hd[0].category_name.lower() == "left"
        if FLIP_HANDS:
            left = not left
        hands.append(dict(
            side="left" if left else "right", pinch=pinch, palm=palm,
            pt=((lms[4].x + lms[8].x) / 2, (lms[4].y + lms[8].y) / 2),
            tip=(lms[8].x, lms[8].y), c=(lms[9].x, lms[9].y),
            kp=[(lms[i].x, lms[i].y) for i in (4, 8, 12)]))
    return hands


# ---------------- DRAWING ----------------
def lerp(c1, c2, t):
    return tuple(int(a + (b - a) * t) for a, b in zip(c1, c2))


def make_grid():
    g = np.zeros((H, W, 3), np.uint8)
    for m in range(LOW, LOW + SPAN + 1):
        y = int(H * (1 - (m - LOW) / SPAN))
        big = m % 12 == 0
        cv2.line(g, (0, y), (W, y), (16, 16, 16) if big else (6, 6, 6), 1)
        if big:
            cv2.putText(g, "C%d" % (m // 12 - 1), (3, y - 2), cv2.FONT_HERSHEY_SIMPLEX, .28, (110, 110, 110), 1, cv2.LINE_AA)
    for i in range(1, 8):
        cv2.line(g, (i * W // 8, 0), (i * W // 8, H), (6, 6, 6), 1)
    return g


def make_vignette():
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    r = np.sqrt(((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2)
    v = np.clip(1.1 - .22 * r ** 2, .72, 1.0)
    return cv2.merge([(v * 255).astype(np.uint8)] * 3)


def to_px(pts):
    return np.array([[x * W, y * H] for x, y in pts], np.int32).reshape(-1, 1, 2)


def draw_tube(frame, pts, c):
    """Glossy glass tube: dark edge -> colour -> light core, plus a white specular streak."""
    dark = (25, 12, 8)
    for width, col in ((19, lerp(c, dark, .75)), (16, lerp(c, dark, .4)), (13, c),
                       (10, lerp(c, (255, 255, 255), .35)), (6, lerp(c, (255, 255, 255), .7))):
        cv2.polylines(frame, [pts], False, col, width, cv2.LINE_AA)
    cv2.polylines(frame, [pts + np.array([[[3, 3]]], np.int32)], False, lerp(c, (255, 255, 255), .25), 1, cv2.LINE_AA)
    cv2.polylines(frame, [pts - np.array([[[3, 3]]], np.int32)], False, (255, 255, 255), 2, cv2.LINE_AA)


def draw_strokes(frame, strokes, hot, px):
    layer = np.zeros_like(frame)
    for s in strokes:
        if len(s["pts"]) > 1:
            cv2.polylines(layer, [to_px(s["pts"])], False, INST[s["i"]]["c"], 20 if s["id"] in hot else 12, cv2.LINE_AA)
    cv2.line(layer, (int(px * W), 0), (int(px * W), H), (255, 255, 255), 5)
    small = cv2.GaussianBlur(cv2.resize(layer, (W // 4, H // 4)), (0, 0), 3)       # neon glow
    frame = cv2.add(frame, (cv2.resize(small, (W, H)) * .38).astype(np.uint8))
    for s in strokes:
        if len(s["pts"]) > 1:
            draw_tube(frame, to_px(s["pts"]), INST[s["i"]]["c"])
    return frame


def charm_poly(k):
    t = np.linspace(0, 2 * math.pi, 40, endpoint=False)
    if k == 0:
        return np.stack([.9 * np.cos(t), .55 * np.sin(t)], 1)
    if k == 1:
        return np.stack([.75 * np.sin(t) * np.sin(t / 2), -np.cos(t)], 1)
    a = np.linspace(0, 2 * math.pi, 8, endpoint=False)
    r = np.where(np.arange(8) % 2 == 0, 1.0, .38)
    return np.stack([r * np.cos(a), r * np.sin(a)], 1)


def draw_charm(frame, ch):
    s = 15 + 6 * ch["flash"]
    c, sn = math.cos(ch["rot"]), math.sin(ch["rot"])
    R = np.array([[c, -sn], [sn, c]])
    poly = charm_poly(ch["k"]) @ R.T
    cx, cy = ch["x"] * W, ch["y"] * H
    if ch["flash"] > .05:
        ov = frame.copy()
        cv2.circle(ov, (int(cx), int(cy)), int(s * 2), (60, 190, 255), -1, cv2.LINE_AA)
        frame = cv2.addWeighted(ov, .35 * ch["flash"], frame, 1 - .35 * ch["flash"], 0)
    cv2.fillPoly(frame, [(poly * s * 1.15 + [cx, cy]).astype(np.int32)], (10, 50, 100), cv2.LINE_AA)    # dark rim
    cv2.fillPoly(frame, [(poly * s + [cx, cy]).astype(np.int32)], (42, 170, 232), cv2.LINE_AA)          # gold
    cv2.fillPoly(frame, [(poly * s * .62 + [cx - s * .18, cy - s * .22]).astype(np.int32)], (140, 215, 255), cv2.LINE_AA)
    cv2.circle(frame, (int(cx - s * .3), int(cy - s * .35)), max(1, int(s * .12)), (255, 255, 255), -1, cv2.LINE_AA)
    return frame


def draw_menu(frame, cx, cy, cur, hover):
    n = len(INST)
    st = 2 * math.pi / n
    ov = frame.copy()
    for k, I in enumerate(INST):
        a0 = k * st - math.pi / 2 - st / 2
        angs = np.linspace(a0, a0 + st, 14)
        outer = [(cx + 140 * math.cos(a), cy + 140 * math.sin(a)) for a in angs]
        inner = [(cx + 48 * math.cos(a), cy + 48 * math.sin(a)) for a in angs[::-1]]
        poly = np.array(outer + inner, np.int32)
        cv2.fillPoly(ov, [poly], (105, 105, 105) if k == hover else (42, 30, 26))
        cv2.polylines(ov, [poly], True, I["c"] if k == hover else (85, 85, 85), 2, cv2.LINE_AA)
    cv2.circle(ov, (int(cx), int(cy)), 44, (36, 24, 20), -1, cv2.LINE_AA)
    frame = cv2.addWeighted(ov, .82, frame, .18, 0)
    for k, I in enumerate(INST):
        m = k * st - math.pi / 2
        tx, ty = cx + 98 * math.cos(m), cy + 98 * math.sin(m)
        glyph = []                                                    # little waveform icon
        for i in range(17):
            u = i / 16
            yy = ((u * 3) % 1 - .5) * 10 if I["sh"] == "saw" else math.sin(u * 4 * math.pi) * 5
            glyph.append((tx - 14 + u * 28, ty - 9 + yy))
        cv2.polylines(frame, [np.array(glyph, np.int32)], False, I["c"], 2, cv2.LINE_AA)
        size = cv2.getTextSize(I["n"], cv2.FONT_HERSHEY_SIMPLEX, .4, 1)[0]
        cv2.putText(frame, I["n"], (int(tx - size[0] / 2), int(ty + 14)), cv2.FONT_HERSHEY_SIMPLEX, .4, I["c"], 1, cv2.LINE_AA)
    size = cv2.getTextSize(INST[cur]["n"], cv2.FONT_HERSHEY_SIMPLEX, .5, 1)[0]
    cv2.putText(frame, INST[cur]["n"], (int(cx - size[0] / 2), int(cy + 5)), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1, cv2.LINE_AA)
    return frame


# ---------------- MAIN ----------------
def main():
    if not os.path.exists(MODEL):
        print("Downloading hand model (about 10 MB)...")
        urllib.request.urlretrieve(MODEL_URL, MODEL)

    pygame.mixer.pre_init(SR, -16, 2, 1024)
    pygame.mixer.init()
    synth = Synth()
    synth.start()

    options = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=MODEL),
        running_mode=vision.RunningMode.VIDEO, num_hands=2,
        min_hand_detection_confidence=.5, min_tracking_confidence=.5)
    landmarker = vision.HandLandmarker.create_from_options(options)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise SystemExit("Cannot open the camera (close Zoom/Teams/OBS and try again).")

    grid, vig = make_grid(), make_vignette()
    strokes, charms, active, smooth, lost, next_id = [], [], None, None, 0, 0
    cur, menu, palm_since, hover, was_pinch, ui = 0, None, 0.0, -1, False, True
    t0, last_ts = time.time(), -1

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)                       # mirror like a selfie
        fh, fw = frame.shape[:2]
        tw = int(fh * 4 / 3)
        if tw < fw:                                      # centre-crop to 4:3
            x0 = (fw - tw) // 2
            frame = frame[:, x0:x0 + tw]
        frame = cv2.resize(frame, (W, H))
        frame = cv2.multiply(cv2.convertScaleAbs(frame, alpha=.95), vig, scale=1 / 255.0)

        ts = int((time.time() - t0) * 1000)
        ts = ts if ts > last_ts else last_ts + 1
        last_ts = ts
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)
        hands = analyze(res)
        now = time.time()

        L = next((h for h in hands if h["side"] == "left"), None)
        R = next((h for h in hands if h["side"] == "right"), None)
        pinching = R if (R and R["pinch"]) else None
        palm = L if (L and L["palm"]) else None

        # ---- left hand: instrument menu ----
        if menu is None:
            if palm:
                palm_since = palm_since or now
                if now - palm_since > .5:
                    menu = dict(x=palm["c"][0] * W, y=palm["c"][1] * H, gone=0)
                    palm_since = 0.0
            else:
                palm_since = 0.0
        else:
            hover = -1
            if L:
                dx, dy = L["tip"][0] * W - menu["x"], L["tip"][1] * H - menu["y"]
                if math.hypot(dx, dy) > 48:
                    st = 2 * math.pi / len(INST)
                    hover = int(((math.atan2(dy, dx) + math.pi / 2 + st / 2) % (2 * math.pi)) / st) % len(INST)
                menu["gone"] = 0
                if L["pinch"] and hover >= 0:
                    cur, menu = hover, None
            else:
                menu["gone"] += 1
                if menu["gone"] > 45:
                    menu = None

        # ---- right hand: draw a line, or drop a charm ----
        if INST[cur].get("charm"):
            if pinching and not was_pinch:
                charms.append(dict(x=pinching["pt"][0], y=pinching["pt"][1], k=len(charms) % 3,
                                   rot=np.random.rand() * 6, flash=0.0, inside=False))
            was_pinch = bool(pinching)
        else:
            was_pinch = False
            if pinching:
                lost = 0
                p = pinching["pt"]
                if smooth is None:
                    smooth = p
                else:
                    d = math.hypot(p[0] - smooth[0], p[1] - smooth[1])
                    a = min(.4, max(.07, .07 + d * 6))
                    smooth = (smooth[0] + (p[0] - smooth[0]) * a, smooth[1] + (p[1] - smooth[1]) * a)
                if active is None:
                    active = dict(id=next_id, i=cur, pts=[])
                    next_id += 1
                    strokes.append(active)
                if not active["pts"] or math.hypot(active["pts"][-1][0] - smooth[0], active["pts"][-1][1] - smooth[1]) > .006:
                    active["pts"].append(smooth)
            elif active is not None:
                lost += 1
                if lost > 3:
                    if len(active["pts"]) < 4:
                        strokes.remove(active)
                    else:
                        active["pts"] = finish(active["pts"])
                    active, smooth = None, None

        # ---- playhead -> sound ----
        px = (now / LOOP_SECONDS) % 1
        hot, marks = set(), []
        for s in strokes:
            if s is active:
                continue
            for k, q in enumerate(crossings(s["pts"], px)):
                synth.set((s["id"], k), s["i"], mtof(pitch(INST[s["i"]], q[1])))
                hot.add(s["id"])
                marks.append((s, q))
        for ch in charms:
            dd = (px - ch["x"]) % 1
            if dd < .02 and not ch["inside"]:
                ch["inside"], ch["flash"] = True, 1.0
                synth.ping(mtof(pitch(dict(o=12), ch["y"])))
            elif dd >= .02:
                ch["inside"] = False
            ch["flash"] *= .93

        # ---- render ----
        if ui:
            frame = cv2.add(frame, grid)
        frame = draw_strokes(frame, strokes, hot, px)
        for s, q in marks:                                   # bright spot + white node at each crossing
            seg = s["pts"][max(0, q[3] - 7): q[3] + 8]
            if len(seg) > 1:
                cv2.polylines(frame, [to_px(seg)], False, (255, 255, 255), 7, cv2.LINE_AA)
            cv2.circle(frame, (int(q[0] * W), int(q[1] * H)), 7, (60, 40, 30), -1, cv2.LINE_AA)
            cv2.circle(frame, (int(q[0] * W), int(q[1] * H)), 5, (255, 255, 255), -1, cv2.LINE_AA)
        for ch in charms:
            frame = draw_charm(frame, ch)
        x = int(px * W)
        cv2.line(frame, (x, 0), (x, H), (255, 255, 255), 2, cv2.LINE_AA)
        if ui:
            for h in hands:
                for kx, ky in h["kp"]:
                    cv2.rectangle(frame, (int(kx * W) - 4, int(ky * H) - 4), (int(kx * W) + 4, int(ky * H) + 4), (255, 255, 255), 1)
        if INST[cur].get("charm") and R:                     # yellow ring cursor in charm mode
            cv2.circle(frame, (int(R["pt"][0] * W), int(R["pt"][1] * H)), 9 if R["pinch"] else 16, (60, 200, 255), 3, cv2.LINE_AA)
        if menu:
            frame = draw_menu(frame, menu["x"], menu["y"], cur, hover)
        cv2.rectangle(frame, (W - 62, 6), (W - 6, 24), (0, 0, 0), -1)
        cv2.putText(frame, "Show UI", (W - 57, 19), cv2.FONT_HERSHEY_SIMPLEX, .38, (255, 255, 255), 1, cv2.LINE_AA)
        if ui:
            cv2.putText(frame, INST[cur]["n"], (12, 28), cv2.FONT_HERSHEY_SIMPLEX, .7, INST[cur]["c"], 2, cv2.LINE_AA)
            cv2.putText(frame, "RIGHT pinch=draw | LEFT open palm=menu | 1-7 | U UI | Z undo | C clear | Q quit",
                        (10, H - 10), cv2.FONT_HERSHEY_SIMPLEX, .42, (220, 220, 220), 1, cv2.LINE_AA)
        if SHOW_SCALE != 1:
            frame = cv2.resize(frame, None, fx=SHOW_SCALE, fy=SHOW_SCALE, interpolation=cv2.INTER_AREA)
        cv2.imshow("Scribble Synth", frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q")):
            break
        if ord("1") <= key <= ord("7"):
            cur = key - ord("1")
        elif key == ord("u"):
            ui = not ui
        elif key == ord("z"):
            if strokes:
                s = strokes.pop()
                synth.kill(s["id"])
                if s is active:
                    active, smooth = None, None
            elif charms:
                charms.pop()
        elif key == ord("c"):
            strokes.clear()
            charms.clear()
            synth.clear()
            active, smooth = None, None

    synth.alive = False
    cap.release()
    cv2.destroyAllWindows()
    pygame.mixer.quit()


if __name__ == "__main__":
    main()
