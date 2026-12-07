"""A closed eye opens, its red iris wakes up three spinning tomoe, it blinks, and the
tomoe sweep into a pinwheel before the eye shuts and blows away."""
import math
import os
import sys
import time

print("art by @edjonesv", flush=True)
os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"

import numpy as np
import pygame

W, H = 960, 760
FONT_SIZE = 10
FPS = 30
RECORD = "--record" in sys.argv
OUT_DIR = "frames"
if RECORD:
    os.makedirs(OUT_DIR, exist_ok=True)

pygame.init()
screen = pygame.display.set_mode((W, H))
pygame.display.set_caption("eye.py")
font = pygame.font.SysFont("consolas,menlo,dejavusansmono,liberationmono,couriernew", FONT_SIZE, bold=True)
cw, ch = font.size("M")
COLS, ROWS = W // cw, H // ch

GLITCH = "01<>{}[]#$%&*+=?!ABXZ"
CAM = 5.0
LIGHT = np.array([-0.5, 0.6, 0.75])
LIGHT = LIGHT / np.linalg.norm(LIGHT)
HALF_V = LIGHT + np.array([0.0, 0.0, 1.0])
HALF_V = HALF_V / np.linalg.norm(HALF_V)


# ---- helpers ----------------------------------------------------------------
def ss(a, b, x):
    """Smooth 0 to 1 as x goes from a to b."""
    k = np.clip((x - a) / (b - a), 0.0, 1.0)
    return k * k * (3 - 2 * k)


def shade(n, ambient=0.18, rim=0.3, spec=0.3):
    """Brightness from normals: light, a bright edge and a shiny highlight."""
    nz = np.abs(n[..., 2])
    n = np.where(n[..., 2:] < 0, -n, n)
    return (ambient + 0.8 * np.maximum(n @ LIGHT, 0) + rim * (1 - nz) ** 2
            + spec * np.maximum(n @ HALF_V, 0) ** 24)


def fog(z):
    """Dims things that are further away."""
    return 0.4 + 0.6 * np.clip((z + 1.1) / 1.7, 0, 1)


def part(pos, col, lum=1.0, glow=False, letters=False, outline=False):
    """glow: points add up like light. letters: draw as the hidden message.
    outline: draw lines where this part stands in front of something.
    """
    pos = np.asarray(pos, float).reshape(-1, 3)
    n = len(pos)
    col = np.broadcast_to(np.asarray(col, float).reshape(-1, 3), (n, 3))
    lum = np.broadcast_to(np.asarray(lum, float).reshape(-1), (n,))
    letters = np.broadcast_to(np.asarray(letters, bool).reshape(-1), (n,))
    return pos, col, lum * fog(pos[:, 2]), glow, letters, outline

# ---- make it yours ----
TYPED = "awaken()"
MESSAGE = "i see you "
IRIS = [1.0, 0.08, 0.06]          # the red of the iris
IRIS_HOT = [1.0, 0.50, 0.30]      # the bright ring round the pupil
SCLERA = [0.90, 0.88, 0.92]       # the white of the eye
LID = [0.95, 0.90, 1.0]           # the lines of the lids
GLOW = [1.0, 0.12, 0.08]
AURA = [1.0, 0.10, 0.12]          # the flames at their roots
AURA_TIP = [0.55, 0.12, 1.0]      # and where they burn out
AURA_SIZE = 1.0                   # how high the flames reach
TOMOE = 3                         # how many marks circle the pupil
TOP_SPIN = 1.1                    # turns per second flat out; faster than ~1.5 strobes
OPEN, WAKE, BLINK1, SPIN_UP, BLINK2, CLOSE, DISSOLVE = 1.6, 2.9, 4.6, 5.1, 6.9, 8.3, 8.75

rng = np.random.default_rng(3)

# ---- the eyeball: a flat grid of points facing us, lifted onto a sphere -----
# A couple of points per character cell is plenty, and keeps every frame fast.
# The grid never moves; the iris is painted onto it fresh each frame, so it
# slides smoothly as the eye looks around and the tomoe turn.
GX, GY = [a.reshape(-1) for a in np.broadcast_arrays(np.linspace(-1, 1, 230)[None, :],
                                                      np.linspace(-0.42, 0.64, 90)[:, None])]
ON = GX ** 2 + GY ** 2 < 0.995
BALL = np.stack([GX[ON], GY[ON], np.sqrt(1 - GX[ON] ** 2 - GY[ON] ** 2)], -1)
LIGHT_B = shade(BALL, 0.35, 0.05, 0.25)           # on a sphere the normal is the point
IRIS_R, PUPIL_R, RING_R = 0.46, 0.11, 0.28
SOFT = 0.022                                      # how soft the edges of the marks are


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def marks(px, py, rho, ph, spin, pinwheel, grown):
    """How dark each point of the iris is, 0 to 1. Each tomoe is a round head with
    a tail that curls back along the ring; pinwheel stretches the tails into long
    blades that sweep in to the pupil. grown says how far each tomoe has appeared."""
    dark = np.zeros(rho.shape)
    for k in range(TOMOE):
        g = grown[k]
        if g <= 0:
            continue
        a = spin + 2 * math.pi * k / TOMOE
        x, y = RING_R * math.cos(a), RING_R * math.sin(a)
        r_head = (0.08 + 0.008 * pinwheel) * min(1, 1.6 * g)
        head = (r_head - np.hypot(px - x, py - y)) / SOFT
        length = (1.1 + 0.9 * pinwheel) * g
        f = wrap(a - ph) / max(length, 1e-3)      # 0 at the head, 1 at the tip
        mid = RING_R + 0.06 * np.sin(math.pi * np.clip(f, 0, 1)) - pinwheel * (RING_R - PUPIL_R) * f
        width = r_head * 0.8 * np.clip(1 - f, 0, 1) ** 1.2
        tail = np.where((f > 0) & (f < 1), (width - np.abs(rho - mid)) / SOFT, -1)
        dark = np.maximum(dark, np.clip(np.maximum(head, tail) + 0.5, 0, 1))
    return dark


# ---- the lids: an almond, drawn as two lines -------------------------------
HALF = 1.0                                        # half the width of the almond


def lids(x, b):
    """The upper and lower lid edges at x, for an eye that is b open (0 shut)."""
    u = np.clip(x / HALF, -1, 1)
    shut = -0.12 * (1 - u ** 2) + 0.03 * u
    top = 0.56 * (1 - u ** 2) ** 0.7 - 0.06 * u
    bot = -0.34 * (1 - u ** 2) ** 0.95 + 0.02 * u
    return shut + b * (top - shut), shut + b * (bot - shut)


LS = np.linspace(-HALF - 0.04, HALF + 0.04, 500)[:, None]   # along a lid
LW = np.linspace(-1, 1, 7)[None, :]                         # across it
TAPER = np.clip(1 - (LS / (HALF + 0.04)) ** 2, 0, 1) ** 0.5
# a flick of lashes at the outer corner: where it starts, how long, how far it lifts
FLICK_S = np.linspace(0, 1, 80)[:, None]
FLICKS = [(0.78, 0.30, 0.40), (0.90, 0.26, 0.15), (0.97, 0.18, -0.05)]


def opened(t):
    """How open the eye is: it eases open, blinks twice and eases shut."""
    b = ss(OPEN, OPEN + 1.3, t) * (1 - ss(CLOSE, CLOSE + 0.45, t))
    for at in (BLINK1, BLINK2):
        b *= 1 - ss(at - 0.2, at, t) * (1 - ss(at, at + 0.3, t))
    return float(b)


def spin_speed(t):
    up = ss(SPIN_UP, BLINK2 - 0.3, t) * (1 - ss(BLINK2, BLINK2 + 0.8, t))
    return 0.15 * ss(WAKE, WAKE + 1.5, t) + TOP_SPIN * up + 0.12 * ss(BLINK2, BLINK2 + 0.8, t)


TS = np.linspace(0, 10, 4001)
SPIN = np.concatenate([[0], np.cumsum((spin_speed(TS[1:]) + spin_speed(TS[:-1])) / 2 * np.diff(TS))])

NB = len(BALL)
JIT = rng.normal(size=(NB + 20000, 3))
PICK = rng.random(NB + 20000)
GR = np.linspace(IRIS_R - 0.02, IRIS_R + 0.22, 24)[:, None]
GA = np.linspace(0, 2 * math.pi, 240)[None, :]


# ---- the aura: a field of flame on a fixed grid round the eye ---------------
# One point sits in the middle of each character cell and never moves; only its
# brightness changes, so the flames flow smoothly with no twinkle or banding.
SCALE = 1.15
_k = CAM / (CAM - 0.95) * min(W, H) * 0.35 * SCALE
AX, AY = [a.reshape(-1) for a in np.broadcast_arrays(((np.arange(COLS) + 0.5) * cw - W / 2)[None, :] / _k,
                                                      (H / 2 - (np.arange(ROWS) + 0.5) * ch)[:, None] / _k)]
_near = (np.abs(AX) < 1.9) & (AY > -1.0) & (AY < 1.6)
AX, AY = AX[_near], AY[_near]
A_POS = np.stack([AX, AY, np.full(AX.shape, 0.95)], -1)
A_DX, A_DY = AX, AY - 0.07                       # measured from the middle of the eye
A_ANG = np.arctan2(A_DY, A_DX)
A_UP = np.clip(A_DY / (np.hypot(A_DX, A_DY) + 1e-6), 0, 1)   # 1 straight up, 0 sideways or below
RING_COL = np.array([1.0, 0.30, 0.40])
BURST = BLINK2 + 0.12                             # the pinwheel shows itself
LOCK = WAKE + 0.4 * (TOMOE - 1) + 0.6             # the last tomoe settles in


def strength(t):
    """How hard the aura burns."""
    s = 0.3 * ss(WAKE, LOCK, t) + 0.5 * ss(SPIN_UP, BLINK2 - 0.3, t)
    s += 0.6 * math.exp(-max(0, t - BURST) / 0.7) * ss(BURST - 0.1, BURST + 0.15, t)
    return s * (1 - ss(CLOSE - 0.1, CLOSE + 0.4, t))


def aura(t, b):
    """Brightness and colour of every point of the flame field, plus rings of light
    thrown out when the last tomoe locks in and when the pinwheel bursts."""
    k = strength(t)
    rings = [(t - at, size) for at, size in ((LOCK, 0.45), (BURST, 1.0)) if 0 <= t - at < 1.3]
    if k <= 0.01 and not rings:
        return None
    ry = 0.2 + 0.38 * b
    r = np.hypot(A_DX / 1.05, A_DY / ry)          # 1 on the edge of the eye
    d = np.maximum(0, r - 1) * np.hypot(A_DX, A_DY) / np.maximum(r, 1e-6)   # how far outside
    # tall tongues above, low ones at the sides, slowly swaying; bands of heat run up them
    tongues = (0.5 + 0.5 * np.sin(A_ANG * 9 + 1.6 * np.sin(A_ANG * 4 + t * 0.9) + t * 0.7)) ** 1.5
    reach = AURA_SIZE * (0.06 + (0.12 + 0.5 * k) * (0.25 + 0.75 * A_UP) * tongues)
    flow = 0.65 + 0.35 * np.sin(d * 13 - t * 6 + 2 * np.sin(A_ANG * 6 - t * 1.1))
    lum = k * 1.2 * np.exp(-d / reach) * flow * (r > 1) * (0.3 + 0.7 * A_UP ** 0.5)
    mix = np.clip(d / np.maximum(1.4 * reach, 1e-3), 0, 1)[:, None]
    col = np.array(AURA) * (1 - mix) + np.array(AURA_TIP) * mix
    for dt, size in rings:
        rad = 0.5 + 2.4 * size * dt ** 0.7
        ring = 0.7 * size * math.exp(-dt / 0.4) * np.exp(-((np.hypot(A_DX, A_DY / 0.75) - rad) / 0.05) ** 2)
        col = (col * lum[:, None] + RING_COL * ring[:, None]) / np.maximum(lum + ring, 1e-6)[:, None]
        lum = lum + ring
    top, bot = lids(AX, b)                        # never over the eye itself
    lum = lum * ~((AY < top + 0.05) & (AY > bot - 0.03) & (np.abs(AX) < 1.02))
    return col, lum


def blow(pos, lum, idx, t):
    """After DISSOLVE the points drift off to the right as letters. idx picks each
    point's own random drift, so it stays the same from frame to frame."""
    j, p = JIT[idx], PICK[idx]
    tau = np.maximum(0, t - DISSOLVE - 0.25 * (pos[:, 0] + 1.1) - 0.2 * p)
    pos = pos + (0.35 * j + np.array([0.6, 0.15, 0.2])) * (tau ** 1.5)[:, None]
    keep = (tau == 0) | (p < 0.25)
    return pos, lum * keep * np.clip(1 - tau / 1.0, 0, 1), tau > 0


def scene(t):
    if t < 1.1 or t > 9.9:
        return []
    out = float(ss(1.1, 1.7, t))
    b = opened(t)
    wake = float(ss(WAKE, WAKE + 1.0, t))
    pinwheel = float(ss(BLINK2 - 0.08, BLINK2 + 0.06, t))   # changes while the eye is shut
    spin = -float(np.interp(t, TS, SPIN)) * 2 * math.pi
    grown = [float(ss(WAKE + 0.4 * k, WAKE + 0.4 * k + 0.6, t)) for k in range(TOMOE)]
    parts = []
    kick = math.exp(-max(0, t - BURST) / 0.3) * ss(BURST - 0.05, BURST + 0.05, t)   # pupil snaps tight

    # the eyeball, rolled a little as it looks around
    look_x = 0.10 * math.sin(t * 0.6) + 0.18 * ss(5.4, 5.7, t) * (1 - ss(6.2, 6.6, t))
    look_y = 0.04 * math.sin(t * 0.8)
    # only the points between the lids are worked on at all
    top, bot = lids(BALL[:, 0], b)
    idx = np.nonzero((BALL[:, 1] < top) & (BALL[:, 1] > bot) & (np.abs(BALL[:, 0]) < HALF))[0]
    pos, top = BALL[idx], top[idx]
    # turn each point back into the eyeball's own frame to find where it is on the iris
    c, s = math.cos(look_x), math.sin(look_x)
    turn = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    c, s = math.cos(look_y), math.sin(look_y)
    turn = np.array([[1, 0, 0], [0, c, -s], [0, s, c]]) @ turn
    local = pos @ turn
    px, py = local[:, 0], local[:, 1]
    rho, ph = np.hypot(px, py), np.arctan2(py, px)
    iris = (rho < IRIS_R) & (local[:, 2] > 0)
    pupil = np.clip((PUPIL_R * (1.3 - 0.3 * wake - 0.3 * kick) - rho) / SOFT + 0.5, 0, 1)
    ring = np.clip((0.012 * wake - np.abs(rho - RING_R)) / SOFT + 0.5, 0, 1) * wake
    # motion blur: average the marks over where they were during this frame, so a
    # fast spin smears like a real one instead of jumping
    blur = spin_speed(t) * 2 * math.pi / 30
    tomoe = np.mean([marks(px, py, rho, ph, spin + blur * i / 4, pinwheel, grown) for i in range(5)], 0)
    dark = np.maximum.reduce([tomoe, pupil, ring])
    hot = ss(PUPIL_R + 0.12, PUPIL_R, rho)
    col = np.where(iris[:, None], np.array(IRIS) + hot[:, None] * (np.array(IRIS_HOT) - IRIS),
                   SCLERA)
    pulse = 1 + 0.12 * math.sin(t * 2.4) * wake
    lum = LIGHT_B[idx]
    fibres = 0.85 + 0.15 * np.cos(ph * 26 + 3 * np.sin(ph * 5)) ** 2
    edge = ss(IRIS_R - 0.07, IRIS_R, rho)          # a dark rim round the iris
    lum = np.where(iris, lum * fibres * (0.78 - 0.4 * edge) * pulse,
                   lum * 0.42 * (1 - 0.5 * ss(0.5, 1.0, rho)))
    lum = np.minimum(lum, 0.76) * (1 - dark)       # under 0.8, so no message letters
    lum = lum * (0.35 + 0.65 * ss(0, 0.16, top - pos[:, 1]))   # shadow under the upper lid
    pos, lum, let = blow(pos, lum * out, idx, t)
    parts.append(part(pos, col, lum, letters=let))

    # the lid lines: the upper one heavy, the lower one fine, both tapering
    top, bot = lids(LS, b)
    up = np.stack(np.broadcast_arrays(LS, top + LW * 0.02 * TAPER + 0.02, 1.15 + 0 * LW), -1)
    lo = np.stack(np.broadcast_arrays(LS, bot - LW * 0.012 * TAPER - 0.01, 1.15 + 0 * LW), -1)
    crease = np.stack(np.broadcast_arrays(LS * 0.92, 0.12 + 0.56 * np.clip(1 - (LS / HALF) ** 2, 0, 1) ** 0.6
                                          - 0.06 * LS + LW * 0.006 + 0.08 * b, 1.1 + 0 * LW), -1)
    lp = np.concatenate([up.reshape(-1, 3), lo.reshape(-1, 3), crease.reshape(-1, 3)])
    ll = np.concatenate([np.broadcast_to(0.4 + 0.3 * TAPER, up.shape[:2]).reshape(-1),
                         np.broadcast_to(0.15 + 0.15 * TAPER, lo.shape[:2]).reshape(-1),
                         np.broadcast_to(0.18 * TAPER * (0.3 + 0.7 * b), crease.shape[:2]).reshape(-1)])
    # lashes flick out from the outer corner, lifting as the eye opens
    for x0, length, bend in FLICKS:
        y0 = lids(np.array(x0), b)[0]
        fs = FLICK_S
        fx = x0 + fs * length * (0.9 - 0.3 * b)
        fy = y0 + 0.02 + fs * length * (bend * b + 0.15) - 0.05 * fs ** 2
        fl = np.stack(np.broadcast_arrays(fx, fy + LW[:, :3] * 0.008 * (1 - fs), 1.15 + 0 * fs), -1)
        lp = np.concatenate([lp, fl.reshape(-1, 3)])
        ll = np.concatenate([ll, np.broadcast_to(0.7 * (1 - fs) ** 0.7, fl.shape[:2]).reshape(-1)])
    lp, ll, let = blow(lp, ll * out, NB + np.arange(len(lp)), t)
    parts.append(part(lp, LID, ll, letters=let))

    # a red glow breathing out round the iris, flaring as the tomoe spin
    flare = wake * b * (0.35 + 0.9 * ss(SPIN_UP, BLINK2 - 0.3, t) * (1 - ss(BLINK2, BLINK2 + 1.0, t)))
    flare *= 1 - ss(DISSOLVE - 0.4, DISSOLVE, t)
    gx, gy = GR * np.cos(GA) + 0.9 * look_x, GR * np.sin(GA)
    top, bot = lids(gx, b)
    gp = np.stack(np.broadcast_arrays(gx, gy, 1.0 + 0 * gx), -1).reshape(-1, 3)
    gl = (flare * 0.03 * np.exp(-((GR - IRIS_R) / 0.08) ** 2) * ((gy < top) & (gy > bot))).reshape(-1)
    parts.append(part(gp, GLOW, gl, glow=True))

    # the aura, with rings of light when the last tomoe locks in and when the pinwheel bursts
    a = aura(t, b)
    if a is not None:
        parts.append(part(A_POS, a[0], a[1], glow=True))
    return parts


# ---- renderer: 3D points in, glowing ASCII out --------------------------------
def rasterize(parts, scale):
    n = ROWS * COLS
    L, C = np.zeros(n), np.zeros((n, 3))
    F, P, Z = np.zeros(n, bool), np.zeros(n, int), np.full(n, -np.inf)
    O = np.zeros(n, bool)
    AL, AC = np.zeros(n), np.zeros((n, 3))
    px = min(W, H) * 0.35 * scale
    for pos, col, lum, glow, letters, outline in parts:
        d = CAM - pos[:, 2]
        i = np.nonzero((d > 0.15) & (lum > 0.02))[0]
        k = CAM / d[i]
        c = np.floor((W / 2 + pos[i, 0] * k * px) / cw).astype(int)
        r = np.floor((H / 2 - pos[i, 1] * k * px) / ch).astype(int)
        inside = (c >= 0) & (c < COLS) & (r >= 0) & (r < ROWS)
        i, ids = i[inside], (r * COLS + c)[inside]
        if len(i) == 0:
            continue
        if glow:
            w = lum[i]
            AL += np.bincount(ids, w, n)
            for a in range(3):
                AC[:, a] += np.bincount(ids, w * col[i, a], n)
            continue
        order = np.argsort(-pos[i, 2], kind="stable")   # nearest first
        ids, first = np.unique(ids[order], return_index=True)
        i = i[order[first]]
        front = pos[i, 2] > Z[ids]
        i, ids = i[front], ids[front]
        Z[ids], L[ids], F[ids], P[ids] = pos[i, 2], lum[i], letters[i], i
        C[ids] = col[i] * lum[i, None]
        O[ids] = outline & ~letters[i]
    add = 1 - np.exp(-AL)
    C += AC / np.maximum(AL, 1e-9)[:, None] * add[:, None]
    return L + add, C, F, P, Z, O


def edges(Z, O):
    """Cells where depth jumps, and the character that follows each edge."""
    D = np.maximum(Z, -3.0).reshape(ROWS, COLS)
    q = np.pad(D, 1, constant_values=-3.0)
    rt, lf, dn, up = q[1:-1, 2:], q[1:-1, :-2], q[2:, 1:-1], q[:-2, 1:-1]
    near = [rt, lf, dn, up]
    edge = (D - np.min(near, axis=0) > 0.3) & (D >= np.max(near, axis=0) - 0.15)
    a = np.degrees(np.arctan2(-(rt - lf) / cw, -(dn - up) / ch)) % 180
    line = np.select([(a < 22.5) | (a >= 157.5), a < 67.5, a < 112.5], ["-", "/", "|"], "\\")
    return edge.reshape(-1) & O, line.reshape(-1)


def intro(t, typed, gen):
    row, c0, out = ROWS // 2, COLS // 2 - len(typed) // 2, []
    tint = (220, 230, 255)
    if t < 0.3:
        if (t * 2.2) % 1 < 0.55:
            out.append(("_", COLS // 2, row, tint))
    elif t < 1.0:
        for i, c in enumerate(typed[:int((t - 0.3) / 0.6 * len(typed)) + 1] + "_"):
            out.append((c, c0 + i, row, tint))
    elif t < 1.4:
        f = 1 - (t - 1.0) / 0.4
        for i, c in enumerate(typed):
            if gen.random() < f:
                g = GLITCH[gen.integers(len(GLITCH))] if gen.random() < 0.6 else c
                out.append((g, c0 + i, row, tuple(int(v * f) for v in tint)))
    return out


_glyphs = {}


def glyph(c, rgb):
    s = _glyphs.get((c, rgb))
    if s is None:
        s = _glyphs[(c, rgb)] = font.render(c, True, rgb)
    return s


def draw(t, parts, opts, born, gen):
    L, C, F, P, Z, O = rasterize(parts, opts["scale"])
    edge, line = edges(Z, O)
    ramp, msg = np.array(list(opts["ramp"])), opts["message"]
    letters = np.array([c for c in msg if c != " "])
    grid = np.array(list(msg))[np.arange(ROWS * COLS) % len(msg)]
    filled = L > 0.02
    chars = ramp[np.minimum((np.clip(L, 0, 1) * len(ramp)).astype(int), len(ramp) - 1)]
    chars = np.where(L > 0.8, grid, chars)
    chars = np.where(edge, line, chars)
    C = np.where(edge[:, None], C * 1.25 + 0.06, C)
    chars = np.where(F, letters[P % len(letters)], chars)
    born[filled & np.isinf(born)] = t
    born[~filled] = np.inf
    glitching = filled & ~F & (t < opts["glitch_until"]) & (born > t - opts["settle"])
    C = np.where(glitching[:, None], C * 0.6 + 0.3, C)
    C = (np.clip(C * 1.15, 0, 1) * 255 // 10 * 10).astype(int)
    blits = []
    for j in np.nonzero(filled & (C.max(1) > 0))[0].tolist():
        c = GLITCH[gen.integers(len(GLITCH))] if glitching[j] else str(chars[j])
        if c != " ":
            blits.append((glyph(c, tuple(C[j].tolist())), (j % COLS * cw, j // COLS * ch)))
    for c, cc, rr, rgb in intro(t, opts["typed"], gen):
        blits.append((glyph(c, rgb), (cc * cw, rr * ch)))
    screen.fill(opts["bg"])
    screen.blits(blits, doreturn=False)
    for div in (5, 18):
        small = pygame.transform.smoothscale(screen, (W // div, H // div))
        screen.blit(pygame.transform.smoothscale(small, (W, H)), (0, 0),
                    special_flags=pygame.BLEND_ADD)


def run(scene, typed, message, duration=10.0, scale=1.0, bg=(0, 0, 0),
        ramp=".:;=+*xo%#&@", glitch_until=3.0):
    pygame.display.set_caption(typed)
    opts = dict(typed=typed, message=message, scale=scale, bg=bg, ramp=ramp,
                glitch_until=glitch_until,
                settle=0.1 + np.random.default_rng(1).random(ROWS * COLS) * 0.45)
    gen = np.random.default_rng(5)
    born = np.full(ROWS * COLS, np.inf)
    if RECORD:
        total = int(duration * FPS)
        for f in range(total):
            for e in pygame.event.get():
                if e.type == pygame.QUIT:
                    pygame.quit()
                    return
            draw(f / FPS, scene(f / FPS), opts, born, gen)
            pygame.display.flip()
            pygame.image.save(screen, f"{OUT_DIR}/f_{f:04d}.png")
        print(f"saved {total} frames to {OUT_DIR}/")
        pygame.quit()
        return
    clock, start = pygame.time.Clock(), time.perf_counter()
    while True:
        t = time.perf_counter() - start
        restart = t > duration + 0.8
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                pygame.quit()
                return
            if e.type == pygame.KEYDOWN and e.key == pygame.K_SPACE:
                restart = True
        if restart:
            start, t = time.perf_counter(), 0.0
            born[:] = np.inf
        draw(t, scene(t), opts, born, gen)
        pygame.display.flip()
        clock.tick(60)


if __name__ == "__main__":
    run(scene, TYPED, MESSAGE, scale=SCALE, glitch_until=0, ramp=" .:-~+*oxO#@")
