import math
from concurrent.futures import ThreadPoolExecutor
from typing import NamedTuple

import numpy as np
from numba import njit
from PIL import Image
from scipy.optimize import differential_evolution

from turret_measure import edge_gap, edge_maps, half_spread
from warship_builder import BOW, RECIPE, STERN, TAIL

SIZE, EDGE_WEIGHT, USUAL_PULL = 128, 0.3, 0.02
POP, GENS, SEEDS = 14, 220, 5
MOST_LOSS, MOST_SPREAD = 0.1, 0.2
ROUGH = ("depth", "tower")
NAMES = ("beam", "nose", "taper", "depth", "bridge", "tower", "thrust", "nacelle", "spread")
RANGES = ((0.3, 0.85), (0.05, 0.42), (0.0, 0.65), (0.35, 1.8), (0.15, 0.65), (0.3, 2.6), (0.06, 0.22), (0.3, 1.1), (0.5, 1.2))


class Fit(NamedTuple):
    place: np.ndarray
    sizes: np.ndarray
    loss: float
    close: np.ndarray


@njit(cache=True, nogil=True)
def level(z, a, b, c):
    middle = 0.5 * (STERN + BOW)
    return a + (b - a) * (z - STERN) / (middle - STERN) if z < middle else b + (c - b) * (z - middle) / (BOW - middle)


@njit(cache=True, nogil=True)
def width_at(z, beam, nose, taper, intake):
    widest = STERN + taper * (BOW - STERN)
    wide = beam if z <= widest else beam + (nose - beam) * (z - widest) / (BOW - widest)
    snout = min(max((z - BOW + 0.26) / 0.26, 0.0), 1.0)
    tail = min(max((z - STERN) / max(intake - 0.05 - STERN, 1e-6), 0.0), 1.0)
    return wide * (1 - 0.3 * snout**2.5) * (0.88 + 0.12 * tail)


@njit(cache=True, nogil=True)
def fill(mask, xs, ys, n):
    order = np.argsort(xs[:n])
    chain = np.empty((2 * n + 2, 2))
    count = 0
    for way in range(2):
        start = count
        for k in range(n):
            i = order[k] if way == 0 else order[n - 1 - k]
            while count - start >= 2:
                ax, ay, bx, by = chain[count - 2, 0], chain[count - 2, 1], chain[count - 1, 0], chain[count - 1, 1]
                if (bx - ax) * (ys[i] - ay) - (by - ay) * (xs[i] - ax) > 0:
                    break
                count -= 1
            chain[count, 0], chain[count, 1] = xs[i], ys[i]
            count += 1
    height, width = mask.shape
    top, bottom = max(0, int(math.ceil(ys[:n].min()))), min(height - 1, int(math.floor(ys[:n].max())))
    for row in range(top, bottom + 1):
        left, right = 1e9, -1e9
        for k in range(count):
            ax, ay = chain[k]
            bx, by = chain[(k + 1) % count]
            if min(ay, by) <= row <= max(ay, by):
                x = ax if ay == by else ax + (bx - ax) * (row - ay) / (by - ay)
                left, right = min(left, x), max(right, x)
        for column in range(max(0, int(math.ceil(left))), min(width - 1, int(math.floor(right))) + 1):
            mask[row, column] = True


@njit(cache=True, nogil=True)
def spot(cam, x, y, z):
    cx, cy, scale, sh, ch, sp, cp = cam
    return cx + scale * (x * ch + z * sh), cy - scale * (y * cp - (z * ch - x * sh) * sp)


@njit(cache=True, nogil=True)
def line_gap(edges, cam, ax, ay, az, bx, by, bz):
    ax, ay = spot(cam, ax, ay, az)
    bx, by = spot(cam, bx, by, bz)
    long = max(math.hypot(bx - ax, by - ay), 1e-6)
    total = 0.0
    for k in range(16):
        t = (k + 0.5) / 16
        total += edge_gap(edges, ax + t * (bx - ax), ay + t * (by - ay), -(by - ay) / long, (bx - ax) / long)
    return total / 16


@njit(cache=True, nogil=True)
def ship_loss(p, engines, square, solid, edges, mask):
    cx, cy, scale, heading, pitch, beam, nose, taper, depth, bridge, tower, thrust, reach, spread = p
    sh = math.sin(heading)
    cam = (cx, cy, scale, sh, math.cos(heading), math.sin(pitch), math.cos(pitch))
    mask[:] = False
    xs, ys = np.empty(64), np.empty(64)
    far, marks = 0.0, 0.0

    widest, front, lead = STERN + taper * (BOW - STERN), STERN + bridge * (BOW - STERN), TAIL + reach
    stops = (STERN, max(widest, STERN + 0.01), BOW - 0.26, BOW)
    n = 0
    for z in stops:
        w = width_at(z, beam, nose, taper, lead)
        lip, sill, keel, crest = depth * level(z, -0.04, -0.05, -0.12), depth * level(z, -0.1, -0.12, -0.19), depth * level(z, -0.2, -0.23, -0.24), depth * level(z, 0.1, 0.07, -0.07)
        for side in (-1.0, 1.0):
            for x, y in ((w, lip), (0.98 * w, sill), (0.42 * w, keel), (0.13 * w + 0.035, crest)):
                xs[n], ys[n] = spot(cam, side * x, y, z)
                n += 1
    fill(mask, xs, ys, n)
    near = -1.0 if sh > 0 else 1.0
    for a, b in zip(stops, stops[1:]):
        wa, wb = width_at(a, beam, nose, taper, lead), width_at(b, beam, nose, taper, lead)
        long = (b - a) / (BOW - STERN)
        for side in (-1.0, 1.0):
            far += 3 * long * line_gap(edges, cam, side * wa, depth * level(a, -0.04, -0.05, -0.12), a, side * wb, depth * level(b, -0.04, -0.05, -0.12), b)
        far += 2 * long * line_gap(edges, cam, near * 0.98 * wa, depth * level(a, -0.1, -0.12, -0.19), a, near * 0.98 * wb, depth * level(b, -0.1, -0.12, -0.19), b)
        marks += 8 * long

    roof = 0.1 * depth + 0.1 * tower
    wall = 0.92 * max(0.13 * width_at(front, beam, nose, taper, lead) + 0.035, 0.12)
    n = 0
    for z, ahead in ((STERN, 0.0), (front, 0.05)):
        foot = 0.98 * (0.46 * width_at(z, beam, nose, taper, lead) + 0.02)
        for side in (-1.0, 1.0):
            for x, y, at in ((wall, roof, z - 0.4 * ahead), (0.74 * wall, roof + 0.024, z - 1.4 * ahead), (foot, depth * level(z, 0.03, 0.01, -0.09), z + ahead)):
                xs[n], ys[n] = spot(cam, side * x, y, at)
                n += 1
    fill(mask, xs, ys, n)
    crest = depth * level(front, 0.1, 0.07, -0.07)
    brow = crest + 0.3 * (roof - crest)
    far += 0.4 * line_gap(edges, cam, wall, roof, front - 0.02, -wall, roof, front - 0.02) + 0.3 * line_gap(edges, cam, 1.05 * wall, brow, front + 0.05, -1.05 * wall, brow, front + 0.05)
    far += 0.4 * line_gap(edges, cam, near * 0.78 * wall, roof + 0.022, STERN, near * 0.78 * wall, roof + 0.022, front)
    marks += 1.1

    w = width_at(lead, beam, nose, taper, lead)
    for i in range(engines):
        r, end = thrust, lead
        if engines == 3 and i == 2:
            x, y, end = 0.0, 0.5 * (depth * -0.2 + roof - 0.12), TAIL + 0.35
            r = min(r, (roof - 0.08 + 0.2 * depth) / 2.24)
        else:
            x = max(spread * beam, (1.2 if engines == 2 else 2.4) * thrust) + (0.0 if engines < 4 else (1.2 if i < 2 else -1.2) * thrust)
            t = min(max((x - 0.5 * r - 0.46 * w - 0.02) / max(0.54 * w - 0.02, 1e-6), 0.0), 1.0)
            y = max(depth * (level(lead, 0.03, 0.01, -0.09) * (1 - t) + level(lead, -0.04, -0.05, -0.12) * t), 0.0) + 1.16 * r
            x *= 1.0 if i % 2 else -1.0
        n = 0
        for z, wide in ((TAIL - 0.85 * r, 1.04), (TAIL, 1.12), (end + 0.05 * r, 1.12), (end + 0.16 * r, 0.9)):
            for k in range(16):
                a = 2 * math.pi * (k + 0.5) / 16
                c, s = math.cos(a), math.sin(a)
                size = wide * r * (min(1 / max(abs(c), abs(s)), 1.3) if square else 1.0)
                xs[n], ys[n] = spot(cam, x + size * c, y + size * s, z)
                n += 1
        fill(mask, xs, ys, n)
        if engines == 3 and i == 2:
            continue
        for k in range(16):
            j = (k + 1) % 16
            ax, ay, bx, by = xs[32 + k], ys[32 + k], xs[32 + j], ys[32 + j]
            long = max(math.hypot(bx - ax, by - ay), 1e-6)
            far += 1.0 / 16 * edge_gap(edges, (ax + bx) / 2, (ay + by) / 2, -(by - ay) / long, (bx - ax) / long)
            marks += 1.0 / 16
    both = either = 0
    for row in range(solid.shape[0]):
        for column in range(solid.shape[1]):
            both += mask[row, column] and solid[row, column]
            either += mask[row, column] or solid[row, column]
    return 1 - both / max(either, 1) + EDGE_WEIGHT * far / marks + USUAL_PULL * (math.log(depth) ** 2 + math.log(tower) ** 2)


def fit_warship(rgb: np.ndarray, solid: np.ndarray, engines: int, square: bool) -> Fit:
    rows, columns = np.nonzero(solid)
    top, bottom, left, right = rows.min(), rows.max() + 1, columns.min(), columns.max() + 1
    scale = (SIZE - 8) / max(bottom - top, right - left)
    shape = round((right - left) * scale), round((bottom - top) * scale)
    small = lambda layer: np.pad(np.asarray(Image.fromarray(layer[top:bottom, left:right]).resize(shape, Image.BOX), float), 4)
    mask = small(solid.astype(np.uint8) * 255) > 127
    flat = np.where(solid[..., None], rgb, 255).astype(np.uint8)
    edges = edge_maps([small(flat[..., k]) for k in range(3)] + [mask * 255.0], mask)
    height, width = mask.shape
    limits = [(0.2 * width, 0.8 * width), (0.2 * height, 0.8 * height), (0.22 * SIZE, 0.45 * SIZE), (-1.35, 1.35), (0.25, 1.2), *RANGES]

    def search(seed):
        tried, room = [], np.empty(mask.shape, bool)

        def loss(p):
            tried.append((ship_loss(p, engines, square, mask, edges, room), *p))
            return tried[-1][0]

        differential_evolution(loss, limits, popsize=POP, maxiter=GENS, tol=1e-6, seed=seed, polish=False)
        return np.array(tried)

    with ThreadPoolExecutor(SEEDS) as pool:
        tried = np.concatenate(list(pool.map(search, range(SEEDS))))
    best = tried[tried[:, 0].argmin()]
    return Fit(best[1:6], best[6:], best[0], tried[tried[:, 0] < best[0] + 0.012, 1:])


def recipe_sizes(fit: Fit) -> tuple[dict[str, float], list[str]]:
    sizes, limited = {}, []
    for name, wanted, close in zip(NAMES, fit.sizes, fit.close[:, len(fit.place):].T):
        _, least, most = RECIPE[name]
        if name not in ROUGH and half_spread(close) > MOST_SPREAD * (most - least):
            continue
        sizes[name] = round(float(np.clip(wanted, least, most)), 2)
        if abs(sizes[name] - wanted) > 0.05 * (most - least):
            limited.append(name)
    return sizes, limited


def on_deck(fit: Fit, solid: np.ndarray, rows: np.ndarray, columns: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    inside_rows, inside_columns = np.nonzero(solid)
    grown = (SIZE - 8) / max(np.ptp(inside_rows) + 1, np.ptp(inside_columns) + 1)
    cx, cy, scale, heading, pitch = fit.place
    beam, nose, taper, depth = fit.sizes[:4]
    lead = TAIL + fit.sizes[NAMES.index("nacelle")]
    across = ((columns - inside_columns.min()) * grown + 4 - cx) / scale
    down = ((rows - inside_rows.min()) * grown + 4 - cy) / scale
    along = (down - 0.02 * depth * math.cos(pitch)) / math.sin(pitch)
    x, z = across * math.cos(heading) - along * math.sin(heading), across * math.sin(heading) + along * math.cos(heading)
    return x / np.array([width_at(at, beam, nose, taper, lead) for at in z]), z
