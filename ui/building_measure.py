import itertools
import math
from concurrent.futures import ThreadPoolExecutor
from typing import NamedTuple

import numpy as np
from numba import njit
from PIL import Image
from scipy.optimize import differential_evolution

from building_builder import CAGE, CAP, COLUMN, CONE, CRYSTAL, CRYSTAL_FOOT, CRYSTAL_NECK, DOME, LAB, NECK, REACTOR, RECIPE, RIG, SILO, SIZES, side_reach
from turret_measure import EDGE_WEIGHT, SIZE, base_mask, edge_gap, edge_maps, half_spread

POP, GENS, PLACE = 9, 140, 7
GLOW_WEIGHT, MOST_SPREAD, CLOSE = 0.3, 0.12, 0.012
USUAL_STEP, STEP_PULL = 0.12, 0.012
ROUGH = {COLUMN: ("step", "wide", "slim", "side"), RIG: ("step", "foot", "slim")}
NAMES = tuple(name for name in SIZES if name != "around")
RANGES = {name: RECIPE[name][1:] for name in NAMES}
LIKELY = {COLUMN: {"wide": (0.25, 0.5), "side": (0.2, 0.45)}, SILO: {"slim": (0.15, 0.4), "level": (0.45, 0.85)}, RIG: {"wide": (0.25, 0.45), "slim": (0.4, 0.9)}}
FACETED, ROUND, RUNS, SCOUT_GENS, FINALISTS = (4, 5, 6, 8), (12,), 12, 45, 2
SHOWN = {
    CRYSTAL: {"step", "wide", "tall", "foot", "slim", "level"},
    REACTOR: {"step", "wide", "tall", "foot", "slim"},
    COLUMN: {"step", "wide", "tall", "foot", "slim"},
    SILO: {"step", "wide", "tall", "foot", "slim", "level"},
    LAB: {"step", "wide", "tall", "foot", "slim", "level"},
    RIG: {"step", "wide", "tall", "foot", "slim"},
}
PLATFORMLESS = REACTOR, RIG
MOST_MISS = {RIG: 0.38}
USUAL_MISS = 0.2


class Fit(NamedTuple):
    place: np.ndarray
    sizes: np.ndarray
    sides: int
    grounded: bool
    miss: float
    close: np.ndarray
    regions: dict[str, np.ndarray]


@njit(cache=True)
def put(rings, n, radius, height, linked, edge, glows):
    rings[n, 0], rings[n, 1], rings[n, 2], rings[n, 3], rings[n, 4] = radius, height, linked, edge, glows
    return n + 1


@njit(cache=True)
def put_dome(rings, n, radius, low, high, stop, glows):
    last = math.acos(stop)
    for k in range(8):
        a = last * k / 7
        n = put(rings, n, radius * math.cos(a), low + (high - low) * math.sin(a), k > 0, k == 0, glows)
    return n


@njit(cache=True)
def outline(kind, wide, tall, foot, slim, level, rings):
    foot = foot * tall
    n = put(rings, 0, 0.0, 0.0, 0, 0, 0)
    if kind == 0:
        n = put(rings, n, CAGE * wide, 0.0, 0, 1, 0)
        n = put(rings, n, CAGE * wide + 0.02, foot, 1, 1, 0)
        n = put(rings, n, wide + 0.012, foot + level * (tall - foot), 1, 1, 0)
        low, long, r = foot + 0.05, tall - foot - 0.05, slim * wide
        n = put(rings, n, 0.3 * r, low, 0, 0, 1)
        n = put(rings, n, 0.97 * r, low + CRYSTAL_FOOT * long, 1, 0, 1)
        n = put(rings, n, 0.93 * r, low + CRYSTAL_NECK * long, 1, 0, 1)
        n = put(rings, n, 0.03 * r, tall, 1, 0, 1)
    elif kind == 1:
        n = put(rings, n, wide + 0.02, 0.0, 0, 1, 0)
        n = put(rings, n, wide + 0.02, foot, 1, 1, 0)
        r, top = slim * wide - 0.02, foot + DOME * (tall - foot)
        n = put_dome(rings, n, r, foot + 0.03, top, CAP, 1)
        lid = foot + 0.03 + (top - foot - 0.03) * math.sqrt(1 - CAP * CAP)
        n = put(rings, n, CAP * r + 0.025, lid, 0, 1, 0)
        n = put(rings, n, 0.6 * CAP * r, top, 1, 0, 0)
        n = put(rings, n, 0.4 * CAP * r, top, 0, 0, 0)
        n = put(rings, n, 0.4 * CAP * r, tall, 1, 0, 0)
    elif kind == 2:
        r, top = slim * wide, foot + DOME * (tall - foot)
        n = put(rings, n, wide + 0.02, 0.0, 0, 1, 0)
        n = put(rings, n, wide + 0.02, 0.55 * foot, 1, 1, 0)
        n = put(rings, n, 1.16 * r, 0.62 * foot, 0, 0, 0)
        n = put(rings, n, 1.16 * r, foot, 1, 1, 0)
        n = put(rings, n, r, foot, 0, 0, 1)
        n = put(rings, n, r, top, 1, 0, 1)
        n = put(rings, n, 1.22 * r, top, 0, 1, 0)
        n = put(rings, n, 1.08 * r, top + 0.05, 1, 0, 0)
        n = put(rings, n, 0.6 * r, top + 0.55 * (tall - top), 1, 0, 0)
        n = put(rings, n, 0.4 * r, top, 0, 0, 0)
        n = put(rings, n, 0.4 * r, tall, 1, 0, 0)
    elif kind == 3:
        eave, crown, vent = foot + level * (tall - foot), foot + CONE * (tall - foot), max(slim * wide, 0.05)
        n = put(rings, n, 0.98 * wide, 0.0, 0, 0, 0)
        n = put(rings, n, wide + 0.02, foot, 1, 1, 0)
        n = put(rings, n, wide + 0.03, eave, 1, 1, 0)
        n = put(rings, n, vent + 0.03, crown, 1, 0, 0)
        n = put(rings, n, vent + 0.01, crown, 0, 1, 0)
        n = put(rings, n, vent + 0.01, tall, 1, 1, 0)
    elif kind == 4:
        top, r = foot + level * (tall - foot), slim * wide
        band = foot + 0.26 * (top - foot)
        n = put(rings, n, r + 0.02, 0.0, 0, 1, 0)
        n = put(rings, n, r + 0.02, foot, 1, 0, 0)
        n = put(rings, n, wide, foot, 0, 1, 0)
        n = put(rings, n, wide, band, 1, 1, 0)
        n = put_dome(rings, n, wide, band + 0.03, top, 0.12, 0)
        n = put(rings, n, 0.16 * wide, top, 0, 0, 0)
        n = put(rings, n, 0.12 * wide, top + 0.05, 1, 0, 0)
        n = put(rings, n, 0.028, top + 0.05, 0, 0, 0)
        n = put(rings, n, 0.012, tall, 1, 0, 0)
    else:
        r, crown = slim * wide, CONE * tall
        n = put(rings, n, wide + 0.02, 0.0, 0, 1, 0)
        n = put(rings, n, wide + 0.02, foot, 1, 1, 0)
        n = put(rings, n, 1.08 * r, foot, 0, 0, 0)
        n = put(rings, n, 1.08 * NECK * r, crown, 1, 0, 0)
        n = put(rings, n, NECK * r + 0.09, crown, 0, 1, 0)
        n = put(rings, n, NECK * r + 0.09, crown + 0.06, 1, 0, 0)
        n = put(rings, n, 0.55 * NECK * r, tall, 1, 0, 0)
    return n


@njit(cache=True)
def sweep(mask, cx, cy, scale, sink, rise, low, high, x0):
    ra, rb, ya, yb = low[0] * scale, high[0] * scale, cy - low[1] * scale * rise, cy - high[1] * scale * rise
    wide = max(ra, rb)
    for column in range(max(0, int(math.ceil(cx + x0 - wide))), min(mask.shape[1], int(cx + x0 + wide) + 1)):
        x = abs(column - cx - x0)
        if x >= wide:
            continue
        a, b = sink * math.sqrt(max(ra * ra - x * x, 0.0)), sink * math.sqrt(max(rb * rb - x * x, 0.0))
        ca, cb = ya, yb
        if x > ra:
            ca = ya + (yb - ya) * (x - ra) / (rb - ra)
        if x > rb:
            cb = yb + (ya - yb) * (x - rb) / (ra - rb)
        for row in range(max(0, int(math.ceil(min(ca - a, cb - b)))), min(mask.shape[0], int(max(ca + a, cb + b)) + 1)):
            mask[row, column] = True


@njit(cache=True, nogil=True)
def building_loss(p, kind, sides, around, solid, glowing, edges, ground, mask, lit):
    cx, cy, scale, pitch, turn, phase, floor, step, wide, tall, foot, slim, level, side = p
    grounded = floor < 0.5
    step *= grounded
    turn *= 2 * math.pi / sides
    sink, rise = math.sin(pitch), math.cos(pitch)
    rings = np.empty((40, 5))
    n = outline(kind, wide, tall, foot, slim, level, rings)
    lit[:] = False
    mask[:] = False
    if grounded and sides == 12:
        sweep(mask, cx, cy, scale, sink, rise, np.array([1.0, 0.0]), np.array([1.0, step]), 0.0)
    elif grounded:
        mask[:] = base_mask((cx, cy, scale, pitch, step * scale, turn), sides, *mask.shape)
    ground[:] = mask
    top = cy - step * scale * rise
    (reach, radius), high = side_reach(kind, wide), max(side * tall, 0.18)
    for i in range(around):
        a = 2 * math.pi * (i + phase) / around
        x, y = reach * math.sin(a) * scale, reach * math.cos(a) * scale * sink
        sweep(mask, cx, top + y, scale, sink, rise, np.array([1.05 * radius, 0.0]), np.array([1.05 * radius, high]), x)
    far, marks = 0.0, 0
    for k in range(1, n):
        if rings[k, 2]:
            sweep(mask, cx, top, scale, sink, rise, rings[k - 1], rings[k], 0.0)
            if rings[k, 4]:
                sweep(lit, cx, top, scale, sink, rise, rings[k - 1], rings[k], 0.0)
    for k in range(1, n + (grounded and sides == 12)):
        r, level_y = (rings[k, 0] * scale, top - rings[k, 1] * scale * rise) if k < n else (scale, top)
        if k < n and not rings[k, 3]:
            continue
        for j in range(16):
            a = math.pi * (j + 0.5) / 16
            nx, ny = math.cos(a), math.sin(a) / sink
            far += edge_gap(edges, cx + r * math.cos(a), level_y + r * sink * math.sin(a), nx, ny)
            marks += 1
    if grounded and sides < 12:
        apart = 2 * math.pi / sides
        for k in range(sides):
            a = turn + k * apart
            if math.cos(a) < 0.1:
                continue
            for j in range(8):
                t = math.tan(apart / 2) * ((j + 0.5) / 4 - 1)
                x, y = scale * (math.sin(a) + t * math.cos(a)), scale * sink * (math.cos(a) - t * math.sin(a))
                nx, ny = sink * math.sin(a), math.cos(a)
                far += edge_gap(edges, cx + x, top + y, nx, ny)
                marks += 1
    both = either = shone = glow = 0
    for row in range(solid.shape[0]):
        for column in range(solid.shape[1]):
            both += mask[row, column] and solid[row, column]
            either += mask[row, column] or solid[row, column]
            shone += lit[row, column] and glowing[row, column]
            glow += lit[row, column] or glowing[row, column]
    loss = 1 - both / max(either, 1) + EDGE_WEIGHT * far / max(marks, 1)
    if grounded:
        loss += STEP_PULL * math.log(step / USUAL_STEP) ** 2
    return loss + GLOW_WEIGHT * (1 - shone / max(glow, 1)) if kind <= COLUMN else loss


def fit_building(rgb: np.ndarray, solid: np.ndarray, glowing: np.ndarray, kind: int, around: int, shapes: tuple[int, ...] = FACETED) -> Fit:
    rows, columns = np.nonzero(solid)
    top, bottom, left, right = rows.min(), rows.max() + 1, columns.min(), columns.max() + 1
    zoom = (SIZE - 8) / max(bottom - top, right - left)
    shape = round((right - left) * zoom), round((bottom - top) * zoom)
    small = lambda layer: np.pad(np.asarray(Image.fromarray(layer[top:bottom, left:right]).resize(shape, Image.BOX), float), 4)
    mask, lit = small(solid.astype(np.uint8) * 255) > 127, small(glowing.astype(np.uint8) * 255) > 127
    flat = np.where(solid[..., None], rgb, 255).astype(np.uint8)
    edges = edge_maps([small(flat[..., k]) for k in range(3)] + [mask * 255.0], mask)
    height, width = mask.shape
    limits = [(0.3 * width, 0.7 * width), (0.5 * height, 0.98 * height), (0.25 * width, 0.65 * width), (0.4, 0.78), (0, 1), (0, 1), (0, 1 if kind in PLATFORMLESS else 0.1), *(RANGES | LIKELY.get(kind, {})).values()]

    def search(sides, seed, gens):
        tried, rooms = [], [np.empty(mask.shape, bool) for _ in range(3)]

        def loss(p):
            tried.append((building_loss(p, kind, sides, around, mask, lit, edges, *rooms), *p))
            return tried[-1][0]

        differential_evolution(loss, limits, popsize=POP, maxiter=gens, tol=1e-6, seed=seed, polish=False)
        return np.array(tried)

    with ThreadPoolExecutor(RUNS) as pool:
        if len(shapes) > FINALISTS:
            scouts = list(pool.map(search, itertools.cycle(shapes), range(RUNS), itertools.repeat(SCOUT_GENS)))
            shapes = sorted(shapes, key=lambda sides: min(run[:, 0].min() for run in scouts[shapes.index(sides)::len(shapes)]))[:FINALISTS]
        runs = list(pool.map(search, itertools.cycle(shapes), range(RUNS), itertools.repeat(GENS)))
    least = [run[:, 0].min() for run in runs]
    sides = shapes[int(np.argmin(least)) % len(shapes)]
    tried = np.concatenate([run for run, loss in zip(runs, least) if loss < min(least) + CLOSE])
    best = tried[tried[:, 0].argmin()]
    spot, sizes = best[1:PLACE + 1], best[PLACE + 1:]
    ground, whole, core, stood = (np.empty(mask.shape, bool) for _ in range(4))
    building_loss(best[1:], kind, sides, around, mask, lit, edges, ground, whole, core)
    miss, grounded = 1 - (whole & mask).sum() / (whole | mask).sum(), bool(spot[-1] < 0.5)
    lifted = best[1:].copy()
    lifted[1] -= grounded * sizes[0] * spot[2] * math.cos(spot[3])
    lifted[PLACE - 1] = 1
    building_loss(lifted, kind, sides, around, mask, lit, edges, np.empty(mask.shape, bool), stood, core)

    def full(part):
        out = np.zeros(solid.shape, bool)
        out[top:bottom, left:right] = Image.fromarray(part[4:4 + shape[1], 4:4 + shape[0]]).resize((right - left, bottom - top))
        return out & solid

    regions = {"body": full(stood & ~core), "core": full(core), "base": full(ground & ~stood)}
    return Fit(spot, sizes, sides, grounded, miss, tried[tried[:, 0] < best[0] + CLOSE, PLACE + 1:], regions)


def recognised(fit: Fit, kind: int) -> bool:
    return fit.miss <= MOST_MISS.get(kind, USUAL_MISS)


def recipe_sizes(fit: Fit, kind: int, around: int) -> tuple[dict[str, float], list[str]]:
    shown = (SHOWN[kind] | ({"side"} if around else set())) - (set() if fit.grounded else {"step"})
    sizes = {name: round(float(value), 2) for name, value in zip(NAMES, fit.sizes) if name in shown}
    return sizes, [name for name, close, (least, most) in zip(NAMES, fit.close.T, RANGES.values()) if name in shown and (name in ROUGH.get(kind, ("step",)) or half_spread(close) > MOST_SPREAD * (most - least))]
