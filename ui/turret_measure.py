import math
from concurrent.futures import ThreadPoolExecutor
from typing import NamedTuple

import numpy as np
from numba import njit
from PIL import Image
from scipy import ndimage
from scipy.optimize import differential_evolution

from turret_builder import COIL_START, COIL_ZONE, FOOT, GUNS_AT, LAYOUTS, MUZZLE_LONG, PLINTH, RECIPE

SIZE, WAYS = 112, 12
EDGE_WEIGHT, MEAN_THICK, WIDTH_PULL = 0.25, 0.88, 0.3
POP, GENS, SEEDS = 16, 160, 5
PLACES = {
    1: ((0.0, 0.0),),
    2: ((-1.0, 0.0), (1.0, 0.0)),
    3: ((-1.0, -0.4), (1.0, -0.4), (0.0, 0.6)),
    4: ((-1.0, -0.5), (1.0, -0.5), (-1.0, 0.5), (1.0, 0.5)),
}


class Fit(NamedTuple):
    guns: np.ndarray
    loss: float
    close: np.ndarray


@njit(cache=True)
def base_mask(p, sides, height, width):
    cx, cy, radius, pitch, wall, turn = p
    sink, rise = math.sin(pitch), wall * math.cos(pitch)
    reach = radius / math.cos(math.pi / sides)
    step = 2 * math.pi / sides
    widest = 0.0
    for k in range(sides):
        widest = max(widest, abs(math.sin(turn + (k + 0.5) * step)) * reach)
    out = np.zeros((height, width), np.bool_)
    for row in range(height):
        for column in range(width):
            x, up = column - cx, cy - row
            inside = abs(x) <= widest
            for k in range(sides):
                if not inside:
                    break
                a = turn + k * step
                nx, ny = math.sin(a) * sink, -math.cos(a)
                inside = x * nx + up * ny <= radius * sink + max(0.0, rise * ny)
            out[row, column] = inside
    return out


@njit(cache=True, nogil=True)
def upper_loss(p, base, frame, solid, edges, places):
    cx, cy, radius, pitch, wall = frame
    heading, lift, front, back, thick, apart, level, head_wide, head_long, head_top, slim, joint, rise = p
    sp, cp, sh, ch, sl, cl = math.sin(pitch), math.cos(pitch), math.sin(heading), math.cos(heading), math.sin(lift), math.cos(lift)
    dx, dy = cl * sh, sl * cp - cl * ch * sp
    span = max(math.hypot(dx, dy), 1e-6)
    ux, uy = dx / span, dy / span
    r = thick * radius
    round_end = math.sqrt(max(0.0, 1 - span * span))
    low, high = -back * radius * span, front * radius * span
    bend = low + joint * (high - low)
    parts = ((low, bend, r), (bend, high, slim * r))
    count = len(places)
    gx, gy = np.empty(count), np.empty(count)
    for i in range(count):
        side, over = places[i, 0] * apart * radius, places[i, 1] * 2 * rise * apart * radius
        gx[i] = cx + side * ch - over * sl * sh
        gy[i] = cy - ((level * radius + over * cl) * cp + side * sh * sp + over * sl * ch * sp)
    half = np.array([head_wide, head_long, (head_top - wall / radius) / 2]) * radius
    ex = np.array([half[0] * ch, half[1] * sh, 0.0])
    ey = np.array([half[0] * sh * sp, -half[1] * ch * sp, half[2] * cp])
    hy = cy - (wall + half[2]) * cp
    reach, nx, ny = np.empty(3), np.empty(3), np.empty(3)
    for k in range(3):
        size = max(math.hypot(ex[k], ey[k]), 1e-6)
        nx[k], ny[k] = -ey[k] / size, ex[k] / size
        reach[k] = abs(nx[k] * ex[0] + ny[k] * ey[0]) + abs(nx[k] * ex[1] + ny[k] * ey[1]) + abs(nx[k] * ex[2] + ny[k] * ey[2])
    both = either = 0
    height, width = solid.shape
    for row in range(height):
        for column in range(width):
            hit = base[row, column]
            if not hit:
                x, up = column - cx, hy - row
                hit = abs(nx[0] * x + ny[0] * up) <= reach[0] and abs(nx[1] * x + ny[1] * up) <= reach[1] and abs(nx[2] * x + ny[2] * up) <= reach[2]
            for i in range(count):
                if hit:
                    break
                x, up = column - gx[i], gy[i] - row
                across = abs(x * uy - up * ux)
                along = x * ux + up * uy
                for start, end, wide in parts:
                    if across < wide:
                        bulge = round_end * wide * math.sqrt(1 - (across / wide) ** 2)
                        hit = hit or start - bulge <= along <= end + bulge
            both += hit and solid[row, column]
            either += hit or solid[row, column]
    far, marks = 0.0, 0
    for i in range(count):
        for start, end, wide in parts:
            for k in range(12):
                for side in (-1.0, 1.0):
                    along = start + (end - start) * (k + 0.5) / 12
                    far += edge_gap(edges, gx[i] + along * ux - side * wide * uy, gy[i] - along * uy - side * wide * ux, uy, ux)
                    marks += 1
                a = math.pi * k / 12 - math.pi / 2
                across, t = wide * math.sin(a), round_end * wide * math.cos(a)
                nose, wing = math.cos(a) * (1.0 if start != low else -1.0), round_end * math.sin(a)
                end_x, end_y = nose * ux - wing * uy, -nose * uy - wing * ux
                t = start - t if start == low else end + t
                far += edge_gap(edges, gx[i] + t * ux - across * uy, gy[i] - t * uy - across * ux, end_x, end_y)
                marks += 1
    crowd = 0.0 if count == 1 else max(0.0, thick * max(1.0, slim) / (apart if count == 2 else apart * min(1.0, rise)) - 1)
    return 1 - both / max(either, 1) + EDGE_WEIGHT * far / marks + 0.2 * crowd


@njit(cache=True)
def edge_gap(edges, x, y, nx, ny):
    column, row = int(round(x)), int(round(y))
    if 0 <= row < edges.shape[1] and 0 <= column < edges.shape[2]:
        return edges[int(round(math.atan2(ny, nx) / math.pi * WAYS)) % WAYS, row, column]
    return 1.0


def edge_maps(layers: list[np.ndarray], mask: np.ndarray) -> np.ndarray:
    across, down = (np.stack([ndimage.sobel(ndimage.gaussian_filter(layer, 0.6), axis) for layer in layers]) for axis in (1, 0))
    size = np.hypot(across, down)
    pick = size.argmax(0)[None]
    size, across, down = (np.take_along_axis(v, pick, 0)[0] for v in (size, across, down))
    lines, way = size > np.percentile(size[mask], 65), np.arctan2(down, across)
    maps = []
    for k in range(WAYS):
        off = np.abs((way - k * math.pi / WAYS + math.pi / 2) % math.pi - math.pi / 2)
        maps.append(np.minimum(ndimage.distance_transform_edt(~(lines & (off < math.radians(22)))) / 6, 1))
    return np.stack(maps)


def fit_base(solid: np.ndarray, sides: int) -> np.ndarray:
    height, width = solid.shape
    rows, columns = np.nonzero(solid)
    floor, tall = rows.max(), np.ptp(rows)
    low = np.arange(height)[:, None] > rows.min() + 0.62 * tall
    must, area = solid & low, max((solid & low).sum(), 1)

    corners = (np.arange(sides) + 0.5) * 2 * math.pi / sides
    centre = lambda p: floor + 0.5 - p[2] / math.cos(math.pi / sides) * np.cos(p[5] + corners).max() * math.sin(p[3])

    def loss(p):
        base = base_mask((p[0], centre(p), p[2], p[3], p[4] * p[2], p[5]), sides, height, width)
        return ((base & ~solid).sum() + (must & ~base).sum() - 0.05 * (base & solid).sum()) / area

    wide = np.ptp(columns) + 1
    limits = [(columns.min() + 0.25 * wide, columns.max() - 0.25 * wide), (0, 1), (0.25 * wide, 0.62 * wide), (0.25, 0.95), (0.05, 0.9), (0, 2 * math.pi / sides)]
    best = differential_evolution(loss, limits, popsize=12, maxiter=70, tol=1e-6, seed=0, polish=False)
    x, _, radius, pitch, wall, turn = best.x
    return np.array([x, centre(best.x), radius, pitch, wall * radius, turn])


def fit_turret(rgb: np.ndarray, solid: np.ndarray, sides: int, barrels: int) -> Fit | None:
    rows, columns = np.nonzero(solid)
    top, bottom, left, right = rows.min(), rows.max() + 1, columns.min(), columns.max() + 1
    scale = (SIZE - 8) / max(bottom - top, right - left)
    shape = round((right - left) * scale), round((bottom - top) * scale)
    small = lambda layer: np.pad(np.asarray(Image.fromarray(layer[top:bottom, left:right]).resize(shape, Image.BOX), float), 4)
    mask = small(solid.astype(np.uint8) * 255) > 127
    if mask.mean() < 0.05:
        return None
    flat = np.where(solid[..., None], rgb, 255).astype(np.uint8)
    edges = edge_maps([small(flat[..., k]) for k in range(3)] + [mask * 255.0], mask)
    frame = fit_base(mask, sides)
    base = base_mask(tuple(frame), sides, *mask.shape)
    places = np.array(PLACES[barrels])
    limits = [(-math.pi, math.pi), (-0.15, 0.5), (0.5, 2.4), (0.1, 1.2), (0.05, 0.4), (0.12, 0.9), (0.4, 1.8), (0.08, 0.6), (0.08, 0.6), (0.4, 1.9), (0.45, 1.3), (0.2, 0.8), (0.4, 1.2)]

    def search(seed):
        tried = []

        def loss(p):
            tried.append((upper_loss(p, base, frame[:5], mask, edges, places), *p))
            return tried[-1][0]

        differential_evolution(loss, limits, popsize=POP, maxiter=GENS, tol=1e-6, seed=seed, polish=False)
        return np.array(tried)

    with ThreadPoolExecutor(SEEDS) as pool:
        tried = np.concatenate(list(pool.map(search, range(SEEDS))))
    best = tried[tried[:, 0].argmin()]
    return Fit(best[1:], best[0], tried[tried[:, 0] < best[0] + 0.018, 1:])


def half_spread(values: np.ndarray) -> float:
    return float(np.subtract(*np.percentile(values, (98, 2)))) / 2


def sure_sizes(fit: Fit | None) -> dict[str, float]:
    if fit is None:
        return {}
    side_on = abs(math.sin(fit.guns[0]))
    if fit.loss > 0.11 or not math.sin(math.radians(25)) < side_on < math.sin(math.radians(75)):
        return {}
    reach = lambda p: np.maximum(p[..., 2], p[..., 3])
    thick = lambda p: p[..., 4] * (p[..., 11] + p[..., 10] * (1 - p[..., 11]))
    lift = lambda p: np.where(p[..., 3] > p[..., 2], -p[..., 1], p[..., 1])
    found = {}
    if half_spread(reach(fit.close)) < 0.15 * reach(fit.guns):
        found["reach"] = float(reach(fit.guns))
    if half_spread(thick(fit.close)) < 0.2 * thick(fit.guns):
        found["thick"] = float(thick(fit.guns))
    if half_spread(lift(fit.close)) < math.radians(7):
        found["elevation"] = math.degrees(lift(fit.guns))
    for name, at, slack in (("apart", 5, 0.15), ("level", 6, 0.1)):
        if half_spread(fit.close[:, at]) < slack * fit.guns[at]:
            found[name] = float(fit.guns[at])
    return found


def recipe_sizes(sizes: dict[str, float], barrels: int) -> tuple[dict[str, float], list[str]]:
    slim, places = LAYOUTS[barrels]
    unit = {"thick": ("thickness", MEAN_THICK / slim), "apart": ("spacing", 1 / max(abs(x) for x, _ in places)), "level": ("height", 1 / GUNS_AT)}

    def settings(width):
        half = FOOT[0] * width + PLINTH
        wanted = {name: sizes[size] * half * scale for size, (name, scale) in unit.items() if size in sizes}
        if "reach" in sizes:
            wanted["length"] = (sizes["reach"] * half - COIL_START - MUZZLE_LONG) / COIL_ZONE
        got = {name: min(max(value, RECIPE[name][1]), RECIPE[name][2]) for name, value in wanted.items()}
        miss = WIDTH_PULL * abs(1 - width) + sum(math.log(got[name] / wanted[name]) ** 2 for name in got if name != "length")
        if "reach" in sizes:
            miss += math.log((COIL_START + MUZZLE_LONG + COIL_ZONE * got["length"]) / half / sizes["reach"]) ** 2
        return miss, width, wanted, got

    widths = np.linspace(*RECIPE["width"][1:], 10) if set(sizes) - {"elevation"} else (1.0,)
    _, width, wanted, got = min((settings(round(float(width), 2)) for width in widths), key=lambda row: row[0])
    if width != 1:
        got["width"] = width
    if "elevation" in sizes:
        wanted["elevation"] = max(sizes["elevation"], 0.0)
        got["elevation"] = min(wanted["elevation"], RECIPE["elevation"][2])
    limited = [name for name in wanted if abs(wanted[name] - got[name]) > 0.05 * max(wanted[name], got[name])]
    return {name: round(value, 2) for name, value in got.items()}, limited
