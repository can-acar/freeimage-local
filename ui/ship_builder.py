import argparse
import math
from typing import Callable, NamedTuple

import numpy as np
import trimesh
from scipy import ndimage

from ship_kit import ARMOUR, FRAME, GUNMETAL, LAMP, MID, VOID, Finish, Kit, build_hatch, build_nozzle, frame_at, shaped_radius, squared
from ship_refit import PALE_HULL, Taken, View, fit_out, luma, raster, read_ship, reporter, vividness

STEP = 0.02
SPACING = 0.035
FAR = 0.08
# shortcut: set between three large ships (0.20 and 0.26 good, 0.51 bad), measure again when more ships have been built
MOST_UNLIKE = 0.38
# shortcut: in engine radii, set between six generated ships (0.6 good, 3.4 bad); seat low engines inside the stern when such ships should get a built hull too
MOST_LIFT = 1.0
TOWER, DECK, LOWER_HULL = 1.18, 0.55, 0.72
KEEL_PAINT = 0.8
SNOUT, MOUTH, QUARTER = 0.26, 0.14, 0.11
EDGE_LANE, EDGE_INSET, SHORTEST_EDGE = 0.1, 0.012, 0.25
RAIL_HEIGHT, POST_GAP, DOOR_HEIGHT, LADDER_WIDTH = 0.018, 0.03, 0.028, 0.012


class Lines(NamedTuple):
    lip: Callable
    lip_top: Callable
    sill: Callable
    sill_low: Callable
    shoulder: Callable
    shoulder_top: Callable
    ridge: Callable
    ridge_top: Callable
    keel_low: Callable
    chine_low: Callable
    roof: Callable
    belly_low: Callable
    bridge: float
    belly: tuple[float, float]
    stern: float
    bow: float
    knots: np.ndarray

    def deck_edges(self, z, wide):
        shoulder = np.minimum(self.shoulder(z), 0.8 * wide)
        return shoulder, np.minimum(self.ridge(z), 0.8 * shoulder)


class Body(NamedTuple):
    points: np.ndarray
    faces: np.ndarray
    inside: np.ndarray


def height_map(vertices: np.ndarray, faces: np.ndarray, engines: list, up: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    triangles = vertices[faces]
    centres = triangles.mean(axis=1)
    keep = np.ones(len(faces), bool)
    for x, y, r, _, front, square in engines:
        keep &= (shaped_radius(centres[:, 0] - x, centres[:, 1] - y, square) > 1.35 * r) | (centres[:, 2] > front + 0.3 * r)
    normals = trimesh.Trimesh(vertices, faces, process=False).face_normals
    view = View(triangles[keep], normals[keep], [0, -up, 0], [1, 0, 0], [0, 0, 1], cell=0.005)
    half = np.abs(vertices[:, 0]).max()
    xs, zs = np.arange(0.005, half, 0.01), np.arange(vertices[:, 2].min() + STEP / 2, vertices[:, 2].max(), STEP)
    height = np.where(view.hit, -up * view.depth, np.nan)
    sides = []
    for mirror in (1, -1):
        r, c = ((zs - view.v0) / view.cell).astype(int), ((mirror * xs - view.u0) / view.cell).astype(int)
        inside = (c >= 0) & (c < view.hit.shape[1])
        side = np.full((len(zs), len(xs)), np.nan)
        side[:, inside] = height[np.minimum(r, height.shape[0] - 1)][:, c[inside]]
        sides.append(side)
    return (np.fmin if up > 0 else np.fmax)(*sides), xs, zs


def straight_runs(xs: np.ndarray, ys: np.ndarray, corners: int, shortest: int) -> np.ndarray:
    n = len(xs)
    a = np.cumsum(np.stack([np.ones(n), xs, xs * xs, ys, xs * ys, ys * ys]), axis=1)
    a = np.concatenate([np.zeros((6, 1)), a], axis=1)

    def error(i, j):
        c, sx, sxx, sy, sxy, syy = a[:, j + 1] - a[:, i][:, None] if np.ndim(j) else a[:, j + 1] - a[:, i]
        vx, vy, cov = sxx - sx * sx / c, syy - sy * sy / c, sxy - sx * sy / c
        return np.maximum(vy - cov * cov / np.maximum(vx, 1e-12), 0)

    cost = np.array([[error(i, j) if j - i >= shortest else np.inf for j in range(n)] for i in range(n)])
    best, back = cost[0], []
    for _ in range(corners):
        total = best[:, None] + cost
        back.append(total.argmin(axis=0))
        best = total.min(axis=0)
    cuts, end = [], n - 1
    for step in back[::-1]:
        end = step[end]
        cuts.append(end)
    return np.array(cuts[::-1], int)


def knots_of(xs: np.ndarray, ys: np.ndarray, corners: int, shortest: int = 2) -> np.ndarray:
    cuts = np.concatenate([[0], np.sort(straight_runs(xs, ys, corners, shortest)), [len(xs) - 1]])
    at = xs[cuts]
    hats = np.stack([np.interp(xs, at, row) for row in np.eye(len(at))], axis=1)
    heights = np.linalg.lstsq(hats.T @ hats + 1e-6 * np.eye(len(at)), hats.T @ ys, rcond=None)[0]
    return np.stack([at, heights], axis=1)


def settled(height: np.ndarray, reach: tuple[int, int]) -> np.ndarray:
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(height, [(k, k) for k in reach], constant_values=np.nan), [2 * k + 1 for k in reach])
    known = np.isfinite(height)
    out = np.full(height.shape, np.nan)
    out[known] = np.nanmedian(windows[known], axis=(1, 2))
    return out


def edge_column(row: np.ndarray, drop: float = 0.03) -> int:
    known = np.flatnonzero(np.isfinite(row))
    last = known[-1]
    for c in known[known > last - 6][::-1]:
        before = known[known < c][-3:]
        if len(before) and abs(row[c] - row[before]).max() > drop:
            last = before[-1]
    return int(last)


def chamfered(points: np.ndarray, corners: dict[int, float]) -> np.ndarray:
    out = []
    for i, point in enumerate(points):
        if i not in corners:
            out.append(point)
            continue
        for other in (points[i - 1], points[i + 1]):
            way = other - point
            long = np.linalg.norm(way)
            out.append(point + way * min(corners[i], 0.4 * long) / max(long, 1e-9))
    return np.array(out)


def side_profile(vertices, faces, engines: list, up: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    height, xs, zs = height_map(vertices, faces, engines, up)
    smooth = settled(height, (4, 1))
    table = np.full((len(zs), 8), np.nan)
    for i, row in enumerate(smooth):
        known = np.isfinite(row)
        if known.sum() < 12 or not known[:4].any():
            continue
        at = np.flatnonzero(known[: edge_column(row) + 1])
        if len(at) >= 10:
            table[i] = knots_of(xs[at], row[at], 2).ravel()
    return table, smooth, xs, zs


def steady(values: np.ndarray, size: int = 13) -> np.ndarray:
    return ndimage.median_filter(values, size=size, mode="nearest")


def measured_lines(vertices: np.ndarray, faces: np.ndarray, engines: list) -> Lines:
    top, over, xs, zs = side_profile(vertices, faces, engines, 1)
    bottom, under, _, _ = side_profile(vertices, faces, engines, -1)
    clear = max(front + 0.45 * r for _, _, r, _, front, _ in engines)
    bow = float(vertices[:, 2].max())
    good = np.isfinite(top[:, 0]) & np.isfinite(bottom[:, 0]) & (zs > clear) & (zs < bow - 0.35)
    z = zs[good]
    top, bottom = top[good], bottom[good]
    knots = [clear, bow]

    def line(at, values, corners) -> Callable:
        fitted = knots_of(at, steady(values), corners, len(at) // 6)
        knots.extend(fitted[1:-1, 0])
        slope = np.polyfit(at[-len(at) // 3 :], steady(values)[-len(at) // 3 :], 1)[0]
        reach = np.append(fitted[:, 0], bow), np.append(fitted[:, 1], fitted[-1, 1] + slope * (bow - fitted[-1, 0]))
        return lambda q: np.interp(q, *reach)

    crest = np.nanmedian(over[:, 3:9], axis=1)
    for step, least in ((4, 0.04), (12, 0.025)):
        rise = crest[:-step] - crest[step:]
        deck = (zs[:-step] >= clear) & (zs[:-step] <= bow - 0.4)
        slope = max(np.nanmedian(rise[deck]), 0)
        rise[~deck] = 0
        at = int(np.nanargmax(rise))
        bridge = float(zs[at + step // 2])
        ahead, behind = z > bridge + 0.08, np.isfinite(crest) & (zs < bridge - 0.1) & (crest > crest[at + step] + 0.5 * rise[at])
        if rise[at] - slope >= least and min(ahead.sum(), behind.sum()) >= 12:
            break
    else:
        raise ValueError("no raised bridge with a long deck ahead of it")
    sill = line(z, bottom[:, 6], 2)
    level = lambda share: np.array([np.interp(share * sill(q), xs[np.isfinite(row)], row[np.isfinite(row)]) for q, row in zip(z, under[good])])
    keel_low, chine_low = line(z, level(0.42), 1), line(z, level(0.8), 1)
    middle = np.nanmin(under[good][:, :9], axis=1)
    hung = ndimage.binary_opening(ndimage.binary_closing(steady(middle) < keel_low(z) - 0.02, iterations=8), iterations=5)
    belly = (float(z[hung].min()), float(z[hung].max())) if hung.any() else (0.0, 0.0)
    centre = [back + 0.3 * (front - back) for x, _, _, back, front, _ in engines if not x]
    outboard = [back + 0.45 * (front - back) for x, _, _, back, front, _ in engines if x]
    lines = Lines(
        line(z, top[:, 6], 3), line(z, top[:, 7], 1), sill, line(z, bottom[:, 7], 1),
        line(z, top[:, 4], 1), line(z, top[:, 5], 1), line(z[ahead], top[ahead, 2], 1), line(z[ahead], top[ahead, 3], 1),
        keel_low, chine_low, line(zs[behind], crest[behind], 0),
        line(z[hung], middle[hung], 0) if hung.any() else keel_low,
        bridge, belly, float(max(centre) if centre else np.median(outboard)), bow, np.array(knots),
    )
    return lines._replace(knots=np.array(knots))


def shaped_ends(lines: Lines, intake: float) -> Lines:
    bow, stern = lines.bow, lines.stern
    near_bow = lambda z: np.clip((z - bow + SNOUT) / SNOUT, 0, 1)
    near_stern = lambda z: np.clip((stern + SNOUT / 2 - z) / (SNOUT / 2), 0, 1)
    snout = lambda z: 1 - 0.3 * near_bow(z) ** 2.5
    tail = lambda z: np.interp(z, [stern, intake - 0.05], [0.88, 1.0]) * (1 - 0.15 * near_stern(z) ** 2)

    def closing_on(line: Callable, rim: Callable, share: float) -> Callable:
        return lambda z: line(z) + (rim(z) - line(z)) * share * near_bow(z) ** 1.5

    return lines._replace(
        lip=lambda z: lines.lip(z) * snout(z) * tail(z), sill=lambda z: lines.sill(z) * snout(z) * tail(z),
        shoulder=lambda z: lines.shoulder(z) * snout(z), ridge=lambda z: lines.ridge(z) * snout(z),
        shoulder_top=closing_on(lines.shoulder_top, lines.lip_top, 0.5), ridge_top=closing_on(lines.ridge_top, lines.lip_top, 0.6),
        chine_low=closing_on(lines.chine_low, lines.sill_low, 0.4), keel_low=closing_on(lines.keel_low, lines.sill_low, 0.6),
        knots=np.append(lines.knots, [bow - SNOUT, stern + SNOUT / 2]),
    )


def stations(lines: Lines, start: float, end: float, extra: tuple = ()) -> np.ndarray:
    marks = np.unique(np.round([start, end, *extra, *lines.knots[(lines.knots > start + 0.01) & (lines.knots < end - 0.01)]], 3))
    return np.concatenate([np.linspace(a, b, max(1, math.ceil((b - a) / SPACING)), endpoint=False) for a, b in zip(marks, marks[1:])] + [[end]])


def loft(rings: np.ndarray, zs: np.ndarray, inside: np.ndarray | None = None) -> Body:
    rings = np.asarray(rings, float)
    inside = np.zeros(rings.shape[1]) if inside is None else np.asarray(inside, float)
    lengths = np.linalg.norm(np.diff(rings, axis=1), axis=2).max(axis=0)
    counts = np.maximum(1, np.ceil(lengths / SPACING).astype(int))
    fine = np.concatenate([[k + s / n for s in range(n)] for k, n in enumerate(counts)] + [[len(counts)]])
    low = np.minimum(fine.astype(int), len(counts) - 1)
    half = rings[:, low] + (rings[:, low + 1] - rings[:, low]) * (fine - low)[None, :, None]
    flag = inside[low] + (inside[low + 1] - inside[low]) * (fine - low)
    around = np.concatenate([half, half[:, -2:0:-1] * [-1, 1]], axis=1)
    n, m = around.shape[:2]
    points = np.concatenate([around.reshape(-1, 2), np.repeat(zs, m)[:, None]], axis=1)
    i, j = np.mgrid[0 : n - 1, 0:m]
    a, b, c, d = i * m + j, i * m + (j + 1) % m, (i + 1) * m + (j + 1) % m, (i + 1) * m + j
    faces = [np.stack([a, c, b], -1).reshape(-1, 3), np.stack([a, d, c], -1).reshape(-1, 3)]
    k = half.shape[1]
    left = np.concatenate([[0], np.arange(m - 1, k - 1, -1), [k - 1]])
    r = np.arange(k - 1)
    cap = np.concatenate([np.stack([r, r + 1, left[r + 1]], -1), np.stack([r, left[r + 1], left[r]], -1)])
    faces = np.concatenate([*faces, cap, (n - 1) * m + cap[:, ::-1]])
    _, first, index = np.unique(np.round(points, 6), axis=0, return_index=True, return_inverse=True)
    faces = index.reshape(-1)[faces]
    faces = faces[(faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])]
    return Body(points[first], faces, np.tile(np.concatenate([flag, flag[-2:0:-1]]), n)[first])


def slab(outline: list, zs: list, corner: float = 0.012) -> Body:
    rings = []
    for z, (low_wide, low), (wide, high) in zip(zs, *outline):
        points = np.array([[0, high], [wide, high], [low_wide, low], [0, low]])
        rings.append(chamfered(points, {1: corner, 2: corner}))
    fine = np.unique(np.concatenate([np.linspace(a, b, max(1, math.ceil((b - a) / SPACING)) + 1) for a, b in zip(zs, zs[1:])]))
    rings = np.array(rings)
    grid = [[np.interp(fine, zs, rings[:, i, k]) for k in range(2)] for i in range(rings.shape[1])]
    return loft(np.array(grid).transpose(2, 0, 1), fine)


def main_hull(lines: Lines, engine_front: float) -> list[Body]:
    mouth = lines.bow - MOUTH
    zs = stations(lines, lines.stern, mouth, (engine_front, lines.bridge))

    def upper(z, low, x):
        wide = lines.lip(z)
        shoulder, ridge = lines.deck_edges(z, wide)
        edge, crest = lines.lip_top(z), lines.ridge_top(z)
        knee = np.clip(lines.shoulder_top(z), edge + 0.004, crest - 0.004)
        return [[0, crest + 0.004], [ridge, crest], [shoulder, knee], [wide, edge], [wide, edge - low], [x, edge - low]]

    def lower(z, high, x):
        wide = lines.sill(z)
        chine = min(lines.chine_low(z), lines.sill_low(z) - 0.012)
        keel = min(lines.keel_low(z), chine - 0.012)
        return [[x, lines.sill_low(z) + high], [wide, lines.sill_low(z) + high], [wide, lines.sill_low(z)], [0.8 * wide, chine], [0.42 * wide, keel], [0, keel]]

    corners = {1: 0.012, 2: 0.012, 3: 0.008, 8: 0.008, 9: 0.012, 10: 0.012}
    rings = []
    for z in zs:
        gap = lines.lip_top(z) - lines.sill_low(z)
        x = min(lines.lip(z), lines.sill(z)) - min(0.055, 0.6 * gap)
        rings.append(chamfered(np.array(upper(z, 0.26 * gap, x) + lower(z, 0.24 * gap, x)), corners))
    trench = np.zeros(len(rings[0]))
    trench[[8, 9]] = 1
    bodies = [loft(np.array(rings), zs, trench)]

    front = np.append(np.linspace(mouth - 0.02, lines.bow - 0.024, 6), [lines.bow - 0.008, lines.bow])
    jaws = [[], []]
    for z, shrink in zip(front, (0, 0, 0, 0, 0, 0, 0.005, 0.014)):
        gap = lines.lip_top(z) - lines.sill_low(z)
        roof = np.array(upper(z, 0.26 * gap, 0.0))
        floor = np.array(lower(z, 0.24 * gap, 0.0))
        roof[1:5, 0] -= shrink
        roof[:4, 1] -= shrink
        floor[1:5, 0] -= shrink
        floor[4:, 1] += shrink
        jaws[0].append(chamfered(roof, {1: 0.012, 2: 0.012, 3: 0.008}))
        jaws[1].append(chamfered(floor, {2: 0.008, 3: 0.012, 4: 0.012}))
    for jaw, rim, share in zip(jaws, (lines.lip_top, lines.sill_low), (-0.26, 0.24)):
        body = loft(np.array(jaw), front)
        y, z = body.points[:, 1], body.points[:, 2]
        inner = rim(z) + share * (lines.lip_top(z) - lines.sill_low(z))
        rake = np.minimum(0.7 * np.abs(y - inner), 0.6 * MOUTH) * np.clip((z - mouth) / MOUTH, 0, 1)
        bodies.append(body._replace(points=body.points - rake[:, None] * [0, 0, 1]))
    return bodies


def stern_quarters(lines: Lines, engines: list) -> list[Body]:
    stern, wide = lines.stern, 0.96 * float(min(lines.lip(lines.stern), lines.sill(lines.stern)))
    inner = max((1.3 * r for x, _, r, *_ in engines if not x), default=0.03)
    if wide - inner < 0.06:
        return []
    middle, half = (wide + inner) / 2, (wide - inner) / 2
    high, low = float(lines.lip_top(stern)) - 0.006, float(lines.chine_low(stern)) + 0.006
    zs = [stern - QUARTER, stern - 0.6 * QUARTER, stern - 0.55 * QUARTER, stern + 0.03]
    tops = [(0.66 * half, high - 0.3 * (high - low)), (0.8 * half, high - 0.16 * (high - low)), (half, high), (half, high)]
    feet = [(0.6 * half, low + 0.3 * (high - low)), (0.7 * half, low + 0.12 * (high - low)), (0.86 * half, low), (0.86 * half, low)]
    block = slab([feet, tops], zs, 0.008)
    return [block._replace(points=block.points + [mirror * middle, 0, 0]) for mirror in (1, -1)]


def superstructure(lines: Lines, taper_end: float) -> list[Body]:
    front, back = lines.bridge, lines.stern
    wide = lambda z: 0.92 * max(float(lines.ridge(front)), 0.12)
    foot = lambda z: float(lines.shoulder(z)) * 0.98
    deck = lambda z: float(lines.shoulder_top(z)) - 0.02
    roof = lambda z: float(lines.roof(z))
    sill = float(lines.ridge_top(front)) + 0.3 * (roof(front) - float(lines.ridge_top(front)))
    zs = [back + 0.0, front - 0.16, front - 0.02, front + 0.05]
    tower = slab([[(foot(z), deck(z)) for z in zs], [(wide(z), roof(z)) for z in zs[:3]] + [(1.05 * wide(front), sill)]], zs)
    cap_z = [front - 0.27, front - 0.24, front - 0.06, front - 0.035]
    cap = slab([[(0.8 * wide(z), roof(z) - 0.03) for z in cap_z], [(0.6 * wide(0), roof(cap_z[0]) - 0.005), (0.7 * wide(0), roof(front) + 0.026), (0.7 * wide(0), roof(front) + 0.026), (0.6 * wide(0), roof(front) - 0.005)]], cap_z, 0.008)
    spine_z = [taper_end, taper_end + 0.05, front - 0.42, front - 0.36]
    spine = slab([[(0.94 * wide(z), roof(z) - 0.09) for z in spine_z], [(0.6 * wide(0), roof(back) - 0.02), (0.78 * wide(0), roof(back) + 0.022), (0.78 * wide(0), roof(front) + 0.022), (0.7 * wide(0), roof(front) - 0.005)]], spine_z, 0.01)
    return [tower, cap, spine]


def belly_pod(lines: Lines) -> list[Body]:
    start, end = lines.belly
    if end - start < 0.3:
        return []
    start = max(min(start, lines.stern + 0.25), lines.stern + 0.1)
    zs = [start, start + 0.08, end - 0.12, end]
    keel = [float(lines.keel_low(z)) for z in zs]
    low = [keel[0] - 0.005, float(lines.belly_low(zs[1])), float(lines.belly_low(zs[2])), keel[3] - 0.005]
    return [slab([[(0.085, min(y, k - 0.004)) for y, k in zip(low, keel)], [(0.12, k + 0.03) for k in keel]], zs, 0.01)]


def rail(kit: Kit, side: Callable, zs: np.ndarray, radius: float):
    for mirror in (1, -1):
        kit.pipe([[mirror * side(z)[0], side(z)[1], z] for z in zs], radius, GUNMETAL, 6)


def fit_trench(kit: Kit, lines: Lines, hull: Body, start: float, end: float):
    zs = np.arange(start, end, 0.05)
    wide = lambda z: min(lines.lip(z), lines.sill(z))
    for z in zs:
        high, low = lines.lip_top(z), lines.sill_low(z)
        for mirror in (1, -1):
            with kit.at(frame_at(mirror * (wide(z) - 0.03), (high + low) / 2, z)):
                kit.block(0.045, 0.62 * (high - low), 0.009, FRAME)
    for share in (0.4, 0.6):
        rail(kit, lambda z: (wide(z) - 0.007, lines.sill_low(z) + share * (lines.lip_top(z) - lines.sill_low(z))), np.append(zs[::4], end), 0.0045)


def fit_mouth(kit: Kit, lamps: Kit, lines: Lines, taken: Taken):
    zs = np.linspace(lines.bow - MOUTH, lines.bow - 0.016, 8)
    side = np.stack([np.minimum(lines.lip(zs), lines.sill(zs)) - 0.014, zs], axis=1)
    plan = np.concatenate([side, side[::-1] * [-1, 1]])
    high, low = float(lines.lip_top(lines.bow)), float(lines.sill_low(lines.bow))
    gap, back = high - low, lines.bow - MOUTH + 0.012
    along = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(plan, axis=0), axis=1))])
    at = np.linspace(0, along[-1], max(7, round(along[-1] / 0.045)))
    for x, z in np.stack([np.interp(at, along, plan[:, k]) for k in (0, 1)], axis=1):
        kit.pipe([[x, low + 0.22 * gap, z], [x, low + 0.77 * gap, z]], 0.004, GUNMETAL, 6)
        for y in np.linspace(low - 0.06, high + 0.02, 8):
            taken.add([x, y, z], 0.025)
    for share, radius in ((0.25, 0.007), (0.42, 0.004), (0.58, 0.004), (0.74, 0.007)):
        kit.pipe([[x, low + share * gap, z] for x, z in plan], radius, GUNMETAL, 6)
    wide = float(side[0, 0])
    with kit.at(frame_at(0, (high + low) / 2, back)):
        kit.block(1.9 * wide, 0.7 * gap, 0.02, VOID)
    for x in np.linspace(-0.8, 0.8, 7) * wide:
        with kit.at(frame_at(x, (high + low) / 2, back + 0.02)):
            kit.block(0.16 * wide, 0.42 * gap, 0.03, FRAME)
            kit.block(0.07 * wide, 0.5 * gap, 0.045, GUNMETAL)
    for x in (np.arange(6) - 2.5) * 0.8 / 3 * wide:
        a, y, z = 0.018 * wide, low + 0.5 * gap, back + 0.012
        lamps.add([[x - a, y - 0.004, z], [x + a, y - 0.004, z], [x + a, y + 0.004, z], [x - a, y + 0.004, z]], [[0, 1, 2], [0, 2, 3]], LAMP)


def fit_forecastle(kit: Kit, lamps: Kit, lines: Lines, taken: Taken):
    z = lines.bow - SNOUT + 0.02
    wide, (shoulder, ridge) = lines.lip(z), lines.deck_edges(z, lines.lip(z))
    xs = np.unique(np.concatenate([np.linspace(-0.92, 0.92, 9) * shoulder, [-ridge, 0, ridge]]))
    feet = np.stack([xs, np.interp(np.abs(xs), [0, ridge, shoulder, wide], [lines.ridge_top(z), lines.ridge_top(z), lines.shoulder_top(z), lines.lip_top(z)]), z - 0.3 * np.abs(xs)], axis=1)
    kit.loft([[foot + [0, -0.012, 0], foot + [0, 0.02, 0.008], foot + [0, 0.02, 0.012], foot + [0, -0.012, 0.005]] for foot in feet], MID)
    for foot in feet:
        taken.add(foot, 0.02)
    tip = np.array([0, float(lines.ridge_top(lines.bow - 0.11)), lines.bow - 0.11])
    kit.pipe([tip - [0, 0.03, 0], tip + [0, 0.075, 0.012]], 0.0022, GUNMETAL, 6)
    with lamps.at(frame_at(*(tip + [0, 0.077, 0.012]))):
        lamps.block(0.006, 0.006, 0.006, LAMP)


def fit_stern(kit: Kit, lamps: Kit, quarters: list[Body]):
    for body in quarters:
        low, high = body.points.min(axis=0), body.points.max(axis=0)
        face = body.points[body.points[:, 2] < low[2] + 1e-6]
        (left, bottom), (right, top) = face[:, :2].min(axis=0), face[:, :2].max(axis=0)
        across, up = right - left, top - bottom
        with kit.at(frame_at((left + right) / 2, (bottom + top) / 2, low[2])):
            kit.block(0.78 * across, 0.72 * up, 0.012, FRAME, 0.003)
            kit.block(0.66 * across, 0.58 * up, 0.016, VOID, 0.002)
            for y in np.linspace(-0.22, 0.22, 4) * up:
                with kit.at(frame_at(0, y, -0.008)):
                    kit.block(0.66 * across, 0.05 * up, 0.01, GUNMETAL, 0.001)
        outer = left if abs(left) > abs(right) else right
        with lamps.at(frame_at(outer * 0.985, top - 0.004, low[2] + 0.004)):
            lamps.block(0.008, 0.008, 0.01, LAMP)


def fit_bridge(kit: Kit, lamps: Kit, lines: Lines, taken: Taken, painted: list[float]):
    front, roof = lines.bridge, float(lines.roof(lines.bridge))
    wide = 0.92 * max(float(lines.ridge(front)), 0.12)
    base = float(lines.ridge_top(front))
    sill = base + 0.3 * (roof - base)
    foot, crest = np.array([0, sill, front + 0.05]), np.array([0, roof, front - 0.02])
    slope = crest - foot
    out = np.cross([1, 0, 0], slope)
    out = out / np.linalg.norm(out) * (1 if out[2] > 0 else -1)
    frame = np.eye(4)
    frame[:3, :3] = np.stack([[1, 0, 0], out, np.cross([1, 0, 0], out)], axis=1)
    frame[:3, 3] = foot + 0.52 * slope
    tall = 0.42 * np.linalg.norm(slope)
    with kit.at(frame):
        kit.block(1.72 * wide, 0.016, tall, VOID, 0.002)
        for y in (-0.5, 0.5):
            with kit.at(frame_at(0, 0.004, y * tall)):
                kit.block(1.82 * wide, 0.024, 0.012, MID)
        for x in np.linspace(-0.88, 0.88, 8) * wide:
            with kit.at(frame_at(x, 0.004, 0)):
                kit.block(0.009, 0.022, tall, FRAME)
    with lamps.at(frame):
        for x in (np.linspace(-0.88, 0.88, 8)[:-1] + 0.126) * wide:
            a, b = 0.085 * wide, 0.26 * tall
            lamps.add([[x - a, 0.0095, -b], [x - a, 0.0095, b], [x + a, 0.0095, b], [x + a, 0.0095, -b]], [[0, 1, 2], [0, 2, 3]], VOID)
    with kit.at(frame_at(0, (base + sill) / 2, front + 0.052)):
        kit.block(1.5 * wide, 0.7 * (sill - base), 0.012, VOID, 0.002)
        for y in np.linspace(-0.25, 0.25, 4) * (sill - base):
            with kit.at(frame_at(0, y, 0.006)):
                kit.block(1.5 * wide, 0.006, 0.012, GUNMETAL)
    for mirror in (1, -1):
        low, high = np.array([lines.shoulder(front) * 0.98, lines.shoulder_top(front) - 0.02]), np.array([wide, roof])
        way = high - low
        normal = np.array([way[1], -way[0]]) / np.linalg.norm(way)
        spot = low + 0.55 * way
        side = np.eye(4)
        up = np.array([mirror * normal[0], normal[1], 0])
        side[:3, :3] = np.stack([np.cross(up, [0, 0, 1]), up, [0, 0, 1]], axis=1)
        side[:3, 3] = [mirror * spot[0], spot[1], front - 0.21]
        with kit.at(side):
            build_hatch(kit, 0.42 * np.linalg.norm(way), 0.24)
        taken.add(side[:3, 3], 0.13)
    for z in np.arange(front + 0.13, front + 0.6, 0.17):
        if z > lines.bow - SNOUT - 0.11 or any(abs(z - q) < 0.12 for q in painted):
            break
        slant = math.atan2(float(lines.ridge_top(z - 0.05) - lines.ridge_top(z + 0.05)), 0.1)
        louvre = np.eye(4)
        louvre[:3, :3] = [[1, 0, 0], [0, math.cos(slant), -math.sin(slant)], [0, math.sin(slant), math.cos(slant)]]
        louvre[:3, 3] = [0, lines.ridge_top(z) + 0.004, z]
        with kit.at(louvre):
            build_hatch(kit, 1.5 * float(lines.ridge(z)), 0.13)
        taken.add(louvre[:3, 3], 0.09)


def railing(kit: Kit, feet: np.ndarray, closed: np.ndarray):
    for run in np.split(np.arange(len(feet)), np.flatnonzero(np.diff(closed.astype(int))) + 1):
        if len(run) < 2 or not closed[run[0]]:
            continue
        posts = feet[[*run[:-1:3], run[-1]]]
        for foot in posts:
            kit.pipe([foot - [0, 0.004, 0], foot + [0, RAIL_HEIGHT, 0]], 0.0011, ARMOUR, 4)
        for share in (0.5, 1.0):
            kit.pipe(posts + [0, share * RAIL_HEIGHT, 0], 0.0011, ARMOUR, 4)


def tower_wall(lines: Lines, z: float) -> tuple[np.ndarray, np.ndarray]:
    marks = np.array([lines.stern, lines.bridge - 0.16, lines.bridge - 0.02])
    along = lambda line: float(np.interp(z, marks, line(marks)))
    wide = 0.92 * max(float(lines.ridge(lines.bridge)), 0.12)
    return np.array([0.98 * along(lines.shoulder), along(lines.shoulder_top) - 0.02]), np.array([wide, along(lines.roof)])


def ladder(kit: Kit, low: np.ndarray, high: np.ndarray, z: float):
    way = (high - low) / np.linalg.norm(high - low)
    out = np.array([way[1], -way[0], 0]) * (1 if low[0] > 0 else -1)
    for side in (-0.5, 0.5):
        rail = np.array([[*low, z], [*high, z]]) + 0.006 * out + [0, 0, side * LADDER_WIDTH]
        kit.pipe([*rail, rail[1] + [0, RAIL_HEIGHT, 0]], 0.0013, ARMOUR, 5)
    for step in np.arange(0.004, np.linalg.norm(high - low), 0.007):
        rung = np.array([*(low + step * way), z]) + 0.006 * out
        kit.pipe([rung - [0, 0, LADDER_WIDTH / 2], rung + [0, 0, LADDER_WIDTH / 2]], 0.0011, ARMOUR, 4)


def door(kit: Kit, lamps: Kit, foot: np.ndarray, depth: float, z: float):
    outer = math.copysign(1, foot[0])
    wall = frame_at(foot[0], foot[1], z, yaw=outer * math.pi / 2)
    with kit.at(wall), lamps.at(wall):
        with kit.at(frame_at(0, DOOR_HEIGHT / 2, -depth / 2)):
            kit.block(0.022, DOOR_HEIGHT + 0.012, depth + 0.006, ARMOUR, 0.001)
        with kit.at(frame_at(0, DOOR_HEIGHT / 2 - 0.001, 0.003)):
            kit.block(0.014, 0.8 * DOOR_HEIGHT, 0.003, FRAME, 0.001)
        with kit.at(frame_at(0, DOOR_HEIGHT + 0.005, 0.004)):
            kit.block(0.026, 0.003, 0.012, GUNMETAL, 0.0005)
        kit.pipe([[0.0045, 0.4 * DOOR_HEIGHT, 0.0055], [0.0045, 0.62 * DOOR_HEIGHT, 0.0055]], 0.0008, ARMOUR, 4)
        lamps.add([[-0.004, DOOR_HEIGHT, 0.0032], [0.004, DOOR_HEIGHT, 0.0032], [0.004, DOOR_HEIGHT + 0.0025, 0.0032], [-0.004, DOOR_HEIGHT + 0.0025, 0.0032]], [[0, 1, 2], [0, 2, 3]], LAMP)


def fit_crew_ways(kit: Kit, lamps: Kit, lines: Lines, engines: list, taken: Taken, intake: float):
    front = lines.bridge
    wide = tower_wall(lines, front)[1][0]
    wall_climbs = np.arange(front - 0.37, intake + 0.03, -0.42)
    side_climbs = np.linspace(intake, lines.bow, 5)[1:-1]

    def in_engine(points):
        return np.any([(shaped_radius(points[:, 0] - x, points[:, 1] - y, square) < 1.3 * r) & (points[:, 2] < end + 0.25 * r) for x, y, r, _, end, square in engines], axis=0)

    def clear_of(climbs, z):
        return np.all([np.abs(z - at) > LADDER_WIDTH for at in climbs], axis=0) if len(climbs) else np.ones(len(z), bool)

    edge = np.arange(intake + 0.02, lines.bow - 0.13, POST_GAP / 3)
    aft = np.arange(lines.stern + 0.02, front - 0.024, POST_GAP / 3)
    for mirror in (1, -1):
        for z, across, up, climbs in ((edge, lines.lip(edge), lines.lip_top(edge), side_climbs), (aft, np.full(len(aft), wide), lines.roof(aft), wall_climbs)):
            feet = np.stack([mirror * (across - 0.006), up, z], axis=1)
            closed = clear_of(climbs, z) & ~in_engine(feet)
            railing(kit, feet, closed)
        for z in (z for z in (front - 0.055, *(wall_climbs - 0.045)) if z > intake + 0.02):
            low, high = tower_wall(lines, z)
            ground = low[1] + 0.022
            inner, outer = sorted(np.interp([ground, ground + DOOR_HEIGHT + 0.006], [low[1], high[1]], [low[0], high[0]]))
            door(kit, lamps, np.array([mirror * (outer + 0.005), ground]), outer - inner + 0.015, z)
            taken.add([mirror * outer, ground + DOOR_HEIGHT / 2, z], 0.02)
        climbs = [(np.array([lines.sill(z), lines.sill_low(z)]), np.array([lines.lip(z), lines.lip_top(z)]), z) for z in side_climbs]
        for low, high, z in climbs + [(*tower_wall(lines, z), z) for z in wall_climbs]:
            low, high = low * [mirror, 1], high * [mirror, 1]
            ladder(kit, low, high, z)
            for t in np.linspace(0, 1, math.ceil(np.linalg.norm(high - low) / 0.015) + 1):
                taken.add([*(low + t * (high - low)), z], 0.01)


def seated_engines(lines: Lines, engines: list) -> list:
    out = []
    widest = max(r for x, _, r, *_ in engines if x)
    for x, y, r, back, front, square in engines:
        if x and r < widest:
            continue
        if x:
            deck = max(float(np.interp(abs(x) - 0.5 * r, [lines.shoulder(front), lines.lip(front)], [lines.shoulder_top(front), lines.lip_top(front)])), 0)
            out.append((x, max(y, deck + 1.16 * r), r, back, front, square))
        else:
            floor, ceiling = float(lines.keel_low(lines.stern)) - 0.02, float(lines.roof(lines.stern)) - 0.1
            r = min(r, (ceiling - floor) / 2.24)
            out.append((0.0, min(max(y, floor + 1.12 * r), ceiling - 1.12 * r), r, back, front, square))
    return out


def fit_engines(kit: Kit, lines: Lines, engines: list, paint: np.ndarray, tone: float):
    stripe = Finish(tuple(int(255 * c) for c in paint), 0.2, 0.5)
    dark = Finish(tuple(int(c * tone / PALE_HULL) for c in MID.rgb), 0.35, 0.5)
    for x, y, r, back, front, square in engines:
        long = front - back
        shell = Kit()
        ribs, panels = (16, 8) if square else (20, 10)
        for i in range(ribs):
            turn = (i + 0.5 * square) / ribs * 2 * math.pi
            with shell.at(frame_at(0, 0, 0.1 * long, roll=turn)):
                with shell.at(frame_at(0, 1.13 * r, 0)):
                    shell.block(0.16 * r, 0.12 * r, 0.19 * long, FRAME, 0.02 * r)
        for i in range(panels):
            turn = (i + 0.5) / panels * 2 * math.pi
            for at, size in ((0.36, 0.2), (0.62, 0.24), (0.84, 0.12)):
                with shell.at(frame_at(0, 0, at * long, roll=turn)):
                    with shell.at(frame_at(0, 1.08 * r, 0)):
                        shell.block(0.6 * r, 0.12 * r, size * long, dark if (i + int(10 * at)) % 3 else FRAME, 0.02 * r)
        with shell.at(frame_at(0, 0, 0.985 * long)):
            if x:
                shell.lathe([[1.1 * r, -0.02 * long], [1.15 * r, -0.016 * long], [1.15 * r, 0.016 * long], [1.1 * r, 0.02 * long]], stripe, 44)
        with kit.at(frame_at(x, y, back)):
            kit.merge(shell, square)
        if not x:
            continue
        middle, long = (max(back, lines.stern) + front) / 2, front - max(back, lines.stern)
        deck = float(lines.lip_top(front)) - 0.03
        with kit.at(frame_at(x, (deck + y - 0.95 * r) / 2, middle)):
            kit.block(1.1 * r, y - 0.95 * r - deck, 0.8 * long, MID, 0.012)
        for z in (-0.3, 0.0, 0.3):
            with kit.at(frame_at(x, y - 1.02 * r, middle + z * long)):
                kit.block(1.5 * r, 0.3 * r, 0.12 * long, FRAME, 0.008)
        with kit.at(frame_at(x * 0.6, y, middle)):
            kit.block(0.5 * abs(x), 0.55 * r, 0.6 * long, MID, 0.012)
        with kit.at(frame_at(x, y + 1.06 * r, middle + 0.1 * long)):
            kit.lathe([[0.46 * r, -0.2 * r], [0.46 * r, 0.12 * r], [0.4 * r, 0.18 * r], [0.4 * r, 0.26 * r], [0.33 * r, 0.31 * r]], FRAME, 28, "y", cap_end=True)
            kit.lathe([[0.5 * r, 0.02 * r], [0.52 * r, 0.05 * r], [0.52 * r, 0.09 * r], [0.46 * r, 0.12 * r]], GUNMETAL, 28, "y")
        outer = math.copysign(1, x)
        for turn in (-0.5, 0.15):
            at = np.array([[outer * 1.17 * r * math.cos(turn), 1.17 * r * math.sin(turn), z] for z in np.linspace(back + 0.1 * (front - back), front - 0.12 * (front - back), 5)])
            kit.pipe((squared(at) if square else at) + [x, y, 0], 0.05 * r, GUNMETAL, 7)


def fins(lines: Lines, engines: list) -> list[Body]:
    span = [abs(x) for x, *_ in engines if x]
    if not span:
        return []
    back = lines.stern
    keel = float(lines.keel_low(back))
    reach = min(0.85 * span[0], 0.8 * float(lines.sill(back)))
    bodies = []
    for mirror in (1, -1):
        rows = []
        for z, thin, low in ((back - 0.12, 0.012, keel - 0.09), (back - 0.02, 0.022, keel - 0.1), (back + 0.12, 0.022, keel - 0.06), (back + 0.3, 0.012, keel + 0.06)):
            rows.append((z, thin, low))
        zs = [z for z, _, _ in rows]
        fin = slab([[(thin, low) for _, thin, low in rows], [(1.3 * thin, float(lines.sill_low(z)) - 0.01) for z in zs]], zs, 0.004)
        sweep = 0.7 * np.maximum(float(lines.sill_low(back)) - fin.points[:, 1], 0)
        bodies.append(fin._replace(points=fin.points + [mirror * reach, 0, 0] - sweep[:, None] * [0, 0, 1]))
    return bodies


def joined(bodies: list[Body]) -> Body:
    starts = np.cumsum([0] + [len(b.points) for b in bodies[:-1]])
    return Body(np.concatenate([b.points for b in bodies]), np.concatenate([b.faces + s for b, s in zip(bodies, starts)]), np.concatenate([b.inside for b in bodies]))


def hues_of(albedo: np.ndarray) -> np.ndarray:
    red, green, blue = albedo.T
    chroma = np.stack([red - (green + blue) / 2, (green - blue) * math.sqrt(3) / 2])
    turns = np.arange(12) * math.pi / 6
    return np.stack([np.cos(turns), np.sin(turns)], axis=1) @ chroma > math.cos(math.pi / 6) * np.linalg.norm(chroma, axis=0)


def purity(albedo: np.ndarray) -> float:
    return float(np.median(1 - albedo.min(axis=1) / np.maximum(albedo.max(axis=1), 0.05))) if len(albedo) else 0.0


def length_of(stripes: list[tuple[float, float]]) -> float:
    return sum(end - start for start, end in stripes)


class Livery:
    emissive = [0.0, 0.0, 0.0]
    fittings_shade = 0.82
    stripe_noise, striped_plate = 0.0, 0.0

    def __init__(self, raw, lines: Lines, tone: float):
        self.tone, self.lines = tone, lines
        strong = vividness(raw.albedo) > 0.5
        vivid = strong & (luma(raw.albedo) > 0.24)
        x, z = np.abs(raw.points[:, 0]), raw.points[:, 2]
        up = raw.normals[:, 1] > 0.3
        shown = vivid & up
        edges = np.arange(lines.stern, lines.bow, 0.04)
        port = raw.points[:, 0] > 0

        def share_of(region: np.ndarray, coloured: np.ndarray) -> np.ndarray:
            total, painted = (np.array([np.histogram(z[region & side & kind], edges)[0] for side in (port, ~port)]) for kind in (up, coloured))
            return np.where(total > 0.2 * np.median(total), painted / np.maximum(total, 1), 0.0)

        inset = lines.lip(z) - x
        lane, inboard = (inset > -0.08) & (inset < EDGE_LANE), (inset > EDGE_LANE + 0.02) & (inset < 0.24)

        def on_deck(coloured: np.ndarray) -> tuple[list[tuple[float, float]], float]:
            return self.long_stripes(edges, EDGE_LANE * (share_of(lane, up & coloured) - share_of(inboard, up & coloured)).max(axis=0))

        def around_rim(coloured: np.ndarray) -> tuple[list[tuple[float, float]], float]:
            return self.long_stripes(edges, EDGE_LANE * (share_of(lane, coloured) - share_of(inboard, up & coloured)).min(axis=0))

        def outruns(hue: np.ndarray) -> bool:
            rest = vivid & ~hue
            if (hue & shown).sum() >= (rest & up).sum() or purity(raw.albedo[hue & vivid]) <= purity(raw.albedo[rest & up]):
                return False
            return length_of(around_rim(hue & vivid)[0]) > length_of(on_deck(rest)[0]) + 2 * SHORTEST_EDGE

        self.edges, self.edge_width = on_deck(vivid)
        # shortcut: a ship has one paint colour, so a purer rim stripe takes over the bands and shading purer than the paint would too, keep a paint per stripe if such a ship shows up
        hue = max(filter(outruns, hues_of(raw.albedo)), key=lambda hue: length_of(around_rim(hue & vivid)[0]), default=None)
        if hue is not None:
            self.edges, self.edge_width = max((around_rim(kind & hue) for kind in (vivid, strong)), key=lambda found: length_of(found[0]))
            vivid &= hue
            shown = vivid
        self.paint = np.median(raw.albedo[shown], axis=0) if shown.sum() > 200 else np.array([0.8, 0.4, 0.1])
        lane &= self.along_edge(z)
        self.bands = []
        for region in (x < lines.ridge(z), (x > lines.shoulder(z)) & ~lane):
            sides = ndimage.gaussian_filter1d(share_of(region, up & vivid), 1.0, axis=1)
            share = sides.mean(axis=0)
            peaks = np.flatnonzero((share == ndimage.maximum_filter1d(share, 9)) & (sides.max(axis=0) > 0.13))
            self.bands.append([float(edges[i] + 0.02) for i in peaks])
        self.bands[0] += [z for z in self.bands[1] if z > lines.bridge and all(abs(z - q) > 0.25 for q in self.bands[0])]

    @staticmethod
    def long_stripes(edges: np.ndarray, width: np.ndarray) -> tuple[list[tuple[float, float]], float]:
        painted = np.pad(ndimage.gaussian_filter1d(width, 1.5) > 0.005, 3)
        runs, count = ndimage.label(ndimage.binary_closing(painted, iterations=3)[3:-3])
        spans = [np.flatnonzero(runs == k + 1) for k in range(count)]
        spans = [at for at in spans if len(at) * (edges[1] - edges[0]) > SHORTEST_EDGE]
        if not spans:
            return [], 0.0
        return [(float(edges[at[0]]), float(edges[at[-1] + 1])) for at in spans], float(np.clip(np.median(width[np.concatenate(spans)]), 0.014, 0.05))

    def along_edge(self, z: np.ndarray) -> np.ndarray:
        return np.any([(z > start) & (z < end) for start, end in self.edges], axis=0) if self.edges else np.zeros(len(z), bool)

    def striped(self, points: np.ndarray, coat: np.ndarray | None = None) -> np.ndarray:
        x, z = np.abs(points[:, 0]), points[:, 2]
        inner = x < self.lines.ridge(z) + 0.006
        out = np.zeros(len(points), bool)
        for region, bands, sweep in ((inner, self.bands[0], 0.0), (~inner, self.bands[1], 0.35)):
            for band in bands:
                out |= region & (np.abs(z - band + sweep * (x - self.lines.ridge(z))) < 0.03)
        out |= self.along_edge(z) & (np.abs(self.lines.lip(z) - x - EDGE_INSET - self.edge_width / 2) < self.edge_width / 2)
        return out & (points[:, 1] > self.lines.lip_top(z) - 0.012)

    def zones(self, points: np.ndarray, normals: np.ndarray) -> np.ndarray:
        lines, z = self.lines, points[:, 2]
        x, y = np.abs(points[:, 0]), points[:, 1]
        facing_up = normals[:, 1] > 0.8
        ridge = lines.deck_edges(z, lines.lip(z))[1]
        below = y < 0.5 * (lines.lip_top(z) + lines.sill_low(z))
        tower = ~below & (z < lines.bridge + 0.06) & (y > lines.shoulder_top(z) + 0.01)
        deck = ~below & facing_up & (tower | ((z >= lines.bridge) & (x < ridge)))
        shade = np.select([deck, tower, below], [DECK, TOWER, LOWER_HULL], 1.0)[:, None] * np.ones(3)
        keel = below & (y < lines.chine_low(z) + 0.004)
        shade[keel] = KEEL_PAINT * self.paint / self.tone
        return shade

    def coat(self, points: np.ndarray) -> np.ndarray:
        return np.full((len(points), 3), self.tone) * [0.985, 1.0, 1.02]

    def texels(self, points: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, None]:
        return np.where(self.striped(points)[:, None], self.paint, self.coat(points)).astype(np.float32), None


def unlikeness(built: np.ndarray, generated: np.ndarray, cell: float = 0.01) -> float:
    shares = []
    for across, along, sign in (([0, 2], 1, -1), ([0, 2], 1, 1), ([2, 1], 0, -1)):
        both = np.concatenate([built, generated])[..., across].reshape(-1, 2)
        lo = both.min(axis=0) - cell
        width, height = ((np.ptp(both, axis=0) + 3 * cell) / cell).astype(int)
        depth = [raster((t[..., across] - lo) / cell, sign * t[..., along], width, height)[1] for t in (built, generated)]
        seen = np.isfinite(depth[0]) | np.isfinite(depth[1])
        near = np.abs(np.nan_to_num(depth[0][seen], posinf=1e3) - np.nan_to_num(depth[1][seen], posinf=-1e3)) < FAR
        shares.append(1 - near.mean())
    return float(np.mean(shares))


class Frame(NamedTuple):
    lines: Lines
    engines: list
    intake: float
    main: Body
    quarters: list[Body]
    hull: Body


def framed(lines: Lines, engines: list) -> Frame:
    engines = seated_engines(lines, engines)
    intake = max((front for x, _, _, _, front, _ in engines if x), default=lines.stern + 0.4)
    tail = min(back for _, _, _, back, *_ in engines)
    lines = shaped_ends(lines, intake)
    quarters, main = stern_quarters(lines, engines), main_hull(lines, intake)
    return Frame(lines, engines, intake, main[0], quarters, joined(main + quarters + superstructure(lines, (lines.stern + tail) / 2) + belly_pod(lines) + fins(lines, engines)))


def dressed(frame: Frame, livery, length: float, hull_name: str, seed: int, report) -> trimesh.Scene:
    lines, engines, intake, main, quarters, hull = frame
    kit, lamps, taken = Kit(), Kit(), Taken()
    fit_trench(kit, lines, main, intake - 0.05, lines.bow - 0.13)
    fit_mouth(kit, lamps, lines, taken)
    fit_forecastle(kit, lamps, lines, taken)
    fit_stern(kit, lamps, quarters)
    fit_bridge(kit, lamps, lines, taken, livery.bands[0])
    fit_crew_ways(kit, lamps, lines, engines, taken, intake)
    fit_engines(kit, lines, engines, livery.paint, livery.tone * livery.fittings_shade)
    return fit_out(hull.points, hull.faces, hull.inside, engines, livery, length, hull_name, seed, report, kit, lamps, taken, MID)


def build_ship(scene: trimesh.Scene, seed: int = 0) -> trimesh.Scene:
    report = reporter()
    ship = read_ship(scene)
    extra = [name for name in scene.geometry if name != ship.hull_name and not name.startswith(("glass", "cockpit"))]
    if extra:
        raise ValueError(f"the ship has separate parts ({', '.join(extra)})")
    report(f"{len(ship.engines)} engines recognised")
    frame = framed(measured_lines(ship.vertices, ship.faces, ship.engines), ship.engines)
    lines, hull = frame.lines, frame.hull
    if any(abs(x - was) < 1e-6 and y - low > MOST_LIFT * r for x, y, *_ in frame.engines for was, low, r, *_ in ship.engines if was):
        raise ValueError("its engines sit too low for a hull built in code")
    barrels = Kit()
    for x, y, r, back, front, square in frame.engines:
        with barrels.at(frame_at(x, y, back)):
            build_nozzle(barrels, r, front - back, Kit(), square=square)
    barrel_points, barrel_faces, _, _ = barrels.mesh()
    built = np.concatenate([hull.points[hull.faces], barrel_points[barrel_faces]])
    if (np.ptp(built, axis=(0, 1)) < 0.9 * np.ptp(ship.vertices, axis=0)).any():
        raise ValueError("a wing, fin or another large part would be lost")
    unlike = unlikeness(built, ship.vertices[ship.faces])
    report(f"{unlike:.2f} of the surface is far from the generated ship")
    if not unlike < MOST_UNLIKE:
        raise ValueError(f"{unlike:.0%} of the hull is far from the generated ship")
    livery = Livery(ship.raw, lines, 0.22 + 0.75 * float(np.clip(np.median(luma(ship.raw.albedo)), 0.16, 0.6)))
    report(f"tone {livery.tone:.2f}, bridge at {lines.bridge:.2f}, {len(hull.faces)} faces built, stripes at {livery.bands}, along the edge at {livery.edges}, {livery.edge_width:.3f} wide")
    return dressed(frame, livery, ship.length, ship.hull_name, seed, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build a large ship in code from the measurements of a generated one")
    parser.add_argument("source")
    parser.add_argument("target")
    parser.add_argument("--seed", type=int, default=0)
    options = parser.parse_args()
    build_ship(trimesh.load(options.source, force="scene"), options.seed).export(options.target, extension_webp=True)
