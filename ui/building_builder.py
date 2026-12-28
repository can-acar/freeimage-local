import math
from contextlib import contextmanager
from typing import NamedTuple

import numpy as np
import trimesh
from numba import njit

from probe_builder import CORE, MATT, PLATES, SHADE, WORN, armour_facet, pitched
from ship_kit import GUNMETAL, LAMP, STEEL, Finish, Kit, build_antenna, build_hatch, corner_normals, frame_at
from ship_refit import PALE_HULL, lamp_mesh, painted_parts
from turret_builder import GREY, light_of, polygon, tinted, turned

CRYSTAL, REACTOR, COLUMN, SILO, LAB, RIG = range(6)
KINDS = "crystal refinery", "reactor", "synthesizer column", "storage silo", "research lab", "drilling rig"
RECIPE = {
    "kind": (int, 0, 5),
    "sides": (int, 4, 12),
    "step": (float, 0.04, 0.3),
    "wide": (float, 0.2, 0.95),
    "tall": (float, 0.6, 3.6),
    "foot": (float, 0.05, 0.6),
    "slim": (float, 0.15, 1.0),
    "level": (float, 0.1, 0.9),
    "around": (int, 0, 6),
    "side": (float, 0.1, 1.0),
    "body": "colour",
    "base": "colour",
}
SIZES = ("step", "wide", "tall", "foot", "slim", "level", "around", "side")
USUAL = {
    CRYSTAL: (0.14, 0.7, 2.0, 0.1, 0.42, 0.3, 0, 0.3),
    REACTOR: (0.08, 0.8, 1.6, 0.28, 0.88, 0.25, 4, 0.7),
    COLUMN: (0.1, 0.34, 2.6, 0.16, 0.62, 0.55, 3, 0.3),
    SILO: (0.1, 0.72, 1.9, 0.2, 0.2, 0.75, 0, 0.5),
    LAB: (0.1, 0.62, 1.8, 0.2, 0.9, 0.62, 0, 0.3),
    RIG: (0.12, 0.42, 2.5, 0.1, 0.72, 0.5, 4, 0.6),
}
PLATE, BARE = 0.34, 0.0
CAGE, CRYSTAL_FOOT, CRYSTAL_NECK = 0.9, 0.18, 0.76
CAP, DOME, CONE, NECK = 0.45, 0.88, 0.9, 0.42


class Tools(NamedTuple):
    kit: Kit
    glow: Kit
    lamps: Kit
    beacons: Kit
    clear: Kit
    random: np.random.Generator
    paint: Finish

    @contextmanager
    def moved(self, frame: np.ndarray):
        with self.kit.at(frame), self.glow.at(frame), self.lamps.at(frame), self.beacons.at(frame), self.clear.at(frame):
            yield


class Shape(NamedTuple):
    wide: float
    tall: float
    foot: float
    slim: float
    level: float
    around: int
    side: float


def place(degrees: float, reach: float, y: float) -> np.ndarray:
    return turned(degrees) @ frame_at(0, y, reach)


def upright(kit: Kit, profile, finish: Finish, segments: int = 32, **caps):
    kit.lathe(profile, finish, segments, "y", **caps)


def hoop(kit: Kit, radius: float, y: float, thick: float, finish: Finish, segments: int = 48, high: float = 1.0):
    a = np.linspace(0, 2 * math.pi, 9)
    upright(kit, np.stack([radius + thick * np.cos(a), y + high * thick * np.sin(a)], -1), finish, segments)


def bolts(kit: Kit, count: int, radius: float, y: float, size: float):
    for i in range(count):
        with kit.at(place(360 * i / count, radius, y)):
            upright(kit, [[size, 0], [size, 0.7 * size], [0.6 * size, size]], STEEL, 6, cap_end=True)


def bend(points: list, turns: float = 0.05) -> np.ndarray:
    points = np.asarray(points, float)
    path = [points[0]]
    for a, b, c in zip(points, points[1:], points[2:]):
        near, far = a - b, c - b
        cut = min(turns, 0.45 * np.linalg.norm(near), 0.45 * np.linalg.norm(far))
        p, q = b + near / np.linalg.norm(near) * cut, b + far / np.linalg.norm(far) * cut
        path += [(1 - t) ** 2 * p + 2 * t * (1 - t) * b + t * t * q for t in np.linspace(0, 1, 6)]
    return np.array(path + [points[-1]])


def pipe_run(kit: Kit, points: list, radius: float, finish: Finish = STEEL, turns: float = 0.06):
    kit.pipe(bend(points, turns), radius, finish, 10)
    for end, near in ((points[0], points[1]), (points[-1], points[-2])):
        end, along = np.array(end, float), np.subtract(near, end)
        along = along / np.linalg.norm(along)
        kit.pipe([end, end + 0.35 * radius * along, end + 0.7 * radius * along], 1.6 * radius, GUNMETAL, 12)


def truss(kit: Kit, low, high, width: float, bays: int, finish: Finish, taper: float = 1.0, bar: float = 0.12):
    low, high = np.asarray(low, float), np.asarray(high, float)
    along = (high - low) / np.linalg.norm(high - low)
    u = np.cross(along, [0, 1, 0] if abs(along[1]) < 0.9 else [0, 0, 1])
    u /= np.linalg.norm(u)
    v = np.cross(along, u)
    corner = lambda t, i: low + t * (high - low) + width / 2 * (1 + t * (taper - 1)) * ((1, 1, -1, -1)[i] * u + (1, -1, -1, 1)[i] * v)
    for i in range(4):
        kit.pipe([corner(0, i), corner(1, i)], bar * width, finish, 6)
        for k in range(bays):
            a, b = k / bays, (k + 1) / bays
            ends = (i, (i + 1) % 4) if k % 2 else ((i + 1) % 4, i)
            kit.pipe([corner(a, ends[0]), corner(b, ends[1])], 0.6 * bar * width, finish, 5)
            kit.pipe([corner(b, i), corner(b, (i + 1) % 4)], 0.5 * bar * width, finish, 5)


def railing(kit: Kit, radius: float, y: float, height: float = 0.07, gap: float = 0.13):
    count = max(8, round(2 * math.pi * radius / gap))
    for i in range(count):
        x, z = radius * math.sin(2 * math.pi * i / count), radius * math.cos(2 * math.pi * i / count)
        kit.pipe([[x, y, z], [x, y + height, z]], 0.0045, STEEL, 5)
    for share in (0.55, 1.0):
        hoop(kit, radius, y + share * height, 0.0045, STEEL, count)


def ladder(kit: Kit, low: float, high: float, reach: float):
    for x in (-0.028, 0.028):
        kit.pipe([[x, low, reach], [x, high, reach]], 0.006, STEEL, 5)
    for y in np.arange(low + 0.02, high, 0.035):
        kit.pipe([[-0.028, y, reach], [0.028, y, reach]], 0.0035, STEEL, 5)


def door(tools: Tools, y: float, reach: float, high: float = 0.17):
    kit, lamps = tools.kit, tools.lamps
    with kit.at(frame_at(0, y + high / 2, reach)):
        kit.block(0.62 * high + 0.03, high + 0.03, 0.05, GUNMETAL, 0.008)
        for x in (-1, 1):
            with kit.at(frame_at(x * 0.155 * high, 0, 0.02)):
                kit.block(0.29 * high, 0.92 * high, 0.02, PLATES[2], 0.004)
    lamps.pipe([[-0.25 * high, y + high + 0.03, reach + 0.024], [0.25 * high, y + high + 0.03, reach + 0.024]], 0.006, LAMP, 6)


def stairs(kit: Kit, bottom: float, top: float, reach: float, width: float = 0.16):
    count = max(2, round((top - bottom) / 0.03))
    for i in range(count):
        high = (top - bottom) * (i + 1) / count
        with kit.at(frame_at(0, bottom + high / 2, reach + 0.032 * (count - i - 0.5))):
            kit.block(width, high, 0.034, PLATES[2], 0.002)
    for x in (-0.5, 0.5):
        rail = [[x * width, bottom + 0.07, reach + 0.032 * count], [x * width, top + 0.07, reach]]
        kit.pipe(rail, 0.0045, STEEL, 5)
        for p in rail:
            kit.pipe([[p[0], p[1] - 0.07, p[2]], p], 0.0045, STEEL, 5)


def crate(kit: Kit, random: np.random.Generator, size: float, paint: Finish):
    long, high = size * random.uniform(0.9, 1.5), size * random.uniform(0.6, 0.9)
    with kit.at(frame_at(0, high / 2, 0)):
        kit.block(long, high, size, PLATES[random.integers(3)], 0.05 * size)
        with kit.at(frame_at(0, 0, 0.5 * size)):
            kit.block(0.7 * long, 0.55 * high, 0.04 * size, paint if random.random() < 0.35 else WORN, 0.02 * size)
        with kit.at(frame_at(0, 0.5 * high, 0)):
            build_hatch(kit, 0.5 * long, 0.5 * size)


def panelled(tools: Tools, rings: list, sides: int, painted: bool = False, turn: float = 0.0):
    corners = [np.array([[r * math.sin(a), y, r * math.cos(a)] for a in (np.arange(sides) + 0.5) * 2 * math.pi / sides + turn]) for r, y in rings]
    for bay, (low, high) in enumerate(zip(corners, corners[1:])):
        for i in range(sides):
            j = (i + 1) % sides
            armour_facet(tools.kit, tools.random, np.array([low[j], low[i], high[i], high[j]]), tools.paint, painted and (i + bay) % 3 == 0, PLATE, BARE)


def facets(radius: float) -> int:
    return 2 * max(6, round(math.pi * radius / 0.2))


def drum(tools: Tools, radius: float, low: float, high: float):
    kit, count = tools.kit, facets(radius)
    upright(kit, [[radius + 0.035, low], [radius + 0.035, low + 0.02], [radius + 0.02, low + 0.032], [radius - 0.012, low + 0.034]], GUNMETAL, count * 2)
    upright(kit, [[radius - 0.014, low], [radius - 0.014, high - 0.004]], CORE, count * 2)
    if high - low > 0.09:
        panelled(tools, [(radius, low + 0.034), (radius, high - 0.036)], count, True)
        for i in range(0, count, 2):
            with kit.at(place(360 * (i + 0.5) / count, radius + 0.004, (low + high) / 2)):
                kit.block(0.03, high - low - 0.05, 0.036, GUNMETAL, 0.006)
    upright(kit, [[radius - 0.01, high - 0.036], [radius + 0.03, high - 0.034], [radius + 0.03, high - 0.008], [radius + 0.02, high], [radius - 0.05, high]], PLATES[1], count * 2)
    bolts(kit, count, radius - 0.012, high, 0.009)


def lights(lamps: Kit, frames: Kit, count: int, radius: float, y: float, size: tuple[float, float], skip=()):
    for i in range(count):
        if i in skip:
            continue
        at = place(360 * i / count, radius, y)
        with frames.at(at):
            frames.block(size[0] + 0.022, size[1] + 0.022, 0.024, GUNMETAL, 0.006)
        with lamps.at(at):
            with lamps.at(frame_at(0, 0, 0.008)):
                lamps.block(*size, 0.02, LAMP, 0.004)


def build_platform(tools: Tools, sides: int, step: float, inner: float):
    kit, random = tools.kit, tools.random
    count = 24 if sides == 12 else sides
    kit.loft([polygon(count, 0.985, 0.0), polygon(count, 0.985, step - 0.012), polygon(count, 0.94, step)], CORE)
    kit.loft([polygon(count, 1.0, 0.0), polygon(count, 1.0, 0.018), polygon(count, 0.985, 0.028)], GUNMETAL)
    low, high, rim, hub = (polygon(count, r, y) for r, y in ((0.985, 0.028), (0.985, step - 0.014), (0.945, step), (min(inner, 0.85), step)))
    reach = 1 / math.cos(math.pi / count)
    for i in range(count):
        j, turn = (i + 1) % count, 360 / count
        if step > 0.075:
            armour_facet(kit, random, np.array([low[j], low[i], high[i], high[j]]), tools.paint, False, PLATE, BARE)
        armour_facet(kit, random, np.array([rim[j], rim[i], hub[i], hub[j]]), tools.paint, False, PLATE, BARE)
        kit.pipe([high[i], high[j]], 0.012, PLATES[2], 6)
        if count < 9 or i % 3 == 0:
            with kit.at(place(turn * (i + 0.5), 0.93 * reach, step)), tools.beacons.at(place(turn * (i + 0.5), 0.93 * reach, step)):
                upright(kit, [[0.028, 0], [0.028, 0.05], [0.018, 0.062], [0.018, 0.075]], GUNMETAL, 12, cap_end=True)
                upright(tools.beacons, [[0.013, 0.074], [0.013, 0.088], [0.006, 0.094]], LAMP, 10, cap_end=True)
        if i % (1 if count < 9 else 3) == 0 and step > 0.06:
            half = min(0.2, 0.55 * math.tan(math.pi / count))
            with tools.glow.at(turned(turn * (i + 1))):
                tools.glow.pipe([[-half, 0.55 * step, 1.0], [half, 0.55 * step, 1.0]], 0.007, LAMP, 6)


def clear_spots(shape: Shape) -> list[float]:
    taken = [360 * (i + 0.5) / shape.around for i in range(shape.around)]
    return [a for a in np.arange(20, 341, 20.0) if all(abs((a - b + 180) % 360 - 180) > 26 for b in taken)]


def build_yard(tools: Tools, shape: Shape, step: float, inner: float):
    kit, random, room = tools.kit, tools.random, 0.93 - inner
    if room < 0.12:
        return
    top, spots = step + 0.014, clear_spots(shape)
    random.shuffle(spots)
    size = min(0.13, 0.45 * room)
    for k, angle in enumerate(spots[:7]):
        with kit.at(place(angle, inner + room * 0.55, top)), kit.at(frame_at(0, 0, 0, yaw=random.choice([0.0, 0.4, -0.3]))):
            if k % 3 < 2:
                crate(kit, random, size * random.uniform(0.7, 1.0), tools.paint)
                continue
            for x in (-0.3, 0.3):
                with kit.at(frame_at(x * size, 0, 0)):
                    upright(kit, [[0.2 * size, 0], [0.2 * size, 0.7 * size], [0.12 * size, 0.78 * size]], tools.paint if x > 0 else STEEL, 14, cap_end=True)
    for angle in spots[7:10]:
        with kit.at(turned(angle)):
            pipe_run(kit, [[0, top + 0.12, inner - 0.02], [0, top + 0.12, inner + 0.35 * room], [0, top - 0.01, inner + 0.35 * room]], 0.018)


@njit(cache=True)
def side_reach(kind: int, wide: float) -> tuple[float, float]:
    radius = 0.06 if kind == RIG else min(max(0.42 * (1 - wide), 0.07), 0.17)
    return max(wide + radius + 0.06, 0.93 - radius), radius


def build_pylon(tools: Tools, radius: float, high: float):
    kit, glow, r = tools.kit, tools.glow, radius
    upright(kit, [[1.5 * r, 0], [1.5 * r, 0.035], [1.25 * r, 0.05], [1.25 * r, 0.09], [r, 0.12]], PLATES[1], 24, cap_start=True)
    bolts(kit, 8, 1.38 * r, 0.035, 0.1 * r)
    upright(kit, [[0.72 * r, 0.1], [0.72 * r, high - 0.05]], CORE, 20)
    rows = max(4, round((high - 0.2) / 0.045))
    for i in range(rows):
        y = 0.13 + (high - 0.23) * (i + 0.5) / rows
        upright(kit, [[0.7 * r, y - 0.013], [r, y - 0.011], [r, y + 0.011], [0.7 * r, y + 0.013]], PLATES[i % 4 == 0], 20)
    for i in range(4):
        with kit.at(turned(45 + 90 * i)), glow.at(turned(90 * i)):
            with kit.at(frame_at(0, high / 2 + 0.01, r)):
                kit.block(0.34 * r, high - 0.16, 0.2 * r, PLATES[2], 0.04 * r)
            glow.pipe([[0, 0.16, 0.95 * r], [0, high - 0.12, 0.95 * r]], 0.09 * r, LAMP, 6)
    upright(kit, [[0.9 * r, high - 0.08], [1.18 * r, high - 0.07], [1.18 * r, high - 0.025], [0.95 * r, high], [0.4 * r, high], [0.4 * r, high + 0.03]], PLATES[1], 24, cap_end=True)


def build_tank(tools: Tools, radius: float, high: float):
    kit, r = tools.kit, radius
    foot, dome = 0.16 * high, 0.45 * r
    upright(kit, [[0.3 * r, foot - 0.2 * r], [0.8 * r, foot - 0.08 * r], [r, foot + 0.1 * r], [r, high - dome]], PLATES[2], 32, cap_start=True)
    upright(kit, [[r * math.cos(a), high - dome + dome * math.sin(a)] for a in np.linspace(0, 1.45, 8)], PLATES[0], 32, cap_end=True)
    for share in (0.12, 0.5, 0.88):
        hoop(kit, 1.01 * r, foot + 0.1 * r + share * (high - dome - foot - 0.1 * r), 0.045 * r, GUNMETAL, 32)
    middle = (foot + high - dome) / 2
    upright(kit, [[1.012 * r, middle + 0.16 * r], [1.012 * r, middle + 0.36 * r]], tools.paint, 32)
    for i in range(4):
        a = math.radians(45 + 90 * i)
        x, z = 0.88 * r * math.sin(a), 0.88 * r * math.cos(a)
        kit.pipe([[x, 0, z], [x, foot + 0.15 * r, z]], 0.09 * r, GUNMETAL, 8)
        with kit.at(frame_at(x, 0.012, z)):
            kit.block(0.34 * r, 0.024, 0.34 * r, GUNMETAL, 0.004)
    upright(kit, [[0.22 * r, high - 0.03], [0.22 * r, high + 0.03], [0.14 * r, high + 0.045]], STEEL, 14, cap_end=True)
    with kit.at(turned(180)):
        ladder(kit, 0.0, high - dome, 1.12 * r)


def build_pod(tools: Tools, radius: float, high: float):
    r, wall = radius, max(0.35 * high, 0.05)
    drum(tools, r, 0.0, wall)
    upright(tools.kit, [[0.95 * r * math.cos(a), wall + (high - wall) * math.sin(a)] for a in np.linspace(0, 1.4, 10)], PLATES[2], 32, cap_end=True)
    hoop(tools.kit, 0.96 * r, wall + 0.006, 0.012, GUNMETAL, 32)
    lights(tools.glow, tools.kit, 8, 0.93 * r, wall + 0.3 * (high - wall), (0.045, 0.03))


def build_shard(tools: Tools, radius: float, high: float):
    r = 0.62 * radius
    upright(tools.kit, [[1.4 * r, 0], [1.4 * r, 0.03], [1.1 * r, 0.05], [0.7 * r, 0.05]], PLATES[1], 24, cap_start=True)
    hoop(tools.glow, 1.12 * r, 0.05, 0.008, LAMP, 24)
    crystal(tools, 0.72 * r, 0.03, high)


def build_sides(tools: Tools, kind: int, shape: Shape, step: float):
    kit, (reach, radius) = tools.kit, side_reach(kind, shape.wide)
    high = max(shape.side * shape.tall, 0.18)
    build = {CRYSTAL: build_shard, REACTOR: build_pylon, LAB: build_pod, RIG: build_post}.get(kind, build_tank)
    for i in range(shape.around):
        turn = 360 * (i + 0.5) / shape.around
        with tools.moved(place(turn, reach, step + 0.012)):
            if reach + 1.5 * radius > 0.97:
                with kit.at(frame_at(0, -(step + 0.012) / 2, 0)):
                    kit.block(3.4 * radius, step + 0.012, 3.4 * radius, PLATES[1], 0.02)
            build(tools, radius, high)
        y, near, far = step + min(0.6 * shape.foot * shape.tall, 0.6 * high) + 0.03, shape.wide - 0.03, reach - 0.95 * radius
        with kit.at(turned(turn)):
            if kind == RIG:
                truss(kit, [0, step + 0.1, near], [0, step + 0.1, far], 0.1, 5, PLATES[2])
            elif kind != CRYSTAL:
                pipe_run(kit, [[0, y, far], [0, y, (near + far) / 2], [0, y, near]], 0.2 * radius)


def crystal(tools: Tools, radius: float, low: float, high: float):
    long = high - low
    turn = tools.random.uniform(0, math.pi)
    ring = lambda r, y, lean=0.0: np.array([[r * w * math.sin(a), y + lean * long * math.sin(3 * a), r * w * math.cos(a)] for a, w in zip(np.arange(8) * math.pi / 4 + turn, (1, 0.9) * 4)])
    levels = (0.3, 0.0, 0.0), (1.0, CRYSTAL_FOOT, 0.015), (0.96, CRYSTAL_NECK, 0.03), (0.03, 1.0, 0.0)
    tools.clear.loft([ring(radius * r, low + long * y, lean) for r, y, lean in levels], LAMP)
    tools.glow.loft([ring(0.3 * radius * r, low + long * (0.08 + 0.7 * y)) for r, y, _ in levels], LAMP)


def build_crystal(tools: Tools, shape: Shape):
    kit, wide, foot = tools.kit, shape.wide, shape.foot * shape.tall
    out = CAGE * wide
    drum(tools, out, 0.0, foot)
    upright(kit, [[out - 0.05, foot - 0.002], [0.7 * out, foot - 0.002], [0.7 * out, foot + 0.016], [0.64 * out, foot + 0.024], [0.4 * out, foot + 0.024], [0.38 * out, foot + 0.05], [0.3 * out, foot + 0.05]], PLATES[0], 48, cap_end=True)
    for r in (0.82, 0.52):
        hoop(tools.glow, r * out, foot + (0.004 if r > 0.7 else 0.026), 0.011, LAMP, 64)
    ring = foot + shape.level * (shape.tall - foot)
    upright(kit, [[wide - 0.045, ring - 0.035], [wide + 0.0, ring - 0.04], [wide + 0.012, ring - 0.025], [wide + 0.012, ring + 0.025], [wide, ring + 0.04], [wide - 0.045, ring + 0.035], [wide - 0.045, ring - 0.035]], PLATES[2], 72)
    hoop(tools.glow, wide - 0.046, ring, 0.008, LAMP, 72)
    count = 2 * max(4, round(math.pi * wide / 0.4))
    for i in range(count):
        with kit.at(turned(360 * (i + 0.5) / count)):
            kit.pipe([[0, foot - 0.02, out + 0.012], [0, ring, wide - 0.012]], 0.017, PLATES[2], 8)
            for y, z in ((foot - 0.01, out + 0.014), (ring, wide + 0.006)):
                with kit.at(frame_at(0, y, z)):
                    kit.block(0.055, 0.05, 0.05, GUNMETAL, 0.01)
    crystal(tools, shape.slim * wide, foot + 0.05, shape.tall)


def dome(radius: float, low: float, high: float, stop: float = 0.0, count: int = 14) -> list:
    return [[radius * math.cos(a), low + (high - low) * math.sin(a)] for a in np.linspace(0, math.acos(stop), count)]


def build_plasma(tools: Tools, radius: float, y: float, seed_turn: float):
    a = np.linspace(0, 2 * math.pi, 13)
    upright(tools.glow, np.stack([radius + 0.05 * np.cos(a), y + 0.04 * np.sin(a)], -1), LAMP, 56)
    for k in range(5):
        t = np.linspace(0, 1.6 * math.pi, 40)
        r, turn = radius * (0.25 + 0.17 * k) + 0.03 * np.sin(5 * t + k), seed_turn + 1.3 * k
        tools.glow.pipe(np.stack([r * np.sin(t + turn), y + 0.04 * np.cos(3 * t + k), r * np.cos(t + turn)], -1), 0.007, LAMP, 5)


def build_reactor(tools: Tools, shape: Shape):
    kit, wide, foot = tools.kit, shape.wide, shape.foot * shape.tall
    drum(tools, wide, 0.0, foot)
    r, top = shape.slim * wide - 0.02, foot + DOME * (shape.tall - foot)
    upright(kit, [[wide - 0.04, foot], [r + 0.03, foot], [r + 0.03, foot + 0.03], [r - 0.01, foot + 0.034], [r - 0.03, foot + 0.01], [0.35 * r, foot + 0.01], [0.3 * r, foot + 0.05]], PLATES[0], 56, cap_end=True)
    upright(tools.clear, dome(r, foot + 0.03, top, CAP - 0.02), LAMP, 64)
    for i in range(8):
        path = [[0, y, z + 0.004] for z, y in dome(r, foot + 0.03, top, CAP)]
        with kit.at(turned(45 * i + 22.5)):
            kit.pipe(path, 0.009, STEEL, 6)
    plasma = foot + max(shape.level, 0.12) * (top - foot)
    build_plasma(tools, 0.62 * r, plasma, tools.random.uniform(0, 6))
    upright(kit, [[0.2 * r, foot + 0.03], [0.16 * r, foot + 0.08], [0.13 * r, plasma]], STEEL, 28)
    upright(tools.glow, [[0.12 * r, plasma - 0.02], [0.17 * r, plasma + 0.03], [0.17 * r, plasma + 0.08], [0.07 * r, plasma + 0.13]], LAMP, 24, cap_end=True)
    crown, lid = CAP * r, foot + 0.03 + (top - foot - 0.03) * math.sin(math.acos(CAP))
    upright(kit, [[crown - 0.03, lid - 0.02], [crown + 0.025, lid - 0.012], [crown + 0.025, lid + 0.02], [crown, lid + 0.03], [0.6 * crown, top], [0.42 * crown, top + 0.006]], PLATES[1], 48, cap_end=True)
    bolts(kit, 20, crown + 0.004, lid + 0.027, 0.008)
    stack = 0.3 * crown
    upright(kit, [[stack, top - 0.01], [stack, 0.45 * top + 0.55 * shape.tall], [1.35 * stack, 0.4 * top + 0.6 * shape.tall], [1.35 * stack, shape.tall - 0.015], [1.15 * stack, shape.tall], [0.7 * stack, shape.tall]], PLATES[2], 24, cap_end=True)
    hoop(tools.glow, 1.01 * stack, 0.7 * top + 0.3 * shape.tall, 0.009, LAMP, 24)
    ports = max(4, 2 * round(math.pi * wide / 1.0))
    if foot > 0.16:
        for i in range(ports):
            with kit.at(place(360 * i / ports + 14, wide, 0.5 * foot)), tools.glow.at(place(360 * i / ports + 14, wide, 0.5 * foot)):
                size = min(0.3 * foot, 0.09)
                kit.lathe([[1.3 * size, -0.02], [1.3 * size, 0.025], [size, 0.035], [size, 0.08], [1.18 * size, 0.085], [1.18 * size, 0.105], [0.75 * size, 0.105], [0.7 * size, 0.03]], PLATES[1], 24)
                tools.glow.lathe([[0.72 * size, 0.04], [0.1 * size, 0.045]], LAMP, 20, cap_end=True)


def build_column(tools: Tools, shape: Shape):
    kit, wide, foot, tall = tools.kit, shape.wide, shape.foot * shape.tall, shape.tall
    drum(tools, wide, 0.0, 0.55 * foot)
    r = shape.slim * wide
    upright(kit, [[wide - 0.05, 0.55 * foot], [1.12 * r, 0.62 * foot], [1.12 * r, foot - 0.03], [1.2 * r, foot - 0.025], [1.2 * r, foot], [0.9 * r, foot]], PLATES[0], 40, cap_end=True)
    bolts(kit, 16, 1.15 * r, foot, 0.007)
    top = foot + DOME * (tall - foot)
    upright(tools.clear, [[r, foot - 0.005], [r, top]], LAMP, 48)
    kit.pipe([[0, foot, 0], [0, top, 0]], 0.1 * r, STEEL, 10)
    t = np.linspace(0, 1, 160)
    turns = 2 * math.pi * max(3, round((top - foot) / (2.6 * r)))
    for side in (0, math.pi):
        tools.glow.pipe(np.stack([0.55 * r * np.sin(turns * t + side), foot + 0.03 + (top - foot - 0.06) * t, 0.55 * r * np.cos(turns * t + side)], -1), 0.07 * r, LAMP, 7)
    for y in (foot + 0.02, top - 0.02):
        upright(tools.glow, [[0.86 * r, y - 0.012], [0.86 * r, y + 0.012], [0.2 * r, y + 0.012]], LAMP, 40)
    gallery = foot + shape.level * (top - foot)
    upright(kit, [[1.02 * r, gallery - 0.03], [1.14 * r, gallery - 0.025], [1.5 * r + 0.03, gallery - 0.01], [1.5 * r + 0.03, gallery + 0.006], [1.0 * r, gallery + 0.006]], PLATES[1], 40)
    railing(kit, 1.5 * r + 0.02, gallery)
    for share in (0.2, 0.4, 0.6, 0.8):
        y = foot + share * (top - foot)
        if abs(y - gallery) > 0.08:
            hoop(kit, 1.03 * r, y, 0.016, GUNMETAL, 40)
    upright(kit, [[r - 0.01, top - 0.01], [1.22 * r, top], [1.22 * r, top + 0.03], [1.08 * r, top + 0.04], *([1.08 * r * math.cos(a), top + 0.04 + 0.55 * (tall - top - 0.04) * math.sin(a)] for a in np.linspace(0.1, 1.15, 7))], PLATES[2], 40, cap_end=True)
    upright(kit, [[0.4 * r, top + 0.05], [0.4 * r, tall - 0.02], [0.32 * r, tall]], PLATES[1], 24, cap_end=True)
    railing(kit, 1.17 * r, top + 0.03, 0.06, 0.09)
    for angle, share in ((25, 0.5), (150, 0.0), (265, 0.25)):
        with kit.at(turned(angle)):
            out = 1.42 * r + 0.03
            pipe_run(kit, [[0, top + 0.02 - share * (top - foot), 1.0 * r], [0, top + 0.02 - share * (top - foot), out + 0.02], [0, 0.4 * foot, out + 0.02], [0, 0.4 * foot, min(0.8 * r, 0.9 * wide)]], 0.02 if share else 0.026)
    with kit.at(turned(205)):
        ladder(kit, foot, gallery, 1.13 * r)


def build_silo(tools: Tools, shape: Shape):
    kit, wide, tall, foot = tools.kit, shape.wide, shape.tall, shape.foot * shape.tall
    eave, count = foot + shape.level * (tall - foot), facets(wide)
    vent, crown = max(shape.slim * wide, 0.05), foot + CONE * (tall - foot)
    upright(kit, [[wide - 0.012, foot], [wide - 0.012, eave]], CORE, 2 * count)
    rows = max(1, round((eave - foot) / 0.3))
    levels = np.linspace(foot, eave, rows + 1)
    panelled(tools, [(wide, y) for y in levels], count, True)
    for y in levels:
        hoop(kit, wide + 0.012, y, 0.017, GUNMETAL, 2 * count)
    upright(kit, [[0.16 * wide, 0.3 * foot], [0.2 * wide, 0.4 * foot], [wide, foot + 0.004]], PLATES[1], 48, cap_start=True)
    upright(kit, [[0.12 * wide, 0.02], [0.12 * wide, 0.32 * foot]], GUNMETAL, 24)
    upright(kit, [[wide + 0.03, eave], [wide + 0.03, eave + 0.016], [vent + 0.02, crown]], CORE, 2 * count, cap_end=True)
    panelled(tools, [(wide + 0.02, eave + 0.014), (vent + 0.03, crown)], count // 2 * 2, False)
    for i in range(4):
        with kit.at(turned(90 * i + 45)):
            low, high = np.array([0, eave + 0.03, wide + 0.02]), np.array([0, crown + 0.02, vent + 0.03])
            slope = math.degrees(math.atan2(high[1] - low[1], low[2] - high[2]))
            with kit.at(pitched(0, *((low + high) / 2)[1:], slope)):
                kit.block(0.075, 0.02, np.linalg.norm(high - low), tools.paint, 0.004)
            with kit.at(frame_at(0, (foot + eave) / 2 + 0.08 * (eave - foot), wide + 0.016)):
                kit.block(0.075, 0.84 * (eave - foot), 0.014, tools.paint, 0.003)
    upright(kit, [[vent + 0.07, crown - 0.01], [vent + 0.07, crown + 0.012], [vent, crown + 0.014], [vent, tall - 0.03], [vent + 0.018, tall - 0.028], [vent + 0.018, tall - 0.012], [0.8 * vent, tall]], PLATES[1], 32, cap_end=True)
    railing(kit, vent + 0.065, crown + 0.012, 0.06, 0.08)
    lights(tools.glow, kit, 6, vent, (crown + tall) / 2, (0.05, 0.02))
    if foot > 0.08:
        legs = 2 * max(3, round(math.pi * wide / 0.8))
        spot = lambda i, y: np.array([0.95 * wide * math.sin(2 * math.pi * i / legs), y, 0.95 * wide * math.cos(2 * math.pi * i / legs)])
        for i in range(legs):
            with kit.at(place(360 * i / legs, 0.95 * wide, (foot + 0.06) / 2)):
                kit.block(0.065, foot + 0.06, 0.065, PLATES[0], 0.008)
            with kit.at(place(360 * i / legs, 0.95 * wide, 0.02)):
                kit.block(0.13, 0.04, 0.13, GUNMETAL, 0.01)
            for a, b in ((0.05, foot - 0.02), (foot - 0.02, 0.05)):
                kit.pipe([spot(i, a), spot(i + 1, b)], 0.009, STEEL, 6)
    with kit.at(turned(18)):
        ladder(kit, 0.0, eave + 0.06, wide + 0.06)
        with kit.at(frame_at(0, eave - 0.32 * (eave - foot), wide + 0.03)):
            kit.block(0.2, 0.02, 0.12, GUNMETAL, 0.004)
    lights(tools.lamps, kit, 4, wide + 0.012, foot + 0.14, (0.07, 0.03))


def build_lab(tools: Tools, shape: Shape):
    kit, wide, tall, foot = tools.kit, shape.wide, shape.tall, shape.foot * shape.tall
    top, r = foot + shape.level * (tall - foot), shape.slim * wide
    drum(tools, r, 0.0, foot)
    band = foot + 0.26 * (top - foot)
    upright(kit, [[r - 0.03, foot - 0.02], [wide + 0.012, foot + 0.004], [wide + 0.012, foot + 0.03], [wide - 0.012, foot + 0.034], [wide - 0.012, band], [wide + 0.012, band + 0.004], [wide + 0.012, band + 0.03], [0.9 * wide, band + 0.036]], PLATES[1], 64)
    count = 2 * max(5, round(math.pi * wide / 0.26))
    lights(tools.glow, kit, count, wide - 0.006, (foot + 0.034 + band) / 2, (1.35 * math.pi * wide / count, max(0.6 * (band - foot - 0.034), 0.03)))
    shell = [(r_, y) for r_, y in dome(wide - 0.014, band + 0.03, top, 0.24, 6)]
    upright(kit, [[a - 0.012, b - 0.004] for a, b in dome(wide - 0.014, band + 0.03, top, 0.1, 14)], CORE, 64, cap_end=True)
    panelled(tools, shell, count, False)
    hub = 0.26 * wide
    crown = band + 0.03 + (top - band - 0.03) * math.sin(math.acos(0.26))
    upright(kit, [[hub + 0.03, crown - 0.02], [hub + 0.03, crown + 0.02], [hub, crown + 0.03], [0.6 * hub, top + 0.01], [0.6 * hub, top + 0.05], [0.4 * hub, top + 0.06]], PLATES[1], 32, cap_end=True)
    mast = tall - top - 0.05
    if mast > 0.06:
        upright(kit, [[0.03, top + 0.05], [0.028, top + 0.05 + 0.5 * mast], [0.016, top + 0.05 + 0.52 * mast], [0.012, tall - 0.03]], STEEL, 14, cap_end=True)
        upright(tools.beacons, [[0.024 * math.sin(a), tall - 0.024 - 0.024 * math.cos(a)] for a in np.linspace(0.1, 3.0, 8)], LAMP, 14)
        with kit.at(place(140, 0.5 * wide, band + 0.03 + (top - band) * 0.86)):
            build_antenna(kit, min(0.6 * mast, 0.4))
    if foot > 0.14:
        door(tools, 0.02, r + 0.012, min(0.75 * foot, 0.19))
        lights(tools.glow, kit, 10, r + 0.004, 0.55 * foot, (0.1, 0.035), (0,))


def build_post(tools: Tools, radius: float, high: float):
    kit, width = tools.kit, 1.3 * radius
    with kit.at(frame_at(0, 0.03, 0)):
        kit.block(2.2 * width, 0.06, 2.2 * width, PLATES[0], 0.012)
        bolts(kit, 6, 0.85 * width, 0.03, 0.01)
    truss(kit, [0, 0.05, 0], [0, high - 0.05, 0], width, max(4, round(high / (1.4 * width))), PLATES[2], 0.75)
    with kit.at(frame_at(0, high - 0.03, 0)):
        kit.block(1.25 * width, 0.06, 1.25 * width, tools.paint, 0.01)
    with kit.at(frame_at(0, high + 0.012, 0, yaw=math.pi / 2)):
        kit.lathe([[0.012, -0.01], [0.042, -0.012], [0.032, 0.0], [0.042, 0.012], [0.012, 0.01]], STEEL, 18)
    with tools.beacons.at(frame_at(0.4 * width, high, 0.4 * width)):
        upright(tools.beacons, [[0.01, -0.002], [0.01, 0.014], [0.004, 0.02]], LAMP, 10, cap_end=True)


def build_rig(tools: Tools, shape: Shape):
    kit, glow, wide, tall, foot = tools.kit, tools.glow, shape.wide, shape.tall, shape.foot * shape.tall
    crown, low = CONE * tall, shape.slim * wide
    narrow, width, pit = NECK * low, 0.16 * low + 0.02, 0.62 * low
    drum(tools, wide, 0.0, foot)
    upright(kit, [[wide - 0.04, foot - 0.002], [pit + 0.06, foot - 0.002], [pit + 0.05, foot + 0.03], [pit, foot + 0.03], [pit - 0.02, foot - 0.02]], PLATES[0], 48)
    upright(glow, [[pit - 0.01, foot - 0.012], [0.03, foot + 0.004]], LAMP, 40, cap_end=True)
    railing(kit, wide - 0.012, foot, 0.08)
    reach = lambda y: low + (narrow - low) * (y - foot) / (crown - foot)
    at = lambda i, y: np.array([reach(y) * math.sin(math.pi / 4 + i * math.pi / 2), y, reach(y) * math.cos(math.pi / 4 + i * math.pi / 2)])
    middle = foot + shape.level * (crown - foot)
    floors = np.linspace(foot + 0.02, crown, max(4, round((crown - foot) / 0.24)) + 1)
    for i in range(4):
        j = (i + 1) % 4
        with kit.at(place(45 + 90 * i, reach(foot), foot + 0.02)):
            kit.block(1.9 * width, 0.05, 1.9 * width, GUNMETAL, 0.01)
        kit.pipe([at(i, foot), at(i, crown)], 0.2 * width, PLATES[2], 8)
        truss(kit, at(i, foot), at(i, crown), 0.8 * width, len(floors) * 2, PLATES[2], 0.8)
        for a, b in zip(floors, floors[1:]):
            kit.pipe([at(i, b), at(j, b)], 0.16 * width, PLATES[0], 6)
            kit.pipe([at(i, a), at(j, b)], 0.11 * width, STEEL, 6)
            kit.pipe([at(j, a), at(i, b)], 0.11 * width, STEEL, 6)
    for y, out, tone in ((middle, 1.02 * reach(middle) + 0.05, PLATES[1]), (crown, narrow + 0.1, tools.paint)):
        upright(kit, [[0.05, y - 0.012], [out, y - 0.012], [out, y + 0.014], [0.05, y + 0.014]], tone, 40)
        railing(kit, out - 0.01, y + 0.012, 0.07, 0.09)
    head = tall - crown
    with kit.at(frame_at(0, crown + 0.3 * head, 0)):
        kit.block(1.1 * narrow + 0.02, 0.6 * head, 0.9 * narrow + 0.02, tools.paint, 0.01)
    for x in (-0.4, 0, 0.4):
        with kit.at(frame_at(x * narrow, tall - 0.36 * head, 0, yaw=math.pi / 2)):
            wheel = 0.36 * head
            kit.lathe([[0.3 * wheel, -0.012], [wheel, -0.014], [0.8 * wheel, 0], [wheel, 0.014], [0.3 * wheel, 0.012]], STEEL, 24)
    shaft = 0.09 * low + 0.008
    upright(kit, [[shaft, foot], [shaft, crown]], STEEL, 18)
    high = foot + 0.8 * (middle - foot)
    t = np.linspace(0, 1, 110)
    turns, screw = 2 * math.pi * max(3, round((high - foot) / 0.12)), 0.62 * pit * (0.35 + 0.65 * np.minimum(1, 4 * t))
    fin = lambda q, r, h: [[k * math.sin(q), h + d, k * math.cos(q)] for k, d in ((0.9 * shaft, -0.014), (r, -0.005), (r, 0.005), (0.9 * shaft, 0.014))]
    kit.loft([fin(turns * q, r, foot + q * (high - foot)) for q, r in zip(t, screw)], STEEL)
    motor = 0.45 * reach(high) + 0.02
    upright(kit, [[1.2 * shaft, high], [motor, high + 0.02], [motor, high + 0.13], [0.7 * motor, high + 0.16], [shaft, high + 0.16]], tools.paint, 24)
    hoop(glow, motor + 0.003, high + 0.075, 0.011, LAMP, 32)
    with kit.at(turned(180)):
        out = lambda y: reach(y) / math.sqrt(2) + 0.045
        for x in (-0.024, 0.024):
            kit.pipe([[x, foot, out(foot)], [x, crown, out(crown)]], 0.006, STEEL, 5)
        for y in np.arange(foot, crown, 0.036):
            kit.pipe([[-0.024, y, out(y)], [0.024, y, out(y)]], 0.0035, STEEL, 5)
    for i in range(3):
        silo = min(0.2 * wide, 0.1)
        with tools.moved(place(75 + 120 * i, wide - silo - 0.05, foot)):
            build_tank(tools, silo, 0.17 + 0.5 * silo)


BUILDERS = {CRYSTAL: build_crystal, REACTOR: build_reactor, COLUMN: build_column, SILO: build_silo, LAB: build_lab, RIG: build_rig}


def inner_edge(kind: int, shape: Shape) -> float:
    return {CRYSTAL: CAGE * shape.wide, LAB: shape.slim * shape.wide}.get(kind, shape.wide) + 0.05


def clear_mesh(kit: Kit, paint: tuple[int, int, int], alpha: float, tint: float, shine: float, facet_tones: np.random.Generator | None = None) -> trimesh.Trimesh:
    vertices, faces, _, _ = kit.mesh()
    light = np.array(light_of(paint))
    part = trimesh.Trimesh(vertices[faces].reshape(-1, 3), np.arange(faces.size).reshape(-1, 3), vertex_normals=corner_normals(vertices, faces, 25), process=False)
    material = trimesh.visual.material.PBRMaterial(
        baseColorFactor=[*(255 * (0.03 + tint * light)).astype(int).tolist(), round(255 * alpha)],
        metallicFactor=0.0, roughnessFactor=0.06, emissiveFactor=(shine * light).tolist(), alphaMode="BLEND", doubleSided=True,
    )
    part.visual = trimesh.visual.TextureVisuals(uv=np.zeros((len(part.vertices), 2)), material=material)
    if facet_tones:
        _, facet = np.unique(part.face_normals.round(2), axis=0, return_inverse=True)
        tones = facet_tones.uniform(90, 255, facet.max() + 1)[np.repeat(facet.reshape(-1), 3)]
        part.visual.vertex_attributes["color"] = np.stack([tones, tones, tones, np.full(len(tones), 255)], -1).astype(np.uint8)
    return part


def under_key_light(tone: tuple[int, int, int]) -> tuple[int, ...]:
    return tuple(round(c * float(np.interp(max(tone), (70, 170), (1.0, 0.78)))) for c in tone)


def build_building(
    seed: int = 0,
    paint: tuple[int, int, int] = (40, 220, 210),
    kind: int = CRYSTAL,
    sides: int = 8,
    step: float = USUAL[CRYSTAL][0],
    wide: float = USUAL[CRYSTAL][1],
    tall: float = USUAL[CRYSTAL][2],
    foot: float = USUAL[CRYSTAL][3],
    slim: float = USUAL[CRYSTAL][4],
    level: float = USUAL[CRYSTAL][5],
    around: int = USUAL[CRYSTAL][6],
    side: float = USUAL[CRYSTAL][7],
    body: tuple[int, int, int] = GREY,
    base: tuple[int, int, int] = GREY,
) -> trimesh.Scene:
    tools = Tools(Kit(), Kit(), Kit(), Kit(), Kit(), np.random.default_rng(seed), Finish(paint, *MATT))
    kit, shape = tools.kit, Shape(wide, tall, foot, slim, level, around, side)
    inner = inner_edge(kind, shape)
    build_platform(tools, sides, step, 0.2 if kind == SILO else inner - 0.12)
    stairs(kit, 0.0, step, 1.0)
    ground = len(kit.finishes)
    build_yard(tools, shape, step, max(inner, wide))
    build_sides(tools, kind, shape, step)
    with tools.moved(frame_at(0, step, 0)):
        BUILDERS[kind](tools, shape)
    tinted(kit, 0, ground, under_key_light(base))
    tinted(kit, ground, None, under_key_light(body))
    points, faces, _, _ = kit.mesh()
    out = trimesh.Scene()
    parts = painted_parts(kit, points[faces], "building", SHADE * PALE_HULL)
    for name, lit, colour in (("beacons", tools.beacons, (0.9, 0.12, 0.08)), ("windows", tools.lamps, (1.0, 0.72, 0.4)), ("plasma", tools.glow, light_of(paint))):
        if lit.points:
            parts.append((name, lamp_mesh(lit, colour)))
    if tools.clear.points:
        parts.append(("glass", clear_mesh(tools.clear, paint, 0.6, 0.5, 0.12, tools.random) if kind == CRYSTAL else clear_mesh(tools.clear, paint, 0.42, 0.6, 0.05)))
    for name, part in parts:
        out.add_geometry(part, geom_name=name, node_name=name)
    return out
