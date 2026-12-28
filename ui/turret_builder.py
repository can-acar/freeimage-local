import argparse
import math
from typing import NamedTuple

import numpy as np
import trimesh

from probe_builder import CORE, LENS, MATT, MIRROR, PLATES, SHADE, WORN, armour_facet, armoured_hull, pitched
from ship_kit import GUNMETAL, LAMP, STEEL, Finish, Kit, build_antenna, build_hatch, frame_at
from ship_refit import PALE_HULL, lamp_mesh, painted_parts

FOOT, SKIRT, SHOULDER, DECK = (0.56, 0.0), (0.56, 0.12), (0.53, 0.145), (0.31, 0.225)
HEAD = np.array([[-0.27, 0.13, 0.09], [-0.18, 0.2, 0.125], [0.05, 0.215, 0.135], [0.17, 0.17, 0.1]])
GUNS_AT, CHEEK, FLOOR = 0.5, 0.222, 0.295
LAYOUTS = {
    1: (0.088, [(0.0, 0.0)]),
    2: (0.07, [(-0.135, 0.0), (0.135, 0.0)]),
    3: (0.058, [(-0.14, -0.035), (0.14, -0.035), (0.0, 0.08)]),
    4: (0.052, [(-0.13, -0.072), (0.13, -0.072), (-0.13, 0.072), (0.13, 0.072)]),
}
COLLAR, MUZZLE = 1.27, 1.35
CORE_LEAST, CORE_MOST, GUN_GAP, BREECH_LEAST = 0.05, 0.17, 0.026, 0.15
COIL_START, COIL_ZONE, COIL_STEP, MUZZLE_LONG, PLINTH = 0.31, 0.392, 0.056, 0.14, 0.04
GREY = PLATES[0].rgb
RECIPE = {
    "barrels": (int, 1, 4),
    "sides": (int, 4, 12),
    "width": (float, 0.85, 1.3),
    "length": (float, 0.3, 1.5),
    "thickness": (float, 0.6, 2.4),
    "spacing": (float, 0.8, 3.0),
    "height": (float, 0.9, 1.7),
    "elevation": (float, 0, 25),
    "coils": (int, 3, 10),
    "body": "colour",
    "base": "colour",
}


def turned(degrees: float) -> np.ndarray:
    return trimesh.transformations.rotation_matrix(math.radians(degrees), [0, 1, 0])


def polygon(sides: int, radius: float, y: float) -> np.ndarray:
    a = (np.arange(sides) + 0.5) * 2 * math.pi / sides
    reach = radius / math.cos(math.pi / sides)
    return np.stack([np.sin(a) * reach, np.full(sides, y), np.cos(a) * reach], -1)


class Mount(NamedTuple):
    r: float
    places: list[tuple[float, float]]
    axis: float
    core: float
    cheek: float


def mounted(barrels: int, thickness: float = 1.0, spacing: float = 1.0, height: float = 1.0, elevation: float = 9.0) -> Mount:
    slim, places = LAYOUTS[barrels]
    r, tilt = slim * thickness, math.radians(elevation)
    gap, core, cheek = max(abs(x) for x, _ in places) * spacing, 0.0, CHEEK
    least = 1.005 * MUZZLE * r
    if barrels == 3:
        rise = np.ptp([y for _, y in places]) * max(1.0, thickness)
        least = max(least, math.sqrt(max(0.0, (2 * least) ** 2 - rise**2)))
    if barrels == 1:
        cheek = max(CHEEK, COLLAR * r)
    elif least > CHEEK - COLLAR * r or gap > (CHEEK + CORE_LEAST + GUN_GAP) / 2:
        gap = max(gap, least, CORE_LEAST + GUN_GAP + COLLAR * r)
        core = min(gap - COLLAR * r - GUN_GAP, CORE_MOST)
    else:
        gap = min(max(gap, least), CHEEK - COLLAR * r)
    places = [(math.copysign(gap, x) if x else 0.0, y * max(1.0, thickness)) for x, y in places]
    low = min(y for _, y in places)
    room = max(MUZZLE * r - low, BREECH_LEAST * math.sin(tilt) - (low - 1.06 * r) * math.cos(tilt))
    return Mount(r, places, max(GUNS_AT * height, FLOOR + room), core, cheek)


def built_ratios(barrels: int, thickness: float, spacing: float, height: float, elevation: float) -> dict[str, float]:
    mount = mounted(barrels, thickness, spacing, height, elevation)
    asked = max(abs(x) for x, _ in LAYOUTS[barrels][1]) * spacing
    ratios = {"height": mount.axis / (GUNS_AT * height)}
    return ratios | ({"spacing": max(abs(x) for x, _ in mount.places) / asked} if asked else {})


def breech_reach(y: float, r: float, elevation: float, axis: float = GUNS_AT) -> float:
    tilt = math.radians(elevation)
    room = axis - FLOOR + (y - 1.06 * r) * math.cos(tilt)
    return min(0.36, room / max(math.sin(tilt), 1e-6))


def rest_height(mount: Mount, elevation: float, x: float, z: float, least: float, swell: float = COLLAR, half: float = 0.033) -> float:
    tilt, reach = math.radians(elevation), swell * mount.r
    beside = [(max(0.0, abs(at - x) - half), y) for at, y in mount.places]
    tops = [y + math.sqrt(reach**2 - off**2) for off, y in beside if off < reach]
    return mount.axis + max([least, *(top / math.cos(tilt) + z * math.tan(tilt) for top in tops)])


def tinted(kit: Kit, first: int, last: int | None, tone: tuple[int, int, int]):
    greys = {id(f): Finish(tuple(min(255, round(c * t / g)) for c, t, g in zip(f.rgb, tone, GREY)), *MATT) for f in (*PLATES, WORN)}
    kit.finishes[first:last] = [(greys.get(id(finish), finish), count) for finish, count in kit.finishes[first:last]]


def build_base(kit: Kit, glow: Kit, beacons: Kit, random: np.random.Generator, paint: Finish, sides: int = 8, width: float = 1.0):
    wall = FOOT[0] * width
    foot, skirt, shoulder, deck = (polygon(sides, *ring) for ring in ((wall, FOOT[1]), (wall, SKIRT[1]), (SHOULDER[0] * width, SHOULDER[1]), DECK))
    kit.loft([foot, skirt, shoulder, deck], CORE)
    kit.loft([polygon(sides, wall + PLINTH, 0.0), polygon(sides, wall + PLINTH, 0.022), polygon(sides, wall + 0.025, 0.034)], GUNMETAL)
    slope = math.degrees(math.atan2(DECK[1] - SHOULDER[1], SHOULDER[0] * width - DECK[0]))
    middle = (SHOULDER[0] * width + DECK[0]) / 2, (SHOULDER[1] + DECK[1]) / 2
    reach, step = wall / math.cos(math.pi / sides), 360 / sides
    window = 0.4 * wall * math.tan(math.pi / sides)
    for i in range(sides):
        j = (i + 1) % sides
        armour_facet(kit, random, np.array([foot[j] + [0, 0.034, 0], foot[i] + [0, 0.034, 0], skirt[i], skirt[j]]), paint, False)
        armour_facet(kit, random, np.array([shoulder[j], shoulder[i], deck[i], deck[j]]), paint, i % 2 == 0)
        kit.pipe([shoulder[i] + [0, 0.004, 0], deck[i] + [0, 0.008, 0]], 0.014, GUNMETAL, 6)
        corner, face = turned(step * (i + 0.5)), turned(step * (i + 1))
        with kit.at(corner), beacons.at(corner):
            with kit.at(frame_at(0, 0.078, reach)):
                kit.block(0.075, 0.15, 0.06, PLATES[1], 0.012, 0.8)
                kit.block(0.03, 0.09, 0.066, paint if i % 2 else WORN, 0.004)
            with kit.at(frame_at(0, 0.145, reach - 0.012)):
                kit.lathe([[0.017, 0.0], [0.017, 0.012], [0.011, 0.016]], STEEL, 8, "y", cap_end=True)
            if i % 2:
                with beacons.at(frame_at(0, 0.163, reach - 0.012)):
                    beacons.lathe([[0.008, 0.0], [0.008, 0.01], [0.003, 0.014]], LAMP, 8, "y", cap_end=True)
        with kit.at(face), glow.at(face):
            if i % 2:
                with kit.at(pitched(0, middle[1] + 0.02, middle[0], slope)):
                    kit.block(0.15, 0.03, 0.12, PLATES[0], 0.008)
                    with kit.at(frame_at(0, 0.016, 0)):
                        build_hatch(kit, 0.11, 0.08)
            else:
                for x in (-window, window):
                    with kit.at(frame_at(x, 0.078, wall + 0.014)):
                        kit.block(0.1, 0.036, 0.02, GUNMETAL, 0.005)
                    glow.pipe([[x - 0.036, 0.078, wall + 0.026], [x + 0.036, 0.078, wall + 0.026]], 0.006, LAMP, 6)


def build_turntable(kit: Kit, glow: Kit, neck: float = 0.1):
    top = DECK[1]
    kit.lathe([[0.3, top - 0.02], [0.3, top + 0.018], [0.288, top + 0.028], [0.262, top + 0.028]], PLATES[1], 48, "y")
    glow.lathe([[0.262, top + 0.02], [0.262, top + 0.032], [0.246, top + 0.032]], LAMP, 48, "y")
    kit.lathe([[0.25, top], [0.25, top + 0.05], [0.238, top + 0.062], [0.16, top + 0.062]], PLATES[0], 48, "y", cap_end=True)
    for i in range(24):
        with kit.at(turned(15 * i)):
            with kit.at(frame_at(0, top + 0.03, 0.25)):
                kit.block(0.02, 0.044, 0.018, GUNMETAL, 0.003)
            if i % 2:
                with kit.at(frame_at(0, top + 0.028, 0.281)):
                    kit.lathe([[0.007, 0.0], [0.007, 0.006], [0.004, 0.009]], STEEL, 6, "y", cap_end=True)
    if neck <= 0:
        return
    kit.lathe([[0.17, top + 0.06], [0.15, top + 0.06 + 0.4 * neck], [0.15, top + 0.06 + neck]], CORE, 32, "y")
    for i in range(12):
        with kit.at(turned(30 * i)), kit.at(frame_at(0, top + 0.06 + 0.45 * neck, 0.152)):
            kit.block(0.024, 0.9 * neck, 0.02, GUNMETAL, 0.004)


def build_gun(kit: Kit, glow: Kit, r: float, paint: Finish, back: float = 0.36, length: float = 1.0, coils: int = 7, smooth: int = 28):
    winding = Finish(tuple(int(0.45 * c) for c in paint.rgb), 0.55, 0.35)
    coil_end, step = COIL_START + COIL_ZONE * length, COIL_ZONE * length / coils
    k = step / COIL_STEP
    kit.lathe([[0.7 * r, -back], [0.92 * r, 0.015 - back], [1.06 * r, 0.04 - back], [1.06 * r, 0.11 - back], [0.98 * r, 0.12 - back], [0.98 * r, 0.03]], PLATES[0], 32)
    kit.lathe([[0.56 * r, 0.03 - back], [0.62 * r, -back], [0.7 * r, -back]], GUNMETAL, 32)
    glow.lathe([[0.05 * r, 0.022 - back], [0.56 * r, 0.03 - back]], LAMP, 32, cap_start=True)
    for i in range(6):
        with kit.at(frame_at(0, 0, 0.01 - back, i * math.pi / 3)), kit.at(frame_at(0, 0.45 * r, 0)):
            kit.block(0.1 * r, 0.55 * r, 0.02, GUNMETAL, 0.02 * r)
    kit.lathe([[1.0 * r, 0.02], [1.24 * r, 0.05], [1.24 * r, 0.2], [1.16 * r, 0.215], [1.16 * r, 0.235], [1.24 * r, 0.25], [1.24 * r, 0.285], [1.12 * r, 0.3], [0.6 * r, 0.3]], PLATES[1], 32, cap_start=True)
    kit.lathe([[1.245 * r, 0.09], [COLLAR * r, 0.095], [COLLAR * r, 0.135], [1.245 * r, 0.14]], paint, 32)
    for i in range(8):
        with kit.at(frame_at(0, 0, 0.268, (i + 0.5) * math.pi / 4)), kit.at(frame_at(0, 1.24 * r, 0)):
            kit.block(0.26 * r, 0.12 * r, 0.026, STEEL, 0.02 * r)
    kit.lathe([[0.66 * r, 0.28], [0.66 * r, coil_end + 0.02]], CORE, 28)
    for i in range(coils):
        z = COIL_START + i * step
        kit.lathe([[w * r, z + d * k] for w, d in ((0.64, 0.004), (0.98, 0.008), (1.06, 0.014), (1.06, 0.028), (0.98, 0.034), (0.64, 0.038))], winding, smooth)
        glow.lathe([[w * r, z + d * k] for w, d in ((0.7, 0.036), (0.88, 0.04), (0.92, 0.047), (0.88, 0.054), (0.7, 0.058))], LAMP, smooth)
    for i in range(4):
        a = math.pi / 4 + i * math.pi / 2
        x, y = 1.14 * r * math.cos(a), 1.14 * r * math.sin(a)
        kit.pipe([[x, y, 0.27], [x, y, coil_end + 0.03]], 0.1 * r, STEEL, 7)
    m = coil_end + 0.01
    kit.lathe([[0.6 * r, m], [1.2 * r, m], [1.3 * r, m + 0.012], [1.3 * r, m + 0.05], [1.2 * r, m + 0.06], [1.2 * r, m + 0.075], [1.3 * r, m + 0.085], [1.3 * r, m + 0.115], [1.18 * r, m + 0.13], [0.86 * r, m + 0.13], [0.8 * r, m + 0.115], [0.8 * r, m + 0.03]], PLATES[1], 32)
    kit.lathe([[0.82 * r, m + 0.1], [0.74 * r, m + 0.1], [0.74 * r, m + 0.075], [0.82 * r, m + 0.07]], STEEL, 32)
    glow.lathe([[0.8 * r, m + 0.062], [0.5 * r, m + 0.05], [0.3 * r, m + 0.075], [0.05 * r, m + 0.085]], LAMP, 32, cap_end=True)
    for i in range(8):
        with kit.at(frame_at(0, 0, m + 0.1, i * math.pi / 4)), kit.at(frame_at(0, 1.3 * r, 0)):
            kit.block(0.24 * r, 0.1 * r, 0.022, GUNMETAL, 0.02 * r)


def build_head(kit: Kit, glow: Kit, random: np.random.Generator, paint: Finish, open_roof: bool = True, axis: float = GUNS_AT, cheek_at: float = CHEEK):
    up, out = axis - GUNS_AT, cheek_at - CHEEK
    foot = 0.22 if out else 0.29
    with kit.at(frame_at(0, axis, 0)):
        armoured_hull(kit, random, HEAD, paint, (1,))
        if open_roof:
            with kit.at(frame_at(0, 0.142, -0.06)):
                kit.block(0.15, 0.03, 0.17, PLATES[0], 0.008)
                with kit.at(frame_at(0, 0.016, 0)):
                    build_hatch(kit, 0.09, 0.11)
        for z, degrees, wide, tall in ((HEAD[-1, 0], 90, 0.15, 0.17), (HEAD[0, 0], -90, 0.12, 0.15)):
            with kit.at(pitched(0, 0, z, degrees)):
                kit.block(wide, 0.024, tall, PLATES[2], 0.006)
                with kit.at(frame_at(0, 0.013, 0)):
                    build_hatch(kit, 0.6 * wide, 0.65 * tall)
    for side in (np.eye(4), MIRROR):
        with kit.at(side), glow.at(side):
            cheek = lambda x, wide: [[x + out, foot, -wide], [x + out, foot, wide], [x + out, 0.4 + up, wide + 0.03], [x + out, 0.56 + up, 0.09], [x + out, 0.6 + up, 0.05], [x + out, 0.6 + up, -0.05], [x + out, 0.56 + up, -0.09], [x + out, 0.4 + up, -wide - 0.03]]
            kit.loft([cheek(0.222, 0.09), cheek(0.228, 0.1), cheek(0.268, 0.1), cheek(0.276, 0.09)], PLATES[2])
            with kit.at(frame_at(0.27 + out, axis, 0, yaw=math.pi / 2)):
                kit.lathe([[0.075, 0.0], [0.075, 0.02], [0.066, 0.028], [0.05, 0.028], [0.046, 0.018], [0.03, 0.018]], GUNMETAL, 28)
                kit.lathe([[0.03, 0.01], [0.03, 0.034], [0.022, 0.04]], paint, 20, cap_end=True)
                for i in range(8):
                    with kit.at(frame_at(0, 0, 0.026, i * math.pi / 4)), kit.at(frame_at(0, 0.058, 0)):
                        kit.lathe([[0.006, 0.0], [0.006, 0.006]], STEEL, 6, cap_end=True)
            for z in (-0.05, 0.05):
                with kit.at(frame_at(0.274 + out, 0.36, z)):
                    kit.block(0.014, 0.07, 0.05, PLATES[1], 0.004)
            glow.pipe([[0.282 + out, 0.41, -0.05], [0.282 + out, 0.41, 0.05]], 0.0045, LAMP, 5)
            kit.pipe([[0.13, 0.27, -0.2], [0.17, 0.32 + up / 2, -0.27], [0.15, 0.41 + up, -0.29], [0.1, 0.46 + up, -0.24]], 0.014, GUNMETAL, 8)
            kit.pipe([[0.09, 0.27, -0.21], [0.11, 0.32 + up / 2, -0.29], [0.09, 0.4 + up, -0.31], [0.05, 0.45 + up, -0.25]], 0.009, STEEL, 7)


def core_height(mount: Mount) -> float:
    return max(0.1, 0.9 * mount.r + 0.6 * max(y for _, y in mount.places))


def build_slim_head(kit: Kit, glow: Kit, random: np.random.Generator, paint: Finish, mount: Mount, elevation: float):
    w, tall, tilt = mount.core, core_height(mount), math.radians(elevation)
    crowned = any(x == 0 for x, _ in mount.places)
    with kit.at(frame_at(0, mount.axis, 0)):
        armoured_hull(kit, random, np.array([[-0.25, 0.6 * w, 0.65 * tall], [-0.16, w, 0.92 * tall], [0.08, w, tall], [0.2, 0.75 * w, 0.7 * tall]]), paint, (1,))
        if not crowned:
            with kit.at(frame_at(0, tall + 0.007, -0.07)):
                kit.block(1.1 * w, 0.03, 0.17, PLATES[0], 0.008)
                with kit.at(frame_at(0, 0.016, 0.02)):
                    build_hatch(kit, 0.7 * w, 0.09)
        for z, degrees, wide, high in ((0.2, 90, 0.9 * w, 0.8 * tall), (-0.25, -90, 0.75 * w, 0.75 * tall)):
            with kit.at(pitched(0, 0, z, degrees)):
                kit.block(wide, 0.024, high, PLATES[2], 0.006)
                if z < 0:
                    with kit.at(frame_at(0, 0.013, 0)):
                        build_hatch(kit, 0.6 * wide, 0.65 * high)
    lows = [min(y - MUZZLE * mount.r, (y - 1.06 * mount.r) * math.cos(tilt) - breech_reach(y, mount.r, elevation, mount.axis) * math.sin(tilt)) for x, y in mount.places if x]
    glow.pipe([[-0.25 * w, mount.axis, 0.213], [0.25 * w, mount.axis, 0.213]], 0.006, LAMP, 6)
    waist, foot, top = mount.axis + min(lows) - 0.02, DECK[1] + 0.05, mount.axis - 0.5 * tall
    slab = lambda x, y, z: np.array([[x, y, z], [x, y, -z], [-x, y, -z], [-x, y, z]])
    levels = [slab(0.95 * w, foot, 0.19), slab(0.95 * w, foot + 0.06, 0.16), slab(0.95 * w, top, 0.13)]
    if waist > foot + 0.08:
        wide = max(0.16, 0.95 * w)
        levels = [slab(wide, foot, 0.17), slab(wide, waist - 0.04, 0.17), slab(0.95 * w, waist, 0.14), slab(0.95 * w, top, 0.13)]
    kit.loft(levels, CORE)
    for low, high in zip(levels, levels[1:]):
        for i in range(4):
            j = (i + 1) % 4
            if high[0, 1] - low[0, 1] > 0.05:
                armour_facet(kit, random, np.array([low[j], low[i], high[i], high[j]]), paint, False)
            kit.pipe([low[i], high[i]], 0.011, GUNMETAL, 6)
    for z in (-1, 1):
        glow.pipe([[-0.5 * w, foot + 0.035, z * 0.205], [0.5 * w, foot + 0.035, z * 0.205]], 0.0045, LAMP, 5)


def build_trunnion(kit: Kit, r: float, start: float, gap: float, paint: Finish):
    turn = math.pi / 2
    with kit.at(frame_at(start, 0, 0, yaw=turn)):
        kit.lathe([[0.55 * r, 0.0], [0.55 * r, gap - start]], STEEL, 12)
    with kit.at(frame_at(gap - COLLAR * r - GUN_GAP, 0, 0, yaw=turn)):
        kit.lathe([[0.55 * r, -0.03], [0.8 * r, -0.03], [0.8 * r, 0.3 * r + GUN_GAP]], GUNMETAL, 18)
    with kit.at(frame_at(gap + 0.9 * r, 0, 0, yaw=turn)):
        kit.lathe([[0.8 * r, -0.2 * r], [0.8 * r, 0.42 * r], [0.7 * r, 0.52 * r], [0.54 * r, 0.52 * r], [0.5 * r, 0.42 * r], [0.3 * r, 0.42 * r]], GUNMETAL, 18)
        kit.lathe([[0.32 * r, 0.3 * r], [0.32 * r, 0.6 * r], [0.24 * r, 0.66 * r]], paint, 12, cap_end=True)
        for i in range(6):
            with kit.at(frame_at(0, 0, 0.5 * r, i * math.pi / 3)), kit.at(frame_at(0, 0.62 * r, 0)):
                kit.lathe([[0.06 * r, 0.0], [0.06 * r, 0.06 * r]], STEEL, 6, cap_end=True)


def build_sensor(kit: Kit, beacons: Kit, camera: tuple[float, float, float], antenna: tuple[float, float, float]):
    with kit.at(frame_at(*camera)):
        kit.lathe([[0.03, -0.05], [0.03, 0.012], [0.022, 0.02]], GUNMETAL, 14, "y", cap_end=True)
        with kit.at(frame_at(0, 0.045, 0)):
            kit.block(0.066, 0.05, 0.09, PLATES[2], 0.008)
            for x in (-0.015, 0.015):
                with kit.at(frame_at(x, 0, 0.044)):
                    kit.lathe([[0.012, -0.004], [0.012, 0.012], [0.0095, 0.012], [0.009, 0.004]], GUNMETAL, 14)
                    kit.lathe([[0.0095, 0.004], [0.005, 0.008], [0.001, 0.009]], LENS, 14)
    with kit.at(frame_at(*antenna)), beacons.at(frame_at(*antenna)):
        build_antenna(kit, 0.17)
        beacons.lathe([[0.004, 0.165], [0.006, 0.172], [0.004, 0.18]], LAMP, 7, "y", cap_start=True, cap_end=True)


def light_of(paint: tuple[int, int, int]) -> tuple[float, float, float]:
    linear = (np.array(paint) / 255) ** 2.2
    return tuple((linear / linear.max()).tolist()) if linear.max() > 0 else (1.0, 1.0, 1.0)


def build_defence_turret(
    seed: int = 0,
    paint: tuple[int, int, int] = (155, 60, 255),
    barrels: int = 2,
    sides: int = 8,
    width: float = 1.0,
    length: float = 1.0,
    thickness: float = 1.0,
    spacing: float = 1.0,
    height: float = 1.0,
    elevation: float = 9.0,
    coils: int = 7,
    body: tuple[int, int, int] = GREY,
    base: tuple[int, int, int] = GREY,
) -> trimesh.Scene:
    kit, glow, beacons = Kit(), Kit(), Kit()
    random, livery = np.random.default_rng(seed), Finish(paint, *MATT)
    mount = mounted(barrels, thickness, spacing, height, elevation)
    r, places, axis, core, cheek = mount
    build_base(kit, glow, beacons, random, livery, sides, width)
    build_turntable(kit, glow, 0 if core else axis - DECK[1] - 0.175)
    head = len(kit.finishes)
    if core:
        tall, crowned = core_height(mount), barrels == 3
        build_slim_head(kit, glow, random, livery, mount, elevation)
        at = -0.1 if crowned else -0.135
        camera = 0.0, rest_height(mount, elevation, 0.0, 0.146, tall), 0.09
        antenna = 0.0, rest_height(mount, elevation, 0.0, at, 0.0 if crowned else tall + 0.02, 1.06, 0.0), at
    else:
        build_head(kit, glow, random, livery, all(x or y + r < 0.13 for x, y in places), axis, cheek)
        camera = 0.12, rest_height(mount, elevation, 0.12, 0.116, 0.14), 0.06
        antenna = -0.12, rest_height(mount, elevation, -0.12, -0.1, 0.14, 1.06, 0.0), -0.1
    build_sensor(kit, beacons, camera, antenna)
    tilt = pitched(0, axis, 0, -elevation)
    with kit.at(tilt), glow.at(tilt):
        for x, y in places:
            with kit.at(frame_at(x, y, 0)), glow.at(frame_at(x, y, 0)):
                build_gun(kit, glow, r, livery, breech_reach(y, r, elevation, axis), length, coils, 28 if barrels * coils <= 28 else 22)
            if core and x:
                with kit.at(np.eye(4) if x > 0 else MIRROR), kit.at(frame_at(0, y, 0)):
                    build_trunnion(kit, r, 0.5 * core, abs(x), livery)
    tinted(kit, 0, head, base)
    tinted(kit, head, None, body)
    points, faces, _, _ = kit.mesh()
    out = trimesh.Scene()
    parts = painted_parts(kit, points[faces], "turret", SHADE * PALE_HULL)
    parts += [("beacons", lamp_mesh(beacons, (0.9, 0.12, 0.08))), ("plasma", lamp_mesh(glow, light_of(paint)))]
    for name, part in parts:
        out.add_geometry(part, geom_name=name, node_name=name)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build a plasma turret entirely in code")
    parser.add_argument("target")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--paint", type=int, nargs=3, default=(155, 60, 255), metavar=("R", "G", "B"))
    parser.add_argument("--barrels", type=int, default=2, choices=sorted(LAYOUTS))
    options = parser.parse_args()
    build_defence_turret(options.seed, tuple(options.paint), options.barrels).export(options.target)
