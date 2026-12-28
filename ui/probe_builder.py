import argparse
import math

import numpy as np
import trimesh

from ship_kit import GUNMETAL, LAMP, STEEL, Finish, Kit, build_hatch, build_nozzle, frame_at
from ship_refit import PALE_HULL, lamp_mesh, painted_parts

MATT = 0.25, 0.62
PLATES = [Finish(rgb, *MATT) for rgb in ((72, 78, 87), (60, 65, 74), (84, 90, 99))]
WORN = Finish((104, 111, 120), *MATT)
CORE = Finish((34, 37, 43), 0.85, 0.42)
LENS = Finish((30, 66, 120), 0.0, 0.08)
SHADE = 0.42
STATIONS = np.array([[-0.5, 0.15, 0.13], [-0.36, 0.25, 0.19], [-0.02, 0.33, 0.215], [0.24, 0.235, 0.175], [0.46, 0.13, 0.125]])
SECTION = np.array([[0.0, 1.0], [0.5, 1.0], [1.0, 0.16], [1.0, -0.16], [0.42, -1.0], [0.0, -1.0]])
NOSE, STERN = STATIONS[-1, 0], STATIONS[0, 0]
ENGINE, ENGINE_BACK = 0.1, -0.64
LID = np.array([[0, 2, 1], [0, 3, 2]])
WALLS = np.array([[i, i + 4, (i + 1) % 4 + 4] for i in range(4)] + [[i, (i + 1) % 4 + 4, (i + 1) % 4] for i in range(4)])
MIRROR = np.diag([-1.0, 1.0, 1.0, 1.0])


def pitched(x: float, y: float, z: float, degrees: float) -> np.ndarray:
    return trimesh.transformations.translation_matrix([x, y, z]) @ trimesh.transformations.rotation_matrix(math.radians(degrees), [1, 0, 0])


def around(count: int, start: float = 0.0):
    return [frame_at(0, 0, 0, start + 2 * math.pi * i / count) for i in range(count)]


def top_at(z: float) -> float:
    return float(np.interp(z, STATIONS[:, 0], STATIONS[:, 2]))


def cut(random: np.random.Generator, box: tuple, size: np.ndarray, most: float) -> list[tuple]:
    a, b, c, d = box
    wide, long = (c - a) * size[0], (d - b) * size[1]
    if max(wide, long) < most:
        return [box]
    share = random.uniform(0.35, 0.65)
    if wide > long:
        middle = a + share * (c - a)
        halves = (a, b, middle, d), (middle, b, c, d)
    else:
        middle = b + share * (d - b)
        halves = (a, b, c, middle), (a, middle, c, d)
    return [part for half in halves for part in cut(random, half, size, most)]


def armour_facet(kit: Kit, random: np.random.Generator, corners: np.ndarray, paint: Finish, painted: bool, most: float = 0.14, bare: float = 0.13):
    p, q, r, s = corners
    size = np.array([np.linalg.norm(q - p + r - s), np.linalg.norm(s - p + r - q)]) / 2
    out = np.cross(s - p, q - p)
    out /= np.linalg.norm(out)

    def ring(box, inset, lift):
        du, dv = inset / size
        a, b, c, d = box[0] + du, box[1] + dv, box[2] - du, box[3] - dv
        return [(1 - u) * (1 - v) * p + u * (1 - v) * q + u * v * r + (1 - u) * v * s + lift * out for u, v in ((a, b), (c, b), (c, d), (a, d))]

    for box in cut(random, (0.0, 0.0, 1.0, 1.0), size, most):
        span = np.array([box[2] - box[0], box[3] - box[1]]) * size
        if span.min() > 0.03 and random.random() < bare:
            for x in np.linspace(0.2, 0.8, 4):
                u = box[0] + x * (box[2] - box[0])
                ends = ring((u, box[1], u, box[3]), 0.0, 0.004)[::2]
                kit.pipe([ends[0], (ends[0] + ends[1]) / 2 + 0.004 * out, ends[1]], random.uniform(0.003, 0.006), STEEL if x < 0.5 else GUNMETAL, 5)
            continue
        lift = random.choice([0.012, 0.014, 0.018])
        finish = paint if painted and random.random() < 0.14 else PLATES[random.choice(3, p=[0.55, 0.3, 0.15])]
        kit.add(ring(box, 0.0025, -0.006) + ring(box, 0.0025, lift - 0.002), WALLS, finish)
        kit.add(ring(box, 0.0025, lift - 0.002) + ring(box, 0.0045, lift), WALLS, WORN)
        if span.min() > 0.15:
            kit.add(ring(box, 0.0045, lift) + ring(box, 0.3 * span.min(), lift), np.concatenate([WALLS, LID + 4]), finish)
        else:
            kit.add(ring(box, 0.0045, lift), LID, finish)
        if span.min() > 0.05 and random.random() < 0.3:
            inset = 0.3 * span.min()
            kit.add(ring(box, inset, lift - 0.002) + ring(box, inset, lift + 0.007), np.concatenate([WALLS, LID + 4]), GUNMETAL if random.random() < 0.5 else PLATES[1])


def armoured_hull(kit: Kit, random: np.random.Generator, stations: np.ndarray, paint: Finish, painted_bays: tuple):
    ring = lambda z, w, h: [[x * w, y * h, z] for x, y in SECTION] + [[-x * w, y * h, z] for x, y in SECTION[-2:0:-1]]
    kit.loft([ring(*station) for station in stations], CORE)
    for bay, (near, far) in enumerate(zip(stations, stations[1:])):
        for facet, (a, b) in enumerate(zip(SECTION, SECTION[1:])):
            corners = np.array([[a[0] * near[1], a[1] * near[2], near[0]], [b[0] * near[1], b[1] * near[2], near[0]], [b[0] * far[1], b[1] * far[2], far[0]], [a[0] * far[1], a[1] * far[2], far[0]]])
            seed = random.integers(1 << 31)
            for side in (np.eye(4), MIRROR):
                with kit.at(side):
                    armour_facet(kit, np.random.default_rng(seed), corners, paint, facet == 1 and bay in painted_bays)


def build_body(kit: Kit, lamps: Kit, random: np.random.Generator, paint: Finish):
    armoured_hull(kit, random, STATIONS, paint, (1, 3))
    for z in (-0.3, 0.13):
        with kit.at(pitched(0, top_at(z) + 0.012, z, -5 if z < 0 else 12)):
            kit.block(0.1, 0.05, 0.2, PLATES[0], 0.012, 0.7)
            with kit.at(frame_at(0, 0.027, -0.01)):
                build_hatch(kit, 0.05, 0.11)
    for x in (-1, 1):
        for low, high in ((-0.27, -0.12), (0.03, 0.16)):
            wide = lambda z: x * (np.interp(z, STATIONS[:, 0], STATIONS[:, 1]) + 0.016)
            kit.pipe([[wide(low), 0, low], [wide(high), 0, high]], 0.011, GUNMETAL, 6)
        slit = [[wide(z) + x * 0.001, 0.022, z] for z in (0.05, 0.12)]
        lamps.pipe(slit, 0.0035, LAMP, 5)


def build_eye(kit: Kit, iris: Kit, paint: Finish):
    with kit.at(frame_at(0, 0, NOSE)):
        kit.lathe([[0.112, -0.03], [0.112, 0.05], [0.1, 0.062], [0.094, 0.05], [0.09, 0.02]], PLATES[1], 28)
        kit.lathe([[0.091, 0.028], [0.078, 0.028], [0.074, 0.014], [0.066, 0.014]], GUNMETAL, 28)
        kit.lathe([[0.072 * math.cos(t), 0.012 + 0.03 * math.sin(t)] for t in np.linspace(0, 0.5 * math.pi - 0.03, 7)], LENS, 28, cap_end=True)
        for r, high in ((0.056, 0.032), (0.034, 0.0395)):
            kit.lathe([[r, high - 0.003], [r - 0.002, high + 0.002], [r - 0.006, high - 0.003]], GUNMETAL, 28)
        for i, frame in enumerate(around(6, math.pi / 6)):
            with kit.at(frame):
                claw = lambda z, y, wide, thick: [[-wide, y, z], [wide, y, z], [0.7 * wide, y + thick, z], [-0.7 * wide, y + thick, z]]
                kit.loft([claw(-0.1, 0.1, 0.05, 0.045), claw(0.02, 0.114, 0.05, 0.036), claw(0.08, 0.116, 0.03, 0.02), claw(0.13, 0.108, 0.008, 0.006)], PLATES[i % 2])
                kit.loft([claw(0.025, 0.148, 0.012, 0.004), claw(0.078, 0.135, 0.008, 0.004)], paint if i % 3 == 1 else WORN)
        for x in (-1, 1):
            with kit.at(frame_at(x * 0.15, -0.075, -0.13)):
                kit.block(0.06, 0.05, 0.16, PLATES[1], 0.012)
                kit.lathe([[0.02, 0.07], [0.02, 0.1], [0.016, 0.102], [0.015, 0.09]], GUNMETAL, 14)
                kit.lathe([[0.016, 0.088], [0.009, 0.095], [0.002, 0.097]], LENS, 14, cap_end=True)
    with iris.at(frame_at(0, 0, NOSE)):
        iris.lathe([[0.09, 0.029], [0.086, 0.032], [0.082, 0.029]], LAMP, 28)
        iris.lathe([[0.012, 0.04], [0.008, 0.044]], LAMP, 12, cap_end=True)


def build_dish(kit: Kit):
    z = -0.12
    foot = top_at(z)
    kit.pipe([[0, foot - 0.01, z], [0, foot + 0.07, z]], 0.016, GUNMETAL, 8)
    with kit.at(pitched(0, foot + 0.07, z, 48)):
        bowl = [[r, 2.4 * r * r] for r in np.linspace(0.008, 0.115, 6)]
        kit.lathe([[r, y - 0.008] for r, y in bowl] + [[0.119, bowl[-1][1]], *bowl[::-1]], PLATES[2], 8, "y")
        kit.pipe([[0, 0, 0], [0, 0.085, 0]], 0.004, STEEL, 5)
        kit.lathe([[0.012, 0.08], [0.015, 0.09], [0.006, 0.104]], GUNMETAL, 8, "y", cap_start=True, cap_end=True)


def build_fins(kit: Kit, lamps: Kit, reach: float, paint: Finish):
    def blade(out, front, back, thick):
        return [[out, 0, front], [out, thick, front + 0.35 * (back - front)], [out, 0.8 * thick, front + 0.8 * (back - front)], [out, 0, back], [out, -0.8 * thick, front + 0.8 * (back - front)], [out, -thick, front + 0.35 * (back - front)]]

    def at(share, grow=0.0):
        out = 0.17 + 0.3 * reach * share
        return blade(out, 0.02 - 0.36 * reach * share + grow, -0.36 - 0.24 * reach * share - grow, 0.026 * (1 - 0.72 * share) + grow)

    for side in (np.eye(4), MIRROR):
        for angle, scale, upper in ((0.5, 1.0, True), (-0.62, 0.8, False)):
            frame = side @ frame_at(0, 0, 0, angle, scale=scale)
            with kit.at(frame), lamps.at(frame):
                kit.loft([at(0.0), at(0.34)], PLATES[0])
                kit.loft([at(0.36), at(0.74)], PLATES[1])
                kit.loft([at(0.33, -0.006), at(0.37, -0.006)], CORE)
                kit.loft([at(0.73, -0.004), at(0.77, -0.004)], CORE)
                kit.loft([at(0.76), at(0.86)], paint)
                kit.loft([at(0.86), at(1.0)], PLATES[0])
                kit.loft([at(0.2, 0.005), at(0.225, 0.005)], WORN)
                for x in (0.24, 0.29):
                    for y in (-1, 1):
                        with kit.at(frame_at(x, y * 0.019, -0.24)):
                            kit.block(0.035, 0.01, 0.1, GUNMETAL, 0.002)
                tip = 0.17 + 0.3 * reach
                kit.pipe([[tip, 0, -0.36 * reach + 0.03], [tip, 0, -0.45 * reach - 0.12]], 0.011, PLATES[2], 7)
                kit.pipe([[tip, 0, -0.45 * reach - 0.1], [tip, 0, -0.45 * reach - 0.1 - 0.24 * reach]], 0.0035, STEEL, 5)
                if upper:
                    with lamps.at(frame_at(tip, 0, -0.36 * reach + 0.034)):
                        lamps.block(0.01, 0.01, 0.012, LAMP, 0.002)


def build_stern(kit: Kit, glow: Kit):
    small = 0.05
    with kit.at(frame_at(0, 0, ENGINE_BACK, scale=ENGINE / small)):
        build_nozzle(kit, small, 0.16 * small / ENGINE, glow, PLATES[1])
    for frame in around(10):
        with kit.at(frame), kit.at(frame_at(0, 0.118, STERN - 0.035)):
            kit.block(0.012, 0.05, 0.1, GUNMETAL, 0.002)
    for x in (-1, 1):
        with kit.at(frame_at(x * 0.17, 0, STERN + 0.02)):
            kit.lathe([[0.02, 0.1], [0.032, 0.06], [0.032, -0.03], [0.026, -0.05], [0.022, -0.02], [0.01, 0.0]], PLATES[2], 12, cap_end=True)
        kit.pipe([[x * 0.09, 0.1, STERN - 0.05], [x * 0.14, 0.12, STERN + 0.04], [x * 0.17, 0.1, STERN + 0.12]], 0.007, STEEL, 6)
        kit.pipe([[x * 0.09, -0.1, STERN - 0.05], [x * 0.13, -0.12, STERN + 0.05], [x * 0.14, -0.12, STERN + 0.12]], 0.007, GUNMETAL, 6)


def build_probe(seed: int = 0, paint: tuple[int, int, int] = (150, 30, 26), reach: float = 1.0) -> trimesh.Scene:
    kit, lamps, iris, glow = Kit(), Kit(), Kit(), Kit()
    livery = Finish(paint, *MATT)
    build_body(kit, lamps, np.random.default_rng(seed), livery)
    build_eye(kit, iris, livery)
    build_dish(kit)
    build_fins(kit, lamps, reach, livery)
    build_stern(kit, glow)
    points, faces, _, _ = kit.mesh()
    out = trimesh.Scene()
    parts = painted_parts(kit, points[faces], "probe", SHADE * PALE_HULL)
    parts += [("beacons", lamp_mesh(lamps, (0.9, 0.12, 0.08))), ("iris", lamp_mesh(iris, (0.12, 0.55, 0.85))), ("nozzle_glow", lamp_mesh(glow, (0.35, 0.85, 1.0)))]
    for name, part in parts:
        out.add_geometry(part, geom_name=name, node_name=name)
    matrix = np.diag([ENGINE, ENGINE, ENGINE, 1.0])
    matrix[2, 3] = ENGINE_BACK - 0.7 * ENGINE
    out.graph.update(frame_from=out.graph.base_frame, frame_to="engine_0", matrix=matrix)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build an espionage probe entirely in code")
    parser.add_argument("target")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--paint", type=int, nargs=3, default=(150, 30, 26), metavar=("R", "G", "B"))
    parser.add_argument("--reach", type=float, default=1.0, help="fin and antenna length")
    options = parser.parse_args()
    build_probe(options.seed, tuple(options.paint), options.reach).export(options.target)
