import argparse

import numpy as np
import trimesh

from probe_builder import CORE, LID, MATT, MIRROR, PLATES, SHADE, armoured_hull, around, pitched
from ship_kit import GUNMETAL, LAMP, STEEL, Finish, Kit, build_hatch, frame_at
from ship_refit import PALE_HULL, lamp_mesh, painted_parts

CELL = Finish((24, 38, 72), 0.35, 0.3)
CELL_ALT = Finish((30, 47, 86), 0.35, 0.3)
BACKING = Finish((92, 99, 110), *MATT)
STATIONS = np.array([[-0.24, 0.11, 0.1], [-0.13, 0.17, 0.15], [0.13, 0.17, 0.15], [0.24, 0.11, 0.1]])
ROOT, PANEL_WIDE, PANEL_LONG, GAP, TILT = 0.36, 0.33, 0.72, 0.025, 24


def build_panel(kit: Kit, random: np.random.Generator, columns: int = 4, rows: int = 8):
    kit.block(PANEL_WIDE, 0.012, PANEL_LONG, BACKING, 0.003)
    wide, long = (PANEL_WIDE - 0.024) / columns, (PANEL_LONG - 0.024) / rows
    for column in range(columns):
        for row in range(rows):
            x, z = (column - columns / 2) * wide, (row - rows / 2) * long
            a, b, c, d = x + 0.0025, z + 0.0025, x + wide - 0.0025, z + long - 0.0025
            kit.add([[a, 0.0075, b], [c, 0.0075, b], [c, 0.0075, d], [a, 0.0075, d]], LID, CELL_ALT if random.random() < 0.3 else CELL)
    for z in (-1, 1):
        with kit.at(frame_at(0, 0, z * PANEL_LONG / 2)):
            kit.block(PANEL_WIDE, 0.024, 0.016, PLATES[1], 0.003)
    for z in (-0.18, 0.18):
        with kit.at(frame_at(0, -0.012, z)):
            kit.block(PANEL_WIDE, 0.014, 0.02, PLATES[0], 0.003)


def build_wing(kit: Kit, lamps: Kit, random: np.random.Generator, panels: int, paint: Finish):
    end = ROOT + panels * (PANEL_WIDE + GAP)
    with kit.at(frame_at(0.19, 0, 0)):
        kit.block(0.07, 0.08, 0.1, PLATES[2], 0.014)
    with kit.at(pitched(0, 0, 0, TILT)), lamps.at(pitched(0, 0, 0, TILT)):
        kit.pipe([[0.2, -0.022, 0], [end - GAP, -0.022, 0]], 0.014, GUNMETAL, 7)
        for z in (-1, 1):
            kit.pipe([[0.22, -0.01, z * 0.03], [ROOT, -0.01, z * 0.18]], 0.007, STEEL, 5)
        for i in range(panels):
            with kit.at(frame_at(ROOT + i * (PANEL_WIDE + GAP) + PANEL_WIDE / 2, 0, 0)):
                build_panel(kit, random)
            if i:
                for z in (-0.24, 0.24):
                    with kit.at(frame_at(ROOT + i * (PANEL_WIDE + GAP) - GAP / 2, 0, z)):
                        kit.block(0.045, 0.026, 0.035, GUNMETAL, 0.004)
        with kit.at(frame_at(end - GAP + 0.01, 0, 0)):
            kit.block(0.024, 0.03, PANEL_LONG * 0.5, paint, 0.005)
        with lamps.at(frame_at(end + 0.002, 0, 0)):
            lamps.block(0.014, 0.014, 0.05, LAMP, 0.003)


def build_transmitter(kit: Kit, emitter: Kit):
    kit.pipe([[0, -0.13, 0], [0, -0.21, 0]], 0.035, GUNMETAL, 10)
    for frame in around(3):
        x, z = frame[0, 0], frame[1, 0]
        kit.pipe([[0.09 * x, -0.13, 0.09 * z], [0.12 * x, -0.23, 0.12 * z]], 0.008, STEEL, 5)
    with kit.at(pitched(0, -0.2, 0, 180)), emitter.at(pitched(0, -0.2, 0, 180)):
        bowl = [[r, 1.3 * r * r] for r in np.linspace(0.02, 0.24, 6)]
        kit.lathe([[r, y - 0.012] for r, y in bowl] + [[0.248, bowl[-1][1]], *bowl[::-1]], PLATES[2], 14, "y")
        for frame in around(3):
            x, z = frame[0, 0], frame[1, 0]
            kit.pipe([[0.19 * x, 0.045, 0.19 * z], [0.015 * x, 0.17, 0.015 * z]], 0.005, STEEL, 5)
        kit.lathe([[0.02, 0.15], [0.032, 0.165], [0.032, 0.19], [0.014, 0.21]], GUNMETAL, 12, "y", cap_start=True, cap_end=True)
        emitter.lathe([[0.075, 0.0125], [0.066, 0.017], [0.057, 0.0125]], LAMP, 20, "y")


def build_core(kit: Kit, lamps: Kit, random: np.random.Generator, paint: Finish):
    armoured_hull(kit, random, STATIONS, paint, (1,))
    with kit.at(frame_at(0, 0.165, 0)):
        kit.block(0.13, 0.05, 0.17, PLATES[0], 0.012)
        with kit.at(frame_at(0, 0.027, 0)):
            build_hatch(kit, 0.1, 0.1)
    kit.pipe([[0.06, 0.16, -0.07], [0.06, 0.36, -0.09]], 0.004, STEEL, 5)
    kit.pipe([[-0.06, 0.16, -0.07], [-0.06, 0.29, -0.085]], 0.004, STEEL, 5)
    for z in (-1, 1):
        for y in (-0.05, -0.017, 0.017, 0.05):
            with kit.at(frame_at(0, y, z * 0.29)):
                kit.block(0.16, 0.008, 0.12, GUNMETAL, 0.002)
        with kit.at(frame_at(0, 0, z * 0.36)):
            kit.block(0.17, 0.12, 0.03, PLATES[0], 0.008)
            kit.block(0.1, 0.06, 0.044, PLATES[1], 0.006)
            kit.block(0.06, 0.012, 0.05, paint, 0.002)
        for x in (-1, 1):
            with kit.at(frame_at(x * 0.1, -0.09, z * 0.19)):
                kit.block(0.035, 0.035, 0.035, CORE, 0.006)
    for x in (-1, 1):
        lamps.pipe([[x * 0.186, 0.03, 0.075], [x * 0.186, 0.03, 0.12]], 0.0035, LAMP, 5)


def build_satellite(seed: int = 0, paint: tuple[int, int, int] = (150, 30, 26), panels: int = 3) -> trimesh.Scene:
    kit, lamps, emitter = Kit(), Kit(), Kit()
    livery = Finish(paint, *MATT)
    build_core(kit, lamps, np.random.default_rng(seed), livery)
    build_transmitter(kit, emitter)
    for side in (np.eye(4), MIRROR):
        with kit.at(side), lamps.at(side):
            build_wing(kit, lamps, np.random.default_rng(seed), panels, livery)
    points, faces, _, _ = kit.mesh()
    out = trimesh.Scene()
    parts = painted_parts(kit, points[faces], "satellite", SHADE * PALE_HULL)
    parts += [("beacons", lamp_mesh(lamps, (0.9, 0.12, 0.08))), ("emitter", lamp_mesh(emitter, (0.12, 0.55, 0.85)))]
    for name, part in parts:
        out.add_geometry(part, geom_name=name, node_name=name)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build a solar satellite entirely in code")
    parser.add_argument("target")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--paint", type=int, nargs=3, default=(150, 30, 26), metavar=("R", "G", "B"))
    parser.add_argument("--panels", type=int, default=3, choices=range(1, 7), help="solar panels per wing")
    options = parser.parse_args()
    build_satellite(options.seed, tuple(options.paint), options.panels).export(options.target)
