import numpy as np
import trimesh

from ship_builder import Lines, Livery, dressed, framed
from ship_refit import reporter

LENGTH, STERN, BOW, TAIL = 3.6, -1.42, 1.8, -1.6
RECIPE = {
    "engines": (int, 2, 4),
    "square": (int, 0, 1),
    "beam": (float, 0.35, 0.75),
    "nose": (float, 0.08, 0.4),
    "taper": (float, 0.0, 0.6),
    "depth": (float, 0.45, 1.6),
    "bridge": (float, 0.2, 0.6),
    "tower": (float, 0.6, 2.0),
    "thrust": (float, 0.06, 0.19),
    "nacelle": (float, 0.35, 0.9),
    "spread": (float, 0.5, 1.1),
    "stripes": (int, 0, 3),
    "body": "colour",
}


class Paintwork(Livery):
    stripe_noise = -1.0

    def __init__(self, lines: Lines, paint: tuple[int, int, int], body: tuple[int, int, int], stripes: int):
        self.lines, self.paint, self.body = lines, np.array(paint) / 255, np.array(body) / 255
        self.tone = float(np.clip(self.body @ [0.299, 0.587, 0.114], 0.16, 0.85))
        self.edges, self.edge_width = ([(lines.stern + 0.5, lines.bow - 0.35)], 0.024) if stripes & 1 else ([], 0.0)
        at = [lines.bridge + 0.5 * (lines.bow - lines.bridge), lines.bow - 0.45] if stripes & 2 else []
        self.bands = [at, at]

    def coat(self, points: np.ndarray) -> np.ndarray:
        return np.tile(self.body, (len(points), 1))


def drawn_lines(beam: float, nose: float, taper: float, depth: float, bridge: float, tower: float) -> Lines:
    long = BOW - STERN
    widest, front = STERN + taper * long, STERN + bridge * long
    wide = lambda z: np.interp(z, [STERN, widest + 1e-6, BOW], [beam, beam, nose])
    level = lambda *values: lambda z: depth * np.interp(z, np.linspace(STERN, BOW, len(values)), values)
    return Lines(
        wide, level(-0.04, -0.05, -0.12), lambda z: 0.98 * wide(z), level(-0.1, -0.12, -0.19),
        lambda z: 0.46 * wide(z) + 0.02, level(0.03, 0.01, -0.09), lambda z: 0.13 * wide(z) + 0.035, level(0.1, 0.07, -0.07),
        level(-0.2, -0.23, -0.24), level(-0.16, -0.18, -0.21), lambda z: np.full(np.shape(z), depth * 0.1 + 0.1 * tower),
        level(-0.31, -0.31), front, (STERN + 0.3 * long, STERN + 0.65 * long), STERN, BOW, np.array([widest, front, 0.0]),
    )


def drawn_engines(engines: int, square: bool, beam: float, thrust: float, nacelle: float, spread: float) -> list:
    middle = max(spread * beam, (1.2 if engines == 2 else 2.4) * thrust)
    pairs = [middle] if engines < 4 else [middle + 1.2 * thrust, middle - 1.2 * thrust]
    out = [(side * x, -1.0, thrust, TAIL, TAIL + nacelle, square) for x in pairs for side in (1, -1)]
    return out + [(0.0, 0.0, thrust, TAIL, TAIL + 0.35, square)] * (engines == 3)


def build_warship(
    seed: int = 0,
    paint: tuple[int, int, int] = (150, 30, 26),
    engines: int = 2,
    square: int = 0,
    beam: float = 0.56,
    nose: float = 0.12,
    taper: float = 0.15,
    depth: float = 1.0,
    bridge: float = 0.3,
    tower: float = 1.0,
    thrust: float = 0.14,
    nacelle: float = 0.6,
    spread: float = 0.8,
    stripes: int = 1,
    body: tuple[int, int, int] = (150, 154, 160),
) -> trimesh.Scene:
    frame = framed(drawn_lines(beam, nose, taper, depth, bridge, tower), drawn_engines(engines, bool(square), beam, thrust, nacelle, spread))
    return dressed(frame, Paintwork(frame.lines, paint, body, stripes), LENGTH, "hull", seed, reporter())
