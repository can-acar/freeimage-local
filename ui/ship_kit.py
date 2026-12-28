import math
from contextlib import contextmanager
from typing import NamedTuple

import numba
import numpy as np


class Finish(NamedTuple):
    rgb: tuple[int, int, int]
    metallic: float = 0.25
    roughness: float = 0.5


ARMOUR = Finish((186, 190, 194))
MID = Finish((126, 133, 141))
FRAME = Finish((58, 64, 72), 0.4, 0.55)
STEEL = Finish((150, 152, 155), 0.9, 0.38)
GUNMETAL = Finish((82, 86, 92), 0.85, 0.42)
VOID = Finish((9, 10, 12), 0.1, 0.8)
LAMP = Finish((255, 255, 255), 0.0, 1.0)


@numba.njit(cache=True)
def _corner_normals(faces, normals, areas, start, touching, limit):
    out = np.empty((len(faces) * 3, 3), np.float32)
    for f in range(len(faces)):
        for k in range(3):
            sx = sy = sz = 0.0
            for g in touching[start[faces[f, k]] : start[faces[f, k] + 1]]:
                if normals[f, 0] * normals[g, 0] + normals[f, 1] * normals[g, 1] + normals[f, 2] * normals[g, 2] >= limit:
                    sx += normals[g, 0] * areas[g]
                    sy += normals[g, 1] * areas[g]
                    sz += normals[g, 2] * areas[g]
            length = np.sqrt(sx * sx + sy * sy + sz * sz)
            if length > 1e-14:
                out[f * 3 + k, 0], out[f * 3 + k, 1], out[f * 3 + k, 2] = sx / length, sy / length, sz / length
            else:
                out[f * 3 + k] = normals[f]
    return out


def corner_normals(vertices: np.ndarray, faces: np.ndarray, crease_degrees: float) -> np.ndarray:
    a, b, c = (vertices[faces[:, k]] for k in range(3))
    cross = np.cross(b - a, c - a)
    areas = np.linalg.norm(cross, axis=1)
    normals = cross / np.maximum(areas, 1e-14)[:, None]
    normals[areas < 1e-14] = [0, 1, 0]
    order = np.argsort(faces.reshape(-1), kind="stable")
    start = np.searchsorted(faces.reshape(-1)[order], np.arange(len(vertices) + 1))
    return _corner_normals(faces, normals, areas, start, order // 3, math.cos(math.radians(crease_degrees)))


def frame_at(x: float, y: float, z: float, roll: float = 0.0, yaw: float = 0.0, scale: float = 1.0) -> np.ndarray:
    cr, sr, cy, sy = math.cos(roll), math.sin(roll), math.cos(yaw), math.sin(yaw)
    turn = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]]) @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    out = np.eye(4)
    out[:3, :3] = turn * scale
    out[:3, 3] = [x, y, z]
    return out


def shaped_radius(x: np.ndarray, y: np.ndarray, square: bool) -> np.ndarray:
    return (np.abs(x) ** 8 + np.abs(y) ** 8) ** 0.125 if square else np.hypot(x, y)


def squared(points: np.ndarray) -> np.ndarray:
    points = np.array(points, float)
    x, y = points[:, 0], points[:, 1]
    points[:, :2] *= (np.hypot(x, y) / np.maximum(shaped_radius(x, y, True), 1e-12))[:, None]
    return points


class Kit:
    def __init__(self):
        self.points: list[np.ndarray] = []
        self.faces: list[np.ndarray] = []
        self.finishes: list[tuple[Finish, int]] = []
        self.matrix = np.eye(4)
        self.count = 0

    @contextmanager
    def at(self, frame: np.ndarray):
        outer = self.matrix
        self.matrix = outer @ frame
        yield self
        self.matrix = outer

    def add(self, points, faces, finish: Finish):
        points, faces = np.asarray(points, float), np.asarray(faces, int)
        if np.linalg.det(self.matrix[:3, :3]) < 0:
            faces = faces[:, ::-1]
        self.points.append(points @ self.matrix[:3, :3].T + self.matrix[:3, 3])
        self.faces.append(faces + self.count)
        self.finishes.append((finish, len(faces)))
        self.count += len(points)

    def merge(self, other: "Kit", square: bool):
        start = 0
        for points, faces, (finish, _) in zip(other.points, other.faces, other.finishes):
            self.add(squared(points) if square else points, faces - start, finish)
            start += len(points)

    def loft(self, rings, finish: Finish, cap_start: bool = True, cap_end: bool = True, outward: bool = True):
        rings = np.asarray(rings, float)
        n, m = rings.shape[:2]
        i, j = np.mgrid[0 : n - 1, 0:m]
        a, b, c, d = i * m + j, i * m + (j + 1) % m, (i + 1) * m + (j + 1) % m, (i + 1) * m + j
        faces = [np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3)]
        points = [rings.reshape(-1, 3)]
        for closed, ring, flip in ((cap_start, 0, True), (cap_end, n - 1, False)):
            if closed:
                fan = np.stack([np.zeros(m - 2, int), np.arange(1, m - 1), np.arange(2, m)], -1) + sum(map(len, points))
                points.append(rings[ring])
                faces.append(fan[:, ::-1] if flip else fan)
        points, faces = np.concatenate(points), np.concatenate(faces)
        tri = points[faces]
        volume = np.einsum("ij,ij->", tri[:, 0] - points.mean(0), np.cross(tri[:, 1] - points.mean(0), tri[:, 2] - points.mean(0)))
        self.add(points, faces if (volume > 0) == outward else faces[:, ::-1], finish)

    def lathe(self, profile, finish: Finish, segments: int = 24, axis: str = "z", cap_start: bool = False, cap_end: bool = False):
        profile = np.asarray(profile, float)
        a = np.linspace(0, 2 * math.pi, segments, endpoint=False)
        circle = np.stack([np.cos(a), np.sin(a)], -1)
        rings = np.concatenate([profile[:, None, :1] * circle[None], np.repeat(profile[:, None, 1:], segments, 1)], -1)
        n, m = rings.shape[:2]
        i, j = np.mgrid[0 : n - 1, 0:m]
        p, q, r, s = i * m + j, i * m + (j + 1) % m, (i + 1) * m + (j + 1) % m, (i + 1) * m + j
        faces = np.concatenate([np.stack([p, q, r], -1).reshape(-1, 3), np.stack([p, r, s], -1).reshape(-1, 3)])
        points = rings.reshape(-1, 3)
        if axis == "y":
            points = points[:, [1, 2, 0]]
        self.add(points, faces, finish)
        for closed, row, up in ((cap_start, 0, False), (cap_end, n - 1, True)):
            if closed:
                fan = np.stack([np.zeros(m - 2, int), np.arange(1, m - 1), np.arange(2, m)], -1)
                self.add(points[row * m : (row + 1) * m], fan if up else fan[:, ::-1], finish)

    def block(self, width: float, height: float, length: float, finish: Finish, bevel: float | None = None, taper: float = 1.0):
        b = min(width, height, length) * 0.16 if bevel is None else bevel
        w, h, l = width / 2, height / 2, length / 2

        def ring(z, inset, k):
            x, y = w * k - inset, h * k - inset
            return [[x - b, -y, z], [x, -y + b, z], [x, y - b, z], [x - b, y, z], [-x + b, y, z], [-x, y - b, z], [-x, -y + b, z], [-x + b, -y, z]]

        self.loft([ring(-l, b, 1), ring(-l + b, 0, 1), ring(l - b, 0, taper), ring(l, b, taper)], finish)

    def pipe(self, path, radius: float, finish: Finish, segments: int = 7):
        path = np.asarray(path, float)
        along = np.gradient(path, axis=0)
        along /= np.linalg.norm(along, axis=1, keepdims=True)
        side = np.cross(along[0], [0, 1, 0] if abs(along[0][1]) < 0.9 else [1, 0, 0])
        a = np.linspace(0, 2 * math.pi, segments, endpoint=False)
        rings = []
        for p, t in zip(path, along):
            side = side - (side @ t) * t
            side /= np.linalg.norm(side)
            rings.append(p + radius * (np.cos(a)[:, None] * side + np.sin(a)[:, None] * np.cross(t, side)))
        self.loft(rings, finish)

    def mesh(self) -> tuple[np.ndarray, np.ndarray, list[Finish], np.ndarray]:
        finishes = list(dict.fromkeys(f for f, _ in self.finishes))
        which = np.concatenate([np.full(n, finishes.index(f)) for f, n in self.finishes])
        return np.concatenate(self.points), np.concatenate(self.faces), finishes, which


def build_turret(kit: Kit, size: float, drop: float = 0.0):
    round_, hoops = (28, 5) if size > 0.05 else (14, 3) if size > 0.025 else (9, 0)
    with kit.at(frame_at(0, 0, 0, scale=size)):
        kit.lathe([[1.12, -0.5 - drop], [1.12, 0.12], [1.02, 0.2], [0.84, 0.2], [0.84, 0.34]], FRAME, round_, "y", cap_end=True)

        def ring(z, wide, crown, high):
            return [[wide * 0.86, 0.3, z], [wide, 0.45, z], [wide * 0.94, 0.3 + high * 0.62, z], [crown, 0.3 + high, z],
                    [-crown, 0.3 + high, z], [-wide * 0.94, 0.3 + high * 0.62, z], [-wide, 0.45, z], [-wide * 0.86, 0.3, z]]

        kit.loft([ring(-1.2, 0.55, 0.36, 0.5), ring(-0.95, 0.8, 0.56, 0.64), ring(0.3, 0.9, 0.62, 0.64), ring(1.12, 0.62, 0.42, 0.34)], ARMOUR)
        for x in (-0.3, 0.3):
            with kit.at(frame_at(x, 0.52, 0.8)):
                kit.block(0.34, 0.32, 0.8, FRAME, 0.05)
                kit.lathe([[0.14, 0.2], [0.14, 1.1], [0.095, 1.18], [0.085, 2.6], [0.125, 2.64], [0.125, 3.0], [0.06, 3.0], [0.05, 2.7]], GUNMETAL, round_ // 2 + 2)
                for i in range(hoops):
                    z = 1.35 + i * 0.22
                    kit.lathe([[0.09, z - 0.05], [0.14, z - 0.035], [0.14, z + 0.035], [0.09, z + 0.05]], STEEL, round_ // 2 + 2)
        for x in (-0.94, 0.94):
            with kit.at(frame_at(x, 0.62, -0.3)):
                kit.block(0.24, 0.2, 0.34, MID, 0.04)
        with kit.at(frame_at(0.28, 0.97, -0.5)):
            kit.lathe([[0.16, -0.05], [0.16, 0.04], [0.12, 0.07]], MID, round_ // 2 + 2, "y", cap_end=True)
        with kit.at(frame_at(-0.24, 0.98, -0.2)):
            kit.block(0.22, 0.12, 0.4, FRAME, 0.03)


def build_nozzle(kit: Kit, radius: float, length: float, glow: Kit, armour: Finish = ARMOUR, square: bool = False):
    if square:
        round_kit, round_glow = Kit(), Kit()
        build_nozzle(round_kit, radius, length, round_glow, armour)
        kit.merge(round_kit, True)
        with glow.at(np.linalg.inv(glow.matrix) @ kit.matrix):
            glow.merge(round_glow, True)
        return
    r = radius
    seg = 44 if r > 0.05 else 28
    bands = max(2, round(length / (r * 1.1)))
    sleeve = [[r * 0.9, 0.0], [r * 1.05, 0.05 * r]]
    for i in range(bands):
        a, b = length * i / bands + 0.09 * r, length * (i + 1) / bands
        sleeve += [[r * 1.12, a], [r * 1.12, b - 0.1 * r], [r * 1.05, b - 0.07 * r], [r * 1.05, b + 0.05 * r]]
    sleeve[-1:] = [[r * 1.0, length + 0.12 * r], [r * 0.86, length + 0.16 * r]]
    kit.lathe(sleeve, armour, seg)
    with kit.at(frame_at(0, 0, length)):
        kit.lathe([[0.86 * r, 0.16 * r], [0.83 * r, 0.04 * r], [0.77 * r, 0.04 * r]], GUNMETAL, seg)
        kit.lathe([[0.77 * r, 0.04 * r], [0.77 * r, 0.2 * r], [0.7 * r, 0.27 * r], [0.4 * r, 0.33 * r], [0.38 * r, 0.25 * r]], armour, seg)
        kit.lathe([[0.38 * r, 0.25 * r], [0.29 * r, 0.25 * r]], GUNMETAL, seg)
        kit.lathe([[0.29 * r, 0.25 * r], [0.29 * r, 0.36 * r], [0.23 * r, 0.41 * r]], FRAME, seg, cap_end=True)
        for i in range(8):
            with kit.at(frame_at(0, 0, 0.3 * r, roll=(i + 0.5) / 4 * math.pi)), kit.at(frame_at(0, 0.56 * r, 0)):
                kit.block(0.08 * r, 0.26 * r, 0.1 * r, FRAME, 0.015 * r)
    bell = [[r * (0.84 + 0.2 * t**0.62), -t * r * 0.85] for t in np.linspace(0, 1, 9)]
    kit.lathe([[r * 0.96, -r * 0.88], *bell[::-1]], STEEL, seg)
    kit.lathe([[r * 0.5, -r * 0.02], [r * 0.7, -r * 0.2], [r * 0.88, -r * 0.55], [r * 0.99, -r * 0.88]], GUNMETAL, seg)
    for t in (0.25, 0.62):
        hoop, z = r * (0.84 + 0.2 * t**0.62), -t * r * 0.85
        kit.lathe([[hoop, z - 0.05 * r], [hoop + 0.06 * r, z - 0.035 * r], [hoop + 0.06 * r, z + 0.035 * r], [hoop, z + 0.05 * r]], GUNMETAL, seg)
    for i in range(10):
        a = i / 10 * 2 * math.pi
        spoke = lambda reach, z, turn=0.0: [math.cos(a + turn) * reach * r, math.sin(a + turn) * reach * r, z * r]
        kit.pipe([spoke(1.1, 0.3), spoke(1.2, 0.12), spoke(1.17, -0.16), spoke(0.98, -0.26)], 0.03 * r, GUNMETAL, 5)
        kit.pipe([spoke(0.2, -0.16), spoke(0.62, -0.1, 0.25)], 0.035 * r, GUNMETAL, 5)
    kit.lathe([[0.004 * r, -0.62 * r], [0.12 * r, -0.5 * r], [0.21 * r, -0.28 * r], [0.22 * r, 0]], STEEL, 18)
    a = np.linspace(0, 2 * math.pi, seg, endpoint=False)
    disc = np.concatenate([[[0, 0, -0.03 * r]], np.stack([np.cos(a) * r * 0.66, np.sin(a) * r * 0.66, np.full(seg, -0.03 * r)], -1)])
    with glow.at(np.linalg.inv(glow.matrix) @ kit.matrix):
        glow.add(disc, [[0, (i + 1) % seg + 1, i + 1] for i in range(seg)], LAMP)


def build_hatch(kit: Kit, width: float, length: float):
    t = 0.12 * min(width, length)
    for x in (-1, 1):
        with kit.at(frame_at(x * (width / 2), 0, 0)):
            kit.block(t, t * 1.3, length + t, ARMOUR, t * 0.2)
    for z in (-1, 1):
        with kit.at(frame_at(0, 0, z * length / 2)):
            kit.block(width, t * 1.3, t, ARMOUR, t * 0.2)
    with kit.at(frame_at(0, -t * 0.3, 0)):
        kit.block(width, t * 0.7, length, VOID, t * 0.1)
    slats = max(4, int(length / (0.15 * min(width, length))))
    for i in range(slats):
        with kit.at(frame_at(0, 0.12 * t, (i + 0.5) / slats * length - length / 2)):
            kit.block(width, t * 0.5, length / slats * 0.5, GUNMETAL, t * 0.08)


def build_antenna(kit: Kit, height: float):
    h = height
    kit.pipe([[0, -0.1 * h, 0], [0, 0.5 * h, -0.03 * h], [0, h, -0.07 * h]], 0.018 * h, GUNMETAL, 7)
    for x in (-1, 1):
        kit.pipe([[x * 0.16 * h, -0.05 * h, -0.12 * h], [0, 0.55 * h, -0.04 * h]], 0.012 * h, GUNMETAL, 5)
        kit.pipe([[0, 0.5 * h, -0.03 * h], [x * 0.24 * h, 0.54 * h, -0.03 * h]], 0.01 * h, STEEL, 5)
        kit.pipe([[x * 0.24 * h, 0.42 * h, -0.03 * h], [x * 0.24 * h, 0.7 * h, -0.03 * h]], 0.007 * h, STEEL, 5)
    with kit.at(frame_at(0, 0.62 * h, 0.03 * h)):
        kit.block(0.36 * h, 0.16 * h, 0.03 * h, FRAME, 0.006 * h)
