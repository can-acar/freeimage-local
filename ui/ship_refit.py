import argparse
import math
import time
from typing import NamedTuple

import cv2
import numba
import numpy as np
import pyfqmr
import trimesh
import xatlas
from PIL import Image
from scipy import ndimage, stats
from skimage.measure import marching_cubes

from ship_kit import ARMOUR, FRAME, GUNMETAL, LAMP, MID, STEEL, Finish, Kit, build_antenna, build_hatch, build_nozzle, build_turret, corner_normals, shaped_radius, squared

SHEET_PIXELS = 1100
TEXTURE_SIZE = 4096
CANOPY_SHARE = 0.01
LEAST_RIM = 0.5
FACED = math.cos(math.radians(20))
MACHINERY = np.array([0.25, 0.265, 0.29])
PALE_HULL = 0.56
MOST_INKED, MOST_CIRCLES = 0.55, 4000
NAVY = np.array([0.15, 0.215, 0.31])
RUN_OFF = np.array([0.45, 0.6, 0.72])


@numba.njit(cache=True)
def raster(tri: np.ndarray, depth: np.ndarray, width: int, height: int):
    face = np.full((height, width), -1, np.int32)
    near = np.full((height, width), np.inf, np.float32)
    bary = np.zeros((height, width, 2), np.float32)
    for f in range(len(tri)):
        ax, ay, bx, by, cx, cy = tri[f, 0, 0], tri[f, 0, 1], tri[f, 1, 0], tri[f, 1, 1], tri[f, 2, 0], tri[f, 2, 1]
        det = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(det) < 1e-12:
            continue
        x0, x1 = max(int(np.floor(min(ax, bx, cx))), 0), min(int(np.ceil(max(ax, bx, cx))), width - 1)
        y0, y1 = max(int(np.floor(min(ay, by, cy))), 0), min(int(np.ceil(max(ay, by, cy))), height - 1)
        for y in range(y0, y1 + 1):
            for x in range(x0, x1 + 1):
                px, py = x + 0.5 - cx, y + 0.5 - cy
                l0 = ((by - cy) * px + (cx - bx) * py) / det
                l1 = ((cy - ay) * px + (ax - cx) * py) / det
                l2 = 1.0 - l0 - l1
                if l0 < -1e-4 or l1 < -1e-4 or l2 < -1e-4:
                    continue
                d = l0 * depth[f, 0] + l1 * depth[f, 1] + l2 * depth[f, 2]
                if d < near[y, x]:
                    near[y, x] = d
                    face[y, x] = f
                    bary[y, x, 0] = l0
                    bary[y, x, 1] = l1
    return face, near, bary


@numba.njit(cache=True)
def hash3(x, y, z):
    h = (x * 374761393 + y * 668265263 + z * 2147483647) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
    return ((h ^ (h >> 16)) & 0xFFFF) / 65535.0


@numba.njit(cache=True, parallel=True)
def value_noise(points: np.ndarray, scale: np.ndarray, octaves: int) -> np.ndarray:
    out = np.empty(len(points), np.float32)
    for i in numba.prange(len(points)):
        total, weight, norm = 0.0, 1.0, 0.0
        fx, fy, fz = points[i, 0] * scale[0] + 71.3, points[i, 1] * scale[1] + 37.7, points[i, 2] * scale[2] + 53.1
        for _ in range(octaves):
            ix, iy, iz = int(np.floor(fx)), int(np.floor(fy)), int(np.floor(fz))
            tx, ty, tz = fx - ix, fy - iy, fz - iz
            tx, ty, tz = tx * tx * (3 - 2 * tx), ty * ty * (3 - 2 * ty), tz * tz * (3 - 2 * tz)
            acc = 0.0
            for dx in range(2):
                for dy in range(2):
                    for dz in range(2):
                        w = (tx if dx else 1 - tx) * (ty if dy else 1 - ty) * (tz if dz else 1 - tz)
                        acc += w * hash3(ix + dx, iy + dy, iz + dz)
            total += acc * weight
            norm += weight
            weight *= 0.5
            fx, fy, fz = fx * 2.03 + 11.7, fy * 2.03 + 5.3, fz * 2.03 + 8.9
        out[i] = total / norm
    return out


@numba.njit(cache=True, parallel=True)
def gather_openness(points, normals, axis_u, axis_v, axis_d, near, scale, half, bias, light, total):
    size = near.shape[0]
    for i in numba.prange(len(points)):
        facing = -(normals[i, 0] * axis_d[0] + normals[i, 1] * axis_d[1] + normals[i, 2] * axis_d[2])
        if facing <= 0.02:
            continue
        px = points[i, 0] + normals[i, 0] * bias
        py = points[i, 1] + normals[i, 1] * bias
        pz = points[i, 2] + normals[i, 2] * bias
        u = int((px * axis_u[0] + py * axis_u[1] + pz * axis_u[2]) * scale + half)
        v = int((px * axis_v[0] + py * axis_v[1] + pz * axis_v[2]) * scale + half)
        total[i] += facing
        if u < 0 or v < 0 or u >= size or v >= size:
            light[i] += facing
        elif near[v, u] >= px * axis_d[0] + py * axis_d[1] + pz * axis_d[2] - bias:
            light[i] += facing


def sphere_directions(count: int) -> np.ndarray:
    y = 1 - 2 * (np.arange(count) + 0.5) / count
    a = np.arange(count) * math.pi * (3 - math.sqrt(5))
    return np.stack([np.cos(a) * np.sqrt(1 - y * y), y, np.sin(a) * np.sqrt(1 - y * y)], axis=1)


def openness(points: np.ndarray, normals: np.ndarray, triangles: np.ndarray, directions: int = 96, size: int = 1024) -> np.ndarray:
    points, normals = points.astype(np.float32), normals.astype(np.float32)
    light, total = np.zeros(len(points), np.float32), np.zeros(len(points), np.float32)
    reach = float(np.linalg.norm(triangles.reshape(-1, 3), axis=1).max()) * 1.02
    scale, half = size / (2 * reach), size / 2
    for d in sphere_directions(directions).astype(np.float32):
        u = np.cross(d, [0, 1, 0] if abs(d[1]) < 0.9 else [1, 0, 0]).astype(np.float32)
        u /= np.linalg.norm(u)
        v = np.cross(d, u).astype(np.float32)
        screen = np.stack([triangles @ u, triangles @ v], axis=-1) * scale + half
        _, near, _ = raster(screen.astype(np.float64), (triangles @ d).astype(np.float64), size, size)
        gather_openness(points, normals, u, v, d, near, scale, half, 0.006, light, total)
    return light / np.maximum(total, 1e-4)


@numba.njit(cache=True)
def filter_normals(normals, areas, centres, neighbours, sigma_n, sigma_c, rounds):
    current = normals.copy()
    for _ in range(rounds):
        following = np.empty_like(current)
        for f in range(len(current)):
            sx = current[f, 0] * areas[f]
            sy = current[f, 1] * areas[f]
            sz = current[f, 2] * areas[f]
            for k in range(neighbours.shape[1]):
                g = neighbours[f, k]
                if g < 0:
                    break
                dn = (current[f, 0] - current[g, 0]) ** 2 + (current[f, 1] - current[g, 1]) ** 2 + (current[f, 2] - current[g, 2]) ** 2
                dc = (centres[f, 0] - centres[g, 0]) ** 2 + (centres[f, 1] - centres[g, 1]) ** 2 + (centres[f, 2] - centres[g, 2]) ** 2
                w = areas[g] * np.exp(-dn / (2 * sigma_n**2) - dc / (2 * sigma_c**2))
                sx += current[g, 0] * w
                sy += current[g, 1] * w
                sz += current[g, 2] * w
            length = max(np.sqrt(sx * sx + sy * sy + sz * sz), 1e-12)
            following[f, 0], following[f, 1], following[f, 2] = sx / length, sy / length, sz / length
        current = following
    return current


@numba.njit(cache=True)
def pull_vertices(vertices, faces, normals, rounds):
    v = vertices.copy()
    for _ in range(rounds):
        shift = np.zeros_like(v)
        count = np.zeros(len(v))
        for f in range(len(faces)):
            a, b, c = faces[f, 0], faces[f, 1], faces[f, 2]
            for corner in (a, b, c):
                d = 0.0
                for axis in range(3):
                    d += normals[f, axis] * ((v[a, axis] + v[b, axis] + v[c, axis]) / 3 - v[corner, axis])
                for axis in range(3):
                    shift[corner, axis] += normals[f, axis] * d
                count[corner] += 1
        for i in range(len(v)):
            if count[i] > 0:
                for axis in range(3):
                    v[i, axis] += shift[i, axis] / count[i]
    return v


def face_neighbours(faces: np.ndarray, vertex_count: int, limit: int = 20) -> np.ndarray:
    order = np.argsort(faces.reshape(-1), kind="stable")
    corner_vertex, corner_face = faces.reshape(-1)[order], np.repeat(np.arange(len(faces)), 3)[order]
    start = np.searchsorted(corner_vertex, np.arange(vertex_count + 1))
    table = np.full((len(faces), limit), -1, np.int64)
    for f, corners in enumerate(faces):
        around = np.unique(np.concatenate([corner_face[start[c] : start[c + 1]] for c in corners]))
        around = around[around != f][:limit]
        table[f, : len(around)] = around
    return table


def flatten_ripples(vertices: np.ndarray, faces: np.ndarray, max_shift: float = 0.012) -> np.ndarray:
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    spread = float(np.median(mesh.edges_unique_length)) * 1.6
    goal = filter_normals(mesh.face_normals.copy(), mesh.area_faces, mesh.triangles_center, face_neighbours(faces, len(vertices)), 0.38, spread, 14)
    shift = pull_vertices(vertices.astype(np.float64), faces, goal, 12) - vertices
    edges, uses = np.unique(mesh.edges_sorted, axis=0, return_counts=True)
    shift[edges[uses == 1]] = 0
    length = np.linalg.norm(shift, axis=1, keepdims=True)
    return vertices + shift * np.minimum(1.0, max_shift / np.maximum(length, 1e-9))


class View:

    def __init__(self, triangles: np.ndarray, normals: np.ndarray, forward: list, right: list, up: list, cell: float = 0.004):
        self.right, self.up, self.forward, self.cell = np.array(right, float), np.array(up, float), np.array(forward, float), cell
        u, v = triangles @ self.right, triangles @ self.up
        self.u0, self.v0 = u.min() - 4 * cell, v.min() - 4 * cell
        width, height = int((u.max() - self.u0) / cell) + 5, int((v.max() - self.v0) / cell) + 5
        screen = np.stack([(u - self.u0) / cell, (v - self.v0) / cell], axis=-1)
        self.face, self.depth, bary = raster(screen, triangles @ self.forward, width, height)
        self.hit = self.face >= 0
        weights = np.concatenate([bary, 1 - bary.sum(axis=-1, keepdims=True)], axis=-1)
        self.normal = np.where(self.hit[..., None], normals[self.face], 0)
        self.point = np.where(self.hit[..., None], (triangles[self.face] * weights[..., None]).sum(axis=2), 0)

    def pixel(self, u: float, v: float) -> tuple[int, int]:
        return int((v - self.v0) / self.cell), int((u - self.u0) / self.cell)

    def roughness(self, radius: float) -> tuple[np.ndarray, np.ndarray]:
        size = max(3, 2 * int(radius / self.cell) + 1)
        mean = lambda a: cv2.blur(a, (size, size), borderType=cv2.BORDER_REPLICATE)
        ground = float(self.depth[self.hit].max()) + 1.0
        z = np.where(self.hit, self.depth, ground).astype(np.float64)
        rows, cols = np.mgrid[0 : z.shape[0], 0 : z.shape[1]].astype(np.float64) * self.cell
        var = (size**2 - 1) / 12 * self.cell**2
        mz = mean(z)
        slope_u = (mean(z * cols) - mz * mean(cols)) / var
        slope_v = (mean(z * rows) - mz * mean(rows)) / var
        residual = mean(z * z) - mz * mz - (slope_u**2 + slope_v**2) * var
        return np.sqrt(np.maximum(residual, 0)), np.hypot(slope_u, slope_v)

    def seat(self, u: float, v: float, radius: float) -> np.ndarray | None:
        r, c = self.pixel(u, v)
        k = max(1, int(radius / self.cell))
        window = (slice(max(r - k, 0), r + k + 1), slice(max(c - k, 0), c + k + 1))
        hit = self.hit[window]
        if hit.mean() < 0.8:
            return None
        points = self.point[window][hit]
        centre = points.mean(axis=0)
        _, _, axes = np.linalg.svd(points[:: max(1, len(points) // 400)] - centre, full_matrices=False)
        normal = axes[2] * (-1 if axes[2] @ self.forward > 0 else 1)
        ahead = np.array([0.0, 0.0, 1.0]) - normal[2] * normal
        if np.linalg.norm(ahead) < 0.2:
            ahead = np.array([0.0, 1.0, 0.0]) - normal[1] * normal
        ahead /= np.linalg.norm(ahead)
        frame = np.eye(4)
        frame[:3, :3] = np.stack([np.cross(normal, ahead), normal, ahead], axis=1)
        frame[:3, 3] = centre
        return frame


    def upright(self, u: float, v: float, size: float) -> tuple[np.ndarray, float] | None:
        r, c = self.pixel(u, v)
        reach = int(3.8 * size / self.cell) + 1
        window = (slice(max(r - reach, 0), r + reach + 1), slice(max(c - reach, 0), c + reach + 1))
        hit, height = self.hit[window], -self.depth[window]
        ahead, across = (np.indices(hit.shape) + np.array([window[0].start - r, window[1].start - c])[:, None, None]) * self.cell / size
        base = np.hypot(ahead, across) < 1.2
        if not hit[base].all():
            return None
        deck, drop = height[base].max(), np.ptp(height[base]) / size
        guns = (np.abs(across) < 0.6) & (ahead > 0)
        if drop > 1.6 or not hit[guns].all() or height[guns].max() > deck + 0.25 * size:
            return None
        frame = np.eye(4)
        frame[:3, :3] = np.stack([np.cross(-self.forward, [0, 0, 1]), -self.forward, [0, 0, 1]], axis=1)
        frame[:3, 3] = self.right * u + self.up * v - self.forward * deck
        return frame, drop


def ship_views(vertices: np.ndarray, faces: np.ndarray) -> dict[str, View]:
    triangles = vertices[faces]
    normals = trimesh.Trimesh(vertices, faces, process=False).face_normals
    looks = {
        "top": ([0, -1, 0], [1, 0, 0], [0, 0, 1]),
        "bottom": ([0, 1, 0], [1, 0, 0], [0, 0, 1]),
        "port": ([-1, 0, 0], [0, 0, 1], [0, 1, 0]),
        "starboard": ([1, 0, 0], [0, 0, 1], [0, 1, 0]),
        "bow": ([0, 0, -1], [1, 0, 0], [0, 1, 0]),
        "stern": ([0, 0, 1], [1, 0, 0], [0, 1, 0]),
    }
    return {name: View(triangles, normals, *look) for name, look in looks.items()}


def tail_section(vertices: np.ndarray, faces: np.ndarray, z: float, cell: float) -> tuple[np.ndarray, np.ndarray]:
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    segments = trimesh.intersections.mesh_plane(mesh, [0, 0, 1], [0, 0, z])[:, :, :2]
    lo = vertices[:, :2].min(axis=0) - 4 * cell
    width, height = (np.ptp(vertices[:, :2], axis=0) / cell).astype(int) + 9
    image = np.zeros((height, width), np.uint8)
    cv2.polylines(image, list(((segments - lo) / cell * 16).round().astype(np.int32)), False, 255, 1, cv2.LINE_8, 4)
    return image > 0, lo


def ribbed(line: np.ndarray, reach: float) -> np.ndarray:
    near = cv2.dilate(line.astype(np.float32), np.ones((3, 3)))
    return cv2.blur(near, (2 * int(reach) + 1,) * 2, borderType=cv2.BORDER_CONSTANT) > MOST_INKED


def engine_rims(vertices: np.ndarray, faces: np.ndarray, cell: float = 0.004) -> tuple[list, list]:
    lo, hi = vertices.min(axis=0), vertices.max(axis=0)
    length = hi[2] - lo[2]
    sections = []
    for z in lo[2] + length * np.arange(0.01, 0.26, 0.01):
        line, corner = tail_section(vertices, faces, z, cell)
        line &= ~ribbed(line, 0.062 * length / 3.6 / cell)
        if line.any():
            sections.append((z, corner, ndimage.distance_transform_edt(~line).astype(np.float32)))
    return engines_shaped(sections, lo[2], length, cell, False), engines_shaped(sections, lo[2], length, cell, True)


def rim_share(vertices: np.ndarray, faces: np.ndarray, engine: tuple) -> float:
    x, y, r, back, front, square = engine
    triangles, shares = vertices[faces], []
    for side in (x, -x):
        near = triangles[around_engine(triangles, side, y, r, front)]
        mesh = trimesh.Trimesh(near.reshape(-1, 3), np.arange(3 * len(near)).reshape(-1, 3), process=False)
        points, on = trimesh.sample.sample_surface(mesh, 60_000, seed=0)
        out, normals = points[:, :2] - [side, y], mesh.face_normals[on][:, :2]
        reach, slant, outward = np.linalg.norm(out, axis=1), np.linalg.norm(normals, axis=1), np.einsum("ij,ij->i", normals, out)
        faced = (np.abs(normals).max(axis=1) > FACED * slant) & (outward > 0.5 * reach) if square else outward > FACED * reach * slant
        on_rim = faced & (slant > 0.85) & (np.abs(shaped_radius(out[:, 0], out[:, 1], square) / r - 1) < 0.12) & (points[:, 2] > back) & (points[:, 2] < front)
        sector = ((np.arctan2(out[on_rim, 1], out[on_rim, 0]) / np.pi + 1) * 18).astype(int) % 36
        slab = ((points[on_rim, 2] - back) / (front - back) * 8).astype(int)
        shares.append(len(np.unique(sector + 36 * slab)) / (36 * 8))
    return float(np.mean(shares))


def outer_box(vertices: np.ndarray, faces: np.ndarray, box: tuple) -> tuple[float, tuple]:
    share = rim_share(vertices, faces, box)
    if share >= LEAST_RIM:
        return share, box
    x, y, r, *rest = box
    grown = [(x, y, r * k, *rest) for k in (1.1, 1.2, 1.3, 1.4)]
    return max([(share, box), *((rim_share(vertices, faces, e), e) for e in grown)])


def find_engines(vertices: np.ndarray, faces: np.ndarray) -> list[tuple[float, float, float, float, float, bool]]:
    rounds, squares = engine_rims(vertices, faces)
    ring, box = (max((e for e in engines if e[0]), key=lambda e: e[2], default=None) for engines in (rounds, squares))
    if box is None or ring is not None and max(abs(abs(ring[0]) - abs(box[0])), abs(ring[1] - box[1])) > 0.5 * box[2]:
        return rounds
    as_ring, (as_box, _) = rim_share(vertices, faces, ring) if ring else 0.0, outer_box(vertices, faces, box)
    print(f"engine shape: round {as_ring:.2f}, square {as_box:.2f}")
    if as_box < max(LEAST_RIM, as_ring - 0.02):
        return rounds
    squares = [box for share, box in (outer_box(vertices, faces, e) for e in squares) if share >= LEAST_RIM]
    return squares + [e for e in rounds if all(max(abs(e[0] - q[0]), abs(e[1] - q[1])) > 0.9 * (e[2] + q[2]) for q in squares)]


def engines_shaped(sections: list, tail: float, length: float, cell: float, square: bool) -> list[tuple[float, float, float, float, float, bool]]:
    angles = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    outline = np.stack([np.sin(angles), np.cos(angles)], axis=1)
    outline = (squared(outline) if square else outline).T
    seen = []
    for z, corner, gap in sections:
        for radius in np.arange(0.03, 0.26, 0.004) * length / 3.6:
            r = radius / cell
            ring = np.zeros((2 * int(r + 3) + 1,) * 2, np.float32)
            at = np.round(int(r + 3) + r * outline).astype(int)
            np.add.at(ring, (at[0], at[1]), 1 / len(angles))
            cover = cv2.filter2D((gap <= max(1.5, 0.07 * r)).astype(np.float32), -1, ring, borderType=cv2.BORDER_CONSTANT)
            peak = (cover == ndimage.maximum_filter(cover, size=int(r) | 1)) & (cover > 0.8)
            for row, col in np.argwhere(peak):
                seen.append((*(corner + np.array([col, row]) * cell), radius, z, float(cover[row, col])))
    found = []
    pool = np.array(seen).reshape(-1, 5)
    pool = pool[np.sort(np.argsort(-pool[:, 4], kind="stable")[:MOST_CIRCLES])]
    while len(pool):
        support = np.array([
            sum({round(float(q[3]), 4): q[4] for q in pool[(np.hypot(pool[:, 0] - p[0], pool[:, 1] - p[1]) < 0.3 * p[2]) & (abs(pool[:, 2] - p[2]) < 0.22 * p[2])]}.values()) * p[2] ** 0.5
            for p in pool
        ])
        p = pool[support.argmax()]
        same = (np.hypot(pool[:, 0] - p[0], pool[:, 1] - p[1]) < 0.3 * p[2]) & (abs(pool[:, 2] - p[2]) < 0.22 * p[2])
        depths = pool[same, 3]
        if len(np.unique(depths)) >= 4 and depths.min() < tail + 0.12 * length:
            found.append((*np.median(pool[same, :3], axis=0), depths.min(), depths.max()))
        pool = pool[np.hypot(pool[:, 0] - p[0], pool[:, 1] - p[1]) > 0.8 * (pool[:, 2] + p[2])]
    engines = []
    used = set()
    for i, (x, y, r, back, front) in enumerate(found):
        if i in used:
            continue
        if abs(x) < 0.35 * r:
            engines.append((0.0, y, r, back, front, square))
            continue
        twin = next((j for j, q in enumerate(found) if j not in used and j != i and math.hypot(q[0] + x, q[1] - y) < 0.6 * r and abs(q[2] - r) < 0.35 * r), None)
        if twin is None:
            continue
        used.add(twin)
        x, y, r = (abs(x) + abs(found[twin][0])) / 2, (y + found[twin][1]) / 2, (r + found[twin][2]) / 2
        back, front = min(back, found[twin][3]), max(front, found[twin][4])
        engines += [(x, y, r, back, front, square), (-x, y, r, back, front, square)]
    return engines


@numba.njit(cache=True, parallel=True)
def sample_sheet(sheet: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    out = np.empty(len(u), np.float32)
    height, width = sheet.shape
    for i in numba.prange(len(u)):
        x, y = min(max(u[i] - 0.5, 0.0), width - 1.001), min(max(v[i] - 0.5, 0.0), height - 1.001)
        c, r = int(x), int(y)
        fx, fy = x - c, y - r
        out[i] = (sheet[r, c] * (1 - fx) + sheet[r, c + 1] * fx) * (1 - fy) + (sheet[r + 1, c] * (1 - fx) + sheet[r + 1, c + 1] * fx) * fy
    return out


class PanelSheet:

    def __init__(self, width: float, height: float, u0: float, v0: float, panel: float, seed: int):
        self.u0, self.v0 = u0, v0
        self.random = np.random.default_rng(seed)
        shape = (int(height * SHEET_PIXELS) + 2, int(width * SHEET_PIXELS) + 2)
        self.number, groove = np.zeros(shape, np.int32), np.zeros(shape, np.uint8)
        self.rects: list[tuple[float, float, float, float]] = []
        self.cut(0.0, 0.0, width, height, panel, groove)
        self.groove = cv2.GaussianBlur(groove, (0, 0), 0.9).astype(np.float32) / 255
        self.tone = self.random.normal(0, 1, len(self.rects)).clip(-2, 2)

    def cut(self, a0, b0, a1, b1, panel, groove):
        wide, tall = a1 - a0, b1 - b0
        if max(wide, tall) > panel and (self.random.random() > 0.08 or max(wide, tall) > 2.2 * panel):
            share = self.random.uniform(0.34, 0.66)
            if wide > tall * self.random.uniform(0.75, 1.35):
                self.cut(a0, b0, a0 + wide * share, b1, panel, groove)
                self.cut(a0 + wide * share, b0, a1, b1, panel, groove)
            else:
                self.cut(a0, b0, a1, b0 + tall * share, panel, groove)
                self.cut(a0, b0 + tall * share, a1, b1, panel, groove)
            return
        P = SHEET_PIXELS
        corner = lambda a, b: (int(round(a * P)), int(round(b * P)))
        cv2.rectangle(self.number, corner(a0, b0), corner(a1, b1), len(self.rects), -1)
        cv2.rectangle(groove, corner(a0, b0), corner(a1, b1), 255, 4)
        self.rects.append((a0 + self.u0, b0 + self.v0, a1 + self.u0, b1 + self.v0))
        small, pick = min(wide, tall), self.random.random()
        if small < 0.05:
            return
        m = small * 0.16
        if pick < 0.3:
            cv2.rectangle(groove, corner(a0 + m, b0 + m), corner(a1 - m, b1 - m), 120, 2)
        elif pick < 0.42:
            count = 5
            for i in range(count):
                b = b0 + tall * (0.3 + 0.4 * i / (count - 1))
                cv2.line(groove, corner(a0 + wide * 0.3, b), corner(a0 + wide * 0.7, b), 200, 3)
        elif pick < 0.6:
            for a in np.arange(a0 + m, a1 - m * 0.5, 0.02):
                for b in (b0 + m * 0.6, b1 - m * 0.6):
                    cv2.circle(groove, corner(a, b), 2, 150, -1)

    def lookup(self, u, v):
        x, y = (u - self.u0) * SHEET_PIXELS, (v - self.v0) * SHEET_PIXELS
        r, c = np.clip(y.astype(int), 0, self.number.shape[0] - 1), np.clip(x.astype(int), 0, self.number.shape[1] - 1)
        return self.number[r, c]

    def depth(self, u, v):
        return sample_sheet(self.groove, ((u - self.u0) * SHEET_PIXELS).astype(np.float32), ((v - self.v0) * SHEET_PIXELS).astype(np.float32))


class PanelPlan:

    SIDES = 5
    STRIDE = 100_000

    def __init__(self, vertices: np.ndarray, panel: float, seed: int):
        lo, hi = vertices.min(axis=0) - 0.02, vertices.max(axis=0) + 0.02
        half = max(-lo[0], hi[0])
        size = hi - lo
        self.bow = (lo[2], hi[2])
        self.sheets = [
            PanelSheet(half, size[2], 0.0, lo[2], panel, seed),
            PanelSheet(half, size[2], 0.0, lo[2], panel * 1.25, seed + 1),
            PanelSheet(size[2], size[1], lo[2], lo[1], panel, seed + 2),
            PanelSheet(half, size[1], 0.0, lo[1], panel * 0.8, seed + 3),
            PanelSheet(half, size[1], 0.0, lo[1], panel * 0.8, seed + 4),
        ]

    @staticmethod
    def side_of(normals: np.ndarray) -> np.ndarray:
        weight = np.abs(normals) * [1.0, 1.15, 0.9]
        axis = weight.argmax(axis=1)
        return np.select([(axis == 1) & (normals[:, 1] > 0), axis == 1, axis == 0, normals[:, 2] > 0], [0, 1, 2, 3], 4).astype(np.int8)

    @staticmethod
    def flat(points: np.ndarray, side: int):
        if side == 2:
            return points[:, 2], points[:, 1]
        return np.abs(points[:, 0]), points[:, 2 if side < 2 else 1]

    def number(self, points: np.ndarray, sides: np.ndarray) -> np.ndarray:
        out = np.zeros(len(points), np.int64)
        for side, sheet in enumerate(self.sheets):
            at = sides == side
            out[at] = side * self.STRIDE + sheet.lookup(*self.flat(points[at], side))
        return out

    def depth(self, points: np.ndarray, sides: np.ndarray) -> np.ndarray:
        out = np.zeros(len(points), np.float32)
        for side, sheet in enumerate(self.sheets):
            at = sides == side
            out[at] = sheet.depth(*self.flat(points[at], side))
        return out


def luma(rgb: np.ndarray) -> np.ndarray:
    return rgb @ np.array([0.299, 0.587, 0.114])


def smoothstep(a: float, b: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def vividness(rgb: np.ndarray) -> np.ndarray:
    top = rgb.max(axis=1)
    smear = (rgb[:, 0] > rgb[:, 2]) & (top < 0.5)
    return smoothstep(0.32, 0.48, (top - rgb.min(axis=1)) / np.maximum(top, 0.05)) * ~smear


def texture_at(image: np.ndarray, uv: np.ndarray) -> np.ndarray:
    height, width = image.shape[:2]
    return image[np.clip(((1 - uv[:, 1]) * height).astype(int), 0, height - 1), np.clip((uv[:, 0] * width).astype(int), 0, width - 1)]


def panel_colours(numbers: np.ndarray, rgb: np.ndarray, plan: PanelPlan, bare: bool, hull_tone: float) -> np.ndarray:
    light = luma(rgb)
    order = np.lexsort((light, numbers))
    keys, first, count = np.unique(numbers[order], return_index=True, return_counts=True)
    colour = np.stack([rgb[order[np.minimum(first + (count * q).astype(int), first + count - 1)]] for q in (0.45, 0.55, 0.65)]).mean(axis=0)
    level = luma(colour)
    typical = np.average(level, weights=count)
    tone = np.concatenate([np.pad(s.tone, (0, plan.STRIDE - len(s.tone))) for s in plan.sheets])[keys]
    contrast = 1.1 * PALE_HULL / hull_tone
    goal = (np.clip(PALE_HULL + contrast * (level - typical), 0.2, 0.8) + 0.03 * tone - 0.2 * (tone > 1.25)) * hull_tone / PALE_HULL
    grey = level[:, None]
    vivid = vividness(colour)
    cool = np.array([0.985, 1.0, 1.02])
    colour = (grey * cool + (colour - grey * cool) * vivid[:, None]) * (goal / np.maximum(level, 0.05))[:, None]
    table = np.full((plan.SIDES * plan.STRIDE, 3), hull_tone)
    table[keys] = np.clip(colour, 0.03, 0.9)
    if bare:
        for side, sheet in enumerate(plan.sheets[:3]):
            a, b, c, d = np.array(sheet.rects).T
            along, out = ((a + c) / 2, 0.0) if side == 2 else ((b + d) / 2, (a + c) / 2)
            ship = (along + 0.35 * out - plan.bow[0]) / np.ptp(plan.bow)
            for band, paint in (((0.77, 0.86), NAVY), ((0.12, 0.17), NAVY)):
                number = np.flatnonzero((ship > band[0]) & (ship < band[1]))
                table[side * plan.STRIDE + number] = paint * (1 + 0.06 * sheet.tone[number, None])
    return table


def vertex_convexity(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    a, b = mesh.edges_unique.T
    total, count = np.zeros_like(vertices), np.zeros(len(vertices))
    for i, j in ((a, b), (b, a)):
        np.add.at(total, i, vertices[j])
        np.add.at(count, i, 1)
    away = vertices - total / np.maximum(count, 1)[:, None]
    return np.einsum("ij,ij->i", away, mesh.vertex_normals) / np.median(mesh.edges_unique_length)


def paint_hull(vertices, faces, corner_uv, corner_nrm, skin, plan: PanelPlan, colours: np.ndarray, occluders: np.ndarray, machinery: np.ndarray) -> dict[str, Image.Image]:
    size = TEXTURE_SIZE
    screen = np.stack([corner_uv[..., 0] * size, (1 - corner_uv[..., 1]) * size], axis=-1).astype(np.float64)
    face, _, bary = raster(screen, np.zeros((len(faces), 3)), size, size)
    valid = face >= 0
    fid = face[valid]
    weights = np.concatenate([bary[valid], 1 - bary[valid].sum(axis=1, keepdims=True)], axis=1).astype(np.float32)
    blend = lambda corners: np.einsum("ij,ij...->i...", weights, corners[fid])
    triangles = vertices[faces].astype(np.float32)
    points, normals = blend(triangles), blend(corner_nrm.reshape(-1, 3, 3))
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-6)
    flat_normals = trimesh.Trimesh(vertices, faces, process=False).face_normals
    sides = plan.side_of(flat_normals)[fid]
    numbers = plan.number(points, sides)

    original, emissive = skin.texels(points, valid)
    coat = (colours[numbers] * skin.zones(points, normals)).astype(np.float32)
    level = luma(original)
    accent = vividness(original) * smoothstep(0.14, 0.24, level)
    coat = coat + (original - coat) * accent[:, None]

    blotch = value_noise(points, np.array([5.0, 5.0, 5.0]), 4)
    streak = value_noise(points, np.array([90.0, 90.0, 5.0]), 3)
    fine = value_noise(points, np.array([160.0, 160.0, 160.0]), 3)
    drip = value_noise(points, np.array([70.0, 4.0, 70.0]), 3)
    open_sky = openness(points, normals, occluders)
    machine = blend(machinery[faces].astype(np.float32))
    coat += (MACHINERY * (0.7 + 0.6 * blotch[:, None]) - coat) * machine[:, None]
    groove = plan.depth(points, sides) * (1 - 0.7 * machine)
    coat *= (0.92 + 0.16 * blotch)[:, None]
    coat *= (1 - 0.2 * smoothstep(0.52, 0.8, streak) * smoothstep(0.4, 0.65, blotch))[:, None]
    coat *= 1 - (0.6 * smoothstep(0.5, 0.78, drip) * (1 - np.abs(normals[:, 1])))[:, None] * RUN_OFF
    coat *= (1 - 0.62 * groove)[:, None]
    coat *= (0.42 + 0.58 * smoothstep(0.1, 0.85, open_sky))[:, None]
    edge = blend(vertex_convexity(vertices, faces)[faces].astype(np.float32))
    chip = smoothstep(0.0, 0.06, 1.5 * np.clip(edge - 0.12, 0, 0.45) + 0.1 * groove - (1 - fine) * 0.75) * (1 - machine)
    coat += 0.35 * coat * chip[:, None]

    rough = np.clip(0.5 + 0.24 * (blotch - 0.5) + 0.2 * (fine - 0.5) + 0.2 * groove + 0.12 * machine - 0.14 * chip, 0.2, 0.95)
    metal = np.clip(0.18 + 0.62 * chip + 0.4 * machine, 0, 0.9)

    e1, e2 = triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    d1, d2 = corner_uv[:, 1] - corner_uv[:, 0], corner_uv[:, 2] - corner_uv[:, 0]
    det = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]
    det = np.where(np.abs(det) > 1e-14, det, 1e-14)[:, None]
    along_u = ((e1 * d2[:, 1:] - e2 * d1[:, 1:]) / det).astype(np.float32)[fid]
    along_v = ((e2 * d1[:, :1] - e1 * d2[:, :1]) / det).astype(np.float32)[fid]
    step = 0.0009
    slope = []
    for axis in (along_u, along_v):
        axis = axis - normals * np.einsum("ij,ij->i", axis, normals)[:, None]
        axis /= np.maximum(np.linalg.norm(axis, axis=1, keepdims=True), 1e-9)
        rise = [0.0024 * plan.depth(points + axis * k, sides) - 0.0011 * value_noise(points + axis * k, np.array([24.0, 24.0, 24.0]), 2) for k in (-step, step)]
        slope.append((rise[1] - rise[0]) / (2 * step))
    bump = np.stack([slope[0], slope[1], np.ones_like(slope[0])], axis=1)
    bump /= np.linalg.norm(bump, axis=1, keepdims=True)

    layers = {
        "baseColorTexture": np.clip(coat, 0, 1),
        "metallicRoughnessTexture": np.stack([0.35 + 0.65 * open_sky, rough, metal], axis=1),
        "normalTexture": bump * 0.5 + 0.5,
    }
    if emissive is not None:
        layers["emissiveTexture"] = emissive
    images = {}
    for name, values in layers.items():
        image = np.zeros((size, size, 3), np.uint8)
        image[valid] = np.clip(values * 255 + 0.5, 0, 255).astype(np.uint8)
        images[name] = image
    nearest = ndimage.distance_transform_edt(~valid, return_distances=False, return_indices=True)
    return {name: Image.fromarray(image[nearest[0], nearest[1]]) for name, image in images.items()}


def add_plates(kit: Kit, views: dict[str, View], plan: PanelPlan, colours: np.ndarray, zones, plain: np.ndarray, random, keep_clear, share: float, thickness: float) -> int:
    placed = 0
    for side, names in ((0, ("top",)), (1, ("bottom",)), (2, ("port", "starboard"))):
        for number, (a0, b0, a1, b1) in enumerate(plan.sheets[side].rects):
            chosen, thick = random.random() < share, thickness * random.uniform(0.7, 1.4)
            if not chosen or not plain[side * plan.STRIDE + number] or min(a1 - a0, b1 - b0) < 0.035:
                continue
            gap = 0.005
            across, along = np.linspace(a0 + gap, a1 - gap, 6), np.linspace(b0 + gap, b1 - gap, 6)
            for name in names:
                for mirror in (1, -1) if side < 2 else (1,):
                    view = views[name]
                    u, v = np.meshgrid(across * mirror, along)
                    rows, cols = ((v - view.v0) / view.cell).astype(int), ((u - view.u0) / view.cell).astype(int)
                    if rows.min() < 0 or cols.min() < 0 or rows.max() >= view.hit.shape[0] or cols.max() >= view.hit.shape[1] or not view.hit[rows, cols].all():
                        continue
                    points = view.point[rows, cols]
                    centre = points.reshape(-1, 3).mean(axis=0)
                    _, spread, axes = np.linalg.svd(points.reshape(-1, 3) - centre, full_matrices=False)
                    normal = axes[2] * (-1 if axes[2] @ view.forward > 0 else 1)
                    under = plan.number(points.reshape(-1, 3), np.repeat(plan.side_of(normal[None]), points.size // 3))
                    if not plain[under].all() or spread[2] / 6 > 0.0075 or -normal @ view.forward < 0.45 or keep_clear(points, 0.08 * math.hypot(a1 - a0, b1 - b0)):
                        continue
                    shade = zones(centre[None], normal[None])[0]
                    flat = points - ((points - centre) @ normal)[..., None] * normal * 0.35
                    shell(kit, flat, normal, thick, Finish(tuple(int(255 * c) for c in np.minimum(colours[side * plan.STRIDE + number] * shade * random.uniform(0.9, 1.02), 1)), 0.2, 0.5))
                    placed += 1
    return placed


def shell(kit: Kit, grid: np.ndarray, normal: np.ndarray, thickness: float, finish: Finish):
    n, m = grid.shape[:2]
    centre = grid.reshape(-1, 3).mean(axis=0)
    rim = [(0, j) for j in range(m)] + [(i, m - 1) for i in range(1, n)] + [(n - 1, j) for j in range(m - 2, -1, -1)] + [(i, 0) for i in range(n - 2, 0, -1)]
    edge = np.array([grid[i, j] for i, j in rim])
    inward = centre - edge
    inward /= np.maximum(np.linalg.norm(inward, axis=1, keepdims=True), 1e-9)
    bevel = 0.35 * thickness
    levels = [edge - 1.5 * thickness * normal, edge + (thickness - bevel) * normal, edge + inward * bevel * 1.4 + thickness * normal]
    top = grid + thickness * normal
    for (i, j), point in zip(rim, levels[2]):
        top[i, j] = point
    k = len(rim)
    points = np.concatenate([levels[0], levels[1], top.reshape(-1, 3)])
    top_rim = [2 * k + i * m + j for i, j in rim]
    faces = []
    for a in range(k):
        b = (a + 1) % k
        faces += [[a, b, k + b], [a, k + b, k + a], [k + a, k + b, top_rim[b]], [k + a, top_rim[b], top_rim[a]]]
    for i in range(n - 1):
        for j in range(m - 1):
            p = 2 * k + i * m + j
            faces += [[p, p + 1, p + m + 1], [p, p + m + 1, p + m]]
    faces = np.array(faces)
    a, b, c = points[faces[-1]]
    kit.add(points, faces if np.cross(b - a, c - a) @ normal > 0 else faces[:, ::-1], finish)


class Taken:

    def __init__(self):
        self.spots: list[tuple[np.ndarray, float]] = []

    def __call__(self, centre, radius: float) -> bool:
        return any((np.linalg.norm(centre - c, axis=-1) < radius + r).any() for c, r in self.spots)

    def add(self, centre, radius: float):
        self.spots.append((np.asarray(centre), radius))

    def each(self, centres: np.ndarray, radius: float) -> np.ndarray:
        blocked = np.zeros(len(centres), bool)
        for c, r in self.spots:
            blocked |= (np.linalg.norm(centres[:, None] - c.reshape(-1, 3), axis=-1) < radius + r).any(axis=1)
        return blocked


def longest_row(free: np.ndarray, height: np.ndarray, calm: np.ndarray, step: int, most: int, rise: float) -> list[tuple[int, int]]:
    cells = np.argwhere(free)
    best, best_score = [], (3, 0.0)
    if not len(cells):
        return best
    for drift in range(-4, 5):
        rows = cells[:, None] + np.arange(most)[:, None] * [step, drift]
        inside = ((rows >= 0) & (rows < free.shape)).all(axis=2)
        r, c = np.where(inside[..., None], rows, 0).transpose(2, 0, 1)
        level = (np.abs(np.diff(height[r, c], axis=1, prepend=height[r, c][:, :1])) < rise).all(axis=2)
        joined = np.logical_and.accumulate(inside & free[r, c] & level, axis=1)
        counts, calmness = joined.sum(axis=1), (calm[r, c] * joined).sum(axis=1)
        i = np.lexsort((calmness, counts))[-1]
        if (counts[i], calmness[i]) > best_score:
            best, best_score = [tuple(cell) for cell in rows[i, : counts[i]]], (counts[i], calmness[i])
    return best


def add_turrets(kit: Kit, views: dict[str, View], taken: Taken, engines, length: float):
    k = length / 3.6
    tail = min([e[4] for e in engines], default=-1.8 * k)

    def flat_spots(view: View, radius: float, limit: float, steepest: float):
        bumps, slope = view.roughness(radius)
        score = np.where(view.hit & (bumps < limit) & (slope < steepest), 1 - bumps / limit, 0)
        return score

    def seats_at(view: View, x: float, z: float, size: float) -> list | None:
        seats = [view.upright(s * x, z, size) for s in ((1,) if x == 0 else (1, -1))]
        return None if any(seat is None for seat in seats) else seats

    def barrels(seat: np.ndarray, size: float) -> np.ndarray:
        return seat[:3, 3] + 0.5 * size * seat[:3, 1] + np.outer([1.8, 2.6, 3.4], [0, 0, size])

    def blocked(places: list, size: float) -> np.ndarray:
        frames = [seat for seats in places for seat, _ in seats]
        bases, guns = np.array([f[:3, 3] for f in frames]), np.array([barrels(f, size) for f in frames])
        hit = taken.each(bases, size * 1.5) | taken.each(guns.reshape(-1, 3), 0.7 * size).reshape(-1, 3).any(axis=1)
        return hit.reshape(len(places), -1).any(axis=1)

    def place(seats: list, size: float):
        for seat, drop in seats:
            taken.add(seat[:3, 3], size * 1.6)
            for point in barrels(seat, size):
                taken.add(point, 0.7 * size)
            with kit.at(seat):
                build_turret(kit, size, drop)

    def place_rows(view: View, size: float, most: int, rows: int):
        score = flat_spots(view, size * 1.3, 0.006 * k, 0.65)
        xs = np.arange(size * 2, min(-view.u0, view.u0 + score.shape[1] * view.cell) - view.cell, 0.01 * k)
        zs = np.arange(view.v0, view.v0 + (score.shape[0] - 1) * view.cell, 0.02 * k)
        calm = np.array([[min(score[view.pixel(x, z)], score[view.pixel(-x, z)]) for x in xs] for z in zs])
        spots = {(r, c): seats for r, c in np.argwhere(calm > 0.1) if (seats := seats_at(view, xs[c], zs[r], size))}
        for _ in range(rows if spots else 0):
            free, height = np.zeros(calm.shape, bool), np.zeros((*calm.shape, 2))
            at = tuple(np.array(list(spots)).T)
            free[at] = ~blocked(list(spots.values()), size)
            height[at] = [[seat[1, 3] for seat, _ in seats] for seats in spots.values()]
            for cell in longest_row(free, height, calm, math.ceil(6 * size / (0.02 * k)), most, 0.6 * size):
                place(spots[cell], size)

    for name, sizes in (("top", (0.066, 0.034, 0.019)), ("bottom", (0.055, 0.03, 0.019))):
        view = views[name]
        rows = np.arange(view.v0 + 0.1 * k, view.v0 + view.hit.shape[0] * view.cell - 0.5 * k, 0.02 * k)
        main = flat_spots(view, sizes[0] * k * 1.1, 0.013 * k, 0.45)
        placed, last = 0, None
        for z in rows[::-1]:
            r, c = view.pixel(0.0, z)
            if placed < (3 if name == "top" else 2) and z > tail - 0.1 and main[r, c] > 0.05 and (last is None or last - z > 0.45 * k):
                seats = seats_at(view, 0.0, z, sizes[0] * k)
                if seats and not blocked([seats], sizes[0] * k)[0]:
                    place(seats, sizes[0] * k)
                    placed, last = placed + 1, z
        place_rows(view, sizes[1] * k, 5, 1)
        place_rows(view, sizes[2] * k, 6, 2)


def add_hatches(kit: Kit, views: dict[str, View], taken: Taken, skin, length: float) -> int:
    k = length / 3.6
    placed = 0
    for name in ("top", "bottom"):
        view = views[name]
        light = np.ones(view.hit.shape, np.float32)
        light[view.hit] = luma(skin.coat(view.point[view.hit]))
        around = cv2.medianBlur((light * 255).astype(np.uint8), 41) / 255
        dark = ndimage.binary_opening((light < 0.62 * around) & view.hit, iterations=1)
        labels, _ = ndimage.label(ndimage.binary_closing(dark, iterations=2))
        bumps, _ = view.roughness(0.05 * k)
        for box in ndimage.find_objects(labels):
            long, wide = ((s.stop - s.start) * view.cell for s in box)
            u, v = view.u0 + (box[1].start + box[1].stop) / 2 * view.cell, view.v0 + (box[0].start + box[0].stop) / 2 * view.cell
            if not (0.028 * k < wide < 0.14 * k and 0.028 * k < long < 0.18 * k and max(wide, long) < 3 * min(wide, long)):
                continue
            radius = 0.75 * max(wide, long)
            seats = [view.seat(s * u, v, max(wide, long) * 0.6) for s in ((1, -1) if abs(u) > 0.6 * wide else (1,))]
            for seat in seats:
                if seat is None or seat[:3, 1] @ -view.forward < 0.75 or taken(seat[:3, 3], radius) or bumps[view.pixel(*seat[[0, 2], 3])] > 0.005 * k:
                    continue
                taken.add(seat[:3, 3], radius)
                with kit.at(seat):
                    build_hatch(kit, wide * 1.15, long * 1.15)
                placed += 1
    return placed


def add_windows(lamps: Kit, views: dict[str, View], taken: Taken, random, floor: float, engines, length: float) -> int:
    k = length / 3.6
    placed = 0
    for name in ("port", "starboard", "bow"):
        view = views[name]
        bumps, _ = view.roughness(0.012 * k)
        rows = np.arange(floor, view.v0 + view.hit.shape[0] * view.cell, 0.026 * k)
        for row in rows:
            for u in np.arange(view.u0 + 0.02, view.u0 + view.hit.shape[1] * view.cell - 0.02, 0.018 * k):
                r, c = view.pixel(u, row)
                if not view.hit[r, c] or bumps[r, c] > 0.005 * k or -view.normal[r, c] @ view.forward < 0.6:
                    continue
                point, normal = view.point[r, c], view.normal[r, c]
                if any(shaped_radius(point[0] - e[0], point[1] - e[1], e[5]) < 1.3 * e[2] and point[2] < e[4] + 0.1 for e in engines) or taken(point, 0.0):
                    continue
                lit = math.sin(row * 90) * 0.5 + math.sin(u * 23 + row * 140) * 0.7 + random.normal(0, 0.45)
                if lit < 0.1:
                    continue
                side = np.cross([0, 1, 0], normal)
                side /= max(np.linalg.norm(side), 1e-6)
                up = np.cross(normal, side)
                w, h = 0.0055 * k * side, 0.0034 * k * up
                middle = point + 0.0022 * k * normal
                lamps.add([middle - w - h, middle + w - h, middle + w + h, middle - w + h], [[0, 1, 2], [0, 2, 3]], LAMP)
                placed += 1
    return placed


def add_greebles(kit: Kit, vertices, faces, machinery, random, taken: Taken, count: int, length: float):
    k = length / 3.6
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    centres, normals = mesh.triangles_center, mesh.face_normals
    sky = openness(centres, normals, vertices[faces], 48, 768)
    want = mesh.area_faces * (smoothstep(0.75, 0.4, sky) + 0.02 + 0.6 * machinery[faces].mean(axis=1)) * (centres[:, 0] >= 0)
    for f in random.choice(len(faces), count, p=want / want.sum()):
        n = normals[f]
        ahead = np.array([0.0, 0.0, 1.0]) - n[2] * n
        if np.linalg.norm(ahead) < 0.25:
            continue
        ahead /= np.linalg.norm(ahead)
        w, h, l = random.uniform(0.008, 0.026) * k, random.uniform(0.006, 0.018) * k, random.uniform(0.012, 0.06) * k
        finish = [MID, FRAME, GUNMETAL, STEEL][random.integers(4)]
        for mirror in (1, -1):
            flip = np.array([mirror, 1, 1])
            frame = np.eye(4)
            up, z = n * flip, ahead * flip
            frame[:3, :3] = np.stack([np.cross(up, z), up, z], axis=1)
            frame[:3, 3] = centres[f] * flip
            if mirror < 0:
                away = np.einsum("ij,ij->i", centres - frame[:3, 3], centres - frame[:3, 3])
                g = away.argmin()
                if away[g] > (0.03 * k) ** 2:
                    continue
                frame[:3, 3] = centres[g]
            if taken(frame[:3, 3], l / 2):
                continue
            with kit.at(frame):
                kit.block(w, h * 2, l, finish)


def painted_parts(kit: Kit, occluders: np.ndarray, name: str, hull_tone: float) -> list[tuple[str, trimesh.Trimesh]]:
    vertices, faces, finishes, which = kit.mesh()
    normals = corner_normals(vertices, faces, 32)
    corners = vertices[faces].reshape(-1, 3)
    sky = openness(corners + normals * 0.002, normals, occluders, 96, 1024)
    rgb = np.array([np.multiply(f.rgb, hull_tone / PALE_HULL if f in (ARMOUR, MID) else 1) for f in finishes])[which] / 255
    grime = value_noise(corners, np.array([14.0, 14.0, 14.0]), 4)
    shade = (0.4 + 0.6 * smoothstep(0.08, 0.8, sky)) * (0.8 + 0.36 * grime)
    linear = (np.repeat(rgb, 3, axis=0) * shade[:, None]).clip(0, 1) ** 2.2
    out = []
    for i, (metallic, roughness) in enumerate(dict.fromkeys((f.metallic, f.roughness) for f in finishes)):
        chosen = np.array([(f.metallic, f.roughness) == (metallic, roughness) for f in finishes])[which]
        at = np.repeat(chosen, 3)
        first, triangles = compact(corners[at], normals[at], linear[at])
        rows = np.flatnonzero(at)[first]
        part = trimesh.Trimesh(corners[rows], triangles, vertex_normals=normals[rows], process=False)
        material = trimesh.visual.material.PBRMaterial(metallicFactor=metallic, roughnessFactor=roughness)
        part.visual = trimesh.visual.TextureVisuals(uv=np.zeros((len(rows), 2)), material=material)
        part.visual.vertex_attributes["color"] = np.concatenate([linear[rows] * 255, np.full((len(rows), 1), 255)], axis=1).round().astype(np.uint8)
        out.append((f"{name}_{i}", part))
    return out


def compact(corners: np.ndarray, *attributes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rows = np.concatenate([np.round(corners, 5), *(np.round(a, 3) for a in attributes)], axis=1)
    _, first, index = np.unique(rows, axis=0, return_index=True, return_inverse=True)
    return first, index.reshape(-1, 3)


def lamp_mesh(kit: Kit, colour: tuple[float, float, float]) -> trimesh.Trimesh:
    vertices, faces, _, _ = kit.mesh()
    part = trimesh.Trimesh(vertices, faces, process=False)
    part.visual = trimesh.visual.TextureVisuals(
        uv=np.zeros((len(vertices), 2)),
        material=trimesh.visual.material.PBRMaterial(baseColorFactor=[0, 0, 0, 255], metallicFactor=0.0, roughnessFactor=1.0, emissiveFactor=colour),
    )
    return part


def big_pieces(faces: np.ndarray, min_share: float = 0.002) -> np.ndarray:
    labels = trimesh.graph.connected_component_labels(trimesh.graph.face_adjacency(faces=faces), node_count=len(faces))
    return np.bincount(labels)[labels] >= min_share * len(faces)


def weld(mesh: trimesh.Trimesh) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    vertices, index = np.unique(np.round(mesh.vertices, 5), axis=0, return_inverse=True)
    faces = index.reshape(-1)[mesh.faces]
    good = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])
    good &= big_pieces(faces)
    return vertices, faces[good], np.asarray(mesh.visual.uv)[mesh.faces][good]


class RawSkin:
    fittings_shade = 1.0
    stripe_noise, striped_plate = 0.005, 0.03

    def __init__(self, hull: trimesh.Trimesh, vertices: np.ndarray, faces: np.ndarray, corner_uv: np.ndarray, spacing: float):
        from scipy.spatial import cKDTree

        mesh = trimesh.Trimesh(vertices, faces, process=False)
        self.points, on = trimesh.sample.sample_surface(mesh, int(mesh.area / spacing**2), seed=0)
        self.normals = mesh.face_normals[on].astype(np.float32)
        self.tree = cKDTree(self.points)
        weights = trimesh.triangles.points_to_barycentric(mesh.triangles[on], self.points)
        self.uv = np.einsum("ij,ijk->ik", weights, corner_uv[on])
        self.material = hull.visual.material
        self.emissive = self.material.emissiveFactor
        self.albedo = self.painted(self.material.baseColorTexture)
        few = np.random.default_rng(0).permutation(len(self.points))[: int(25_000 * mesh.area)]
        self.few_tree, self.few_normals = cKDTree(self.points[few]), self.normals[few]

    def painted(self, texture: Image.Image) -> np.ndarray:
        return texture_at(np.asarray(texture.convert("RGB"), np.float32) / 255, self.uv)

    def coat(self, points: np.ndarray) -> np.ndarray:
        return self.albedo[self.nearest(points)[1]]

    def zones(self, points: np.ndarray, normals: np.ndarray) -> np.ndarray:
        return np.ones((len(points), 3), np.float32)

    def striped(self, points: np.ndarray, coat: np.ndarray) -> np.ndarray:
        return (vividness(coat) > 0.5) & (luma(coat) > 0.24)

    def texels(self, points: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        rows, cols = np.nonzero(valid)
        even = (rows % 2 == 0) & (cols % 2 == 0)
        known = np.zeros((len(valid) // 2,) * 2, int)
        known[rows[even] // 2, cols[even] // 2] = self.nearest(points[even])[1]
        known = known[tuple(ndimage.distance_transform_edt(~valid[::2, ::2], return_distances=False, return_indices=True))]
        source = known[rows // 2, cols // 2]
        glow = self.material.emissiveTexture
        return self.albedo[source], None if glow is None else self.painted(glow)[source]

    def nearest(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self.tree.query(points, eps=0.3, workers=-1)

    def crumple(self, points: np.ndarray) -> np.ndarray:
        near = self.few_normals[self.few_tree.query(points, k=64, workers=-1)[1]]
        spread = np.linalg.eigvalsh(np.einsum("vki,vkj->vij", near, near) / near.shape[1])
        return smoothstep(0.1, 0.18, spread[:, 0])


def wrapped_hull(raw: RawSkin, engines: list, cell: float = 0.008) -> tuple[np.ndarray, np.ndarray]:
    lo, hi = raw.points.min(axis=0), raw.points.max(axis=0)
    pad = int(0.08 / cell) + 3
    corner = lo - pad * cell
    solid = np.zeros(((hi - lo) / cell).astype(int) + 2 * pad + 2, bool)
    solid[tuple(((raw.points - corner) / cell + 0.5).astype(int).T)] = True
    solid = ndimage.binary_closing(solid, np.ones((3, 3, 3)))
    enclosed = sum(np.stack([ndimage.binary_fill_holes(part) for part in np.moveaxis(solid, k, 0)], axis=k).astype(np.int8) for k in range(3))
    solid |= enclosed >= 2
    x, y, z = (corner[k] + np.arange(solid.shape[k]) * cell for k in range(3))
    outside = ndimage.distance_transform_edt(~solid) * cell
    for part, gap in ((slice(None), 0.03), (slice(0, int(np.searchsorted(z, lo[2] + 0.24 * (hi[2] - lo[2])))), 0.08)):
        solid[..., part] |= ndimage.distance_transform_edt(outside[..., part] < gap) * cell > gap
    bulk = np.argwhere(ndimage.binary_erosion(solid).any(axis=2)) * cell
    tubes, beside = np.full(solid.shape, np.inf, np.float32), np.zeros(solid.shape, bool)
    for cx, cy, r, back, front, square in engines:
        reach = shaped_radius(x[:, None] - cx, y[None] - cy, square)[..., None]
        tubes = np.minimum(tubes, np.maximum(reach - 1.2 * r, z - front - 0.6 * r))
        beside |= (reach < 1.9 * r) & (z < front + r)
    solid &= tubes > 0
    thick = ndimage.distance_transform_edt(solid) * cell > 0.03
    thin, _ = ndimage.label(solid & (ndimage.distance_transform_edt(~thick) * cell >= 0.036))
    wing = np.bincount(thin[~beside], minlength=thin.max() + 1) > 0.002 * solid.sum()
    solid &= ~beside | (thin == 0) | wing[thin]
    lumps, _ = ndimage.label(solid)
    solid &= (np.bincount(lumps.ravel())[lumps] > 0.02 * solid.sum()) | (np.bincount(lumps[~beside], minlength=lumps.max() + 1)[lumps] > 0.002 * solid.sum())
    if not solid.any():
        raise ValueError("nothing solid left around the engines")
    field = ndimage.gaussian_filter(np.where(solid, -ndimage.distance_transform_edt(solid), ndimage.distance_transform_edt(~solid)).astype(np.float32) * cell, 1.0)
    points, faces, _, _ = marching_cubes(np.maximum(field, -tubes), 0)
    points = points * cell + corner
    skin = trimesh.Trimesh(points, faces, process=False)
    if skin.volume < 0:
        faces = faces[:, ::-1]
        skin = trimesh.Trimesh(points, faces, process=False)

    normals = skin.vertex_normals
    away, near = raw.nearest(points)
    shift = np.einsum("ij,ij->i", raw.points[near] - points, normals)
    shift[(away > 2 * cell) | (np.einsum("ij,ij->i", raw.normals[near], normals) < 0.4) | (raw.crumple(points) > 0.2)] = 0
    for cx, cy, r, back, front, square in engines:
        shift[(shaped_radius(points[:, 0] - cx, points[:, 1] - cy, square) < 1.3 * r) & (points[:, 2] < front + 0.7 * r)] = 0
    a, b = skin.edges_unique.T
    uses = np.bincount(a, minlength=len(points)) + np.bincount(b, minlength=len(points))
    for _ in range(3):
        shift = 0.5 * shift + 0.5 * (np.bincount(a, shift[b], len(points)) + np.bincount(b, shift[a], len(points))) / np.maximum(uses, 1)
    slim = pyfqmr.Simplify()
    slim.setMesh(points + shift[:, None] * normals, faces)
    slim.simplify_mesh(target_count=55_000, aggressiveness=4, preserve_border=True, verbose=False)
    points, faces, _ = slim.getMesh()
    covered = np.concatenate([points[:, :2], *([[cx - 1.2 * r, cy - 1.2 * r], [cx + 1.2 * r, cy + 1.2 * r]] for cx, cy, r, *_ in engines)])
    if (np.ptp(covered, axis=0) < 0.9 * np.ptp(bulk, axis=0)).any():
        raise ValueError("the new hull lost a wing or another large part")
    return flatten_ripples(points, faces), faces


def unwrapped(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    atlas, packing = xatlas.Atlas(), xatlas.PackOptions()
    atlas.add_mesh(vertices.astype(np.float32), faces.astype(np.uint32))
    packing.resolution, packing.padding = 2048, 2
    atlas.generate(pack_options=packing)
    if atlas.atlas_count != 1:
        raise ValueError("the new hull does not fit on one texture")
    _, corners, uv = atlas[0]
    return uv[corners]


def around_engine(triangles: np.ndarray, x: float, y: float, r: float, front: float) -> np.ndarray:
    lo, hi = triangles.min(axis=1), triangles.max(axis=1)
    return (lo[:, 0] < x + 1.6 * r) & (hi[:, 0] > x - 1.6 * r) & (lo[:, 1] < y + 1.6 * r) & (hi[:, 1] > y - 1.6 * r) & (lo[:, 2] < front + r)


def barrel_end(triangles: np.ndarray, x: float, y: float, r: float, front: float, square: bool) -> float:
    near = around_engine(triangles, x, y, r, front) & (triangles[..., 2].max(axis=1) > front - 0.2 * r)
    if not near.any():
        return front
    mesh = trimesh.Trimesh(triangles[near].reshape(-1, 3), np.arange(3 * near.sum()).reshape(-1, 3), process=False)
    points, on = trimesh.sample.sample_surface(mesh, 60_000, seed=0)
    out = points[:, :2] - [x, y]
    reach = np.linalg.norm(out, axis=1)
    skin = (abs(shaped_radius(out[:, 0], out[:, 1], square) / r - 1.05) < 0.3) & ((mesh.face_normals[on, :2] * out).sum(axis=1) > 0.6 * reach)
    sector = ((np.arctan2(out[skin, 1], out[skin, 0]) / np.pi + 1) * 18).astype(int) % 36
    for z in np.arange(front, front + r, 0.1 * r):
        if len(np.unique(sector[abs(points[skin, 2] - z) < 0.1 * r])) < 24:
            return z
    return front


def centreline(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    view = View(vertices[faces], np.zeros((len(faces), 3)), [0, -1, 0], [1, 0, 0], [0, 0, 1], 0.005)
    rows = np.flatnonzero(view.hit.any(axis=1))[::4]
    middle = view.u0 + (view.hit[rows].argmax(axis=1) + view.hit.shape[1] - view.hit[rows][:, ::-1].argmax(axis=1)) / 2 * view.cell
    slope, offset, _, _ = stats.theilslopes(middle, view.v0 + (rows + 0.5) * view.cell)
    angle = -math.atan(slope) if abs(slope) < 0.1 else 0.0
    turn = trimesh.transformations.rotation_matrix(angle, [0, 1, 0])
    turn[0, 3] = -math.cos(angle) * (offset if angle else np.median(middle))
    return turn


# shortcut: share of the ship's length, set between the bow guns (up to 0.013) and engines (from 0.023) of eleven generated ships; measure again if thin engines are missed
GUN = 0.018


def straightened(mesh: trimesh.Trimesh) -> np.ndarray:
    width, height, length = np.ptp(mesh.vertices, axis=0)
    if length < 1.2 * max(width, height):
        return np.eye(4)
    vertices, faces, _ = weld(mesh)
    vertices = flatten_ripples(vertices, faces)
    turn, back = centreline(vertices, faces), np.diag([-1.0, 1.0, -1.0, 1.0])
    ahead, behind = (find_engines(trimesh.transform_points(vertices, way @ turn), faces) for way in (np.eye(4), back))
    # shortcut: without a round engine at the stern any square pair at the bow turns the ship, tell bow pods from engines if such a ship shows up
    rounded = any(not e[5] for e in ahead)
    return back @ turn if sum(e[2] ** 2 for e in behind if e[0] and e[2] > GUN * length and not (rounded and e[5])) > 2 * sum(e[2] ** 2 for e in ahead if e[0] or not e[5]) else turn


class Reading(NamedTuple):
    hull_name: str
    raw: RawSkin
    vertices: np.ndarray
    faces: np.ndarray
    engines: list[tuple[float, float, float, float, float, bool]]
    length: float


def reporter():
    started = time.time()
    return lambda text: print(f"refit {time.time() - started:5.1f}s  {text}")


def read_ship(scene: trimesh.Scene) -> Reading:
    if "glass" in scene.geometry and scene.geometry["glass"].area > CANOPY_SHARE * scene.area:
        raise ValueError("ships with a cockpit canopy keep their generated surface")
    hull_name = "hull" if "hull" in scene.geometry else max(scene.geometry, key=lambda n: len(scene.geometry[n].faces))
    hull = scene.geometry[hull_name]
    vertices, faces, corner_uv = weld(hull)
    raw = RawSkin(hull, vertices, faces, corner_uv, 0.0028)
    vertices = flatten_ripples(vertices, faces)
    width, height, length = np.ptp(vertices, axis=0).tolist()
    if length < 1.2 * max(width, height):
        raise ValueError("not longer than it is wide and tall, so this is not a large ship")
    engines = []
    for x, y, r, back, front, square in find_engines(vertices, faces):
        front = max(barrel_end(vertices[faces], s * x, y, r, front, square) for s in (1, -1))
        r = min(r, abs(x) / 1.14) if x else r
        for ex, ey, er, *_ in engines:
            r = min(r, math.hypot(x - ex, y - ey) / 1.14 - er) if (x, y) != (ex, ey) else r
        if r > 0.024 * length / 3.6:
            engines.append((x, y, r, back, front, square))
    if len(engines) < 2 or max(e[2] for e in engines) < GUN * length:
        raise ValueError("no engine pair recognised, so this is probably not a large ship")
    return Reading(hull_name, raw, vertices, faces, engines, length)


def hull_tone_of(coat: np.ndarray) -> float:
    return float(np.clip(np.quantile(luma(coat), 0.65) + 0.03, 0.16, 0.6))


def spots_on(vertices: np.ndarray, faces: np.ndarray, random) -> np.ndarray:
    return np.einsum("fsk,fkc->fsc", random.dirichlet([1, 1, 1], (len(faces), 24)), vertices[faces]).reshape(-1, 3)


def refit_ship(scene: trimesh.Scene, seed: int = 0) -> trimesh.Scene:
    report = reporter()
    ship = read_ship(scene)
    report(f"{len(ship.faces)} faces cleaned, {len(ship.engines)} engines recognised")
    vertices, faces = wrapped_hull(ship.raw, ship.engines)
    report(f"{len(faces)} faces wrapped around the hull")
    out = fit_out(vertices, faces, ship.raw.crumple(vertices), ship.engines, ship.raw, ship.length, ship.hull_name, seed, report)
    for name, geometry in scene.geometry.items():
        if name != ship.hull_name:
            nodes = [n for n in scene.graph.nodes_geometry if scene.graph[n][1] == name]
            out.add_geometry(geometry, geom_name=name, node_name=name, transform=scene.graph[nodes[0]][0])
    return out


def fit_out(vertices, faces, machinery, engines: list, skin, length: float, hull_name: str, seed: int, report, kit: Kit | None = None, lamps: Kit | None = None, taken: Taken | None = None, barrel: Finish = ARMOUR) -> trimesh.Scene:
    random = np.random.default_rng(seed)
    corner_uv = unwrapped(vertices, faces)
    plan = PanelPlan(vertices, 0.2 * length / 3.6, seed)
    normals = trimesh.Trimesh(vertices, faces, process=False).face_normals
    spots = spots_on(vertices, faces, random)
    painted = skin.coat(spots)
    hull_tone = hull_tone_of(painted)
    striped = skin.striped(spots, painted)
    numbers = plan.number(spots, np.repeat(plan.side_of(normals), 24))
    colours = panel_colours(numbers, painted, plan, striped.mean() <= skin.stripe_noise, hull_tone)
    stripe_share = np.bincount(numbers, striped, len(colours)) / np.maximum(np.bincount(numbers, minlength=len(colours)), 1)

    kit, glow, lamps, taken = kit or Kit(), Kit(), lamps or Kit(), taken or Taken()
    anchors = []
    for x, y, r, back, front, square in engines:
        frame = np.eye(4)
        frame[:3, 3] = [x, y, back]
        with kit.at(frame):
            build_nozzle(kit, r, front - back, glow, barrel, square)
        for z in np.arange(back, front, r):
            taken.add([x, y, z], 1.25 * r)
        anchors.append((x, y, back - 0.7 * r, r))
    views = ship_views(vertices, faces)
    top = views["top"]
    middle = np.abs(np.arange(top.hit.shape[1]) * top.cell + top.u0) < 0.08 * length / 3.6
    height = np.where(top.hit & middle, -top.depth, -np.inf)
    summit = np.eye(4)
    summit[:3, 3] = top.point[np.unravel_index(height.argmax(), height.shape)]
    with kit.at(summit):
        build_antenna(kit, 0.24 * length / 3.6)
    taken.add(summit[:3, 3], 0.05 * length / 3.6)
    add_turrets(kit, views, taken, engines, length)
    report(f"{sum(s[1] > 0 for s in taken.spots)} spots taken after turrets")
    report(f"{add_hatches(kit, views, taken, skin, length)} hatches")
    report(f"{add_plates(kit, views, plan, colours, skin.zones, stripe_share <= skin.striped_plate, random, taken, 0.85, 0.008 * length / 3.6)} plates")
    floor = float(np.quantile(vertices[:, 1], 0.6))
    report(f"{add_windows(lamps, views, taken, random, floor, engines, length)} windows")
    add_greebles(kit, vertices, faces, machinery, random, taken, 420, length)
    report("fittings built")

    part_vertices, part_faces, _, _ = kit.mesh()
    occluders = np.concatenate([vertices[faces], part_vertices[part_faces]])
    corner_nrm = corner_normals(vertices, faces, 34)
    textures = paint_hull(vertices, faces, corner_uv, corner_nrm, skin, plan, colours, occluders, machinery)
    report("hull painted")

    out = trimesh.Scene()
    corners, uv = vertices[faces].reshape(-1, 3), corner_uv.reshape(-1, 2)
    first, triangles = compact(corners, corner_nrm, uv * 10)
    body = trimesh.Trimesh(corners[first], triangles, vertex_normals=corner_nrm[first], process=False)
    body.visual = trimesh.visual.TextureVisuals(
        uv=uv[first],
        material=trimesh.visual.material.PBRMaterial(
            metallicFactor=1.0,
            roughnessFactor=1.0,
            occlusionTexture=textures["metallicRoughnessTexture"],
            emissiveFactor=skin.emissive,
            **textures,
        ),
    )
    out.add_geometry(body, geom_name=hull_name, node_name=hull_name)
    for name, part in painted_parts(kit, occluders, "fittings", hull_tone * skin.fittings_shade):
        out.add_geometry(part, geom_name=name, node_name=name)
    if lamps.points:
        out.add_geometry(lamp_mesh(lamps, (1.0, 0.7, 0.36)), geom_name="windows", node_name="windows")
    out.add_geometry(lamp_mesh(glow, (0.35, 0.85, 1.0)), geom_name="nozzle_glow", node_name="nozzle_glow")
    for i, (x, y, z, r) in enumerate(anchors):
        matrix = np.diag([r, r, r, 1.0])
        matrix[:3, 3] = [x, y, z]
        out.graph.update(frame_from=out.graph.base_frame, frame_to=f"engine_{i}", matrix=matrix)
    report(f"done, {sum(len(g.faces) for g in out.geometry.values())} faces")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Rebuild the surface of a generated large ship in code")
    parser.add_argument("source")
    parser.add_argument("target")
    parser.add_argument("--seed", type=int, default=0)
    options = parser.parse_args()
    refit_ship(trimesh.load(options.source, force="scene"), options.seed).export(options.target, extension_webp=True)
