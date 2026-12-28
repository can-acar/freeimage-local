import re

import numpy as np
import trimesh
from PIL import Image, ImageDraw, ImageFilter

HULL = (0.9, 0.91, 0.93)
HULL_TONES = (
    (("white", "ivory", "pearl", "snow"), HULL),
    (("black", "dark", "carbon", "obsidian"), (0.3, 0.31, 0.33)),
)
MID_GREY = (0.55, 0.56, 0.58)
DARK = (0.35, 0.37, 0.4)
GLASS = (0.12, 0.16, 0.22)
DOME = (0.5, 0.68, 0.85)
ENGINE = (0.28, 0.28, 0.3)
CARGO = (0.72, 0.7, 0.66)
SPINS = True
SHEET_VIEWS = ((-40.0, 32.0), (180.0, 10.0), (-90.0, 8.0))


def loft(sections):
    pts = []
    for z, w, top, bot in sections:
        pts += [[sx * w, y, z] for sx in (-1, 1) for y in (top, bot)]
        pts += [[sx * w * 0.6, top * 1.25, z] for sx in (-1, 1)]
        pts += [[sx * w * 0.6, bot * 1.2, z] for sx in (-1, 1)]
    return trimesh.convex.convex_hull(np.array(pts))


def slab(outline, top, bot):
    return trimesh.convex.convex_hull(np.array([[x, y, z] for x, z in outline for y in (top, bot)]))


def box(ext, at):
    m = trimesh.creation.box(extents=ext)
    m.apply_translation(at)
    return m


def cyl(r, length, at, sections=24, axis=None):
    m = trimesh.creation.cylinder(radius=r, height=length, sections=sections)
    if axis is not None:
        m.apply_transform(trimesh.geometry.align_vectors([0, 0, 1], axis))
    m.apply_translation(at)
    return m


def both_sides(make):
    return make(1) + make(-1)


def cruiser():
    parts = [
        (loft([(-2.0, 0.42, 0.22, -0.2), (-0.6, 0.5, 0.26, -0.22), (1.0, 0.3, 0.18, -0.14), (2.5, 0.05, 0.04, -0.03)]), HULL),
        (loft([(-1.5, 0.26, 0.42, 0.2), (-0.2, 0.22, 0.4, 0.2), (0.4, 0.12, 0.3, 0.18)]), HULL),
        (box([0.22, 0.06, 0.28], [0, 0.44, 0.15]), GLASS),
    ]
    return parts + both_sides(lambda s: [
        (slab([(s * 0.4, -1.9), (s * 0.4, -0.2), (s * 1.55, -1.5), (s * 1.55, -1.95)], 0.03, -0.05), HULL),
        (cyl(0.17, 0.9, [s * 1.35, 0.02, -1.55]), HULL),
        (cyl(0.12, 0.08, [s * 1.35, 0.02, -2.03]), ENGINE),
        (cyl(0.14, 0.35, [s * 0.2, 0.0, -2.12]), ENGINE),
        (cyl(0.025, 0.9, [s * 0.18, -0.02, 1.85], 10), DARK),
        (box([0.16, 0.08, 0.2], [s * 0.3, 0.3, -0.7]), DARK),
        (cyl(0.015, 0.4, [s * 0.3, 0.32, -0.45], 8), DARK),
    ])


def battlecruiser():
    parts = [
        (loft([(-2.2, 0.75, 0.3, -0.3), (-0.4, 0.8, 0.32, -0.3), (1.2, 0.55, 0.24, -0.22), (2.4, 0.12, 0.08, -0.08)]), HULL),
        (loft([(-1.6, 0.3, 0.62, 0.28), (-0.6, 0.26, 0.62, 0.28), (-0.2, 0.16, 0.5, 0.28)]), HULL),
        (box([0.34, 0.08, 0.14], [0, 0.66, -0.45]), GLASS),
        (cyl(0.2, 0.4, [0, 0.0, -2.35]), ENGINE),
    ]
    return parts + both_sides(lambda s: [
        (box([0.28, 0.4, 2.4], [s * 0.92, -0.02, -0.7]), HULL),
        (cyl(0.17, 0.4, [s * 0.5, 0.02, -2.35]), ENGINE),
        (cyl(0.13, 0.3, [s * 0.92, 0.0, -2.05]), ENGINE),
        (box([0.2, 0.1, 0.24], [s * 0.3, 0.38, 0.6]), DARK),
        (cyl(0.02, 0.45, [s * 0.3, 0.4, 0.92], 8), DARK),
        (box([0.2, 0.1, 0.24], [s * 0.45, 0.34, -0.1]), DARK),
        (cyl(0.02, 0.45, [s * 0.45, 0.36, 0.22], 8), DARK),
    ])


def light_fighter():
    parts = [
        (loft([(-1.5, 0.26, 0.2, -0.16), (-0.3, 0.3, 0.24, -0.16), (0.9, 0.16, 0.14, -0.1), (2.1, 0.03, 0.02, -0.02)]), HULL),
        (loft([(-0.1, 0.12, 0.3, 0.12), (0.5, 0.1, 0.27, 0.12), (0.9, 0.04, 0.16, 0.1)]), GLASS),
    ]
    return parts + both_sides(lambda s: [
        (cyl(0.11, 0.35, [s * 0.17, 0.0, -1.62]), ENGINE),
        (slab([(s * 0.25, 0.4), (s * 0.25, -1.3), (s * 1.6, -1.45), (s * 1.6, -1.15)], 0.02, -0.04), HULL),
        (cyl(0.025, 0.7, [s * 1.6, -0.01, -0.95], 10), DARK),
        (slab([(s * 0.18, -0.8), (s * 0.18, -1.45), (s * 0.55, -1.5)], 0.22, 0.12), HULL),
        (slab([(s * 0.17, -1.32), (s * 0.17, -1.78), (s * 0.8, -1.86), (s * 0.8, -1.68)], 0.01, -0.02), HULL),
    ])


def large_cargo():
    parts = [
        (box([0.3, 0.3, 4.0], [0, 0, -0.2]), DARK),
        (loft([(1.6, 0.42, 0.3, -0.3), (2.1, 0.38, 0.3, -0.28), (2.45, 0.2, 0.18, -0.16)]), HULL),
        (box([0.5, 0.08, 0.2], [0, 0.32, 2.0]), GLASS),
        (loft([(-2.6, 0.55, 0.45, -0.45), (-1.9, 0.55, 0.45, -0.45)]), HULL),
    ]
    for z in (-1.35, -0.6, 0.15, 0.9):
        parts += both_sides(lambda s, z=z: [(box([0.42, 0.42, 0.62], [s * 0.37, 0.22, z]), CARGO), (box([0.42, 0.42, 0.62], [s * 0.37, -0.22, z]), CARGO)])
    return parts + both_sides(lambda s: [(cyl(0.18, 0.3, [s * 0.28, sy * 0.24, -2.7]), ENGINE) for sy in (1, -1)])


def colony_ship():
    ring = trimesh.creation.torus(major_radius=1.25, minor_radius=0.28, major_sections=64, minor_sections=20)
    parts = [
        (cyl(0.3, 3.8, [0, 0, 0]), HULL),
        (trimesh.creation.icosphere(subdivisions=3, radius=0.48).apply_translation([0, 0, 2.05]), DOME),
        (ring.apply_translation([0, 0, 0.2]), HULL, SPINS),
        (cyl(0.7, 0.22, [0, 0, 0.2], 48), MID_GREY),
        (cyl(0.6, 0.9, [0, 0, -2.1], 32), HULL),
        (cyl(0.4, 0.2, [0, 0, -2.6], 32), ENGINE),
    ]
    for angle in np.radians([45, 135, 225, 315]):
        direction = [np.cos(angle), np.sin(angle), 0]
        parts.append((cyl(0.08, 0.5, [0.95 * np.cos(angle), 0.95 * np.sin(angle), 0.2], 12, direction), DARK))
    return parts


def deathstar():
    sphere = trimesh.creation.icosphere(subdivisions=4, radius=2.0)
    trench = trimesh.creation.annulus(r_min=1.9, r_max=2.03, height=0.12, sections=96)
    trench.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
    dish_dir = np.array([-0.5, 0.55, 0.67])
    dish_dir /= np.linalg.norm(dish_dir)
    dish = cyl(0.55, 0.12, dish_dir * 2.0, 48, dish_dir)
    return [(sphere, HULL), (trench, DARK), (dish, DARK)]


def hull_tone_for(prompt: str) -> tuple:
    # the img2img pass keeps the skeleton's tone, so the hull starts in the colour family the prompt names first
    words = re.sub(r"\w+ (?:\w+ )?background", " ", prompt.lower().replace(",", " ")).split()
    for word in words:
        for names, tone in HULL_TONES:
            if word in names:
                return tone
    return MID_GREY


SKELETONS = {
    "cruiser": cruiser,
    "battlecruiser": battlecruiser,
    "lightFighter": light_fighter,
    "largeCargo": large_cargo,
    "colonyShip": colony_ship,
    "deathstar": deathstar,
}


def skeleton_mesh(name: str) -> trimesh.Trimesh:
    return trimesh.util.concatenate([part[0] for part in SKELETONS[name]()])


def render_skeleton(name: str, width: int, height: int, hull: tuple = MID_GREY) -> Image.Image:
    return rasterize_skeleton(name, width, height, hull)[0]


def render_skeleton_sheet(name: str, panel_width: int, height: int, hull: tuple = MID_GREY) -> Image.Image:
    sheet = Image.new("RGB", (3 * panel_width, height), "white")
    for i, (yaw, pitch) in enumerate(SHEET_VIEWS):
        sheet.paste(rasterize_skeleton(name, panel_width, height, hull, yaw, pitch)[0], (i * panel_width, 0))
    return sheet


def skeleton_edges(render: Image.Image) -> Image.Image:
    edges = render.convert("L").filter(ImageFilter.FIND_EDGES).point(lambda v: 255 if v > 18 else 0).convert("RGB")
    ImageDraw.Draw(edges).rectangle((0, 0, edges.width - 1, edges.height - 1), outline=(0, 0, 0), width=3)
    return edges


def skeleton_spin_mask(name: str, width: int, height: int) -> np.ndarray:
    return rasterize_skeleton(name, width, height, MID_GREY)[1]


def rasterize_skeleton(name: str, width: int, height: int, hull: tuple, yaw: float = -40.0, pitch: float = 32.0, fill: float = 0.82) -> tuple[Image.Image, np.ndarray]:
    parts = [(part[0], hull if part[1] == HULL else part[1], len(part) > 2) for part in SKELETONS[name]()]
    rot = trimesh.transformations.rotation_matrix(np.radians(pitch), [1, 0, 0])[:3, :3]
    rot = rot @ trimesh.transformations.rotation_matrix(np.radians(yaw), [0, 1, 0])[:3, :3]
    tris = np.concatenate([m.triangles for m, _, _ in parts]) @ rot.T
    cols = np.concatenate([np.tile(c, (len(m.faces), 1)) for m, c, _ in parts])
    spins = np.concatenate([np.full(len(m.faces), spin) for m, _, spin in parts])
    normals = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    normals /= np.linalg.norm(normals, axis=1, keepdims=True) + 1e-12
    light = np.array([-0.3, 0.6, 0.75]) / np.linalg.norm([-0.3, 0.6, 0.75])
    shaded = cols * (0.62 + 0.38 * np.abs(normals @ light))[:, None]
    lo, hi = tris[..., :2].reshape(-1, 2).min(0), tris[..., :2].reshape(-1, 2).max(0)
    scale = fill * min(width / (hi - lo)[0], height / (hi - lo)[1])
    xy = (tris[..., :2] - (lo + hi) / 2) * scale * [1, -1] + [width / 2, height / 2]
    img = np.ones((height, width, 3))
    zbuf = np.full((height, width), -np.inf)
    spin_mask = np.zeros((height, width), dtype=bool)
    for t in range(len(tris)):
        p = xy[t]
        x0, y0 = np.maximum(np.floor(p.min(0)).astype(int), 0)
        x1, y1 = np.minimum(np.ceil(p.max(0)).astype(int), [width - 1, height - 1])
        (ax, ay), (bx, by), (cx, cy) = p
        det = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if x1 < x0 or y1 < y0 or abs(det) < 1e-9:
            continue
        gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        w0 = ((by - cy) * (gx - cx) + (cx - bx) * (gy - cy)) / det
        w1 = ((cy - ay) * (gx - cx) + (ax - cx) * (gy - cy)) / det
        w2 = 1 - w0 - w1
        depth = w0 * tris[t, 0, 2] + w1 * tris[t, 1, 2] + w2 * tris[t, 2, 2]
        zs = zbuf[y0 : y1 + 1, x0 : x1 + 1]
        hit = (w0 >= 0) & (w1 >= 0) & (w2 >= 0) & (depth > zs)
        zs[hit] = depth[hit]
        img[y0 : y1 + 1, x0 : x1 + 1][hit] = shaded[t]
        spin_mask[y0 : y1 + 1, x0 : x1 + 1][hit] = spins[t]
    return Image.fromarray((img * 255).astype(np.uint8)), spin_mask
