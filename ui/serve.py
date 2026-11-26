from __future__ import annotations

import argparse
import base64
import io
import json
import os
import random
import re
import shutil
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pyfqmr
import torch
import torch.nn.functional as F
import trimesh
from PIL import Image, ImageOps
from scipy.ndimage import binary_erosion, distance_transform_edt, gaussian_filter
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SF3D_ROOT = ROOT / "vendor" / "stable-fast-3d"
if str(SF3D_ROOT) not in sys.path:
    sys.path.append(str(SF3D_ROOT))
SD_URL = os.environ.get("FI_SD_URL", "http://127.0.0.1:7860")
OUT = Path(os.environ.get("FI_OUT", ROOT / "outputs"))
SAMPLES = ROOT / "samples"
OGAME_MODELS_DIR = os.environ.get("OGAME_MODELS_DIR")

OUT.mkdir(parents=True, exist_ok=True)
SAMPLES.mkdir(parents=True, exist_ok=True)

GPU_LOCK = threading.Lock()
SAFE_NAME = re.compile(r"^[\w.-]+\.(png|jpg|jpeg|webp|glb|obj)$", re.IGNORECASE)

OGAME_SHIP_TYPES = [
    "cruiser",
    "battlecruiser",
    "lightFighter",
    "heavyFighter",
    "battleship",
    "destroyer",
    "bomber",
    "deathstar",
    "smallCargo",
    "largeCargo",
    "colonyShip",
    "recycler",
    "espionageProbe",
]

PROMPT_PRESETS = [
    {
        "category": "Spaceships",
        "title": "Aurora Heavy Cruiser",
        "sample_name": "aurora-cruiser.png",
        "prompt": "Sleek white and titanium sci-fi interstellar heavy cruiser warship with glowing cyan ion thrusters, dorsal railgun turrets, hard surface armor plating, isometric 3/4 view, isolated on pure white background, studio lighting, 3D game asset",
    },
    {
        "category": "Spaceships",
        "title": "Battlecruiser Ares",
        "sample_name": "battlecruiser.jpg",
        "prompt": "Massive armored sci-fi space battlecruiser flagship with heavy twin cannon batteries, command bridge tower, and blue plasma engine nozzles, isometric 3/4 view, isolated on solid white background, PBR metal texture",
    },
    {
        "category": "Spaceships",
        "title": "Valkyrie Interceptor",
        "sample_name": "lightFighter.jpg",
        "prompt": "Agile swept-wing sci-fi starfighter interceptor, matte gunmetal hull with glowing teal cockpit canopy and twin plasma cannons, isometric 3/4 angle, isolated on solid plain white background, no shadows, clean silhouette",
    },
    {
        "category": "Spaceships",
        "title": "Atlas Heavy Freighter",
        "sample_name": "largeCargo.jpg",
        "prompt": "Industrial deep-space cargo freighter ship carrying modular orange armored ore containers, heavy thruster block, sci-fi hard-surface design, isometric 3/4 view, isolated on white studio background",
    },
    {
        "category": "Facilities",
        "title": "Crystal Refinery Spire",
        "sample_name": "crystalMine.jpg",
        "prompt": "Futuristic sci-fi planetary crystal refinery building with levitating glowing cyan energy crystal prism inside metallic containment rings, hexagonal base platform, isometric 3/4 view, isolated on white background",
    },
    {
        "category": "Facilities",
        "title": "Fusion Tokamak Core",
        "sample_name": "fusionReactor.jpg",
        "prompt": "Sci-fi magnetic confinement fusion reactor dome with glowing magenta plasma torus, armored cooling pylons, industrial metal texture, isometric 3/4 angle, isolated on solid white background",
    },
    {
        "category": "Facilities",
        "title": "Heavy Metal Bore Rig",
        "sample_name": "metalMine.jpg",
        "prompt": "Sci-fi orbital mining drilling rig complex with four steel gantry legs, rotating molten laser bore head, armored ore silos, isometric 3/4 angle, isolated on plain white background",
    },
    {
        "category": "Turrets",
        "title": "Orbital Plasma Turret",
        "prompt": "Heavy planetary defense twin plasma cannon turret mounted on an octagonal armored bunker base, glowing purple energy coils, sci-fi game prop, isometric 3/4 view, isolated on white background",
    },
    {
        "category": "Turrets",
        "title": "Gauss Railgun Battery",
        "prompt": "Dual-barrel electromagnetic gauss railgun defense turret with copper coils and tungsten armor plating on circular concrete pad, isometric 3/4 angle, isolated on white background",
    },
    {
        "category": "Mecha & Props",
        "title": "Orbital Recon Drone",
        "prompt": "Compact spherical sci-fi reconnaissance probe drone with four sensor needles, glowing cyan optical lens and gold thermal foil plating, isometric 3/4 view, isolated on plain white background",
    },
    {
        "category": "Textures",
        "title": "Molten Volcanic Planet Map",
        "prompt": "Seamless equirectangular 2:1 planetary surface texture map of a volcanic obsidian planet with glowing magma fissures and dark basalt tectonic plates, flat albedo top-down projection, no directional shadows",
    },
    {
        "category": "Textures",
        "title": "Hexagonal Titanium Hull",
        "prompt": "Seamless tileable sci-fi spaceship armor texture, dark brushed titanium hexagonal panels with subtle cyan micro-circuit seams and weathered edge wear, flat orthographic albedo map",
    },
]

_ZIMAGE_PIPE = None
_HUNYUAN_PIPE = None
_SF3D_PIPE = None
_REMBG = None


def resolve_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def check_sd_server() -> bool:
    try:
        with urllib.request.urlopen(f"{SD_URL}/sdapi/v1/sd-models", timeout=1.2) as res:
            return res.status == 200
    except Exception:
        return False


def get_zimage_pipeline():
    global _ZIMAGE_PIPE
    if _ZIMAGE_PIPE is not None:
        return _ZIMAGE_PIPE

    from diffusers import ZImagePipeline
    from optimum.quanto import freeze, qint8, quantize

    device = resolve_device()
    pipe = ZImagePipeline.from_pretrained(
        "Tongyi-MAI/Z-Image-Turbo",
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=False,
    )
    quantize(pipe.transformer, weights=qint8)
    freeze(pipe.transformer)
    quantize(pipe.text_encoder, weights=qint8)
    freeze(pipe.text_encoder)
    pipe.to(device)
    _ZIMAGE_PIPE = pipe
    return _ZIMAGE_PIPE


def get_background_remover():
    global _REMBG
    if _REMBG is None:
        from hy3dgen.rembg import BackgroundRemover

        _REMBG = BackgroundRemover()
    return _REMBG


def get_hunyuan_pipeline(dtype: torch.dtype | None = None):
    global _HUNYUAN_PIPE
    if _HUNYUAN_PIPE is not None and dtype is None:
        return _HUNYUAN_PIPE

    from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline

    device = resolve_device()
    candidates = [dtype] if dtype is not None else [torch.float16, torch.float32]
    last_error = None

    for candidate_dtype in candidates:
        try:
            pipeline = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
                "tencent/Hunyuan3D-2mini",
                subfolder="hunyuan3d-dit-v2-mini-turbo",
                use_safetensors=True,
                variant="fp16",
                device=device,
                dtype=candidate_dtype,
            )
            pipeline.enable_flashvdm(mc_algo="mc")
            pipeline.to(device=device, dtype=candidate_dtype)
            _HUNYUAN_PIPE = pipeline
            return _HUNYUAN_PIPE
        except Exception as err:
            last_error = err
            if candidate_dtype == candidates[-1]:
                raise

    raise last_error


def get_sf3d_pipeline():
    global _SF3D_PIPE
    if _SF3D_PIPE is not None:
        return _SF3D_PIPE

    from sf3d.system import SF3D

    device = resolve_device()
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    model = SF3D.from_pretrained(
        "patrickbdevaney/stable-fast-3d",
        config_name="config.yaml",
        weight_name="model.safetensors",
    )
    model.to(device)
    model.eval()
    _SF3D_PIPE = model
    return _SF3D_PIPE


def prepare_square_rgba(rgba_image: Image.Image, target_size: int = 512) -> Image.Image:
    rgba = rgba_image.convert("RGBA")
    arr = np.asarray(rgba)
    ys, xs = np.where(arr[:, :, 3] > 20)
    if len(ys) > 0 and len(xs) > 0:
        rgba = rgba.crop((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))
    inner = int(target_size * 0.85)
    contained = ImageOps.contain(rgba, (inner, inner), Image.Resampling.LANCZOS)
    canvas = Image.new("RGBA", (target_size, target_size), (0, 0, 0, 0))
    ox = (target_size - contained.width) // 2
    oy = (target_size - contained.height) // 2
    canvas.paste(contained, (ox, oy), contained)
    return canvas


def run_sf3d_triplane_encoding(sf3d_model, rgba_image: Image.Image):
    from sf3d.utils import create_intrinsic_from_fov_deg, default_cond_c2w

    sq_rgba = prepare_square_rgba(rgba_image, sf3d_model.cfg.cond_image_size)
    mask_cond, rgb_cond = sf3d_model.prepare_image(sq_rgba)
    c2w_cond = default_cond_c2w(sf3d_model.cfg.default_distance).to(sf3d_model.device)
    intrinsic, intrinsic_normed_cond = create_intrinsic_from_fov_deg(
        sf3d_model.cfg.default_fovy_deg,
        sf3d_model.cfg.cond_image_size,
        sf3d_model.cfg.cond_image_size,
    )
    batch = {
        "rgb_cond": rgb_cond,
        "mask_cond": mask_cond,
        "c2w_cond": c2w_cond.view(1, 1, 4, 4),
        "intrinsic_cond": intrinsic.to(sf3d_model.device).view(1, 1, 3, 3),
        "intrinsic_normed_cond": intrinsic_normed_cond.to(sf3d_model.device).view(1, 1, 3, 3),
    }
    with torch.no_grad():
        batch["rgb_cond"] = sf3d_model.image_processor(batch["rgb_cond"], sf3d_model.cfg.cond_image_size)
        batch["mask_cond"] = sf3d_model.image_processor(batch["mask_cond"], sf3d_model.cfg.cond_image_size)
        scene_codes, _ = sf3d_model.get_scene_codes(batch)
        global_dict = {}
        if sf3d_model.image_estimator is not None:
            global_dict.update(sf3d_model.image_estimator(batch["rgb_cond"] * batch["mask_cond"]))
    return scene_codes, global_dict


def build_sf3d_surface_sampler(
    ref_verts: np.ndarray,
    ref_faces: np.ndarray,
    sample_count: int = 180000,
) -> tuple[cKDTree, np.ndarray, float]:
    ref_tri = trimesh.Trimesh(
        vertices=np.asarray(ref_verts, dtype=np.float32),
        faces=np.asarray(ref_faces, dtype=np.int32),
        process=True,
    )
    ref_tri.fix_normals()
    if len(ref_tri.faces) > 0:
        radial_dots = np.sum(ref_tri.face_normals * (ref_tri.triangles_center - ref_tri.centroid), axis=1)
        if float(radial_dots.mean()) < 0:
            ref_tri.invert()

    pts, face_ids = trimesh.sample.sample_surface(ref_tri, sample_count)
    ref_pts = np.asarray(pts, dtype=np.float32)
    ref_nrms = np.asarray(ref_tri.face_normals[face_ids], dtype=np.float32)
    nrm_len = np.linalg.norm(ref_nrms, axis=1, keepdims=True)
    ref_nrms = ref_nrms / np.maximum(nrm_len, 1e-6)

    ref_ext = ref_pts.max(axis=0) - ref_pts.min(axis=0)
    normal_weight = float(max(ref_ext.max(), 1e-4)) * 0.22
    ref_6d = np.hstack([ref_pts, ref_nrms * normal_weight]).astype(np.float32)
    return cKDTree(ref_6d), ref_pts, normal_weight


def query_sf3d_decoder_chunked(
    sf3d_model,
    positions: torch.Tensor,
    scene_code: torch.Tensor,
    chunk_size: int = 65536,
) -> dict[str, torch.Tensor]:
    total = int(positions.shape[0])
    if total <= chunk_size:
        tri_query = sf3d_model.query_triplane(positions, scene_code)[0]
        return sf3d_model.decoder(tri_query, exclude=["density", "vertex_offset"])

    accum: dict[str, list[torch.Tensor]] = {}
    for start in range(0, total, chunk_size):
        chunk_pos = positions[start : start + chunk_size]
        tri_query = sf3d_model.query_triplane(chunk_pos, scene_code)[0]
        part = sf3d_model.decoder(tri_query, exclude=["density", "vertex_offset"])
        for key, val in part.items():
            accum.setdefault(key, []).append(val)
    return {key: torch.cat(vals, dim=0) for key, vals in accum.items()}


def bake_sf3d_triplane_onto_mesh(
    sf3d_model,
    scene_codes,
    global_dict: dict,
    triplane_vertices: np.ndarray,
    faces: np.ndarray,
    bake_resolution: int = 1024,
    undo_yaw_steps: int = 0,
    ref_mesh_verts: np.ndarray | None = None,
    ref_mesh_faces: np.ndarray | None = None,
    export_gltf_verts: np.ndarray | None = None,
) -> tuple[trimesh.Trimesh, Image.Image]:
    from sf3d.models.mesh import Mesh
    from sf3d.models.utils import convert_data, dilate_fill, float32_to_uint8_np, normalize

    preserve_indexing = export_gltf_verts is not None
    welded = trimesh.Trimesh(
        vertices=np.asarray(triplane_vertices, dtype=np.float32),
        faces=np.asarray(faces, dtype=np.int32),
        process=not preserve_indexing,
    )
    if not preserve_indexing:
        welded.fix_normals()
    if len(welded.faces) > 0:
        radial_dots = np.sum(welded.face_normals * (welded.triangles_center - welded.centroid), axis=1)
        if float(radial_dots.mean()) < 0:
            welded.invert()

    welded_verts = np.asarray(welded.vertices, dtype=np.float32)
    welded_faces = np.asarray(welded.faces, dtype=np.int32)
    welded_normals = np.asarray(welded.vertex_normals, dtype=np.float32)
    smooth_unwelded_normals = welded_normals[welded_faces].reshape(-1, 3)

    surface_sampler = None
    if ref_mesh_verts is not None and ref_mesh_faces is not None and len(ref_mesh_faces) > 0:
        surface_sampler = build_sf3d_surface_sampler(ref_mesh_verts, ref_mesh_faces)

    with torch.no_grad():
        v_pos_t = torch.from_numpy(welded_verts).to(sf3d_model.device, dtype=torch.float32)
        t_idx_t = torch.from_numpy(welded_faces).to(sf3d_model.device, dtype=torch.int64)
        sf3d_mesh = Mesh(v_pos_t, t_idx_t)
        sf3d_mesh.unwrap_uv()
        if len(smooth_unwelded_normals) == sf3d_mesh.v_pos.shape[0]:
            sf3d_mesh._v_nrm = torch.from_numpy(smooth_unwelded_normals.copy()).to(
                sf3d_model.device, dtype=torch.float32
            )
            sf3d_mesh._v_tng = sf3d_mesh._compute_vertex_tangent()

        rast = sf3d_model.baker.rasterize(sf3d_mesh.v_tex, sf3d_mesh.t_pos_idx, bake_resolution)
        bake_mask = sf3d_model.baker.get_mask(rast)
        pos_bake = sf3d_model.baker.interpolate(sf3d_mesh.v_pos, rast, sf3d_mesh.t_pos_idx)
        gb_pos = pos_bake[bake_mask]

        nrm = sf3d_model.baker.interpolate(sf3d_mesh.v_nrm, rast, sf3d_mesh.t_pos_idx)
        gb_nrm = F.normalize(nrm[bake_mask], dim=-1)

        if surface_sampler is not None and gb_pos.shape[0] > 0:
            kd_tree, ref_pts, normal_weight = surface_sampler
            q_pos_np = gb_pos.detach().cpu().numpy().astype(np.float32)
            q_nrm_np = gb_nrm.detach().cpu().numpy().astype(np.float32)
            query_6d = np.hstack([q_pos_np, q_nrm_np * normal_weight]).astype(np.float32)
            _, nn_idx = kd_tree.query(query_6d, k=1, workers=-1)
            query_pos = torch.from_numpy(ref_pts[nn_idx]).to(sf3d_model.device, dtype=torch.float32)
        else:
            query_pos = gb_pos

        decoded = query_sf3d_decoder_chunked(sf3d_model, query_pos, scene_codes[0])
        decoded["normal"] = gb_nrm
        for k, v in global_dict.items():
            if k.startswith("decoder_"):
                decoded[k.replace("decoder_", "")] = v[0]

        perturb_nrm = normalize(decoded["perturb_normal"])
        if surface_sampler is not None:
            align_dot = (perturb_nrm * gb_nrm).sum(dim=-1, keepdim=True)
            safe_blend = torch.clamp((align_dot - 0.15) / 0.55, 0.0, 1.0)
            perturb_nrm = F.normalize(gb_nrm * (1.0 - safe_blend) + perturb_nrm * safe_blend, dim=-1)

        mat_out = {
            "albedo": decoded["features"].clamp(0.0, 1.0),
            "roughness": decoded["roughness"],
            "metallic": decoded["metallic"],
            "normal": perturb_nrm,
            "bump": None,
        }

        for k, v in list(mat_out.items()):
            if v is None:
                continue
            if v.shape[0] == 1:
                mat_out[k] = v[0]
            else:
                f = torch.zeros(
                    bake_resolution,
                    bake_resolution,
                    v.shape[-1],
                    dtype=v.dtype,
                    device=v.device,
                )
                if k == "normal":
                    tng = sf3d_model.baker.interpolate(sf3d_mesh.v_tng, rast, sf3d_mesh.t_pos_idx)
                    gb_tng = F.normalize(tng[bake_mask], dim=-1)
                    gb_btng = F.normalize(torch.cross(gb_nrm, gb_tng, dim=-1), dim=-1)
                    normal = F.normalize(mat_out["normal"], dim=-1)
                    tangent_matrix = torch.stack([gb_tng, gb_btng, gb_nrm], dim=-1)
                    normal_tangent = torch.bmm(tangent_matrix.transpose(1, 2), normal.unsqueeze(-1)).squeeze(-1)
                    normal_tangent = (normal_tangent * 0.5 + 0.5).clamp(0, 1)
                    f[bake_mask] = normal_tangent.view(-1, 3)
                    mat_out["bump"] = f
                else:
                    f[bake_mask] = v.view(-1, v.shape[-1])
                    mat_out[k] = f

        def uv_padding(arr):
            if arr.ndim == 1:
                return arr
            return (
                dilate_fill(
                    arr.permute(2, 0, 1)[None, ...].contiguous(),
                    bake_mask.unsqueeze(0).unsqueeze(0),
                    iterations=max(4, bake_resolution // 150),
                )
                .squeeze(0)
                .permute(1, 2, 0)
                .contiguous()
            )

        verts_tri = convert_data(sf3d_mesh.v_pos).astype(np.float32)
        nrms_tri = convert_data(sf3d_mesh.v_nrm).astype(np.float32)
        faces_unwelded = convert_data(sf3d_mesh.t_pos_idx).astype(np.int32)
        uvs_np = convert_data(sf3d_mesh.v_tex).astype(np.float32)

        albedo_img = Image.fromarray(float32_to_uint8_np(convert_data(uv_padding(mat_out["albedo"])))).convert("RGB")
        metallic = float(mat_out["metallic"].squeeze().cpu().item())
        roughness = float(mat_out["roughness"].squeeze().cpu().item())

        bump_img = None
        if mat_out.get("bump") is not None:
            bump_np = convert_data(uv_padding(mat_out["bump"]))
            bump_up = np.ones_like(bump_np)
            bump_up[..., :2] = 0.5
            bump_up[..., 2:] = 1.0
            bump_img = Image.fromarray(
                float32_to_uint8_np(
                    bump_np,
                    dither=True,
                    dither_mask=np.all(bump_np == bump_up, axis=-1, keepdims=True).astype(np.float32),
                )
            ).convert("RGB")

    if torch.backends.mps.is_available():
        torch.mps.empty_cache()

    if export_gltf_verts is not None and len(export_gltf_verts) == len(welded_verts):
        orig_mesh = trimesh.Trimesh(
            vertices=np.asarray(export_gltf_verts, dtype=np.float32),
            faces=welded_faces,
            process=False,
        )
        orig_normals = np.asarray(orig_mesh.vertex_normals, dtype=np.float32)
        verts_gltf = np.asarray(export_gltf_verts, dtype=np.float32)[welded_faces].reshape(-1, 3)
        normals_gltf = orig_normals[welded_faces].reshape(-1, 3)
    else:
        verts_gltf = np.stack([-verts_tri[:, 1], verts_tri[:, 2], -verts_tri[:, 0]], axis=1).astype(np.float32)
        normals_gltf = np.stack([-nrms_tri[:, 1], nrms_tri[:, 2], -nrms_tri[:, 0]], axis=1).astype(np.float32)

        for _ in range(undo_yaw_steps % 4):
            verts_gltf = np.stack([verts_gltf[:, 2], verts_gltf[:, 1], -verts_gltf[:, 0]], axis=1).astype(np.float32)
            normals_gltf = np.stack([normals_gltf[:, 2], normals_gltf[:, 1], -normals_gltf[:, 0]], axis=1).astype(np.float32)

    norms_len = np.linalg.norm(normals_gltf, axis=1, keepdims=True)
    normals_gltf = normals_gltf / np.maximum(norms_len, 1e-6)
    verts_gltf = normalize_mesh_bounds(verts_gltf, target_extent=3.6)

    material = trimesh.visual.material.PBRMaterial(
        baseColorTexture=albedo_img,
        normalTexture=bump_img,
        metallicFactor=max(0.2, min(0.85, metallic)),
        roughnessFactor=max(0.25, min(0.75, roughness)),
        doubleSided=True,
    )
    out_mesh = trimesh.Trimesh(
        vertices=verts_gltf,
        faces=faces_unwelded,
        vertex_normals=normals_gltf,
        process=False,
    )
    out_mesh.visual = trimesh.visual.TextureVisuals(uv=uvs_np, image=albedo_img, material=material)
    return out_mesh, albedo_img


def align_gltf_verts_to_sf3d_triplane(hy_verts_gltf: np.ndarray, ref_tri_verts: np.ndarray) -> tuple[np.ndarray, int]:
    if len(ref_tri_verts) == 0 or len(hy_verts_gltf) == 0:
        return np.stack([-hy_verts_gltf[:, 2], -hy_verts_gltf[:, 0], hy_verts_gltf[:, 1]], axis=1), 0

    ref_min = ref_tri_verts.min(axis=0)
    ref_max = ref_tri_verts.max(axis=0)
    ref_center = (ref_min + ref_max) * 0.5
    ref_half = np.maximum((ref_max - ref_min) * 0.5, 1e-4)

    ref_idx = np.linspace(0, len(ref_tri_verts) - 1, min(3000, len(ref_tri_verts)), dtype=np.int32)
    ref_sample = ref_tri_verts[ref_idx].astype(np.float32)
    ref_tree = cKDTree(ref_sample)

    best_chamfer = float("inf")
    best_step = 0
    best_tri = None
    hy_sample_idx = np.linspace(0, len(hy_verts_gltf) - 1, min(3000, len(hy_verts_gltf)), dtype=np.int32)

    for k in range(4):
        pts = hy_verts_gltf.copy()
        for _ in range(k):
            pts = np.stack([-pts[:, 2], pts[:, 1], pts[:, 0]], axis=1)
        tri = np.stack([-pts[:, 2], -pts[:, 0], pts[:, 1]], axis=1).astype(np.float32)
        t_min = tri.min(axis=0)
        t_max = tri.max(axis=0)
        t_center = (t_min + t_max) * 0.5
        t_half = np.maximum((t_max - t_min) * 0.5, 1e-4)
        aligned = ((tri - t_center) / t_half * ref_half + ref_center).astype(np.float32)
        aligned_sample = aligned[hy_sample_idx]
        d_hy_to_ref, _ = ref_tree.query(aligned_sample, k=1, workers=-1)
        d_ref_to_hy, _ = cKDTree(aligned_sample).query(ref_sample, k=1, workers=-1)
        chamfer = float(d_hy_to_ref.mean() + d_ref_to_hy.mean())
        if chamfer < best_chamfer:
            best_chamfer = chamfer
            best_step = k
            best_tri = aligned

    return best_tri, best_step


def generate_sf3d_mesh_and_texture(
    rgba_image: Image.Image,
    target_faces: int,
    bake_resolution: int = 1024,
) -> tuple[trimesh.Trimesh, Image.Image]:
    sf3d_model = get_sf3d_pipeline()
    scene_codes, global_dict = run_sf3d_triplane_encoding(sf3d_model, rgba_image)
    with torch.no_grad():
        raw_mesh = sf3d_model.triplane_to_meshes(scene_codes)[0]
    raw_verts = raw_mesh.v_pos.detach().cpu().numpy().astype(np.float32)
    raw_faces = raw_mesh.t_pos_idx.detach().cpu().numpy().astype(np.int32)
    if len(raw_faces) == 0:
        raise ValueError("SF3D produced an empty mesh from the input image.")
    dec_verts, dec_faces = simplify_mesh(raw_verts, raw_faces, target_faces)
    return bake_sf3d_triplane_onto_mesh(
        sf3d_model,
        scene_codes,
        global_dict,
        dec_verts,
        dec_faces,
        bake_resolution=bake_resolution,
        ref_mesh_verts=raw_verts,
        ref_mesh_faces=raw_faces,
    )


def clean_trimesh(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    from hy3dgen.shapegen import DegenerateFaceRemover, FloaterRemover

    try:
        mesh = FloaterRemover()(mesh)
        mesh = DegenerateFaceRemover()(mesh)
    except Exception:
        components = mesh.split(only_watertight=False)
        if components:
            mesh = max(components, key=lambda part: len(part.faces))

    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(list(mesh.geometry.values()))

    return mesh


def normalize_mesh_bounds(vertices: np.ndarray, target_extent: float = 3.6) -> np.ndarray:
    min_bounds = vertices.min(axis=0)
    max_bounds = vertices.max(axis=0)
    center = (min_bounds + max_bounds) * 0.5
    centered = vertices - center
    max_extent = float((max_bounds - min_bounds).max())
    if max_extent > 0:
        centered = centered * (target_extent / max_extent)
    return centered


def simplify_mesh(vertices: np.ndarray, faces: np.ndarray, target_faces: int) -> tuple[np.ndarray, np.ndarray]:
    pre_mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=True)
    try:
        trimesh.smoothing.filter_taubin(pre_mesh, lamb=0.5, nu=-0.53, iterations=8)
    except Exception:
        pass
    v_arr = np.asarray(pre_mesh.vertices, dtype=np.float32)
    f_arr = np.asarray(pre_mesh.faces, dtype=np.int32)
    if len(f_arr) > target_faces:
        simplifier = pyfqmr.Simplify()
        simplifier.setMesh(v_arr.astype(np.float64), f_arr.astype(np.int32))
        simplifier.simplify_mesh(
            target_count=target_faces,
            aggressiveness=5,
            preserve_border=True,
            verbose=0,
        )
        dec_vertices, dec_faces, _ = simplifier.getMesh()
        post_mesh = trimesh.Trimesh(
            vertices=np.asarray(dec_vertices, dtype=np.float32),
            faces=np.asarray(dec_faces, dtype=np.int32),
            process=True,
        )
        try:
            trimesh.smoothing.filter_taubin(post_mesh, lamb=0.45, nu=-0.48, iterations=3)
        except Exception:
            pass
        return np.asarray(post_mesh.vertices, dtype=np.float32), np.asarray(post_mesh.faces, dtype=np.int32)
    return v_arr, f_arr


def extract_ship_palette(rgba_image: Image.Image) -> tuple[dict[str, np.ndarray], np.ndarray]:
    rgba = rgba_image.convert("RGBA")
    arr = np.asarray(rgba)
    alpha = arr[:, :, 3]
    if alpha.min() < 250:
        mask = alpha > 40
        eroded = binary_erosion(mask, iterations=4)
        fg_mask = eroded if int(eroded.sum()) >= 64 else mask
    else:
        rgb_u8 = arr[:, :, :3].astype(np.float32)
        border = np.concatenate([rgb_u8[0, :], rgb_u8[-1, :], rgb_u8[:, 0], rgb_u8[:, -1]], axis=0)
        bg_rgb = np.median(border, axis=0)
        dist = np.linalg.norm(rgb_u8 - bg_rgb, axis=2)
        lum_all = 0.299 * rgb_u8[:, :, 0] + 0.587 * rgb_u8[:, :, 1] + 0.114 * rgb_u8[:, :, 2]
        fg_mask = (dist > 22.0) & (lum_all > 18.0)
        if int(fg_mask.sum()) < 64:
            fg_mask = lum_all > 20.0
    if not fg_mask.any():
        fg_mask = np.ones(arr.shape[:2], dtype=bool)

    ys, xs = np.where(fg_mask)
    crop_arr = arr[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    crop_mask = fg_mask[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    crop_rgb = crop_arr[:, :, :3].copy()
    if crop_mask.any() and not crop_mask.all():
        idx = distance_transform_edt(~crop_mask, return_distances=False, return_indices=True)
        crop_rgb = crop_rgb[idx[0], idx[1]]

    fg_pixels = arr[:, :, :3][fg_mask].astype(np.float32)
    lum = 0.299 * fg_pixels[:, 0] + 0.587 * fg_pixels[:, 1] + 0.114 * fg_pixels[:, 2]
    cmax = fg_pixels.max(axis=1)
    cmin = fg_pixels.min(axis=1)
    sat = (cmax - cmin) / np.maximum(cmax, 1.0)

    lo_l, hi_l = np.percentile(lum, [18, 88])
    mid_mask = (lum >= lo_l) & (lum <= hi_l)
    hull_pool = fg_pixels[mid_mask & (sat < 0.45)]
    if len(hull_pool) < 16:
        hull_pool = fg_pixels[mid_mask] if int(mid_mask.sum()) >= 16 else fg_pixels

    hull_lum = 0.299 * hull_pool[:, 0] + 0.587 * hull_pool[:, 1] + 0.114 * hull_pool[:, 2]
    dark_cut = np.percentile(hull_lum, 38)
    light_cut = np.percentile(hull_lum, 62)
    hull_dark = np.median(hull_pool[hull_lum <= dark_cut], axis=0)
    hull_light = np.median(hull_pool[hull_lum >= light_cut], axis=0)
    hull_dark = np.clip(hull_dark, 42.0, 165.0)
    hull_light = np.clip(np.maximum(hull_light, hull_dark + 28.0), 95.0, 225.0)

    accent_mask = mid_mask & (sat >= 0.30)
    accent_pool = fg_pixels[accent_mask]
    if len(accent_pool) >= 16:
        a_sat = sat[accent_mask]
        top_cut = np.percentile(a_sat, 70)
        accent = np.clip(np.median(accent_pool[a_sat >= top_cut], axis=0) * 1.05, 50.0, 240.0)
    else:
        accent = np.array([212.0, 122.0, 58.0], dtype=np.float32)

    glow_mask = (lum >= np.percentile(lum, 76)) & (sat >= 0.25)
    glow_pool = fg_pixels[glow_mask]
    if len(glow_pool) >= 12:
        glow = np.clip(np.median(glow_pool, axis=0) * 1.18, 70.0, 255.0)
    else:
        glow = np.array([56.0, 218.0, 255.0], dtype=np.float32)

    fg_img = Image.fromarray(crop_rgb, mode="RGB").resize((512, 512), Image.Resampling.BILINEAR)
    fg_tint = gaussian_filter(np.asarray(fg_img, dtype=np.float32), sigma=(18, 18, 0))
    fg_tint = fg_tint - fg_tint.mean(axis=(0, 1), keepdims=True)
    palette = {
        "hull_dark": hull_dark.astype(np.float32),
        "hull_light": hull_light.astype(np.float32),
        "accent": accent.astype(np.float32),
        "glow": glow.astype(np.float32),
    }
    return palette, fg_tint


def build_inpainted_albedo_texture(rgba_image: Image.Image, size: int = 1024) -> Image.Image:
    palette, fg_tint = extract_ship_palette(rgba_image)
    h = size // 2
    yy, xx = np.mgrid[0:h, 0:h]
    hull_dark = palette["hull_dark"]
    hull_light = palette["hull_light"]
    accent = palette["accent"]
    glow = palette["glow"]

    if fg_tint.shape[0] != h:
        tint_img = Image.fromarray(np.clip(fg_tint + 128.0, 0, 255).astype(np.uint8), mode="RGB").resize(
            (h, h), Image.Resampling.BILINEAR
        )
        fg_tint = np.asarray(tint_img, dtype=np.float32) - 128.0

    plate_hash = ((xx // 64) * 37 + (yy // 64) * 17) % 5
    plate_mix = plate_hash.astype(np.float32)[:, :, None] / 4.0
    sub_hash = ((xx // 32) * 13 + (yy // 32) * 29) % 3
    sub_mix = sub_hash.astype(np.float32)[:, :, None] * 0.08
    brush = np.sin(yy.astype(np.float32) * 0.9 + (xx // 64).astype(np.float32)) * 4.5
    tl = (
        hull_dark[None, None, :] * (1.0 - plate_mix * 0.72)
        + hull_light[None, None, :] * (plate_mix * 0.72 + sub_mix)
        + brush[:, :, None]
        + fg_tint * 0.16
    )
    seam_tl = (xx % 64 < 2) | (yy % 64 < 2) | ((xx % 32 == 0) & (yy % 2 == 0))
    bevel_tl = ((xx % 64 == 2) | (yy % 64 == 2)) & ~seam_tl
    rivet_tl = ((xx % 64 == 6) | (xx % 64 == 58)) & ((yy % 64 == 6) | (yy % 64 == 58))
    tl[seam_tl] = hull_dark * 0.42
    tl[bevel_tl] = np.clip(tl[bevel_tl] * 1.18 + 10.0, 0, 255)
    tl[rivet_tl] = np.clip(hull_light * 1.22, 0, 255)

    tr_base = hull_dark[None, None, :] * 0.55 + hull_light[None, None, :] * 0.45 + brush[:, :, None]
    stripe_band = ((yy % 64) >= 6) & ((yy % 64) < 18)
    hazard = (((xx + yy) // 12) % 2 == 0) & ((yy % 64) >= 22) & ((yy % 64) < 30)
    tr = tr_base + fg_tint * 0.12
    tr[stripe_band] = accent[None, None, :]
    tr[hazard] = accent[None, None, :] * 0.85
    seam_tr = (xx % 64 < 2) | (yy % 32 < 2)
    tr[seam_tr] = hull_dark * 0.36

    bl = np.broadcast_to(hull_dark[None, None, :] * 0.65, (h, h, 3)).copy()
    louver = (yy % 16) < 4
    conduit = (xx % 48) < 3
    bl[louver] = hull_dark * 0.35
    bl[conduit] = hull_light * 0.72
    win_row = (yy % 32 >= 18) & (yy % 32 <= 22)
    win_col = (xx % 16 >= 4) & (xx % 16 <= 11)
    win_sparse = (((xx // 16) * 7 + (yy // 32) * 11) % 3) != 0
    win_mask = win_row & win_col & win_sparse & ~conduit
    win_col_rgb = np.clip(glow * 0.65 + np.array([255.0, 238.0, 200.0]) * 0.35, 140, 255)
    bl[win_mask] = win_col_rgb[None, None, :]

    cell_u = ((xx % 128).astype(np.float32) - 64.0) / 54.0
    cell_v = ((yy % 128).astype(np.float32) - 64.0) / 54.0
    rad = np.sqrt(cell_u * cell_u + cell_v * cell_v)
    nozzle_core = np.clip(1.0 - rad, 0.0, 1.0) ** 1.4
    core_hot = np.clip(1.0 - rad * 1.45, 0.0, 1.0) ** 2.0
    br = (
        hull_dark[None, None, :] * 0.35 * (1.0 - nozzle_core[:, :, None])
        + glow[None, None, :] * nozzle_core[:, :, None]
        + np.array([245.0, 250.0, 255.0])[None, None, :] * (core_hot[:, :, None] * 0.65)
    )
    ring_seam = (np.abs(rad - 0.92) < 0.05) | (xx % 128 < 2) | (yy % 128 < 2)
    br[ring_seam] = hull_dark * 0.48

    atlas = np.zeros((size, size, 3), dtype=np.uint8)
    atlas[:h, :h] = np.clip(tl, 0, 255).astype(np.uint8)
    atlas[:h, h:] = np.clip(tr, 0, 255).astype(np.uint8)
    atlas[h:, :h] = np.clip(bl, 0, 255).astype(np.uint8)
    atlas[h:, h:] = np.clip(br, 0, 255).astype(np.uint8)
    return Image.fromarray(atlas, mode="RGB")


def compute_semantic_triplanar_uvs(base_mesh: trimesh.Trimesh) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    vertices = np.asarray(base_mesh.vertices, dtype=np.float32)
    faces = np.asarray(base_mesh.faces, dtype=np.int32)
    if len(faces) == 0:
        return vertices, faces, np.zeros((0, 3), dtype=np.float32), np.zeros((0, 2), dtype=np.float32)

    vertex_normals = np.asarray(base_mesh.vertex_normals, dtype=np.float32)
    face_normals = np.asarray(base_mesh.face_normals, dtype=np.float32)

    neighbor_sum = np.zeros_like(vertices)
    neighbor_cnt = np.zeros((len(vertices), 1), dtype=np.float32)
    edges = base_mesh.edges_unique
    if len(edges) > 0:
        np.add.at(neighbor_sum, edges[:, 0], vertices[edges[:, 1]])
        np.add.at(neighbor_sum, edges[:, 1], vertices[edges[:, 0]])
        np.add.at(neighbor_cnt, edges[:, 0], 1.0)
        np.add.at(neighbor_cnt, edges[:, 1], 1.0)
    neighbor_avg = neighbor_sum / np.maximum(neighbor_cnt, 1.0)
    v_cavity = np.sum((neighbor_avg - vertices) * vertex_normals, axis=1)
    face_cavity = v_cavity[faces].mean(axis=1)

    centers = vertices[faces].mean(axis=1)
    bmin = vertices.min(axis=0)
    bmax = vertices.max(axis=0)
    ext = np.maximum(bmax - bmin, 1e-4)
    rel = (centers - bmin) / ext

    long_axis = 0 if ext[0] >= ext[2] else 2
    low_pts = vertices[vertices[:, long_axis] < bmin[long_axis] + 0.2 * ext[long_axis]]
    high_pts = vertices[vertices[:, long_axis] > bmax[long_axis] - 0.2 * ext[long_axis]]
    low_spread = float(low_pts[:, 1].std() + low_pts[:, 2 - long_axis].std()) if len(low_pts) > 4 else 0.0
    high_spread = float(high_pts[:, 1].std() + high_pts[:, 2 - long_axis].std()) if len(high_pts) > 4 else 0.0
    stern_at_high = high_spread >= low_spread

    if stern_at_high:
        rear_zone = (rel[:, long_axis] > 0.85) & (face_normals[:, long_axis] > 0.52)
    else:
        rear_zone = (rel[:, long_axis] < 0.15) & (face_normals[:, long_axis] < -0.52)

    cav_hi = float(np.percentile(face_cavity, 78)) if len(face_cavity) > 8 else 0.0
    is_thruster = rear_zone & (face_cavity >= -0.004)
    is_greeble = ~is_thruster & (((rel[:, 1] > 0.68) & (np.abs(face_normals[:, 1]) < 0.65)) | (face_cavity > cav_hi))
    is_accent = ~is_thruster & ~is_greeble & (
        ((np.abs(face_normals[:, 1]) < 0.55) & (rel[:, 1] > 0.28) & (rel[:, 1] <= 0.68))
        | (((rel[:, long_axis] * 6.0) % 1.0) > 0.72)
    )

    quad_u0 = np.zeros(len(faces), dtype=np.float32)
    quad_v0 = np.full(len(faces), 0.5, dtype=np.float32)

    quad_u0[is_accent] = 0.5
    quad_v0[is_accent] = 0.5

    quad_u0[is_greeble] = 0.0
    quad_v0[is_greeble] = 0.0

    quad_u0[is_thruster] = 0.5
    quad_v0[is_thruster] = 0.0

    dom = np.argmax(np.abs(face_normals), axis=1)
    tri_v = vertices[faces]
    raw_u = np.empty((len(faces), 3), dtype=np.float32)
    raw_v = np.empty((len(faces), 3), dtype=np.float32)

    m0 = dom == 0
    m1 = dom == 1
    m2 = dom == 2
    raw_u[m0] = tri_v[m0, :, 2]
    raw_v[m0] = tri_v[m0, :, 1]
    raw_u[m1] = tri_v[m1, :, 0]
    raw_v[m1] = tri_v[m1, :, 2]
    raw_u[m2] = tri_v[m2, :, 0]
    raw_v[m2] = tri_v[m2, :, 1]

    tile_scale = 0.42
    su = raw_u * tile_scale
    sv = raw_v * tile_scale
    base_u = np.floor(su.mean(axis=1, keepdims=True))
    base_v = np.floor(sv.mean(axis=1, keepdims=True))
    loc_u = np.clip((su - base_u) * 0.44 + 0.03, 0.02, 0.48)
    loc_v = np.clip((sv - base_v) * 0.44 + 0.03, 0.02, 0.48)

    tri_u = quad_u0[:, None] + loc_u
    tri_v_uv = quad_v0[:, None] + loc_v
    unwelded_uvs = np.stack([tri_u.reshape(-1), tri_v_uv.reshape(-1)], axis=1).astype(np.float32)
    unwelded_vertices = tri_v.reshape(-1, 3).astype(np.float32)
    unwelded_normals = vertex_normals[faces].reshape(-1, 3).astype(np.float32)
    unwelded_faces = np.arange(len(faces) * 3, dtype=np.int32).reshape(-1, 3)
    return unwelded_vertices, unwelded_faces, unwelded_normals, unwelded_uvs


def apply_baked_texture(mesh: trimesh.Trimesh, rgba_image: Image.Image) -> tuple[trimesh.Trimesh, Image.Image]:
    base_mesh = trimesh.Trimesh(
        vertices=np.asarray(mesh.vertices, dtype=np.float32),
        faces=np.asarray(mesh.faces, dtype=np.int32),
        process=True,
    )
    base_mesh.fix_normals()
    if len(base_mesh.faces) > 0:
        radial_dots = np.sum(base_mesh.face_normals * (base_mesh.triangles_center - base_mesh.centroid), axis=1)
        if float(radial_dots.mean()) < 0:
            base_mesh.invert()

    albedo = build_inpainted_albedo_texture(rgba_image, size=1024)
    u_verts, u_faces, u_normals, u_uvs = compute_semantic_triplanar_uvs(base_mesh)
    material = trimesh.visual.material.PBRMaterial(
        baseColorTexture=albedo,
        metallicFactor=0.48,
        roughnessFactor=0.36,
        doubleSided=True,
    )
    out_mesh = trimesh.Trimesh(
        vertices=u_verts,
        faces=u_faces,
        vertex_normals=u_normals,
        process=False,
    )
    out_mesh.visual = trimesh.visual.TextureVisuals(uv=u_uvs, image=albedo, material=material)
    return out_mesh, albedo


def generate_2d_image(body: dict) -> dict:
    prompt = str(body.get("prompt", "")).strip()[:2000]
    if not prompt:
        raise ValueError("Write a prompt first.")
    w = int(body.get("width", 512))
    h = int(body.get("height", 512))
    if not (256 <= w <= 2048 and 256 <= h <= 2048 and w % 64 == 0 and h % 64 == 0):
        raise ValueError("Width and height must be multiples of 64 between 256 and 2048.")
    steps = max(1, min(int(body.get("steps", 6)), 30))
    raw_seed = body.get("seed")
    seed = int(raw_seed) if str(raw_seed or "").strip().isdigit() else random.randint(0, 2**31 - 1)

    item_id = f"{time.strftime('%Y%m%d-%H%M%S')}-{seed}"
    filename = f"{item_id}.png"
    out_path = OUT / filename

    with GPU_LOCK:
        t0 = time.time()
        if check_sd_server():
            req = json.dumps(
                {
                    "prompt": prompt,
                    "width": w,
                    "height": h,
                    "steps": steps,
                    "cfg_scale": 1.0,
                    "seed": seed,
                }
            ).encode()
            with urllib.request.urlopen(
                urllib.request.Request(f"{SD_URL}/sdapi/v1/txt2img", req, {"content-type": "application/json"}),
                timeout=900,
            ) as res:
                png_bytes = base64.b64decode(json.loads(res.read())["images"][0])
            out_path.write_bytes(png_bytes)
            engine_name = "sd.cpp (int8_convrot)"
        else:
            pipe = get_zimage_pipeline()
            image = pipe(
                prompt=prompt,
                height=h,
                width=w,
                num_inference_steps=max(2, steps + 1),
                guidance_scale=0.0,
                generator=torch.Generator(device="cpu").manual_seed(seed),
            ).images[0]
            image.save(out_path)
            engine_name = "Z-Image-Turbo (qint8 MPS)"
        secs = round(time.time() - t0, 2)

    meta = {
        "id": item_id,
        "mode": "txt2img",
        "name": filename,
        "url": f"/outputs/{filename}",
        "image_url": f"/outputs/{filename}",
        "prompt": prompt,
        "width": w,
        "height": h,
        "steps": steps,
        "seed": seed,
        "seconds": secs,
        "engine": engine_name,
        "created_at": time.time(),
    }
    (OUT / f"{item_id}.json").write_text(json.dumps(meta, indent=2))
    return meta


def resolve_input_image(body: dict, item_id: str) -> tuple[Image.Image, str]:
    image_b64 = body.get("image_base64")
    if image_b64:
        if "," in image_b64:
            image_b64 = image_b64.split(",", 1)[1]
        raw_bytes = base64.b64decode(image_b64)
        pil_img = Image.open(io.BytesIO(raw_bytes))
        src_name = f"{item_id}.source.png"
        pil_img.save(OUT / src_name)
        return pil_img, f"/outputs/{src_name}"

    sample_name = str(body.get("sample_name", "")).strip()
    if sample_name:
        if not SAFE_NAME.match(sample_name) or not (SAMPLES / sample_name).is_file():
            raise ValueError(f"Sample image not found: {sample_name}")
        return Image.open(SAMPLES / sample_name), f"/samples/{sample_name}"

    source_url = str(body.get("source_url", "")).strip()
    if source_url.startswith("/samples/"):
        fname = source_url[len("/samples/") :]
        if SAFE_NAME.match(fname) and (SAMPLES / fname).is_file():
            return Image.open(SAMPLES / fname), f"/samples/{fname}"
    if source_url.startswith("/outputs/"):
        fname = source_url[len("/outputs/") :]
        if SAFE_NAME.match(fname) and (OUT / fname).is_file():
            return Image.open(OUT / fname), f"/outputs/{fname}"

    raise ValueError("Provide an uploaded image, sample_name, or source_url.")


def generate_3d_mesh(body: dict) -> dict:
    steps = max(1, min(int(body.get("steps", 5)), 30))
    octree_resolution = max(128, min(int(body.get("octree_resolution", 256)), 384))
    target_faces = max(500, min(int(body.get("target_faces", 6000)), 50000))
    remove_bg = bool(body.get("remove_bg", True))
    raw_seed = body.get("seed")
    seed = int(raw_seed) if str(raw_seed or "").strip().isdigit() else random.randint(0, 2**31 - 1)
    prompt = str(body.get("prompt", "")).strip()[:2000]
    mode = str(body.get("mode", "img23d"))
    engine_3d = str(body.get("engine_3d", "hunyuan_sf3d")).strip()
    if engine_3d not in ("hunyuan_sf3d", "sf3d", "hunyuan_pbr"):
        engine_3d = "hunyuan_sf3d"

    item_id = f"{time.strftime('%Y%m%d-%H%M%S')}-{seed}"
    pil_image, source_image_url = resolve_input_image(body, item_id)

    rgba_name = f"{item_id}.rgba.png"
    tex_name = f"{item_id}.texture.png"
    glb_name = f"{item_id}.glb"
    obj_name = f"{item_id}.obj"

    with GPU_LOCK:
        t0 = time.time()
        if remove_bg:
            if pil_image.mode == "RGBA" and np.asarray(pil_image.getchannel("A")).min() < 250:
                rgba_image = pil_image
            else:
                remover = get_background_remover()
                rgba_image = remover(pil_image.convert("RGB"))
                if rgba_image.mode != "RGBA":
                    rgba_image = rgba_image.convert("RGBA")
        else:
            rgba_image = pil_image.convert("RGBA")

        rgba_image.save(OUT / rgba_name)

        if engine_3d == "sf3d":
            out_mesh, albedo_image = generate_sf3d_mesh_and_texture(
                rgba_image,
                target_faces=target_faces,
                bake_resolution=1024,
            )
            engine_label = "SF3D (Stable Fast 3D 3.75G)"
        else:
            pipeline = get_hunyuan_pipeline()
            try:
                mesh = pipeline(
                    image=rgba_image,
                    num_inference_steps=steps,
                    octree_resolution=octree_resolution,
                    num_chunks=20000,
                    mc_algo="mc",
                    generator=torch.Generator(device="cpu").manual_seed(seed),
                    output_type="trimesh",
                )[0]
            except Exception:
                pipeline = get_hunyuan_pipeline(dtype=torch.float32)
                mesh = pipeline(
                    image=rgba_image,
                    num_inference_steps=steps,
                    octree_resolution=octree_resolution,
                    num_chunks=20000,
                    mc_algo="mc",
                    generator=torch.Generator(device="cpu").manual_seed(seed),
                    output_type="trimesh",
                )[0]

            mesh = clean_trimesh(mesh)
            vertices = np.asarray(mesh.vertices, dtype=np.float32)
            faces = np.asarray(mesh.faces, dtype=np.int32)
            dec_vertices, dec_faces = simplify_mesh(vertices, faces, target_faces)
            normalized = normalize_mesh_bounds(dec_vertices, target_extent=3.6)

            out_mesh = trimesh.Trimesh(vertices=normalized, faces=dec_faces, process=True)
            out_mesh.fix_normals()
            if len(out_mesh.faces) > 0:
                radial_dots = np.sum(out_mesh.face_normals * (out_mesh.triangles_center - out_mesh.centroid), axis=1)
                if float(radial_dots.mean()) < 0:
                    out_mesh.invert()

            if engine_3d == "hunyuan_sf3d":
                sf3d_model = get_sf3d_pipeline()
                scene_codes, global_dict = run_sf3d_triplane_encoding(sf3d_model, rgba_image)
                with torch.no_grad():
                    ref_mesh = sf3d_model.triplane_to_meshes(scene_codes)[0]
                ref_verts = ref_mesh.v_pos.detach().cpu().numpy().astype(np.float32)
                ref_faces = ref_mesh.t_pos_idx.detach().cpu().numpy().astype(np.int32)
                hy_gltf_verts = np.asarray(out_mesh.vertices, dtype=np.float32)
                hy_faces = np.asarray(out_mesh.faces, dtype=np.int32)
                tri_verts, yaw_steps = align_gltf_verts_to_sf3d_triplane(hy_gltf_verts, ref_verts)
                out_mesh, albedo_image = bake_sf3d_triplane_onto_mesh(
                    sf3d_model,
                    scene_codes,
                    global_dict,
                    tri_verts,
                    hy_faces,
                    bake_resolution=1024,
                    undo_yaw_steps=yaw_steps,
                    ref_mesh_verts=ref_verts,
                    ref_mesh_faces=ref_faces,
                    export_gltf_verts=hy_gltf_verts,
                )
                engine_label = "Hunyuan3D-2mini + SF3D AI Paint"
            else:
                out_mesh, albedo_image = apply_baked_texture(out_mesh, rgba_image)
                engine_label = "Hunyuan3D-2mini + Sci-Fi Atlas"

        albedo_image.save(OUT / tex_name)
        out_mesh.export(str(OUT / glb_name), file_type="glb")
        out_mesh.export(str(OUT / obj_name), file_type="obj")
        secs = round(time.time() - t0, 2)

    meta = {
        "id": item_id,
        "mode": mode,
        "name": glb_name,
        "prompt": prompt or Path(source_image_url).stem,
        "source_image_url": source_image_url,
        "rgba_image_url": f"/outputs/{rgba_name}",
        "texture_url": f"/outputs/{tex_name}",
        "glb_url": f"/outputs/{glb_name}",
        "obj_url": f"/outputs/{obj_name}",
        "vertices": int(len(out_mesh.vertices)),
        "faces": int(len(out_mesh.faces)),
        "extents": [round(float(x), 3) for x in out_mesh.extents],
        "steps": steps,
        "octree_resolution": octree_resolution,
        "target_faces": target_faces,
        "seed": seed,
        "seconds": secs,
        "engine_3d": engine_3d,
        "engine": engine_label,
        "created_at": time.time(),
    }
    (OUT / f"{item_id}.json").write_text(json.dumps(meta, indent=2))
    return meta


def generate_text_to_3d(body: dict) -> dict:
    prompt = str(body.get("prompt", "")).strip()[:2000]
    if not prompt:
        raise ValueError("Write a prompt first.")
    auto_isolate = bool(body.get("auto_isolate_prompt", True))
    concept_prompt = prompt
    if auto_isolate and "white background" not in prompt.lower():
        concept_prompt = (
            f"{prompt}, isolated centered 3D asset on solid plain white studio background, "
            "isometric 3/4 view, sharp edges, no ground shadows"
        )

    img_meta = generate_2d_image(
        {
            "prompt": concept_prompt,
            "width": int(body.get("width_2d", 512)),
            "height": int(body.get("height_2d", 512)),
            "steps": int(body.get("steps_2d", 6)),
            "seed": body.get("seed"),
        }
    )

    mesh_meta = generate_3d_mesh(
        {
            "mode": "txt23d",
            "prompt": prompt,
            "source_url": img_meta["url"],
            "steps": int(body.get("steps_3d", body.get("steps", 5))),
            "octree_resolution": int(body.get("octree_resolution", 256)),
            "target_faces": int(body.get("target_faces", 6000)),
            "engine_3d": str(body.get("engine_3d", "hunyuan_sf3d")),
            "seed": img_meta["seed"],
            "remove_bg": True,
        }
    )
    mesh_meta["seconds_2d"] = img_meta["seconds"]
    mesh_meta["seconds_total"] = round(img_meta["seconds"] + mesh_meta["seconds"], 2)
    (OUT / f"{mesh_meta['id']}.json").write_text(json.dumps(mesh_meta, indent=2))
    return mesh_meta


def export_to_ogame(body: dict) -> dict:
    glb_name = str(body.get("glb_name", "")).strip()
    ship_type = str(body.get("ship_type", "")).strip()
    if not SAFE_NAME.match(glb_name) or not glb_name.endswith(".glb") or not (OUT / glb_name).is_file():
        raise ValueError(f"GLB asset not found: {glb_name}")
    if ship_type not in OGAME_SHIP_TYPES:
        raise ValueError(f"Unsupported OGame ship type: {ship_type}")
    if not OGAME_MODELS_DIR:
        raise ValueError("Set OGAME_MODELS_DIR to enable OGame export.")
    models_dir = Path(OGAME_MODELS_DIR)
    models_dir.mkdir(parents=True, exist_ok=True)
    target_path = models_dir / f"{ship_type}.glb"
    shutil.copy2(OUT / glb_name, target_path)
    return {"success": True, "shipType": ship_type, "targetPath": str(target_path)}


def list_samples() -> list[dict]:
    items = []
    for p in sorted(SAMPLES.iterdir()):
        if p.is_file() and SAFE_NAME.match(p.name):
            items.append({"name": p.name, "label": p.stem, "url": f"/samples/{p.name}"})
    return items


def list_history(limit: int = 80) -> list[dict]:
    json_files = sorted(OUT.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    items = []
    for jp in json_files[:limit]:
        try:
            data = json.loads(jp.read_text())
            if data.get("glb_url") or data.get("url"):
                items.append(data)
        except (OSError, ValueError):
            continue
    return items


def mime_for(path: Path) -> str:
    ext = path.suffix.lower()
    if ext == ".glb":
        return "model/gltf-binary"
    if ext == ".obj":
        return "text/plain; charset=utf-8"
    if ext in (".jpg", ".jpeg"):
        return "image/jpeg"
    if ext == ".webp":
        return "image/webp"
    return "image/png"


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, code: int, body: bytes, ctype: str, extra: dict | None = None):
        self.send_response(code)
        self.send_header("content-type", ctype)
        self.send_header("content-length", str(len(body)))
        self.send_header("cache-control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def json(self, code: int, obj):
        self.send(code, json.dumps(obj).encode(), "application/json")

    def host_allowed(self) -> bool:
        # blocks DNS rebinding; shortcut: --host 0.0.0.0 LAN access is refused too, add the LAN name here if that is needed
        host, port = self.server.server_address[:2]
        return self.headers.get("host") in {f"127.0.0.1:{port}", f"localhost:{port}", f"{host}:{port}"}

    def do_GET(self):
        if not self.host_allowed():
            return self.send(403, b"forbidden host", "text/plain")
        path = self.path.split("?")[0]
        if path == "/":
            return self.send(200, (HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
        if path == "/api/status":
            return self.json(
                200,
                {
                    "device": resolve_device(),
                    "sd_server_active": check_sd_server(),
                    "hunyuan_loaded": _HUNYUAN_PIPE is not None,
                    "sf3d_loaded": _SF3D_PIPE is not None,
                    "zimage_loaded": _ZIMAGE_PIPE is not None,
                    "presets": PROMPT_PRESETS,
                    "samples": list_samples(),
                    "ogame_ship_types": OGAME_SHIP_TYPES,
                },
            )
        if path == "/api/history":
            return self.json(200, list_history())
        if path.startswith("/outputs/"):
            fname = path[len("/outputs/") :]
            target = OUT / fname
            if SAFE_NAME.match(fname) and target.is_file():
                extra = {"content-disposition": f'attachment; filename="{fname}"'} if "dl=1" in self.path else None
                return self.send(200, target.read_bytes(), mime_for(target), extra)
        if path.startswith("/samples/"):
            fname = path[len("/samples/") :]
            target = SAMPLES / fname
            if SAFE_NAME.match(fname) and target.is_file():
                return self.send(200, target.read_bytes(), mime_for(target))
        self.send(404, b"not found", "text/plain")

    def do_POST(self):
        if not self.host_allowed():
            return self.send(403, b"forbidden host", "text/plain")
        path = self.path.split("?")[0]
        # non-JSON content-type forces a CORS preflight, which this server never approves
        if self.headers.get_content_type() != "application/json":
            return self.send(415, b"content-type must be application/json", "text/plain")
        try:
            length = int(self.headers.get("content-length", 0)) or 0
            body = json.loads(self.rfile.read(length) or b"{}")
            if path == "/api/generate":
                return self.json(200, generate_2d_image(body))
            if path == "/api/image-to-3d":
                return self.json(200, generate_3d_mesh(body))
            if path == "/api/text-to-3d":
                return self.json(200, generate_text_to_3d(body))
            if path == "/api/export-to-ogame":
                return self.json(200, export_to_ogame(body))
            return self.send(404, b"not found", "text/plain")
        except ValueError as e:
            self.json(400, {"error": str(e)})
        except Exception as e:
            self.json(502, {"error": f"Engine error: {e}"})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=7861)
    ap.add_argument("--host", default="127.0.0.1")
    a = ap.parse_args()
    srv = ThreadingHTTPServer((a.host, a.port), Handler)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
