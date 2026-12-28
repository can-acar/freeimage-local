from __future__ import annotations

import argparse
import base64
import gc
import io
import json
import os
import random
import re
import shutil
import signal
import traceback
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pyfqmr
import torch
import torch.nn.functional as F
import trimesh
from trimesh.exchange.obj import export_obj
import xatlas
from PIL import Image, ImageOps
from scipy.ndimage import binary_closing, binary_dilation, binary_erosion, binary_opening, binary_fill_holes, binary_propagation, distance_transform_edt, find_objects, gaussian_filter, label, map_coordinates, maximum_filter, sobel
from scipy.spatial import ConvexHull, cKDTree

from building_builder import KINDS as BUILDINGS, RECIPE as BUILDING_RECIPE, build_building
from building_reader import building_named, read_building
from probe_builder import build_probe
from satellite_builder import build_satellite
from ship_builder import build_ship
from ship_refit import refit_ship, straightened
from ship_skeletons import SKELETONS, hull_tone_for, render_skeleton, render_skeleton_sheet, skeleton_edges, skeleton_mesh, skeleton_spin_mask
from turret_builder import RECIPE, build_defence_turret
from turret_reader import read_turret, turret_at
from warship_builder import RECIPE as WARSHIP_RECIPE, build_warship
from warship_reader import read_warship

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SF3D_ROOT = ROOT / "vendor" / "stable-fast-3d"
ESRGAN_WEIGHTS = Path(os.environ.get("FI_ESRGAN", ROOT / "vendor" / "hunyuan3d-2.1-mac" / "Hunyuan3D-2.1" / "hy3dpaint" / "ckpt" / "RealESRGAN_x4plus.pth"))
PHOTO_UPSCALE = 2
PHOTO_UPSCALE_MAX_SIDE = 1024
if str(SF3D_ROOT) not in sys.path:
    sys.path.append(str(SF3D_ROOT))
SD_URL = os.environ.get("FI_SD_URL", "http://127.0.0.1:7860")
OUT = Path(os.environ.get("FI_OUT", ROOT / "outputs"))
SAMPLES = ROOT / "samples"
OGAME_MODELS_DIR = os.environ.get("OGAME_MODELS_DIR")
TRELLIS_BIN = Path(os.environ.get("FI_TRELLIS_BIN", Path.home() / "trellis-spike" / "trellis-silicon" / ".venv" / "bin" / "trellis-silicon"))
TRELLIS_TIMEOUT = 600
DEFAULT_ENGINE_3D = "trellis2" if TRELLIS_BIN.exists() else "hunyuan_sf3d"

OUT.mkdir(parents=True, exist_ok=True)
SAMPLES.mkdir(parents=True, exist_ok=True)

GPU_LOCK = threading.Lock()
SAFE_NAME = re.compile(r"^[\w.-]+\.(png|jpg|jpeg|webp|glb|obj)$", re.IGNORECASE)
SAFE_ID = re.compile(r"^[\w.-]+$")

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
        "prompt": "Sleek white and titanium sci-fi interstellar heavy cruiser warship seen from a front-left 3/4 isometric angle, sharp tapered armored nose bow pointing front-left with twin forward laser cannons and dark armored cockpit bridge facing forward, dorsal railgun turrets along the mid-hull, swept armored hull plating, rear propulsion engines strictly tucked at the back stern facing backward away from the nose, realistic aerospace engineering, strictly bilateral symmetry, isolated on pure white background, even shadowless studio lighting, 3D game asset",
    },
    {
        "category": "Spaceships",
        "title": "Battlecruiser Ares",
        "sample_name": "battlecruiser.jpg",
        "prompt": "Massive armored sci-fi space battlecruiser flagship seen from a front-left 3/4 isometric angle, heavy wedge-shaped armored bow nose pointing forward with recessed forward weapon bays, elevated mid-ship command bridge tower facing forward, twin heavy dorsal cannon batteries, propulsion engine block strictly at the rear stern facing backward, realistic naval spacecraft architecture, strictly symmetric hull, isolated on solid white background, PBR metal texture",
    },
    {
        "category": "Spaceships",
        "title": "Valkyrie Interceptor",
        "sample_name": "lightFighter.jpg",
        "prompt": "Agile swept-wing sci-fi starfighter interceptor seen from a front-left 3/4 isometric angle, needle-sharp pointed nose cone with twin forward plasma cannons, sleek tinted teal cockpit canopy facing forward toward the nose, swept-back delta wings with underwing missiles, clean smooth wings with nothing mounted under them, two round jet engine exhaust nozzles side by side at the very back end of the fuselage tail, between the twin tail fins, nozzles facing straight backward, engines buried inside the rear fuselage, realistic aerospace design, bilateral symmetry, isolated on solid plain white background, no shadows, clean silhouette",
    },
    {
        "category": "Spaceships",
        "title": "Atlas Heavy Freighter",
        "sample_name": "largeCargo.jpg",
        "prompt": "Industrial deep-space cargo freighter ship seen from a front-left 3/4 isometric angle, armored forward cab bridge facing front-left, long central spine carrying modular orange armored ore containers along the mid-body, heavy propulsion thruster block mounted strictly at the rear tail stern facing backward, coherent sci-fi industrial engineering, bilateral symmetry, isolated on white studio background",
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
_HUNYUAN_VARIANT = None
_SF3D_PIPE = None
_ESRGAN = None
_REMBG = None


def resolve_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def release_gpu_memory():
    gc.collect()
    if torch.backends.mps.is_available():
        try:
            torch.mps.synchronize()
            torch.mps.empty_cache()
        except Exception:
            pass
    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass


def unload_models(
    hunyuan: bool = True,
    sf3d: bool = True,
    rembg: bool = True,
    zimage: bool = True,
) -> dict:
    global _ZIMAGE_PIPE, _HUNYUAN_PIPE, _HUNYUAN_VARIANT, _SF3D_PIPE, _REMBG
    targets = [
        (hunyuan, "_HUNYUAN_PIPE"),
        (sf3d, "_SF3D_PIPE"),
        (rembg, "_REMBG"),
        (zimage, "_ZIMAGE_PIPE"),
    ]
    for enabled, attr in targets:
        if not enabled:
            continue
        model = globals().get(attr)
        if model is not None:
            if hasattr(model, "to"):
                try:
                    model.to("cpu")
                except Exception:
                    pass
            globals()[attr] = None
    if zimage:
        stop_sd_server()
    if hunyuan:
        _HUNYUAN_VARIANT = None
    release_gpu_memory()
    gc.collect()
    release_gpu_memory()
    return {
        "success": True,
        "hunyuan_loaded": _HUNYUAN_PIPE is not None,
        "sf3d_loaded": _SF3D_PIPE is not None,
        "zimage_loaded": _ZIMAGE_PIPE is not None,
    }


def check_sd_server() -> bool:
    try:
        with urllib.request.urlopen(f"{SD_URL}/sdapi/v1/sd-models", timeout=1.2) as res:
            return res.status == 200
    except Exception:
        return False


SD_CMD = os.environ.get("FI_SD_CMD", "").splitlines()
_SD_PID = int(os.environ.get("FI_SD_PID") or 0)
_SD_PROC: subprocess.Popen | None = None
SD_CONTROLNET = os.environ.get("FI_SD_CONTROLNET", "")
_SD_CONTROL = False
SD_ENGINE_LABEL = "sd.cpp (int8_convrot)"
_CONTROLNET_OFF_NOTED = False


def stop_sd_server() -> None:
    global _SD_PID, _SD_PROC
    if not SD_CMD or not _SD_PID:
        return
    if _SD_PROC is not None:
        _SD_PROC.terminate()
        try:
            _SD_PROC.wait(timeout=30)
        except subprocess.TimeoutExpired:
            _SD_PROC.kill()
            _SD_PROC.wait()
    else:
        for sig, wait_s in ((signal.SIGTERM, 30), (signal.SIGKILL, 5)):
            try:
                os.kill(_SD_PID, sig)
            except ProcessLookupError:
                break
            deadline = time.time() + wait_s
            while time.time() < deadline:
                try:
                    os.kill(_SD_PID, 0)
                except ProcessLookupError:
                    break
                time.sleep(0.2)
            else:
                continue
            break
    _SD_PID, _SD_PROC = 0, None


def ensure_sd_server(control: bool | None = None) -> bool:
    global _SD_PID, _SD_PROC, _SD_CONTROL
    if _SD_PROC is not None and _SD_PROC.poll() is not None:
        _SD_PID, _SD_PROC = 0, None
    elif _SD_PID and _SD_PROC is None:
        try:
            os.kill(_SD_PID, 0)
        except ProcessLookupError:
            _SD_PID = 0
    t0 = time.time()
    if _SD_PID and control is not None and _SD_CONTROL != control:
        stop_sd_server()
    if check_sd_server():
        return True
    if not SD_CMD:
        return False
    stopped = time.time()
    with open(os.environ.get("FI_SD_LOG", os.devnull), "ab") as log:
        _SD_PROC = subprocess.Popen(SD_CMD + (["--control-net", SD_CONTROLNET] if control else []), stdout=log, stderr=subprocess.STDOUT)
    _SD_PID, _SD_CONTROL = _SD_PROC.pid, bool(control)
    deadline = time.time() + 300
    while not check_sd_server():
        if _SD_PROC.poll() is not None or time.time() > deadline:
            _SD_PROC.kill()
            _SD_PROC.wait()
            _SD_PID, _SD_PROC = 0, None
            raise RuntimeError(f"Z-Image engine did not restart. Log: {os.environ.get('FI_SD_LOG', 'n/a')}")
        time.sleep(0.5)
    print(f"sd-server {'with' if control else 'without'} ControlNet: stop {stopped - t0:.1f}s, start {time.time() - stopped:.1f}s")
    return True


def controlnet_ready() -> bool:
    global _CONTROLNET_OFF_NOTED
    try:
        if not SD_CONTROLNET or not ensure_sd_server(control=True):
            return False
    except RuntimeError as e:
        print(f"ControlNet off: {e}")
        return False
    if not _SD_PID and not _CONTROLNET_OFF_NOTED:
        print("ControlNet off: the running sd-server was not started by fi, so skeletons use img2img")
        _CONTROLNET_OFF_NOTED = True
    return bool(_SD_PID)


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


def get_hunyuan_pipeline(dtype: torch.dtype | None = None, variant_key: str = "mini"):
    global _HUNYUAN_PIPE, _HUNYUAN_VARIANT
    if _HUNYUAN_PIPE is not None and dtype is None and _HUNYUAN_VARIANT == variant_key:
        return _HUNYUAN_PIPE
    if _HUNYUAN_PIPE is not None:
        unload_models(hunyuan=True, sf3d=False, rembg=False, zimage=False)

    from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline

    if variant_key == "v2":
        repo = "tencent/Hunyuan3D-2"
        subfolder = "hunyuan3d-dit-v2-0-turbo"
    elif variant_key == "mv":
        repo = "tencent/Hunyuan3D-2mv"
        subfolder = "hunyuan3d-dit-v2-mv"
    else:
        repo = "tencent/Hunyuan3D-2mini"
        subfolder = "hunyuan3d-dit-v2-mini-turbo"

    device = resolve_device()
    candidates = [dtype] if dtype is not None else [torch.float16, torch.float32]
    last_error = None

    for candidate_dtype in candidates:
        try:
            pipeline = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
                repo,
                subfolder=subfolder,
                use_safetensors=True,
                variant="fp16",
                device=device,
                dtype=candidate_dtype,
            )
            pipeline.enable_flashvdm(mc_algo="mc")
            pipeline.to(device=device, dtype=candidate_dtype)
            _HUNYUAN_PIPE = pipeline
            _HUNYUAN_VARIANT = variant_key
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


def build_sf3d_decoded_surface_field(
    sf3d_model,
    scene_code: torch.Tensor,
    ref_verts: np.ndarray,
    ref_faces: np.ndarray,
    sample_count: int = 120000,
) -> tuple[cKDTree, np.ndarray, np.ndarray, float]:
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

    with torch.no_grad():
        ref_pts_t = torch.from_numpy(ref_pts).to(sf3d_model.device, dtype=torch.float32)
        decoded = query_sf3d_decoder_chunked(sf3d_model, ref_pts_t, scene_code)
        ref_albedo = decoded["features"].clamp(0.0, 1.0).detach().cpu().numpy().astype(np.float32)
        pnrm = decoded["perturb_normal"]
        pnrm = F.normalize(pnrm, dim=-1)
        ref_perturb_nrm = pnrm.detach().cpu().numpy().astype(np.float32)

    ref_ext = ref_pts.max(axis=0) - ref_pts.min(axis=0)
    normal_weight = float(max(ref_ext.max(), 1e-4)) * 0.22
    ref_6d = np.hstack([ref_pts, ref_nrms * normal_weight]).astype(np.float32)
    return cKDTree(ref_6d), ref_albedo, ref_perturb_nrm, normal_weight


def calibrate_albedo_to_source(albedo_fg: np.ndarray, source_rgba: Image.Image) -> np.ndarray:
    rgba = source_rgba.convert("RGBA")
    arr = np.asarray(rgba, dtype=np.float32) / 255.0
    alpha = arr[:, :, 3]
    if float(alpha.min()) < 250.0 / 255.0:
        fg_mask = alpha > (40.0 / 255.0)
    else:
        rgb_all = arr[:, :, :3]
        border = np.concatenate([rgb_all[0, :], rgb_all[-1, :], rgb_all[:, 0], rgb_all[:, -1]], axis=0)
        bg_rgb = np.median(border, axis=0)
        fg_mask = np.linalg.norm(rgb_all - bg_rgb, axis=2) > (20.0 / 255.0)

    if int(fg_mask.sum()) >= 64:
        src_rgb = arr[:, :, :3][fg_mask]
    else:
        src_rgb = arr[:, :, :3].reshape(-1, 3)

    src_mean = src_rgb.mean(axis=0)
    src_std = np.maximum(src_rgb.std(axis=0), 0.03)
    alb_mean = albedo_fg.mean(axis=0)
    alb_std = np.maximum(albedo_fg.std(axis=0), 0.03)
    scale = np.clip(src_std / alb_std, 0.72, 1.38)
    matched = (albedo_fg - alb_mean) * scale + src_mean
    return np.clip(albedo_fg * 0.15 + matched * 0.85, 0.0, 1.0).astype(np.float32)


def project_points_camera(
    pts: np.ndarray,
    az_deg: float,
    el_deg: float,
    roll_deg: float,
    dist: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    az = np.radians(az_deg)
    el = np.radians(el_deg)
    rl = np.radians(roll_deg)
    ca, sa = np.cos(az), np.sin(az)
    ce, se = np.cos(el), np.sin(el)
    x1 = pts[:, 0] * ca + pts[:, 2] * sa
    y1 = pts[:, 1]
    z1 = -pts[:, 0] * sa + pts[:, 2] * ca
    x2 = x1
    y2 = y1 * ce - z1 * se
    z2 = y1 * se + z1 * ce
    if roll_deg != 0.0:
        cr, sr = np.cos(rl), np.sin(rl)
        x3 = x2 * cr - y2 * sr
        y3 = x2 * sr + y2 * cr
    else:
        x3, y3 = x2, y2
    if dist > 0.0:
        denom = np.maximum(dist - z2, 0.5)
        x_p = x3 / denom
        y_p = y3 / denom
    else:
        x_p = x3
        y_p = y3
    cam_dir = np.array([-sa * ce, se, ca * ce], dtype=np.float32)
    return x_p.astype(np.float32), y_p.astype(np.float32), z2.astype(np.float32), cam_dir


def upscaled_coord(coord, k: float):
    return coord * k + (k - 1) / 2


def upscale_photo_rgb(rgb: np.ndarray) -> np.ndarray:
    global _ESRGAN
    h, w = rgb.shape[:2]
    if max(h, w) > PHOTO_UPSCALE_MAX_SIDE or not ESRGAN_WEIGHTS.is_file():
        return rgb
    tile, pad = 256, 16
    try:
        if _ESRGAN is None:
            import spandrel

            _ESRGAN = spandrel.ModelLoader().load_from_file(str(ESRGAN_WEIGHTS)).eval().to(resolve_device())
        src = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1)))[None]
        up4 = np.zeros((h * 4, w * 4, 3), dtype=np.float32)
        for ty in range(0, h, tile):
            for tx in range(0, w, tile):
                ya, xa = max(0, ty - pad), max(0, tx - pad)
                yb, xb = min(h, ty + tile + pad), min(w, tx + tile + pad)
                with torch.no_grad():
                    out = _ESRGAN(src[:, :, ya:yb, xa:xb].to(_ESRGAN.device, dtype=torch.float32))
                out = out[0].clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy()
                th, tw = min(tile, h - ty), min(tile, w - tx)
                oy, ox = (ty - ya) * 4, (tx - xa) * 4
                up4[ty * 4 : (ty + th) * 4, tx * 4 : (tx + tw) * 4] = out[oy : oy + th * 4, ox : ox + tw * 4]
    except Exception as exc:
        print(f"ESRGAN upscale skipped: {exc}")
        return rgb
    finally:
        release_gpu_memory()
    up = Image.fromarray((up4 * 255.0).round().astype(np.uint8)).resize((w * PHOTO_UPSCALE, h * PHOTO_UPSCALE), Image.Resampling.LANCZOS)
    return np.asarray(up, dtype=np.float32) / 255.0


def prepare_projection_source(source_rgba: Image.Image) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[int, int, int, int]]:
    arr = np.asarray(source_rgba.convert("RGBA"), dtype=np.float32) / 255.0
    alpha = arr[:, :, 3]
    if float(alpha.min()) < 250.0 / 255.0:
        fg_mask = alpha > (30.0 / 255.0)
    else:
        rgb_all = arr[:, :, :3]
        border = np.concatenate([rgb_all[0, :], rgb_all[-1, :], rgb_all[:, 0], rgb_all[:, -1]], axis=0)
        bg_rgb = np.median(border, axis=0)
        fg_mask = np.linalg.norm(rgb_all - bg_rgb, axis=2) > (20.0 / 255.0)

    ys, xs = np.where(fg_mask)
    if len(ys) == 0 or len(xs) == 0:
        y0, y1, x0, x1 = 0, arr.shape[0], 0, arr.shape[1]
        crop_rgb = arr[:, :, :3].copy()
        crop_alpha = np.ones(arr.shape[:2], dtype=np.float32)
    else:
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        crop_rgb = arr[y0:y1, x0:x1, :3].copy()
        crop_alpha = fg_mask[y0:y1, x0:x1].astype(np.float32)

    dist_in = distance_transform_edt(crop_alpha > 0.5).astype(np.float32)
    solid = dist_in >= 2.0
    if not solid.any():
        solid = crop_alpha > 0.5
    if solid.any() and not solid.all():
        idx = distance_transform_edt(~solid, return_distances=False, return_indices=True)
        clean_rgb = crop_rgb[idx[0], idx[1]]
    else:
        clean_rgb = crop_rgb
    return clean_rgb.astype(np.float32), crop_alpha.astype(np.float32), dist_in, (y0, y1, x0, x1)


def delight_projection_rgb(clean_rgb: np.ndarray, crop_alpha: np.ndarray) -> np.ndarray:
    rgb = np.clip(np.asarray(clean_rgb, dtype=np.float32), 0.0, 1.0)
    lum = (0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]).astype(np.float32)
    cmax = rgb.max(axis=2)
    cmin = rgb.min(axis=2)
    sat = (cmax - cmin) / np.maximum(cmax, 1e-4)

    sigma = max(14.0, min(rgb.shape[0], rgb.shape[1]) * 0.045)
    fg_mask = crop_alpha > 0.5
    fg_f = fg_mask.astype(np.float32)
    illum = gaussian_filter(lum * fg_f, sigma=sigma) / np.maximum(gaussian_filter(fg_f, sigma=sigma), 1e-3)
    med_lum = float(np.median(lum[fg_mask])) if fg_mask.any() else 0.5
    gain = np.clip((med_lum / np.maximum(illum, 0.08)) ** 0.30, 0.80, 1.30)

    emissive_keep = np.clip((sat - 0.40) / 0.25, 0.0, 1.0) * np.clip((cmax - 0.55) / 0.25, 0.0, 1.0)
    eff_gain = gain * (1.0 - emissive_keep) + emissive_keep
    return np.clip(rgb * eff_gain[:, :, None], 0.0, 1.0).astype(np.float32)


def fit_camera_to_rgba(
    mesh: trimesh.Trimesh,
    clean_rgb: np.ndarray,
    crop_alpha: np.ndarray,
    sample_sf3d_rgb: np.ndarray | None = None,
    sample_pts: np.ndarray | None = None,
    sample_nrms: np.ndarray | None = None,
    avoid_az: float | None = None,
) -> dict:
    if sample_pts is None or sample_nrms is None:
        pts, face_ids = trimesh.sample.sample_surface(mesh, 10000)
        pts = np.asarray(pts, dtype=np.float32)
        nrms = np.asarray(mesh.face_normals[face_ids], dtype=np.float32)
    else:
        pts = sample_pts
        nrms = sample_nrms

    hc, wc = crop_alpha.shape
    grid_sz = 128
    fit_scale = 112.0 / max(hc, wc, 1)
    nw = max(1, int(round(wc * fit_scale)))
    nh = max(1, int(round(hc * fit_scale)))
    resized = np.asarray(
        Image.fromarray((crop_alpha > 0.5).astype(np.uint8) * 255).resize((nw, nh), Image.Resampling.NEAREST)
    ) > 127
    target = np.zeros((grid_sz, grid_sz), dtype=bool)
    ox = (grid_sz - nw) // 2
    oy = (grid_sz - nh) // 2
    target[oy : oy + nh, ox : ox + nw] = resized

    def eval_iou(az_d: float, el_d: float, rl_d: float, dist_d: float, sc: float = 1.0, sx: float = 0.0, sy: float = 0.0):
        x_p, y_p, _, cam_dir = project_points_camera(pts, az_d, el_d, rl_d, dist_d)
        xmin, xmax = float(x_p.min()), float(x_p.max())
        ymin, ymax = float(y_p.min()), float(y_p.max())
        span = max(xmax - xmin, ymax - ymin, 1e-4)
        cx = 0.5 * (xmin + xmax)
        cy = 0.5 * (ymin + ymax)
        px = np.clip(np.round(((x_p - cx) / span * sc + sx) * 112.0 + 64.0).astype(np.int32), 0, grid_sz - 1)
        py = np.clip(np.round((-(y_p - cy) / span * sc + sy) * 112.0 + 64.0).astype(np.int32), 0, grid_sz - 1)
        proj = np.zeros((grid_sz, grid_sz), dtype=bool)
        proj[py, px] = True
        proj = binary_fill_holes(binary_dilation(proj, iterations=1))
        inter = int(np.logical_and(proj, target).sum())
        union = int(np.logical_or(proj, target).sum())
        iou = float(inter) / max(union, 1)
        return iou, x_p, y_p, cx, cy, span, cam_dir

    def az_allowed(az: float) -> bool:
        return avoid_az is None or abs((az - avoid_az + 180.0) % 360.0 - 180.0) >= 90.0

    candidates = []
    for az in filter(az_allowed, range(0, 360, 15)):
        for el in range(-15, 65, 10):
            for dist in (0.0, 5.0, 8.0):
                iou, _, _, _, _, _, _ = eval_iou(float(az), float(el), 0.0, dist)
                candidates.append((iou, float(az), float(el), 0.0, dist))
    candidates.sort(key=lambda item: item[0], reverse=True)

    pool = list(candidates[:6])
    seen = {(c[1], c[2], c[4]) for c in pool}
    for iou, az, el, rl, dist in candidates[:4]:
        opp_az = (az + 180.0) % 360.0
        for opp_el in (el, max(10.0, abs(el))):
            if (opp_az, opp_el, dist) not in seen and az_allowed(opp_az):
                opp_iou, _, _, _, _, _, _ = eval_iou(opp_az, opp_el, rl, dist)
                pool.append((opp_iou, opp_az, opp_el, rl, dist))
                seen.add((opp_az, opp_el, dist))

    best_combined = -1.0
    best_pose = (pool[0][1], pool[0][2], pool[0][3], pool[0][4])
    for iou, az, el, rl, dist in pool:
        color_corr = 0.0
        if sample_sf3d_rgb is not None and len(sample_sf3d_rgb) == len(pts):
            _, x_p, y_p, cx, cy, span, cam_dir = eval_iou(az, el, rl, dist)
            vis = np.sum(nrms * cam_dir, axis=1) > 0.2
            if int(vis.sum()) >= 32:
                u = np.clip(((x_p[vis] - cx) / span) * max(hc, wc) + 0.5 * wc, 0.0, wc - 1.0)
                v = np.clip((-(y_p[vis] - cy) / span) * max(hc, wc) + 0.5 * hc, 0.0, hc - 1.0)
                ph = np.stack(
                    [
                        map_coordinates(clean_rgb[:, :, ch], [v, u], order=1, mode="nearest")
                        for ch in range(3)
                    ],
                    axis=1,
                )
                sf = sample_sf3d_rgb[vis]
                ph_c = ph - ph.mean(axis=0, keepdims=True)
                sf_c = sf - sf.mean(axis=0, keepdims=True)
                denom = float(np.sqrt((ph_c ** 2).sum() * (sf_c ** 2).sum()))
                if denom > 1e-6:
                    color_corr = float((ph_c * sf_c).sum() / denom)
        combined = iou + 0.08 * color_corr
        if combined > best_combined:
            best_combined = combined
            best_pose = (az, el, rl, dist)

    az0, el0, rl0, d0 = best_pose
    best_iou = eval_iou(az0, el0, rl0, d0)[0]
    for step in (5.0, 2.0, 1.0):
        improved = True
        while improved:
            improved = False
            for daz in (-step, 0.0, step):
                for del_ in (-step, 0.0, step):
                    for drl in (-step, 0.0, step):
                        if daz == 0.0 and del_ == 0.0 and drl == 0.0:
                            continue
                        dd_opts = (0.0, -1.2, 1.2) if step == 5.0 else (0.0,)
                        for dd in dd_opts:
                            nd = max(0.0, d0 + dd) if d0 > 0.0 else 0.0
                            naz = (az0 + daz) % 360.0
                            if not az_allowed(naz):
                                continue
                            nel = float(np.clip(el0 + del_, -80.0, 80.0))
                            nrl = float(np.clip(rl0 + drl, -30.0, 30.0))
                            s = eval_iou(naz, nel, nrl, nd)[0]
                            if s > best_iou + 1e-4:
                                best_iou = s
                                az0, el0, rl0, d0 = naz, nel, nrl, nd
                                improved = True

    sc0, sx0, sy0 = 1.0, 0.0, 0.0
    for step in (0.02, 0.01):
        improved = True
        while improved:
            improved = False
            for dsc in (-step, 0.0, step):
                for dsx in (-step, 0.0, step):
                    for dsy in (-step, 0.0, step):
                        if dsc == 0.0 and dsx == 0.0 and dsy == 0.0:
                            continue
                        nsc = float(np.clip(sc0 + dsc, 0.90, 1.12))
                        nsx = float(np.clip(sx0 + dsx, -0.08, 0.08))
                        nsy = float(np.clip(sy0 + dsy, -0.08, 0.08))
                        s = eval_iou(az0, el0, rl0, d0, nsc, nsx, nsy)[0]
                        if s > best_iou + 1e-4:
                            best_iou = s
                            sc0, sx0, sy0 = nsc, nsx, nsy
                            improved = True

    best_iou, _, _, cx, cy, span, _ = eval_iou(az0, el0, rl0, d0, sc0, sx0, sy0)
    return {
        "iou": best_iou,
        "az": az0,
        "el": el0,
        "roll": rl0,
        "dist": d0,
        "cx": cx,
        "cy": cy,
        "span": span,
        "scale_mul": sc0,
        "shift_x": sx0,
        "shift_y": sy0,
    }


def detect_symmetry_plane(vertices: np.ndarray) -> tuple[int, float] | None:
    if len(vertices) < 16:
        return None
    idx = np.linspace(0, len(vertices) - 1, min(2500, len(vertices)), dtype=np.int32)
    pts = vertices[idx].astype(np.float32)
    bmin = pts.min(axis=0)
    bmax = pts.max(axis=0)
    center = 0.5 * (bmin + bmax)
    ext = float(max((bmax - bmin).max(), 1e-4))
    tree = cKDTree(pts)
    best_axis = None
    best_err = float("inf")
    for axis in (0, 2):
        mirrored = pts.copy()
        mirrored[:, axis] = 2.0 * center[axis] - mirrored[:, axis]
        dists, _ = tree.query(mirrored, k=1, workers=-1)
        norm_err = float(dists.mean()) / ext
        if norm_err < best_err:
            best_err = norm_err
            best_axis = axis
    if best_axis is not None and best_err < 0.04:
        return best_axis, float(center[best_axis])
    return None


def ship_tail_sign(pts: np.ndarray, long_axis: int) -> float:
    lo, hi = pts[:, long_axis].min(), pts[:, long_axis].max()
    band = 0.15 * (hi - lo)
    side = [a for a in range(3) if a != long_axis]

    def spread(mask: np.ndarray) -> float:
        return float(pts[mask][:, side].std(axis=0).sum()) if int(mask.sum()) > 4 else 0.0

    return 1.0 if spread(pts[:, long_axis] > hi - band) > spread(pts[:, long_axis] < lo + band) else -1.0


def ship_long_axis(verts: np.ndarray) -> int:
    # a wingspan can outgrow the fuselage, so near-square footprints pick the fuselage as the horizontal axis the ship is not mirrored across
    # shortcut: one-sided pylons break that mirror test, so it only runs when x and z extents are within 10%
    ext = verts.max(axis=0) - verts.min(axis=0)
    by_extent = 0 if ext[0] > ext[2] else 2
    if min(ext[0], ext[2]) < 0.9 * max(ext[0], ext[2]):
        return by_extent
    pts = verts[:: max(1, len(verts) // 6000)] - (verts.max(axis=0) + verts.min(axis=0)) / 2
    tree = cKDTree(pts)
    across_x, across_z = (float(tree.query(pts * flip)[0].mean()) for flip in ([-1.0, 1.0, 1.0], [1.0, 1.0, -1.0]))
    if abs(across_x - across_z) <= 0.5 * min(across_x, across_z):
        return by_extent
    return 2 if across_x < across_z else 0


def diagonal_yaw(mesh: trimesh.Trimesh, tolerance: float = 8.0) -> float:
    # shortcut: only elongated shapes that turn clearly mirror-symmetric are straightened, so lopsided ships and posed characters keep their yaw; add a manual turn if a lopsided ship comes out diagonal
    spots = mesh.triangles_center[:, [0, 2]]
    spots = spots - np.average(spots, axis=0, weights=mesh.area_faces)
    spread, axes = np.linalg.eigh(np.cov(spots.T, aweights=mesh.area_faces))
    long_axis = float(np.degrees(np.arctan2(axes[0, 1], axes[1, 1])))
    off = (long_axis + 45) % 90 - 45
    standing = mesh.extents[1] > 0.5 * np.ptp(spots @ axes[:, 1])
    if standing or spread[1] < 1.4 * spread[0] or abs(off) < tolerance:
        return 0.0
    points = mesh.triangles_center[:: max(1, len(mesh.faces) // 4000)]

    def lopsided(degrees: float) -> float:
        turned = trimesh.transform_points(points, trimesh.transformations.rotation_matrix(np.radians(degrees), [0, 1, 0]))
        turned -= (turned.max(axis=0) + turned.min(axis=0)) / 2
        tree = cKDTree(turned)
        return min(float(tree.query(turned * flip)[0].mean()) for flip in ([-1.0, 1.0, 1.0], [1.0, 1.0, -1.0]))

    best = min(np.arange(-off - 8, -off + 8.5, 0.5), key=lopsided)
    return float(np.radians(best)) if lopsided(best) < 0.25 * lopsided(0.0) else 0.0


PLATING_DIR = HERE / "plating"
PLATING_REGIONS = ("hull", "wing", "tail")
PLATING_RELIEF = 0.5
_plating_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}


def load_plating(name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if name not in _plating_cache:
        rgb = np.asarray(Image.open(PLATING_DIR / f"{name}.jpg").convert("RGB"), dtype=np.float32) / 255.0
        lum = rgb.mean(axis=2)
        height = lum - gaussian_filter(lum, 8, mode="wrap")
        _plating_cache[name] = (rgb, sobel(height, axis=1, mode="wrap"), sobel(height, axis=0, mode="wrap"))
    return _plating_cache[name]


def sample_ship_plating(mesh_verts: np.ndarray, pts: np.ndarray, nrms: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ext = mesh_verts.max(axis=0) - mesh_verts.min(axis=0)
    long_axis = 0 if ext[0] > ext[2] else 2
    lat_axis = 2 - long_axis
    tail_sign = ship_tail_sign(mesh_verts, long_axis)
    tail_pos = pts[:, long_axis] * tail_sign
    tail_max = float((mesh_verts[:, long_axis] * tail_sign).max())
    lat_center = 0.5 * (mesh_verts[:, lat_axis].max() + mesh_verts[:, lat_axis].min())
    lat_half = 0.5 * float(ext[lat_axis])

    region = np.zeros(len(pts), dtype=np.int32)
    region[np.abs(pts[:, lat_axis] - lat_center) > 0.42 * lat_half] = 1
    region[tail_pos > tail_max - 0.16 * float(ext[long_axis])] = 2

    tiles_per_unit = 4.0 / max(float(ext.max()), 1e-4)
    blend = np.abs(nrms) ** 4
    blend /= np.maximum(blend.sum(axis=1, keepdims=True), 1e-8)
    rgb_out = np.zeros((len(pts), 3), dtype=np.float32)
    grad_out = np.zeros((len(pts), 3), dtype=np.float32)
    for r, name in enumerate(PLATING_REGIONS):
        sel = region == r
        if not sel.any():
            continue
        tex, gx, gy = load_plating(name)
        th, tw = tex.shape[:2]
        for proj_axis, (a, b) in enumerate(((1, 2), (0, 2), (0, 1))):
            w = blend[sel, proj_axis]
            coords = [pts[sel, b] * tiles_per_unit * th, pts[sel, a] * tiles_per_unit * tw]
            for ch in range(3):
                rgb_out[sel, ch] += w * map_coordinates(tex[:, :, ch], coords, order=1, mode="grid-wrap")
            grad_out[sel, a] += w * map_coordinates(gx, coords, order=1, mode="grid-wrap")
            grad_out[sel, b] += w * map_coordinates(gy, coords, order=1, mode="grid-wrap")
    return rgb_out, grad_out


def world_gradient_to_bake(grad_world: np.ndarray, world_pos: np.ndarray, bake_pos: np.ndarray) -> np.ndarray:
    step = max(1, len(world_pos) // 20000)
    fit_in = np.hstack([world_pos[::step], np.ones((len(world_pos[::step]), 1))]).astype(np.float64)
    affine, *_ = np.linalg.lstsq(fit_in, bake_pos[::step].astype(np.float64), rcond=None)
    grad_bake = grad_world @ np.linalg.inv(affine[:3]).T
    keep_len = np.linalg.norm(grad_world, axis=1, keepdims=True) / np.maximum(np.linalg.norm(grad_bake, axis=1, keepdims=True), 1e-12)
    return (grad_bake * keep_len).astype(np.float32)


def photo_projector(
    mesh: trimesh.Trimesh,
    source_rgba: Image.Image,
    sample_pts: np.ndarray | None = None,
    sample_nrms: np.ndarray | None = None,
    sample_sf3d_rgb: np.ndarray | None = None,
    material_id_2d: np.ndarray | None = None,
    avoid_az: float | None = None,
):
    clean_rgb, crop_alpha, dist_in, (y0, y1, x0, x1) = prepare_projection_source(source_rgba)
    clean_rgb = delight_projection_rgb(clean_rgb, crop_alpha)
    cam = fit_camera_to_rgba(
        mesh,
        clean_rgb,
        crop_alpha,
        sample_sf3d_rgb=sample_sf3d_rgb,
        sample_pts=sample_pts,
        sample_nrms=sample_nrms,
        avoid_az=avoid_az,
    )
    if cam["iou"] < 0.72:
        return cam, None, 1.0
    photo_src = upscale_photo_rgb(clean_rgb)
    k = photo_src.shape[0] / clean_rgb.shape[0]

    crop_matid = None
    if material_id_2d is not None:
        src_w, src_h = source_rgba.size
        matid_full = np.asarray(material_id_2d, dtype=np.int32)
        if matid_full.shape != (src_h, src_w):
            matid_full = np.asarray(
                Image.fromarray(np.clip(matid_full, 0, SPIN_MATID).astype(np.uint8), mode="L").resize(
                    (src_w, src_h), Image.Resampling.NEAREST
                ),
                dtype=np.int32,
            )
        crop_matid = matid_full[y0:y1, x0:x1]

    hc, wc = crop_alpha.shape
    max_hw = float(max(hc, wc, 1))
    zb_res = 384
    z_pts, _ = trimesh.sample.sample_surface(mesh, 240000)
    z_pts = np.asarray(z_pts, dtype=np.float32)
    zx_p, zy_p, zz_cam, _ = project_points_camera(z_pts, cam["az"], cam["el"], cam["roll"], cam["dist"])
    zu = ((zx_p - cam["cx"]) / cam["span"] * cam["scale_mul"] + cam["shift_x"]) * max_hw + 0.5 * wc
    zv = (-(zy_p - cam["cy"]) / cam["span"] * cam["scale_mul"] + cam["shift_y"]) * max_hw + 0.5 * hc
    zpx = np.clip(np.round(zu * (zb_res - 1) / max(wc - 1, 1)).astype(np.int32), 0, zb_res - 1)
    zpy = np.clip(np.round(zv * (zb_res - 1) / max(hc - 1, 1)).astype(np.int32), 0, zb_res - 1)
    zbuf = np.full((zb_res, zb_res), -1e9, dtype=np.float32)
    np.maximum.at(zbuf, (zpy, zpx), zz_cam)
    zbuf = maximum_filter(zbuf, size=3)

    mesh_ext = float(max(mesh.extents.max(), 1e-4))
    z_tol = 0.045 * mesh_ext

    def eval_projection(pts_w: np.ndarray, nrms_w: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        x_p, y_p, z_cam, cam_dir = project_points_camera(pts_w, cam["az"], cam["el"], cam["roll"], cam["dist"])
        u = ((x_p - cam["cx"]) / cam["span"] * cam["scale_mul"] + cam["shift_x"]) * max_hw + 0.5 * wc
        v = (-(y_p - cam["cy"]) / cam["span"] * cam["scale_mul"] + cam["shift_y"]) * max_hw + 0.5 * hc
        in_bounds = (u >= 0.0) & (u <= wc - 1.0) & (v >= 0.0) & (v <= hc - 1.0)
        u_c = np.clip(u, 0.0, wc - 1.0)
        v_c = np.clip(v, 0.0, hc - 1.0)
        px_i = np.clip(np.round(u_c * (zb_res - 1) / max(wc - 1, 1)).astype(np.int32), 0, zb_res - 1)
        py_i = np.clip(np.round(v_c * (zb_res - 1) / max(hc - 1, 1)).astype(np.int32), 0, zb_res - 1)
        z_vis = in_bounds & (z_cam >= (zbuf[py_i, px_i] - z_tol))
        if cam["dist"] > 0.0:
            view_vecs = cam_dir[None, :] * cam["dist"] - pts_w
            view_norms = np.linalg.norm(view_vecs, axis=1, keepdims=True)
            view_vecs = view_vecs / np.maximum(view_norms, 1e-6)
            facing = np.sum(nrms_w * view_vecs, axis=1)
        else:
            facing = np.sum(nrms_w * cam_dir[None, :], axis=1)

        edge_dist = map_coordinates(dist_in, [v_c, u_c], order=1, mode="constant", cval=0.0)
        photo_rgb = np.stack(
            [map_coordinates(photo_src[:, :, ch], [upscaled_coord(v_c, k), upscaled_coord(u_c, k)], order=1, mode="nearest") for ch in range(3)],
            axis=1,
        ).astype(np.float32)

        sampled_matid = None
        if crop_matid is not None:
            sampled_matid = np.rint(
                map_coordinates(crop_matid.astype(np.float32), [v_c, u_c], order=0, mode="nearest")
            ).astype(np.int32)

        w_face = np.clip((facing - 0.18) / 0.42, 0.0, 1.0)
        w_edge = np.clip((edge_dist - 1.0) / 5.0, 0.0, 1.0)
        weight = (w_face * w_edge * z_vis.astype(np.float32)).astype(np.float32)
        return photo_rgb, weight, sampled_matid

    return cam, eval_projection, k


def project_photo_onto_uv_pixels(
    mesh: trimesh.Trimesh,
    gb_world_pos: np.ndarray,
    gb_world_nrm: np.ndarray,
    sf3d_albedo: np.ndarray,
    source_rgba: Image.Image,
    sample_pts: np.ndarray | None = None,
    sample_nrms: np.ndarray | None = None,
    sample_sf3d_rgb: np.ndarray | None = None,
    material_id_2d: np.ndarray | None = None,
    ship_plating: bool = False,
    rear_rgba: Image.Image | None = None,
    side_rgba: Image.Image | None = None,
) -> tuple[np.ndarray, float, float, bool, np.ndarray | None, np.ndarray | None, float, dict]:
    cam, eval_projection, k = photo_projector(mesh, source_rgba, sample_pts, sample_nrms, sample_sf3d_rgb, material_id_2d)
    if eval_projection is None:
        if rear_rgba is not None or side_rgba is not None:
            print(f"Rear and side photos skipped: front camera fit failed (iou {cam['iou']:.3f})")
        return calibrate_albedo_to_source(sf3d_albedo, source_rgba), cam["iou"], 0.0, False, None, None, 1.0, {}

    photo_rgb, w_photo, uv_matid = eval_projection(gb_world_pos, gb_world_nrm)
    sym = detect_symmetry_plane(np.asarray(mesh.vertices, dtype=np.float32))
    w_final = w_photo.copy()
    mir_pos = mir_nrm = None
    if sym is not None:
        sym_axis, sym_center = sym
        mir_pos = gb_world_pos.copy()
        mir_pos[:, sym_axis] = 2.0 * sym_center - mir_pos[:, sym_axis]
        mir_nrm = gb_world_nrm.copy()
        mir_nrm[:, sym_axis] = -mir_nrm[:, sym_axis]
        mir_rgb, w_mir, mir_matid = eval_projection(mir_pos, mir_nrm)
        w_mir_eff = w_mir * 0.92
        use_mir = np.clip((w_mir_eff - w_photo) / 0.25, 0.0, 1.0)[:, None]
        photo_rgb = photo_rgb * (1.0 - use_mir) + mir_rgb * use_mir
        if uv_matid is not None and mir_matid is not None:
            take_mir = (use_mir[:, 0] > 0.5) | ((uv_matid == 0) & (mir_matid > 0) & (w_mir_eff > 0.20))
            uv_matid = np.where(take_mir, mir_matid, uv_matid)
        w_final = np.maximum(w_photo, w_mir_eff)

    if uv_matid is not None:
        uv_matid = np.where(w_final > 0.25, uv_matid, 0).astype(np.int32)

    view_ious = {}
    for view, view_rgba, avoid_az in (("rear", rear_rgba, cam["az"]), ("side", side_rgba, None)):
        if view_rgba is None:
            continue
        view_cam, view_projection, _ = photo_projector(mesh, view_rgba, sample_pts, sample_nrms, sample_sf3d_rgb, avoid_az=avoid_az)
        view_ious[view] = view_cam["iou"]
        if view_projection is not None:
            # shortcut: extra views only recolour texels, their material IDs stay the front's; add a matid map per view if side-only glass or lights show up
            view_rgb, w_view, _ = view_projection(gb_world_pos, gb_world_nrm)
            if mir_pos is not None:
                mir_view_rgb, w_mir_view, _ = view_projection(mir_pos, mir_nrm)
                w_mir_view = w_mir_view * 0.92
                use_mir = np.clip((w_mir_view - w_view) / 0.25, 0.0, 1.0)[:, None]
                view_rgb = view_rgb * (1.0 - use_mir) + mir_view_rgb * use_mir
                w_view = np.maximum(w_view, w_mir_view)
            use_view = np.clip((w_view - w_final) / 0.25, 0.0, 1.0)[:, None]
            photo_rgb = photo_rgb * (1.0 - use_view) + view_rgb * use_view
            w_final = np.maximum(w_final, w_view)

    overlap = w_final > 0.55
    if ship_plating and int(overlap.sum()) >= 256:
        plating_rgb, plating_grad = sample_ship_plating(np.asarray(mesh.vertices, dtype=np.float32), gb_world_pos, gb_world_nrm)
        plating_mean = plating_rgb.mean(axis=0)
        hidden_fill = np.clip(plating_rgb - 0.5 * plating_mean + 0.5 * photo_rgb[overlap].mean(axis=0), 0.0, 1.0)
    elif int(overlap.sum()) >= 256:
        ph_ov = photo_rgb[overlap]
        sf_ov = sf3d_albedo[overlap]
        ph_mean = ph_ov.mean(axis=0)
        ph_std = np.maximum(ph_ov.std(axis=0), 0.03)
        sf_mean = sf_ov.mean(axis=0)
        sf_std = np.maximum(sf_ov.std(axis=0), 0.03)
        scale = np.clip(ph_std / sf_std, 0.65, 1.45)
        matched = (sf3d_albedo - sf_mean) * scale + ph_mean
        hidden_fill = np.clip(sf3d_albedo * 0.15 + matched * 0.85, 0.0, 1.0).astype(np.float32)
        plating_grad = None
    else:
        hidden_fill = calibrate_albedo_to_source(sf3d_albedo, source_rgba)
        plating_grad = None

    blended = np.clip(photo_rgb * w_final[:, None] + hidden_fill * (1.0 - w_final[:, None]), 0.0, 1.0).astype(np.float32)
    relief = None if plating_grad is None else (plating_grad * (1.0 - w_final[:, None])).astype(np.float32)
    return blended, float(cam["iou"]), float((w_final > 0.3).mean()), sym is not None, uv_matid, relief, k, view_ious


def rasterize_uv_gbuffer(mesh: trimesh.Trimesh, height: int, width: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    tri_uv = np.asarray(mesh.visual.uv, dtype=np.float64)[mesh.faces] * [width, height]
    tri_uv[:, :, 1] = height - tri_uv[:, :, 1]
    face_of = np.full((height, width), -1, dtype=np.int64)
    bary = np.zeros((height, width, 3), dtype=np.float32)
    for f, (a, b, c) in enumerate(tri_uv):
        det = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        x0, y0 = np.maximum(np.floor(tri_uv[f].min(axis=0)).astype(int), 0)
        x1, y1 = np.minimum(np.ceil(tri_uv[f].max(axis=0)).astype(int), [width - 1, height - 1])
        if abs(det) < 1e-12 or x1 < x0 or y1 < y0:
            continue
        ys, xs = np.mgrid[y0 : y1 + 1, x0 : x1 + 1]
        px, py = xs + 0.5 - c[0], ys + 0.5 - c[1]
        l0 = ((b[1] - c[1]) * px + (c[0] - b[0]) * py) / det
        l1 = ((c[1] - a[1]) * px + (a[0] - c[0]) * py) / det
        l2 = 1.0 - l0 - l1
        inside = (l0 >= -1e-4) & (l1 >= -1e-4) & (l2 >= -1e-4)
        face_of[ys[inside], xs[inside]] = f
        bary[ys[inside], xs[inside]] = np.stack([l0[inside], l1[inside], l2[inside]], axis=1)
    mask = face_of >= 0
    fid = face_of[mask]
    weights = bary[mask][:, :, None]
    pos = (np.asarray(mesh.vertices)[mesh.faces][fid] * weights).sum(axis=1)
    nrm = (np.asarray(mesh.vertex_normals)[mesh.faces][fid] * weights).sum(axis=1)
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-8)
    return mask, pos.astype(np.float32), nrm.astype(np.float32)


def compute_vertex_cavity_ao(mesh: trimesh.Trimesh) -> np.ndarray:
    verts = np.asarray(mesh.vertices, dtype=np.float32)
    v_nrms = np.asarray(mesh.vertex_normals, dtype=np.float32)
    nrm_len = np.linalg.norm(v_nrms, axis=1, keepdims=True)
    v_nrms = v_nrms / np.maximum(nrm_len, 1e-6)
    edges = mesh.edges_unique
    if len(verts) == 0 or len(edges) == 0:
        return np.ones((len(verts),), dtype=np.float32)

    cur = verts.copy()
    for _ in range(2):
        neighbor_sum = np.zeros_like(cur)
        neighbor_cnt = np.zeros((len(verts), 1), dtype=np.float32)
        np.add.at(neighbor_sum, edges[:, 0], cur[edges[:, 1]])
        np.add.at(neighbor_sum, edges[:, 1], cur[edges[:, 0]])
        np.add.at(neighbor_cnt, edges[:, 0], 1.0)
        np.add.at(neighbor_cnt, edges[:, 1], 1.0)
        cur = neighbor_sum / np.maximum(neighbor_cnt, 1.0)

    edge_scale = float(max(np.median(mesh.edges_unique_length), 1e-4))
    cavity = np.sum((cur - verts) * v_nrms, axis=1) / edge_scale
    return np.clip(1.0 - cavity * 0.20, 0.80, 1.05).astype(np.float32)


def compute_creased_unwelded_normals(
    vertices: np.ndarray,
    faces: np.ndarray,
    crease_angle_deg: float = 38.0,
) -> np.ndarray:
    num_faces = len(faces)
    if num_faces == 0:
        return np.zeros((0, 3), dtype=np.float32)

    verts = np.asarray(vertices, dtype=np.float32)
    tri_idx = np.asarray(faces, dtype=np.int32)
    tri = verts[tri_idx]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    double_area = np.linalg.norm(cross, axis=1).astype(np.float32)
    face_normals = (cross / np.maximum(double_area[:, None], 1e-8)).astype(np.float32)
    face_areas = np.maximum(double_area * 0.5, 1e-8).astype(np.float32)

    v_flat = tri_idx.reshape(-1)
    f_flat = np.repeat(np.arange(num_faces, dtype=np.int32), 3)
    order = np.argsort(v_flat, kind="mergesort")
    v_sorted = v_flat[order]
    f_sorted = f_flat[order]
    _, start_idx, counts = np.unique(v_sorted, return_index=True, return_counts=True)

    max_d = min(int(counts.max()), 24)
    nbr_faces = np.full((len(verts), max_d), -1, dtype=np.int32)
    slot = np.arange(len(v_sorted), dtype=np.int32) - np.repeat(start_idx, counts)
    keep = slot < max_d
    nbr_faces[v_sorted[keep], slot[keep]] = f_sorted[keep]

    n_self = face_normals[f_flat]
    cos_thresh = float(np.cos(np.radians(crease_angle_deg)))
    acc = np.zeros((len(v_flat), 3), dtype=np.float32)

    for k in range(max_d):
        nf = nbr_faces[v_flat, k]
        valid = nf >= 0
        if not valid.any():
            continue
        nf_v = nf[valid]
        n_nbr = face_normals[nf_v]
        dots = np.sum(n_self[valid] * n_nbr, axis=1)
        match = dots >= cos_thresh
        if match.any():
            w = face_areas[nf_v[match], None]
            idx_valid = np.flatnonzero(valid)[match]
            acc[idx_valid] += n_nbr[match] * w

    norms = np.linalg.norm(acc, axis=1, keepdims=True)
    safe = norms[:, 0] > 1e-6
    out = n_self.copy()
    out[safe] = acc[safe] / norms[safe]
    return out.astype(np.float32)


def synthesize_pbr_detail_maps(
    albedo_rgb: np.ndarray,
    base_normal_rgb: np.ndarray | None = None,
    cavity_ao_map: np.ndarray | None = None,
    valid_mask: np.ndarray | None = None,
    base_metallic: float = 0.42,
    base_roughness: float = 0.48,
    matid_uv: np.ndarray | None = None,
    material_regions: dict | None = None,
) -> tuple[Image.Image, Image.Image, Image.Image | None]:
    alb = np.clip(np.asarray(albedo_rgb, dtype=np.float32), 0.0, 1.0)
    lum = (0.299 * alb[:, :, 0] + 0.587 * alb[:, :, 1] + 0.114 * alb[:, :, 2]).astype(np.float32)
    hp = (lum - gaussian_filter(lum, sigma=6.0)).astype(np.float32)

    regions = material_regions or {}
    if matid_uv is not None:
        matid_uv = np.where(matid_uv == SPIN_MATID, 1, matid_uv)
    hull_style = str(regions.get("hull", "auto")).strip()
    if matid_uv is not None and hull_style in ("brushed_titanium", "dark_carbon"):
        hull_mask = matid_uv == 1
        h_uv, w_uv = alb.shape[:2]
        yy_m, xx_m = np.mgrid[0:h_uv, 0:w_uv]
        if hull_style == "brushed_titanium":
            grain = (
                np.sin(yy_m.astype(np.float32) * 1.65) * 0.018
                + np.sin((yy_m + xx_m * 0.08).astype(np.float32) * 0.9) * 0.010
            ).astype(np.float32)
            hp = np.where(hull_mask, hp + grain, hp)
        else:
            weave = (
                np.sin((xx_m + yy_m).astype(np.float32) * 0.65)
                * np.sin((xx_m - yy_m).astype(np.float32) * 0.65)
                * 0.022
            ).astype(np.float32)
            hp = np.where(hull_mask, hp + weave, hp)

    gx = (sobel(hp, axis=1) * 1.45).astype(np.float32)
    gy = (sobel(hp, axis=0) * 1.45).astype(np.float32)

    if valid_mask is not None:
        inner_mask = binary_erosion(np.asarray(valid_mask, dtype=bool), iterations=2)
        gx = np.where(inner_mask, gx, 0.0)
        gy = np.where(inner_mask, gy, 0.0)

    det_stack = np.stack([-gx, gy, np.ones_like(gx)], axis=-1)
    det_norm = np.linalg.norm(det_stack, axis=-1, keepdims=True)
    n_det = (det_stack / np.maximum(det_norm, 1e-6)).astype(np.float32)

    if base_normal_rgb is not None:
        n_base_raw = np.asarray(base_normal_rgb, dtype=np.float32) * 2.0 - 1.0
        n_base_len = np.linalg.norm(n_base_raw, axis=-1, keepdims=True)
        n_base = (n_base_raw / np.maximum(n_base_len, 1e-6)).astype(np.float32)
        t = n_base + np.array([0.0, 0.0, 1.0], dtype=np.float32)
        u = np.stack([-n_det[:, :, 0], -n_det[:, :, 1], n_det[:, :, 2]], axis=-1)
        tu = np.sum(t * u, axis=-1, keepdims=True) / np.maximum(t[:, :, 2:3], 1e-4)
        n_blend = t * tu - u
        n_blend_len = np.linalg.norm(n_blend, axis=-1, keepdims=True)
        n_out = (n_blend / np.maximum(n_blend_len, 1e-6)).astype(np.float32)
    else:
        n_out = n_det

    normal_u8 = np.clip((n_out * 0.5 + 0.5) * 255.0, 0.0, 255.0).astype(np.uint8)
    normal_img = Image.fromarray(normal_u8, mode="RGB")

    cmax = alb.max(axis=2)
    cmin = alb.min(axis=2)
    sat = (cmax - cmin) / np.maximum(cmax, 1e-4)
    val = cmax
    edge = np.clip(np.hypot(gx, gy) * 1.8, 0.0, 1.0)
    ao = np.asarray(cavity_ao_map, dtype=np.float32) if cavity_ao_map is not None else np.ones(alb.shape[:2], dtype=np.float32)
    crevice = np.clip((1.0 - ao) * 4.5, 0.0, 1.0)
    dark_seam = np.clip((-hp) * 5.5, 0.0, 1.0)
    neutral = np.clip(1.0 - sat * 1.8, 0.0, 1.0)
    glass = gaussian_filter(((val < 0.26) & (sat < 0.35) & (edge < 0.25) & (crevice < 0.35)).astype(np.float32), sigma=1.2)

    rough_base = float(np.clip(base_roughness, 0.36, 0.66))
    rough = rough_base + 0.28 * crevice + 0.18 * dark_seam - 0.14 * edge * neutral
    rough = rough * (1.0 - 0.72 * glass) + 0.16 * (0.72 * glass)
    rough = np.clip(rough, 0.14, 0.92)

    metal_base = float(np.clip(base_metallic, 0.22, 0.56))
    metal = metal_base + 0.18 * neutral + 0.15 * edge * neutral - 0.24 * crevice - 0.15 * sat - 0.25 * glass
    metal = np.clip(metal, 0.06, 0.85)
    occ = np.clip(ao, 0.55, 1.0)

    glow_score = np.clip((sat - 0.42) / 0.30, 0.0, 1.0) * np.clip((val - 0.55) / 0.30, 0.0, 1.0)

    if matid_uv is not None:
        m_hull = matid_uv == 1
        if hull_style == "brushed_titanium":
            metal = np.where(m_hull, metal * 0.30 + 0.64 * 0.70, metal)
            rough = np.where(m_hull, rough * 0.35 + 0.36 * 0.65, rough)
        elif hull_style == "matte_ceramic":
            metal = np.where(m_hull, metal * 0.25 + 0.14 * 0.75, metal)
            rough = np.where(m_hull, rough * 0.25 + 0.70 * 0.75, rough)
        elif hull_style == "dark_carbon":
            metal = np.where(m_hull, metal * 0.30 + 0.28 * 0.70, metal)
            rough = np.where(m_hull, rough * 0.30 + 0.54 * 0.70, rough)
        elif hull_style == "weathered_steel":
            metal = np.where(m_hull, metal * 0.30 + 0.72 * 0.70, metal)
            rough = np.where(m_hull, rough * 0.35 + 0.48 * 0.65, rough)

        m_glass = matid_uv == GLASS_MATID
        if str(regions.get("cockpit", "auto")).strip() == "gold_foil":
            metal = np.where(m_glass, metal * 0.20 + 0.80 * 0.80, metal)
            rough = np.where(m_glass, rough * 0.20 + 0.20 * 0.80, rough)
        else:
            metal = np.where(m_glass, metal * 0.25 + 0.22 * 0.75, metal)
            rough = np.where(m_glass, rough * 0.20 + 0.14 * 0.80, rough)

        m_mech = matid_uv == 3
        metal = np.where(m_mech, metal * 0.30 + 0.34 * 0.70, metal)
        rough = np.where(m_mech, rough * 0.25 + 0.78 * 0.75, rough)

        m_accent = matid_uv == 4
        if str(regions.get("accent", "auto")).strip() == "copper":
            metal = np.where(m_accent, metal * 0.20 + 0.76 * 0.80, metal)
            rough = np.where(m_accent, rough * 0.25 + 0.34 * 0.75, rough)
        else:
            metal = np.where(m_accent, metal * 0.35 + 0.46 * 0.65, metal)
            rough = np.where(m_accent, rough * 0.35 + 0.42 * 0.65, rough)

        m_emit = matid_uv == 5
        glow_score = np.where(m_emit, np.maximum(glow_score, 0.92), 0.0)

    rough = np.clip(rough, 0.14, 0.92)
    metal = np.clip(metal, 0.06, 0.85)
    mr_u8 = np.clip(np.stack([occ, rough, metal], axis=-1) * 255.0, 0.0, 255.0).astype(np.uint8)
    mr_img = Image.fromarray(mr_u8, mode="RGB")

    if valid_mask is not None:
        glow_score = glow_score * np.asarray(valid_mask, dtype=np.float32)
    emissive = alb * (glow_score[:, :, None] ** 1.35)
    emissive = np.clip(emissive * 0.85 + gaussian_filter(emissive, sigma=(2.2, 2.2, 0)) * 0.45, 0.0, 1.0)
    emissive_img = None
    if float(emissive.max()) > 0.08:
        emissive_img = Image.fromarray(np.clip(emissive * 255.0, 0.0, 255.0).astype(np.uint8), mode="RGB")

    return normal_img, mr_img, emissive_img


def compute_unwelded_tangents(
    verts_unwelded: np.ndarray,
    uvs: np.ndarray,
    normals_unwelded: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    if len(verts_unwelded) == 0:
        return np.zeros((0, 3), dtype=np.float32), np.ones((0,), dtype=np.float32)
    tri_p = verts_unwelded.reshape(-1, 3, 3)
    tri_uv = uvs.reshape(-1, 3, 2)
    e1 = tri_p[:, 1] - tri_p[:, 0]
    e2 = tri_p[:, 2] - tri_p[:, 0]
    du1 = tri_uv[:, 1, 0] - tri_uv[:, 0, 0]
    dv1 = tri_uv[:, 1, 1] - tri_uv[:, 0, 1]
    du2 = tri_uv[:, 2, 0] - tri_uv[:, 0, 0]
    dv2 = tri_uv[:, 2, 1] - tri_uv[:, 0, 1]
    det = du1 * dv2 - du2 * dv1
    safe_det = np.where(np.abs(det) > 1e-8, det, 1.0)
    tri_t = ((e1 * dv2[:, None] - e2 * dv1[:, None]) / safe_det[:, None]).astype(np.float32)
    tri_b = ((e2 * du1[:, None] - e1 * du2[:, None]) / safe_det[:, None]).astype(np.float32)

    t_flat = np.repeat(tri_t, 3, axis=0)
    b_flat = np.repeat(tri_b, 3, axis=0)
    n = normals_unwelded
    t_orth = t_flat - n * np.sum(n * t_flat, axis=1, keepdims=True)
    t_len = np.linalg.norm(t_orth, axis=1, keepdims=True)
    bad = t_len[:, 0] < 1e-6
    if bad.any():
        ref = np.where(np.abs(n[bad, 1:2]) > 0.9, np.array([[1.0, 0.0, 0.0]], dtype=np.float32), np.array([[0.0, 1.0, 0.0]], dtype=np.float32))
        t_orth[bad] = np.cross(n[bad], ref)
        t_len = np.linalg.norm(t_orth, axis=1, keepdims=True)
    t_unit = (t_orth / np.maximum(t_len, 1e-6)).astype(np.float32)
    handedness = np.where(np.sum(np.cross(n, t_unit) * b_flat, axis=1) < 0.0, -1.0, 1.0).astype(np.float32)
    return t_unit, handedness


def blend_tangent_normals_rnm(base_rgb: np.ndarray, detail_rgb: np.ndarray) -> np.ndarray:
    n_b_raw = np.asarray(base_rgb, dtype=np.float32) * 2.0 - 1.0
    n_b = n_b_raw / np.maximum(np.linalg.norm(n_b_raw, axis=-1, keepdims=True), 1e-6)
    n_d_raw = np.asarray(detail_rgb, dtype=np.float32) * 2.0 - 1.0
    n_d = n_d_raw / np.maximum(np.linalg.norm(n_d_raw, axis=-1, keepdims=True), 1e-6)
    t = n_b + np.array([0.0, 0.0, 1.0], dtype=np.float32)
    u = np.stack([-n_d[:, :, 0], -n_d[:, :, 1], n_d[:, :, 2]], axis=-1)
    tu = np.sum(t * u, axis=-1, keepdims=True) / np.maximum(t[:, :, 2:3], 1e-4)
    out = t * tu - u
    out = out / np.maximum(np.linalg.norm(out, axis=-1, keepdims=True), 1e-6)
    return np.clip(out * 0.5 + 0.5, 0.0, 1.0).astype(np.float32)


def xatlas_unwrapper(resolution: int):
    def unwrap(v_pos: torch.Tensor, v_nrm: torch.Tensor, t_pos_idx: torch.Tensor, island_padding: float):
        atlas = xatlas.Atlas()
        atlas.add_mesh(v_pos.detach().cpu().numpy().astype(np.float32), t_pos_idx.detach().cpu().numpy().astype(np.uint32))
        chart_options = xatlas.ChartOptions()
        chart_options.max_iterations = 4
        pack_options = xatlas.PackOptions()
        pack_options.resolution = resolution
        pack_options.padding = 11
        pack_options.bilinear = True
        atlas.generate(chart_options, pack_options)
        assert atlas.atlas_count == 1, f"xatlas split the mesh over {atlas.atlas_count} atlas pages"
        _, indices, uvs = atlas[0]
        uvs = uvs * (np.array([atlas.width, atlas.height], dtype=np.float32) / max(atlas.width, atlas.height))
        return (
            torch.from_numpy(np.ascontiguousarray(uvs)).to(v_pos.device, dtype=v_pos.dtype),
            torch.from_numpy(indices.astype(np.int64)).to(t_pos_idx.device, dtype=t_pos_idx.dtype),
        )

    return unwrap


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
    source_rgba: Image.Image | None = None,
    material_id_2d: np.ndarray | None = None,
    material_regions: dict | None = None,
    highpoly_gltf_verts: np.ndarray | None = None,
    highpoly_faces: np.ndarray | None = None,
    rear_rgba: Image.Image | None = None,
    side_rgba: Image.Image | None = None,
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

    if export_gltf_verts is not None and len(export_gltf_verts) == len(welded_verts):
        welded_gltf_verts = normalize_mesh_bounds(np.asarray(export_gltf_verts, dtype=np.float32), target_extent=3.6)
    else:
        welded_gltf_verts = np.stack(
            [-welded_verts[:, 1], welded_verts[:, 2], -welded_verts[:, 0]], axis=1
        ).astype(np.float32)
        for _ in range(undo_yaw_steps % 4):
            welded_gltf_verts = np.stack(
                [welded_gltf_verts[:, 2], welded_gltf_verts[:, 1], -welded_gltf_verts[:, 0]], axis=1
            ).astype(np.float32)
        welded_gltf_verts = normalize_mesh_bounds(welded_gltf_verts, target_extent=3.6)

    welded_gltf_mesh = trimesh.Trimesh(vertices=welded_gltf_verts, faces=welded_faces, process=False)
    welded_gltf_nrms = np.asarray(welded_gltf_mesh.vertex_normals, dtype=np.float32)
    nrm_w_len = np.linalg.norm(welded_gltf_nrms, axis=1, keepdims=True)
    welded_gltf_nrms = (welded_gltf_nrms / np.maximum(nrm_w_len, 1e-6)).astype(np.float32)
    vertex_ao = compute_vertex_cavity_ao(welded_gltf_mesh)

    world_pos_unwelded = welded_gltf_verts[welded_faces].reshape(-1, 3)
    world_nrm_unwelded = welded_gltf_nrms[welded_faces].reshape(-1, 3)
    ao_unwelded = np.repeat(vertex_ao[welded_faces].reshape(-1, 1), 3, axis=1).astype(np.float32)

    surface_field = None
    if ref_mesh_verts is not None and ref_mesh_faces is not None and len(ref_mesh_faces) > 0:
        surface_field = build_sf3d_decoded_surface_field(sf3d_model, scene_codes[0], ref_mesh_verts, ref_mesh_faces)

    with torch.no_grad():
        v_pos_t = torch.from_numpy(welded_verts).to(sf3d_model.device, dtype=torch.float32)
        t_idx_t = torch.from_numpy(welded_faces).to(sf3d_model.device, dtype=torch.int64)
        sf3d_mesh = Mesh(v_pos_t, t_idx_t)
        sf3d_mesh.unwrapper = xatlas_unwrapper(bake_resolution)
        sf3d_mesh.unwrap_uv()
        if len(smooth_unwelded_normals) == sf3d_mesh.v_pos.shape[0]:
            sf3d_mesh._v_nrm = torch.from_numpy(smooth_unwelded_normals.copy()).to(
                sf3d_model.device, dtype=torch.float32
            )
            sf3d_mesh._v_tng = sf3d_mesh._compute_vertex_tangent()

        rast = sf3d_model.baker.rasterize(sf3d_mesh.v_tex, sf3d_mesh.t_pos_idx, bake_resolution)
        bake_mask = sf3d_model.baker.get_mask(rast)
        uv_used = float(bake_mask.float().mean())
        pos_bake = sf3d_model.baker.interpolate(sf3d_mesh.v_pos, rast, sf3d_mesh.t_pos_idx)
        gb_pos = pos_bake[bake_mask]

        nrm = sf3d_model.baker.interpolate(sf3d_mesh.v_nrm, rast, sf3d_mesh.t_pos_idx)
        gb_nrm = F.normalize(nrm[bake_mask], dim=-1)

        wpos_t = torch.from_numpy(world_pos_unwelded).to(sf3d_model.device, dtype=torch.float32)
        wnrm_t = torch.from_numpy(world_nrm_unwelded).to(sf3d_model.device, dtype=torch.float32)
        wao_t = torch.from_numpy(ao_unwelded).to(sf3d_model.device, dtype=torch.float32)
        gb_world_pos = sf3d_model.baker.interpolate(wpos_t, rast, sf3d_mesh.t_pos_idx)[bake_mask].detach().cpu().numpy().astype(np.float32)
        gb_world_nrm = F.normalize(sf3d_model.baker.interpolate(wnrm_t, rast, sf3d_mesh.t_pos_idx)[bake_mask], dim=-1).detach().cpu().numpy().astype(np.float32)
        ao_interp = sf3d_model.baker.interpolate(wao_t, rast, sf3d_mesh.t_pos_idx)
        gb_ao = ao_interp[bake_mask][:, :1].detach().cpu().numpy().astype(np.float32)

        sample_sf3d_rgb = None
        sample_pts = None
        sample_nrms = None

        if surface_field is not None and gb_pos.shape[0] > 0:
            kd_tree, ref_albedo, ref_perturb_nrm, normal_weight = surface_field
            q_pos_np = gb_pos.detach().cpu().numpy().astype(np.float32)
            q_nrm_np = gb_nrm.detach().cpu().numpy().astype(np.float32)
            query_6d = np.hstack([q_pos_np, q_nrm_np * normal_weight]).astype(np.float32)
            k_sf3d = 4 if bake_resolution >= 2048 else 8
            dists, nn_idx = kd_tree.query(query_6d, k=k_sf3d, workers=-1)
            weights = 1.0 / np.square(dists + 1e-3)
            weights = (weights / np.maximum(weights.sum(axis=1, keepdims=True), 1e-8)).astype(np.float32)
            albedo_fg_np = (ref_albedo[nn_idx] * weights[:, :, None]).sum(axis=1).astype(np.float32)
            pnrm_np = (ref_perturb_nrm[nn_idx] * weights[:, :, None]).sum(axis=1).astype(np.float32)
            pnrm_np = pnrm_np / np.maximum(np.linalg.norm(pnrm_np, axis=1, keepdims=True), 1e-6)
            perturb_nrm = torch.from_numpy(pnrm_np).to(sf3d_model.device, dtype=torch.float32)
            align_dot = (perturb_nrm * gb_nrm).sum(dim=-1, keepdim=True)
            safe_blend = torch.clamp((align_dot - 0.15) / 0.55, 0.0, 1.0)
            perturb_nrm = F.normalize(gb_nrm * (1.0 - safe_blend) + perturb_nrm * safe_blend, dim=-1)

            if source_rgba is not None:
                s_pts_w, s_fids = trimesh.sample.sample_surface(welded_gltf_mesh, 10000)
                s_pts_w = np.asarray(s_pts_w, dtype=np.float32)
                s_nrms_w = np.asarray(welded_gltf_mesh.face_normals[s_fids], dtype=np.float32)
                s_bary = trimesh.triangles.points_to_barycentric(welded_gltf_mesh.triangles[s_fids], s_pts_w)
                s_tri_pts = np.einsum("ij,ijk->ik", s_bary, welded_verts[welded_faces[s_fids]])
                s_tri_nrms = np.einsum("ij,ijk->ik", s_bary, welded_normals[welded_faces[s_fids]])
                s_tri_nrms = s_tri_nrms / np.maximum(np.linalg.norm(s_tri_nrms, axis=1, keepdims=True), 1e-6)
                _, s_idx = kd_tree.query(np.hstack([s_tri_pts, s_tri_nrms * normal_weight]).astype(np.float32), k=1, workers=-1)
                sample_sf3d_rgb = ref_albedo[s_idx]
                sample_pts = s_pts_w
                sample_nrms = s_nrms_w

            metallic_val = 0.45
            roughness_val = 0.50
            if "decoder_metallic" in global_dict:
                metallic_val = float(global_dict["decoder_metallic"][0].squeeze().cpu().item())
            if "decoder_roughness" in global_dict:
                roughness_val = float(global_dict["decoder_roughness"][0].squeeze().cpu().item())
        else:
            decoded = query_sf3d_decoder_chunked(sf3d_model, gb_pos, scene_codes[0])
            decoded["normal"] = gb_nrm
            for k, v in global_dict.items():
                if k.startswith("decoder_"):
                    decoded[k.replace("decoder_", "")] = v[0]
            perturb_nrm = normalize(decoded["perturb_normal"])
            albedo_fg_np = decoded["features"].clamp(0.0, 1.0).detach().cpu().numpy().astype(np.float32)
            metallic_val = float(decoded["metallic"].squeeze().cpu().item())
            roughness_val = float(decoded["roughness"].squeeze().cpu().item())

        uv_matid_fg = None
        photo_iou = photo_coverage = photo_upscale = None
        view_ious = {}
        if source_rgba is not None and len(albedo_fg_np) > 0:
            albedo_fg_np, photo_iou, photo_coverage, _, uv_matid_fg, plating_relief, photo_upscale, view_ious = project_photo_onto_uv_pixels(
                welded_gltf_mesh,
                gb_world_pos,
                gb_world_nrm,
                albedo_fg_np,
                source_rgba,
                sample_pts=sample_pts,
                sample_nrms=sample_nrms,
                sample_sf3d_rgb=sample_sf3d_rgb,
                material_id_2d=material_id_2d,
                ship_plating=bool((material_regions or {}).get("plating", False)),
                rear_rgba=rear_rgba,
                side_rgba=side_rgba,
            )
            if plating_relief is not None:
                relief_bake = world_gradient_to_bake(plating_relief, gb_world_pos, gb_pos.detach().cpu().numpy())
                relief_t = torch.from_numpy(relief_bake).to(perturb_nrm.device, dtype=perturb_nrm.dtype)
                relief_t = relief_t - (relief_t * perturb_nrm).sum(dim=-1, keepdim=True) * perturb_nrm
                perturb_nrm = F.normalize(perturb_nrm - PLATING_RELIEF * relief_t, dim=-1)

        if len(albedo_fg_np) > 0:
            albedo_fg_np = np.clip(albedo_fg_np * gb_ao, 0.0, 1.0).astype(np.float32)

        albedo_fg = torch.from_numpy(albedo_fg_np).to(device=sf3d_model.device, dtype=torch.float32)

        mat_out = {
            "albedo": albedo_fg,
            "normal": perturb_nrm,
            "bump": None,
        }

        for k, v in list(mat_out.items()):
            if v is None:
                continue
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

        faces_unwelded = convert_data(sf3d_mesh.t_pos_idx).astype(np.int32)
        uvs_np = convert_data(sf3d_mesh.v_tex).astype(np.float32)

        ao_tex = torch.zeros(
            bake_resolution,
            bake_resolution,
            3,
            dtype=torch.float32,
            device=sf3d_model.device,
        )
        ao_tex[bake_mask] = ao_interp[bake_mask]
        ao_padded_np = convert_data(uv_padding(ao_tex))[..., 0].astype(np.float32)
        ao_uv_np = np.where(ao_padded_np > 0.0, ao_padded_np, 1.0).astype(np.float32)
        valid_mask_np = bake_mask.detach().cpu().numpy().astype(bool)

        matid_uv_np = None
        if uv_matid_fg is not None and len(uv_matid_fg) == int(valid_mask_np.sum()):
            raw_matid_map = np.zeros((bake_resolution, bake_resolution), dtype=np.int32)
            raw_matid_map[valid_mask_np] = uv_matid_fg
            if valid_mask_np.any() and not valid_mask_np.all():
                d_idx = distance_transform_edt(~valid_mask_np, return_distances=False, return_indices=True)
                matid_uv_np = raw_matid_map[d_idx[0], d_idx[1]].astype(np.int32)
            else:
                matid_uv_np = raw_matid_map

        albedo_padded_np = convert_data(uv_padding(mat_out["albedo"])).astype(np.float32)
        glass_soft = glass_texel_mask(matid_uv_np)
        albedo_img = Image.fromarray(float32_to_uint8_np(albedo_padded_np)).convert("RGB")
        metallic = metallic_val
        roughness = roughness_val

        bump_padded_np = None
        if mat_out.get("bump") is not None:
            bump_padded_np = convert_data(uv_padding(mat_out["bump"])).astype(np.float32)

        if (
            highpoly_gltf_verts is not None
            and highpoly_faces is not None
            and len(highpoly_faces) > len(welded_faces)
            and len(gb_world_pos) > 0
        ):
            hp_mesh = trimesh.Trimesh(
                vertices=np.asarray(highpoly_gltf_verts, dtype=np.float32),
                faces=np.asarray(highpoly_faces, dtype=np.int32),
                process=False,
            )
            if len(hp_mesh.faces) > 0:
                hp_radial = np.sum(hp_mesh.face_normals * (hp_mesh.triangles_center - hp_mesh.centroid), axis=1)
                if float(hp_radial.mean()) < 0:
                    hp_mesh.invert()
            hp_verts = np.asarray(hp_mesh.vertices, dtype=np.float32)
            hp_nrms = np.asarray(hp_mesh.vertex_normals, dtype=np.float32)
            hp_nrms = (hp_nrms / np.maximum(np.linalg.norm(hp_nrms, axis=1, keepdims=True), 1e-6)).astype(np.float32)
            hp_tree = cKDTree(np.hstack([hp_verts, hp_nrms * 0.14]).astype(np.float32))
            hp_dists, hp_idx = hp_tree.query(
                np.hstack([gb_world_pos, gb_world_nrm * 0.14]).astype(np.float32),
                k=4,
                workers=-1,
            )
            hp_weights = 1.0 / np.square(hp_dists + 1e-3)
            hp_weights = (hp_weights / np.maximum(hp_weights.sum(axis=1, keepdims=True), 1e-8)).astype(np.float32)
            hp_nrm_w = (hp_nrms[hp_idx] * hp_weights[:, :, None]).sum(axis=1).astype(np.float32)
            hp_nrm_w = (hp_nrm_w / np.maximum(np.linalg.norm(hp_nrm_w, axis=1, keepdims=True), 1e-6)).astype(np.float32)
            hp_dot = np.sum(hp_nrm_w * gb_world_nrm, axis=1, keepdims=True)
            hp_blend = np.clip((hp_dot - 0.25) / 0.45, 0.0, 1.0)
            hp_nrm_w = gb_world_nrm * (1.0 - hp_blend) + hp_nrm_w * hp_blend
            hp_nrm_w = (hp_nrm_w / np.maximum(np.linalg.norm(hp_nrm_w, axis=1, keepdims=True), 1e-6)).astype(np.float32)

            world_tng_unwelded, world_hand_unwelded = compute_unwelded_tangents(
                world_pos_unwelded, uvs_np, world_nrm_unwelded
            )
            wtng_t = torch.from_numpy(world_tng_unwelded).to(sf3d_model.device, dtype=torch.float32)
            whand_t = torch.from_numpy(np.repeat(world_hand_unwelded[:, None], 3, axis=1)).to(
                sf3d_model.device, dtype=torch.float32
            )
            gb_wtng = (
                sf3d_model.baker.interpolate(wtng_t, rast, sf3d_mesh.t_pos_idx)[bake_mask]
                .detach()
                .cpu()
                .numpy()
                .astype(np.float32)
            )
            gb_whand = (
                sf3d_model.baker.interpolate(whand_t, rast, sf3d_mesh.t_pos_idx)[bake_mask][:, :1]
                .detach()
                .cpu()
                .numpy()
                .astype(np.float32)
            )
            gb_wtng = gb_wtng - gb_world_nrm * np.sum(gb_world_nrm * gb_wtng, axis=1, keepdims=True)
            gb_wtng = (gb_wtng / np.maximum(np.linalg.norm(gb_wtng, axis=1, keepdims=True), 1e-6)).astype(np.float32)
            gb_wbtng = np.cross(gb_world_nrm, gb_wtng) * np.where(gb_whand < 0.0, -1.0, 1.0)
            gb_wbtng = (gb_wbtng / np.maximum(np.linalg.norm(gb_wbtng, axis=1, keepdims=True), 1e-6)).astype(np.float32)

            hp_tan_np = np.stack(
                [
                    np.sum(hp_nrm_w * gb_wtng, axis=1),
                    np.sum(hp_nrm_w * gb_wbtng, axis=1),
                    np.sum(hp_nrm_w * gb_world_nrm, axis=1),
                ],
                axis=1,
            )
            hp_tan_np = np.clip(hp_tan_np * 0.5 + 0.5, 0.0, 1.0).astype(np.float32)
            hp_tex = torch.zeros(
                bake_resolution,
                bake_resolution,
                3,
                dtype=torch.float32,
                device=sf3d_model.device,
            )
            hp_tex[bake_mask] = torch.from_numpy(hp_tan_np).to(sf3d_model.device, dtype=torch.float32)
            hp_bump_np = convert_data(uv_padding(hp_tex)).astype(np.float32)
            if bump_padded_np is not None:
                bump_padded_np = blend_tangent_normals_rnm(bump_padded_np, hp_bump_np)
            else:
                bump_padded_np = hp_bump_np

        normal_img, mr_img, emissive_img = synthesize_pbr_detail_maps(
            albedo_padded_np,
            base_normal_rgb=bump_padded_np,
            cavity_ao_map=ao_uv_np,
            valid_mask=valid_mask_np,
            base_metallic=metallic,
            base_roughness=roughness,
            matid_uv=matid_uv_np,
            material_regions=material_regions,
        )

    if torch.backends.mps.is_available():
        torch.mps.empty_cache()

    verts_gltf = world_pos_unwelded.astype(np.float32)
    normals_gltf = compute_creased_unwelded_normals(welded_gltf_verts, welded_faces, crease_angle_deg=38.0)

    mat_kwargs = {
        "baseColorTexture": albedo_img,
        "normalTexture": normal_img,
        "metallicRoughnessTexture": mr_img,
        "metallicFactor": 1.0,
        "roughnessFactor": 1.0,
        "doubleSided": True,
    }
    if emissive_img is not None:
        mat_kwargs["emissiveTexture"] = emissive_img
        mat_kwargs["emissiveFactor"] = [1.0, 1.0, 1.0]
    material = trimesh.visual.material.PBRMaterial(**mat_kwargs)
    out_mesh = trimesh.Trimesh(
        vertices=verts_gltf,
        faces=faces_unwelded,
        vertex_normals=normals_gltf,
        process=False,
    )
    out_mesh.visual = trimesh.visual.TextureVisuals(uv=uvs_np, image=albedo_img, material=material)
    out_mesh.metadata["texture_stats"] = {
        "uv_used": round(uv_used, 3),
        "photo_iou": None if photo_iou is None else round(photo_iou, 3),
        "photo_coverage": None if photo_coverage is None else round(photo_coverage, 3),
        "photo_upscale": photo_upscale,
        **{f"{view}_iou": round(iou, 3) for view, iou in view_ious.items()},
    }
    if matid_uv_np is not None and (matid_uv_np == SPIN_MATID).any():
        spin_texels = Image.fromarray((matid_uv_np == SPIN_MATID).astype(np.uint8) * 255, mode="L")
        face_uv = uvs_np[faces_unwelded].mean(axis=1)
        seed = trimesh.visual.color.uv_to_color(face_uv, spin_texels)[:, 0] > 127
        out_mesh.metadata["spin_part"] = spin_part(verts_gltf, faces_unwelded, seed)
        out_mesh.metadata["spin_status"] = "rejected" if out_mesh.metadata["spin_part"] is None else "split"
    if glass_soft is not None:
        out_mesh.metadata["glass_part"] = glass_part(uvs_np, faces_unwelded, glass_soft, verts_gltf)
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
    material_id_2d: np.ndarray | None = None,
    material_regions: dict | None = None,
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
        source_rgba=rgba_image,
        material_id_2d=material_id_2d,
        material_regions=material_regions,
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

    if len(mesh.faces) > 0:
        components = mesh.split(only_watertight=False)
        if len(components) > 1:
            mesh = max(components, key=lambda part: len(part.faces))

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
    u_verts, u_faces, _, u_uvs = compute_semantic_triplanar_uvs(base_mesh)
    u_normals = compute_creased_unwelded_normals(
        np.asarray(base_mesh.vertices, dtype=np.float32),
        np.asarray(base_mesh.faces, dtype=np.int32),
        crease_angle_deg=38.0,
    )
    albedo_np = np.asarray(albedo, dtype=np.float32) / 255.0
    normal_img, mr_img, emissive_img = synthesize_pbr_detail_maps(
        albedo_np,
        base_normal_rgb=None,
        cavity_ao_map=None,
        valid_mask=None,
        base_metallic=0.48,
        base_roughness=0.40,
    )
    mat_kwargs = {
        "baseColorTexture": albedo,
        "normalTexture": normal_img,
        "metallicRoughnessTexture": mr_img,
        "metallicFactor": 1.0,
        "roughnessFactor": 1.0,
        "doubleSided": True,
    }
    if emissive_img is not None:
        mat_kwargs["emissiveTexture"] = emissive_img
        mat_kwargs["emissiveFactor"] = [1.0, 1.0, 1.0]
    material = trimesh.visual.material.PBRMaterial(**mat_kwargs)
    out_mesh = trimesh.Trimesh(
        vertices=u_verts,
        faces=u_faces,
        vertex_normals=u_normals,
        process=False,
    )
    out_mesh.visual = trimesh.visual.TextureVisuals(uv=u_uvs, image=albedo, material=material)
    return out_mesh, albedo


SPACECRAFT_RE = re.compile(
    r"\b(spaceship|starship|spacecraft|cruiser|battlecruiser|starfighter|fighter|interceptor|freighter|battleship|destroyer|bomber|warship|corvette|frigate|uzay\s*gemi\w*|savaş\s*gemi\w*|kruvazör\w*)\b",
    re.IGNORECASE,
)
# shortcut: a word list, so a ship with an unusual name gets the neutral object sheet; pick a ship skeleton or add the word when one shows up
SHIP_WORD_RE = re.compile(
    r"(?<!anti-)\b((?!craftsmanship)\w*ships?|(?:star)?fighters|(?:battle)?cruisers|interceptors|freighters|destroyers|bombers|corvettes|frigates|"
    r"space\s+vessels?|shuttles?|dreadnoughts?|carriers?|haulers?|yachts?|recyclers?|reapers?|pathfinders?|(?:light|small|large|heavy)\s+cargo(?!\s+(?:container|crate|box|bay|pod|pad|lift))|[xy]-wings?|gemi(?!ni)\w*|uzay\s*(?:mekiği|aracı))\b",
    re.IGNORECASE,
)
TEXTURE_RE = re.compile(
    r"\b(seamless|tileable|equirectangular|albedo\s*map|surface\s*texture\s*map|planet\s*map)\b",
    re.IGNORECASE,
)
ANATOMY_RE = re.compile(r"(rear\s+stern|rear\s+tail|facing\s+backward|tucked\s+at\s+the\s+back)", re.IGNORECASE)

MATID_PALETTE = np.array(
    [
        [0, 0, 0],
        [148, 163, 184],
        [56, 189, 248],
        [71, 85, 105],
        [245, 158, 11],
        [0, 245, 212],
        [217, 70, 239],
    ],
    dtype=np.uint8,
)
SPIN_MATID = 6
GLASS_MATID = 2
GLASS_COLOR = [184, 219, 255, 38]
COCKPIT_WALL_PROMPT = (
    "interior wall texture filling the entire frame edge to edge, inside a sci-fi spaceship cockpit, rear bulkhead wall seen "
    "straight on, closed sliding entrance door with glowing frame in the centre, glowing blue control panels with switches and "
    "small screens on both sides of the door, dark grey riveted metal wall panels, symmetric, flat orthographic front view, "
    "even soft lighting, no background, no people, no seats"
)
GLASS_BULKHEAD_COLOR = [14, 18, 26, 255]
SKELETON_STRENGTH = 0.7
CONTROL_STRENGTH = 0.75

REGION_PROMPT_PHRASES = {
    "hull": {
        "brushed_titanium": "hull armor in silver-grey brushed titanium metal plates",
        "matte_ceramic": "hull armor in matte off-white composite ceramic plating",
        "dark_carbon": "hull armor in dark matte stealth carbon fiber panels",
        "weathered_steel": "hull armor in heavy weathered gunmetal steel plating",
    },
    "cockpit": {
        "dark_glass": "cockpit canopy in dark reflective obsidian glass",
        "cyan_visor": "cockpit canopy in translucent glowing cyan armored glass",
        "gold_foil": "cockpit visor and sensor bay in gold thermal foil plating",
    },
    "thruster": {
        "cyan_plasma": "rear thrusters glowing bright cyan blue plasma",
        "orange_flame": "rear thrusters glowing hot amber orange exhaust",
        "violet_ion": "rear thrusters glowing deep violet purple ion beam",
    },
    "accent": {
        "amber": "tactical amber yellow hull trim stripes",
        "crimson": "tactical crimson red hull markings and stripes",
        "copper": "exposed copper metallic radiator pipes and trim",
    },
}


def apply_region_material_prompt(prompt: str, regions: dict | None) -> str:
    if not regions or not isinstance(regions, dict) or TEXTURE_RE.search(prompt):
        return prompt
    parts = []
    for key in ("hull", "cockpit", "thruster", "accent"):
        val = str(regions.get(key, "auto")).strip()
        if val and val != "auto":
            phrase = REGION_PROMPT_PHRASES.get(key, {}).get(val)
            if phrase:
                parts.append(phrase)
    if not parts:
        return prompt
    return f"{prompt}, {', '.join(parts)}"[:2000]


LONGEST_CANOPY, THINNEST_CANOPY = 0.7, 0.06


def tinted_glass_blobs(tinted: np.ndarray, fg: np.ndarray, sat: np.ndarray, rgb: np.ndarray) -> np.ndarray:
    # shortcut: blue blobs over 15% of the ship are taken as painted hull, so a huge tinted canopy stays hull
    # glass reads as a muted tint or a dark teal tint; vivid bright blue blobs are engine glows, navy and royal blue are paint
    labels, count = label(binary_closing(tinted, iterations=2))
    if count == 0:
        return np.zeros_like(tinted)
    sizes = np.bincount(labels.ravel())[1:]
    area = float(fg.sum())
    spans = np.array([np.hypot(*(s.stop - s.start for s in box)) for box in find_objects(labels)])
    sized = np.flatnonzero((sizes >= 0.01 * area) & (sizes <= 0.15 * area) & ((spans < LONGEST_CANOPY * np.sqrt(area)) | (sizes > THINNEST_CANOPY * spans**2))) + 1
    def reads_as_glass(blob: np.ndarray) -> bool:
        blob_sat = np.median(sat[blob])
        blob_val = np.median(rgb[blob].max(axis=1))
        green_to_blue = np.median(rgb[blob][:, 1] / np.maximum(rgb[blob][:, 2], 1e-4))
        return blob_sat < 0.5 or (blob_val < 0.6 and blob_sat < 0.7 and green_to_blue > 0.8)

    kept = [i for i in sized if reads_as_glass((labels == i) & tinted)]
    glass = binary_fill_holes(np.isin(labels, kept)) & fg
    if not glass.any():
        return glass
    val = rgb.max(axis=2)
    shaded_teal = fg & (val > 0.1) & (val < 0.55) & (rgb[:, :, 2] > rgb[:, :, 0] + 0.12) & (rgb[:, :, 1] > 0.75 * rgb[:, :, 2]) & (sat > 0.5)
    grown = binary_fill_holes(binary_propagation(glass, mask=glass | shaded_teal)) & fg
    return grown if grown.sum() <= 0.15 * area else glass


# shortcut: limits set on 35 drawings (11 of 14 grey canopies found, none of 21 others taken for one); measure again when a ship with a canopy is plated over or a hatch stops the rebuild
CANOPY_DARKNESS = (0.42, 0.46, 0.5, 0.54)
CANOPY_SIZE = (0.018, 0.12)


def shows_a_grey_canopy(rgba_image: Image.Image) -> bool:
    arr = np.asarray(rgba_image.convert("RGBA"), dtype=np.float32) / 255.0
    fg, val = arr[:, :, 3] > 30.0 / 255.0, arr[:, :, :3].max(axis=2)
    sat = (val - arr[:, :, :3].min(axis=2)) / np.maximum(val, 1e-4)
    if fg.all():
        return False
    area = float(fg.sum())
    radius = max(1, round(0.012 * np.sqrt(area)))
    for darkness in CANOPY_DARKNESS:
        dark = binary_closing(fg & (val < darkness) & (sat < 0.45), iterations=max(1, radius // 3))
        labels, count = label(binary_opening(dark, iterations=radius) & fg)
        sizes = np.bincount(labels.ravel(), minlength=count + 1)[1:]
        for i in np.flatnonzero((sizes > CANOPY_SIZE[0] * area) & (sizes < CANOPY_SIZE[1] * area)) + 1:
            blob = labels == i
            spots = np.argwhere(blob)
            thin, wide = np.sqrt(np.maximum(np.linalg.eigvalsh(np.cov(spots.T)), 0.0))
            rim = binary_dilation(blob, iterations=2 * radius) & ~blob
            if thin < 1.0 or wide > 3 * thin or (rim & ~fg).any() or len(spots) < 0.75 * ConvexHull(spots).volume:
                continue
            if np.median(val[rim]) >= 0.6 and (val[rim] > 1.5 * np.median(val[blob])).mean() >= 0.65:
                return True
    return False


def generate_material_id_map(pil_image: Image.Image) -> Image.Image:
    arr = np.asarray(pil_image.convert("RGBA"), dtype=np.float32) / 255.0
    alpha = arr[:, :, 3]
    rgb = arr[:, :, :3]
    if float(alpha.min()) < 250.0 / 255.0:
        fg = alpha > (30.0 / 255.0)
    else:
        border = np.concatenate([rgb[0, :], rgb[-1, :], rgb[:, 0], rgb[:, -1]], axis=0)
        bg_rgb = np.median(border, axis=0)
        fg = np.linalg.norm(rgb - bg_rgb, axis=2) > (18.0 / 255.0)
        fg = binary_fill_holes(fg)
    if not fg.any():
        fg = np.ones(arr.shape[:2], dtype=bool)

    cmax = rgb.max(axis=2)
    cmin = rgb.min(axis=2)
    sat = (cmax - cmin) / np.maximum(cmax, 1e-4)
    val = cmax
    lum = (0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]).astype(np.float32)
    edge = np.hypot(sobel(lum, axis=1), sobel(lum, axis=0)).astype(np.float32)

    tinted = tinted_glass_blobs(fg & (rgb[:, :, 2] > rgb[:, :, 0] + 0.15) & (sat > 0.22) & (val > 0.3), fg, sat, rgb)
    is_emissive = fg & ~tinted & (sat > 0.45) & (val > 0.58)
    is_accent = fg & ~tinted & ~is_emissive & (sat > 0.30) & (val >= 0.25)
    # dark low-saturation pixels used to count as glass too, but on concepts they are shadows, nozzles and seams far more often than canopies
    is_glass = fg & ~is_emissive & ~is_accent & tinted
    is_mech = fg & ~is_emissive & ~is_accent & ~is_glass & ((val < 0.42) | (edge > 0.48))
    is_hull = fg & ~is_emissive & ~is_accent & ~is_glass & ~is_mech

    scores = np.stack(
        [
            gaussian_filter(is_hull.astype(np.float32), sigma=1.1),
            gaussian_filter(is_glass.astype(np.float32), sigma=1.1),
            gaussian_filter(is_mech.astype(np.float32), sigma=1.1),
            gaussian_filter(is_accent.astype(np.float32), sigma=1.1),
            gaussian_filter(is_emissive.astype(np.float32), sigma=1.1),
        ],
        axis=0,
    )
    fg_cls = (np.argmax(scores, axis=0) + 1).astype(np.int32)
    cls_map = np.where(fg, fg_cls, 0).astype(np.int32)

    out_rgba = np.zeros((arr.shape[0], arr.shape[1], 4), dtype=np.uint8)
    out_rgba[:, :, :3] = MATID_PALETTE[cls_map]
    out_rgba[:, :, 3] = np.where(fg, 255, 0).astype(np.uint8)
    return Image.fromarray(out_rgba, mode="RGBA")


def mark_skeleton_spin(matid_img: Image.Image, spin_mask: np.ndarray) -> Image.Image:
    # img2img keeps the skeleton's layout but drifts a little, so only the eroded core of the spinning part is marked as a seed
    arr = np.asarray(matid_img.convert("RGBA")).copy()
    if spin_mask.shape != arr.shape[:2]:
        spin_mask = np.asarray(Image.fromarray(spin_mask).resize((arr.shape[1], arr.shape[0]), Image.Resampling.NEAREST))
    core = binary_erosion(spin_mask, iterations=max(1, spin_mask.shape[1] // 128)) & (arr[:, :, 3] > 64)
    arr[core, :3] = MATID_PALETTE[SPIN_MATID]
    return Image.fromarray(arr, mode="RGBA")


def decode_material_id_image(matid_img: Image.Image) -> np.ndarray:
    arr = np.asarray(matid_img.convert("RGBA"), dtype=np.int32)
    fg = arr[:, :, 3] > 64
    rgb = arr[:, :, :3][:, :, None, :]
    pal = MATID_PALETTE[1:].astype(np.int32)[None, None, :, :]
    dist2 = np.sum((rgb - pal) ** 2, axis=-1)
    nearest = (np.argmin(dist2, axis=-1) + 1).astype(np.int32)
    return np.where(fg, nearest, 0).astype(np.int32)


def save_2d_pbr_maps(
    item_id: str,
    pil_image: Image.Image,
    matid_img: Image.Image,
    material_regions: dict | None = None,
) -> dict:
    rgb_img = pil_image.convert("RGB")
    if matid_img.size != rgb_img.size:
        matid_img = matid_img.resize(rgb_img.size, Image.Resampling.NEAREST)
    alb_rgb = (np.asarray(rgb_img, dtype=np.float32) / 255.0).astype(np.float32)
    matid_cls = decode_material_id_image(matid_img)
    fg_mask = matid_cls > 0
    v_mask = fg_mask if (fg_mask.any() and float(fg_mask.mean()) < 0.95) else None
    normal_img, mr_img, emissive_img = synthesize_pbr_detail_maps(
        alb_rgb,
        base_normal_rgb=None,
        cavity_ao_map=None,
        valid_mask=v_mask,
        base_metallic=0.42,
        base_roughness=0.48,
        matid_uv=matid_cls,
        material_regions=material_regions,
    )
    normal_name = f"{item_id}.normal.png"
    orm_name = f"{item_id}.orm.png"
    emissive_name = f"{item_id}.emissive.png"
    normal_img.save(OUT / normal_name)
    mr_img.save(OUT / orm_name)
    emissive_path = OUT / emissive_name
    if emissive_img is not None:
        emissive_img.save(emissive_path)
        emissive_url = f"/outputs/{emissive_name}"
    else:
        if emissive_path.is_file():
            emissive_path.unlink()
        emissive_url = None
    return {
        "normal_url": f"/outputs/{normal_name}",
        "orm_url": f"/outputs/{orm_name}",
        "emissive_url": emissive_url,
    }


def enforce_vehicle_anatomy_prompt(prompt: str, enabled: bool = True) -> str:
    if not enabled:
        return prompt
    if not SPACECRAFT_RE.search(prompt) or TEXTURE_RE.search(prompt) or ANATOMY_RE.search(prompt):
        return prompt
    suffix = (
        ", front-left 3/4 isometric view, sharp armored nose bow and forward-facing cockpit at the front, "
        "propulsion engines strictly mounted at the rear tail stern facing backward away from the nose, "
        "realistic aerospace engineering, bilateral symmetry"
    )
    return f"{prompt}{suffix}"[:2000]


SEEN_FROM_RE = re.compile(r"\s*\b(?:seen|viewed|shown) from [^,]*", re.I)
VIEW_CLAUSE_RE = re.compile(r"3/4|isometric|\bisolated\b|\b(?:front|rear|back|side|top|bottom)(?:-(?:left|right))?\s+(?:view|angle|perspective)\b", re.I)


def shows_a_ship(prompt: str, ship_skeleton: str = "") -> bool:
    return bool(ship_skeleton or SPACECRAFT_RE.search(prompt) or SHIP_WORD_RE.search(prompt))


def rear_view_sheet_prompt(prompt: str, is_ship: bool) -> str:
    clauses = SEEN_FROM_RE.sub("", prompt).split(",")
    subject = ", ".join(c.strip() for c in clauses if c.strip() and not VIEW_CLAUSE_RE.search(c))[:1300]
    if not is_ship:
        return (
            "Three-panel reference sheet showing the exact same object three times side by side on a pure white background, "
            "each copy fully inside its own panel with white space between the panels. "
            "Left panel: front-left 3/4 isometric view from slightly above. "
            "Middle panel: rear view of the object from directly behind and slightly above, symmetric, showing its back. "
            "Right panel: exact side profile view of the object at eye level, its front pointing left, flat orthographic. "
            "Identical design, proportions, colors and details in all panels, no text, no labels. "
            f"The object: {subject}. "
            "Again: all three panels show this same object, the middle panel is seen from directly behind, the right panel is a pure side profile."
        )[:2000]
    return (
        "Three-panel reference sheet showing the exact same spaceship three times side by side on a pure white background, "
        "each ship fully inside its own panel with white space between the panels. "
        "Left panel: front-left 3/4 isometric view from slightly above. "
        "Middle panel: rear view from directly behind and slightly above, showing the engine nozzles at the stern. "
        "Right panel: exact side profile view of the ship's left side at eye level, nose pointing left, flat orthographic. "
        "Identical design, proportions, colors and details in all panels, no text, no labels. "
        f"The spaceship: {subject}. "
        "Again: the middle panel is seen from behind with the engine nozzles facing the viewer, "
        "the right panel is a pure side profile with the nose pointing left."
    )[:2000]


def split_view_sheet(sheet: Image.Image, size: int) -> list[Image.Image]:
    ink = np.asarray(sheet.convert("RGB"), np.int16).min(axis=2) < 235
    cols = np.flatnonzero(ink.sum(axis=0) > 2)
    if len(cols) == 0:
        return []
    min_gap = max(4, sheet.width // 60)
    breaks = np.flatnonzero(np.diff(cols) > min_gap)
    runs = zip(np.r_[cols[0], cols[breaks + 1]], np.r_[cols[breaks], cols[-1]] + 1)
    return [fit_panel(sheet.crop((x0, 0, x1, sheet.height)), size) for x0, x1 in runs]


def fit_panel(image: Image.Image, size: int) -> Image.Image:
    image = image.convert("RGB")
    ink = np.asarray(image, np.int16).min(axis=2) < 235
    rows, cols = np.flatnonzero(ink.any(axis=1)), np.flatnonzero(ink.any(axis=0))
    if len(rows) == 0:
        return image.resize((size, size), Image.Resampling.LANCZOS)
    x0, x1, y0, y1 = int(cols[0]), int(cols[-1]) + 1, int(rows[0]), int(rows[-1]) + 1
    side = max(int(max(x1 - x0, y1 - y0) * 1.12), size)
    canvas = Image.new("RGB", (side, side), "white")
    canvas.paste(image.crop((x0, y0, x1, y1)), ((side - (x1 - x0)) // 2, (side - (y1 - y0)) // 2))
    return canvas if side == size else canvas.resize((size, size), Image.Resampling.LANCZOS)


def locked_view_sheet(concept: Image.Image, panel: int, skeleton_sheet: Image.Image | None) -> tuple[Image.Image, Image.Image]:
    sheet = skeleton_sheet.copy() if skeleton_sheet is not None else Image.new("RGB", (3 * panel, panel), "white")
    sheet.paste(fit_panel(concept, panel), (0, 0))
    mask = Image.new("L", sheet.size, 255)
    mask.paste(0, (0, 0, panel, panel))
    return sheet, mask


def ink_aspect(image: Image.Image) -> float:
    ink = np.asarray(image.convert("RGB"), np.int16).min(axis=2) < 235
    rows, cols = np.flatnonzero(ink.any(axis=1)), np.flatnonzero(ink.any(axis=0))
    return (cols[-1] - cols[0] + 1) / (rows[-1] - rows[0] + 1) if len(rows) else 0.0


def order_rear_and_side(rear: Image.Image, side: Image.Image) -> tuple[Image.Image | None, Image.Image | None]:
    rear_aspect, side_aspect = ink_aspect(rear), ink_aspect(side)
    if side_aspect > max(2.0, rear_aspect):
        return rear, side
    if rear_aspect > max(2.0, side_aspect):
        return side, rear
    return rear, None


def mirror_fits_better(view: Image.Image, reference: Image.Image) -> bool:
    ref = np.asarray(fit_panel(reference, 256), np.int16).min(axis=2) < 235
    sil = np.asarray(fit_panel(view, 256), np.int16).min(axis=2) < 235
    iou = lambda a: (a & ref).sum() / max((a | ref).sum(), 1)
    return iou(sil[:, ::-1]) > iou(sil) + 0.05


def render_view_sheet(concept: Image.Image, prompt: str, panel: int, steps: int, seed: int, ship_skeleton: str, hull: tuple, use_control: bool, is_ship: bool) -> tuple[Image.Image, dict[str, Image.Image]]:
    skeleton_sheet = render_skeleton_sheet(ship_skeleton, panel, panel, hull) if ship_skeleton else None
    sheet, mask = locked_view_sheet(concept, panel, None if use_control else skeleton_sheet)
    control = None
    if use_control:
        control = skeleton_edges(skeleton_sheet)
        control.paste((0, 0, 0), (0, 0, panel, panel))
    strength = SKELETON_STRENGTH if ship_skeleton and not use_control else 1.0
    sheet, _ = render_2d(prompt, 3 * panel, panel, steps, seed, sheet, mask, strength, control)
    ships = split_view_sheet(sheet, panel)
    if len(ships) != 3:
        print(f"View sheet rejected: expected 3 separate ships, found {len(ships)}")
        return sheet, {}
    rear, side = order_rear_and_side(ships[1], ships[2]) if is_ship else ships[1:]
    if side is not None and skeleton_sheet is not None and mirror_fits_better(side, skeleton_sheet.crop((2 * panel, 0, 3 * panel, panel))):
        print("Side view mirrored: it was drawn facing the wrong way")
        side = ImageOps.mirror(side)
    if side is None:
        print("Side view rejected: no panel looks like a side profile")
    framed_concept = fit_panel(concept, panel)
    views = {}
    for view, ship in (("rear", rear), ("side", side)):
        if ship is None:
            continue
        if view_repeats_concept(framed_concept, ship):
            print(f"{view.capitalize()} view rejected: it repeats the concept view")
        else:
            views[view] = ship
    if not is_ship and len(views) == 2 and any(view_repeats_concept(rear, turned) for turned in (side, ImageOps.mirror(side))):
        print("Rear view rejected: it repeats the side view")
        del views["rear"]
    return sheet, views


def view_repeats_concept(concept: Image.Image, view: Image.Image) -> bool:
    # shortcut: silhouette IoU against the concept; a straight front/rear pair can pass 0.7 too, upgrade if that layout is ever generated
    a, b = (np.asarray(p.convert("RGB").resize((256, 256)), np.float32).min(axis=2) < 235 for p in (concept, view))
    return float((a & b).sum() / max((a | b).sum(), 1)) > 0.7


def png_base64(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def render_2d(prompt: str, w: int, h: int, steps: int, seed: int, init_image: Image.Image | None, mask: Image.Image | None = None, strength: float = SKELETON_STRENGTH, control: Image.Image | None = None) -> tuple[Image.Image, str]:
    if ensure_sd_server(control=True if control is not None else None):
        if control is not None:
            prompt = f"{prompt} <sd_cpp_extra_args>{json.dumps({'control_image': png_base64(control), 'control_strength': CONTROL_STRENGTH})}</sd_cpp_extra_args>"
        payload = {"prompt": prompt, "width": w, "height": h, "steps": steps, "cfg_scale": 1.0, "seed": seed}
        endpoint = "txt2img"
        if init_image is not None:
            payload.update(init_images=[png_base64(init_image)], denoising_strength=strength)
            endpoint = "img2img"
        if mask is not None:
            payload["mask"] = png_base64(mask)
        req = json.dumps(payload).encode()
        with urllib.request.urlopen(
            urllib.request.Request(f"{SD_URL}/sdapi/v1/{endpoint}", req, {"content-type": "application/json"}),
            timeout=900,
        ) as res:
            png_bytes = base64.b64decode(json.loads(res.read())["images"][0])
        return Image.open(io.BytesIO(png_bytes)), SD_ENGINE_LABEL
    if mask is not None or control is not None:
        raise RuntimeError("Locked view sheets and ControlNet need the sd.cpp engine.")
    pipe = get_zimage_pipeline()
    extra = {}
    if init_image is not None:
        from diffusers import ZImageImg2ImgPipeline

        pipe = ZImageImg2ImgPipeline(**pipe.components)
        extra = {"image": init_image, "strength": strength}
    image = pipe(
        prompt=prompt,
        height=h,
        width=w,
        num_inference_steps=max(2, steps + 1),
        guidance_scale=0.0,
        generator=torch.Generator(device="cpu").manual_seed(seed),
        **extra,
    ).images[0]
    return image, "Z-Image-Turbo (qint8 MPS)"


def cockpit_wall_for(source_image_url: str) -> Image.Image | None:
    if not source_image_url.startswith("/outputs/"):
        return None
    wall = OUT / f"{Path(source_image_url[len('/outputs/'):]).stem}.cockpit.png"
    if not wall.is_file():
        return None
    with Image.open(wall) as img:
        return img.convert("RGB")


def generate_2d_image(body: dict) -> dict:
    prompt = str(body.get("prompt", "")).strip()[:2000]
    if not prompt:
        raise ValueError("Write a prompt first.")
    material_regions = body.get("material_regions") if isinstance(body.get("material_regions"), dict) else {}
    rear_view = bool(body.get("rear_view", False))
    effective_prompt = apply_region_material_prompt(enforce_vehicle_anatomy_prompt(prompt, bool(body.get("anatomy_guard", True))), material_regions)
    w = int(body.get("width", 1024))
    h = int(body.get("height", 1024))
    if not (256 <= w <= 2048 and 256 <= h <= 2048 and w % 64 == 0 and h % 64 == 0):
        raise ValueError("Width and height must be multiples of 64 between 256 and 2048.")
    # Z-Image repeats the concept view instead of drawing the other angles once panels reach 1024 px
    panel = min(h, 640)
    steps = max(1, min(int(body.get("steps", 6)), 30))
    raw_seed = body.get("seed")
    seed = int(raw_seed) if str(raw_seed or "").strip().isdigit() else random.randint(0, 2**31 - 1)
    ship_skeleton = str(body.get("ship_skeleton") or "").strip()
    if ship_skeleton and ship_skeleton not in SKELETONS:
        raise ValueError(f"Unknown ship skeleton: {ship_skeleton}")
    is_ship = shows_a_ship(prompt, ship_skeleton)
    sheet_prompt = rear_view_sheet_prompt(apply_region_material_prompt(prompt, material_regions), is_ship)
    if ship_skeleton:
        # img2img only denoises strength x steps, so short turbo runs lose their detail pass
        steps = max(steps, 8)

    item_id = f"{time.strftime('%Y%m%d-%H%M%S')}-{seed}"
    filename = f"{item_id}.png"
    matid_name = f"{item_id}.matid.png"
    out_path = OUT / filename

    with GPU_LOCK:
        t0 = time.time()
        use_control = bool(ship_skeleton) and controlnet_ready()
        if not use_control:
            ensure_sd_server(control=False)
        init_image = render_skeleton(ship_skeleton, w, h, hull_tone_for(prompt)) if ship_skeleton and not use_control else None
        concept_control = skeleton_edges(render_skeleton(ship_skeleton, w, h)) if use_control else None
        image, engine_name = render_2d(effective_prompt, w, h, steps, seed, init_image, control=concept_control)
        image.save(out_path)
        extra_views = []
        if rear_view and engine_name != SD_ENGINE_LABEL:
            print("View sheet skipped: the locked sheet needs the sd.cpp engine")
        elif rear_view:
            try:
                sheet, views = render_view_sheet(image, sheet_prompt, panel, steps, seed, ship_skeleton, hull_tone_for(prompt), use_control, is_ship)
            except Exception as exc:
                print(f"View sheet failed, keeping the concept only: {exc}")
                traceback.print_exc()
            else:
                sheet.save(OUT / f"{item_id}.sheet.png")
                for view, ship in views.items():
                    ship.save(OUT / f"{item_id}.{view}.png")
                    extra_views.append(view)
        secs = round(time.time() - t0, 2)

    with Image.open(out_path) as gen_img:
        matid_img = generate_material_id_map(gen_img)
        if ship_skeleton:
            matid_img = mark_skeleton_spin(matid_img, skeleton_spin_mask(ship_skeleton, w, h))
        matid_img.save(OUT / matid_name)
        pbr_urls = save_2d_pbr_maps(item_id, gen_img, matid_img, material_regions=material_regions)

    if (decode_material_id_image(matid_img) == GLASS_MATID).any():
        with GPU_LOCK:
            wall, _ = render_2d(COCKPIT_WALL_PROMPT, 512, 512, 6, seed, None)
        wall.save(OUT / f"{item_id}.cockpit.png")
        pbr_urls["cockpit_url"] = f"/outputs/{item_id}.cockpit.png"
        secs = round(time.time() - t0, 2)

    meta = {
        "id": item_id,
        "mode": "controlnet" if use_control else "img2img" if ship_skeleton else "txt2img",
        "name": filename,
        "url": f"/outputs/{filename}",
        "image_url": f"/outputs/{filename}",
        "matid_url": f"/outputs/{matid_name}",
        **pbr_urls,
        "material_regions": material_regions,
        "ship_skeleton": ship_skeleton or None,
        "rear_url": f"/outputs/{item_id}.rear.png" if "rear" in extra_views else None,
        "side_url": f"/outputs/{item_id}.side.png" if "side" in extra_views else None,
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


MV_VIEW_KEYS = {"rear": "back", "side": "left"}


def resolve_view_image(source_image_url: str, view: str) -> Image.Image | None:
    if not source_image_url.startswith("/outputs/"):
        return None
    candidate = OUT / f"{Path(source_image_url[len('/outputs/'):]).stem}.{view}.png"
    if SAFE_NAME.match(candidate.name) and candidate.is_file():
        with Image.open(candidate) as img:
            return img.convert("RGB")
    return None


def resolve_material_id_2d(body: dict, source_image_url: str, item_id: str) -> tuple[np.ndarray | None, str | None]:
    matid_b64 = body.get("matid_base64")
    if matid_b64:
        if "," in matid_b64:
            matid_b64 = matid_b64.split(",", 1)[1]
        raw_bytes = base64.b64decode(matid_b64)
        pil_matid = Image.open(io.BytesIO(raw_bytes))
        matid_name = f"{item_id}.matid.png"
        pil_matid.save(OUT / matid_name)
        return decode_material_id_image(pil_matid), f"/outputs/{matid_name}"

    matid_url = str(body.get("matid_url", "")).strip()
    if matid_url.startswith("/outputs/"):
        fname = matid_url[len("/outputs/") :]
        if SAFE_NAME.match(fname) and (OUT / fname).is_file():
            with Image.open(OUT / fname) as m_img:
                return decode_material_id_image(m_img), matid_url

    if source_image_url.startswith("/outputs/"):
        fname = source_image_url[len("/outputs/") :]
        stem = fname[:-len(".source.png")] if fname.endswith(".source.png") else Path(fname).stem
        candidate = OUT / f"{stem}.matid.png"
        if SAFE_NAME.match(candidate.name) and candidate.is_file():
            with Image.open(candidate) as m_img:
                return decode_material_id_image(m_img), f"/outputs/{candidate.name}"

    return None, None


def project_concept_into_albedo(
    mesh: trimesh.Trimesh, albedo: Image.Image, rgba_path: Path, material_id_2d: np.ndarray | None = None
) -> tuple[Image.Image, np.ndarray | None, np.ndarray | None]:
    texture = np.asarray(albedo.convert("RGBA"), dtype=np.float32) / 255.0
    rgb = texture[:, :, :3]
    texel_mask, texel_pos, texel_nrm = rasterize_uv_gbuffer(mesh, *rgb.shape[:2])
    if not texel_mask.any():
        return albedo, None, None
    with Image.open(rgba_path) as concept:
        projected, photo_iou, photo_coverage, _, texel_matid, *_ = project_photo_onto_uv_pixels(
            mesh, texel_pos, texel_nrm, rgb[texel_mask], concept.convert("RGBA"), material_id_2d=material_id_2d
        )
    print(f"TRELLIS concept projection: iou {photo_iou:.3f}, coverage {photo_coverage:.3f}")
    if photo_coverage <= 0.0:
        return albedo, None, None
    rgb[texel_mask] = projected
    gap, nearest = distance_transform_edt(~texel_mask, return_indices=True)
    seam = (gap > 0) & (gap <= 4)
    rgb[seam] = rgb[nearest[0][seam], nearest[1][seam]]
    matid_uv = None
    if texel_matid is not None:
        matid_uv = np.zeros(texel_mask.shape, dtype=np.int32)
        matid_uv[texel_mask] = texel_matid
        matid_uv = matid_uv[nearest[0], nearest[1]]
    projected_albedo = Image.fromarray((texture * 255.0).round().astype(np.uint8)).convert(albedo.mode)
    mesh.visual.material.baseColorTexture = projected_albedo
    return projected_albedo, matid_uv, texel_mask


def source_ship_skeleton(source_image_url: str) -> str | None:
    if not source_image_url.startswith("/outputs/"):
        return None
    meta = OUT / f"{Path(source_image_url).stem}.json"
    try:
        skeleton = json.loads(meta.read_text()).get("ship_skeleton")
    except (OSError, ValueError):
        return None
    return skeleton if skeleton in SKELETONS else None


def generate_trellis2_mesh(
    rgba_path: Path, seed: int, target_faces: int, material_id_2d: np.ndarray | None = None, material_regions: dict | None = None,
    skeleton: str | None = None,
) -> tuple[trimesh.Trimesh, Image.Image]:
    if not TRELLIS_BIN.exists():
        raise RuntimeError(f"TRELLIS.2 is not installed at {TRELLIS_BIN}")
    with tempfile.TemporaryDirectory() as tmp:
        runner, guide = [str(TRELLIS_BIN)], []
        if skeleton:
            points = Path(tmp) / "skeleton.npy"
            mesh = skeleton_mesh(skeleton)
            np.save(points, mesh.voxelized(mesh.extents.max() / 120).fill().points)
            runner, guide = [str(TRELLIS_BIN.parent / "python"), str(ROOT / "ui" / "trellis_guided.py")], ["--skeleton-points", str(points)]
        for resolution in ("1024", "512"):
            base = Path(tmp) / f"trellis{resolution}"
            try:
                run = subprocess.run(
                    [*runner, str(rgba_path), "--seed", str(seed), "--output", str(base), "--pipeline-type", resolution, "--texture-size", "2048", *guide],
                    env=os.environ | {"BAKE_MAX_FACES": str(target_faces), "PYTORCH_ENABLE_MPS_FALLBACK": "1"},
                    capture_output=True,
                    text=True,
                    errors="replace",
                    timeout=TRELLIS_TIMEOUT,
                )
                break
            except subprocess.TimeoutExpired:
                print(f"TRELLIS.2 at {resolution} took longer than {TRELLIS_TIMEOUT} s", flush=True)
        else:
            raise RuntimeError(f"TRELLIS.2 took longer than {TRELLIS_TIMEOUT} s at both 1024 and 512; close other heavy apps and try again")
        glb = base.with_suffix(".glb")
        if run.returncode != 0 or not glb.exists():
            raise RuntimeError(f"TRELLIS.2 failed (exit {run.returncode}): {(run.stdout + run.stderr)[-800:]}")
        mesh = trimesh.load(glb, force="mesh")
        guided = "skeleton guidance applied" in run.stdout
    albedo = getattr(getattr(mesh.visual, "material", None), "baseColorTexture", None)
    if albedo is None:
        raise RuntimeError("TRELLIS.2 GLB has no baseColor texture")
    face_forward(mesh)
    if target_faces >= DETAILED_FACES:
        mesh.apply_transform(straightened(mesh))
    matid_uv = texel_mask = None
    try:
        albedo, matid_uv, texel_mask = project_concept_into_albedo(mesh, albedo, rgba_path, material_id_2d)
    except Exception as exc:
        print(f"TRELLIS concept projection skipped: {exc}")
    if matid_uv is not None:
        normal_img, _, emissive_img = synthesize_pbr_detail_maps(
            np.asarray(albedo.convert("RGB"), dtype=np.float32) / 255.0, valid_mask=texel_mask, matid_uv=matid_uv, material_regions=material_regions
        )
        mesh.visual.material.normalTexture = normal_img
        if emissive_img is not None:
            mesh.visual.material.emissiveTexture = emissive_img
            mesh.visual.material.emissiveFactor = [1.0, 1.0, 1.0]
    verts = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.faces, dtype=np.int32)
    welded_verts, welded_index = np.unique(np.round(verts, 5), axis=0, return_inverse=True)
    corners = faces.reshape(-1)
    shaded = trimesh.Trimesh(
        vertices=verts[corners],
        faces=np.arange(len(corners), dtype=np.int32).reshape(-1, 3),
        vertex_normals=compute_creased_unwelded_normals(welded_verts, welded_index.reshape(-1)[faces], crease_angle_deg=38.0),
        process=False,
    )
    shaded.visual = trimesh.visual.TextureVisuals(uv=np.asarray(mesh.visual.uv)[corners], material=mesh.visual.material)
    glass_soft = glass_texel_mask(matid_uv)
    glass = None if glass_soft is None else glass_part(np.asarray(shaded.visual.uv), shaded.faces, glass_soft, verts[corners])
    if glass is not None:
        try:
            shaded, glass = smooth_canopy_outline(shaded, glass)
        except Exception as exc:
            print(f"Canopy outline smoothing skipped: {exc}")
        shaded.metadata["glass_part"] = glass
    shaded.metadata["skeleton_guided"] = guided
    shaded.metadata["trellis_resolution"] = resolution
    return shaded, albedo


BLUEPRINT_NOSE_UP_TO_SHIP = np.array([[-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]])


def largest_view_crop(image: Image.Image) -> Image.Image:
    rgb_image = Image.alpha_composite(Image.new("RGBA", image.size, "white"), image.convert("RGBA")).convert("RGB")
    rgb = np.asarray(rgb_image)
    ink = rgb.min(axis=2) < 200
    thick_ink = binary_opening(ink, iterations=max(1, rgb.shape[1] // 400))
    if thick_ink.sum() < 0.2 * ink.sum():
        thick_ink = ink
    labels, count = label(binary_fill_holes(binary_closing(thick_ink, iterations=max(2, rgb.shape[1] // 250))))
    if count == 0:
        return rgb_image
    biggest = 1 + int(np.argmax(np.bincount(labels.ravel())[1:]))
    box = find_objects(labels)[biggest - 1]
    crop = rgb_image.crop((box[1].start, box[0].start, box[1].stop, box[0].stop))
    side = max(crop.size)
    pad = side // 10
    square = Image.new("RGB", (side + 2 * pad, side + 2 * pad), "white")
    square.paste(crop, (pad + (side - crop.width) // 2, pad + (side - crop.height) // 2))
    return square


def nose_up(top_rgba: Image.Image) -> Image.Image:
    # shortcut: only drawings wider than tall are turned, by symmetry and the heavier stern, so a ship wider than long, nose-down or with a heavy bow can face wrong; add a flip button if one shows up
    solid = np.asarray(top_rgba.getchannel("A")) > 128
    if not solid.any():
        return top_rgba
    rows, cols = np.where(solid)
    shape = solid[rows.min() : rows.max() + 1, cols.min() : cols.max() + 1]

    def mirrored(other: np.ndarray) -> float:
        return (shape & other).sum() / (shape | other).sum()

    if shape.shape[1] <= shape.shape[0] or mirrored(shape[::-1]) < mirrored(shape[:, ::-1]) + 0.05:
        return top_rgba
    stern_left = cols.mean() < (cols.min() + cols.max()) / 2
    return top_rgba.transpose(Image.Transpose.ROTATE_90 if stern_left else Image.Transpose.ROTATE_270)


def top_and_plain_belly(rgba: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    solid = rgba[:, :, 3] > 128
    if not solid.any():
        raise ValueError("No drawing found in the top view.")
    _, (iy, ix) = distance_transform_edt(~binary_erosion(solid, iterations=2), return_indices=True)
    top = rgba[:, :, :3][iy, ix]
    soft = rgba.shape[1] / 25
    return top, (gaussian_filter(top.astype(np.float32), (soft, soft, 0)) * 0.7).astype(np.uint8)


def top_view_texture(mesh: trimesh.Trimesh, top_rgba: Image.Image) -> tuple[trimesh.Trimesh, Image.Image]:
    drawing = top_rgba.convert("RGBA")
    drawing.thumbnail((2048, 2048))
    rgba = np.asarray(drawing)
    albedo = Image.fromarray(np.hstack(top_and_plain_belly(rgba)))
    ys, xs = np.where(rgba[:, :, 3] > 128)
    x, z = mesh.vertices[:, 0], mesh.vertices[:, 2]
    cols = xs.max() + 0.5 - (x - x.min()) / max(np.ptp(x), 1e-6) * (xs.max() - xs.min())
    rows = ys.min() + 0.5 + (z.max() - z) / max(np.ptp(z), 1e-6) * (ys.max() - ys.min())
    under = mesh.face_normals[:, 1] < -0.3
    corners, index = np.unique(mesh.faces + len(x) * under[:, None], return_inverse=True)
    source = corners % len(x)
    uv = np.c_[(cols[source] / rgba.shape[1] + (corners >= len(x))) / 2, 1.0 - rows[source] / rgba.shape[0]]
    painted = trimesh.Trimesh(mesh.vertices[source], index.reshape(-1, 3), vertex_normals=mesh.vertex_normals[source], process=False)
    painted.visual = trimesh.visual.TextureVisuals(
        uv=uv, material=trimesh.visual.material.PBRMaterial(baseColorTexture=albedo, metallicFactor=0.3, roughnessFactor=0.6)
    )
    return painted, albedo


DETAILED_FACES = 30_000


def studio_parts(mesh: trimesh.Trimesh) -> trimesh.Scene:
    parts = ship_parts_for_glb(mesh)
    parts = parts if isinstance(parts, trimesh.Scene) else trimesh.Scene(parts)
    try:
        add_studio_engine_anchors(parts)
    except Exception as exc:
        print(f"Engine anchors skipped: {exc}")
    return parts


def refit_large_ship(parts: trimesh.Scene, seed: int, raw_path: Path, build_hull: bool = False) -> tuple[trimesh.Scene, str]:
    refitted, note = None, " + refit"
    if build_hull:
        try:
            refitted, note = build_ship(parts, seed), " + hull built in code" + " (small canopy left out)" * ("glass" in parts.geometry)
        except Exception as exc:
            print(f"Hull not built in code: {exc}", flush=True)
            note += f" (hull not built in code: {exc})"
    if refitted is None:
        try:
            refitted = refit_ship(parts, seed)
        except Exception as exc:
            print(f"Surface rebuild skipped: {exc}", flush=True)
            return parts, f" (surface rebuild skipped: {exc})"
    parts.export(str(raw_path), file_type="glb")
    return refitted, note


class ObjMaterial(trimesh.visual.material.SimpleMaterial):
    def to_obj(self, name: str | None = None) -> tuple[dict, str]:
        files, name = super().to_obj(name)
        glow = " ".join(f"{c:.4f}" for c in self.kwargs["glow"])
        files[f"{name}.mtl"] += f"\nKe {glow}\nd {self.diffuse[3] / 255:.4f}".encode()
        return files, name


def with_obj_material(part: trimesh.Trimesh, name: str) -> trimesh.Trimesh:
    pbr, colours = part.visual.material, part.visual.vertex_attributes.get("color")
    image = pbr.baseColorTexture and pbr.baseColorTexture.convert("RGB")
    diffuse = np.array([255] * 4 if pbr.baseColorFactor is None else pbr.baseColorFactor, np.uint8)
    glow = np.zeros(3) if pbr.emissiveFactor is None or pbr.emissiveTexture else np.array(pbr.emissiveFactor)
    if glow.any() and image is None:
        diffuse[:3] = (glow * 255).round()
    uv = part.visual.uv
    if colours is not None:
        corners = colours[part.faces][..., :3] / 255
        brightest = np.take_along_axis(corners, corners.sum(axis=2).argmax(axis=1)[:, None, None], axis=1)[:, 0]
        shade = corners.sum(axis=2) / np.maximum(brightest.sum(axis=1), 1e-6)[:, None]
        paints, row = np.unique(brightest, axis=0, return_inverse=True)
        ramp = np.linspace(0, 1, 128)[None, :, None] * paints[:, None]
        image = Image.fromarray((ramp ** (1 / 2.2) * 255).round().astype(np.uint8))
        across = (shade * 127 + 0.5) / 128
        down = np.repeat(1 - (row.reshape(-1, 1) + 0.5) / len(paints), 3, axis=1)
        rows, first, index = np.unique(np.stack([part.faces, across, down], axis=2).reshape(-1, 3), axis=0, return_index=True, return_inverse=True)
        source = part.faces.reshape(-1)[first]
        part = trimesh.Trimesh(part.vertices[source], index.reshape(-1, 3), vertex_normals=part.vertex_normals[source], process=False)
        uv = rows[:, 1:]
    part.visual = trimesh.visual.TextureVisuals(uv=uv, material=ObjMaterial(image=image, diffuse=diffuse, ambient=[0, 0, 0], specular=[0, 0, 0], name=name, glow=glow))
    return part


def obj_zip(glb: Path) -> bytes:
    scene = trimesh.load(glb, process=False, force="scene")
    for name, part in scene.geometry.items():
        scene.geometry[name] = with_obj_material(part, f"{glb.stem}_{name}")
    text, files = export_obj(scene, include_normals=True, return_texture=True, mtl_name=f"{glb.stem}.mtl")
    packed = io.BytesIO()
    with zipfile.ZipFile(packed, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for name, data in {f"{glb.stem}.obj": text, **files}.items():
            archive.writestr(name, data)
    return packed.getvalue()


def generate_3d_mesh(body: dict) -> dict:
    steps = max(1, min(int(body.get("steps", 5)), 30))
    octree_resolution = max(128, min(int(body.get("octree_resolution", 256)), 384))
    target_faces = max(500, min(int(body.get("target_faces", 6000)), 60000))
    remove_bg = bool(body.get("remove_bg", True))
    raw_seed = body.get("seed")
    seed = int(raw_seed) if str(raw_seed or "").strip().isdigit() else random.randint(0, 2**31 - 1)
    prompt = str(body.get("prompt", "")).strip()[:2000]
    mode = str(body.get("mode", "img23d"))
    engine_3d = str(body.get("engine_3d", DEFAULT_ENGINE_3D)).strip()
    if engine_3d == "blueprint_mv" and mode != "img23d":
        raise ValueError("The blueprint engine needs an uploaded sheet or top view (Image → 3D).")
    if engine_3d not in ("hunyuan_sf3d", "hunyuan2_sf3d", "sf3d", "hunyuan_pbr", "trellis2", "blueprint_mv"):
        engine_3d = DEFAULT_ENGINE_3D
    hy_variant = "v2" if engine_3d == "hunyuan2_sf3d" else "mini"
    material_regions = body.get("material_regions") if isinstance(body.get("material_regions"), dict) else {}

    item_id = f"{time.strftime('%Y%m%d-%H%M%S')}-{seed}"
    pil_image, source_image_url = resolve_input_image(body, item_id)
    source_name = Path(source_image_url).stem
    if prompt == source_name:
        prompt = ""
    may_be_a_ship = not prompt or shows_a_ship(prompt, source_ship_skeleton(source_image_url) or "")
    if not may_be_a_ship:
        print("Hull plating left off: the prompt does not name a ship")
        material_regions = material_regions | {"plating": False}
    if engine_3d == "blueprint_mv":
        pil_image = largest_view_crop(pil_image)
    material_id_2d, matid_url = resolve_material_id_2d(body, source_image_url, item_id) if engine_3d != "blueprint_mv" else (None, None)
    use_views = engine_3d not in ("sf3d", "trellis2", "blueprint_mv") and bool(body.get("rear_view", False))
    view_images = {view: resolve_view_image(source_image_url, view) for view in MV_VIEW_KEYS} if use_views else {}
    view_rgbas: dict[str, Image.Image] = {}

    rgba_name = f"{item_id}.rgba.png"
    tex_name = f"{item_id}.texture.png"
    glb_name = f"{item_id}.glb"
    obj_name = f"{item_id}.obj"

    with GPU_LOCK:
        t0 = time.time()
        try:
            if remove_bg or engine_3d == "blueprint_mv":
                if pil_image.mode == "RGBA" and np.asarray(pil_image.getchannel("A")).min() < 250:
                    rgba_image = pil_image
                else:
                    remover = get_background_remover()
                    rgba_image = remover(pil_image.convert("RGB"))
                    if rgba_image.mode != "RGBA":
                        rgba_image = rgba_image.convert("RGBA")
                    del remover
            else:
                rgba_image = pil_image.convert("RGBA")

            if engine_3d == "blueprint_mv":
                rgba_image = nose_up(rgba_image)
            rgba_image.save(OUT / rgba_name)
            for view, view_image in view_images.items():
                if view_image is None:
                    continue
                view_rgba = (get_background_remover()(view_image) if remove_bg else view_image).convert("RGBA")
                if int(np.asarray(view_rgba.getchannel("A")).max()) > 20:
                    view_rgba.save(OUT / f"{item_id}.{view}.rgba.png")
                    view_rgbas[view] = view_rgba
            if view_rgbas:
                hy_variant = "mv"
                steps = max(steps, 30)
            if material_id_2d is None and engine_3d != "blueprint_mv":
                auto_matid = generate_material_id_map(rgba_image)
                auto_matid_name = f"{item_id}.matid.png"
                auto_matid.save(OUT / auto_matid_name)
                material_id_2d = decode_material_id_image(auto_matid)
                matid_url = f"/outputs/{auto_matid_name}"
            unload_models(hunyuan=False, sf3d=False, rembg=True, zimage=True)

            if engine_3d == "sf3d":
                out_mesh, albedo_image = generate_sf3d_mesh_and_texture(
                    rgba_image,
                    target_faces=target_faces,
                    bake_resolution=1024,
                    material_id_2d=material_id_2d,
                    material_regions=material_regions,
                )
                stand_level(out_mesh)
                engine_label = "SF3D (Stable Fast 3D 3.75G)"
            elif engine_3d == "blueprint_mv":
                top = prepare_square_rgba(rgba_image, target_size=1024)
                belly = Image.fromarray(np.dstack([top_and_plain_belly(np.asarray(top))[1], np.asarray(top.getchannel("A"))]))
                for dtype in (None, torch.float32):
                    pipeline = get_hunyuan_pipeline(dtype=dtype, variant_key="mv")
                    try:
                        mesh = pipeline(
                            image={"front": top, "back": ImageOps.mirror(belly)},
                            num_inference_steps=30,
                            octree_resolution=octree_resolution,
                            num_chunks=20000,
                            mc_algo="mc",
                            generator=torch.Generator(device="cpu").manual_seed(seed),
                            output_type="trimesh",
                        )[0]
                        break
                    except Exception:
                        if dtype is not None:
                            raise
                del pipeline
                unload_models(hunyuan=True, sf3d=False, rembg=False, zimage=False)
                mesh = clean_trimesh(mesh)
                dec_vertices, dec_faces = simplify_mesh(np.asarray(mesh.vertices), np.asarray(mesh.faces), target_faces)
                ship = (dec_vertices - 0.5 * (dec_vertices.min(axis=0) + dec_vertices.max(axis=0))) @ BLUEPRINT_NOSE_UP_TO_SHIP.T
                ship *= 3.6 / max(float(np.ptp(ship, axis=0).max()), 1e-6)
                out_mesh = trimesh.Trimesh(vertices=ship, faces=dec_faces, process=True)
                out_mesh.fix_normals()
                out_mesh, albedo_image = top_view_texture(out_mesh, rgba_image)
                engine_label = "Hunyuan3D-2mv (blueprint top view) + top projection"
            elif engine_3d == "trellis2":
                unload_models(hunyuan=True, sf3d=True, rembg=False, zimage=False)
                guide = source_ship_skeleton(source_image_url) if body.get("skeleton_guide") else None
                out_mesh, albedo_image = generate_trellis2_mesh(OUT / rgba_name, seed, target_faces, material_id_2d, material_regions, guide)
                engine_label = f"TRELLIS.2-4B ({out_mesh.metadata.get('trellis_resolution', '1024')}, PBR 2K{', ' + guide + ' guide' if out_mesh.metadata.get('skeleton_guided') else ''})"
            else:
                mv_label = f"Hunyuan3D-2mv (front + {' + '.join(view_rgbas)})"
                hunyuan_rgba = prepare_square_rgba(rgba_image, target_size=1024)
                if view_rgbas:
                    hunyuan_rgba = {"front": hunyuan_rgba} | {
                        MV_VIEW_KEYS[view]: prepare_square_rgba(rgba, target_size=1024) for view, rgba in view_rgbas.items()
                    }
                pipeline = get_hunyuan_pipeline(variant_key=hy_variant)
                try:
                    mesh = pipeline(
                        image=hunyuan_rgba,
                        num_inference_steps=steps,
                        octree_resolution=octree_resolution,
                        num_chunks=20000,
                        mc_algo="mc",
                        generator=torch.Generator(device="cpu").manual_seed(seed),
                        output_type="trimesh",
                    )[0]
                except Exception:
                    pipeline = get_hunyuan_pipeline(dtype=torch.float32, variant_key=hy_variant)
                    mesh = pipeline(
                        image=hunyuan_rgba,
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
                del pipeline, mesh
                dec_vertices, dec_faces = simplify_mesh(vertices, faces, target_faces)
                dec_min = dec_vertices.min(axis=0)
                dec_max = dec_vertices.max(axis=0)
                dec_center = (dec_min + dec_max) * 0.5
                dec_max_extent = float((dec_max - dec_min).max())
                dec_scale = (3.6 / dec_max_extent) if dec_max_extent > 0 else 1.0
                normalized = (dec_vertices - dec_center) * dec_scale
                hp_normalized = (vertices - dec_center) * dec_scale

                out_mesh = trimesh.Trimesh(vertices=normalized, faces=dec_faces, process=True)
                out_mesh.fix_normals()
                if len(out_mesh.faces) > 0:
                    radial_dots = np.sum(out_mesh.face_normals * (out_mesh.triangles_center - out_mesh.centroid), axis=1)
                    if float(radial_dots.mean()) < 0:
                        out_mesh.invert()

                unload_models(hunyuan=True, sf3d=False, rembg=False, zimage=False)

                if use_views or engine_3d in ("hunyuan_sf3d", "hunyuan2_sf3d"):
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
                        bake_resolution=2048,
                        undo_yaw_steps=yaw_steps,
                        ref_mesh_verts=ref_verts,
                        ref_mesh_faces=ref_faces,
                        export_gltf_verts=hy_gltf_verts,
                        source_rgba=rgba_image,
                        material_id_2d=material_id_2d,
                        material_regions=material_regions,
                        highpoly_gltf_verts=hp_normalized,
                        highpoly_faces=faces,
                        rear_rgba=view_rgbas.get("rear"),
                        side_rgba=view_rgbas.get("side"),
                    )
                    del scene_codes, global_dict, ref_mesh, sf3d_model
                    engine_label = (
                        f"{mv_label} + SF3D AI Paint"
                        if hy_variant == "mv"
                        else "Hunyuan3D-2 Pro (2.6B) + SF3D 2K PBR"
                        if engine_3d == "hunyuan2_sf3d"
                        else "Hunyuan3D-2mini + SF3D AI Paint"
                    )
                else:
                    out_mesh, albedo_image = apply_baked_texture(out_mesh, rgba_image)
                    engine_label = "Hunyuan3D-2mini + Sci-Fi Atlas"

            albedo_image.save(OUT / tex_name)
            spin_status = out_mesh.metadata.pop("spin_status", None)
            texture_stats = out_mesh.metadata.pop("texture_stats", None)
            out_mesh.metadata["cockpit_wall"] = cockpit_wall_for(source_image_url)
            rebuilds, as_generated = body.get("refit", True) and target_faces >= DETAILED_FACES, out_mesh
            if rebuilds and not may_be_a_ship:
                engine_label += " (surface rebuild skipped: the prompt does not name a ship)"
                rebuilds = False
            keeps_cockpit = rebuilds and engine_3d == "trellis2" and shows_a_grey_canopy(rgba_image)
            if keeps_cockpit:
                engine_label += " (surface rebuild skipped: ships with a cockpit canopy keep their generated surface)"
                rebuilds = False
            if rebuilds:
                try:
                    out_mesh = out_mesh.copy(include_cache=True) if engine_3d == "trellis2" else line_up(out_mesh, engine_3d == "blueprint_mv")
                except Exception as exc:
                    print(f"Surface rebuild skipped, the ship could not be lined up: {exc}")
                    rebuilds = False
            if (rebuilds or keeps_cockpit) and glass_is_a_shadow(out_mesh):
                del out_mesh.metadata["glass_part"]
                print("Glass off the centreline taken as a shaded hull side")
            parts = studio_parts(out_mesh)
            if rebuilds:
                parts, refit_note = refit_large_ship(parts, seed, OUT / f"{item_id}.raw.glb", bool(body.get("build_hull", False)))
                engine_label += refit_note
            refitted = "fittings_0" in parts.geometry
            if rebuilds and not refitted:
                out_mesh = as_generated
                parts = studio_parts(out_mesh)
            parts.export(str(OUT / glb_name), file_type="glb", extension_webp=refitted)
            shown = list(parts.geometry.values()) if refitted else [out_mesh]
            secs = round(time.time() - t0, 2)
        finally:
            unload_models(hunyuan=True, sf3d=True, rembg=True, zimage=False)

    meta = {
        "id": item_id,
        "mode": mode,
        "name": glb_name,
        "prompt": prompt,
        "title": prompt or source_name,
        "source_image_url": source_image_url,
        "rgba_image_url": f"/outputs/{rgba_name}",
        "rear_rgba_url": f"/outputs/{item_id}.rear.rgba.png" if "rear" in view_rgbas else None,
        "side_rgba_url": f"/outputs/{item_id}.side.rgba.png" if "side" in view_rgbas else None,
        "matid_url": matid_url,
        "material_regions": material_regions,
        "spin": spin_status,
        "texture_stats": texture_stats,
        "texture_url": f"/outputs/{tex_name}",
        "glb_url": f"/outputs/{glb_name}",
        "obj_url": f"/outputs/{obj_name}",
        "vertices": sum(len(m.vertices) for m in shown),
        "faces": sum(len(m.faces) for m in shown),
        "extents": [round(float(x), 3) for x in (parts if refitted else out_mesh).extents],
        "steps": None if engine_3d == "trellis2" else 30 if engine_3d == "blueprint_mv" else steps,
        "octree_resolution": None if engine_3d == "trellis2" else octree_resolution,
        "target_faces": target_faces,
        "seed": seed,
        "seconds": secs,
        "engine_3d": engine_3d,
        "engine": engine_label,
        "created_at": time.time(),
    }
    (OUT / f"{item_id}.json").write_text(json.dumps(meta, indent=2))
    return meta


CODE_MODELS = {
    "probe": ("Espionage Probe", build_probe, {"reach": (float, 0.5, 1.5)}),
    "satellite": ("Solar Satellite", build_satellite, {"panels": (int, 1, 6)}),
    "turret": ("Plasma Turret", build_defence_turret, RECIPE),
    "warship": ("Warship", build_warship, WARSHIP_RECIPE),
    "building": ("Building", build_building, BUILDING_RECIPE),
}


def code_option(name: str, rule, raw):
    if rule == "colour":
        if not re.fullmatch(r"#[0-9a-fA-F]{6}", str(raw)):
            raise ValueError(f"{name} colour must look like #961e1a.")
        return raw
    kind, least, most = rule
    try:
        value = kind(raw)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{name} must be a number.") from None
    if not least <= value <= most:
        raise ValueError(f"{name} must be between {least} and {most}.")
    return value


def colour_bytes(colour: str) -> tuple[int, ...]:
    return tuple(bytes.fromhex(colour[1:]))


def read_code_recipe(body: dict) -> dict:
    prompt = str(body.get("prompt") or "").strip()
    at = turret_at(prompt)
    building = building_named(prompt, lambda phrase: turret_at(phrase) is not None or shows_a_ship(phrase)) is not None
    ship = not building and shows_a_ship(prompt[:at])
    if prompt and at is None and not ship and not building:
        raise ValueError(f"Only turrets, wedge-shaped warships and these buildings can be rebuilt in code so far: {', '.join(BUILDINGS)}. This prompt describes none of them.")
    image, _ = resolve_input_image({"source_url": body.get("source_url")}, "")
    with image:
        model, read = ("building", read_building) if building else ("warship", read_warship) if ship or not prompt else ("turret", read_turret)
        try:
            recipe, guessed, limited = read(image, prompt)
        except ValueError:
            if ship or building:
                raise
            model, (recipe, guessed, limited) = "turret", read_turret(image, prompt)
    return {"model": model, "options": recipe, "guessed": guessed, "limited": limited, "unnamed": not prompt}


def build_code_model(body: dict) -> dict:
    model = str(body.get("model", ""))
    if model not in CODE_MODELS:
        raise ValueError(f"Unknown code-built model: {model}")
    title, build, rules = CODE_MODELS[model]
    options = {name: code_option(name, rule, body[name]) for name, rule in {"paint": "colour", **rules}.items() if name in body}
    raw_seed = str(body.get("seed") or "").strip()
    seed = int(raw_seed) if raw_seed.isdecimal() else random.randint(0, 2**31 - 1)
    with GPU_LOCK:
        started = time.time()
        item_id = f"{time.strftime('%Y%m%d-%H%M%S')}-{model}-{seed}"
        scene = build(seed, **{name: colour_bytes(value) if isinstance(value, str) else value for name, value in options.items()})
        scene.export(str(OUT / f"{item_id}.glb"), file_type="glb", extension_webp=True)
        seconds = round(time.time() - started, 2)
    meta = {
        "id": item_id,
        "mode": "code",
        "name": f"{item_id}.glb",
        "title": title,
        "glb_url": f"/outputs/{item_id}.glb",
        "vertices": sum(len(g.vertices) for g in scene.geometry.values()),
        "faces": sum(len(g.faces) for g in scene.geometry.values()),
        "extents": [round(float(x), 3) for x in scene.extents],
        "seed": seed,
        "code": {"model": model, **options},
        "seconds": seconds,
        "engine": "Built in code",
        "created_at": time.time(),
    }
    (OUT / f"{item_id}.json").write_text(json.dumps(meta, indent=2))
    return meta


def built_in_code(glb_name: str) -> bool:
    try:
        return json.loads((OUT / glb_name).with_suffix(".json").read_text()).get("mode") == "code"
    except (OSError, ValueError):
        return False


def generate_text_to_3d(body: dict) -> dict:
    prompt = str(body.get("prompt", "")).strip()[:2000]
    if not prompt:
        raise ValueError("Write a prompt first.")
    if str(body.get("engine_3d", "")).strip() == "blueprint_mv":
        raise ValueError("The blueprint engine needs an uploaded sheet or top view (Image → 3D).")
    auto_isolate = bool(body.get("auto_isolate_prompt", True))
    material_regions = body.get("material_regions") if isinstance(body.get("material_regions"), dict) else {}
    concept_prompt = prompt
    rear_view = bool(body.get("rear_view", False))
    if auto_isolate and "white background" not in prompt.lower():
        concept_prompt = (
            f"{prompt}, isolated centered 3D asset on solid plain white studio background, "
            "isometric 3/4 view, sharp edges, no ground shadows"
        )
    if auto_isolate:
        # baked highlights end up in the albedo texture after projection
        concept_prompt += ", flat even diffuse lighting, no specular highlights, no reflections, matte unlit albedo colors"

    img_meta = generate_2d_image(
        {
            "prompt": concept_prompt,
            "width": int(body.get("width_2d", 1024)),
            "height": int(body.get("height_2d", 1024)),
            "steps": int(body.get("steps_2d", 6)),
            "seed": body.get("seed"),
            "anatomy_guard": body.get("anatomy_guard", True),
            "material_regions": material_regions,
            "ship_skeleton": body.get("ship_skeleton"),
            "rear_view": rear_view,
        }
    )

    mesh_meta = generate_3d_mesh(
        {
            "mode": "txt23d",
            "prompt": prompt,
            "source_url": img_meta["url"],
            "matid_url": img_meta.get("matid_url"),
            "material_regions": material_regions,
            "steps": int(body.get("steps_3d", body.get("steps", 5))),
            "octree_resolution": int(body.get("octree_resolution", 256)),
            "target_faces": int(body.get("target_faces", 6000)),
            "engine_3d": str(body.get("engine_3d", DEFAULT_ENGINE_3D)),
            "rear_view": rear_view,
            "seed": img_meta["seed"],
            "remove_bg": True,
            "skeleton_guide": body.get("skeleton_guide", False),
            "refit": body.get("refit", True),
            "build_hull": body.get("build_hull", False),
        }
    )
    mesh_meta["seconds_2d"] = img_meta["seconds"]
    mesh_meta["seconds_total"] = round(img_meta["seconds"] + mesh_meta["seconds"], 2)
    (OUT / f"{mesh_meta['id']}.json").write_text(json.dumps(mesh_meta, indent=2))
    return mesh_meta


def rear_nozzles(scene: trimesh.Scene, grid: int = 240, samples: int = 1_000_000) -> list[tuple[float, float, float, float]]:
    # nozzles are the round rims on the tail face (-Z), found as Hough circles on its depth map and returned as (x, y, z, radius)
    # shortcut: only mirror pairs and one centre nozzle count, so a deliberately asymmetric engine layout falls back to the face clusters
    from skimage.feature import canny
    from skimage.transform import hough_circle, hough_circle_peaks

    parts = [scene.geometry[name].copy().apply_transform(matrix) for node in scene.graph.nodes_geometry for matrix, name in [scene.graph[node]] if not str(node).startswith(("glass", "cockpit"))]
    mesh = trimesh.util.concatenate([p for p in parts if isinstance(p, trimesh.Trimesh) and len(p.faces)])
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) < 8:
        return []
    facing = mesh.face_normals[:, 2] < -0.2
    if int(facing.sum()) < 4:
        return []
    pts, _ = trimesh.sample.sample_surface(mesh.submesh([np.flatnonzero(facing)], append=True), samples, seed=0)
    lo, hi = mesh.bounds
    length = float(hi[2] - lo[2])
    width = float(max(hi[0] - lo[0], hi[1] - lo[1]))
    centre = 0.5 * (lo + hi)
    rear = (mesh.triangles_center[:, 2] < lo[2] + 0.25 * length) & (mesh.face_normals[:, 2] < -0.3)
    if int(rear.sum()) >= 3:
        rear &= faces_in_thick_rear_parts(mesh, rear, lo, width)
    body = mesh.vertices[mesh.faces[rear]].reshape(-1, 3)
    body_extent = float(np.ptp(body[:, :2], axis=0).max()) if int(rear.sum()) >= 3 else 0.0
    # shortcut: 0.1 x length sits between a failing tail stub (0.039) and the thinnest good fixture (0.14), revisit if thin wide-wing fighters lose their nozzles
    if body_extent >= 0.1 * length:
        width = 1.2 * body_extent
        centre = np.r_[0.5 * (body.min(axis=0) + body.max(axis=0))[:2], centre[2]]
    px = width / (grid - 1)
    ix = np.round((pts[:, 0] - centre[0]) / px + grid / 2).astype(int)
    iy = np.round((centre[1] - pts[:, 1]) / px + grid / 2).astype(int)
    framed = (ix >= 0) & (ix < grid) & (iy >= 0) & (iy < grid)
    pts, ix, iy = pts[framed], ix[framed], iy[framed]
    key = iy * grid + ix
    order = np.lexsort((pts[:, 2], key))
    nearest = order[np.r_[True, key[order][1:] != key[order][:-1]]]
    depth = np.full(grid * grid, hi[2])
    depth[key[nearest]] = pts[nearest, 2]
    depth = depth.reshape(grid, grid)
    seen = np.zeros(grid * grid, dtype=bool)
    seen[key[nearest]] = True
    seen = seen.reshape(grid, grid)
    gaps = distance_transform_edt(~seen, return_distances=False, return_indices=True)
    depth = np.where(binary_fill_holes(binary_closing(seen, iterations=2)), depth[gaps[0], gaps[1]], hi[2])
    near = depth < lo[2] + 0.2 * length
    edges = canny(depth, sigma=1.5, low_threshold=0.002 * length, high_threshold=0.006 * length) & near
    if int(edges.sum()) < 16:
        return []
    radii = np.arange(int(0.03 * grid), int(0.45 * grid))
    votes = hough_circle(edges, radii)
    gap = int(0.06 * grid)
    strength, xs, ys, rs = hough_circle_peaks(votes, radii, min_xdistance=gap, min_ydistance=gap, total_num_peaks=8)
    keep = strength >= max(0.35, 0.75 * float(strength.max(initial=0)))
    rows, cols = np.mgrid[0:grid, 0:grid]
    found = []
    for x, y, r in zip(xs[keep], ys[keep], rs[keep]):
        rim = near & ((rows - y) ** 2 + (cols - x) ** 2 <= r * r)
        if rim.any():
            found.append(((x - grid / 2) * px + centre[0], centre[1] - (y - grid / 2) * px, float(depth[rim].min()), float(r) * px))
    tol = 0.06 * width
    paired: list[tuple[float, float, float, float]] = []
    for f in found:
        if f in paired or abs(f[0] - centre[0]) < tol:
            continue
        mate = next((g for g in found if g is not f and g not in paired and abs((f[0] - centre[0]) + (g[0] - centre[0])) < tol and abs(f[1] - g[1]) < tol), None)
        if mate is not None:
            paired += [f, mate]
    centred = [f for f in found if abs(f[0] - centre[0]) < tol][:1]
    return paired + centred


def camera_tilt(mesh: trimesh.Trimesh) -> float:
    # shortcut: the largest flat surface facing up and forward is taken as level, so a steep roof, pyramid or ridged hull can come out leaning; add an off switch if one shows up
    outward = np.sum(mesh.face_normals * (mesh.triangles_center - mesh.centroid), axis=1).mean()
    normals = mesh.face_normals * (1 if outward >= 0 else -1)
    angles = np.radians(np.arange(66))
    ups = np.stack([np.zeros(66), np.cos(angles), -np.sin(angles)], axis=1)
    level = np.exp((normals @ ups.T - 1) / (1 - np.cos(np.radians(12)))).T @ mesh.area_faces / mesh.area
    best = int(level.argmax())
    return float(angles[best]) if level[best] > max(2 * level[0], 0.03) else 0.0


def face_forward(mesh: trimesh.Trimesh) -> np.ndarray:
    turn = trimesh.transformations.rotation_matrix(diagonal_yaw(mesh), [0, 1, 0])
    mesh.apply_transform(turn)
    lo, hi = mesh.bounds
    scale = 3.6 / max(float((hi - lo).max()), 1e-6)
    fit = trimesh.transformations.scale_and_translate(scale, -(lo + hi) * 0.5 * scale)
    mesh.apply_transform(fit)
    nose = orient_ship_nose_to_pos_z(trimesh.Scene(trimesh.Trimesh(mesh.vertices, mesh.faces, process=False)))
    if nose is None:
        return fit @ turn
    mesh.apply_transform(nose)
    return nose @ fit @ turn


def stand_level(mesh: trimesh.Trimesh) -> None:
    lean = trimesh.transformations.rotation_matrix(camera_tilt(mesh), [1, 0, 0])
    mesh.apply_transform(lean)
    move_spin(mesh, face_forward(mesh) @ lean)


def line_up(mesh: trimesh.Trimesh, nose_known: bool) -> trimesh.Trimesh:
    turned = mesh.copy(include_cache=True)
    moved = np.eye(4) if nose_known else face_forward(turned)
    level = straightened(turned)
    if nose_known and level[2, 2] < 0:
        level = np.diag([-1.0, 1.0, -1.0, 1.0]) @ level
    turned.apply_transform(level)
    move_spin(turned, level @ moved)
    return turned


def move_spin(mesh: trimesh.Trimesh, moved: np.ndarray) -> None:
    if mesh.metadata.get("spin_part") is not None:
        faces, frame = mesh.metadata["spin_part"]
        placed = moved @ frame
        placed[:3, :3] /= np.linalg.norm(placed[:3, :3], axis=0)
        mesh.metadata["spin_part"] = faces, placed


def orient_ship_nose_to_pos_z(scene: trimesh.Scene) -> np.ndarray | None:
    # the game's ships fly along +Z with Y up; stored engine anchors, else the wider end of the long axis, pick the engine side
    # shortcut: boxy hulls with equal-width ends can come out reversed, add a manual flip if that shows up
    verts = np.asarray(scene.to_geometry().vertices, dtype=np.float64)
    if len(verts) < 8:
        return None
    yaw = -np.pi / 2 if ship_long_axis(verts) == 0 else 0.0
    rot = trimesh.transformations.rotation_matrix(yaw, [0, 1, 0])
    tail_at_pos_z = ship_tail_sign(trimesh.transform_points(verts, rot), 2) > 0
    flames = [(rot @ scene.graph[n][0])[:3, :3] @ [0.0, 0.0, -1.0] for n in scene.graph.nodes if str(n).startswith("engine_")]
    along = float(np.mean([f[2] / (np.linalg.norm(f) + 1e-12) for f in flames])) if flames else 0.0
    if abs(along) > 0.5:
        tail_at_pos_z = along > 0
    if tail_at_pos_z:
        rot = trimesh.transformations.rotation_matrix(np.pi, [0, 1, 0]) @ rot
    scene.apply_transform(rot)
    return rot


def ring_attachments(centroids: np.ndarray, normals: np.ndarray, ring: np.ndarray, center: np.ndarray, axis: np.ndarray, pad: float) -> np.ndarray:
    # hub and spokes turn with the ring: everything in the ring's slab outside the hull tube it spins around
    # shortcut: the tube radius is read from radial-facing faces near the ring, a hull that flares right at the ring keeps its flare static
    # shortcut: fins or wings level with the ring and outside the tube would turn with it
    rel = centroids - center
    height = rel @ axis
    radius = np.linalg.norm(rel - height[:, None] * axis, axis=1)
    r_lo, r_hi = np.percentile(radius[ring], [5, 95])
    h_lo, h_hi = height[ring].min() - pad, height[ring].max() + pad
    radial = np.abs((normals * axis).sum(axis=1)) < 0.5
    near = (np.abs(height - 0.5 * (h_lo + h_hi)) < r_lo) & (radius < 0.5 * r_lo) & radial & ~ring
    if not near.any():
        return np.zeros_like(ring)
    core = float(np.median(radius[near]))
    return (height >= h_lo) & (height <= h_hi) & (radius > 1.2 * core + pad) & (radius <= r_hi + pad)


def spin_part(vertices: np.ndarray, faces: np.ndarray, seed: np.ndarray, min_seed: int = 12) -> tuple[np.ndarray, np.ndarray] | None:
    # shortcut: the axis is the painted area's flattest direction, right for rings, tori and discs; long drums are rejected
    if int(seed.sum()) < min_seed:
        return None
    tri = vertices[faces]
    centroids = tri.mean(axis=1)
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    areas = 0.5 * np.linalg.norm(cross, axis=1) + 1e-12
    normals = cross / (2 * areas[:, None])
    pts, w = centroids[seed], areas[seed]
    mean = (pts * w[:, None]).sum(axis=0) / w.sum()
    spread, basis = np.linalg.eigh(((pts - mean) * w[:, None]).T @ (pts - mean))
    if spread[0] > 0.6 * spread[1]:
        return None
    axis = basis[:, 0] * np.sign(basis[np.argmax(np.abs(basis[:, 0])), 0])
    u = basis[:, 2]
    v = np.cross(axis, u)
    in_plane = np.stack([u, v], axis=1)
    pad = 0.02 * float(np.ptp(vertices, axis=0).max())

    def fit_circle(sel: np.ndarray) -> tuple[np.ndarray, float, float]:
        flat = (centroids[sel] - mean) @ in_plane
        (a, b, c), *_ = np.linalg.lstsq(np.c_[2 * flat, np.ones(len(flat))], (flat**2).sum(axis=1), rcond=None)
        r = float(np.sqrt(max(c + a * a + b * b, 1e-12)))
        rms = float(np.sqrt(np.mean((np.linalg.norm(flat - [a, b], axis=1) - r) ** 2)))
        return mean + a * u + b * v, r, rms

    def select(center: np.ndarray) -> np.ndarray:
        rel = centroids - center
        height = rel @ axis
        planar = rel - height[:, None] * axis
        radius = np.linalg.norm(planar, axis=1)
        r_lo, r_hi = np.percentile(radius[seed], [5, 95])
        mask = (height >= height[seed].min() - pad) & (height <= height[seed].max() + pad)
        mask &= (radius >= r_lo - pad) & (radius <= r_hi + pad)
        tube = center + planar * (0.5 * (r_lo + r_hi) / np.maximum(radius, 1e-9))[:, None]
        away = centroids - tube
        away /= np.maximum(np.linalg.norm(away, axis=1, keepdims=True), 1e-9)
        return mask & (np.abs((normals * away).sum(axis=1)) > 0.5)

    center, fit_radius, rms = fit_circle(seed)
    if rms > 0.25 * fit_radius:
        return None
    mask = select(center)
    for _ in range(5):
        center, _, _ = fit_circle(mask)
        grown = select(center)
        if (grown == mask).all():
            break
        mask = grown
    mask |= ring_attachments(centroids, normals, mask, center, axis, pad)
    frame = np.eye(4)
    frame[:3, :3] = np.stack([u, v, axis], axis=1)
    frame[:3, 3] = center
    return mask, frame


def face_subset(mesh: trimesh.Trimesh, keep: np.ndarray, transform: np.ndarray | None = None) -> trimesh.Trimesh:
    corners = mesh.faces[keep].reshape(-1)
    verts = mesh.vertices[corners]
    normals = mesh.vertex_normals[corners]
    if transform is not None:
        verts = trimesh.transform_points(verts, transform)
        normals = normals @ transform[:3, :3].T
    part = trimesh.Trimesh(
        vertices=verts, faces=np.arange(len(corners)).reshape(-1, 3), vertex_normals=normals, process=False
    )
    uv = getattr(mesh.visual, "uv", None)
    if uv is not None:
        part.visual = trimesh.visual.TextureVisuals(uv=uv[corners], material=mesh.visual.material)
    return part


def glass_texel_mask(matid_uv: np.ndarray | None) -> np.ndarray | None:
    if matid_uv is None:
        return None
    texels = binary_opening(matid_uv == GLASS_MATID, iterations=2)
    if not texels.any():
        return None
    return np.clip(gaussian_filter(texels.astype(np.float32), 1.5), 0.0, 1.0)


def mirror_glass_faces(triangles: np.ndarray, keep: np.ndarray, max_asymmetry: float = 0.1) -> np.ndarray:
    # the concept photo only sees one side of a canopy; mirror planes the hull really has copy glass onto the hidden side
    # shortcut: the nose-tail axis is never mirrored, but a ship symmetric top to bottom (big cargo) also gets a belly window
    centroids = triangles.mean(axis=1)
    areas = 0.5 * np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), axis=1) + 1e-12
    mean = (centroids * areas[:, None]).sum(axis=0) / areas.sum()
    spread, axes = np.linalg.eigh(((centroids - mean) * areas[:, None]).T @ (centroids - mean) / areas.sum())
    tree = cKDTree(centroids)
    spacing = float(np.median(tree.query(centroids, k=2)[0][:, 1]))
    grown = keep.copy()
    for _ in range(2):
        for i in (0, 1):
            reflected = centroids - 2.0 * ((centroids - mean) @ axes[:, i])[:, None] * axes[:, i]
            dist, match = tree.query(reflected)
            if np.median(dist) / np.sqrt(max(spread[i], 1e-12)) < max_asymmetry:
                grown |= grown[match] & (dist < 2.0 * spacing)
    return grown


def glass_part(uvs: np.ndarray, faces: np.ndarray, soft: np.ndarray, vertices: np.ndarray) -> np.ndarray | None:
    glass_texels = Image.fromarray(((soft > 0.5) * 255).astype(np.uint8), mode="L")
    keep = trimesh.visual.color.uv_to_color(uvs[faces].mean(axis=1), glass_texels)[:, 0] > 127
    if not keep.any():
        return None
    return mirror_glass_faces(vertices[faces], keep)


def topmost_vertices(pos: np.ndarray, near: np.ndarray, surface: np.ndarray, cell: float = 0.01, tol: float = 0.035) -> np.ndarray:
    top = np.zeros(len(pos), dtype=bool)
    if not near.any():
        return top
    lo = pos[near][:, [0, 2]].min(axis=0) - 2 * cell
    hi = pos[near][:, [0, 2]].max(axis=0) + 2 * cell
    shape = np.ceil((hi - lo) / cell).astype(int) + 1
    inside = ((surface[:, [0, 2]] >= lo) & (surface[:, [0, 2]] <= hi)).all(axis=1)
    ij = ((surface[inside][:, [0, 2]] - lo) / cell).astype(int)
    height = np.full(shape, -np.inf)
    np.maximum.at(height, (ij[:, 0], ij[:, 1]), surface[inside][:, 1])
    height = maximum_filter(height, size=3)
    vij = np.clip(((pos[near][:, [0, 2]] - lo) / cell).astype(int), 0, shape - 1)
    top[near] = pos[near][:, 1] >= height[vij[:, 0], vij[:, 1]] - tol
    return top


def canopy_ellipse_field(welded: trimesh.Trimesh, glass: np.ndarray) -> np.ndarray:
    # shortcut: each upward glass patch becomes one plan-view ellipse on the top skin; L-shaped windows are rounded off and side or belly windows are dropped once a canopy exists
    pos, areas = np.asarray(welded.vertices), welded.area_faces
    surface = trimesh.sample.sample_surface(welded, 200000, seed=0)[0]
    glass_faces = np.flatnonzero(glass)
    near_glass = glass.copy()
    for _ in range(3):
        grown = near_glass.copy()
        grown[welded.face_adjacency[:, 0]] |= near_glass[welded.face_adjacency[:, 1]]
        grown[welded.face_adjacency[:, 1]] |= near_glass[welded.face_adjacency[:, 0]]
        near_glass = grown
    near_faces = np.flatnonzero(near_glass)
    clusters = trimesh.graph.connected_components(
        trimesh.graph.face_adjacency(welded.faces[near_faces]), nodes=np.arange(len(near_faces)), min_len=1
    )
    field = np.full(len(pos), np.inf)
    for cluster in clusters:
        faces = near_faces[cluster][glass[near_faces[cluster]]]
        if areas[faces].sum() < 0.05 * areas[glass_faces].sum():
            continue
        weights = areas[faces] / areas[faces].sum()
        if weights @ welded.face_normals[faces, 1] <= 0.0:
            continue
        plan = welded.triangles_center[faces][:, [0, 2]]
        mean = weights @ plan
        spread, axes = np.linalg.eigh(((plan - mean) * weights[:, None]).T @ (plan - mean))
        value = ((((pos[:, [0, 2]] - mean) @ axes) / (2.0 * np.sqrt(np.maximum(spread, 1e-12)))) ** 2).sum(axis=1)
        skin = (welded.vertex_normals[:, 1] > 0.0) & topmost_vertices(pos, value < 1.5, surface)
        field = np.minimum(field, np.where(skin, value, np.inf))
    return field


def cut_corners_along_field(pos: np.ndarray, uv: np.ndarray, nrm: np.ndarray, welded_index: np.ndarray, field: np.ndarray):
    level = np.minimum(field[welded_index], 4.0) - 1.0
    out_pos, out_uv, out_nrm, inside = [], [], [], []

    def corner(i):
        return pos[i], uv[i], nrm[i]

    def on_edge(i, j):
        a, b = (i, j) if welded_index[i] < welded_index[j] else (j, i)
        t = level[a] / (level[a] - level[b])
        n = nrm[a] * (1.0 - t) + nrm[b] * t
        return pos[a] * (1.0 - t) + pos[b] * t, uv[a] * (1.0 - t) + uv[b] * t, n / max(float(np.linalg.norm(n)), 1e-8)

    def emit(corners, is_inside):
        for p, u, n in corners:
            out_pos.append(p)
            out_uv.append(u)
            out_nrm.append(n)
        inside.append(is_inside)

    for tri in np.arange(len(pos)).reshape(-1, 3):
        below = level[tri] < 0.0
        if below.all() or not below.any():
            emit([corner(i) for i in tri], bool(below.all()))
            continue
        k = int(np.flatnonzero(below != (below.sum() == 2))[0])
        a, b, c = tri[k], tri[(k + 1) % 3], tri[(k + 2) % 3]
        ab, ac = on_edge(a, b), on_edge(a, c)
        emit([corner(a), ab, ac], bool(below[k]))
        emit([ab, corner(b), corner(c)], not below[k])
        emit([ab, corner(c), ac], not below[k])
    return np.array(out_pos, dtype=np.float32), np.array(out_uv, dtype=np.float32), np.array(out_nrm, dtype=np.float32), np.array(inside)


def smooth_canopy_outline(mesh: trimesh.Trimesh, glass: np.ndarray) -> tuple[trimesh.Trimesh, np.ndarray]:
    flat = mesh.faces.reshape(-1)
    corners = np.asarray(mesh.vertices)[flat]
    welded_pos, welded_index = np.unique(np.round(corners, 5), axis=0, return_inverse=True)
    welded_index = welded_index.reshape(-1)
    field = canopy_ellipse_field(trimesh.Trimesh(welded_pos, welded_index.reshape(-1, 3), process=False), glass)
    if not np.isfinite(field).any():
        return mesh, glass
    pos, uv, nrm, inside = cut_corners_along_field(
        corners, np.asarray(mesh.visual.uv)[flat], np.asarray(mesh.vertex_normals)[flat], welded_index, field
    )
    if not inside.any():
        return mesh, glass
    cut = trimesh.Trimesh(vertices=pos, faces=np.arange(len(pos)).reshape(-1, 3), vertex_normals=nrm, process=False)
    cut.visual = trimesh.visual.TextureVisuals(uv=uv, material=mesh.visual.material)
    return cut, inside


def glass_pane(mesh: trimesh.Trimesh, keep: np.ndarray) -> trimesh.Trimesh:
    pane = face_subset(mesh, keep)
    pane.visual = trimesh.visual.TextureVisuals(
        material=trimesh.visual.material.PBRMaterial(
            baseColorFactor=GLASS_COLOR, metallicFactor=0.0, roughnessFactor=0.05, alphaMode="BLEND", doubleSided=True
        )
    )
    return pane


def glass_bulkhead(mesh: trimesh.Trimesh, keep: np.ndarray, wall: Image.Image | None = None, sink: float = 0.0) -> tuple[trimesh.Trimesh | None, list[tuple[np.ndarray, np.ndarray, float, float, np.ndarray]]]:
    # the hull is a hollow shell, so the hole left by the glass is closed with a flat dark lid fitted to each rim loop
    # shortcut: a fan only closes star-shaped rims cleanly, a strongly concave canopy outline gets overlapping triangles
    # shortcut: a rim edge shared with the spin part stays still while the ring turns, so glass touching the ring shows a gap
    _, welded = np.unique(np.round(mesh.vertices, 6), axis=0, return_inverse=True)
    welded = welded.reshape(-1)
    points = np.zeros((welded.max() + 1, 3))
    points[welded] = mesh.vertices
    edges = np.sort(welded[mesh.faces][:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    codes = edges[:, 0] * len(points) + edges[:, 1]
    in_glass = np.repeat(keep, 3)
    glass_codes, glass_count = np.unique(codes[in_glass], return_counts=True)
    rim_codes = glass_codes[(glass_count == 1) & np.isin(glass_codes, codes[~in_glass])]
    if len(rim_codes) < 3:
        return None, []
    directed = welded[mesh.faces][:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    rim_edges = directed[in_glass & np.isin(codes, rim_codes)]
    glass_faces = welded[mesh.faces[keep]]
    region = trimesh.graph.connected_component_labels(
        trimesh.graph.face_adjacency(faces=glass_faces), node_count=len(glass_faces)
    )
    lids = []
    long_axis = np.linalg.eigh(np.cov((mesh.vertices - mesh.vertices.mean(axis=0)).T))[1][:, 2]
    uv = []
    verts, tris = [], []
    for loop in trimesh.graph.connected_components(rim_edges, min_len=3):
        loop_edges = rim_edges[np.isin(rim_edges[:, 0], loop)]
        own = np.isin(region, np.unique(region[np.isin(glass_faces, loop).any(axis=1)]))
        glass_points = points[glass_faces[own]].reshape(-1, 3)
        base = len(verts)
        rim = {v: base + 1 + i for i, v in enumerate(loop)}
        flat = {v: base + 1 + len(loop) + i for i, v in enumerate(loop)}
        rim_points = points[loop]
        centre = rim_points.mean(axis=0)
        normal = np.linalg.eigh((rim_points - centre).T @ (rim_points - centre))[1][:, 0]
        if float(((glass_points - centre) @ normal).mean()) < 0:
            normal = -normal
        flat_points = rim_points - ((rim_points - centre) @ normal)[:, None] * normal
        radius = float(np.median(np.linalg.norm(flat_points - centre, axis=1)))
        height = (glass_points - centre) @ normal
        lateral = np.linalg.norm((glass_points - centre) - height[:, None] * normal, axis=1)
        depth = float(height[lateral < 0.6 * radius].max(initial=0.0))
        up = lid_up(normal, long_axis)
        right = np.cross(up, normal)
        if sink > 0 and abs(normal[1]) >= 0.8:
            underside = ~keep & (mesh.face_normals @ normal < 0)
            hull_points = mesh.triangles_center[underside] - centre
            below = hull_points @ normal
            near_axis = (below < -1e-4) & (np.linalg.norm(hull_points - below[:, None] * normal, axis=1) < 0.5 * radius)
            ends = points[loop_edges] - centre
            plan = np.c_[hull_points[near_axis] @ right, hull_points[near_axis] @ up]
            floor = below[near_axis][inside_outline(plan, np.stack([ends @ right, ends @ up], axis=-1))]
            sunk = min(sink * radius, -0.6 * float(floor.max())) if len(floor) else 0.0
            centre = centre - sunk * normal
            flat_points = flat_points - sunk * normal
            depth += sunk
        lids.append((centre, normal, radius, depth, up, points[loop_edges]))
        verts.append(centre)
        verts.extend(rim_points)
        verts.extend(flat_points)
        lid_points = np.vstack([centre, flat_points, flat_points]) - centre
        uv.extend(0.5 + np.c_[lid_points @ right, lid_points @ up] / (2.1 * max(radius, 1e-9)))
        for a, b in loop_edges:
            tris.extend([[flat[a], flat[b], base], [rim[a], rim[b], flat[b]], [rim[a], flat[b], flat[a]]])
    if not tris:
        return None, []
    cap = trimesh.Trimesh(vertices=np.array(verts), faces=np.array(tris), process=False)
    if wall is None or any(abs(lid[1][1]) >= 0.8 for lid in lids):
        material = trimesh.visual.material.PBRMaterial(
            baseColorFactor=GLASS_BULKHEAD_COLOR, metallicFactor=0.0, roughnessFactor=0.9, doubleSided=True
        )
    else:
        material = trimesh.visual.material.PBRMaterial(
            baseColorTexture=wall, emissiveFactor=[0.06, 0.08, 0.1], metallicFactor=0.2, roughnessFactor=0.6, doubleSided=True,
        )
    cap.visual = trimesh.visual.TextureVisuals(uv=np.clip(np.array(uv), 0.0, 1.0), material=material)
    return cap, lids


def close_canopy(mesh: trimesh.Trimesh, pane: np.ndarray, spin: np.ndarray, rounds: int = 2) -> np.ndarray:
    # highlights painted on the concept glass are classed as hull, leaving opaque islands in the canopy;
    # a face clearly above a rim's plane whose centre falls inside that rim's outline belongs to the canopy
    centroids = mesh.triangles_center
    for _ in range(rounds):
        _, lids = glass_bulkhead(mesh, pane)
        grown = pane.copy()
        for centre, normal, _, depth, up, segments in lids:
            right = np.cross(up, normal)
            rel = centroids - centre
            height = rel @ normal
            band = np.flatnonzero((height > 0.1 * depth) & (height <= 1.1 * depth) & ~spin & ~grown)
            ends = segments - centre
            flat = np.c_[rel[band] @ right, rel[band] @ up]
            grown[band[inside_outline(flat, np.stack([ends @ right, ends @ up], axis=-1))]] = True
        if (grown == pane).all():
            break
        pane = grown
    return pane


def inside_outline(points: np.ndarray, segments: np.ndarray) -> np.ndarray:
    (ax, ay), (bx, by) = segments[:, 0].T, segments[:, 1].T
    px, py = points[:, :1], points[:, 1:]
    straddles = (ay > py) != (by > py)
    cross_x = ax + (py - ay) * (bx - ax) / np.where(by == ay, 1e-12, by - ay)
    return ((straddles & (px < cross_x)).sum(axis=1) % 2) == 1


def lid_up(normal: np.ndarray, long_axis: np.ndarray) -> np.ndarray:
    # shortcut: "up" is the glTF +Y, or the ship's long axis when the lid itself faces up (top canopies)
    up = np.array([0.0, 1.0, 0.0]) if abs(normal[1]) < 0.8 else long_axis
    up = up - (up @ normal) * normal
    return up / max(np.linalg.norm(up), 1e-9)


def solid(boxes: list[tuple[tuple, tuple, float]], frame: np.ndarray, unit: float, color: list, emissive: list | None = None) -> trimesh.Trimesh:
    parts = []
    for extents, at, tilt in boxes:
        part = trimesh.creation.box(extents=np.array(extents) * unit)
        part.apply_transform(trimesh.transformations.rotation_matrix(np.radians(tilt), [1, 0, 0]))
        part.apply_translation(np.array(at) * unit)
        parts.append(part)
    out = trimesh.util.concatenate(parts)
    out.apply_transform(frame)
    material = trimesh.visual.material.PBRMaterial(
        baseColorFactor=color, metallicFactor=0.2, roughnessFactor=0.6, emissiveFactor=emissive, doubleSided=False
    )
    out.visual = trimesh.visual.TextureVisuals(uv=np.zeros((len(out.vertices), 2)), material=material)
    return out


def cockpit_interior(centre: np.ndarray, normal: np.ndarray, radius: float, depth: float, up: np.ndarray) -> list[tuple[str, trimesh.Trimesh]]:
    # two seats facing out through the glass and a console with glowing screens, sized to fit between the lid and the glass
    unit = min(radius, depth / 0.8)
    if unit <= 1e-6:
        return []
    frame = np.eye(4)
    frame[:3, :3] = np.stack([np.cross(up, normal), up, normal], axis=1)
    frame[:3, 3] = centre
    seats = [((0.22, 0.4, 0.05), (side * 0.42, -0.12, 0.1), -12.0) for side in (-1, 1)]
    seats += [((0.22, 0.05, 0.22), (side * 0.42, -0.32, 0.22), 0.0) for side in (-1, 1)]
    console = [((0.95, 0.22, 0.16), (0.0, -0.48, 0.58), 0.0)]
    screens = [((0.36, 0.16, 0.015), (side * 0.22, -0.3, 0.6), -35.0) for side in (-1, 1)]
    return [
        ("cockpit", solid(seats + console, frame, unit, [40, 44, 52, 255])),
        ("cockpit_screens", solid(screens, frame, unit, [10, 30, 40, 255], [0.25, 0.85, 1.0])),
    ]


def glass_is_a_shadow(mesh: trimesh.Trimesh) -> bool:
    # shortcut: a canopy spreads to both sides of the centreline and a shaded hull side stays on one, so twin cockpit pods turn opaque; tell them apart by colour if such a ship shows up
    glass = mesh.metadata.get("glass_part")
    if glass is None or not glass.any():
        return False
    _, welded = np.unique(np.round(mesh.vertices, 5), axis=0, return_inverse=True)
    patch = trimesh.graph.connected_component_labels(trimesh.graph.face_adjacency(faces=welded.reshape(-1)[mesh.faces[glass]]), node_count=int(glass.sum()))
    area, right = mesh.area_faces[glass], mesh.triangles_center[glass, 0] > (mesh.bounds[0, 0] + mesh.bounds[1, 0]) / 2
    whole, on_right = np.bincount(patch, area), np.bincount(patch, area * right)
    canopy = np.minimum(on_right, whole - on_right) > 0.25 * whole
    return float(whole[canopy].sum()) < 0.5 * float(area.sum())


def ship_parts_for_glb(mesh: trimesh.Trimesh) -> trimesh.Trimesh | trimesh.Scene:
    part = mesh.metadata.pop("spin_part", None)
    glass = mesh.metadata.pop("glass_part", None)
    wall = mesh.metadata.pop("cockpit_wall", None)
    spins = part is not None and part[0].any() and not part[0].all()
    if not spins and glass is None:
        return mesh
    spin = part[0] if spins else np.zeros(len(mesh.faces), dtype=bool)
    pane = glass & ~spin if glass is not None else np.zeros(len(mesh.faces), dtype=bool)
    if pane.any():
        pane = close_canopy(mesh, pane, spin)
    scene = trimesh.Scene()
    scene.add_geometry(face_subset(mesh, ~spin & ~pane), geom_name="hull", node_name="hull")
    if spins:
        frame = part[1]
        scene.add_geometry(face_subset(mesh, spin, np.linalg.inv(frame)), geom_name="spin", node_name="spin", transform=frame)
    if pane.any():
        scene.add_geometry(glass_pane(mesh, pane), geom_name="glass", node_name="glass")
        bulkhead, lids = glass_bulkhead(mesh, pane, wall, sink=0.5)
        if bulkhead is not None:
            scene.add_geometry(bulkhead, geom_name="glass_bulkhead", node_name="glass_bulkhead")
        if lids:
            for name, part in cockpit_interior(*max(lids, key=lambda lid: lid[2])[:5]):
                scene.add_geometry(part, geom_name=name, node_name=name)
    return scene


def faces_in_thick_rear_parts(mesh: trimesh.Trimesh, rear: np.ndarray, lo: np.ndarray, width: float, res: int = 160) -> np.ndarray:
    # fins and trailing edges can reach further back than the nozzles; a morphological opening of the rear view drops them
    # shortcut: only thin parts sticking out past the hull's rear outline are dropped, thin parts in front of the hull survive
    from scipy import ndimage

    cell = width / res
    pts, _ = trimesh.sample.sample_surface(mesh.submesh([np.flatnonzero(rear)], append=True), 40000, seed=0)
    ij = np.floor((pts[:, :2] - lo[:2]) / cell).astype(int) + 1
    occupied = np.zeros(tuple(ij.max(axis=0) + 2), dtype=bool)
    occupied[ij[:, 0], ij[:, 1]] = True
    r_px = max(2, int(round(0.02 * res)))
    yy, xx = np.mgrid[-r_px : r_px + 1, -r_px : r_px + 1]
    thick = ndimage.binary_opening(ndimage.binary_closing(occupied), structure=xx**2 + yy**2 <= r_px**2)
    cells = np.floor((mesh.triangles_center[:, :2] - lo[:2]) / cell).astype(int) + 1
    inside = (cells >= 0).all(axis=1) & (cells < np.array(thick.shape)).all(axis=1)
    keep = np.zeros(len(mesh.faces), dtype=bool)
    keep[inside] = thick[cells[inside, 0], cells[inside, 1]]
    return keep


def add_engine_anchors(scene: trimesh.Scene, max_engines: int = 4) -> None:
    from scipy.cluster.hierarchy import fcluster, linkage

    mesh = scene.to_geometry()
    if len(mesh.faces) < 8:
        return
    lo, hi = mesh.bounds
    length, width = float(hi[2] - lo[2]), float(max(hi[0] - lo[0], hi[1] - lo[1]))
    if min(hi[0] - lo[0], hi[1] - lo[1]) > 0.85 * length:
        return
    nozzles = rear_nozzles(scene)
    if nozzles:
        for i, (x, y, z, radius) in enumerate(nozzles[:max_engines]):
            matrix = trimesh.transformations.translation_matrix([x, y, z])
            scene.graph.update(frame_from=scene.graph.base_frame, frame_to=f"engine_{i}", matrix=matrix @ np.diag([radius, radius, radius, 1.0]))
        return
    centroids, normals, areas = mesh.triangles_center, mesh.face_normals, mesh.area_faces
    rear = (centroids[:, 2] < lo[2] + 0.25 * length) & (normals[:, 2] < -0.3)
    if int(rear.sum()) < 3:
        return
    rear &= faces_in_thick_rear_parts(mesh, rear, lo, width)
    if int(rear.sum()) < 3:
        return
    tail = rear & (centroids[:, 2] < centroids[rear][:, 2].min() + 0.03 * length)
    if int(tail.sum()) < 3:
        return
    largest = np.flatnonzero(tail)[np.argsort(areas[tail])[::-1][:2000]]
    pts, z, w = centroids[largest][:, :2], centroids[largest][:, 2], areas[largest]
    labels = fcluster(linkage(pts, "single"), t=0.03 * width, criterion="distance")
    totals = np.bincount(labels, weights=w)
    found = []
    for c in np.argsort(totals)[::-1]:
        if totals[c] < 0.05 * w.sum():
            break
        sel = labels == c
        xy = (pts[sel] * w[sel, None]).sum(axis=0) / w[sel].sum()
        radius = float(np.sqrt(totals[c] / np.pi))
        if all(np.linalg.norm(xy - f[0]) > f[1] for f in found):
            found.append((xy, radius, float(z[sel].min())))
    # shortcut: drops wing-tip rails but also boosters under 0.6x the main nozzle radius; revisit for main-plus-booster designs
    found = [f for f in found if f[1] >= 0.6 * found[0][1]] if found else []
    mirrored = [f for f in found if abs(f[0][0]) < 0.1 * width or any(abs(f[0][0] + g[0][0]) < 0.1 * width for g in found if g is not f)]
    for i, (xy, radius, z_min) in enumerate(mirrored[:max_engines]):
        matrix = trimesh.transformations.translation_matrix([xy[0], xy[1], z_min])
        scene.graph.update(frame_from=scene.graph.base_frame, frame_to=f"engine_{i}", matrix=matrix @ np.diag([radius, radius, radius, 1.0]))


def add_studio_engine_anchors(scene: trimesh.Scene) -> None:
    probe = scene.copy()
    drop_floating_debris(probe)
    rot = orient_ship_nose_to_pos_z(probe)
    if rot is None:
        return
    add_engine_anchors(probe)
    back = np.linalg.inv(rot)
    for node in probe.graph.nodes:
        if str(node).startswith("engine_"):
            scene.graph.update(frame_from=scene.graph.base_frame, frame_to=node, matrix=back @ probe.graph[node][0])


def drop_floating_debris(scene: trimesh.Scene, min_share: float = 0.01) -> None:
    # shortcut: split ships are skipped, since pods joined to the hull only through the spin part or around a glass hole would look like debris,
    # and refitted ships were already cleaned and carry hundreds of small fittings
    if {"spin", "glass", "fittings_0"} & set(scene.geometry):
        return
    for name, geom in list(scene.geometry.items()):
        if not isinstance(geom, trimesh.Trimesh) or len(geom.faces) == 0:
            continue
        _, welded_index = np.unique(np.round(geom.vertices, 6), axis=0, return_inverse=True)
        welded_faces = welded_index.reshape(-1)[geom.faces]
        adjacency = trimesh.graph.face_adjacency(faces=welded_faces)
        labels = trimesh.graph.connected_component_labels(adjacency, node_count=len(welded_faces))
        keep = np.bincount(labels)[labels] >= min_share * len(welded_faces)
        if not keep.all():
            scene.geometry[name] = face_subset(geom, keep)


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
    if built_in_code(glb_name):
        shutil.copyfile(OUT / glb_name, target_path)
        return {"success": True, "shipType": ship_type, "targetPath": str(target_path)}
    scene = trimesh.load(OUT / glb_name, force="scene")
    drop_floating_debris(scene)
    orient_ship_nose_to_pos_z(scene)
    if not any(str(n).startswith("engine_") for n in scene.graph.nodes):
        add_engine_anchors(scene)
    scene.export(str(target_path), file_type="glb", extension_webp=True)
    return {"success": True, "shipType": ship_type, "targetPath": str(target_path)}


def list_samples() -> list[dict]:
    items = []
    for p in sorted(SAMPLES.iterdir()):
        if p.is_file() and SAFE_NAME.match(p.name):
            items.append({"name": p.name, "label": p.stem, "url": f"/samples/{p.name}"})
    return items


def delete_output_item(body: dict) -> dict:
    item_id = str(body.get("id", "")).strip()
    if not item_id or ".." in item_id or not SAFE_ID.match(item_id):
        raise ValueError("Invalid asset id.")

    candidates = {
        f"{item_id}.json",
        f"{item_id}.png",
        f"{item_id}.glb",
        f"{item_id}.raw.glb",
        f"{item_id}.obj",
        f"{item_id}.mtl",
        f"{item_id}.rgba.png",
        f"{item_id}.texture.png",
        f"{item_id}.source.png",
        f"{item_id}.matid.png",
        f"{item_id}.normal.png",
        f"{item_id}.orm.png",
        f"{item_id}.emissive.png",
        f"{item_id}.cockpit.png",
        f"{item_id}.rear.png",
        f"{item_id}.rear.rgba.png",
        f"{item_id}.side.png",
        f"{item_id}.sheet.png",
        f"{item_id}.side.rgba.png",
    }
    json_path = OUT / f"{item_id}.json"
    if json_path.is_file():
        try:
            data = json.loads(json_path.read_text())
            name = str(data.get("name", "")).strip()
            if name and SAFE_NAME.match(name):
                candidates.add(name)
            for key in ("glb_url", "obj_url", "rgba_image_url", "texture_url", "matid_url", "normal_url", "orm_url", "emissive_url", "url"):
                val = str(data.get(key, "")).strip()
                if val.startswith("/outputs/"):
                    fname = val[len("/outputs/") :]
                    if SAFE_NAME.match(fname):
                        candidates.add(fname)
            src_val = str(data.get("source_image_url", "")).strip()
            if src_val == f"/outputs/{item_id}.source.png":
                candidates.add(f"{item_id}.source.png")
        except (OSError, ValueError):
            pass

    deleted = []
    for fname in sorted(candidates):
        target = OUT / fname
        if target.is_file():
            target.unlink()
            deleted.append(fname)
    return {"success": True, "id": item_id, "deleted": deleted}


def refresh_2d_pbr(item_id: str, data: dict, matid_img: Image.Image, body: dict) -> dict:
    if data.get("glb_url"):
        return {}
    src_name = str(data.get("name", "")).strip()
    src_path = OUT / src_name if src_name and SAFE_NAME.match(src_name) else OUT / f"{item_id}.png"
    if not src_path.is_file():
        return {}
    regions = body.get("material_regions") if isinstance(body.get("material_regions"), dict) else data.get("material_regions")
    with Image.open(src_path) as src_img:
        pbr_urls = save_2d_pbr_maps(item_id, src_img, matid_img, material_regions=regions)
    data.update(pbr_urls)
    return pbr_urls


def auto_matid_for_source(body: dict) -> dict:
    item_id = str(body.get("id", "")).strip()
    pil_img, _ = resolve_input_image(body, item_id or "auto")
    matid_img = generate_material_id_map(pil_img)
    buf = io.BytesIO()
    matid_img.save(buf, format="PNG")
    b64_str = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    out_obj = {"matid_base64": b64_str, "matid_url": None}
    if item_id and ".." not in item_id and SAFE_ID.match(item_id):
        matid_name = f"{item_id}.matid.png"
        matid_img.save(OUT / matid_name)
        matid_url = f"/outputs/{matid_name}"
        out_obj["matid_url"] = matid_url
        json_path = OUT / f"{item_id}.json"
        if json_path.is_file():
            try:
                data = json.loads(json_path.read_text())
                data["matid_url"] = matid_url
                out_obj.update(refresh_2d_pbr(item_id, data, matid_img, body))
                json_path.write_text(json.dumps(data, indent=2))
            except (OSError, ValueError):
                pass
    return out_obj


def save_matid_for_item(body: dict) -> dict:
    item_id = str(body.get("id", "")).strip()
    if not item_id or ".." in item_id or not SAFE_ID.match(item_id):
        raise ValueError("Invalid asset id.")
    matid_b64 = str(body.get("matid_base64", "")).strip()
    if not matid_b64:
        raise ValueError("Missing matid_base64 payload.")
    if "," in matid_b64:
        matid_b64 = matid_b64.split(",", 1)[1]
    raw_bytes = base64.b64decode(matid_b64)
    pil_img = Image.open(io.BytesIO(raw_bytes)).convert("RGBA")
    matid_name = f"{item_id}.matid.png"
    pil_img.save(OUT / matid_name)
    matid_url = f"/outputs/{matid_name}"
    out_obj = {"success": True, "matid_url": matid_url}
    json_path = OUT / f"{item_id}.json"
    if json_path.is_file():
        data = json.loads(json_path.read_text())
        data["matid_url"] = matid_url
        out_obj.update(refresh_2d_pbr(item_id, data, pil_img, body))
        json_path.write_text(json.dumps(data, indent=2))
    return out_obj


def clear_outputs() -> dict:
    deleted = [f for meta in OUT.glob("*.json") for f in delete_output_item({"id": meta.stem})["deleted"]]
    return {"success": True, "deleted_count": len(deleted)}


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


THREE_FILES = {f"/{p.relative_to(HERE).as_posix()}": p for p in (HERE / "three").rglob("*.js")}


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
    if ext == ".js":
        return "text/javascript"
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
                    "hunyuan_variant": _HUNYUAN_VARIANT,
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
            if SAFE_NAME.match(fname) and target.suffix == ".obj" and (model := target.with_suffix(".glb")).is_file():
                return self.send(200, obj_zip(model), "application/zip", {"content-disposition": f'attachment; filename="{model.stem}-obj.zip"'})
            if SAFE_NAME.match(fname) and target.is_file():
                extra = {"content-disposition": f'attachment; filename="{fname}"'} if "dl=1" in self.path else None
                return self.send(200, target.read_bytes(), mime_for(target), extra)
        if path in THREE_FILES:
            return self.send(200, THREE_FILES[path].read_bytes(), mime_for(THREE_FILES[path]))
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
            if path == "/api/read-code-recipe":
                return self.json(200, read_code_recipe(body))
            if path == "/api/build-in-code":
                return self.json(200, build_code_model(body))
            if path == "/api/export-to-ogame":
                return self.json(200, export_to_ogame(body))
            if path == "/api/delete":
                return self.json(200, delete_output_item(body))
            if path == "/api/clear-outputs":
                return self.json(200, clear_outputs())
            if path == "/api/auto-matid":
                return self.json(200, auto_matid_for_source(body))
            if path == "/api/save-matid":
                return self.json(200, save_matid_for_item(body))
            if path == "/api/unload-models":
                with GPU_LOCK:
                    return self.json(200, unload_models(hunyuan=True, sf3d=True, rembg=True, zimage=True))
            return self.send(404, b"not found", "text/plain")
        except ValueError as e:
            self.json(400, {"error": str(e)})
        except Exception as e:
            self.json(502, {"error": f"Engine error: {e}"})


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=7861)
    ap.add_argument("--host", default="127.0.0.1")
    a = ap.parse_args()
    srv = ThreadingHTTPServer((a.host, a.port), Handler)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if _SD_PROC is not None:
            _SD_PROC.terminate()
