import argparse
import itertools

from trellis_silicon.core import generate_glb, load_pipeline
from trellis_silicon.image_input import open_image

import numpy as np
import torch
from easydict import EasyDict as edict
from scipy.ndimage import binary_dilation, binary_erosion

from trellis2 import models

GRID = 64
MIN_ALIGNMENT = 0.35


def occupancy(coords: torch.Tensor) -> np.ndarray:
    occ = np.zeros((GRID, GRID, GRID), dtype=bool)
    occ[tuple(coords.cpu().numpy()[:, 1:].T)] = True
    return occ


def align_skeleton(points: np.ndarray, occ: np.ndarray) -> tuple[np.ndarray, float]:
    # shortcut: tries the 24 axis-aligned rotations with a bbox fit, so a concept drawn at an odd tilt aligns poorly and guidance is skipped
    target = np.argwhere(occ)
    if not len(target):
        return np.zeros_like(occ), 0.0
    lo, hi = target.min(axis=0), target.max(axis=0) + 1
    near_occ = binary_dilation(occ)
    best_shell, best_score = np.zeros_like(occ), -1.0
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1, -1), repeat=3):
            rot = np.zeros((3, 3))
            for row, (col, sign) in enumerate(zip(perm, signs)):
                rot[row, col] = sign
            if np.linalg.det(rot) < 0:
                continue
            q = points @ rot.T
            qlo, qhi = q.min(axis=0), q.max(axis=0)
            scale = (hi - lo - 1).max() / max((qhi - qlo).max(), 1e-9)
            cells = np.floor((q - (qlo + qhi) / 2) * scale + (lo + hi) / 2).astype(int)
            cells = cells[((cells >= 0) & (cells < GRID)).all(axis=1)]
            solid = np.zeros_like(occ)
            solid[tuple(cells.T)] = True
            shell = solid & ~binary_erosion(solid)
            if not shell.any():
                continue
            score = (shell & near_occ).sum() / shell.sum() * (occ & binary_dilation(shell)).sum() / occ.sum()
            if score > best_score:
                best_shell, best_score = shell, float(score)
    return best_shell, best_score


def guide(pipeline, image, args) -> None:
    torch.manual_seed(args.seed)
    cond = pipeline.get_cond([pipeline.preprocess_image(image)], 512)
    plain = occupancy(pipeline.sample_sparse_structure(cond, GRID, 1, {}))
    shell, score = align_skeleton(np.load(args.skeleton_points), plain)
    print(f"skeleton alignment {score:.3f}", flush=True)

    if score >= MIN_ALIGNMENT:
        encoder = models.from_pretrained("microsoft/TRELLIS-image-large/ckpts/ss_enc_conv3d_16l8_fp16").eval().to(pipeline.device)
        with torch.no_grad():
            skeleton_latent = encoder(torch.from_numpy(shell)[None, None].float().to(pipeline.device), sample_posterior=False)
        del encoder
        sampler = pipeline.sparse_structure_sampler
        step = type(sampler).sample_once
        started = []

        def sample_once(model, x_t, t, t_prev, cond=None, **kwargs):
            if t > args.start + 1e-6:
                return edict(pred_x_prev=x_t, pred_x_0=x_t)
            if not started:
                started.append(True)
                x_t = (1 - t) * skeleton_latent + (sampler.sigma_min + (1 - sampler.sigma_min) * t) * torch.randn_like(skeleton_latent)
            return step(sampler, model, x_t, t, t_prev, cond, **kwargs)

        sampler.sample_once = sample_once
        print("skeleton guidance applied", flush=True)
    else:
        print("skeleton guidance skipped: alignment too weak", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("image")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--pipeline-type", default="1024")
    parser.add_argument("--texture-size", type=int, default=2048)
    parser.add_argument("--skeleton-points", required=True)
    parser.add_argument("--start", type=float, default=0.8)
    args = parser.parse_args()

    pipeline = load_pipeline(args.pipeline_type)
    image = open_image(args.image)
    try:
        guide(pipeline, image, args)
    except Exception as exc:
        print(f"skeleton guidance skipped: {exc}", flush=True)

    generate_glb(pipeline, image, seed=args.seed, pipeline_type=args.pipeline_type, texture_size=args.texture_size, output_base=args.output)


if __name__ == "__main__":
    main()
