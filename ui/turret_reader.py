import inspect
import re

import numpy as np
from PIL import Image
from scipy import ndimage

from turret_builder import RECIPE, build_defence_turret, built_ratios
from turret_measure import fit_turret, recipe_sizes, sure_sizes

COUNTS = {
    1: ("single", "one", "1", "tek"),
    2: ("twin", "dual", "double", "two", "2", "ikiz", "çift", "iki"),
    3: ("triple", "tri", "three", "3", "üçlü", "üç"),
    4: ("quad", "quadruple", "four", "4", "dörtlü", "dört"),
}
SHAPES = {
    4: ("square", "rectangular", "kare", "dörtgen"),
    5: ("pentagonal", "pentagon", "beşgen"),
    6: ("hexagonal", "hexagon", "altıgen", "altigen"),
    8: ("octagonal", "octagon", "sekizgen"),
    12: ("round", "circular", "cylindrical", "yuvarlak", "dairesel"),
}
BARRELS = re.compile(r"barrel(?:s|led|ed)?|namlu\w*")
GUNS = re.compile(r"cannons?|(?:rail|coil)?guns?|topu|toplu|toplar\w*")
BASES = re.compile(r"base|pad|bunker|platform|foundation|pedestal|plinth|taban\w*|kaide\w*")
STOPS = {"with", "and", "on", "of", "in", "for", "from", "a", "an", "the", "ve", "ile", "bir", ",", ";", ":", ".", "(", ")"}
OTHER_COUNTS = {"d", "tone", "toned", "legged", "leg", "legs", "tier", "tiered", "level", "stage", "axis", "wheeled", "color", "colour", "ayaklı", "katlı", "renkli"}
NOT_COUNTS = {"mark", "mk", "level", "tier", "type", "class", "model", "stage", "phase", "version", "seviye"}
TURRET_RE = re.compile(r"\b(?:turrets?|taret\w*|(?:defen[cs]e|plasma|ion|gauss|laser|flak|gun|savunma|plazma|lazer|iyon)[\s-](?:cannons?|guns?|towers?|top\w*|kule\w*))\b")
# shortcut: a body within 5 levels of the ground colour loses its lit faces, cut out with rembg when such drawings turn up
GROUND_STEP, SHADOW_STEP = 5, 3


def cut_out(image: Image.Image) -> tuple[np.ndarray, np.ndarray]:
    small = image.convert("RGBA")
    small.thumbnail((512, 512))
    pixels = np.asarray(small, float)
    rgb, alpha = pixels[..., :3], pixels[..., 3]
    if (alpha < 128).mean() > 0.05:
        return rgb, alpha >= 128
    edge = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]])
    ground = np.median(edge, axis=0)
    depth = (rgb @ ground / max(ground @ ground, 1))[..., None]
    shadow = (np.abs(rgb - depth * ground).max(-1) < 8) & (depth[..., 0] > 0.5) & (ndimage.morphological_gradient(rgb, (3, 3, 1)).max(-1) <= 2 * SHADOW_STEP)
    plain = np.abs(rgb - ground).max(-1) < GROUND_STEP
    labels, _ = ndimage.label(plain | shadow)
    outside = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    return rgb, ndimage.binary_erosion(~np.isin(labels, outside[outside > 0]), iterations=2)


def lit_tone(pixels: np.ndarray) -> np.ndarray:
    light = pixels.sum(-1)
    low, high = np.percentile(light, (45, 80))
    return np.median(pixels[(light >= low) & (light <= high)], axis=0)


def hue_free_of_shade(pixels: np.ndarray) -> np.ndarray:
    return pixels / np.maximum(pixels.max(-1, keepdims=True), 1)


def readable(solid: np.ndarray) -> bool:
    return min(solid.shape) >= 64 and 0.05 < solid.mean() < 0.85


def read_colours(rgb: np.ndarray, solid: np.ndarray) -> dict[str, str]:
    rows = np.nonzero(solid)[0]
    top, bottom = np.percentile(rows, (0.5, 99.5))
    level = (np.arange(len(solid)) - top) / max(bottom - top, 1)
    pixels, level = rgb[solid], level[rows]
    chroma = np.ptp(pixels, axis=-1)
    vivid = (chroma > 90) & (pixels.max(-1) > 140)
    tones, glow = {}, vivid.copy()
    for name, zone in (("body", level < 0.4), ("base", level > 0.62)):
        calm = zone & ~vivid
        tone = lit_tone(pixels[calm if calm.sum() > 0.35 * zone.sum() else zone])
        same = np.linalg.norm(hue_free_of_shade(pixels) - hue_free_of_shade(tone), axis=-1) < 0.25
        tones[name] = lit_tone(pixels[zone & (~vivid | same)])
        glow &= ~same
    if glow.mean() > 0.003:
        tones["paint"] = np.median(pixels[glow], axis=0)
    return {name: "#" + bytes(tone.round().astype(int).tolist()).hex() for name, tone in tones.items()}


def lowered(prompt: str) -> str:
    return prompt.replace("İ", "i").lower()


def value_before(tokens: list[str], thing: re.Pattern, words: dict[int, tuple], reach: int = 4) -> int | None:
    for at, token in enumerate(tokens):
        if not thing.fullmatch(token):
            continue
        for back in range(at - 1, max(at - 1 - reach, -1), -1):
            if tokens[back] in STOPS:
                break
            value = next((value for value, group in words.items() if tokens[back] in group), None)
            if value and tokens[back + 1] not in OTHER_COUNTS and (back == 0 or tokens[back - 1] not in NOT_COUNTS):
                return value
    return None


def read_words(prompt: str) -> dict[str, int]:
    tokens = re.findall(r"\d+[/.]\d+|\w+|[,;:.()]", lowered(prompt))
    barrels = value_before(tokens, BARRELS, COUNTS) or value_before(tokens, GUNS, COUNTS)
    sides = value_before(tokens, BASES, SHAPES)
    return ({"barrels": barrels} if barrels else {}) | ({"sides": sides} if sides else {})


def turret_at(prompt: str) -> int | None:
    match = TURRET_RE.search(lowered(prompt))
    return match.start() if match else None


def usual_recipe() -> dict:
    usual = {name: p.default for name, p in inspect.signature(build_defence_turret).parameters.items() if name in RECIPE or name == "paint"}
    return {name: "#" + bytes(value).hex() if isinstance(value, tuple) else value for name, value in usual.items()}


def read_turret(image: Image.Image, prompt: str) -> tuple[dict, list[str], list[str]]:
    usual, found, limited = usual_recipe(), read_words(prompt), []
    rgb, solid = cut_out(image)
    if readable(solid):
        found |= read_colours(rgb, solid)
        if found.get("barrels", 1) > 1:
            sizes, limited = recipe_sizes(sure_sizes(fit_turret(rgb, solid, found.get("sides", usual["sides"]), found["barrels"])), found["barrels"])
            found |= sizes
    guessed = [name for name in usual if name not in found]
    if "length" in found:
        found["coils"] = min(max(round(usual["coils"] * found["length"]), RECIPE["coils"][1]), RECIPE["coils"][2])
    recipe = usual | found
    built = built_ratios(*(recipe[name] for name in ("barrels", "thickness", "spacing", "height", "elevation")))
    limited += [name for name, ratio in built.items() if name in found and name not in limited and abs(ratio - 1) > 0.05]
    return recipe, guessed, limited
