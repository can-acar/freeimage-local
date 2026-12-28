import inspect
import re
from collections.abc import Callable

import numpy as np
from PIL import Image

from building_builder import COLUMN, CRYSTAL, KINDS, LAB, REACTOR, RECIPE, RIG, SILO, SIZES, USUAL, build_building
from building_measure import FACETED, ROUND, fit_building, recipe_sizes, recognised
from turret_reader import BASES, COUNTS, SHAPES, cut_out, lit_tone, lowered, readable, value_before

WORDS = {
    CRYSTAL: r"crystals?|kristal\w*",
    REACTOR: r"reactors?|tokamak|reaktör\w*",
    COLUMN: r"deuterium|synthesi[sz]ers?|distill?(?:ation|ery)|döteryum\w*|sentezleyici\w*",
    SILO: r"(?:grain |ore |metal |storage )?silo(?:s|su|lar\w*)?|storages?|tanks?|warehouses?|depo(?:su|lar\w*)?|tank(?:ı|lar\w*)",
    LAB: r"lab(?:oratory|oratories|s)?|research (?:cent(?:er|re)|station|dome)|observator(?:y|ies)|laboratuvar\w*",
    RIG: r"(?:drill(?:ing)?|oil|bore|mining) (?:rigs?|derricks?|towers?|platforms?)|derricks?|metal mines?|sondaj\w*|metal maden\w*",
}
NAMED = re.compile("|".join(rf"(?P<k{kind}>\b(?:{words})\b)" for kind, words in WORDS.items()))
HEAD_ENDS = re.compile(r"[,;:.(]|\b(?:with|on|in|of|for|by|at|near|next to|beside|behind|under|around|surrounded|featuring|made|and|ile|ve|üzerinde)\b")
NOT_BUILT = re.compile(r"\b(?:missile|füze|battle[\s-]tanks?|solar|robot\w*|nanite|shipyard|tersane\w*|terraform\w*|ships?|vehicles?|trucks?|probes?|gemi\w*)\b")
SIDE_UNITS = {
    CRYSTAL: re.compile(r"shards?|clusters?"),
    REACTOR: re.compile(r"pylons?|towers?|columns?|pillars?|direk\w*|kule\w*"),
    COLUMN: re.compile(r"tanks?|tank\w*"),
    SILO: re.compile(r"tanks?|tank\w*"),
    LAB: re.compile(r"pods?|modules?|modül\w*"),
    RIG: re.compile(r"legs?|posts?|masts?|direk\w*|ayak\w*"),
}
SIDE_COUNTS = COUNTS | {5: ("five", "5", "beş"), 6: ("six", "6", "altı")}
LEAST_VIVID, PAPER = 0.004, 247


def building_named(prompt: str, names_another: Callable[[str], bool] = lambda phrase: False) -> int | None:
    text = lowered(prompt)
    ends = [match.start() for match in HEAD_ENDS.finditer(text)] + [len(text)]
    for start, end in zip([0, *ends], ends):
        found = list(NAMED.finditer(text, start, end))
        if NOT_BUILT.search(text, start, end) or names_another(text[start:end]):
            return None
        if found:
            return int(found[-1].lastgroup[1:])
    return None


def vivid(rgb: np.ndarray) -> np.ndarray:
    return np.ptp(rgb, axis=-1) > np.maximum(0.3 * rgb.max(-1), 50)


def read_colours(rgb: np.ndarray, solid: np.ndarray, regions: dict[str, np.ndarray]) -> dict[str, str]:
    bright, tones = vivid(rgb), {}
    for name in ("body", "base"):
        zone = regions[name] & (rgb.min(-1) < PAPER)
        calm = zone & ~bright
        if zone.sum() > 0.01 * solid.sum():
            tones[name] = lit_tone(rgb[calm if calm.sum() > 0.35 * zone.sum() else zone])
    glow = bright & (regions["core"] if (bright & regions["core"]).sum() > 0.3 * (bright & solid).sum() else solid)
    if glow.sum() > LEAST_VIVID * solid.sum():
        lit = rgb[glow]
        chroma = np.ptp(lit, axis=-1)
        tones["paint"] = np.median(lit[chroma >= np.percentile(chroma, 70)], axis=0)
    return {name: "#" + bytes(tone.round().astype(int).tolist()).hex() for name, tone in tones.items()}


def usual_recipe(kind: int) -> dict:
    usual = {name: p.default for name, p in inspect.signature(build_building).parameters.items() if name in RECIPE or name == "paint"}
    usual |= {"kind": kind} | dict(zip(SIZES, USUAL[kind]))
    return {name: "#" + bytes(value).hex() if isinstance(value, tuple) else value for name, value in usual.items()}


def read_building(image: Image.Image, prompt: str) -> tuple[dict, list[str], list[str]]:
    kind = building_named(prompt)
    if kind is None:
        raise ValueError(f"Only these buildings can be rebuilt in code so far: {', '.join(KINDS)}.")
    usual, found = usual_recipe(kind), {"kind": kind}
    tokens = re.findall(r"\w+|[,;:.()]", lowered(prompt))
    units, sides = value_before(tokens, SIDE_UNITS[kind], SIDE_COUNTS), value_before(tokens, BASES, SHAPES)
    found |= ({"around": units} if units else {}) | ({"sides": sides} if sides else {})
    rgb, solid = cut_out(image)
    if not readable(solid):
        raise ValueError("The building could not be told apart from its background in this drawing.")
    around = found.get("around", usual["around"])
    fit = fit_building(rgb, solid, vivid(rgb) & solid, kind, around, ROUND if sides == 12 else FACETED)
    unsure = []
    if recognised(fit, kind):
        sizes, unsure = recipe_sizes(fit, kind, around)
        unsure += ["sides"] if fit.sides == 8 != sides else []
        found |= sizes | ({"sides": fit.sides} if fit.grounded else {}) | read_colours(rgb, solid, fit.regions)
    else:
        found |= read_colours(rgb, solid, {"body": solid, "base": solid, "core": solid})
    if "base" not in found and "body" in found:
        usual["base"] = found["body"]
    return usual | found, [name for name in usual if name not in found and (around or name != "side") or name in unsure], []
