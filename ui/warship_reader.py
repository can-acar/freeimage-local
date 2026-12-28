import inspect
import re

import numpy as np
from PIL import Image

from turret_reader import COUNTS, cut_out, hue_free_of_shade, lit_tone, lowered, readable, value_before
from warship_builder import BOW, RECIPE, STERN, TAIL, build_warship
from warship_measure import MOST_LOSS, NAMES, ROUGH, Fit, fit_warship, on_deck, recipe_sizes

ENGINES = re.compile(r"engines?|thrusters?|nozzles?|nacelles?|motor\w*|itici\w*")
ENGINE_COUNTS = COUNTS | {5: ("five", "5", "beş"), 6: ("six", "6", "altı"), 8: ("eight", "8", "sekiz")}
SQUARE = re.compile(r"\b(?:square|cub(?:e|ic)|box(?:y|es)?|rectangular|kare|küp|kutu|köşeli|dikdörtgen)\b")
ROUND = re.compile(r"\b(?:round|cylind(?:er|rical)|circular|tubular|yuvarlak|silindir\w*|dairesel)\b")
PHRASE_ENDS = re.compile(r"[,;:.()]|\b(?:and|with|above|over|below|under|beneath|behind|before|between|near|beside|next|around|at|on|in|by|from|ve|ile|üst\w*|alt|altında|arka\w*|yan\w*|ön\w*)\b")
DENIED = re.compile(r"\b(?:no|not|without|never)\s+(?:\w+\s+){0,2}$")
STEPS, LANES, LEAST_ALONG, LEAST_ACROSS = 40, 8, 0.3, 0.7


def engine_shape(phrases: list[str]) -> int | None:
    for phrase in phrases:
        named = [
            (abs(engine.start() - match.start()), square)
            for engine in ENGINES.finditer(phrase) for square, words in ((1, SQUARE), (0, ROUND)) for match in words.finditer(phrase)
            if not DENIED.search(phrase[:match.start()])
        ]
        if named:
            return min(named)[1]
    return None


def engine_words(prompt: str) -> dict[str, int]:
    phrases = PHRASE_ENDS.split(lowered(prompt))
    count = next(filter(None, (value_before(re.findall(r"\w+", phrase), ENGINES, ENGINE_COUNTS, 8) for phrase in phrases)), None)
    square = engine_shape(phrases)
    return ({"engines": count} if count else {}) | ({"square": square} if square is not None else {})


def read_colours(rgb: np.ndarray, solid: np.ndarray, fit: Fit) -> dict:
    rows, columns = np.nonzero(solid)
    pixels = rgb[rows, columns]
    vivid = np.ptp(pixels, axis=-1) > np.maximum(0.38 * pixels.max(-1), 60)
    body = lit_tone(pixels[~vivid] if vivid.mean() < 0.65 else pixels)
    out, along = on_deck(fit, solid, rows, columns)
    ahead = (along > TAIL + fit.sizes[NAMES.index("nacelle")] + 0.1) & (along < BOW) & (np.abs(out) < 1)
    marks = ahead & vivid & (np.linalg.norm(hue_free_of_shade(pixels) - hue_free_of_shade(body), axis=-1) > 0.25)
    found = {"body": body, "stripes": 0}
    if marks.sum() > 0.003 * len(pixels):
        cell = np.minimum(((along - STERN) / (BOW - STERN) * STEPS).astype(int), STEPS - 1), np.minimum((np.abs(out) * LANES).astype(int), LANES - 1)
        painted, there = np.zeros((STEPS, LANES)), np.zeros((STEPS, LANES))
        np.add.at(there, tuple(part[ahead] for part in cell), 1)
        np.add.at(painted, tuple(part[marks] for part in cell), 1)
        painted = painted > 0.12 * np.maximum(there, 1)
        edges = painted[there.any(1), LANES // 4:].any(1).mean() > LEAST_ALONG
        bands = not edges or painted.mean(1).max() > LEAST_ACROSS
        found |= {"stripes": int(edges) + 2 * int(bands), "paint": lit_tone(pixels[marks])}
    return {name: "#" + bytes(value.round().astype(int).tolist()).hex() if isinstance(value, np.ndarray) else value for name, value in found.items()}


def usual_recipe() -> dict:
    usual = {name: p.default for name, p in inspect.signature(build_warship).parameters.items() if name != "seed"}
    return {name: "#" + bytes(value).hex() if isinstance(value, tuple) else value for name, value in usual.items()}


def read_warship(image: Image.Image, prompt: str) -> tuple[dict, list[str], list[str]]:
    usual, found, limited = usual_recipe(), engine_words(prompt), []
    if "engines" in found:
        _, least, most = RECIPE["engines"]
        wanted, found["engines"] = found["engines"], min(max(found["engines"], least), most)
        limited = ["engines"] * (wanted != found["engines"])
    rgb, solid = cut_out(image)
    if not readable(solid):
        raise ValueError("The ship could not be told apart from its background in this drawing.")
    shapes = (found["square"],) if "square" in found else (0, 1)
    fits = [(square, fit_warship(rgb, solid, found.get("engines", usual["engines"]), bool(square))) for square in shapes]
    square, fit = min(fits, key=lambda pair: pair[1].loss)
    if fit.loss > MOST_LOSS:
        raise ValueError("This drawing does not look like a wedge-shaped warship, the only kind of ship that can be rebuilt in code so far.")
    sizes, moved = recipe_sizes(fit)
    found |= sizes | read_colours(rgb, solid, fit) | {"square": square}
    return usual | found, [name for name in usual if name not in found or name in ROUGH], limited + moved
