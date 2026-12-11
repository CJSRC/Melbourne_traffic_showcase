"""Local web service for the development scenario imagery tool.

Serves the three-panel page (index.html) at /tool. It fetches and stitches the satellite
imagery, holds the footprint library, paints the building massing into the photograph and
sends it, with the editable-region mask and the job's prompt, to the image model. The API key
stays on the server and never reaches the page.

Inputs: data/external_test_manifest.csv (footprint library) and data/pretrain_manifest.csv
(imagery URL template per year), both written by imagery_dataset.py; OPENAI_API_KEY and,
optionally, OPENAI_BASE_URL in the environment.
Outputs: generated images in the page; saved examples in examples/, edited prompts in
prompt_<mode>[_many].txt and panel snapshots in snapshots/, all beside this file.

    python server.py        then open http://127.0.0.1:8000/tool
"""

import base64
import io
import json
import math
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from flask import Flask, jsonify, request, send_from_directory
from PIL import Image

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
sys.path.insert(0, str(HERE.parent / "00_common"))

import massing_generation as base  # noqa: E402
from inline_solid_massing import call_single  # noqa: E402
from prompts import GROUNDS, MODES  # noqa: E402
import imagery_dataset as build_data  # noqa: E402
from imagery_dataset import stitch_patch  # noqa: E402
from footprint_validation import iter_polygons  # noqa: E402

EXTERNAL = DATA / "external_test_manifest.csv"
PRETRAIN = DATA / "pretrain_manifest.csv"

app = Flask(__name__, static_folder=str(HERE), static_url_path="")

# Roof and walls are told apart by hue, not brightness: neither colour occurs at this
# saturation in Melbourne satellite imagery, so the block cannot be read as something already there.
ROOF_COLOUR = (105, 195, 225)      # light blue, the plane facing the sky
WALL_COLOUR = (200, 110, 70)       # burnt orange, the faces the lean exposes

# Ways of drawing the same prism. Each style carries the colour words the prompt uses for its
# roof and walls, so the wording always names what was painted.
STYLES = {
    "colour": {"roof": ROOF_COLOUR, "wall": WALL_COLOUR, "shading": 0.28, "edges": True,
               "roof_word": "blue", "wall_word": "orange",
               "label": "colour + edges"},
    "grey": {"roof": (205, 205, 205), "wall": (120, 120, 120), "shading": 0.0,
             "edges": False, "roof_word": "light grey", "wall_word": "dark grey",
             "label": "all grey"},
    "colour_noedge": {"roof": ROOF_COLOUR, "wall": WALL_COLOUR, "shading": 0.28,
                      "edges": False, "roof_word": "blue", "wall_word": "orange",
                      "label": "colour, no edges"},
    "yellow_noedge": {"roof": ROOF_COLOUR, "wall": (230, 195, 60), "shading": 0.28,
                      "edges": False, "roof_word": "blue", "wall_word": "yellow",
                      "label": "yellow walls, no edges"},
    # Orange walls can read as roofs (terracotta, brick and rusted metal are orange from
    # above); magenta has no counterpart in satellite imagery.
    "magenta": {"roof": ROOF_COLOUR, "wall": (225, 60, 190), "shading": 0.28, "edges": True,
                "roof_word": "blue", "wall_word": "magenta",
                "label": "blue roof, magenta walls"},
    "magenta_green": {"roof": (60, 235, 120), "wall": (225, 60, 190), "shading": 0.28,
                      "edges": True, "roof_word": "green", "wall_word": "magenta",
                      "label": "green roof, magenta walls"},
    # Walls darker than the roof, as in a photograph, where an oblique facade faces sideways
    # and sits in its own shade.
    "dark_walls": {"roof": (150, 225, 255), "wall": (120, 30, 100), "shading": 0.28,
                   "edges": True, "roof_word": "pale blue", "wall_word": "dark purple",
                   "label": "pale roof, dark walls"},
}


def style_of(name: str) -> dict:
    return STYLES.get(name or "colour", STYLES["colour"])


def name_colours(text: str, style: dict) -> str:
    """Keep the prompt's colour words in step with what was actually painted."""
    text = re.sub(r"\bblue\b", style["roof_word"], text)
    return re.sub(r"\borange\b", style["wall_word"], text)


def load_library() -> list[dict]:
    """Footprint library: each development as a polygon in metres east/south of the scene centre.

    Matches rasterize_footprint: iter_polygons yields (lat, lon), and the scene is centred on
    the manifest centroid, not on the mean of the ring's vertices.
    """
    frame = pd.read_csv(EXTERNAL).drop_duplicates("development_key")
    entries = []
    for _, row in frame.iterrows():
        try:
            rings = [ring for polygon in iter_polygons(json.loads(str(row.geometry_geojson)))
                     for ring in polygon[:1]]
        except Exception:  # noqa: BLE001
            continue
        if not rings:
            continue
        latitude = float(row.centroid_latitude)
        longitude = float(row.centroid_longitude)
        metres_per_lon = 111_320.0 * math.cos(math.radians(latitude))
        entries.append({
            "key": str(row.development_key),
            "height_m": round(float(row.metadata_height_m), 1),
            "area_m2": round(float(row.footprint_area_m2)),
            "longitude": longitude, "latitude": latitude,
            "use": "mixed use" if float(row.metadata_commercial_m2 or 0) > 0 else "residential",
            "polygon_m": [[round((lon - longitude) * metres_per_lon, 2),
                           round((latitude - lat) * 111_320.0, 2)] for lat, lon in rings[0]],
        })
    return sorted(entries, key=lambda e: -e["height_m"])


LIBRARY = load_library()
TEMPLATES = pd.read_csv(PRETRAIN).groupby("target_year").imagery_url_template.first().to_dict()

# An edited prompt is saved beside the server and takes precedence over the built-in wording.
PROMPT_FILE = HERE / "prompt.txt"
PROMPT_MANY_FILE = HERE / "prompt_many.txt"
EXAMPLES = HERE / "examples"


def prompt_slot(mode: str, many: bool) -> tuple[Path, str]:
    """Which file holds this job's wording, and what it falls back to."""
    spec = MODES.get(mode) or MODES["add"]
    if many and spec["many"]:
        return HERE / f"prompt_{mode}_many.txt", spec["many"]
    return HERE / f"prompt_{mode}.txt", spec["prompt"]


def current_prompt(many: bool = False, mode: str = "add") -> str:
    path, fallback = prompt_slot(mode, many)
    if path.is_file():
        text = path.read_text(encoding="utf-8").strip()
        if text:
            return text
    return fallback


def unwrap(text: str) -> str:
    """Join lines broken inside sentences; keep paragraph breaks and bullet boundaries."""
    paragraphs = []
    for paragraph in text.split("\n\n"):
        lines, buffer = [], []
        for line in paragraph.split("\n"):
            if line.lstrip().startswith("- ") and buffer:
                lines.append(" ".join(buffer))
                buffer = [line.strip()]
            else:
                buffer.append(line.strip())
        if buffer:
            lines.append(" ".join(buffer))
        paragraphs.append("\n".join(" ".join(l.split()) for l in lines))
    return "\n\n".join(paragraphs)


def check_prompt(text: str, many: bool = False) -> str:
    """Reject a wording that would fail to format at generation time."""
    fields = {"count": 3, "buildings": "- 40 m tall", "height": 100.0, "storeys": 31,
              "area": 1000.0, "use": "residential", "existing": 52.0, "shift": 14.0,
              "bearing": "north-east", "lean": 8.0, "ground": GROUNDS[0], "ratio": 2.0,
              "roof_word": "blue", "wall_word": "orange"}
    try:
        text.format(**fields)
    except (KeyError, IndexError, ValueError) as exc:
        available = ", ".join(f"{{{name}}}" for name in fields)
        raise ValueError(f"{type(exc).__name__}: {exc}. Only {available} are available here, "
                         f"and a literal brace must be doubled as {{{{ or }}}}.") from exc
    return text


def describe(blocks: list) -> str:
    """One line per building, in the order they were placed rather than painted."""
    return "\n".join(
        f"- {float(b['height_m']):.0f} m tall, footprint {float(b['area_m2']):.0f} square "
        f"metres, land use {b.get('use') or 'residential'}" for b in blocks)


@app.get("/api/prompt")
def get_prompt():
    many = request.args.get("many") == "1"
    mode = request.args.get("mode") or "add"
    text = current_prompt(many, mode)
    path, _ = prompt_slot(mode, many)
    return jsonify({"prompt": text, "edited": path.is_file(), "words": len(text.split()),
                    "mode": mode,
                    "grounds": GROUNDS,
                    "modes": [{"name": k, "label": v["label"], "many": v["many"] is not None,
                               "needs_existing": v["needs_existing"],
                               "needs_ground": v["needs_ground"], "paints": v["paint"]}
                              for k, v in MODES.items()]})


@app.post("/api/prompt")
def set_prompt():
    payload = request.get_json() or {}
    many = bool(payload.get("many"))
    path, fallback = prompt_slot(str(payload.get("mode") or "add"), many)
    if payload.get("reset"):
        path.unlink(missing_ok=True)
        return jsonify({"prompt": fallback, "edited": False, "words": len(fallback.split())})
    text = payload.get("prompt", "")
    try:
        check_prompt(text, many)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    path.write_text(text.strip(), encoding="utf-8")
    return jsonify({"prompt": text.strip(), "edited": True, "words": len(text.split())})


@app.post("/api/examples")
def save_example():
    """Save a generated image with its massing, settings and the prompt that produced it."""
    payload = request.get_json()
    EXAMPLES.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    name = "".join(c for c in str(payload.get("name") or "") if c.isalnum() or c in "-_")
    example_id = f"{stamp}{'-' + name if name else ''}"
    for field in ("image", "massing"):
        blob = payload.get(field)
        if blob:
            (EXAMPLES / f"{example_id}_{field}.png").write_bytes(
                base64.b64decode(blob.split(",")[-1]))
    meta = {k: payload.get(k) for k in
            ("key", "height_m", "lean_deg", "azimuth_deg", "metres_per_px", "size_m",
             "year", "footprint_area_m2", "outside_roi_delta", "note")}
    many = bool(payload.get("many"))
    mode = str(payload.get("mode") or "add")
    meta.update({"id": example_id, "saved_at": stamp, "mode": mode, "many": many,
                 "prompt": payload.get("prompt") or current_prompt(many, mode)})
    (EXAMPLES / f"{example_id}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return jsonify({"id": example_id, "count": len(list(EXAMPLES.glob("*.json")))})


@app.get("/api/examples")
def list_examples():
    if not EXAMPLES.is_dir():
        return jsonify({"items": []})
    items = []
    for path in sorted(EXAMPLES.glob("*.json"), reverse=True):
        try:
            items.append(json.loads(path.read_text(encoding="utf-8")))
        except Exception:  # noqa: BLE001
            continue
    return jsonify({"items": items})


@app.get("/api/examples/<example_id>/<field>.png")
def example_image(example_id: str, field: str):
    safe = "".join(c for c in example_id if c.isalnum() or c in "-_")
    if field not in ("image", "massing"):
        return jsonify({"error": "unknown field"}), 404
    return send_from_directory(EXAMPLES, f"{safe}_{field}.png")


@app.delete("/api/examples/<example_id>")
def delete_example(example_id: str):
    safe = "".join(c for c in example_id if c.isalnum() or c in "-_")
    removed = 0
    for path in EXAMPLES.glob(f"{safe}*"):
        path.unlink(missing_ok=True)
        removed += 1
    return jsonify({"removed": removed})

# One model call at a time, so requests from several tabs queue rather than compete.
_model_lock = threading.Lock()


def paced_call(image, roi, prompt):
    """One call at a time, generously timed -- these run sixty to eighty seconds."""
    with _model_lock:
        started = time.time()
        result = call_single(image, roi, prompt, retries=4, timeout=1200,
                             log=lambda line: print(f"  model: {line}", flush=True))
        print(f"  model: returned after {time.time() - started:.0f}s", flush=True)
        return result


@app.get("/tool")
def index():
    return send_from_directory(HERE, "index.html")


@app.get("/api/footprints")
def footprints():
    return jsonify({"items": LIBRARY, "years": sorted(TEMPLATES),
                    "styles": [{"name": k, "label": v["label"], "roof": v["roof"],
                                "wall": v["wall"], "shading": v["shading"],
                                "edges": v["edges"]} for k, v in STYLES.items()]})


# Tiles never change for a given year and position, and neighbouring patches share most of
# them, so they are cached, and a patch's missing tiles are fetched concurrently before
# stitch_patch, which fetches one tile at a time, assembles the picture.
_tiles: dict[str, Image.Image] = {}
_tile_lock = threading.Lock()
_original_fetch_tile = build_data.fetch_tile


def cached_fetch_tile(url: str, timeout: int) -> Image.Image:
    with _tile_lock:
        hit = _tiles.get(url)
    if hit is not None:
        return hit
    tile = _original_fetch_tile(url, timeout)
    with _tile_lock:
        if len(_tiles) > 3000:                    # a few hundred MB at 256px RGB
            _tiles.clear()
        _tiles[url] = tile
    return tile


build_data.fetch_tile = cached_fetch_tile


def warm_tiles(longitude: float, latitude: float, size_m: float, year: int) -> None:
    """Fetch the tiles this patch needs concurrently, with the indices stitch_patch uses."""
    zoom, tile_size = 18, build_data.TILE_SIZE
    tile_x, tile_y = build_data.lonlat_to_tile_fraction(longitude, latitude, zoom)
    span = size_m / build_data.ground_resolution_m_per_pixel(latitude, zoom)
    centre_x, centre_y = tile_x * tile_size, tile_y * tile_size
    half = span / 2.0
    urls = []
    for row in range(int(math.floor((centre_y - half) / tile_size)),
                     int(math.floor((centre_y + half - 1) / tile_size)) + 1):
        for column in range(int(math.floor((centre_x - half) / tile_size)),
                            int(math.floor((centre_x + half - 1) / tile_size)) + 1):
            urls.append(TEMPLATES[year].format(
                z=zoom, zoom=zoom, x=column, y=row, TileMatrixSet="default028mm",
                TileMatrix=zoom, TileRow=row, TileCol=column))
    missing = [u for u in urls if u not in _tiles]
    if not missing:
        return
    with ThreadPoolExecutor(max_workers=8) as pool:
        for future in [pool.submit(cached_fetch_tile, u, 90) for u in missing]:
            try:
                future.result()
            except Exception:  # noqa: BLE001
                pass                              # stitch_patch will retry it serially


@app.get("/api/scene")
def scene():
    longitude = float(request.args.get("lon"))
    latitude = float(request.args.get("lat"))
    size_m = float(request.args.get("size_m", 400))
    pixels = int(request.args.get("px", 1400))
    year = int(request.args.get("year", max(TEMPLATES)))
    started = time.time()
    warm_tiles(longitude, latitude, size_m, year)
    image = stitch_patch(longitude=longitude, latitude=latitude, patch_size_m=size_m,
                         output_size_px=pixels, zoom=18,
                         url_template=TEMPLATES[year], timeout=90)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    print(f"  scene: {size_m:.0f} m {year} in {time.time() - started:.1f}s "
          f"({len(_tiles)} tiles cached)", flush=True)
    return app.response_class(buffer.getvalue(), mimetype="image/png")


def face_shade(colour, cosine: float, strength: float):
    """Lighten a wall that faces the sensor, darken one that turns away."""
    factor = 1.0 + strength * cosine
    return tuple(int(min(255, max(0, round(channel * factor)))) for channel in colour)


def paint(scene_rgb: np.ndarray, blocks: list, metres_per_px: float, azimuth_deg: float,
          lean_deg: float, style_name: str = "colour", draw: str = "solid"):
    """Paint every block into the photograph, far to near along the viewing direction.

    Each block is drawn complete before the next, so a nearer block covers the walls of one
    behind it. Returns the painted image and the mask of all blocks.
    """
    radians = math.radians(azimuth_deg)
    towards_sensor = np.array([-math.cos(radians), -math.sin(radians)])
    painted = scene_rgb.copy()
    solid = np.zeros(scene_rgb.shape[:2], dtype=np.uint8)

    def depth(block):
        return float(np.dot(np.asarray(block["polygon_px"], dtype=np.float64).mean(axis=0),
                            towards_sensor))

    for block in sorted(blocks, key=depth):
        polygon = np.asarray(block["polygon_px"], dtype=np.float32)
        # An alteration shows both states: the existing building outlined at its current
        # height, and the shape it becomes, filled.
        existing = float(block.get("existing_m") or 0.0)
        if draw == "solid+wire" and existing > 0:
            paint_one(painted, solid, polygon, existing, metres_per_px, radians,
                      math.radians(lean_deg), towards_sensor, style_of(style_name), "wire")
        # A demolition is drawn as a wireframe, so the building to be removed stays visible.
        paint_one(painted, solid, polygon, float(block["height_m"]), metres_per_px, radians,
                  math.radians(lean_deg), towards_sensor, style_of(style_name),
                  "solid" if draw == "solid+wire" else draw)
    return painted, solid.astype(bool)


def paint_one(painted: np.ndarray, solid: np.ndarray, polygon_px: np.ndarray, height_m: float,
              metres_per_px: float, radians: float, lean_radians: float,
              towards_sensor: np.ndarray, style: dict, draw: str = "solid"):
    """Draw one block: the roof plane and the walls the lean exposes, or its wireframe.

    Each wall is shaded by how it faces the sensor, so adjacent facets stay distinct without
    drawing lines on them.
    """
    shading = style["shading"]
    shift = height_m * math.tan(lean_radians) / metres_per_px
    offset = np.array([shift * math.cos(radians), shift * math.sin(radians)])

    top = polygon_px + offset
    base = polygon_px.astype(np.int32)

    footprint = np.zeros(solid.shape, dtype=np.uint8)
    cv2.fillPoly(footprint, [base], 1)
    solid[footprint.astype(bool)] = 1

    # Footprints come in either winding; the sign of the shoelace area orients the outward
    # normals.
    shoelace = float(sum(polygon_px[i][0] * polygon_px[(i + 1) % len(polygon_px)][1]
                         - polygon_px[(i + 1) % len(polygon_px)][0] * polygon_px[i][1]
                         for i in range(len(polygon_px))))
    winding = 1.0 if shoelace >= 0 else -1.0
    normals = []
    for index in range(len(polygon_px)):
        nxt = (index + 1) % len(polygon_px)
        edge = polygon_px[nxt] - polygon_px[index]
        length = float(np.hypot(*edge)) or 1.0
        normal = np.array([edge[1], -edge[0]]) / length * winding
        normals.append(normal)
        cosine = float(np.dot(normal, towards_sensor))
        quad = np.array([polygon_px[index], polygon_px[nxt], top[nxt], top[index]],
                        dtype=np.int32)
        cv2.fillPoly(solid, [quad], 1)
        if draw != "solid":
            continue
        # Only walls facing the sensor are painted; a wall facing away is hidden behind the
        # solid, and the front walls plus the roof cover the whole silhouette.
        if cosine <= 0:
            continue
        cv2.fillPoly(painted, [quad], face_shade(style["wall"], cosine, shading))
    cv2.fillPoly(solid, [top.astype(np.int32)], 1)
    if draw == "wire":
        # footprint, roof outline, and the vertical edges that can be seen -- enough to say
        # which building and how tall, while leaving it visible underneath
        thickness = max(2, int(round(solid.shape[0] / 420)))
        cv2.polylines(painted, [base], True, style["wall"], thickness, cv2.LINE_AA)
        cv2.polylines(painted, [top.astype(np.int32)], True, style["roof"], thickness,
                      cv2.LINE_AA)
        facing = [float(np.dot(normals[i], towards_sensor)) > 0
                  for i in range(len(polygon_px))]
        for index in range(len(polygon_px)):
            if not (facing[index] or facing[index - 1]):
                continue
            cv2.line(painted, tuple(base[index]), tuple(top[index].astype(int)),
                     style["wall"], thickness, cv2.LINE_AA)
        return
    if draw != "solid":
        return
    cv2.fillPoly(painted, [top.astype(np.int32)], style["roof"])

    # Edges only at visible corners, where at least one of the two walls meeting there faces
    # the sensor.
    if not style["edges"]:
        return
    edge_colour = tuple(int(channel * 0.62) for channel in style["wall"])
    facing = [float(np.dot(normals[i], towards_sensor)) > 0 for i in range(len(polygon_px))]
    for index in range(len(polygon_px)):
        if not (facing[index] or facing[index - 1]):
            continue
        cv2.line(painted, tuple(base[index]), tuple(top[index].astype(int)),
                 edge_colour, 1, cv2.LINE_AA)


def blocks_of(payload: dict, metres_per_px: float) -> list[dict]:
    """Accept a list of buildings, or a single-building payload."""
    raw = payload.get("blocks") or [{"polygon_px": payload["polygon_px"],
                                     "height_m": payload["height_m"],
                                     "use": payload.get("use")}]
    blocks = []
    for item in raw:
        polygon = np.asarray(item["polygon_px"], dtype=np.float32)
        blocks.append({"polygon_px": polygon, "height_m": float(item["height_m"]),
                       "existing_m": float(item.get("existing_m")
                                           or payload.get("existing_m") or 0.0),
                       "use": item.get("use") or payload.get("use") or "residential",
                       "area_m2": float(cv2.contourArea(polygon)) * metres_per_px ** 2})
    return blocks


@app.post("/api/massing")
def massing_preview():
    """Preview only -- no model call, so the sliders stay responsive."""
    payload = request.get_json()
    scene_rgb = decode_scene(payload)
    metres_per_px = float(payload["metres_per_px"])
    spec = MODES.get(str(payload.get("mode") or "add")) or MODES["add"]
    painted, _ = paint(scene_rgb, blocks_of(payload, metres_per_px), metres_per_px,
                       float(payload["azimuth_deg"]), float(payload["lean_deg"]),
                       style_name=str(payload.get("style") or "colour"), draw=spec["paint"])
    return jsonify({"image": encode(Image.fromarray(painted))})


def decode_scene(payload: dict) -> np.ndarray:
    raw = base64.b64decode(payload["scene_png"].split(",")[-1])
    return np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"))


def encode(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


@app.post("/api/snapshot")
def snapshot():
    """Write a panel exactly as the browser drew it."""
    payload = request.get_json()
    name = "".join(c for c in str(payload.get("name", "panel")) if c.isalnum() or c in "-_")
    target = HERE / "snapshots" / f"{name or 'panel'}.png"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(base64.b64decode(payload["image"].split(",")[-1]))
    return jsonify({"saved": str(target)})


@app.post("/api/generate")
def generate():
    payload = request.get_json()
    scene_rgb = decode_scene(payload)
    metres_per_px = float(payload["metres_per_px"])
    blocks = blocks_of(payload, metres_per_px)

    style_name = str(payload.get("style") or "colour")
    mode = str(payload.get("mode") or "add")
    spec = MODES.get(mode) or MODES["add"]
    painted, solid = paint(scene_rgb, blocks, metres_per_px,
                           float(payload["azimuth_deg"]), float(payload["lean_deg"]),
                           style_name=style_name, draw=spec["paint"])
    # The editable region must reach the longest shadow to be cast or removed, so the taller
    # of the new and the existing height sets its radius.
    tallest = max(max(float(block["height_m"]), float(block.get("existing_m") or 0.0))
                  for block in blocks)
    radius = int(math.ceil(base.shadow_budget_m(tallest) / metres_per_px)) + 8
    roi = base.shadow_region(solid, radius)

    style = style_of(style_name)
    many = len(blocks) > 1 and spec["many"] is not None
    one = blocks[0]
    lean = float(payload["lean_deg"])
    # How far the roof sits from the footprint, and in which compass direction (the frame is
    # north-up).
    shift = one["height_m"] * math.tan(math.radians(lean))
    compass = ["east", "south-east", "south", "south-west", "west", "north-west", "north",
               "north-east"]
    bearing = compass[int(round(float(payload["azimuth_deg"]) % 360 / 45)) % 8]
    fields = {"count": len(blocks), "buildings": describe(blocks),
              "height": one["height_m"], "area": sum(b["area_m2"] for b in blocks),
              "storeys": max(int(round(one["height_m"] / 3.2)), 1), "use": one["use"],
              "existing": float(one.get("existing_m") or 0.0),
              "shift": shift, "bearing": bearing, "lean": lean,
              "ratio": (float(one.get("existing_m") or 0.0) / one["height_m"]
                        if one["height_m"] > 0 else 1.0),
              "ground": str(payload.get("ground") or GROUNDS[0]),
              # the prompts name the faces by placeholder rather than by a literal colour,
              # so a change of massing style reaches the wording without a regex
              "roof_word": style["roof_word"], "wall_word": style["wall_word"]}
    prompt = name_colours(unwrap(current_prompt(many=many, mode=mode)), style).format(**fields)

    original_render = base.RENDER
    base.RENDER = scene_rgb.shape[0]
    try:
        generated, error = paced_call(Image.fromarray(painted), roi, prompt)
    finally:
        base.RENDER = original_render
    if generated is None:
        return jsonify({"error": error}), 502

    merged = base.blend_into_scene(Image.fromarray(scene_rgb), generated, roi)
    outside = float(np.abs(merged.astype(np.float32)
                           - scene_rgb.astype(np.float32))[~roi].mean())
    return jsonify({
        "image": encode(base.watermark(Image.fromarray(merged))),
        "massing": encode(Image.fromarray(painted)),
        "outside_roi_delta": outside,
        "roi_fraction": float(roi.mean()),
        "footprint_area_m2": round(sum(block["area_m2"] for block in blocks)),
        "buildings": len(blocks),
        "mode": mode,
        "many": many,
        "prompt": prompt,
    })


if __name__ == "__main__":
    if "OPENAI_API_KEY" not in os.environ:
        sys.exit("set OPENAI_API_KEY before starting the server")
    port = int(os.environ.get("PORT", "8000"))
    print(f"{len(LIBRARY)} footprints loaded; imagery years {sorted(TEMPLATES)}")
    print(f"open http://127.0.0.1:{port}/tool")
    app.run(host="127.0.0.1", port=port, debug=False, threaded=True)
