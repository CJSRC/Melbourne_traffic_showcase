"""Massing helpers for the scenario imagery tool, and a batch script that renders scenarios.

The image model receives the satellite scene and the building solid (roof plane and the
facades the viewing lean exposes) and casts the shadow from the scene's own light. Melbourne
lies outside the tropics, so shadows always fall in the southern half, and the editable
region (ROI) is a half-disc swept southwards from the building. server.py and
inline_solid_massing.py import the geometry, request and blending helpers from here.

Inputs: data/external_test_manifest.csv and data/pretrain_manifest.csv; OPENAI_API_KEY, and
optionally OPENAI_BASE_URL. Outputs: scene, massing and generated image per development and
height factor, and records.json, in massing_output/.

    python massing_generation.py --developments X0008015 --heights 0.5 1.0 2.0
"""

import argparse
import base64
import json
import math
import os
import sys
import time
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import requests
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "00_common"))

from imagery_dataset import rasterize_footprint, stitch_patch  # noqa: E402

# OPENAI_BASE_URL selects another OpenAI-compatible endpoint.
EDITS_URL = os.environ.get(
    "OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/") + "/images/edits"
MODEL = "gpt-image-2-2026-04-21"
EXTERNAL = HERE / "data" / "external_test_manifest.csv"
PRETRAIN = HERE / "data" / "pretrain_manifest.csv"
OUT_ROOT = HERE / "massing_output"
RENDER = 1024
QUALITY = "medium"

LEAN_DEGREES = 15.0
LEAN_AZIMUTH_DEGREES = 315.0
MIN_SUN_ELEVATION_DEGREES = 45.0   # lowest sun assumed; sizes the shadow region only

PROMPT = """Render the supplied grey massing block as it would appear in this satellite photograph.

The first image is an overhead satellite view of a site in Melbourne with the development
parcel erased. The second image is a geometric massing study of the approved building at
the correct scale, position and viewing lean: light grey is the roof plane, mid grey are
the visible facades. It deliberately carries no shadow.

Reproduce that geometry exactly -- same roof outline, same facade faces, same footprint
position -- and give it photographic substance: roof plant and services, parapets, glazing
and material on the facades, and the grain, sharpness, colour balance and haze of the
surrounding photograph.

Then cast its shadow yourself. Read the lighting off the real buildings already in the
frame: every existing shadow runs the same direction, and its length relative to its
building's height tells you the sun elevation. The new building is {height:.0f} m tall --
compare it with the neighbours whose shadows you can see, and give it a shadow of matching
direction and proportionate length. Getting the shadow consistent with the rest of the
scene matters more than any other single cue.

The building is about {storeys} storeys, footprint {area:.0f} square metres, land use
{use}.

Everything outside the erased region stays pixel-identical. Add no outline, label or
annotation anywhere."""


def png_bytes(image: Image.Image) -> bytes:
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def lean_vector(height_m: float) -> np.ndarray:
    """Roof offset (east, south) in metres for a building of this height."""
    lean = height_m * math.tan(math.radians(LEAN_DEGREES))
    return np.array([lean * math.cos(math.radians(LEAN_AZIMUTH_DEGREES)),
                     lean * math.sin(math.radians(LEAN_AZIMUTH_DEGREES))])


def shadow_budget_m(height_m: float) -> float:
    """Longest shadow, in metres, the building can cast at the lowest assumed sun."""
    return height_m / math.tan(math.radians(MIN_SUN_ELEVATION_DEGREES))


def southern_half_disc(radius_px: int) -> np.ndarray:
    """Structuring element that grows a mask southwards, where Melbourne shadows fall."""
    size = 2 * radius_px + 1
    yy, xx = np.mgrid[-radius_px:radius_px + 1, -radius_px:radius_px + 1]
    # cv2.dilate reflects the element (dst(p) = max over k of src(p + k)), so the northern
    # half is kept to grow the mask south
    return (((xx ** 2 + yy ** 2) <= radius_px ** 2) & (yy <= 0)).astype(np.uint8)


def shadow_region(solid: np.ndarray, radius_px: int, factor: int = 4) -> np.ndarray:
    """Southward shadow region of a solid, dilated on a grid `factor` times coarser for speed."""
    # the coarse radius is rounded up so the region stays a superset of the exact one, and
    # the solid is added back at full resolution
    small = cv2.resize(solid.astype(np.uint8), None, fx=1 / factor, fy=1 / factor,
                       interpolation=cv2.INTER_AREA) > 0
    grown = cv2.dilate(small.astype(np.uint8),
                       southern_half_disc(int(math.ceil(radius_px / factor)) + 1))
    upsampled = cv2.resize(grown, (solid.shape[1], solid.shape[0]),
                           interpolation=cv2.INTER_NEAREST) > 0
    return upsampled | solid.astype(bool)


def plan_patch(footprint_width_m: float, height_m: float,
               context_ratio: float) -> tuple[float, np.ndarray]:
    """Patch size and centre offset (m) that hold the footprint, its lean and its shadow."""
    lean = lean_vector(height_m)
    shadow = shadow_budget_m(height_m)
    half = footprint_width_m / 2.0
    corners = np.array([[-half, -half], [half, -half], [half, half], [-half, half]])
    # shadow may fall anywhere in the southern half: east, south, or west of the footprint
    southern = np.vstack([corners + [shadow, 0], corners + [0, shadow], corners + [-shadow, 0]])
    points = np.vstack([corners, corners + lean, southern])
    low, high = points.min(axis=0), points.max(axis=0)
    return float(max(high - low)) * context_ratio, (low + high) / 2.0


def shift_lonlat(longitude: float, latitude: float, offset_m: np.ndarray) -> tuple[float, float]:
    """Move a point by an (east, south) offset in metres."""
    east, south = float(offset_m[0]), float(offset_m[1])
    return (longitude + east / (111_320.0 * math.cos(math.radians(latitude))),
            latitude - south / 110_540.0)


def polygons_of(mask: np.ndarray) -> list[np.ndarray]:
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    return [c.reshape(-1, 2).astype(np.float32) for c in contours if len(c) >= 3]


def render_massing(mask: np.ndarray, height_m: float, metres_per_px: float) -> np.ndarray:
    """Building solid only: roof plane plus the facades the lean exposes. No shadow."""
    lean = lean_vector(height_m) / metres_per_px
    canvas = np.zeros((*mask.shape, 3), dtype=np.uint8)
    for polygon in polygons_of(mask):
        top = polygon + lean
        for index in range(len(polygon)):
            nxt = (index + 1) % len(polygon)
            cv2.fillPoly(canvas, [np.array([polygon[index], polygon[nxt], top[nxt], top[index]],
                                           dtype=np.int32)], (120, 120, 125))
        cv2.fillPoly(canvas, [top.astype(np.int32)], (205, 205, 208))
    return canvas


def call(scene: Image.Image, massing: Image.Image, roi: np.ndarray, prompt: str,
         retries: int = 4, timeout: int = 900) -> tuple[Image.Image | None, str]:
    """Send scene, massing and ROI mask to the image edits endpoint; return (image, error)."""
    alpha = np.where(roi, 0, 255).astype(np.uint8)
    rgba = np.zeros((*alpha.shape, 4), dtype=np.uint8)
    rgba[..., 3] = alpha
    files = [("image[]", ("scene.png", png_bytes(scene), "image/png")),
             ("image[]", ("massing.png", png_bytes(massing), "image/png")),
             ("mask", ("mask.png", png_bytes(Image.fromarray(rgba)), "image/png"))]
    data = {"model": MODEL, "prompt": prompt, "n": "1", "size": f"{RENDER}x{RENDER}",
            "quality": QUALITY}
    last = ""
    for attempt in range(retries):
        try:
            response = requests.post(
                EDITS_URL, headers={"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"},
                files=files, data=data, timeout=timeout)
            if response.status_code == 200:
                entry = response.json().get("data", [{}])[0]
                if entry.get("b64_json"):
                    return Image.open(
                        BytesIO(base64.b64decode(entry["b64_json"]))).convert("RGB"), ""
                last = f"no b64_json: {list(entry.keys())}"
            else:
                last = f"HTTP {response.status_code}"
        except Exception as exc:  # noqa: BLE001
            last = type(exc).__name__
        time.sleep(8 * (attempt + 1))
    return None, last


def blend_into_scene(scene: Image.Image, generated: Image.Image,
                     roi: np.ndarray, feather_px: int = 24) -> np.ndarray:
    """Merge the generated image into the scene inside the ROI; pixels outside stay as they are."""
    original = np.asarray(scene, dtype=np.float32)
    painted = np.asarray(generated.resize(scene.size, Image.Resampling.LANCZOS),
                         dtype=np.float32)
    # colour-match the painted region to what the scene looked like there
    for channel in range(3):
        source, target = painted[..., channel][roi], original[..., channel][roi]
        if source.size < 16:
            continue
        scale = (target.std() + 1e-6) / (source.std() + 1e-6)
        painted[..., channel][roi] = (source - source.mean()) * scale + target.mean()
    # feather the ROI edge; the taper lives inside the ROI so outside stays untouched
    distance = cv2.distanceTransform(roi.astype(np.uint8), cv2.DIST_L2, 5)
    alpha = np.clip(distance / max(feather_px, 1), 0.0, 1.0)[..., None]
    merged = original * (1.0 - alpha) + np.clip(painted, 0, 255) * alpha
    return merged.astype(np.uint8)


def watermark(image: Image.Image) -> Image.Image:
    """Mark the image as synthetic with a banner along its bottom edge."""
    marked = image.copy()
    draw = ImageDraw.Draw(marked)
    try:
        font = ImageFont.truetype("arial.ttf", max(marked.size[0] // 40, 11))
    except OSError:
        font = ImageFont.load_default()
    draw.rectangle([0, marked.size[1] - 30, marked.size[0], marked.size[1]], fill=(0, 0, 0))
    draw.text((5, marked.size[1] - 26), "SYNTHETIC - AI GENERATED", fill=(255, 90, 90), font=font)
    return marked


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--developments", nargs="+", default=["X0008015", "X0011004"])
    parser.add_argument("--heights", nargs="+", type=float, default=[0.5, 1.0, 2.0])
    parser.add_argument("--context-ratio", type=float, default=1.8)
    args = parser.parse_args()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    external = pd.read_csv(EXTERNAL).drop_duplicates("development_key")
    templates = pd.read_csv(PRETRAIN).groupby("target_year").imagery_url_template.first().to_dict()
    records = []

    for key in args.developments:
        rows = external[external.development_key.astype(str) == key]
        if rows.empty:
            continue
        row = rows.iloc[0]
        before_year = [y for y in sorted(templates) if y < int(row.completion_year)][-1]
        sample_dir = OUT_ROOT / key
        sample_dir.mkdir(parents=True, exist_ok=True)
        base_height = float(row.metadata_height_m)
        footprint_width = math.sqrt(max(float(row.footprint_area_m2), 1.0))
        geometry = json.loads(str(row.geometry_geojson))

        tallest = base_height * max(args.heights)
        patch_m, centre = plan_patch(footprint_width, tallest, args.context_ratio)
        longitude, latitude = shift_lonlat(float(row.centroid_longitude),
                                           float(row.centroid_latitude), centre)
        metres_per_px = patch_m / RENDER
        scene = stitch_patch(longitude=longitude, latitude=latitude, patch_size_m=patch_m,
                             output_size_px=RENDER, zoom=18,
                             url_template=templates[before_year], timeout=90)
        footprint = rasterize_footprint(geometry, latitude=latitude, longitude=longitude,
                                        patch_size_m=patch_m, shape_hw=(RENDER, RENDER))
        scene.save(sample_dir / "scene.png")
        print(f"\n{key}: frame {patch_m:.0f} m ({metres_per_px:.2f} m/px), "
              f"tallest case {tallest:.0f} m", flush=True)

        for factor in args.heights:
            height = base_height * factor
            massing = render_massing(footprint, height, metres_per_px)
            radius = int(math.ceil(shadow_budget_m(height) / metres_per_px)) + 8
            roi = cv2.dilate(massing.any(axis=2).astype(np.uint8),
                             southern_half_disc(radius)).astype(bool)
            roi_fraction = float(roi.mean())
            Image.fromarray(massing).save(sample_dir / f"massing_x{factor:g}_{height:.0f}m.png")

            prompt = PROMPT.format(height=height, storeys=max(int(round(height / 3.2)), 1),
                                   area=float(row.footprint_area_m2),
                                   use="mixed use" if float(row.metadata_commercial_m2 or 0) > 0
                                   else "residential")
            print(f"  x{factor:g} = {height:.0f} m | shadow budget "
                  f"{shadow_budget_m(height):.0f} m | ROI {roi_fraction:.1%}", flush=True)
            generated, error = call(scene, Image.fromarray(massing), roi, prompt)
            if generated is None:
                print(f"    FAILED: {error}", flush=True)
                records.append({"development_key": key, "factor": factor, "height_m": height,
                                "status": "failed", "error": error})
                continue
            merged = blend_into_scene(scene, generated, roi)
            watermark(Image.fromarray(merged)).save(
                sample_dir / f"generated_x{factor:g}_{height:.0f}m.png")
            outside = float(np.abs(merged[~roi].astype(np.float32)
                                   - np.asarray(scene, np.float32)[~roi]).mean())
            print(f"    ok | outside delta {outside:.6f}", flush=True)
            records.append({"development_key": key, "factor": factor, "height_m": height,
                            "status": "ok", "patch_m": round(patch_m, 1),
                            "metres_per_px": round(metres_per_px, 3),
                            "roi_fraction": round(roi_fraction, 4),
                            "outside_roi_delta": outside})

    (OUT_ROOT / "records.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    ok = [r for r in records if r["status"] == "ok"]
    print(f"\n{len(ok)}/{len(records)} succeeded; locality preserved on "
          f"{sum(r['outside_roi_delta'] == 0 for r in ok)}/{len(ok)}")
    print(f"-> {OUT_ROOT}")


if __name__ == "__main__":
    if "OPENAI_API_KEY" not in os.environ:
        sys.exit("OPENAI_API_KEY not set")
    main()
