"""AI service for electronic component identification using Google Gemini."""

import json
import os
from typing import Optional

from google import genai
from google.genai import types

import numpy as np

from backend.axis_refine import refine_axis
from backend.band_reader import read_bands, read_strip
from backend.config import BAND_READER_CONFIG
from backend.schemas import IdResponse
from backend.utils import load_image_from_bytes, rotate_for_resistor

from dotenv import load_dotenv
load_dotenv()

# NIEUZYWANE: tylko dla is_transient (zakomentowane nizej)
# TRANSIENT_ERRORS = {429, 500, 502, 503, 504}
# PERMANENT_ERRORS = {400, 401, 403, 404}
FALLBACKS = ["gemini-3.8-flash", "gemini-3.7-flash", "gemini-3.6-flash", "gemini-3.5-flash"]

# NIEUZYWANE (debug): dodatkowe zapytanie do API o liste modeli przy kazdym /identify
# def _list_models():
#     client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
#     for model in client.models.list():
#         print(model.name)

def _get_client():
    """Initialize and return the Gemini model."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY environment variable is required. "
            "Get your API key at https://aistudio.google.com/apikey"
        )
    client = genai.Client(api_key=api_key)
    return client

# NIEUZYWANE: nigdzie nie wywolywane
# def is_transient(exc: Exception) -> bool:
#     s = getattr(exc, "status_code", None) or getattr(getattr(exc, "response", None), "status_code", None)
#     if s in TRANSIENT_ERRORS:
#         return True
#     if s in PERMANENT_ERRORS:
#         return False
#     return True

IDENTIFY_PROMPT = """
Analyze this image and identify all visible electronic components.

Coordinate system (applies to location, axis_start and axis_end):
- All coordinates are on a 0-1000 grid. Each axis is normalized independently: the full image spans 0-1000 horizontally (x) and 0-1000 vertically (y), regardless of the aspect ratio.
- (0, 0) is the top-left corner of the image.

For each component found, provide:

name: The common name of the component (e.g. "Resistor", "Capacitor", "LED")

description: Brief description including key characteristics (values, package type, orientation if visible)

type: The type of the component (e.g. "Resistor", "Capacitor", "LED")

value: The value of the component in its base unit (e.g. "100", "0.0001", "3.3")

technology: The technology of the component (e.g. "THT", "SMD")
location: Bounding box of the component's BODY (exclude metal leads) as [x_start, y_start, x_end, y_end], where (x_start, y_start) is the top-left corner and (x_end, y_end) is the bottom-right corner.

Additionally, IF AND ONLY IF the component is a THT resistor (technology == "THT" and type/name indicate a through-hole resistor), include three extra fields in the SAME object:
- axis_start: [x, y] - the end of the resistor BODY (excluding metal leads) where the color bands should be READ FROM (the first band), on the central axis of the body.
- axis_end: [x, y] - the opposite end of the resistor body along the same central axis.
- colour: [h, s, v] - the colour of the resistor's BODY (not the stripes), as integers between 0 and 255. Approximate it as best as you can.

Return ONLY valid JSON in this exact format (array of objects):
[
{
"name": "...",
"description": "...",
"type": "...",
"value": "...",
"technology": "...",
"location": [x_start, y_start, x_end, y_end]
},
...
]

Avoid responding with more text or data than is necessary.
If no electronic components are detected, return: []
"""


# Gemini reports geometry on a normalized 0–1000 grid no matter what the prompt
# asks for - but WHICH 0–1000 grid varies: sometimes each axis is normalized on
# its own (1000×1000), sometimes a single scale 1000/max(W,H) is used for both
# axes so the short side never reaches 1000. Everything this module returns is
# converted to ORIGINAL IMAGE PIXELS exactly once, through a "frame" = the
# (width, height) box the model's numbers live in, so the API has a single
# coordinate convention regardless of what the model did.
MODEL_GRID_MAX = 1000.0
# How far past the short-axis bound a coordinate must reach before we conclude
# the model is NOT using the single-scale scheme.
FRAME_DETECT_TOLERANCE = 0.05
# Used when every coordinate sits inside the short-axis bound and the two 0–1000
# schemes are indistinguishable. Measured 2026-10-06 against gemini-3.8-flash on
# a 947×2048 photo: the model's numbers were on a single 1000/max(W,H) scale.
# Flip to "per_axis_1000" if the logged frame shows the model switched.
AMBIGUOUS_FRAME_DEFAULT = "long_side_1000"

Frame = tuple[float, float]


def _detect_model_frame(
    xs: list[float],
    ys: list[float],
    image_width: int,
    image_height: int,
) -> tuple[Frame, str]:
    """
    Decide which coordinate frame the model's numbers live in, for a whole response.

    Returns ((frame_w, frame_h), scheme_name). Detection is done once per response
    across every coordinate the model returned, because a single component near the
    far edge of the short axis is what disambiguates the two 0–1000 schemes.
    """
    all_values = xs + ys
    if not all_values:
        return (MODEL_GRID_MAX, MODEL_GRID_MAX), "per_axis_1000 (no coordinates)"

    if max(all_values) > MODEL_GRID_MAX + 0.5:
        return (float(image_width), float(image_height)), "pixels"

    long_side = max(image_width, image_height)
    short_side = min(image_width, image_height)
    short_axis_values = xs if image_width < image_height else ys
    # Under the single-scale scheme the short axis can only reach this far.
    short_bound = MODEL_GRID_MAX * short_side / long_side
    if short_axis_values and max(short_axis_values) > short_bound * (1 + FRAME_DETECT_TOLERANCE):
        return (MODEL_GRID_MAX, MODEL_GRID_MAX), "per_axis_1000"

    if AMBIGUOUS_FRAME_DEFAULT == "per_axis_1000":
        return (MODEL_GRID_MAX, MODEL_GRID_MAX), "per_axis_1000 (default)"
    return (
        image_width * MODEL_GRID_MAX / long_side,
        image_height * MODEL_GRID_MAX / long_side,
    ), "long_side_1000 (default)"


def _to_pixels(
    x: float,
    y: float,
    frame: Frame,
    image_width: int,
    image_height: int,
) -> tuple[int, int]:
    """Convert a single model-space point to original-image pixels."""
    frame_w, frame_h = frame
    return int(round(x * image_width / frame_w)), int(round(y * image_height / frame_h))


def _box_to_pixels(
    raw_box: tuple[float, float, float, float],
    frame: Frame,
    image_width: int,
    image_height: int,
) -> tuple[int, int, int, int]:
    """Convert a model bounding box to pixels, ordered and clamped to the image."""
    x1, y1 = _to_pixels(raw_box[0], raw_box[1], frame, image_width, image_height)
    x2, y2 = _to_pixels(raw_box[2], raw_box[3], frame, image_width, image_height)
    # The model does not guarantee that start < end.
    x1, x2 = min(x1, x2), max(x1, x2)
    y1, y2 = min(y1, y2), max(y1, y2)
    return (
        max(0, min(x1, image_width - 1)),
        max(0, min(y1, image_height - 1)),
        max(0, min(x2, image_width)),
        max(0, min(y2, image_height)),
    )


def _point_in_box(
    point: tuple[int, int],
    box: tuple[int, int, int, int],
    tolerance: float = 0.02,
) -> bool:
    """True when the point lies inside the box, allowing a small relative slack."""
    x, y = point
    x1, y1, x2, y2 = box
    pad_x = max(2.0, (x2 - x1) * tolerance)
    pad_y = max(2.0, (y2 - y1) * tolerance)
    return (x1 - pad_x) <= x <= (x2 + pad_x) and (y1 - pad_y) <= y <= (y2 + pad_y)


def _axis_to_pixels(
    item: dict,
    box: tuple[int, int, int, int],
    frame: Frame,
    image_width: int,
    image_height: int,
    label: str,
) -> Optional[tuple[tuple[int, int], tuple[int, int]]]:
    """
    Convert axis_start/axis_end to pixels and sanity-check them.

    Returns None (and logs why) when the axis is missing, malformed, outside the
    image, or outside the component's own bounding box - an axis that does not sit
    inside its resistor means the model contradicted itself, and a logged drop is
    cheaper to debug than a line drawn across the screen.
    """
    raw_start = item.get("axis_start")
    raw_end = item.get("axis_end")
    if not (
        isinstance(raw_start, (list, tuple))
        and isinstance(raw_end, (list, tuple))
        and len(raw_start) == 2
        and len(raw_end) == 2
    ):
        return None

    try:
        start = _to_pixels(
            float(raw_start[0]), float(raw_start[1]), frame, image_width, image_height
        )
        end = _to_pixels(
            float(raw_end[0]), float(raw_end[1]), frame, image_width, image_height
        )
    except (TypeError, ValueError):
        print(f"[identify_components] {label}: non-numeric axis {raw_start}/{raw_end}, dropping axis.")
        return None

    for name, point in (("axis_start", start), ("axis_end", end)):
        if not (0 <= point[0] <= image_width and 0 <= point[1] <= image_height):
            print(
                f"[identify_components] {label}: {name}={point} outside image "
                f"{image_width}x{image_height}, dropping axis."
            )
            return None
        if not _point_in_box(point, box):
            print(
                f"[identify_components] {label}: {name}={point} outside its own box {box}, "
                "dropping axis."
            )
            return None

    return start, end


def identify_components(image_bytes: bytes, mime_type: str = "image/jpeg", model: str = "gemini-3-flash-preview"):
    """
    Identify electronic components in an image using Gemini AI.

    Args:
        image_bytes: Raw image file bytes.
        mime_type: MIME type of the image (e.g. image/jpeg, image/png).

    Returns:
        List of IdResponse objects for each identified component.
    """

    client = _get_client()
    # _list_models()

    img_part = types.Part.from_bytes(
    data=image_bytes, 
    mime_type="image/jpeg"
    )

    try:
        response = client.models.generate_content(
            model=model, 
            contents=[img_part, IDENTIFY_PROMPT],
            config=types.GenerateContentConfig(
                temperature=0,
                seed="67"
            )
        )
        print(response.text)
    except Exception as e:
        print(f"Błąd podczas generowania treści: {e}")

    if not response.text:
        return []

    text = response.text.strip()
    # Handle markdown code blocks if present
    if text.startswith("```"):
        lines = text.splitlines()
        text = "\n".join(lines[1:-1]) if lines[-1].strip() == "```" else "\n".join(lines[1:])

    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return []

    if not isinstance(data, list):
        return []

    full_image = load_image_from_bytes(image_bytes)

    # Detect the model's coordinate frame ONCE for the whole response, from every
    # coordinate it returned (boxes and axis points). A single component near the far
    # edge of the short axis is what tells the two 0–1000 schemes apart, so looking at
    # all components together is strictly more informative than deciding per item.
    xs: list[float] = []
    ys: list[float] = []
    for item in data:
        if not isinstance(item, dict):
            continue
        loc = item.get("location")
        if isinstance(loc, (list, tuple)) and len(loc) >= 4:
            try:
                xs += [float(loc[0]), float(loc[2])]
                ys += [float(loc[1]), float(loc[3])]
            except (TypeError, ValueError):
                pass
        for key in ("axis_start", "axis_end"):
            pt = item.get(key)
            if isinstance(pt, (list, tuple)) and len(pt) == 2:
                try:
                    xs.append(float(pt[0]))
                    ys.append(float(pt[1]))
                except (TypeError, ValueError):
                    pass
    frame, scheme = _detect_model_frame(xs, ys, full_image.width, full_image.height)
    print(
        f"[identify_components] frame={scheme} -> ({frame[0]:.1f}, {frame[1]:.1f}) "
        f"for image {full_image.width}x{full_image.height} "
        f"(raw max x={max(xs) if xs else 0:.0f}, y={max(ys) if ys else 0:.0f})"
    )

    result = []
    for item in data:
        if not isinstance(item, dict) or "name" not in item or "type" not in item:
            continue
        loc = item.get("location")
        if not loc or not isinstance(loc, (list, tuple)) or len(loc) < 4:
            continue
        try:
            raw_box = tuple(float(v) for v in loc[:4])
        except (TypeError, ValueError):
            print(f"[identify_components] Non-numeric location {loc}, skipping component.")
            continue

        label = str(item.get("name", "?"))
        box = _box_to_pixels(raw_box, frame, full_image.width, full_image.height)
        print(f"[identify_components] {label}: raw={raw_box} -> box_px={box}")

        axis = _axis_to_pixels(item, box, frame, full_image.width, full_image.height, label)
        axis_start = axis[0] if axis else None
        axis_end = axis[1] if axis else None

        colour_raw = item.get("colour")
        colour: tuple[int, int, int] | None = None
        if isinstance(colour_raw, (list, tuple)) and len(colour_raw) == 3:
            try:
                colour = (
                    int(colour_raw[0]),
                    int(colour_raw[1]),
                    int(colour_raw[2]),
                )
            except (TypeError, ValueError):
                colour = None

        comp = IdResponse(
            name=item["name"],
            description=item.get("description"),
            type=item.get("type", ""),
            value=str(item.get("value", "")),
            technology=item.get("technology", ""),
            axis=axis,
            location=box,
        )
        print(f"[identify_components] Initial comp.value from model: {comp.value}")
        # Decode THT resistors via color bands
        if comp.type == "Resistor" and comp.technology == "THT":
            print(f"[identify_components] Attempting band-based decode for THT resistor in box={box}")
            decoded = _decode_resistor_from_image(
                full_image,
                box,
                axis_start=axis_start,
                axis_end=axis_end,
                colour = colour,
            )
            if decoded:
                value_str, bands, low_conf = decoded
                print(f"[identify_components] Band decode SUCCESS. value={value_str}, bands={bands}, "
                      f"low_conf={low_conf}")
                comp.value = value_str
                comp.bands = bands
                if low_conf:
                    comp.value_warning = (
                        "Values may not be accurate. For better accuracy please take a photo of this resistor from close-up"
                    )
            else:
                print("[identify_components] Band decode FAILED, keeping model-provided value.")
        result.append(comp)
    return result
    
def _decode_resistor_from_image(
    image,
    box: tuple[int, int, int, int],
    axis_start: tuple[float, float] | None = None,
    axis_end: tuple[float, float] | None = None,
    colour: tuple[int, int, int] | None = None,
) -> Optional[tuple[str, list[str], bool]]:
    """
    Read the colour bands of a THT resistor and decode them into a resistance value.

    Primary path: the axis the model returned (axis_start = where reading begins) drives
    band_reader.read_bands. Fallback when the axis was rejected: straighten the crop with
    rotate_for_resistor and read the strip with an unknown direction (low confidence).

    Returns:
        (formatted_value, bands, low_confidence_flag) or None on failure.
    """
    print(f"[_decode_resistor_from_image] box={box}, axis_start={axis_start}, axis_end={axis_end}")
    image_rgb = np.asarray(image.convert("RGB"))
    label = f"resistor_{box[0]}_{box[1]}"

    if axis_start is not None and axis_end is not None:
        if BAND_READER_CONFIG.refine_axis:
            # the model's axis is about the diagonal of its box (~20 % too long, sometimes
            # beside the body); snap it to the body with CV, keeping the model's direction
            refined = refine_axis(image_rgb, axis_start, axis_end, box, BAND_READER_CONFIG)
            print(f"[_decode_resistor_from_image] axis refinement: refined={refined['refined']} "
                  f"{refined.get('reason', '')} -> {refined['axis_start']} {refined['axis_end']}")
            axis_start, axis_end, box = refined["axis_start"], refined["axis_end"], refined["box"]
        result = read_bands(image_rgb, axis_start, axis_end, box, prior_hsv=colour, name=label)
    else:
        print("[_decode_resistor_from_image] No axis from the model, falling back to rotate_for_resistor.")
        try:
            rotated, _ = rotate_for_resistor(image, box)
        except Exception as exc:
            print(f"[_decode_resistor_from_image] rotate_for_resistor failed: {exc}")
            return None
        strip = np.asarray(rotated.convert("RGB"))
        # keep the middle of the straightened crop; its edges are background
        rows = strip.shape[0]
        strip = strip[int(rows * 0.3):max(int(rows * 0.7), int(rows * 0.3) + 1)]
        result = read_strip(strip, prior_hsv=colour, name=label, direction_known=False)

    if result.value_str is None:
        print(f"[_decode_resistor_from_image] Band decode failed: {result.reason} (seen: {result.bands})")
        return None

    print(
        f"[_decode_resistor_from_image] bands={result.bands} value={result.value_str} "
        f"confidence={result.confidence:.2f} direction={result.direction}"
    )
    low_conf = result.confidence < BAND_READER_CONFIG.low_conf_threshold
    return result.value_str, result.bands, low_conf

    
