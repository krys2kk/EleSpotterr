"""AI service for electronic component identification using Google Gemini."""

import json
import os
from typing import Optional
import colorsys

import google.genai as genai  # type: ignore[import-untyped]
from google.genai import types
import io

from PIL import Image
from numpy._core.numeric import int16

from backend.resistor_detection import (
    _apply_vertical_blur,
    decode_bands,
    detect_bands_from_pixels,
    format_resistance,
)
from backend.schemas import IdResponse
from backend.utils import load_image_from_bytes, rotate_for_resistor #, get_stripes, 

from dotenv import load_dotenv
load_dotenv()

import matplotlib.pyplot as plt


def _get_model():
    """Initialize and return the Gemini model."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY environment variable is required. "
            "Get your API key at https://aistudio.google.com/apikey"
        )
    client = genai.Client(api_key=api_key)
    return client


IDENTIFY_PROMPT = """
Analyze this image and identify all visible electronic components.

Important Coordinate Instruction:
Use exact pixel coordinates from the original image (do NOT normalize).

For each component found, provide:

name: The common name of the component (e.g. "Resistor", "Capacitor", "LED")

description: Brief description including key characteristics (values, package type, orientation if visible)

type: The type of the component (e.g. "Resistor", "Capacitor", "LED")

value: The value of the component in its base unit (e.g. "100", "0.0001", "3.3")

technology: The technology of the component (e.g. "THT", "SMD")
location: Exact location of the component in the image as a tuple of pixel coordinates: [x_start, y_start, x_end, y_end].

Specific Location and Axis Rules:

- Determine the actual width and height of the uploaded image in pixels. Do NOT use normalized coordinates (0-1000).
- The location values must represent the exact pixel coordinates on the original full image.
- For every component (including resistors): x_start and y_start is the top-left corner of the bounding box surrounding the component; x_end and y_end is the bottom-right corner.
- Additionally, IF AND ONLY IF the component is a THT resistor (technology == "THT" and type/name indicate a through-hole resistor), include two extra fields describing where the resistor body STARTS and ENDS:
  - axis_start: [x_start_axis, y_start_axis]
  - axis_end: [x_end_axis, y_end_axis]
  These points must lie on the central axis of the resistor BODY (excluding metal leads), in pixel coordinates of the ORIGINAL IMAGE.
  - axis_start is the point at the end of the resistor body where color bands should be READ FROM (the first band).
  - axis_end is the opposite end of the resistor body along the same central axis.
  - colour is the colour of resistor's BODY, not the colour of the stripes. It is a string in the format of "HSV(h, s, v)" where h, s, v are integers between 0 and 255. Approximate it as best as you can.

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

For THT resistors ONLY, include three additional fields in the SAME object:
- "axis_start": [x_start_axis, y_start_axis]
- "axis_end": [x_end_axis, y_end_axis]
- "colour": [h, s, v]

If no electronic components are detected, return: []
"""


def identify_components(image_bytes: bytes, mime_type: str = "image/jpeg") -> list[IdResponse]:
    """
    Identify electronic components in an image using Gemini AI.

    Args:
        image_bytes: Raw image file bytes.
        mime_type: MIME type of the image (e.g. image/jpeg, image/png).

    Returns:
        List of IdResponse objects for each identified component.
    """
    client = _get_model()

    img_part = types.Part.from_bytes(
    data=image_bytes, 
    mime_type="image/jpeg"
    )

    try:
        response = client.models.generate_content(
            model="gemini-3.1-flash-lite-preview", 
#            model="gemini-3-flash-preview", 
            contents=[img_part, IDENTIFY_PROMPT]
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
    # Scale factors to convert 0–1000 normalized coordinates to pixel coordinates
    scalex = full_image.width / 1000.0
    scaley = full_image.height / 1000.0

    result = []
    for item in data:
        if not isinstance(item, dict) or "name" not in item or "type" not in item:
            continue
        loc = item.get("location")
        if not loc or not isinstance(loc, (list, tuple)) or len(loc) < 4:
            continue
        # Model often returns coordinates normalized to 0–1000; convert to pixels once.
        x1_raw, y1_raw, x2_raw, y2_raw = map(float, loc[:4])
        # Treat as normalized when values look like 0–1000 space
        if max(x1_raw, y1_raw, x2_raw, y2_raw) <= 1000.5:
            x1 = int(x1_raw * scalex)
            y1 = int(y1_raw * scaley)
            x2 = int(x2_raw * scalex)
            y2 = int(y2_raw * scaley)
            source_space = "normalized_0_1000"
        else:
            x1 = int(x1_raw)
            y1 = int(y1_raw)
            x2 = int(x2_raw)
            y2 = int(y2_raw)
            source_space = "pixels"

        # Clamp to image bounds
        x1 = max(0, min(x1_raw, full_image.width - 1))
        x2 = max(0, min(x2_raw, full_image.width))
        y1 = max(0, min(y1_raw, full_image.height - 1))
        y2 = max(0, min(y2_raw, full_image.height))
        box = (x1, y1, x2, y2)
        box_scaled = (x1*scalex, y1*scaley, x2*scalex, y2*scaley)

        axis_start_raw = item.get("axis_start")
        axis_end_raw = item.get("axis_end")
        axis_start: tuple[float, float] | None = None
        axis_end: tuple[float, float] | None = None
        if (
            isinstance(axis_start_raw, (list, tuple))
            and isinstance(axis_end_raw, (list, tuple))
            and len(axis_start_raw) == 2
            and len(axis_end_raw) == 2
        ):
            try:
                # Model may still return coordinates in 0–1000 space; convert to pixels.
                axis_start = (
                    int(axis_start_raw[0]),
                    int(axis_start_raw[1]),
                )
                axis_end = (
                    int(axis_end_raw[0]),
                    int(axis_end_raw[1]),
                )
            except (TypeError, ValueError):
                axis_start = None
                axis_end = None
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
            location=box,
        )
        print(f"[identify_components] Initial comp.value from model: {comp.value}")
        # Decode THT resistors via color bands
        if comp.type == "Resistor" and comp.technology == "THT":
            print(f"[identify_components] Attempting band-based decode for THT resistor in box={box}")
            decoded = _decode_resistor_from_image(
                full_image,
                box_scaled,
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
    Rotate the resistor region so bands run left-to-right, crop away top/bottom background,
    apply vertical blur, detect bands and decode them into a resistance value.

    Returns:
        (formatted_value, bands, low_confidence_flag) or None on failure.
    """

    print(f"[_decode_resistor_from_image] box={box}, axis_start={axis_start}, axis_end={axis_end}")

    try:
        x1, y1, x2, y2 = box
    except Exception as exc:
        print(f"[_decode_resistor_from_image] Failed to unpack box: {exc}")
        return None

    axis_start_rel: tuple[float, float] | None = None
    axis_end_rel: tuple[float, float] | None = None
    if axis_start is not None and axis_end is not None:
        try:
            axis_start_rel = (axis_start[0] - x1, axis_start[1] - y1)
            axis_end_rel = (axis_end[0] - x1, axis_end[1] - y1)
            print(f"[_decode_resistor_from_image] Relative axis: start={axis_start_rel}, end={axis_end_rel}")
        except Exception as exc:
            print(f"[_decode_resistor_from_image] Failed to compute relative axis: {exc}")
            axis_start_rel = None
            axis_end_rel = None
    else:
        print("[_decode_resistor_from_image] No axis info provided, will rely on heuristic rotation.")

    try:
        print(f"[_decode_resistor_from_image] rotated")
        rotated, _ = rotate_for_resistor(image, box)
    except Exception as exc:
        print(f"[_decode_resistor_from_image] rotate_for_resistor failed: {exc}")
        return None

    if rotated is None:
        print("[_decode_resistor_from_image] get_stripes returned None.")
        return None

    try:
        w, h = rotated.shape[:2]
    except Exception as exc:
        print(f"[_decode_resistor_from_image] Failed to read rotated size: {exc}")
        return None
    if w <= 0 or h <= 0:
        print(f"[_decode_resistor_from_image] Invalid rotated size w={w}, h={h}")
        return None
    top_crop = int(h * 0.4)
    bottom_crop = int(h * (1.0 - 0.4))
    if bottom_crop <= top_crop + 1:
        print(f"[_decode_resistor_from_image] Crop too small, using full height. "
              f"top_crop={top_crop}, bottom_crop={bottom_crop}, h={h}")
        top_crop = 0
        bottom_crop = h
    try:
        body_image = rotated.crop((0, top_crop, w, bottom_crop))
        print(f"[_decode_resistor_from_image] Body image size: {getattr(body_image, 'size', None)}")
    except Exception as exc:
        print(f"[_decode_resistor_from_image] Crop failed, using rotated image: {exc}")
        body_image = rotated

    body_image = body_image.convert("HSV")
    pixels = _apply_vertical_blur(body_image)
    print(f"[_decode_resistor_from_image] Blurred pixel count: {len(pixels) if pixels else 0}")
    if not pixels:
        print("[_decode_resistor_from_image] No pixels returned from _apply_vertical_blur.")
        return None
    
    low_conf = len(pixels) < 20
    if low_conf:
        print("[_decode_resistor_from_image] Low confidence: fewer than 20 blurred pixels.")
    bands = detect_bands_from_pixels(pixels)
    print(f"[_decode_resistor_from_image] Detected bands from pixels: {bands}")
    if not bands:
        print("[_decode_resistor_from_image] No bands detected from pixels.")
        return None

    rv = decode_bands(bands)
    if rv is None:
        print("[_decode_resistor_from_image] decode_bands failed, trying reversed band order...")
        rv = decode_bands(bands[::-1])
        if rv is None:
            print("[_decode_resistor_from_image] decode_bands failed for both normal and reversed order.")
            return None
        bands = rv.bands
    else:
        bands = rv.bands

    value_str = format_resistance(rv.value_ohms)
    print(f"[_decode_resistor_from_image] Final decoded value={value_str}, bands={bands}, low_conf={low_conf}")
    return value_str, bands, low_conf