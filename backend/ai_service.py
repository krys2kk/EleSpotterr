"""AI service for electronic component identification using Google Gemini."""

import json
import os
from typing import Optional

import google.genai as genai  # type: ignore[import-untyped]
from google.genai import types
import io

from backend.resistor_detection import (
    detect_resistor_from_image_region,
    format_resistance,
)
from backend.schemas import IdResponse
from backend.utils import load_image_from_bytes, rotate_for_resistor, crop_to_region

from dotenv import load_dotenv
load_dotenv()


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

Important Coordinate Instructions:
Before identifying components, determine the actual width and height of the uploaded image in pixels. Do NOT use normalized coordinates (0-1000). The location values must represent the exact pixel coordinates on the original image.

For each component found, provide:

name: The common name of the component (e.g. "Resistor", "Capacitor", "LED")

description: Brief description including key characteristics (values, package type, orientation if visible)

type: The type of the component (e.g. "Resistor", "Capacitor", "LED")

value: The value of the component in its base unit (e.g. "100", "0.0001", "3.3")

technology: The technology of the component (e.g. "THT", "SMD")

location: Exact location of the component in the image as a tuple of actual pixel coordinates: [x_start, y_start, x_end, y_end].

Specific Location Rules:

Determine the actual width and height of the uploaded image in pixels. Do NOT use normalized coordinates (0-1000). The location values must represent the exact pixel coordinates on the original image.

If the item is a THT resistor: x_start and y_start is the top-left corner of the bounding box surrounding the component; x_end and y_end is the bottom-right corner.

For any other element: x_start and y_start is the top-left corner of the bounding box, and x_end and y_end is the bottom-right corner.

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

If no electronic components are detected, return: []
"""


RESISTOR_AXIS_PROMPT = """
You are given a close-up image containing a single through-hole (THT) resistor.

Your task is to find the central axis of the resistor BODY (not the metal leads) and
return the START and END points of this axis in pixel coordinates.

Coordinate system:
- (0, 0) is the top-left corner of the image you see.
- x increases to the right, y increases downward.

Definitions:
- "start": the point where the resistor body begins ON THE END WHERE COLOR BANDS
  SHOULD BE READ FROM (the first band). This is the reading start of the resistor.
- "end": the opposite end of the resistor body along the same central axis.

Return ONLY valid JSON in this exact format:
{
  "start": [x_start, y_start],
  "end": [x_end, y_end]
}

If you cannot reliably determine the axis, return:
{
  "start": [0, 0],
  "end": [0, 0]
}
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
#    for m in client.models.list():
#        print(m.name)
    try:
        response = client.models.generate_content(
#            model="gemini-3.1-flash-lite-preview", 
            model="gemini-2.5-flash", 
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

    result = []
    for item in data:
        if not isinstance(item, dict) or "name" not in item or "type" not in item:
            continue
        loc = item.get("location")
        if not loc or not isinstance(loc, (list, tuple)) or len(loc) < 4:
            continue
        box = (int(loc[0]), int(loc[1]), int(loc[2]), int(loc[3]))

        comp = IdResponse(
            name=item["name"],
            description=item.get("description"),
            type=item.get("type", ""),
            value=str(item.get("value", "")),
            technology=item.get("technology", ""),
            location=box,
        )

        # Decode THT resistors via color bands
        if comp.type == "Resistor" and comp.technology == "THT":
            decoded = _decode_resistor_from_image(full_image, box)
            if decoded:
                comp.value = decoded

        result.append(comp)
    return result

def _decode_resistor_from_image(image, box: tuple[int, int, int, int]) -> Optional[str]:
    """
    Crop resistor region, rotate for left-to-right reading based on its true axis,
    apply vertical blur, detect bands, and decode to resistance value.
    """
    # First, crop the resistor region once so we can estimate its axis
    try:
        x1, y1, x2, y2 = box
        resistor_region = crop_to_region(image, x1, y1, x2, y2)
    except Exception:
        return None

    axis_start: tuple[float, float] | None = None
    axis_end: tuple[float, float] | None = None

    # Ask Gemini for the resistor axis (start/end points) using the cropped region
    try:
        model = _get_model()
        axis_response = model.generate_content([resistor_region, RESISTOR_AXIS_PROMPT])
        text = (axis_response.text or "").strip()
        if text.startswith("```"):
            lines = text.splitlines()
            text = "\n".join(lines[1:-1]) if lines[-1].strip() == "```" else "\n".join(lines[1:])

        axis_data = json.loads(text)
        if isinstance(axis_data, dict):
            start = axis_data.get("start")
            end = axis_data.get("end")
            if (
                isinstance(start, (list, tuple))
                and isinstance(end, (list, tuple))
                and len(start) == 2
                and len(end) == 2
            ):
                axis_start = (float(start[0]), float(start[1]))
                axis_end = (float(end[0]), float(end[1]))
    except Exception:
        # If anything goes wrong, we will simply fall back to heuristic rotation
        axis_start = None
        axis_end = None

    # Now rotate using the detected axis (if available), otherwise fallback heuristic
    try:
        cropped, is_reversed = rotate_for_resistor(
            image,
            box,
            axis_start=axis_start,
            axis_end=axis_end,
        )
    except Exception:
        return None

    # Try normal orientation first, then reversed
    for reversed_flag in [is_reversed, not is_reversed]:
        rv = detect_resistor_from_image_region(cropped, is_reversed=reversed_flag)
        if rv:
            return format_resistance(rv.value_ohms)
    return None
