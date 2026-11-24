from pydantic import BaseModel, Field
from typing import Optional


class IdResponse(BaseModel):
    type: str = Field(..., description="Type of the component")
    value: str = Field(..., description="Value of the component (e.g. resistance in ohms)")
    technology: str = Field(..., description="Technology of the component (THT or SMD)")
    # x, y, width, height like OpenCV's CvRect: Ewaryst Rafajłowicz, Wojciech Rafajłowicz and Andrzej
    # Rusiecki. Algorytmy przetwarzania obrazów i wstęp do pracy z biblioteką OpenCV. Wrocław: Oficyna
    # Wydawnicza Politechniki Wrocławskiej, 2009, p. 46
    location: tuple[int, int, int, int] = Field(
        ..., description="Bounding box (x, y, width, height): top-left corner and size in pixels")
    axis: Optional[tuple[tuple[int, int], tuple[int, int]]] = Field(None, description="Axis of the component (axis_start, axis_end)")
    bands: Optional[list[str]] = Field(
        None,
        description="Decoded resistor color bands used to derive the value",
    )
    value_warning: Optional[str] = Field(
        None,
        description="Optional warning about the accuracy of the decoded value",
    )
