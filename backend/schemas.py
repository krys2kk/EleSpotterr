from pydantic import BaseModel, Field
from typing import Optional

# NIEUZYWANE: uzywane tylko przez ComponentListResponse (tez nieuzywane)
# class Component(BaseModel):
#     name: str = Field(..., description="The name of the component")
#     description: Optional[str] = Field(None, description="The description of the component")
#     type: str = Field(..., description="The type of the component")
#     properties: Optional[dict] = Field(None, description="The properties of the component")
#     required: Optional[List[str]] = Field(None, description="The required properties of the component")
#     enum: Optional[List[str]] = Field(None, description="The enum values of the component")

class IdResponse(BaseModel):
    name: str = Field(..., description="The id of the component")
    description: Optional[str] = Field(None, description="The description of the component")
    type: str = Field(..., description="The type of the component")
    value: str = Field(..., description="The value of the component (e.g. resistance in ohms)")
    technology: str = Field(..., description="The technology of the component (THT or SMD)")
    location: tuple[int, int, int, int] = Field(..., description="Bounding box (x_start, y_start, x_end, y_end)")
    axis: Optional[tuple[tuple[int, int], tuple[int, int]]] = Field(None, description="The axis of the component (axis_start, axis_end)")
    bands: Optional[list[str]] = Field(
        None,
        description="Decoded resistor color bands used to derive the value (if applicable)",
    )
    value_warning: Optional[str] = Field(
        None,
        description="Optional warning about the accuracy of the decoded value",
    )

# NIEUZYWANE: endpoint /identify zwraca list[IdResponse]
# class ComponentListResponse(BaseModel):
#     components: List[Component] = Field(..., description="The list of components")
#     total: int = Field(..., description="The total number of components")
    