"""EleSpotter API - Electronic component identification from photos."""

import logging

from fastapi import FastAPI, File, HTTPException, UploadFile

from backend.pipeline import identify_components
from backend.schemas import IdResponse
from backend.utils import validate_image

logging.basicConfig(level=logging.INFO, format="%(levelname)s:     %(name)s: %(message)s")
log = logging.getLogger(__name__)

app = FastAPI(
    title="EleSpotter",
    description="Identify electronic components on taken or uploaded photos using AI",
    version="0.1.0",
)

@app.get("/health")
def health():
    """Health check endpoint."""
    return {"status": "ok"}

@app.post("/identify", response_model=list[IdResponse])
async def identify_from_image(file: UploadFile = File(...)):
    """
    Upload an image and get identified electronic components. Accepts JPEG, PNG, or WebP images up to 10 MB. Also accepts images taken with a camera.
    """
    content = await file.read()

    is_valid, mime_type, error = validate_image(
        content,
        content_type=file.content_type,
    )
    if not is_valid:
        raise HTTPException(status_code=400, detail=error)

    try:
        components = identify_components(content, mime_type=mime_type)
    except Exception as e:
        log.exception("identify failed for %s", file.filename)
        raise HTTPException(status_code=500, detail=f"AI processing failed: {e!s}")

    return components