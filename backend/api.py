"""EleSpotter API: component identification from photos."""

import logging

from fastapi import FastAPI, File, HTTPException, UploadFile

from backend.pipeline import VlmUnavailable, gemini_status, identify_components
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
    """
    The server is up (any 200 answer), plus whether Gemini is reachable: a metadata check of each
    model, cached for a minute (pipeline.gemini_status), so no image and no tokens are spent.
    """
    models = gemini_status()
    return {"status": "ok",
            "gemini": {"available": any(v == "ok" for v in models.values()), "models": models}}

@app.post("/identify", response_model=list[IdResponse])
async def identify_from_image(file: UploadFile = File(...)):
    """Image (JPEG/PNG/WebP, max 10 MB) -> identified components."""
    content = await file.read()

    is_valid, mime_type, error = validate_image(
        content,
        content_type=file.content_type,
    )
    if not is_valid:
        raise HTTPException(status_code=400, detail=error)

    try:
        components = identify_components(content, mime_type=mime_type)
    except VlmUnavailable as e:  # every model failed: a service problem, not a bad request
        log.error("vision model unavailable for %s: %s", file.filename, e)
        raise HTTPException(status_code=503, detail=f"Vision model unavailable: {e!s}")
    except Exception as e:
        log.exception("identify failed for %s", file.filename)
        raise HTTPException(status_code=500, detail=f"AI processing failed: {e!s}")

    return components