"""EleSpotter API - Electronic component identification from photos."""

from fastapi import FastAPI, File, HTTPException, UploadFile

from backend.ai_service import identify_components
from backend.schemas import IdResponse
from backend.utils import validate_image

# Sprawdzenie zależności przy starcie (debug w konsoli)
try:
    from backend import utils as _utils
    if not getattr(_utils, "_HAS_IMAGE_DEPS", False):
        import sys
        print("WARNING: PIL/Pillow nie jest dostępne. Zainstaluj: pip install Pillow", file=sys.stderr)
except Exception:
    pass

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
        filename=file.filename,
        content_type=file.content_type,
    )
    if not is_valid:
        raise HTTPException(status_code=400, detail=error)

    try:
        components = identify_components(content, mime_type=mime_type)
    except ImportError as e:
        if "PIL" in str(e) or "Pillow" in str(e):
            raise HTTPException(
                status_code=503,
                detail="PIL is required for image processing. Install with: pip install Pillow",
            )
        raise HTTPException(status_code=500, detail=f"AI processing failed: {e!s}")
    except ValueError as e:
        raise HTTPException(status_code=500, detail=f"Invalid file type:{str(e)}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"AI processing failed: {e!s}")

    return components