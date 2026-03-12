"""API client for communicating with EleSpotter backend."""

import io
from pathlib import Path
from typing import Optional

try:
    import httpx
    _HAS_HTTPX = True
except ImportError:
    _HAS_HTTPX = False

from backend.schemas import IdResponse


class APIClient:
    """
    Client for communicating with the EleSpotter FastAPI backend.
    
    Usage:
        client = APIClient(base_url="http://localhost:8000")
        components = client.identify_from_image("path/to/image.jpg")
    """
    
    def __init__(self, base_url: str = "http://localhost:8000", timeout: float = 60.0):
        """
        Initialize the API client.
        
        Args:
            base_url: Base URL of the EleSpotter API (default: http://localhost:8000)
            timeout: Request timeout in seconds (default: 60.0)
        """
        if not _HAS_HTTPX:
            raise ImportError(
                "httpx is required for APIClient. Install it with: pip install httpx"
            )
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._client: Optional[httpx.Client] = None
    
    def __enter__(self):
        """Context manager entry."""
        self._client = httpx.Client(base_url=self.base_url, timeout=self.timeout)
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        if self._client:
            self._client.close()
            self._client = None
    
    def _get_client(self) -> httpx.Client:
        """Get or create HTTP client."""
        if self._client is None:
            self._client = httpx.Client(base_url=self.base_url, timeout=self.timeout)
        return self._client
    
    def health_check(self) -> dict:
        """
        Check if the API server is healthy.
        
        Returns:
            Dictionary with status information, typically {"status": "ok"}
            
        Raises:
            httpx.HTTPError: If the request fails
        """
        client = self._get_client()
        response = client.get("/health")
        response.raise_for_status()
        return response.json()
    
    def identify_from_image(
        self,
        image_path: str | Path | bytes | io.BytesIO,
        filename: Optional[str] = None,
        content_type: Optional[str] = None,
    ) -> list[IdResponse]:
        """
        Identify electronic components in an uploaded image.
        
        Args:
            image_path: Path to image file (str or Path), image bytes, or BytesIO object
            filename: Optional filename (auto-detected from path if not provided)
            content_type: Optional MIME type (auto-detected if not provided)
            
        Returns:
            List of IdResponse objects representing identified components
            
        Raises:
            httpx.HTTPError: If the request fails
            ValueError: If image_path is invalid or cannot be read
        """
        # Handle different input types
        if isinstance(image_path, (str, Path)):
            path = Path(image_path)
            if not path.exists():
                raise ValueError(f"Image file not found: {image_path}")
            image_bytes = path.read_bytes()
            if filename is None:
                filename = path.name
            if content_type is None:
                content_type = self._detect_content_type(path.suffix)
        elif isinstance(image_path, bytes):
            image_bytes = image_path
            if filename is None:
                filename = "image.jpg"
            if content_type is None:
                content_type = "image/jpeg"
        elif isinstance(image_path, io.BytesIO):
            image_bytes = image_path.read()
            if filename is None:
                filename = "image.jpg"
            if content_type is None:
                content_type = "image/jpeg"
        else:
            raise ValueError(f"Unsupported image_path type: {type(image_path)}")
        
        # Prepare file for upload
        files = {
            "file": (filename, image_bytes, content_type)
        }
        
        client = self._get_client()
        response = client.post("/identify", files=files)
        response.raise_for_status()
        
        # Parse response into IdResponse objects
        data = response.json()
        return [IdResponse(**item) for item in data]
    
    @staticmethod
    def _detect_content_type(extension: str) -> str:
        """Detect MIME type from file extension."""
        ext_lower = extension.lower().lstrip(".")
        mime_types = {
            "jpg": "image/jpeg",
            "jpeg": "image/jpeg",
            "png": "image/png",
            "webp": "image/webp",
        }
        return mime_types.get(ext_lower, "image/jpeg")


class AsyncAPIClient:
    """
    Async client for communicating with the EleSpotter FastAPI backend.
    
    Usage:
        async with AsyncAPIClient(base_url="http://localhost:8000") as client:
            components = await client.identify_from_image("path/to/image.jpg")
    """
    
    def __init__(self, base_url: str = "http://localhost:8000", timeout: float = 60.0):
        """
        Initialize the async API client.
        
        Args:
            base_url: Base URL of the EleSpotter API (default: http://localhost:8000)
            timeout: Request timeout in seconds (default: 60.0)
        """
        if not _HAS_HTTPX:
            raise ImportError(
                "httpx is required for AsyncAPIClient. Install it with: pip install httpx"
            )
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._client: Optional[httpx.AsyncClient] = None
    
    async def __aenter__(self):
        """Async context manager entry."""
        self._client = httpx.AsyncClient(base_url=self.base_url, timeout=self.timeout)
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit."""
        if self._client:
            await self._client.aclose()
            self._client = None
    
    def _get_client(self) -> httpx.AsyncClient:
        """Get or create async HTTP client."""
        if self._client is None:
            self._client = httpx.AsyncClient(base_url=self.base_url, timeout=self.timeout)
        return self._client
    
    async def health_check(self) -> dict:
        """
        Check if the API server is healthy.
        
        Returns:
            Dictionary with status information, typically {"status": "ok"}
            
        Raises:
            httpx.HTTPError: If the request fails
        """
        client = self._get_client()
        response = await client.get("/health")
        response.raise_for_status()
        return response.json()
    
    async def identify_from_image(
        self,
        image_path: str | Path | bytes | io.BytesIO,
        filename: Optional[str] = None,
        content_type: Optional[str] = None,
    ) -> list[IdResponse]:
        """
        Identify electronic components in an uploaded image (async).
        
        Args:
            image_path: Path to image file (str or Path), image bytes, or BytesIO object
            filename: Optional filename (auto-detected from path if not provided)
            content_type: Optional MIME type (auto-detected if not provided)
            
        Returns:
            List of IdResponse objects representing identified components
            
        Raises:
            httpx.HTTPError: If the request fails
            ValueError: If image_path is invalid or cannot be read
        """
        # Handle different input types
        if isinstance(image_path, (str, Path)):
            path = Path(image_path)
            if not path.exists():
                raise ValueError(f"Image file not found: {image_path}")
            image_bytes = path.read_bytes()
            if filename is None:
                filename = path.name
            if content_type is None:
                content_type = APIClient._detect_content_type(path.suffix)
        elif isinstance(image_path, bytes):
            image_bytes = image_path
            if filename is None:
                filename = "image.jpg"
            if content_type is None:
                content_type = "image/jpeg"
        elif isinstance(image_path, io.BytesIO):
            image_bytes = image_path.read()
            if filename is None:
                filename = "image.jpg"
            if content_type is None:
                content_type = "image/jpeg"
        else:
            raise ValueError(f"Unsupported image_path type: {type(image_path)}")
        
        # Prepare file for upload
        files = {
            "file": (filename, image_bytes, content_type)
        }
        
        client = self._get_client()
        response = await client.post("/identify", files=files)
        response.raise_for_status()
        
        # Parse response into IdResponse objects
        data = response.json()
        return [IdResponse(**item) for item in data]
