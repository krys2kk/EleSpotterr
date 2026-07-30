from dataclasses import dataclass

@dataclass(frozen=True)
class Config:
    image_width: int = 200
    kernel_size: int = 3
    kernel_shape: str = "ellipse"
    close_iterations: int = 1
    open_iterations: int = 1

SEGMENTATION_CONFIG = Config()