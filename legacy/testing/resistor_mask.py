import sys
from pathlib import Path

import numpy as np
import cv2 as cv

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backend.utils import build_resistor_mask, preprocess_crop

KERNEL_SHAPES = ["ellipse", "rect", "cross"]
# NIEUZYWANE: tylko dla original_panel (zakomentowane nizej)
# DISPLAY_WIDTH = 500  # width of each panel (original / mask) in the combined view


def _clamp(value: int, minimum: int) -> int:
    return max(minimum, value)


# NIEUZYWANE: tylko dla original_panel
# def _resize_to_width(image, width: int):
#     h, w = image.shape[:2]
#     scale = width / w
#     return cv.resize(image, (width, int(h * scale)))


def mask_builder():
    root = Path(__file__).resolve().parent.parent
    img_path = root / "archive" / "5-band" / "5B-1R5-T1" / "5B-1R5-T1-5.jpg"
    image_bgr = cv.imread(img_path)
    if image_bgr is None:
        raise FileNotFoundError(f"Could not load image: {img_path}")

    # backend.utils works on RGB arrays (PIL-style), so convert once here.
    image_rgb = cv.cvtColor(image_bgr, cv.COLOR_BGR2RGB)
    image_array = np.array(image_rgb)
    # build_resistor_mask wants the SOLID Otsu body mask; edges are shown only as a preview.
    body_mask, edges = preprocess_crop(image_array)
    cv.imshow("Edges", edges)

    winname = "Resistor Mask Tuner"
    cv.namedWindow(winname, cv.WINDOW_NORMAL)
    # createTrackbar(name, window, initial_value, max_value, onChange)
    cv.createTrackbar("Kernel Shape (0=ellipse,1=rect,2=cross)", winname, 0, 2, lambda x: None)
    cv.createTrackbar("Kernel Size", winname, 3, 51, lambda x: None)
    cv.createTrackbar("Open Iterations", winname, 1, 20, lambda x: None)
    cv.createTrackbar("Close Iterations", winname, 1, 20, lambda x: None)
    cv.createTrackbar("Image Width", winname, 200, 1000, lambda x: None)

    # NIEUZYWANE: panel nigdy nie byl wyswietlany
    # original_panel = _resize_to_width(image_bgr, DISPLAY_WIDTH)

    while True:
        if cv.waitKey(1) & 0xFF == ord('q'):
            break
        if cv.getWindowProperty(winname, cv.WND_PROP_VISIBLE) < 1:
            break

        shape_idx = cv.getTrackbarPos("Kernel Shape (0=ellipse,1=rect,2=cross)", winname)
        kernel_shape = KERNEL_SHAPES[shape_idx]
        kernel_size = _clamp(cv.getTrackbarPos("Kernel Size", winname), 1)
        open_iterations = _clamp(cv.getTrackbarPos("Open Iterations", winname), 1)
        close_iterations = _clamp(cv.getTrackbarPos("Close Iterations", winname), 1)
        image_width = _clamp(cv.getTrackbarPos("Image Width", winname), 10)

        try:
            mask = build_resistor_mask(
                body_mask, kernel_shape, kernel_size, open_iterations, close_iterations, image_width
            )
            error = None
        except (ValueError, cv.error) as exc:
            mask = np.zeros_like(body_mask)
            error = str(exc)

        label = (
            f"shape={kernel_shape} size={kernel_size} "
            f"open={open_iterations} close={close_iterations} width={image_width}"
        )
        cv.putText(mask, label, (10, 25), cv.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        if error:
            cv.putText(mask, f"error: {error}", (10, 50), cv.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        cv.imshow(winname, mask)

    cv.destroyAllWindows()


if __name__ == "__main__":
    mask_builder()
