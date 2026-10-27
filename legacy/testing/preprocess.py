import sys
from pathlib import Path

import numpy as np
import cv2 as cv

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backend.utils import preprocess_crop

def preprocess():
    root = Path(__file__).resolve().parent.parent
    img_path = root / "archive" / "5-band" / "5B-1R5-T1" / "5B-1R5-T1-5.jpg"
    image_bgr = cv.imread(str(img_path))
    image_rgb = cv.cvtColor(image_bgr, cv.COLOR_BGR2RGB)
    image_array = np.array(image_rgb)
    winname = "Preprocess"
    cv.namedWindow(winname, cv.WINDOW_NORMAL)
    cv.createTrackbar("Gauss Size", winname, 1, 49, lambda x: None)
    cv.createTrackbar("Canny Thresh 1", winname, 50, 100, lambda x: None)
    cv.createTrackbar("Canny Thresh 2", winname, 150, 100, lambda x: None)
    while True:
        if cv.getWindowProperty(winname, cv.WND_PROP_VISIBLE) < 1:
            break
        if cv.waitKey(1) & 0xFF == ord('q'):
            break
        gauss_size = cv.getTrackbarPos("Gauss Size", "Preprocess") * 2 + 1
        canny_thresh1 = cv.getTrackbarPos("Canny Thresh 1", "Preprocess") + 1
        canny_thresh2 = cv.getTrackbarPos("Canny Thresh 2", "Preprocess") + 1
        if gauss_size == 0 or canny_thresh1 == 0 or canny_thresh2 == 0:
            break
        _, edges = preprocess_crop(image_array, gauss_size, canny_thresh1, canny_thresh2)
        cv.imshow(winname, edges)
    _, edges = preprocess_crop(image_array, gauss_size, canny_thresh1, canny_thresh2)
    cv.destroyAllWindows()

if __name__ == "__main__":
    preprocess()