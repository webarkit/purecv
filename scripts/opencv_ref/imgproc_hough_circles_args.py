"""OpenCV 4.10.0 argument checks of HoughCircles (HOUGH_GRADIENT) for the panic guard of #248.

HoughCircles raises StsOutOfRange when dp, minDist or param1 (the Canny threshold) is not
positive, and for HOUGH_GRADIENT when param2 (the accumulator threshold) is not positive:
https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/hough.cpp#L2271-L2283
This script records the error code for each argument, on the ring image of
imgproc_feature.py.

Run from the repository root:
    cpp_ref/.venv/Scripts/python scripts/opencv_ref/imgproc_hough_circles_args.py   # Windows
    cpp_ref/.venv/bin/python scripts/opencv_ref/imgproc_hough_circles_args.py       # Linux/macOS
"""

import os
import sys

import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _reference import REFERENCE_VERSION  # noqa: E402

assert cv2.__version__ == REFERENCE_VERSION, f"cv2 {cv2.__version__} is not the pinned {REFERENCE_VERSION}"
cv2.ipp.setUseIPP(False)  # measure the generic CPU path

import numpy as np

from _core_common import dump, tolist  # noqa: E402


def attempt(fn):
    try:
        return tolist(fn())
    except cv2.error as e:  # noqa: PERF203
        return f"cv2.error: {e.code}"


def ring():
    """The ring of imgproc_feature.py: |dist((x, y), (20, 19)) - 9| < 0.5 on a 40x40 image."""
    cy, cx = np.mgrid[0:40, 0:40]
    return (np.abs(np.sqrt((cx - 20.0) ** 2 + (cy - 19.0) ** 2) - 9.0) < 0.5).astype(np.uint8) * 255


def main() -> None:
    img = ring()
    g = cv2.HOUGH_GRADIENT
    results = {
        "StsOutOfRange": cv2.Error.StsOutOfRange,
        "dp0": attempt(lambda: cv2.HoughCircles(img, g, 0, 10, param1=100, param2=10)),
        "dp_negative": attempt(lambda: cv2.HoughCircles(img, g, -1, 10, param1=100, param2=10)),
        "min_dist0": attempt(lambda: cv2.HoughCircles(img, g, 1, 0, param1=100, param2=10)),
        "param1_0": attempt(lambda: cv2.HoughCircles(img, g, 1, 10, param1=0, param2=10)),
        "param2_0": attempt(lambda: cv2.HoughCircles(img, g, 1, 10, param1=100, param2=0)),
        "dp0_5": attempt(lambda: cv2.HoughCircles(img, g, 0.5, 10, param1=100, param2=10)),
    }
    dump("imgproc_hough_circles_args.py", results)


if __name__ == "__main__":
    main()
