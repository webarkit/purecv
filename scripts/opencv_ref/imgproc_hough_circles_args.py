"""OpenCV 4.10.0 argument checks of HoughCircles (HOUGH_GRADIENT) for the panic guard of #248.

HoughCircles raises StsOutOfRange when dp, minDist or param1 (the Canny threshold) is not
positive, and for HOUGH_GRADIENT when param2 (the accumulator threshold) is not positive:
https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/hough.cpp#L2271-L2283
This script records the error code for each argument, on the ring image of
imgproc_feature.py. It also records the inputs the assertion of L2269 rejects (an empty or
a multi-channel image), a NaN dp (dp = max(NaN, 1) at L1642 stays NaN, cvCeil gives the
accumulator a negative size at L1128 and its Mat constructor at L1136 fails with StsAssert
"s >= 0"), and a maxRadius whose number of radius bins,
cvRound((maxRadius - minRadius) / dp * 10), overflows int: OpenCV
allocates them with a negative size and the C++ runtime throws std::bad_array_new_length,
which cv2 reports as cv2.error with the message "bad array new length" (L1417-L1418).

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
        # A C++ exception other than cv::Exception reaches Python as cv2.error with its own
        # message; e.code then keeps the value of an earlier error, so the message is recorded.
        return f"cv2.error: {e.code}" if str(e).startswith("OpenCV(") else f"cv2.error: {e}"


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
        "StsAssert": cv2.Error.StsAssert,
        "empty_0x0": attempt(lambda: cv2.HoughCircles(np.zeros((0, 0), np.uint8), g, 1, 10, param1=100, param2=10)),
        "empty_0x5": attempt(lambda: cv2.HoughCircles(np.zeros((0, 5), np.uint8), g, 1, 10, param1=100, param2=10)),
        "empty_5x0": attempt(lambda: cv2.HoughCircles(np.zeros((5, 0), np.uint8), g, 1, 10, param1=100, param2=10)),
        "three_channels": attempt(lambda: cv2.HoughCircles(np.dstack([img] * 3), g, 1, 10, param1=100, param2=10)),
        "dp_nan": attempt(lambda: cv2.HoughCircles(img, g, float("nan"), 10, param1=100, param2=10)),
        "max_radius_3e8": attempt(
            lambda: cv2.HoughCircles(img, g, 1, 10, param1=100, param2=10, minRadius=5, maxRadius=300_000_000)
        ),
        "max_radius_int_max": attempt(
            lambda: cv2.HoughCircles(img, g, 1, 10, param1=100, param2=10, minRadius=5, maxRadius=2**31 - 1)
        ),
    }
    dump("imgproc_hough_circles_args.py", results)


if __name__ == "__main__":
    main()
