"""OpenCV 4.10.0 reference values for the structuring-element fix (#233).

Complements imgproc_filter.py with:
- getStructuringElement(MORPH_ELLIPSE) for every size from 1x1 to 15x15, as one string of
  '0'/'1' per element (row-major), so the rounding of each row's half-width is pinned for
  odd, even and non-square sizes;
- erode/dilate with an empty kernel (OpenCV substitutes a (1 + 2 * iterations)-square
  rectangle anchored at (iterations, iterations) and runs one pass) for 1 to 3 iterations
  and three borders, on the 8x8 pattern of imgproc_filter.py.

Run from the repository root:
    cpp_ref/.venv/Scripts/python scripts/opencv_ref/imgproc_morph_kernels.py   # Windows
    cpp_ref/.venv/bin/python scripts/opencv_ref/imgproc_morph_kernels.py       # Linux/macOS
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


def pattern_u8(rows, cols):
    """imgproc_filter.py's pattern: ((7*y + 13*x) * 37) % 256."""
    y, x = np.mgrid[0:rows, 0:cols]
    return (((7 * y + 13 * x) * 37) % 256).astype(np.uint8)


def main() -> None:
    results = {}
    results["ellipse"] = {
        f"{w}x{h}": "".join(str(int(v)) for v in cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (w, h)).ravel())
        for h in range(1, 16)
        for w in range(1, 16)
    }

    img = pattern_u8(8, 8)
    empty = np.zeros((0, 0), np.uint8)
    borders = {
        "constant": cv2.BORDER_CONSTANT,
        "replicate": cv2.BORDER_REPLICATE,
        "reflect101": cv2.BORDER_REFLECT_101,
    }
    e = {}
    for it in (1, 2, 3):
        for name, b in borders.items():
            e[f"erode_it{it}_{name}"] = tolist(cv2.erode(img, empty, iterations=it, borderType=b))
            e[f"dilate_it{it}_{name}"] = tolist(cv2.dilate(img, empty, iterations=it, borderType=b))
    results["empty_kernel"] = e

    dump("imgproc_morph_kernels.py", results)


if __name__ == "__main__":
    main()
