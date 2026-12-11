"""OpenCV 4.10.0 bilateralFilter for #231: circular window, L1 colour distance, clamps, types.

bilateralFilter dispatches u8 and f32 and rejects other depths:
https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/bilateral_filter.dispatch.cpp#L403-L430
bilateralFilter_8u / _32f take sigma <= 0 as 1, radius = max(d/2 or cvRound(1.5*sigmaSpace), 1),
a circular window and the sum of absolute channel differences, 1 or 3 channels only:
https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/bilateral_filter.dispatch.cpp#L155-L302
This script records which (depth, channels) OpenCV accepts and full outputs on the wide
pattern of imgproc_gaussian_bitexact.py for u8 and f32, 1 and 3 channels.

Run from the repository root:
    cpp_ref/.venv/Scripts/python scripts/opencv_ref/imgproc_bilateral.py   # Windows
    cpp_ref/.venv/bin/python scripts/opencv_ref/imgproc_bilateral.py       # Linux/macOS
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

DTYPES = {"u8": np.uint8, "i8": np.int8, "u16": np.uint16, "i16": np.int16, "i32": np.int32, "f32": np.float32, "f64": np.float64}
BORDERS = {"reflect101": cv2.BORDER_REFLECT_101, "replicate": cv2.BORDER_REPLICATE, "constant": cv2.BORDER_CONSTANT}

# (d, sigma_color, sigma_space, border)
CASES = [
    (5, 50.0, 50.0, "reflect101"),
    (9, 30.0, 4.0, "replicate"),
    (0, 25.0, 2.0, "constant"),
    (-1, 0.0, 0.0, "reflect101"),
    (1, 40.0, 3.0, "reflect101"),
]


def pattern_wide(rows, cols, channels=1):
    """((x*x + 7*y*x + 29*c + 3*y) * 37) % 256, as imgproc_gaussian_bitexact.py."""
    y, x, c = np.meshgrid(np.arange(rows), np.arange(cols), np.arange(channels), indexing="ij")
    img = ((x * x + 7 * y * x + 29 * c + 3 * y) * 37) % 256
    return img if channels > 1 else img[:, :, 0].copy()


def accepts(depth, cn):
    img = np.zeros((6, 7, cn), DTYPES[depth]) if cn > 1 else np.zeros((6, 7), DTYPES[depth])
    img.flat[0] = 1
    try:
        cv2.bilateralFilter(img, 5, 10.0, 10.0)
        return True
    except cv2.error:
        return False


def main() -> None:
    acceptance = [[d, cn, accepts(d, cn)] for d in DTYPES for cn in (1, 2, 3, 4)]
    outputs = []
    for depth in ("u8", "f32"):
        for cn in (1, 3):
            src = pattern_wide(9, 70, cn)
            src = src.astype(np.uint8) if depth == "u8" else (src / 4.0 - 7.0).astype(np.float32)
            for d, sc, ss, border in CASES:
                out = cv2.bilateralFilter(src, d, sc, ss, borderType=BORDERS[border])
                outputs.append([depth, cn, d, sc, ss, border, tolist(out.ravel())])
    flat = np.full((4, 5), 3.5, np.float32)
    results = {
        "acceptance": acceptance,
        "outputs": outputs,
        "f32_flat_is_copied": bool(np.array_equal(cv2.bilateralFilter(flat, 5, 10.0, 10.0), flat)),
    }
    dump("imgproc_bilateral.py", results)


if __name__ == "__main__":
    main()
