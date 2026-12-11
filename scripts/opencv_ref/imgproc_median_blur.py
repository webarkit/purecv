"""OpenCV 4.10.0 medianBlur for #230: replicate border, ksize 1 copies, accepted types and sizes.

medianBlur copies the input for ksize 1 and asserts an odd ksize:
https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/median_blur.dispatch.cpp#L279-L310
ksize 3 and 5 take the sorting network (u8, u16, i16, f32; any channel count), larger sizes
the histogram paths (u8 with 1, 3 or 4 channels only), both with a replicate border:
https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/median_blur.simd.hpp#L843-L882
This script records which (depth, channels, ksize) OpenCV accepts, and outputs on wide rows
(full arrays for two cases, checksums for the rest).

Run from the repository root:
    cpp_ref/.venv/Scripts/python scripts/opencv_ref/imgproc_median_blur.py   # Windows
    cpp_ref/.venv/bin/python scripts/opencv_ref/imgproc_median_blur.py       # Linux/macOS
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


def pattern_wide(rows, cols, channels=1):
    """((x*x + 7*y*x + 29*c + 3*y) * 37) % 256, as imgproc_gaussian_bitexact.py."""
    y, x, c = np.meshgrid(np.arange(rows), np.arange(cols), np.arange(channels), indexing="ij")
    img = ((x * x + 7 * y * x + 29 * c + 3 * y) * 37) % 256
    return img if channels > 1 else img[:, :, 0].copy()


def as_depth(img, depth):
    """u8 pattern mapped into the depth's range: u16 * 257, i16 * 127 - 16000, f32 / 4 - 7."""
    if depth == "u16":
        return (img * 257).astype(np.uint16)
    if depth == "i16":
        return (img * 127 - 16000).astype(np.int16)
    if depth == "f32":
        return (img / 4.0 - 7.0).astype(np.float32)
    return img.astype(DTYPES[depth])


def checksum(a: np.ndarray) -> int:
    """sum((i + 1) * v) mod 2^32 over the row-major values, v taken as a signed 64-bit integer."""
    flat = a.astype(np.int64).ravel()
    weights = np.arange(1, flat.size + 1, dtype=np.int64)
    return int(np.sum(flat * weights) % (1 << 32))


def accepts(depth, cn, ksize):
    img = np.zeros((6, 7, cn), DTYPES[depth]) if cn > 1 else np.zeros((6, 7), DTYPES[depth])
    try:
        cv2.medianBlur(img, ksize)
        return True
    except cv2.error:
        return False


def main() -> None:
    acceptance = []
    for depth in DTYPES:
        for cn in (1, 2, 3, 4):
            for ksize in (-1, 0, 1, 2, 3, 5, 7, 9):
                acceptance.append([depth, cn, ksize, accepts(depth, cn, ksize)])

    checksums = []
    for depth, cn, ksizes in (
        ("u8", 1, (1, 3, 5, 7, 9, 15, 21)),
        ("u8", 3, (3, 5, 7, 9)),
        ("u8", 4, (3, 5, 7)),
        ("u8", 2, (3, 5)),
        ("u16", 1, (3, 5)),
        ("i16", 3, (3, 5)),
    ):
        src = as_depth(pattern_wide(9, 70, cn).astype(np.int64), depth)
        for ksize in ksizes:
            checksums.append([depth, cn, ksize, checksum(cv2.medianBlur(src, ksize))])

    f32 = as_depth(pattern_wide(5, 24, 1).astype(np.int64), "f32")
    results = {
        "acceptance": acceptance,
        "checksums": checksums,
        "u8_9x70_k7": tolist(cv2.medianBlur(pattern_wide(9, 70, 1).astype(np.uint8), 7).ravel()),
        "f32_5x24_k5": tolist(cv2.medianBlur(f32, 5).ravel()),
    }
    dump("imgproc_median_blur.py", results)


if __name__ == "__main__":
    main()
