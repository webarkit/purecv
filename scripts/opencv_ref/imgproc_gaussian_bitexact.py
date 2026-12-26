"""OpenCV 4.10.0 reference values for the get_gaussian_kernel / gaussian_blur fix (#229).

Complements imgproc_filter.py (the audit fixtures, 8x8) with:

- a sweep of getGaussianKernel(n, sigma, CV_64F) over sizes and sigmas, as the exact
  IEEE-754 bit patterns (hex), so the port of getGaussianKernelBitExact can be checked
  bit for bit;
- u8 GaussianBlur on rows wider than 64 elements (the ufixedpoint16 bit-exact path), full
  outputs for two cases and position-weighted checksums for a sweep of sizes, sigmas and
  borders. The checksum is sum((i + 1) * v) mod 2**32 over the row-major output.

Every input is defined here by a formula, so the Rust tests can rebuild it.

Run from the repository root:
    cpp_ref/.venv/Scripts/python scripts/opencv_ref/imgproc_gaussian_bitexact.py   # Windows
    cpp_ref/.venv/bin/python scripts/opencv_ref/imgproc_gaussian_bitexact.py       # Linux/macOS
"""

import os
import struct
import sys

import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _reference import REFERENCE_VERSION  # noqa: E402

assert cv2.__version__ == REFERENCE_VERSION, f"cv2 {cv2.__version__} is not the pinned {REFERENCE_VERSION}"
cv2.ipp.setUseIPP(False)  # measure the generic CPU path

import numpy as np

from _core_common import dump, tolist  # noqa: E402

KERNEL_SIZES = (1, 2, 3, 4, 5, 6, 7, 9, 11, 15, 21, 31)
KERNEL_SIGMAS = (0.0, 0.3, 0.5, 0.8, 1.0, 1.5, 2.0, 3.7)

BLUR_CASES = (
    # (ksize_w, ksize_h, sigma1, sigma2)
    (3, 3, 0.0, 0.0),
    (5, 5, 0.0, 0.0),
    (7, 7, 0.0, 0.0),
    (9, 9, 0.0, 0.0),
    (11, 11, 0.0, 0.0),
    (5, 5, 1.5, 0.0),
    (7, 7, 2.0, 2.0),
    (13, 13, 3.3, 0.0),
    (31, 31, 0.0, 0.0),
    (3, 5, 1.5, 0.0),
    (7, 3, 0.8, 2.5),
    (0, 0, 1.0, 0.0),
    (0, 0, 2.2, 0.7),
)
BORDERS = {
    "reflect101": cv2.BORDER_REFLECT_101,
    "replicate": cv2.BORDER_REPLICATE,
    "constant": cv2.BORDER_CONSTANT,
    "reflect": cv2.BORDER_REFLECT,
}


def f64_hex(v: float) -> str:
    return struct.pack(">d", float(v)).hex()


def pattern_wide(rows, cols, channels=1):
    """Wide test image: ((x*x + 7*y*x + 29*c + 3*y) * 37) % 256."""
    y, x, c = np.meshgrid(np.arange(rows), np.arange(cols), np.arange(channels), indexing="ij")
    img = ((x * x + 7 * y * x + 29 * c + 3 * y) * 37) % 256
    img = img.astype(np.uint8)
    return img if channels > 1 else img[:, :, 0].copy()


def checksum(a: np.ndarray) -> int:
    flat = a.astype(np.uint64).ravel()
    weights = np.arange(1, flat.size + 1, dtype=np.uint64)
    return int(np.sum(flat * weights) % (1 << 32))


def main() -> None:
    results = {}

    results["kernel_f64_hex"] = {
        f"n{n}_sigma{s}": [f64_hex(v) for v in cv2.getGaussianKernel(n, s, cv2.CV_64F).ravel()]
        for n in KERNEL_SIZES
        for s in KERNEL_SIGMAS
    }

    wide1 = pattern_wide(9, 70)  # 70 elements per row
    wide3 = pattern_wide(5, 24, 3)  # 72 elements per row
    full = {
        "u8_9x70_k7_sigma2_reflect101": tolist(cv2.GaussianBlur(wide1, (7, 7), 2.0, 2.0, borderType=cv2.BORDER_REFLECT_101)),
        "u8c3_5x24_k5_sigma0_reflect101": tolist(cv2.GaussianBlur(wide3, (5, 5), 0.0, borderType=cv2.BORDER_REFLECT_101)),
    }
    results["blur_full"] = full

    sums = {}
    for name, border in BORDERS.items():
        for kw, kh, s1, s2 in BLUR_CASES:
            for label, img in (("u8_9x70", wide1), ("u8c3_5x24", wide3)):
                key = f"{label}_k{kw}x{kh}_s{s1}_{s2}_{name}"
                dst = cv2.GaussianBlur(img, (kw, kh), s1, sigmaY=s2, borderType=border)
                sums[key] = checksum(dst)
    results["blur_checksum"] = sums

    dump("imgproc_gaussian_bitexact.py", results)


if __name__ == "__main__":
    main()
