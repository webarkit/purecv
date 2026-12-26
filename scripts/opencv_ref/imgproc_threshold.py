"""OpenCV 4.10.0 reference values for the threshold fix (#235).

Complements imgproc_filter.py (the audit fixtures, 8x8) with rows of 80 elements, so the
u8 SIMD lanes are exercised, and with the cases the fix changes:

- integer depths: thresh floored (and returned floored), maxval rounded half to even and
  saturated, TRUNC writing the floored thresh, and the out-of-range thresh shortcuts
  (thresh < 0 or >= the type maximum) for u8, i16 and u16;
- THRESH_OTSU on u8 and u16 and THRESH_TRIANGLE on u8 (including a histogram whose peak
  is right of centre, which takes the flipped branch), with the five base types.

Each case records [returned thresh, checksum], where the checksum is
sum((i + 1) * (v - min_of_type)) mod 2**32 over the row-major output, plus two full
outputs. Every input is defined by a formula, so the Rust tests can rebuild it.

Run from the repository root:
    cpp_ref/.venv/Scripts/python scripts/opencv_ref/imgproc_threshold.py   # Windows
    cpp_ref/.venv/bin/python scripts/opencv_ref/imgproc_threshold.py       # Linux/macOS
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

TYPES = {
    "binary": cv2.THRESH_BINARY,
    "binary_inv": cv2.THRESH_BINARY_INV,
    "trunc": cv2.THRESH_TRUNC,
    "tozero": cv2.THRESH_TOZERO,
    "tozero_inv": cv2.THRESH_TOZERO_INV,
}


def wide_u8(rows, cols):
    """((x*x + 7*y*x + 3*y) * 37) % 256: every u8 value appears."""
    y, x = np.mgrid[0:rows, 0:cols]
    return (((x * x + 7 * y * x + 3 * y) * 37) % 256).astype(np.uint8)


def skewed_u8(rows, cols):
    """A histogram with its peak right of centre: 200 + ((x + 3*y) % 40) for most pixels,
    ((x*7 + y*13) % 120) for every fifth one."""
    y, x = np.mgrid[0:rows, 0:cols]
    a = 200 + ((x + 3 * y) % 40)
    b = (x * 7 + y * 13) % 120
    return np.where((x + y) % 5 == 0, b, a).astype(np.uint8)


def checksum(a: np.ndarray, offset: int) -> int:
    flat = (a.astype(np.int64).ravel() - offset).astype(np.uint64)
    weights = np.arange(1, flat.size + 1, dtype=np.uint64)
    return int(np.sum(flat * weights) % (1 << 32))


def main() -> None:
    results = {}
    u8 = wide_u8(4, 80)
    i16 = u8.astype(np.int16) * 127 - 16000  # -16000 .. 16385
    u16 = u8.astype(np.uint16) * 257  # 0 .. 65535
    skew = skewed_u8(4, 80)

    cases = {}
    u8_params = [(127.5, 200.0), (-1.0, 200.0), (-0.5, 254.6), (254.9, 1.5), (255.0, 300.0), (0.0, 2.5), (100.7, 3.5), (300.0, -7.0)]
    for t, m in u8_params:
        for name, ty in TYPES.items():
            ret, dst = cv2.threshold(u8, t, m, ty)
            cases[f"u8_{name}_t{t}_m{m}"] = [ret, checksum(dst, 0)]
    for t, m in [(20.5, 90.6), (-40000.0, 5.5), (32767.0, 100.0), (1000.2, 40000.0)]:
        for name, ty in TYPES.items():
            ret, dst = cv2.threshold(i16, t, m, ty)
            cases[f"i16_{name}_t{t}_m{m}"] = [ret, checksum(dst, -32768)]
    for t, m in [(30000.5, 1000.5), (-3.0, 7.0), (65535.0, 70000.0)]:
        for name, ty in TYPES.items():
            ret, dst = cv2.threshold(u16, t, m, ty)
            cases[f"u16_{name}_t{t}_m{m}"] = [ret, checksum(dst, 0)]
    results["fixed"] = cases

    auto = {}
    for name, ty in TYPES.items():
        ret, dst = cv2.threshold(u8, 0, 255, ty | cv2.THRESH_OTSU)
        auto[f"u8_otsu_{name}"] = [ret, checksum(dst, 0)]
        ret, dst = cv2.threshold(skew, 0, 200, ty | cv2.THRESH_OTSU)
        auto[f"skew_otsu_{name}"] = [ret, checksum(dst, 0)]
        ret, dst = cv2.threshold(u16, 0, 60000, ty | cv2.THRESH_OTSU)
        auto[f"u16_otsu_{name}"] = [ret, checksum(dst, 0)]
        ret, dst = cv2.threshold(u8, 0, 255, ty | cv2.THRESH_TRIANGLE)
        auto[f"u8_triangle_{name}"] = [ret, checksum(dst, 0)]
        ret, dst = cv2.threshold(skew, 0, 200, ty | cv2.THRESH_TRIANGLE)
        auto[f"skew_triangle_{name}"] = [ret, checksum(dst, 0)]
    results["auto"] = auto

    ret, dst = cv2.threshold(u8, -1.0, 200.0, cv2.THRESH_BINARY)
    results["full_u8_binary_t-1_m200"] = [ret, tolist(dst)]
    ret, dst = cv2.threshold(skew, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_TRIANGLE)
    results["full_skew_triangle_binary"] = [ret, tolist(dst)]

    def err(fn):
        try:
            fn()
            return "ok"
        except cv2.error as e:  # noqa: PERF203
            return f"cv2.error: {e.code}"

    results["rejected"] = {
        "i8": err(lambda: cv2.threshold(u8.astype(np.int8), 10, 20, cv2.THRESH_BINARY)),
        "i32": err(lambda: cv2.threshold(u8.astype(np.int32), 10, 20, cv2.THRESH_BINARY)),
        "otsu_u8c3": err(lambda: cv2.threshold(cv2.merge([u8, u8, u8]), 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)),
        "otsu_f32": err(lambda: cv2.threshold(u8.astype(np.float32), 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)),
        "otsu_i16": err(lambda: cv2.threshold(i16, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)),
        "triangle_u16": err(lambda: cv2.threshold(u16, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_TRIANGLE)),
    }

    dump("imgproc_threshold.py", results)


if __name__ == "__main__":
    main()
