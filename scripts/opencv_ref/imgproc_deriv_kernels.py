"""OpenCV 4.10.0 getDerivKernels sweep for #232: Sobel kernels of every odd size and Scharr.

getDerivKernels picks Scharr for ksize <= 0 and the Sobel recurrence otherwise; ksize 1 means
a 3-tap derivative with no smoothing on an axis of non-zero order:
https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/deriv.cpp#L56-L173
This script records, for each (ksize, dx, dy, normalize), both kernels or the error code,
and Sobel / Laplacian of large kernels on a float image.

Run from the repository root:
    cpp_ref/.venv/Scripts/python scripts/opencv_ref/imgproc_deriv_kernels.py   # Windows
    cpp_ref/.venv/bin/python scripts/opencv_ref/imgproc_deriv_kernels.py       # Linux/macOS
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

KSIZES = [-1, 0, 1, 2, 3, 5, 7, 9, 15, 31, 33]


def kernels(dx, dy, ksize, normalize):
    try:
        kx, ky = cv2.getDerivKernels(dx, dy, ksize, normalize=normalize, ktype=cv2.CV_64F)
        return [tolist(kx.ravel()), tolist(ky.ravel())]
    except cv2.error as e:
        return f"cv2.error: {e.code}"


def pattern_f32(rows, cols):
    """((x*x + 7*y*x + 3*y) * 37) % 256 as float32 (the pattern_wide of imgproc_gaussian_bitexact.py, one channel)."""
    y, x = np.mgrid[0:rows, 0:cols]
    return (((x * x + 7 * y * x + 3 * y) * 37) % 256).astype(np.float32)


def main() -> None:
    sweep = []
    for ksize in KSIZES:
        for dx in range(4):
            for dy in range(4):
                for normalize in (False, True):
                    sweep.append([ksize, dx, dy, normalize, kernels(dx, dy, ksize, normalize)])

    img = pattern_f32(12, 40)
    b = cv2.BORDER_REFLECT_101
    results = {
        "sweep": sweep,
        "sobel_f32_12x40_dx1_dy0_k9": tolist(cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=9, borderType=b).ravel()),
        "sobel_f32_12x40_dx0_dy2_k1": tolist(cv2.Sobel(img, cv2.CV_32F, 0, 2, ksize=1, borderType=b).ravel()),
        "sobel_f32_12x40_dx1_dy1_k1": tolist(cv2.Sobel(img, cv2.CV_32F, 1, 1, ksize=1, borderType=b).ravel()),
        "laplacian_f32_12x40_k7": tolist(cv2.Laplacian(img, cv2.CV_32F, ksize=7, borderType=b).ravel()),
        "sobel_ksize0_is_scharr": bool(
            np.array_equal(
                cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=0, borderType=b),
                cv2.Scharr(img, cv2.CV_32F, 1, 0, borderType=b),
            )
        ),
    }
    dump("imgproc_deriv_kernels.py", results)


if __name__ == "__main__":
    main()
