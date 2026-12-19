"""OpenCV 4.10.0 checks behind three review findings on the imgproc filters PR (#288).

1. f64 Sobel / Laplacian keep f64 precision: Sobel's kernel type is
   max(CV_32F, max(ddepth, sdepth)), so an f64 image runs in CV_64F:
   https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/deriv.cpp#L414-L466
   Cases: a unit step on a 2^24 baseline, ksize 5 and 7.
2. Laplacian adds d2x and d2y and applies scale and delta once, in the final convertTo:
   https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/deriv.cpp#L787-L874
   Cases: ksize 7 on f32 (scale 0.25, delta 3.5), u8 and i16 (scale 0.003, unsaturated),
   ksize 5 on u8, and a saddle 2^14 * ((x - 12)^2 - (y - 6)^2) whose two terms (about
   2^25) cancel, with delta 1.
3. GaussianBlur's size from sigma for sigma = inf and for a finite sigma whose size
   overflows an int (createGaussianKernels):
   https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/smooth.dispatch.cpp#L280-L300

Added for #294: Laplacian with ksize 1 and 3, which OpenCV runs as one filter2D whose CV_32F
kernel is multiplied by scale:
   https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/deriv.cpp#L815-L829
   Cases: u8, i16 and f32, ksize 1 and 3, (scale, delta) = (0.3, 0.5), (0.7, 0), (1, 0.5);
   f64 (pattern / 7, scale 0.3, delta 0.1), summed in f64 with the f32 kernel; a 3-channel
   10x8 u16 image (pattern * 200) with a replicated border, scale 0.3, delta 0.5.

Run from the repository root:
    cpp_ref/.venv/Scripts/python scripts/opencv_ref/imgproc_deriv_precision.py   # Windows
    cpp_ref/.venv/bin/python scripts/opencv_ref/imgproc_deriv_precision.py       # Linux/macOS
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

B101 = cv2.BORDER_REFLECT_101


def attempt(fn):
    try:
        return tolist(fn())
    except cv2.error as e:
        return f"cv2.error: {e.code}"
    except Exception as e:  # noqa: BLE001  (numpy/allocation errors are recorded, not raised)
        return f"{type(e).__name__}: {e}"


def laplacian_generic(src, ksize, scale, delta, border=B101):
    """cv2.Laplacian on the generic CPU path, the reference of cpp_ref/AGENTS.md rule 6.

    filter2D dispatches to AVX2 / FMA3 code, which rounds f32 sums differently, so the
    dispatch is off for this call only; the previous settings are restored after it.
    setUseOptimized also sets the IPP and OpenCL flags, so those are restored too:
    https://github.com/opencv/opencv/blob/4.10.0/modules/core/src/system.cpp#L892-L901
    """
    optimized, ipp, opencl = cv2.useOptimized(), cv2.ipp.useIPP(), cv2.ocl.useOpenCL()
    cv2.setUseOptimized(False)
    try:
        return tolist(cv2.Laplacian(src, -1, ksize=ksize, scale=scale, delta=delta, borderType=border).ravel())
    finally:
        cv2.setUseOptimized(optimized)
        cv2.ipp.setUseIPP(ipp)
        cv2.ocl.setUseOpenCL(opencl)


def step_f64():
    """6x12 f64: 2^24 left of column 6, 2^24 + 1 from column 6 on."""
    img = np.full((6, 12), 16777216.0, np.float64)
    img[:, 6:] += 1.0
    return img


def pattern_wide(rows, cols):
    """((x*x + 7*y*x + 3*y) * 37) % 256, the one-channel wide pattern of the other scripts."""
    y, x = np.mgrid[0:rows, 0:cols]
    return ((x * x + 7 * y * x + 3 * y) * 37) % 256


def saddle_f32():
    """12x24 f32 saddle: each second derivative is about 2^25 and they cancel."""
    y, x = np.mgrid[0:12, 0:24]
    return (16384.0 * ((x - 12) ** 2 - (y - 6) ** 2)).astype(np.float32)


def main() -> None:
    step = step_f64()
    p = pattern_wide(10, 24)
    # The (0.3, 0.5) cases with ksize 3 on u8 and f32 are `u8_k3` and `f32_k3`, as in #288.
    by_type = {
        "u8": p.astype(np.uint8),
        "i16": (p * 100 - 12000).astype(np.int16),
        "f32": p.astype(np.float32),
    }
    laplacian_k1_k3 = {}
    for name, src in by_type.items():
        for ksize in (1, 3):
            for scale, delta in ((0.3, 0.5), (0.7, 0), (1, 0.5)):
                key = f"{name}_k{ksize}_s{scale}_d{delta}"
                if key in ("u8_k3_s0.3_d0.5", "f32_k3_s0.3_d0.5"):
                    key = f"{name}_k3"
                laplacian_k1_k3[key] = laplacian_generic(src, ksize, scale, delta)
    u16c3 = (p * 200).astype(np.uint16).reshape(10, 8, 3)
    for ksize in (1, 3):
        laplacian_k1_k3[f"f64_k{ksize}_s0.3_d0.1"] = laplacian_generic(p / 7.0, ksize, 0.3, 0.1)
        laplacian_k1_k3[f"u16c3_k{ksize}_s0.3_d0.5_replicate"] = laplacian_generic(
            u16c3, ksize, 0.3, 0.5, cv2.BORDER_REPLICATE
        )
    results = {
        "f64_step": {
            "sobel_dx1_k5": tolist(cv2.Sobel(step, cv2.CV_64F, 1, 0, ksize=5, borderType=B101).ravel()),
            "sobel_dx1_k7": tolist(cv2.Sobel(step, cv2.CV_64F, 1, 0, ksize=7, borderType=B101).ravel()),
            "sobel_dx1_k3": tolist(cv2.Sobel(step, cv2.CV_64F, 1, 0, ksize=3, borderType=B101).ravel()),
            "scharr_dx1": tolist(cv2.Scharr(step, cv2.CV_64F, 1, 0, borderType=B101).ravel()),
            "laplacian_k1": tolist(cv2.Laplacian(step, cv2.CV_64F, ksize=1, borderType=B101).ravel()),
            "laplacian_k3": tolist(cv2.Laplacian(step, cv2.CV_64F, ksize=3, borderType=B101).ravel()),
            "sobel_dx1_k1": tolist(cv2.Sobel(step, cv2.CV_64F, 1, 0, ksize=1, borderType=B101).ravel()),
            "laplacian_k5": tolist(cv2.Laplacian(step, cv2.CV_64F, ksize=5, borderType=B101).ravel()),
            "laplacian_k7": tolist(cv2.Laplacian(step, cv2.CV_64F, ksize=7, borderType=B101).ravel()),
        },
        "laplacian_scale_delta": {
            "f32_k7": tolist(cv2.Laplacian(p.astype(np.float32), -1, ksize=7, scale=0.25, delta=3.5, borderType=B101).ravel()),
            "u8_k7": tolist(cv2.Laplacian(p.astype(np.uint8), -1, ksize=7, scale=0.003, delta=127.5, borderType=B101).ravel()),
            "u8_k5": tolist(cv2.Laplacian(p.astype(np.uint8), -1, ksize=5, scale=0.001, delta=100.5, borderType=B101).ravel()),
            "f32_saddle_k7_delta1": tolist(cv2.Laplacian(saddle_f32(), -1, ksize=7, scale=1.0, delta=1.0, borderType=B101).ravel()),
            "i16_k7": tolist(cv2.Laplacian((p * 100 - 12000).astype(np.int16), -1, ksize=7, scale=0.003, delta=3.5, borderType=B101).ravel()),
            **laplacian_k1_k3,
        },
        "gaussian_size": {
            "sigma_inf": attempt(lambda: cv2.GaussianBlur(np.zeros((5, 5), np.uint8), (0, 0), float("inf"))),
            "sigma_1e9_u8": attempt(lambda: cv2.GaussianBlur(np.zeros((5, 5), np.uint8), (0, 0), 1e9)),
            "sigma_1e9_f32": attempt(lambda: cv2.GaussianBlur(np.zeros((5, 5), np.float32), (0, 0), 1e9)),
            "sigma_nan": attempt(lambda: cv2.GaussianBlur(np.zeros((5, 5), np.uint8), (0, 0), float("nan"))),
            "sigma_4e8_u8": attempt(lambda: cv2.GaussianBlur(np.zeros((5, 5), np.uint8), (0, 0), 4e8)),
            "sigma_4e8_f32": attempt(lambda: cv2.GaussianBlur(np.zeros((5, 5), np.float32), (0, 0), 4e8)),
            "sigma_nan_f32": attempt(lambda: cv2.GaussianBlur(np.zeros((5, 5), np.float32), (0, 0), float("nan"))),
            "sigma_inf_f32": attempt(lambda: cv2.GaussianBlur(np.zeros((5, 5), np.float32), (0, 0), float("inf"))),
            "width3_sigma2_inf_u8": attempt(lambda: cv2.GaussianBlur(np.zeros((5, 5), np.uint8), (3, 0), 1.0, sigmaY=float("inf"))),
            "sigma_100_u8_shape": attempt(lambda: cv2.GaussianBlur(np.zeros((5, 5), np.uint8), (0, 0), 100.0).shape),
            "kernel_sigma_inf_k5": attempt(lambda: cv2.getGaussianKernel(5, float("inf")).ravel()),
        },
    }
    dump("imgproc_deriv_precision.py", results)


if __name__ == "__main__":
    main()
