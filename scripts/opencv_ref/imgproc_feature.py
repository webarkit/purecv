"""OpenCV 4.10.0 reference values for the imgproc feature rows (docs/parity/4.10.0/imgproc.md).

Rows: canny, corner_harris, corner_min_eigen_val, corner_eigen_vals_and_vecs,
pre_corner_detect, good_features_to_track, corner_sub_pix, hough_lines, hough_lines_p,
hough_circles; and getRectSubPix, both the patches corner_sub_pix takes ("get_rect_sub_pix")
and the public function ("get_rect_sub_pix_public").

Every input is defined here by a formula, so tests/parity_imgproc.rs can rebuild it.

The corner responses ("corners") and "good_features_to_track" are measured on the generic CPU
path (`generic`): the AVX code of corner.avx.cpp and the AVX2 / FMA3 filters round differently.
`dispatched_path_differs` lists the cases the dispatched path changes, for the responses with the
number of values that differ.

Run from the repository root:
    cpp_ref/.venv/Scripts/python scripts/opencv_ref/imgproc_feature.py   # Windows
    cpp_ref/.venv/bin/python scripts/opencv_ref/imgproc_feature.py       # Linux/macOS
"""

import os
import re
import sys

import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _reference import REFERENCE_VERSION  # noqa: E402

assert cv2.__version__ == REFERENCE_VERSION, f"cv2 {cv2.__version__} is not the pinned {REFERENCE_VERSION}"
cv2.ipp.setUseIPP(False)  # measure the generic CPU path

import numpy as np

from _core_common import dump, tolist  # noqa: E402
from _features2d_common import fnv1a32, hash32  # noqa: E402


def attempt(fn):
    try:
        return tolist(fn())
    except cv2.error as e:  # noqa: PERF203
        return f"cv2.error: {e.code} {e.err}".strip()


def generic(fn):
    """Runs `fn` on the generic CPU path, the reference of cpp_ref/AGENTS.md rule 6.

    setUseOptimized also sets the IPP and OpenCL flags, so the three are restored:
    https://github.com/opencv/opencv/blob/4.10.0/modules/core/src/system.cpp#L892-L901
    """
    optimized, ipp, opencl = cv2.useOptimized(), cv2.ipp.useIPP(), cv2.ocl.useOpenCL()
    cv2.setUseOptimized(False)
    try:
        return fn()
    finally:
        cv2.setUseOptimized(optimized)
        cv2.ipp.setUseIPP(ipp)
        cv2.ocl.setUseOpenCL(opencl)


def pattern_u8(rows, cols):
    """Deterministic test image: ((7*y + 13*x) * 37) % 256."""
    y, x = np.mgrid[0:rows, 0:cols]
    return (((7 * y + 13 * x) * 37) % 256).astype(np.uint8)


def square_u8(size=16, lo=20, hi=220, x0=4, x1=12):
    """A bright square (rows/cols x0..x1 exclusive) on a dark background."""
    img = np.full((size, size), lo, np.uint8)
    img[x0:x1, x0:x1] = hi
    return img


def asymmetric_u8():
    """9x11, no symmetry: flat 40, a 4x5 block of 200 and a 4x4 corner of pattern_u8.

    The top right and the bottom left stay flat. 99 pixels and 11 columns are not multiples of
    4, so OpenCV's 4-lane loops leave a scalar tail.
    """
    img = np.full((9, 11), 40, np.uint8)
    img[1:5, 0:5] = 200
    img[5:9, 7:11] = pattern_u8(9, 11)[5:9, 7:11]
    return img


def diamond_u8(rows=24, cols=26):
    """200 inside |x - 12| + |y - 11| <= 7, 30 outside: edges along both diagonals."""
    y, x = np.mgrid[0:rows, 0:cols]
    return np.where(np.abs(x - 12) + np.abs(y - 11) <= 7, 200, 30).astype(np.uint8)


def border_u8():
    """12x14, 30 with row 0 and column 0 at 200 and rows 9.., columns 10.. at 160: edges on
    the border of the image."""
    img = np.full((12, 14), 30, np.uint8)
    img[0, :] = 200
    img[:, 0] = 200
    img[9:, 10:] = 160
    return img


def blobs_u8(rows=75, cols=101):
    """Discs over noise, many edges in every direction; integers only, so that the Rust test
    rebuilds it. Noise n(y, x) = hash32((y * cols + x) ^ 0x85EBCA6B) & 0x1F; background
    40 + n; disc i = 0..13 in order, h = hash32(i ^ 0x9E3779B9): centre (h % cols,
    (h >> 8) % rows), radius 3 + (h >> 16) % 13, level ((h >> 24) & 0xDF) + n, inside
    (x - cx)^2 + (y - cy)^2 <= r^2."""
    img = np.empty((rows, cols), np.uint8)
    noise = [[hash32((y * cols + x) ^ 0x85EBCA6B) & 0x1F for x in range(cols)] for y in range(rows)]
    level = [[40] * cols for _ in range(rows)]
    for i in range(14):
        h = hash32(i ^ 0x9E3779B9)
        cx, cy, r, v = h % cols, (h >> 8) % rows, 3 + (h >> 16) % 13, (h >> 24) & 0xDF
        for y in range(rows):
            for x in range(cols):
                if (x - cx) ** 2 + (y - cy) ** 2 <= r * r:
                    level[y][x] = v
    for y in range(rows):
        for x in range(cols):
            img[y, x] = level[y][x] + noise[y][x]
    return img


def canny_cases(sq, sq_f32, mixed, img8):
    """Canny on the generic path (setUseOptimized(False)), and the cases the dispatched path
    changes. The large blobs image is recorded as the FNV-1a of its output, the number of edge
    pixels and the shape."""
    diamond, border, blobs = diamond_u8(), border_u8(), blobs_u8()
    three = np.dstack([sq, mixed, pattern_u8(16, 16)])
    stripe = np.zeros((10, 10), np.uint8)  # test_canny of src/imgproc/tests.rs
    stripe[:, 4:7] = 255
    calls = {
        "square_t50_t150": lambda: cv2.Canny(sq, 50, 150),
        "square_t50_t150_l2": lambda: cv2.Canny(sq, 50, 150, L2gradient=True),
        "square_t100_t800_l1": lambda: cv2.Canny(sq, 100, 800),
        "square_t799_t801_l1_tie": lambda: cv2.Canny(sq, 799, 801),
        "square_t800_t800_l1_tie": lambda: cv2.Canny(sq, 800, 800),
        "mixed_t50_t150": lambda: cv2.Canny(mixed, 50, 150),
        "mixed_t50_t150_l2": lambda: cv2.Canny(mixed, 50, 150, L2gradient=True),
        "mixed_t20_t60_k5": lambda: cv2.Canny(mixed, 20, 60, apertureSize=5),
        "pattern_t100_t200": lambda: cv2.Canny(img8, 100, 200),
        "pattern_t100_t200_l2": lambda: cv2.Canny(img8, 100, 200, L2gradient=True),
        "square_swapped_thresholds": lambda: cv2.Canny(sq, 150, 50),
        "square_t50_t150_k7": lambda: cv2.Canny(sq, 50, 150, apertureSize=7),
        "f32_rejected": lambda: cv2.Canny(sq_f32, 50, 150),
        "k4_rejected": lambda: cv2.Canny(sq, 50, 150, apertureSize=4),
        # Scharr: -1 has the CV_CANNY_L2_GRADIENT bit (1 << 31), so without L2gradient it
        # becomes 0x7fffffff and is rejected; 3 | (1 << 31) is 3 with L2gradient.
        # https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/canny.cpp#L838-L847
        "square_t50_t150_scharr_l2": lambda: cv2.Canny(sq, 50, 150, apertureSize=-1, L2gradient=True),
        "mixed_t200_t600_scharr_l2": lambda: cv2.Canny(mixed, 200, 600, apertureSize=-1, L2gradient=True),
        "scharr_l1_rejected": lambda: cv2.Canny(sq, 50, 150, apertureSize=-1),
        "square_t50_t150_k3_l2_flag": lambda: cv2.Canny(sq, 50, 150, apertureSize=3 - 2**31),
        "square_t50_t150_k7_l2": lambda: cv2.Canny(sq, 50, 150, apertureSize=7, L2gradient=True),
        "mixed_t300_t900_k7": lambda: cv2.Canny(mixed, 300, 900, apertureSize=7),
        "mixed_t300_t900_k7_l2": lambda: cv2.Canny(mixed, 300, 900, apertureSize=7, L2gradient=True),
        "i32_rejected": lambda: cv2.Canny(sq.astype(np.int32), 50, 150),
        "f64_rejected": lambda: cv2.Canny(sq.astype(np.float64), 50, 150),
        "u16_rejected": lambda: cv2.Canny(sq.astype(np.uint16), 50, 150),
        # purecv rejects more than one channel; OpenCV takes, at each pixel, the channel with
        # the largest magnitude.
        "three_channels_t50_t150": lambda: cv2.Canny(three, 50, 150),
        "empty_0x0": lambda: cv2.Canny(np.zeros((0, 0), np.uint8), 50, 150),
        "empty_0x5": lambda: cv2.Canny(np.zeros((0, 5), np.uint8), 50, 150),
        "empty_5x0": lambda: cv2.Canny(np.zeros((5, 0), np.uint8), 50, 150),
        # Canny(dx, dy, ...), the overload HoughCircles calls, with derivatives without columns
        # or rows: an empty output (None), no error.
        "dx_dy_5x0": lambda: cv2.Canny(np.zeros((5, 0), np.int16), np.zeros((5, 0), np.int16), 50, 150),
        "dx_dy_0x5": lambda: cv2.Canny(np.zeros((0, 5), np.int16), np.zeros((0, 5), np.int16), 50, 150),
        "one_pixel": lambda: cv2.Canny(np.full((1, 1), 200, np.uint8), 50, 150),
        "one_row_step": lambda: cv2.Canny(np.array([[0] * 6 + [200] * 6], np.uint8), 50, 150),
        "one_column_step": lambda: cv2.Canny(np.array([[0] * 5 + [200] * 4], np.uint8).T.copy(), 50, 150),
        "stripe_t50_t150": lambda: cv2.Canny(stripe, 50, 150),
        "diamond_t50_t150": lambda: cv2.Canny(diamond, 50, 150),
        "diamond_t50_t150_l2": lambda: cv2.Canny(diamond, 50, 150, L2gradient=True),
        "border_t50_t150": lambda: cv2.Canny(border, 50, 150),
        "border_t100_t400_k5_l2": lambda: cv2.Canny(border, 100, 400, apertureSize=5, L2gradient=True),
        # cvFloor of NaN or of a value outside int: INT_MIN on x86-64 (undefined in OpenCV's
        # documentation); with L2gradient, std::min(32767.0, NaN) is 32767.
        "mixed_huge_thresholds": lambda: cv2.Canny(mixed, 1e10, 1e10),
        "mixed_nan_thresholds": lambda: cv2.Canny(mixed, float("nan"), float("nan")),
        "mixed_nan_thresholds_l2": lambda: cv2.Canny(mixed, float("nan"), float("nan"), L2gradient=True),
        "mixed_negative_thresholds": lambda: cv2.Canny(mixed, -20, -5),
        # below INT_MIN: (int)value is INT_MIN, then INT_MIN > value subtracts 1 and wraps.
        "mixed_huge_negative_thresholds": lambda: cv2.Canny(mixed, -1e10, -1e10),
        "mixed_huge_negative_thresholds_l2": lambda: cv2.Canny(mixed, -1e10, -1e10, L2gradient=True),
    }
    big = {
        "blobs_t40_t120": lambda: cv2.Canny(blobs, 40, 120),
        "blobs_t40_t120_l2": lambda: cv2.Canny(blobs, 40, 120, L2gradient=True),
        "blobs_t150_t450_k5": lambda: cv2.Canny(blobs, 150, 450, apertureSize=5),
        "blobs_t600_t1800_k7_l2": lambda: cv2.Canny(blobs, 600, 1800, apertureSize=7, L2gradient=True),
        "blobs_t150_t450_scharr_l2": lambda: cv2.Canny(blobs, 150, 450, apertureSize=-1, L2gradient=True),
    }

    def same(a, b):
        if isinstance(a, np.ndarray) and isinstance(b, np.ndarray):
            return a.shape == b.shape and bool((a == b).all())
        return type(a) is type(b) and (not isinstance(a, str) or a == b)

    def run(fn):
        try:
            return fn()
        except cv2.error as e:
            return f"cv2.error: {e.code} {e.err}".strip()

    cn = {
        "src_square": tolist(sq),
        "src_mixed": tolist(mixed),
        "src_pattern": tolist(img8),
        "src_diamond": tolist(diamond),
        "src_border": tolist(border),
        "src_blobs_fnv1a32": fnv1a32(blobs.tobytes()),
    }
    differs = []
    for key, fn in {**calls, **big}.items():
        value = generic(lambda f=fn: run(f))
        if not same(value, run(fn)):
            differs.append(key)
        if key in big:
            cn[key] = {"fnv1a32": fnv1a32(value.tobytes()), "edges": int((value != 0).sum()), "shape": list(value.shape)}
        else:
            cn[key] = tolist(value)
    cn["dispatched_path_differs"] = differs
    # Which apertures Canny accepts, with and without L2gradient, on pattern_u8(8, 8):
    # "ok" or the error. i32::MIN is 1 << 31, CV_CANNY_L2_GRADIENT.
    imin = -(2**31)
    apertures = [0, 1, 2, 3, 4, 5, 7, 9, 11, 31, -1, -3, imin, imin | 3, imin | 7, imin | 9]
    checks = {}
    for l2 in (False, True):
        for a in apertures:
            r = run(lambda a=a, l2=l2: generic(lambda: cv2.Canny(img8, 50, 150, apertureSize=a, L2gradient=l2)))
            checks[f"{a}_{'l2' if l2 else 'l1'}"] = r if isinstance(r, str) else "ok"
    cn["aperture_checks"] = checks
    cn["sobel_dx_16s_square"] = tolist(cv2.Sobel(sq, cv2.CV_16S, 1, 0, ksize=3))
    return cn


def corner_cases(sq, sq_f32, mixed):
    """The corner responses: values, the cases the dispatched path changes, and the errors."""
    calls = {
        "harris_f32_b3_k3_0.04": lambda: cv2.cornerHarris(sq_f32, 3, 3, 0.04),
        "harris_u8_b3_k3_0.04": lambda: cv2.cornerHarris(sq, 3, 3, 0.04),
        "harris_f32_b5_k3_0.04": lambda: cv2.cornerHarris(sq_f32, 5, 3, 0.04),
        "harris_f32_b3_scharr_0.04": lambda: cv2.cornerHarris(sq_f32, 3, -1, 0.04),
        "harris_f32_b3_k5_0.06": lambda: cv2.cornerHarris(sq_f32, 3, 5, 0.06),
        "harris_f32_b3_k3_replicate": lambda: cv2.cornerHarris(sq_f32, 3, 3, 0.04, borderType=cv2.BORDER_REPLICATE),
        "harris_f32_b2_even": lambda: cv2.cornerHarris(sq_f32, 2, 3, 0.04),
        "min_eigen_f32_b3_k3": lambda: cv2.cornerMinEigenVal(sq_f32, 3, ksize=3),
        "min_eigen_u8_b3_k3": lambda: cv2.cornerMinEigenVal(sq, 3, ksize=3),
        "min_eigen_f32_b5_k3": lambda: cv2.cornerMinEigenVal(sq_f32, 5, ksize=3),
        "eigen_vals_vecs_f32_b3_k3": lambda: cv2.cornerEigenValsAndVecs(sq_f32, 3, 3),
        "pre_corner_f32_k3": lambda: cv2.preCornerDetect(sq_f32, 3),
        "pre_corner_u8_k3": lambda: cv2.preCornerDetect(sq, 3),
        "pre_corner_f32_k5": lambda: cv2.preCornerDetect(sq_f32, 5),
        "mixed_harris_u8_b3_k3": lambda: cv2.cornerHarris(mixed, 3, 3, 0.04),
        "mixed_min_eigen_u8_b3_k3": lambda: cv2.cornerMinEigenVal(mixed, 3, ksize=3),
        "asym_harris_f32_b3_k3_constant": lambda: cv2.cornerHarris(asym["f32"], 3, 3, 0.04, borderType=cv2.BORDER_CONSTANT),
        "asym_eigen_f32_b3_k3_replicate": lambda: cv2.cornerEigenValsAndVecs(asym["f32"], 3, 3, borderType=cv2.BORDER_REPLICATE),
        "asym_pre_corner_f32_k3_constant": lambda: cv2.preCornerDetect(asym["f32"], 3, borderType=cv2.BORDER_CONSTANT),
    }
    # The f32 image is asymmetric_u8 / 7 (an f32 division), so that its sums are not exact.
    asym = {"u8": asymmetric_u8(), "f32": asymmetric_u8().astype(np.float32) / np.float32(7)}
    for depth, img in asym.items():
        # (block_size, ksize); ksize 0 and -1 are Scharr, with different scales.
        for block, ksize in ((2, 3), (4, 3), (3, -1), (3, 0), (3, 1), (3, 5), (7, 7)):
            key = f"{depth}_b{block}_k{ksize}"
            calls[f"asym_harris_{key}"] = lambda i=img, b=block, k=ksize: cv2.cornerHarris(i, b, k, 0.04)
            calls[f"asym_min_eigen_{key}"] = lambda i=img, b=block, k=ksize: cv2.cornerMinEigenVal(i, b, ksize=k)
        for block, ksize in ((3, 3), (2, 5)):
            key = f"{depth}_b{block}_k{ksize}"
            calls[f"asym_eigen_{key}"] = lambda i=img, b=block, k=ksize: cv2.cornerEigenValsAndVecs(i, b, k)
        for ksize in (1, 3, 5, 7):
            calls[f"asym_pre_corner_{depth}_k{ksize}"] = lambda i=img, k=ksize: cv2.preCornerDetect(i, k)

    co = {}
    differs = {}
    for key, fn in calls.items():
        value = generic(fn)
        co[key] = tolist(value)
        n = int((fn() != value).sum())
        if n:
            differs[key] = f"{n} of {value.size}"
    co["dispatched_path_differs"] = differs

    # OpenCV's answer to every depth, to 3 channels and to an empty image.
    zeros = {
        "i8": np.zeros((8, 8), np.int8),
        "u16": np.zeros((8, 8), np.uint16),
        "i16": np.zeros((8, 8), np.int16),
        "i32": np.zeros((8, 8), np.int32),
        "f64": np.zeros((8, 8), np.float64),
        "u8c3": np.zeros((8, 8, 3), np.uint8),
        "f32c3": np.zeros((8, 8, 3), np.float32),
        "empty": np.zeros((0, 0), np.uint8),
    }
    functions = {
        "corner_harris": lambda i: cv2.cornerHarris(i, 3, 3, 0.04),
        "corner_min_eigen_val": lambda i: cv2.cornerMinEigenVal(i, 3, ksize=3),
        "corner_eigen_vals_and_vecs": lambda i: cv2.cornerEigenValsAndVecs(i, 3, 3),
        "pre_corner_detect": lambda i: cv2.preCornerDetect(i, 3),
        "good_features_to_track": lambda i: cv2.goodFeaturesToTrack(i, 10, 0.01, 3),
    }
    co["inputs"] = {
        name: {fname: attempt(lambda: fn(img)) for fname, fn in functions.items()} for name, img in zeros.items()
    }
    u8 = np.zeros((8, 8), np.uint8)
    co["arguments"] = {
        **{f"harris_b{b}": attempt(lambda: cv2.cornerHarris(u8, b, 3, 0.04)) for b in (0, -1)},
        **{f"harris_k{k}": attempt(lambda: cv2.cornerHarris(u8, 3, k, 0.04)) for k in (2, 33)},
        **{f"pre_corner_k{k}": attempt(lambda: cv2.preCornerDetect(u8, k)) for k in (-1, 0, 2, 33)},
    }
    co["harris_f64_rejected"] = co["inputs"]["f64"]["corner_harris"]
    return co


def good_features_images():
    """The images of the goodFeaturesToTrack cases, all u8 (the f32 ones are `astype`)."""
    two = np.full((24, 24), 30, np.uint8)
    two[3:10, 3:10] = 200
    two[13:21, 12:20] = 220
    y, x = np.mgrid[0:24, 0:24]
    tilted = (two // 2 + y + 2 * x).astype(np.uint8)  # no two corners have the same response
    y, x = np.mgrid[0:37, 0:43]
    tiles = np.where((x // 4 + y // 4) % 2 == 0, 40, 200).astype(np.uint8)  # many equal corners
    return two, tilted, tiles


def good_features_cases():
    """goodFeaturesToTrackWithQuality: corners and quality, and the rejected arguments.

    mask, blockSize and gradientSize are passed by keyword: by position cv2 picks another
    overload.
    """
    two, tilted, tiles = good_features_images()
    two_f32, tilted_f32 = two.astype(np.float32), tilted.astype(np.float32)
    noise = pattern_u8(33, 41)
    # The responses of columns 7 to 11 are NaN from row 9 down: the block sums run down the image.
    with_nan = tilted_f32.copy()
    with_nan[11, 9] = np.nan

    def track(image, max_corners=10, quality=0.01, distance=3, mask=None, **kwargs):
        corners, response = cv2.goodFeaturesToTrackWithQuality(image, max_corners, quality, distance, mask, **kwargs)
        if corners is None:
            return {"corners": [], "quality": []}
        return {"corners": tolist(corners.reshape(-1, 2)), "quality": tolist(response.reshape(-1))}

    left = np.zeros((24, 24), np.uint8)
    left[:, :12] = 1
    no_best = np.full((24, 24), 255, np.uint8)  # the strongest corner of `tilted`
    bx, by = generic(lambda: track(tilted, 1))["corners"][0]
    no_best[int(by), int(bx)] = 0
    # The Harris response of a ramp is one negative value, away from the left and right borders.
    ramp = (np.mgrid[0:9, 0:12][1] * 10).astype(np.uint8)
    inner = np.zeros((9, 12), np.uint8)
    inner[:, 3:9] = 1
    harris = {"useHarrisDetector": True, "k": 0.04}

    calls = {
        "f32_max10_q0.01_d3": lambda: track(two_f32),
        "f32_max10_q0.01_d3_harris": lambda: track(two_f32, **harris),
        "f32_max3_q0.01_d3": lambda: track(two_f32, 3),
        "f32_max0_q0.01_d3": lambda: track(two_f32, 0),
        "f32_max10_q0.01_d0": lambda: track(two_f32, distance=0),
        "f32_max10_q0.5_d3": lambda: track(two_f32, quality=0.5),
        "f32_max10_q0.01_d3_b5": lambda: track(two_f32, blockSize=5),
        "u8_max10_q0.01_d3": lambda: track(two),
        "f32_q1.5": lambda: track(two_f32, quality=1.5),
        "f32_flat_image": lambda: track(np.full((16, 16), 5.0, np.float32)),
        "tilted_u8": lambda: track(tilted),
        "tilted_f32": lambda: track(tilted_f32),
        "tilted_f32_nan": lambda: track(with_nan),
        "tilted_u8_harris": lambda: track(tilted, **harris),
        "tilted_f32_harris": lambda: track(tilted_f32, **harris),
        "tilted_u8_b2": lambda: track(tilted, blockSize=2),
        "tilted_u8_g5": lambda: track(tilted, gradientSize=5),
        "tilted_u8_scharr": lambda: track(tilted, gradientSize=-1),
        # The maximum is the one inside the mask: 0.9 of the global one leaves no corner there.
        "tilted_u8_q0.9_mask_left": lambda: track(tilted, quality=0.9, mask=left),
        "tilted_u8_mask_zero": lambda: track(tilted, mask=np.zeros((24, 24), np.uint8)),
        "tilted_u8_mask_no_best": lambda: track(tilted, 0, distance=0, mask=no_best),
        # The largest response inside the mask is negative: the threshold is too.
        "ramp_u8_harris_mask_inner_q0.5": lambda: track(ramp, 0, 0.5, 2, mask=inner, **harris),
        "ramp_u8_harris_mask_inner_q1.5": lambda: track(ramp, 0, 1.5, 2, mask=inner, **harris),
        "noise_u8_max0_d0.5": lambda: track(noise, 0, distance=0.5),
        "noise_u8_max0_d2.5": lambda: track(noise, 0, distance=2.5),
        "noise_u8_max0_d12.5": lambda: track(noise, 0, distance=12.5),
        "noise_u8_max0_d100": lambda: track(noise, 0, distance=100),
        "tiles_u8_max0_d0.5": lambda: track(tiles, 0, distance=0.5),
        "tiles_u8_max0_d2.5": lambda: track(tiles, 0, distance=2.5),
        "tiles_u8_max15_d6.5": lambda: track(tiles, 15, distance=6.5),
        "empty_image": lambda: track(np.zeros((0, 0), np.uint8)),
        "empty_f64_image": lambda: track(np.zeros((0, 0), np.float64)),
        "one_row": lambda: track(noise[:1]),
        "2x2": lambda: track(noise[:2, :2]),
    }
    gf = {
        "src_two_squares": tolist(two),
        "src_tilted": tolist(tilted),
        "mask_no_best_xy": [int(bx), int(by)],
    }
    differs = []
    for key, fn in calls.items():
        gf[key] = generic(fn)
        if fn() != gf[key]:
            differs.append(key)
    gf["dispatched_path_differs"] = differs

    nan = float("nan")
    empty = np.zeros((0, 0), np.uint8)
    rejected = {
        "q0": lambda: track(two, quality=0.0),
        "q-0.5": lambda: track(two, quality=-0.5),
        "q_nan": lambda: track(two, quality=nan),
        "d-1": lambda: track(two, distance=-1),
        "d_nan": lambda: track(two, distance=nan),
        "max-1": lambda: track(two, -1),
        "mask_f32": lambda: track(two, mask=np.ones((24, 24), np.float32)),
        "mask_3_channels": lambda: track(two, mask=np.ones((24, 24, 3), np.uint8)),
        "mask_23x24": lambda: track(two, mask=np.ones((23, 24), np.uint8)),
        "mask_24x23": lambda: track(two, mask=np.ones((24, 23), np.uint8)),
        "mask_0x0": lambda: track(two, mask=empty),
        "gradient_2": lambda: track(two, gradientSize=2),
        "block_0": lambda: track(two, blockSize=0),
        "empty_image_q0": lambda: track(empty, quality=0.0),
        "empty_image_max-1": lambda: track(empty, -1),
        "empty_image_mask_24x24": lambda: track(empty, mask=left),
    }
    gf["rejected"] = {name: attempt(fn) for name, fn in rejected.items()}
    return gf


def sub_pix_image():
    """18x20, u8: flat 40, a 7x8 block of 200, and a ramp, so that no two corners are alike."""
    y, x = np.mgrid[0:18, 0:20]
    img = np.full((18, 20), 40, np.int64)
    img[4:11, 5:13] = 200
    return (img + y + 2 * x).astype(np.uint8)


def corner_sub_pix_cases(sq, sq_f32):
    """cornerSubPix: refined corners, accepted and rejected arguments.

    The module has no dispatched code (cornersubpix.cpp, samplers.cpp); `dispatched_path_differs`
    records it. `ipp_differs_by` has the largest difference in pixels that Intel IPP's getRectSubPix
    makes in each case; IPP is on in cv2 by default.
    """
    # Corners near the square corners of `sq`.
    corners = np.array([[[3.0, 3.0]], [[11.0, 4.0]], [[4.0, 12.0]], [[12.0, 12.0]]], np.float32)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.001)
    cs = {"initial": tolist(corners.reshape(-1, 2))}
    refined = cv2.cornerSubPix(sq_f32, corners.copy(), (2, 2), (-1, -1), crit)
    cs["f32_win2_zero-1"] = tolist(refined.reshape(-1, 2))
    refined = cv2.cornerSubPix(sq, corners.copy(), (2, 2), (-1, -1), crit)
    cs["u8_win2_zero-1"] = tolist(refined.reshape(-1, 2))
    refined = cv2.cornerSubPix(sq_f32, corners.copy(), (3, 3), (1, 1), crit)
    cs["f32_win3_zero1"] = tolist(refined.reshape(-1, 2))
    refined = cv2.cornerSubPix(sq_f32, corners.copy(), (2, 2), (-1, -1), (cv2.TERM_CRITERIA_MAX_ITER, 1, 0.0))
    cs["f32_win2_one_iter"] = tolist(refined.reshape(-1, 2))
    cs["win_too_large_rejected"] = attempt(lambda: cv2.cornerSubPix(sq_f32, corners.copy(), (6, 6), (-1, -1), crit))
    u8 = sub_pix_image()
    # An f32 division, so that the sums are not exact.
    f32 = u8.astype(np.float32) / np.float32(7)
    count, eps = cv2.TERM_CRITERIA_MAX_ITER, cv2.TERM_CRITERIA_EPS
    no_zone = (-1, -1)

    def refine(image, points, win=(3, 2), zone=no_zone, criteria=crit):
        points = np.array(points, np.float32).reshape(-1, 1, 2)
        return tolist(cv2.cornerSubPix(image, points, win, zone, criteria).reshape(-1, 2))

    points = [
        (4, 4), (12, 5), (5, 10), (13, 11),  # near the four corners of the block
        (2, 2), (2, 9), (13.25, 2.5),  # the patch is partly outside the image
        (3, 16),  # the second new point is outside the image: the first one is the result
        (1, 2),  # the first new point is outside the image: the start is the result
        (12, 17),  # leaves the image after moving more than the window: back to the start
        (0, 0), (9, 17), (19, 8),  # move more than the window: back to the start
    ]  # fmt: skip
    cs["points"] = [list(map(float, p)) for p in points]
    calls = {}
    for depth, image in (("u8", u8), ("f32", f32)):
        calls[f"{depth}_win3x2"] = lambda i=image: refine(i, points)
        calls[f"{depth}_win2x4"] = lambda i=image: refine(i, points, (2, 4))
        calls[f"{depth}_win1x1"] = lambda i=image: refine(i, points[:7], (1, 1))
        calls[f"{depth}_largest_win7x6"] = lambda i=image: refine(i, [(9, 8), (4, 4), (13, 11)], (7, 6))
        for zone in ((0, 0), (1, 1), (2, 1)):
            calls[f"{depth}_win3x2_zone{zone[0]}x{zone[1]}"] = lambda i=image, z=zone: refine(i, points[:7], zone=z)
        # The gradient is 0: the determinant too, and the corner does not move.
        flat = np.full((18, 20), 50, image.dtype)
        calls[f"{depth}_flat"] = lambda i=flat: refine(i, [(8.25, 7.5), (0, 0)])
        # Starting points that round to the first or the last column or row, after one iteration.
        edges = [(-0.5, 3), (19.49, 8), (4, -0.5), (12, 17.49)]
        calls[f"{depth}_edges_one_iter"] = lambda i=image, e=edges: refine(i, e, criteria=(count, 1, 0.0))
        for n in (1, 2, 3):
            # Shows where points[7:10] go: the last valid point, then the same one again.
            calls[f"{depth}_win3x2_count{n}"] = lambda i=image, n=n: refine(i, points, criteria=(count, n, 0.0))
    # The gradient is the same everywhere: the determinant is 0.
    calls["u8_ramp"] = lambda: refine(u8, [(8, 14), (6, 14)])
    # New points that only rounding puts inside or outside the image: y is -0.44 and the corner
    # moves there; y is 17.52, of 18 rows, and the corner stays at its start.
    once = (count, 1, 0.0)
    calls["u8_next_point_rounded_inside"] = lambda: refine(u8, [(1.25, 1.0)], (2, 4), criteria=once)
    calls["u8_next_point_rounded_outside"] = lambda: refine(u8, [(15.0, 14.25)], (2, 4), criteria=once)
    # Very low contrast: the determinants are about 1e-18, above DBL_EPSILON^2 (4.9e-32) and
    # below DBL_EPSILON, then about 1e-35, below both, where the corners do not move.
    for power in (20, 34):
        faint = f32 / np.float32(2.0**power)
        calls[f"f32_low_contrast_2^-{power}"] = lambda i=faint: refine(i, points[:4])
    # Four squares around (7.5, 7.5). The first three corners end exactly 2 pixels away in x, in y
    # and in both, which is not more than the window; the last one 2.25 pixels away.
    y, x = np.mgrid[0:17, 0:17]
    cross = np.where((x < 8) ^ (y < 8), 200, 0).astype(np.uint8)
    exact = [(5.5, 7.5), (7.5, 5.5), (5.5, 5.5), (5.25, 7.5)]
    calls["u8_moves_of_the_window"] = lambda: refine(cross, exact, (2, 2), criteria=(count, 100, 0.0))
    # A NaN in the first patch, points[6], or in a later one, points[1]: the last valid point.
    with_nan = f32.copy()
    with_nan[0, 9] = np.nan
    calls["f32_nan"] = lambda: refine(with_nan, points[:7])

    # Criteria, on corners that still move after 100 iterations.
    slow = [(8.5, 11), (8, 12)]
    for name, criteria in {
        "count0": (count, 0, 0.0),  # as 1
        "count-5": (count, -5, 0.0),  # as 1
        "count1": (count, 1, 0.0),
        "count99": (count, 99, 0.0),
        "count100": (count, 100, 0.0),
        "count1000": (count, 1000, 0.0),  # as 100
        "count5_eps100": (count, 5, 100.0),  # the epsilon is not used
        "eps0.01_count1": (eps, 1, 0.01),  # the count is not used
        "eps0.0": (eps, 1, 0.0),
        "eps-1": (eps, 1, -1.0),  # as 0
        "both_count8_eps0.01": (count + eps, 8, 0.01),
        "both_count1000_eps-1": (count + eps, 1000, -1.0),
        "both_count8_eps_nan": (count + eps, 8, float("nan")),  # one iteration
    }.items():
        calls[f"slow_{name}"] = lambda c=criteria: refine(f32, slow, (2, 4), criteria=c)
    # A zero zone as large as the window in one direction, or negative in one, is not used.
    for zone in ((3, 2), (3, 1), (1, 2), (30, 30), (1, -1), (-1, 1)):
        calls[f"f32_zone_ignored{zone[0]}x{zone[1]}"] = lambda z=zone: refine(f32, points[:7], zone=z)

    differs = []
    for name, fn in calls.items():
        cs[name] = generic(fn)
        if fn() != cs[name]:
            differs.append(name)
    cs["dispatched_path_differs"] = differs
    cv2.ipp.setUseIPP(True)
    with_ipp = {name: np.abs(np.array(fn()) - np.array(cs[name])).max() for name, fn in calls.items()}
    cv2.ipp.setUseIPP(False)
    cs["ipp_differs_by"] = {name: tolist(d) for name, d in with_ipp.items() if d > 0}

    # Whether cornerSubPix accepts a call, with its error.
    def check(image, points=((4, 4),), win=(3, 2)):
        result = attempt(lambda: refine(image, points, win))
        return result if isinstance(result, str) else "accepted"

    nan, inf = float("nan"), float("inf")
    cs["inputs"] = {
        **{
            str(np.dtype(t)): check(u8.astype(t))
            for t in (np.uint8, np.int8, np.uint16, np.int16, np.int32, np.float16, np.float32, np.float64)
        },
        "u8c3": check(np.dstack([u8] * 3)),
        "f32c3": check(np.dstack([f32] * 3)),
        "empty": check(np.zeros((0, 0), np.uint8)),
        "f64_point_outside": check(u8.astype(np.float64), [(30, 30)]),
    }
    cs["windows"] = {
        f"{w}x{h}": check(u8, win=(w, h)) for w, h in ((7, 6), (8, 6), (7, 7), (0, 2), (2, 0), (-1, 2), (2, -1))
    }
    cs["starts_20_columns_18_rows"] = {
        f"{x},{y}": check(u8, [(x, y)])
        for x, y in (
            (-0.5, 4), (-0.51, 4), (19.49, 4), (19.5, 4), (4, -0.5), (4, -0.51), (4, 17.49), (4, 17.5),
            (nan, 4), (4, nan), (inf, 4), (4, -inf), (1e10, 4), (4, 1e10), (-1e10, 4),
        )
    }  # fmt: skip
    # Half to even: 18.5 is column 18, the last one of 19; 17.5 is row 18, outside the 18 rows.
    cs["starts_19_columns"] = {f"{x},4": check(u8[:, :19], [(x, 4)]) for x in (18.5, 18.51)}
    no_points = np.zeros((0, 1, 2), np.float32)
    cs["no_corners"] = {
        "f64_0x0_win0": check(np.zeros((0, 0)), no_points, (0, 0)),
        "u8c3": check(np.dstack([u8] * 3), no_points),
    }
    # OpenCV checks each corner when it gets to it: those before are refined already.
    partial = np.array([[[4, 4]], [[30, 4]], [[12, 5]]], np.float32)
    error = attempt(lambda: cv2.cornerSubPix(u8, partial, (3, 2), no_zone, crit))
    cs["bad_second_corner"] = {"error": error, "corners_after": tolist(partial.reshape(-1, 2))}
    return cs


def rect_sub_pix_cases():
    """getRectSubPix to CV_32F, of asymmetric_u8 (9 rows, 11 columns) and of the same / 7."""
    u8 = asymmetric_u8()
    images = {"u8": u8, "f32": u8.astype(np.float32) / np.float32(7)}
    # name: (patch size, centre); the patch starts at centre - (size - 1) / 2.
    cases = {
        "inside": ((3, 2), (4.3, 4.85)),
        "inside_whole_pixels": ((3, 2), (8.0, 5.5)),  # u8: the column weight is 0.0001, not 0
        "last_inside": ((3, 2), (8.9, 6.9)),  # columns 7 to 10, rows 6 to 8
        "last_column": ((3, 2), (9.0, 6.9)),  # a whole column 8: the other code path for u8
        "left": ((3, 2), (0.3, 3.85)),
        "right": ((3, 2), (9.6, 6.2)),
        "top": ((3, 2), (4.4, 0.2)),
        "bottom": ((3, 2), (8.3, 7.9)),
        "top_left": ((3, 2), (-0.5, -0.5)),
        "bottom_right": ((3, 2), (10.45, 8.4)),
        "outside_left": ((3, 2), (-7.6, 4.3)),
        "outside_bottom_right": ((3, 2), (15.2, 12.7)),
        "wider_than_the_image": ((13, 2), (5.3, 4.2)),
        "taller_than_the_image": ((3, 11), (8.3, 4.2)),
    }
    out = {}
    for name, (size, centre) in cases.items():
        for depth, image in images.items():
            out[f"{depth}_{name}"] = tolist(generic(lambda: cv2.getRectSubPix(image, size, centre, patchType=cv2.CV_32F)))
    return out


def rect_sub_pix_public_cases():
    """getRectSubPix with each accepted pair of depths and 1 or 3 channels, and what it rejects.

    The images have 9 rows, 11 columns and the pixels ((7*y + 13*x + 29*c) * 37) % 256; the f32
    ones are the same / 7.
    """
    y, x, c = np.mgrid[0:9, 0:11, 0:3]
    u8c3 = (((7 * y + 13 * x + 29 * c) * 37) % 256).astype(np.uint8)
    u8 = {"c1": u8c3[:, :, 0].copy(), "c3": u8c3}
    f32 = {cn: img.astype(np.float32) / np.float32(7) for cn, img in u8.items()}
    pairs = {"u8_u8": (u8, cv2.CV_8U), "u8_f32": (u8, cv2.CV_32F), "f32_f32": (f32, cv2.CV_32F)}
    # name: (patch size, centre); the patch starts at centre - (size - 1) / 2.
    cases = {
        "inside": ((3, 2), (4.3, 4.85)),
        "inside_even": ((4, 4), (5.2, 3.9)),
        "inside_odd": ((5, 3), (4.6, 3.3)),
        "one_pixel": ((1, 1), (6.7, 2.4)),
        "whole_pixels": ((3, 2), (5.0, 3.5)),  # u8 -> f32, one channel: the column weight is 0.0001
        "last_inside": ((3, 2), (8.9, 6.9)),  # columns 7 to 10, rows 6 to 8
        "last_column": ((3, 2), (9.0, 6.9)),  # a whole column 8: the other code path
        "left": ((3, 2), (0.3, 3.85)),
        "right": ((3, 2), (9.6, 6.2)),
        "top": ((3, 2), (4.4, 0.2)),
        "bottom": ((3, 2), (8.3, 7.9)),
        "top_left": ((3, 3), (0.4, 0.3)),
        "top_right": ((3, 3), (9.7, 0.6)),
        "bottom_left": ((3, 3), (0.2, 7.6)),
        "bottom_right": ((3, 3), (9.45, 7.4)),
        "outside_left": ((3, 2), (-7.6, 4.3)),
        "outside_bottom_right": ((3, 2), (15.2, 12.7)),
        "far_outside": ((3, 2), (1e9, -1e9)),
        "wider_than_the_image": ((13, 2), (5.3, 4.2)),
        "taller_than_the_image": ((2, 11), (8.3, 4.2)),
        "larger_than_the_image": ((5, 4), (1.4, 0.8)),  # of the first 2 rows and 3 columns
    }
    out = {"src_c3": tolist(u8c3)}
    dispatched = []
    for pair, (images, ddepth) in pairs.items():
        for cn, image in images.items():
            for name, (size, centre) in cases.items():
                src = image[:2, :3].copy() if name == "larger_than_the_image" else image

                def patch():
                    return cv2.getRectSubPix(src, size, centre, patchType=ddepth)

                key = f"{pair}_{cn}_{name}"
                ref = generic(patch)
                if not np.array_equal(ref, patch()):
                    dispatched.append(key)
                out[key] = tolist(ref.ravel())
    out["dispatched_path_differs"] = dispatched

    def get(image, size, centre, ddepth=-1):
        def run():
            patch = cv2.getRectSubPix(image, size, centre, patchType=ddepth)
            return "empty patch" if patch is None else patch  # cv2 returns None for an empty Mat
        return attempt(lambda: generic(run))

    # Halves of the fixed-point u8 output round up, whether the integer part is even or odd.
    row = np.array([[0, 1, 2, 3, 4]], np.uint8)
    out["ties_x_u8"] = get(row, (3, 1), (1.5, 0))
    out["ties_x_f32"] = get(row, (3, 1), (1.5, 0), cv2.CV_32F)
    out["ties_y_u8"] = get(row.T.copy(), (1, 3), (0, 1.5))
    # Its weights are cvRound(a * 65536), half to even. 128.5 gives 128, and 255 * 128 < 32768, so
    # 0; 129 would give 1. 129.5 gives 130, and 253 * 130 >= 32768, so 1; 129 would give 0.
    out["weight_128.5_u8"] = get(np.array([[0, 255]], np.uint8), (1, 1), (128.5 / 65536, 0))
    out["weight_129.5_u8"] = get(np.array([[0, 253]], np.uint8), (1, 1), (129.5 / 65536, 0))

    # A centre of -0.0 gives a weight of -0.0 (center.x - ip.x), whose sign reaches the output.
    zeros_x = np.array([[-0.0, 1], [-1, 1]], np.float32)
    zeros_y = zeros_x.T.copy()
    out["negative_zero_x"] = get(zeros_x, (1, 1), (-0.0, 0.0))
    out["negative_zero_y"] = get(zeros_y, (1, 1), (0.0, -0.0))
    out["positive_zero_x"] = get(zeros_x, (1, 1), (0.0, 0.0))

    # What stock cv2 does: with IPP on, one channel takes ippiCopySubpixIntersect (samplers.cpp
    # L379-L408), which is not the reference:
    # - patches past the top right corner get wrong border pixels, for the three pairs; u8 -> u8
    #   also when the patch is wholly left of the image and past its top or bottom;
    # - u8 -> f32 on whole pixels has no weight of 0.0001;
    # - u8 -> u8 anywhere can differ by 1, and the f32 patches in the last bits.
    ipp_cases = {
        "top_right_u8_u8": ("u8_u8", (3, 3), (10.29, -0.66)),
        "top_right_u8_f32": ("u8_f32", (3, 3), (10.29, -0.66)),
        "top_right_f32_f32": ("f32_f32", (3, 3), (10.29, -0.66)),
        "left_and_top_u8_u8": ("u8_u8", (3, 3), (-3.3, -0.6)),
        "left_and_bottom_u8_u8": ("u8_u8", (3, 3), (-3.3, 8.4)),
        "left_and_bottom_u8_f32": ("u8_f32", (3, 3), (-3.3, 8.4)),
        "bottom_right_u8_u8": ("u8_u8", (3, 3), (10.29, 8.29)),
        "whole_pixels_u8_f32": ("u8_f32", (3, 3), (5.0, 3.0)),
        "whole_pixels_f32_f32": ("f32_f32", (3, 3), (5.0, 3.0)),
        "inside_u8_u8": ("u8_u8", (3, 3), (5.0, 3.5)),
    }
    ipp = {"version": cv2.ipp.getIppVersion()}
    before = cv2.ipp.useIPP()
    try:
        for name, (pair, size, centre) in ipp_cases.items():
            images, ddepth = pairs[pair]
            image = images["c3"][:, :, 1].copy()  # channel 0 is 0 at (0, 0), which hides one case
            got = []
            for on in (False, True):
                cv2.ipp.setUseIPP(on)
                got.append(cv2.getRectSubPix(image, size, centre, patchType=ddepth))
            off, on = got
            difference = float(np.abs(on.astype(np.float64) - off).max())
            ipp[name] = {"ipp_off": tolist(off), "ipp_on": tolist(on), "max_difference": difference}
    finally:
        cv2.ipp.setUseIPP(before)
    out["ipp_on_differs"] = ipp

    # Rejected: 2 and 4 channels, and every other pair of depths.
    depths = {"u8": np.uint8, "i8": np.int8, "u16": np.uint16, "i16": np.int16, "i32": np.int32, "f32": np.float32, "f64": np.float64}
    for depth in ("u8", "f32"):
        for cn in (2, 4):
            out[f"rejects_{depth}_c{cn}"] = get(np.zeros((9, 11, cn), depths[depth]), (3, 2), (4, 4), cv2.CV_32F)
    accepted = []
    errors = set()
    for sdepth, dtype in depths.items():
        for ddepth, name in enumerate(depths):  # CV_8U = 0, ..., CV_64F = 6
            for cn in (1, 3):
                r = get(np.zeros((9, 11, cn), dtype), (3, 2), (4, 4), ddepth)
                errors.add(r) if isinstance(r, str) else accepted.append(f"{sdepth}_{name}_c{cn}")
    out["accepted_pairs"] = accepted
    out["errors_of_the_other_pairs"] = sorted(errors)

    # Sides of 0 give an empty patch, negative ones an error.
    for size in ((0, 2), (3, 0), (0, 0), (-1, 2), (3, -1), (0, -1)):
        for depth, image in (("u8", u8["c1"]), ("u8c3", u8["c3"]), ("f32", f32["c1"])):
            out[f"size_{size[0]}x{size[1]}_{depth}"] = get(image, size, (4, 4))

    # cvFloor of a position that is not in an int gives INT_MIN on x86-64 (cvttsd2si), and the
    # address or the weights computed from it are undefined. purecv returns InvalidInput. Along y
    # cv2 survives with these values:
    for name, v in (("nan", float("nan")), ("inf", float("inf")), ("2^31", 2.0**31)):
        out[f"undefined_u8_y_{name}"] = get(u8["c1"], (3, 2), (4, v))
    out["undefined_f32_y_nan"] = get(f32["c1"], (3, 2), (4, float("nan")))
    # Not run here, each measured in a process of its own, 3x2 patches:
    # - x = nan, inf or 1e10, u8 and f32 images: "Unknown C++ exception" (an access violation;
    #   with IPP on, the u8 cases end the process);
    # - x = -1e10, u8 and f32: the border on the wrong side, column 10 instead of column 0;
    # - an empty image: a 3x3 patch read from invalid memory.
    return out


def circles_rings_u8():
    """90x120: rings 2 px wide, |dist - r| < 1, around (30, 30) r 12, (85, 35) r 20, (40, 68)
    r 15, and a pair closer than minDist: (95, 72) r 9 and (99, 70) r 13."""
    y, x = np.mgrid[0:90, 0:120].astype(np.float64)
    img = np.zeros((90, 120), np.uint8)
    for cx, cy, r in [(30, 30, 12), (85, 35, 20), (40, 68, 15), (95, 72, 9), (99, 70, 13)]:
        img[np.abs(np.sqrt((x - cx) ** 2 + (y - cy) ** 2) - r) < 1.0] = 255
    return img


def circles_disc_u8():
    """64x64: a filled disc, 200 where dist((x, y), (32, 30)) <= 14, 30 elsewhere."""
    y, x = np.mgrid[0:64, 0:64].astype(np.float64)
    return np.where(np.sqrt((x - 32) ** 2 + (y - 30) ** 2) <= 14, 200, 30).astype(np.uint8)


def circles_noisy_u8():
    """70x96: noise 90 + (37x + 91y + 13xy) % 31, plus 80 where dist((x, y), (50, 33)) <= 18."""
    y, x = np.mgrid[0:70, 0:96]
    base = 90 + (x * 37 + y * 91 + x * y * 13) % 31
    disc = np.sqrt((x - 50.0) ** 2 + (y - 33.0) ** 2) <= 18
    return (base + np.where(disc, 80, 0)).astype(np.uint8)


def circles_tall_u8():
    """448x64: seven rings 2 px wide, |dist - 14| < 1, around (32, 32 + 64k), k = 0..6. Tall
    enough for purecv to vote in seven bands of rows."""
    y, x = np.mgrid[0:448, 0:64].astype(np.float64)
    img = np.zeros((448, 64), np.uint8)
    for k in range(7):
        img[np.abs(np.sqrt((x - 32) ** 2 + (y - (32 + 64 * k)) ** 2) - 14) < 1.0] = 255
    return img


def circles_corner_disc_u8():
    """2100x2100: a filled disc of 255, dist((x, y), (2074, 2074)) <= 20, on 0. With dp 2048
    every step of the voting, cvRound(v / |v| * 1024 / 2048), rounds to 0 (sx = sy = 0, half to
    even for an axis-aligned gradient), and the edges lie in the accumulator cell (1, 1)."""
    img = np.zeros((2100, 2100), np.uint8)
    y, x = np.mgrid[2048:2100, 2048:2100].astype(np.float64)
    img[2048:2100, 2048:2100] = np.where(np.sqrt((x - 2074) ** 2 + (y - 2074) ** 2) <= 20, 255, 0)
    return img


def hough_edge_points(img, param1):
    """The number of edge points HoughCircles votes from (nzSz): Canny(dx, dy) of the CV_16S
    Sobel derivatives, every edge having a non-zero gradient."""
    dx = cv2.Sobel(img, cv2.CV_16S, 1, 0, ksize=3, borderType=cv2.BORDER_REPLICATE)
    dy = cv2.Sobel(img, cv2.CV_16S, 0, 1, ksize=3, borderType=cv2.BORDER_REPLICATE)
    t = int(param1)
    return int(cv2.countNonZero(cv2.Canny(dx, dy, max(1, t // 2), t)))


def hough_circles_cases(ring):
    """HOUGH_GRADIENT on the generic path, with the cases where the dispatched path or one
    thread (setNumThreads(1)) gives another output. OpenCV runs the accumulation, the search
    for centres and the radius estimation in parallel and sorts the results; these lists show
    whether the order depends on the threads. No circle (None) is recorded as []."""
    rings, disc, noisy = circles_rings_u8(), circles_disc_u8(), circles_noisy_u8()
    tall, corner = circles_tall_u8(), circles_corner_disc_u8()
    flat = np.full((30, 40), 128, np.uint8)
    g = cv2.HOUGH_GRADIENT
    nan = float("nan")

    def hc(img, dp, md, p1, p2, r0=0, r1=0):
        return lambda: cv2.HoughCircles(img, g, dp, md, param1=p1, param2=p2, minRadius=r0, maxRadius=r1)

    calls = {
        # dp < 1 is clamped to 1
        "ring_dp0_5_md10_p100_p10_r5_15": hc(ring, 0.5, 10, 100, 10, 5, 15),
        # maxRadius < 0: centres only, radius 0
        "ring_dp1_md10_p100_p10_r5_m1": hc(ring, 1, 10, 100, 10, 5, -1),
        # maxRadius <= minRadius: minRadius + 2
        "ring_dp1_md10_p100_p10_r8_5": hc(ring, 1, 10, 100, 10, 8, 5),
        # cvRound(100.5) = 100, half to even
        "ring_dp1_md10_p100_5_p10_r5_15": hc(ring, 1, 10, 100.5, 10, 5, 15),
        # NaN and out-of-range thresholds: cvRound gives INT_MIN on x86-64 (cvtsd2si), so
        # param1 NaN is a Canny threshold of INT_MIN and param2 NaN or 3e9 an accumulator
        # threshold of INT_MIN (every local maximum); a NaN minDist removes no circle; an
        # infinite dp makes an empty accumulator.
        "ring_param1_nan": hc(ring, 1, 10, nan, 10),
        "ring_param1_1e10": hc(ring, 1, 10, 1e10, 10),
        "ring_param2_nan": hc(ring, 1, 10, 100, nan),
        "ring_param2_3e9": hc(ring, 1, 10, 100, 3e9),
        "ring_min_dist_nan": hc(ring, 1, nan, 100, 10),
        "ring_min_dist_inf": hc(ring, 1, float("inf"), 100, 10),
        "ring_dp_inf": hc(ring, float("inf"), 10, 100, 10),
        # maxRadius 10^6: 10^7 bins of the radius histogram
        "ring_dp1_md10_p100_p10_r5_1000000": hc(ring, 1, 10, 100, 10, 5, 1000000),
        "rings_dp1_md20_p100_p20_r5_30": hc(rings, 1, 20, 100, 20, 5, 30),
        # cvRound(22.5) = 22: three circles; 23 gives two
        "rings_dp1_md20_p100_p22_5_r5_30": hc(rings, 1, 20, 100, 22.5, 5, 30),
        "rings_dp1_md3_p100_p12_r5_30": hc(rings, 1, 3, 100, 12, 5, 30),
        "rings_dp1_5_md20_p100_p15_r0_0": hc(rings, 1.5, 20, 100, 15),
        "rings_dp2_md20_p100_p10_r5_m1": hc(rings, 2, 20, 100, 10, 5, -1),
        "rings_dp1_3_md15_p80_p8_r4_40": hc(rings, 1.3, 15, 80, 8, 4, 40),
        "disc_dp1_md10_p100_p10_r0_0": hc(disc, 1, 10, 100, 10),
        "disc_dp1_md10_p100_p10_r5_30": hc(disc, 1, 10, 100, 10, 5, 30),
        # cvRound(10.5) = 10 (11 circles), cvRound(11.5) = 12 (8 circles)
        "noisy_dp1_md20_p100_p10_5_r5_30": hc(noisy, 1, 20, 100, 10.5, 5, 30),
        "noisy_dp1_md20_p100_p11_5_r5_30": hc(noisy, 1, 20, 100, 11.5, 5, 30),
        "noisy_dp2_md20_p100_p8_r5_30": hc(noisy, 2, 20, 100, 8, 5, 30),
        "noisy_dp1_md5_p60_p5_r0_0": hc(noisy, 1, 5, 60, 5),
        "noisy_dp1_md5_p60_p5_r0_m1": hc(noisy, 1, 5, 60, 5, 0, -1),
        "flat_dp1_md10_p100_p10": hc(flat, 1, 10, 100, 10),
        # nzSz >= maxRadius^2 (see "noisy_p60_edge_points"): the radius estimation scans the
        # map of the edge points (NZPointSet), not their list
        "noisy_dp1_md5_p60_p5_r3_12": hc(noisy, 1, 5, 60, 5, 3, 12),
        "tall_dp1_md20_p100_p15_r8_20": hc(tall, 1, 20, 100, 15, 8, 20),
        "tall_dp1_md20_p100_p5_r0_0": hc(tall, 1, 20, 100, 5),
        # dp 2048: sx = sy = 0 for every edge point
        "corner_dp2048_md10_p100_p10_r0_0": hc(corner, 2048, 10, 100, 10),
        "corner_dp2048_md10_p100_p10_r0_m1": hc(corner, 2048, 10, 100, 10, 0, -1),
    }

    def value(fn):
        r = fn()
        return [] if r is None else r.reshape(-1, 3)

    def same(a, b):
        return len(a) == len(b) and all((np.asarray(x) == np.asarray(y)).all() for x, y in zip(a, b))

    out = {
        "src_rings_fnv1a32": fnv1a32(rings.tobytes()),
        "src_disc_fnv1a32": fnv1a32(disc.tobytes()),
        "src_noisy_fnv1a32": fnv1a32(noisy.tobytes()),
        "src_tall_fnv1a32": fnv1a32(tall.tobytes()),
        "src_corner_fnv1a32": fnv1a32(corner.tobytes()),
        "noisy_p60_edge_points": hough_edge_points(noisy, 60),
    }
    dispatched, single = [], []
    threads = cv2.getNumThreads()
    for key, fn in calls.items():
        ref = generic(lambda f=fn: value(f))
        if not same(ref, value(fn)):
            dispatched.append(key)
        cv2.setNumThreads(1)
        try:
            one = generic(lambda f=fn: value(f))
        finally:
            cv2.setNumThreads(threads)
        if not same(ref, one):
            single.append(key)
        out[key] = tolist(ref)
    out["threads"] = threads
    out["dispatched_path_differs"] = dispatched
    out["single_thread_differs"] = single
    return out


def lines_wide_u8():
    """64x48 (48 rows): 255 on the columns x = 3, 9 and 21 (odd, so that rho 2 at theta 0 gives
    the cvRound ties j / 2 = k + 0.5), on the rows y = 10 and 31, and on the diagonal y = x;
    0 elsewhere. Lines of 48 votes at several angles and radii, so that equal votes are ordered
    by accumulator index."""
    img = np.zeros((48, 64), np.uint8)
    img[:, [3, 9, 21]] = 255
    img[[10, 31], :] = 255
    for i in range(48):
        img[i, i] = 255
    return img


def compute_numangle(min_theta, max_theta, theta_step):
    """computeNumangle (hough.cpp L72-L81), recorded next to the cases that pin its last-angle
    rule: theta_step is the float theta HoughLines passes, as a double."""
    theta_step = float(np.float32(theta_step))
    n = int(np.floor((max_theta - min_theta) / theta_step)) + 1
    if n > 1 and abs(np.pi - (n - 1) * theta_step) < theta_step / 2:
        n -= 1
    return n


def hough_lines_cases(lines_img):
    """HoughLines (HoughLinesStandard) on the generic path; "dispatched_path_differs" lists the
    cases the dispatched path changes. Each case is the (rho, theta) list, [] for no line, or the
    cv2.error (its code, or its text for a C++ std exception, which has none). purecv rejects every rho and theta that
    is not finite and positive: cv2 raises -215 (`s >= 0`, a negative accumulator size) for some
    of them and, depending on the image size, returns no lines, NaN angles or lines, or raises
    std::bad_array_new_length for others (the "deviation_*" cases).

    Not run: a negative rho with numrho = cvRound((2(w + h) + 1) / rho) = -2, for example -40,
    -50 and -54 here (81 / -54 = -1.5 rounds to -2). The accumulator is then Mat::zeros(n, 0),
    which has no data, and the votes write through its null pointer: on the measured Windows
    build cv2 raised "Unknown C++ exception from OpenCV code" for -40, -50 and -54 (the access
    violation, caught by the binding's catch (...)); elsewhere it may crash."""
    wide = lines_wide_u8()
    nan, inf = float("nan"), float("inf")
    pi = np.pi

    def hl(img, rho, theta, thr, mn=0.0, mx=pi):
        return lambda: cv2.HoughLines(img, rho, theta, thr, min_theta=mn, max_theta=mx)

    calls = {
        # rho or theta not finite and positive: cv2 raises -215 for these...
        "rho_0": hl(lines_img, 0, pi / 180, 15),
        "rho_m0_5": hl(lines_img, -0.5, pi / 180, 15),
        "rho_m1": hl(lines_img, -1, pi / 180, 15),
        "rho_nan": hl(lines_img, nan, pi / 180, 15),
        "rho_1em9": hl(lines_img, 1e-9, pi / 180, 15),
        "theta_0": hl(lines_img, 1, 0, 15),
        "theta_m0_1": hl(lines_img, 1, -0.1, 15),
        "theta_nan": hl(lines_img, 1, nan, 15),
        "theta_1em12": hl(lines_img, 1, 1e-12, 15),
        # theta -1.2 and -3: numangle = cvFloor(pi / theta) + 1 = -2 and -1, so AutoBuffer of a
        # negative size raises std::bad_array_new_length (a cv2.error without a code)
        "theta_m1_2": hl(lines_img, 1, -1.2, 15),
        "theta_m3": hl(lines_img, 1, -3.0, 15),
        # ...and accepts these (purecv: InvalidInput, a documented deviation): numrho =
        # cvRound(81 / rho) = -1 (rho -55, -100) or 0 (-162: -0.5 rounds to 0; -200), whose
        # votes stay inside the accumulator of (numangle + 2) x (numrho + 2) cells, and no
        # radius is searched; numangle 0 for a negative theta larger than max_theta - min_theta
        # in magnitude (-3.2, -10), no angle; numangle 1 for min == max; NaN angles
        "deviation_rho_m55": hl(lines_img, -55, pi / 180, 15),
        "deviation_rho_m100": hl(lines_img, -100, pi / 180, 15),
        "deviation_rho_m162": hl(lines_img, -162, pi / 180, 15),
        "deviation_rho_m200": hl(lines_img, -200, pi / 180, 15),
        "deviation_rho_m1e6": hl(lines_img, -1e6, pi / 180, 15),
        "deviation_rho_minf": hl(lines_img, -inf, pi / 180, 15),
        "deviation_rho_inf": hl(lines_img, inf, pi / 180, 15),
        "deviation_theta_inf": hl(lines_img, 1, inf, 1),
        "deviation_theta_m3_2": hl(lines_img, 1, -3.2, 1),
        "deviation_theta_m10": hl(lines_img, 1, -10, 1),
        "deviation_theta_m0_1_min_eq_max": hl(lines_img, 1, -0.1, 1, 0.5, 0.5),
        # CV_CheckGE(max_theta, min_theta), L143: also false for a NaN
        "min_theta_nan": hl(lines_img, 1, pi / 180, 15, nan, 1.0),
        "max_theta_nan": hl(lines_img, 1, pi / 180, 15, 0.0, nan),
        # accepted: one angle, angles outside [0, pi], threshold <= 0
        "min_eq_max_0_5_t1": hl(lines_img, 1, pi / 180, 1, 0.5, 0.5),
        "min_m0_5_max_1_t10": hl(lines_img, 1, pi / 180, 10, -0.5, 1.0),
        "min_0_max_4_t10": hl(lines_img, 1, pi / 180, 10, 0.0, 4.0),
        "min_m2_max_m0_5_t10": hl(lines_img, 1, pi / 180, 10, -2.0, -0.5),
        "theta_pi4_t0": hl(lines_img, 1, pi / 4, 0),
        "theta_pi4_tm5": hl(lines_img, 1, pi / 4, -5),
        # computeNumangle's last-angle rule: pi / 8 gives floor(8) + 1 = 9 angles and drops the
        # 9th (theta = pi, the vertical line again); pi / 4.6 keeps floor(4.6) + 1 = 5; the same
        # rule on the range [0.3, 0.3 + pi]
        "theta_pi8_t10": hl(lines_img, 1, pi / 8, 10),
        "theta_pi4_6_t5": hl(lines_img, 1, pi / 4.6, 5),
        "theta_pi8_t10_min_0_3_max_0_3_pi": hl(lines_img, 1, pi / 8, 10, 0.3, 0.3 + pi),
        # rho 0.5 and 2; with rho 2 and theta 0 only, j * 0.5 rounds half to even
        "rho0_5_theta_pi180_t15": hl(lines_img, 0.5, pi / 180, 15),
        "wide_rho2_theta0_only_t5": hl(wide, 2, pi / 180, 5, 0.0, 0.0),
        # equal votes in several orders: lines of 48 votes at theta 0 (three radii) and 3pi/4
        "wide_rho1_theta_pi180_t30": hl(wide, 1, pi / 180, 30),
        "wide_rho2_theta_pi90_t20": hl(wide, 2, pi / 90, 20),
        "empty_0x0": hl(np.zeros((0, 0), np.uint8), 1, pi / 180, 15),
    }

    def value(fn):
        try:
            r = fn()
        except cv2.error as e:
            # The binding sets code and err on the cv2.error class, and only for a cv::Exception:
            # after a C++ std exception they still hold the last cv::Exception's. Read the text.
            m = re.search(r"error: \((-?\d+):", str(e))
            return f"cv2.error: {m.group(1)}" if m else f"cv2.error: {e}"
        return [] if r is None else r.reshape(-1, 2)

    def same(a, b):
        if isinstance(a, str) or isinstance(b, str):
            return a == b
        a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
        return a.shape == b.shape and np.array_equal(a, b, equal_nan=True)

    out = {
        "src_wide_fnv1a32": fnv1a32(wide.tobytes()),
        "numangle_pi8": compute_numangle(0.0, pi, pi / 8),
        "numangle_pi4_6": compute_numangle(0.0, pi, pi / 4.6),
        "numangle_pi8_min_0_3_max_0_3_pi": compute_numangle(0.3, 0.3 + pi, pi / 8),
    }
    dispatched = []
    for key, fn in calls.items():
        ref = generic(lambda f=fn: value(f))
        if not same(ref, value(fn)):
            dispatched.append(key)
        out[key] = ref if isinstance(ref, str) else tolist(ref)
    out["dispatched_path_differs"] = dispatched
    return out


def segments_u8():
    """64x48 (48 rows): segments with gaps of 1, 2 and 3 pixels, short segments and noise, 255
    where any of these holds, 0 elsewhere:
    - y == 8 and 4 <= x <= 40, except x == 12, 20 <= x <= 22, x == 30 and x == 31;
    - x == 50 and 3 <= y <= 44, except 20 <= y <= 22;
    - y == 40 - x and 10 <= x <= 35, except 25 <= x <= 27;
    - y == 30 and 55 <= x <= 58; y == 44 and 5 <= x <= 7;
    - (7x + 13y) % 29 == 0 (noise)."""
    y, x = np.mgrid[0:48, 0:64]
    on = (y == 8) & (x >= 4) & (x <= 40) & (x != 12) & ~((x >= 20) & (x <= 22)) & (x != 30) & (x != 31)
    on |= (x == 50) & (y >= 3) & (y <= 44) & ~((y >= 20) & (y <= 22))
    on |= (y == 40 - x) & (x >= 10) & (x <= 35) & ~((x >= 25) & (x <= 27))
    on |= (y == 30) & (x >= 55) & (x <= 58)
    on |= (y == 44) & (x >= 5) & (x <= 7)
    on |= (x * 7 + y * 13) % 29 == 0
    return on.astype(np.uint8) * 255


def dense_u8():
    """128x96 (96 rows), 1320 points, so that the order the RNG picks them in matters: 255 where
    (x^2 + 3y^2 + xy) % 11 == 0, y == (2x) // 3 + 5 or x == 100; 0 elsewhere."""
    y, x = np.mgrid[0:96, 0:128]
    on = (x * x + 3 * y * y + x * y) % 11 == 0
    on |= y == 2 * x // 3 + 5
    on |= x == 100
    return on.astype(np.uint8) * 255


def strip_u8():
    """40x10 (10 rows): 255 on y == 2 and 3 <= x <= 36, on x == 30, and at (2i + 5, i) for
    i < 10; 0 elsewhere. Wide enough (w >= h + 2) that with rho 50 (numrho 2, offset 0) the
    votes of angles near pi round to r = -1."""
    img = np.zeros((10, 40), np.uint8)
    img[2, 3:37] = 255
    img[:, 30] = 255
    for i in range(10):
        img[i, 2 * i + 5] = 255
    return img


def hough_lines_p_cases(lines_img):
    """HoughLinesP (HoughLinesProbabilistic, L475-L720, with the arguments of L931-L944) on the
    generic path; "dispatched_path_differs" lists the cases the dispatched path changes. Each
    case is the (x1, y1, x2, y2) list, [] for no segment, or the cv2.error code read from its
    text (see hough_lines_cases). The RNG is seeded with (uint64)-1 on each call, so every case
    is deterministic.

    purecv rejects every rho and theta that is not finite and positive (InvalidInput, a
    documented deviation). cv2 raises -215 (`s >= 0`, a negative accumulator size) for most of
    them ("rho_*", "theta_*") and returns no segments for a negative theta larger than pi in
    magnitude, which gives numangle 0 ("deviation_*"). With numrho = 0 on an image without
    non-zero pixels (rho >= 2 on a 0x0 image, rho 1000 on a blank one) cv2 returns no segments:
    there is no vote, so nothing is written; purecv returns the same.

    Not run: cv2 raises "Unknown C++ exception from OpenCV code" (an access violation caught by
    the binding's catch (...), measured one call per process on Windows; elsewhere it may
    crash) when numrho = cvRound((2(w + h) + 1) / rho) is 0, so that Mat::zeros(numangle, 0)
    has no data and the votes write through its null pointer: on lines_img (2(w + h) + 1 = 81)
    rho 162 (81 / 162 = 0.5 rounds to 0), 163, 1000, -162, -200, -1e6, inf and -inf; and for
    theta inf, whose NaN trigonometric table gives cvRound(NaN) = INT_MIN as the vote index.
    purecv rejects all of them: numrho 0 with a non-zero pixel is InvalidInput.

    Run in fresh processes ("ub_*", see `strip_past_the_end`): a vote one cell past the end of
    the accumulator, which OpenCV writes (a heap overflow, undefined behaviour) and purecv
    drops."""
    seg, dense, strip = segments_u8(), dense_u8(), strip_u8()
    nan = float("nan")
    pi = np.pi
    d = pi / 180

    def hp(img, rho, theta, thr, length, gap):
        return lambda: cv2.HoughLinesP(img, rho, theta, thr, minLineLength=length, maxLineGap=gap)

    calls = {
        # rho or theta not finite and positive: cv2 raises -215 for these...
        "rho_0": hp(lines_img, 0, d, 10, 5, 2),
        "rho_m0_5": hp(lines_img, -0.5, d, 10, 5, 2),
        "rho_m1": hp(lines_img, -1, d, 10, 5, 2),
        "rho_m50": hp(lines_img, -50, d, 10, 5, 2),
        "rho_m55": hp(lines_img, -55, d, 10, 5, 2),
        "rho_m100": hp(lines_img, -100, d, 10, 5, 2),
        "rho_nan": hp(lines_img, nan, d, 10, 5, 2),
        "rho_1em9": hp(lines_img, 1e-9, d, 10, 5, 2),
        "theta_0": hp(lines_img, 1, 0, 10, 5, 2),
        "theta_m0_1": hp(lines_img, 1, -0.1, 10, 5, 2),
        "theta_m1_2": hp(lines_img, 1, -1.2, 10, 5, 2),
        "theta_m3": hp(lines_img, 1, -3.0, 10, 5, 2),
        "theta_nan": hp(lines_img, 1, nan, 10, 5, 2),
        "theta_1em12": hp(lines_img, 1, 1e-12, 10, 5, 2),
        # ...and accepts these (purecv: InvalidInput): numangle = cvFloor(pi / theta) + 1 = 0
        "deviation_theta_m3_2": hp(lines_img, 1, -3.2, 10, 5, 2),
        "deviation_theta_m10": hp(lines_img, 1, -10.0, 10, 5, 2),
        # numrho = cvRound(81 / 1000) = 0, or cvRound(1 / rho) = 0 for rho >= 2 on a 0x0 image,
        # without a non-zero pixel: no vote, so no write through the null pointer
        "rho1000_no_points": hp(np.zeros((20, 20), np.uint8), 1000, d, 10, 5, 2),
        "three_channels": hp(np.zeros((8, 8, 3), np.uint8), 1, d, 10, 5, 2),
        "empty_0x0": hp(np.zeros((0, 0), np.uint8), 1, d, 10, 5, 2),
        "empty_0x0_rho2": hp(np.zeros((0, 0), np.uint8), 2, d, 10, 5, 2),
        "empty_0x0_rho1000": hp(np.zeros((0, 0), np.uint8), 1000, d, 10, 5, 2),
        # a large rho: numrho = cvRound(81 / 100) = 1, one radius bin
        "rho100_t1_len0_gap0": hp(lines_img, 100, d, 1, 0, 0),
        # numrho = cvRound(101 / 50) = 2 and (numrho - 1) / 2 = 0: votes at r = -1 go to the last
        # cell of the previous angle's row, inside the accumulator
        "strip_rho50_theta_pi20_t1": hp(strip, 50, pi / 20, 1, 0, 0),
        # computeNumangle(0, pi, (float)theta) against round(pi / theta): pi / 2.5 as a float is
        # a little larger than the double, so pi / theta < 2.5 and the last angle is dropped
        # (2 angles, "numangle_pi_2_5", where round gives 3); theta 7 keeps 1 angle (round: 0)
        "theta_pi_2_5_t3_len3_gap1": hp(lines_img, 1, pi / 2.5, 3, 3, 1),
        "theta_7_t5_len0_gap0": hp(lines_img, 1, 7.0, 5, 0, 0),
        # threshold <= 0; INT_MIN makes threshold - 1 wrap to INT_MAX (max_n stays 0)
        "t0": hp(lines_img, 1, d, 0, 5, 2),
        "tm5": hp(lines_img, 1, d, -5, 5, 2),
        "t_int_min": hp(lines_img, 1, d, -2147483648, 5, 2),
        # cvRound of the lengths: negative, NaN and out of int range (cvRound gives INT_MIN)
        "len_m3": hp(lines_img, 1, d, 10, -3, 2),
        "len_nan": hp(lines_img, 1, d, 10, nan, 2),
        "len_1e10": hp(lines_img, 1, d, 10, 1e10, 2),
        "gap_m3": hp(lines_img, 1, d, 10, 5, -3),
        "gap_nan": hp(lines_img, 1, d, 10, 5, nan),
        "gap_1e10": hp(lines_img, 1, d, 10, 5, 1e10),
        # cvRound ties, half to even: 2.5 -> 2 and 3.5 -> 4 (gaps of 1, 2 and 3 pixels)
        "seg_t5_len2_5_gap3_5": hp(seg, 1, d, 5, 2.5, 3.5),
        "seg_t5_len3_5_gap2_5": hp(seg, 1, d, 5, 3.5, 2.5),
        "seg_t8_len3_gap2": hp(seg, 1, d, 8, 3, 2),
        # many points: the order the RNG picks them in decides the segments
        "dense_t15_len10_gap4": hp(dense, 1, d, 15, 10, 4),
        "dense_rho2_theta_pi90_t12_len8_gap2": hp(dense, 2, pi / 90, 12, 8, 2),
    }

    def value(fn):
        try:
            r = fn()
        except cv2.error as e:
            m = re.search(r"error: \((-?\d+):", str(e))
            return f"cv2.error: {m.group(1)}" if m else f"cv2.error: {e}"
        return [] if r is None else r.reshape(-1, 4).tolist()

    out = {
        "src_seg_fnv1a32": fnv1a32(seg.tobytes()),
        "src_dense_fnv1a32": fnv1a32(dense.tobytes()),
        "src_strip_fnv1a32": fnv1a32(strip.tobytes()),
        "numangle_pi_2_5": compute_numangle(0.0, pi, pi / 2.5),
        "round_pi_over_pi_2_5": int(np.floor(pi / (pi / 2.5) + 0.5)),
        "numangle_7": compute_numangle(0.0, pi, 7.0),
        "round_pi_over_7": int(np.floor(pi / 7.0 + 0.5)),
    }
    dispatched = []
    for key, fn in calls.items():
        ref = generic(lambda f=fn: value(f))
        if ref != value(fn):
            dispatched.append(key)
        out[key] = ref
    for opt in (False, True):
        ref = strip_past_the_end(70, 3.0, 1, opt)
        if opt and ref != out["ub_strip_rho70_theta3_t1"]:
            dispatched.append("ub_strip_rho70_theta3_t1")
        out.setdefault("ub_strip_rho70_theta3_t1", ref)
    out["dispatched_path_differs"] = dispatched
    return out


STRIP_CHILD = r"""
import sys, numpy as np, cv2
cv2.ipp.setUseIPP(False)
cv2.setUseOptimized(sys.argv[4] == "1")
img = np.zeros((10, 40), np.uint8)
img[2, 3:37] = 255
img[:, 30] = 255
for i in range(10):
    img[i, 2 * i + 5] = 255
r = cv2.HoughLinesP(img, float(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]), minLineLength=0, maxLineGap=0)
print([] if r is None else r.reshape(-1, 4).tolist())
"""


def strip_past_the_end(rho, theta, thr, optimized):
    """HoughLinesP on strip_u8 in a fresh process (the generic path unless `optimized`), for
    arguments where a vote falls one cell past the end of OpenCV's accumulator: one angle
    (theta > 2pi / 3, computeNumangle drops the second), one radius bin (numrho = cvRound(101 /
    70) = 1, offset 0) and pixels with cvRound(x / rho) = 1, here (36, 2) (36 / 70 = 0.514).
    OpenCV increments the int after its one-cell buffer: a heap overflow, undefined behaviour.
    On the measured Windows build it ran cleanly and gave the same output in every process;
    another build may differ or crash. purecv drops that vote, so (36, 2) gets no vote, is never
    a segment start, and [36, 2, 36, 2] is missing from its output."""
    import json
    import subprocess

    p = subprocess.run(
        [sys.executable, "-I", "-c", STRIP_CHILD, str(rho), str(theta), str(thr), "1" if optimized else "0"],
        capture_output=True, text=True, timeout=120, check=True,
    )
    return json.loads(p.stdout)


def main() -> None:
    results = {}

    img8 = pattern_u8(8, 8)
    sq = square_u8()
    sq_f32 = sq.astype(np.float32)
    # a smooth ramp plus the square so that gradients vary
    ramp = (np.mgrid[0:16, 0:16][1] * 3).astype(np.uint8)
    mixed = cv2.add(square_u8(16, 20, 160), ramp)

    # --- Canny
    results["canny"] = canny_cases(sq, sq_f32, mixed, img8)

    # --- corner responses
    results["corners"] = {
        "src_square_f32": tolist(sq_f32),
        "src_mixed_f32": tolist(mixed.astype(np.float32)),
        "src_asymmetric_u8": tolist(asymmetric_u8()),
        **corner_cases(sq, sq_f32, mixed),
    }

    # --- goodFeaturesToTrack
    results["good_features_to_track"] = good_features_cases()

    # --- cornerSubPix and the getRectSubPix patches it takes
    results["corner_sub_pix"] = corner_sub_pix_cases(sq, sq_f32)
    results["get_rect_sub_pix"] = rect_sub_pix_cases()
    results["get_rect_sub_pix_public"] = rect_sub_pix_public_cases()

    # --- HoughLines (a horizontal and a vertical line, plus a diagonal)
    lines_img = np.zeros((20, 20), np.uint8)
    lines_img[5, :] = 255
    lines_img[:, 14] = 255
    for i in range(20):
        lines_img[i, i] = 255
    hl = {"src_lines": tolist(lines_img)}
    hl["rho1_theta_pi180_t15"] = tolist(cv2.HoughLines(lines_img, 1, np.pi / 180, 15))
    hl["rho1_theta_pi180_t15_with_votes"] = tolist(cv2.HoughLinesWithAccumulator(lines_img, 1, np.pi / 180, 15))
    hl["rho2_theta_pi90_t10"] = tolist(cv2.HoughLines(lines_img, 2, np.pi / 90, 10))
    hl["rho1_theta_pi180_t15_theta_0.5_2.0"] = tolist(cv2.HoughLines(lines_img, 1, np.pi / 180, 15, min_theta=0.5, max_theta=2.0))
    hl["rho1_theta_pi4_t10"] = tolist(cv2.HoughLines(lines_img, 1, np.pi / 4, 10))
    hl["rho1_theta_pi180_t100_none"] = attempt(lambda: cv2.HoughLines(lines_img, 1, np.pi / 180, 100))
    hl["min_theta_gt_max_rejected"] = attempt(lambda: cv2.HoughLines(lines_img, 1, np.pi / 180, 15, min_theta=2.0, max_theta=1.0))
    hl["numangle_pi_over_pi180"] = int(np.floor(np.pi / (np.pi / 180)) + 1)
    hl.update(hough_lines_cases(lines_img))
    results["hough_lines"] = hl

    # --- HoughLinesP (deterministic in OpenCV: RNG seeded with (uint64)-1)
    hp = {}
    hp["rho1_theta_pi180_t10_len5_gap2"] = tolist(cv2.HoughLinesP(lines_img, 1, np.pi / 180, 10, minLineLength=5, maxLineGap=2))
    hp["rho1_theta_pi180_t10_len5_gap2_rerun"] = tolist(cv2.HoughLinesP(lines_img, 1, np.pi / 180, 10, minLineLength=5, maxLineGap=2))
    hp["rho1_theta_pi180_t5_len0_gap0"] = tolist(cv2.HoughLinesP(lines_img, 1, np.pi / 180, 5))
    hp.update(hough_lines_p_cases(lines_img))
    results["hough_lines_p"] = hp

    # --- HoughCircles (a drawn circle)
    # a one-pixel ring of radius 9 around (20, 19): |dist - 9| < 0.5 (a formula, not cv2.circle,
    # so that the Rust tests can rebuild it)
    cy, cx = np.mgrid[0:40, 0:40]
    circ = (np.abs(np.sqrt((cx - 20.0) ** 2 + (cy - 19.0) ** 2) - 9.0) < 0.5).astype(np.uint8) * 255
    hc = {"src_circle": tolist(circ)}
    hc["gradient_dp1_md10_p100_p10_r5_15"] = tolist(cv2.HoughCircles(circ, cv2.HOUGH_GRADIENT, 1, 10, param1=100, param2=10, minRadius=5, maxRadius=15))
    hc["gradient_dp1_md10_p100_p10_r0_0"] = tolist(cv2.HoughCircles(circ, cv2.HOUGH_GRADIENT, 1, 10, param1=100, param2=10))
    hc["gradient_dp2_md10_p100_p10_r5_15"] = tolist(cv2.HoughCircles(circ, cv2.HOUGH_GRADIENT, 2, 10, param1=100, param2=10, minRadius=5, maxRadius=15))
    hc["gradient_alt"] = tolist(cv2.HoughCircles(circ, cv2.HOUGH_GRADIENT_ALT, 1.5, 10, param1=100, param2=0.5, minRadius=5, maxRadius=15))
    hc["dp0_rejected"] = attempt(lambda: cv2.HoughCircles(circ, cv2.HOUGH_GRADIENT, 0, 10, param1=100, param2=10))
    hc.update(hough_circles_cases(circ))
    results["hough_circles"] = hc

    dump("imgproc_feature.py", results)


if __name__ == "__main__":
    main()
