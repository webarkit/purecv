"""OpenCV 4.10.0 reference values for the imgproc feature rows (docs/parity/4.10.0/imgproc.md).

Rows: canny, corner_harris, corner_min_eigen_val, corner_eigen_vals_and_vecs,
pre_corner_detect, good_features_to_track, corner_sub_pix, hough_lines, hough_lines_p,
hough_circles.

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


def main() -> None:
    results = {}

    img8 = pattern_u8(8, 8)
    sq = square_u8()
    sq_f32 = sq.astype(np.float32)
    # a smooth ramp plus the square so that gradients vary
    ramp = (np.mgrid[0:16, 0:16][1] * 3).astype(np.uint8)
    mixed = cv2.add(square_u8(16, 20, 160), ramp)

    # --- Canny
    cn = {"src_square": tolist(sq), "src_mixed": tolist(mixed), "src_pattern": tolist(img8)}
    cn["square_t50_t150"] = tolist(cv2.Canny(sq, 50, 150))
    cn["square_t50_t150_l2"] = tolist(cv2.Canny(sq, 50, 150, L2gradient=True))
    cn["square_t100_t800_l1"] = tolist(cv2.Canny(sq, 100, 800))
    cn["square_t799_t801_l1_tie"] = tolist(cv2.Canny(sq, 799, 801))
    cn["square_t800_t800_l1_tie"] = tolist(cv2.Canny(sq, 800, 800))
    cn["mixed_t50_t150"] = tolist(cv2.Canny(mixed, 50, 150))
    cn["mixed_t50_t150_l2"] = tolist(cv2.Canny(mixed, 50, 150, L2gradient=True))
    cn["mixed_t20_t60_k5"] = tolist(cv2.Canny(mixed, 20, 60, apertureSize=5))
    cn["pattern_t100_t200"] = tolist(cv2.Canny(img8, 100, 200))
    cn["pattern_t100_t200_l2"] = tolist(cv2.Canny(img8, 100, 200, L2gradient=True))
    cn["square_swapped_thresholds"] = tolist(cv2.Canny(sq, 150, 50))
    cn["square_t50_t150_k7"] = tolist(cv2.Canny(sq, 50, 150, apertureSize=7))
    cn["f32_rejected"] = attempt(lambda: cv2.Canny(sq_f32, 50, 150))
    cn["k4_rejected"] = attempt(lambda: cv2.Canny(sq, 50, 150, apertureSize=4))
    cn["sobel_dx_16s_square"] = tolist(cv2.Sobel(sq, cv2.CV_16S, 1, 0, ksize=3))
    results["canny"] = cn

    # --- corner responses
    results["corners"] = {
        "src_square_f32": tolist(sq_f32),
        "src_mixed_f32": tolist(mixed.astype(np.float32)),
        "src_asymmetric_u8": tolist(asymmetric_u8()),
        **corner_cases(sq, sq_f32, mixed),
    }

    # --- goodFeaturesToTrack
    results["good_features_to_track"] = good_features_cases()

    # --- cornerSubPix (corners near the square corners of `sq`)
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
    results["corner_sub_pix"] = cs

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
    results["hough_lines"] = hl

    # --- HoughLinesP (deterministic in OpenCV: RNG seeded with (uint64)-1)
    hp = {}
    hp["rho1_theta_pi180_t10_len5_gap2"] = tolist(cv2.HoughLinesP(lines_img, 1, np.pi / 180, 10, minLineLength=5, maxLineGap=2))
    hp["rho1_theta_pi180_t10_len5_gap2_rerun"] = tolist(cv2.HoughLinesP(lines_img, 1, np.pi / 180, 10, minLineLength=5, maxLineGap=2))
    hp["rho1_theta_pi180_t5_len0_gap0"] = tolist(cv2.HoughLinesP(lines_img, 1, np.pi / 180, 5))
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
    results["hough_circles"] = hc

    dump("imgproc_feature.py", results)


if __name__ == "__main__":
    main()
