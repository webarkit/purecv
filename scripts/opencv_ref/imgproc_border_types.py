"""Which of BORDER_WRAP and BORDER_TRANSPARENT OpenCV 4.10.0's imgproc filters accept (#268, #299).

Rows: sobel, scharr, laplacian, blur, box_filter, corner_eigen_vals_and_vecs,
corner_min_eigen_val, corner_harris, pre_corner_detect, gaussian_blur, bilateral_filter, erode,
dilate, morphology_ex.

Each case is one call with one of the two borders, on an image built here by a formula. Its
result is "ok" or "cv2.error: <code> <message>". An accepted case also says whether the output
is the source. Every case is measured three times (setUseOptimized(True), setUseOptimized(False),
and optimized with IPP on): the script fails if accept/reject or the error code differ. The
values reported are those of setUseOptimized(False). OpenCL is off.

The report groups the cases by function, depth and border: one line when all of them agree,
otherwise each result with its parameters and image shapes. "other_borders" says that the
same cases are accepted with each of the five other borders. "dumps" holds the outputs of four
accepted BORDER_WRAP cases that filter the image and of two accepted BORDER_TRANSPARENT cases
that copy it, for the Rust tests; with setUseOptimized(True) the f32 bilateralFilter values
differ in the last digits.

Run from the repository root:
    cpp_ref/.venv/Scripts/python scripts/opencv_ref/imgproc_border_types.py   # Windows
    cpp_ref/.venv/bin/python scripts/opencv_ref/imgproc_border_types.py       # Linux/macOS
"""

import os
import sys

import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _reference import REFERENCE_VERSION  # noqa: E402

assert cv2.__version__ == REFERENCE_VERSION, f"cv2 {cv2.__version__} is not the pinned {REFERENCE_VERSION}"
cv2.ipp.setUseIPP(False)  # measure the generic CPU path
cv2.ocl.setUseOpenCL(False)

import numpy as np

from _core_common import dump, tolist  # noqa: E402

BORDERS = {"wrap": cv2.BORDER_WRAP, "transparent": cv2.BORDER_TRANSPARENT}
OTHER_BORDERS = {
    "constant": cv2.BORDER_CONSTANT,
    "replicate": cv2.BORDER_REPLICATE,
    "reflect": cv2.BORDER_REFLECT,
    "reflect_101": cv2.BORDER_REFLECT_101,
    "isolated": cv2.BORDER_ISOLATED,
}
DTYPES = {"u8": np.uint8, "u16": np.uint16, "i16": np.int16, "f32": np.float32, "f64": np.float64}
MAIN_DEPTHS = ("u8", "f32")
EXTRA_DEPTHS = ("u16", "i16", "f64")


def pattern(rows, cols):
    """((7*y + 13*x) * 37) % 256, as in imgproc_filter.py."""
    y, x = np.meshgrid(np.arange(rows), np.arange(cols), indexing="ij")
    return ((7 * y + 13 * x) * 37) % 256


def square():
    """The image of #299: 16x20 of 20 with 220 in rows and columns 4 to 11."""
    img = np.full((16, 20), 20)
    img[4:12, 4:12] = 220
    return img


IMAGES = {f"{r}x{c}": pattern(r, c) for r, c in ((16, 20), (1, 20), (16, 1), (1, 1), (2, 3))}
IMAGES["square16x20"] = square()
UNIFORM = {"uniform6x7": np.full((6, 7), 7)}
# 0 and the largest value of the depth: alternating columns, and a step at each edge.
CONTRAST = {"contrast2x10": np.array([[1, 0] * 5, [1, 0, 0, 0, 1, 1, 0, 0, 0, 1]])}


def cases():
    """Every case as (function, depth, parameters, image name, call(src, border))."""
    out = []

    def add(function, depths, params, call, images=IMAGES):
        for depth in depths:
            for name in images:
                out.append((function, depth, params, name, call))

    # --- derivatives
    orders = ((1, 0), (0, 1), (1, 1), (2, 0))
    for k in (-1, 1, 3, 5, 7, 31):
        for dx, dy in orders:
            if k == -1 and dx + dy != 1:  # Scharr kernels exist for first derivatives only
                continue
            add("Sobel", MAIN_DEPTHS, f"ksize={k} dx={dx} dy={dy}",
                lambda a, b, dx=dx, dy=dy, k=k: cv2.Sobel(a, -1, dx, dy, ksize=k, borderType=b))
    for dx, dy in orders[:2]:
        add("Scharr", MAIN_DEPTHS, f"dx={dx} dy={dy}",
            lambda a, b, dx=dx, dy=dy: cv2.Scharr(a, -1, dx, dy, borderType=b))
    for k in (1, 3, 5, 7, 31):
        for scale in (1, 2):
            add("Laplacian", MAIN_DEPTHS, f"ksize={k} scale={scale}",
                lambda a, b, k=k, s=scale: cv2.Laplacian(a, -1, ksize=k, scale=s, borderType=b))
    add("Sobel", EXTRA_DEPTHS, "ksize=3 dx=1 dy=0", lambda a, b: cv2.Sobel(a, -1, 1, 0, ksize=3, borderType=b))
    add("Scharr", EXTRA_DEPTHS, "dx=1 dy=0", lambda a, b: cv2.Scharr(a, -1, 1, 0, borderType=b))
    add("Laplacian", EXTRA_DEPTHS, "ksize=3 scale=1", lambda a, b: cv2.Laplacian(a, -1, ksize=3, borderType=b))

    # --- box filters (kernels are width x height)
    for w, h in ((1, 1), (3, 3), (1, 3), (3, 1), (2, 2), (1, 2), (2, 1), (5, 5)):
        depths = MAIN_DEPTHS + (EXTRA_DEPTHS if (w, h) in ((1, 1), (3, 3)) else ())
        add("blur", depths, f"ksize={w}x{h}", lambda a, b, k=(w, h): cv2.blur(a, k, borderType=b))
        for norm in (True, False):
            add("boxFilter", depths, f"ksize={w}x{h} normalize={norm}",
                lambda a, b, k=(w, h), n=norm: cv2.boxFilter(a, -1, k, normalize=n, borderType=b))

    # --- corners
    for block in (1, 2, 3, 5):
        for k in (-1, 1, 3, 5, 7):
            p = f"block={block} ksize={k}"
            add("cornerEigenValsAndVecs", MAIN_DEPTHS, p,
                lambda a, b, bl=block, k=k: cv2.cornerEigenValsAndVecs(a, bl, k, borderType=b))
            add("cornerMinEigenVal", MAIN_DEPTHS, p,
                lambda a, b, bl=block, k=k: cv2.cornerMinEigenVal(a, bl, ksize=k, borderType=b))
            add("cornerHarris", MAIN_DEPTHS, p,
                lambda a, b, bl=block, k=k: cv2.cornerHarris(a, bl, k, 0.04, borderType=b))
    for k in (1, 3, 5, 7):
        add("preCornerDetect", MAIN_DEPTHS, f"ksize={k}", lambda a, b, k=k: cv2.preCornerDetect(a, k, borderType=b))

    # --- smoothing
    gauss = [((w, h), s) for w, h in ((1, 1), (3, 3), (5, 5), (1, 3), (3, 1)) for s in (0, 2)]
    gauss += [((0, 0), 1)] + [(k, 0.05) for k in ((0, 0), (0, 1), (1, 0), (0, 3))]
    # One row of taps, from 7 taps on: with u8 and u16 and all the weight on the centre tap,
    # GaussianBlur copies and reads no border. The taps have 8 fractional bits for u8 and 16
    # for u16: the largest such sigma is between 0.28 and 0.29, and between 0.204 and 0.208.
    gauss += [((5, 1), 0.05), ((7, 1), 0.05), ((9, 1), 0.2), ((7, 1), 0.28), ((7, 1), 2), ((1, 7), 0.05)]
    gauss += [((7, 1), 0.204), ((7, 1), 0.208), ((7, 1), 0.29), ((7, 7), 0.05), ((7, 0), 0.05)]
    for (w, h), sigma in gauss:
        add("GaussianBlur", tuple(DTYPES), f"ksize={w}x{h} sigma={sigma}",
            lambda a, b, k=(w, h), s=sigma: cv2.GaussianBlur(a, k, s, borderType=b))
    for (w, h), sigma, sigma_y in (((7, 1), 0.05, 3), ((7, 1), 3, 0.05), ((7, 0), 0.05, 3)):
        add("GaussianBlur", tuple(DTYPES), f"ksize={w}x{h} sigma={sigma} sigmaY={sigma_y}",
            lambda a, b, k=(w, h), s=sigma, t=sigma_y: cv2.GaussianBlur(a, k, s, sigmaY=t, borderType=b))
    # Both sides of the two limits above, on an image where the other taps would show.
    for sigma in (0.204, 0.208, 0.28, 0.29):
        add("GaussianBlur", ("u8", "u16"), f"ksize=7x1 sigma={sigma} contrast",
            lambda a, b, s=sigma: cv2.GaussianBlur(a, (7, 1), s, borderType=b), images=CONTRAST)
    for d in (1, 3, 5, 0):
        add("bilateralFilter", MAIN_DEPTHS, f"d={d}",
            lambda a, b, d=d: cv2.bilateralFilter(a, d, 50, 2, borderType=b), images={**IMAGES, **UNIFORM})

    # --- morphology
    kernels = {f"{w}x{h}": np.ones((h, w), np.uint8) for w, h in ((1, 1), (3, 3), (1, 3), (3, 1))}
    kernels["cross3x3"] = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    kernels["empty"] = np.zeros((0, 0), np.uint8)
    for name, kernel in kernels.items():
        for it in (0, 1, 2):
            p = f"kernel={name} iterations={it}"
            add("erode", MAIN_DEPTHS, p,
                lambda a, b, k=kernel, it=it: cv2.erode(a, k, iterations=it, borderType=b))
            add("dilate", MAIN_DEPTHS, p,
                lambda a, b, k=kernel, it=it: cv2.dilate(a, k, iterations=it, borderType=b))
            for op in range(7):  # MORPH_ERODE (0) to MORPH_BLACKHAT (6)
                add("morphologyEx", MAIN_DEPTHS, f"op={op} {p}",
                    lambda a, b, o=op, k=kernel, it=it: cv2.morphologyEx(a, o, k, iterations=it, borderType=b))
    k3 = kernels["3x3"]
    add("erode", EXTRA_DEPTHS, "kernel=3x3 iterations=1", lambda a, b, k=k3: cv2.erode(a, k, borderType=b))
    add("dilate", EXTRA_DEPTHS, "kernel=3x3 iterations=1", lambda a, b, k=k3: cv2.dilate(a, k, borderType=b))
    return out


def source(image, depth):
    if image in CONTRAST:
        return (CONTRAST[image] * np.iinfo(DTYPES[depth]).max).astype(DTYPES[depth])
    return {**IMAGES, **UNIFORM}[image].astype(DTYPES[depth])


def outcome(call, src, border):
    try:
        out = call(src, border)
    except cv2.error as e:
        return f"cv2.error: {e.code} {e.err}".strip()
    same = out.dtype == src.dtype and out.shape == src.shape and np.array_equal(out, src)
    zeros = not np.any(out)
    if same:
        return "ok, output == source (all zeros)" if zeros else "ok, output == source"
    return "ok, output all zeros" if zeros else "ok, output differs from the source"


def measure(todo, optimized, ipp):
    """The result of every (case, border) pair in one configuration."""
    saved = cv2.useOptimized(), cv2.ipp.useIPP()
    try:
        cv2.setUseOptimized(optimized)
        cv2.ipp.setUseIPP(ipp)  # after setUseOptimized, which turns IPP on again
        return [outcome(c[4], source(c[3], c[1]), BORDERS[b]) for c, b in todo]
    finally:
        cv2.setUseOptimized(saved[0])
        cv2.ipp.setUseIPP(saved[1])


def verdict(result):
    """What must not depend on the configuration: "ok", or the error and its code."""
    return "ok" if result.startswith("ok") else result.split()[1]


def group(todo, results):
    tree = {}
    for (case, border), result in zip(todo, results):
        function, depth, params, image, _ = case
        by_result = tree.setdefault(function, {}).setdefault(depth, {}).setdefault(border, {})
        by_result.setdefault(result, {}).setdefault(params, []).append(image)

    shapes = {}  # (function, depth, params) -> the images it was measured on
    for function, depth, params, image, _ in (c for c, b in todo if b == "wrap"):
        shapes.setdefault((function, depth, params), []).append(image)

    for function, depths in tree.items():
        for depth, borders in depths.items():
            for border, by_result in borders.items():
                if len(by_result) == 1:
                    result, params = next(iter(by_result.items()))
                    borders[border] = f"all {sum(map(len, params.values()))} cases: {result}"
                    continue
                borders[border] = {
                    result: {
                        "count": sum(map(len, params.values())),
                        "cases": {
                            p: "all shapes" if images == shapes[function, depth, p] else ", ".join(images)
                            for p, images in params.items()
                        },
                    }
                    for result, params in by_result.items()
                }
    return tree


def other_borders():
    """The number of cases accepted per function with each other border; an error fails the script."""
    counts = {}
    for function, depth, _, image, call in cases():
        for name, border in OTHER_BORDERS.items():
            call(source(image, depth), border)
            by_border = counts.setdefault(function, dict.fromkeys(OTHER_BORDERS, 0))
            by_border[name] += 1
    return counts


def dumps():
    """Outputs of accepted cases: Wrap on the 2x3 pattern, Transparent on the contrast image."""
    out = {}
    for depth in ("u8", "u16"):
        src = source("2x3", depth)
        out[f"gaussian_blur_3x3_sigma0_wrap_{depth}"] = {
            "src": tolist(src),
            "dst": tolist(cv2.GaussianBlur(src, (3, 3), 0, borderType=cv2.BORDER_WRAP)),
        }
    for depth, sigma in (("u8", 0.28), ("u16", 0.204)):
        src = source("contrast2x10", depth)
        out[f"gaussian_blur_7x1_sigma{sigma}_transparent_{depth}"] = {
            "src": tolist(src),
            "dst": tolist(cv2.GaussianBlur(src, (7, 1), sigma, borderType=cv2.BORDER_TRANSPARENT)),
        }
    for depth in ("u8", "f32"):
        src = source("2x3", depth)
        out[f"bilateral_filter_d3_sc50_ss2_wrap_{depth}"] = {
            "src": tolist(src),
            "dst": tolist(cv2.bilateralFilter(src, 3, 50, 2, borderType=cv2.BORDER_WRAP)),
        }
    return out


def main() -> None:
    todo = [(case, border) for case in cases() for border in BORDERS]
    optimized = measure(todo, True, False)
    generic = measure(todo, False, False)
    with_ipp = measure(todo, True, True)
    for (case, border), a, g, i in zip(todo, optimized, generic, with_ipp):
        assert verdict(a) == verdict(g) == verdict(i), (case[:4], border, a, g, i)

    saved = cv2.useOptimized(), cv2.ipp.useIPP()
    try:
        cv2.setUseOptimized(False)
        cv2.ipp.setUseIPP(False)
        results = {
            "count": len(todo),
            "borders": group(todo, generic),
            "other_borders": other_borders(),
            "dumps": dumps(),
        }
        dump("imgproc_border_types.py", results)
    finally:
        cv2.setUseOptimized(saved[0])
        cv2.ipp.setUseIPP(saved[1])


if __name__ == "__main__":
    main()
