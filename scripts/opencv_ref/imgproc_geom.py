"""OpenCV 4.10.0 reference values for the imgproc geometric rows (docs/parity/4.10.0/imgproc.md).

Rows: resize, remap, warp_perspective, pyr_down, pyr_up, build_pyramid, plus the
INTER_* modes and warpAffine / getRotationMatrix2D that purecv does not have (`missing`).

Every input is defined here by a formula, so tests/parity_imgproc.rs can rebuild it.

Run from the repository root:
    cpp_ref/.venv/Scripts/python scripts/opencv_ref/imgproc_geom.py   # Windows
    cpp_ref/.venv/bin/python scripts/opencv_ref/imgproc_geom.py       # Linux/macOS

With the argument --undefined it only runs the cases whose result is undefined in OpenCV
(`nearest_exact_undefined`, `area_undefined`), which are not in the normal output.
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


def attempt_line(fn):
    """`attempt`, with the source line that raises the error."""
    try:
        return tolist(fn())
    except cv2.error as e:  # noqa: PERF203
        return f"cv2.error: {e.code} {e.err} (L{e.line})"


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


def pattern_u8(rows, cols, channels=1):
    """Deterministic test image: ((7*y + 13*x + 29*c) * 37) % 256."""
    y, x, c = np.meshgrid(np.arange(rows), np.arange(cols), np.arange(channels), indexing="ij")
    img = ((7 * y + 13 * x + 29 * c) * 37) % 256
    img = img.astype(np.uint8)
    return img if channels > 1 else img[:, :, 0].copy()


def checksum(a) -> int:
    """sum((i + 1) * v) mod 2^32 of integers, or of f32 values as multiples of 1/1024."""
    v = a.ravel()
    if v.dtype == np.float32:
        v = v.astype(np.float64) * 1024
        assert (v == np.rint(v)).all()
    return sum((i + 1) * int(x) for i, x in enumerate(v)) % 2**32


def bits_checksum(a) -> int:
    """sum((i + 1) * bits_i) mod 2^32 over the element bits of any depth: integers as their
    unsigned value, f32 as its 32 bits, f64 as the xor of its two 32-bit halves."""
    a = np.ascontiguousarray(a)
    bits = a.view(f"u{a.itemsize}").ravel().astype(np.uint64)
    if a.itemsize == 8:
        bits = (bits & 0xFFFFFFFF) ^ (bits >> np.uint64(32))
    return sum((i + 1) * int(b) for i, b in enumerate(bits)) % 2**32


# The sources of every depth, from pattern_u8 (p). The float ones are not exact.
DEPTHS = {
    "u8": lambda p: p,
    "i8": lambda p: (p.astype(np.int16) - 128).astype(np.int8),
    "u16": lambda p: p.astype(np.uint16) * 257,
    "i16": lambda p: (p.astype(np.int32) * 257 - 32768).astype(np.int16),
    "i32": lambda p: (p.astype(np.int32) - 128) * 1000003,
    "f32": lambda p: p.astype(np.float32) / np.float32(7),
    "f64": lambda p: p.astype(np.float64) / 7.0,
}

# The large resize cases: source (cols, rows), dsize or None, fx, fy.
RESIZE_CASES = {
    "72x60_to_37x29": ((72, 60), (37, 29), 0, 0),
    "72x60_to_101x83": ((72, 60), (101, 83), 0, 0),
    "73x61_to_37x29": ((73, 61), (37, 29), 0, 0),
    "73x61_to_101x83": ((73, 61), (101, 83), 0, 0),
    "72x60_fx0.61_fy0.37": ((72, 60), None, 0.61, 0.37),
    "73x61_fx1.37_fy1.73": ((73, 61), None, 1.37, 1.73),
}

# The other INTER_AREA cases, in the same form.
AREA_CASES = {
    # integer scales
    "72x60_to_24x30": ((72, 60), (24, 30), 0, 0),
    "72x60_to_72x20": ((72, 60), (72, 20), 0, 0),
    "72x60_to_24x12": ((72, 60), (24, 12), 0, 0),
    "72x60_to_36x6": ((72, 60), (36, 6), 0, 0),
    "73x61_fx1/3_fy1/3": ((73, 61), None, 1 / 3, 1 / 3),  # 24 x 20: the last source pixels are not read
    "71x62_fx1/3_fy1/3": ((71, 62), None, 1 / 3, 1 / 3),  # 24 x 21: cut windows
    "72x60_to_36x30": ((72, 60), (36, 30), 0, 0),
    "71x63_fx0.5_fy0.5": ((71, 63), None, 0.5, 0.5),  # 36 x 32: cut windows
    # tables: a cell that covers up to 1e-3 of a source pixel leaves it out, at its end along x
    # and at its start along y
    "72x60_fx1/1.0005_fy1/2.9995": ((72, 60), None, 1 / 1.0005, 1 / 2.9995),
    # one side shrinks, the other grows. On the side that shrinks, some coefficients round to 1.f,
    # which `fx - cvFloor(fx)` turns into 0 (4 columns of 40, 3 rows of 52).
    "72x60_to_90x41": ((72, 60), (90, 41), 0, 0),
    "72x60_to_40x83": ((72, 60), (40, 83), 0, 0),
    "72x60_to_90x52": ((72, 60), (90, 52), 0, 0),
}

# The other INTER_CUBIC case: an exact 2x downscale.
CUBIC_CASES = {"130x40_to_65x20": ((130, 40), (65, 20), 0, 0)}

# The other INTER_LANCZOS4 case: a source with both sides shorter than the 8 pixels of the kernel.
LANCZOS4_CASES = {"7x5_to_31x23": ((7, 5), (31, 23), 0, 0)}


def resize_ref(src, dsize, interpolation, fx=0, fy=0):
    """cv2.resize on the generic path; the dispatched path must give the same bits."""

    def run():
        return cv2.resize(src, dsize, fx=fx, fy=fy, interpolation=interpolation)

    ref, dispatched = generic(run), run()
    assert ref.shape == dispatched.shape and ref.tobytes() == dispatched.tobytes()
    return ref


def resize_sums(interpolation, cases, depths, channels=(1, 2, 3, 4, 5)):
    """Per case (as in RESIZE_CASES) and depth: the size of the output (cols, rows), the
    bits_checksum for each channel count, and the first, the middle (index len // 2) and the last
    value of the 3-channel output."""
    out = {}
    for case, ((cols, rows), dsize, fx, fy) in cases.items():
        for depth in depths:
            sums = []
            for cn in channels:
                dst = resize_ref(DEPTHS[depth](pattern_u8(rows, cols, cn)), dsize, interpolation, fx, fy)
                sums.append(bits_checksum(dst))
                if cn == 3:
                    flat = dst.ravel()
                    values = tolist(flat[[0, flat.size // 2, flat.size - 1]])
            out[f"{case}_{depth}"] = {"dsize": [dst.shape[1], dst.shape[0]], "sums": sums, "values_c3": values}
    return out


UNDEFINED_CHILD = r"""
import sys, numpy as np, cv2
cv2.ipp.setUseIPP(False)
cv2.setUseOptimized(False)
n, d = int(sys.argv[1]), int(sys.argv[2])
src = ((np.arange(n) * 13 + 77) % 251).astype(np.uint8).reshape(1, n)
dst = cv2.resize(src, (d, 1), interpolation=cv2.INTER_NEAREST_EXACT).ravel()
f = ((n << 16) + d // 2) // d
f0 = f // 2 - n % 2
want = src.ravel()[np.clip((f * np.arange(d, dtype=np.int64) + f0) >> 16, 0, n - 1)]
bad = np.flatnonzero(dst != want)
print(f"{bad.size} of {d} pixels differ from the 64-bit clamped index;",
      f"the first is column {bad[0]}: {dst[bad[0]]}, not {want[bad[0]]}" if bad.size else "")
"""


def nearest_exact_undefined():
    """INTER_NEAREST_EXACT where resizeNN_bitexact leaves the range of `int` or of the source, in a
    fresh process each: undefined behaviour, so nothing is recorded in the normal output. purecv
    computes the index in i64 and clamps it to 0..n-1 (a documented deviation).
    https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/resize.cpp#L1211-L1232

    - A source 1 wide into 43691 columns or more: ifx = 1, so ifx0 = 1 / 2 - 1 % 2 = -1 and the
      index of column 0 is -1 >> 16 = -1, one pixel before the source.
    - A source side of 32768 or more: `ssize.width << 16` does not fit an `int`.

    Measured on the Windows wheel in 4 runs (another build may differ or crash):
        1 -> 43690: 0 of 43690 pixels differ from the 64-bit clamped index
        1 -> 43691: 1 of 43691 differs, column 0: 143, not 77
        32767 -> 1000: 0 of 1000 differ
        32768 -> 1000: 995 or 996 of 1000 differ, depending on the run; column 0: 0, not 34
    """
    import subprocess

    for n, d in ((1, 43690), (1, 43691), (32767, 1000), (32768, 1000)):
        p = subprocess.run(
            [sys.executable, "-I", "-c", UNDEFINED_CHILD, str(n), str(d)],
            capture_output=True, text=True, timeout=120, check=False,
        )
        print(f"{n} -> {d}: exit code {p.returncode}: {p.stdout.strip()}")


def nearest_exact_cases(img8):
    """INTER_NEAREST_EXACT: small images value by value, and `resize_sums`. The scale factors
    only give the size: the result is that of the same dsize."""
    nnx = cv2.INTER_NEAREST_EXACT
    small = {
        # 67 columns, one channel: value by value, enlarging and shrinking
        "u8_2x3_to_67x3": (pattern_u8(3, 2), (67, 3)),
        "u8_101x4_to_67x3": (pattern_u8(4, 101), (67, 3)),
        "u8_1x1_to_5x3": (pattern_u8(1, 1) + np.uint8(77), (5, 3)),
        "u8c3_5x4_to_7x3": (pattern_u8(4, 5, 3), (7, 3)),
        "i8_8x8_to_5x5": (DEPTHS["i8"](img8), (5, 5)),
        "i32_8x8_to_5x5": (DEPTHS["i32"](img8), (5, 5)),
    }
    out = {key: tolist(resize_ref(src, dsize, nnx)) for key, (src, dsize) in small.items()}
    out["sums"] = resize_sums(nnx, RESIZE_CASES, DEPTHS)
    for (cols, rows), dsize, fx, fy in RESIZE_CASES.values():
        if dsize is None:
            src = pattern_u8(rows, cols)
            dst = resize_ref(src, None, nnx, fx, fy)
            assert (dst == resize_ref(src, dst.shape[::-1], nnx)).all()
    # A size that does not change is a copy, for every depth.
    for depth in DEPTHS.values():
        assert (resize_ref(depth(img8), (8, 8), nnx) == depth(img8)).all()
    return out


def area_undefined():
    """INTER_AREA on u8 with an integer scale sums a window in `int`, which overflows from 2^31 on:
    undefined behaviour. purecv sums in i64 (a documented deviation).
    https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/resize.cpp#L2959-L2970

    Measured on the Windows wheel, n x n pixels of 255 into 1 x 1:
        n = 2901 (a sum below 2^31): 255
        n = 2903 (a sum past 2^31): 0
    """
    for n in (2901, 2903):
        src = np.full((n, n), 255, np.uint8)
        print(f"{n}x{n} of 255, sum {n * n * 255}: {tolist(resize_ref(src, (1, 1), cv2.INTER_AREA))}")


def area_cases(img8):
    """INTER_AREA: small images value by value, `resize_sums` for each of its three paths, and
    what it rejects.
    https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/resize.cpp#L3952-L4012"""
    area = cv2.INTER_AREA
    f32 = DEPTHS["f32"]
    # Windows of 4 x 1 pixels whose means end in .5, rounded half to even.
    ties8, ties16 = np.zeros((1, 16), np.uint8), np.zeros((1, 32), np.int16)
    ties8[0, ::4] = [2, 6, 10, 254]
    ties16[0, ::4] = [2, 6, 10, 1018, -2, -6, -10, -1018]
    small = {
        # 67 columns, one channel, value by value: enlarged (linear kernels), shrunk by tables,
        # and an integer scale of 3 x 2
        "u8_2x3_to_67x3": (pattern_u8(3, 2), (67, 3)),
        "u8_101x4_to_67x3": (pattern_u8(4, 101), (67, 3)),
        "f32_101x3_to_67x2": (f32(pattern_u8(3, 101)), (67, 2)),
        "f32_201x4_to_67x2": (f32(pattern_u8(4, 201)), (67, 2)),
        "u8_1x1_to_5x3": (pattern_u8(1, 1) + np.uint8(77), (5, 3)),
        "u8_2x3_to_7x8": (pattern_u8(3, 2), (7, 8)),
        # 49 * (1 / 49.) falls just below 1: the coefficient of column 49 rounds to 1.f, and
        # `fx - cvFloor(fx)` makes it 0
        "u8_2x1_to_98x1": (np.array([[0, 200]], np.uint8), (98, 1)),
        "u8c3_7x5_to_4x3": (pattern_u8(5, 7, 3), (4, 3)),
        "u8_ties_4x1": (ties8, (4, 1)),
        "i16_ties_4x1": (ties16, (8, 1)),
        # 64 x 64 windows near 65535: the f32 sum is past 2^24, so its order counts (the mean of
        # any window is 65532; adding the pixels one by one to the f32 sum would give 65534)
        "u16_192x128_to_3x2": (65535 - pattern_u8(128, 192).astype(np.uint16) % 7, (3, 2)),
    }
    # -0.0 everywhere: the two paths that shrink start their sums at +0.0, the linear one has none
    zero = np.full((9, 9), -0.0, np.float32)
    signs = {name: tolist(np.signbit(resize_ref(zero, d, area)).astype(np.uint8))
             for name, d in (("3x3", (3, 3)), ("5x5", (5, 5)), ("10x10", (10, 10)))}
    out = {key: tolist(resize_ref(src, dsize, area)) for key, (src, dsize) in small.items()}
    out["f32_9x9_negative_zero_signbit"] = signs

    depths = {d: fn for d, fn in DEPTHS.items() if d not in ("i8", "i32")}
    cases = {**RESIZE_CASES, **AREA_CASES}
    pick = lambda *names: {name: cases[name] for name in names}
    out["sums_integer"] = resize_sums(area, pick(
        "72x60_to_24x30", "72x60_to_72x20", "72x60_to_24x12", "72x60_to_36x6",
        "73x61_fx1/3_fy1/3", "71x62_fx1/3_fy1/3", "72x60_to_36x30", "71x63_fx0.5_fy0.5"), depths)
    out["sums_tables"] = resize_sums(area, pick(
        "72x60_to_37x29", "73x61_to_37x29", "72x60_fx0.61_fy0.37",
        "72x60_fx1/1.0005_fy1/2.9995"), depths, channels=(1, 2, 3, 4))
    out["sums_linear"] = resize_sums(area, pick(
        "72x60_to_101x83", "73x61_fx1.37_fy1.73", "72x60_to_90x41", "72x60_to_40x83",
        "72x60_to_90x52"), depths)

    # A scale of 2 in both directions is the same as INTER_LINEAR, which switches to INTER_AREA.
    for name in ("72x60_to_36x30", "71x63_fx0.5_fy0.5"):
        (cols, rows), dsize, fx, fy = cases[name]
        for depth in depths.values():
            for cn in (1, 2, 3, 4, 5):
                src = depth(pattern_u8(rows, cols, cn))
                a, b = (resize_ref(src, dsize, mode, fx, fy) for mode in (area, cv2.INTER_LINEAR))
                assert a.tobytes() == b.tobytes()
    # A size that does not change is a copy, for every depth.
    for depth in DEPTHS.values():
        assert (resize_ref(depth(img8), (8, 8), area) == depth(img8)).all()
    # Rejected: 5 channels with tables, and i8 and i32 on the three paths.
    c5 = pattern_u8(8, 8, 5)
    out["u8c5_8x8_to_5x5"] = attempt_line(lambda: cv2.resize(c5, (5, 5), interpolation=area))
    for name in ("i8", "i32"):
        for d in (4, 5, 11):
            src = DEPTHS[name](img8)
            out[f"{name}_8x8_to_{d}x{d}"] = attempt_line(lambda: cv2.resize(src, (d, d), interpolation=area))
    return out


def kernel_weights(x, interpolation):
    """The f32 weights of the source pixels of each phase x (f32): 4 of INTER_CUBIC, 8 of
    INTER_LANCZOS4.
    https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/resize.cpp#L908-L947"""
    f32, one = np.float32, np.float32(1)
    if interpolation == cv2.INTER_CUBIC:
        a = f32(-0.75)
        w0 = ((a * (x + one) - 5 * a) * (x + one) + 8 * a) * (x + one) - 4 * a
        w1 = ((a + 2) * x - (a + 3)) * x * x + one
        w2 = ((a + 2) * (one - x) - (a + 3)) * (one - x) * (one - x) + one
        w = np.stack([w0, w1, w2, one - w0 - w1 - w2])
    else:
        s45 = 0.70710678118654752440084436210485
        cs = np.array([[1, 0], [-s45, -s45], [0, 1], [s45, -s45], [-1, 0], [s45, s45], [0, -1], [-s45, s45]])
        t = x + f32(3)
        d = t - np.arange(8, dtype=f32)[:, None]
        y0, near = -t.astype(np.float64) * np.pi * 0.25, np.abs(d) < f32(1e-6)
        y = -np.where(near, one, d).astype(np.float64) * np.pi * 0.25
        w = (cs[:, :1] * np.sin(y0) + cs[:, 1:] * np.cos(y0)) / (y * y)
        w = np.where(near, f32(1e30), w.astype(f32))
        w = w * (one / sum(w[1:], w[0]))
    assert w.dtype == f32
    return w


def kernel_formulas(src, dsize, interpolation):
    """INTER_CUBIC or INTER_LANCZOS4 of a 1-channel image with the two vertical formulas of OpenCV:
    that of its scalar code (rows added first to last, fixed point for u8) and that of its 128-bit
    SIMD code (rows added last to first, in f32 for u8 too); then the SIMD one with the rows added
    first to last (for a depth other than u8 that is the scalar formula again). Not a source of
    expected values: `order_case` uses it to find an image in which the two differ, and to check
    which one cv2 takes for each element.
    https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/resize.cpp#L1354-L1565
    https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/resize.cpp#L1936-L2100"""
    f32, fixed = np.float32, src.dtype == np.uint8

    def table(n, d):
        """The source indices and weights of each output index."""
        f = ((np.arange(d) + 0.5) * (1 / (d / n)) - 0.5).astype(f32)
        s = np.floor(f)
        w = kernel_weights(f - s, interpolation)
        half = len(w) // 2
        ofs = np.clip(s.astype(int) + np.arange(1 - half, half + 1)[:, None], 0, n - 1)
        return ofs, np.rint(w * f32(2048)).astype(np.int32) if fixed else w

    def store(v):
        if src.dtype == f32:
            return v
        info = np.iinfo(src.dtype)
        return np.clip(np.rint(v), info.min, info.max).astype(src.dtype)

    (xofs, alpha), (yofs, beta) = table(src.shape[1], dsize[0]), table(src.shape[0], dsize[1])
    s = src.astype(np.int32 if fixed else f32)
    first_to_last = lambda terms: sum(terms[1:], terms[0])
    h = first_to_last([s[:, x] * a for x, a in zip(xofs, alpha)])
    r, b = [h[y] for y in yofs], [v[:, None] for v in beta]
    products = lambda: [row * w for row, w in zip(r, b)]
    if fixed:
        scalar = np.clip((first_to_last(products()) + (1 << 21)) >> 22, 0, 255).astype(np.uint8)
        r, b = [v.astype(f32) for v in r], [v.astype(f32) * f32(1 / 2048**2) for v in b]
    else:
        scalar = store(first_to_last(products()))
    return scalar, store(first_to_last(products()[::-1])), store(first_to_last(products()))


def seeded_u8(rows, cols, seed):
    """((7*y + 13*x) * 37 + seed * x * (x + y) // 101) % 256: `pattern_u8` for seed 0."""
    y, x = np.meshgrid(np.arange(rows), np.arange(cols), indexing="ij")
    return (((7 * y + 13 * x) * 37 + seed * x * (x + y) // 101) % 256).astype(np.uint8)


def order_case(interpolation, depth, cols, rows, sum_order=False):
    """A cols x rows image into 71 x 3 in which the SIMD and the scalar formula of `kernel_formulas`
    differ on both sides of the end of the whole blocks: 8 elements for u8, u16 and i16, 4 for f32.
    The first seed for which they differ
    - in a whole block (for f32 one from element 64 on, which blocks of 8 would leave out),
    - and in the tail (for the others one below element 68, which blocks of 4 would take in).
    With `sum_order`, the first seed for which the order of the SIMD sum counts in a whole block.
    cv2 must give the SIMD value in the blocks and the scalar one in the tail. INTER_LANCZOS4 has no
    SIMD code for u8, and that for u16 adds the rows first to last: the scalar value everywhere.
    https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/resize.cpp#L3855-L3876
    https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/resize.sse4_1.cpp#L189-L226"""
    end, block_from, tail_to = (68, 64, 71) if depth == "f32" else (64, 0, 68)
    for seed in range(20000):
        src = DEPTHS[depth](seeded_u8(rows, cols, seed))
        scalar, simd, simd_forward = kernel_formulas(src, (71, 3), interpolation)
        differ = simd != (simd_forward if sum_order else scalar)
        if differ[:, block_from:end].any() and (sum_order or differ[:, end:tail_to].any()):
            break
    else:
        raise AssertionError(f"no seed for {depth}")
    dst = resize_ref(src, (71, 3), interpolation)
    blocks = scalar if interpolation == cv2.INTER_LANCZOS4 and depth in ("u8", "u16") else simd
    assert (dst[:, :end] == blocks[:, :end]).all() and (dst[:, end:] == scalar[:, end:]).all()
    where = [[int(y), int(x)] for y, x in np.argwhere(differ)]
    return {"seed": seed, "formulas_differ_at_row_col": where, "dst": tolist(dst)}


def cubic_cases(img8):
    """INTER_CUBIC: small images value by value, the images of `order_case`, `resize_sums` for
    every depth it has, and what it rejects.
    https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/resize.cpp#L1936-L2006"""
    cubic = cv2.INTER_CUBIC
    f32 = DEPTHS["f32"]
    small = {
        "u8_2x3_to_67x3": (pattern_u8(3, 2), (67, 3)),
        "f32_2x3_to_67x3": (f32(pattern_u8(3, 2)), (67, 3)),
        "u8_1x1_to_5x3": (pattern_u8(1, 1) + np.uint8(77), (5, 3)),
        "u8_2x3_to_7x8": (pattern_u8(3, 2), (7, 8)),
        "u8c3_7x5_to_4x3": (pattern_u8(5, 7, 3), (4, 3)),
    }
    out = {key: tolist(resize_ref(src, dsize, cubic)) for key, (src, dsize) in small.items()}
    # u8: at a scale of 2 the weights are exact in 11 bits, so an exact .5 is common; the blocks round
    # it to even, the tail up.
    out["order"] = {
        "u8_142x6": order_case(cubic, "u8", 142, 6),
        "u8_101x5_sum": order_case(cubic, "u8", 101, 5, sum_order=True),
        **{f"{depth}_101x5": order_case(cubic, depth, 101, 5) for depth in ("u16", "i16", "f32")},
    }

    # A scale of 3 has the weights 0, 1, 0, 0. The horizontal sum starts at +0.0 only where a tap
    # falls outside the row (L1950-L1970), here in the last column.
    zero = resize_ref(np.full((9, 9), -0.0, np.float32), (3, 3), cubic)
    assert (zero == 0).all()
    out["f32_9x9_to_3x3_negative_zero_signbit"] = tolist(np.signbit(zero).astype(np.uint8))
    # One NaN and one infinity: 1 where the output is NaN, 2 where it is infinite.
    odd = f32(pattern_u8(9, 12))
    odd[1, 2], odd[7, 9] = np.nan, np.inf
    dst = resize_ref(odd, (7, 5), cubic)
    out["f32_12x9_to_7x5_nan_inf"] = tolist(np.isnan(dst) + np.uint8(2) * np.isinf(dst))

    cases = {**RESIZE_CASES, "72x60_to_90x41": AREA_CASES["72x60_to_90x41"], **CUBIC_CASES}
    out["sums"] = resize_sums(cubic, cases, [d for d in DEPTHS if d not in ("i8", "i32")])
    # A size that does not change is a copy, for every depth; i8 and i32 are rejected otherwise.
    for name, depth in DEPTHS.items():
        src = depth(img8)
        assert (resize_ref(src, (8, 8), cubic) == src).all()
        if name in ("i8", "i32"):
            for d in (4, 5, 11):
                out[f"{name}_8x8_to_{d}x{d}"] = attempt_line(lambda: cv2.resize(src, (d, d), interpolation=cubic))
    return out


def lanczos4_weights():
    """The 8 weights of INTER_LANCZOS4 at some phases x, as f32 bits, read from cv2: an image of 8 x 1
    pixels, all 0 but one, into one pixel at 3 + x, so the output is the weight of that pixel.
    Along y the phase is 0, whose weights are 1 and some below 1e-29: they change no f32, but make
    a weight of -0.0 read as 0.0.

    OpenCV gives a pixel closer than 1e-6 the weight 1e30 before it normalises them. x + 3 is a
    multiple of 2^-22 there, so 4 and 5 of these steps are on the two sides of the limit.
    https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/resize.cpp#L918-L947"""
    step, out = 2.0**-22, []
    for x in (0.0, 4 * step, 5 * step, 0.125, 0.25, 1398101 * step, 0.5, 0.75, 1 - 5 * step, 1 - 4 * step):
        impulses = np.eye(8, dtype=np.float32)[:, None, :]
        fx = 1 / (7 + 2 * x)  # the centre of the only output pixel is at 0.5 / fx - 0.5 = 3 + x
        assert np.float32(0.5 * (1 / fx) - 0.5) == 3 + x
        w = np.stack([resize_ref(p, None, cv2.INTER_LANCZOS4, fx, 1).ravel() for p in impulses]).ravel()
        assert w.tobytes() == (kernel_weights(np.float32([x]), cv2.INTER_LANCZOS4).ravel() + np.float32(0)).tobytes()
        out.append([x, tolist(w.view(np.uint32))])
    return out


def lanczos4_cases(img8):
    """INTER_LANCZOS4: its weights, small images value by value, the images of `order_case`,
    `resize_sums` for every depth it has, and what it rejects.
    https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/resize.cpp#L2009-L2100"""
    lanczos4 = cv2.INTER_LANCZOS4
    f32 = DEPTHS["f32"]
    # Every side of these sources is shorter than the 8 pixels of the kernel.
    small = {
        "u8_2x3_to_67x3": (pattern_u8(3, 2), (67, 3)),
        "f32_2x3_to_67x3": (f32(pattern_u8(3, 2)), (67, 3)),
        "u8_1x1_to_5x3": (pattern_u8(1, 1) + np.uint8(77), (5, 3)),
        "u8c3_7x5_to_4x3": (pattern_u8(5, 7, 3), (4, 3)),
    }
    out = {key: tolist(resize_ref(src, dsize, lanczos4)) for key, (src, dsize) in small.items()}
    out["weights"] = lanczos4_weights()
    out["order"] = {
        "u8_142x9": order_case(lanczos4, "u8", 142, 9),
        **{f"{depth}_142x6": order_case(lanczos4, depth, 142, 6) for depth in ("u16", "i16", "f32")},
    }
    # One NaN and one infinity at a scale of 3, whose weights are 1 for one pixel and below 1e-29 for
    # the others: 1 where the output is NaN, 2 where it is infinite.
    odd = f32(pattern_u8(27, 36))
    odd[4, 7], odd[22, 31] = np.nan, np.inf
    dst = resize_ref(odd, (12, 9), lanczos4)
    out["f32_36x27_to_12x9_nan_inf"] = tolist(np.isnan(dst) + np.uint8(2) * np.isinf(dst))

    shared = {name: AREA_CASES[name] for name in ("72x60_to_24x12", "72x60_to_90x41")}
    cases = {**RESIZE_CASES, **shared, **LANCZOS4_CASES}
    out["sums"] = resize_sums(lanczos4, cases, [d for d in DEPTHS if d not in ("i8", "i32")])
    # A size that does not change is a copy, for every depth; i8 and i32 are rejected otherwise.
    for name, depth in DEPTHS.items():
        src = depth(img8)
        assert (resize_ref(src, (8, 8), lanczos4) == src).all()
        if name in ("i8", "i32"):
            for d in (4, 5, 11):
                out[f"{name}_8x8_to_{d}x{d}"] = attempt_line(lambda: cv2.resize(src, (d, d), interpolation=lanczos4))
    return out


def step_map(rows, cols, a, b, n, step):
    """((x*a + y*b) % n - n // 2) / step: a map with coordinates in multiples of 1/step."""
    y, x = np.meshgrid(np.arange(rows), np.arange(cols), indexing="ij")
    return (((x * a + y * b) % n - n // 2) / step).astype(np.float32)


def prefilled(shape, depth):
    """A dst with content: (5*i + 11) % 251 + 1 for the i-th value, never 0."""
    return ((np.arange(np.prod(shape)) * 5 + 11) % 251 + 1).astype(depth).reshape(shape)


def kept_dst(run, src, size):
    """`run(src, dst, border)` with a prefilled dst of the right size and type, which cv2 writes in
    place: [checksum, number of pixels left as they were] with BORDER_TRANSPARENT (f32 values as
    their bits). Every other border overwrites the whole dst."""
    shape = size + src.shape[2:]
    before = prefilled(shape, src.dtype)
    dst = before.copy()
    out = run(src, dst, cv2.BORDER_TRANSPARENT)
    assert np.shares_memory(out, dst) and (out == dst).all()
    zeros = run(src, np.zeros(shape, src.dtype), cv2.BORDER_TRANSPARENT)
    ones = run(src, np.ones(shape, src.dtype), cv2.BORDER_TRANSPARENT)
    skipped = (zeros != ones).reshape(*size, -1)
    assert (skipped.all(axis=2) == skipped.any(axis=2)).all()
    assert (out.reshape(*size, -1)[skipped] == before.reshape(*size, -1)[skipped]).all()
    for border in (cv2.BORDER_CONSTANT, cv2.BORDER_REPLICATE, cv2.BORDER_REFLECT, cv2.BORDER_WRAP, cv2.BORDER_REFLECT_101):
        dst = before.copy()
        out_b = run(src, dst, border)
        assert np.shares_memory(out_b, dst)
        assert (out_b == run(src, None, border)).all()
    return [checksum(out.view(np.uint32) if out.dtype == np.float32 else out), int(skipped.any(axis=2).sum())]


def wrong_dst(run, src, size):
    """The shape `run` returns for a dst of another size, channel count or depth: a new matrix with
    the pixels of a call without a dst; the dst passed in is not written."""
    shapes = {}
    for name, dst in (
        ("5x5", prefilled((5, 5), np.uint8)),
        ("transposed_size", prefilled(size[::-1], np.uint8)),
        ("3_channels", prefilled((*size, 3), np.uint8)),
        ("f32", prefilled(size, np.float32)),
    ):
        before = dst.copy()
        out = run(src, dst, cv2.BORDER_CONSTANT)
        assert not np.shares_memory(out, dst) and (dst == before).all()
        assert (out == run(src, None, cv2.BORDER_CONSTANT)).all()
        shapes[name] = [*out.shape, str(out.dtype)]
    return shapes


def main() -> None:
    results = {}

    img8 = pattern_u8(8, 8)
    img8c3 = pattern_u8(6, 7, 3)
    img32 = img8.astype(np.float32)
    img5 = pattern_u8(5, 5)

    # --- resize
    r = {"src_u8": tolist(img8), "src_u8_5x5": tolist(img5), "src_u8c3": tolist(img8c3)}
    r["u8_8x8_to_5x5_linear"] = tolist(cv2.resize(img8, (5, 5), interpolation=cv2.INTER_LINEAR))
    r["u8_8x8_to_4x4_linear_is_area"] = tolist(cv2.resize(img8, (4, 4), interpolation=cv2.INTER_LINEAR))
    r["u8_8x8_to_11x13_linear"] = tolist(cv2.resize(img8, (11, 13), interpolation=cv2.INTER_LINEAR))
    r["u8_5x5_to_7x7_linear"] = tolist(cv2.resize(img5, (7, 7), interpolation=cv2.INTER_LINEAR))
    r["u8_5x5_to_3x3_linear"] = tolist(cv2.resize(img5, (3, 3), interpolation=cv2.INTER_LINEAR))
    r["u8c3_to_4x3_linear"] = tolist(cv2.resize(img8c3, (4, 3), interpolation=cv2.INTER_LINEAR))
    r["f32_8x8_to_5x5_linear"] = tolist(cv2.resize(img32, (5, 5), interpolation=cv2.INTER_LINEAR))
    r["f32_5x5_to_7x7_linear"] = tolist(cv2.resize(img5.astype(np.float32), (7, 7), interpolation=cv2.INTER_LINEAR))
    r["f32_8x8_to_4x4_linear_is_area"] = tolist(cv2.resize(img32, (4, 4), interpolation=cv2.INTER_LINEAR))
    r["u8_8x8_to_5x5_linear_exact"] = tolist(cv2.resize(img8, (5, 5), interpolation=cv2.INTER_LINEAR_EXACT))
    r["u8_8x8_to_5x5_nearest"] = tolist(cv2.resize(img8, (5, 5), interpolation=cv2.INTER_NEAREST))
    r["u8_8x8_to_5x5_nearest_exact"] = tolist(resize_ref(img8, (5, 5), cv2.INTER_NEAREST_EXACT))
    r["u8_8x8_to_5x5_area"] = tolist(resize_ref(img8, (5, 5), cv2.INTER_AREA))
    r["u8_8x8_to_5x5_cubic"] = tolist(resize_ref(img8, (5, 5), cv2.INTER_CUBIC))
    r["u8_8x8_to_5x5_lanczos4"] = tolist(resize_ref(img8, (5, 5), cv2.INTER_LANCZOS4))
    r["u8_fx0.5_fy0.5"] = tolist(cv2.resize(img8, None, fx=0.5, fy=0.5))
    r["u8_fx0.6_fy0.6_dsize"] = list(cv2.resize(img8, None, fx=0.6, fy=0.6).shape)
    r["u8_8x8_to_8x8_identity"] = tolist(cv2.resize(img8, (8, 8)))
    r["u8_to_0x0"] = attempt(lambda: cv2.resize(img8, (0, 0)))
    # fx/fy: the size is saturate_cast<int>(src * f) (half to even) and the sampling uses 1/f
    r["u8_fx0.6_fy0.6"] = tolist(cv2.resize(img8, None, fx=0.6, fy=0.6))
    r["u8_fx0.3125_fy0.4375"] = tolist(cv2.resize(img8, None, fx=0.3125, fy=0.4375))  # 2.5 -> 2, 3.5 -> 4
    r["u8_fx0.3125_fy0.4375_dsize"] = list(cv2.resize(img8, None, fx=0.3125, fy=0.4375).shape)
    r["u8_5x5_fx0.5_fy0.5"] = tolist(cv2.resize(img5, None, fx=0.5, fy=0.5))  # 2.5 -> 2, exact 2x: INTER_AREA
    r["u8_fx1.75_fy1.25_nearest"] = tolist(cv2.resize(img8, None, fx=1.75, fy=1.25, interpolation=cv2.INTER_NEAREST))
    r["u8_dsize_with_fx_ignored"] = tolist(cv2.resize(img8, (5, 5), fx=3.0, fy=3.0))
    r["u8_fx0_dsize0"] = attempt(lambda: cv2.resize(img8, None, fx=0.0, fy=0.5))
    r["u8_8x8_to_11x13_nearest"] = tolist(cv2.resize(img8, (11, 13), interpolation=cv2.INTER_NEAREST))
    img16s = img8.astype(np.int16) * 129 - 16000
    img16u = img8.astype(np.uint16) * 257
    r["src_i16"] = tolist(img16s)
    r["src_u16"] = tolist(img16u)
    r["i16_8x8_to_5x5_linear"] = tolist(cv2.resize(img16s, (5, 5), interpolation=cv2.INTER_LINEAR))
    r["u16_8x8_to_5x5_linear"] = tolist(cv2.resize(img16u, (5, 5), interpolation=cv2.INTER_LINEAR))
    r["f64_8x8_to_5x5_linear"] = tolist(cv2.resize(img8.astype(np.float64), (5, 5), interpolation=cv2.INTER_LINEAR))
    # depths without an INTER_LINEAR entry in hal::resize (8S, 32S); nearest works for them
    r["i8_linear"] = attempt(lambda: cv2.resize(img8.astype(np.int8), (5, 5), interpolation=cv2.INTER_LINEAR))
    r["i32_linear"] = attempt(lambda: cv2.resize(img8.astype(np.int32), (5, 5), interpolation=cv2.INTER_LINEAR))
    r["i8_nearest"] = attempt(lambda: cv2.resize((img8.astype(np.int16) - 128).astype(np.int8), (5, 5), interpolation=cv2.INTER_NEAREST))
    r["i32_nearest"] = attempt(lambda: cv2.resize(img8.astype(np.int32) * 1000, (5, 5), interpolation=cv2.INTER_NEAREST))
    # the exact 2x INTER_AREA switch: partial windows (7 * 0.5 = 3.5 -> 4), 2 channels (no
    # (sum + 2) >> 2 fast mode: saturate_cast of sum * 0.25f), and a signed depth
    img7 = pattern_u8(7, 7)
    r["src_u8_7x7"] = tolist(img7)
    r["u8_7x7_fx0.5_fy0.5"] = tolist(cv2.resize(img7, None, fx=0.5, fy=0.5))
    r["u8c2_8x8_to_4x4_linear_is_area"] = tolist(cv2.resize(pattern_u8(8, 8, 2), (4, 4), interpolation=cv2.INTER_LINEAR))
    r["i16_8x8_to_4x4_linear_is_area"] = tolist(cv2.resize(img16s, (4, 4), interpolation=cv2.INTER_LINEAR))
    r["i8_8x8_to_4x4_linear"] = attempt(lambda: cv2.resize(img8.astype(np.int8), (4, 4), interpolation=cv2.INTER_LINEAR))
    r["u8_fx0.0625_fy1_empty"] = attempt(lambda: cv2.resize(img8, None, fx=0.0625, fy=1.0))  # 0.5 -> 0
    r["u8_fy_negative"] = attempt(lambda: cv2.resize(img8, None, fx=0.5, fy=-1.0))
    r["u8_fx_nan"] = attempt(lambda: cv2.resize(img8, None, fx=float("nan"), fy=0.5))
    r["u8_fx_inf"] = attempt(lambda: cv2.resize(img8, None, fx=float("inf"), fy=1.0))
    r["u8_empty_src"] = attempt(lambda: cv2.resize(np.zeros((0, 0), np.uint8), (4, 4)))
    r["u8_dsize5x0_fx0.5_fy0.5"] = tolist(cv2.resize(img8, (5, 0), fx=0.5, fy=0.5))
    # f32 exact 2x: ResizeAreaFastVec_SIMD_32f sums (a + b) + (c + d) on whole 4-lane chunks
    # (cn 1: dx < w / 4 * 4; cn 4: every column), the scalar tail ((a + b) + c) + d.
    # Values pattern / 7 are not exact in f32, so the two orders differ on some pixels.
    f32_div7_c1 = pattern_u8(8, 18).astype(np.float32) / np.float32(7)
    f32_div7_c4 = pattern_u8(6, 10, 4).astype(np.float32) / np.float32(7)
    r["f32_div7_8x18_to_9x4_is_area"] = tolist(cv2.resize(f32_div7_c1, (9, 4), interpolation=cv2.INTER_LINEAR))
    r["f32c4_div7_6x10_to_5x3_is_area"] = tolist(cv2.resize(f32_div7_c4, (5, 3), interpolation=cv2.INTER_LINEAR))
    results["resize"] = r
    results["resize_nearest_exact"] = nearest_exact_cases(img8)
    results["resize_area"] = area_cases(img8)
    results["resize_cubic"] = cubic_cases(img8)
    results["resize_lanczos4"] = lanczos4_cases(img8)

    # --- remap
    rm = {"src_u8": tolist(img8)}
    ys, xs = np.mgrid[0:8, 0:8].astype(np.float32)
    mapx_half = xs + 0.5
    mapy_half = ys + 0.5
    mapx_frac = xs * 0.9 + 0.3
    mapy_frac = ys * 0.8 + 0.1
    mapx_out = xs - 2.0
    mapy_out = ys + 2.0
    for border_name, border in (("constant", cv2.BORDER_CONSTANT), ("replicate", cv2.BORDER_REPLICATE), ("reflect101", cv2.BORDER_REFLECT_101)):
        rm[f"u8_nearest_half_{border_name}"] = tolist(cv2.remap(img8, mapx_half, mapy_half, cv2.INTER_NEAREST, borderMode=border, borderValue=9))
        rm[f"u8_linear_frac_{border_name}"] = tolist(cv2.remap(img8, mapx_frac, mapy_frac, cv2.INTER_LINEAR, borderMode=border, borderValue=9))
        rm[f"u8_linear_out_{border_name}"] = tolist(cv2.remap(img8, mapx_out, mapy_out, cv2.INTER_LINEAR, borderMode=border, borderValue=9))
        rm[f"u8_nearest_out_{border_name}"] = tolist(cv2.remap(img8, mapx_out, mapy_out, cv2.INTER_NEAREST, borderMode=border, borderValue=9))
    rm["u8_linear_half_constant"] = tolist(cv2.remap(img8, mapx_half, mapy_half, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=9))
    rm["f32_linear_frac_constant"] = tolist(cv2.remap(img32, mapx_frac, mapy_frac, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=9))
    rm["f32_nearest_half_constant"] = tolist(cv2.remap(img32, mapx_half, mapy_half, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=9))
    rm["u8_linear_frac_reflect"] = tolist(cv2.remap(img8, mapx_out, mapy_out, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT, borderValue=9))
    rm["u8_linear_frac_wrap"] = tolist(cv2.remap(img8, mapx_out, mapy_out, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP, borderValue=9))
    rm["u8_linear_transparent"] = tolist(cv2.remap(img8, mapx_out, mapy_out, cv2.INTER_LINEAR, borderMode=cv2.BORDER_TRANSPARENT, borderValue=9))
    rm["u8_cubic_frac_constant"] = tolist(cv2.remap(img8, mapx_frac, mapy_frac, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=9))
    rm["u8_linear_frac_map_32fc2"] = tolist(cv2.remap(img8, np.dstack([mapx_frac, mapy_frac]), None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=9))
    rm["u8_linear_smaller_maps_5x5"] = tolist(cv2.remap(img8, mapx_frac[:5, :5].copy(), mapy_frac[:5, :5].copy(), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=9))
    # 1/32-pixel quantisation of the fractional part: map 1.015 (-> 1 + 0/32) vs 1.016 (-> 1 + 1/32)
    quant_x = np.array([[1.015, 1.016, 1.03125, 1.046, 1.047, 2.5]], np.float32)
    quant_y = np.zeros_like(quant_x)
    rm["u8_linear_quant_map_x"] = tolist(quant_x)
    rm["u8_linear_quant"] = tolist(cv2.remap(img8, quant_x, quant_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=9))
    rm["u8_nearest_quant"] = tolist(cv2.remap(img8, quant_x, quant_y, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=9))
    # BORDER_TRANSPARENT into a zero-filled dst (purecv returns a fresh T::default() matrix).
    # The map crosses the source on both sides; points on the last row/column are computed
    # with renormalised weights, points outside [0, w-1] x [0, h-1] are left untouched.
    lin = np.linspace(-1.5, 8.5, 8, dtype=np.float32)
    mapx_tr = np.tile(lin, (8, 1))
    mapy_tr = mapx_tr.T.copy()
    rm["transparent_map_x"] = tolist(mapx_tr)
    for interp_name, interp in (("linear", cv2.INTER_LINEAR), ("nearest", cv2.INTER_NEAREST)):
        dst0 = np.zeros((8, 8), np.uint8)
        rm[f"u8_{interp_name}_transparent_dst_zeros"] = tolist(cv2.remap(img8, mapx_tr, mapy_tr, interp, dst=dst0, borderMode=cv2.BORDER_TRANSPARENT, borderValue=9))
    dst0 = np.zeros((8, 8), np.float32)
    rm["f32_linear_transparent_dst_zeros"] = tolist(cv2.remap(img8.astype(np.float32) / 3, mapx_tr, mapy_tr, cv2.INTER_LINEAR, dst=dst0, borderMode=cv2.BORDER_TRANSPARENT, borderValue=9))
    dst0 = np.zeros((6, 7, 3), np.uint8)
    rm["u8c3_linear_transparent_dst_zeros"] = tolist(cv2.remap(img8c3, mapx_tr[:6, :7].copy(), mapy_tr[:6, :7].copy(), cv2.INTER_LINEAR, dst=dst0, borderMode=cv2.BORDER_TRANSPARENT, borderValue=9))
    # other depths, linear: 16U/16S/32F/64F blend with float weights from the 1/32 table
    img16s = img8.astype(np.int16) * 129 - 16000
    img16u = img8.astype(np.uint16) * 257
    rm["src_i16"] = tolist(img16s)
    rm["src_u16"] = tolist(img16u)
    rm["u16_linear_frac_constant"] = tolist(cv2.remap(img16u, mapx_frac, mapy_frac, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=9))
    rm["i16_linear_frac_constant"] = tolist(cv2.remap(img16s, mapx_frac, mapy_frac, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=-9))
    rm["i16_linear_out_replicate"] = tolist(cv2.remap(img16s, mapx_out, mapy_out, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))
    rm["f64_linear_frac_constant"] = tolist(cv2.remap(img8.astype(np.float64) / 3, mapx_frac, mapy_frac, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=9))
    # depths without an INTER_LINEAR entry in remap's linear_tab (8S, 32S)
    rm["i8_linear"] = attempt(lambda: cv2.remap(img8.astype(np.int8), mapx_frac, mapy_frac, cv2.INTER_LINEAR))
    rm["i32_linear"] = attempt(lambda: cv2.remap(img8.astype(np.int32), mapx_frac, mapy_frac, cv2.INTER_LINEAR))
    # remap asserts every side < SHRT_MAX (the fixed-point coordinates are 16-bit) and a non-empty map
    one = np.zeros((1, 1), np.float32)
    rm["u8_src_cols_32766"] = attempt(lambda: cv2.remap(np.zeros((1, 32766), np.uint8), one, one, cv2.INTER_LINEAR))
    rm["u8_src_cols_32767"] = attempt(lambda: cv2.remap(np.zeros((1, 32767), np.uint8), one, one, cv2.INTER_LINEAR))
    rm["u8_map_cols_32767"] = attempt(lambda: cv2.remap(img8, np.zeros((1, 32767), np.float32), np.zeros((1, 32767), np.float32), cv2.INTER_NEAREST))
    rm["u8_empty_map"] = attempt(lambda: cv2.remap(img8, np.zeros((0, 0), np.float32), np.zeros((0, 0), np.float32), cv2.INTER_NEAREST))
    # nearest: saturate_cast<short>(cvRound(x)). NaN, +-inf and 1e10 do not fit an int and become
    # INT_MIN, then -32768; 40000 fits and becomes 32767. Every source pixel is different. The
    # first 8 columns take OpenCV's vector loop, the last ones its scalar tail.
    distinct = np.arange(10, 30, dtype=np.uint8).reshape(4, 5)
    far = [np.nan, np.inf, -np.inf, 1e10, -1e10, 40000.0, -40000.0, 0.5, 1.5, 2.5, 3.5, -0.5, -1.5]
    far_map = np.array([far], np.float32)
    ones = np.ones_like(far_map)
    # With a wrapped border 40000 reads column 32767 % 5 and row 32767 % 4, not 40000 % n.
    for border_name, border in (("constant", cv2.BORDER_CONSTANT), ("replicate", cv2.BORDER_REPLICATE), ("wrap", cv2.BORDER_WRAP)):
        rm[f"u8_nearest_far_x_{border_name}"] = tolist(cv2.remap(distinct, far_map, ones, cv2.INTER_NEAREST, borderMode=border, borderValue=99))
        rm[f"u8_nearest_far_y_{border_name}"] = tolist(cv2.remap(distinct, ones, far_map, cv2.INTER_NEAREST, borderMode=border, borderValue=99))
    # CV_32FC2 map without a second map. Linear: the far map has 16 columns, so every value goes
    # through OpenCV's 8-lane loop; as a column (one point per row) every value takes the scalar
    # tail, and both give the same pixels. Nearest converts the map with convertTo(CV_16S), which
    # sees the continuous column as one row: there the column only checks the other map shape.
    rm["u8_nearest_half_constant_map_32fc2"] = tolist(cv2.remap(img8, np.dstack([mapx_half, mapy_half]), None, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=9))
    rm["u8_linear_half_constant_map_32fc2"] = tolist(cv2.remap(img8, np.dstack([mapx_half, mapy_half]), None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=9))
    rm["f32_linear_frac_constant_map_32fc2"] = tolist(cv2.remap(img32, np.dstack([mapx_frac, mapy_frac]), None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=9))
    far16 = np.array([far + [2.25, 0.75, 1e30]], np.float32)
    ones16 = np.ones_like(far16)
    for interp_name, interp in (("linear", cv2.INTER_LINEAR), ("nearest", cv2.INTER_NEAREST)):
        for border_name, border in (("constant", cv2.BORDER_CONSTANT), ("replicate", cv2.BORDER_REPLICATE), ("wrap", cv2.BORDER_WRAP)):
            for axis, (mx, my) in (("x", (far16, ones16)), ("y", (ones16, far16))):
                fc2 = np.dstack([mx, my])
                out = cv2.remap(distinct, fc2, None, interp, borderMode=border, borderValue=99)
                rm[f"u8_{interp_name}_far16_{axis}_{border_name}_map_32fc2"] = tolist(out)
                column = cv2.remap(distinct, fc2.reshape(16, 1, 2), None, interp, borderMode=border, borderValue=99)
                assert (column.ravel() == out.ravel()).all()
    # a CV_32FC2 map gives the pixels of the two planar maps for every depth, border and channel
    # count: random and half-pixel maps, then every pair of far, NaN and infinite coordinates as
    # 16 rows of 16 points and as one column (the scalar tails of both planar loops)
    rng = np.random.default_rng(293)
    rx, ry = (rng.uniform(-6, 14, (20, 23)).astype(np.float32) for _ in range(2))
    ties = rng.integers(-12, 28, (2, 20, 23)).astype(np.float32) / 2
    far_x, far_y = np.meshgrid(far16[0], far16[0])
    differing = 0
    for mx, my in ((rx, ry), (ties[0], ties[1]), (far_x, far_y), (far_x.reshape(256, 1), far_y.reshape(256, 1))):
        for cn in (1, 3):
            for depth in (np.uint8, np.uint16, np.int16, np.float32, np.float64):
                src = pattern_u8(8, 9, cn).astype(depth)
                for interp in (cv2.INTER_NEAREST, cv2.INTER_LINEAR):
                    for border in (cv2.BORDER_CONSTANT, cv2.BORDER_REPLICATE, cv2.BORDER_REFLECT, cv2.BORDER_WRAP, cv2.BORDER_REFLECT_101, cv2.BORDER_TRANSPARENT):
                        outs = []
                        for maps in ((mx, my), (np.dstack([mx, my]), None)):
                            dst0 = np.full((*mx.shape, cn)[: src.ndim], 77, depth)
                            outs.append(cv2.remap(src, *maps, interp, dst=dst0, borderMode=border, borderValue=(9, 8, 7, 6)))
                        differing += int((outs[0] != outs[1]).sum())
    rm["map_32fc2_vs_planar_differing_values"] = differing
    # map formats that remap rejects
    fc2 = np.dstack([mapx_frac, mapy_frac])
    rm["map_32fc1_alone"] = attempt_line(lambda: cv2.remap(img8, mapx_frac, None, cv2.INTER_LINEAR))
    rm["map_32fc3_alone"] = attempt_line(lambda: cv2.remap(img8, np.dstack([mapx_frac, mapy_frac, mapy_frac]), None, cv2.INTER_LINEAR))
    rm["map_32fc2_and_32fc1"] = attempt_line(lambda: cv2.remap(img8, fc2, mapy_frac, cv2.INTER_LINEAR))
    rm["map_32fc2_twice"] = attempt_line(lambda: cv2.remap(img8, fc2, fc2, cv2.INTER_LINEAR))
    rm["map_32fc1_sizes_differ"] = attempt_line(lambda: cv2.remap(img8, mapx_frac, mapy_frac[:7], cv2.INTER_LINEAR))
    # WARP_INVERSE_MAP and WARP_FILL_OUTLIERS stay in remap's `interpolation`, which is then unknown
    for flag_name, flag in (("inverse_map", cv2.WARP_INVERSE_MAP), ("fill_outliers", cv2.WARP_FILL_OUTLIERS)):
        for interp_name, interp in (("linear", cv2.INTER_LINEAR), ("nearest", cv2.INTER_NEAREST)):
            rm[f"{interp_name}_{flag_name}"] = attempt_line(lambda interp=interp, flag=flag: cv2.remap(img8, mapx_frac, mapy_frac, interp | flag))
    # WARP_RELATIVE_MAP: dst(x, y) = src(x + mapx, y + mapy). The map value is rounded (or
    # quantised) and saturated to 16 bits first, then the dst position is added.
    rel = cv2.WARP_RELATIVE_MAP
    all_borders = (("constant", cv2.BORDER_CONSTANT), ("replicate", cv2.BORDER_REPLICATE), ("reflect", cv2.BORDER_REFLECT), ("wrap", cv2.BORDER_WRAP), ("reflect101", cv2.BORDER_REFLECT_101), ("transparent", cv2.BORDER_TRANSPARENT))
    both_interps = (("nearest", cv2.INTER_NEAREST), ("linear", cv2.INTER_LINEAR))

    def positions(m):
        """The absolute maps (x + mapx, y + mapy) of a relative pair."""
        y, x = np.indices(m[0].shape).astype(np.float32)
        return x + m[0], y + m[1]

    def remap_zeros(src, maps, interp, border):
        """Both map formats, which must agree, into a dst of zeros."""
        shape = maps[0].shape + src.shape[2:]
        planar = cv2.remap(src, *maps, interp, dst=np.zeros(shape, src.dtype), borderMode=border, borderValue=(9, 8, 7, 6))
        fc2 = cv2.remap(src, np.dstack(maps), None, interp, dst=np.zeros(shape, src.dtype), borderMode=border, borderValue=(9, 8, 7, 6))
        assert (planar == fc2).all()
        return planar

    # a 10x12 dst from an 8x9 source, coordinates in 1/2 pixel: nearest rounds the map value half
    # to even before the position is added, so it differs from the absolute map at odd positions
    src8x9 = pattern_u8(8, 9)
    half_maps = (step_map(10, 12, 3, 5, 17, 2), step_map(10, 12, 5, 3, 13, 2))
    for interp_name, interp in both_interps:
        relative = remap_zeros(src8x9, half_maps, interp | rel, cv2.BORDER_REPLICATE)
        absolute = remap_zeros(src8x9, positions(half_maps), interp, cv2.BORDER_REPLICATE)
        rm[f"u8_{interp_name}_half_replicate_relative"] = tolist(relative)
        rm[f"u8_{interp_name}_half_replicate_relative_as_absolute"] = tolist(absolute)
        rm[f"u8_{interp_name}_half_relative_vs_absolute_differing"] = int((relative != absolute).sum())
    # a 140x150 dst from a 130x100 source, coordinates in 1/32 pixel: more than one of the 128x128
    # blocks of RemapInvoker in both directions
    big_maps = (step_map(140, 150, 37, 11, 257, 32), step_map(140, 150, 101, 5, 263, 32))
    sums = {}
    for interp_name, interp in both_interps:
        for border_name, border in all_borders:
            for cn in (1, 3):
                for depth_name, depth in (("u8", np.uint8), ("f32", np.float32)):
                    src = pattern_u8(130, 100, cn).astype(depth)
                    relative = remap_zeros(src, big_maps, interp | rel, border)
                    absolute = remap_zeros(src, positions(big_maps), interp, border)
                    sums[f"{interp_name}_{border_name}_{depth_name}c{cn}"] = [checksum(relative), int((relative != absolute).sum())]
    rm["relative_140x150_checksum_and_values_differing_from_absolute"] = sums
    # far, NaN and infinite values: 40000 saturates to 32767, then the position is added without
    # saturating (column 32767 + x)
    far_rows, zero_rows = np.repeat(far16, 2, axis=0), np.zeros((2, 16), np.float32)
    for interp_name, interp in both_interps:
        for border_name, border in (("wrap", cv2.BORDER_WRAP), ("reflect101", cv2.BORDER_REFLECT_101)):
            for axis, maps in (("x", (far_rows, zero_rows)), ("y", (zero_rows, far_rows))):
                rm[f"u8_{interp_name}_far16_{axis}_{border_name}_relative"] = tolist(remap_zeros(distinct, maps, interp | rel, border))
        rm[f"{interp_name}_relative_inverse_map"] = attempt_line(lambda interp=interp: cv2.remap(img8, mapx_frac, mapy_frac, interp | rel | cv2.WARP_INVERSE_MAP))
    # a dst passed in: an 11x12 dst from an 8x9 source; the maps are exact in f32 and cross every side
    y, x = np.indices((11, 12)).astype(np.float32)
    into_maps = (1.25 * x + 0.125 * y - 2, 0.0625 * x + 0.875 * y - 1.5)
    for interp_name, interp in both_interps:

        def run_remap(src, dst, border, interp=interp):
            return cv2.remap(src, *into_maps, interp, dst=dst, borderMode=border, borderValue=(9, 8, 7, 6))

        for cn in (1, 3):
            for depth_name, depth in (("u8", np.uint8), ("f32", np.float32)):
                src = pattern_u8(8, 9, cn).astype(depth)
                rm[f"{depth_name}c{cn}_{interp_name}_prefilled_dst_checksum_and_kept"] = kept_dst(run_remap, src, (11, 12))
        rm[f"u8_{interp_name}_wrong_dst_shapes"] = wrong_dst(run_remap, src8x9, (11, 12))
    results["remap"] = rm

    # --- warpPerspective
    wp = {"src_u8": tolist(img8)}
    ident = np.eye(3, dtype=np.float64)
    shift = np.array([[1, 0, 0.5], [0, 1, 0.25], [0, 0, 1]], np.float64)
    persp = np.array([[1.1, 0.1, -0.5], [0.05, 0.9, 0.3], [0.02, 0.01, 1.0]], np.float64)
    persp_inv_w0 = np.array([[1, 0, 0], [0, 1, 0], [0.5, 0, 0]], np.float64)  # w == 0 on a column
    wp["persp_m"] = tolist(persp)
    for name, M in (("identity", ident), ("shift", shift), ("persp", persp)):
        for border_name, border in (("constant", cv2.BORDER_CONSTANT), ("replicate", cv2.BORDER_REPLICATE)):
            wp[f"u8_{name}_linear_{border_name}"] = tolist(cv2.warpPerspective(img8, M, (8, 8), flags=cv2.INTER_LINEAR, borderMode=border, borderValue=9))
            wp[f"u8_{name}_nearest_{border_name}"] = tolist(cv2.warpPerspective(img8, M, (8, 8), flags=cv2.INTER_NEAREST, borderMode=border, borderValue=9))
    wp["u8_persp_linear_dsize_6x5"] = tolist(cv2.warpPerspective(img8, persp, (6, 5), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=9))
    wp["f32_persp_linear_constant"] = tolist(cv2.warpPerspective(img32, persp, (8, 8), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=9))
    wp["u8_persp_linear_inverse_map"] = tolist(cv2.warpPerspective(img8, persp, (8, 8), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT, borderValue=9))
    wp["u8_w0_linear_constant"] = tolist(cv2.warpPerspective(img8, persp_inv_w0, (8, 8), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT, borderValue=9))
    wp["u8_singular_m"] = attempt(lambda: cv2.warpPerspective(img8, np.zeros((3, 3)), (8, 8)))
    wp["u8_shift_cubic_constant"] = tolist(cv2.warpPerspective(img8, shift, (8, 8), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=9))
    wp["u8_singular_m_replicate"] = attempt(lambda: cv2.warpPerspective(img8, np.zeros((3, 3)), (8, 8), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))
    wp["u8_singular_m_constant_9"] = attempt(lambda: cv2.warpPerspective(img8, np.ones((3, 3)), (8, 8), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=9))
    # BORDER_TRANSPARENT into a zero-filled dst; the zoom maps part of dst outside the source
    zoom = np.array([[0.8, 0.0, 1.5], [0.0, 0.8, -0.5], [0.0, 0.0, 1.0]], np.float64)
    wp["zoom_m"] = tolist(zoom)
    for interp_name, interp in (("linear", cv2.INTER_LINEAR), ("nearest", cv2.INTER_NEAREST)):
        dst0 = np.zeros((8, 8), np.uint8)
        wp[f"u8_zoom_{interp_name}_transparent_dst_zeros"] = tolist(cv2.warpPerspective(img8, zoom, (8, 8), dst=dst0, flags=interp, borderMode=cv2.BORDER_TRANSPARENT, borderValue=9))
        dst0 = np.zeros((8, 8), np.uint8)
        wp[f"u8_persp_{interp_name}_transparent_dst_zeros"] = tolist(cv2.warpPerspective(img8, persp, (8, 8), dst=dst0, flags=interp, borderMode=cv2.BORDER_TRANSPARENT, borderValue=9))
    wp["i8_linear"] = attempt(lambda: cv2.warpPerspective(img8.astype(np.int8), persp, (8, 8), flags=cv2.INTER_LINEAR))
    wp["i32_linear"] = attempt(lambda: cv2.warpPerspective(img8.astype(np.int32), persp, (8, 8), flags=cv2.INTER_LINEAR))
    wp["i16_persp_linear_constant"] = tolist(cv2.warpPerspective(img8.astype(np.int16) * 129 - 16000, persp, (8, 8), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=-9))
    # the source side limit comes from the inner remap; dst is warped in blocks of at most 1024 columns
    wp["u8_src_cols_32767"] = attempt(lambda: cv2.warpPerspective(np.zeros((1, 32767), np.uint8), ident, (1, 1), flags=cv2.INTER_LINEAR))
    wp["u8_dsize_40000x1_sum"] = attempt(lambda: int(cv2.warpPerspective(np.full((1, 1), 7, np.uint8), ident, (40000, 1), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).sum()))
    wp["u8_empty_src"] = attempt(lambda: cv2.warpPerspective(np.zeros((0, 0), np.uint8), ident, (2, 2), flags=cv2.INTER_NEAREST))
    # M = s * I with an extreme s: invert() takes the closed form for 3x3 and does not
    # rescale, so the determinant s^3 overflows to inf (1e200) or underflows to 0 (1e-200).
    # The source is img5 rotated by 180 degrees, so that src(0, 0) is not 0.
    img5_rot = img5[::-1, ::-1].copy()
    wp["src_u8_5x5_rot180"] = tolist(img5_rot)
    for s_name, s in (("1e200", 1e200), ("1e-200", 1e-200)):
        M = np.eye(3, dtype=np.float64) * s
        wp[f"scaled_identity_{s_name}_invert_lu"] = attempt(lambda M=M: cv2.invert(M, flags=cv2.DECOMP_LU)[1])
        for interp_name, interp in (("linear", cv2.INTER_LINEAR), ("nearest", cv2.INTER_NEAREST)):
            wp[f"u8_5x5_scaled_identity_{s_name}_{interp_name}_constant"] = attempt(lambda M=M, interp=interp: cv2.warpPerspective(img5_rot, M, (5, 5), flags=interp, borderMode=cv2.BORDER_CONSTANT, borderValue=9))
    # nearest at and next to a tie: the coordinate is rounded from double, so 0.5 +- 1e-9 (a tie
    # once narrowed to float) is not a tie. Every source pixel is different.
    row5 = np.array([[1, 2, 3, 4, 5]], np.uint8)
    for s_name, s in (("0.5", 0.5), ("0.5_plus_1e-9", 0.5 + 1e-9), ("0.5_minus_1e-9", 0.5 - 1e-9)):
        sx = np.array([[1, 0, s], [0, 1, 0], [0, 0, 1]], np.float64)
        sy = np.array([[1, 0, 0], [0, 1, s], [0, 0, 1]], np.float64)
        for border_name, border in (("constant", cv2.BORDER_CONSTANT), ("replicate", cv2.BORDER_REPLICATE)):
            wp[f"u8_shift_x_{s_name}_nearest_{border_name}"] = tolist(cv2.warpPerspective(row5, sx, (5, 1), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP, borderMode=border, borderValue=99))
            wp[f"u8_shift_y_{s_name}_nearest_{border_name}"] = tolist(cv2.warpPerspective(row5.T.copy(), sy, (1, 5), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP, borderMode=border, borderValue=99))
    # far coordinates are clamped to int, then to short: 1e10 becomes 32767 (not -32768 as in remap)
    for s_name, s in (("1e10", 1e10), ("-1e10", -1e10), ("40000", 4e4)):
        sx = np.array([[1, 0, s], [0, 1, 0], [0, 0, 1]], np.float64)
        wp[f"u8_shift_x_{s_name}_nearest_replicate"] = tolist(cv2.warpPerspective(row5, sx, (5, 1), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE))
    # dst is walked in blocks (here 64 columns): each one starts again from M0 * x + M1 * y + M2,
    # and the coordinate is (X0 + M0 * x1) * (1 / W). The columns of `ramp` differ from their neighbours.
    ramp = (np.arange(200) * 7 % 251).astype(np.uint8)
    ramp = ((ramp[None, :].astype(np.int32) + np.arange(20)[:, None] * 3) % 251).astype(np.uint8)
    wide = np.array([[0.1, 0.05, 0.25], [0.0, 1.0, 0.0], [0.0, 0.0, 0.1]], np.float64)
    wp["wide_m"] = tolist(wide)
    wide_out = cv2.warpPerspective(ramp, wide, (190, 20), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT, borderValue=255)
    assert (wide_out[2:] == 255).all()  # y / W = 10 * y: only the first two rows are inside
    wp["u8_wide_nearest_constant_rows_0_1"] = tolist(wide_out[:2])
    # nearest with W = 0: `W ? 1./W : 0`, so the point maps to (0, 0). Column 0 (persp_inv_w0) of an
    # 8-column dst, and column 3 of a 20-column dst (wide enough for the 16-column SIMD loop) where W
    # is negative on one side. With border value 9 or BORDER_REFLECT_101, (0, 0) and a point
    # outside the image give different pixels.
    w0_col3 = np.array([[1, 0, 0], [0, 1, 0], [1, 0, -3]], np.float64)
    img5x20 = pattern_u8(5, 20)[::-1, ::-1].copy()
    for border_name, border in (("constant", cv2.BORDER_CONSTANT), ("reflect101", cv2.BORDER_REFLECT_101)):
        wp[f"u8_w0_nearest_{border_name}"] = tolist(cv2.warpPerspective(img8, persp_inv_w0, (8, 8), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP, borderMode=border, borderValue=9))
        wp[f"u8_5x20_w0_col3_nearest_{border_name}"] = tolist(cv2.warpPerspective(img5x20, w0_col3, (20, 5), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP, borderMode=border, borderValue=9))
    # nearest with a tiny W: only W == 0 is special, any other W is divided by, so w * I is the identity
    for w_name, w in (("1e-11", 1e-11), ("-1e-11", -1e-11), ("1e-300", 1e-300)):
        wp[f"u8_5x5_w_{w_name}_nearest_constant"] = tolist(cv2.warpPerspective(img5_rot, np.eye(3) * w, (5, 5), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT, borderValue=9))
    # dsize.empty() is `width <= 0 || height <= 0`: dst takes the size of the source (7 x 6 here)
    img6x7 = pattern_u8(6, 7)
    for interp_name, interp in (("linear", cv2.INTER_LINEAR), ("nearest", cv2.INTER_NEAREST)):
        for w, h in ((7, 6), (0, 0), (0, 5), (5, 0), (-1, 5), (5, -1), (-3, -3)):
            wp[f"u8_6x7_persp_{interp_name}_dsize_{w}x{h}"] = tolist(cv2.warpPerspective(img6x7, persp, (w, h), flags=interp, borderMode=cv2.BORDER_CONSTANT, borderValue=9))
    # WARP_FILL_OUTLIERS is masked out (`flags & INTER_MAX`) and never read again: same pixels with
    # and without it, also where a transparent border keeps the prefilled dst
    for interp_name, interp in (("linear", cv2.INTER_LINEAR), ("nearest", cv2.INTER_NEAREST)):
        for border_name, border, fill in (("constant", cv2.BORDER_CONSTANT, 0), ("transparent_dst_zeros", cv2.BORDER_TRANSPARENT, 0), ("transparent_dst_77", cv2.BORDER_TRANSPARENT, 77)):
            plain, flagged = (
                cv2.warpPerspective(img8, persp, (8, 8), dst=np.full((8, 8), fill, np.uint8), flags=interp | flag, borderMode=border, borderValue=9)
                for flag in (0, cv2.WARP_FILL_OUTLIERS)
            )
            assert (plain == flagged).all()
            wp[f"u8_persp_{interp_name}_fill_outliers_{border_name}"] = tolist(flagged)
    # so is WARP_RELATIVE_MAP, with or without WARP_INVERSE_MAP
    for interp_name, interp in (("linear", cv2.INTER_LINEAR), ("nearest", cv2.INTER_NEAREST)):
        for border_name, border in (("constant", cv2.BORDER_CONSTANT), ("transparent_dst_zeros", cv2.BORDER_TRANSPARENT)):
            for direction, base in (("", 0), ("_inverse_map", cv2.WARP_INVERSE_MAP)):
                plain, flagged = (
                    cv2.warpPerspective(img8, persp, (8, 8), dst=np.zeros((8, 8), np.uint8), flags=interp | base | flag, borderMode=border, borderValue=9)
                    for flag in (0, cv2.WARP_RELATIVE_MAP)
                )
                assert (plain == flagged).all()
                wp[f"u8_persp_{interp_name}{direction}_relative_map_{border_name}"] = tolist(flagged)
    # a dst passed in, as for remap: 11x12 from 8x9
    for m_name, M in (("zoom", zoom), ("persp", persp)):
        for interp_name, interp in (("nearest", cv2.INTER_NEAREST), ("linear", cv2.INTER_LINEAR)):

            def run_warp(src, dst, border, M=M, interp=interp):
                return cv2.warpPerspective(src, M, (12, 11), dst=dst, flags=interp, borderMode=border, borderValue=(9, 8, 7, 6))

            for cn in (1, 3):
                for depth_name, depth in (("u8", np.uint8), ("f32", np.float32)):
                    src = pattern_u8(8, 9, cn).astype(depth)
                    wp[f"{depth_name}c{cn}_{m_name}_{interp_name}_prefilled_dst_checksum_and_kept"] = kept_dst(run_warp, src, (11, 12))
            wp[f"u8_{m_name}_{interp_name}_wrong_dst_shapes"] = wrong_dst(run_warp, src8x9, (11, 12))
    results["warp_perspective"] = wp

    # --- warpAffine / getRotationMatrix2D / getAffineTransform / invertAffineTransform (missing rows)
    wa = {}
    rot = cv2.getRotationMatrix2D((3.5, 3.5), 30.0, 1.0)
    wa["rotation_matrix_30deg"] = tolist(rot)
    wa["u8_rot30_linear_constant"] = tolist(cv2.warpAffine(img8, rot, (8, 8), borderValue=9))
    wa["invert_affine"] = tolist(cv2.invertAffineTransform(rot))
    srcp = np.array([[0, 0], [7, 0], [0, 7]], np.float32)
    dstp = np.array([[1, 1], [6, 2], [0, 6]], np.float32)
    wa["get_affine_transform"] = tolist(cv2.getAffineTransform(srcp, dstp))
    srcq = np.array([[0, 0], [7, 0], [7, 7], [0, 7]], np.float32)
    dstq = np.array([[1, 1], [6, 0], [7, 7], [0, 6]], np.float32)
    wa["get_perspective_transform"] = tolist(cv2.getPerspectiveTransform(srcq, dstq))
    results["warp_affine_missing"] = wa

    # --- pyrDown / pyrUp / buildPyramid
    img9 = pattern_u8(9, 7)
    img6 = pattern_u8(6, 6)
    p = {"src_u8_8x8": tolist(img8), "src_u8_9x7": tolist(img9), "src_u8_6x6": tolist(img6), "src_u8c3": tolist(img8c3)}
    p["down_u8_8x8"] = tolist(cv2.pyrDown(img8))
    p["down_u8_9x7"] = tolist(cv2.pyrDown(img9))
    p["down_u8c3"] = tolist(cv2.pyrDown(img8c3))
    p["down_f32_8x8"] = tolist(cv2.pyrDown(img32))
    p["down_f32_9x7"] = tolist(cv2.pyrDown(img9.astype(np.float32)))
    p["down_u8_8x8_replicate"] = tolist(cv2.pyrDown(img8, borderType=cv2.BORDER_REPLICATE))
    p["down_u8_8x8_reflect"] = tolist(cv2.pyrDown(img8, borderType=cv2.BORDER_REFLECT))
    p["down_u8_8x8_constant"] = attempt(lambda: cv2.pyrDown(img8, borderType=cv2.BORDER_CONSTANT))
    p["down_u8_8x8_dsize_5x5"] = tolist(cv2.pyrDown(img8, dstsize=(5, 5)))
    p["down_u8_8x8_dsize_3x3"] = attempt(lambda: cv2.pyrDown(img8, dstsize=(3, 3)))
    p["down_u8_8x8_dsize_2x2"] = attempt(lambda: cv2.pyrDown(img8, dstsize=(2, 2)))
    p["down_i16_signed"] = tolist(cv2.pyrDown(img8.astype(np.int16) - 128))
    p["up_u8_6x6"] = tolist(cv2.pyrUp(img6))
    p["up_u8_8x8"] = tolist(cv2.pyrUp(img8))
    p["up_u8c3"] = tolist(cv2.pyrUp(img8c3))
    p["up_f32_6x6"] = tolist(cv2.pyrUp(img6.astype(np.float32)))
    p["up_u8_6x6_dsize_13x13"] = tolist(cv2.pyrUp(img6, dstsize=(13, 13)))
    p["up_u8_6x6_dsize_11x11"] = attempt(lambda: cv2.pyrUp(img6, dstsize=(11, 11)))
    p["up_u8_6x6_replicate"] = attempt(lambda: cv2.pyrUp(img6, borderType=cv2.BORDER_REPLICATE))
    img6f = img6.astype(np.float32) / 3
    p["up_f32_6x6_third"] = tolist(cv2.pyrUp(img6f))
    p["up_f32_6x6_third_dsize_13x11"] = tolist(cv2.pyrUp(img6f, dstsize=(13, 11)))
    p["up_f32_6x6_third_dsize_13x13"] = tolist(cv2.pyrUp(img6f, dstsize=(13, 13)))
    p["up_u8_6x6_dsize_13x11"] = tolist(cv2.pyrUp(img6, dstsize=(13, 11)))
    p["up_u8_9x7"] = tolist(cv2.pyrUp(img9))
    p["up_u8c3_dsize_15x13"] = tolist(cv2.pyrUp(img8c3, dstsize=(15, 13)))
    p["up_i16_signed"] = tolist(cv2.pyrUp(img6.astype(np.int16) * 129 - 16000))
    p["up_u8_6x6_reflect101"] = tolist(cv2.pyrUp(img6, borderType=cv2.BORDER_REFLECT_101))
    p["up_u8_6x6_reflect"] = attempt(lambda: cv2.pyrUp(img6, borderType=cv2.BORDER_REFLECT))
    p["up_u8_6x6_dsize_12x14"] = attempt(lambda: cv2.pyrUp(img6, dstsize=(12, 14)))
    p["down_f32_8x8_third"] = tolist(cv2.pyrDown(img8.astype(np.float32) / 3))
    p["down_f64_9x7_third"] = tolist(cv2.pyrDown(img9.astype(np.float64) / 3))
    p["down_u8_9x7_dsize_4x4"] = tolist(cv2.pyrDown(img9, dstsize=(4, 4)))
    p["down_u8_8x8_dsize_4x5"] = tolist(cv2.pyrDown(img8, dstsize=(4, 5)))
    p["down_u8_8x8_dsize_5x3"] = attempt(lambda: cv2.pyrDown(img8, dstsize=(5, 3)))
    p["down_u8_8x8_wrap"] = attempt(lambda: cv2.pyrDown(img8, borderType=cv2.BORDER_WRAP))
    p["down_i8"] = attempt(lambda: cv2.pyrDown(img8.astype(np.int8)))
    p["down_i32"] = attempt(lambda: cv2.pyrDown(img8.astype(np.int32)))
    p["down_u8_8x8_transparent"] = attempt(lambda: cv2.pyrDown(img8, borderType=cv2.BORDER_TRANSPARENT))
    p["down_u8_8x8_isolated"] = attempt(lambda: cv2.pyrDown(img8, borderType=cv2.BORDER_ISOLATED))
    p["up_i8"] = attempt(lambda: cv2.pyrUp(img6.astype(np.int8)))
    p["up_i32"] = attempt(lambda: cv2.pyrUp(img6.astype(np.int32)))
    # cv2 does not bind buildPyramid (CV_EXPORTS, not CV_EXPORTS_W); it is pyrDown applied
    # maxlevel times with Size() and the same borderType (pyramids.cpp, buildPyramid).
    pyr = [img8]
    for _ in range(3):
        pyr.append(cv2.pyrDown(pyr[-1]))
    p["build_pyramid_u8_8x8_levels"] = [tolist(level) for level in pyr]
    pyr9 = [img9]
    for _ in range(2):
        pyr9.append(cv2.pyrDown(pyr9[-1]))
    p["build_pyramid_u8_9x7_shapes"] = [list(level.shape) for level in pyr9]
    results["pyramids"] = p

    dump("imgproc_geom.py", results)


if __name__ == "__main__":
    if sys.argv[1:] == ["--undefined"]:
        nearest_exact_undefined()
        area_undefined()
    else:
        main()
