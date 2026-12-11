"""OpenCV 4.10.0 outputs on the 192x192 reference image, for #157's acceptance tests.

The image is the ORB fixture's (`orb_ref_image()` in `_features2d_common.py`, twin of
`scripts/opencv_ref/gen_orb_descriptors.js`); the script asserts its FNV-1a is 0xf5e2871e.
Each case's output is written as raw row-major bytes to `<out>/<case>.bin`, read by
`tests/parity_imgproc.rs` with `include_bytes!`; its FNV-1a goes to the JSON on stdout.
All borders are BORDER_REFLECT_101 except `warp_perspective`, which uses BORDER_REPLICATE.

The `orb_path` entries are not fixtures: they record which OpenCV path produced the
ORB-path hash 0x14ba8ae3 quoted in #157. ORB blurs level 0 in place as a submatrix of a
buffer whose 32-pixel frame is copyMakeBorder(BORDER_REFLECT_101):
https://github.com/opencv/opencv/blob/4.10.0/modules/features2d/src/orb.cpp#L1029-L1031
https://github.com/opencv/opencv/blob/4.10.0/modules/features2d/src/orb.cpp#L1144-L1145
https://github.com/opencv/opencv/blob/4.10.0/modules/features2d/src/orb.cpp#L1224-L1231

Run from the repository root:
    cpp_ref/.venv/Scripts/python scripts/opencv_ref/imgproc_reference_image.py tests/data/imgproc_reference_image   # Windows
    cpp_ref/.venv/bin/python scripts/opencv_ref/imgproc_reference_image.py tests/data/imgproc_reference_image       # Linux/macOS
"""

import os
import sys

import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _reference import REFERENCE_VERSION  # noqa: E402

assert cv2.__version__ == REFERENCE_VERSION, f"cv2 {cv2.__version__} is not the pinned {REFERENCE_VERSION}"
cv2.ipp.setUseIPP(False)  # measure the generic CPU path

import numpy as np

from _core_common import dump  # noqa: E402
from _features2d_common import fnv1a32, orb_ref_image  # noqa: E402

B101 = cv2.BORDER_REFLECT_101
ORB_PATH_FNV1A = 0x14BA8AE3  # quoted in #157


ORB_BORDER = 32  # max(edgeThreshold 31, max(descPatchSize 22, HARRIS_BLOCK_SIZE / 2)) + 1


def orb_submatrix_blur(img: np.ndarray) -> np.ndarray:
    """GaussianBlur on a numpy view of ORB's buffer. cv2 receives the view as a standalone
    Mat (isSubmatrix() is false), so this still takes the 8U fixed-point path."""
    b = ORB_BORDER
    buf = cv2.copyMakeBorder(img, b, b, b, b, B101)
    roi = buf[b:b + img.shape[0], b:b + img.shape[1]]
    cv2.GaussianBlur(roi, (7, 7), 2, dst=roi, sigmaY=2, borderType=B101)
    return roi.copy()


def orb_float_path_blur(img: np.ndarray) -> np.ndarray:
    """The path a real submatrix takes in C++ (and so in ORB): GaussianBlur skips the 8U
    fixed-point path for a non-isolated submatrix and runs sepFilter2D with the CV_32F
    kernels of createGaussianKernels. The ROI's neighbours are the buffer's reflect-101
    frame, so filtering the whole buffer and cropping gives the same pixels.
    https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/smooth.dispatch.cpp#L657-L658
    https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/smooth.dispatch.cpp#L764-L786
    """
    b = ORB_BORDER
    buf = cv2.copyMakeBorder(img, b, b, b, b, B101)
    k = cv2.getGaussianKernel(7, 2, cv2.CV_32F)
    out = cv2.sepFilter2D(buf, cv2.CV_8U, k, k, borderType=B101)
    return out[b:b + img.shape[0], b:b + img.shape[1]].copy()


def main() -> None:
    out_dir = sys.argv[1]
    img = orb_ref_image()
    assert fnv1a32(img.tobytes()) == 0xF5E2871E, "the reference image changed"

    translation = np.array([[1.0, 0.0, 0.5], [0.0, 1.0, 0.25], [0.0, 0.0, 1.0]])
    cases = {
        "gaussian_7x7_s2": cv2.GaussianBlur(img, (7, 7), 2, sigmaY=2, borderType=B101),
        "blur_3x3": cv2.blur(img, (3, 3), borderType=B101),
        "blur_5x5": cv2.blur(img, (5, 5), borderType=B101),
        "sobel_dx1_k3_s1": cv2.Sobel(img, cv2.CV_8U, 1, 0, ksize=3, scale=1, borderType=B101),
        "sobel_dx1_k3_s0_25": cv2.Sobel(img, cv2.CV_8U, 1, 0, ksize=3, scale=0.25, borderType=B101),
        "laplacian_k3": cv2.Laplacian(img, cv2.CV_8U, ksize=3, borderType=B101),
        "box_filter_3x3_unnormalized": cv2.boxFilter(img, -1, (3, 3), normalize=False, borderType=B101),
        "threshold_binary_127_300": cv2.threshold(img, 127, 300, cv2.THRESH_BINARY)[1],
        "threshold_binary_127_200_6": cv2.threshold(img, 127, 200.6, cv2.THRESH_BINARY)[1],
        "threshold_binary_m1_255": cv2.threshold(img, -1, 255, cv2.THRESH_BINARY)[1],
        "warp_perspective_linear_t0_5_0_25_replicate": cv2.warpPerspective(
            img, translation, (192, 192), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        ),
    }
    os.makedirs(out_dir, exist_ok=True)
    results = {"image_fnv1a": f"0x{fnv1a32(img.tobytes()):08x}", "fixtures": {}}
    for name, out in cases.items():
        assert out.dtype == np.uint8 and out.shape == img.shape, name
        data = np.ascontiguousarray(out).tobytes()
        with open(os.path.join(out_dir, f"{name}.bin"), "wb") as f:
            f.write(data)
        results["fixtures"][name] = f"0x{fnv1a32(data):08x}"

    sub = orb_submatrix_blur(img)
    whole = cases["gaussian_7x7_s2"]
    results["orb_path"] = {
        "quoted_fnv1a": f"0x{ORB_PATH_FNV1A:08x}",
        "gaussian_7x7_s2_whole_mat": f"0x{fnv1a32(whole.tobytes()):08x}",
        "gaussian_7x7_s2_orb_submatrix": f"0x{fnv1a32(sub.tobytes()):08x}",
        "submatrix_vs_whole_pixels_differ": int(np.count_nonzero(sub != whole)),
        "gaussian_7x7_s2_orb_float_path": f"0x{fnv1a32(orb_float_path_blur(img).tobytes()):08x}",
        "float_path_vs_whole_pixels_differ": int(np.count_nonzero(orb_float_path_blur(img) != whole)),
    }
    dump("imgproc_reference_image.py", results)


if __name__ == "__main__":
    main()
