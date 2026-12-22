/*
 *  parity_imgproc.rs
 *  purecv
 *
 *  This file is part of purecv - WebARKit.
 *
 *  purecv is free software: you can redistribute it and/or modify
 *  it under the terms of the GNU Lesser General Public License as published by
 *  the Free Software Foundation, either version 3 of the License, or
 *  (at your option) any later version.
 *
 *  purecv is distributed in the hope that it will be useful,
 *  but WITHOUT ANY WARRANTY; without even the implied warranty of
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 *  GNU Lesser General Public License for more details.
 *
 *  You should have received a copy of the GNU Lesser General Public License
 *  along with purecv.  If not, see <http://www.gnu.org/licenses/>.
 *
 *  As a special exception, the copyright holders of this library give you
 *  permission to link this library with independent modules to produce an
 *  executable, regardless of the license terms of these independent modules, and to
 *  copy and distribute the resulting executable under terms of your choice,
 *  provided that you also meet, for each linked independent module, the terms and
 *  conditions of the license of that module. An independent module is a module
 *  which is neither derived from nor based on this library. If you modify this
 *  library, you may extend this exception to your version of the library, but you
 *  are not obligated to do so. If you do not wish to do so, delete this exception
 *  statement from your version.
 *
 *  Copyright 2026 WebARKit.
 *
 *  Author(s): Walter Perdan @kalwalt https://github.com/kalwalt
 *
 */

//! OpenCV 4.10.0 parity pins for the `imgproc` module (`docs/parity/4.10.0/imgproc.md`).
//!
//! Every expected value in this file was produced by a script under `scripts/opencv_ref/`
//! (`imgproc_filter.py`, `imgproc_geom.py`, `imgproc_color_hist.py`, `imgproc_feature.py`)
//! run in `cpp_ref/.venv` (opencv-contrib-python 4.10.0.84, `cv2.ipp.setUseIPP(False)`,
//! Windows x86-64). The script and the key of each block are named in the comment above it.
//! The inputs are rebuilt here from the same formulas the scripts use.
//!
//! Tests that pass pin rows that already match OpenCV. Tests marked `#[ignore]` document a
//! `diverges` row; they fail when run (`cargo test --test parity_imgproc -- --ignored`) and
//! are the executable form of the measurement; the issue in each reason tracks the fix.
//!
//! A fix for #N removes the `#[ignore]` of the tests that cite it and deletes the matching
//! current-behaviour pin, if any; the test then guards the row (rule 11 of
//! `docs/parity/AGENTS.md`).

use purecv::core::types::{BorderTypes, Point2i, Scalar, Size, Size2i, TermCriteria, TermType};
use purecv::core::{Matrix, Point2f, PureCvError, SaturateCast};
use purecv::imgproc::*;

use ocv::*;

const B101: BorderTypes = BorderTypes::Reflect101;

// ---------------------------------------------------------------------------------------
// Inputs (the same formulas as the scripts)
// ---------------------------------------------------------------------------------------

/// `((7*y + 13*x + 29*c) * 37) % 256`, the scripts' `pattern_u8`.
fn pattern_u8(rows: usize, cols: usize, channels: usize) -> Matrix<u8> {
    let mut data = Vec::with_capacity(rows * cols * channels);
    for y in 0..rows {
        for x in 0..cols {
            for c in 0..channels {
                data.push((((7 * y + 13 * x + 29 * c) * 37) % 256) as u8);
            }
        }
    }
    Matrix::from_vec(rows, cols, channels, data)
}

/// `((x*x + 3*y) * 37) % 256`, the scripts' `pattern_u8_quadratic`.
fn pattern_quad(rows: usize, cols: usize) -> Matrix<u8> {
    let mut data = Vec::with_capacity(rows * cols);
    for y in 0..rows {
        for x in 0..cols {
            data.push((((x * x + 3 * y) * 37) % 256) as u8);
        }
    }
    Matrix::from_vec(rows, cols, 1, data)
}

/// A bright square (rows and columns `x0..x1`) on a dark background, `square_u8`.
fn square_u8(size: usize, lo: u8, hi: u8, x0: usize, x1: usize) -> Matrix<u8> {
    let mut data = vec![lo; size * size];
    for y in x0..x1 {
        for x in x0..x1 {
            data[y * size + x] = hi;
        }
    }
    Matrix::from_vec(size, size, 1, data)
}

fn to_f32(m: &Matrix<u8>) -> Matrix<f32> {
    m.convert_to::<f32>().unwrap()
}

fn assert_close(actual: &[f32], expected: &[f32], tol: f32, what: &str) {
    assert_eq!(actual.len(), expected.len(), "{what}: length");
    for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
        let t = tol * e.abs().max(1.0);
        assert!(
            (a - e).abs() <= t,
            "{what}[{i}]: purecv {a} vs OpenCV {e} (tol {t})"
        );
    }
}

fn assert_close64(actual: &[f64], expected: &[f64], tol: f64, what: &str) {
    assert_eq!(actual.len(), expected.len(), "{what}: length");
    for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - e).abs() <= tol,
            "{what}[{i}]: purecv {a} vs OpenCV {e} (tol {tol})"
        );
    }
}

fn anchor() -> Point2i {
    Point2i::new(-1, -1)
}

// ---------------------------------------------------------------------------------------
// get_gaussian_kernel / gaussian_blur (imgproc_filter.py, "get_gaussian_kernel",
// "gaussian_blur")
// ---------------------------------------------------------------------------------------

/// With sigma > 0, and with sigma <= 0 for sizes above 9, purecv's formula is OpenCV's.
#[test]
fn get_gaussian_kernel_sigma_positive_matches_opencv() {
    assert_close64(
        &get_gaussian_kernel(3, 1.5),
        &OCV_GET_GAUSSIAN_KERNEL_N3_SIGMA1_5,
        1e-12,
        "n3 s1.5",
    );
    assert_close64(
        &get_gaussian_kernel(5, 0.8),
        &OCV_GET_GAUSSIAN_KERNEL_N5_SIGMA0_8,
        1e-12,
        "n5 s0.8",
    );
    assert_close64(
        &get_gaussian_kernel(7, 2.0),
        &OCV_GET_GAUSSIAN_KERNEL_N7_SIGMA2,
        1e-12,
        "n7 s2",
    );
    assert_close64(
        &get_gaussian_kernel(11, 0.0),
        &OCV_GET_GAUSSIAN_KERNEL_N11_SIGMA0,
        1e-12,
        "n11 s0",
    );
    assert_eq!(get_gaussian_kernel(1, 0.0), vec![1.0]);
}

/// OpenCV 4.10.0: sigma <= 0 with n = 3, 5, 7, 9 returns fixed binomial tables
/// (`getGaussianKernelBitExact`), not the sampled Gaussian.
#[test]
fn get_gaussian_kernel_sigma_zero_uses_opencv_tables() {
    assert_eq!(
        get_gaussian_kernel(3, 0.0),
        OCV_GET_GAUSSIAN_KERNEL_N3_SIGMA0.to_vec()
    );
    assert_eq!(
        get_gaussian_kernel(5, 0.0),
        OCV_GET_GAUSSIAN_KERNEL_N5_SIGMA0.to_vec()
    );
    assert_eq!(
        get_gaussian_kernel(7, 0.0),
        OCV_GET_GAUSSIAN_KERNEL_N7_SIGMA0.to_vec()
    );
    assert_eq!(
        get_gaussian_kernel(9, 0.0),
        OCV_GET_GAUSSIAN_KERNEL_N9_SIGMA0.to_vec()
    );
}

/// The float path with an explicit sigma matches (separable float convolution, reflect-101).
#[test]
fn gaussian_blur_f32_explicit_sigma_matches_opencv() {
    let src = to_f32(&pattern_u8(8, 8, 1));
    let dst = gaussian_blur(&src, Size2i::new(5, 5), 1.5, 0.0, B101).unwrap();
    assert_close(
        &dst.data,
        &OCV_GAUSSIAN_BLUR_F32_K5_SIGMA1_5,
        1e-5,
        "f32 k5 s1.5",
    );
}

/// OpenCV 4.10.0: 8U input runs the bit-exact `ufixedpoint16` path and uses the sigma-0 tables.
/// Flipped by the fix for #229; the integer truncation it also hits is #157.
#[test]
fn gaussian_blur_u8_matches_opencv_bit_exact_path() {
    let src = pattern_u8(8, 8, 1);
    let k3 = gaussian_blur(&src, Size2i::new(3, 3), 0.0, 0.0, B101).unwrap();
    assert_eq!(
        k3.data,
        OCV_GAUSSIAN_BLUR_U8_K3_SIGMA0.to_vec(),
        "k3 sigma 0"
    );
    let k5 = gaussian_blur(&src, Size2i::new(5, 5), 1.5, 0.0, B101).unwrap();
    assert_eq!(
        k5.data,
        OCV_GAUSSIAN_BLUR_U8_K5_SIGMA1_5.to_vec(),
        "k5 sigma 1.5"
    );
}

/// OpenCV: `ksize = (0, 0)` derives the size from sigma; purecv rejects it.
#[test]
fn gaussian_blur_ksize_from_sigma() {
    let src = pattern_u8(8, 8, 1);
    let auto = gaussian_blur(&src, Size2i::new(0, 0), 1.0, 0.0, B101).unwrap();
    assert_eq!(
        auto.data,
        OCV_GAUSSIAN_BLUR_U8_K0_SIGMA1_AUTO_KSIZE.to_vec()
    );
}

/// OpenCV derives the size as `cvRound(sigma * (u8 ? 3 : 4) * 2 + 1) | 1` and asserts that it
/// is positive and odd. For sigma = inf, NaN or 1e9 that assert fails (-215): an out-of-range
/// `cvRound` gives `INT_MIN`, and NaN leaves the size at 0
/// (<https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/smooth.dispatch.cpp#L280-L300>).
/// Values: `scripts/opencv_ref/imgproc_deriv_precision.py`, key `gaussian_size`. purecv must
/// return `InvalidInput` without allocating the kernel. A large size that fits is accepted.
#[test]
fn gaussian_blur_rejects_sizes_from_sigma_that_overflow() {
    let u8_src = Matrix::<u8>::new(5, 5, 1);
    let f32_src = Matrix::<f32>::new(5, 5, 1);
    for sigma in [f64::INFINITY, f64::NAN, 1e9, 4e8] {
        assert!(
            matches!(
                gaussian_blur(&u8_src, Size2i::new(0, 0), sigma, 0.0, B101),
                Err(PureCvError::InvalidInput(_))
            ),
            "u8 sigma {sigma}"
        );
        assert!(
            matches!(
                gaussian_blur(&f32_src, Size2i::new(0, 0), sigma, 0.0, B101),
                Err(PureCvError::InvalidInput(_))
            ),
            "f32 sigma {sigma}"
        );
    }
    // A fixed width with an overflowing height from sigma2.
    assert!(gaussian_blur(&u8_src, Size2i::new(3, 0), 1.0, f64::INFINITY, B101).is_err());
    // sigma 100: a 601-tap kernel, which OpenCV accepts.
    assert!(gaussian_blur(&u8_src, Size2i::new(0, 0), 100.0, 0.0, B101).is_ok());
}

/// OpenCV: sigma2 = 0 means sigma2 = sigma1 for any ksize. purecv clones the width kernel for
/// the vertical pass, so a 3x5 kernel (width 3, height 5) panics (index out of bounds).
#[test]
fn gaussian_blur_tall_kernel_with_sigma2_0() {
    let src = pattern_u8(8, 8, 1);
    let rect = gaussian_blur(&to_f32(&src), Size2i::new(3, 5), 1.5, 0.0, B101).unwrap();
    assert_close(
        &rect.data,
        &OCV_GAUSSIAN_BLUR_F32_K3X5_SIGMA1_5_SIGMA2_0,
        1e-5,
        "3x5",
    );
}

/// The reverse case does not panic but is silently wrong: with a 5x3 kernel (width 5,
/// height 3) and sigma2 = 0 the vertical pass reads the first three taps of the 5-tap width
/// kernel, an asymmetric, unnormalised vertical filter (`f32_k5x3_sigma1.5_sigma2_0`).
#[test]
fn gaussian_blur_wide_kernel_with_sigma2_0() {
    let src = pattern_u8(8, 8, 1);
    let rect = gaussian_blur(&to_f32(&src), Size2i::new(5, 3), 1.5, 0.0, B101).unwrap();
    assert_close(
        &rect.data,
        &OCV_GAUSSIAN_BLUR_F32_K5X3_SIGMA1_5_SIGMA2_0,
        1e-5,
        "5x3",
    );
}

/// `imgproc_gaussian_bitexact.py`, `kernel_f64_hex`: the port of `getGaussianKernelBitExact`
/// gives the same bits as OpenCV for sizes 1-31 (odd and even) and sigmas 0-3.7.
#[test]
fn get_gaussian_kernel_sweep_matches_opencv_bits() {
    for &(n, sigma, bits) in ocv_gaussian::KERNEL_SWEEP {
        let got: Vec<u64> = get_gaussian_kernel(n, sigma)
            .iter()
            .map(|v| v.to_bits())
            .collect();
        assert_eq!(got, bits.to_vec(), "n {n} sigma {sigma}");
    }
}

/// `imgproc_gaussian_bitexact.py`: `((x*x + 7*y*x + 29*c + 3*y) * 37) % 256`.
fn pattern_wide(rows: usize, cols: usize, channels: usize) -> Matrix<u8> {
    let mut data = Vec::with_capacity(rows * cols * channels);
    for y in 0..rows {
        for x in 0..cols {
            for c in 0..channels {
                data.push((((x * x + 7 * y * x + 29 * c + 3 * y) * 37) % 256) as u8);
            }
        }
    }
    Matrix::from_vec(rows, cols, channels, data)
}

/// `sum((i + 1) * v) mod 2^32`, the script's checksum.
fn weighted_checksum(data: &[u8]) -> u32 {
    data.iter().enumerate().fold(0_u32, |acc, (i, &v)| {
        acc.wrapping_add((i as u32 + 1).wrapping_mul(u32::from(v)))
    })
}

/// u8 bit-exact path on rows of 70 and 72 elements (`blur_full`): the 7x7 sigma-2 blur
/// ORB applies to every pyramid level, and a 3-channel binomial 5x5.
#[test]
fn gaussian_blur_u8_wide_rows_match_opencv() {
    let k7 = gaussian_blur(&pattern_wide(9, 70, 1), Size2i::new(7, 7), 2.0, 2.0, B101).unwrap();
    assert_eq!(
        k7.data,
        ocv_gaussian::BLUR_U8_9X70_K7_SIGMA2_REFLECT101.to_vec()
    );
    let k5 = gaussian_blur(&pattern_wide(5, 24, 3), Size2i::new(5, 5), 0.0, 0.0, B101).unwrap();
    assert_eq!(
        k5.data,
        ocv_gaussian::BLUR_U8C3_5X24_K5_SIGMA0_REFLECT101.to_vec()
    );
}

/// u8 bit-exact path over sizes 3-31, auto sizes, non-square kernels, distinct sigmas and
/// four borders (`blur_checksum`).
#[test]
fn gaussian_blur_u8_sweep_matches_opencv_checksums() {
    let one = pattern_wide(9, 70, 1);
    let three = pattern_wide(5, 24, 3);
    for &(ch, kw, kh, s1, s2, border, expected) in ocv_gaussian::BLUR_CHECKSUMS {
        let border = match border {
            "Reflect101" => BorderTypes::Reflect101,
            "Replicate" => BorderTypes::Replicate,
            "Constant" => BorderTypes::Constant,
            "Reflect" => BorderTypes::Reflect,
            other => panic!("unknown border {other}"),
        };
        let src = if ch == 1 { &one } else { &three };
        let dst = gaussian_blur(src, Size2i::new(kw, kh), s1, s2, border).unwrap();
        assert_eq!(
            weighted_checksum(&dst.data),
            expected,
            "{ch} ch, {kw}x{kh}, sigma {s1}/{s2}, {border:?}"
        );
    }
}

// ---------------------------------------------------------------------------------------
// blur / box_filter / median_blur / bilateral_filter (imgproc_filter.py)
// ---------------------------------------------------------------------------------------

/// Float box filters match, normalised or not.
#[test]
fn blur_and_box_filter_f32_match_opencv() {
    let src = to_f32(&pattern_u8(8, 8, 1));
    let b = blur(&src, Size2i::new(3, 3), anchor(), B101).unwrap();
    assert_close(
        &b.data,
        &OCV_BLUR_BOX_FILTER_BLUR_F32_K3,
        1e-6,
        "blur f32 k3",
    );
    let u = box_filter(&src, Size2i::new(3, 3), anchor(), false, B101).unwrap();
    assert_close(
        &u.data,
        &OCV_BLUR_BOX_FILTER_BOX_U8_K3_UNNORMALIZED_DDEPTH_32F,
        1e-6,
        "box f32 unnormalized",
    );
}

/// OpenCV: `saturate_cast<uchar>` (round, then clamp). purecv truncates (1 low) and writes 0
/// for sums above 255.
#[test]
fn blur_and_box_filter_u8_round_and_saturate() {
    let src = pattern_u8(8, 8, 1);
    let b = blur(&src, Size2i::new(3, 3), anchor(), B101).unwrap();
    assert_eq!(
        b.data,
        OCV_BLUR_BOX_FILTER_BLUR_U8_K3.to_vec(),
        "blur u8 k3"
    );
    let u = box_filter(&src, Size2i::new(3, 3), anchor(), false, B101).unwrap();
    assert_eq!(
        u.data,
        OCV_BLUR_BOX_FILTER_BOX_U8_K3_UNNORMALIZED.to_vec(),
        "unnormalized"
    );
}

/// OpenCV `medianBlur` pads with BORDER_REPLICATE.
#[test]
fn median_blur_uses_replicate_border() {
    let src = pattern_u8(8, 8, 1);
    assert_eq!(
        median_blur(&src, 3).unwrap().data,
        OCV_MEDIAN_BLUR_U8_K3.to_vec()
    );
    assert_eq!(
        median_blur(&src, 5).unwrap().data,
        OCV_MEDIAN_BLUR_U8_K5.to_vec()
    );
}

/// `sum((i + 1) * v) mod 2^32` with signed values, the checksum of `imgproc_median_blur.py`.
fn signed_checksum<T: Copy + Into<i64>>(data: &[T]) -> u32 {
    let sum = data
        .iter()
        .enumerate()
        .fold(0_i64, |acc, (i, &v)| acc + (i as i64 + 1) * v.into());
    sum.rem_euclid(1 << 32) as u32
}

/// Median of the wide pattern for u8 with 1-4 channels and every size up to 21 (window
/// larger than the image), u16 and i16 for the sorting-network sizes, f32 for 5x5.
#[test]
fn median_blur_wide_rows_match_opencv() {
    use ocv_median_blur::*;
    for &(depth, cn, ksize, expected) in CHECKSUMS {
        let src = pattern_wide(9, 70, cn);
        let got = match depth {
            "u8" => signed_checksum(&median_blur(&src, ksize).unwrap().data),
            "u16" => {
                let m = Matrix::from_vec(
                    9,
                    70,
                    cn,
                    src.data.iter().map(|&v| v as u16 * 257).collect(),
                );
                signed_checksum(&median_blur(&m, ksize).unwrap().data)
            }
            "i16" => {
                let m = Matrix::from_vec(
                    9,
                    70,
                    cn,
                    src.data.iter().map(|&v| v as i16 * 127 - 16000).collect(),
                );
                signed_checksum(&median_blur(&m, ksize).unwrap().data)
            }
            _ => unreachable!(),
        };
        assert_eq!(got, expected, "{depth} c{cn} ksize {ksize}");
    }
    assert_eq!(
        median_blur(&pattern_wide(9, 70, 1), 7).unwrap().data,
        U8_9X70_K7.to_vec()
    );
    let f = pattern_wide(5, 24, 1);
    let f = Matrix::from_vec(
        5,
        24,
        1,
        f.data.iter().map(|&v| v as f32 / 4.0 - 7.0).collect(),
    );
    assert_eq!(median_blur(&f, 5).unwrap().data, F32_5X24_K5.to_vec());
}

/// `median_blur` accepts exactly the (depth, channels, ksize) OpenCV accepts; ksize 1 copies.
#[test]
fn median_blur_accepts_what_opencv_accepts() {
    fn check<T>(depth: &str, cn: usize, ksize: i32, accepted: bool)
    where
        T: Default + Clone + PartialOrd + Send + Sync + Copy + num_traits::ToPrimitive + 'static,
    {
        let src = Matrix::<T>::new(6, 7, cn);
        let got = median_blur(&src, ksize);
        assert_eq!(got.is_ok(), accepted, "{depth} c{cn} ksize {ksize}");
        if ksize == 1 {
            assert!(got.unwrap().data == src.data);
        }
    }
    for &(depth, cn, ksize, accepted) in ocv_median_blur::ACCEPTANCE {
        match depth {
            "u8" => check::<u8>(depth, cn, ksize, accepted),
            "i8" => check::<i8>(depth, cn, ksize, accepted),
            "u16" => check::<u16>(depth, cn, ksize, accepted),
            "i16" => check::<i16>(depth, cn, ksize, accepted),
            "i32" => check::<i32>(depth, cn, ksize, accepted),
            "f32" => check::<f32>(depth, cn, ksize, accepted),
            "f64" => check::<f64>(depth, cn, ksize, accepted),
            _ => unreachable!(),
        }
    }
}

/// OpenCV: circular window, L1 colour distance over the channels, rounded output.
#[test]
fn bilateral_filter_matches_opencv() {
    let src = pattern_u8(8, 8, 1);
    let d = bilateral_filter(&src, 5, 50.0, 50.0, B101).unwrap();
    assert_eq!(d.data, OCV_BILATERAL_FILTER_U8_D5_SC50_SS50.to_vec());
}

/// u8 and f32, 1 and 3 channels, on 9x70 rows: three borders, d from 1 to 9, d <= 0 (radius
/// from sigma_space) and sigma <= 0 (taken as 1).
#[test]
fn bilateral_filter_wide_rows_match_opencv() {
    let wide1 = pattern_wide(9, 70, 1);
    let wide3 = pattern_wide(9, 70, 3);
    let to_f = |m: &Matrix<u8>| {
        Matrix::from_vec(
            m.rows,
            m.cols,
            m.channels,
            m.data.iter().map(|&v| v as f32 / 4.0 - 7.0).collect(),
        )
    };
    let (f1, f3) = (to_f(&wide1), to_f(&wide3));
    for &(cn, d, sc, ss, border, expected) in ocv_bilateral::U8 {
        let src = if cn == 1 { &wide1 } else { &wide3 };
        let got = bilateral_filter(src, d, sc, ss, border).unwrap();
        assert_eq!(
            got.data,
            expected.to_vec(),
            "u8 c{cn} d {d} sigma {sc}/{ss} {border:?}"
        );
    }
    // f32 sums run in a different order in OpenCV's SIMD lanes: a few ulp apart.
    for &(cn, d, sc, ss, border, expected) in ocv_bilateral::F32 {
        let src = if cn == 1 { &f1 } else { &f3 };
        let got = bilateral_filter(src, d, sc, ss, border).unwrap();
        let what = format!("f32 c{cn} d {d} sigma {sc}/{ss} {border:?}");
        assert_close(&got.data, expected, 1e-5, &what);
    }
}

/// `bilateral_filter` accepts u8 and f32 with 1 or 3 channels only, and copies a flat f32
/// image, as OpenCV.
#[test]
fn bilateral_filter_accepts_what_opencv_accepts() {
    fn accepts<T>(cn: usize) -> bool
    where
        T: Default
            + Clone
            + PartialOrd
            + Send
            + Sync
            + Copy
            + num_traits::ToPrimitive
            + num_traits::FromPrimitive
            + core::iter::Sum
            + 'static,
    {
        let mut src = Matrix::<T>::new(6, 7, cn);
        src.data[0] = T::from_u8(1).unwrap();
        bilateral_filter(&src, 5, 10.0, 10.0, B101).is_ok()
    }
    for &(depth, cn, accepted) in ocv_bilateral::ACCEPTANCE {
        let got = match depth {
            "u8" => accepts::<u8>(cn),
            "i8" => accepts::<i8>(cn),
            "u16" => accepts::<u16>(cn),
            "i16" => accepts::<i16>(cn),
            "i32" => accepts::<i32>(cn),
            "f32" => accepts::<f32>(cn),
            "f64" => accepts::<f64>(cn),
            _ => unreachable!(),
        };
        assert_eq!(got, accepted, "{depth} c{cn}");
    }
    let flat = Matrix::from_vec(4, 5, 1, vec![3.5f32; 20]);
    assert_eq!(
        bilateral_filter(&flat, 5, 10.0, 10.0, B101).unwrap().data,
        flat.data
    );
}

// ---------------------------------------------------------------------------------------
// get_sobel_kernels / sobel / scharr / laplacian (imgproc_filter.py, "get_deriv_kernels",
// "derivatives")
// ---------------------------------------------------------------------------------------

#[test]
fn get_sobel_kernels_3_5_and_scharr_match_opencv() {
    for (ks, dx, dy, kx, ky) in [
        (
            3,
            1,
            0,
            OCV_GET_DERIV_KERNELS_K3_DX1_DY0_0.to_vec(),
            OCV_GET_DERIV_KERNELS_K3_DX1_DY0_1.to_vec(),
        ),
        (
            3,
            2,
            0,
            OCV_GET_DERIV_KERNELS_K3_DX2_DY0_0.to_vec(),
            OCV_GET_DERIV_KERNELS_K3_DX2_DY0_1.to_vec(),
        ),
        (
            3,
            1,
            1,
            OCV_GET_DERIV_KERNELS_K3_DX1_DY1_0.to_vec(),
            OCV_GET_DERIV_KERNELS_K3_DX1_DY1_1.to_vec(),
        ),
        (
            5,
            1,
            0,
            OCV_GET_DERIV_KERNELS_K5_DX1_DY0_0.to_vec(),
            OCV_GET_DERIV_KERNELS_K5_DX1_DY0_1.to_vec(),
        ),
        (
            5,
            2,
            0,
            OCV_GET_DERIV_KERNELS_K5_DX2_DY0_0.to_vec(),
            OCV_GET_DERIV_KERNELS_K5_DX2_DY0_1.to_vec(),
        ),
        (
            -1,
            1,
            0,
            OCV_GET_DERIV_KERNELS_SCHARR_DX1_DY0_0.to_vec(),
            OCV_GET_DERIV_KERNELS_SCHARR_DX1_DY0_1.to_vec(),
        ),
        (
            -1,
            0,
            1,
            OCV_GET_DERIV_KERNELS_SCHARR_DX0_DY1_0.to_vec(),
            OCV_GET_DERIV_KERNELS_SCHARR_DX0_DY1_1.to_vec(),
        ),
    ] {
        assert_eq!(
            get_sobel_kernels(ks, dx, dy),
            (kx, ky),
            "ksize {ks} dx {dx} dy {dy}"
        );
    }
}

/// OpenCV supports ksize 1 (a 3-tap derivative with no smoothing) and every odd size up to 31.
#[test]
fn get_sobel_kernels_ksize_1_and_7() {
    assert_eq!(
        get_sobel_kernels(7, 1, 0),
        (
            OCV_GET_DERIV_KERNELS_K7_DX1_DY0_0.to_vec(),
            OCV_GET_DERIV_KERNELS_K7_DX1_DY0_1.to_vec()
        )
    );
    assert_eq!(
        get_sobel_kernels(1, 1, 0),
        (
            OCV_GET_DERIV_KERNELS_K1_DX1_DY0_0.to_vec(),
            OCV_GET_DERIV_KERNELS_K1_DX1_DY0_1.to_vec()
        )
    );
}

/// Float derivatives match for ksize 3 and 5, every order up to 2, and three borders.
#[test]
fn sobel_scharr_laplacian_f32_match_opencv() {
    let src = to_f32(&pattern_u8(8, 8, 1));
    let cases: [(&str, Matrix<f32>, &[f32]); 13] = [
        (
            "sobel dx1 k3",
            sobel(&src, 1, 0, 3, 1.0, 0.0, B101).unwrap(),
            &OCV_DERIVATIVES_SOBEL_F32_DX1_K3,
        ),
        (
            "sobel dy1 k3",
            sobel(&src, 0, 1, 3, 1.0, 0.0, B101).unwrap(),
            &OCV_DERIVATIVES_SOBEL_F32_DY1_K3,
        ),
        (
            "sobel dx1 k5",
            sobel(&src, 1, 0, 5, 1.0, 0.0, B101).unwrap(),
            &OCV_DERIVATIVES_SOBEL_F32_DX1_K5,
        ),
        (
            "sobel dx2 k3",
            sobel(&src, 2, 0, 3, 1.0, 0.0, B101).unwrap(),
            &OCV_DERIVATIVES_SOBEL_F32_DX2_K3,
        ),
        (
            "sobel dxdy k3",
            sobel(&src, 1, 1, 3, 1.0, 0.0, B101).unwrap(),
            &OCV_DERIVATIVES_SOBEL_F32_DX1_DY1_K3,
        ),
        (
            "sobel replicate",
            sobel(&src, 1, 0, 3, 1.0, 0.0, BorderTypes::Replicate).unwrap(),
            &OCV_DERIVATIVES_SOBEL_F32_DX1_K3_REPLICATE,
        ),
        (
            "sobel constant",
            sobel(&src, 1, 0, 3, 1.0, 0.0, BorderTypes::Constant).unwrap(),
            &OCV_DERIVATIVES_SOBEL_F32_DX1_K3_CONSTANT,
        ),
        (
            "scharr dx",
            scharr(&src, 1, 0, 1.0, 0.0, B101).unwrap(),
            &OCV_DERIVATIVES_SCHARR_F32_DX1,
        ),
        (
            "scharr dy",
            scharr(&src, 0, 1, 1.0, 0.0, B101).unwrap(),
            &OCV_DERIVATIVES_SCHARR_F32_DY1,
        ),
        (
            "laplacian k1",
            laplacian(&src, 1, 1.0, 0.0, B101).unwrap(),
            &OCV_DERIVATIVES_LAPLACIAN_F32_K1,
        ),
        (
            "laplacian k3",
            laplacian(&src, 3, 1.0, 0.0, B101).unwrap(),
            &OCV_DERIVATIVES_LAPLACIAN_F32_K3,
        ),
        (
            "laplacian k5",
            laplacian(&src, 5, 1.0, 0.0, B101).unwrap(),
            &OCV_DERIVATIVES_LAPLACIAN_F32_K5,
        ),
        (
            "laplacian k3 scale delta",
            laplacian(&src, 3, 0.5, 2.0, B101).unwrap(),
            &OCV_DERIVATIVES_LAPLACIAN_F32_K3_SCALE0_5_DELTA2,
        ),
    ];
    for (what, dst, expected) in cases {
        assert_close(&dst.data, expected, 1e-6, what);
    }
}

/// Integer outputs that need no rounding match (`i16`, no scale).
#[test]
fn sobel_i16_integer_kernel_matches_opencv() {
    let src = pattern_u8(8, 8, 1).convert_to::<i16>().unwrap();
    let dst = sobel(&src, 1, 0, 3, 1.0, 0.0, B101).unwrap();
    assert_eq!(
        dst.data,
        OCV_DERIVATIVES_SOBEL_U8_DX1_K3_DDEPTH_16S.to_vec()
    );
}

/// OpenCV supports ksize 1 and 7 for `Sobel` (and so for `Canny` and `Laplacian`).
#[test]
fn sobel_ksize_1_and_7() {
    let src = to_f32(&pattern_u8(8, 8, 1));
    let k7 = sobel(&src, 1, 0, 7, 1.0, 0.0, B101).unwrap();
    assert_close(&k7.data, &OCV_DERIVATIVES_SOBEL_F32_DX1_K7, 1e-6, "k7");
    let k1 = sobel(&src, 1, 0, 1, 1.0, 0.0, B101).unwrap();
    assert_close(&k1.data, &OCV_DERIVATIVES_SOBEL_F32_DX1_K1, 1e-6, "k1");
}

/// `get_deriv_kernels` gives OpenCV's kernels bit for bit for ksize -1..33, every order
/// pair up to 3 and both `normalize` values, and rejects exactly what OpenCV rejects
/// (even or > 31 sizes, dx = dy = 0, Scharr with dx + dy != 1, a kernel not larger than its order).
#[test]
fn get_deriv_kernels_sweep_matches_opencv() {
    for &(ksize, dx, dy, normalize, expected) in ocv_deriv_kernels::SWEEP {
        let got = get_deriv_kernels(dx, dy, ksize, normalize);
        match expected {
            Some((kx, ky)) => {
                let (gx, gy) = got.unwrap_or_else(|e| {
                    panic!("ksize {ksize} dx {dx} dy {dy} normalize {normalize}: {e:?}")
                });
                assert_eq!(
                    (gx.as_slice(), gy.as_slice()),
                    (kx, ky),
                    "ksize {ksize} dx {dx} dy {dy} normalize {normalize}"
                );
                if !normalize {
                    assert_eq!(get_sobel_kernels(ksize, dx, dy), (gx, gy));
                }
            }
            None => {
                assert!(
                    got.is_err(),
                    "ksize {ksize} dx {dx} dy {dy} normalize {normalize}: OpenCV rejects it"
                );
                let src = to_f32(&pattern_u8(4, 4, 1));
                assert!(sobel(&src, dx, dy, ksize, 1.0, 0.0, B101).is_err());
            }
        }
    }
}

/// Float Sobel with ksize 9 and with ksize 1 on each axis, and Laplacian with ksize 7,
/// on a 12x40 image (the large kernels reach past both borders).
#[test]
fn sobel_and_laplacian_large_and_unit_kernels_match_opencv() {
    use ocv_deriv_kernels::*;
    let mut data = Vec::with_capacity(12 * 40);
    for y in 0..12 {
        for x in 0..40 {
            data.push((((x * x + 7 * y * x + 3 * y) * 37) % 256) as f32);
        }
    }
    let src = Matrix::from_vec(12, 40, 1, data);
    let cases: [(&str, Matrix<f32>, &[f32]); 4] = [
        (
            "sobel dx1 k9",
            sobel(&src, 1, 0, 9, 1.0, 0.0, B101).unwrap(),
            &SOBEL_F32_12X40_DX1_DY0_K9,
        ),
        (
            "sobel dy2 k1",
            sobel(&src, 0, 2, 1, 1.0, 0.0, B101).unwrap(),
            &SOBEL_F32_12X40_DX0_DY2_K1,
        ),
        (
            "sobel dx1 dy1 k1",
            sobel(&src, 1, 1, 1, 1.0, 0.0, B101).unwrap(),
            &SOBEL_F32_12X40_DX1_DY1_K1,
        ),
        (
            "laplacian k7",
            laplacian(&src, 7, 1.0, 0.0, B101).unwrap(),
            &LAPLACIAN_F32_12X40_K7,
        ),
    ];
    for (what, got, expected) in cases {
        assert_close(&got.data, expected, 1e-6, what);
    }
    // OpenCV's Sobel takes ksize 0 (like any ksize <= 0) as Scharr.
    assert_eq!(
        sobel(&src, 1, 0, 0, 1.0, 0.0, B101).unwrap().data,
        scharr(&src, 1, 0, 1.0, 0.0, B101).unwrap().data
    );
}

/// OpenCV's `Canny` takes only apertures 3, 5, 7 and -1 (Scharr), whatever `Sobel` accepts:
/// <https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/canny.cpp#L846-L847>.
/// Without L2gradient, the bit 1 << 31 of the aperture first turns L2gradient on and is
/// cleared, so that -1 becomes `i32::MAX` and is rejected:
/// <https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/canny.cpp#L838-L844>.
#[test]
fn canny_validates_aperture_like_opencv() {
    let src = pattern_u8(8, 8, 1);
    // imgproc_feature.py, "canny": "aperture_checks" (aperture, l2_gradient, accepted)
    #[rustfmt::skip]
    let cases = [
        (0, false, false),
        (1, false, false),
        (2, false, false),
        (3, false, true),
        (4, false, false),
        (5, false, true),
        (7, false, true),
        (9, false, false),
        (11, false, false),
        (31, false, false),
        (-1, false, false),
        (-3, false, false),
        (i32::MIN, false, false),
        (i32::MIN | 3, false, true),
        (i32::MIN | 7, false, true),
        (i32::MIN | 9, false, false),
        (0, true, false),
        (1, true, false),
        (2, true, false),
        (3, true, true),
        (4, true, false),
        (5, true, true),
        (7, true, true),
        (9, true, false),
        (11, true, false),
        (31, true, false),
        (-1, true, true),
        (-3, true, false),
        (i32::MIN, true, false),
        (i32::MIN | 3, true, false),
        (i32::MIN | 7, true, false),
        (i32::MIN | 9, true, false),
    ];
    let wrong: Vec<_> = cases
        .iter()
        .filter(|&&(aperture, l2, ok)| canny(&src, 50.0, 150.0, aperture, l2).is_ok() != ok)
        .collect();
    assert!(wrong.is_empty(), "differ from OpenCV: {wrong:?}");
}

/// Extreme derivative orders return `InvalidInput` on both kernel paths; `dx + dy` must not
/// overflow (a panic in a debug build) before the check.
#[test]
fn deriv_kernels_reject_extreme_orders_without_overflow() {
    for (dx, dy) in [
        (i32::MAX, i32::MAX),
        (i32::MAX, 1),
        (1, i32::MAX),
        (i32::MIN, 1),
    ] {
        for ksize in [-1, 3, 31] {
            assert!(
                get_deriv_kernels(dx, dy, ksize, false).is_err(),
                "dx {dx} dy {dy} ksize {ksize}"
            );
        }
    }
    let src = to_f32(&pattern_u8(4, 4, 1));
    assert!(sobel(&src, i32::MAX, i32::MAX, 3, 1.0, 0.0, B101).is_err());
    assert!(scharr(&src, i32::MAX, i32::MAX, 1.0, 0.0, B101).is_err());
}

/// OpenCV's `Laplacian` adds `d2x` and `d2y` in its work buffer and applies `scale` and
/// `delta` once, in the final `convertTo`
/// (<https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/deriv.cpp#L787-L874>).
/// Values: `scripts/opencv_ref/imgproc_deriv_precision.py`, key `laplacian_scale_delta`.
/// In the saddle case each term is about 2^25 and they cancel: a `delta` of 1 added to one
/// term before the sum rounds away in f32.
#[test]
fn laplacian_applies_scale_and_delta_once_like_opencv() {
    use ocv_deriv_precision::*;
    let wide = |rows: usize, cols: usize| -> Vec<i32> {
        let mut v = Vec::with_capacity(rows * cols);
        for y in 0..rows as i32 {
            for x in 0..cols as i32 {
                v.push(((x * x + 7 * y * x + 3 * y) * 37) % 256);
            }
        }
        v
    };
    let p = wide(10, 24);

    let mut saddle = Vec::with_capacity(12 * 24);
    for y in 0..12i32 {
        for x in 0..24i32 {
            saddle.push(16384.0 * ((x - 12) * (x - 12) - (y - 6) * (y - 6)) as f32);
        }
    }
    let saddle = Matrix::from_vec(12, 24, 1, saddle);
    let got = laplacian(&saddle, 7, 1.0, 1.0, B101).unwrap();
    assert_eq!(
        got.data,
        LAPLACIAN_F32_SADDLE_K7_D1.to_vec(),
        "f32 saddle k7"
    );

    let f = Matrix::from_vec(10, 24, 1, p.iter().map(|&v| v as f32).collect());
    let got = laplacian(&f, 7, 0.25, 3.5, B101).unwrap();
    assert_eq!(got.data, LAPLACIAN_F32_K7_S0_25_D3_5.to_vec(), "f32 k7");

    let u = Matrix::from_vec(10, 24, 1, p.iter().map(|&v| v as u8).collect());
    let got = laplacian(&u, 7, 0.003, 127.5, B101).unwrap();
    assert_eq!(got.data, LAPLACIAN_U8_K7_S0_003_D127_5.to_vec(), "u8 k7");
    let got = laplacian(&u, 5, 0.001, 100.5, B101).unwrap();
    assert_eq!(got.data, LAPLACIAN_U8_K5_S0_001_D100_5.to_vec(), "u8 k5");

    let s = Matrix::from_vec(
        10,
        24,
        1,
        p.iter().map(|&v| (v * 100 - 12000) as i16).collect(),
    );
    let got = laplacian(&s, 7, 0.003, 3.5, B101).unwrap();
    assert_eq!(got.data, LAPLACIAN_I16_K7_S0_003_D3_5.to_vec(), "i16 k7");
}

/// For ksize 1 and 3 OpenCV's `Laplacian` is one `filter2D` whose `f32` kernel is multiplied
/// by `scale`
/// (<https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/deriv.cpp#L815-L829>).
/// The sum starts from `delta` and is kept in `f32`, or in `f64` for an `f64` image
/// (<https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/filter.simd.hpp#L3103-L3175>),
/// so the order of its terms decides the last bits and the ties: at (0, 15) of the u8 case
/// with ksize 3, scale 0.3 and delta 0.5 it is exactly 156.5, which gives 156.
/// Values: `scripts/opencv_ref/imgproc_deriv_precision.py`, key `laplacian_scale_delta`,
/// measured on OpenCV's generic path.
#[test]
fn laplacian_ksize_1_and_3_match_opencv() {
    use ocv_deriv_precision::*;
    fn check<T>(
        what: &str,
        src: &Matrix<T>,
        border: BorderTypes,
        cases: &[(i32, f64, f64, [T; 240])],
        failed: &mut Vec<String>,
    ) where
        T: Default
            + Copy
            + PartialEq
            + num_traits::ToPrimitive
            + num_traits::FromPrimitive
            + num_traits::NumCast
            + SaturateCast
            + Send
            + Sync
            + 'static,
    {
        for (ksize, scale, delta, expected) in cases {
            let got = laplacian(src, *ksize, *scale, *delta, border).unwrap();
            assert_eq!(got.data.len(), expected.len());
            let differ = got.data.iter().zip(expected).filter(|(a, b)| a != b);
            let differ = differ.count();
            if differ != 0 {
                failed.push(format!(
                    "{what} k{ksize} scale {scale} delta {delta}: {differ} of 240"
                ));
            }
        }
    }
    let p: Vec<i32> = (0..10 * 24)
        .map(|i| {
            let (y, x) = (i / 24, i % 24);
            ((x * x + 7 * y * x + 3 * y) * 37) % 256
        })
        .collect();

    let mut failed = Vec::new();
    let u = Matrix::from_vec(10, 24, 1, p.iter().map(|&v| v as u8).collect());
    check("u8", &u, B101, &LAPLACIAN_K1_K3_U8, &mut failed);
    let s = p.iter().map(|&v| (v * 100 - 12000) as i16).collect();
    let s = Matrix::from_vec(10, 24, 1, s);
    check("i16", &s, B101, &LAPLACIAN_K1_K3_I16, &mut failed);
    let f = Matrix::from_vec(10, 24, 1, p.iter().map(|&v| v as f32).collect());
    check("f32", &f, B101, &LAPLACIAN_K1_K3_F32, &mut failed);
    let d = p.iter().map(|&v| f64::from(v) / 7.0).collect();
    let d = Matrix::from_vec(10, 24, 1, d);
    check("f64", &d, B101, &LAPLACIAN_K1_K3_F64, &mut failed);
    let w = p.iter().map(|&v| (v * 200) as u16).collect();
    let w = Matrix::from_vec(10, 8, 3, w);
    let replicate = BorderTypes::Replicate;
    check("u16c3", &w, replicate, &LAPLACIAN_K1_K3_U16C3, &mut failed);
    assert!(failed.is_empty(), "differ from OpenCV: {failed:#?}");
}

/// An f64 image is filtered in f64, kernels and intermediate rows included
/// (<https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/deriv.cpp#L427>,
/// <https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/filter.dispatch.cpp#L331>):
/// a unit step on a 2^24 baseline survives. An f32 intermediate loses it.
/// Values: `scripts/opencv_ref/imgproc_deriv_precision.py`, key `f64_step`; the six rows of
/// each output are equal, so one is stored.
#[test]
fn sobel_scharr_laplacian_f64_keep_a_unit_step_on_a_large_baseline() {
    const BASE: f64 = 16_777_216.0;
    let data: Vec<f64> = (0..6 * 12)
        .map(|i| if i % 12 < 6 { BASE } else { BASE + 1.0 })
        .collect();
    let src = Matrix::from_vec(6, 12, 1, data);
    let sobel_dx = |ksize| sobel(&src, 1, 0, ksize, 1.0, 0.0, B101).unwrap();
    let lap = |ksize| laplacian(&src, ksize, 1.0, 0.0, B101).unwrap();
    #[rustfmt::skip]
    let cases: [(&str, Matrix<f64>, [f64; 12]); 9] = [
        ("sobel_dx1_k1", sobel_dx(1), [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        ("sobel_dx1_k3", sobel_dx(3), [0.0, 0.0, 0.0, 0.0, 0.0, 4.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        ("sobel_dx1_k5", sobel_dx(5), [0.0, 0.0, 0.0, 0.0, 16.0, 48.0, 48.0, 16.0, 0.0, 0.0, 0.0, 0.0]),
        ("sobel_dx1_k7", sobel_dx(7), [0.0, 0.0, 0.0, 64.0, 320.0, 640.0, 640.0, 320.0, 64.0, 0.0, 0.0, 0.0]),
        ("scharr_dx1", scharr(&src, 1, 0, 1.0, 0.0, B101).unwrap(), [0.0, 0.0, 0.0, 0.0, 0.0, 16.0, 16.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        ("laplacian_k1", lap(1), [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        ("laplacian_k3", lap(3), [0.0, 0.0, 0.0, 0.0, 0.0, 4.0, -4.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        ("laplacian_k5", lap(5), [0.0, 0.0, 0.0, 0.0, 16.0, 16.0, -16.0, -16.0, 0.0, 0.0, 0.0, 0.0]),
        ("laplacian_k7", lap(7), [0.0, 0.0, 0.0, 64.0, 192.0, 128.0, -128.0, -192.0, -64.0, 0.0, 0.0, 0.0]),
    ];
    let failed: Vec<String> = cases
        .iter()
        .filter(|(_, got, row)| got.data != row.repeat(6))
        .map(|(name, got, _)| format!("{name}: first row {:?}", &got.data[..12]))
        .collect();
    assert!(failed.is_empty(), "differ from OpenCV: {failed:#?}");
}

/// OpenCV's `Canny` takes 8-bit images only (D2 of #268), so an `f64` image, which #289 filtered
/// in `f64`, is `InvalidInput` (imgproc_feature.py, "canny": "f64_rejected").
#[test]
fn canny_rejects_f64_input() {
    let data: Vec<f64> = (0..12 * 12)
        .map(|i| {
            if i % 12 < 6 {
                16_777_216.0
            } else {
                16_777_217.0
            }
        })
        .collect();
    let step = Matrix::from_vec(12, 12, 1, data);
    for (aperture, l2) in [(-1, true), (3, false), (5, false), (7, false)] {
        assert!(
            matches!(
                canny(&step, 1.0, 3.0, aperture, l2),
                Err(PureCvError::InvalidInput(_))
            ),
            "aperture {aperture}"
        );
    }
}

/// Images that are not f64 keep the f32 intermediate, so `laplacian` on i16 and u16 (which
/// widens to f64 internally) gives the bits it gave before #289. This pins purecv, not OpenCV:
/// each value is the 64-bit FNV-1a hash of the output's little-endian bytes, recorded by
/// running this same test on commit 14bdcf6.
///
/// `noise` images mostly saturate; the integer ramps keep the result small enough to show the
/// rounding of the f32 intermediate. An f64 one changes ramp hashes at ksize 11 and 31.
///
/// `canny` on i32 and f32, pinned here before, is `InvalidInput` now: OpenCV's `Canny` takes
/// 8-bit images only (imgproc_feature.py, "canny": "i32_rejected", "f32_rejected").
#[test]
fn laplacian_keeps_the_f32_intermediate_and_canny_rejects_other_types() {
    /// splitmix64
    struct Rng(u64);
    impl Rng {
        fn below(&mut self, n: u64) -> i64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            ((z ^ (z >> 31)) % n) as i64
        }
    }
    fn fnv1a64(bytes: impl Iterator<Item = u8>) -> u64 {
        bytes.fold(0xcbf2_9ce4_8422_2325, |h, b| {
            (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3)
        })
    }
    const ROWS: usize = 36;
    const COLS: usize = 40;
    // Values in 0..65536: full-range noise, a ramp, and the ramp with 0 or 1 added.
    let image = |kind: &str, seed: u64| -> Vec<i64> {
        let mut rng = Rng(seed);
        let (a, b, base) = (rng.below(700) + 1, rng.below(700) + 1, rng.below(9000));
        let mut v = Vec::with_capacity(ROWS * COLS);
        for y in 0..ROWS as i64 {
            for x in 0..COLS as i64 {
                v.push(match kind {
                    "noise" => rng.below(65536),
                    "ramp" => base + a * x + b * y,
                    _ => base + a * x + b * y + rng.below(2),
                });
            }
        }
        v
    };

    #[rustfmt::skip]
    let expected: [(&str, i32, u64, u64); 9] = [
        // (image, ksize, i16 hash, u16 hash)
        ("noise", 5, 0x5148_ccdc_8da2_f427, 0x2ace_0db4_6944_c024),
        ("noise", 11, 0x63ee_8749_f866_eaf3, 0x63a5_257a_77f7_71f3),
        ("noise", 31, 0xbb1b_0b69_cca4_5bfd, 0x8133_6c6b_3df2_91fd),
        ("ramp", 5, 0xa1e4_c692_3361_6885, 0x7943_316e_7925_d87b),
        ("ramp", 11, 0x2beb_0a81_0044_d1d1, 0x3066_bf99_0185_79d1),
        ("ramp", 31, 0xa672_96e2_6de1_e321, 0x3538_5dae_e125_697d),
        ("noisy ramp", 5, 0xe258_cafa_9c0d_76e2, 0xaa22_60fc_b9f2_0601),
        ("noisy ramp", 11, 0xc87d_9af3_6af1_5494, 0x5b5d_e53d_10a0_3de6),
        ("noisy ramp", 31, 0x73b3_4568_c942_58fd, 0xf86a_302a_a5a0_d627),
    ];
    let mut failed = Vec::new();
    for (i, (kind, ksize, i16_hash, u16_hash)) in expected.into_iter().enumerate() {
        let v = image(kind, 100 + i as u64);
        let s = v.iter().map(|&v| (v - 32768) as i16).collect();
        let s = Matrix::from_vec(ROWS, COLS, 1, s);
        let got = laplacian(&s, ksize, 1.0, 0.0, B101).unwrap();
        let got = fnv1a64(got.data.iter().flat_map(|v| v.to_le_bytes()));
        if got != i16_hash {
            failed.push(format!("laplacian i16 {kind} k{ksize}: {got:#018x}"));
        }
        let u = v.iter().map(|&v| v as u16).collect();
        let u = Matrix::from_vec(ROWS, COLS, 1, u);
        let got = laplacian(&u, ksize, 1.0, 0.0, B101).unwrap();
        let got = fnv1a64(got.data.iter().flat_map(|v| v.to_le_bytes()));
        if got != u16_hash {
            failed.push(format!("laplacian u16 {kind} k{ksize}: {got:#018x}"));
        }
    }

    // canny: 0 or 2 on a 2^24 baseline in i32 and f32, rejected.
    for aperture in [5, 7] {
        let mut rng = Rng(200 + aperture as u64);
        let v: Vec<i32> = (0..ROWS * COLS)
            .map(|_| 16_777_216 + 2 * rng.below(2) as i32)
            .collect();
        let (low, high) = (30.0 * aperture as f64, 60.0 * aperture as f64);
        let f = Matrix::from_vec(ROWS, COLS, 1, v.iter().map(|&v| v as f32).collect());
        let s = Matrix::from_vec(ROWS, COLS, 1, v);
        if !matches!(
            canny(&s, low, high, aperture, false),
            Err(PureCvError::InvalidInput(_))
        ) {
            failed.push(format!("canny i32 k{aperture}: not rejected"));
        }
        if !matches!(
            canny(&f, low, high, aperture, false),
            Err(PureCvError::InvalidInput(_))
        ) {
            failed.push(format!("canny f32 k{aperture}: not rejected"));
        }
    }
    assert!(failed.is_empty(), "changed since 14bdcf6: {failed:#?}");
}

/// OpenCV: `saturate_cast` to the destination depth (u8 values above 255 become 255; with a
/// fractional scale the value is rounded).
#[test]
fn sobel_and_laplacian_integer_outputs_saturate() {
    let src = pattern_u8(8, 8, 1);
    let s = sobel(&src, 1, 0, 3, 1.0, 0.0, B101).unwrap();
    assert_eq!(
        s.data,
        OCV_DERIVATIVES_SOBEL_U8_DX1_K3_DDEPTH_SAME.to_vec(),
        "sobel u8"
    );
    let l = laplacian(&src, 1, 1.0, 0.0, B101).unwrap();
    assert_eq!(
        l.data,
        OCV_DERIVATIVES_LAPLACIAN_U8_K1_SAME.to_vec(),
        "laplacian u8"
    );
    let src16 = src.convert_to::<i16>().unwrap();
    let r = sobel(&src16, 1, 0, 3, 0.3, 0.5, B101).unwrap();
    assert_eq!(
        r.data,
        OCV_DERIVATIVES_SOBEL_U8_DX1_K3_SCALE0_3_DELTA0_5_16S.to_vec(),
        "i16 scaled"
    );
}

// ---------------------------------------------------------------------------------------
// get_structuring_element / erode / dilate / morphology_ex (imgproc_filter.py,
// "get_structuring_element", "morphology")
// ---------------------------------------------------------------------------------------

#[test]
fn get_structuring_element_rect_and_cross_match_opencv() {
    for (shape, prefix) in [(MorphShapes::Rect, "rect"), (MorphShapes::Cross, "cross")] {
        for ((w, h), expected) in [
            (
                (3, 3),
                if prefix == "rect" {
                    OCV_GET_STRUCTURING_ELEMENT_RECT_3X3.to_vec()
                } else {
                    OCV_GET_STRUCTURING_ELEMENT_CROSS_3X3.to_vec()
                },
            ),
            (
                (5, 5),
                if prefix == "rect" {
                    OCV_GET_STRUCTURING_ELEMENT_RECT_5X5.to_vec()
                } else {
                    OCV_GET_STRUCTURING_ELEMENT_CROSS_5X5.to_vec()
                },
            ),
            (
                (7, 3),
                if prefix == "rect" {
                    OCV_GET_STRUCTURING_ELEMENT_RECT_7X3.to_vec()
                } else {
                    OCV_GET_STRUCTURING_ELEMENT_CROSS_7X3.to_vec()
                },
            ),
            (
                (6, 4),
                if prefix == "rect" {
                    OCV_GET_STRUCTURING_ELEMENT_RECT_6X4.to_vec()
                } else {
                    OCV_GET_STRUCTURING_ELEMENT_CROSS_6X4.to_vec()
                },
            ),
        ] {
            let k = get_structuring_element(shape, Size::new(w, h), anchor()).unwrap();
            assert_eq!(k.data, expected, "{prefix} {w}x{h}");
        }
    }
    let c =
        get_structuring_element(MorphShapes::Cross, Size::new(5, 5), Point2i::new(1, 1)).unwrap();
    assert_eq!(
        c.data,
        OCV_GET_STRUCTURING_ELEMENT_CROSS_5X5_ANCHOR11.to_vec(),
        "cross anchor (1,1)"
    );
    let e = get_structuring_element(MorphShapes::Ellipse, Size::new(3, 3), anchor()).unwrap();
    assert_eq!(
        e.data,
        OCV_GET_STRUCTURING_ELEMENT_ELLIPSE_3X3.to_vec(),
        "ellipse 3x3"
    );
}

/// OpenCV rounds the half-width of each ellipse row (`saturate_cast<int>`); purecv truncates.
#[test]
fn get_structuring_element_ellipse_rounds_row_width() {
    let e5 = get_structuring_element(MorphShapes::Ellipse, Size::new(5, 5), anchor()).unwrap();
    assert_eq!(
        e5.data,
        OCV_GET_STRUCTURING_ELEMENT_ELLIPSE_5X5.to_vec(),
        "5x5"
    );
    let e9 = get_structuring_element(MorphShapes::Ellipse, Size::new(9, 9), anchor()).unwrap();
    assert_eq!(
        e9.data,
        OCV_GET_STRUCTURING_ELEMENT_ELLIPSE_9X9.to_vec(),
        "9x9"
    );
}

/// `imgproc_morph_kernels.py`, `ellipse`: every size from 1x1 to 15x15 (odd, even and
/// non-square), so each row's rounded half-width is pinned.
#[test]
fn get_structuring_element_ellipse_sweep_matches_opencv() {
    for &(w, h, expected) in ocv_morph_kernels::ELLIPSE {
        let e = get_structuring_element(MorphShapes::Ellipse, Size::new(w, h), anchor()).unwrap();
        let got: String = e
            .data
            .iter()
            .map(|&v| if v != 0 { '1' } else { '0' })
            .collect();
        assert_eq!(got, expected, "{w}x{h}");
    }
}

/// `imgproc_morph_kernels.py`, `empty_kernel`: OpenCV replaces an empty kernel by a
/// `(1 + 2 * iterations)`-square rectangle and runs one pass.
#[test]
fn erode_dilate_empty_kernel_match_opencv() {
    let src = pattern_u8(8, 8, 1);
    let empty = Matrix::<u8>::new(0, 0, 1);
    for (is_erode, iterations, border, expected) in ocv_morph_kernels::EMPTY_KERNEL {
        let b = match *border {
            "Constant" => BorderTypes::Constant,
            "Replicate" => BorderTypes::Replicate,
            _ => B101,
        };
        let got = if *is_erode {
            erode(&src, &empty, anchor(), *iterations, b)
        } else {
            dilate(&src, &empty, anchor(), *iterations, b)
        }
        .unwrap();
        assert_eq!(
            got.data,
            expected.to_vec(),
            "erode {is_erode} it {iterations} {border}"
        );
    }
}

/// Min/max filters match on u8 and f32, for every border, anchor and iteration count tried.
/// `BorderTypes::Constant` matches OpenCV's default `morphologyDefaultBorderValue()`.
#[test]
fn erode_dilate_match_opencv() {
    let src = pattern_u8(8, 8, 1);
    let k3 = get_structuring_element(MorphShapes::Rect, Size::new(3, 3), anchor()).unwrap();
    let kc = get_structuring_element(MorphShapes::Cross, Size::new(3, 3), anchor()).unwrap();
    let c = BorderTypes::Constant;
    let cases: [(&str, Matrix<u8>, Vec<u8>); 9] = [
        (
            "erode rect",
            erode(&src, &k3, anchor(), 1, c).unwrap(),
            OCV_MORPHOLOGY_ERODE_U8_RECT3.to_vec(),
        ),
        (
            "dilate rect",
            dilate(&src, &k3, anchor(), 1, c).unwrap(),
            OCV_MORPHOLOGY_DILATE_U8_RECT3.to_vec(),
        ),
        (
            "erode cross",
            erode(&src, &kc, anchor(), 1, c).unwrap(),
            OCV_MORPHOLOGY_ERODE_U8_CROSS3.to_vec(),
        ),
        (
            "erode iter2",
            erode(&src, &k3, anchor(), 2, c).unwrap(),
            OCV_MORPHOLOGY_ERODE_U8_RECT3_ITER2.to_vec(),
        ),
        (
            "erode iter2 replicate",
            erode(&src, &k3, anchor(), 2, BorderTypes::Replicate).unwrap(),
            OCV_MORPHOLOGY_ERODE_U8_RECT3_ITER2_REPLICATE.to_vec(),
        ),
        (
            "erode replicate",
            erode(&src, &k3, anchor(), 1, BorderTypes::Replicate).unwrap(),
            OCV_MORPHOLOGY_ERODE_U8_RECT3_REPLICATE.to_vec(),
        ),
        (
            "erode reflect101",
            erode(&src, &k3, anchor(), 1, B101).unwrap(),
            OCV_MORPHOLOGY_ERODE_U8_RECT3_REFLECT101.to_vec(),
        ),
        (
            "erode anchor (0,0)",
            erode(&src, &k3, Point2i::new(0, 0), 1, c).unwrap(),
            OCV_MORPHOLOGY_ERODE_U8_RECT3_ANCHOR00.to_vec(),
        ),
        (
            "erode iter0",
            erode(&src, &k3, anchor(), 0, c).unwrap(),
            OCV_MORPHOLOGY_ERODE_U8_RECT3_ITER0.to_vec(),
        ),
    ];
    for (what, dst, expected) in cases {
        assert_eq!(dst.data, expected, "{what}");
    }
    let f = erode(&to_f32(&src), &k3, anchor(), 1, c).unwrap();
    assert_close(&f.data, &OCV_MORPHOLOGY_ERODE_F32_RECT3, 0.0, "erode f32");
}

/// Multi-channel u8 erode matches, but panics with `--features simd` (separable SIMD path).
#[test]
fn erode_multichannel_matches_opencv() {
    let src = pattern_u8(6, 7, 3);
    let k3 = get_structuring_element(MorphShapes::Rect, Size::new(3, 3), anchor()).unwrap();
    let dst = erode(&src, &k3, anchor(), 1, BorderTypes::Constant).unwrap();
    assert_eq!(dst.data, OCV_MORPHOLOGY_ERODE_U8C3_RECT3.to_vec());
}

#[test]
fn morphology_ex_matches_opencv() {
    let src = pattern_u8(8, 8, 1);
    let k3 = get_structuring_element(MorphShapes::Rect, Size::new(3, 3), anchor()).unwrap();
    let c = BorderTypes::Constant;
    for (op, iterations, expected) in [
        (
            MorphTypes::Open,
            1,
            OCV_MORPHOLOGY_MORPH_OPEN_U8_RECT3.to_vec(),
        ),
        (
            MorphTypes::Close,
            1,
            OCV_MORPHOLOGY_MORPH_CLOSE_U8_RECT3.to_vec(),
        ),
        (
            MorphTypes::Gradient,
            1,
            OCV_MORPHOLOGY_MORPH_GRADIENT_U8_RECT3.to_vec(),
        ),
        (
            MorphTypes::TopHat,
            1,
            OCV_MORPHOLOGY_MORPH_TOPHAT_U8_RECT3.to_vec(),
        ),
        (
            MorphTypes::BlackHat,
            1,
            OCV_MORPHOLOGY_MORPH_BLACKHAT_U8_RECT3.to_vec(),
        ),
        (
            MorphTypes::Open,
            2,
            OCV_MORPHOLOGY_MORPH_OPEN_U8_RECT3_ITER2.to_vec(),
        ),
    ] {
        let dst = morphology_ex(&src, op, &k3, anchor(), iterations, c).unwrap();
        assert_eq!(dst.data, expected, "{op:?} x{iterations}");
    }
}

// ---------------------------------------------------------------------------------------
// threshold (imgproc_filter.py, "threshold")
// ---------------------------------------------------------------------------------------

#[test]
fn threshold_f32_matches_opencv() {
    let src = to_f32(&pattern_u8(8, 8, 1));
    for (ty, expected) in [
        (
            ThresholdTypes::THRESH_BINARY,
            OCV_THRESHOLD_F32_BINARY_T127_5_M200_1,
        ),
        (
            ThresholdTypes::THRESH_BINARY_INV,
            OCV_THRESHOLD_F32_BINARY_INV_T127_5_M200_1,
        ),
        (
            ThresholdTypes::THRESH_TRUNC,
            OCV_THRESHOLD_F32_TRUNC_T127_5_M200_1,
        ),
        (
            ThresholdTypes::THRESH_TOZERO,
            OCV_THRESHOLD_F32_TOZERO_T127_5_M200_1,
        ),
        (
            ThresholdTypes::THRESH_TOZERO_INV,
            OCV_THRESHOLD_F32_TOZERO_INV_T127_5_M200_1,
        ),
    ] {
        let (ret, dst) = threshold(&src, 127.5, 200.0, ty).unwrap();
        assert_eq!(ret, 127.5, "{ty:?} returned threshold");
        assert_close(&dst.data, &expected, 0.0, &format!("{ty:?}"));
    }
}

/// On u8 the five types write the same pixels as OpenCV (the returned threshold differs, see
/// the ignored test below).
#[test]
fn threshold_u8_pixels_match_opencv() {
    let src = pattern_u8(8, 8, 1);
    for (ty, expected) in [
        (
            ThresholdTypes::THRESH_BINARY,
            OCV_THRESHOLD_U8_BINARY_T127_5_M200_1.to_vec(),
        ),
        (
            ThresholdTypes::THRESH_BINARY_INV,
            OCV_THRESHOLD_U8_BINARY_INV_T127_5_M200_1.to_vec(),
        ),
        (
            ThresholdTypes::THRESH_TRUNC,
            OCV_THRESHOLD_U8_TRUNC_T127_5_M200_1.to_vec(),
        ),
        (
            ThresholdTypes::THRESH_TOZERO,
            OCV_THRESHOLD_U8_TOZERO_T127_5_M200_1.to_vec(),
        ),
        (
            ThresholdTypes::THRESH_TOZERO_INV,
            OCV_THRESHOLD_U8_TOZERO_INV_T127_5_M200_1.to_vec(),
        ),
    ] {
        let (_, dst) = threshold(&src, 127.5, 200.0, ty).unwrap();
        assert_eq!(dst.data, expected, "{ty:?}");
    }
}

/// A threshold below 0 sets every pixel to maxval. The u8 SIMD kernel clamps the threshold to
/// [0, 255] first, so with `--features simd` pixels equal to 0 stay 0.
#[test]
fn threshold_u8_negative_thresh_matches_opencv() {
    let src = pattern_u8(8, 8, 1);
    let (_, dst) = threshold(&src, -1.0, 200.0, ThresholdTypes::THRESH_BINARY).unwrap();
    assert_eq!(dst.data, OCV_THRESHOLD_U8_BINARY_T_1_0_M200_1.to_vec());
}

/// OpenCV, integer depths: `thresh = cvFloor(thresh)` (and that value is returned),
/// `maxval = saturate_cast(cvRound(maxval))`. Flipped by the fix for #235; the integer
/// truncation it also hits is #157.
#[test]
fn threshold_integer_floors_thresh_and_rounds_maxval() {
    let src = pattern_u8(8, 8, 1);
    let (ret, _) = threshold(&src, 127.5, 200.0, ThresholdTypes::THRESH_BINARY).unwrap();
    assert_eq!(ret, 127.0, "returned threshold");
    for (maxval, expected) in [(254.6, 255u8), (1.5, 2), (300.0, 255)] {
        let (_, dst) = threshold(&src, 100.0, maxval, ThresholdTypes::THRESH_BINARY).unwrap();
        assert_eq!(*dst.data.iter().max().unwrap(), expected, "maxval {maxval}");
    }
    let i16src = Matrix::from_vec(8, 8, 1, src.data.iter().map(|&v| v as i16 - 100).collect());
    let (_, dst) = threshold(&i16src, 20.5, 90.6, ThresholdTypes::THRESH_BINARY).unwrap();
    assert_eq!(
        dst.data,
        OCV_THRESHOLD_I16_BINARY_T20_5_M90_6_1.to_vec(),
        "i16"
    );
}

/// `imgproc_threshold.py`: `((x*x + 7*y*x + 3*y) * 37) % 256` on 4x80 (every u8 value).
fn threshold_wide_u8() -> Matrix<u8> {
    let mut data = Vec::with_capacity(4 * 80);
    for y in 0..4 {
        for x in 0..80 {
            data.push((((x * x + 7 * y * x + 3 * y) * 37) % 256) as u8);
        }
    }
    Matrix::from_vec(4, 80, 1, data)
}

/// `imgproc_threshold.py`: a histogram peaked right of centre (the triangle method's
/// flipped branch).
fn threshold_skewed_u8() -> Matrix<u8> {
    let mut data = Vec::with_capacity(4 * 80);
    for y in 0..4 {
        for x in 0..80 {
            let v = if (x + y) % 5 == 0 {
                (x * 7 + y * 13) % 120
            } else {
                200 + (x + 3 * y) % 40
            };
            data.push(v as u8);
        }
    }
    Matrix::from_vec(4, 80, 1, data)
}

/// `sum((i + 1) * (v - min)) mod 2^32`, the script's checksum.
fn threshold_checksum<T: Copy + Into<i64>>(data: &[T], min: i64) -> u32 {
    data.iter().enumerate().fold(0_u32, |acc, (i, &v)| {
        acc.wrapping_add((i as u32 + 1).wrapping_mul((v.into() - min) as u32))
    })
}

/// #235 on rows of 80 elements (the u8 SIMD lanes): floored thresh, rounded and saturated
/// maxval, TRUNC writing the floored thresh and the out-of-range shortcuts, on u8, i16 and
/// u16 with the five types (`fixed`).
#[test]
fn threshold_integer_depths_wide_rows_match_opencv() {
    let u8src = threshold_wide_u8();
    let i16src = Matrix::from_vec(
        4,
        80,
        1,
        u8src.data.iter().map(|&v| v as i16 * 127 - 16000).collect(),
    );
    let u16src = Matrix::from_vec(
        4,
        80,
        1,
        u8src.data.iter().map(|&v| v as u16 * 257).collect(),
    );
    for &(depth, ty, t, m, ret, sum) in ocv_threshold::FIXED {
        let ctx = format!("{depth} {ty:?} t {t} m {m}");
        let (got_ret, got_sum) = match depth {
            "u8" => {
                let (r, d) = threshold(&u8src, t, m, ty).unwrap();
                (r, threshold_checksum(&d.data, 0))
            }
            "i16" => {
                let (r, d) = threshold(&i16src, t, m, ty).unwrap();
                (r, threshold_checksum(&d.data, i16::MIN as i64))
            }
            _ => {
                let (r, d) = threshold(&u16src, t, m, ty).unwrap();
                (r, threshold_checksum(&d.data, 0))
            }
        };
        assert_eq!(got_ret, ret, "returned thresh, {ctx}");
        assert_eq!(got_sum, sum, "checksum, {ctx}");
    }
    let (r, d) = threshold(&u8src, -1.0, 200.0, ThresholdTypes::THRESH_BINARY).unwrap();
    assert_eq!(r, ocv_threshold::FULL_U8_BINARY_T_1_M200_RET);
    assert_eq!(d.data, ocv_threshold::FULL_U8_BINARY_T_1_M200.to_vec());
}

/// `THRESH_OTSU` (u8, u16) and `THRESH_TRIANGLE` (u8, both histogram orientations) through
/// `threshold_with` (`auto`).
#[test]
fn threshold_with_otsu_and_triangle_match_opencv() {
    let u8src = threshold_wide_u8();
    let skew = threshold_skewed_u8();
    let u16src = Matrix::from_vec(
        4,
        80,
        1,
        u8src.data.iter().map(|&v| v as u16 * 257).collect(),
    );
    for &(img, method, ty, m, ret, sum) in ocv_threshold::AUTO {
        let auto = if method == "otsu" {
            AutoThreshold::Otsu
        } else {
            AutoThreshold::Triangle
        };
        let ctx = format!("{img} {method} {ty:?}");
        let (got_ret, got_sum) = match img {
            "u16" => {
                let (r, d) = threshold_with(&u16src, 0.0, m, ty, auto).unwrap();
                (r, threshold_checksum(&d.data, 0))
            }
            _ => {
                let src = if img == "u8" { &u8src } else { &skew };
                let (r, d) = threshold_with(src, 0.0, m, ty, auto).unwrap();
                (r, threshold_checksum(&d.data, 0))
            }
        };
        assert_eq!(got_ret, ret, "returned thresh, {ctx}");
        assert_eq!(got_sum, sum, "checksum, {ctx}");
    }
    let (r, d) = threshold_with(
        &skew,
        0.0,
        255.0,
        ThresholdTypes::THRESH_BINARY,
        AutoThreshold::Triangle,
    )
    .unwrap();
    assert_eq!(r, ocv_threshold::FULL_SKEW_TRIANGLE_BINARY_RET);
    assert_eq!(d.data, ocv_threshold::FULL_SKEW_TRIANGLE_BINARY.to_vec());
}

/// `imgproc_threshold.py`, `rejected`: OpenCV rejects `CV_8S` and `CV_32S`, Otsu on
/// anything but single-channel u8/u16 and the triangle method on anything but
/// single-channel u8.
#[test]
fn threshold_rejects_what_opencv_rejects() {
    let u8src = threshold_wide_u8();
    let b = ThresholdTypes::THRESH_BINARY;
    let i8src = Matrix::from_vec(4, 80, 1, u8src.data.iter().map(|&v| v as i8).collect());
    assert!(threshold(&i8src, 10.0, 20.0, b).is_err(), "i8");
    let i32src = Matrix::from_vec(4, 80, 1, u8src.data.iter().map(|&v| v as i32).collect());
    assert!(threshold(&i32src, 10.0, 20.0, b).is_err(), "i32");
    let c3 = Matrix::from_vec(
        4,
        80,
        3,
        u8src.data.iter().flat_map(|&v| [v, v, v]).collect(),
    );
    assert!(
        threshold_with(&c3, 0.0, 255.0, b, AutoThreshold::Otsu).is_err(),
        "otsu u8c3"
    );
    let f32src = to_f32(&u8src);
    assert!(
        threshold_with(&f32src, 0.0, 255.0, b, AutoThreshold::Otsu).is_err(),
        "otsu f32"
    );
    let i16src = Matrix::from_vec(4, 80, 1, u8src.data.iter().map(|&v| v as i16).collect());
    assert!(
        threshold_with(&i16src, 0.0, 255.0, b, AutoThreshold::Otsu).is_err(),
        "otsu i16"
    );
    let u16src = Matrix::from_vec(4, 80, 1, u8src.data.iter().map(|&v| v as u16).collect());
    assert!(
        threshold_with(&u16src, 0.0, 255.0, b, AutoThreshold::Triangle).is_err(),
        "triangle u16"
    );
}

// ---------------------------------------------------------------------------------------
// resize (imgproc_geom.py, "resize")
// ---------------------------------------------------------------------------------------

/// Matches where no fixed-point rounding is involved: 2x downscale (OpenCV switches to
/// INTER_AREA, an exact average), the identity, and two small cases.
#[test]
fn resize_u8_matches_opencv_on_exact_cases() {
    let src = pattern_u8(8, 8, 1);
    let src5 = pattern_u8(5, 5, 1);
    let src3 = pattern_u8(6, 7, 3);
    assert_eq!(
        resize(&src, Size::new(4, 4)).unwrap().data,
        OCV_RESIZE_U8_8X8_TO_4X4_LINEAR_IS_AREA.to_vec()
    );
    assert_eq!(
        resize(&src, Size::new(8, 8)).unwrap().data,
        OCV_RESIZE_U8_8X8_TO_8X8_IDENTITY.to_vec()
    );
    assert_eq!(
        resize(&src5, Size::new(3, 3)).unwrap().data,
        OCV_RESIZE_U8_5X5_TO_3X3_LINEAR.to_vec()
    );
    assert_eq!(
        resize(&src3, Size::new(4, 3)).unwrap().data,
        OCV_RESIZE_U8C3_TO_4X3_LINEAR.to_vec()
    );
}

/// OpenCV's 8U INTER_LINEAR uses 11-bit fixed-point coefficients (#236).
#[test]
fn resize_u8_linear_matches_opencv_fixed_point() {
    // imgproc_geom.py: resize.u8_8x8_to_5x5_linear, u8_5x5_to_7x7_linear
    let src = pattern_u8(8, 8, 1);
    assert_eq!(
        resize(&src, Size::new(5, 5)).unwrap().data,
        OCV_RESIZE_U8_8X8_TO_5X5_LINEAR.to_vec()
    );
    let src5 = pattern_u8(5, 5, 1);
    assert_eq!(
        resize(&src5, Size::new(7, 7)).unwrap().data,
        OCV_RESIZE_U8_5X5_TO_7X7_LINEAR.to_vec()
    );
}

/// Float outputs are not rounded (#236).
#[test]
fn resize_f32_keeps_fractions() {
    // imgproc_geom.py: resize.f32_8x8_to_5x5_linear
    let src = to_f32(&pattern_u8(8, 8, 1));
    let dst = resize(&src, Size::new(5, 5)).unwrap();
    assert_close(
        &dst.data,
        &OCV_RESIZE_F32_8X8_TO_5X5_LINEAR,
        1e-5,
        "f32 8x8 -> 5x5",
    );
}

fn map_u8<U>(m: &Matrix<u8>, f: impl Fn(u8) -> U) -> Matrix<U>
where
    U: Clone + Copy + Default,
{
    Matrix::from_vec(
        m.rows,
        m.cols,
        m.channels,
        m.data.iter().map(|&v| f(v)).collect(),
    )
}

/// More INTER_LINEAR cases: an upscale wider than one 8-lane vector, and f32 bit for bit.
#[test]
fn resize_linear_more_cases_match_opencv() {
    // imgproc_geom.py: resize.u8_8x8_to_11x13_linear
    let src = pattern_u8(8, 8, 1);
    assert_eq!(
        resize(&src, Size::new(11, 13)).unwrap().data,
        OCV_RESIZE_U8_8X8_TO_11X13_LINEAR.to_vec()
    );
    // imgproc_geom.py: resize.f32_8x8_to_5x5_linear, f32_5x5_to_7x7_linear
    let dst = resize(&to_f32(&src), Size::new(5, 5)).unwrap();
    assert_eq!(dst.data, OCV_RESIZE_F32_8X8_TO_5X5_LINEAR.to_vec());
    let dst = resize(&to_f32(&pattern_u8(5, 5, 1)), Size::new(7, 7)).unwrap();
    assert_eq!(dst.data, OCV_RESIZE_F32_5X5_TO_7X7_LINEAR.to_vec());
}

/// `u16` and `i16` blend in `float` and round with `saturate_cast`; `f64` blends in `double`
/// with `float` coefficients.
#[test]
fn resize_16bit_and_f64_linear_match_opencv() {
    let img8 = pattern_u8(8, 8, 1);
    let lin = InterpolationFlags::Linear;
    // imgproc_geom.py: resize.i16_8x8_to_5x5_linear (src_i16 = img8 * 129 - 16000)
    let i16src = map_u8(&img8, |v| v as i16 * 129 - 16000);
    assert_eq!(
        resize_with(&i16src, Size::new(5, 5), 0.0, 0.0, lin)
            .unwrap()
            .data,
        OCV_RESIZE_I16_8X8_TO_5X5_LINEAR.to_vec()
    );
    // imgproc_geom.py: resize.u16_8x8_to_5x5_linear (src_u16 = img8 * 257)
    let u16src = map_u8(&img8, |v| v as u16 * 257);
    assert_eq!(
        resize_with(&u16src, Size::new(5, 5), 0.0, 0.0, lin)
            .unwrap()
            .data,
        OCV_RESIZE_U16_8X8_TO_5X5_LINEAR.to_vec()
    );
    // imgproc_geom.py: resize.f64_8x8_to_5x5_linear
    let f64src = map_u8(&img8, f64::from);
    assert_eq!(
        resize_with(&f64src, Size::new(5, 5), 0.0, 0.0, lin)
            .unwrap()
            .data,
        OCV_RESIZE_F64_8X8_TO_5X5_LINEAR.to_vec()
    );
}

/// An exact 2x downscale with INTER_LINEAR runs `resizeAreaFast_`: `(sum + 2) >> 2` for 1, 3 and
/// 4 channels, `saturate_cast(sum * 0.25f)` otherwise, the mean for floats, and partial windows
/// when `fx = 0.5` rounds an odd side up.
#[test]
fn resize_exact_2x_area_switch_matches_opencv() {
    let img8 = pattern_u8(8, 8, 1);
    // imgproc_geom.py: resize.f32_8x8_to_4x4_linear_is_area
    assert_eq!(
        resize(&to_f32(&img8), Size::new(4, 4)).unwrap().data,
        OCV_RESIZE_F32_8X8_TO_4X4_LINEAR_IS_AREA.to_vec()
    );
    // imgproc_geom.py: resize.u8c2_8x8_to_4x4_linear_is_area
    assert_eq!(
        resize(&pattern_u8(8, 8, 2), Size::new(4, 4)).unwrap().data,
        OCV_RESIZE_U8C2_8X8_TO_4X4_LINEAR_IS_AREA.to_vec()
    );
    // imgproc_geom.py: resize.i16_8x8_to_4x4_linear_is_area
    let i16src = map_u8(&img8, |v| v as i16 * 129 - 16000);
    assert_eq!(
        resize(&i16src, Size::new(4, 4)).unwrap().data,
        OCV_RESIZE_I16_8X8_TO_4X4_LINEAR_IS_AREA.to_vec()
    );
    // imgproc_geom.py: resize.u8_7x7_fx0.5_fy0.5 (3.5 -> 4: the last row and column average
    // the pixels the window still covers)
    let dst = resize_with(
        &pattern_u8(7, 7, 1),
        Size::new(0, 0),
        0.5,
        0.5,
        InterpolationFlags::Linear,
    )
    .unwrap();
    assert_eq!((dst.rows, dst.cols), (4, 4));
    assert_eq!(dst.data, OCV_RESIZE_U8_7X7_FX0_5_FY0_5.to_vec());
}

/// f32 exact 2x: `ResizeAreaFastVec_SIMD_32f` sums `(a + b) + (c + d)` on whole 4-lane chunks
/// (1 channel: the first `w / 4 * 4` columns; 4 channels: every column), the scalar tail
/// `((a + b) + c) + d`. Inputs `pattern / 7` are not exact in `f32`, so the orders differ.
#[test]
fn resize_f32_exact_2x_follows_opencv_simd_order() {
    let div7 = |m: &Matrix<u8>| map_u8(m, |v| v as f32 / 7.0f32);
    // imgproc_geom.py: resize.f32_div7_8x18_to_9x4_is_area (8 SIMD columns, 1 tail column)
    let dst = resize(&div7(&pattern_u8(8, 18, 1)), Size::new(9, 4)).unwrap();
    assert_eq!(
        dst.data.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        OCV_RESIZE_F32_DIV7_8X18_TO_9X4_IS_AREA
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>()
    );
    // imgproc_geom.py: resize.f32c4_div7_6x10_to_5x3_is_area
    let dst = resize(&div7(&pattern_u8(6, 10, 4)), Size::new(5, 3)).unwrap();
    assert_eq!(
        dst.data.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        OCV_RESIZE_F32C4_DIV7_6X10_TO_5X3_IS_AREA
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>()
    );
}

/// `cv::resize(src, Size(), fx, fy)`: the size is `saturate_cast<int>(src * f)` (half to even)
/// and the sampling uses `1/f`; an explicit `dsize` ignores `fx`/`fy`.
#[test]
fn resize_with_fx_fy_matches_opencv() {
    let img8 = pattern_u8(8, 8, 1);
    let lin = InterpolationFlags::Linear;
    let zero = Size::new(0, 0);
    // imgproc_geom.py: resize.u8_fx0.5_fy0.5
    let dst = resize_with(&img8, zero, 0.5, 0.5, lin).unwrap();
    assert_eq!(dst.data, OCV_RESIZE_U8_FX0_5_FY0_5.to_vec());
    // imgproc_geom.py: resize.u8_fx0.6_fy0.6, u8_fx0.6_fy0.6_dsize
    let dst = resize_with(&img8, zero, 0.6, 0.6, lin).unwrap();
    assert_eq!([dst.rows, dst.cols], OCV_RESIZE_U8_FX0_6_FY0_6_DSIZE);
    assert_eq!(dst.data, OCV_RESIZE_U8_FX0_6_FY0_6.to_vec());
    // imgproc_geom.py: resize.u8_fx0.3125_fy0.4375, u8_fx0.3125_fy0.4375_dsize
    let dst = resize_with(&img8, zero, 0.3125, 0.4375, lin).unwrap();
    assert_eq!([dst.rows, dst.cols], OCV_RESIZE_U8_FX0_3125_FY0_4375_DSIZE);
    assert_eq!(dst.data, OCV_RESIZE_U8_FX0_3125_FY0_4375.to_vec());
    // imgproc_geom.py: resize.u8_5x5_fx0.5_fy0.5 (2.5 -> 2, then the 2x INTER_AREA switch)
    let dst = resize_with(&pattern_u8(5, 5, 1), zero, 0.5, 0.5, lin).unwrap();
    assert_eq!(dst.data, OCV_RESIZE_U8_5X5_FX0_5_FY0_5.to_vec());
    // imgproc_geom.py: resize.u8_dsize5x0_fx0.5_fy0.5 (a zero on one side is enough for
    // fx/fy to decide both)
    let dst = resize_with(&img8, Size::new(5, 0), 0.5, 0.5, lin).unwrap();
    assert_eq!(dst.data, OCV_RESIZE_U8_DSIZE5X0_FX0_5_FY0_5.to_vec());
    // imgproc_geom.py: resize.u8_dsize_with_fx_ignored
    let dst = resize_with(&img8, Size::new(5, 5), 3.0, 3.0, lin).unwrap();
    assert_eq!(dst.data, OCV_RESIZE_U8_DSIZE_WITH_FX_IGNORED.to_vec());
}

/// `fx`/`fy` must be positive when `dsize` has a zero side, and the result must not be empty.
#[test]
fn resize_with_rejects_like_opencv() {
    let img8 = pattern_u8(8, 8, 1);
    let lin = InterpolationFlags::Linear;
    let zero = Size::new(0, 0);
    // imgproc_geom.py: resize.u8_fx0_dsize0 ("cv2.error: -215 inv_scale_x > 0")
    assert!(resize_with(&img8, zero, 0.0, 0.5, lin).is_err());
    // imgproc_geom.py: resize.u8_fy_negative ("cv2.error: -215 inv_scale_y > 0")
    assert!(resize_with(&img8, zero, 0.5, -1.0, lin).is_err());
    // imgproc_geom.py: resize.u8_fx0.0625_fy1_empty ("cv2.error: -215 !dsize.empty()",
    // 8 * 0.0625 = 0.5 rounds to 0)
    assert!(resize_with(&img8, zero, 0.0625, 1.0, lin).is_err());
    // imgproc_geom.py: resize.u8_fx_nan ("cv2.error: -215 inv_scale_x > 0")
    assert!(resize_with(&img8, zero, f64::NAN, 0.5, lin).is_err());
    // imgproc_geom.py: resize.u8_fx_inf ("cv2.error: -215 !dsize.empty()")
    assert!(resize_with(&img8, zero, f64::INFINITY, 1.0, lin).is_err());
    // imgproc_geom.py: resize.u8_empty_src ("cv2.error: -215 !ssize.empty()")
    let empty = Matrix::<u8>::new(0, 0, 1);
    assert!(resize_with(&empty, Size::new(4, 4), 0.0, 0.0, lin).is_err());
}

/// Passes before and after #236: `resize(src, 0x0)` is `fx = fy = 0`, which OpenCV rejects.
#[test]
fn resize_to_zero_size_is_err() {
    // imgproc_geom.py: resize.u8_to_0x0 ("cv2.error: -215 inv_scale_x > 0")
    let img8 = pattern_u8(8, 8, 1);
    assert!(resize(&img8, Size::new(0, 0)).is_err());
}

/// INTER_NEAREST is `resizeNN`: `sx = min(floor(x / inv_scale_x), cols - 1)`.
#[test]
fn resize_with_nearest_matches_opencv() {
    let img8 = pattern_u8(8, 8, 1);
    let nn = InterpolationFlags::Nearest;
    // imgproc_geom.py: resize.u8_8x8_to_5x5_nearest
    let dst = resize_with(&img8, Size::new(5, 5), 0.0, 0.0, nn).unwrap();
    assert_eq!(dst.data, OCV_RESIZE_U8_8X8_TO_5X5_NEAREST.to_vec());
    // imgproc_geom.py: resize.u8_8x8_to_11x13_nearest
    let dst = resize_with(&img8, Size::new(11, 13), 0.0, 0.0, nn).unwrap();
    assert_eq!(dst.data, OCV_RESIZE_U8_8X8_TO_11X13_NEAREST.to_vec());
    // imgproc_geom.py: resize.u8_fx1.75_fy1.25_nearest (8 * 1.75 = 14, 8 * 1.25 = 10)
    let dst = resize_with(&img8, Size::new(0, 0), 1.75, 1.25, nn).unwrap();
    assert_eq!((dst.rows, dst.cols), (10, 14));
    assert_eq!(dst.data, OCV_RESIZE_U8_FX1_75_FY1_25_NEAREST.to_vec());
}

/// `i8` and `i32` have no INTER_LINEAR entry in `hal::resize` but INTER_NEAREST copies any
/// depth. `u32`, `i64` and `u64` have no OpenCV depth.
#[test]
fn resize_depths_match_opencv() {
    let img8 = pattern_u8(8, 8, 1);
    let (lin, nn) = (InterpolationFlags::Linear, InterpolationFlags::Nearest);
    let s5 = Size::new(5, 5);
    // imgproc_geom.py: resize.i8_nearest (src = (img8 - 128) as i8)
    let i8src = map_u8(&img8, |v| (v as i16 - 128) as i8);
    assert_eq!(
        resize_with(&i8src, s5, 0.0, 0.0, nn).unwrap().data,
        OCV_RESIZE_I8_NEAREST.to_vec()
    );
    // imgproc_geom.py: resize.i32_nearest (src = img8 * 1000)
    let i32src = map_u8(&img8, |v| v as i32 * 1000);
    assert_eq!(
        resize_with(&i32src, s5, 0.0, 0.0, nn).unwrap().data,
        OCV_RESIZE_I32_NEAREST.to_vec()
    );
    // imgproc_geom.py: resize.i8_linear, i32_linear ("cv2.error: -215 func != 0")
    assert!(resize_with(&i8src, s5, 0.0, 0.0, lin).is_err());
    assert!(resize_with(&i32src, s5, 0.0, 0.0, lin).is_err());
    // imgproc_geom.py: resize.i8_8x8_to_4x4_linear ("cv2.error: -215 func != 0", no 8S
    // entry in the INTER_AREA table the exact 2x switch uses either)
    assert!(resize(&map_u8(&img8, |v| v as i8), Size::new(4, 4)).is_err());
    for mode in [lin, nn] {
        assert!(resize_with(&map_u8(&img8, u32::from), s5, 0.0, 0.0, mode).is_err());
        assert!(resize_with(&map_u8(&img8, i64::from), s5, 0.0, 0.0, mode).is_err());
        assert!(resize_with(&map_u8(&img8, u64::from), s5, 0.0, 0.0, mode).is_err());
    }
}

/// `InterpolationFlags` is `#[non_exhaustive]`: code outside purecv needs a wildcard arm.
#[test]
fn interpolation_flags_match_needs_a_wildcard_arm() {
    fn name(flag: InterpolationFlags) -> &'static str {
        match flag {
            InterpolationFlags::Nearest => "nearest",
            InterpolationFlags::Linear => "linear",
            _ => "other",
        }
    }
    assert_eq!(name(InterpolationFlags::Nearest), "nearest");
    assert_eq!(name(InterpolationFlags::Linear), "linear");
}

// ---------------------------------------------------------------------------------------
// remap / warp_perspective (imgproc_geom.py, "remap", "warp_perspective")
// ---------------------------------------------------------------------------------------

fn map8(f: impl Fn(f32, f32) -> f32) -> Matrix<f32> {
    let mut data = Vec::with_capacity(64);
    for y in 0..8 {
        for x in 0..8 {
            data.push(f(x as f32, y as f32));
        }
    }
    Matrix::from_vec(8, 8, 1, data)
}

/// Integer map offsets (every sample on a pixel) match for every border mode.
#[test]
fn remap_integer_maps_match_opencv() {
    let src = pattern_u8(8, 8, 1);
    let mx = map8(|x, _| x - 2.0);
    let my = map8(|_, y| y + 2.0);
    let bv = Scalar::all(9u8);
    let lin = InterpolationFlags::Linear;
    let nn = InterpolationFlags::Nearest;
    let cases: [(&str, Matrix<u8>, Vec<u8>); 8] = [
        (
            "linear constant",
            remap(&src, &mx, &my, lin, BorderTypes::Constant, bv).unwrap(),
            OCV_REMAP_U8_LINEAR_OUT_CONSTANT.to_vec(),
        ),
        (
            "nearest constant",
            remap(&src, &mx, &my, nn, BorderTypes::Constant, bv).unwrap(),
            OCV_REMAP_U8_NEAREST_OUT_CONSTANT.to_vec(),
        ),
        (
            "linear replicate",
            remap(&src, &mx, &my, lin, BorderTypes::Replicate, bv).unwrap(),
            OCV_REMAP_U8_LINEAR_OUT_REPLICATE.to_vec(),
        ),
        (
            "nearest replicate",
            remap(&src, &mx, &my, nn, BorderTypes::Replicate, bv).unwrap(),
            OCV_REMAP_U8_NEAREST_OUT_REPLICATE.to_vec(),
        ),
        (
            "linear reflect101",
            remap(&src, &mx, &my, lin, B101, bv).unwrap(),
            OCV_REMAP_U8_LINEAR_OUT_REFLECT101.to_vec(),
        ),
        (
            "nearest reflect101",
            remap(&src, &mx, &my, nn, B101, bv).unwrap(),
            OCV_REMAP_U8_NEAREST_OUT_REFLECT101.to_vec(),
        ),
        (
            "linear reflect",
            remap(&src, &mx, &my, lin, BorderTypes::Reflect, bv).unwrap(),
            OCV_REMAP_U8_LINEAR_FRAC_REFLECT.to_vec(),
        ),
        (
            "linear wrap",
            remap(&src, &mx, &my, lin, BorderTypes::Wrap, bv).unwrap(),
            OCV_REMAP_U8_LINEAR_FRAC_WRAP.to_vec(),
        ),
    ];
    for (what, dst, expected) in cases {
        assert_eq!(dst.data, expected, "{what}");
    }
}

/// OpenCV rounds map coordinates with `cvRound` (ties to even): 0.5 -> 0, 2.5 -> 2.
#[test]
fn remap_nearest_rounds_half_to_even() {
    let src = pattern_u8(8, 8, 1);
    let mx = map8(|x, _| x + 0.5);
    let my = map8(|_, y| y + 0.5);
    let dst = remap(
        &src,
        &mx,
        &my,
        InterpolationFlags::Nearest,
        BorderTypes::Constant,
        Scalar::all(9),
    )
    .unwrap();
    assert_eq!(dst.data, OCV_REMAP_U8_NEAREST_HALF_CONSTANT.to_vec());
}

/// Map coordinates that do not fit an `int` (NaN, the infinities, 1e10) become `INT_MIN` in
/// `cvRound` and -32768 as `short`, so they read before the first pixel, also for +inf and
/// 1e10; 40000 fits an `int` and saturates to 32767. Every source pixel is different.
#[test]
fn remap_nearest_far_and_nan_coordinates_match_opencv() {
    let src = Matrix::from_vec(4, 5, 1, (10u8..30).collect());
    let far = vec![
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        1e10,
        -1e10,
        40000.0,
        -40000.0,
        0.5,
        1.5,
        2.5,
        3.5,
        -0.5,
        -1.5,
    ];
    let far = Matrix::from_vec(1, 13, 1, far);
    let ones = Matrix::from_vec(1, 13, 1, vec![1.0f32; 13]);
    // imgproc_geom.py: "remap", u8_nearest_far_{x,y}_{constant,replicate,wrap}
    let cases = [
        (
            "x constant",
            &far,
            &ones,
            BorderTypes::Constant,
            [99, 99, 99, 99, 99, 99, 99, 15, 17, 17, 19, 15, 99],
        ),
        (
            "y constant",
            &ones,
            &far,
            BorderTypes::Constant,
            [99, 99, 99, 99, 99, 99, 99, 11, 21, 21, 99, 11, 99],
        ),
        (
            "x replicate",
            &far,
            &ones,
            BorderTypes::Replicate,
            [15, 15, 15, 15, 15, 19, 15, 15, 17, 17, 19, 15, 15],
        ),
        (
            "y replicate",
            &ones,
            &far,
            BorderTypes::Replicate,
            [11, 11, 11, 11, 11, 26, 11, 11, 21, 21, 26, 11, 11],
        ),
        (
            "x wrap",
            &far,
            &ones,
            BorderTypes::Wrap,
            [17, 17, 17, 17, 17, 17, 17, 15, 17, 17, 19, 15, 18],
        ),
        (
            "y wrap",
            &ones,
            &far,
            BorderTypes::Wrap,
            [11, 11, 11, 11, 11, 26, 11, 11, 21, 21, 11, 11, 21],
        ),
    ];
    let mut wrong = Vec::new();
    for (what, mx, my, border, expected) in cases {
        let nn = InterpolationFlags::Nearest;
        let dst = remap(&src, mx, my, nn, border, Scalar::all(99)).unwrap();
        if dst.data != expected {
            wrong.push(format!("{what}: {:?} vs OpenCV {expected:?}", dst.data));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// OpenCV quantises map coordinates to 1/32 pixel (INTER_BITS = 5) and, for 8U, blends with
/// 15-bit fixed-point weights; f32 keeps the unrounded blend of the 1/32 weights.
#[test]
fn remap_linear_quantises_coordinates() {
    let src = pattern_u8(8, 8, 1);
    let mx = map8(|x, _| x * 0.9 + 0.3);
    let my = map8(|_, y| y * 0.8 + 0.1);
    let u8dst = remap(
        &src,
        &mx,
        &my,
        InterpolationFlags::Linear,
        BorderTypes::Constant,
        Scalar::all(9),
    )
    .unwrap();
    assert_eq!(u8dst.data, OCV_REMAP_U8_LINEAR_FRAC_CONSTANT.to_vec(), "u8");
    let f = remap(
        &to_f32(&src),
        &mx,
        &my,
        InterpolationFlags::Linear,
        BorderTypes::Constant,
        Scalar::all(9.0),
    )
    .unwrap();
    assert_close(&f.data, &OCV_REMAP_F32_LINEAR_FRAC_CONSTANT, 1e-5, "f32");
}

fn m3(v: [f64; 9]) -> Matrix<f64> {
    Matrix::from_vec(3, 3, 1, v.to_vec())
}

#[test]
fn warp_perspective_identity_and_nearest_match_opencv() {
    let src = pattern_u8(8, 8, 1);
    let ident = m3([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
    let persp = m3([1.1, 0.1, -0.5, 0.05, 0.9, 0.3, 0.02, 0.01, 1.0]);
    let bv = Scalar::all(9u8);
    let sz = Size2i::new(8, 8);
    let lin = InterpolationFlags::Linear;
    let nn = InterpolationFlags::Nearest;
    let cases: [(&str, Matrix<u8>, Vec<u8>); 4] = [
        (
            "identity linear",
            warp_perspective(&src, &ident, sz, lin, BorderTypes::Constant, bv).unwrap(),
            OCV_WARP_PERSPECTIVE_U8_IDENTITY_LINEAR_CONSTANT.to_vec(),
        ),
        (
            "identity nearest",
            warp_perspective(&src, &ident, sz, nn, BorderTypes::Replicate, bv).unwrap(),
            OCV_WARP_PERSPECTIVE_U8_IDENTITY_NEAREST_REPLICATE.to_vec(),
        ),
        (
            "persp nearest constant",
            warp_perspective(&src, &persp, sz, nn, BorderTypes::Constant, bv).unwrap(),
            OCV_WARP_PERSPECTIVE_U8_PERSP_NEAREST_CONSTANT.to_vec(),
        ),
        (
            "persp nearest replicate",
            warp_perspective(&src, &persp, sz, nn, BorderTypes::Replicate, bv).unwrap(),
            OCV_WARP_PERSPECTIVE_U8_PERSP_NEAREST_REPLICATE.to_vec(),
        ),
    ];
    for (what, dst, expected) in cases {
        assert_eq!(dst.data, expected, "{what}");
    }
}

/// Same 1/32 quantisation and fixed-point blend as `remap` (OpenCV computes the coordinates
/// in fixed point, `INTER_TAB_SIZE / W`).
#[test]
fn warp_perspective_linear_matches_opencv() {
    let src = pattern_u8(8, 8, 1);
    let persp = m3([1.1, 0.1, -0.5, 0.05, 0.9, 0.3, 0.02, 0.01, 1.0]);
    let dst = warp_perspective(
        &src,
        &persp,
        Size2i::new(8, 8),
        InterpolationFlags::Linear,
        BorderTypes::Constant,
        Scalar::all(9),
    )
    .unwrap();
    assert_eq!(
        dst.data,
        OCV_WARP_PERSPECTIVE_U8_PERSP_LINEAR_CONSTANT.to_vec()
    );
}

/// Half-pixel shift with INTER_NEAREST: OpenCV rounds the coordinate half to even.
#[test]
fn warp_perspective_nearest_rounds_half_to_even() {
    let src = pattern_u8(8, 8, 1);
    let shift = m3([1.0, 0.0, 0.5, 0.0, 1.0, 0.25, 0.0, 0.0, 1.0]);
    let dst = warp_perspective(
        &src,
        &shift,
        Size2i::new(8, 8),
        InterpolationFlags::Nearest,
        BorderTypes::Constant,
        Scalar::all(9),
    )
    .unwrap();
    assert_eq!(
        dst.data,
        OCV_WARP_PERSPECTIVE_U8_SHIFT_NEAREST_CONSTANT.to_vec()
    );
}

/// Nearest with `WARP_INVERSE_MAP` and a constant border value.
fn warp_nearest_inverse(
    src: &Matrix<u8>,
    m: [f64; 9],
    (width, height): (i32, i32),
    border: BorderTypes,
    value: u8,
) -> Vec<u8> {
    let flags = WarpFlags::default().with_inverse_map(true);
    let nn = InterpolationFlags::Nearest;
    let size = Size2i::new(width, height);
    warp_perspective_with(src, &m3(m), size, nn, flags, border, Scalar::all(value))
        .unwrap()
        .data
}

/// The coordinate is rounded from `f64`: 0.5 is a tie, 0.5 + 1e-9 and 0.5 - 1e-9 are not,
/// although all three are equal as `f32`.
#[test]
fn warp_perspective_nearest_rounds_the_f64_coordinate() {
    let row = Matrix::from_vec(1, 5, 1, vec![1u8, 2, 3, 4, 5]);
    let col = Matrix::from_vec(5, 1, 1, vec![1u8, 2, 3, 4, 5]);
    let (c, r) = (BorderTypes::Constant, BorderTypes::Replicate);
    // imgproc_geom.py: "warp_perspective", u8_shift_{x,y}_{0.5,0.5_plus_1e-9,0.5_minus_1e-9}_
    // nearest_{constant,replicate}; the x and y results are equal.
    let cases: [(f64, [u8; 5], [u8; 5]); 3] = [
        (0.5, [1, 3, 3, 5, 5], [1, 3, 3, 5, 5]),
        (0.5 + 1e-9, [2, 3, 4, 5, 99], [2, 3, 4, 5, 5]),
        (0.5 - 1e-9, [1, 2, 3, 4, 5], [1, 2, 3, 4, 5]),
    ];
    let mut wrong = Vec::new();
    for (s, constant, replicate) in cases {
        let mx = [1.0, 0.0, s, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        let my = [1.0, 0.0, 0.0, 0.0, 1.0, s, 0.0, 0.0, 1.0];
        for (border, expected) in [(c, constant), (r, replicate)] {
            let x = warp_nearest_inverse(&row, mx, (5, 1), border, 99);
            let y = warp_nearest_inverse(&col, my, (1, 5), border, 99);
            if x != expected || y != expected {
                wrong.push(format!(
                    "{s:?} {border:?}: x {x:?}, y {y:?} vs OpenCV {expected:?}"
                ));
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// A coordinate past `int` is clamped before it is rounded, so 1e10 reads the last column with
/// a replicate border (`remap` reads the first one).
#[test]
fn warp_perspective_nearest_clamps_far_coordinates() {
    let row = Matrix::from_vec(1, 5, 1, vec![1u8, 2, 3, 4, 5]);
    // imgproc_geom.py: "warp_perspective", u8_shift_x_{1e10,-1e10,40000}_nearest_replicate
    let cases: [(f64, [u8; 5]); 3] = [
        (1e10, [5, 5, 5, 5, 5]),
        (-1e10, [1, 1, 1, 1, 1]),
        (4e4, [5, 5, 5, 5, 5]),
    ];
    for (s, expected) in cases {
        let m = [1.0, 0.0, s, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        let dst = warp_nearest_inverse(&row, m, (5, 1), BorderTypes::Replicate, 0);
        assert_eq!(dst, expected, "{s:?}");
    }
}

/// OpenCV walks dst in blocks (64 columns here) and multiplies by `1 / W`. With `W = 0.1` many
/// coordinates are within an ulp of a tie, and both choices decide the side.
#[test]
fn warp_perspective_nearest_accumulates_per_block() {
    let ramp = (0..20 * 200)
        .map(|i| ((i % 200 * 7 % 251 + i / 200 * 3) % 251) as u8)
        .collect();
    let ramp = Matrix::from_vec(20, 200, 1, ramp);
    // imgproc_geom.py: "warp_perspective", wide_m, u8_wide_nearest_constant_rows_0_1
    let m = [0.1, 0.05, 0.25, 0.0, 1.0, 0.0, 0.0, 0.0, 0.1];
    let dst = warp_nearest_inverse(&ramp, m, (190, 20), BorderTypes::Constant, 255);
    assert_eq!(
        dst[..380],
        OCV_WARP_PERSPECTIVE_U8_WIDE_NEAREST_CONSTANT_ROWS_0_1
    );
    assert!(dst[380..].iter().all(|&v| v == 255));
}

/// The scripts' `img8.astype(np.int16) * 129 - 16000` and `img8.astype(np.uint16) * 257`.
fn pattern_i16_u16() -> (Matrix<i16>, Matrix<u16>) {
    let src = pattern_u8(8, 8, 1);
    let i16s = src.data.iter().map(|&v| v as i16 * 129 - 16000).collect();
    let u16s = src.data.iter().map(|&v| v as u16 * 257).collect();
    (
        Matrix::from_vec(8, 8, 1, i16s),
        Matrix::from_vec(8, 8, 1, u16s),
    )
}

/// The fractional maps `x * 0.9 + 0.3`, `y * 0.8 + 0.1` (`mapx_frac`, `mapy_frac`).
fn frac_maps() -> (Matrix<f32>, Matrix<f32>) {
    (map8(|x, _| x * 0.9 + 0.3), map8(|_, y| y * 0.8 + 0.1))
}

/// The top-left `rows x cols` corner of a single-channel matrix.
fn corner<T: Copy + Default>(m: &Matrix<T>, rows: usize, cols: usize) -> Matrix<T> {
    let mut data = Vec::with_capacity(rows * cols);
    for y in 0..rows {
        data.extend_from_slice(&m.data[y * m.cols..y * m.cols + cols]);
    }
    Matrix::from_vec(rows, cols, 1, data)
}

/// `mapx_tr` (`np.linspace(-1.5, 8.5, 8)` on every row) and its transpose `mapy_tr`.
fn transparent_maps() -> (Matrix<f32>, Matrix<f32>) {
    let mx = Matrix::from_vec(8, 8, 1, OCV_REMAP_TRANSPARENT_MAP_X.to_vec());
    let mut my = Matrix::<f32>::new(8, 8, 1);
    for y in 0..8 {
        for x in 0..8 {
            my.data[y * 8 + x] = mx.data[x * 8 + y];
        }
    }
    (mx, my)
}

/// u8 INTER_LINEAR in every border with fractional maps, half-pixel maps and the 1/32
/// quantisation step: 15-bit fixed-point weights, `(v + (1 << 14)) >> 15`.
#[test]
fn remap_u8_linear_matches_opencv_fixed_point() {
    let src = pattern_u8(8, 8, 1);
    let (fx, fy) = frac_maps();
    let bv = Scalar::all(9u8);
    let lin = InterpolationFlags::Linear;
    // imgproc_geom.py: u8_linear_frac_replicate, u8_linear_frac_reflect101
    assert_eq!(
        remap(&src, &fx, &fy, lin, BorderTypes::Replicate, bv)
            .unwrap()
            .data,
        OCV_REMAP_U8_LINEAR_FRAC_REPLICATE.to_vec(),
        "frac replicate"
    );
    assert_eq!(
        remap(&src, &fx, &fy, lin, B101, bv).unwrap().data,
        OCV_REMAP_U8_LINEAR_FRAC_REFLECT101.to_vec(),
        "frac reflect101"
    );
    // imgproc_geom.py: u8_linear_half_constant
    let hx = map8(|x, _| x + 0.5);
    let hy = map8(|_, y| y + 0.5);
    assert_eq!(
        remap(&src, &hx, &hy, lin, BorderTypes::Constant, bv)
            .unwrap()
            .data,
        OCV_REMAP_U8_LINEAR_HALF_CONSTANT.to_vec(),
        "half constant"
    );
    // imgproc_geom.py: u8_linear_quant (1.015 -> 1 + 0/32, 1.016 -> 1 + 1/32, ...)
    let qx = Matrix::from_vec(1, 6, 1, OCV_REMAP_U8_LINEAR_QUANT_MAP_X.to_vec());
    let qy = Matrix::<f32>::new(1, 6, 1);
    assert_eq!(
        remap(&src, &qx, &qy, lin, BorderTypes::Constant, bv)
            .unwrap()
            .data,
        OCV_REMAP_U8_LINEAR_QUANT.to_vec(),
        "quant"
    );
    // imgproc_geom.py: u8_linear_smaller_maps_5x5 (dst takes the maps' size)
    let dst = remap(
        &src,
        &corner(&fx, 5, 5),
        &corner(&fy, 5, 5),
        lin,
        BorderTypes::Constant,
        bv,
    )
    .unwrap();
    assert_eq!((dst.rows, dst.cols), (5, 5));
    assert_eq!(
        dst.data,
        OCV_REMAP_U8_LINEAR_SMALLER_MAPS_5X5.to_vec(),
        "5x5 maps"
    );
}

/// u16 and i16 blend with the float table and round with `saturate_cast` (half to even);
/// f64 blends in f64 with the f32 table. Float outputs are not rounded.
#[test]
fn remap_16bit_and_f64_linear_match_opencv() {
    let (i16s, u16s) = pattern_i16_u16();
    let (fx, fy) = frac_maps();
    let lin = InterpolationFlags::Linear;
    // imgproc_geom.py: u16_linear_frac_constant
    let u = remap(
        &u16s,
        &fx,
        &fy,
        lin,
        BorderTypes::Constant,
        Scalar::all(9u16),
    )
    .unwrap();
    assert_eq!(u.data, OCV_REMAP_U16_LINEAR_FRAC_CONSTANT.to_vec(), "u16");
    // imgproc_geom.py: i16_linear_frac_constant
    let i = remap(
        &i16s,
        &fx,
        &fy,
        lin,
        BorderTypes::Constant,
        Scalar::all(-9i16),
    )
    .unwrap();
    assert_eq!(i.data, OCV_REMAP_I16_LINEAR_FRAC_CONSTANT.to_vec(), "i16");
    // imgproc_geom.py: i16_linear_out_replicate
    let ox = map8(|x, _| x - 2.0);
    let oy = map8(|_, y| y + 2.0);
    let r = remap(
        &i16s,
        &ox,
        &oy,
        lin,
        BorderTypes::Replicate,
        Scalar::all(0i16),
    )
    .unwrap();
    assert_eq!(
        r.data,
        OCV_REMAP_I16_LINEAR_OUT_REPLICATE.to_vec(),
        "i16 out"
    );
    // imgproc_geom.py: f64_linear_frac_constant (src = img8 / 3)
    let src = pattern_u8(8, 8, 1);
    let f64s = Matrix::from_vec(8, 8, 1, src.data.iter().map(|&v| v as f64 / 3.0).collect());
    let d = remap(
        &f64s,
        &fx,
        &fy,
        lin,
        BorderTypes::Constant,
        Scalar::all(9.0),
    )
    .unwrap();
    assert_eq!(d.data, OCV_REMAP_F64_LINEAR_FRAC_CONSTANT.to_vec(), "f64");
}

/// `BORDER_TRANSPARENT`: points outside `[0, w-1] x [0, h-1]` are skipped (the fresh dst
/// keeps `T::default()`, whatever the border value), linear points on the last row or column
/// are blended from the neighbours they have with renormalised weights.
#[test]
fn remap_transparent_skips_outside_points() {
    let src = pattern_u8(8, 8, 1);
    let (mx, my) = transparent_maps();
    let bv = Scalar::all(9u8);
    let t = BorderTypes::Transparent;
    // imgproc_geom.py: u8_linear_transparent_dst_zeros, u8_nearest_transparent_dst_zeros
    assert_eq!(
        remap(&src, &mx, &my, InterpolationFlags::Linear, t, bv)
            .unwrap()
            .data,
        OCV_REMAP_U8_LINEAR_TRANSPARENT_DST_ZEROS.to_vec(),
        "u8 linear"
    );
    assert_eq!(
        remap(&src, &mx, &my, InterpolationFlags::Nearest, t, bv)
            .unwrap()
            .data,
        OCV_REMAP_U8_NEAREST_TRANSPARENT_DST_ZEROS.to_vec(),
        "u8 nearest"
    );
    // imgproc_geom.py: f32_linear_transparent_dst_zeros (src = img8 / 3)
    let f = Matrix::from_vec(8, 8, 1, src.data.iter().map(|&v| v as f32 / 3.0).collect());
    let fd = remap(
        &f,
        &mx,
        &my,
        InterpolationFlags::Linear,
        t,
        Scalar::all(9.0),
    )
    .unwrap();
    assert_eq!(
        fd.data,
        OCV_REMAP_F32_LINEAR_TRANSPARENT_DST_ZEROS.to_vec(),
        "f32"
    );
    // imgproc_geom.py: u8c3_linear_transparent_dst_zeros (6x7x3 source, maps cut to 6x7)
    let c3 = pattern_u8(6, 7, 3);
    let d3 = remap(
        &c3,
        &corner(&mx, 6, 7),
        &corner(&my, 6, 7),
        InterpolationFlags::Linear,
        t,
        bv,
    )
    .unwrap();
    assert_eq!(
        d3.data,
        OCV_REMAP_U8C3_LINEAR_TRANSPARENT_DST_ZEROS.to_vec(),
        "u8c3"
    );
}

fn is_invalid_input<T>(r: Result<Matrix<T>, PureCvError>) -> bool {
    matches!(r, Err(PureCvError::InvalidInput(_)))
}

/// OpenCV's remap has no INTER_LINEAR for 8S and 32S (`ifunc != 0`), and no depth for u32,
/// i64 and u64; every side must be below `SHRT_MAX` and the map must not be empty.
#[test]
fn remap_rejects_what_opencv_rejects() {
    let (fx, fy) = frac_maps();
    let lin = InterpolationFlags::Linear;
    let nn = InterpolationFlags::Nearest;
    let c = BorderTypes::Constant;
    // imgproc_geom.py: i8_linear, i32_linear ("cv2.error: -215 ifunc != 0")
    let i8s = Matrix::<i8>::new(8, 8, 1);
    let i32s = Matrix::<i32>::new(8, 8, 1);
    assert!(is_invalid_input(remap(
        &i8s,
        &fx,
        &fy,
        lin,
        c,
        Scalar::all(0)
    )));
    assert!(is_invalid_input(remap(
        &i32s,
        &fx,
        &fy,
        lin,
        c,
        Scalar::all(0)
    )));
    assert!(remap(&i8s, &fx, &fy, nn, c, Scalar::all(0)).is_ok());
    assert!(remap(&i32s, &fx, &fy, nn, c, Scalar::all(0)).is_ok());
    for interp in [lin, nn] {
        let u32s = Matrix::<u32>::new(8, 8, 1);
        let i64s = Matrix::<i64>::new(8, 8, 1);
        let u64s = Matrix::<u64>::new(8, 8, 1);
        assert!(is_invalid_input(remap(
            &u32s,
            &fx,
            &fy,
            interp,
            c,
            Scalar::all(0)
        )));
        assert!(is_invalid_input(remap(
            &i64s,
            &fx,
            &fy,
            interp,
            c,
            Scalar::all(0)
        )));
        assert!(is_invalid_input(remap(
            &u64s,
            &fx,
            &fy,
            interp,
            c,
            Scalar::all(0)
        )));
    }
    // imgproc_geom.py: u8_src_cols_32766 (ok), u8_src_cols_32767, u8_map_cols_32767
    // ("-215 dst.cols < SHRT_MAX && ... src.cols < SHRT_MAX ...")
    let one = Matrix::<f32>::new(1, 1, 1);
    let wide = |cols| Matrix::<u8>::new(1, cols, 1);
    assert!(remap(&wide(32766), &one, &one, lin, c, Scalar::all(0)).is_ok());
    assert!(is_invalid_input(remap(
        &wide(32767),
        &one,
        &one,
        lin,
        c,
        Scalar::all(0)
    )));
    let long = Matrix::<f32>::new(1, 32767, 1);
    let src = pattern_u8(8, 8, 1);
    assert!(is_invalid_input(remap(
        &src,
        &long,
        &long,
        nn,
        c,
        Scalar::all(0)
    )));
    // imgproc_geom.py: u8_empty_map ("-215 !_map1.empty()")
    let empty = Matrix::<f32>::new(0, 0, 1);
    assert!(is_invalid_input(remap(
        &src,
        &empty,
        &empty,
        nn,
        c,
        Scalar::all(0)
    )));
}

/// More INTER_LINEAR warps: a sub-pixel shift, a perspective with replicate, a smaller dsize,
/// f32 (unrounded) and i16 (float blend, `saturate_cast`).
#[test]
fn warp_perspective_linear_more_cases_match_opencv() {
    let src = pattern_u8(8, 8, 1);
    let shift = m3([1.0, 0.0, 0.5, 0.0, 1.0, 0.25, 0.0, 0.0, 1.0]);
    let persp = m3([1.1, 0.1, -0.5, 0.05, 0.9, 0.3, 0.02, 0.01, 1.0]);
    let bv = Scalar::all(9u8);
    let sz = Size2i::new(8, 8);
    let lin = InterpolationFlags::Linear;
    let c = BorderTypes::Constant;
    let r = BorderTypes::Replicate;
    // imgproc_geom.py: u8_shift_linear_constant, u8_shift_linear_replicate,
    // u8_persp_linear_replicate, u8_persp_linear_dsize_6x5
    let cases: [(&str, Matrix<u8>, Vec<u8>); 4] = [
        (
            "shift constant",
            warp_perspective(&src, &shift, sz, lin, c, bv).unwrap(),
            OCV_WARP_PERSPECTIVE_U8_SHIFT_LINEAR_CONSTANT.to_vec(),
        ),
        (
            "shift replicate",
            warp_perspective(&src, &shift, sz, lin, r, bv).unwrap(),
            OCV_WARP_PERSPECTIVE_U8_SHIFT_LINEAR_REPLICATE.to_vec(),
        ),
        (
            "persp replicate",
            warp_perspective(&src, &persp, sz, lin, r, bv).unwrap(),
            OCV_WARP_PERSPECTIVE_U8_PERSP_LINEAR_REPLICATE.to_vec(),
        ),
        (
            "persp dsize 6x5",
            warp_perspective(&src, &persp, Size2i::new(6, 5), lin, c, bv).unwrap(),
            OCV_WARP_PERSPECTIVE_U8_PERSP_LINEAR_DSIZE_6X5.to_vec(),
        ),
    ];
    for (what, dst, expected) in cases {
        assert_eq!(dst.data, expected, "{what}");
    }
    // imgproc_geom.py: f32_persp_linear_constant
    let f = warp_perspective(&to_f32(&src), &persp, sz, lin, c, Scalar::all(9.0)).unwrap();
    assert_eq!(
        f.data,
        OCV_WARP_PERSPECTIVE_F32_PERSP_LINEAR_CONSTANT.to_vec(),
        "f32"
    );
    // imgproc_geom.py: i16_persp_linear_constant
    let (i16s, _) = pattern_i16_u16();
    let i = warp_perspective(&i16s, &persp, sz, lin, c, Scalar::all(-9i16)).unwrap();
    assert_eq!(
        i.data,
        OCV_WARP_PERSPECTIVE_I16_PERSP_LINEAR_CONSTANT.to_vec(),
        "i16"
    );
}

/// A singular M inverts to all zeros, as OpenCV's `invert`: W = 0, so every point maps to
/// (0, 0) (no error). `src(0, 0)` is 0, so only the ones matrix with border value 9 tells
/// this apart from a constant border.
#[test]
fn warp_perspective_singular_m_maps_to_origin() {
    let src = pattern_u8(8, 8, 1);
    let sz = Size2i::new(8, 8);
    let lin = InterpolationFlags::Linear;
    let zeros = m3([0.0; 9]);
    // imgproc_geom.py: u8_singular_m (INTER_LINEAR, BORDER_CONSTANT, 0), u8_singular_m_replicate
    let a = warp_perspective(&src, &zeros, sz, lin, BorderTypes::Constant, Scalar::all(0)).unwrap();
    assert_eq!(a.data, OCV_WARP_PERSPECTIVE_U8_SINGULAR_M.to_vec(), "zeros");
    let b = warp_perspective(
        &src,
        &zeros,
        sz,
        lin,
        BorderTypes::Replicate,
        Scalar::all(0),
    )
    .unwrap();
    assert_eq!(
        b.data,
        OCV_WARP_PERSPECTIVE_U8_SINGULAR_M_REPLICATE.to_vec(),
        "zeros replicate"
    );
    // imgproc_geom.py: u8_singular_m_constant_9
    let ones = m3([1.0; 9]);
    let c = warp_perspective(&src, &ones, sz, lin, BorderTypes::Constant, Scalar::all(9)).unwrap();
    assert_eq!(
        c.data,
        OCV_WARP_PERSPECTIVE_U8_SINGULAR_M_CONSTANT_9.to_vec(),
        "ones constant 9"
    );
}

/// `warp_perspective` of the 5x5 pattern rotated by 180 degrees (so that `src(0, 0)`, 144, is
/// neither 0 nor the border value) with `M = s * I`, a constant border and border value 9.
fn warp_scaled_identity_5x5(s: f64, interpolation: InterpolationFlags) -> Vec<u8> {
    let src = pattern_u8_rot180(5, 5);
    let m = m3([s, 0.0, 0.0, 0.0, s, 0.0, 0.0, 0.0, s]);
    warp_perspective(
        &src,
        &m,
        Size2i::new(5, 5),
        interpolation,
        BorderTypes::Constant,
        Scalar::all(9),
    )
    .unwrap()
    .data
}

/// `M = s * I` with an extreme `s`. OpenCV's `invert` takes the closed form for a 3x3 matrix
/// and does not rescale, and neither does purecv:
/// * `s = 1e200`: the determinant `s^3` overflows to inf, `1 / det` is 0 and the diagonal of
///   the inverse is `inf * 0 = NaN` (`scaled_identity_1e200_invert_lu`); every source point is
///   NaN, so every pixel takes the border value, for linear and nearest;
/// * `s = 1e-200`: the determinant underflows to 0, the inverse is all zeros
///   (`scaled_identity_1e-200_invert_lu`) and every point maps to (0, 0), as for a singular M;
///   linear takes `src(0, 0)` everywhere. Nearest is the test below.
#[test]
fn warp_perspective_extreme_scaled_identity_matches_opencv() {
    let (lin, nn) = (InterpolationFlags::Linear, InterpolationFlags::Nearest);
    // imgproc_geom.py: "warp_perspective", u8_5x5_scaled_identity_1e200_{linear,nearest}_constant,
    // u8_5x5_scaled_identity_1e-200_linear_constant
    assert_eq!(
        warp_scaled_identity_5x5(1e200, lin),
        OCV_WARP_PERSPECTIVE_U8_5X5_SCALED_IDENTITY_1E200_LINEAR_CONSTANT,
        "1e200 linear"
    );
    assert_eq!(
        warp_scaled_identity_5x5(1e200, nn),
        OCV_WARP_PERSPECTIVE_U8_5X5_SCALED_IDENTITY_1E200_NEAREST_CONSTANT,
        "1e200 nearest"
    );
    assert_eq!(
        warp_scaled_identity_5x5(1e-200, lin),
        OCV_WARP_PERSPECTIVE_U8_5X5_SCALED_IDENTITY_1E_M200_LINEAR_CONSTANT,
        "1e-200 linear"
    );
}

/// Nearest with `M = 1e-200 * I`: the inverse is all zeros, so `W = 0` everywhere and every
/// point maps to (0, 0): `src(0, 0)` (144), not the border value (9).
#[test]
fn warp_perspective_nearest_tiny_scaled_identity_maps_to_origin() {
    // imgproc_geom.py: "warp_perspective", u8_5x5_scaled_identity_1e-200_nearest_constant
    assert_eq!(
        warp_scaled_identity_5x5(1e-200, InterpolationFlags::Nearest),
        OCV_WARP_PERSPECTIVE_U8_5X5_SCALED_IDENTITY_1E_M200_NEAREST_CONSTANT
    );
}

/// The pattern rotated by 180 degrees, so that `src(0, 0)` is neither 0 nor the border value.
fn pattern_u8_rot180(rows: usize, cols: usize) -> Matrix<u8> {
    let mut data = pattern_u8(rows, cols, 1).data;
    data.reverse();
    Matrix::from_vec(rows, cols, 1, data)
}

/// Name, source, dst -> src matrix, border and expected dst of a warp with `W = 0` points.
type W0Case<'a> = (
    &'a str,
    &'a Matrix<u8>,
    &'a Matrix<f64>,
    BorderTypes,
    &'a [u8],
);

/// Nearest maps a point with `W = 0` to (0, 0) (`W = W ? 1./W : 0`), also inside the image and
/// next to columns with a negative W. Border value 9 and `Reflect101` tell (0, 0) apart from a
/// point outside the image.
#[test]
fn warp_perspective_nearest_w0_maps_to_origin() {
    let nn = InterpolationFlags::Nearest;
    let inv = WarpFlags::default().with_inverse_map(true);
    let bv = Scalar::all(9u8);
    // W = 0.5 * x: 0 on column 0
    let col0 = m3([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.5, 0.0, 0.0]);
    // W = x - 3: 0 on column 3
    let col3 = m3([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, -3.0]);
    let src8 = pattern_u8(8, 8, 1);
    let src20 = pattern_u8_rot180(5, 20);
    // imgproc_geom.py: "warp_perspective", u8_w0_nearest_{constant,reflect101},
    // u8_5x20_w0_col3_nearest_{constant,reflect101}
    let cases: [W0Case; 4] = [
        (
            "column 0 constant",
            &src8,
            &col0,
            BorderTypes::Constant,
            &OCV_WARP_PERSPECTIVE_U8_W0_NEAREST_CONSTANT,
        ),
        (
            "column 0 reflect101",
            &src8,
            &col0,
            BorderTypes::Reflect101,
            &OCV_WARP_PERSPECTIVE_U8_W0_NEAREST_REFLECT101,
        ),
        (
            "column 3 constant",
            &src20,
            &col3,
            BorderTypes::Constant,
            &OCV_WARP_PERSPECTIVE_U8_5X20_W0_COL3_NEAREST_CONSTANT,
        ),
        (
            "column 3 reflect101",
            &src20,
            &col3,
            BorderTypes::Reflect101,
            &OCV_WARP_PERSPECTIVE_U8_5X20_W0_COL3_NEAREST_REFLECT101,
        ),
    ];
    for (what, src, m, border, expected) in cases {
        let sz = Size2i::new(src.cols as i32, src.rows as i32);
        let dst = warp_perspective_with(src, m, sz, nn, inv, border, bv).unwrap();
        assert_eq!(dst.data, expected.to_vec(), "{what}");
    }
}

/// Only `W = 0` is special: nearest divides by any other W, however small, so `w * I` is the
/// identity.
#[test]
fn warp_perspective_nearest_divides_by_tiny_w() {
    let src = pattern_u8_rot180(5, 5);
    let inv = WarpFlags::default().with_inverse_map(true);
    // imgproc_geom.py: "warp_perspective", u8_5x5_w_{1e-11,-1e-11,1e-300}_nearest_constant
    let cases = [
        (1e-11, OCV_WARP_PERSPECTIVE_U8_5X5_W_1E_M11_NEAREST_CONSTANT),
        (
            -1e-11,
            OCV_WARP_PERSPECTIVE_U8_5X5_W_M1E_M11_NEAREST_CONSTANT,
        ),
        (
            1e-300,
            OCV_WARP_PERSPECTIVE_U8_5X5_W_1E_M300_NEAREST_CONSTANT,
        ),
    ];
    for (w, expected) in cases {
        let m = m3([w, 0.0, 0.0, 0.0, w, 0.0, 0.0, 0.0, w]);
        let dst = warp_perspective_with(
            &src,
            &m,
            Size2i::new(5, 5),
            InterpolationFlags::Nearest,
            inv,
            BorderTypes::Constant,
            Scalar::all(9),
        )
        .unwrap();
        assert_eq!(dst.data, expected.to_vec(), "W = {w:e}");
    }
}

/// A `dsize` with a zero or a negative side is empty (`Size::empty()`), and dst takes the size
/// of the source.
#[test]
fn warp_perspective_empty_dsize_takes_the_source_size() {
    let src = pattern_u8(6, 7, 1);
    let persp = m3([1.1, 0.1, -0.5, 0.05, 0.9, 0.3, 0.02, 0.01, 1.0]);
    // imgproc_geom.py: "warp_perspective", u8_6x7_persp_{linear,nearest}_dsize_{w}x{h}; the script
    // gives the same 6x7 output for the six sizes
    let cases: [(InterpolationFlags, &[u8]); 2] = [
        (
            InterpolationFlags::Linear,
            &OCV_WARP_PERSPECTIVE_U8_6X7_PERSP_LINEAR_EMPTY_DSIZE,
        ),
        (
            InterpolationFlags::Nearest,
            &OCV_WARP_PERSPECTIVE_U8_6X7_PERSP_NEAREST_EMPTY_DSIZE,
        ),
    ];
    for (interp, expected) in cases {
        for (w, h) in [(0, 0), (0, 5), (5, 0), (-1, 5), (5, -1), (-3, -3)] {
            let dst = warp_perspective(
                &src,
                &persp,
                Size2i::new(w, h),
                interp,
                BorderTypes::Constant,
                Scalar::all(9),
            )
            .unwrap_or_else(|e| panic!("{interp:?} {w}x{h}: {e}"));
            assert_eq!((dst.rows, dst.cols), (6, 7), "{interp:?} {w}x{h}");
            assert_eq!(dst.data, expected.to_vec(), "{interp:?} {w}x{h}");
        }
    }
}

/// `WARP_INVERSE_MAP`: M is the dst -> src map and is not inverted. `WarpFlags` is
/// `#[non_exhaustive]`, so code outside purecv builds it from `default()`.
#[test]
fn warp_perspective_with_inverse_map_matches_opencv() {
    let flags = WarpFlags::default().with_inverse_map(true);
    assert!(flags.inverse_map());
    assert!(!WarpFlags::default().inverse_map());
    let src = pattern_u8(8, 8, 1);
    let sz = Size2i::new(8, 8);
    let lin = InterpolationFlags::Linear;
    let c = BorderTypes::Constant;
    let bv = Scalar::all(9u8);
    // imgproc_geom.py: u8_persp_linear_inverse_map
    let persp = m3([1.1, 0.1, -0.5, 0.05, 0.9, 0.3, 0.02, 0.01, 1.0]);
    let a = warp_perspective_with(&src, &persp, sz, lin, flags, c, bv).unwrap();
    assert_eq!(
        a.data,
        OCV_WARP_PERSPECTIVE_U8_PERSP_LINEAR_INVERSE_MAP.to_vec(),
        "inverse map"
    );
    // imgproc_geom.py: u8_w0_linear_constant (W = 0.5 * x is 0 on column 0: that column
    // maps to (0, 0))
    let w0 = m3([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.5, 0.0, 0.0]);
    let b = warp_perspective_with(&src, &w0, sz, lin, flags, c, bv).unwrap();
    assert_eq!(
        b.data,
        OCV_WARP_PERSPECTIVE_U8_W0_LINEAR_CONSTANT.to_vec(),
        "W = 0"
    );
    // Without the flag, warp_perspective_with is warp_perspective.
    assert_eq!(
        warp_perspective_with(&src, &persp, sz, lin, WarpFlags::default(), c, bv)
            .unwrap()
            .data,
        OCV_WARP_PERSPECTIVE_U8_PERSP_LINEAR_CONSTANT.to_vec(),
        "default flags"
    );
}

/// `BORDER_TRANSPARENT` in warp_perspective: the same skip rule as remap, for linear and
/// nearest.
#[test]
fn warp_perspective_transparent_skips_outside_points() {
    let src = pattern_u8(8, 8, 1);
    let sz = Size2i::new(8, 8);
    let t = BorderTypes::Transparent;
    let bv = Scalar::all(9u8);
    let zoom = Matrix::from_vec(3, 3, 1, OCV_WARP_PERSPECTIVE_ZOOM_M.to_vec());
    let persp = m3([1.1, 0.1, -0.5, 0.05, 0.9, 0.3, 0.02, 0.01, 1.0]);
    // imgproc_geom.py: u8_{zoom,persp}_{linear,nearest}_transparent_dst_zeros
    let cases: [(&str, &Matrix<f64>, InterpolationFlags, &[u8]); 4] = [
        (
            "zoom linear",
            &zoom,
            InterpolationFlags::Linear,
            &OCV_WARP_PERSPECTIVE_U8_ZOOM_LINEAR_TRANSPARENT_DST_ZEROS,
        ),
        (
            "persp linear",
            &persp,
            InterpolationFlags::Linear,
            &OCV_WARP_PERSPECTIVE_U8_PERSP_LINEAR_TRANSPARENT_DST_ZEROS,
        ),
        (
            "zoom nearest",
            &zoom,
            InterpolationFlags::Nearest,
            &OCV_WARP_PERSPECTIVE_U8_ZOOM_NEAREST_TRANSPARENT_DST_ZEROS,
        ),
        (
            "persp nearest",
            &persp,
            InterpolationFlags::Nearest,
            &OCV_WARP_PERSPECTIVE_U8_PERSP_NEAREST_TRANSPARENT_DST_ZEROS,
        ),
    ];
    for (what, m, interp, expected) in cases {
        let dst = warp_perspective(&src, m, sz, interp, t, bv).unwrap();
        assert_eq!(dst.data, expected.to_vec(), "{what}");
    }
}

/// i8 and i32 have no INTER_LINEAR warp (`ifunc != 0`); u32, i64 and u64 have no OpenCV depth;
/// an empty source and a source side of `SHRT_MAX` are rejected; dst may be wider (it is
/// warped in blocks).
#[test]
fn warp_perspective_rejects_what_opencv_rejects() {
    let persp = m3([1.1, 0.1, -0.5, 0.05, 0.9, 0.3, 0.02, 0.01, 1.0]);
    let ident = m3([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
    let sz = Size2i::new(8, 8);
    let lin = InterpolationFlags::Linear;
    let nn = InterpolationFlags::Nearest;
    let c = BorderTypes::Constant;
    // imgproc_geom.py: i8_linear, i32_linear ("cv2.error: -215 ifunc != 0")
    let i8s = Matrix::<i8>::new(8, 8, 1);
    let i32s = Matrix::<i32>::new(8, 8, 1);
    assert!(is_invalid_input(warp_perspective(
        &i8s,
        &persp,
        sz,
        lin,
        c,
        Scalar::all(0)
    )));
    assert!(is_invalid_input(warp_perspective(
        &i32s,
        &persp,
        sz,
        lin,
        c,
        Scalar::all(0)
    )));
    assert!(warp_perspective(&i8s, &persp, sz, nn, c, Scalar::all(0)).is_ok());
    assert!(warp_perspective(&i32s, &persp, sz, nn, c, Scalar::all(0)).is_ok());
    for interp in [lin, nn] {
        let u32s = Matrix::<u32>::new(8, 8, 1);
        let i64s = Matrix::<i64>::new(8, 8, 1);
        let u64s = Matrix::<u64>::new(8, 8, 1);
        assert!(is_invalid_input(warp_perspective(
            &u32s,
            &persp,
            sz,
            interp,
            c,
            Scalar::all(0)
        )));
        assert!(is_invalid_input(warp_perspective(
            &i64s,
            &persp,
            sz,
            interp,
            c,
            Scalar::all(0)
        )));
        assert!(is_invalid_input(warp_perspective(
            &u64s,
            &persp,
            sz,
            interp,
            c,
            Scalar::all(0)
        )));
    }
    // imgproc_geom.py: u8_empty_src ("-215 _src.total() > 0")
    let empty = Matrix::<u8>::new(0, 0, 1);
    assert!(is_invalid_input(warp_perspective(
        &empty,
        &ident,
        Size2i::new(2, 2),
        nn,
        c,
        Scalar::all(0)
    )));
    // imgproc_geom.py: u8_src_cols_32767 ("-215 ... src.cols < SHRT_MAX ...")
    let wide = Matrix::<u8>::new(1, 32767, 1);
    assert!(is_invalid_input(warp_perspective(
        &wide,
        &ident,
        Size2i::new(1, 1),
        lin,
        c,
        Scalar::all(0)
    )));
    // imgproc_geom.py: u8_dsize_40000x1_sum (280000: a 1x1 source of 7, replicated)
    let seven = Matrix::from_vec(1, 1, 1, vec![7u8]);
    let long = warp_perspective(
        &seven,
        &ident,
        Size2i::new(40000, 1),
        lin,
        BorderTypes::Replicate,
        Scalar::all(0),
    )
    .unwrap();
    assert_eq!(long.data.iter().map(|&v| u64::from(v)).sum::<u64>(), 280000);
}

// ---------------------------------------------------------------------------------------
// pyr_down / pyr_up / build_pyramid (imgproc_geom.py, "pyramids")
// ---------------------------------------------------------------------------------------

/// u8 pyr_down matches OpenCV's fixed-point `(x + 128) >> 8` for every size and border tried.
#[test]
fn pyr_down_u8_matches_opencv() {
    let cases: [(&str, Matrix<u8>, Vec<u8>); 6] = [
        (
            "8x8",
            pyr_down(&pattern_u8(8, 8, 1), None, B101).unwrap(),
            OCV_PYRAMIDS_DOWN_U8_8X8.to_vec(),
        ),
        (
            "9x7",
            pyr_down(&pattern_u8(9, 7, 1), None, B101).unwrap(),
            OCV_PYRAMIDS_DOWN_U8_9X7.to_vec(),
        ),
        (
            "c3",
            pyr_down(&pattern_u8(6, 7, 3), None, B101).unwrap(),
            OCV_PYRAMIDS_DOWN_U8C3.to_vec(),
        ),
        (
            "replicate",
            pyr_down(&pattern_u8(8, 8, 1), None, BorderTypes::Replicate).unwrap(),
            OCV_PYRAMIDS_DOWN_U8_8X8_REPLICATE.to_vec(),
        ),
        (
            "reflect",
            pyr_down(&pattern_u8(8, 8, 1), None, BorderTypes::Reflect).unwrap(),
            OCV_PYRAMIDS_DOWN_U8_8X8_REFLECT.to_vec(),
        ),
        (
            "dsize 3x3",
            pyr_down(&pattern_u8(8, 8, 1), Some(Size::new(3, 3)), B101).unwrap(),
            OCV_PYRAMIDS_DOWN_U8_8X8_DSIZE_3X3.to_vec(),
        ),
    ];
    for (what, dst, expected) in cases {
        assert_eq!(dst.data, expected, "{what}");
    }
}

#[test]
fn build_pyramid_u8_matches_opencv() {
    let levels = build_pyramid(&pattern_u8(8, 8, 1), 3, B101).unwrap();
    let expected = [
        OCV_PYRAMIDS_BUILD_PYRAMID_U8_8X8_LEVELS_0.to_vec(),
        OCV_PYRAMIDS_BUILD_PYRAMID_U8_8X8_LEVELS_1.to_vec(),
        OCV_PYRAMIDS_BUILD_PYRAMID_U8_8X8_LEVELS_2.to_vec(),
        OCV_PYRAMIDS_BUILD_PYRAMID_U8_8X8_LEVELS_3.to_vec(),
    ];
    assert_eq!(levels.len(), 4);
    for (i, (l, e)) in levels.iter().zip(expected.iter()).enumerate() {
        assert_eq!(&l.data, e, "level {i}");
    }
}

/// Float pyramids are not rounded (OpenCV's `FltCast`).
#[test]
fn pyr_down_f32_keeps_fractions() {
    let dst = pyr_down(&to_f32(&pattern_u8(8, 8, 1)), None, B101).unwrap();
    assert_close(&dst.data, &OCV_PYRAMIDS_DOWN_F32_8X8, 1e-6, "f32");
}

/// f32 is summed in f32, f64 in f64, and neither is rounded. OpenCV's SIMD kernels group
/// the five taps differently from its scalar tail, so f32 is compared to within a few ulp.
#[test]
fn pyr_down_float_matches_opencv() {
    // imgproc_geom.py: pyramids.down_f32_9x7
    let dst = pyr_down(&to_f32(&pattern_u8(9, 7, 1)), None, B101).unwrap();
    assert_close(&dst.data, &OCV_PYRAMIDS_DOWN_F32_9X7, 1e-6, "f32 9x7");
    // imgproc_geom.py: pyramids.down_f32_8x8_third
    let third = Matrix::from_vec(
        8,
        8,
        1,
        pattern_u8(8, 8, 1)
            .data
            .iter()
            .map(|&v| v as f32 / 3.0)
            .collect(),
    );
    let dst = pyr_down(&third, None, B101).unwrap();
    assert_close(&dst.data, &OCV_PYRAMIDS_DOWN_F32_8X8_THIRD, 1e-6, "f32 / 3");
    // imgproc_geom.py: pyramids.down_f64_9x7_third
    let third = Matrix::from_vec(
        9,
        7,
        1,
        pattern_u8(9, 7, 1)
            .data
            .iter()
            .map(|&v| v as f64 / 3.0)
            .collect(),
    );
    let dst = pyr_down(&third, None, B101).unwrap();
    assert_close64(
        &dst.data,
        &OCV_PYRAMIDS_DOWN_F64_9X7_THIRD,
        1e-12,
        "f64 / 3",
    );
}

/// An explicit `dsize` one column wider than `ceil(n/2)`: OpenCV's `tabR` centres the
/// second right-border column on `2 * width0 + 1`, not `2 * dx` (rows use plain
/// `borderInterpolate`). (5, 3) passes OpenCV's `|dsize*2 - ssize| <= 2` and is accepted.
#[test]
fn pyr_down_explicit_dsize_matches_opencv() {
    let cases = [
        // imgproc_geom.py: pyramids.down_u8_8x8_dsize_5x5
        (
            pattern_u8(8, 8, 1),
            Size::new(5, 5),
            OCV_PYRAMIDS_DOWN_U8_8X8_DSIZE_5X5.to_vec(),
        ),
        // imgproc_geom.py: pyramids.down_u8_9x7_dsize_4x4
        (
            pattern_u8(9, 7, 1),
            Size::new(4, 4),
            OCV_PYRAMIDS_DOWN_U8_9X7_DSIZE_4X4.to_vec(),
        ),
        // imgproc_geom.py: pyramids.down_u8_8x8_dsize_4x5
        (
            pattern_u8(8, 8, 1),
            Size::new(4, 5),
            OCV_PYRAMIDS_DOWN_U8_8X8_DSIZE_4X5.to_vec(),
        ),
        // imgproc_geom.py: pyramids.down_u8_8x8_dsize_5x3
        (
            pattern_u8(8, 8, 1),
            Size::new(5, 3),
            OCV_PYRAMIDS_DOWN_U8_8X8_DSIZE_5X3.to_vec(),
        ),
    ];
    for (src, dsize, expected) in cases {
        let dst = pyr_down(&src, Some(dsize), B101).unwrap();
        assert_eq!(
            (dst.cols, dst.rows),
            (dsize.width, dsize.height),
            "{dsize:?}"
        );
        assert_eq!(dst.data, expected, "{dsize:?}");
    }
}

/// pyrDown accepts BORDER_WRAP (`borderInterpolate` handles it).
#[test]
fn pyr_down_wrap_matches_opencv() {
    // imgproc_geom.py: pyramids.down_u8_8x8_wrap
    let dst = pyr_down(&pattern_u8(8, 8, 1), None, BorderTypes::Wrap).unwrap();
    assert_eq!(dst.data, OCV_PYRAMIDS_DOWN_U8_8X8_WRAP.to_vec());
}

/// OpenCV's assertions and unsupported depths become `InvalidInput`.
#[test]
fn pyr_down_rejects_what_opencv_rejects() {
    let img = pattern_u8(8, 8, 1);
    // imgproc_geom.py: pyramids.down_u8_8x8_constant ("borderType != BORDER_CONSTANT"),
    // down_u8_8x8_transparent and down_u8_8x8_isolated ("Unknown/unsupported border type")
    for border in [
        BorderTypes::Constant,
        BorderTypes::Transparent,
        BorderTypes::Isolated,
    ] {
        assert!(
            matches!(
                pyr_down(&img, None, border),
                Err(PureCvError::InvalidInput(_))
            ),
            "{border:?}"
        );
    }
    // imgproc_geom.py: pyramids.down_u8_8x8_dsize_2x2 is the measured case (3x3 is accepted,
    // pinned in pyr_down_u8_matches_opencv); 2x4, 4x6 and 6x6 are rule-derived from the
    // assertion at
    // https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/pyramids.cpp#L895-L897
    for dsize in [
        Size::new(2, 2),
        Size::new(2, 4),
        Size::new(4, 6),
        Size::new(6, 6),
    ] {
        assert!(
            matches!(
                pyr_down(&img, Some(dsize), B101),
                Err(PureCvError::InvalidInput(_))
            ),
            "{dsize:?}"
        );
    }
    // imgproc_geom.py: pyramids.down_i8 and down_i32 ("cv2.error: -210", unsupported format)
    let i8_img = Matrix::<i8>::new(8, 8, 1);
    assert!(matches!(
        pyr_down(&i8_img, None, B101),
        Err(PureCvError::InvalidInput(_))
    ));
    let i32_img = Matrix::<i32>::new(8, 8, 1);
    assert!(matches!(
        pyr_down(&i32_img, None, B101),
        Err(PureCvError::InvalidInput(_))
    ));
    // u32, i64 and u64 have no OpenCV depth.
    assert!(matches!(
        pyr_down(&Matrix::<u32>::new(8, 8, 1), None, B101),
        Err(PureCvError::InvalidInput(_))
    ));
    assert!(matches!(
        pyr_down(&Matrix::<i64>::new(8, 8, 1), None, B101),
        Err(PureCvError::InvalidInput(_))
    ));
    assert!(matches!(
        pyr_down(&Matrix::<u64>::new(8, 8, 1), None, B101),
        Err(PureCvError::InvalidInput(_))
    ));
}

/// OpenCV's pyrUp has its own right/bottom edge rule (`src[n-2] + 7*src[n-1]`, `8*src[n-1]`)
/// instead of a reflect-101 of the source.
#[test]
fn pyr_up_u8_matches_opencv() {
    let dst = pyr_up(&pattern_u8(6, 6, 1), None, B101).unwrap();
    assert_eq!(dst.data, OCV_PYRAMIDS_UP_U8_6X6.to_vec());
    // imgproc_geom.py: pyramids.up_u8_6x6_reflect101 (the explicit default border)
    assert_eq!(dst.data, OCV_PYRAMIDS_UP_U8_6X6_REFLECT101.to_vec());
}

/// More sizes and channels, and odd destination sizes: an extra last column repeats the
/// `8*src[n-1]` column, an extra last row repeats row `2n-2`, and `2n-1` crops.
#[test]
fn pyr_up_sizes_and_channels_match_opencv() {
    let cases = [
        // imgproc_geom.py: pyramids.up_u8_8x8
        (
            "8x8",
            pattern_u8(8, 8, 1),
            None,
            OCV_PYRAMIDS_UP_U8_8X8.to_vec(),
        ),
        // imgproc_geom.py: pyramids.up_u8_9x7
        (
            "9x7",
            pattern_u8(9, 7, 1),
            None,
            OCV_PYRAMIDS_UP_U8_9X7.to_vec(),
        ),
        // imgproc_geom.py: pyramids.up_u8c3
        (
            "c3",
            pattern_u8(6, 7, 3),
            None,
            OCV_PYRAMIDS_UP_U8C3.to_vec(),
        ),
        // imgproc_geom.py: pyramids.up_u8_6x6_dsize_13x13
        (
            "dsize 13x13",
            pattern_u8(6, 6, 1),
            Some(Size::new(13, 13)),
            OCV_PYRAMIDS_UP_U8_6X6_DSIZE_13X13.to_vec(),
        ),
        // imgproc_geom.py: pyramids.up_u8_6x6_dsize_13x11
        (
            "dsize 13x11",
            pattern_u8(6, 6, 1),
            Some(Size::new(13, 11)),
            OCV_PYRAMIDS_UP_U8_6X6_DSIZE_13X11.to_vec(),
        ),
        // imgproc_geom.py: pyramids.up_u8_6x6_dsize_11x11 (|11 - 12| == 11 % 2: accepted)
        (
            "dsize 11x11",
            pattern_u8(6, 6, 1),
            Some(Size::new(11, 11)),
            OCV_PYRAMIDS_UP_U8_6X6_DSIZE_11X11.to_vec(),
        ),
        // imgproc_geom.py: pyramids.up_u8c3_dsize_15x13
        (
            "c3 dsize 15x13",
            pattern_u8(6, 7, 3),
            Some(Size::new(15, 13)),
            OCV_PYRAMIDS_UP_U8C3_DSIZE_15X13.to_vec(),
        ),
    ];
    for (what, src, dsize, expected) in cases {
        let dst = pyr_up(&src, dsize, B101).unwrap();
        if let Some(d) = dsize {
            assert_eq!((dst.cols, dst.rows), (d.width, d.height), "{what}");
        }
        assert_eq!(dst.data, expected, "{what}");
    }
}

#[test]
fn pyr_up_float_matches_opencv() {
    // imgproc_geom.py: pyramids.up_f32_6x6
    let dst = pyr_up(&to_f32(&pattern_u8(6, 6, 1)), None, B101).unwrap();
    assert_close(&dst.data, &OCV_PYRAMIDS_UP_F32_6X6, 1e-6, "f32");
    let third = Matrix::from_vec(
        6,
        6,
        1,
        pattern_u8(6, 6, 1)
            .data
            .iter()
            .map(|&v| v as f32 / 3.0)
            .collect(),
    );
    // imgproc_geom.py: pyramids.up_f32_6x6_third
    let dst = pyr_up(&third, None, B101).unwrap();
    assert_close(&dst.data, &OCV_PYRAMIDS_UP_F32_6X6_THIRD, 1e-6, "f32 / 3");
    // imgproc_geom.py: pyramids.up_f32_6x6_third_dsize_13x11
    let dst = pyr_up(&third, Some(Size::new(13, 11)), B101).unwrap();
    assert_close(
        &dst.data,
        &OCV_PYRAMIDS_UP_F32_6X6_THIRD_DSIZE_13X11,
        1e-6,
        "f32 / 3 dsize 13x11",
    );
    // imgproc_geom.py: pyramids.up_f32_6x6_third_dsize_13x13
    let dst = pyr_up(&third, Some(Size::new(13, 13)), B101).unwrap();
    assert_close(
        &dst.data,
        &OCV_PYRAMIDS_UP_F32_6X6_THIRD_DSIZE_13X13,
        1e-6,
        "f32 / 3 dsize 13x13",
    );
}

/// Signed i16 values: OpenCV's `FixPtCast` (`(x + 32) >> 6`) rounds the 11 negative ties of
/// this input up, not away from zero.
#[test]
fn pyr_up_i16_signed_matches_opencv() {
    // imgproc_geom.py: pyramids.up_i16_signed
    let src = Matrix::from_vec(
        6,
        6,
        1,
        pattern_u8(6, 6, 1)
            .data
            .iter()
            .map(|&v| v as i16 * 129 - 16000)
            .collect(),
    );
    let dst = pyr_up(&src, None, B101).unwrap();
    assert_eq!(dst.data, OCV_PYRAMIDS_UP_I16_SIGNED.to_vec());
}

/// pyrUp asserts `borderType == BORDER_DEFAULT` (reflect-101) and the destination size
/// rule `|dsize - ssize*2| == dsize % 2`; i8 and i32 are unsupported depths.
#[test]
fn pyr_up_rejects_what_opencv_rejects() {
    let img = pattern_u8(6, 6, 1);
    // imgproc_geom.py: pyramids.up_u8_6x6_replicate and up_u8_6x6_reflect
    // ("borderType == BORDER_DEFAULT"); every other border fails the same assertion.
    for border in [
        BorderTypes::Replicate,
        BorderTypes::Reflect,
        BorderTypes::Constant,
        BorderTypes::Wrap,
        BorderTypes::Transparent,
        BorderTypes::Isolated,
    ] {
        assert!(
            matches!(
                pyr_up(&img, None, border),
                Err(PureCvError::InvalidInput(_))
            ),
            "{border:?}"
        );
    }
    // imgproc_geom.py: pyramids.up_u8_6x6_dsize_12x14 is the measured case; 14x12 and 10x12
    // are rule-derived from the assertion at
    // https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/pyramids.cpp#L1060-L1061
    for dsize in [Size::new(12, 14), Size::new(14, 12), Size::new(10, 12)] {
        assert!(
            matches!(
                pyr_up(&img, Some(dsize), B101),
                Err(PureCvError::InvalidInput(_))
            ),
            "{dsize:?}"
        );
    }
    // imgproc_geom.py: pyramids.up_i8 and up_i32 ("cv2.error: -210")
    assert!(matches!(
        pyr_up(&Matrix::<i8>::new(6, 6, 1), None, B101),
        Err(PureCvError::InvalidInput(_))
    ));
    assert!(matches!(
        pyr_up(&Matrix::<i32>::new(6, 6, 1), None, B101),
        Err(PureCvError::InvalidInput(_))
    ));
    // u32, i64 and u64 have no OpenCV depth.
    assert!(matches!(
        pyr_up(&Matrix::<u32>::new(6, 6, 1), None, B101),
        Err(PureCvError::InvalidInput(_))
    ));
    assert!(matches!(
        pyr_up(&Matrix::<u64>::new(6, 6, 1), None, B101),
        Err(PureCvError::InvalidInput(_))
    ));
}

/// buildPyramid asserts `borderType != BORDER_CONSTANT` before building any level, so even
/// `max_level == 0` is rejected (cv2 does not bind buildPyramid; this is its source:
/// https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/pyramids.cpp#L1675-L1679).
#[test]
fn build_pyramid_rejects_constant_border() {
    for max_level in [0, 2] {
        assert!(
            matches!(
                build_pyramid(&pattern_u8(8, 8, 1), max_level, BorderTypes::Constant),
                Err(PureCvError::InvalidInput(_))
            ),
            "max_level {max_level}"
        );
    }
}

/// OpenCV's `FixPtCast` (`(x + 128) >> 8`, an arithmetic shift) rounds -36.5 to -36,
/// not to -37.
#[test]
fn pyr_down_i16_negative_ties_round_up() {
    let src = Matrix::from_vec(
        8,
        8,
        1,
        pattern_u8(8, 8, 1)
            .data
            .iter()
            .map(|&v| v as i16 - 128)
            .collect(),
    );
    let dst = pyr_down(&src, None, B101).unwrap();
    assert_eq!(dst.data, OCV_PYRAMIDS_DOWN_I16_SIGNED.to_vec());
}

// ---------------------------------------------------------------------------------------
// cvt_color (imgproc_color_hist.py, "cvt_color", "*2gray_exhaustive")
// ---------------------------------------------------------------------------------------

#[test]
fn cvt_color_gray_to_color_matches_opencv() {
    let gray = Matrix::from_vec(1, 6, 1, vec![0u8, 1, 127, 128, 254, 255]);
    for (code, expected) in [
        (
            ColorConversionCode::COLOR_GRAY2RGB,
            OCV_CVT_COLOR_GRAY2RGB.to_vec(),
        ),
        (
            ColorConversionCode::COLOR_GRAY2BGR,
            OCV_CVT_COLOR_GRAY2BGR.to_vec(),
        ),
        (
            ColorConversionCode::COLOR_GRAY2RGBA,
            OCV_CVT_COLOR_GRAY2RGBA.to_vec(),
        ),
        (
            ColorConversionCode::COLOR_GRAY2BGRA,
            OCV_CVT_COLOR_GRAY2BGRA.to_vec(),
        ),
    ] {
        assert_eq!(cvt_color(&gray, code).unwrap().data, expected, "{code:?}");
    }
}

/// Converts all 2^24 (r, g, b) triples, stored at the channel offsets `rgb_at` of a
/// `channels`-channel image, and counts the pixels that differ from OpenCV 4.10.0's
/// `RGB2Gray<uchar>`: `(9798 R + 19235 G + 3735 B + 16384) >> 15`. The script checks that this
/// formula equals `cv2.cvtColor` on every triple, for the four channel orders. A fourth
/// channel holds `(r + g + b) % 256`, as in the script, and must be ignored.
fn gray_mismatches(code: ColorConversionCode, channels: usize, rgb_at: [usize; 3]) -> usize {
    let mut src = Matrix::<u8>::new(4096, 4096, channels);
    for (i, px) in src.data.chunks_exact_mut(channels).enumerate() {
        let (r, g, b) = (i >> 16 & 255, i >> 8 & 255, i & 255);
        if channels == 4 {
            px[3] = (r + g + b) as u8;
        }
        px[rgb_at[0]] = r as u8;
        px[rgb_at[1]] = g as u8;
        px[rgb_at[2]] = b as u8;
    }
    let gray = cvt_color(&src, code).unwrap();
    assert_eq!(gray.data.len(), 1 << 24);
    gray.data
        .iter()
        .enumerate()
        .filter(|&(i, &v)| {
            let (r, g, b) = (i >> 16 & 255, i >> 8 & 255, i & 255);
            v != ((r * 9798 + g * 19235 + b * 3735 + (1 << 14)) >> 15) as u8
        })
        .count()
}

/// `imgproc_color_hist.py`, "rgb2gray_exhaustive".
#[test]
fn cvt_color_rgb_to_gray_exhaustive() {
    let code = ColorConversionCode::COLOR_RGB2GRAY;
    assert_eq!(gray_mismatches(code, 3, [0, 1, 2]), 0);
}

/// `imgproc_color_hist.py`, "bgr2gray_exhaustive".
#[test]
fn cvt_color_bgr_to_gray_exhaustive() {
    let code = ColorConversionCode::COLOR_BGR2GRAY;
    assert_eq!(gray_mismatches(code, 3, [2, 1, 0]), 0);
}

/// `imgproc_color_hist.py`, "rgba2gray_exhaustive".
#[test]
fn cvt_color_rgba_to_gray_exhaustive() {
    let code = ColorConversionCode::COLOR_RGBA2GRAY;
    assert_eq!(gray_mismatches(code, 4, [0, 1, 2]), 0);
}

/// `imgproc_color_hist.py`, "bgra2gray_exhaustive".
#[test]
fn cvt_color_bgra_to_gray_exhaustive() {
    let code = ColorConversionCode::COLOR_BGRA2GRAY;
    assert_eq!(gray_mismatches(code, 4, [2, 1, 0]), 0);
}

// ---------------------------------------------------------------------------------------
// calc_hist / calc_back_project / compare_hist (imgproc_color_hist.py)
// ---------------------------------------------------------------------------------------

fn uni(lo: f32, hi: f32) -> RangeSpec {
    RangeSpec::Uniform(lo, hi)
}

#[test]
fn calc_hist_uniform_matches_opencv() {
    let img = pattern_u8(8, 8, 1);
    let img3 = pattern_u8(6, 7, 3);
    let mut mask = Matrix::<u8>::new(8, 8, 1);
    for y in 2..6 {
        for x in 1..7 {
            mask.set(y, x, 0, 1);
        }
    }
    let ch0 = Matrix::from_vec(6, 7, 1, img3.data.iter().step_by(3).copied().collect());
    let f = to_f32(&img);
    let fs = Matrix::from_vec(8, 8, 1, f.data.iter().map(|v| v / 255.0).collect());
    let ub = Matrix::from_vec(1, 5, 1, vec![0.0f32, 0.5, 1.0, 1.5, 2.0]);
    let r256 = || uni(0.0, 256.0);
    let cases: [(&str, Matrix<f32>, &[f32]); 11] = [
        (
            "8 bins",
            calc_hist(&[&img], &[0], None, &[8], &[r256()], false, None).unwrap(),
            &OCV_CALC_HIST_U8_8BINS_0_256,
        ),
        (
            "mask",
            calc_hist(&[&img], &[0], Some(&mask), &[8], &[r256()], false, None).unwrap(),
            &OCV_CALC_HIST_U8_8BINS_0_256_MASK,
        ),
        (
            "5 bins",
            calc_hist(&[&img], &[0], None, &[5], &[r256()], false, None).unwrap(),
            &OCV_CALC_HIST_U8_5BINS_0_256,
        ),
        (
            "50..200",
            calc_hist(&[&img], &[0], None, &[4], &[uni(50.0, 200.0)], false, None).unwrap(),
            &OCV_CALC_HIST_U8_4BINS_50_200,
        ),
        (
            "50.5..200.5",
            calc_hist(&[&img], &[0], None, &[4], &[uni(50.5, 200.5)], false, None).unwrap(),
            &OCV_CALC_HIST_U8_4BINS_50_5_200_5,
        ),
        (
            "c3 ch1",
            calc_hist(&[&img3], &[1], None, &[8], &[r256()], false, None).unwrap(),
            &OCV_CALC_HIST_U8C3_CH1_8BINS,
        ),
        (
            "2-D",
            calc_hist(
                &[&img3],
                &[0, 2],
                None,
                &[4, 4],
                &[r256(), r256()],
                false,
                None,
            )
            .unwrap(),
            &OCV_CALC_HIST_U8C3_CH0_CH2_4X4BINS,
        ),
        (
            "two images",
            calc_hist(
                &[&img3, &ch0],
                &[0, 3],
                None,
                &[2, 2],
                &[r256(), r256()],
                false,
                None,
            )
            .unwrap(),
            &OCV_CALC_HIST_TWO_IMAGES_CH0_CH3_2X2BINS,
        ),
        (
            "f32",
            calc_hist(&[&f], &[0], None, &[8], &[r256()], false, None).unwrap(),
            &OCV_CALC_HIST_F32_8BINS_0_256,
        ),
        (
            "f32 0..1",
            calc_hist(&[&fs], &[0], None, &[4], &[uni(0.0, 1.0)], false, None).unwrap(),
            &OCV_CALC_HIST_F32_4BINS_0_1_SCALED,
        ),
        (
            "upper bound",
            calc_hist(&[&ub], &[0], None, &[2], &[uni(0.0, 2.0)], false, None).unwrap(),
            &OCV_CALC_HIST_F32_VALUE_AT_UPPER_BOUND,
        ),
    ];
    for (what, h, expected) in cases {
        assert_close(&h.data, expected, 0.0, what);
    }
    let h8 = calc_hist(&[&img], &[0], None, &[8], &[r256()], false, None).unwrap();
    let acc = calc_hist(&[&img], &[0], None, &[8], &[r256()], true, Some(&h8)).unwrap();
    assert_close(
        &acc.data,
        &OCV_CALC_HIST_U8_ACCUMULATE_TWICE,
        0.0,
        "accumulate",
    );
}

/// The values of any depth as `f32`; exact for `u8`, `u16` and `f32`.
fn values<T: Into<f32> + Copy>(m: &Matrix<T>) -> Vec<f32> {
    m.data.iter().map(|&v| v.into()).collect()
}

#[test]
fn calc_back_project_matches_opencv() {
    let img = pattern_u8(8, 8, 1);
    let img3 = pattern_u8(6, 7, 3);
    let r256 = || uni(0.0, 256.0);
    let h8 = calc_hist(&[&img], &[0], None, &[8], &[r256()], false, None).unwrap();
    let h4 = calc_hist(&[&img], &[0], None, &[4], &[uni(50.0, 200.0)], false, None).unwrap();
    let h2 = calc_hist(
        &[&img3],
        &[0, 2],
        None,
        &[4, 4],
        &[r256(), r256()],
        false,
        None,
    )
    .unwrap();
    let cases: [(&str, Vec<f32>, &[f32]); 6] = [
        (
            "scale 1",
            values(&calc_back_project(&[&img], &[0], &[8], &h8, &[r256()], 1.0).unwrap()),
            &OCV_CALC_BACK_PROJECT_U8_8BINS_SCALE1,
        ),
        (
            "scale 0.5",
            values(&calc_back_project(&[&img], &[0], &[8], &h8, &[r256()], 0.5).unwrap()),
            &OCV_CALC_BACK_PROJECT_U8_8BINS_SCALE0_5,
        ),
        (
            "scale 50",
            values(&calc_back_project(&[&img], &[0], &[8], &h8, &[r256()], 50.0).unwrap()),
            &OCV_CALC_BACK_PROJECT_U8_8BINS_SCALE50_SATURATES,
        ),
        (
            "out of range",
            values(&calc_back_project(&[&img], &[0], &[4], &h4, &[uni(50.0, 200.0)], 1.0).unwrap()),
            &OCV_CALC_BACK_PROJECT_U8_4BINS_50_200_OUT_OF_RANGE_ZERO,
        ),
        (
            "f32 src",
            values(&calc_back_project(&[&to_f32(&img)], &[0], &[8], &h8, &[r256()], 1.0).unwrap()),
            &OCV_CALC_BACK_PROJECT_F32_8BINS_SCALE1,
        ),
        (
            "2-D",
            values(
                &calc_back_project(&[&img3], &[0, 2], &[4, 4], &h2, &[r256(), r256()], 1.0)
                    .unwrap(),
            ),
            &OCV_CALC_BACK_PROJECT_U8C3_CH0_CH2_SCALE1,
        ),
    ];
    for (what, bp, expected) in cases {
        assert_close(&bp, expected, 0.0, what);
    }
}

/// OpenCV writes the back projection in the images' depth: u8 images get
/// `saturate_cast<uchar>(h * scale)` (rounded), f32 images get the unclamped product.
#[test]
fn calc_back_project_output_depth() {
    let img = pattern_u8(8, 8, 1);
    let h8 = calc_hist(&[&img], &[0], None, &[8], &[uni(0.0, 256.0)], false, None).unwrap();
    let u = calc_back_project(&[&img], &[0], &[8], &h8, &[uni(0.0, 256.0)], 0.3).unwrap();
    assert_close(
        &values(&u),
        &OCV_CALC_BACK_PROJECT_U8_8BINS_SCALE0_3,
        0.0,
        "u8 rounds",
    );
    let f = calc_back_project(&[&to_f32(&img)], &[0], &[8], &h8, &[uni(0.0, 256.0)], 50.0).unwrap();
    assert_close(
        &values(&f),
        &OCV_CALC_BACK_PROJECT_F32_8BINS_SCALE50,
        0.0,
        "f32 not clamped",
    );
}

/// Projects `hist` (8 bins over [0, 8)) onto a one-row image of `pixels`; pixel value `i`
/// reads bin `i` and 8 is out of range (`project` in `imgproc_color_hist.py`).
fn project_row<T>(pixels: &[i64], hist: [f32; 8], scale: f32) -> Result<Matrix<T>, PureCvError>
where
    T: SaturateCast + num_traits::ToPrimitive + Default + Send + Sync + 'static,
{
    let row = pixels.iter().map(|&v| T::saturate_from_i64(v)).collect();
    let img = Matrix::from_vec(1, pixels.len(), 1, row);
    let hist = Matrix::from_vec(8, 1, 1, hist.to_vec());
    calc_back_project(&[&img], &[0], &[8], &hist, &[uni(0.0, 8.0)], scale)
}

/// The script's 1x9 image `px9`: every bin once, then the out-of-range value.
const RAMP: [i64; 9] = [0, 1, 2, 3, 4, 5, 6, 7, 8];

/// `imgproc_color_hist.py`, "calc_back_project": `u8_ties_negative` and `u16_ties_saturates`.
/// `saturate_cast` rounds ties to even and clamps to the range of the images' depth.
#[test]
fn calc_back_project_rounds_and_saturates_to_the_image_depth() {
    let u8_hist = [0.5, 1.5, 2.5, 3.5, -0.5, -3.0, 254.5, 300.0];
    assert_close(
        &values(&project_row::<u8>(&RAMP, u8_hist, 1.0).unwrap()),
        &[0.0, 2.0, 2.0, 4.0, 0.0, 0.0, 254.0, 255.0, 0.0],
        0.0,
        "u8",
    );
    let u16_hist = [2.5, 3.5, 300.0, 65534.5, 65535.5, 70000.0, -3.0, 0.4];
    assert_close(
        &values(&project_row::<u16>(&RAMP, u16_hist, 1.0).unwrap()),
        &[2.0, 4.0, 300.0, 65534.0, 65535.0, 65535.0, 0.0, 0.0, 0.0],
        0.0,
        "u16",
    );
}

/// `imgproc_color_hist.py`, "calc_back_project": `u8_ties_negative_1x4` and
/// `u16_ties_saturates_1x4`. The same conversion when the image has fewer pixels than the
/// histogram has bins, where purecv converts per pixel instead of per bin.
#[test]
fn calc_back_project_with_fewer_pixels_than_bins() {
    let pixels = [2, 5, 7, 8];
    let u8_hist = [0.5, 1.5, 2.5, 3.5, -0.5, -3.0, 254.5, 300.0];
    let u8_bp = project_row::<u8>(&pixels, u8_hist, 1.0).unwrap();
    assert_close(&values(&u8_bp), &[2.0, 0.0, 255.0, 0.0], 0.0, "u8");
    let u16_hist = [2.5, 3.5, 300.0, 65534.5, 65535.5, 70000.0, -3.0, 0.4];
    let u16_bp = project_row::<u16>(&pixels, u16_hist, 1.0).unwrap();
    assert_close(&values(&u16_bp), &[300.0, 65535.0, 0.0, 0.0], 0.0, "u16");
}

/// The documented difference, `imgproc_color_hist.py`, "calc_back_project":
/// `u8_product_2pow31` and `u16_product_2pow31`. For the products of 2^31 or more (pixels 1,
/// 2 and 3) OpenCV's `cvRound` overflows and gives 0; purecv clamps to the maximum, see
/// `SaturateCast`. The other pixels are OpenCV's.
#[test]
fn calc_back_project_clamps_products_of_2_pow_31() {
    let hist = [2147483520.0, 2147483648.0, 3e9, 1e12, -3e9, 1.0, 2.0, 3.0];
    for (bp, max) in [
        (values(&project_row::<u8>(&RAMP, hist, 1.0).unwrap()), 255.0),
        (
            values(&project_row::<u16>(&RAMP, hist, 1.0).unwrap()),
            65535.0,
        ),
    ] {
        let expected = [max, max, max, max, 0.0, 1.0, 2.0, 3.0, 0.0];
        assert_close(&bp, &expected, 0.0, "clamped");
    }
}

/// `imgproc_color_hist.py`, "calc_back_project": `u8_float_product` and `u16_float_product`.
/// `25 * 0.1f` is the tie 2.5 in `f32` (-> 2) and lies above it in `f64` (-> 3).
#[test]
fn calc_back_project_multiplies_in_f32() {
    let hist = [25.0, 35.0, 45.0, 65.0, 85.0, 5.0, 15.0, 24.0];
    let expected = [2.0, 4.0, 4.0, 6.0, 8.0, 0.0, 2.0, 2.0, 0.0];
    let u8_bp = project_row::<u8>(&RAMP, hist, 0.1).unwrap();
    assert_close(&values(&u8_bp), &expected, 0.0, "u8");
    let u16_bp = project_row::<u16>(&RAMP, hist, 0.1).unwrap();
    assert_close(&values(&u16_bp), &expected, 0.0, "u16");
}

/// `imgproc_color_hist.py`, "calc_back_project": `f32_negative`. `f32` images get the plain
/// product: negative values and values above 255 are kept.
#[test]
fn calc_back_project_f32_is_not_clamped() {
    let hist = [-2.5, 0.25, 300.5, -1000.0, 0.1, 70000.0, 1.0, -0.75];
    assert_close(
        &values(&project_row::<f32>(&RAMP, hist, 1.5).unwrap()),
        &[
            -3.75, 0.375, 450.75, -1500.0, 0.15, 105000.0, 1.5, -1.125, 0.0,
        ],
        0.0,
        "f32",
    );
}

/// `imgproc_color_hist.py`, "calc_back_project": `rejected_int8`, `rejected_int16`,
/// `rejected_int32` and `rejected_float64`, all error -210 (`StsUnsupportedFormat`).
#[test]
fn calc_back_project_rejects_other_depths() {
    fn rejected<T>() -> bool
    where
        T: SaturateCast + num_traits::ToPrimitive + Default + Send + Sync + 'static,
    {
        matches!(
            project_row::<T>(&RAMP, [1.0; 8], 1.0),
            Err(PureCvError::InvalidInput(_))
        )
    }
    assert!(rejected::<i8>(), "i8");
    assert!(rejected::<i16>(), "i16");
    assert!(rejected::<i32>(), "i32");
    assert!(rejected::<f64>(), "f64");
}

#[test]
fn compare_hist_matches_opencv() {
    let h1 = Matrix::from_vec(6, 1, 1, vec![1.0f32, 2.0, 3.0, 0.0, 5.0, 0.5]);
    let h2 = Matrix::from_vec(6, 1, 1, vec![1.5f32, 0.0, 3.0, 1.0, 4.0, 0.5]);
    for (m, expected, expected_self) in [
        (HistCompMethods::Correl, 0.8117281367244044, 1.0),
        (HistCompMethods::ChiSqr, 2.45, 0.0),
        (HistCompMethods::Intersection, 8.5, 11.5),
        (HistCompMethods::Bhattacharyya, 0.37734127902696846, 0.0),
        (HistCompMethods::ChiSqrAlt, 6.4222222222222225, 0.0),
        (HistCompMethods::KullbackLeibler, 48.148248869463686, 0.0),
    ] {
        assert!(
            (compare_hist(&h1, &h2, m).unwrap() - expected).abs() <= 1e-12,
            "{m:?}"
        );
        assert!(
            (compare_hist(&h1, &h1, m).unwrap() - expected_self).abs() <= 1e-12,
            "{m:?} self"
        );
    }
}

/// OpenCV: HISTCMP_INTERSECT = 2, HISTCMP_BHATTACHARYYA = 3, HISTCMP_CHISQR_ALT = 4.
#[test]
fn hist_comp_methods_discriminants_match_opencv() {
    assert_eq!(HistCompMethods::Correl as i32, 0);
    assert_eq!(HistCompMethods::ChiSqr as i32, 1);
    assert_eq!(HistCompMethods::Intersection as i32, 2);
    assert_eq!(HistCompMethods::Bhattacharyya as i32, 3);
    assert_eq!(HistCompMethods::ChiSqrAlt as i32, 4);
    assert_eq!(HistCompMethods::KullbackLeibler as i32, 5);
}

// ---------------------------------------------------------------------------------------
// equalize_hist / Clahe (imgproc_color_hist.py, "equalize_hist", "clahe")
// ---------------------------------------------------------------------------------------

#[test]
fn equalize_hist_matches_opencv() {
    assert_eq!(
        equalize_hist(&pattern_quad(16, 16)).unwrap().data,
        OCV_EQUALIZE_HIST_U8_16X16.to_vec()
    );
    assert_eq!(
        equalize_hist(&pattern_u8(8, 8, 1)).unwrap().data,
        OCV_EQUALIZE_HIST_U8_8X8.to_vec()
    );
    assert_eq!(
        equalize_hist(&Matrix::from_vec(3, 3, 1, vec![77u8; 9]))
            .unwrap()
            .data,
        OCV_EQUALIZE_HIST_U8_CONSTANT.to_vec()
    );
    assert_eq!(
        equalize_hist(&Matrix::from_vec(1, 4, 1, vec![10u8, 10, 10, 200]))
            .unwrap()
            .data,
        OCV_EQUALIZE_HIST_U8_TWO_VALUES.to_vec()
    );
}

/// LUT value 42.5 (and 212.5): OpenCV's `saturate_cast<uchar>(float)` rounds to even.
#[test]
fn equalize_hist_ties_round_half_to_even() {
    let src = Matrix::from_vec(1, 7, 1, vec![0u8, 10, 20, 30, 40, 50, 60]);
    assert_eq!(
        equalize_hist(&src).unwrap().data,
        OCV_EQUALIZE_HIST_U8_TIE_HALF_EVEN.to_vec()
    );
}

/// The scale is a `float`: `7 * (255 / 14)` is just below 127.5 in `f32` and the tie itself in
/// `f64`; `25 * (255 / 50)` is the tie in `f32` and just below it in `f64`.
#[test]
fn equalize_hist_scales_in_f32() {
    // imgproc_color_hist.py: "equalize_hist", u8_float_scale_{14,50}: the value of the pixels
    // equal to 100 (0 stays 0 and 200 becomes 255)
    for (n, expected) in [(14, 127u8), (50, 128)] {
        let mut src = vec![0u8];
        src.extend(vec![100; n / 2]);
        src.extend(vec![200; n / 2]);
        let mut out = vec![0u8];
        out.extend(vec![expected; n / 2]);
        out.extend(vec![255; n / 2]);
        let dst = equalize_hist(&Matrix::from_vec(1, n + 1, 1, src)).unwrap();
        assert_eq!(dst.data, out, "{n}");
    }
}

#[test]
fn clahe_matches_opencv() {
    let q32 = pattern_quad(32, 32);
    let q30 = pattern_quad(30, 29);
    let q16 = pattern_quad(16, 16);
    let c40 = create_clahe(40.0, Size2i::new(8, 8));
    assert_eq!(
        c40.apply_u8(&q32).unwrap().data,
        OCV_CLAHE_U8_32X32_CLIP40_0_TILES8X8.to_vec(),
        "32x32"
    );
    assert_eq!(
        c40.apply_u8(&q30).unwrap().data,
        OCV_CLAHE_U8_30X29_CLIP40_0_TILES8X8.to_vec(),
        "30x29 padded"
    );
    let c2 = Clahe::new(2.0, Size2i::new(4, 4));
    assert_eq!(
        c2.apply_u8(&q16).unwrap().data,
        OCV_CLAHE_U8_16X16_CLIP2_TILES4X4.to_vec(),
        "16x16"
    );
    let q16w = Matrix::from_vec(
        16,
        16,
        1,
        q16.data.iter().map(|&v| v as u16 * 257).collect(),
    );
    assert_eq!(
        c2.apply_u16(&q16w).unwrap().data,
        OCV_CLAHE_U16_16X16_CLIP2_TILES4X4.to_vec(),
        "u16"
    );
}

/// OpenCV pads *both* dimensions when either is not divisible by the tile grid; a divisible
/// dimension then gets a whole extra tile (`tilesY - h % tilesY` = `tilesY`).
#[test]
fn clahe_pads_like_opencv() {
    let c = Clahe::new(0.0, Size2i::new(2, 2));
    assert_eq!(
        c.apply_u8(&pattern_quad(30, 29)).unwrap().data,
        OCV_CLAHE_U8_30X29_CLIP0_0_TILES2X2.to_vec()
    );
}

/// The padding in each combination of divisible sides, imgproc_color_hist.py: "clahe",
/// u8_{30x30,29x30,29x31,3x2,1x7}_*. 30x30/2x2 divides on both sides (no padding, a pin);
/// 29x30/2x2 divides only on the columns and 1x7/4x1 only on the rows (they get a whole extra
/// tile); 29x31/3x4, 3x2/8x8 and 1x7/4x4 divide on neither (pins). In the last two the padding is
/// larger than the image, so the reflection folds more than once (and a single row repeats).
#[test]
fn clahe_u8_padding_sides_match_opencv() {
    #[allow(clippy::type_complexity)]
    let cases: [(usize, usize, f64, (i32, i32), &[u8]); 6] = [
        (30, 30, 0.0, (2, 2), &OCV_CLAHE_U8_30X30_CLIP0_0_TILES2X2),
        (29, 30, 0.0, (2, 2), &OCV_CLAHE_U8_29X30_CLIP0_0_TILES2X2),
        (29, 31, 2.0, (3, 4), &OCV_CLAHE_U8_29X31_CLIP2_0_TILES3X4),
        (3, 2, 0.0, (8, 8), &OCV_CLAHE_U8_3X2_CLIP0_0_TILES8X8),
        (1, 7, 0.0, (4, 4), &OCV_CLAHE_U8_1X7_CLIP0_0_TILES4X4),
        (1, 7, 2.0, (4, 1), &OCV_CLAHE_U8_1X7_CLIP2_0_TILES4X1),
    ];
    for (rows, cols, clip, (tx, ty), expected) in cases {
        let c = Clahe::new(clip, Size2i::new(tx, ty));
        assert_eq!(
            c.apply_u8(&pattern_quad(rows, cols)).unwrap().data,
            expected.to_vec(),
            "{rows}x{cols} clip {clip} tiles {tx}x{ty}"
        );
    }
}

/// The same for 16U (the padding is shared): imgproc_color_hist.py: "clahe", u16_*. The first
/// divides only on the columns, the other two on neither.
#[test]
fn clahe_u16_padding_sides_match_opencv() {
    #[allow(clippy::type_complexity)]
    let cases: [(usize, usize, f64, (i32, i32), &[u16]); 3] = [
        (29, 30, 0.0, (2, 2), &OCV_CLAHE_U16_29X30_CLIP0_0_TILES2X2),
        (29, 31, 2.0, (3, 4), &OCV_CLAHE_U16_29X31_CLIP2_0_TILES3X4),
        (3, 2, 0.0, (8, 8), &OCV_CLAHE_U16_3X2_CLIP0_0_TILES8X8),
    ];
    for (rows, cols, clip, (tx, ty), expected) in cases {
        let wide = pattern_quad(rows, cols)
            .data
            .iter()
            .map(|&v| u16::from(v) * 200)
            .collect();
        let c = Clahe::new(clip, Size2i::new(tx, ty));
        assert_eq!(
            c.apply_u16(&Matrix::from_vec(rows, cols, 1, wide))
                .unwrap()
                .data,
            expected.to_vec(),
            "{rows}x{cols} clip {clip} tiles {tx}x{ty}"
        );
    }
}

/// OpenCV computes the LUT and the bilinear blend in `float` and rounds half to even.
#[test]
fn clahe_rounding_matches_opencv() {
    let c = Clahe::new(2.0, Size2i::new(4, 4));
    assert_eq!(
        c.apply_u8(&pattern_quad(32, 32)).unwrap().data,
        OCV_CLAHE_U8_32X32_CLIP2_0_TILES4X4.to_vec()
    );
    // imgproc_color_hist.py: "clahe", u8_32x32_clip0.0_tiles2x2
    let c = Clahe::new(0.0, Size2i::new(2, 2));
    assert_eq!(
        c.apply_u8(&pattern_quad(32, 32)).unwrap().data,
        OCV_CLAHE_U8_32X32_CLIP0_0_TILES2X2.to_vec()
    );
}

/// The same for 16U, whose LUT has 65536 entries.
#[test]
fn clahe_u16_rounding_matches_opencv() {
    // imgproc_color_hist.py: "clahe", u16_32x32_clip40_tiles8x8
    let q32 = pattern_quad(32, 32);
    let wide = q32.data.iter().map(|&v| u16::from(v) * 200).collect();
    let c = Clahe::new(40.0, Size2i::new(8, 8));
    assert_eq!(
        c.apply_u16(&Matrix::from_vec(32, 32, 1, wide))
            .unwrap()
            .data,
        OCV_CLAHE_U16_32X32_CLIP40_TILES8X8.to_vec()
    );
}

// ---------------------------------------------------------------------------------------
// canny (imgproc_feature.py, "canny")
// ---------------------------------------------------------------------------------------

/// OpenCV: single-pixel edges (`m > left && m >= right` non-maximum suppression on CV_16S
/// Sobel with BORDER_REPLICATE), and border pixels can be edges.
#[test]
fn canny_matches_opencv() {
    let sq = square_u8(16, 20, 220, 4, 12);
    assert_eq!(
        canny(&sq, 50.0, 150.0, 3, false).unwrap().data,
        OCV_CANNY_SQUARE_T50_T150.to_vec(),
        "square"
    );
    let p = pattern_u8(8, 8, 1);
    assert_eq!(
        canny(&p, 100.0, 200.0, 3, false).unwrap().data,
        OCV_CANNY_PATTERN_T100_T200.to_vec(),
        "pattern"
    );
}

/// `mixed` of imgproc_feature.py: `square_u8(16, 20, 160)` plus the ramp `3 * x`.
fn mixed_u8() -> Matrix<u8> {
    let mut m = square_u8(16, 20, 160, 4, 12);
    for (i, v) in m.data.iter_mut().enumerate() {
        *v += 3 * (i % 16) as u8;
    }
    m
}

/// `diamond_u8` of imgproc_feature.py: 200 inside `|x - 12| + |y - 11| <= 7`, 30 outside.
fn diamond_u8() -> Matrix<u8> {
    let (rows, cols) = (24, 26);
    let data = (0..rows * cols)
        .map(|i| {
            let (y, x) = ((i / cols) as i32, (i % cols) as i32);
            if (x - 12).abs() + (y - 11).abs() <= 7 {
                200
            } else {
                30
            }
        })
        .collect();
    Matrix::from_vec(rows, cols, 1, data)
}

/// `border_u8` of imgproc_feature.py: 12x14, 30, row 0 and column 0 at 200, the corner from
/// row 9 and column 10 at 160.
fn border_u8() -> Matrix<u8> {
    let (rows, cols) = (12, 14);
    let data = (0..rows * cols)
        .map(|i| {
            let (y, x) = (i / cols, i % cols);
            if y == 0 || x == 0 {
                200
            } else if y >= 9 && x >= 10 {
                160
            } else {
                30
            }
        })
        .collect();
    Matrix::from_vec(rows, cols, 1, data)
}

/// `blobs_u8` of imgproc_feature.py: 14 discs of hashed centres, radii and levels over hashed
/// noise, 75x101.
fn blobs_u8() -> Matrix<u8> {
    let (rows, cols) = (75u32, 101u32);
    let mut level = vec![40u32; (rows * cols) as usize];
    for i in 0..14u32 {
        let h = ref_hash32(i ^ 0x9e37_79b9);
        let (cx, cy) = ((h % cols) as i64, ((h >> 8) % rows) as i64);
        let (r, v) = (3 + ((h >> 16) % 13) as i64, (h >> 24) & 0xdf);
        for y in 0..rows as i64 {
            for x in 0..cols as i64 {
                if (x - cx).pow(2) + (y - cy).pow(2) <= r * r {
                    level[(y * cols as i64 + x) as usize] = v;
                }
            }
        }
    }
    let data = (0..rows * cols)
        .map(|i| (level[i as usize] + (ref_hash32(i ^ 0x85eb_ca6b) & 0x1f)) as u8)
        .collect();
    Matrix::from_vec(rows as usize, cols as usize, 1, data)
}

/// (name, image, threshold1, threshold2, aperture_size, l2_gradient, OpenCV's output)
type CannyCase<'a> = (&'a str, &'a Matrix<u8>, f64, f64, i32, bool, &'a [u8]);

/// Runs `canny` on each case and compares the output with OpenCV's exactly.
fn assert_canny_cases(cases: &[CannyCase]) {
    let mut failed = Vec::new();
    for &(name, src, t1, t2, aperture, l2, expected) in cases {
        match canny(src, t1, t2, aperture, l2) {
            Ok(got) if (got.rows, got.cols, got.channels) != (src.rows, src.cols, 1) => {
                failed.push(format!("{name}: shape {}x{}", got.rows, got.cols))
            }
            Ok(got) if got.data != expected => {
                let differ = got.data.iter().zip(expected).filter(|(a, b)| a != b);
                failed.push(format!("{name}: {} pixels differ", differ.count()));
            }
            Ok(_) => {}
            Err(e) => failed.push(format!("{name}: {e:?}")),
        }
    }
    assert!(failed.is_empty(), "differ from OpenCV: {failed:#?}");
}

/// Thresholds as OpenCV: `m > low` and `m > high` (ties), swapped when `low > high`, squared
/// for L2 after `min(32767, t)`, then `cvFloor` as on x86-64: NaN or a value above `i32::MAX`
/// gives `i32::MIN`, so every local maximum is an edge; a value below `i32::MIN` wraps to
/// `i32::MAX`, so nothing is.
#[test]
fn canny_thresholds_match_opencv() {
    use ocv_canny::*;
    let (sq, mixed, p) = (
        square_u8(16, 20, 220, 4, 12),
        mixed_u8(),
        pattern_u8(8, 8, 1),
    );
    let nan = f64::NAN;
    assert_canny_cases(&[
        // imgproc_feature.py, "canny": <name>
        (
            "square_t50_t150_l2",
            &sq,
            50.0,
            150.0,
            3,
            true,
            &SQUARE_T50_T150_L2,
        ),
        (
            "square_t100_t800_l1",
            &sq,
            100.0,
            800.0,
            3,
            false,
            &SQUARE_T100_T800_L1,
        ),
        (
            "square_t799_t801_l1_tie",
            &sq,
            799.0,
            801.0,
            3,
            false,
            &SQUARE_T799_T801_L1_TIE,
        ),
        (
            "square_t800_t800_l1_tie",
            &sq,
            800.0,
            800.0,
            3,
            false,
            &SQUARE_T800_T800_L1_TIE,
        ),
        (
            "square_swapped_thresholds",
            &sq,
            150.0,
            50.0,
            3,
            false,
            &SQUARE_SWAPPED_THRESHOLDS,
        ),
        (
            "mixed_t50_t150",
            &mixed,
            50.0,
            150.0,
            3,
            false,
            &MIXED_T50_T150,
        ),
        (
            "mixed_t50_t150_l2",
            &mixed,
            50.0,
            150.0,
            3,
            true,
            &MIXED_T50_T150_L2,
        ),
        (
            "pattern_t100_t200_l2",
            &p,
            100.0,
            200.0,
            3,
            true,
            &PATTERN_T100_T200_L2,
        ),
        (
            "mixed_huge_thresholds",
            &mixed,
            1e10,
            1e10,
            3,
            false,
            &MIXED_HUGE_THRESHOLDS,
        ),
        (
            "mixed_nan_thresholds",
            &mixed,
            nan,
            nan,
            3,
            false,
            &MIXED_NAN_THRESHOLDS,
        ),
        (
            "mixed_nan_thresholds_l2",
            &mixed,
            nan,
            nan,
            3,
            true,
            &MIXED_NAN_THRESHOLDS_L2,
        ),
        (
            "mixed_negative_thresholds",
            &mixed,
            -20.0,
            -5.0,
            3,
            false,
            &MIXED_NEGATIVE_THRESHOLDS,
        ),
        (
            "mixed_huge_negative_thresholds",
            &mixed,
            -1e10,
            -1e10,
            3,
            false,
            &MIXED_HUGE_NEGATIVE_THRESHOLDS,
        ),
        (
            "mixed_huge_negative_thresholds_l2",
            &mixed,
            -1e10,
            -1e10,
            3,
            true,
            &MIXED_HUGE_NEGATIVE_THRESHOLDS_L2,
        ),
    ]);
}

/// Apertures 5, 7 (CV_16S Sobel scaled by 1/16, thresholds divided by 16) and Scharr, which
/// OpenCV takes only with L2gradient; `3 | (1 << 31)` is aperture 3 with L2gradient.
#[test]
fn canny_apertures_match_opencv() {
    use ocv_canny::*;
    let (sq, mixed) = (square_u8(16, 20, 220, 4, 12), mixed_u8());
    let flag = 3 | i32::MIN;
    assert_canny_cases(&[
        // imgproc_feature.py, "canny": <name>
        (
            "mixed_t20_t60_k5",
            &mixed,
            20.0,
            60.0,
            5,
            false,
            &MIXED_T20_T60_K5,
        ),
        (
            "square_t50_t150_k7",
            &sq,
            50.0,
            150.0,
            7,
            false,
            &SQUARE_T50_T150_K7,
        ),
        (
            "square_t50_t150_k7_l2",
            &sq,
            50.0,
            150.0,
            7,
            true,
            &SQUARE_T50_T150_K7_L2,
        ),
        (
            "mixed_t300_t900_k7",
            &mixed,
            300.0,
            900.0,
            7,
            false,
            &MIXED_T300_T900_K7,
        ),
        (
            "mixed_t300_t900_k7_l2",
            &mixed,
            300.0,
            900.0,
            7,
            true,
            &MIXED_T300_T900_K7_L2,
        ),
        (
            "square_t50_t150_scharr_l2",
            &sq,
            50.0,
            150.0,
            -1,
            true,
            &SQUARE_T50_T150_SCHARR_L2,
        ),
        (
            "mixed_t200_t600_scharr_l2",
            &mixed,
            200.0,
            600.0,
            -1,
            true,
            &MIXED_T200_T600_SCHARR_L2,
        ),
        (
            "square_t50_t150_k3_l2_flag",
            &sq,
            50.0,
            150.0,
            flag,
            false,
            &SQUARE_T50_T150_K3_L2_FLAG,
        ),
    ]);
}

/// Diagonal gradients: the `tan 22.5Â°` integer test and the strict comparisons along both
/// diagonals.
#[test]
fn canny_diagonal_edges_match_opencv() {
    use ocv_canny::*;
    let d = diamond_u8();
    assert_canny_cases(&[
        // imgproc_feature.py, "canny": <name>
        (
            "diamond_t50_t150",
            &d,
            50.0,
            150.0,
            3,
            false,
            &DIAMOND_T50_T150,
        ),
        (
            "diamond_t50_t150_l2",
            &d,
            50.0,
            150.0,
            3,
            true,
            &DIAMOND_T50_T150_L2,
        ),
    ]);
}

/// Pixels on the border of the image can be edges (BORDER_REPLICATE Sobel, magnitude 0
/// outside the image), and images of one row, one column or one pixel.
#[test]
fn canny_border_pixels_match_opencv() {
    use ocv_canny::*;
    let b = border_u8();
    let row = Matrix::from_vec(1, 12, 1, [[0u8; 6], [200; 6]].concat());
    let column = Matrix::from_vec(9, 1, 1, [vec![0u8; 5], vec![200; 4]].concat());
    let pixel = Matrix::from_vec(1, 1, 1, vec![200u8]);
    assert_canny_cases(&[
        // imgproc_feature.py, "canny": <name>
        (
            "border_t50_t150",
            &b,
            50.0,
            150.0,
            3,
            false,
            &BORDER_T50_T150,
        ),
        (
            "border_t100_t400_k5_l2",
            &b,
            100.0,
            400.0,
            5,
            true,
            &BORDER_T100_T400_K5_L2,
        ),
        ("one_row_step", &row, 50.0, 150.0, 3, false, &ONE_ROW_STEP),
        (
            "one_column_step",
            &column,
            50.0,
            150.0,
            3,
            false,
            &ONE_COLUMN_STEP,
        ),
        ("one_pixel", &pixel, 50.0, 150.0, 3, false, &ONE_PIXEL),
    ]);
}

/// A 75x101 image with many edges in every direction, against OpenCV's output (FNV-1a and
/// number of edge pixels).
#[test]
fn canny_large_image_matches_opencv() {
    let blobs = blobs_u8();
    // imgproc_feature.py, "canny": "src_blobs_fnv1a32"
    assert_eq!(fnv1a32(&blobs.data), 1_368_851_452, "the blobs image");
    let mut failed = Vec::new();
    // imgproc_feature.py, "canny": (name, t1, t2, aperture, l2, fnv1a32, edges)
    for (name, t1, t2, aperture, l2, hash, edges) in [
        (
            "blobs_t40_t120",
            40.0,
            120.0,
            3,
            false,
            3_216_198_945u32,
            1652,
        ),
        ("blobs_t40_t120_l2", 40.0, 120.0, 3, true, 164_830_745, 800),
        (
            "blobs_t150_t450_k5",
            150.0,
            450.0,
            5,
            false,
            2_628_798_346,
            2507,
        ),
        (
            "blobs_t600_t1800_k7_l2",
            600.0,
            1800.0,
            7,
            true,
            2_425_413_509,
            2354,
        ),
        (
            "blobs_t150_t450_scharr_l2",
            150.0,
            450.0,
            -1,
            true,
            3_876_037_192,
            985,
        ),
    ] {
        let got = canny(&blobs, t1, t2, aperture, l2).unwrap();
        let got_edges = got.data.iter().filter(|&&v| v != 0).count();
        if (fnv1a32(&got.data), got_edges) != (hash, edges) {
            failed.push(format!(
                "{name}: FNV-1a {}, {got_edges} edges; OpenCV {hash}, {edges}",
                fnv1a32(&got.data)
            ));
        }
    }
    assert!(failed.is_empty(), "differ from OpenCV: {failed:#?}");
}

/// OpenCV processes bands of rows in parallel and joins the edges in a last serial pass; the
/// output does not depend on the number of threads.
#[cfg(feature = "parallel")]
#[test]
fn canny_does_not_depend_on_the_number_of_threads() {
    let blobs = blobs_u8();
    let run = |threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| canny(&blobs, 40.0, 120.0, 3, false).unwrap().data)
    };
    let one = run(1);
    for threads in [2, 3, 7] {
        assert!(run(threads) == one, "{threads} threads");
    }
}

/// OpenCV takes only 8-bit images (canny.cpp L829) and Scharr only with L2gradient. purecv
/// also rejects more than one channel, where OpenCV takes, at each pixel, the channel of the
/// largest magnitude ("three_channels_t50_t150"). An image without rows gives an empty output,
/// as in OpenCV, and one with rows but no columns is an error, as OpenCV's Sobel raises one; an
/// image whose data is shorter than its size is an error.
#[test]
fn canny_rejects_what_opencv_rejects() {
    let sq = square_u8(16, 20, 220, 4, 12);
    let invalid =
        |r: Result<Matrix<u8>, PureCvError>| matches!(r, Err(PureCvError::InvalidInput(_)));
    // imgproc_feature.py, "canny": f32_rejected, i32_rejected, f64_rejected, u16_rejected
    assert!(invalid(canny(&to_f32(&sq), 50.0, 150.0, 3, false)), "f32");
    let i32_img: Matrix<i32> = sq.convert_to().unwrap();
    assert!(invalid(canny(&i32_img, 50.0, 150.0, 3, false)), "i32");
    let f64_img: Matrix<f64> = sq.convert_to().unwrap();
    assert!(invalid(canny(&f64_img, 50.0, 150.0, 3, false)), "f64");
    let u16_img: Matrix<u16> = sq.convert_to().unwrap();
    assert!(invalid(canny(&u16_img, 50.0, 150.0, 3, false)), "u16");
    // "scharr_l1_rejected", "k4_rejected"
    assert!(invalid(canny(&sq, 50.0, 150.0, -1, false)), "scharr L1");
    assert!(invalid(canny(&sq, 50.0, 150.0, 4, false)), "k4");
    // "three_channels_t50_t150": OpenCV finds edges; purecv rejects it.
    assert!(
        invalid(canny(&pattern_u8(16, 16, 3), 50.0, 150.0, 3, false)),
        "3 channels"
    );
    // "empty_0x0", "empty_0x5": OpenCV returns an empty image.
    for (rows, cols) in [(0, 0), (0, 5)] {
        let e = canny(&Matrix::<u8>::new(rows, cols, 1), 50.0, 150.0, 3, false).unwrap();
        assert_eq!(
            (e.rows, e.cols, e.data.len()),
            (rows, cols, 0),
            "{rows}x{cols}"
        );
    }
    // "empty_5x0": rows without columns reach OpenCV's Sobel, which rejects an empty image.
    assert!(
        invalid(canny(&Matrix::<u8>::new(5, 0, 1), 50.0, 150.0, 3, false)),
        "5x0"
    );
    let mut short = square_u8(16, 20, 220, 4, 12);
    short.data.truncate(100);
    assert!(invalid(canny(&short, 50.0, 150.0, 3, false)), "short data");
}

/// OpenCV's canny outputs (`imgproc_feature.py`, "canny"), on the generic path; the dispatched
/// path gives the same (its "dispatched_path_differs" is empty).
mod ocv_canny {
    #[rustfmt::skip]
    pub const SQUARE_T50_T150_L2: [u8; 256] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 255, 255, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 255, 255, 255, 255, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    #[rustfmt::skip]
    pub const SQUARE_T100_T800_L1: [u8; 256] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 255, 255, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 255, 255, 255, 255, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    #[rustfmt::skip]
    pub const SQUARE_T799_T801_L1_TIE: [u8; 256] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 255, 255, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 255, 255, 255, 255, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    #[rustfmt::skip]
    pub const SQUARE_T800_T800_L1_TIE: [u8; 256] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    #[rustfmt::skip]
    pub const MIXED_T50_T150: [u8; 256] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 255, 255, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 255, 255, 255, 255, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    #[rustfmt::skip]
    pub const MIXED_T50_T150_L2: [u8; 256] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 255, 255, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 255, 255, 255, 255, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    #[rustfmt::skip]
    pub const MIXED_T20_T60_K5: [u8; 256] = [0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 0, 0, 0, 0, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 255, 255, 255, 255, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    #[rustfmt::skip]
    pub const PATTERN_T100_T200_L2: [u8; 64] = [255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0];
    #[rustfmt::skip]
    pub const SQUARE_SWAPPED_THRESHOLDS: [u8; 256] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 255, 255, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 255, 255, 255, 255, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    #[rustfmt::skip]
    pub const SQUARE_T50_T150_K7: [u8; 256] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 255, 0, 0, 255, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 255, 255, 255, 255, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    #[rustfmt::skip]
    pub const SQUARE_T50_T150_SCHARR_L2: [u8; 256] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 255, 255, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 255, 255, 255, 255, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    #[rustfmt::skip]
    pub const MIXED_T200_T600_SCHARR_L2: [u8; 256] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 255, 255, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 255, 255, 255, 255, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    #[rustfmt::skip]
    pub const SQUARE_T50_T150_K3_L2_FLAG: [u8; 256] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 255, 255, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 255, 255, 255, 255, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    #[rustfmt::skip]
    pub const SQUARE_T50_T150_K7_L2: [u8; 256] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 255, 0, 0, 255, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 255, 255, 255, 255, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    #[rustfmt::skip]
    pub const MIXED_T300_T900_K7: [u8; 256] = [0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 255, 0, 0, 0, 255, 255, 0, 0, 0, 255, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 255, 255, 255, 0, 255, 255, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    #[rustfmt::skip]
    pub const MIXED_T300_T900_K7_L2: [u8; 256] = [0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 255, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 255, 255, 255, 0, 0, 0, 255, 255, 0, 0, 0, 255, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 255, 255, 255, 0, 255, 255, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    #[rustfmt::skip]
    pub const ONE_PIXEL: [u8; 1] = [0];
    #[rustfmt::skip]
    pub const ONE_ROW_STEP: [u8; 12] = [0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0];
    #[rustfmt::skip]
    pub const ONE_COLUMN_STEP: [u8; 9] = [0, 0, 0, 0, 255, 0, 0, 0, 0];
    #[rustfmt::skip]
    pub const DIAMOND_T50_T150: [u8; 624] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 0, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 0, 0, 0, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 0, 0, 0, 0, 0, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 0, 0, 0, 0, 0, 0, 0, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 0, 0, 0, 0, 0, 0, 0, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 0, 0, 0, 0, 0, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 0, 0, 0, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 0, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    #[rustfmt::skip]
    pub const DIAMOND_T50_T150_L2: [u8; 624] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 0, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 0, 0, 0, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 0, 0, 0, 0, 0, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 0, 0, 0, 0, 0, 0, 0, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 0, 0, 0, 0, 0, 0, 0, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 0, 0, 0, 0, 0, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 0, 0, 0, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 0, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    #[rustfmt::skip]
    pub const BORDER_T50_T150: [u8; 168] = [0, 0, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0];
    #[rustfmt::skip]
    pub const BORDER_T100_T400_K5_L2: [u8; 168] = [0, 0, 0, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 0, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0];
    #[rustfmt::skip]
    pub const MIXED_HUGE_THRESHOLDS: [u8; 256] = [0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255, 255, 255, 0, 0, 0, 0, 0, 0, 255, 0, 0, 255, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 255, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 255, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 255, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 255, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 255, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 255, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255, 255, 255, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    #[rustfmt::skip]
    pub const MIXED_NAN_THRESHOLDS: [u8; 256] = [0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255, 255, 255, 0, 0, 0, 0, 0, 0, 255, 0, 0, 255, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 255, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 255, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 255, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 255, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 255, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 255, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255, 255, 255, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    #[rustfmt::skip]
    pub const MIXED_NAN_THRESHOLDS_L2: [u8; 256] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    #[rustfmt::skip]
    pub const MIXED_NEGATIVE_THRESHOLDS: [u8; 256] = [0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255, 255, 255, 0, 0, 0, 0, 0, 0, 255, 0, 0, 255, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 255, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 255, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 255, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 255, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 255, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 255, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255, 255, 255, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    #[rustfmt::skip]
    pub const MIXED_HUGE_NEGATIVE_THRESHOLDS: [u8; 256] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    #[rustfmt::skip]
    pub const MIXED_HUGE_NEGATIVE_THRESHOLDS_L2: [u8; 256] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
}

// ---------------------------------------------------------------------------------------
// corner responses, good_features_to_track, corner_sub_pix (imgproc_feature.py)
// ---------------------------------------------------------------------------------------

/// `asymmetric_u8` of imgproc_feature.py: 9x11, flat 40, a 4x5 block of 200 and a 4x4 corner of
/// `pattern_u8`. 99 pixels and 11 columns leave a scalar tail in OpenCV's 4-lane loops.
fn asymmetric_u8() -> Matrix<u8> {
    let mut img = pattern_u8(9, 11, 1);
    for (i, v) in img.data.iter_mut().enumerate() {
        let (y, x) = (i / 11, i % 11);
        if (1..5).contains(&y) && x < 5 {
            *v = 200;
        } else if y < 5 || x < 7 {
            *v = 40;
        }
    }
    img
}

/// `asymmetric_u8() / 7` in f32, whose sums are not exact.
fn asymmetric_f32() -> Matrix<f32> {
    let img = to_f32(&asymmetric_u8());
    Matrix::from_vec(9, 11, 1, img.data.iter().map(|v| v / 7.0).collect())
}

/// Compares with a tolerance relative to the largest OpenCV value of the map; 0.0 is exact.
fn assert_rel(actual: &[f32], expected: &[f32], tol: f32, what: &str) {
    assert_eq!(actual.len(), expected.len(), "{what}: length");
    let t = tol * expected.iter().fold(0.0f32, |m, e| m.max(e.abs()));
    for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - e).abs() <= t,
            "{what}[{i}]: purecv {a} vs OpenCV {e} (tol {t})"
        );
    }
}

/// The response is the scalar code of `calcHarris`, with the `k * trace^2` term in f64. cv2 runs
/// its SSE2 baseline (4-lane) loop even with `setUseOptimized(False)`, which computes that term
/// in f32, for all but the last `rows * cols % 4` pixels. That is the only difference: the block
/// sums are the same bits. Relative to the largest response of the map it is at most 9.9e-8 in
/// the cases here, and about 5e-7 over about 8000 random images (u8 and f32, blocks 1 to 9,
/// ksize -1 to 31).
const HARRIS_TOL: f32 = 1e-7;

/// OpenCV scales the Sobel derivatives by 1 / (2^(ksize-1) * block_size) (and 1/255 for 8U)
/// and sums the block without normalising.
#[test]
fn corner_responses_are_normalised_like_opencv() {
    let sq = to_f32(&square_u8(16, 20, 220, 4, 12));
    let h = corner_harris(&sq, 3, 3, 0.04, B101).unwrap();
    assert_rel(
        &h.data,
        &OCV_CORNERS_HARRIS_F32_B3_K3_0_04,
        HARRIS_TOL,
        "harris",
    );
    let m = corner_min_eigen_val(&sq, 3, 3, B101).unwrap();
    assert_rel(&m.data, &OCV_CORNERS_MIN_EIGEN_F32_B3_K3, 0.0, "min eigen");
    let ev = corner_eigen_vals_and_vecs(&sq, 3, 3, B101).unwrap();
    assert_rel(
        &ev.data,
        &OCV_CORNERS_EIGEN_VALS_VECS_F32_B3_K3,
        0.0,
        "eigen",
    );
}

/// The eigenvectors of `corner_eigen_vals_and_vecs` match OpenCV's up to sign wherever the
/// first eigenvalue is not negligible. `corner_responses_are_normalised_like_opencv` compares
/// the same values with their sign, and the flat areas too.
#[test]
fn corner_eigen_vals_and_vecs_eigenvectors_match_opencv_up_to_sign() {
    let sq = to_f32(&square_u8(16, 20, 220, 4, 12));
    let ev = corner_eigen_vals_and_vecs(&sq, 3, 3, B101).unwrap();
    let expected = OCV_CORNERS_EIGEN_VALS_VECS_F32_B3_K3;
    assert_eq!(ev.data.len(), expected.len(), "eigen length");
    for (i, (a, e)) in ev.data.chunks(6).zip(expected.chunks(6)).enumerate() {
        if e[0].abs() > 1e-3f32 {
            for k in 2..6 {
                assert!(
                    (a[k].abs() - e[k].abs()).abs() < 1e-4,
                    "eigenvector px {i}: {a:?} vs {e:?}"
                );
            }
        }
    }
}

/// `corner_harris` and `corner_min_eigen_val` on the square and on an image with a ramp: u8,
/// other blocks and apertures, an even block, a replicated border.
#[test]
fn corner_responses_of_a_square_match_opencv() {
    use ocv_corners::*;
    let sq8 = square_u8(16, 20, 220, 4, 12);
    let sq = to_f32(&sq8);
    let harris =
        |block, ksize, k, border| corner_harris(&sq, block, ksize, k, border).unwrap().data;
    let t = HARRIS_TOL;
    let u8_3x3 = corner_harris(&sq8, 3, 3, 0.04, B101).unwrap();
    assert_rel(&u8_3x3.data, &HARRIS_U8_B3_K3_0_04, t, "harris u8");
    assert_rel(
        &harris(5, 3, 0.04, B101),
        &HARRIS_F32_B5_K3_0_04,
        0.0,
        "harris b5",
    );
    assert_rel(
        &harris(3, -1, 0.04, B101),
        &HARRIS_F32_B3_SCHARR_0_04,
        t,
        "harris scharr",
    );
    assert_rel(
        &harris(3, 5, 0.06, B101),
        &HARRIS_F32_B3_K5_0_06,
        t,
        "harris k5",
    );
    assert_rel(
        &harris(2, 3, 0.04, B101),
        &HARRIS_F32_B2_EVEN,
        0.0,
        "harris b2",
    );
    let replicate = harris(3, 3, 0.04, BorderTypes::Replicate);
    assert_rel(
        &replicate,
        &HARRIS_F32_B3_K3_REPLICATE,
        t,
        "harris replicate",
    );
    let m = corner_min_eigen_val(&sq8, 3, 3, B101).unwrap();
    assert_rel(&m.data, &MIN_EIGEN_U8_B3_K3, 0.0, "min eigen u8");
    let m = corner_min_eigen_val(&sq, 5, 3, B101).unwrap();
    assert_rel(&m.data, &MIN_EIGEN_F32_B5_K3, 0.0, "min eigen b5");

    // The scripts' `mixed`: a square of 160 on 20, plus 3 * x.
    let mut mixed = square_u8(16, 20, 160, 4, 12);
    for (i, v) in mixed.data.iter_mut().enumerate() {
        *v += 3 * (i % 16) as u8;
    }
    let h = corner_harris(&mixed, 3, 3, 0.04, B101).unwrap();
    assert_rel(&h.data, &MIXED_HARRIS_U8_B3_K3, t, "harris mixed");
    let m = corner_min_eigen_val(&mixed, 3, 3, B101).unwrap();
    assert_rel(&m.data, &MIXED_MIN_EIGEN_U8_B3_K3, 0.0, "min eigen mixed");
}

/// An image without symmetry, u8 and f32: odd and even blocks, every kind of aperture.
/// ksize 0 and -1 are both Scharr, but only a negative ksize halves the derivatives.
#[test]
#[allow(clippy::type_complexity)]
fn corner_harris_and_min_eigen_val_match_opencv_on_an_asymmetric_image() {
    use ocv_corners::*;
    #[rustfmt::skip]
    let cases: [(i32, i32, &[f32; 99], &[f32; 99], &[f32; 99], &[f32; 99]); 7] = [
        (2, 3, &ASYM_HARRIS_U8_B2_K3, &ASYM_MIN_EIGEN_U8_B2_K3, &ASYM_HARRIS_F32_B2_K3, &ASYM_MIN_EIGEN_F32_B2_K3),
        (4, 3, &ASYM_HARRIS_U8_B4_K3, &ASYM_MIN_EIGEN_U8_B4_K3, &ASYM_HARRIS_F32_B4_K3, &ASYM_MIN_EIGEN_F32_B4_K3),
        (3, -1, &ASYM_HARRIS_U8_B3_SCHARR, &ASYM_MIN_EIGEN_U8_B3_SCHARR, &ASYM_HARRIS_F32_B3_SCHARR, &ASYM_MIN_EIGEN_F32_B3_SCHARR),
        (3, 0, &ASYM_HARRIS_U8_B3_K0, &ASYM_MIN_EIGEN_U8_B3_K0, &ASYM_HARRIS_F32_B3_K0, &ASYM_MIN_EIGEN_F32_B3_K0),
        (3, 1, &ASYM_HARRIS_U8_B3_K1, &ASYM_MIN_EIGEN_U8_B3_K1, &ASYM_HARRIS_F32_B3_K1, &ASYM_MIN_EIGEN_F32_B3_K1),
        (3, 5, &ASYM_HARRIS_U8_B3_K5, &ASYM_MIN_EIGEN_U8_B3_K5, &ASYM_HARRIS_F32_B3_K5, &ASYM_MIN_EIGEN_F32_B3_K5),
        (7, 7, &ASYM_HARRIS_U8_B7_K7, &ASYM_MIN_EIGEN_U8_B7_K7, &ASYM_HARRIS_F32_B7_K7, &ASYM_MIN_EIGEN_F32_B7_K7),
    ];
    let (img8, img) = (asymmetric_u8(), asymmetric_f32());
    for (b, k, h8, m8, h, m) in cases {
        let what = |name: &str| format!("{name} block {b} ksize {k}");
        let t = HARRIS_TOL;
        let r = corner_harris(&img8, b, k, 0.04, B101).unwrap();
        assert_rel(&r.data, h8, t, &what("harris u8"));
        let r = corner_harris(&img, b, k, 0.04, B101).unwrap();
        assert_rel(&r.data, h, t, &what("harris f32"));
        let r = corner_min_eigen_val(&img8, b, k, B101).unwrap();
        assert_rel(&r.data, m8, 0.0, &what("min eigen u8"));
        let r = corner_min_eigen_val(&img, b, k, B101).unwrap();
        assert_rel(&r.data, m, 0.0, &what("min eigen f32"));
    }
    let r = corner_harris(&img, 3, 3, 0.04, BorderTypes::Constant).unwrap();
    assert_rel(
        &r.data,
        &ASYM_HARRIS_F32_B3_K3_CONSTANT,
        HARRIS_TOL,
        "constant",
    );
}

/// Eigenvalues and both eigenvectors with their sign, exactly; a flat area gives six zeros.
#[test]
fn corner_eigen_vals_and_vecs_match_opencv_on_an_asymmetric_image() {
    use ocv_corners::*;
    let (img8, img) = (asymmetric_u8(), asymmetric_f32());
    let r = corner_eigen_vals_and_vecs(&img8, 3, 3, B101).unwrap();
    assert_eq!((r.rows, r.cols, r.channels), (9, 11, 6));
    assert_eq!(r.data, ASYM_EIGEN_U8_B3_K3, "u8 block 3 ksize 3");
    assert_eq!(r.data[10 * 6..11 * 6], [0.0; 6], "flat corner");
    let r = corner_eigen_vals_and_vecs(&img8, 2, 5, B101).unwrap();
    assert_eq!(r.data, ASYM_EIGEN_U8_B2_K5, "u8 block 2 ksize 5");
    let r = corner_eigen_vals_and_vecs(&img, 3, 3, B101).unwrap();
    assert_eq!(r.data, ASYM_EIGEN_F32_B3_K3, "f32 block 3 ksize 3");
    let r = corner_eigen_vals_and_vecs(&img, 2, 5, B101).unwrap();
    assert_eq!(r.data, ASYM_EIGEN_F32_B2_K5, "f32 block 2 ksize 5");
}

/// The same with a border other than the default one: f32, block 3, ksize 3, `Replicate`.
#[test]
fn corner_eigen_vals_and_vecs_match_opencv_with_a_replicated_border() {
    let r = corner_eigen_vals_and_vecs(&asymmetric_f32(), 3, 3, BorderTypes::Replicate).unwrap();
    assert_eq!(r.data, ocv_corners::ASYM_EIGEN_F32_B3_K3_REPLICATE);
}

/// OpenCV computes D2x, D2y and Dxy with second-order Sobel kernels on the image and scales by
/// 1 / 2^(3*(ksize-1)).
#[test]
fn pre_corner_detect_matches_opencv() {
    let sq = to_f32(&square_u8(16, 20, 220, 4, 12));
    let d = pre_corner_detect(&sq, 3, B101).unwrap();
    assert_eq!(d.data, OCV_CORNERS_PRE_CORNER_F32_K3);
}

/// u8 (with a further 1 / 255^3) and f32, ksize 1, 3, 5 and 7.
///
/// purecv ports the scalar code; cv2 runs its SSE2 baseline (4-lane) loops even with
/// `setUseOptimized(False)`. These round the 1 / (2^(ksize-1) * 255)^3 factor of a u8 image to
/// f32, and add the terms of the row kernels [1, +-2, 1] and [1, 0, -2, 0, 1] of an f32 image in
/// another order. The tolerances, relative to the largest value of the map, are the measured
/// maxima rounded up; over about 8000 random images the maxima are 1.2e-7 (u8) and 7.4e-7 (f32).
#[test]
fn pre_corner_detect_matches_opencv_for_every_aperture() {
    use ocv_corners::*;
    let sq = square_u8(16, 20, 220, 4, 12);
    let d = pre_corner_detect(&sq, 3, B101).unwrap();
    assert_rel(&d.data, &PRE_CORNER_U8_K3, 0.0, "square u8 k3");
    let d = pre_corner_detect(&to_f32(&sq), 5, B101).unwrap();
    assert_rel(&d.data, &PRE_CORNER_F32_K5, 0.0, "square f32 k5");
    let (img8, img) = (asymmetric_u8(), asymmetric_f32());
    for (k, e8, t8, e, t) in [
        (
            1,
            &ASYM_PRE_CORNER_U8_K1,
            0.0,
            &ASYM_PRE_CORNER_F32_K1,
            4e-11,
        ),
        (
            3,
            &ASYM_PRE_CORNER_U8_K3,
            2e-11,
            &ASYM_PRE_CORNER_F32_K3,
            2e-8,
        ),
        (
            5,
            &ASYM_PRE_CORNER_U8_K5,
            3e-8,
            &ASYM_PRE_CORNER_F32_K5,
            2e-10,
        ),
        (7, &ASYM_PRE_CORNER_U8_K7, 0.0, &ASYM_PRE_CORNER_F32_K7, 0.0),
    ] {
        let d = pre_corner_detect(&img8, k, B101).unwrap();
        assert_rel(&d.data, e8, t8, &format!("u8 ksize {k}"));
        let d = pre_corner_detect(&img, k, B101).unwrap();
        assert_rel(&d.data, e, t, &format!("f32 ksize {k}"));
    }
}

/// f32, ksize 3, with a constant (zero) border. The measured maximum is 5.9e-8; its cause is in
/// `pre_corner_detect_matches_opencv_for_every_aperture`.
#[test]
fn pre_corner_detect_matches_opencv_with_a_constant_border() {
    let d = pre_corner_detect(&asymmetric_f32(), 3, BorderTypes::Constant).unwrap();
    let e = &ocv_corners::ASYM_PRE_CORNER_F32_K3_CONSTANT;
    assert_rel(&d.data, e, 6e-8, "constant border");
}

/// OpenCV raises -215 for every depth but 8U and 32F, for 3 channels and for an empty image
/// (`goodFeaturesToTrack` returns an empty list for the last one), and -215 or -211
/// for the block sizes and apertures below ("inputs" and "arguments" in imgproc_feature.py).
#[test]
fn corner_responses_reject_what_opencv_rejects() {
    fn all<T>(zero: T, rows: usize, cols: usize, channels: usize) -> [(&'static str, bool); 4]
    where
        T: Default + Clone + Copy + Send + Sync + 'static,
        T: num_traits::ToPrimitive + num_traits::FromPrimitive + num_traits::NumCast,
    {
        let img = Matrix::from_vec(rows, cols, channels, vec![zero; rows * cols * channels]);
        let err =
            |r: Result<Matrix<f32>, PureCvError>| matches!(r, Err(PureCvError::InvalidInput(_)));
        [
            ("harris", err(corner_harris(&img, 3, 3, 0.04, B101))),
            ("min eigen", err(corner_min_eigen_val(&img, 3, 3, B101))),
            ("eigen", err(corner_eigen_vals_and_vecs(&img, 3, 3, B101))),
            ("pre corner", err(pre_corner_detect(&img, 3, B101))),
        ]
    }
    let rejected = |r| {
        [
            ("harris", r),
            ("min eigen", r),
            ("eigen", r),
            ("pre corner", r),
        ]
    };
    assert_eq!(all(0u8, 8, 8, 1), rejected(false), "u8");
    assert_eq!(all(0f32, 8, 8, 1), rejected(false), "f32");
    assert_eq!(all(0i8, 8, 8, 1), rejected(true), "i8");
    assert_eq!(all(0u16, 8, 8, 1), rejected(true), "u16");
    assert_eq!(all(0i16, 8, 8, 1), rejected(true), "i16");
    assert_eq!(all(0i32, 8, 8, 1), rejected(true), "i32");
    assert_eq!(all(0f64, 8, 8, 1), rejected(true), "f64");
    assert_eq!(all(0u8, 8, 8, 3), rejected(true), "u8, 3 channels");
    assert_eq!(all(0f32, 8, 8, 3), rejected(true), "f32, 3 channels");
    assert_eq!(all(0u8, 0, 0, 1), rejected(true), "empty");

    let f64_img = Matrix::<f64>::new(8, 8, 1);
    assert!(good_features_to_track(&f64_img, 10, 0.01, 3.0, 3, false, 0.04).is_err());

    let img = pattern_u8(8, 8, 1);
    for block in [0, -1] {
        assert!(
            corner_harris(&img, block, 3, 0.04, B101).is_err(),
            "block {block}"
        );
    }
    for ksize in [2, 33] {
        assert!(
            corner_harris(&img, 3, ksize, 0.04, B101).is_err(),
            "harris ksize {ksize}"
        );
    }
    for ksize in [-1, 0, 2, 33] {
        assert!(
            pre_corner_detect(&img, ksize, B101).is_err(),
            "pre corner ksize {ksize}"
        );
    }
}

fn two_squares() -> Matrix<f32> {
    let mut data = vec![30u8; 24 * 24];
    for y in 3..10 {
        for x in 3..10 {
            data[y * 24 + x] = 200;
        }
    }
    for y in 13..21 {
        for x in 12..20 {
            data[y * 24 + x] = 220;
        }
    }
    to_f32(&Matrix::from_vec(24, 24, 1, data))
}

/// Same corners as OpenCV, in the same order.
#[test]
fn good_features_to_track_finds_opencv_corners() {
    let img = two_squares();
    let got = good_features_to_track(&img, 10, 0.01, 3.0, 3, false, 0.04).unwrap();
    let flat: Vec<f32> = got.iter().flat_map(|p| [p.x, p.y]).collect();
    assert_eq!(flat, OCV_GOOD_FEATURES_TO_TRACK_F32_MAX10_Q0_01_D3.to_vec());
}

/// OpenCV sorts equal responses by address, later pixels first (`greaterThanPtr`).
#[test]
fn good_features_to_track_orders_ties_like_opencv() {
    let img = two_squares();
    let got = good_features_to_track(&img, 3, 0.01, 3.0, 3, false, 0.04).unwrap();
    let flat: Vec<f32> = got.iter().flat_map(|p| [p.x, p.y]).collect();
    assert_eq!(flat, OCV_GOOD_FEATURES_TO_TRACK_F32_MAX3_Q0_01_D3.to_vec());
}

/// `tilted` of imgproc_feature.py: `two_squares / 2 + y + 2 * x`, no two corners alike.
fn tilted_u8() -> Matrix<u8> {
    let mut img = two_squares().convert_to::<u8>().unwrap();
    for (i, v) in img.data.iter_mut().enumerate() {
        *v = *v / 2 + (i / 24 + 2 * (i % 24)) as u8;
    }
    img
}

/// `tiles` of imgproc_feature.py: 37x43, tiles of 4x4 pixels, 40 and 200 in turn.
fn tiles_u8() -> Matrix<u8> {
    let data = (0..37 * 43)
        .map(|i| [40, 200][(i / 43 / 4 + i % 43 / 4) % 2])
        .collect();
    Matrix::from_vec(37, 43, 1, data)
}

/// A mask of `rows * cols` pixels: 255 where `inside(y, x)`.
fn mask_u8(rows: usize, cols: usize, inside: impl Fn(usize, usize) -> bool) -> Matrix<u8> {
    let data = (0..rows * cols)
        .map(|i| if inside(i / cols, i % cols) { 255 } else { 0 })
        .collect();
    Matrix::from_vec(rows, cols, 1, data)
}

type Tracked = Result<(Vec<Point2f>, Vec<f32>), PureCvError>;

const SHI_TOMASI: GoodFeaturesParams = GoodFeaturesParams {
    block_size: 3,
    gradient_size: 3,
    use_harris_detector: false,
    harris_k: 0.04,
};
const HARRIS: GoodFeaturesParams = GoodFeaturesParams {
    use_harris_detector: true,
    ..SHI_TOMASI
};

/// The same corners in the same order; the qualities within `tol` of the largest one.
fn assert_tracked(got: Tracked, expected: &[(f32, f32, f32)], tol: f32, what: &str) {
    let (corners, quality) = got.unwrap();
    let got: Vec<_> = corners.iter().map(|p| (p.x, p.y)).collect();
    let want: Vec<_> = expected.iter().map(|e| (e.0, e.1)).collect();
    assert_eq!(got, want, "{what}");
    let want: Vec<_> = expected.iter().map(|e| e.2).collect();
    assert_rel(&quality, &want, tol, what);
}

/// The arguments `good_features_to_track` has too, through both functions
/// ("good_features_to_track" in imgproc_feature.py). The minimal eigenvalues are exact. The
/// Harris qualities have the tolerance `HARRIS_TOL`, for the reason given there: cv2's SSE2
/// baseline computes `k * trace^2` in f32. They differ by at most 5.6e-8 of the largest one
/// here, on the u8 image; on the two f32 images they are equal.
#[test]
fn good_features_to_track_matches_opencv() {
    use ocv_good_features as ocv;
    fn check<T>(
        img: &Matrix<T>,
        args: (i32, f64, f64),
        params: GoodFeaturesParams,
        expected: &[(f32, f32, f32)],
        what: &str,
    ) where
        T: Default + Clone + Copy + Send + Sync + 'static,
        T: num_traits::ToPrimitive + num_traits::FromPrimitive + num_traits::NumCast,
    {
        let (max, quality, distance) = args;
        let (block, harris, k) = (
            params.block_size,
            params.use_harris_detector,
            params.harris_k,
        );
        let old = good_features_to_track(img, max, quality, distance, block, harris, k).unwrap();
        let old: Vec<_> = old.iter().map(|p| (p.x, p.y)).collect();
        let want: Vec<_> = expected.iter().map(|e| (e.0, e.1)).collect();
        assert_eq!(old, want, "{what}, good_features_to_track");
        let got = good_features_to_track_with(img, max, quality, distance, None, &params);
        let tol = if harris { HARRIS_TOL } else { 0.0 };
        assert_tracked(got, expected, tol, what);
    }
    let block = |block_size| GoodFeaturesParams {
        block_size,
        ..SHI_TOMASI
    };
    let usual = (10, 0.01, 3.0);

    let two = two_squares();
    check(&two, usual, SHI_TOMASI, ocv::F32_MAX10_Q0_01_D3, "f32");
    check(
        &two,
        usual,
        HARRIS,
        ocv::F32_MAX10_Q0_01_D3_HARRIS,
        "harris",
    );
    let args = (3, 0.01, 3.0);
    check(&two, args, SHI_TOMASI, ocv::F32_MAX3_Q0_01_D3, "max 3");
    let args = (0, 0.01, 3.0);
    check(&two, args, SHI_TOMASI, ocv::F32_MAX0_Q0_01_D3, "max 0");
    let args = (10, 0.01, 0.0);
    check(&two, args, SHI_TOMASI, ocv::F32_MAX10_Q0_01_D0, "d 0");
    let args = (10, 0.5, 3.0);
    check(&two, args, SHI_TOMASI, ocv::F32_MAX10_Q0_5_D3, "q 0.5");
    check(&two, usual, block(5), ocv::F32_MAX10_Q0_01_D3_B5, "block 5");
    let two8 = two.convert_to::<u8>().unwrap();
    check(&two8, usual, SHI_TOMASI, ocv::U8_MAX10_Q0_01_D3, "u8");

    let tilted = tilted_u8();
    let tilted_f32 = to_f32(&tilted);
    check(&tilted, usual, SHI_TOMASI, ocv::TILTED_U8, "tilted u8");
    check(&tilted_f32, usual, SHI_TOMASI, ocv::TILTED_F32, "tilted");
    check(&tilted, usual, HARRIS, ocv::TILTED_U8_HARRIS, "harris u8");
    let expected = ocv::TILTED_F32_HARRIS;
    check(&tilted_f32, usual, HARRIS, expected, "harris f32");
    check(&tilted, usual, block(2), ocv::TILTED_U8_B2, "block 2");

    let noise = pattern_u8(33, 41, 1);
    let args = |distance| (0, 0.01, distance);
    let (d0, d2) = (ocv::NOISE_U8_MAX0_D0_5, ocv::NOISE_U8_MAX0_D2_5);
    check(&noise, args(0.5), SHI_TOMASI, d0, "noise, d 0.5");
    check(&noise, args(2.5), SHI_TOMASI, d2, "noise, d 2.5");
    let (d12, d100) = (ocv::NOISE_U8_MAX0_D12_5, ocv::NOISE_U8_MAX0_D100);
    check(&noise, args(12.5), SHI_TOMASI, d12, "noise, d 12.5");
    check(&noise, args(100.0), SHI_TOMASI, d100, "noise, d 100");

    // Many equal responses.
    let tiles = tiles_u8();
    let (d0, d2) = (ocv::TILES_U8_MAX0_D0_5, ocv::TILES_U8_MAX0_D2_5);
    check(&tiles, args(0.5), SHI_TOMASI, d0, "tiles, d 0.5");
    check(&tiles, args(2.5), SHI_TOMASI, d2, "tiles, d 2.5");
    let expected = ocv::TILES_U8_MAX15_D6_5;
    check(
        &tiles,
        (15, 0.01, 6.5),
        SHI_TOMASI,
        expected,
        "tiles, max 15",
    );
}

/// The aperture of the derivatives: 5, and -1 for Scharr (imgproc_feature.py, "tilted_u8_g5" and
/// "tilted_u8_scharr").
#[test]
fn good_features_to_track_with_gradient_size_matches_opencv() {
    let img = tilted_u8();
    let cases = [
        (5, ocv_good_features::TILTED_U8_G5),
        (-1, ocv_good_features::TILTED_U8_SCHARR),
    ];
    for (gradient_size, expected) in cases {
        let params = GoodFeaturesParams {
            gradient_size,
            ..Default::default()
        };
        let got = good_features_to_track_with(&img, 10, 0.01, 3.0, None, &params);
        assert_tracked(got, expected, 0.0, &format!("gradient {gradient_size}"));
    }
}

/// The threshold comes from the largest response inside the mask, and a corner is compared with
/// its 8 neighbours whether they are inside or not (the "mask" cases of imgproc_feature.py).
#[test]
fn good_features_to_track_with_mask_matches_opencv() {
    use ocv_good_features as ocv;
    let img = tilted_u8();
    let track = |max, quality, distance, mask: &Matrix<u8>| {
        good_features_to_track_with(&img, max, quality, distance, Some(mask), &SHI_TOMASI)
    };
    let left = mask_u8(24, 24, |_, x| x < 12);
    let got = track(10, 0.9, 3.0, &left);
    assert_tracked(got, ocv::TILTED_U8_Q0_9_MASK_LEFT, 0.0, "left half");
    let got = track(10, 0.01, 3.0, &mask_u8(24, 24, |_, _| false));
    assert_tracked(got, &[], 0.0, "all zero");
    // (12, 13) is the strongest corner, "mask_no_best_xy". Its neighbours do not replace it.
    let no_best = mask_u8(24, 24, |y, x| (x, y) != (12, 13));
    let got = track(0, 0.01, 0.0, &no_best);
    assert_tracked(got, ocv::TILTED_U8_MASK_NO_BEST, 0.0, "no best");

    // The Harris response of a ramp is negative inside this mask, and so is the threshold. The
    // qualities differ by 7.6e-8 of their value (see `HARRIS_TOL`).
    let ramp = Matrix::from_vec(9, 12, 1, (0..9 * 12).map(|i| (i % 12 * 10) as u8).collect());
    let inner = mask_u8(9, 12, |_, x| (3..9).contains(&x));
    let track =
        |quality| good_features_to_track_with(&ramp, 0, quality, 2.0, Some(&inner), &HARRIS);
    assert_tracked(track(0.5), &[], HARRIS_TOL, "negative, q 0.5");
    let expected = ocv::RAMP_U8_HARRIS_MASK_INNER_Q1_5;
    assert_tracked(track(1.5), expected, HARRIS_TOL, "negative, q 1.5");
}

/// One NaN pixel: the NaN responses are no corners, and do not stop their neighbours from being
/// ones ("tilted_f32_nan" in imgproc_feature.py). The block sums run down the image, so the
/// responses of columns 7 to 11 are NaN from row 9 to the last one.
#[test]
fn good_features_to_track_with_nan_pixel_matches_opencv() {
    let mut img = to_f32(&tilted_u8());
    img.set(11, 9, 0, f32::NAN);
    let got = good_features_to_track(&img, 10, 0.01, 3.0, 3, false, 0.04).unwrap();
    let got: Vec<_> = got.iter().map(|p| (p.x, p.y)).collect();
    let expected = ocv_good_features::TILTED_F32_NAN;
    let want: Vec<_> = expected.iter().map(|e| (e.0, e.1)).collect();
    assert_eq!(got, want);
    let got = good_features_to_track_with(&img, 10, 0.01, 3.0, None, &SHI_TOMASI);
    assert_tracked(got, expected, 0.0, "NaN pixel");
}

/// A quality above 1, a flat image, an image without inner pixels and an empty image, of any
/// depth, have no corners ("f32_q1.5", "f32_flat_image", "one_row", "2x2", "empty_image" and
/// "empty_f64_image" in imgproc_feature.py).
#[test]
fn good_features_to_track_returns_no_corners_like_opencv() {
    fn none<T>(img: &Matrix<T>, quality: f64) -> bool
    where
        T: Default + Clone + Copy + Send + Sync + 'static,
        T: num_traits::ToPrimitive + num_traits::FromPrimitive + num_traits::NumCast,
    {
        let got = good_features_to_track(img, 10, quality, 3.0, 3, false, 0.04);
        matches!(got, Ok(corners) if corners.is_empty())
    }
    assert!(none(&two_squares(), 1.5), "quality 1.5");
    let flat = Matrix::from_vec(16, 16, 1, vec![5.0f32; 256]);
    assert!(none(&flat, 0.01), "flat");
    assert!(none(&pattern_u8(1, 41, 1), 0.01), "one row");
    assert!(none(&pattern_u8(2, 2, 1), 0.01), "2x2");
    assert!(none(&Matrix::<u8>::new(0, 0, 1), 0.01), "empty u8");
    assert!(none(&Matrix::<f64>::new(0, 0, 1), 0.01), "empty f64");
}

/// "rejected" in imgproc_feature.py: -215, and -211 for the aperture. An f32 mask is not a
/// `Matrix<u8>`.
#[test]
fn good_features_to_track_rejects_what_opencv_rejects() {
    let img = two_squares();
    let empty = Matrix::<f32>::new(0, 0, 1);
    let nan = f64::NAN;
    for (what, img, max, quality, distance) in [
        ("q 0", &img, 10, 0.0, 3.0),
        ("q -0.5", &img, 10, -0.5, 3.0),
        ("q NaN", &img, 10, nan, 3.0),
        ("d -1", &img, 10, 0.01, -1.0),
        ("d NaN", &img, 10, 0.01, nan),
        ("max -1", &img, -1, 0.01, 3.0),
        ("empty, q 0", &empty, 10, 0.0, 3.0),
        ("empty, max -1", &empty, -1, 0.01, 3.0),
    ] {
        let got = good_features_to_track(img, max, quality, distance, 3, false, 0.04);
        assert!(matches!(got, Err(PureCvError::InvalidInput(_))), "{what}");
    }

    for (what, img, (rows, cols, channels)) in [
        ("3 channels", &img, (24, 24, 3)),
        ("23x24", &img, (23, 24, 1)),
        ("24x23", &img, (24, 23, 1)),
        ("0x0", &img, (0, 0, 1)),
        ("empty image", &empty, (24, 24, 1)),
    ] {
        let mask = Matrix::from_vec(rows, cols, channels, vec![1u8; rows * cols * channels]);
        let got = good_features_to_track_with(img, 10, 0.01, 3.0, Some(&mask), &SHI_TOMASI);
        assert!(
            matches!(got, Err(PureCvError::InvalidInput(_))),
            "mask {what}"
        );
    }
    for (what, block_size, gradient_size) in [("gradient 2", 3, 2), ("block 0", 0, 3)] {
        let params = GoodFeaturesParams {
            block_size,
            gradient_size,
            ..SHI_TOMASI
        };
        let got = good_features_to_track_with(&img, 10, 0.01, 3.0, None, &params);
        assert!(matches!(got, Err(PureCvError::InvalidInput(_))), "{what}");
    }
}

/// `sub_pix_image` of imgproc_feature.py: 18x20, flat 40, a 7x8 block of 200, and a ramp.
fn sub_pix_u8() -> Matrix<u8> {
    let data = (0..18 * 20).map(|i| {
        let (y, x) = (i / 20, i % 20);
        let block = (4..11).contains(&y) && (5..13).contains(&x);
        (if block { 200 } else { 40 } + y + 2 * x) as u8
    });
    Matrix::from_vec(18, 20, 1, data.collect())
}

/// `sub_pix_u8() / 7` in f32, whose sums are not exact.
fn sub_pix_f32() -> Matrix<f32> {
    let img = to_f32(&sub_pix_u8());
    Matrix::from_vec(18, 20, 1, img.data.iter().map(|v| v / 7.0).collect())
}

/// `points` of imgproc_feature.py, which says what each one shows.
const SUB_PIX_POINTS: [(f32, f32); 13] = [
    (4.0, 4.0),
    (12.0, 5.0),
    (5.0, 10.0),
    (13.0, 11.0),
    (2.0, 2.0),
    (2.0, 9.0),
    (13.25, 2.5),
    (3.0, 16.0),
    (1.0, 2.0),
    (12.0, 17.0),
    (0.0, 0.0),
    (9.0, 17.0),
    (19.0, 8.0),
];

const NO_ZONE: (i32, i32) = (-1, -1);

/// The criteria of most cases: at most 40 iterations, 0.001 pixels.
fn sub_pix_criteria() -> TermCriteria {
    TermCriteria::new(TermType::Both, 40, 0.001)
}

/// `corner_sub_pix` on a copy of the points.
fn refine<T>(
    img: &Matrix<T>,
    points: &[(f32, f32)],
    win: (i32, i32),
    zone: (i32, i32),
    criteria: TermCriteria,
) -> Result<Vec<(f32, f32)>, PureCvError>
where
    T: Default + Clone + Copy + Send + Sync + 'static,
    T: num_traits::ToPrimitive + num_traits::FromPrimitive + num_traits::NumCast,
{
    let mut corners: Vec<_> = points.iter().map(|p| Point2f::new(p.0, p.1)).collect();
    let (win, zone) = (Size2i::new(win.0, win.1), Size2i::new(zone.0, zone.1));
    corner_sub_pix(img, &mut corners, win, zone, criteria)?;
    Ok(corners.iter().map(|p| (p.x, p.y)).collect())
}

/// OpenCV weights the window with a Gaussian, takes central differences of a sub-pixel patch
/// (`getRectSubPix`) and resets corners that move more than the window. All the corners of these
/// tests are compared exactly.
#[test]
fn corner_sub_pix_matches_opencv() {
    let sq = to_f32(&square_u8(16, 20, 220, 4, 12));
    let mut corners = vec![
        Point2f::new(3.0, 3.0),
        Point2f::new(11.0, 4.0),
        Point2f::new(4.0, 12.0),
        Point2f::new(12.0, 12.0),
    ];
    let crit = TermCriteria::new(TermType::Both, 40, 0.001);
    corner_sub_pix(
        &sq,
        &mut corners,
        Size2i::new(2, 2),
        Size2i::new(-1, -1),
        crit,
    )
    .unwrap();
    let flat: Vec<f32> = corners.iter().flat_map(|p| [p.x, p.y]).collect();
    assert_eq!(flat, OCV_CORNER_SUB_PIX_F32_WIN2_ZERO_1, "refined");
}

/// The same square: a zero zone, and one iteration.
#[test]
fn corner_sub_pix_of_a_square_matches_opencv() {
    use ocv_corner_sub_pix::*;
    let sq = to_f32(&square_u8(16, 20, 220, 4, 12));
    let points = [(3.0, 3.0), (11.0, 4.0), (4.0, 12.0), (12.0, 12.0)];
    let got = refine(&sq, &points, (3, 3), (1, 1), sub_pix_criteria()).unwrap();
    assert_eq!(got, F32_WIN3_ZERO1, "zero zone");
    let once = TermCriteria::new(TermType::Count, 1, 0.0);
    let got = refine(&sq, &points, (2, 2), NO_ZONE, once).unwrap();
    assert_eq!(got, F32_WIN2_ONE_ITER, "one iteration");
}

/// Several windows, up to the largest one the image accepts. Some patches are partly outside the
/// image. A corner whose next point is outside the image keeps the last one inside, (3, 16), and
/// one that moves more than the window goes back to its start, from (12, 17) on: one, two and
/// three iterations show both.
#[test]
fn corner_sub_pix_windows_and_borders_match_opencv() {
    use ocv_corner_sub_pix::*;
    let (u8s, f32s) = (sub_pix_u8(), sub_pix_f32());
    let check = |what: &str, points: &[(f32, f32)], win, criteria, u8_want, f32_want| {
        let got = refine(&u8s, points, win, NO_ZONE, criteria).unwrap();
        assert_eq!(got, u8_want, "u8 {what}");
        let got = refine(&f32s, points, win, NO_ZONE, criteria).unwrap();
        assert_eq!(got, f32_want, "f32 {what}");
    };
    let (all, crit) = (&SUB_PIX_POINTS[..], sub_pix_criteria());
    check("3x2", all, (3, 2), crit, U8_WIN3X2, F32_WIN3X2);
    check("2x4", all, (2, 4), crit, U8_WIN2X4, F32_WIN2X4);
    check("1x1", &all[..7], (1, 1), crit, U8_WIN1X1, F32_WIN1X1);
    let points = [(9.0, 8.0), (4.0, 4.0), (13.0, 11.0)];
    let (u8_want, f32_want) = (U8_LARGEST_WIN7X6, F32_LARGEST_WIN7X6);
    check("7x6", &points, (7, 6), crit, u8_want, f32_want);

    let count = |n| TermCriteria::new(TermType::Count, n, 0.0);
    let (u8_want, f32_want) = (U8_WIN3X2_COUNT1, F32_WIN3X2_COUNT1);
    check("1 iteration", all, (3, 2), count(1), u8_want, f32_want);
    let (u8_want, f32_want) = (U8_WIN3X2_COUNT2, F32_WIN3X2_COUNT2);
    check("2 iterations", all, (3, 2), count(2), u8_want, f32_want);
    let (u8_want, f32_want) = (U8_WIN3X2_COUNT3, F32_WIN3X2_COUNT3);
    check("3 iterations", all, (3, 2), count(3), u8_want, f32_want);
}

/// Where the gradient is 0, or the same in the whole window, the determinant is 0 and the corner
/// does not move ("u8_flat", "f32_flat" and "u8_ramp" in imgproc_feature.py).
#[test]
fn corner_sub_pix_does_not_move_on_flat_areas_like_opencv() {
    let points = [(8.25, 7.5), (0.0, 0.0)];
    let flat = Matrix::from_vec(18, 20, 1, vec![50u8; 360]);
    let got = refine(&flat, &points, (3, 2), NO_ZONE, sub_pix_criteria());
    assert_eq!(got.unwrap(), points, "flat u8");
    let got = refine(&to_f32(&flat), &points, (3, 2), NO_ZONE, sub_pix_criteria());
    assert_eq!(got.unwrap(), points, "flat f32");
    let points = [(8.0, 14.0), (6.0, 14.0)];
    let got = refine(&sub_pix_u8(), &points, (3, 2), NO_ZONE, sub_pix_criteria());
    assert_eq!(got.unwrap(), points, "ramp");
}

/// A zero zone is used only if it is not negative and smaller than the window in both directions.
#[test]
fn corner_sub_pix_zero_zones_match_opencv() {
    use ocv_corner_sub_pix::*;
    let (u8s, f32s) = (sub_pix_u8(), sub_pix_f32());
    let points = &SUB_PIX_POINTS[..7];
    for (zone, u8_want, f32_want) in [
        ((0, 0), U8_WIN3X2_ZONE0X0, F32_WIN3X2_ZONE0X0),
        ((1, 1), U8_WIN3X2_ZONE1X1, F32_WIN3X2_ZONE1X1),
        ((2, 1), U8_WIN3X2_ZONE2X1, F32_WIN3X2_ZONE2X1),
    ] {
        let got = refine(&u8s, points, (3, 2), zone, sub_pix_criteria()).unwrap();
        assert_eq!(got, u8_want, "u8 {zone:?}");
        let got = refine(&f32s, points, (3, 2), zone, sub_pix_criteria()).unwrap();
        assert_eq!(got, f32_want, "f32 {zone:?}");
    }
    // "f32_zone_ignored*": the corners of the window without a zone.
    for zone in [(3, 2), (3, 1), (1, 2), (30, 30), (1, -1), (-1, 1)] {
        let got = refine(&f32s, points, (3, 2), zone, sub_pix_criteria()).unwrap();
        assert_eq!(got, F32_WIN3X2[..7], "ignored {zone:?}");
    }
}

/// The count is 1 to 100, and 100 without one; the epsilon is at least 0, and 0 without one
/// ("slow_*" in imgproc_feature.py, corners that still move after 100 iterations).
#[test]
fn corner_sub_pix_criteria_match_opencv() {
    use ocv_corner_sub_pix::*;
    use TermType::{Both, Count, Eps};
    let img = sub_pix_f32();
    for (kind, count, epsilon, want) in [
        (Count, 0, 0.0, SLOW_COUNT1),
        (Count, -5, 0.0, SLOW_COUNT1),
        (Count, 1, 0.0, SLOW_COUNT1),
        (Count, 99, 0.0, SLOW_COUNT99),
        (Count, 100, 0.0, SLOW_COUNT100),
        (Count, 1000, 0.0, SLOW_COUNT100),
        (Count, 5, 100.0, SLOW_COUNT5_EPS100),
        (Eps, 1, 0.01, SLOW_EPS0_01_COUNT1),
        (Eps, 1, 0.0, SLOW_COUNT100),
        (Eps, 1, -1.0, SLOW_COUNT100),
        (Both, 8, 0.01, SLOW_EPS0_01_COUNT1),
        (Both, 1000, -1.0, SLOW_COUNT100),
        (Both, 8, f64::NAN, SLOW_COUNT1),
    ] {
        let criteria = TermCriteria::new(kind, count, epsilon);
        let got = refine(&img, &[(8.5, 11.0), (8.0, 12.0)], (2, 4), NO_ZONE, criteria);
        assert_eq!(got.unwrap(), want, "{criteria:?}");
    }
}

/// OpenCV rounds the starting point to integers, half to even, before it checks that the point is
/// in the image: -0.5 is column 0, and 18.5 is column 18 ("edges_one_iter" and "starts_*" in
/// imgproc_feature.py).
#[test]
fn corner_sub_pix_starting_points_match_opencv() {
    use ocv_corner_sub_pix::*;
    let (u8s, f32s) = (sub_pix_u8(), sub_pix_f32());
    let once = TermCriteria::new(TermType::Count, 1, 0.0);
    let points = [(-0.5, 3.0), (19.49, 8.0), (4.0, -0.5), (12.0, 17.49)];
    let got = refine(&u8s, &points, (3, 2), NO_ZONE, once).unwrap();
    assert_eq!(got, U8_EDGES_ONE_ITER, "u8");
    let got = refine(&f32s, &points, (3, 2), NO_ZONE, once).unwrap();
    assert_eq!(got, F32_EDGES_ONE_ITER, "f32");

    let (nan, inf) = (f32::NAN, f32::INFINITY);
    for point in [
        (-0.51, 4.0),
        (19.5, 4.0),
        (4.0, -0.51),
        (4.0, 17.5),
        (nan, 4.0),
        (4.0, nan),
        (inf, 4.0),
        (4.0, -inf),
        (1e10, 4.0),
        (4.0, 1e10),
        (-1e10, 4.0),
    ] {
        let got = refine(&u8s, &[point], (3, 2), NO_ZONE, sub_pix_criteria());
        assert!(
            matches!(got, Err(PureCvError::InvalidInput(_))),
            "{point:?}"
        );
    }
    let data = (0..18).flat_map(|y| u8s.data[y * 20..y * 20 + 19].to_vec());
    let narrow = Matrix::from_vec(18, 19, 1, data.collect());
    let start = |x| refine(&narrow, &[(x, 4.0)], (3, 2), NO_ZONE, sub_pix_criteria());
    assert!(start(18.5).is_ok(), "18.5 of 19 columns");
    assert!(start(18.51).is_err(), "18.51 of 19 columns");
}

/// The new point inside the loop is rounded like the starting one: y = -0.44 is in the image, and
/// y = 17.52 is not in its 18 rows ("u8_next_point_rounded_*" in imgproc_feature.py).
#[test]
fn corner_sub_pix_rounds_the_next_point_like_opencv() {
    use ocv_corner_sub_pix::*;
    let once = TermCriteria::new(TermType::Count, 1, 0.0);
    let got = refine(&sub_pix_u8(), &[(1.25, 1.0)], (2, 4), NO_ZONE, once).unwrap();
    assert_eq!(got, U8_NEXT_POINT_ROUNDED_INSIDE, "inside");
    let got = refine(&sub_pix_u8(), &[(15.0, 14.25)], (2, 4), NO_ZONE, once).unwrap();
    assert_eq!(got, U8_NEXT_POINT_ROUNDED_OUTSIDE, "outside");
}

/// The determinant is compared with `f64::EPSILON` squared. It is about 1e-18 in the first image,
/// where the corners move, and about 1e-35 in the second one, where they do not.
#[test]
fn corner_sub_pix_low_contrast_matches_opencv() {
    use ocv_corner_sub_pix::*;
    for (power, want) in [(20, F32_LOW_CONTRAST_2_20), (34, F32_LOW_CONTRAST_2_34)] {
        let mut img = sub_pix_f32();
        img.data.iter_mut().for_each(|v| *v /= 2f32.powi(power));
        let points = &SUB_PIX_POINTS[..4];
        let got = refine(&img, points, (3, 2), NO_ZONE, sub_pix_criteria()).unwrap();
        assert_eq!(got, want, "2^-{power}");
    }
}

/// A move of exactly the window, 2 pixels in x, in y or in both, is kept; one of 2.25 is not
/// ("u8_moves_of_the_window" in imgproc_feature.py).
#[test]
fn corner_sub_pix_keeps_a_move_of_the_window_like_opencv() {
    let data = (0..17 * 17).map(|i| {
        if (i / 17 < 8) ^ (i % 17 < 8) {
            200u8
        } else {
            0
        }
    });
    let img = Matrix::from_vec(17, 17, 1, data.collect());
    let points = [(5.5, 7.5), (7.5, 5.5), (5.5, 5.5), (5.25, 7.5)];
    let criteria = TermCriteria::new(TermType::Count, 100, 0.0);
    let got = refine(&img, &points, (2, 2), NO_ZONE, criteria).unwrap();
    assert_eq!(got, ocv_corner_sub_pix::U8_MOVES_OF_THE_WINDOW);
}

/// A patch with a NaN ends the loop: the last valid point is the result ("f32_nan" in
/// imgproc_feature.py).
#[test]
fn corner_sub_pix_with_nan_pixel_matches_opencv() {
    let mut img = sub_pix_f32();
    img.set(0, 9, 0, f32::NAN);
    let points = &SUB_PIX_POINTS[..7];
    let got = refine(&img, points, (3, 2), NO_ZONE, sub_pix_criteria()).unwrap();
    assert_eq!(got, ocv_corner_sub_pix::F32_NAN);
}

/// "inputs" and "windows" in imgproc_feature.py. The depths are the ones getRectSubPix rejects,
/// with -210; the other errors are -215.
#[test]
fn corner_sub_pix_rejects_what_opencv_rejects() {
    fn rejected<T>(img: &Matrix<T>, win: (i32, i32)) -> bool
    where
        T: Default + Clone + Copy + Send + Sync + 'static,
        T: num_traits::ToPrimitive + num_traits::FromPrimitive + num_traits::NumCast,
    {
        let got = refine(img, &[(4.0, 4.0)], win, NO_ZONE, sub_pix_criteria());
        matches!(got, Err(PureCvError::InvalidInput(_)))
    }
    let (img, win) = (sub_pix_u8(), (3, 2));
    assert!(!rejected(&img, win), "u8");
    assert!(!rejected(&sub_pix_f32(), win), "f32");
    assert!(rejected(&img.convert_to::<i8>().unwrap(), win), "i8");
    assert!(rejected(&img.convert_to::<u16>().unwrap(), win), "u16");
    assert!(rejected(&img.convert_to::<i16>().unwrap(), win), "i16");
    assert!(rejected(&img.convert_to::<i32>().unwrap(), win), "i32");
    assert!(rejected(&img.convert_to::<f64>().unwrap(), win), "f64");
    assert!(rejected(&Matrix::<u8>::new(18, 20, 3), win), "u8, 3 ch");
    assert!(rejected(&Matrix::<f32>::new(18, 20, 3), win), "f32, 3 ch");
    assert!(rejected(&Matrix::<u8>::new(0, 0, 1), win), "empty");
    assert!(!rejected(&img, (7, 6)), "window 7x6");
    for win in [(8, 6), (7, 7), (0, 2), (2, 0), (-1, 2), (2, -1)] {
        assert!(rejected(&img, win), "window {win:?}");
    }
}

/// An error leaves every corner as it was. OpenCV raises the error when it gets to the bad
/// corner, with the ones before it refined already ("bad_second_corner" in imgproc_feature.py).
#[test]
fn corner_sub_pix_error_leaves_every_corner_unchanged() {
    let start = [(4.0, 4.0), (30.0, 4.0), (12.0, 5.0)].map(|(x, y)| Point2f::new(x, y));
    let mut corners = start;
    let (win, zone) = (Size2i::new(3, 2), Size2i::new(-1, -1));
    let got = corner_sub_pix(&sub_pix_u8(), &mut corners, win, zone, sub_pix_criteria());
    assert!(matches!(got, Err(PureCvError::InvalidInput(_))));
    assert_eq!(corners, start);
}

/// Without corners OpenCV returns before it looks at the other arguments ("no_corners" in
/// imgproc_feature.py).
#[test]
fn corner_sub_pix_without_corners_accepts_any_image_like_opencv() {
    let empty = Matrix::<f64>::new(0, 0, 1);
    let got = refine(&empty, &[], (0, 0), NO_ZONE, sub_pix_criteria());
    assert_eq!(got.unwrap(), [], "f64 0x0, window 0x0");
    let colour = Matrix::<u8>::new(18, 20, 3);
    let got = refine(&colour, &[], (3, 2), NO_ZONE, sub_pix_criteria());
    assert_eq!(got.unwrap(), [], "3 channels");
}

// ---------------------------------------------------------------------------------------
// hough_lines / hough_lines_p / hough_circles (imgproc_feature.py)
// ---------------------------------------------------------------------------------------

fn lines_image() -> Matrix<u8> {
    let mut m = Matrix::<u8>::new(20, 20, 1);
    for i in 0..20 {
        m.set(5, i, 0, 255);
        m.set(i, 14, 0, 255);
        m.set(i, i, 0, 255);
    }
    m
}

fn line_pairs(v: &[f32]) -> Vec<(i32, i32)> {
    // (rho, theta in 1e-4 rad), sorted
    let mut p: Vec<(i32, i32)> = v
        .chunks(2)
        .map(|c| (c[0].round() as i32, (c[1] * 1e4).round() as i32))
        .collect();
    p.sort();
    p
}

/// Same (rho, theta) set as OpenCV for rho = 1; with a theta range the order matches too.
#[test]
fn hough_lines_finds_opencv_lines() {
    let img = lines_image();
    let pi = std::f64::consts::PI;
    let got: Vec<f32> = hough_lines(&img, 1.0, pi / 180.0, 15, 0.0, pi)
        .unwrap()
        .concat();
    assert_eq!(
        line_pairs(&got),
        line_pairs(&OCV_HOUGH_LINES_RHO1_THETA_PI180_T15)
    );
    let ranged: Vec<f32> = hough_lines(&img, 1.0, pi / 180.0, 15, 0.5, 2.0)
        .unwrap()
        .concat();
    assert_close(
        &ranged,
        &OCV_HOUGH_LINES_RHO1_THETA_PI180_T15_THETA_0_5_2_0,
        1e-6,
        "theta range",
    );
}

/// OpenCV orders equal votes by accumulator index (angle-major, `hough_cmp_gt`) and uses
/// `numrho = cvRound((2 * (w + h) + 1) / rho)` (imgproc_feature.py "hough_lines"). Exact.
#[test]
fn hough_lines_order_and_rho_bins_match_opencv() {
    let img = lines_image();
    let pi = std::f64::consts::PI;
    let got: Vec<f32> = hough_lines(&img, 1.0, pi / 180.0, 15, 0.0, pi)
        .unwrap()
        .concat();
    assert_eq!(got, OCV_HOUGH_LINES_RHO1_THETA_PI180_T15, "order");
    let rho2: Vec<f32> = hough_lines(&img, 2.0, pi / 90.0, 10, 0.0, pi)
        .unwrap()
        .concat();
    assert_eq!(rho2, OCV_HOUGH_LINES_RHO2_THETA_PI90_T10, "rho 2");
}

/// `lines_wide_u8` of imgproc_feature.py: 64x48, 255 on the columns 3, 9 and 21, on the rows
/// 10 and 31 and on the diagonal y = x.
fn lines_wide_image() -> Matrix<u8> {
    mask_u8(48, 64, |y, x| {
        [3, 9, 21].contains(&x) || [10, 31].contains(&y) || x == y
    })
}

/// `hough_lines` compared exactly, order included, with a case of imgproc_feature.py
/// "hough_lines".
fn assert_hough_lines(img: &Matrix<u8>, args: (f64, f64, i32, f64, f64), want: &[[f32; 2]]) {
    let (rho, theta, threshold, min_theta, max_theta) = args;
    let got = hough_lines(img, rho, theta, threshold, min_theta, max_theta);
    assert_eq!(got.unwrap(), want, "{args:?}");
}

/// One angle (min_theta == max_theta), angles outside [0, pi] and thresholds <= 0, which OpenCV
/// accepts (imgproc_feature.py "hough_lines"; the dispatched path gives the same).
#[test]
fn hough_lines_accepts_what_opencv_accepts() {
    use ocv_hough_lines::*;
    let img = lines_image();
    let pi = std::f64::consts::PI;
    let d = pi / 180.0;
    assert_hough_lines(&img, (1.0, d, 1, 0.5, 0.5), &MIN_EQ_MAX_0_5_T1);
    assert_hough_lines(&img, (1.0, d, 10, -0.5, 1.0), &MIN_M0_5_MAX_1_T10);
    assert_hough_lines(&img, (1.0, d, 10, 0.0, 4.0), &MIN_0_MAX_4_T10);
    assert_hough_lines(&img, (1.0, d, 10, -2.0, -0.5), &MIN_M2_MAX_M0_5_T10);
    assert_hough_lines(&img, (1.0, pi / 4.0, 0, 0.0, pi), &THETA_PI4_T0);
    assert_hough_lines(&img, (1.0, pi / 4.0, -5, 0.0, pi), &THETA_PI4_TM5);
    let empty = Matrix::<u8>::new(0, 0, 1);
    assert_hough_lines(&empty, (1.0, d, 15, 0.0, pi), &[]);
}

/// computeNumangle's last-angle rule (imgproc_feature.py "hough_lines", with the counts in
/// "numangle_*"): pi / 8 gives floor(8) + 1 = 9 angles and drops the 9th, so the vertical line
/// is not found again at theta = pi; pi / 4.6 keeps its 5; the same on [0.3, 0.3 + pi].
#[test]
fn hough_lines_numangle_matches_opencv() {
    use ocv_hough_lines::*;
    let img = lines_image();
    let pi = std::f64::consts::PI;
    assert_hough_lines(&img, (1.0, pi / 8.0, 10, 0.0, pi), &THETA_PI8_T10);
    assert_hough_lines(&img, (1.0, pi / 4.6, 5, 0.0, pi), &THETA_PI4_6_T5);
    let range = (1.0, pi / 8.0, 10, 0.3, 0.3 + pi);
    assert_hough_lines(&img, range, &THETA_PI8_T10_MIN_0_3_MAX_0_3_PI);
}

/// rho 0.5 and 2, cvRound ties of the votes (rho 2 at theta 0: j * 0.5, half to even) and
/// equal votes at several angles and radii on the 64x48 image (imgproc_feature.py
/// "hough_lines").
#[test]
fn hough_lines_bins_ties_and_order_match_opencv() {
    use ocv_hough_lines::*;
    let pi = std::f64::consts::PI;
    let img = lines_image();
    assert_hough_lines(
        &img,
        (0.5, pi / 180.0, 15, 0.0, pi),
        &RHO0_5_THETA_PI180_T15,
    );
    let wide = lines_wide_image();
    assert_eq!(fnv1a32(&wide.data), SRC_WIDE_FNV1A32, "source image");
    assert_hough_lines(
        &wide,
        (2.0, pi / 180.0, 5, 0.0, 0.0),
        &WIDE_RHO2_THETA0_ONLY_T5,
    );
    let args = (1.0, pi / 180.0, 30, 0.0, pi);
    assert_hough_lines(&wide, args, &WIDE_RHO1_THETA_PI180_T30);
    let args = (2.0, pi / 90.0, 20, 0.0, pi);
    assert_hough_lines(&wide, args, &WIDE_RHO2_THETA_PI90_T20);
}

/// imgproc_feature.py "hough_lines": cv2 raises -215 (`s >= 0`, a negative accumulator size)
/// for the rho and theta of `rho_*` and `theta_*`, std::bad_array_new_length for theta -1.2
/// and -3, and -2 (CV_CheckGE) for a NaN or reversed theta range. For the `deviation_*` cases
/// (rho -55, -100, -162, -200, -1e6, +-inf; theta inf, -3.2, -10, and -0.1 with min_theta ==
/// max_theta) cv2 returns no lines, NaN angles or lines. For rho -50 its accumulator has no
/// cells and it writes through a null pointer (not run; see the script). purecv rejects every
/// rho and theta that is not finite and positive, a documented deviation.
#[test]
fn hough_lines_rejects_non_positive_steps_and_reversed_ranges() {
    let img = lines_image();
    let pi = std::f64::consts::PI;
    let d = pi / 180.0;
    let (nan, inf) = (f64::NAN, f64::INFINITY);
    let invalid =
        |r: Result<Vec<[f32; 2]>, PureCvError>| matches!(r, Err(PureCvError::InvalidInput(_)));
    let rhos = [
        0.0, -0.5, -1.0, -50.0, nan, 1e-9, -55.0, -100.0, -162.0, -200.0, -1e6,
    ];
    for rho in rhos.into_iter().chain([-inf, inf]) {
        assert!(invalid(hough_lines(&img, rho, d, 15, 0.0, pi)), "rho {rho}");
    }
    for theta in [0.0, -0.1, nan, 1e-12, -1.2, -3.0, inf, -3.2, -10.0] {
        assert!(
            invalid(hough_lines(&img, 1.0, theta, 1, 0.0, pi)),
            "theta {theta}"
        );
    }
    assert!(
        invalid(hough_lines(&img, 1.0, -0.1, 1, 0.5, 0.5)),
        "theta -0.1, one angle"
    );
    for (min, max) in [(nan, 1.0), (0.0, nan), (2.0, 1.0)] {
        assert!(
            invalid(hough_lines(&img, 1.0, d, 15, min, max)),
            "{min}..{max}"
        );
    }
    let mut short = lines_image();
    short.data.truncate(399);
    assert!(
        invalid(hough_lines(&short, 1.0, d, 15, 0.0, pi)),
        "short data"
    );
    let three = Matrix::<u8>::new(4, 4, 3);
    assert!(
        invalid(hough_lines(&three, 1.0, d, 15, 0.0, pi)),
        "3 channels"
    );
}

/// OpenCV seeds its RNG with `(uint64)-1` on each call, so `HoughLinesP` is deterministic
/// (imgproc_feature.py "hough_lines_p"; the dispatched path gives the same).
#[test]
fn hough_lines_p_is_deterministic_like_opencv() {
    let img = lines_image();
    let got = hough_lines_p(&img, 1.0, std::f64::consts::PI / 180.0, 10, 5.0, 2.0).unwrap();
    let flat: Vec<i32> = got.iter().flatten().copied().collect();
    assert_eq!(
        flat,
        OCV_HOUGH_LINES_P_RHO1_THETA_PI180_T10_LEN5_GAP2.to_vec()
    );
}

/// `segments_u8` of imgproc_feature.py: 64x48, segments with gaps of 1, 2 and 3 pixels, short
/// segments and noise.
fn hough_segments_image() -> Matrix<u8> {
    mask_u8(48, 64, |y, x| {
        let (x, y) = (x as i64, y as i64);
        (y == 8 && (4..=40).contains(&x) && ![12, 30, 31].contains(&x) && !(20..=22).contains(&x))
            || (x == 50 && (3..=44).contains(&y) && !(20..=22).contains(&y))
            || (y == 40 - x && (10..=35).contains(&x) && !(25..=27).contains(&x))
            || (y == 30 && (55..=58).contains(&x))
            || (y == 44 && (5..=7).contains(&x))
            || (x * 7 + y * 13) % 29 == 0
    })
}

/// `dense_u8` of imgproc_feature.py: 128x96 with 1320 points.
fn hough_dense_image() -> Matrix<u8> {
    mask_u8(96, 128, |y, x| {
        (x * x + 3 * y * y + x * y) % 11 == 0 || y == 2 * x / 3 + 5 || x == 100
    })
}

/// `strip_u8` of imgproc_feature.py: 40x10.
fn hough_strip_image() -> Matrix<u8> {
    mask_u8(10, 40, |y, x| {
        (y == 2 && (3..=36).contains(&x)) || x == 30 || x == 2 * y + 5
    })
}

/// `hough_lines_p` compared exactly, order included, with a case of imgproc_feature.py
/// "hough_lines_p".
fn assert_hough_lines_p(img: &Matrix<u8>, args: (f64, f64, i32, f64, f64), want: &[[i32; 4]]) {
    let (rho, theta, threshold, min_line_length, max_line_gap) = args;
    let got = hough_lines_p(img, rho, theta, threshold, min_line_length, max_line_gap);
    assert_eq!(got.unwrap(), want, "{args:?}");
}

/// The segments of OpenCV on four images, among them one with 1320 points, where the order
/// the RNG picks the points in decides the segments (imgproc_feature.py "hough_lines_p").
#[test]
fn hough_lines_p_segments_match_opencv() {
    use ocv_hough_lines_p::*;
    let pi = std::f64::consts::PI;
    let d = pi / 180.0;
    let lines = lines_image();
    assert_hough_lines_p(&lines, (1.0, d, 5, 0.0, 0.0), &T5_LEN0_GAP0);
    let seg = hough_segments_image();
    assert_eq!(fnv1a32(&seg.data), SRC_SEG_FNV1A32, "segments image");
    assert_hough_lines_p(&seg, (1.0, d, 8, 3.0, 2.0), &SEG_T8_LEN3_GAP2);
    let dense = hough_dense_image();
    assert_eq!(fnv1a32(&dense.data), SRC_DENSE_FNV1A32, "dense image");
    assert_hough_lines_p(&dense, (1.0, d, 15, 10.0, 4.0), &DENSE_T15_LEN10_GAP4);
    let args = (2.0, pi / 90.0, 12, 8.0, 2.0);
    assert_hough_lines_p(&dense, args, &DENSE_RHO2_THETA_PI90_T12_LEN8_GAP2);
    // numrho = cvRound(101 / 50) = 2 with offset 0: the votes at r = -1 land in the last cell
    // of the previous angle's row, as in OpenCV's flat accumulator.
    let strip = hough_strip_image();
    assert_eq!(fnv1a32(&strip.data), SRC_STRIP_FNV1A32, "strip image");
    assert_hough_lines_p(
        &strip,
        (50.0, pi / 20.0, 1, 0.0, 0.0),
        &STRIP_RHO50_THETA_PI20_T1,
    );
    // numrho = cvRound(81 / 100) = 1
    assert_hough_lines_p(&lines, (100.0, d, 1, 0.0, 0.0), &RHO100_T1_LEN0_GAP0);
}

/// Two calls give the same segments, OpenCV's (imgproc_feature.py "hough_lines_p",
/// "dense_t15_len10_gap4"): the RNG is local and seeded on each call, so neither
/// `set_rng_seed` nor `set_rng_generator` changes the result. The thread's generator is
/// restored afterwards, also on a failure.
#[test]
#[cfg(feature = "std")]
fn hough_lines_p_is_repeatable() {
    use purecv::core::{rng_generator, set_rng_generator, set_rng_seed, RngGenerator};
    struct Restore(RngGenerator);
    impl Drop for Restore {
        fn drop(&mut self) {
            set_rng_generator(self.0);
        }
    }
    let _restore = Restore(rng_generator());
    let dense = hough_dense_image();
    let d = std::f64::consts::PI / 180.0;
    let run = || hough_lines_p(&dense, 1.0, d, 15, 10.0, 4.0).unwrap();
    let first = run();
    set_rng_seed(12345);
    let second = run();
    set_rng_generator(RngGenerator::Xoshiro256StarStar);
    set_rng_seed(7);
    let third = run();
    assert_eq!(first, second, "set_rng_seed");
    assert_eq!(first, third, "set_rng_generator");
    assert_eq!(first, ocv_hough_lines_p::DENSE_T15_LEN10_GAP4);
}

/// The lengths go through cvRound, half to even (2.5 -> 2, 3.5 -> 4; NaN and values outside
/// `i32` -> `i32::MIN`), and the angle count is computeNumangle(0, pi, (float)theta), not
/// round(pi / theta): 2 angles for pi / 2.5 (round: 3), 1 for theta 7 (round: 0)
/// (imgproc_feature.py "hough_lines_p", "numangle_*" and "round_*").
#[test]
fn hough_lines_p_lengths_and_numangle_match_opencv() {
    use ocv_hough_lines_p::*;
    let pi = std::f64::consts::PI;
    let d = pi / 180.0;
    let nan = f64::NAN;
    let seg = hough_segments_image();
    assert_hough_lines_p(&seg, (1.0, d, 5, 2.5, 3.5), &SEG_T5_LEN2_5_GAP3_5);
    assert_hough_lines_p(&seg, (1.0, d, 5, 3.5, 2.5), &SEG_T5_LEN3_5_GAP2_5);
    let img = lines_image();
    assert_hough_lines_p(&img, (1.0, d, 10, -3.0, 2.0), &LEN_M3);
    assert_hough_lines_p(&img, (1.0, d, 10, nan, 2.0), &LEN_NAN);
    assert_hough_lines_p(&img, (1.0, d, 10, 1e10, 2.0), &LEN_1E10);
    assert_hough_lines_p(&img, (1.0, d, 10, 5.0, -3.0), &GAP_M3);
    assert_hough_lines_p(&img, (1.0, d, 10, 5.0, nan), &GAP_NAN);
    assert_hough_lines_p(&img, (1.0, d, 10, 5.0, 1e10), &GAP_1E10);
    assert_hough_lines_p(
        &img,
        (1.0, pi / 2.5, 3, 3.0, 1.0),
        &THETA_PI_2_5_T3_LEN3_GAP1,
    );
    assert_hough_lines_p(&img, (1.0, 7.0, 5, 0.0, 0.0), &THETA_7_T5_LEN0_GAP0);
}

/// Thresholds <= 0 and images without non-zero pixels, which OpenCV accepts; `i32::MIN` makes
/// `threshold - 1` wrap to `i32::MAX`, as in OpenCV. Without a non-zero pixel even a rho with
/// no radius bin (numrho 0: rho >= 2 on a 0x0 image, rho 1000 on a blank 20x20 one) gives no
/// segments, as in OpenCV, which then has no vote to write (imgproc_feature.py
/// "hough_lines_p": "empty_0x0*", "rho1000_no_points").
#[test]
fn hough_lines_p_accepts_what_opencv_accepts() {
    use ocv_hough_lines_p::*;
    let d = std::f64::consts::PI / 180.0;
    let img = lines_image();
    assert_hough_lines_p(&img, (1.0, d, 0, 5.0, 2.0), &T0);
    assert_hough_lines_p(&img, (1.0, d, -5, 5.0, 2.0), &TM5);
    assert_hough_lines_p(&img, (1.0, d, i32::MIN, 5.0, 2.0), &T_INT_MIN);
    let empty = Matrix::<u8>::new(0, 0, 1);
    for rho in [1.0, 2.0, 1000.0] {
        assert_hough_lines_p(&empty, (rho, d, 10, 5.0, 2.0), &[]);
    }
    let blank = Matrix::<u8>::new(20, 20, 1);
    assert_hough_lines_p(&blank, (1000.0, d, 10, 5.0, 2.0), &[]);
}

/// A pin of purecv, not an OpenCV value: with one angle (theta 3 > 2pi / 3), one radius bin
/// (rho 70: numrho = cvRound(101 / 70) = 1) and the 40x10 strip, wider than 2 * rows + 4, the
/// pixel (36, 2) votes at cvRound(36 / 70) = 1, one cell past the end of the accumulator.
/// OpenCV increments the int after its buffer there, a heap overflow (undefined behaviour), so
/// its output is no reference. imgproc_feature.py "hough_lines_p", "ub_strip_rho70_theta3_t1",
/// records what cv2 gave in fresh processes on the measured build; purecv drops that vote, so
/// (36, 2) never starts a segment and the only difference is the missing [36, 2, 36, 2].
#[test]
fn hough_lines_p_drops_a_vote_past_the_accumulator() {
    let strip = hough_strip_image();
    let mut want = ocv_hough_lines_p::UB_STRIP_RHO70_THETA3_T1.to_vec();
    want.retain(|s| s != &[36, 2, 36, 2]);
    assert_hough_lines_p(&strip, (70.0, 3.0, 1, 0.0, 0.0), &want);
}

/// imgproc_feature.py "hough_lines_p": cv2 raises -215 for the rho and theta of `rho_*` and
/// `theta_*` and for 3 channels, and returns no segments for theta -3.2 and -10 (numangle 0,
/// the `deviation_*` cases). For rho 162, 163, 1000, -162, -200, -1e6, +-inf (numrho 0, an
/// accumulator without data) and theta inf (a NaN vote index) its votes write outside its
/// accumulator (not run; see the script). purecv rejects every rho and theta that is not finite
/// and positive, a documented deviation, and numrho 0 on an image with a non-zero pixel.
#[test]
fn hough_lines_p_rejects_non_positive_steps() {
    let img = lines_image();
    let d = std::f64::consts::PI / 180.0;
    let (nan, inf) = (f64::NAN, f64::INFINITY);
    let invalid =
        |r: Result<Vec<[i32; 4]>, PureCvError>| matches!(r, Err(PureCvError::InvalidInput(_)));
    let rhos = [
        0.0, -0.5, -1.0, -50.0, -55.0, -100.0, nan, 1e-9, 162.0, 163.0, 1000.0, -162.0, -200.0,
        -1e6,
    ];
    for rho in rhos.into_iter().chain([-inf, inf]) {
        assert!(
            invalid(hough_lines_p(&img, rho, d, 10, 5.0, 2.0)),
            "rho {rho}"
        );
    }
    for theta in [0.0, -0.1, -1.2, -3.0, nan, 1e-12, -3.2, -10.0, inf] {
        assert!(
            invalid(hough_lines_p(&img, 1.0, theta, 10, 5.0, 2.0)),
            "theta {theta}"
        );
    }
    let mut short = lines_image();
    short.data.truncate(399);
    assert!(
        invalid(hough_lines_p(&short, 1.0, d, 10, 5.0, 2.0)),
        "short data"
    );
    let three = Matrix::<u8>::new(8, 8, 3);
    assert!(
        invalid(hough_lines_p(&three, 1.0, d, 10, 5.0, 2.0)),
        "3 channels"
    );
}

fn ring() -> Matrix<u8> {
    let mut m = Matrix::<u8>::new(40, 40, 1);
    for y in 0..40 {
        for x in 0..40 {
            let d = ((x as f64 - 20.0).powi(2) + (y as f64 - 19.0).powi(2)).sqrt();
            if (d - 9.0).abs() < 0.5 {
                m.set(y, x, 0, 255);
            }
        }
    }
    m
}

/// OpenCV's HOUGH_GRADIENT (Canny edges, fixed-point gradient voting, radius histogram) and
/// `maxRadius <= 0` meaning the image size; `dp <= 0` is an error. Compared exactly with
/// imgproc_feature.py "hough_circles", "gradient_dp1_md10_p100_p10_r5_15" and
/// "gradient_dp1_md10_p100_p10_r0_0".
#[test]
fn hough_circles_matches_opencv() {
    let img = ring();
    let got: Vec<f32> = hough_circles(&img, 1.0, 10.0, 100.0, 10.0, 5, 15)
        .unwrap()
        .concat();
    assert_close(
        &got,
        &OCV_HOUGH_CIRCLES_GRADIENT_DP1_MD10_P100_P10_R5_15,
        0.0,
        "r 5..15",
    );
    let unbounded: Vec<f32> = hough_circles(&img, 1.0, 10.0, 100.0, 10.0, 0, 0)
        .unwrap()
        .concat();
    assert_close(
        &unbounded,
        &OCV_HOUGH_CIRCLES_GRADIENT_DP1_MD10_P100_P10_R0_0,
        0.0,
        "r 0..0",
    );
    assert!(
        hough_circles(&img, 0.0, 10.0, 100.0, 10.0, 0, 0).is_err(),
        "dp = 0"
    );
}

/// `imgproc_hough_circles_args.py`: OpenCV raises `StsOutOfRange` (-211) when `dp`,
/// `minDist`, `param1` or `param2` is not positive. purecv returned circles or panicked
/// (`dp = 0`); it returns an error since #288. `dp = 0.5` is accepted and clamped to 1.
#[test]
fn hough_circles_rejects_non_positive_arguments() {
    let img = ring();
    for (dp, min_dist, p1, p2, what) in [
        (0.0, 10.0, 100.0, 10.0, "dp0"),
        (-1.0, 10.0, 100.0, 10.0, "dp_negative"),
        (1.0, 0.0, 100.0, 10.0, "min_dist0"),
        (1.0, 10.0, 0.0, 10.0, "param1_0"),
        (1.0, 10.0, 100.0, 0.0, "param2_0"),
    ] {
        assert!(
            hough_circles(&img, dp, min_dist, p1, p2, 0, 0).is_err(),
            "{what}"
        );
    }
    assert!(
        hough_circles(&img, 0.5, 10.0, 100.0, 10.0, 0, 0).is_ok(),
        "dp0_5"
    );
}

/// `hough_circles` as a flat list of `(x, y, radius)`, compared exactly with `expected`.
fn assert_circles(what: &str, got: Result<Vec<[f32; 3]>, PureCvError>, expected: &[[f32; 3]]) {
    let got = got.unwrap_or_else(|e| panic!("{what}: {e:?}"));
    assert_eq!(got, expected, "{what}");
}

/// `circles_rings_u8` of imgproc_feature.py: 90x120, rings 2 px wide (|dist - r| < 1) around
/// (30, 30) r 12, (85, 35) r 20, (40, 68) r 15, and a pair closer than minDist, (95, 72) r 9
/// and (99, 70) r 13.
fn circles_rings_u8() -> Matrix<u8> {
    let (rows, cols) = (90, 120);
    let mut m = Matrix::<u8>::new(rows, cols, 1);
    for (cx, cy, r) in [
        (30.0, 30.0, 12.0),
        (85.0, 35.0, 20.0),
        (40.0, 68.0, 15.0),
        (95.0, 72.0, 9.0),
        (99.0, 70.0, 13.0),
    ] {
        for y in 0..rows {
            for x in 0..cols {
                let d = ((x as f64 - cx).powi(2) + (y as f64 - cy).powi(2)).sqrt();
                if (d - r).abs() < 1.0 {
                    m.set(y, x, 0, 255);
                }
            }
        }
    }
    m
}

/// `circles_disc_u8`: 64x64, 200 where dist((x, y), (32, 30)) <= 14, 30 elsewhere.
fn circles_disc_u8() -> Matrix<u8> {
    let mut m = Matrix::<u8>::new(64, 64, 1);
    for y in 0..64 {
        for x in 0..64 {
            let d = ((x as f64 - 32.0).powi(2) + (y as f64 - 30.0).powi(2)).sqrt();
            m.set(y, x, 0, if d <= 14.0 { 200 } else { 30 });
        }
    }
    m
}

/// `circles_noisy_u8`: 70x96, 90 + (37x + 91y + 13xy) % 31, plus 80 where
/// dist((x, y), (50, 33)) <= 18.
fn circles_noisy_u8() -> Matrix<u8> {
    let mut m = Matrix::<u8>::new(70, 96, 1);
    for y in 0..70usize {
        for x in 0..96usize {
            let base = 90 + (x * 37 + y * 91 + x * y * 13) % 31;
            let d = ((x as f64 - 50.0).powi(2) + (y as f64 - 33.0).powi(2)).sqrt();
            m.set(y, x, 0, (base + if d <= 18.0 { 80 } else { 0 }) as u8);
        }
    }
    m
}

/// The other arguments on the ring, imgproc_feature.py "hough_circles": dp < 1 is clamped to
/// 1; maxRadius < 0 gives the centres with radius 0; maxRadius <= minRadius becomes
/// minRadius + 2; param1 and param2 are rounded with cvRound (half to even; NaN and values
/// outside `int` give `i32::MIN`, as on x86-64); a NaN minDist keeps every circle; an
/// infinite dp gives an empty accumulator.
#[test]
fn hough_circles_arguments_match_opencv() {
    let img = ring();
    let hc = |dp: f64, md: f64, p1: f64, p2: f64, r0: i32, r1: i32| {
        hough_circles(&img, dp, md, p1, p2, r0, r1)
    };
    use ocv_hough_circles::*;
    assert_circles(
        "gradient_dp2_md10_p100_p10_r5_15",
        hc(2.0, 10.0, 100.0, 10.0, 5, 15),
        &GRADIENT_DP2_MD10_P100_P10_R5_15,
    );
    assert_circles(
        "ring_dp0_5_md10_p100_p10_r5_15",
        hc(0.5, 10.0, 100.0, 10.0, 5, 15),
        &RING_DP0_5_MD10_P100_P10_R5_15,
    );
    assert_circles(
        "ring_dp1_md10_p100_p10_r5_m1",
        hc(1.0, 10.0, 100.0, 10.0, 5, -1),
        &RING_DP1_MD10_P100_P10_R5_M1,
    );
    assert_circles(
        "ring_dp1_md10_p100_p10_r8_5",
        hc(1.0, 10.0, 100.0, 10.0, 8, 5),
        &RING_DP1_MD10_P100_P10_R8_5,
    );
    assert_circles(
        "ring_dp1_md10_p100_5_p10_r5_15",
        hc(1.0, 10.0, 100.5, 10.0, 5, 15),
        &RING_DP1_MD10_P100_5_P10_R5_15,
    );
    let (nan, inf) = (f64::NAN, f64::INFINITY);
    assert_circles(
        "ring_param1_nan",
        hc(1.0, 10.0, nan, 10.0, 0, 0),
        &RING_PARAM1_NAN,
    );
    assert_circles(
        "ring_param1_1e10",
        hc(1.0, 10.0, 1e10, 10.0, 0, 0),
        &RING_PARAM1_1E10,
    );
    assert_circles(
        "ring_param2_nan",
        hc(1.0, 10.0, 100.0, nan, 0, 0),
        &RING_PARAM2_NAN,
    );
    assert_circles(
        "ring_param2_3e9",
        hc(1.0, 10.0, 100.0, 3e9, 0, 0),
        &RING_PARAM2_3E9,
    );
    assert_circles(
        "ring_min_dist_nan",
        hc(1.0, nan, 100.0, 10.0, 0, 0),
        &RING_MIN_DIST_NAN,
    );
    assert_circles(
        "ring_min_dist_inf",
        hc(1.0, inf, 100.0, 10.0, 0, 0),
        &RING_MIN_DIST_INF,
    );
    assert_circles(
        "ring_dp_inf",
        hc(inf, 10.0, 100.0, 10.0, 0, 0),
        &RING_DP_INF,
    );
    assert_circles(
        "ring_dp1_md10_p100_p10_r5_1000000",
        hc(1.0, 10.0, 100.0, 10.0, 5, 1_000_000),
        &RING_DP1_MD10_P100_P10_R5_1000000,
    );
}

/// Several rings and a pair closer than minDist (RemoveOverlaps keeps the one with more
/// votes), non-integer dp, maxRadius 0 (the image size) and centres only; imgproc_feature.py
/// "hough_circles", "rings_*".
#[test]
fn hough_circles_rings_match_opencv() {
    let img = circles_rings_u8();
    use ocv_hough_circles::*;
    assert_eq!(fnv1a32(&img.data), SRC_RINGS_FNV1A32, "source image");
    let hc = |dp: f64, md: f64, p1: f64, p2: f64, r0: i32, r1: i32| {
        hough_circles(&img, dp, md, p1, p2, r0, r1)
    };
    assert_circles(
        "rings_dp1_md20_p100_p20_r5_30",
        hc(1.0, 20.0, 100.0, 20.0, 5, 30),
        &RINGS_DP1_MD20_P100_P20_R5_30,
    );
    assert_circles(
        "rings_dp1_md20_p100_p22_5_r5_30",
        hc(1.0, 20.0, 100.0, 22.5, 5, 30),
        &RINGS_DP1_MD20_P100_P22_5_R5_30,
    );
    assert_circles(
        "rings_dp1_md3_p100_p12_r5_30",
        hc(1.0, 3.0, 100.0, 12.0, 5, 30),
        &RINGS_DP1_MD3_P100_P12_R5_30,
    );
    assert_circles(
        "rings_dp1_5_md20_p100_p15_r0_0",
        hc(1.5, 20.0, 100.0, 15.0, 0, 0),
        &RINGS_DP1_5_MD20_P100_P15_R0_0,
    );
    assert_circles(
        "rings_dp2_md20_p100_p10_r5_m1",
        hc(2.0, 20.0, 100.0, 10.0, 5, -1),
        &RINGS_DP2_MD20_P100_P10_R5_M1,
    );
    assert_circles(
        "rings_dp1_3_md15_p80_p8_r4_40",
        hc(1.3, 15.0, 80.0, 8.0, 4, 40),
        &RINGS_DP1_3_MD15_P80_P8_R4_40,
    );
}

/// A filled disc; imgproc_feature.py "hough_circles", "disc_*".
#[test]
fn hough_circles_disc_matches_opencv() {
    let img = circles_disc_u8();
    use ocv_hough_circles::*;
    assert_eq!(fnv1a32(&img.data), SRC_DISC_FNV1A32, "source image");
    assert_circles(
        "disc_dp1_md10_p100_p10_r0_0",
        hough_circles(&img, 1.0, 10.0, 100.0, 10.0, 0, 0),
        &DISC_DP1_MD10_P100_P10_R0_0,
    );
    assert_circles(
        "disc_dp1_md10_p100_p10_r5_30",
        hough_circles(&img, 1.0, 10.0, 100.0, 10.0, 5, 30),
        &DISC_DP1_MD10_P100_P10_R5_30,
    );
}

/// A non-square image with noise: many centres, so the order of equal votes (cmpAccum: votes,
/// then larger radius, smaller x, smaller y) shows; cvRound(10.5) = 10 and cvRound(11.5) = 12.
/// With radii 3..12 there are more edge points than maxRadius^2 (imgproc_feature.py
/// "noisy_p60_edge_points": 2069 >= 144), so OpenCV estimates the radii from the map of the
/// points (NZPointSet), not from their list. imgproc_feature.py "hough_circles", "noisy_*".
#[test]
fn hough_circles_noisy_image_matches_opencv() {
    let img = circles_noisy_u8();
    use ocv_hough_circles::*;
    assert_eq!(fnv1a32(&img.data), SRC_NOISY_FNV1A32, "source image");
    let hc = |dp: f64, md: f64, p1: f64, p2: f64, r0: i32, r1: i32| {
        hough_circles(&img, dp, md, p1, p2, r0, r1)
    };
    assert_circles(
        "noisy_dp1_md20_p100_p10_5_r5_30",
        hc(1.0, 20.0, 100.0, 10.5, 5, 30),
        &NOISY_DP1_MD20_P100_P10_5_R5_30,
    );
    assert_circles(
        "noisy_dp1_md20_p100_p11_5_r5_30",
        hc(1.0, 20.0, 100.0, 11.5, 5, 30),
        &NOISY_DP1_MD20_P100_P11_5_R5_30,
    );
    assert_circles(
        "noisy_dp2_md20_p100_p8_r5_30",
        hc(2.0, 20.0, 100.0, 8.0, 5, 30),
        &NOISY_DP2_MD20_P100_P8_R5_30,
    );
    assert_circles(
        "noisy_dp1_md5_p60_p5_r0_0",
        hc(1.0, 5.0, 60.0, 5.0, 0, 0),
        &NOISY_DP1_MD5_P60_P5_R0_0,
    );
    assert_circles(
        "noisy_dp1_md5_p60_p5_r0_m1",
        hc(1.0, 5.0, 60.0, 5.0, 0, -1),
        &NOISY_DP1_MD5_P60_P5_R0_M1,
    );
    assert_circles(
        "noisy_dp1_md5_p60_p5_r3_12",
        hc(1.0, 5.0, 60.0, 5.0, 3, 12),
        &NOISY_DP1_MD5_P60_P5_R3_12,
    );
}

/// `circles_tall_u8` of imgproc_feature.py: 448x64, seven rings 2 px wide (|dist - 14| < 1)
/// around (32, 32 + 64k), k = 0..6; tall enough for seven bands of rows.
fn circles_tall_u8() -> Matrix<u8> {
    let mut m = Matrix::<u8>::new(448, 64, 1);
    for k in 0..7 {
        let cy = 32.0 + 64.0 * k as f64;
        for y in 0..448 {
            for x in 0..64 {
                let d = ((x as f64 - 32.0).powi(2) + (y as f64 - cy).powi(2)).sqrt();
                if (d - 14.0).abs() < 1.0 {
                    m.set(y, x, 0, 255);
                }
            }
        }
    }
    m
}

/// `circles_corner_disc_u8` of imgproc_feature.py: 2100x2100, a disc of 255 where
/// dist((x, y), (2074, 2074)) <= 20, 0 elsewhere.
fn circles_corner_disc_u8() -> Matrix<u8> {
    let mut m = Matrix::<u8>::new(2100, 2100, 1);
    for y in 2048..2100 {
        for x in 2048..2100 {
            let d = ((x as f64 - 2074.0).powi(2) + (y as f64 - 2074.0).powi(2)).sqrt();
            if d <= 20.0 {
                m.set(y, x, 0, 255);
            }
        }
    }
    m
}

/// A tall image, voted in several bands of rows; imgproc_feature.py "hough_circles",
/// "tall_*".
#[test]
fn hough_circles_tall_image_matches_opencv() {
    let img = circles_tall_u8();
    use ocv_hough_circles::*;
    assert_eq!(fnv1a32(&img.data), SRC_TALL_FNV1A32, "source image");
    assert_circles(
        "tall_dp1_md20_p100_p15_r8_20",
        hough_circles(&img, 1.0, 20.0, 100.0, 15.0, 8, 20),
        &TALL_DP1_MD20_P100_P15_R8_20,
    );
    assert_circles(
        "tall_dp1_md20_p100_p5_r0_0",
        hough_circles(&img, 1.0, 20.0, 100.0, 5.0, 0, 0),
        &TALL_DP1_MD20_P100_P5_R0_0,
    );
}

/// With dp 2048 every voting step rounds to 0 (sx = sy = 0): each edge point gives all its
/// votes to one accumulator cell, which purecv adds at once. imgproc_feature.py
/// "hough_circles", "corner_*".
#[test]
fn hough_circles_zero_voting_steps_match_opencv() {
    let img = circles_corner_disc_u8();
    use ocv_hough_circles::*;
    assert_eq!(fnv1a32(&img.data), SRC_CORNER_FNV1A32, "source image");
    assert_circles(
        "corner_dp2048_md10_p100_p10_r0_0",
        hough_circles(&img, 2048.0, 10.0, 100.0, 10.0, 0, 0),
        &CORNER_DP2048_MD10_P100_P10_R0_0,
    );
    assert_circles(
        "corner_dp2048_md10_p100_p10_r0_m1",
        hough_circles(&img, 2048.0, 10.0, 100.0, 10.0, 0, -1),
        &CORNER_DP2048_MD10_P100_P10_R0_M1,
    );
}

/// An image without edges has no circle (imgproc_feature.py "hough_circles",
/// "flat_dp1_md10_p100_p10").
#[test]
fn hough_circles_flat_image_finds_nothing() {
    let img = Matrix::from_vec(30, 40, 1, vec![128u8; 1200]);
    assert_circles(
        "flat_dp1_md10_p100_p10",
        hough_circles(&img, 1.0, 10.0, 100.0, 10.0, 0, 0),
        &ocv_hough_circles::FLAT_DP1_MD10_P100_P10,
    );
}

/// `imgproc_hough_circles_args.py`: OpenCV asserts a non-empty 8-bit single-channel image
/// (StsAssert); a NaN dp gives the accumulator a negative size (StsAssert); a number of radius
/// bins that overflows `int` fails to allocate ("bad array new length"). purecv returns
/// `InvalidInput` for these, and for an image whose data is shorter than its size.
#[test]
fn hough_circles_rejects_what_opencv_rejects() {
    let invalid =
        |r: Result<Vec<[f32; 3]>, PureCvError>| matches!(r, Err(PureCvError::InvalidInput(_)));
    let hc = |img: &Matrix<u8>| hough_circles(img, 1.0, 10.0, 100.0, 10.0, 0, 0);
    for (rows, cols, what) in [
        (0, 0, "empty_0x0"),
        (0, 5, "empty_0x5"),
        (5, 0, "empty_5x0"),
    ] {
        assert!(invalid(hc(&Matrix::<u8>::new(rows, cols, 1))), "{what}");
    }
    assert!(invalid(hc(&Matrix::<u8>::new(40, 40, 3))), "three_channels");
    let img = ring();
    assert!(
        invalid(hough_circles(&img, f64::NAN, 10.0, 100.0, 10.0, 0, 0)),
        "dp_nan"
    );
    for (r1, what) in [
        (300_000_000, "max_radius_3e8"),
        (i32::MAX, "max_radius_int_max"),
    ] {
        assert!(
            invalid(hough_circles(&img, 1.0, 10.0, 100.0, 10.0, 5, r1)),
            "{what}"
        );
    }
    let mut short = ring();
    short.data.truncate(1000);
    assert!(invalid(hc(&short)), "short data");
}

/// OpenCV sums per-thread accumulators and sorts the centres and the circles with total
/// orders; its output is the same with one thread (imgproc_feature.py "hough_circles",
/// "single_thread_differs" is empty), and so is purecv's: on the 448-row image it votes in 1,
/// 2, 4 and 7 bands of rows ("tall_dp1_md20_p100_p5_r0_0").
#[cfg(feature = "parallel")]
#[test]
fn hough_circles_does_not_depend_on_the_number_of_threads() {
    let img = circles_tall_u8();
    let run = |threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| hough_circles(&img, 1.0, 20.0, 100.0, 5.0, 0, 0).unwrap())
    };
    for threads in [1, 2, 4, 7] {
        assert_circles(
            &format!("{threads} threads"),
            Ok(run(threads)),
            &ocv_hough_circles::TALL_DP1_MD20_P100_P5_R0_0,
        );
    }
}

/// OpenCV's HoughLines outputs (`imgproc_feature.py`, "hough_lines"), on the generic path; the
/// dispatched path gives the same ("dispatched_path_differs" is empty).
#[allow(clippy::approx_constant)]
mod ocv_hough_lines {
    pub const SRC_WIDE_FNV1A32: u32 = 705_513_678;
    #[rustfmt::skip]
    pub const MIN_EQ_MAX_0_5_T1: [[f32; 2]; 6] = [[16.0, 0.5], [14.0, 0.5], [18.0, 0.5], [9.0, 0.5], [12.0, 0.5], [3.0, 0.5]];
    #[rustfmt::skip]
    pub const MIN_M0_5_MAX_1_T10: [[f32; 2]; 3] = [[14.0, -0.011307806], [13.0, -0.08112097], [15.0, 0.07595867]];
    #[rustfmt::skip]
    pub const MIN_0_MAX_4_T10: [[f32; 2]; 12] = [[0.0, 2.338741], [0.0, 2.3736477], [14.0, 0.0], [5.0, 1.553343], [-14.0, 3.1241393], [4.0, 1.6406095], [1.0, 2.3038347], [-1.0, 2.4085543], [-13.0, 3.0717795], [15.0, 0.06981317], [6.0, 1.5009831], [-15.0, 3.2114058]];
    #[rustfmt::skip]
    pub const MIN_M2_MAX_M0_5_T10: [[f32; 2]; 6] = [[-5.0, -1.581121], [0.0, -0.79572284], [-4.0, -1.4938545], [1.0, -0.7259097], [-6.0, -1.6509342], [-1.0, -0.83062947]];
    #[rustfmt::skip]
    pub const THETA_PI4_T0: [[f32; 2]; 17] = [[14.0, 0.0], [5.0, 1.5707964], [0.0, 2.3561945], [11.0, 0.7853982], [16.0, 0.7853982], [13.0, 0.7853982], [-8.0, 2.3561945], [-4.0, 2.3561945], [4.0, 0.7853982], [6.0, 0.7853982], [8.0, 0.7853982], [21.0, 0.7853982], [23.0, 0.7853982], [-6.0, 2.3561945], [0.0, 0.0], [-10.0, 2.3561945], [27.0, 0.7853982]];
    #[rustfmt::skip]
    pub const THETA_PI4_TM5: [[f32; 2]; 17] = [[14.0, 0.0], [5.0, 1.5707964], [0.0, 2.3561945], [11.0, 0.7853982], [16.0, 0.7853982], [13.0, 0.7853982], [-8.0, 2.3561945], [-4.0, 2.3561945], [4.0, 0.7853982], [6.0, 0.7853982], [8.0, 0.7853982], [21.0, 0.7853982], [23.0, 0.7853982], [-6.0, 2.3561945], [0.0, 0.0], [-10.0, 2.3561945], [27.0, 0.7853982]];
    #[rustfmt::skip]
    pub const THETA_PI8_T10: [[f32; 2]; 3] = [[14.0, 0.0], [5.0, 1.5707964], [0.0, 2.3561945]];
    #[rustfmt::skip]
    pub const THETA_PI4_6_T5: [[f32; 2]; 5] = [[14.0, 0.0], [7.0, 1.3659098], [3.0, 2.0488648], [-8.0, 2.7318196], [-6.0, 2.7318196]];
    #[rustfmt::skip]
    pub const THETA_PI8_T10_MIN_0_3_MAX_0_3_PI: [[f32; 2]; 2] = [[6.0, 1.4780972], [-13.0, 3.0488937]];
    #[rustfmt::skip]
    pub const RHO0_5_THETA_PI180_T15: [[f32; 2]; 3] = [[13.75, 0.0], [4.75, 1.5707964], [-0.25, 2.3561945]];
    #[rustfmt::skip]
    pub const WIDE_RHO2_THETA0_ONLY_T5: [[f32; 2]; 16] = [[3.0, 0.0], [7.0, 0.0], [19.0, 0.0], [11.0, 0.0], [15.0, 0.0], [23.0, 0.0], [27.0, 0.0], [35.0, 0.0], [39.0, 0.0], [43.0, 0.0], [31.0, 0.0], [47.0, 0.0], [-1.0, 0.0], [51.0, 0.0], [55.0, 0.0], [59.0, 0.0]];
    #[rustfmt::skip]
    pub const WIDE_RHO1_THETA_PI180_T30: [[f32; 2]; 13] = [[10.0, 1.5707964], [31.0, 1.5707964], [3.0, 0.0], [9.0, 0.0], [21.0, 0.0], [0.0, 2.3561945], [11.0, 1.553343], [32.0, 1.553343], [9.0, 1.5882496], [30.0, 1.5882496], [-1.0, 2.3736477], [4.0, 0.034906585], [1.0, 2.338741]];
    #[rustfmt::skip]
    pub const WIDE_RHO2_THETA_PI90_T20: [[f32; 2]; 35] = [[9.0, 1.5707964], [29.0, 1.5707964], [31.0, 1.5358897], [3.0, 0.0], [7.0, 0.0], [19.0, 0.0], [-21.0, 3.106686], [-9.0, 3.106686], [-3.0, 3.106686], [21.0, 0.034906585], [-1.0, 2.338741], [9.0, 0.034906585], [11.0, 1.5358897], [7.0, 1.6057029], [-3.0, 2.4085543], [1.0, 2.3038347], [33.0, 1.5009831], [27.0, 1.6406095], [3.0, 2.268928], [9.0, 0.17453292], [35.0, 1.4660766], [-3.0, 2.9670596], [25.0, 1.6755161], [-5.0, 2.443461], [-1.0, 3.0368729], [-7.0, 3.0368729], [11.0, 0.20943952], [23.0, 1.7104226], [-3.0, 2.7227137], [5.0, 2.024582], [5.0, 2.0943952], [3.0, 2.1642082], [13.0, 0.27925268], [7.0, 1.9547688], [-3.0, 2.86234]];
}

/// OpenCV's HoughLinesP outputs (`imgproc_feature.py`, "hough_lines_p", from
/// `hough_lines_p_cases`), on the generic path; the dispatched path gives the same.
mod ocv_hough_lines_p {
    #[rustfmt::skip]
    pub const UB_STRIP_RHO70_THETA3_T1: [[i32; 4]; 30] = [[8, 2, 8, 2], [30, 9, 30, 0], [15, 2, 15, 2], [7, 2, 7, 1], [35, 2, 35, 2], [23, 2, 23, 2], [19, 7, 19, 7], [33, 2, 33, 2], [11, 3, 11, 2], [10, 2, 10, 2], [15, 5, 15, 5], [32, 2, 32, 2], [36, 2, 36, 2], [28, 2, 28, 2], [22, 2, 22, 2], [16, 2, 16, 2], [3, 2, 3, 2], [13, 2, 13, 2], [20, 2, 20, 2], [26, 2, 26, 2], [21, 8, 21, 8], [5, 0, 5, 0], [21, 2, 21, 2], [17, 6, 17, 6], [5, 2, 5, 2], [23, 9, 23, 9], [9, 2, 9, 2], [17, 2, 17, 2], [29, 2, 29, 2], [18, 2, 18, 2]];
    pub const SRC_SEG_FNV1A32: u32 = 3_908_428_453;
    pub const SRC_DENSE_FNV1A32: u32 = 1_663_266_309;
    pub const SRC_STRIP_FNV1A32: u32 = 1_344_031_041;
    #[rustfmt::skip]
    pub const T5_LEN0_GAP0: [[i32; 4]; 7] = [[14, 19, 14, 0], [15, 15, 19, 19], [0, 0, 7, 7], [7, 5, 13, 5], [4, 5, 4, 5], [2, 5, 2, 5], [10, 10, 13, 13]];
    #[rustfmt::skip]
    pub const RHO100_T1_LEN0_GAP0: [[i32; 4]; 17] = [[9, 9, 9, 9], [10, 5, 10, 5], [14, 19, 14, 0], [9, 5, 9, 5], [16, 5, 16, 5], [19, 5, 19, 5], [13, 5, 13, 5], [18, 18, 18, 18], [15, 15, 15, 15], [16, 16, 16, 16], [18, 5, 18, 5], [4, 5, 4, 4], [17, 5, 17, 5], [12, 12, 12, 12], [8, 5, 8, 5], [0, 5, 0, 5], [17, 17, 17, 17]];
    #[rustfmt::skip]
    pub const STRIP_RHO50_THETA_PI20_T1: [[i32; 4]; 35] = [[8, 2, 8, 2], [30, 9, 30, 0], [13, 4, 13, 4], [4, 2, 4, 2], [6, 2, 6, 2], [34, 2, 34, 2], [12, 2, 12, 2], [24, 2, 24, 2], [25, 2, 25, 2], [19, 2, 19, 2], [15, 2, 15, 2], [7, 2, 7, 1], [35, 2, 35, 2], [23, 2, 23, 2], [19, 7, 19, 7], [33, 2, 33, 2], [11, 3, 11, 2], [10, 2, 10, 2], [15, 5, 15, 5], [36, 2, 36, 2], [22, 2, 22, 2], [16, 2, 16, 2], [3, 2, 3, 2], [13, 2, 13, 2], [20, 2, 20, 2], [26, 2, 26, 2], [21, 8, 21, 8], [5, 0, 5, 0], [21, 2, 21, 2], [17, 6, 17, 6], [5, 2, 5, 2], [23, 9, 23, 9], [9, 2, 9, 2], [17, 2, 17, 2], [18, 2, 18, 2]];
    #[rustfmt::skip]
    pub const THETA_PI_2_5_T3_LEN3_GAP1: [[i32; 4]; 2] = [[14, 19, 14, 0], [6, 6, 10, 5]];
    #[rustfmt::skip]
    pub const THETA_7_T5_LEN0_GAP0: [[i32; 4]; 1] = [[14, 19, 14, 0]];
    #[rustfmt::skip]
    pub const T0: [[i32; 4]; 4] = [[14, 6, 14, 0], [6, 6, 13, 5], [14, 18, 14, 10], [7, 7, 17, 17]];
    #[rustfmt::skip]
    pub const TM5: [[i32; 4]; 4] = [[14, 6, 14, 0], [6, 6, 13, 5], [14, 18, 14, 10], [7, 7, 17, 17]];
    #[rustfmt::skip]
    pub const T_INT_MIN: [[i32; 4]; 1] = [[14, 19, 14, 0]];
    #[rustfmt::skip]
    pub const LEN_M3: [[i32; 4]; 4] = [[14, 13, 14, 13], [0, 0, 16, 16], [14, 19, 14, 0], [0, 5, 19, 5]];
    #[rustfmt::skip]
    pub const LEN_NAN: [[i32; 4]; 4] = [[14, 13, 14, 13], [0, 0, 16, 16], [14, 19, 14, 0], [0, 5, 19, 5]];
    #[rustfmt::skip]
    pub const LEN_1E10: [[i32; 4]; 4] = [[14, 13, 14, 13], [0, 0, 16, 16], [14, 19, 14, 0], [0, 5, 19, 5]];
    #[rustfmt::skip]
    pub const GAP_M3: [[i32; 4]; 3] = [[0, 0, 16, 16], [14, 12, 14, 0], [6, 5, 13, 5]];
    #[rustfmt::skip]
    pub const GAP_NAN: [[i32; 4]; 3] = [[0, 0, 16, 16], [14, 12, 14, 0], [6, 5, 13, 5]];
    #[rustfmt::skip]
    pub const GAP_1E10: [[i32; 4]; 3] = [[0, 0, 16, 16], [14, 12, 14, 0], [6, 5, 13, 5]];
    #[rustfmt::skip]
    pub const SEG_T5_LEN2_5_GAP3_5: [[i32; 4]; 21] = [[8, 47, 17, 2], [34, 6, 40, 8], [50, 44, 50, 3], [23, 17, 33, 7], [4, 9, 9, 13], [13, 8, 17, 8], [33, 8, 36, 8], [28, 5, 29, 8], [35, 28, 38, 13], [4, 8, 9, 8], [6, 28, 8, 18], [19, 21, 22, 18], [39, 37, 46, 2], [20, 45, 27, 10], [57, 34, 61, 14], [26, 44, 34, 4], [14, 46, 18, 26], [21, 11, 27, 8], [13, 27, 15, 25], [23, 8, 25, 8], [46, 31, 49, 16]];
    #[rustfmt::skip]
    pub const SEG_T5_LEN3_5_GAP2_5: [[i32; 4]; 8] = [[50, 19, 50, 3], [12, 27, 24, 16], [23, 8, 38, 8], [50, 35, 50, 44], [50, 31, 50, 23], [4, 8, 9, 8], [28, 12, 35, 5], [52, 30, 57, 30]];
    #[rustfmt::skip]
    pub const SEG_T8_LEN3_GAP2: [[i32; 4]; 7] = [[4, 8, 19, 8], [50, 19, 50, 3], [10, 30, 24, 16], [31, 9, 36, 8], [49, 45, 50, 25], [52, 30, 58, 30], [27, 10, 33, 9]];
    #[rustfmt::skip]
    pub const DENSE_T15_LEN10_GAP4: [[i32; 4]; 31] = [[100, 95, 100, 0], [37, 91, 82, 1], [1, 5, 126, 89], [24, 95, 71, 1], [91, 60, 121, 0], [18, 63, 49, 1], [79, 95, 115, 23], [33, 44, 55, 0], [39, 76, 77, 0], [46, 95, 88, 11], [16, 56, 44, 0], [19, 94, 63, 6], [41, 94, 79, 18], [0, 77, 28, 21], [90, 95, 116, 43], [101, 62, 127, 10], [52, 94, 95, 8], [63, 94, 110, 0], [13, 95, 52, 17], [86, 59, 115, 1], [0, 66, 33, 0], [98, 90, 127, 32], [101, 95, 127, 43], [57, 95, 93, 23], [1, 53, 27, 1], [0, 44, 22, 0], [8, 94, 32, 46], [107, 94, 127, 54], [2, 95, 15, 69], [0, 33, 16, 1], [3, 82, 15, 58]];
    #[rustfmt::skip]
    pub const DENSE_RHO2_THETA_PI90_T12_LEN8_GAP2: [[i32; 4]; 45] = [[100, 95, 100, 0], [19, 17, 127, 89], [61, 76, 99, 0], [42, 81, 82, 1], [2, 95, 42, 15], [53, 37, 71, 1], [51, 85, 91, 5], [101, 40, 121, 0], [9, 59, 38, 1], [8, 50, 22, 22], [101, 18, 110, 0], [28, 65, 60, 1], [31, 48, 45, 20], [20, 81, 26, 69], [45, 64, 77, 0], [29, 30, 41, 6], [73, 63, 87, 35], [43, 90, 83, 10], [0, 44, 14, 16], [62, 8, 66, 0], [79, 95, 93, 67], [0, 55, 18, 19], [101, 51, 126, 1], [101, 62, 127, 10], [20, 92, 47, 38], [0, 33, 4, 25], [101, 29, 115, 1], [103, 91, 127, 43], [112, 62, 123, 40], [73, 85, 84, 63], [0, 88, 8, 72], [14, 82, 22, 66], [65, 90, 80, 60], [27, 89, 35, 73], [107, 94, 127, 54], [0, 5, 16, 15], [101, 73, 108, 59], [90, 84, 94, 76], [112, 95, 117, 85], [10, 68, 15, 58], [109, 57, 123, 29], [24, 62, 30, 50], [0, 22, 11, 0], [55, 88, 60, 78], [83, 54, 87, 46]];
}

/// OpenCV's HoughCircles outputs (`imgproc_feature.py`, "hough_circles"), on the generic path;
/// the dispatched path and one thread give the same ("dispatched_path_differs" and
/// "single_thread_differs" are empty).
mod ocv_hough_circles {
    #[rustfmt::skip]
    pub const GRADIENT_DP2_MD10_P100_P10_R5_15: [[f32; 3]; 1] = [[21.0, 19.0, 8.2]];
    #[rustfmt::skip]
    pub const RING_DP0_5_MD10_P100_P10_R5_15: [[f32; 3]; 1] = [[19.5, 18.5, 8.0]];
    #[rustfmt::skip]
    pub const RING_DP1_MD10_P100_P10_R5_M1: [[f32; 3]; 1] = [[19.5, 18.5, 0.0]];
    #[rustfmt::skip]
    pub const RING_DP1_MD10_P100_P10_R8_5: [[f32; 3]; 1] = [[19.5, 18.5, 9.4]];
    #[rustfmt::skip]
    pub const RING_DP1_MD10_P100_5_P10_R5_15: [[f32; 3]; 1] = [[19.5, 18.5, 8.0]];
    #[rustfmt::skip]
    pub const RING_PARAM1_NAN: [[f32; 3]; 1] = [[19.5, 18.5, 8.0]];
    #[rustfmt::skip]
    pub const RING_PARAM1_1E10: [[f32; 3]; 1] = [[19.5, 18.5, 8.0]];
    #[rustfmt::skip]
    pub const RING_PARAM2_NAN: [[f32; 3]; 12] = [[19.5, 18.5, 8.0], [13.5, 35.5, 10.2], [26.5, 35.5, 10.2], [36.5, 12.5, 10.2], [36.5, 25.5, 10.2], [7.5, 17.5, 4.6], [18.5, 6.5, 4.6], [1.5, 39.5, 20.2], [1.5, 2.5, 19.9], [36.5, 37.5, 19.9], [38.5, 2.5, 19.9], [1.5, 27.5, 10.3]];
    #[rustfmt::skip]
    pub const RING_PARAM2_3E9: [[f32; 3]; 12] = [[19.5, 18.5, 8.0], [13.5, 35.5, 10.2], [26.5, 35.5, 10.2], [36.5, 12.5, 10.2], [36.5, 25.5, 10.2], [7.5, 17.5, 4.6], [18.5, 6.5, 4.6], [1.5, 39.5, 20.2], [1.5, 2.5, 19.9], [36.5, 37.5, 19.9], [38.5, 2.5, 19.9], [1.5, 27.5, 10.3]];
    #[rustfmt::skip]
    pub const RING_MIN_DIST_NAN: [[f32; 3]; 4] = [[19.5, 18.5, 8.0], [17.5, 18.5, 9.6], [19.5, 16.5, 9.6], [21.5, 20.5, 6.9]];
    #[rustfmt::skip]
    pub const RING_MIN_DIST_INF: [[f32; 3]; 1] = [[19.5, 18.5, 8.0]];
    #[rustfmt::skip]
    pub const RING_DP_INF: [[f32; 3]; 0] = [];
    #[rustfmt::skip]
    pub const RING_DP1_MD10_P100_P10_R5_1000000: [[f32; 3]; 1] = [[19.5, 18.5, 8.0]];
    #[rustfmt::skip]
    pub const RINGS_DP1_MD20_P100_P20_R5_30: [[f32; 3]; 4] = [[97.5, 70.5, 13.0], [85.5, 35.5, 18.0], [38.5, 68.5, 15.2], [28.5, 30.5, 12.1]];
    #[rustfmt::skip]
    pub const RINGS_DP1_MD20_P100_P22_5_R5_30: [[f32; 3]; 3] = [[97.5, 70.5, 13.0], [85.5, 35.5, 18.0], [28.5, 30.5, 12.1]];
    #[rustfmt::skip]
    pub const RINGS_DP1_MD3_P100_P12_R5_30: [[f32; 3]; 29] = [[97.5, 70.5, 13.0], [85.5, 35.5, 18.0], [38.5, 68.5, 15.2], [82.5, 33.5, 19.4], [85.5, 32.5, 18.8], [83.5, 40.5, 26.3], [87.5, 39.5, 23.4], [28.5, 30.5, 12.1], [95.5, 73.5, 9.4], [89.5, 32.5, 25.8], [96.5, 67.5, 11.0], [41.5, 68.5, 15.4], [42.5, 64.5, 12.2], [93.5, 70.5, 9.1], [79.5, 40.5, 26.1], [80.5, 37.5, 16.6], [36.5, 65.5, 12.2], [100.5, 66.5, 11.1], [82.5, 30.5, 16.9], [42.5, 71.5, 12.2], [103.5, 67.5, 9.6], [101.5, 72.5, 10.5], [31.5, 30.5, 9.6], [37.5, 71.5, 12.2], [32.5, 26.5, 9.6], [26.5, 27.5, 9.1], [95.5, 64.5, 8.0], [102.5, 75.5, 7.8], [92.5, 67.5, 7.3]];
    #[rustfmt::skip]
    pub const RINGS_DP1_5_MD20_P100_P15_R0_0: [[f32; 3]; 13] = [[84.75, 35.25, 18.599998], [39.75, 66.75, 15.150001], [60.75, 44.25, 44.699997], [99.75, 69.75, 11.25], [65.25, 66.75, 37.949997], [83.25, 87.75, 34.199997], [30.75, 30.75, 13.799999], [60.75, 89.25, 42.75], [117.75, 30.75, 53.699997], [65.25, 11.25, 50.100002], [102.75, 2.25, 54.449997], [2.25, 33.75, 37.800003], [39.75, 12.75, 29.849998]];
    #[rustfmt::skip]
    pub const RINGS_DP2_MD20_P100_P10_R5_M1: [[f32; 3]; 20] = [[99.0, 69.0, 0.0], [85.0, 35.0, 0.0], [31.0, 31.0, 0.0], [41.0, 69.0, 0.0], [61.0, 89.0, 0.0], [117.0, 31.0, 0.0], [69.0, 9.0, 0.0], [57.0, 31.0, 0.0], [83.0, 83.0, 0.0], [119.0, 73.0, 0.0], [41.0, 11.0, 0.0], [67.0, 53.0, 0.0], [97.0, 9.0, 0.0], [11.0, 71.0, 0.0], [31.0, 89.0, 0.0], [5.0, 31.0, 0.0], [7.0, 5.0, 0.0], [117.0, 51.0, 0.0], [19.0, 49.0, 0.0], [103.0, 89.0, 0.0]];
    #[rustfmt::skip]
    pub const RINGS_DP1_3_MD15_P80_P8_R4_40: [[f32; 3]; 17] = [[86.45, 34.449997, 19.99], [38.35, 68.25, 14.4], [98.149994, 70.85, 13.49], [73.45, 50.05, 37.8], [30.55, 30.55, 13.62], [65.649994, 65.649994, 39.23], [74.75, 82.549995, 30.519999], [39.649998, 12.349999, 30.26], [82.549995, 69.549995, 17.130001], [50.05, 50.05, 21.55], [104.649994, 56.55, 11.28], [25.349998, 50.05, 10.24], [117.649994, 30.55, 39.23], [52.649998, 30.55, 12.19], [87.75, 90.35, 12.709999], [90.35, 51.35, 6.47], [69.549995, 34.449997, 6.47]];
    #[rustfmt::skip]
    pub const DISC_DP1_MD10_P100_P10_R0_0: [[f32; 3]; 1] = [[32.5, 30.5, 14.7]];
    #[rustfmt::skip]
    pub const DISC_DP1_MD10_P100_P10_R5_30: [[f32; 3]; 1] = [[32.5, 30.5, 14.7]];
    #[rustfmt::skip]
    pub const NOISY_DP1_MD20_P100_P10_5_R5_30: [[f32; 3]; 11] = [[49.5, 32.5, 17.2], [27.5, 28.5, 21.6], [71.5, 37.5, 23.6], [19.5, 47.5, 19.1], [51.5, 64.5, 14.7], [69.5, 15.5, 9.6], [15.5, 12.5, 7.4], [94.5, 29.5, 16.0], [4.5, 32.5, 14.1], [46.5, 7.5, 9.1], [74.5, 58.5, 7.1]];
    #[rustfmt::skip]
    pub const NOISY_DP1_MD20_P100_P11_5_R5_30: [[f32; 3]; 8] = [[49.5, 32.5, 17.2], [19.5, 16.5, 24.4], [71.5, 37.5, 23.6], [22.5, 45.5, 20.2], [56.5, 53.5, 18.3], [67.5, 16.5, 7.4], [87.5, 22.5, 9.4], [43.5, 9.5, 7.0]];
    #[rustfmt::skip]
    pub const NOISY_DP2_MD20_P100_P8_R5_30: [[f32; 3]; 13] = [[49.0, 33.0, 17.8], [31.0, 45.0, 20.0], [27.0, 25.0, 20.0], [69.0, 31.0, 26.6], [57.0, 55.0, 20.0], [25.0, 67.0, 24.4], [91.0, 25.0, 19.6], [81.0, 57.0, 15.2], [21.0, 5.0, 15.2], [5.0, 47.0, 15.2], [51.0, 3.0, 13.2], [73.0, 7.0, 6.2], [3.0, 23.0, 11.0]];
    #[rustfmt::skip]
    pub const NOISY_DP1_MD5_P60_P5_R0_0: [[f32; 3]; 151] = [[18.5, 15.5, 12.2], [64.5, 30.5, 11.8], [60.5, 26.5, 12.2], [30.5, 56.5, 12.7], [29.5, 26.5, 12.5], [61.5, 56.5, 11.8], [48.5, 16.5, 11.5], [81.5, 45.5, 11.5], [16.5, 31.5, 9.6], [47.5, 31.5, 9.6], [78.5, 9.5, 9.6], [15.5, 48.5, 9.6], [52.5, 46.5, 9.6], [26.5, 49.5, 6.9], [87.5, 43.5, 7.4], [15.5, 43.5, 6.0], [42.5, 33.5, 7.1], [10.5, 5.5, 4.6], [52.5, 69.5, 8.7], [36.5, 8.5, 7.1], [45.5, 45.5, 4.6], [9.5, 37.5, 3.8], [14.5, 61.5, 3.8], [64.5, 11.5, 3.8], [71.5, 6.5, 3.8], [76.5, 61.5, 3.8], [80.5, 15.5, 6.5], [10.5, 43.5, 4.6], [37.5, 27.5, 4.6], [15.5, 10.5, 4.6], [75.5, 43.5, 4.6], [90.5, 11.5, 5.2], [65.5, 60.5, 4.6], [90.5, 27.5, 4.6], [90.5, 58.5, 4.6], [32.5, 19.5, 4.2], [82.5, 4.5, 4.2], [5.5, 17.5, 3.8], [5.5, 48.5, 3.8], [42.5, 24.5, 3.8], [51.5, 64.5, 3.8], [38.5, 37.5, 3.3], [39.5, 44.5, 3.3], [45.5, 61.5, 3.3], [71.5, 13.5, 3.3], [76.5, 30.5, 3.3], [22.5, 45.5, 4.6], [2.5, 11.5, 3.8], [2.5, 42.5, 3.8], [71.5, 37.5, 3.8], [43.5, 19.5, 3.3], [47.5, 36.5, 3.3], [8.5, 67.5, 4.2], [39.5, 67.5, 4.2], [70.5, 67.5, 4.2], [14.5, 56.5, 3.8], [19.5, 61.5, 3.8], [33.5, 65.5, 3.8], [40.5, 12.5, 3.8], [64.5, 65.5, 3.8], [76.5, 25.5, 3.8], [76.5, 56.5, 3.8], [9.5, 12.5, 3.3], [15.5, 37.5, 3.3], [19.5, 25.5, 3.3], [19.5, 56.5, 3.3], [28.5, 9.5, 3.3], [52.5, 23.5, 3.3], [57.5, 45.5, 3.3], [60.5, 50.5, 3.3], [62.5, 16.5, 3.3], [64.5, 47.5, 3.3], [81.5, 32.5, 3.3], [81.5, 63.5, 3.3], [90.5, 16.5, 3.3], [70.5, 43.5, 2.4], [46.5, 53.5, 3.8], [23.5, 13.5, 3.3], [24.5, 27.5, 3.3], [24.5, 58.5, 3.3], [27.5, 42.5, 3.3], [55.5, 58.5, 3.3], [63.5, 35.5, 3.3], [69.5, 29.5, 3.3], [5.5, 33.5, 2.0], [49.5, 57.5, 2.0], [68.5, 23.5, 3.3], [1.5, 5.5, 2.4], [1.5, 36.5, 2.4], [10.5, 49.5, 2.4], [21.5, 7.5, 2.4], [52.5, 7.5, 2.4], [72.5, 49.5, 2.4], [5.5, 2.5, 2.0], [31.5, 13.5, 2.0], [36.5, 2.5, 2.0], [38.5, 17.5, 2.0], [67.5, 2.5, 2.0], [25.5, 36.5, 2.4], [30.5, 35.5, 2.4], [31.5, 51.5, 2.4], [40.5, 58.5, 2.4], [71.5, 58.5, 2.4], [74.5, 19.5, 2.4], [4.5, 57.5, 2.0], [10.5, 18.5, 2.0], [34.5, 44.5, 2.0], [52.5, 38.5, 2.0], [55.5, 32.5, 2.0], [61.5, 21.5, 2.0], [66.5, 52.5, 2.0], [83.5, 38.5, 2.0], [92.5, 6.5, 2.0], [92.5, 37.5, 2.0], [51.5, 12.5, 3.0], [6.5, 23.5, 2.0], [9.5, 27.5, 2.0], [20.5, 66.5, 2.0], [26.5, 65.5, 2.0], [27.5, 17.5, 2.0], [34.5, 31.5, 2.0], [36.5, 22.5, 2.0], [37.5, 54.5, 2.0], [42.5, 2.5, 2.0], [54.5, 51.5, 2.0], [61.5, 6.5, 2.0], [82.5, 24.5, 2.0], [82.5, 55.5, 2.0], [85.5, 28.5, 2.0], [86.5, 64.5, 2.0], [87.5, 33.5, 2.0], [89.5, 48.5, 2.0], [92.5, 64.5, 2.0], [2.5, 65.5, 2.4], [57.5, 14.5, 2.4], [8.5, 60.5, 2.0], [9.5, 55.5, 2.0], [23.5, 20.5, 2.0], [29.5, 1.5, 2.0], [32.5, 5.5, 2.0], [46.5, 67.5, 2.0], [51.5, 28.5, 2.0], [57.5, 3.5, 2.0], [77.5, 36.5, 2.0], [85.5, 20.5, 2.0], [85.5, 51.5, 2.0], [87.5, 2.5, 2.0], [47.5, 25.5, 1.6], [76.5, 4.5, 1.6], [93.5, 21.5, 2.4], [45.5, 11.5, 1.6]];
    #[rustfmt::skip]
    pub const NOISY_DP1_MD5_P60_P5_R0_M1: [[f32; 3]; 178] = [[39.5, 36.5, 0.0], [17.5, 14.5, 0.0], [32.5, 29.5, 0.0], [70.5, 36.5, 0.0], [39.5, 5.5, 0.0], [61.5, 58.5, 0.0], [25.5, 22.5, 0.0], [48.5, 14.5, 0.0], [54.5, 51.5, 0.0], [68.5, 65.5, 0.0], [8.5, 5.5, 0.0], [46.5, 43.5, 0.0], [70.5, 5.5, 0.0], [65.5, 31.5, 0.0], [13.5, 10.5, 0.0], [8.5, 36.5, 0.0], [44.5, 10.5, 0.0], [54.5, 20.5, 0.0], [77.5, 43.5, 0.0], [85.5, 51.5, 0.0], [39.5, 67.5, 0.0], [61.5, 27.5, 0.0], [92.5, 58.5, 0.0], [31.5, 59.5, 0.0], [49.5, 26.5, 0.0], [3.5, 31.5, 0.0], [25.5, 53.5, 0.0], [72.5, 69.5, 0.0], [15.5, 43.5, 0.0], [75.5, 10.5, 0.0], [50.5, 47.5, 0.0], [56.5, 33.5, 0.0], [21.5, 18.5, 0.0], [51.5, 35.5, 0.0], [29.5, 46.5, 0.0], [55.5, 26.5, 0.0], [44.5, 31.5, 0.0], [80.5, 15.5, 0.0], [85.5, 20.5, 0.0], [46.5, 22.5, 0.0], [80.5, 26.5, 0.0], [94.5, 29.5, 0.0], [20.5, 33.5, 0.0], [58.5, 39.5, 0.0], [34.5, 41.5, 0.0], [19.5, 47.5, 0.0], [4.5, 1.5, 0.0], [40.5, 23.5, 0.0], [63.5, 50.5, 0.0], [35.5, 63.5, 0.0], [8.5, 67.5, 0.0], [44.5, 37.5, 0.0], [81.5, 47.5, 0.0], [12.5, 63.5, 0.0], [26.5, 63.5, 0.0], [67.5, 17.5, 0.0], [41.5, 18.5, 0.0], [83.5, 38.5, 0.0], [57.5, 63.5, 0.0], [38.5, 14.5, 0.0], [58.5, 17.5, 0.0], [90.5, 25.5, 0.0], [65.5, 41.5, 0.0], [25.5, 43.5, 0.0], [74.5, 50.5, 0.0], [45.5, 56.5, 0.0], [71.5, 23.5, 0.0], [37.5, 30.5, 0.0], [26.5, 32.5, 0.0], [27.5, 37.5, 0.0], [38.5, 48.5, 0.0], [69.5, 48.5, 0.0], [54.5, 56.5, 0.0], [35.5, 1.5, 0.0], [49.5, 2.5, 0.0], [53.5, 9.5, 0.0], [65.5, 10.5, 0.0], [74.5, 19.5, 0.0], [12.5, 32.5, 0.0], [71.5, 56.5, 0.0], [76.5, 56.5, 0.0], [82.5, 4.5, 0.0], [58.5, 6.5, 0.0], [34.5, 10.5, 0.0], [23.5, 11.5, 0.0], [32.5, 22.5, 0.0], [66.5, 23.5, 0.0], [32.5, 53.5, 0.0], [16.5, 59.5, 0.0], [7.5, 18.5, 0.0], [84.5, 29.5, 0.0], [1.5, 36.5, 0.0], [15.5, 37.5, 0.0], [21.5, 38.5, 0.0], [75.5, 38.5, 0.0], [90.5, 42.5, 0.0], [53.5, 43.5, 0.0], [60.5, 46.5, 0.0], [20.5, 55.5, 0.0], [50.5, 59.5, 0.0], [63.5, 63.5, 0.0], [20.5, 66.5, 0.0], [18.5, 2.5, 0.0], [89.5, 6.5, 0.0], [54.5, 14.5, 0.0], [15.5, 22.5, 0.0], [32.5, 36.5, 0.0], [89.5, 37.5, 0.0], [39.5, 41.5, 0.0], [12.5, 50.5, 0.0], [43.5, 50.5, 0.0], [43.5, 63.5, 0.0], [30.5, 4.5, 0.0], [7.5, 11.5, 0.0], [33.5, 15.5, 0.0], [80.5, 20.5, 0.0], [75.5, 31.5, 0.0], [62.5, 36.5, 0.0], [10.5, 41.5, 0.0], [70.5, 41.5, 0.0], [84.5, 43.5, 0.0], [5.5, 46.5, 0.0], [9.5, 55.5, 0.0], [48.5, 7.5, 0.0], [95.5, 11.5, 0.0], [28.5, 15.5, 0.0], [49.5, 53.5, 0.0], [71.5, 61.5, 0.0], [53.5, 66.5, 0.0], [46.5, 67.5, 0.0], [82.5, 10.5, 0.0], [2.5, 15.5, 0.0], [9.5, 24.5, 0.0], [17.5, 27.5, 0.0], [24.5, 27.5, 0.0], [80.5, 34.5, 0.0], [93.5, 47.5, 0.0], [66.5, 54.5, 0.0], [38.5, 58.5, 0.0], [83.5, 69.5, 0.0], [76.5, 4.5, 0.0], [59.5, 11.5, 0.0], [71.5, 13.5, 0.0], [89.5, 17.5, 0.0], [3.5, 41.5, 0.0], [1.5, 53.5, 0.0], [82.5, 59.5, 0.0], [4.5, 61.5, 0.0], [27.5, 68.5, 0.0], [26.5, 1.5, 0.0], [64.5, 3.5, 0.0], [28.5, 9.5, 0.0], [12.5, 17.5, 0.0], [61.5, 21.5, 0.0], [4.5, 23.5, 0.0], [94.5, 39.5, 0.0], [22.5, 60.5, 0.0], [32.5, 67.5, 0.0], [13.5, 2.5, 0.0], [94.5, 4.5, 0.0], [22.5, 5.5, 0.0], [8.5, 29.5, 0.0], [87.5, 63.5, 0.0], [80.5, 65.5, 0.0], [90.5, 11.5, 0.0], [85.5, 14.5, 0.0], [80.5, 53.5, 0.0], [91.5, 66.5, 0.0], [61.5, 68.5, 0.0], [58.5, 1.5, 0.0], [1.5, 5.5, 0.0], [95.5, 16.5, 0.0], [95.5, 34.5, 0.0], [1.5, 67.5, 0.0], [14.5, 69.5, 0.0], [93.5, 21.5, 0.0], [76.5, 61.5, 0.0], [95.5, 63.5, 0.0]];
    #[rustfmt::skip]
    pub const FLAT_DP1_MD10_P100_P10: [[f32; 3]; 0] = [];
    pub const SRC_RINGS_FNV1A32: u32 = 2689851571;
    pub const SRC_DISC_FNV1A32: u32 = 2748420259;
    pub const SRC_NOISY_FNV1A32: u32 = 2305936020;
    #[rustfmt::skip]
    pub const NOISY_DP1_MD5_P60_P5_R3_12: [[f32; 3]; 178] = [[33.5, 42.5, 10.3], [27.5, 36.5, 11.4], [44.5, 37.5, 11.4], [51.5, 36.5, 11.4], [82.5, 36.5, 11.4], [12.5, 27.5, 11.4], [17.5, 32.5, 11.4], [48.5, 32.5, 11.4], [66.5, 45.5, 11.4], [79.5, 32.5, 11.4], [17.5, 14.5, 11.4], [17.5, 45.5, 11.4], [21.5, 29.5, 11.4], [39.5, 17.5, 11.4], [65.5, 24.5, 11.4], [79.5, 14.5, 11.4], [79.5, 45.5, 11.4], [72.5, 42.5, 11.1], [39.5, 29.5, 9.1], [24.5, 18.5, 11.4], [34.5, 24.5, 11.4], [51.5, 17.5, 11.4], [51.5, 48.5, 11.4], [68.5, 30.5, 11.4], [70.5, 48.5, 11.4], [74.5, 27.5, 11.4], [36.5, 33.5, 11.3], [58.5, 32.5, 10.3], [61.5, 49.5, 10.3], [27.5, 9.5, 10.0], [22.5, 42.5, 11.4], [29.5, 57.5, 11.4], [60.5, 57.5, 11.4], [83.5, 21.5, 11.4], [83.5, 41.5, 11.4], [83.5, 52.5, 11.4], [28.5, 28.5, 10.3], [13.5, 18.5, 11.4], [13.5, 49.5, 11.4], [40.5, 45.5, 11.4], [75.5, 17.5, 11.4], [29.5, 52.5, 10.3], [46.5, 19.5, 9.1], [84.5, 16.5, 10.3], [84.5, 47.5, 10.3], [58.5, 9.5, 10.2], [84.5, 9.5, 10.2], [64.5, 33.5, 9.1], [20.5, 24.5, 7.4], [20.5, 55.5, 7.4], [31.5, 13.5, 10.3], [4.5, 24.5, 10.2], [4.5, 55.5, 10.2], [9.5, 58.5, 9.1], [46.5, 50.5, 9.1], [52.5, 41.5, 9.1], [65.5, 54.5, 9.1], [19.5, 19.5, 10.3], [19.5, 50.5, 10.3], [38.5, 50.5, 9.1], [73.5, 56.5, 9.1], [26.5, 23.5, 8.0], [39.5, 12.5, 7.4], [51.5, 55.5, 7.4], [47.5, 59.5, 10.3], [8.5, 31.5, 9.1], [64.5, 10.5, 9.1], [58.5, 17.5, 7.4], [42.5, 56.5, 9.1], [56.5, 60.5, 9.1], [58.5, 45.5, 9.1], [62.5, 28.5, 9.1], [86.5, 30.5, 8.8], [15.5, 5.5, 7.4], [46.5, 5.5, 7.4], [77.5, 5.5, 7.4], [89.5, 17.5, 7.4], [89.5, 48.5, 7.4], [42.5, 8.5, 8.0], [68.5, 14.5, 8.0], [89.5, 61.5, 7.4], [60.5, 38.5, 6.9], [6.5, 9.5, 6.9], [6.5, 40.5, 6.9], [74.5, 32.5, 6.9], [21.5, 69.5, 8.7], [52.5, 69.5, 8.7], [83.5, 69.5, 8.7], [42.5, 25.5, 8.0], [52.5, 12.5, 8.0], [8.5, 18.5, 6.9], [8.5, 49.5, 6.9], [13.5, 37.5, 6.9], [21.5, 36.5, 6.9], [35.5, 9.5, 6.9], [35.5, 59.5, 6.9], [46.5, 43.5, 6.9], [66.5, 59.5, 6.9], [71.5, 10.5, 6.9], [20.5, 9.5, 8.0], [11.5, 8.5, 6.9], [12.5, 13.5, 6.9], [12.5, 44.5, 6.9], [23.5, 13.5, 6.9], [24.5, 59.5, 6.9], [47.5, 13.5, 6.9], [53.5, 22.5, 6.9], [75.5, 37.5, 6.9], [78.5, 51.5, 6.9], [38.5, 39.5, 5.5], [69.5, 19.5, 5.5], [87.5, 37.5, 5.5], [14.5, 69.5, 11.4], [45.5, 69.5, 11.4], [76.5, 69.5, 11.4], [94.5, 29.5, 10.2], [12.5, 63.5, 6.9], [27.5, 42.5, 6.9], [43.5, 63.5, 6.9], [74.5, 63.5, 6.9], [1.5, 29.5, 7.4], [16.5, 59.5, 6.9], [54.5, 27.5, 6.9], [78.5, 59.5, 6.9], [29.5, 62.5, 6.6], [58.5, 24.5, 6.5], [22.5, 4.5, 5.5], [53.5, 4.5, 5.5], [84.5, 4.5, 5.5], [90.5, 25.5, 5.2], [90.5, 56.5, 5.2], [56.5, 53.5, 4.2], [1.5, 36.5, 7.4], [67.5, 40.5, 6.9], [65.5, 5.5, 6.6], [89.5, 5.5, 6.6], [30.5, 19.5, 5.5], [32.5, 48.5, 5.5], [33.5, 37.5, 5.5], [77.5, 22.5, 5.5], [70.5, 5.5, 4.2], [24.5, 47.5, 5.5], [70.5, 36.5, 4.2], [4.5, 14.5, 6.6], [4.5, 45.5, 6.6], [9.5, 2.5, 5.5], [40.5, 2.5, 5.5], [62.5, 63.5, 5.5], [83.5, 62.5, 4.4], [49.5, 25.5, 4.2], [30.5, 4.5, 4.0], [30.5, 69.5, 6.9], [61.5, 69.5, 6.9], [1.5, 60.5, 6.6], [18.5, 65.5, 5.5], [49.5, 65.5, 5.5], [92.5, 34.5, 5.5], [31.5, 32.5, 4.4], [64.5, 19.5, 4.4], [8.5, 67.5, 4.2], [39.5, 67.5, 4.2], [70.5, 67.5, 4.2], [93.5, 13.5, 8.0], [93.5, 44.5, 8.0], [1.5, 7.5, 6.6], [15.5, 23.5, 4.2], [15.5, 54.5, 4.2], [88.5, 12.5, 4.2], [57.5, 65.5, 4.4], [34.5, 65.5, 4.2], [92.5, 39.5, 4.2], [94.5, 60.5, 5.5], [73.5, 1.5, 4.2], [2.5, 19.5, 4.4], [2.5, 50.5, 4.4], [94.5, 18.5, 4.2], [94.5, 49.5, 4.2], [88.5, 67.5, 3.35]];
    #[rustfmt::skip]
    pub const TALL_DP1_MD20_P100_P15_R8_20: [[f32; 3]; 7] = [[30.5, 30.5, 13.7], [30.5, 94.5, 13.7], [30.5, 158.5, 13.7], [30.5, 222.5, 13.7], [30.5, 286.5, 13.7], [30.5, 350.5, 13.7], [30.5, 414.5, 13.7]];
    #[rustfmt::skip]
    pub const TALL_DP1_MD20_P100_P5_R0_0: [[f32; 3]; 52] = [[30.5, 30.5, 13.7], [30.5, 94.5, 13.7], [30.5, 158.5, 13.7], [30.5, 222.5, 13.7], [30.5, 286.5, 13.7], [30.5, 350.5, 13.7], [30.5, 414.5, 13.7], [53.5, 48.5, 39.4], [53.5, 112.5, 39.4], [53.5, 176.5, 39.4], [53.5, 240.5, 39.4], [53.5, 304.5, 39.4], [53.5, 368.5, 39.4], [54.5, 78.5, 40.1], [54.5, 142.5, 40.1], [54.5, 206.5, 40.1], [54.5, 270.5, 40.1], [54.5, 334.5, 40.1], [54.5, 398.5, 40.1], [2.5, 61.5, 32.8], [2.5, 125.5, 32.8], [2.5, 189.5, 32.8], [2.5, 253.5, 32.8], [2.5, 317.5, 32.8], [2.5, 381.5, 32.8], [57.5, 441.5, 48.5], [63.5, 416.5, 19.9], [1.5, 1.5, 30.8], [1.5, 94.5, 15.9], [1.5, 158.5, 15.9], [1.5, 222.5, 15.9], [1.5, 286.5, 15.9], [1.5, 350.5, 15.9], [1.5, 32.5, 15.6], [2.5, 416.5, 14.7], [1.5, 446.5, 30.8], [62.5, 1.5, 30.8], [16.5, 431.5, 10.6], [18.5, 13.5, 10.6], [18.5, 77.5, 10.6], [18.5, 141.5, 10.6], [18.5, 205.5, 10.6], [18.5, 269.5, 10.6], [18.5, 333.5, 10.6], [18.5, 397.5, 10.6], [45.5, 13.5, 10.6], [20.5, 48.5, 7.4], [20.5, 112.5, 7.4], [20.5, 176.5, 7.4], [20.5, 240.5, 7.4], [20.5, 304.5, 7.4], [20.5, 368.5, 7.4]];
    #[rustfmt::skip]
    pub const CORNER_DP2048_MD10_P100_P10_R0_0: [[f32; 3]; 1] = [[3072.0, 3072.0, 614.4]];
    #[rustfmt::skip]
    pub const CORNER_DP2048_MD10_P100_P10_R0_M1: [[f32; 3]; 1] = [[3072.0, 3072.0, 0.0]];
    pub const SRC_TALL_FNV1A32: u32 = 3792993093;
    pub const SRC_CORNER_FNV1A32: u32 = 3612991322;
}

// ---------------------------------------------------------------------------------------
// OpenCV 4.10.0 outputs, generated from the JSON the scripts print (one constant per
// script key: OCV_<SECTION>_<KEY>). Kept on one line each, outside rustfmt. The values are
// OpenCV's outputs printed verbatim, so the two Clippy lints about float literals are
// allowed for this module only.
// ---------------------------------------------------------------------------------------

// Generated OpenCV 4.10.0 outputs: literals are copied, not approximations of constants.
#[allow(clippy::approx_constant, clippy::excessive_precision)]
mod ocv {
    #[rustfmt::skip]
    pub const OCV_BILATERAL_FILTER_U8_D5_SC50_SS50: [u8; 64] = [4, 216, 194, 165, 134, 103, 75, 61, 4, 217, 195, 167, 136, 105, 76, 62, 6, 219, 197, 169, 138, 107, 79, 64, 9, 222, 200, 172, 141, 110, 82, 67, 12, 225, 203, 175, 144, 113, 85, 70, 15, 228, 206, 178, 147, 116, 88, 73, 17, 231, 209, 180, 149, 118, 90, 76, 17, 232, 210, 182, 151, 120, 91, 77];
    #[rustfmt::skip]
    pub const OCV_BLUR_BOX_FILTER_BLUR_F32_K3: [f32; 64] = [152.0, 141.66667, 196.0, 165.0, 134.0, 103.0, 72.0, 61.666668, 153.0, 142.66667, 197.0, 166.0, 135.0, 104.0, 73.0, 62.666668, 156.0, 145.66667, 2e+02, 169.0, 138.0, 107.0, 76.0, 65.666664, 159.0, 148.66667, 203.0, 172.0, 141.0, 1.1e+02, 79.0, 68.666664, 162.0, 151.66667, 206.0, 175.0, 144.0, 113.0, 82.0, 71.666664, 165.0, 154.66667, 209.0, 178.0, 147.0, 116.0, 85.0, 74.666664, 168.0, 157.66667, 212.0, 181.0, 1.5e+02, 119.0, 88.0, 77.666664, 169.0, 158.66667, 213.0, 182.0, 151.0, 1.2e+02, 89.0, 78.666664];
    #[rustfmt::skip]
    pub const OCV_BLUR_BOX_FILTER_BLUR_U8_K3: [u8; 64] = [152, 142, 196, 165, 134, 103, 72, 62, 153, 143, 197, 166, 135, 104, 73, 63, 156, 146, 200, 169, 138, 107, 76, 66, 159, 149, 203, 172, 141, 110, 79, 69, 162, 152, 206, 175, 144, 113, 82, 72, 165, 155, 209, 178, 147, 116, 85, 75, 168, 158, 212, 181, 150, 119, 88, 78, 169, 159, 213, 182, 151, 120, 89, 79];
    #[rustfmt::skip]
    pub const OCV_BLUR_BOX_FILTER_BOX_U8_K3_UNNORMALIZED: [u8; 64] = [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255];
    #[rustfmt::skip]
    pub const OCV_BLUR_BOX_FILTER_BOX_U8_K3_UNNORMALIZED_DDEPTH_32F: [f32; 64] = [1368.0, 1275.0, 1764.0, 1485.0, 1206.0, 927.0, 648.0, 555.0, 1377.0, 1284.0, 1773.0, 1494.0, 1215.0, 936.0, 657.0, 564.0, 1404.0, 1311.0, 1.8e+03, 1521.0, 1242.0, 963.0, 684.0, 591.0, 1431.0, 1338.0, 1827.0, 1548.0, 1269.0, 9.9e+02, 711.0, 618.0, 1458.0, 1365.0, 1854.0, 1575.0, 1296.0, 1017.0, 738.0, 645.0, 1485.0, 1392.0, 1881.0, 1602.0, 1323.0, 1044.0, 765.0, 672.0, 1512.0, 1419.0, 1908.0, 1629.0, 1.35e+03, 1071.0, 792.0, 699.0, 1521.0, 1428.0, 1917.0, 1638.0, 1359.0, 1.08e+03, 801.0, 708.0];
    #[rustfmt::skip]
    pub const OCV_CALC_BACK_PROJECT_F32_8BINS_SCALE1: [f32; 64] = [8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0];
    #[rustfmt::skip]
    pub const OCV_CALC_BACK_PROJECT_F32_8BINS_SCALE50: [f32; 64] = [4e+02, 4e+02, 4e+02, 4e+02, 4e+02, 4e+02, 4e+02, 4e+02, 4e+02, 4e+02, 4e+02, 4e+02, 4e+02, 4e+02, 4e+02, 4e+02, 4e+02, 4e+02, 4e+02, 4e+02, 4e+02, 4e+02, 4e+02, 4e+02, 4e+02, 4e+02, 4e+02, 4e+02, 4e+02, 4e+02, 4e+02, 4e+02, 4e+02, 4e+02, 4e+02, 4e+02, 4e+02, 4e+02, 4e+02, 4e+02, 4e+02, 4e+02, 4e+02, 4e+02, 4e+02, 4e+02, 4e+02, 4e+02, 4e+02, 4e+02, 4e+02, 4e+02, 4e+02, 4e+02, 4e+02, 4e+02, 4e+02, 4e+02, 4e+02, 4e+02, 4e+02, 4e+02, 4e+02, 4e+02];
    #[rustfmt::skip]
    pub const OCV_CALC_BACK_PROJECT_U8C3_CH0_CH2_SCALE1: [f32; 42] = [6.0, 6.0, 6.0, 6.0, 6.0, 6.0, 6.0, 6.0, 6.0, 6.0, 6.0, 6.0, 6.0, 6.0, 6.0, 6.0, 6.0, 6.0, 6.0, 6.0, 6.0, 6.0, 6.0, 6.0, 6.0, 6.0, 6.0, 6.0, 6.0, 6.0, 6.0, 6.0, 6.0, 6.0, 6.0, 6.0, 6.0, 6.0, 6.0, 6.0, 6.0, 6.0];
    #[rustfmt::skip]
    pub const OCV_CALC_BACK_PROJECT_U8_4BINS_50_200_OUT_OF_RANGE_ZERO: [f32; 64] = [0.0, 0.0, 1e+01, 1e+01, 8.0, 1e+01, 1e+01, 0.0, 0.0, 0.0, 1e+01, 1e+01, 8.0, 1e+01, 1e+01, 0.0, 0.0, 0.0, 0.0, 1e+01, 8.0, 1e+01, 1e+01, 0.0, 0.0, 0.0, 0.0, 1e+01, 8.0, 1e+01, 1e+01, 0.0, 0.0, 0.0, 0.0, 1e+01, 8.0, 1e+01, 1e+01, 1e+01, 0.0, 0.0, 0.0, 1e+01, 8.0, 1e+01, 1e+01, 1e+01, 0.0, 0.0, 0.0, 1e+01, 8.0, 1e+01, 1e+01, 1e+01, 0.0, 0.0, 0.0, 1e+01, 8.0, 1e+01, 1e+01, 1e+01];
    #[rustfmt::skip]
    pub const OCV_CALC_BACK_PROJECT_U8_8BINS_SCALE0_3: [f32; 64] = [2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0];
    #[rustfmt::skip]
    pub const OCV_CALC_BACK_PROJECT_U8_8BINS_SCALE0_5: [f32; 64] = [4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0];
    #[rustfmt::skip]
    pub const OCV_CALC_BACK_PROJECT_U8_8BINS_SCALE1: [f32; 64] = [8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0];
    #[rustfmt::skip]
    pub const OCV_CALC_BACK_PROJECT_U8_8BINS_SCALE50_SATURATES: [f32; 64] = [255.0, 255.0, 255.0, 255.0, 255.0, 255.0, 255.0, 255.0, 255.0, 255.0, 255.0, 255.0, 255.0, 255.0, 255.0, 255.0, 255.0, 255.0, 255.0, 255.0, 255.0, 255.0, 255.0, 255.0, 255.0, 255.0, 255.0, 255.0, 255.0, 255.0, 255.0, 255.0, 255.0, 255.0, 255.0, 255.0, 255.0, 255.0, 255.0, 255.0, 255.0, 255.0, 255.0, 255.0, 255.0, 255.0, 255.0, 255.0, 255.0, 255.0, 255.0, 255.0, 255.0, 255.0, 255.0, 255.0, 255.0, 255.0, 255.0, 255.0, 255.0, 255.0, 255.0, 255.0];
    #[rustfmt::skip]
    pub const OCV_CALC_HIST_F32_4BINS_0_1_SCALED: [f32; 4] = [16.0, 16.0, 16.0, 16.0];
    #[rustfmt::skip]
    pub const OCV_CALC_HIST_F32_8BINS_0_256: [f32; 8] = [8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0];
    #[rustfmt::skip]
    pub const OCV_CALC_HIST_F32_VALUE_AT_UPPER_BOUND: [f32; 2] = [2.0, 2.0];
    #[rustfmt::skip]
    pub const OCV_CALC_HIST_TWO_IMAGES_CH0_CH3_2X2BINS: [f32; 4] = [18.0, 0.0, 0.0, 24.0];
    #[rustfmt::skip]
    pub const OCV_CALC_HIST_U8C3_CH0_CH2_4X4BINS: [f32; 16] = [0.0, 6.0, 0.0, 0.0, 0.0, 0.0, 6.0, 6.0, 6.0, 0.0, 0.0, 6.0, 6.0, 6.0, 0.0, 0.0];
    #[rustfmt::skip]
    pub const OCV_CALC_HIST_U8C3_CH1_8BINS: [f32; 8] = [6.0, 6.0, 1.0, 3.0, 7.0, 6.0, 6.0, 7.0];
    #[rustfmt::skip]
    pub const OCV_CALC_HIST_U8_4BINS_50_200: [f32; 4] = [1e+01, 1e+01, 8.0, 1e+01];
    #[rustfmt::skip]
    pub const OCV_CALC_HIST_U8_4BINS_50_5_200_5: [f32; 4] = [1e+01, 1e+01, 8.0, 11.0];
    #[rustfmt::skip]
    pub const OCV_CALC_HIST_U8_5BINS_0_256: [f32; 5] = [13.0, 12.0, 15.0, 12.0, 12.0];
    #[rustfmt::skip]
    pub const OCV_CALC_HIST_U8_8BINS_0_256: [f32; 8] = [8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0];
    #[rustfmt::skip]
    pub const OCV_CALC_HIST_U8_8BINS_0_256_MASK: [f32; 8] = [0.0, 0.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0];
    #[rustfmt::skip]
    pub const OCV_CALC_HIST_U8_ACCUMULATE_TWICE: [f32; 8] = [16.0, 16.0, 16.0, 16.0, 16.0, 16.0, 16.0, 16.0];
    #[rustfmt::skip]
    pub const OCV_CANNY_PATTERN_T100_T200: [u8; 64] = [255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0];
    #[rustfmt::skip]
    pub const OCV_CANNY_SQUARE_T50_T150: [u8; 256] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 255, 255, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 255, 255, 255, 255, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    #[rustfmt::skip]
    pub const OCV_CLAHE_U16_16X16_CLIP2_TILES4X4: [u16; 256] = [8192, 16384, 45055, 27648, 28672, 49151, 24576, 13312, 20480, 50175, 28672, 31744, 55295, 27648, 20480, 32768, 32768, 45055, 12288, 53247, 55295, 9216, 53247, 41983, 49151, 13312, 61439, 64511, 12288, 60415, 49151, 65535, 61439, 12288, 36863, 19456, 20480, 36863, 12288, 65535, 12288, 41983, 20480, 23552, 40959, 16384, 8192, 24576, 26624, 34815, 64511, 46079, 47103, 62463, 39935, 30720, 40447, 3328, 53247, 54783, 5120, 47615, 39935, 56319, 51199, 63487, 26624, 8704, 9216, 28672, 63487, 56831, 65535, 29696, 12288, 13824, 36864, 10240, 4096, 16384, 14336, 25600, 53247, 33536, 35327, 52735, 31744, 22528, 30208, 59647, 44031, 46847, 63999, 44031, 34815, 50175, 40959, 53247, 16384, 63487, 63487, 16384, 53247, 46079, 57343, 24576, 4096, 8192, 26624, 3072, 61439, 12288, 7168, 15360, 45055, 26368, 27136, 42239, 19456, 11264, 22016, 50431, 36863, 38911, 55295, 32768, 25600, 41983, 32768, 45055, 8192, 54271, 53247, 8704, 43007, 37375, 47103, 12288, 61439, 62975, 20480, 59391, 53247, 65535, 62463, 8192, 35839, 15360, 16384, 33024, 11264, 65535, 11776, 42239, 27648, 29952, 46591, 26112, 16384, 31744, 24576, 36863, 65535, 46079, 45055, 59391, 32768, 26624, 38911, 7168, 53247, 56319, 8192, 49151, 40959, 57343, 56319, 64511, 28672, 9472, 9728, 24320, 62463, 55295, 3584, 31999, 18432, 20224, 36351, 13568, 6144, 22528, 16384, 28672, 57343, 37887, 36863, 54783, 26624, 19968, 28672, 57343, 40959, 43007, 1024, 40447, 34816, 47103, 46079, 57343, 19456, 63999, 64511, 18176, 58367, 49151, 56831, 21760, 5120, 8704, 26624, 7424, 64511, 14336, 8192, 20480, 49151, 30720, 30720, 46079, 20480, 11264, 20480, 50175, 28672, 33792, 53247, 30720, 24576, 40959, 40959, 49151, 12288, 59391, 59391, 9216, 49151, 38911, 49151, 12288, 61439, 65535, 16384, 60415, 53247, 8192];
    #[rustfmt::skip]
    pub const OCV_CLAHE_U16_29X30_CLIP0_0_TILES2X2: [u16; 870] = [273, 9284, 38775, 19934, 21026, 41779, 13926, 6280, 17203, 47223, 30583, 33212, 54407, 28586, 21913, 35140, 546, 51302, 55261, 11844, 54544, 49151, 63145, 30839, 17203, 21845, 46967, 24303, 20753, 36863, 28945, 38775, 1092, 49151, 50244, 3823, 43417, 35225, 46421, 9045, 58948, 61558, 16520, 57070, 50756, 63385, 29218, 13926, 17749, 40686, 16794, 11640, 26248, 58982, 45601, 50517, 9557, 53247, 49697, 64989, 57343, 1092, 29764, 11196, 12288, 32768, 5461, 63350, 8192, 38229, 21538, 24371, 45533, 19387, 13107, 26368, 57480, 42956, 46455, 3294, 45396, 40413, 54920, 21572, 8192, 13380, 38229, 15838, 12561, 28125, 19934, 29764, 58162, 40413, 41779, 61166, 34406, 26214, 37410, 580, 50449, 53315, 7714, 48434, 42291, 55040, 19934, 5307, 8738, 32050, 7851, 3123, 17476, 50261, 36863, 42052, 1092, 44509, 41232, 56797, 49151, 58162, 21026, 2458, 3823, 24030, 62531, 54886, 65262, 29252, 12595, 15462, 36726, 10649, 4540, 17476, 48878, 33945, 37615, 60262, 36454, 31846, 45976, 13073, 64989, 4642, 29764, 7100, 4096, 19114, 11196, 21026, 50244, 31402, 32768, 52974, 25395, 17203, 28125, 57633, 41984, 44577, 64648, 39696, 33553, 46335, 11196, 62070, 65535, 22937, 64511, 60023, 8465, 41796, 28125, 33314, 57889, 35498, 32768, 47786, 40413, 50244, 12288, 59801, 61166, 15018, 54066, 46421, 56524, 20207, 4096, 6724, 27579, 1996, 61678, 8465, 40140, 25088, 28672, 51882, 27579, 22664, 37204, 4352, 56797, 61439, 20207, 63624, 60893, 10376, 2458, 12288, 41779, 22664, 24030, 44236, 16111, 8192, 18841, 49407, 33246, 35788, 56046, 30856, 24644, 37444, 2594, 53912, 57241, 14301, 56183, 51609, 65296, 33058, 19114, 24576, 49151, 26760, 23483, 39048, 31402, 41724, 3814, 51564, 52883, 6253, 45273, 37392, 48041, 11522, 61562, 63714, 18381, 59160, 53545, 65405, 31397, 16270, 19594, 43206, 18536, 14168, 28390, 61197, 47822, 53511, 11778, 55678, 52410, 1920, 59692, 3796, 32659, 13899, 14909, 35088, 7318, 65235, 10158, 40637, 24378, 26586, 47411, 22019, 15831, 28386, 59624, 45087, 48465, 5669, 47370, 42938, 57009, 23881, 10485, 16138, 40440, 18322, 15018, 30556, 22664, 32586, 60848, 43098, 43872, 63077, 36408, 28170, 39276, 2910, 53071, 55099, 9739, 50756, 44634, 56871, 22505, 7512, 10985, 34193, 9921, 5546, 19529, 52775, 39139, 44736, 3277, 46694, 43554, 58754, 51290, 60720, 23775, 5270, 6089, 26023, 64252, 56524, 1765, 31705, 15353, 17682, 38800, 13254, 7004, 19453, 51272, 36207, 39712, 62200, 38686, 34006, 48236, 15484, 1975, 7437, 31821, 9348, 6280, 21554, 13844, 23702, 52155, 33996, 34816, 54476, 27142, 19169, 30583, 59856, 44072, 46327, 1283, 42117, 35754, 48182, 14008, 64136, 2294, 25344, 1283, 61995, 10840, 44055, 30501, 35853, 59992, 37956, 34597, 50216, 42716, 51973, 14618, 61930, 62749, 17203, 55405, 47859, 58681, 22950, 6533, 8662, 29937, 4588, 63677, 10683, 42657, 27049, 30939, 54133, 29937, 25198, 39418, 6834, 58808, 63797, 22964, 519, 62504, 13134, 5106, 14545, 43290, 25040, 25859, 45711, 18259, 10340, 21809, 51217, 35400, 37558, 58189, 33279, 26620, 39393, 5324, 55570, 59166, 16841, 58408, 53837, 2160, 35205, 21772, 26678, 51727, 29017, 25704, 41506, 33724, 43144, 5870, 53247, 54203, 8192, 46967, 39184, 50107, 13977, 63316, 65484, 21265, 61260, 55039, 2108, 33792, 18602, 22391, 45251, 21470, 16666, 30720, 63222, 50380, 55432, 14608, 57616, 54476, 4232, 61603, 5816, 34452, 16111, 17203, 37100, 9630, 1947, 12716, 42520, 26266, 28717, 49643, 24514, 18108, 30722, 61657, 47212, 50838, 8056, 49989, 45058, 59079, 26219, 13298, 18604, 42871, 20708, 17512, 32768, 24876, 34360, 62313, 44291, 45383, 65089, 38229, 30583, 41360, 5175, 54434, 57038, 12486, 52736, 46324, 58863, 24949, 9912, 13731, 36628, 12882, 7951, 22242, 54949, 41506, 46967, 5980, 49297, 45947, 60893, 52919, 62203, 25641, 6991, 8192, 28316, 928, 58408, 4287, 33684, 17619, 20152, 40925, 15766, 9253, 22229, 53261, 38336, 41970, 64481, 41130, 36469, 50732, 18275, 4287, 9748, 34242, 12152, 8956, 24057, 16111, 25586, 53839, 35753, 36991, 56524, 29637, 21991, 32685, 61520, 45600, 48280, 3839, 43812, 37825, 50436, 16352, 801, 4773, 27514, 3871, 64274, 13640, 46500, 32768, 38229, 61985, 40286, 37492, 52637, 43963, 53748, 17203, 63760, 65034, 19752, 57616, 49834, 60347, 24968, 8590, 11332, 32142, 6701, 222, 13354, 44395, 29340, 33178, 55952, 32255, 27221, 41728, 9364, 60893, 409, 25350, 2731, 65216, 15701, 6882, 17203, 44946, 26815, 28371, 47568, 20944, 12807, 23838, 52928, 37269, 39611, 59869, 35216, 28934, 41517, 7387, 57908, 61183, 19405, 60224, 55789, 4611, 37859, 24221, 28781, 53820, 31156, 28125, 43690, 35534, 44837, 8192, 54913, 56524, 10631, 48632, 40995, 51409, 16435, 65501, 2606, 23365, 63190, 57445, 4628, 35921, 21444, 24645, 47804, 23620, 19415, 33009, 65535, 52692, 57889, 17176, 59792, 56797, 7073, 63624, 8192, 36863, 18568, 19934, 39048, 12015, 4369, 14745, 44065, 28842, 31027, 50926, 26214, 20958, 32887, 63760, 49527, 52735, 10666, 51746, 47803, 61064, 28432, 15838, 21572, 45328, 23483, 20480, 35498, 26760, 36863, 64989, 46694, 47513, 2184, 40140, 32494, 42598, 7202, 57036, 58811, 14472, 54510, 48844, 60705, 26624, 12629, 16077, 38792, 15019, 10547, 24508, 57070, 43690, 49970, 8465, 51882, 48878, 63077, 54886, 64989, 28398, 10103, 10649, 30583, 3550, 60074, 6007, 35856, 20480, 22664, 42530, 18193, 12049, 24269, 55159, 40601, 43997, 1092, 42939, 38673, 52803, 20736, 7100, 12834, 36863, 14745, 11469, 25941, 18568, 28398, 56524, 38229, 39048, 58162, 31675, 23756, 34679, 63948, 48161, 50398, 5939, 45943, 40072, 52206, 18978, 3550, 7134, 29764, 6349, 870, 16009, 49083, 35498, 40686, 64443, 42598, 39594, 54612, 46694, 56524, 19934, 1092, 2184, 22118, 59255, 51336, 62804, 27323, 11469, 13704, 34542, 9369, 3072, 15650, 47240, 31829, 35634, 58555, 34816, 29542, 44065, 11981, 63077, 3277, 27306, 6007, 2184, 18295, 10103, 19934, 47513, 29764, 30583, 49697, 22937, 14745, 25941, 55227, 39594, 41557, 62053, 37768, 31300, 43468, 10240, 59716, 63419, 22050, 62190, 58281, 7202, 39850, 25941, 31402, 55978, 34133, 30310, 46421];
    #[rustfmt::skip]
    pub const OCV_CLAHE_U16_29X31_CLIP2_0_TILES3X4: [u16; 899] = [1489, 10426, 37981, 19363, 20852, 40215, 14150, 7244, 16959, 45428, 29619, 32768, 52706, 26810, 21190, 34359, 1489, 49185, 54804, 12152, 53146, 47662, 61066, 29179, 16384, 21428, 45428, 23120, 20107, 35746, 5213, 28299, 37981, 2979, 46172, 47662, 4468, 41704, 34799, 43938, 9444, 57208, 59578, 16384, 55650, 48576, 62251, 28299, 14116, 17771, 39876, 16147, 11306, 25692, 56768, 43938, 49558, 9580, 51385, 48407, 61811, 33512, 54364, 2979, 29789, 11915, 12660, 32767, 6668, 60525, 8598, 37236, 21427, 23458, 43634, 18618, 13405, 25422, 57919, 41670, 45326, 3791, 43701, 38861, 53620, 20547, 7447, 13405, 37236, 14218, 11171, 27554, 58833, 19363, 29789, 55854, 39470, 40215, 58833, 34223, 25862, 36322, 1997, 48542, 50640, 7752, 45935, 40959, 54059, 19363, 5890, 8937, 30364, 7210, 2810, 17128, 48542, 35746, 40959, 1489, 41772, 39470, 53620, 25320, 46172, 55854, 20852, 3724, 4468, 23831, 59679, 52333, 62319, 28807, 13100, 15639, 35746, 10663, 5382, 17128, 46883, 33478, 37134, 58731, 35272, 29789, 44683, 12660, 62522, 4637, 28942, 5992, 2234, 17873, 52130, 11636, 20386, 47196, 30812, 32395, 49617, 24305, 16785, 26539, 55748, 40303, 42961, 62772, 38099, 32759, 44543, 11192, 61291, 64485, 22316, 63094, 57635, 8099, 40084, 26949, 32530, 55545, 34024, 30440, 45986, 15825, 38539, 46731, 12102, 56598, 58274, 15080, 51072, 43481, 53323, 19422, 4866, 6795, 26133, 2353, 60043, 8107, 38717, 24381, 27766, 50057, 26437, 21927, 36119, 3656, 54212, 58782, 19549, 60449, 57529, 10426, 43008, 2886, 11822, 39098, 21690, 22714, 41798, 15538, 8493, 18080, 46392, 31964, 34304, 53886, 29074, 23641, 36135, 2975, 51995, 56251, 14188, 54614, 49388, 63301, 31579, 18152, 23975, 47179, 25701, 22062, 37422, 6981, 29416, 38726, 3724, 47662, 48779, 6330, 42144, 35425, 44937, 11408, 58545, 60880, 17789, 56632, 50302, 63741, 29772, 15267, 19261, 41941, 18127, 13778, 26996, 58545, 45546, 51098, 11221, 52587, 49152, 1862, 33884, 55481, 3537, 30906, 12288, 14243, 32674, 6990, 62052, 9368, 38141, 22892, 25227, 45132, 21220, 14708, 27245, 57970, 43604, 46913, 5789, 45449, 41184, 55109, 22836, 9952, 15356, 38121, 17585, 14336, 28578, 61998, 20294, 30534, 57157, 38912, 40401, 59205, 34138, 25896, 36085, 2843, 49160, 52130, 8861, 47755, 42686, 54991, 22959, 7252, 10985, 33436, 9174, 5247, 18990, 49930, 36982, 42043, 3165, 43651, 40401, 56226, 25692, 46544, 56877, 21224, 4747, 5492, 24110, 61169, 52540, 1633, 29264, 14069, 16151, 36208, 11687, 6575, 18923, 49033, 35530, 38454, 60127, 36821, 32408, 46126, 14674, 1933, 7134, 29878, 8907, 5865, 20759, 53527, 11171, 20852, 47662, 30533, 31278, 50641, 24711, 17331, 27318, 56565, 41129, 43566, 1185, 38759, 34325, 46511, 12592, 63199, 2979, 24812, 1489, 59273, 10426, 41569, 28536, 33275, 57445, 35070, 31278, 46917, 18618, 38074, 47569, 13312, 57995, 58833, 14987, 51609, 44336, 54335, 21267, 5865, 8192, 27978, 3787, 62027, 9673, 40206, 27165, 29793, 52050, 28688, 24119, 37655, 6415, 56387, 61333, 22105, 1371, 59670, 13405, 44310, 4282, 13219, 39656, 22341, 24017, 41890, 16790, 9148, 19684, 47746, 32971, 35560, 55118, 31557, 25930, 37752, 4637, 54296, 57563, 16367, 56235, 51673, 2513, 33301, 21284, 25431, 48398, 27943, 24390, 39842, 9867, 30812, 39749, 5213, 49617, 50641, 7913, 43562, 36068, 46494, 12478, 60022, 63300, 19506, 58460, 53222, 2171, 32945, 17353, 22413, 44150, 20691, 15829, 29463, 60931, 47903, 53108, 14087, 55325, 51664, 4468, 36584, 57716, 5213, 32022, 14150, 15266, 34630, 8581, 1862, 11340, 40299, 24880, 27182, 47188, 22866, 16502, 29264, 59848, 45411, 49372, 7735, 48169, 43786, 56971, 25320, 12931, 17907, 41061, 19735, 17128, 31650, 1862, 22341, 32209, 58833, 40959, 42170, 61346, 35734, 28723, 38399, 4794, 52210, 54690, 11607, 50226, 44603, 57284, 24208, 9156, 13388, 35810, 12279, 7447, 21923, 52926, 40016, 45394, 6017, 47573, 44311, 58554, 29416, 49337, 58833, 24390, 6144, 7633, 26438, 1328, 55118, 3682, 32302, 16011, 18525, 38675, 14353, 8624, 21419, 53247, 37592, 40663, 63741, 39462, 35213, 49244, 17001, 4172, 9758, 33351, 11196, 8006, 23831, 55854, 14150, 24483, 50641, 34164, 34909, 52782, 28684, 20624, 31282, 59006, 43464, 46079, 3098, 41802, 36783, 49223, 15482, 2022, 5141, 26840, 3661, 62810, 13591, 45059, 32310, 37503, 60237, 38547, 36212, 50362, 22062, 40959, 50641, 15639, 60322, 61067, 18618, 54533, 47222, 57275, 24068, 8192, 11170, 31413, 5721, 1320, 13202, 43092, 29078, 33512, 55177, 31786, 26370, 40960, 9072, 59070, 1489, 25862, 2979, 61811, 14894, 49151, 5958, 15360, 42170, 25693, 26531, 44404, 19130, 11936, 21622, 50856, 35695, 38074, 57703, 33470, 27927, 39758, 6757, 57140, 59742, 18144, 58667, 53844, 4747, 36411, 23547, 28934, 52024, 30698, 27182, 42728, 12567, 33512, 41890, 7261, 51199, 52130, 9681, 45182, 38615, 48009, 14996, 62057, 2513, 21580, 60610, 55219, 4367, 34401, 20141, 23746, 46232, 22578, 17915, 32209, 62387, 50074, 54847, 15690, 56472, 53061, 7075, 39284, 58926, 7168, 34443, 16477, 17501, 36677, 10951, 3762, 13422, 41856, 26551, 29183, 48504, 24584, 19003, 31523, 61503, 47556, 51513, 10299, 49693, 45461, 58181, 27267, 14556, 20289, 43058, 22130, 18804, 33606, 3445, 24576, 34257, 59950, 42821, 43566, 2234, 37998, 30584, 40096, 7058, 53112, 55295, 13608, 51301, 46037, 57783, 25286, 12254, 15588, 36610, 14404, 9901, 22900, 53772, 41213, 46545, 7447, 48423, 45056, 58460, 30161, 49803, 59671, 25414, 8471, 9681, 27927, 3199, 55883, 5319, 33275, 17983, 20294, 40164, 16426, 11217, 22515, 51936, 38230, 41895, 2022, 40418, 35738, 49524, 18974, 6250, 11699, 33643, 13706, 9960, 24203, 56226, 15081, 25134, 50641, 34816, 36118, 53434, 28731, 20733, 31693, 59357, 44328, 46731, 5315, 42796, 37007, 48872, 18457, 4045, 7049, 27630, 5712, 1371, 15080, 44988, 32090, 37050, 59087, 38929, 35188, 50454, 21597, 41983, 50268, 16011, 1489, 2234, 18245, 54005, 46599, 57237, 24554, 10502, 12334, 31252, 8048, 3462, 15085, 44027, 29797, 32226, 54115, 31379, 26594, 40820, 10502, 57508, 3127, 24931, 4680, 1582, 17128, 47941, 8192, 15639, 42449, 26065, 26810, 44683, 19498, 12965, 22105, 49862, 36186, 38353, 57174, 33512, 28130, 40756, 9613, 55786, 58630, 20514, 57377, 52875, 6330, 35746, 23323, 27893, 51385, 29789, 26065, 41704, 14150];
    #[rustfmt::skip]
    pub const OCV_CLAHE_U16_32X32_CLIP40_TILES8X8: [u16; 1024] = [8192, 16384, 40959, 24576, 26624, 48127, 24576, 13312, 20480, 50175, 28672, 31744, 55295, 27648, 20480, 34816, 2048, 55295, 61439, 18432, 55295, 47103, 65535, 32768, 20480, 27648, 57343, 29696, 20480, 36863, 4096, 57343, 32768, 40959, 12288, 53247, 55295, 9216, 53247, 41983, 49151, 13312, 61439, 64511, 12288, 60415, 49151, 65535, 32768, 20480, 28672, 43007, 20480, 13312, 28672, 62463, 47103, 58367, 12288, 61439, 51199, 65535, 32768, 20480, 57343, 12288, 36863, 19456, 20480, 36863, 12288, 65535, 12288, 41983, 20480, 23552, 40959, 16384, 8192, 26624, 63487, 46079, 53247, 7168, 45055, 37887, 57343, 24576, 8192, 15360, 40959, 18432, 10240, 29696, 61439, 49151, 22528, 34815, 60415, 43007, 45055, 61439, 39935, 30720, 40447, 3328, 53247, 54783, 5120, 47615, 39935, 56063, 22528, 8192, 13312, 35327, 8704, 3328, 18432, 49663, 35328, 42495, 3072, 45823, 40959, 56063, 25600, 13312, 51199, 59391, 22528, 8704, 9216, 28672, 63487, 56831, 65535, 29696, 12288, 13824, 36864, 10240, 4096, 16896, 48127, 34304, 36864, 60927, 33792, 29184, 43007, 11776, 64511, 4096, 32768, 6144, 2048, 18432, 53247, 43007, 14336, 21504, 53247, 33536, 35327, 51711, 31744, 22528, 30208, 59647, 44031, 46847, 63999, 44031, 34815, 47615, 11776, 62207, 65535, 19968, 62463, 57855, 8192, 40191, 26112, 34303, 56319, 38143, 32256, 48895, 18432, 6144, 36863, 53247, 16384, 60415, 61439, 16384, 53247, 46079, 57343, 24576, 4096, 8192, 26624, 3072, 61439, 10240, 43007, 21504, 24576, 46079, 20480, 15360, 36863, 3072, 51199, 57343, 16384, 62463, 57343, 14336, 49151, 36863, 7168, 15360, 40959, 26368, 27136, 42239, 19456, 11264, 22016, 50431, 36863, 38911, 55295, 32768, 25600, 39167, 3072, 51711, 54271, 12288, 52735, 48895, 65535, 30720, 15872, 22528, 48127, 26880, 23552, 40191, 11264, 64511, 32768, 40959, 8192, 51199, 51199, 8704, 43007, 37375, 47103, 12288, 61439, 62975, 20480, 59391, 53247, 65023, 29696, 14848, 16384, 41471, 15360, 11776, 26624, 60927, 48127, 53247, 16384, 55295, 51199, 2048, 36863, 26624, 58367, 8192, 35839, 15360, 16384, 32000, 11264, 65535, 11776, 42239, 27648, 29952, 46591, 26112, 16384, 29696, 59903, 45311, 49151, 4096, 47103, 43007, 59391, 26368, 12800, 21504, 44031, 24320, 16896, 32000, 65535, 53247, 24576, 36863, 61439, 43007, 45055, 58367, 32768, 26624, 38911, 7168, 53247, 56319, 8192, 49151, 40959, 57343, 26624, 7168, 12288, 33792, 8192, 3072, 24576, 57343, 40959, 48127, 8192, 51199, 43007, 62463, 28672, 16384, 52223, 60415, 28672, 9472, 9728, 24320, 62463, 55295, 3584, 31999, 18432, 20224, 36351, 13568, 6144, 21248, 52223, 36863, 40959, 64511, 39423, 35583, 52223, 17408, 2560, 9216, 34815, 12032, 7168, 22272, 57343, 45055, 16384, 28672, 53247, 34815, 34815, 53759, 26624, 19968, 28672, 57343, 40959, 43007, 1024, 40447, 34816, 47615, 13312, 65023, 2048, 27136, 1024, 62975, 12288, 45567, 31744, 35839, 63487, 36863, 32768, 49151, 18432, 8192, 41983, 53247, 19456, 60927, 62463, 17152, 58367, 49151, 56831, 21760, 5120, 8704, 26624, 7424, 64511, 12800, 43519, 29440, 33791, 54271, 31744, 27648, 44031, 8960, 58879, 65535, 20480, 2304, 61951, 13056, 48127, 35839, 8192, 20480, 49151, 30720, 30720, 46079, 20480, 11264, 20480, 50175, 28672, 33792, 53247, 30720, 24576, 40959, 10240, 56319, 61439, 17408, 57343, 52223, 8192, 37887, 18432, 22528, 45055, 25600, 20480, 43007, 12288, 65535, 34815, 47103, 11264, 54783, 56319, 10752, 50175, 40703, 50175, 12800, 62463, 65535, 17408, 61439, 55295, 4864, 35840, 20480, 24576, 47871, 22528, 18432, 34815, 63999, 47615, 52735, 11264, 55807, 52735, 4096, 40959, 28672, 59391, 10240, 34816, 17920, 19456, 39935, 14336, 6144, 13312, 40447, 22528, 25088, 49151, 23552, 18432, 31232, 62463, 48639, 51199, 10240, 49151, 45055, 59391, 27136, 13312, 17408, 45055, 18944, 15360, 32256, 2048, 57343, 26624, 33792, 61439, 46335, 48639, 65535, 46079, 36095, 43007, 7168, 55295, 58623, 10752, 56831, 48127, 61951, 27136, 13056, 17408, 37119, 13824, 8960, 24576, 56575, 42495, 50687, 7168, 53759, 47103, 62975, 31744, 19456, 49151, 61439, 28672, 12288, 14336, 31744, 8192, 61439, 8192, 37887, 16384, 20480, 38911, 15360, 8192, 24576, 59391, 39935, 45055, 65535, 38911, 32768, 53247, 20480, 4096, 11264, 36863, 15360, 8192, 28672, 61439, 49151, 15360, 27648, 53247, 36607, 39423, 56575, 35839, 26624, 36352, 63743, 49151, 51455, 2560, 45823, 38911, 53503, 18432, 2560, 6144, 28928, 3072, 63999, 14336, 45823, 31744, 39167, 65535, 43263, 38911, 54527, 24576, 12288, 45055, 53247, 16384, 64511, 65535, 23040, 59391, 52735, 61439, 25600, 8192, 10240, 33792, 7680, 2048, 13824, 44031, 29184, 30720, 55295, 28672, 24576, 38911, 8192, 61439, 1536, 30720, 4096, 65535, 16384, 51199, 40959, 9216, 16384, 48127, 28672, 30720, 47359, 27648, 18432, 26112, 55551, 39935, 43007, 60415, 40703, 31744, 44031, 7680, 57599, 60415, 15104, 57855, 53503, 4096, 36863, 23552, 32511, 55295, 36607, 30208, 46335, 15360, 3072, 32768, 49151, 12288, 56319, 57343, 12288, 49151, 41983, 53247, 20480, 65535, 4096, 22528, 64511, 57343, 6144, 38912, 17408, 20480, 41983, 16384, 11264, 32768, 65535, 49151, 56319, 16384, 61439, 55295, 11264, 45055, 32768, 64511, 11264, 36863, 19456, 21504, 37887, 16384, 7680, 17920, 45823, 31744, 34303, 51199, 29184, 22528, 36095, 65535, 48639, 51199, 9216, 49663, 45823, 62463, 27904, 13312, 20224, 46079, 24320, 20480, 36607, 7168, 60415, 28672, 36863, 65535, 47615, 48127, 6144, 40959, 34304, 43007, 7168, 55295, 57855, 16384, 56319, 51199, 62975, 27648, 12800, 14336, 39423, 13312, 9728, 24576, 58367, 45055, 49663, 12288, 51199, 47103, 63487, 32768, 22528, 54271, 65535, 31744, 12032, 13824, 30208, 10240, 62975, 7680, 36607, 20480, 24320, 42495, 23552, 15360, 28672, 58879, 44287, 48127, 3072, 46079, 41983, 58367, 24064, 9216, 16640, 37887, 18688, 11776, 27392, 61439, 49151, 16384, 32768, 57343, 39935, 40959, 57343, 32768, 24576, 34816, 65535, 45055, 50175, 4096, 47103, 40959, 57343, 26624, 7168, 12288, 33792, 8192, 3072, 24576, 55295, 36864, 41983, 65535, 44031, 36863, 57343, 24576, 12288, 49151, 57343, 21504, 7168, 8192, 23552, 62463, 53759, 63999, 27392, 12288, 15104, 32256, 10496, 4096, 19456, 50687, 35583, 39935, 63231, 37887, 33791, 50175, 14080, 63487, 3328, 27648, 5632, 1536, 17408, 53247, 40959, 14336, 22528, 51199, 33280, 33792, 53247, 26624, 18944, 26624, 54271, 36863, 38911, 62463, 36351, 30720, 44031, 10240, 62463, 65535, 24576, 63487, 59391, 8192, 40959, 26624, 30208, 57343, 31232, 27648, 44543, 14336, 4096, 40959, 52223, 18432, 60159, 61951, 16896, 58367, 48639, 55807, 20224, 3072, 5632, 22528, 2304, 58367, 7424, 38911, 25600, 30720, 50431, 27136, 22272, 37887, 3072, 53247, 60159, 15360, 62975, 57343, 8704, 44031, 31744, 8192, 20480, 45055, 27648, 30720, 45055, 20480, 11264, 20480, 50175, 28672, 31744, 49151, 24576, 16384, 33792, 4096, 51199, 57343, 12288, 51199, 45055, 65535, 30720, 12288, 17408, 40959, 21504, 16384, 38911, 8192, 61439, 36863, 45055, 12288, 56319, 57343, 9216, 49151, 38911, 49151, 12288, 61439, 63487, 12288, 54271, 45055, 64511, 30720, 14336, 20480, 44031, 16384, 11264, 28672, 57343, 38911, 45055, 4096, 50175, 47103, 65535, 36863, 24576];
    #[rustfmt::skip]
    pub const OCV_CLAHE_U16_3X2_CLIP0_0_TILES8X8: [u16; 6] = [65535, 65535, 65535, 65535, 65535, 16384];
    #[rustfmt::skip]
    pub const OCV_CLAHE_U8_16X16_CLIP2_TILES4X4: [u8; 256] = [32, 64, 175, 108, 112, 191, 96, 52, 80, 195, 112, 124, 215, 108, 80, 128, 128, 175, 48, 207, 215, 36, 207, 163, 191, 52, 239, 251, 48, 235, 191, 255, 239, 48, 143, 76, 80, 143, 48, 255, 48, 163, 80, 92, 159, 64, 32, 96, 104, 135, 251, 179, 183, 243, 155, 120, 157, 13, 207, 213, 20, 185, 155, 219, 199, 247, 104, 34, 36, 112, 247, 221, 255, 116, 48, 54, 144, 40, 16, 64, 56, 100, 207, 131, 137, 205, 124, 88, 118, 232, 171, 182, 249, 171, 135, 195, 159, 207, 64, 247, 247, 64, 207, 179, 223, 96, 16, 32, 104, 12, 239, 48, 28, 60, 175, 103, 106, 164, 76, 44, 86, 196, 143, 151, 215, 128, 100, 163, 128, 175, 32, 211, 207, 34, 167, 145, 183, 48, 239, 245, 80, 231, 207, 255, 243, 32, 139, 60, 64, 129, 44, 255, 46, 164, 108, 117, 181, 102, 64, 124, 96, 143, 255, 179, 175, 231, 128, 104, 151, 28, 207, 219, 32, 191, 159, 223, 219, 251, 112, 37, 38, 95, 243, 215, 14, 124, 72, 79, 141, 53, 24, 88, 64, 112, 223, 147, 143, 213, 104, 78, 112, 223, 159, 167, 4, 157, 136, 183, 179, 223, 76, 249, 251, 71, 227, 191, 221, 85, 20, 34, 104, 29, 251, 56, 32, 80, 191, 120, 120, 179, 80, 44, 80, 195, 112, 132, 207, 120, 96, 159, 159, 191, 48, 231, 231, 36, 191, 151, 191, 48, 239, 255, 64, 235, 207, 32];
    #[rustfmt::skip]
    pub const OCV_CLAHE_U8_1X7_CLIP0_0_TILES4X4: [u8; 7] = [128, 255, 255, 128, 128, 255, 64];
    #[rustfmt::skip]
    pub const OCV_CLAHE_U8_1X7_CLIP2_0_TILES4X1: [u8; 7] = [128, 191, 255, 128, 128, 255, 96];
    #[rustfmt::skip]
    pub const OCV_CLAHE_U8_29X30_CLIP0_0_TILES2X2: [u8; 870] = [1, 36, 151, 78, 82, 163, 54, 24, 67, 184, 119, 130, 211, 111, 85, 137, 2, 200, 215, 46, 212, 191, 245, 120, 67, 85, 183, 95, 81, 143, 113, 151, 4, 191, 196, 15, 169, 137, 181, 35, 230, 239, 64, 222, 198, 247, 114, 54, 69, 158, 66, 46, 102, 230, 177, 197, 37, 207, 193, 253, 223, 4, 116, 44, 48, 128, 21, 246, 32, 149, 84, 95, 177, 75, 51, 103, 224, 167, 181, 13, 176, 157, 214, 84, 32, 52, 149, 62, 49, 109, 78, 116, 226, 157, 163, 238, 134, 102, 146, 2, 197, 207, 30, 188, 165, 215, 78, 20, 34, 124, 31, 12, 68, 196, 143, 164, 4, 173, 160, 221, 191, 226, 82, 10, 15, 94, 243, 214, 254, 114, 49, 60, 142, 41, 18, 68, 190, 132, 147, 235, 142, 124, 178, 51, 253, 18, 116, 28, 16, 74, 44, 82, 196, 122, 128, 206, 99, 67, 109, 224, 164, 173, 252, 154, 131, 180, 44, 241, 255, 89, 251, 234, 33, 163, 109, 130, 225, 138, 128, 186, 157, 196, 48, 233, 238, 58, 210, 181, 220, 79, 16, 26, 107, 7, 240, 33, 156, 98, 112, 202, 107, 88, 144, 17, 221, 239, 79, 248, 237, 40, 10, 48, 163, 88, 94, 172, 63, 32, 73, 192, 130, 139, 218, 120, 96, 146, 10, 209, 223, 55, 219, 201, 254, 129, 74, 96, 191, 104, 91, 152, 122, 163, 15, 201, 206, 24, 176, 146, 187, 45, 239, 248, 71, 231, 208, 255, 122, 64, 76, 168, 72, 55, 110, 238, 186, 208, 46, 217, 204, 7, 232, 15, 128, 54, 58, 136, 29, 254, 39, 158, 95, 103, 185, 86, 62, 110, 232, 175, 188, 22, 184, 167, 222, 93, 40, 63, 157, 71, 58, 119, 88, 127, 237, 168, 171, 245, 141, 109, 153, 12, 206, 215, 38, 198, 173, 221, 87, 30, 42, 133, 38, 21, 76, 205, 152, 174, 13, 182, 170, 228, 200, 236, 93, 20, 23, 101, 250, 220, 6, 123, 60, 69, 151, 52, 28, 75, 200, 141, 154, 242, 151, 133, 188, 61, 7, 29, 124, 36, 24, 84, 54, 92, 203, 132, 136, 212, 105, 74, 119, 233, 171, 180, 5, 164, 139, 187, 54, 250, 9, 99, 5, 241, 42, 171, 119, 139, 234, 148, 135, 195, 166, 202, 57, 241, 244, 67, 216, 186, 229, 89, 26, 34, 117, 18, 248, 41, 166, 105, 120, 210, 117, 98, 153, 27, 229, 249, 89, 2, 243, 51, 20, 56, 169, 98, 101, 178, 71, 40, 85, 200, 138, 146, 226, 130, 103, 153, 20, 217, 231, 66, 227, 209, 8, 137, 85, 104, 201, 113, 100, 162, 132, 168, 22, 207, 211, 32, 183, 152, 195, 54, 246, 255, 83, 238, 214, 8, 132, 72, 87, 176, 84, 65, 120, 246, 196, 216, 56, 224, 212, 16, 240, 22, 134, 63, 67, 144, 37, 7, 50, 166, 102, 112, 193, 96, 70, 120, 240, 184, 198, 32, 195, 175, 230, 102, 52, 72, 167, 81, 68, 128, 97, 134, 242, 172, 177, 253, 149, 119, 161, 20, 212, 222, 49, 205, 180, 229, 97, 38, 53, 142, 50, 31, 86, 214, 162, 183, 23, 192, 179, 237, 206, 242, 100, 28, 32, 110, 3, 227, 17, 131, 69, 78, 159, 62, 36, 86, 207, 149, 164, 251, 160, 142, 198, 71, 17, 38, 133, 48, 35, 94, 63, 100, 209, 139, 144, 220, 116, 86, 127, 239, 177, 188, 15, 170, 148, 196, 64, 3, 18, 107, 15, 250, 53, 181, 128, 149, 241, 157, 146, 205, 171, 209, 67, 248, 253, 77, 224, 194, 235, 97, 33, 44, 125, 26, 1, 52, 173, 114, 130, 218, 125, 106, 163, 36, 237, 1, 99, 11, 254, 61, 27, 67, 175, 104, 110, 185, 82, 50, 92, 206, 145, 154, 233, 137, 113, 162, 29, 225, 238, 76, 235, 217, 18, 148, 95, 112, 209, 121, 109, 170, 138, 174, 32, 214, 220, 41, 189, 159, 200, 64, 255, 10, 91, 245, 223, 18, 140, 84, 96, 186, 92, 75, 129, 255, 205, 225, 67, 233, 221, 28, 248, 32, 143, 72, 78, 152, 47, 17, 57, 171, 112, 121, 198, 102, 82, 128, 248, 193, 205, 41, 202, 186, 238, 110, 62, 84, 176, 91, 80, 138, 104, 143, 253, 182, 185, 8, 156, 126, 166, 28, 222, 229, 56, 212, 190, 236, 104, 49, 63, 151, 59, 41, 96, 222, 170, 194, 33, 202, 190, 245, 214, 253, 110, 39, 41, 119, 14, 234, 23, 139, 80, 88, 166, 71, 47, 95, 215, 158, 171, 4, 167, 151, 205, 81, 28, 50, 143, 57, 45, 101, 72, 110, 220, 149, 152, 226, 123, 92, 135, 249, 187, 197, 23, 179, 156, 203, 74, 14, 28, 116, 25, 3, 63, 191, 138, 158, 251, 166, 154, 212, 182, 220, 78, 4, 8, 86, 231, 200, 244, 106, 45, 53, 134, 36, 12, 61, 184, 124, 138, 228, 136, 115, 171, 47, 245, 13, 106, 23, 8, 71, 39, 78, 185, 116, 119, 193, 89, 57, 101, 215, 154, 162, 241, 147, 122, 169, 40, 233, 247, 86, 242, 226, 28, 155, 101, 122, 218, 133, 118, 181];
    #[rustfmt::skip]
    pub const OCV_CLAHE_U8_29X31_CLIP2_0_TILES3X4: [u8; 899] = [6, 43, 159, 81, 90, 168, 61, 31, 71, 188, 122, 132, 213, 109, 84, 138, 6, 197, 217, 48, 213, 190, 248, 118, 67, 88, 187, 96, 81, 145, 20, 119, 159, 12, 194, 203, 20, 177, 146, 182, 40, 236, 244, 66, 224, 197, 249, 113, 55, 72, 159, 64, 45, 104, 232, 178, 203, 38, 212, 197, 252, 136, 229, 12, 125, 49, 52, 136, 26, 251, 36, 153, 87, 96, 178, 76, 53, 102, 229, 168, 180, 14, 175, 156, 216, 82, 31, 54, 153, 58, 46, 113, 243, 81, 125, 235, 165, 168, 246, 142, 106, 151, 8, 200, 209, 30, 186, 167, 215, 78, 23, 38, 123, 29, 11, 70, 198, 144, 167, 6, 174, 162, 223, 104, 194, 235, 90, 14, 20, 99, 249, 216, 254, 119, 53, 62, 146, 43, 21, 70, 185, 133, 148, 237, 142, 121, 180, 51, 252, 18, 118, 26, 12, 75, 214, 48, 88, 201, 131, 135, 211, 103, 70, 111, 231, 165, 175, 252, 154, 130, 178, 43, 244, 255, 88, 251, 234, 33, 163, 110, 131, 227, 141, 128, 190, 65, 162, 199, 50, 240, 244, 62, 212, 182, 221, 80, 19, 28, 107, 9, 242, 32, 154, 95, 111, 202, 106, 88, 145, 16, 222, 239, 79, 249, 236, 43, 176, 11, 49, 164, 90, 94, 174, 66, 36, 75, 193, 130, 141, 218, 118, 94, 145, 12, 206, 223, 56, 219, 200, 254, 126, 75, 96, 191, 106, 92, 154, 30, 126, 162, 17, 200, 208, 28, 178, 148, 187, 46, 241, 248, 73, 230, 204, 252, 119, 60, 78, 167, 74, 55, 111, 237, 186, 209, 46, 215, 203, 8, 140, 236, 16, 129, 54, 58, 139, 30, 254, 39, 157, 94, 104, 184, 84, 58, 110, 232, 173, 187, 22, 183, 165, 222, 93, 41, 64, 156, 71, 59, 117, 253, 85, 128, 240, 166, 169, 248, 141, 109, 152, 13, 204, 213, 38, 194, 172, 218, 90, 28, 43, 134, 39, 20, 78, 202, 151, 173, 12, 179, 166, 230, 106, 196, 239, 88, 18, 24, 100, 252, 220, 7, 123, 56, 68, 147, 47, 26, 77, 197, 141, 154, 242, 148, 130, 186, 59, 8, 30, 125, 35, 23, 84, 223, 49, 87, 203, 128, 133, 212, 104, 72, 114, 234, 168, 178, 5, 159, 138, 185, 49, 249, 12, 100, 6, 240, 44, 170, 116, 137, 237, 145, 130, 194, 78, 162, 203, 55, 243, 246, 64, 217, 185, 226, 87, 24, 35, 114, 14, 247, 41, 162, 109, 119, 208, 116, 98, 153, 27, 229, 250, 91, 6, 246, 55, 184, 16, 54, 166, 96, 100, 178, 71, 39, 81, 197, 136, 146, 225, 126, 105, 151, 18, 214, 231, 65, 226, 208, 10, 136, 85, 104, 199, 114, 101, 164, 42, 129, 166, 23, 208, 212, 34, 184, 153, 193, 52, 246, 255, 81, 237, 213, 9, 131, 70, 88, 176, 83, 64, 119, 247, 196, 216, 57, 226, 213, 20, 151, 242, 23, 136, 61, 66, 146, 37, 8, 46, 165, 103, 112, 193, 92, 68, 118, 239, 180, 199, 31, 195, 176, 232, 103, 52, 72, 168, 82, 70, 129, 8, 96, 137, 246, 174, 179, 253, 151, 120, 159, 20, 214, 223, 46, 205, 179, 230, 95, 39, 52, 144, 47, 30, 87, 214, 162, 186, 23, 193, 181, 240, 120, 207, 246, 100, 27, 33, 112, 5, 230, 14, 134, 67, 76, 157, 57, 37, 84, 210, 150, 164, 253, 158, 142, 200, 69, 18, 39, 135, 46, 34, 98, 229, 61, 101, 212, 142, 148, 223, 120, 85, 128, 243, 179, 188, 13, 169, 148, 199, 61, 8, 20, 108, 15, 251, 54, 182, 130, 153, 247, 158, 147, 208, 89, 174, 212, 67, 249, 252, 78, 229, 197, 238, 99, 35, 44, 126, 23, 5, 52, 171, 116, 133, 220, 127, 106, 166, 37, 240, 6, 106, 12, 252, 61, 203, 26, 66, 180, 109, 112, 188, 80, 49, 92, 211, 148, 157, 238, 137, 114, 163, 27, 232, 242, 75, 239, 220, 20, 151, 97, 120, 216, 129, 113, 180, 50, 141, 179, 32, 218, 222, 41, 193, 162, 204, 63, 255, 11, 90, 247, 228, 17, 141, 83, 96, 190, 93, 75, 133, 255, 211, 230, 68, 240, 228, 28, 166, 249, 32, 147, 71, 75, 158, 46, 15, 56, 178, 113, 123, 205, 104, 80, 131, 251, 197, 215, 44, 210, 192, 244, 116, 62, 86, 184, 96, 81, 145, 16, 106, 146, 254, 184, 186, 9, 162, 129, 172, 29, 226, 236, 57, 218, 195, 243, 107, 50, 67, 155, 61, 43, 98, 232, 179, 202, 33, 211, 197, 250, 132, 215, 254, 109, 38, 41, 121, 13, 240, 23, 144, 78, 88, 172, 72, 49, 97, 223, 165, 181, 8, 175, 155, 216, 84, 26, 50, 148, 60, 43, 109, 245, 67, 108, 221, 152, 157, 230, 126, 92, 137, 252, 194, 203, 23, 186, 162, 213, 79, 16, 30, 123, 24, 6, 67, 201, 143, 167, 254, 175, 160, 230, 99, 183, 220, 71, 6, 9, 79, 235, 204, 247, 107, 44, 55, 138, 36, 13, 66, 197, 132, 144, 241, 141, 120, 183, 48, 251, 14, 115, 20, 9, 77, 221, 38, 70, 185, 113, 119, 197, 85, 57, 98, 222, 160, 170, 248, 152, 128, 184, 43, 246, 255, 92, 251, 241, 29, 164, 109, 130, 240, 139, 125, 194, 67];
    #[rustfmt::skip]
    pub const OCV_CLAHE_U8_30X29_CLIP0_0_TILES2X2: [u8; 870] = [1, 37, 148, 76, 81, 159, 54, 26, 68, 182, 117, 127, 209, 109, 85, 135, 2, 197, 213, 46, 208, 189, 244, 119, 65, 85, 181, 94, 80, 110, 148, 4, 188, 192, 15, 166, 136, 178, 36, 228, 238, 65, 221, 195, 245, 112, 52, 68, 157, 64, 45, 101, 230, 174, 193, 36, 203, 190, 222, 4, 114, 44, 48, 125, 21, 246, 34, 146, 84, 95, 174, 74, 50, 102, 224, 164, 178, 13, 173, 156, 211, 83, 30, 49, 148, 58, 47, 76, 114, 225, 154, 159, 237, 133, 102, 143, 2, 194, 205, 30, 186, 161, 212, 77, 20, 34, 123, 29, 13, 67, 192, 141, 160, 4, 169, 158, 188, 225, 81, 10, 15, 94, 243, 214, 254, 112, 49, 60, 141, 41, 17, 68, 187, 131, 144, 235, 140, 123, 176, 48, 252, 17, 115, 26, 15, 44, 81, 192, 120, 125, 204, 99, 68, 108, 223, 160, 171, 252, 152, 128, 177, 43, 240, 255, 89, 251, 234, 32, 159, 107, 128, 226, 137, 125, 154, 192, 48, 232, 237, 60, 209, 178, 220, 78, 16, 27, 106, 7, 239, 33, 154, 97, 110, 199, 106, 88, 143, 16, 219, 238, 79, 248, 236, 10, 48, 159, 88, 94, 170, 64, 34, 73, 189, 128, 137, 218, 118, 96, 143, 11, 206, 222, 54, 218, 198, 254, 126, 73, 95, 189, 103, 90, 120, 159, 15, 199, 204, 26, 174, 143, 185, 45, 238, 248, 71, 230, 205, 254, 121, 62, 75, 165, 72, 53, 109, 237, 183, 204, 45, 215, 200, 232, 15, 125, 54, 60, 136, 30, 254, 40, 155, 95, 102, 183, 85, 61, 109, 232, 172, 186, 21, 182, 164, 221, 91, 38, 60, 156, 70, 55, 88, 125, 237, 166, 170, 245, 140, 108, 151, 12, 205, 214, 38, 196, 171, 220, 87, 29, 42, 132, 38, 20, 75, 202, 150, 171, 13, 180, 166, 199, 236, 93, 21, 25, 101, 251, 220, 7, 122, 60, 68, 150, 51, 27, 74, 198, 140, 153, 241, 150, 132, 186, 57, 6, 28, 123, 35, 22, 54, 93, 203, 132, 135, 212, 105, 74, 118, 233, 171, 179, 5, 162, 138, 186, 53, 250, 9, 98, 5, 241, 41, 169, 117, 138, 233, 147, 133, 166, 202, 58, 241, 244, 67, 216, 186, 229, 89, 26, 34, 116, 18, 248, 41, 165, 104, 119, 208, 115, 97, 152, 25, 227, 249, 88, 2, 242, 20, 58, 168, 98, 100, 177, 70, 41, 85, 200, 137, 145, 226, 129, 103, 152, 20, 215, 230, 65, 226, 207, 7, 136, 82, 103, 199, 112, 98, 132, 168, 24, 207, 211, 33, 182, 152, 195, 55, 247, 255, 82, 238, 213, 7, 131, 71, 85, 175, 82, 64, 118, 245, 193, 213, 55, 222, 209, 240, 24, 134, 63, 67, 144, 38, 8, 50, 166, 102, 111, 193, 95, 69, 119, 240, 183, 196, 31, 193, 174, 229, 100, 50, 70, 166, 78, 66, 97, 134, 243, 173, 177, 254, 149, 120, 162, 21, 212, 221, 49, 205, 180, 229, 96, 38, 52, 142, 49, 31, 84, 211, 160, 182, 22, 189, 177, 206, 243, 100, 28, 32, 110, 4, 229, 17, 132, 68, 77, 160, 61, 35, 85, 206, 149, 163, 252, 159, 141, 196, 68, 15, 37, 133, 46, 33, 63, 99, 210, 139, 144, 221, 116, 85, 129, 240, 178, 188, 15, 171, 147, 196, 63, 3, 18, 106, 15, 251, 52, 180, 125, 148, 241, 156, 144, 172, 210, 66, 250, 254, 78, 225, 196, 237, 97, 33, 44, 126, 26, 1, 52, 174, 113, 129, 216, 125, 105, 163, 35, 235, 2, 96, 10, 254, 28, 66, 176, 105, 111, 187, 82, 51, 93, 207, 146, 155, 235, 138, 112, 163, 29, 223, 238, 73, 235, 215, 17, 146, 90, 110, 208, 119, 107, 139, 176, 31, 214, 221, 42, 192, 163, 203, 64, 255, 10, 90, 246, 222, 17, 140, 81, 94, 186, 89, 72, 128, 255, 203, 220, 66, 230, 217, 249, 31, 144, 71, 79, 154, 48, 18, 58, 174, 113, 121, 201, 102, 80, 129, 250, 192, 205, 41, 202, 185, 237, 108, 60, 79, 178, 87, 74, 105, 144, 254, 183, 188, 10, 159, 130, 169, 29, 222, 230, 56, 211, 191, 237, 103, 49, 63, 152, 58, 41, 92, 218, 170, 192, 33, 201, 188, 214, 254, 112, 39, 42, 122, 15, 237, 23, 140, 80, 87, 168, 69, 47, 92, 212, 159, 174, 4, 169, 151, 205, 75, 26, 49, 143, 57, 44, 71, 112, 221, 152, 154, 230, 126, 92, 136, 250, 190, 198, 23, 180, 158, 204, 70, 14, 28, 115, 24, 3, 63, 189, 137, 158, 252, 167, 153, 183, 221, 79, 5, 10, 86, 234, 203, 245, 107, 46, 54, 135, 35, 12, 60, 184, 124, 139, 224, 136, 114, 174, 46, 246, 12, 105, 22, 6, 39, 79, 188, 118, 122, 197, 89, 58, 102, 216, 156, 165, 243, 148, 122, 172, 40, 233, 248, 83, 244, 222, 29, 155, 99, 121, 215, 133, 116, 152, 188, 42, 226, 230, 52, 199, 169, 210, 72, 11, 19, 98, 1, 231, 26, 151, 88, 102, 195, 97, 81, 138, 7, 209, 231, 72, 241, 225];
    #[rustfmt::skip]
    pub const OCV_CLAHE_U8_30X29_CLIP40_0_TILES8X8: [u8; 870] = [16, 64, 191, 104, 104, 195, 80, 40, 72, 195, 112, 124, 215, 108, 80, 136, 8, 215, 239, 72, 215, 183, 255, 128, 80, 108, 223, 128, 96, 128, 191, 48, 219, 223, 24, 207, 151, 191, 48, 239, 251, 48, 235, 191, 255, 128, 80, 112, 167, 80, 52, 112, 243, 183, 227, 48, 255, 223, 239, 48, 159, 72, 72, 136, 32, 255, 40, 159, 80, 92, 159, 64, 32, 104, 247, 179, 207, 28, 175, 147, 223, 96, 32, 60, 159, 80, 48, 104, 151, 251, 185, 189, 243, 143, 111, 151, 9, 207, 213, 20, 185, 155, 218, 88, 32, 52, 137, 34, 13, 72, 193, 138, 165, 12, 184, 161, 207, 247, 112, 30, 28, 108, 247, 221, 255, 114, 48, 54, 144, 40, 16, 66, 187, 134, 144, 237, 132, 114, 167, 46, 251, 16, 128, 26, 12, 56, 112, 223, 141, 143, 205, 120, 76, 116, 232, 171, 182, 249, 171, 135, 185, 46, 242, 255, 78, 243, 225, 32, 156, 102, 133, 219, 154, 134, 159, 223, 80, 247, 247, 56, 207, 179, 223, 92, 16, 32, 104, 12, 239, 40, 167, 84, 96, 179, 80, 60, 143, 12, 199, 223, 64, 243, 215, 24, 72, 171, 106, 110, 163, 64, 35, 80, 196, 143, 151, 215, 128, 100, 152, 12, 201, 211, 48, 205, 190, 255, 120, 62, 88, 187, 107, 86, 128, 167, 32, 205, 203, 28, 167, 145, 183, 46, 239, 245, 80, 231, 207, 253, 116, 58, 64, 161, 60, 46, 104, 237, 187, 207, 64, 217, 203, 231, 32, 143, 62, 64, 126, 40, 255, 44, 164, 108, 117, 181, 102, 64, 116, 233, 176, 191, 16, 183, 167, 231, 103, 50, 84, 171, 105, 82, 80, 143, 255, 167, 167, 231, 128, 104, 151, 24, 207, 219, 32, 191, 159, 223, 104, 28, 48, 132, 32, 12, 96, 223, 159, 187, 32, 207, 175, 203, 251, 96, 30, 34, 88, 243, 215, 6, 123, 72, 79, 141, 53, 24, 83, 203, 143, 159, 251, 153, 138, 203, 68, 10, 36, 135, 52, 28, 56, 96, 215, 133, 132, 211, 96, 72, 108, 223, 159, 167, 4, 157, 136, 185, 52, 253, 8, 106, 4, 245, 48, 177, 124, 139, 247, 143, 128, 163, 219, 76, 249, 251, 58, 227, 182, 221, 82, 20, 34, 104, 29, 251, 50, 169, 115, 131, 211, 124, 108, 171, 35, 229, 255, 80, 12, 243, 16, 80, 191, 104, 104, 167, 64, 32, 72, 191, 112, 132, 207, 120, 96, 159, 40, 219, 239, 68, 223, 203, 32, 147, 72, 88, 175, 96, 64, 135, 183, 28, 219, 225, 26, 183, 149, 189, 46, 243, 255, 68, 239, 215, 19, 140, 80, 96, 186, 88, 72, 135, 249, 185, 205, 44, 215, 191, 239, 24, 143, 66, 68, 151, 40, 12, 44, 155, 88, 98, 191, 92, 72, 122, 243, 189, 199, 40, 191, 175, 231, 106, 52, 68, 175, 72, 56, 88, 143, 255, 179, 187, 255, 175, 128, 165, 24, 215, 228, 42, 221, 187, 241, 106, 51, 68, 144, 54, 35, 96, 220, 165, 197, 28, 215, 191, 191, 255, 112, 32, 40, 112, 16, 239, 24, 143, 64, 80, 151, 60, 32, 96, 231, 155, 175, 255, 151, 128, 207, 80, 16, 44, 143, 64, 32, 60, 108, 207, 148, 159, 220, 128, 95, 136, 248, 191, 200, 10, 178, 151, 208, 72, 10, 24, 113, 12, 249, 56, 178, 124, 152, 255, 171, 147, 167, 207, 72, 251, 255, 86, 231, 205, 239, 98, 32, 40, 132, 30, 8, 54, 171, 114, 120, 215, 112, 96, 151, 32, 239, 6, 120, 16, 255, 20, 76, 187, 111, 118, 184, 104, 60, 100, 216, 155, 167, 235, 158, 124, 171, 30, 224, 235, 59, 225, 208, 16, 143, 92, 126, 215, 147, 124, 128, 191, 48, 219, 223, 36, 191, 163, 207, 76, 255, 16, 88, 251, 223, 24, 152, 68, 80, 163, 64, 44, 128, 255, 191, 219, 64, 239, 207, 247, 40, 139, 79, 88, 146, 52, 21, 64, 178, 124, 133, 199, 114, 88, 140, 255, 189, 199, 36, 193, 178, 243, 109, 52, 79, 179, 97, 74, 96, 136, 255, 179, 183, 14, 159, 134, 167, 26, 215, 225, 64, 219, 199, 245, 108, 50, 56, 153, 52, 38, 96, 227, 175, 193, 48, 201, 187, 199, 255, 112, 37, 46, 115, 36, 245, 28, 142, 80, 95, 165, 92, 60, 112, 229, 172, 187, 12, 179, 163, 227, 94, 36, 65, 147, 83, 62, 48, 112, 223, 143, 151, 223, 128, 96, 136, 255, 175, 195, 16, 183, 159, 223, 104, 28, 48, 132, 32, 12, 96, 215, 144, 163, 255, 179, 151, 179, 227, 76, 15, 24, 79, 243, 206, 249, 112, 48, 64, 130, 47, 20, 83, 201, 133, 151, 241, 143, 128, 203, 62, 249, 16, 108, 36, 8, 48, 88, 199, 122, 128, 193, 96, 64, 104, 215, 151, 167, 243, 153, 128, 185, 48, 237, 255, 84, 247, 231, 40, 169, 100, 122, 215, 140, 112, 167, 211, 68, 240, 241, 47, 203, 168, 211, 73, 12, 25, 94, 9, 227, 35, 157, 85, 96, 190, 94, 78, 147, 12, 195, 225, 60, 239, 219];
    #[rustfmt::skip]
    pub const OCV_CLAHE_U8_30X30_CLIP0_0_TILES2X2: [u8; 900] = [1, 37, 152, 78, 83, 163, 56, 26, 69, 184, 120, 130, 212, 111, 85, 136, 2, 199, 214, 46, 210, 190, 245, 118, 65, 84, 180, 92, 79, 141, 113, 152, 5, 192, 196, 16, 170, 139, 182, 36, 230, 240, 65, 222, 197, 246, 112, 54, 69, 158, 64, 45, 100, 229, 175, 195, 35, 204, 192, 252, 223, 5, 117, 44, 49, 129, 23, 248, 34, 150, 84, 95, 177, 76, 51, 102, 223, 166, 180, 13, 174, 156, 212, 83, 29, 51, 146, 59, 48, 107, 78, 117, 227, 158, 163, 239, 136, 104, 147, 2, 196, 208, 31, 188, 164, 214, 77, 20, 34, 124, 29, 12, 67, 194, 141, 162, 3, 170, 159, 219, 192, 227, 83, 10, 16, 95, 245, 215, 255, 114, 50, 61, 143, 42, 18, 68, 190, 131, 145, 235, 139, 122, 177, 50, 252, 17, 113, 25, 15, 73, 44, 83, 196, 124, 129, 207, 101, 69, 111, 224, 163, 174, 252, 154, 131, 180, 43, 241, 255, 89, 250, 233, 32, 161, 107, 127, 224, 135, 125, 184, 158, 196, 49, 233, 239, 60, 212, 182, 221, 79, 17, 27, 108, 8, 240, 33, 156, 97, 111, 201, 105, 87, 143, 16, 219, 238, 78, 246, 236, 39, 10, 49, 163, 90, 95, 173, 65, 34, 75, 193, 130, 140, 218, 120, 96, 145, 10, 208, 222, 56, 216, 199, 254, 126, 73, 93, 190, 101, 90, 150, 124, 163, 16, 202, 207, 26, 178, 147, 188, 45, 240, 248, 72, 230, 208, 254, 122, 62, 76, 168, 71, 54, 109, 237, 184, 205, 45, 214, 202, 7, 233, 16, 128, 56, 59, 138, 30, 255, 41, 158, 95, 103, 184, 86, 61, 110, 232, 174, 188, 22, 182, 165, 221, 91, 39, 60, 156, 69, 57, 117, 89, 128, 238, 168, 171, 247, 142, 110, 153, 11, 207, 214, 38, 197, 173, 221, 87, 28, 42, 131, 37, 20, 75, 203, 150, 171, 12, 179, 167, 228, 200, 237, 93, 22, 25, 102, 251, 221, 7, 124, 60, 69, 150, 51, 27, 75, 198, 139, 153, 242, 149, 130, 186, 58, 7, 26, 122, 34, 22, 82, 55, 92, 203, 133, 136, 212, 106, 75, 119, 234, 172, 180, 5, 163, 138, 186, 54, 249, 9, 97, 5, 241, 41, 169, 117, 137, 232, 145, 132, 193, 166, 203, 57, 242, 245, 68, 216, 187, 229, 89, 26, 34, 116, 18, 247, 41, 165, 104, 119, 209, 115, 97, 152, 25, 228, 247, 87, 1, 243, 49, 20, 57, 168, 97, 100, 178, 71, 41, 85, 200, 136, 145, 226, 129, 103, 152, 20, 215, 230, 64, 226, 207, 8, 135, 83, 103, 199, 112, 98, 160, 130, 167, 23, 207, 210, 33, 182, 152, 195, 55, 246, 255, 82, 239, 213, 8, 130, 70, 86, 174, 82, 63, 118, 246, 194, 214, 54, 222, 210, 15, 240, 23, 133, 62, 67, 142, 38, 8, 51, 164, 102, 111, 192, 94, 69, 118, 240, 181, 196, 30, 192, 174, 229, 102, 49, 69, 164, 78, 66, 126, 95, 132, 243, 172, 176, 254, 147, 118, 160, 20, 212, 221, 48, 204, 179, 229, 96, 38, 52, 141, 48, 29, 85, 212, 159, 180, 20, 188, 176, 236, 205, 242, 98, 28, 33, 109, 4, 229, 16, 129, 67, 77, 158, 60, 35, 85, 206, 147, 162, 251, 158, 140, 195, 68, 15, 36, 132, 44, 32, 92, 61, 97, 208, 136, 141, 219, 113, 84, 126, 240, 176, 187, 14, 169, 145, 195, 62, 3, 18, 107, 13, 251, 51, 179, 126, 146, 242, 154, 143, 202, 170, 208, 66, 248, 253, 76, 224, 194, 236, 95, 33, 43, 123, 25, 1, 51, 171, 113, 128, 217, 124, 107, 161, 35, 236, 1, 98, 9, 254, 58, 26, 65, 173, 103, 108, 184, 80, 51, 91, 204, 142, 152, 233, 134, 111, 160, 27, 223, 238, 74, 233, 216, 17, 145, 93, 112, 207, 120, 110, 168, 134, 172, 32, 213, 219, 42, 188, 158, 199, 62, 255, 9, 88, 246, 222, 16, 137, 80, 95, 184, 90, 73, 128, 255, 202, 222, 65, 230, 219, 24, 247, 32, 139, 70, 76, 150, 46, 16, 57, 170, 110, 118, 197, 101, 79, 126, 248, 189, 203, 41, 198, 184, 238, 111, 58, 79, 175, 88, 76, 136, 102, 139, 253, 179, 184, 8, 154, 124, 164, 28, 221, 229, 55, 211, 187, 236, 104, 46, 60, 150, 56, 40, 95, 220, 168, 189, 31, 198, 186, 246, 213, 253, 108, 39, 42, 117, 12, 235, 23, 136, 78, 85, 163, 68, 45, 92, 214, 155, 169, 5, 164, 150, 204, 77, 24, 45, 142, 53, 42, 102, 70, 108, 219, 146, 150, 228, 120, 90, 130, 248, 186, 194, 22, 177, 153, 201, 71, 11, 26, 115, 22, 3, 60, 187, 136, 155, 252, 163, 152, 211, 179, 219, 76, 5, 8, 84, 231, 198, 244, 104, 44, 52, 130, 35, 10, 58, 181, 121, 136, 226, 133, 114, 170, 43, 246, 10, 108, 19, 6, 67, 39, 76, 184, 113, 117, 193, 86, 57, 99, 214, 152, 159, 242, 144, 119, 167, 39, 232, 247, 84, 244, 224, 26, 153, 102, 121, 216, 131, 117, 178, 146, 184, 42, 224, 228, 51, 195, 164, 209, 71, 10, 17, 97, 1, 230, 24, 147, 89, 103, 192, 99, 82, 137, 8, 211, 231, 74, 241, 227, 34];
    #[rustfmt::skip]
    pub const OCV_CLAHE_U8_32X32_CLIP0_0_TILES2X2: [u8; 1024] = [1, 37, 147, 77, 81, 159, 54, 25, 67, 181, 117, 127, 209, 110, 85, 134, 2, 197, 213, 45, 209, 188, 244, 119, 66, 86, 179, 94, 79, 142, 22, 229, 111, 147, 4, 188, 192, 15, 165, 134, 177, 36, 228, 237, 64, 221, 195, 245, 112, 53, 68, 156, 65, 44, 101, 228, 175, 194, 35, 203, 189, 253, 132, 84, 222, 4, 114, 44, 48, 125, 21, 245, 33, 145, 84, 94, 174, 75, 50, 102, 222, 164, 178, 12, 174, 155, 211, 83, 31, 50, 146, 59, 46, 109, 242, 193, 77, 114, 225, 154, 159, 236, 131, 101, 142, 2, 194, 204, 30, 185, 161, 212, 77, 20, 34, 123, 30, 11, 67, 192, 142, 161, 3, 169, 157, 219, 99, 49, 188, 225, 81, 10, 15, 93, 242, 212, 253, 112, 49, 60, 140, 41, 17, 68, 187, 130, 144, 233, 140, 122, 176, 48, 253, 17, 114, 26, 13, 74, 209, 160, 44, 81, 192, 120, 125, 203, 98, 67, 108, 223, 160, 170, 251, 152, 128, 177, 43, 240, 255, 90, 251, 233, 32, 159, 109, 128, 224, 136, 125, 183, 65, 16, 154, 192, 48, 231, 236, 59, 208, 177, 219, 78, 16, 26, 106, 8, 239, 33, 154, 97, 111, 199, 107, 89, 143, 15, 219, 238, 78, 247, 235, 39, 174, 127, 10, 48, 159, 88, 93, 169, 63, 33, 73, 189, 127, 136, 217, 118, 95, 143, 10, 206, 221, 55, 217, 198, 254, 126, 74, 95, 188, 103, 91, 150, 30, 237, 120, 159, 15, 198, 203, 25, 173, 142, 184, 45, 238, 247, 71, 229, 205, 254, 120, 62, 76, 165, 72, 54, 110, 236, 183, 204, 44, 213, 200, 6, 140, 94, 231, 15, 125, 54, 59, 134, 29, 253, 40, 155, 94, 103, 182, 85, 61, 109, 231, 172, 185, 22, 181, 164, 220, 92, 39, 60, 155, 69, 56, 117, 251, 203, 88, 125, 236, 165, 168, 245, 139, 108, 150, 11, 204, 213, 38, 195, 171, 220, 88, 28, 42, 132, 38, 20, 75, 202, 150, 170, 11, 178, 166, 227, 107, 59, 198, 236, 92, 21, 24, 100, 250, 219, 7, 122, 60, 68, 148, 51, 27, 75, 197, 138, 152, 242, 148, 130, 184, 58, 6, 27, 123, 34, 22, 83, 217, 169, 54, 92, 202, 130, 133, 211, 105, 74, 118, 233, 170, 178, 5, 162, 137, 185, 53, 249, 8, 99, 5, 241, 40, 168, 118, 137, 233, 145, 132, 192, 73, 26, 164, 202, 57, 241, 244, 66, 216, 185, 228, 89, 26, 34, 115, 18, 248, 41, 164, 105, 120, 209, 116, 98, 151, 24, 227, 248, 89, 2, 243, 48, 182, 136, 20, 57, 168, 97, 100, 177, 71, 41, 84, 199, 136, 144, 226, 128, 103, 151, 20, 215, 230, 64, 226, 207, 7, 135, 83, 104, 198, 113, 100, 159, 38, 247, 130, 167, 23, 207, 211, 33, 181, 151, 195, 55, 246, 255, 82, 239, 214, 8, 130, 71, 86, 174, 82, 62, 119, 246, 193, 214, 54, 223, 210, 15, 149, 103, 241, 23, 132, 62, 66, 142, 37, 8, 50, 165, 102, 110, 192, 95, 69, 119, 241, 181, 196, 30, 192, 172, 229, 102, 49, 70, 164, 78, 65, 126, 6, 214, 96, 132, 244, 172, 176, 254, 147, 118, 161, 20, 213, 221, 48, 205, 179, 229, 97, 37, 52, 140, 48, 29, 85, 213, 159, 179, 20, 187, 174, 237, 117, 69, 207, 244, 99, 28, 32, 109, 4, 229, 17, 130, 68, 77, 158, 60, 35, 85, 207, 147, 162, 251, 158, 139, 195, 68, 15, 35, 131, 43, 31, 93, 226, 178, 62, 99, 210, 138, 143, 220, 115, 85, 127, 241, 178, 187, 14, 170, 145, 195, 62, 4, 18, 107, 14, 250, 51, 177, 127, 146, 242, 154, 142, 203, 83, 34, 172, 210, 66, 249, 254, 76, 225, 196, 237, 97, 33, 44, 125, 26, 2, 51, 172, 115, 128, 218, 126, 107, 161, 33, 237, 2, 98, 10, 253, 58, 193, 145, 28, 65, 176, 104, 109, 186, 81, 51, 93, 207, 144, 154, 235, 136, 112, 161, 28, 225, 239, 74, 236, 217, 17, 144, 93, 113, 208, 122, 110, 168, 49, 1, 138, 176, 32, 215, 220, 43, 192, 161, 203, 62, 255, 10, 91, 247, 223, 17, 138, 81, 95, 183, 92, 73, 128, 255, 204, 223, 63, 232, 220, 24, 159, 112, 249, 32, 143, 72, 77, 153, 47, 17, 57, 173, 111, 121, 201, 103, 79, 128, 249, 191, 206, 40, 202, 183, 239, 111, 59, 80, 173, 88, 76, 135, 15, 222, 104, 143, 254, 182, 187, 9, 157, 127, 168, 29, 222, 231, 56, 213, 189, 238, 105, 46, 60, 150, 56, 39, 95, 221, 168, 189, 29, 198, 185, 246, 126, 79, 215, 254, 109, 38, 43, 119, 13, 237, 24, 139, 79, 87, 166, 70, 45, 94, 216, 156, 170, 6, 166, 149, 205, 77, 24, 45, 140, 54, 41, 102, 236, 188, 72, 109, 220, 149, 153, 229, 124, 92, 134, 250, 188, 198, 22, 179, 155, 204, 72, 13, 26, 117, 22, 5, 60, 186, 135, 155, 251, 163, 151, 212, 92, 44, 182, 220, 77, 5, 9, 85, 234, 203, 245, 105, 44, 53, 132, 35, 12, 59, 182, 124, 137, 227, 133, 116, 169, 42, 246, 12, 108, 19, 8, 67, 202, 154, 38, 77, 187, 116, 119, 196, 89, 57, 101, 216, 154, 163, 244, 146, 123, 169, 38, 234, 248, 83, 244, 225, 25, 152, 102, 123, 218, 130, 119, 176, 57, 11, 149, 187, 43, 226, 229, 51, 200, 168, 212, 73, 11, 19, 99, 2, 233, 25, 148, 90, 104, 194, 100, 82, 136, 9, 212, 233, 74, 242, 228, 32, 166, 122, 5, 43, 153, 82, 85, 161, 54, 24, 68, 183, 122, 128, 210, 113, 88, 135, 4, 200, 214, 49, 210, 191, 247, 120, 67, 89, 183, 98, 85, 143, 22, 232, 116, 153, 9, 192, 196, 17, 165, 134, 178, 39, 232, 239, 66, 223, 199, 246, 116, 55, 71, 159, 65, 47, 104, 230, 176, 199, 39, 208, 195, 254, 133, 88];
    #[rustfmt::skip]
    pub const OCV_CLAHE_U8_32X32_CLIP2_0_TILES4X4: [u8; 1024] = [8, 48, 159, 88, 92, 170, 61, 28, 72, 188, 122, 129, 211, 110, 86, 132, 4, 193, 212, 48, 203, 181, 244, 116, 68, 88, 183, 98, 84, 147, 24, 231, 124, 159, 12, 195, 199, 22, 173, 144, 183, 42, 234, 240, 60, 226, 198, 246, 110, 54, 71, 152, 64, 44, 99, 227, 173, 198, 39, 212, 199, 255, 139, 88, 227, 12, 128, 52, 56, 137, 26, 250, 36, 155, 86, 94, 175, 76, 52, 98, 225, 162, 174, 16, 163, 148, 210, 82, 32, 57, 148, 64, 48, 120, 247, 203, 88, 128, 231, 163, 171, 242, 140, 108, 149, 8, 200, 207, 28, 188, 164, 212, 76, 22, 36, 120, 28, 12, 69, 189, 139, 165, 7, 173, 163, 223, 108, 52, 195, 231, 92, 16, 24, 102, 249, 216, 255, 119, 51, 58, 143, 43, 20, 68, 183, 129, 142, 235, 131, 117, 171, 50, 251, 20, 120, 28, 12, 76, 219, 167, 50, 90, 198, 133, 137, 206, 103, 73, 111, 228, 164, 171, 250, 156, 129, 177, 42, 240, 255, 89, 248, 232, 33, 159, 110, 130, 226, 140, 128, 190, 68, 16, 159, 196, 52, 237, 241, 63, 211, 181, 222, 82, 18, 26, 105, 12, 240, 34, 152, 95, 108, 198, 103, 88, 140, 16, 220, 240, 80, 249, 236, 44, 178, 129, 12, 50, 165, 92, 96, 172, 66, 35, 76, 191, 128, 137, 216, 122, 96, 144, 12, 203, 221, 57, 216, 196, 253, 127, 76, 97, 191, 110, 93, 154, 32, 239, 126, 163, 18, 199, 203, 26, 175, 144, 186, 47, 238, 246, 72, 230, 204, 253, 122, 61, 78, 166, 74, 55, 110, 237, 185, 208, 46, 218, 203, 10, 141, 96, 234, 16, 127, 54, 58, 137, 30, 253, 43, 157, 96, 103, 180, 90, 62, 110, 231, 172, 188, 24, 184, 166, 221, 94, 40, 65, 158, 74, 62, 122, 254, 210, 85, 125, 237, 163, 167, 248, 138, 107, 150, 14, 201, 210, 40, 194, 170, 218, 92, 30, 43, 138, 36, 21, 78, 203, 152, 175, 14, 180, 168, 233, 113, 67, 196, 236, 86, 18, 22, 99, 250, 219, 8, 122, 61, 70, 144, 54, 30, 79, 197, 143, 158, 245, 153, 136, 191, 59, 8, 30, 125, 36, 24, 84, 226, 172, 48, 84, 199, 124, 131, 210, 102, 74, 114, 231, 164, 172, 8, 160, 138, 188, 52, 252, 13, 107, 4, 242, 41, 174, 120, 140, 238, 144, 128, 191, 80, 28, 160, 199, 53, 243, 247, 62, 214, 185, 224, 90, 26, 36, 116, 22, 248, 44, 163, 109, 124, 212, 118, 101, 155, 26, 231, 250, 91, 7, 244, 53, 185, 133, 17, 54, 164, 91, 99, 175, 68, 42, 82, 197, 134, 142, 222, 130, 108, 153, 20, 215, 229, 65, 225, 210, 8, 137, 86, 108, 198, 117, 100, 166, 42, 248, 127, 164, 22, 207, 211, 33, 182, 151, 193, 56, 245, 255, 84, 240, 215, 11, 131, 70, 87, 176, 82, 62, 120, 246, 195, 219, 59, 230, 216, 23, 152, 108, 243, 22, 135, 62, 66, 143, 40, 9, 52, 166, 105, 114, 191, 99, 72, 120, 240, 178, 196, 30, 191, 172, 228, 102, 50, 74, 168, 85, 74, 132, 12, 221, 96, 136, 247, 174, 178, 254, 150, 120, 162, 24, 216, 223, 50, 209, 181, 228, 96, 36, 51, 139, 44, 28, 84, 213, 160, 184, 25, 195, 185, 244, 125, 78, 207, 247, 105, 31, 35, 113, 7, 229, 19, 136, 71, 80, 161, 64, 37, 85, 208, 145, 158, 252, 148, 135, 193, 67, 18, 40, 135, 49, 38, 103, 237, 191, 66, 106, 211, 142, 146, 223, 121, 88, 132, 245, 183, 193, 16, 175, 149, 196, 60, 5, 18, 103, 8, 248, 50, 175, 126, 150, 247, 163, 150, 210, 98, 43, 175, 211, 72, 251, 255, 83, 228, 199, 239, 104, 36, 44, 131, 30, 6, 53, 167, 112, 125, 216, 112, 98, 154, 35, 237, 8, 106, 18, 255, 68, 207, 155, 32, 71, 179, 111, 115, 188, 86, 56, 96, 213, 149, 158, 238, 143, 116, 162, 27, 224, 238, 71, 229, 214, 16, 142, 94, 118, 215, 130, 118, 182, 56, 8, 142, 179, 35, 216, 224, 46, 192, 166, 204, 67, 255, 12, 92, 250, 226, 19, 137, 79, 92, 180, 85, 70, 125, 255, 204, 227, 68, 238, 226, 34, 168, 120, 251, 34, 146, 73, 81, 157, 48, 20, 60, 177, 114, 124, 202, 108, 82, 129, 249, 188, 205, 40, 200, 180, 238, 112, 62, 84, 178, 95, 82, 142, 21, 228, 108, 145, 255, 185, 189, 12, 161, 130, 172, 33, 224, 232, 58, 216, 190, 238, 107, 46, 62, 151, 58, 39, 94, 222, 171, 192, 32, 202, 191, 249, 130, 84, 218, 255, 111, 42, 46, 122, 14, 240, 27, 141, 82, 88, 165, 75, 47, 96, 216, 157, 173, 9, 168, 151, 206, 80, 26, 48, 142, 61, 46, 104, 240, 193, 70, 110, 226, 152, 156, 233, 127, 95, 136, 253, 187, 195, 25, 179, 155, 204, 77, 16, 29, 124, 22, 7, 64, 189, 138, 161, 252, 166, 150, 219, 95, 49, 186, 226, 77, 8, 12, 85, 239, 205, 249, 107, 47, 56, 130, 39, 15, 64, 182, 130, 144, 232, 140, 124, 177, 44, 247, 16, 111, 21, 9, 69, 207, 156, 40, 76, 191, 116, 120, 201, 92, 60, 102, 218, 149, 156, 243, 144, 124, 173, 38, 238, 254, 94, 247, 230, 28, 161, 104, 126, 223, 129, 112, 175, 64, 12, 151, 191, 44, 231, 235, 52, 204, 173, 211, 77, 12, 20, 100, 7, 233, 30, 149, 97, 113, 201, 108, 90, 144, 13, 217, 236, 75, 243, 227, 36, 167, 116, 8, 44, 155, 80, 84, 165, 56, 28, 68, 182, 117, 125, 203, 113, 93, 140, 6, 202, 217, 56, 215, 198, 250, 126, 72, 91, 182, 97, 80, 143, 24, 231, 116, 155, 12, 195, 203, 23, 167, 136, 175, 42, 230, 240, 68, 224, 197, 251, 118, 58, 79, 172, 76, 52, 109, 234, 181, 203, 40, 214, 195, 255, 131, 84];
    #[rustfmt::skip]
    pub const OCV_CLAHE_U8_32X32_CLIP40_0_TILES8X8: [u8; 1024] = [16, 64, 191, 104, 104, 195, 80, 40, 72, 195, 112, 124, 215, 108, 80, 136, 8, 215, 239, 72, 215, 183, 255, 128, 80, 108, 223, 116, 80, 143, 16, 223, 128, 191, 48, 219, 223, 24, 207, 151, 191, 48, 239, 251, 48, 235, 191, 255, 128, 80, 112, 167, 80, 52, 112, 243, 183, 227, 48, 239, 199, 255, 128, 80, 239, 48, 159, 72, 72, 136, 32, 255, 40, 159, 80, 92, 159, 64, 32, 104, 247, 179, 207, 28, 175, 147, 223, 96, 32, 60, 159, 72, 40, 116, 239, 191, 104, 151, 251, 185, 189, 243, 143, 111, 151, 9, 207, 213, 20, 185, 155, 218, 88, 32, 52, 137, 34, 13, 72, 193, 138, 165, 12, 178, 159, 218, 100, 52, 207, 247, 112, 30, 28, 108, 247, 221, 255, 114, 48, 54, 144, 40, 16, 66, 187, 134, 144, 237, 132, 114, 167, 46, 251, 16, 128, 24, 8, 72, 207, 167, 56, 112, 223, 141, 143, 205, 120, 76, 116, 232, 171, 182, 249, 171, 135, 185, 46, 242, 255, 78, 243, 225, 32, 156, 102, 133, 219, 148, 126, 190, 72, 24, 159, 223, 80, 247, 247, 56, 207, 179, 223, 92, 16, 32, 104, 12, 239, 40, 167, 84, 96, 179, 80, 60, 143, 12, 199, 223, 64, 243, 223, 56, 191, 143, 24, 72, 171, 106, 110, 163, 64, 35, 80, 196, 143, 151, 215, 128, 100, 152, 12, 201, 211, 48, 205, 190, 255, 120, 62, 88, 187, 105, 92, 156, 44, 251, 128, 167, 32, 205, 203, 28, 167, 145, 183, 46, 239, 245, 80, 231, 207, 253, 116, 58, 64, 161, 60, 46, 104, 237, 187, 207, 64, 215, 199, 8, 143, 104, 231, 32, 143, 62, 64, 126, 40, 255, 44, 164, 108, 117, 181, 102, 64, 116, 233, 176, 191, 16, 183, 167, 231, 103, 50, 84, 171, 95, 66, 125, 255, 207, 80, 143, 255, 167, 167, 231, 128, 104, 151, 24, 207, 219, 32, 191, 159, 223, 104, 28, 48, 132, 32, 12, 96, 223, 159, 187, 32, 199, 167, 243, 112, 64, 203, 251, 96, 30, 34, 88, 243, 215, 6, 123, 72, 79, 141, 53, 24, 83, 203, 143, 159, 251, 153, 138, 203, 68, 10, 36, 135, 47, 28, 87, 223, 175, 56, 96, 215, 133, 132, 211, 96, 72, 108, 223, 159, 167, 4, 157, 136, 185, 52, 253, 8, 106, 4, 245, 48, 177, 124, 139, 247, 143, 128, 191, 72, 32, 163, 219, 76, 249, 251, 58, 227, 182, 221, 82, 20, 34, 104, 29, 251, 50, 169, 115, 131, 211, 124, 108, 171, 35, 229, 255, 80, 9, 241, 51, 187, 139, 16, 80, 191, 104, 104, 167, 64, 32, 72, 191, 112, 132, 207, 120, 96, 159, 40, 219, 239, 68, 223, 203, 32, 147, 72, 88, 175, 100, 80, 167, 48, 255, 135, 183, 28, 219, 225, 26, 183, 149, 189, 46, 243, 255, 68, 239, 215, 19, 140, 80, 96, 186, 88, 72, 135, 249, 185, 205, 44, 217, 205, 16, 159, 112, 239, 24, 143, 66, 68, 151, 40, 12, 44, 155, 88, 98, 191, 92, 72, 122, 243, 189, 199, 40, 191, 175, 231, 106, 52, 68, 175, 74, 60, 126, 8, 223, 88, 143, 255, 179, 187, 255, 175, 128, 165, 24, 215, 228, 42, 221, 187, 241, 106, 51, 68, 144, 54, 35, 96, 220, 165, 197, 28, 209, 183, 245, 124, 76, 191, 255, 112, 32, 40, 112, 16, 239, 24, 143, 64, 80, 151, 60, 32, 96, 231, 155, 175, 255, 151, 128, 207, 80, 16, 44, 143, 60, 32, 112, 239, 191, 60, 108, 207, 148, 159, 220, 128, 95, 136, 248, 191, 200, 10, 178, 151, 208, 72, 10, 24, 113, 12, 249, 56, 178, 124, 152, 255, 168, 151, 212, 96, 48, 167, 207, 72, 251, 255, 86, 231, 205, 239, 98, 32, 40, 132, 30, 8, 54, 171, 114, 120, 215, 112, 96, 151, 32, 239, 6, 120, 16, 255, 64, 199, 159, 20, 76, 187, 111, 118, 184, 104, 60, 100, 216, 155, 167, 235, 158, 124, 171, 30, 224, 235, 59, 225, 208, 16, 143, 92, 126, 215, 142, 118, 180, 60, 12, 128, 191, 48, 219, 223, 36, 191, 163, 207, 76, 255, 16, 88, 251, 223, 24, 152, 68, 80, 163, 64, 44, 128, 255, 191, 219, 64, 239, 215, 44, 175, 128, 247, 40, 139, 79, 88, 146, 52, 21, 64, 178, 124, 133, 199, 114, 88, 140, 255, 189, 199, 36, 193, 178, 243, 109, 52, 79, 179, 95, 80, 142, 28, 235, 96, 136, 255, 179, 183, 14, 159, 134, 167, 26, 215, 225, 64, 219, 199, 245, 108, 50, 56, 153, 52, 38, 96, 227, 175, 193, 48, 199, 183, 247, 128, 88, 199, 255, 112, 37, 46, 115, 36, 245, 28, 142, 80, 95, 165, 92, 60, 112, 229, 172, 187, 12, 179, 163, 227, 94, 36, 65, 147, 73, 46, 107, 239, 191, 48, 112, 223, 143, 151, 223, 128, 96, 136, 255, 175, 195, 16, 183, 159, 223, 104, 28, 48, 132, 32, 12, 96, 215, 144, 163, 255, 171, 143, 223, 96, 48, 179, 227, 72, 12, 22, 82, 243, 209, 249, 106, 48, 59, 126, 41, 16, 76, 197, 138, 155, 246, 147, 131, 195, 55, 247, 13, 108, 22, 6, 68, 207, 159, 40, 80, 199, 122, 124, 207, 96, 68, 100, 211, 143, 151, 243, 141, 120, 171, 40, 243, 255, 96, 247, 231, 32, 159, 104, 118, 223, 122, 108, 173, 56, 16, 155, 211, 68, 243, 247, 56, 227, 180, 217, 76, 12, 22, 88, 9, 227, 29, 151, 100, 120, 196, 106, 87, 147, 12, 207, 234, 60, 245, 223, 34, 171, 124, 16, 80, 191, 104, 104, 167, 64, 32, 72, 191, 112, 124, 191, 96, 64, 132, 16, 199, 223, 48, 199, 175, 255, 120, 48, 68, 159, 84, 64, 151, 32, 239, 143, 191, 32, 227, 231, 20, 175, 139, 183, 44, 239, 247, 48, 211, 175, 251, 120, 56, 80, 171, 64, 44, 112, 223, 151, 175, 16, 195, 183, 255, 143, 96];
    #[rustfmt::skip]
    pub const OCV_CLAHE_U8_3X2_CLIP0_0_TILES8X8: [u8; 6] = [255, 255, 255, 255, 255, 64];
    #[rustfmt::skip]
    pub const OCV_CORNERS_EIGEN_VALS_VECS_F32_B3_K3: [f32; 1536] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 555.55566, 0.0, 0.70710677, 0.70710677, 0.70710677, -0.70710677, 3238.0151, 95.3183, 0.38268346, 0.9238795, 0.9238795, -0.38268346, 7402.5317, 375.24713, 0.16018224, 0.9870875, 0.9870875, -0.16018224, 11451.043, 215.6255, 0.074376225, 0.99723023, 0.99723023, -0.074376225, 13333.336, 0.0, 0.0, 1.0, -1.0, 0.0, 13333.336, 0.0, 0.0, 1.0, -1.0, 0.0, 13333.336, 0.0, 0.0, 1.0, -1.0, 0.0, 13333.336, 0.0, 0.0, 1.0, -1.0, 0.0, 11451.043, 215.6255, -0.074376225, 0.99723023, -0.99723023, -0.074376225, 7402.5317, 375.24713, -0.16018224, 0.9870875, -0.9870875, -0.16018224, 3238.0151, 95.3183, -0.38268346, 0.9238795, -0.9238795, -0.38268346, 555.55566, 0.0, -0.70710677, 0.70710677, -0.70710677, -0.70710677, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3238.0156, 95.31828, 0.9238795, 0.38268343, 0.38268343, -0.9238795, 10000.001, 1111.1113, 0.7071068, 0.70710677, 0.70710677, -0.7071068, 16285.3955, 3714.6074, 0.38268343, 0.9238795, 0.9238795, -0.38268343, 23318.707, 2236.8528, 0.16018222, 0.9870875, 0.9870875, -0.16018222, 26666.672, 0.0, 0.0, 1.0, -1.0, 0.0, 26666.672, 0.0, 0.0, 1.0, -1.0, 0.0, 26666.672, 0.0, 0.0, 1.0, -1.0, 0.0, 26666.672, 0.0, 0.0, 1.0, -1.0, 0.0, 23318.707, 2236.8528, -0.16018222, 0.9870875, -0.9870875, -0.16018222, 16285.3955, 3714.6074, -0.38268343, 0.9238795, -0.9238795, -0.38268343, 10000.001, 1111.1113, -0.7071068, 0.70710677, -0.70710677, -0.7071068, 3238.0156, 95.31828, -0.9238795, 0.38268343, -0.38268343, -0.9238795, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 7402.532, 375.24713, 0.9870874, 0.16018224, 0.16018224, -0.9870874, 16285.396, 3714.6067, 0.92387956, 0.3826834, 0.3826834, -0.92387956, 18888.893, 10000.002, 0.7071068, 0.70710677, 0.70710677, -0.7071068, 23461.973, 6538.0312, 0.20106585, 0.9795777, 0.9795777, -0.20106585, 26666.672, 0.0, 0.0, 1.0, -1.0, 0.0, 26666.672, 0.0, 0.0, 1.0, -1.0, 0.0, 26666.672, 0.0, 0.0, 1.0, -1.0, 0.0, 26666.672, 0.0, 0.0, 1.0, -1.0, 0.0, 23461.973, 6538.0312, -0.20106585, 0.9795777, -0.9795777, -0.20106585, 18888.893, 10000.002, -0.7071068, 0.70710677, -0.70710677, -0.7071068, 16285.396, 3714.6067, -0.92387956, 0.3826834, -0.3826834, -0.92387956, 7402.532, 375.24713, -0.9870874, 0.16018224, -0.16018224, -0.9870874, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 11451.043, 215.62549, 0.99723023, 0.074376225, 0.074376225, -0.99723023, 23318.707, 2236.8523, 0.9870875, 0.16018224, 0.16018224, -0.9870875, 23461.975, 6538.031, 0.9795777, 0.20106587, 0.20106587, -0.9795777, 13888.891, 8888.891, 0.70710677, 0.70710677, 0.70710677, -0.70710677, 13333.336, 0.0, 0.0, 1.0, -1.0, 0.0, 13333.336, 0.0, 0.0, 1.0, -1.0, 0.0, 13333.336, 0.0, 0.0, 1.0, -1.0, 0.0, 13333.336, 0.0, 0.0, 1.0, -1.0, 0.0, 13888.891, 8888.891, -0.70710677, 0.70710677, -0.70710677, -0.70710677, 23461.975, 6538.031, -0.9795777, 0.20106587, -0.20106587, -0.9795777, 23318.707, 2236.8523, -0.9870875, 0.16018224, -0.16018224, -0.9870875, 11451.043, 215.62549, -0.99723023, 0.074376225, -0.074376225, -0.99723023, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 13333.336, 0.0, 1.0, 0.0, 0.0, -1.0, 26666.672, 0.0, 1.0, 0.0, 0.0, -1.0, 26666.672, 0.0, 1.0, 0.0, 0.0, -1.0, 13333.336, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 13333.336, 0.0, 1.0, 0.0, 0.0, -1.0, 26666.672, 0.0, 1.0, 0.0, 0.0, -1.0, 26666.672, 0.0, 1.0, 0.0, 0.0, -1.0, 13333.336, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 13333.336, 0.0, 1.0, 0.0, 0.0, -1.0, 26666.672, 0.0, 1.0, 0.0, 0.0, -1.0, 26666.672, 0.0, 1.0, 0.0, 0.0, -1.0, 13333.336, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 13333.336, 0.0, 1.0, 0.0, 0.0, -1.0, 26666.672, 0.0, 1.0, 0.0, 0.0, -1.0, 26666.672, 0.0, 1.0, 0.0, 0.0, -1.0, 13333.336, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 13333.336, 0.0, 1.0, 0.0, 0.0, -1.0, 26666.672, 0.0, 1.0, 0.0, 0.0, -1.0, 26666.672, 0.0, 1.0, 0.0, 0.0, -1.0, 13333.336, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 13333.336, 0.0, 1.0, 0.0, 0.0, -1.0, 26666.672, 0.0, 1.0, 0.0, 0.0, -1.0, 26666.672, 0.0, 1.0, 0.0, 0.0, -1.0, 13333.336, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 13333.336, 0.0, 1.0, 0.0, 0.0, -1.0, 26666.672, 0.0, 1.0, 0.0, 0.0, -1.0, 26666.672, 0.0, 1.0, 0.0, 0.0, -1.0, 13333.336, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 13333.336, 0.0, 1.0, 0.0, 0.0, -1.0, 26666.672, 0.0, 1.0, 0.0, 0.0, -1.0, 26666.672, 0.0, 1.0, 0.0, 0.0, -1.0, 13333.336, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 11451.043, 215.62549, -0.99723023, 0.074376225, -0.074376225, -0.99723023, 23318.707, 2236.8523, -0.9870875, 0.16018224, -0.16018224, -0.9870875, 23461.975, 6538.031, -0.9795777, 0.20106587, -0.20106587, -0.9795777, 13888.891, 8888.891, -0.70710677, 0.70710677, -0.70710677, -0.70710677, 13333.336, 0.0, 0.0, 1.0, -1.0, 0.0, 13333.336, 0.0, 0.0, 1.0, -1.0, 0.0, 13333.336, 0.0, 0.0, 1.0, -1.0, 0.0, 13333.336, 0.0, 0.0, 1.0, -1.0, 0.0, 13888.891, 8888.891, 0.70710677, 0.70710677, 0.70710677, -0.70710677, 23461.975, 6538.031, 0.9795777, 0.20106587, 0.20106587, -0.9795777, 23318.707, 2236.8523, 0.9870875, 0.16018224, 0.16018224, -0.9870875, 11451.043, 215.62549, 0.99723023, 0.074376225, 0.074376225, -0.99723023, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 7402.532, 375.24713, -0.9870874, 0.16018224, -0.16018224, -0.9870874, 16285.396, 3714.6067, -0.92387956, 0.3826834, -0.3826834, -0.92387956, 18888.893, 10000.002, -0.7071068, 0.70710677, -0.70710677, -0.7071068, 23461.973, 6538.0312, -0.20106585, 0.9795777, -0.9795777, -0.20106585, 26666.672, 0.0, 0.0, 1.0, -1.0, 0.0, 26666.672, 0.0, 0.0, 1.0, -1.0, 0.0, 26666.672, 0.0, 0.0, 1.0, -1.0, 0.0, 26666.672, 0.0, 0.0, 1.0, -1.0, 0.0, 23461.973, 6538.0312, 0.20106585, 0.9795777, 0.9795777, -0.20106585, 18888.893, 10000.002, 0.7071068, 0.70710677, 0.70710677, -0.7071068, 16285.396, 3714.6067, 0.92387956, 0.3826834, 0.3826834, -0.92387956, 7402.532, 375.24713, 0.9870874, 0.16018224, 0.16018224, -0.9870874, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3238.0156, 95.31828, -0.9238795, 0.38268343, -0.38268343, -0.9238795, 10000.001, 1111.1113, -0.7071068, 0.70710677, -0.70710677, -0.7071068, 16285.3955, 3714.6074, -0.38268343, 0.9238795, -0.9238795, -0.38268343, 23318.707, 2236.8528, -0.16018222, 0.9870875, -0.9870875, -0.16018222, 26666.672, 0.0, 0.0, 1.0, -1.0, 0.0, 26666.672, 0.0, 0.0, 1.0, -1.0, 0.0, 26666.672, 0.0, 0.0, 1.0, -1.0, 0.0, 26666.672, 0.0, 0.0, 1.0, -1.0, 0.0, 23318.707, 2236.8528, 0.16018222, 0.9870875, 0.9870875, -0.16018222, 16285.3955, 3714.6074, 0.38268343, 0.9238795, 0.9238795, -0.38268343, 10000.001, 1111.1113, 0.7071068, 0.70710677, 0.70710677, -0.7071068, 3238.0156, 95.31828, 0.9238795, 0.38268343, 0.38268343, -0.9238795, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 555.55566, 0.0, -0.70710677, 0.70710677, -0.70710677, -0.70710677, 3238.0151, 95.3183, -0.38268346, 0.9238795, -0.9238795, -0.38268346, 7402.5317, 375.24713, -0.16018224, 0.9870875, -0.9870875, -0.16018224, 11451.043, 215.6255, -0.074376225, 0.99723023, -0.99723023, -0.074376225, 13333.336, 0.0, 0.0, 1.0, -1.0, 0.0, 13333.336, 0.0, 0.0, 1.0, -1.0, 0.0, 13333.336, 0.0, 0.0, 1.0, -1.0, 0.0, 13333.336, 0.0, 0.0, 1.0, -1.0, 0.0, 11451.043, 215.6255, 0.074376225, 0.99723023, 0.99723023, -0.074376225, 7402.5317, 375.24713, 0.16018224, 0.9870875, 0.9870875, -0.16018224, 3238.0151, 95.3183, 0.38268346, 0.9238795, 0.9238795, -0.38268346, 555.55566, 0.0, 0.70710677, 0.70710677, 0.70710677, -0.70710677, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    #[rustfmt::skip]
    pub const OCV_CORNERS_HARRIS_F32_B3_K3_0_04: [f32; 256] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -12345.683, -135802.38, 358025.25, -2.9753088e+06, -7.111114e+06, -7.111114e+06, -7.111114e+06, -7.111114e+06, -2.9753088e+06, 358025.25, -135802.38, -12345.683, 0.0, 0.0, 0.0, 0.0, -135802.5, 6.1728415e+06, 4.449384e+07, 2.6037052e+07, -2.8444456e+07, -2.8444456e+07, -2.8444456e+07, -2.8444456e+07, 2.6037052e+07, 4.449384e+07, 6.1728415e+06, -135802.5, 0.0, 0.0, 0.0, 0.0, 358025.0, 4.449383e+07, 1.5550622e+08, 1.17395096e+08, -2.8444456e+07, -2.8444456e+07, -2.8444456e+07, -2.8444456e+07, 1.17395096e+08, 1.5550622e+08, 4.449383e+07, 358025.0, 0.0, 0.0, 0.0, 0.0, -2.975309e+06, 2.603704e+07, 1.17395096e+08, 1.0270374e+08, -7.111114e+06, -7.111114e+06, -7.111114e+06, -7.111114e+06, 1.0270374e+08, 1.17395096e+08, 2.603704e+07, -2.975309e+06, 0.0, 0.0, 0.0, 0.0, -7.111114e+06, -2.8444456e+07, -2.8444456e+07, -7.111114e+06, 0.0, 0.0, 0.0, 0.0, -7.111114e+06, -2.8444456e+07, -2.8444456e+07, -7.111114e+06, 0.0, 0.0, 0.0, 0.0, -7.111114e+06, -2.8444456e+07, -2.8444456e+07, -7.111114e+06, 0.0, 0.0, 0.0, 0.0, -7.111114e+06, -2.8444456e+07, -2.8444456e+07, -7.111114e+06, 0.0, 0.0, 0.0, 0.0, -7.111114e+06, -2.8444456e+07, -2.8444456e+07, -7.111114e+06, 0.0, 0.0, 0.0, 0.0, -7.111114e+06, -2.8444456e+07, -2.8444456e+07, -7.111114e+06, 0.0, 0.0, 0.0, 0.0, -7.111114e+06, -2.8444456e+07, -2.8444456e+07, -7.111114e+06, 0.0, 0.0, 0.0, 0.0, -7.111114e+06, -2.8444456e+07, -2.8444456e+07, -7.111114e+06, 0.0, 0.0, 0.0, 0.0, -2.975309e+06, 2.603704e+07, 1.17395096e+08, 1.0270374e+08, -7.111114e+06, -7.111114e+06, -7.111114e+06, -7.111114e+06, 1.0270374e+08, 1.17395096e+08, 2.603704e+07, -2.975309e+06, 0.0, 0.0, 0.0, 0.0, 358025.0, 4.449383e+07, 1.5550622e+08, 1.17395096e+08, -2.8444456e+07, -2.8444456e+07, -2.8444456e+07, -2.8444456e+07, 1.17395096e+08, 1.5550622e+08, 4.449383e+07, 358025.0, 0.0, 0.0, 0.0, 0.0, -135802.5, 6.1728415e+06, 4.449384e+07, 2.6037052e+07, -2.8444456e+07, -2.8444456e+07, -2.8444456e+07, -2.8444456e+07, 2.6037052e+07, 4.449384e+07, 6.1728415e+06, -135802.5, 0.0, 0.0, 0.0, 0.0, -12345.683, -135802.38, 358025.25, -2.9753088e+06, -7.111114e+06, -7.111114e+06, -7.111114e+06, -7.111114e+06, -2.9753088e+06, 358025.25, -135802.38, -12345.683, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    #[rustfmt::skip]
    pub const OCV_CORNERS_MIN_EIGEN_F32_B3_K3: [f32; 256] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 95.31824, 375.24707, 215.625, 0.0, 0.0, 0.0, 0.0, 215.625, 375.24707, 95.31824, 0.0, 0.0, 0.0, 0.0, 0.0, 95.31824, 1111.1113, 3714.608, 2236.8516, 0.0, 0.0, 0.0, 0.0, 2236.8516, 3714.608, 1111.1113, 95.31824, 0.0, 0.0, 0.0, 0.0, 375.2473, 3714.607, 10000.002, 6538.0303, 0.0, 0.0, 0.0, 0.0, 6538.0303, 10000.002, 3714.607, 375.2473, 0.0, 0.0, 0.0, 0.0, 215.625, 2236.8516, 6538.0303, 8888.891, 0.0, 0.0, 0.0, 0.0, 8888.891, 6538.0303, 2236.8516, 215.625, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 215.625, 2236.8516, 6538.0303, 8888.891, 0.0, 0.0, 0.0, 0.0, 8888.891, 6538.0303, 2236.8516, 215.625, 0.0, 0.0, 0.0, 0.0, 375.2473, 3714.607, 10000.002, 6538.0303, 0.0, 0.0, 0.0, 0.0, 6538.0303, 10000.002, 3714.607, 375.2473, 0.0, 0.0, 0.0, 0.0, 95.31824, 1111.1113, 3714.608, 2236.8516, 0.0, 0.0, 0.0, 0.0, 2236.8516, 3714.608, 1111.1113, 95.31824, 0.0, 0.0, 0.0, 0.0, 0.0, 95.31824, 375.24707, 215.625, 0.0, 0.0, 0.0, 0.0, 215.625, 375.24707, 95.31824, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    #[rustfmt::skip]
    pub const OCV_CORNERS_PRE_CORNER_F32_K3: [f32; 256] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.5e+06, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.5e+06, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.5e+06, -9e+06, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -9e+06, -1.5e+06, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.5e+06, -9e+06, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -9e+06, -1.5e+06, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.5e+06, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.5e+06, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    #[rustfmt::skip]
    pub const OCV_CORNER_SUB_PIX_F32_WIN2_ZERO_1: [f32; 8] = [3.6153896, 3.6153896, 11.384665, 3.6153355, 3.6153805, 11.384613, 11.38461, 11.38461];
    #[rustfmt::skip]
    pub const OCV_CVT_COLOR_GRAY2BGR: [u8; 18] = [0, 0, 0, 1, 1, 1, 127, 127, 127, 128, 128, 128, 254, 254, 254, 255, 255, 255];
    #[rustfmt::skip]
    pub const OCV_CVT_COLOR_GRAY2BGRA: [u8; 24] = [0, 0, 0, 255, 1, 1, 1, 255, 127, 127, 127, 255, 128, 128, 128, 255, 254, 254, 254, 255, 255, 255, 255, 255];
    #[rustfmt::skip]
    pub const OCV_CVT_COLOR_GRAY2RGB: [u8; 18] = [0, 0, 0, 1, 1, 1, 127, 127, 127, 128, 128, 128, 254, 254, 254, 255, 255, 255];
    #[rustfmt::skip]
    pub const OCV_CVT_COLOR_GRAY2RGBA: [u8; 24] = [0, 0, 0, 255, 1, 1, 1, 255, 127, 127, 127, 255, 128, 128, 128, 255, 254, 254, 254, 255, 255, 255, 255, 255];
    #[rustfmt::skip]
    pub const OCV_DERIVATIVES_LAPLACIAN_F32_K1: [f32; 64] = [456.0, -2.5e+02, 6.0, 6.0, 6.0, 6.0, 6.0, 68.0, 4.5e+02, -256.0, 0.0, 0.0, 0.0, 0.0, 0.0, 62.0, 4.5e+02, -256.0, 0.0, 0.0, 0.0, 0.0, 0.0, 62.0, 4.5e+02, -256.0, 0.0, 0.0, 0.0, 0.0, 0.0, 62.0, 4.5e+02, -256.0, 0.0, 0.0, 0.0, 0.0, 0.0, 62.0, 4.5e+02, -256.0, 0.0, 0.0, 0.0, 0.0, 0.0, 62.0, 4.5e+02, -256.0, 0.0, 0.0, 0.0, 0.0, 0.0, 62.0, 444.0, -262.0, -6.0, -6.0, -6.0, -6.0, -6.0, 56.0];
    #[rustfmt::skip]
    pub const OCV_DERIVATIVES_LAPLACIAN_F32_K3: [f32; 64] = [1824.0, -1e+03, 24.0, 24.0, 24.0, 24.0, 24.0, 272.0, 1.8e+03, -1024.0, 0.0, 0.0, 0.0, 0.0, 0.0, 248.0, 1.8e+03, -1024.0, 0.0, 0.0, 0.0, 0.0, 0.0, 248.0, 1.8e+03, -1024.0, 0.0, 0.0, 0.0, 0.0, 0.0, 248.0, 1.8e+03, -1024.0, 0.0, 0.0, 0.0, 0.0, 0.0, 248.0, 1.8e+03, -1024.0, 0.0, 0.0, 0.0, 0.0, 0.0, 248.0, 1.8e+03, -1024.0, 0.0, 0.0, 0.0, 0.0, 0.0, 248.0, 1776.0, -1048.0, -24.0, -24.0, -24.0, -24.0, -24.0, 224.0];
    #[rustfmt::skip]
    pub const OCV_DERIVATIVES_LAPLACIAN_F32_K3_SCALE0_5_DELTA2: [f32; 64] = [914.0, -498.0, 14.0, 14.0, 14.0, 14.0, 14.0, 138.0, 902.0, -5.1e+02, 2.0, 2.0, 2.0, 2.0, 2.0, 126.0, 902.0, -5.1e+02, 2.0, 2.0, 2.0, 2.0, 2.0, 126.0, 902.0, -5.1e+02, 2.0, 2.0, 2.0, 2.0, 2.0, 126.0, 902.0, -5.1e+02, 2.0, 2.0, 2.0, 2.0, 2.0, 126.0, 902.0, -5.1e+02, 2.0, 2.0, 2.0, 2.0, 2.0, 126.0, 902.0, -5.1e+02, 2.0, 2.0, 2.0, 2.0, 2.0, 126.0, 8.9e+02, -522.0, -1e+01, -1e+01, -1e+01, -1e+01, -1e+01, 114.0];
    #[rustfmt::skip]
    pub const OCV_DERIVATIVES_LAPLACIAN_F32_K5: [f32; 64] = [6.4e+03, -8e+02, -3904.0, 192.0, 192.0, 192.0, 1184.0, 2176.0, 6304.0, -896.0, -4e+03, 96.0, 96.0, 96.0, 1088.0, 2.08e+03, 6208.0, -992.0, -4096.0, 0.0, 0.0, 0.0, 992.0, 1984.0, 6208.0, -992.0, -4096.0, 0.0, 0.0, 0.0, 992.0, 1984.0, 6208.0, -992.0, -4096.0, 0.0, 0.0, 0.0, 992.0, 1984.0, 6208.0, -992.0, -4096.0, 0.0, 0.0, 0.0, 992.0, 1984.0, 6112.0, -1088.0, -4192.0, -96.0, -96.0, -96.0, 896.0, 1888.0, 6016.0, -1184.0, -4288.0, -192.0, -192.0, -192.0, 8e+02, 1792.0];
    #[rustfmt::skip]
    pub const OCV_DERIVATIVES_LAPLACIAN_U8_K1_SAME: [u8; 64] = [255, 0, 6, 6, 6, 6, 6, 68, 255, 0, 0, 0, 0, 0, 0, 62, 255, 0, 0, 0, 0, 0, 0, 62, 255, 0, 0, 0, 0, 0, 0, 62, 255, 0, 0, 0, 0, 0, 0, 62, 255, 0, 0, 0, 0, 0, 0, 62, 255, 0, 0, 0, 0, 0, 0, 62, 255, 0, 0, 0, 0, 0, 0, 56];
    #[rustfmt::skip]
    pub const OCV_DERIVATIVES_SCHARR_F32_DX1: [f32; 64] = [0.0, 3104.0, -992.0, -992.0, -992.0, -992.0, -992.0, 0.0, 0.0, 3104.0, -992.0, -992.0, -992.0, -992.0, -992.0, 0.0, 0.0, 3104.0, -992.0, -992.0, -992.0, -992.0, -992.0, 0.0, 0.0, 3104.0, -992.0, -992.0, -992.0, -992.0, -992.0, 0.0, 0.0, 3104.0, -992.0, -992.0, -992.0, -992.0, -992.0, 0.0, 0.0, 3104.0, -992.0, -992.0, -992.0, -992.0, -992.0, 0.0, 0.0, 3104.0, -992.0, -992.0, -992.0, -992.0, -992.0, 0.0, 0.0, 3104.0, -992.0, -992.0, -992.0, -992.0, -992.0, 0.0];
    #[rustfmt::skip]
    pub const OCV_DERIVATIVES_SCHARR_F32_DY1: [f32; 64] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 96.0, 96.0, 96.0, 96.0, 96.0, 96.0, 96.0, 96.0, 96.0, 96.0, 96.0, 96.0, 96.0, 96.0, 96.0, 96.0, 96.0, 96.0, 96.0, 96.0, 96.0, 96.0, 96.0, 96.0, 96.0, 96.0, 96.0, 96.0, 96.0, 96.0, 96.0, 96.0, 96.0, 96.0, 96.0, 96.0, 96.0, 96.0, 96.0, 96.0, 96.0, 96.0, 96.0, 96.0, 96.0, 96.0, 96.0, 96.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    #[rustfmt::skip]
    pub const OCV_DERIVATIVES_SOBEL_F32_DX1_DY1_K3: [f32; 64] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    #[rustfmt::skip]
    pub const OCV_DERIVATIVES_SOBEL_F32_DX1_K1: [f32; 64] = [0.0, 194.0, -62.0, -62.0, -62.0, -62.0, -62.0, 0.0, 0.0, 194.0, -62.0, -62.0, -62.0, -62.0, -62.0, 0.0, 0.0, 194.0, -62.0, -62.0, -62.0, -62.0, -62.0, 0.0, 0.0, 194.0, -62.0, -62.0, -62.0, -62.0, -62.0, 0.0, 0.0, 194.0, -62.0, -62.0, -62.0, -62.0, -62.0, 0.0, 0.0, 194.0, -62.0, -62.0, -62.0, -62.0, -62.0, 0.0, 0.0, 194.0, -62.0, -62.0, -62.0, -62.0, -62.0, 0.0, 0.0, 194.0, -62.0, -62.0, -62.0, -62.0, -62.0, 0.0];
    #[rustfmt::skip]
    pub const OCV_DERIVATIVES_SOBEL_F32_DX1_K3: [f32; 64] = [0.0, 776.0, -248.0, -248.0, -248.0, -248.0, -248.0, 0.0, 0.0, 776.0, -248.0, -248.0, -248.0, -248.0, -248.0, 0.0, 0.0, 776.0, -248.0, -248.0, -248.0, -248.0, -248.0, 0.0, 0.0, 776.0, -248.0, -248.0, -248.0, -248.0, -248.0, 0.0, 0.0, 776.0, -248.0, -248.0, -248.0, -248.0, -248.0, 0.0, 0.0, 776.0, -248.0, -248.0, -248.0, -248.0, -248.0, 0.0, 0.0, 776.0, -248.0, -248.0, -248.0, -248.0, -248.0, 0.0, 0.0, 776.0, -248.0, -248.0, -248.0, -248.0, -248.0, 0.0];
    #[rustfmt::skip]
    pub const OCV_DERIVATIVES_SOBEL_F32_DX1_K3_CONSTANT: [f32; 64] = [678.0, 582.0, -186.0, -186.0, -186.0, -186.0, -186.0, -213.0, 912.0, 776.0, -248.0, -248.0, -248.0, -248.0, -248.0, -292.0, 924.0, 776.0, -248.0, -248.0, -248.0, -248.0, -248.0, -304.0, 936.0, 776.0, -248.0, -248.0, -248.0, -248.0, -248.0, -316.0, 948.0, 776.0, -248.0, -248.0, -248.0, -248.0, -248.0, -328.0, 9.6e+02, 776.0, -248.0, -248.0, -248.0, -248.0, -248.0, -3.4e+02, 972.0, 776.0, -248.0, -248.0, -248.0, -248.0, -248.0, -352.0, 735.0, 582.0, -186.0, -186.0, -186.0, -186.0, -186.0, -2.7e+02];
    #[rustfmt::skip]
    pub const OCV_DERIVATIVES_SOBEL_F32_DX1_K3_REPLICATE: [f32; 64] = [9e+02, 776.0, -248.0, -248.0, -248.0, -248.0, -248.0, -124.0, 9e+02, 776.0, -248.0, -248.0, -248.0, -248.0, -248.0, -124.0, 9e+02, 776.0, -248.0, -248.0, -248.0, -248.0, -248.0, -124.0, 9e+02, 776.0, -248.0, -248.0, -248.0, -248.0, -248.0, -124.0, 9e+02, 776.0, -248.0, -248.0, -248.0, -248.0, -248.0, -124.0, 9e+02, 776.0, -248.0, -248.0, -248.0, -248.0, -248.0, -124.0, 9e+02, 776.0, -248.0, -248.0, -248.0, -248.0, -248.0, -124.0, 9e+02, 776.0, -248.0, -248.0, -248.0, -248.0, -248.0, -124.0];
    #[rustfmt::skip]
    pub const OCV_DERIVATIVES_SOBEL_F32_DX1_K5: [f32; 64] = [0.0, 5216.0, 128.0, -3968.0, -3968.0, -3968.0, -2976.0, 0.0, 0.0, 5216.0, 128.0, -3968.0, -3968.0, -3968.0, -2976.0, 0.0, 0.0, 5216.0, 128.0, -3968.0, -3968.0, -3968.0, -2976.0, 0.0, 0.0, 5216.0, 128.0, -3968.0, -3968.0, -3968.0, -2976.0, 0.0, 0.0, 5216.0, 128.0, -3968.0, -3968.0, -3968.0, -2976.0, 0.0, 0.0, 5216.0, 128.0, -3968.0, -3968.0, -3968.0, -2976.0, 0.0, 0.0, 5216.0, 128.0, -3968.0, -3968.0, -3968.0, -2976.0, 0.0, 0.0, 5216.0, 128.0, -3968.0, -3968.0, -3968.0, -2976.0, 0.0];
    #[rustfmt::skip]
    pub const OCV_DERIVATIVES_SOBEL_F32_DX1_K7: [f32; 64] = [0.0, 4.224e+04, 6016.0, -47104.0, -63488.0, -5.952e+04, -3.968e+04, 0.0, 0.0, 4.224e+04, 6016.0, -47104.0, -63488.0, -5.952e+04, -3.968e+04, 0.0, 0.0, 4.224e+04, 6016.0, -47104.0, -63488.0, -5.952e+04, -3.968e+04, 0.0, 0.0, 4.224e+04, 6016.0, -47104.0, -63488.0, -5.952e+04, -3.968e+04, 0.0, 0.0, 4.224e+04, 6016.0, -47104.0, -63488.0, -5.952e+04, -3.968e+04, 0.0, 0.0, 4.224e+04, 6016.0, -47104.0, -63488.0, -5.952e+04, -3.968e+04, 0.0, 0.0, 4.224e+04, 6016.0, -47104.0, -63488.0, -5.952e+04, -3.968e+04, 0.0, 0.0, 4.224e+04, 6016.0, -47104.0, -63488.0, -5.952e+04, -3.968e+04, 0.0];
    #[rustfmt::skip]
    pub const OCV_DERIVATIVES_SOBEL_F32_DX2_K3: [f32; 64] = [1.8e+03, -1024.0, 0.0, 0.0, 0.0, 0.0, 0.0, 248.0, 1.8e+03, -1024.0, 0.0, 0.0, 0.0, 0.0, 0.0, 248.0, 1.8e+03, -1024.0, 0.0, 0.0, 0.0, 0.0, 0.0, 248.0, 1.8e+03, -1024.0, 0.0, 0.0, 0.0, 0.0, 0.0, 248.0, 1.8e+03, -1024.0, 0.0, 0.0, 0.0, 0.0, 0.0, 248.0, 1.8e+03, -1024.0, 0.0, 0.0, 0.0, 0.0, 0.0, 248.0, 1.8e+03, -1024.0, 0.0, 0.0, 0.0, 0.0, 0.0, 248.0, 1.8e+03, -1024.0, 0.0, 0.0, 0.0, 0.0, 0.0, 248.0];
    #[rustfmt::skip]
    pub const OCV_DERIVATIVES_SOBEL_F32_DY1_K3: [f32; 64] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 24.0, 24.0, 24.0, 24.0, 24.0, 24.0, 24.0, 24.0, 24.0, 24.0, 24.0, 24.0, 24.0, 24.0, 24.0, 24.0, 24.0, 24.0, 24.0, 24.0, 24.0, 24.0, 24.0, 24.0, 24.0, 24.0, 24.0, 24.0, 24.0, 24.0, 24.0, 24.0, 24.0, 24.0, 24.0, 24.0, 24.0, 24.0, 24.0, 24.0, 24.0, 24.0, 24.0, 24.0, 24.0, 24.0, 24.0, 24.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    #[rustfmt::skip]
    pub const OCV_DERIVATIVES_SOBEL_U8_DX1_K3_DDEPTH_16S: [i16; 64] = [0, 776, -248, -248, -248, -248, -248, 0, 0, 776, -248, -248, -248, -248, -248, 0, 0, 776, -248, -248, -248, -248, -248, 0, 0, 776, -248, -248, -248, -248, -248, 0, 0, 776, -248, -248, -248, -248, -248, 0, 0, 776, -248, -248, -248, -248, -248, 0, 0, 776, -248, -248, -248, -248, -248, 0, 0, 776, -248, -248, -248, -248, -248, 0];
    #[rustfmt::skip]
    pub const OCV_DERIVATIVES_SOBEL_U8_DX1_K3_DDEPTH_SAME: [u8; 64] = [0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0];
    #[rustfmt::skip]
    pub const OCV_DERIVATIVES_SOBEL_U8_DX1_K3_SCALE0_3_DELTA0_5_16S: [i16; 64] = [0, 233, -74, -74, -74, -74, -74, 0, 0, 233, -74, -74, -74, -74, -74, 0, 0, 233, -74, -74, -74, -74, -74, 0, 0, 233, -74, -74, -74, -74, -74, 0, 0, 233, -74, -74, -74, -74, -74, 0, 0, 233, -74, -74, -74, -74, -74, 0, 0, 233, -74, -74, -74, -74, -74, 0, 0, 233, -74, -74, -74, -74, -74, 0];
    #[rustfmt::skip]
    pub const OCV_EQUALIZE_HIST_U8_16X16: [u8; 256] = [0, 36, 147, 76, 80, 159, 53, 24, 66, 181, 116, 126, 209, 109, 85, 135, 110, 147, 3, 188, 192, 14, 165, 134, 177, 35, 228, 238, 63, 221, 196, 246, 222, 3, 113, 43, 47, 124, 20, 245, 32, 145, 83, 94, 174, 74, 50, 101, 76, 113, 225, 154, 159, 236, 131, 100, 142, 1, 194, 205, 29, 186, 162, 213, 188, 225, 80, 9, 14, 92, 242, 212, 253, 111, 48, 60, 140, 41, 17, 67, 43, 80, 192, 119, 124, 203, 97, 66, 107, 223, 160, 171, 251, 152, 128, 178, 154, 192, 47, 231, 236, 58, 208, 177, 219, 77, 15, 26, 105, 7, 240, 33, 9, 47, 159, 87, 92, 169, 62, 32, 72, 189, 126, 137, 217, 117, 95, 143, 119, 159, 14, 198, 203, 24, 173, 142, 184, 44, 238, 248, 70, 229, 206, 254, 231, 14, 124, 53, 58, 134, 28, 253, 39, 155, 94, 102, 182, 85, 61, 108, 87, 124, 236, 165, 169, 245, 139, 107, 150, 10, 205, 214, 37, 196, 172, 220, 198, 236, 92, 20, 24, 100, 250, 219, 5, 120, 60, 68, 148, 50, 27, 73, 53, 92, 203, 131, 134, 212, 104, 72, 116, 232, 171, 179, 4, 162, 138, 185, 165, 203, 58, 242, 245, 66, 216, 184, 228, 88, 26, 34, 114, 17, 249, 40, 20, 58, 169, 97, 100, 177, 69, 39, 83, 199, 137, 144, 226, 128, 103, 151, 131, 169, 24, 208, 212, 32, 181, 150, 194, 54, 248, 255, 81, 240, 215, 6];
    #[rustfmt::skip]
    pub const OCV_EQUALIZE_HIST_U8_8X8: [u8; 64] = [0, 227, 194, 162, 130, 97, 65, 32, 4, 231, 198, 166, 134, 101, 69, 36, 8, 235, 202, 170, 138, 105, 73, 40, 12, 239, 206, 174, 142, 109, 77, 45, 16, 243, 210, 178, 146, 113, 81, 49, 20, 247, 215, 182, 150, 117, 85, 53, 24, 251, 219, 186, 154, 121, 89, 57, 28, 255, 223, 190, 158, 125, 93, 61];
    #[rustfmt::skip]
    pub const OCV_EQUALIZE_HIST_U8_CONSTANT: [u8; 9] = [77, 77, 77, 77, 77, 77, 77, 77, 77];
    #[rustfmt::skip]
    pub const OCV_EQUALIZE_HIST_U8_TIE_HALF_EVEN: [u8; 7] = [0, 42, 85, 128, 170, 212, 255];
    #[rustfmt::skip]
    pub const OCV_EQUALIZE_HIST_U8_TWO_VALUES: [u8; 4] = [0, 0, 0, 255];
    #[rustfmt::skip]
    pub const OCV_GAUSSIAN_BLUR_F32_K5X3_SIGMA1_5_SIGMA2_0: [f32; 64] = [153.68356323242188, 159.52847290039062, 165.1067352294922, 164.8468017578125, 133.8468017578125, 102.84680938720703, 79.29167175292969, 70.23713684082031, 154.8367462158203, 160.68167114257812, 166.2599334716797, 166.0, 135.0, 104.0, 80.44486236572266, 71.39032745361328, 157.83676147460938, 163.68167114257812, 169.25994873046875, 169.0, 138.0, 107.0, 83.44486236572266, 74.39032745361328, 160.83676147460938, 166.68167114257812, 172.2599334716797, 172.0, 141.0, 110.0, 86.44486236572266, 77.39032745361328, 163.83676147460938, 169.68167114257812, 175.25994873046875, 175.0, 144.0, 113.0, 89.44485473632812, 80.39032745361328, 166.83676147460938, 172.68167114257812, 178.2599334716797, 178.0, 147.0, 116.0, 92.44486236572266, 83.39032745361328, 169.83676147460938, 175.68167114257812, 181.2599334716797, 181.0, 150.0, 119.0, 95.44486236572266, 86.39032745361328, 170.9899444580078, 176.83485412597656, 182.4131317138672, 182.15318298339844, 151.1531982421875, 120.15319061279297, 96.59805297851562, 87.54351806640625];
    #[rustfmt::skip]
    pub const OCV_GAUSSIAN_BLUR_F32_K3X5_SIGMA1_5_SIGMA2_0: [f32; 64] = [141.35483, 149.04709, 196.84422, 165.84422, 134.84422, 103.84423, 72.84422, 60.92791, 142.23108, 149.92332, 197.72047, 166.72047, 135.72047, 104.720474, 73.72047, 61.804153, 144.5106, 152.20287, 2e+02, 168.99998, 138.0, 107.0, 76.0, 64.08368, 147.5106, 155.20287, 203.0, 172.0, 141.0, 1.1e+02, 79.0, 67.08369, 150.5106, 158.20287, 206.0, 175.0, 144.0, 113.0, 82.0, 70.08369, 153.51059, 161.20285, 209.0, 178.0, 147.0, 116.0, 85.0, 73.08368, 155.79013, 163.48238, 211.27953, 180.27954, 149.27953, 118.27953, 87.279526, 75.363205, 156.66638, 164.35863, 212.15578, 181.15578, 150.15578, 119.15578, 88.15577, 76.239456];
    #[rustfmt::skip]
    pub const OCV_GAUSSIAN_BLUR_F32_K5_SIGMA1_5: [f32; 64] = [154.68097, 160.5259, 166.10416, 165.84422, 134.84422, 103.84423, 80.289085, 71.23455, 155.55722, 161.40215, 166.98041, 166.72047, 135.72047, 104.720474, 81.16534, 72.110794, 157.83676, 163.68167, 169.25995, 168.99998, 138.0, 107.00001, 83.44486, 74.39033, 160.83676, 166.68167, 172.25993, 172.0, 141.0, 1.1e+02, 86.44486, 77.39033, 163.83676, 169.68167, 175.25993, 175.0, 144.0, 113.0, 89.444855, 80.39033, 166.83676, 172.68167, 178.25993, 178.0, 147.0, 116.0, 92.444855, 83.39033, 169.11629, 174.9612, 180.53946, 180.27953, 149.27953, 118.27953, 94.72439, 85.66985, 169.99252, 175.83745, 181.41571, 181.15578, 150.15578, 119.15578, 95.60063, 86.5461];
    #[rustfmt::skip]
    pub const OCV_GAUSSIAN_BLUR_U8_K0_SIGMA1_AUTO_KSIZE: [u8; 64] = [134, 161, 182, 164, 134, 103, 76, 64, 135, 163, 183, 165, 135, 105, 77, 65, 138, 165, 186, 168, 138, 107, 80, 68, 140, 168, 189, 171, 141, 110, 83, 71, 143, 171, 192, 174, 144, 113, 86, 74, 146, 174, 195, 177, 147, 116, 89, 77, 149, 177, 197, 180, 150, 119, 92, 79, 150, 178, 199, 181, 151, 120, 93, 80];
    #[rustfmt::skip]
    pub const OCV_GAUSSIAN_BLUR_U8_K3_SIGMA0: [u8; 64] = [114, 163, 196, 165, 134, 103, 72, 56, 116, 164, 197, 166, 135, 104, 73, 58, 119, 167, 200, 169, 138, 107, 76, 61, 122, 170, 203, 172, 141, 110, 79, 64, 125, 173, 206, 175, 144, 113, 82, 67, 128, 176, 209, 178, 147, 116, 85, 70, 131, 179, 212, 181, 150, 119, 88, 73, 132, 181, 214, 183, 152, 121, 90, 74];
    #[rustfmt::skip]
    pub const OCV_GAUSSIAN_BLUR_U8_K5_SIGMA1_5: [u8; 64] = [155, 160, 166, 166, 135, 104, 80, 71, 156, 161, 167, 167, 136, 105, 81, 72, 158, 163, 169, 169, 138, 107, 84, 75, 161, 166, 172, 172, 141, 110, 87, 78, 164, 169, 175, 175, 144, 113, 90, 81, 167, 172, 178, 178, 147, 116, 93, 84, 170, 175, 180, 180, 149, 118, 95, 86, 171, 176, 181, 181, 150, 119, 96, 87];
    #[rustfmt::skip]
    pub const OCV_GET_DERIV_KERNELS_K1_DX1_DY0_0: [f64; 3] = [-1.0, 0.0, 1.0];
    #[rustfmt::skip]
    pub const OCV_GET_DERIV_KERNELS_K1_DX1_DY0_1: [f64; 1] = [1.0];
    #[rustfmt::skip]
    pub const OCV_GET_DERIV_KERNELS_K3_DX1_DY0_0: [f64; 3] = [-1.0, 0.0, 1.0];
    #[rustfmt::skip]
    pub const OCV_GET_DERIV_KERNELS_K3_DX1_DY0_1: [f64; 3] = [1.0, 2.0, 1.0];
    #[rustfmt::skip]
    pub const OCV_GET_DERIV_KERNELS_K3_DX1_DY1_0: [f64; 3] = [-1.0, 0.0, 1.0];
    #[rustfmt::skip]
    pub const OCV_GET_DERIV_KERNELS_K3_DX1_DY1_1: [f64; 3] = [-1.0, 0.0, 1.0];
    #[rustfmt::skip]
    pub const OCV_GET_DERIV_KERNELS_K3_DX2_DY0_0: [f64; 3] = [1.0, -2.0, 1.0];
    #[rustfmt::skip]
    pub const OCV_GET_DERIV_KERNELS_K3_DX2_DY0_1: [f64; 3] = [1.0, 2.0, 1.0];
    #[rustfmt::skip]
    pub const OCV_GET_DERIV_KERNELS_K5_DX1_DY0_0: [f64; 5] = [-1.0, -2.0, 0.0, 2.0, 1.0];
    #[rustfmt::skip]
    pub const OCV_GET_DERIV_KERNELS_K5_DX1_DY0_1: [f64; 5] = [1.0, 4.0, 6.0, 4.0, 1.0];
    #[rustfmt::skip]
    pub const OCV_GET_DERIV_KERNELS_K5_DX2_DY0_0: [f64; 5] = [1.0, 0.0, -2.0, 0.0, 1.0];
    #[rustfmt::skip]
    pub const OCV_GET_DERIV_KERNELS_K5_DX2_DY0_1: [f64; 5] = [1.0, 4.0, 6.0, 4.0, 1.0];
    #[rustfmt::skip]
    pub const OCV_GET_DERIV_KERNELS_K7_DX1_DY0_0: [f64; 7] = [-1.0, -4.0, -5.0, 0.0, 5.0, 4.0, 1.0];
    #[rustfmt::skip]
    pub const OCV_GET_DERIV_KERNELS_K7_DX1_DY0_1: [f64; 7] = [1.0, 6.0, 15.0, 20.0, 15.0, 6.0, 1.0];
    #[rustfmt::skip]
    pub const OCV_GET_DERIV_KERNELS_SCHARR_DX0_DY1_0: [f64; 3] = [3.0, 10.0, 3.0];
    #[rustfmt::skip]
    pub const OCV_GET_DERIV_KERNELS_SCHARR_DX0_DY1_1: [f64; 3] = [-1.0, 0.0, 1.0];
    #[rustfmt::skip]
    pub const OCV_GET_DERIV_KERNELS_SCHARR_DX1_DY0_0: [f64; 3] = [-1.0, 0.0, 1.0];
    #[rustfmt::skip]
    pub const OCV_GET_DERIV_KERNELS_SCHARR_DX1_DY0_1: [f64; 3] = [3.0, 10.0, 3.0];
    #[rustfmt::skip]
    pub const OCV_GET_GAUSSIAN_KERNEL_N11_SIGMA0: [f64; 11] = [0.008812229292562288, 0.027143577143479373, 0.06511405659938269, 0.12164907301380962, 0.1769983568313557, 0.20056541423882085, 0.1769983568313557, 0.12164907301380962, 0.06511405659938269, 0.027143577143479373, 0.008812229292562288];
    #[rustfmt::skip]
    pub const OCV_GET_GAUSSIAN_KERNEL_N3_SIGMA0: [f64; 3] = [0.25, 0.5, 0.25];
    #[rustfmt::skip]
    pub const OCV_GET_GAUSSIAN_KERNEL_N3_SIGMA1_5: [f64; 3] = [0.30780132912347, 0.38439734175306, 0.30780132912347];
    #[rustfmt::skip]
    pub const OCV_GET_GAUSSIAN_KERNEL_N5_SIGMA0: [f64; 5] = [0.0625, 0.25, 0.375, 0.25, 0.0625];
    #[rustfmt::skip]
    pub const OCV_GET_GAUSSIAN_KERNEL_N5_SIGMA0_8: [f64; 5] = [0.021929644862389366, 0.22851214688447102, 0.49911641650627914, 0.22851214688447102, 0.021929644862389366];
    #[rustfmt::skip]
    pub const OCV_GET_GAUSSIAN_KERNEL_N7_SIGMA0: [f64; 7] = [0.03125, 0.109375, 0.21875, 0.28125, 0.21875, 0.109375, 0.03125];
    #[rustfmt::skip]
    pub const OCV_GET_GAUSSIAN_KERNEL_N7_SIGMA2: [f64; 7] = [0.07015932695902606, 0.13107487896736597, 0.19071282356963734, 0.21610594100794114, 0.19071282356963734, 0.13107487896736597, 0.07015932695902606];
    #[rustfmt::skip]
    pub const OCV_GET_GAUSSIAN_KERNEL_N9_SIGMA0: [f64; 9] = [0.015625, 0.05078125, 0.1171875, 0.19921875, 0.234375, 0.19921875, 0.1171875, 0.05078125, 0.015625];
    #[rustfmt::skip]
    pub const OCV_GET_STRUCTURING_ELEMENT_CROSS_3X3: [u8; 9] = [0, 1, 0, 1, 1, 1, 0, 1, 0];
    #[rustfmt::skip]
    pub const OCV_GET_STRUCTURING_ELEMENT_CROSS_5X5: [u8; 25] = [0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 1, 1, 1, 1, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0];
    #[rustfmt::skip]
    pub const OCV_GET_STRUCTURING_ELEMENT_CROSS_5X5_ANCHOR11: [u8; 25] = [0, 1, 0, 0, 0, 1, 1, 1, 1, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0];
    #[rustfmt::skip]
    pub const OCV_GET_STRUCTURING_ELEMENT_CROSS_6X4: [u8; 24] = [0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 1, 0, 0];
    #[rustfmt::skip]
    pub const OCV_GET_STRUCTURING_ELEMENT_CROSS_7X3: [u8; 21] = [0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 1, 0, 0, 0];
    #[rustfmt::skip]
    pub const OCV_GET_STRUCTURING_ELEMENT_ELLIPSE_3X3: [u8; 9] = [0, 1, 0, 1, 1, 1, 0, 1, 0];
    #[rustfmt::skip]
    pub const OCV_GET_STRUCTURING_ELEMENT_ELLIPSE_5X5: [u8; 25] = [0, 0, 1, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 1, 0, 0];
    #[rustfmt::skip]
    pub const OCV_GET_STRUCTURING_ELEMENT_ELLIPSE_9X9: [u8; 81] = [0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0];
    #[rustfmt::skip]
    pub const OCV_GET_STRUCTURING_ELEMENT_RECT_3X3: [u8; 9] = [1, 1, 1, 1, 1, 1, 1, 1, 1];
    #[rustfmt::skip]
    pub const OCV_GET_STRUCTURING_ELEMENT_RECT_5X5: [u8; 25] = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1];
    #[rustfmt::skip]
    pub const OCV_GET_STRUCTURING_ELEMENT_RECT_6X4: [u8; 24] = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1];
    #[rustfmt::skip]
    pub const OCV_GET_STRUCTURING_ELEMENT_RECT_7X3: [u8; 21] = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1];
    #[rustfmt::skip]
    pub const OCV_GOOD_FEATURES_TO_TRACK_F32_MAX10_Q0_01_D3: [f32; 16] = [19.0, 2e+01, 12.0, 2e+01, 19.0, 13.0, 12.0, 13.0, 9.0, 9.0, 3.0, 9.0, 9.0, 3.0, 3.0, 3.0];
    #[rustfmt::skip]
    pub const OCV_GOOD_FEATURES_TO_TRACK_F32_MAX3_Q0_01_D3: [f32; 6] = [19.0, 2e+01, 12.0, 2e+01, 19.0, 13.0];
    #[rustfmt::skip]
    pub const OCV_HOUGH_CIRCLES_GRADIENT_DP1_MD10_P100_P10_R0_0: [f32; 3] = [19.5, 18.5, 8.0];
    #[rustfmt::skip]
    pub const OCV_HOUGH_CIRCLES_GRADIENT_DP1_MD10_P100_P10_R5_15: [f32; 3] = [19.5, 18.5, 8.0];
    #[rustfmt::skip]
    pub const OCV_HOUGH_LINES_P_RHO1_THETA_PI180_T10_LEN5_GAP2: [i32; 12] = [0, 0, 16, 16, 14, 19, 14, 0, 0, 5, 19, 5];
    #[rustfmt::skip]
    pub const OCV_HOUGH_LINES_RHO1_THETA_PI180_T15: [f32; 10] = [0.0, 2.338741, 0.0, 2.3736477, 14.0, 0.0, 5.0, 1.553343, -14.0, 3.1241393];
    #[rustfmt::skip]
    pub const OCV_HOUGH_LINES_RHO1_THETA_PI180_T15_THETA_0_5_2_0: [f32; 2] = [5.0, 1.5471976];
    #[rustfmt::skip]
    pub const OCV_HOUGH_LINES_RHO2_THETA_PI90_T10: [f32; 38] = [-1.0, 2.338741, 13.0, 0.034906585, 3.0, 1.5707964, -15.0, 3.106686, 5.0, 1.4660766, -13.0, 3.0019662, 1.0, 2.2340214, -3.0, 2.443461, 15.0, 0.17453292, -5.0, 2.5481806, 7.0, 1.3264502, 3.0, 1.9547688, 3.0, 2.0594885, -9.0, 2.8274333, -11.0, 2.86234, -7.0, 2.6179938, -7.0, 2.687807, -9.0, 2.7227137, -11.0, 2.7925267];
    #[rustfmt::skip]
    pub const OCV_MEDIAN_BLUR_U8_K3: [u8; 64] = [3, 194, 194, 163, 132, 101, 70, 42, 6, 197, 197, 166, 135, 104, 73, 45, 9, 200, 200, 169, 138, 107, 76, 48, 12, 203, 203, 172, 141, 110, 79, 51, 15, 206, 206, 175, 144, 113, 82, 54, 18, 209, 209, 178, 147, 116, 85, 57, 21, 212, 212, 181, 150, 119, 88, 60, 21, 215, 215, 184, 153, 122, 91, 60];
    #[rustfmt::skip]
    pub const OCV_MEDIAN_BLUR_U8_K5: [u8; 64] = [6, 163, 163, 163, 132, 101, 70, 45, 9, 166, 166, 166, 135, 104, 73, 48, 12, 169, 169, 169, 138, 107, 76, 51, 15, 172, 172, 172, 141, 110, 79, 54, 18, 175, 175, 175, 144, 113, 82, 57, 21, 178, 178, 178, 147, 116, 85, 60, 21, 181, 181, 181, 150, 119, 88, 60, 21, 184, 184, 184, 153, 122, 91, 60];
    #[rustfmt::skip]
    pub const OCV_MORPHOLOGY_DILATE_U8_RECT3: [u8; 64] = [228, 228, 228, 197, 166, 135, 104, 73, 231, 231, 231, 200, 169, 138, 107, 76, 234, 234, 234, 203, 172, 141, 110, 79, 237, 237, 237, 206, 175, 144, 113, 82, 240, 240, 240, 209, 178, 147, 116, 85, 243, 243, 243, 212, 181, 150, 119, 88, 246, 246, 246, 215, 184, 153, 122, 91, 246, 246, 246, 215, 184, 153, 122, 91];
    #[rustfmt::skip]
    pub const OCV_MORPHOLOGY_ERODE_F32_RECT3: [f32; 64] = [0.0, 0.0, 163.0, 132.0, 101.0, 7e+01, 39.0, 39.0, 0.0, 0.0, 163.0, 132.0, 101.0, 7e+01, 39.0, 39.0, 3.0, 3.0, 166.0, 135.0, 104.0, 73.0, 42.0, 42.0, 6.0, 6.0, 169.0, 138.0, 107.0, 76.0, 45.0, 45.0, 9.0, 9.0, 172.0, 141.0, 1.1e+02, 79.0, 48.0, 48.0, 12.0, 12.0, 175.0, 144.0, 113.0, 82.0, 51.0, 51.0, 15.0, 15.0, 178.0, 147.0, 116.0, 85.0, 54.0, 54.0, 18.0, 18.0, 181.0, 1.5e+02, 119.0, 88.0, 57.0, 57.0];
    #[rustfmt::skip]
    pub const OCV_MORPHOLOGY_ERODE_U8C3_RECT3: [u8; 126] = [0, 18, 67, 0, 18, 36, 163, 18, 5, 132, 181, 5, 101, 150, 5, 70, 119, 168, 70, 119, 168, 0, 18, 67, 0, 18, 36, 163, 18, 5, 132, 181, 5, 101, 150, 5, 70, 119, 168, 70, 119, 168, 3, 21, 70, 3, 21, 39, 166, 21, 8, 135, 184, 8, 104, 153, 8, 73, 122, 171, 73, 122, 171, 6, 24, 73, 6, 24, 42, 169, 24, 11, 138, 187, 11, 107, 156, 11, 76, 125, 174, 76, 125, 174, 9, 27, 76, 9, 2, 45, 172, 2, 14, 141, 2, 14, 110, 159, 14, 79, 128, 177, 79, 128, 177, 12, 30, 79, 12, 2, 48, 175, 2, 17, 144, 2, 17, 113, 162, 17, 82, 131, 180, 82, 131, 180];
    #[rustfmt::skip]
    pub const OCV_MORPHOLOGY_ERODE_U8_CROSS3: [u8; 64] = [0, 0, 163, 132, 101, 70, 39, 39, 0, 3, 166, 135, 104, 73, 42, 39, 3, 6, 169, 138, 107, 76, 45, 42, 6, 9, 172, 141, 110, 79, 48, 45, 9, 12, 175, 144, 113, 82, 51, 48, 12, 15, 178, 147, 116, 85, 54, 51, 15, 18, 181, 150, 119, 88, 57, 54, 18, 21, 184, 153, 122, 91, 60, 57];
    #[rustfmt::skip]
    pub const OCV_MORPHOLOGY_ERODE_U8_RECT3: [u8; 64] = [0, 0, 163, 132, 101, 70, 39, 39, 0, 0, 163, 132, 101, 70, 39, 39, 3, 3, 166, 135, 104, 73, 42, 42, 6, 6, 169, 138, 107, 76, 45, 45, 9, 9, 172, 141, 110, 79, 48, 48, 12, 12, 175, 144, 113, 82, 51, 51, 15, 15, 178, 147, 116, 85, 54, 54, 18, 18, 181, 150, 119, 88, 57, 57];
    #[rustfmt::skip]
    pub const OCV_MORPHOLOGY_ERODE_U8_RECT3_ANCHOR00: [u8; 64] = [0, 163, 132, 101, 70, 39, 39, 39, 3, 166, 135, 104, 73, 42, 42, 42, 6, 169, 138, 107, 76, 45, 45, 45, 9, 172, 141, 110, 79, 48, 48, 48, 12, 175, 144, 113, 82, 51, 51, 51, 15, 178, 147, 116, 85, 54, 54, 54, 18, 181, 150, 119, 88, 57, 57, 57, 21, 184, 153, 122, 91, 60, 60, 60];
    #[rustfmt::skip]
    pub const OCV_MORPHOLOGY_ERODE_U8_RECT3_ITER0: [u8; 64] = [0, 225, 194, 163, 132, 101, 70, 39, 3, 228, 197, 166, 135, 104, 73, 42, 6, 231, 200, 169, 138, 107, 76, 45, 9, 234, 203, 172, 141, 110, 79, 48, 12, 237, 206, 175, 144, 113, 82, 51, 15, 240, 209, 178, 147, 116, 85, 54, 18, 243, 212, 181, 150, 119, 88, 57, 21, 246, 215, 184, 153, 122, 91, 60];
    #[rustfmt::skip]
    pub const OCV_MORPHOLOGY_ERODE_U8_RECT3_ITER2: [u8; 64] = [0, 0, 0, 101, 70, 39, 39, 39, 0, 0, 0, 101, 70, 39, 39, 39, 0, 0, 0, 101, 70, 39, 39, 39, 3, 3, 3, 104, 73, 42, 42, 42, 6, 6, 6, 107, 76, 45, 45, 45, 9, 9, 9, 110, 79, 48, 48, 48, 12, 12, 12, 113, 82, 51, 51, 51, 15, 15, 15, 116, 85, 54, 54, 54];
    #[rustfmt::skip]
    pub const OCV_MORPHOLOGY_ERODE_U8_RECT3_ITER2_REPLICATE: [u8; 64] = [0, 0, 0, 101, 70, 39, 39, 39, 0, 0, 0, 101, 70, 39, 39, 39, 0, 0, 0, 101, 70, 39, 39, 39, 3, 3, 3, 104, 73, 42, 42, 42, 6, 6, 6, 107, 76, 45, 45, 45, 9, 9, 9, 110, 79, 48, 48, 48, 12, 12, 12, 113, 82, 51, 51, 51, 15, 15, 15, 116, 85, 54, 54, 54];
    #[rustfmt::skip]
    pub const OCV_MORPHOLOGY_ERODE_U8_RECT3_REFLECT101: [u8; 64] = [0, 0, 163, 132, 101, 70, 39, 39, 0, 0, 163, 132, 101, 70, 39, 39, 3, 3, 166, 135, 104, 73, 42, 42, 6, 6, 169, 138, 107, 76, 45, 45, 9, 9, 172, 141, 110, 79, 48, 48, 12, 12, 175, 144, 113, 82, 51, 51, 15, 15, 178, 147, 116, 85, 54, 54, 18, 18, 181, 150, 119, 88, 57, 57];
    #[rustfmt::skip]
    pub const OCV_MORPHOLOGY_ERODE_U8_RECT3_REPLICATE: [u8; 64] = [0, 0, 163, 132, 101, 70, 39, 39, 0, 0, 163, 132, 101, 70, 39, 39, 3, 3, 166, 135, 104, 73, 42, 42, 6, 6, 169, 138, 107, 76, 45, 45, 9, 9, 172, 141, 110, 79, 48, 48, 12, 12, 175, 144, 113, 82, 51, 51, 15, 15, 178, 147, 116, 85, 54, 54, 18, 18, 181, 150, 119, 88, 57, 57];
    #[rustfmt::skip]
    pub const OCV_MORPHOLOGY_MORPH_BLACKHAT_U8_RECT3: [u8; 64] = [228, 3, 3, 3, 3, 3, 3, 34, 225, 0, 0, 0, 0, 0, 0, 31, 225, 0, 0, 0, 0, 0, 0, 31, 225, 0, 0, 0, 0, 0, 0, 31, 225, 0, 0, 0, 0, 0, 0, 31, 225, 0, 0, 0, 0, 0, 0, 31, 225, 0, 0, 0, 0, 0, 0, 31, 225, 0, 0, 0, 0, 0, 0, 31];
    #[rustfmt::skip]
    pub const OCV_MORPHOLOGY_MORPH_CLOSE_U8_RECT3: [u8; 64] = [228, 228, 197, 166, 135, 104, 73, 73, 228, 228, 197, 166, 135, 104, 73, 73, 231, 231, 200, 169, 138, 107, 76, 76, 234, 234, 203, 172, 141, 110, 79, 79, 237, 237, 206, 175, 144, 113, 82, 82, 240, 240, 209, 178, 147, 116, 85, 85, 243, 243, 212, 181, 150, 119, 88, 88, 246, 246, 215, 184, 153, 122, 91, 91];
    #[rustfmt::skip]
    pub const OCV_MORPHOLOGY_MORPH_GRADIENT_U8_RECT3: [u8; 64] = [228, 228, 65, 65, 65, 65, 65, 34, 231, 231, 68, 68, 68, 68, 68, 37, 231, 231, 68, 68, 68, 68, 68, 37, 231, 231, 68, 68, 68, 68, 68, 37, 231, 231, 68, 68, 68, 68, 68, 37, 231, 231, 68, 68, 68, 68, 68, 37, 231, 231, 68, 68, 68, 68, 68, 37, 228, 228, 65, 65, 65, 65, 65, 34];
    #[rustfmt::skip]
    pub const OCV_MORPHOLOGY_MORPH_OPEN_U8_RECT3: [u8; 64] = [0, 163, 163, 163, 132, 101, 70, 39, 3, 166, 166, 166, 135, 104, 73, 42, 6, 169, 169, 169, 138, 107, 76, 45, 9, 172, 172, 172, 141, 110, 79, 48, 12, 175, 175, 175, 144, 113, 82, 51, 15, 178, 178, 178, 147, 116, 85, 54, 18, 181, 181, 181, 150, 119, 88, 57, 18, 181, 181, 181, 150, 119, 88, 57];
    #[rustfmt::skip]
    pub const OCV_MORPHOLOGY_MORPH_OPEN_U8_RECT3_ITER2: [u8; 64] = [0, 101, 101, 101, 101, 101, 70, 39, 3, 104, 104, 104, 104, 104, 73, 42, 6, 107, 107, 107, 107, 107, 76, 45, 9, 110, 110, 110, 110, 110, 79, 48, 12, 113, 113, 113, 113, 113, 82, 51, 15, 116, 116, 116, 116, 116, 85, 54, 15, 116, 116, 116, 116, 116, 85, 54, 15, 116, 116, 116, 116, 116, 85, 54];
    #[rustfmt::skip]
    pub const OCV_MORPHOLOGY_MORPH_TOPHAT_U8_RECT3: [u8; 64] = [0, 62, 31, 0, 0, 0, 0, 0, 0, 62, 31, 0, 0, 0, 0, 0, 0, 62, 31, 0, 0, 0, 0, 0, 0, 62, 31, 0, 0, 0, 0, 0, 0, 62, 31, 0, 0, 0, 0, 0, 0, 62, 31, 0, 0, 0, 0, 0, 0, 62, 31, 0, 0, 0, 0, 0, 3, 65, 34, 3, 3, 3, 3, 3];
    #[rustfmt::skip]
    pub const OCV_PYRAMIDS_BUILD_PYRAMID_U8_8X8_LEVELS_0: [u8; 64] = [0, 225, 194, 163, 132, 101, 70, 39, 3, 228, 197, 166, 135, 104, 73, 42, 6, 231, 200, 169, 138, 107, 76, 45, 9, 234, 203, 172, 141, 110, 79, 48, 12, 237, 206, 175, 144, 113, 82, 51, 15, 240, 209, 178, 147, 116, 85, 54, 18, 243, 212, 181, 150, 119, 88, 57, 21, 246, 215, 184, 153, 122, 91, 60];
    #[rustfmt::skip]
    pub const OCV_PYRAMIDS_BUILD_PYRAMID_U8_8X8_LEVELS_1: [u8; 16] = [139, 180, 134, 76, 143, 184, 138, 80, 149, 190, 144, 86, 154, 196, 150, 92];
    #[rustfmt::skip]
    pub const OCV_PYRAMIDS_BUILD_PYRAMID_U8_8X8_LEVELS_2: [u8; 4] = [162, 135, 168, 141];
    #[rustfmt::skip]
    pub const OCV_PYRAMIDS_BUILD_PYRAMID_U8_8X8_LEVELS_3: [u8; 1] = [152];
    #[rustfmt::skip]
    pub const OCV_PYRAMIDS_DOWN_F32_8X8: [f32; 16] = [139.0, 180.25, 134.25, 76.125, 142.75, 184.0, 138.0, 79.875, 148.75, 1.9e+02, 144.0, 85.875, 154.375, 195.625, 149.625, 91.5];
    #[rustfmt::skip]
    pub const OCV_PYRAMIDS_DOWN_I16_SIGNED: [i16; 16] = [11, 52, 6, -52, 15, 56, 10, -48, 21, 62, 16, -42, 26, 68, 22, -36];
    #[rustfmt::skip]
    pub const OCV_PYRAMIDS_DOWN_U8C3: [u8; 36] = [139, 60, 77, 180, 165, 54, 134, 183, 152, 96, 145, 194, 143, 64, 81, 184, 169, 58, 138, 187, 156, 99, 148, 197, 148, 61, 86, 190, 151, 64, 144, 189, 162, 105, 154, 203];
    #[rustfmt::skip]
    pub const OCV_PYRAMIDS_DOWN_U8_8X8: [u8; 16] = [139, 180, 134, 76, 143, 184, 138, 80, 149, 190, 144, 86, 154, 196, 150, 92];
    #[rustfmt::skip]
    pub const OCV_PYRAMIDS_DOWN_U8_8X8_DSIZE_3X3: [u8; 9] = [139, 180, 134, 143, 184, 138, 149, 190, 144];
    #[rustfmt::skip]
    pub const OCV_PYRAMIDS_DOWN_U8_8X8_REFLECT: [u8; 16] = [84, 179, 133, 73, 88, 184, 138, 78, 94, 190, 144, 84, 100, 196, 150, 90];
    #[rustfmt::skip]
    pub const OCV_PYRAMIDS_DOWN_U8_8X8_REPLICATE: [u8; 16] = [70, 179, 133, 73, 74, 184, 138, 78, 80, 190, 144, 84, 86, 196, 150, 90];
    #[rustfmt::skip]
    pub const OCV_PYRAMIDS_DOWN_U8_9X7: [u8; 20] = [139, 180, 134, 96, 143, 184, 138, 99, 149, 190, 144, 105, 155, 196, 150, 111, 159, 200, 154, 115];
    #[rustfmt::skip]
    pub const OCV_PYRAMIDS_UP_U8_6X6: [u8; 144] = [57, 113, 194, 210, 195, 179, 164, 148, 133, 117, 106, 102, 58, 114, 195, 211, 196, 180, 165, 149, 134, 118, 106, 103, 59, 116, 196, 213, 197, 182, 166, 151, 135, 120, 108, 104, 61, 117, 198, 214, 199, 183, 168, 152, 137, 121, 109, 106, 62, 119, 199, 216, 200, 185, 169, 154, 138, 123, 111, 107, 64, 120, 201, 217, 202, 186, 171, 155, 140, 124, 112, 109, 65, 122, 202, 219, 203, 188, 172, 157, 141, 126, 114, 110, 67, 123, 204, 220, 205, 189, 174, 158, 143, 127, 115, 112, 68, 125, 205, 222, 206, 191, 175, 160, 144, 129, 117, 113, 70, 126, 207, 223, 208, 192, 177, 161, 146, 130, 118, 115, 71, 127, 208, 224, 209, 193, 178, 162, 147, 131, 120, 116, 71, 128, 208, 225, 209, 194, 178, 163, 147, 132, 120, 116];
    #[rustfmt::skip]
    pub const OCV_PYRAMIDS_DOWN_U8_8X8_DSIZE_5X5: [u8; 25] = [139, 180, 134, 76, 65, 143, 184, 138, 80, 68, 149, 190, 144, 86, 74, 154, 196, 150, 92, 80, 154, 196, 150, 92, 80];
    #[rustfmt::skip]
    pub const OCV_PYRAMIDS_DOWN_U8_9X7_DSIZE_4X4: [u8; 16] = [139, 180, 134, 96, 143, 184, 138, 99, 149, 190, 144, 105, 155, 196, 150, 111];
    #[rustfmt::skip]
    pub const OCV_PYRAMIDS_DOWN_U8_8X8_DSIZE_4X5: [u8; 20] = [139, 180, 134, 76, 143, 184, 138, 80, 149, 190, 144, 86, 154, 196, 150, 92, 154, 196, 150, 92];
    #[rustfmt::skip]
    pub const OCV_PYRAMIDS_DOWN_U8_8X8_DSIZE_5X3: [u8; 15] = [139, 180, 134, 76, 65, 143, 184, 138, 80, 68, 149, 190, 144, 86, 74];
    #[rustfmt::skip]
    pub const OCV_PYRAMIDS_DOWN_U8_8X8_WRAP: [u8; 16] = [90, 186, 140, 77, 89, 184, 138, 76, 95, 190, 144, 82, 99, 195, 149, 86];
    #[rustfmt::skip]
    pub const OCV_PYRAMIDS_DOWN_F32_9X7: [f32; 20] = [139.0, 180.25, 134.25, 95.5, 142.75, 184.0, 138.0, 99.25, 148.75, 190.0, 144.0, 105.25, 154.75, 196.0, 150.0, 111.25, 158.5, 199.75, 153.75, 115.0];
    #[rustfmt::skip]
    pub const OCV_PYRAMIDS_DOWN_F32_8X8_THIRD: [f32; 16] = [46.333336, 60.083332, 44.75, 25.375002, 47.583336, 61.333332, 46.0, 26.625002, 49.583336, 63.33333, 48.0, 28.625002, 51.458336, 65.20833, 49.875, 30.500002];
    #[rustfmt::skip]
    pub const OCV_PYRAMIDS_DOWN_F64_9X7_THIRD: [f64; 20] = [46.333333333333336, 60.08333333333334, 44.75, 31.83333333333333, 47.583333333333336, 61.33333333333334, 46.0, 33.08333333333333, 49.583333333333336, 63.33333333333334, 48.0, 35.083333333333336, 51.583333333333336, 65.33333333333334, 50.0, 37.083333333333336, 52.833333333333336, 66.58333333333334, 51.25, 38.333333333333336];
    #[rustfmt::skip]
    pub const OCV_PYRAMIDS_UP_U8_8X8: [u8; 256] = [57, 113, 194, 210, 195, 179, 164, 148, 133, 117, 102, 86, 71, 55, 44, 40, 58, 114, 195, 211, 196, 180, 165, 149, 134, 118, 103, 87, 72, 56, 44, 41, 59, 116, 196, 213, 197, 182, 166, 151, 135, 120, 104, 89, 73, 58, 46, 42, 61, 117, 198, 214, 199, 183, 168, 152, 137, 121, 106, 90, 75, 59, 47, 44, 62, 119, 199, 216, 200, 185, 169, 154, 138, 123, 107, 92, 76, 61, 49, 45, 64, 120, 201, 217, 202, 186, 171, 155, 140, 124, 109, 93, 78, 62, 50, 47, 65, 122, 202, 219, 203, 188, 172, 157, 141, 126, 110, 95, 79, 64, 52, 48, 67, 123, 204, 220, 205, 189, 174, 158, 143, 127, 112, 96, 81, 65, 53, 50, 68, 125, 205, 222, 206, 191, 175, 160, 144, 129, 113, 98, 82, 67, 55, 51, 70, 126, 207, 223, 208, 192, 177, 161, 146, 130, 115, 99, 84, 68, 56, 53, 71, 128, 208, 225, 209, 194, 178, 163, 147, 132, 116, 101, 85, 70, 58, 54, 73, 129, 210, 226, 211, 195, 180, 164, 149, 133, 118, 102, 87, 71, 59, 56, 74, 131, 211, 228, 212, 197, 181, 166, 150, 135, 119, 104, 88, 73, 61, 57, 76, 132, 213, 229, 214, 198, 183, 167, 152, 136, 121, 105, 90, 74, 62, 59, 77, 133, 214, 230, 215, 199, 184, 168, 153, 137, 122, 106, 91, 75, 64, 60, 77, 134, 214, 231, 215, 200, 184, 169, 153, 138, 122, 107, 91, 76, 64, 60];
    #[rustfmt::skip]
    pub const OCV_PYRAMIDS_UP_U8C3: [u8; 504] = [57, 42, 91, 113, 34, 83, 194, 51, 68, 210, 131, 52, 195, 212, 37, 179, 228, 21, 164, 213, 38, 148, 197, 118, 133, 182, 199, 117, 166, 215, 102, 151, 200, 86, 135, 184, 75, 124, 173, 71, 120, 169, 58, 43, 92, 114, 35, 84, 195, 52, 69, 211, 132, 53, 196, 213, 38, 180, 229, 22, 165, 214, 39, 149, 198, 119, 134, 183, 200, 118, 167, 216, 103, 152, 201, 87, 136, 185, 75, 124, 173, 72, 121, 170, 59, 44, 93, 116, 37, 86, 196, 53, 70, 213, 134, 55, 197, 214, 39, 182, 231, 24, 166, 215, 40, 151, 200, 121, 135, 184, 201, 120, 169, 218, 104, 153, 202, 89, 138, 187, 77, 126, 175, 73, 122, 171, 61, 46, 95, 117, 38, 87, 198, 55, 72, 214, 135, 56, 199, 216, 41, 183, 232, 25, 168, 217, 42, 152, 201, 122, 137, 186, 203, 121, 170, 219, 106, 155, 204, 90, 139, 188, 78, 127, 176, 75, 124, 173, 62, 47, 96, 119, 40, 89, 199, 56, 73, 216, 137, 58, 200, 217, 42, 185, 234, 27, 169, 218, 43, 154, 203, 124, 138, 187, 204, 123, 172, 221, 107, 156, 205, 92, 141, 190, 80, 129, 178, 76, 125, 174, 64, 49, 98, 120, 41, 90, 201, 58, 75, 217, 138, 59, 202, 219, 44, 186, 235, 28, 171, 220, 45, 155, 204, 125, 140, 189, 206, 124, 173, 222, 109, 158, 207, 93, 142, 191, 81, 130, 179, 78, 127, 176, 65, 50, 99, 122, 43, 92, 202, 59, 76, 219, 140, 61, 203, 220, 45, 188, 237, 30, 172, 221, 46, 157, 206, 127, 141, 190, 207, 126, 175, 224, 110, 159, 208, 95, 144, 193, 83, 132, 181, 79, 128, 177, 67, 52, 101, 123, 44, 93, 204, 61, 78, 220, 141, 62, 205, 222, 47, 189, 238, 31, 174, 223, 48, 158, 207, 128, 143, 192, 209, 127, 176, 225, 112, 161, 210, 96, 145, 194, 84, 133, 182, 81, 130, 179, 68, 53, 102, 125, 46, 95, 205, 58, 79, 222, 127, 64, 206, 199, 48, 191, 224, 33, 175, 220, 49, 160, 209, 130, 144, 193, 210, 129, 178, 227, 113, 162, 211, 98, 147, 196, 86, 135, 184, 82, 131, 180, 70, 55, 104, 126, 47, 96, 207, 48, 81, 223, 80, 65, 208, 129, 50, 192, 177, 34, 177, 210, 51, 161, 210, 131, 146, 195, 212, 130, 179, 228, 115, 164, 213, 99, 148, 197, 87, 136, 185, 84, 133, 182, 71, 56, 105, 127, 48, 97, 208, 37, 82, 224, 33, 66, 209, 58, 51, 193, 130, 35, 178, 199, 52, 162, 211, 132, 147, 196, 213, 131, 180, 229, 116, 165, 214, 100, 149, 198, 89, 138, 187, 85, 134, 183, 71, 56, 105, 128, 49, 98, 208, 33, 82, 225, 18, 67, 209, 34, 51, 194, 115, 36, 178, 195, 52, 163, 212, 133, 147, 196, 213, 132, 181, 230, 116, 165, 214, 101, 150, 199, 89, 138, 187, 85, 134, 183];
    #[rustfmt::skip]
    pub const OCV_PYRAMIDS_UP_U8_9X7: [u8; 252] = [57, 113, 194, 210, 195, 179, 164, 148, 133, 117, 102, 86, 75, 71, 58, 114, 195, 211, 196, 180, 165, 149, 134, 118, 103, 87, 75, 72, 59, 116, 196, 213, 197, 182, 166, 151, 135, 120, 104, 89, 77, 73, 61, 117, 198, 214, 199, 183, 168, 152, 137, 121, 106, 90, 78, 75, 62, 119, 199, 216, 200, 185, 169, 154, 138, 123, 107, 92, 80, 76, 64, 120, 201, 217, 202, 186, 171, 155, 140, 124, 109, 93, 81, 78, 65, 122, 202, 219, 203, 188, 172, 157, 141, 126, 110, 95, 83, 79, 67, 123, 204, 220, 205, 189, 174, 158, 143, 127, 112, 96, 84, 81, 68, 125, 205, 222, 206, 191, 175, 160, 144, 129, 113, 98, 86, 82, 70, 126, 207, 223, 208, 192, 177, 161, 146, 130, 115, 99, 87, 84, 71, 128, 208, 225, 209, 194, 178, 163, 147, 132, 116, 101, 89, 85, 73, 129, 210, 226, 211, 195, 180, 164, 149, 133, 118, 102, 90, 87, 74, 131, 211, 228, 212, 197, 181, 166, 150, 135, 119, 104, 92, 88, 76, 132, 213, 229, 214, 198, 183, 167, 152, 136, 121, 105, 93, 90, 77, 134, 214, 231, 215, 200, 184, 169, 153, 138, 122, 107, 95, 91, 79, 135, 216, 232, 217, 201, 186, 170, 155, 139, 124, 108, 96, 93, 80, 136, 217, 233, 218, 202, 187, 171, 156, 140, 125, 109, 98, 94, 80, 137, 217, 234, 218, 203, 187, 172, 156, 141, 125, 110, 98, 94];
    #[rustfmt::skip]
    pub const OCV_PYRAMIDS_UP_U8_6X6_DSIZE_13X13: [u8; 169] = [57, 113, 194, 210, 195, 179, 164, 148, 133, 117, 106, 102, 102, 58, 114, 195, 211, 196, 180, 165, 149, 134, 118, 106, 103, 103, 59, 116, 196, 213, 197, 182, 166, 151, 135, 120, 108, 104, 104, 61, 117, 198, 214, 199, 183, 168, 152, 137, 121, 109, 106, 106, 62, 119, 199, 216, 200, 185, 169, 154, 138, 123, 111, 107, 107, 64, 120, 201, 217, 202, 186, 171, 155, 140, 124, 112, 109, 109, 65, 122, 202, 219, 203, 188, 172, 157, 141, 126, 114, 110, 110, 67, 123, 204, 220, 205, 189, 174, 158, 143, 127, 115, 112, 112, 68, 125, 205, 222, 206, 191, 175, 160, 144, 129, 117, 113, 113, 70, 126, 207, 223, 208, 192, 177, 161, 146, 130, 118, 115, 115, 71, 127, 208, 224, 209, 193, 178, 162, 147, 131, 120, 116, 116, 71, 128, 208, 225, 209, 194, 178, 163, 147, 132, 120, 116, 116, 71, 127, 208, 224, 209, 193, 178, 162, 147, 131, 120, 116, 116];
    #[rustfmt::skip]
    pub const OCV_PYRAMIDS_UP_U8_6X6_DSIZE_13X11: [u8; 143] = [57, 113, 194, 210, 195, 179, 164, 148, 133, 117, 106, 102, 102, 58, 114, 195, 211, 196, 180, 165, 149, 134, 118, 106, 103, 103, 59, 116, 196, 213, 197, 182, 166, 151, 135, 120, 108, 104, 104, 61, 117, 198, 214, 199, 183, 168, 152, 137, 121, 109, 106, 106, 62, 119, 199, 216, 200, 185, 169, 154, 138, 123, 111, 107, 107, 64, 120, 201, 217, 202, 186, 171, 155, 140, 124, 112, 109, 109, 65, 122, 202, 219, 203, 188, 172, 157, 141, 126, 114, 110, 110, 67, 123, 204, 220, 205, 189, 174, 158, 143, 127, 115, 112, 112, 68, 125, 205, 222, 206, 191, 175, 160, 144, 129, 117, 113, 113, 70, 126, 207, 223, 208, 192, 177, 161, 146, 130, 118, 115, 115, 71, 127, 208, 224, 209, 193, 178, 162, 147, 131, 120, 116, 116];
    #[rustfmt::skip]
    pub const OCV_PYRAMIDS_UP_U8_6X6_DSIZE_11X11: [u8; 121] = [57, 113, 194, 210, 195, 179, 164, 148, 133, 117, 106, 58, 114, 195, 211, 196, 180, 165, 149, 134, 118, 106, 59, 116, 196, 213, 197, 182, 166, 151, 135, 120, 108, 61, 117, 198, 214, 199, 183, 168, 152, 137, 121, 109, 62, 119, 199, 216, 200, 185, 169, 154, 138, 123, 111, 64, 120, 201, 217, 202, 186, 171, 155, 140, 124, 112, 65, 122, 202, 219, 203, 188, 172, 157, 141, 126, 114, 67, 123, 204, 220, 205, 189, 174, 158, 143, 127, 115, 68, 125, 205, 222, 206, 191, 175, 160, 144, 129, 117, 70, 126, 207, 223, 208, 192, 177, 161, 146, 130, 118, 71, 127, 208, 224, 209, 193, 178, 162, 147, 131, 120];
    #[rustfmt::skip]
    pub const OCV_PYRAMIDS_UP_U8C3_DSIZE_15X13: [u8; 585] = [57, 42, 91, 113, 34, 83, 194, 51, 68, 210, 131, 52, 195, 212, 37, 179, 228, 21, 164, 213, 38, 148, 197, 118, 133, 182, 199, 117, 166, 215, 102, 151, 200, 86, 135, 184, 75, 124, 173, 71, 120, 169, 71, 120, 169, 58, 43, 92, 114, 35, 84, 195, 52, 69, 211, 132, 53, 196, 213, 38, 180, 229, 22, 165, 214, 39, 149, 198, 119, 134, 183, 200, 118, 167, 216, 103, 152, 201, 87, 136, 185, 75, 124, 173, 72, 121, 170, 72, 121, 170, 59, 44, 93, 116, 37, 86, 196, 53, 70, 213, 134, 55, 197, 214, 39, 182, 231, 24, 166, 215, 40, 151, 200, 121, 135, 184, 201, 120, 169, 218, 104, 153, 202, 89, 138, 187, 77, 126, 175, 73, 122, 171, 73, 122, 171, 61, 46, 95, 117, 38, 87, 198, 55, 72, 214, 135, 56, 199, 216, 41, 183, 232, 25, 168, 217, 42, 152, 201, 122, 137, 186, 203, 121, 170, 219, 106, 155, 204, 90, 139, 188, 78, 127, 176, 75, 124, 173, 75, 124, 173, 62, 47, 96, 119, 40, 89, 199, 56, 73, 216, 137, 58, 200, 217, 42, 185, 234, 27, 169, 218, 43, 154, 203, 124, 138, 187, 204, 123, 172, 221, 107, 156, 205, 92, 141, 190, 80, 129, 178, 76, 125, 174, 76, 125, 174, 64, 49, 98, 120, 41, 90, 201, 58, 75, 217, 138, 59, 202, 219, 44, 186, 235, 28, 171, 220, 45, 155, 204, 125, 140, 189, 206, 124, 173, 222, 109, 158, 207, 93, 142, 191, 81, 130, 179, 78, 127, 176, 78, 127, 176, 65, 50, 99, 122, 43, 92, 202, 59, 76, 219, 140, 61, 203, 220, 45, 188, 237, 30, 172, 221, 46, 157, 206, 127, 141, 190, 207, 126, 175, 224, 110, 159, 208, 95, 144, 193, 83, 132, 181, 79, 128, 177, 79, 128, 177, 67, 52, 101, 123, 44, 93, 204, 61, 78, 220, 141, 62, 205, 222, 47, 189, 238, 31, 174, 223, 48, 158, 207, 128, 143, 192, 209, 127, 176, 225, 112, 161, 210, 96, 145, 194, 84, 133, 182, 81, 130, 179, 81, 130, 179, 68, 53, 102, 125, 46, 95, 205, 58, 79, 222, 127, 64, 206, 199, 48, 191, 224, 33, 175, 220, 49, 160, 209, 130, 144, 193, 210, 129, 178, 227, 113, 162, 211, 98, 147, 196, 86, 135, 184, 82, 131, 180, 82, 131, 180, 70, 55, 104, 126, 47, 96, 207, 48, 81, 223, 80, 65, 208, 129, 50, 192, 177, 34, 177, 210, 51, 161, 210, 131, 146, 195, 212, 130, 179, 228, 115, 164, 213, 99, 148, 197, 87, 136, 185, 84, 133, 182, 84, 133, 182, 71, 56, 105, 127, 48, 97, 208, 37, 82, 224, 33, 66, 209, 58, 51, 193, 130, 35, 178, 199, 52, 162, 211, 132, 147, 196, 213, 131, 180, 229, 116, 165, 214, 100, 149, 198, 89, 138, 187, 85, 134, 183, 85, 134, 183, 71, 56, 105, 128, 49, 98, 208, 33, 82, 225, 18, 67, 209, 34, 51, 194, 115, 36, 178, 195, 52, 163, 212, 133, 147, 196, 213, 132, 181, 230, 116, 165, 214, 101, 150, 199, 89, 138, 187, 85, 134, 183, 85, 134, 183, 71, 56, 105, 127, 48, 97, 208, 37, 82, 224, 33, 66, 209, 58, 51, 193, 130, 35, 178, 199, 52, 162, 211, 132, 147, 196, 213, 131, 180, 229, 116, 165, 214, 100, 149, 198, 89, 138, 187, 85, 134, 183, 85, 134, 183];
    #[rustfmt::skip]
    pub const OCV_PYRAMIDS_UP_I16_SIGNED: [i16; 144] = [-8647, -1391, 8994, 11122, 9123, 7123, 5124, 3124, 1125, -875, -2374, -2874, -8550, -1294, 9091, 11219, 9220, 7220, 5221, 3221, 1222, -778, -2278, -2777, -8357, -1100, 9284, 11413, 9413, 7414, 5414, 3415, 1415, -584, -2084, -2584, -8163, -907, 9478, 11606, 9607, 7607, 5608, 3608, 1609, -391, -1891, -2390, -7970, -713, 9671, 11800, 9800, 7801, 5801, 3802, 1802, -197, -1697, -2197, -7776, -520, 9865, 11993, 9994, 7994, 5995, 3995, 1996, -4, -1504, -2003, -7583, -326, 10058, 12187, 10187, 8188, 6188, 4189, 2189, 190, -1310, -1810, -7389, -133, 10252, 12380, 10381, 8381, 6382, 4382, 2383, 383, -1117, -1616, -7196, 61, 10445, 12574, 10574, 8575, 6575, 4576, 2576, 577, -923, -1423, -7002, 254, 10639, 12767, 10768, 8768, 6769, 4769, 2770, 770, -730, -1229, -6857, 399, 10784, 12912, 10913, 8913, 6914, 4914, 2915, 915, -584, -1084, -6809, 448, 10832, 12961, 10961, 8962, 6962, 4963, 2963, 964, -536, -1036];
    #[rustfmt::skip]
    pub const OCV_PYRAMIDS_UP_F32_6X6: [f32; 144] = [57.0, 113.25, 193.75, 210.25, 194.75, 179.25, 163.75, 148.25, 132.75, 117.25, 105.625, 101.75, 57.75, 114.0, 194.5, 211.0, 195.5, 180.0, 164.5, 149.0, 133.5, 118.0, 106.375, 102.5, 59.25, 115.5, 196.0, 212.5, 197.0, 181.5, 166.0, 150.5, 135.0, 119.5, 107.875, 104.0, 60.75, 117.0, 197.5, 214.0, 198.5, 183.0, 167.5, 152.0, 136.5, 121.0, 109.375, 105.5, 62.25, 118.5, 199.0, 215.5, 200.0, 184.5, 169.0, 153.5, 138.0, 122.5, 110.875, 107.0, 63.75, 120.0, 200.5, 217.0, 201.5, 186.0, 170.5, 155.0, 139.5, 124.0, 112.375, 108.5, 65.25, 121.5, 202.0, 218.5, 203.0, 187.5, 172.0, 156.5, 141.0, 125.5, 113.875, 110.0, 66.75, 123.0, 203.5, 220.0, 204.5, 189.0, 173.5, 158.0, 142.5, 127.0, 115.375, 111.5, 68.25, 124.5, 205.0, 221.5, 206.0, 190.5, 175.0, 159.5, 144.0, 128.5, 116.875, 113.0, 69.75, 126.0, 206.5, 223.0, 207.5, 192.0, 176.5, 161.0, 145.5, 130.0, 118.375, 114.5, 70.875, 127.125, 207.625, 224.125, 208.625, 193.125, 177.625, 162.125, 146.625, 131.125, 119.5, 115.625, 71.25, 127.5, 208.0, 224.5, 209.0, 193.5, 178.0, 162.5, 147.0, 131.5, 119.875, 116.0];
    #[rustfmt::skip]
    pub const OCV_PYRAMIDS_UP_F32_6X6_THIRD: [f32; 144] = [19.0, 37.75, 64.583336, 70.08333, 64.916664, 59.75, 54.583336, 49.416664, 44.25, 39.083336, 35.208336, 33.916668, 19.25, 38.0, 64.833336, 70.33333, 65.166664, 60.0, 54.833332, 49.666664, 44.5, 39.333336, 35.458336, 34.166668, 19.75, 38.5, 65.333336, 70.83333, 65.666664, 60.5, 55.333336, 50.166664, 45.0, 39.833336, 35.958336, 34.666668, 20.25, 39.0, 65.833336, 71.33333, 66.166664, 61.0, 55.833332, 50.666664, 45.5, 40.333336, 36.458336, 35.166668, 20.75, 39.5, 66.333336, 71.83333, 66.666664, 61.5, 56.333336, 51.166664, 46.0, 40.833336, 36.958336, 35.666668, 21.25, 40.0, 66.833336, 72.33333, 67.166664, 62.0, 56.833332, 51.666664, 46.5, 41.333336, 37.458336, 36.166668, 21.75, 40.5, 67.333336, 72.83333, 67.666664, 62.5, 57.333336, 52.166664, 47.0, 41.833336, 37.958336, 36.666668, 22.25, 41.0, 67.833336, 73.33333, 68.166664, 63.0, 57.833332, 52.666664, 47.5, 42.333336, 38.458336, 37.166668, 22.75, 41.5, 68.333336, 73.83333, 68.666664, 63.5, 58.333336, 53.166664, 48.0, 42.833336, 38.958336, 37.666664, 23.25, 42.0, 68.833336, 74.33333, 69.166664, 64.0, 58.833332, 53.666664, 48.5, 43.333336, 39.458336, 38.166668, 23.625, 42.375, 69.208336, 74.70833, 69.541664, 64.375, 59.208336, 54.041664, 48.875, 43.708336, 39.833336, 38.541664, 23.75, 42.5, 69.333336, 74.83333, 69.666664, 64.5, 59.333332, 54.166664, 49.0, 43.833336, 39.958336, 38.666668];
    #[rustfmt::skip]
    pub const OCV_PYRAMIDS_UP_F32_6X6_THIRD_DSIZE_13X11: [f32; 143] = [19.0, 37.75, 64.583336, 70.08333, 64.916664, 59.75, 54.583336, 49.416664, 44.25, 39.083336, 35.208336, 33.916668, 33.916668, 19.25, 38.0, 64.833336, 70.33333, 65.166664, 60.0, 54.833332, 49.666664, 44.5, 39.333336, 35.458336, 34.166668, 34.166668, 19.75, 38.5, 65.333336, 70.83333, 65.666664, 60.5, 55.333336, 50.166664, 45.0, 39.833336, 35.958336, 34.666668, 34.666668, 20.25, 39.0, 65.833336, 71.33333, 66.166664, 61.0, 55.833332, 50.666664, 45.5, 40.333336, 36.458336, 35.166668, 35.166668, 20.75, 39.5, 66.333336, 71.83333, 66.666664, 61.5, 56.333336, 51.166664, 46.0, 40.833336, 36.958336, 35.666668, 35.666668, 21.25, 40.0, 66.833336, 72.33333, 67.166664, 62.0, 56.833332, 51.666664, 46.5, 41.333336, 37.458336, 36.166668, 36.166668, 21.75, 40.5, 67.333336, 72.83333, 67.666664, 62.5, 57.333336, 52.166664, 47.0, 41.833336, 37.958336, 36.666668, 36.666668, 22.25, 41.0, 67.833336, 73.33333, 68.166664, 63.0, 57.833332, 52.666664, 47.5, 42.333336, 38.458336, 37.166668, 37.166668, 22.75, 41.5, 68.333336, 73.83333, 68.666664, 63.5, 58.333336, 53.166664, 48.0, 42.833336, 38.958336, 37.666664, 37.666664, 23.25, 42.0, 68.833336, 74.33333, 69.166664, 64.0, 58.833332, 53.666664, 48.5, 43.333336, 39.458336, 38.166668, 38.166668, 23.625, 42.375, 69.208336, 74.70833, 69.541664, 64.375, 59.208336, 54.041664, 48.875, 43.708336, 39.833336, 38.541664, 38.541664];
    #[rustfmt::skip]
    pub const OCV_PYRAMIDS_UP_F32_6X6_THIRD_DSIZE_13X13: [f32; 169] = [19.0, 37.75, 64.583336, 70.08333, 64.916664, 59.75, 54.583336, 49.416664, 44.25, 39.083336, 35.208336, 33.916668, 33.916668, 19.25, 38.0, 64.833336, 70.33333, 65.166664, 60.0, 54.833332, 49.666664, 44.5, 39.333336, 35.458336, 34.166668, 34.166668, 19.75, 38.5, 65.333336, 70.83333, 65.666664, 60.5, 55.333336, 50.166664, 45.0, 39.833336, 35.958336, 34.666668, 34.666668, 20.25, 39.0, 65.833336, 71.33333, 66.166664, 61.0, 55.833332, 50.666664, 45.5, 40.333336, 36.458336, 35.166668, 35.166668, 20.75, 39.5, 66.333336, 71.83333, 66.666664, 61.5, 56.333336, 51.166664, 46.0, 40.833336, 36.958336, 35.666668, 35.666668, 21.25, 40.0, 66.833336, 72.33333, 67.166664, 62.0, 56.833332, 51.666664, 46.5, 41.333336, 37.458336, 36.166668, 36.166668, 21.75, 40.5, 67.333336, 72.83333, 67.666664, 62.5, 57.333336, 52.166664, 47.0, 41.833336, 37.958336, 36.666668, 36.666668, 22.25, 41.0, 67.833336, 73.33333, 68.166664, 63.0, 57.833332, 52.666664, 47.5, 42.333336, 38.458336, 37.166668, 37.166668, 22.75, 41.5, 68.333336, 73.83333, 68.666664, 63.5, 58.333336, 53.166664, 48.0, 42.833336, 38.958336, 37.666664, 37.666664, 23.25, 42.0, 68.833336, 74.33333, 69.166664, 64.0, 58.833332, 53.666664, 48.5, 43.333336, 39.458336, 38.166668, 38.166668, 23.625, 42.375, 69.208336, 74.70833, 69.541664, 64.375, 59.208336, 54.041664, 48.875, 43.708336, 39.833336, 38.541664, 38.541664, 23.75, 42.5, 69.333336, 74.83333, 69.666664, 64.5, 59.333332, 54.166664, 49.0, 43.833336, 39.958336, 38.666668, 38.666668, 23.625, 42.375, 69.208336, 74.70833, 69.541664, 64.375, 59.208336, 54.041664, 48.875, 43.708336, 39.833336, 38.541664, 38.541664];
    #[rustfmt::skip]
    pub const OCV_PYRAMIDS_UP_U8_6X6_REFLECT101: [u8; 144] = [57, 113, 194, 210, 195, 179, 164, 148, 133, 117, 106, 102, 58, 114, 195, 211, 196, 180, 165, 149, 134, 118, 106, 103, 59, 116, 196, 213, 197, 182, 166, 151, 135, 120, 108, 104, 61, 117, 198, 214, 199, 183, 168, 152, 137, 121, 109, 106, 62, 119, 199, 216, 200, 185, 169, 154, 138, 123, 111, 107, 64, 120, 201, 217, 202, 186, 171, 155, 140, 124, 112, 109, 65, 122, 202, 219, 203, 188, 172, 157, 141, 126, 114, 110, 67, 123, 204, 220, 205, 189, 174, 158, 143, 127, 115, 112, 68, 125, 205, 222, 206, 191, 175, 160, 144, 129, 117, 113, 70, 126, 207, 223, 208, 192, 177, 161, 146, 130, 118, 115, 71, 127, 208, 224, 209, 193, 178, 162, 147, 131, 120, 116, 71, 128, 208, 225, 209, 194, 178, 163, 147, 132, 120, 116];
    #[rustfmt::skip]
    pub const OCV_REMAP_F32_LINEAR_FRAC_CONSTANT: [f32; 64] = [70.59375, 219.46875, 191.375, 163.28125, 135.1875, 107.09375, 79.96875, 51.875, 73.03125, 221.90625, 193.8125, 165.71875, 137.625, 109.53125, 82.40625, 54.3125, 75.375, 224.25, 196.15625, 168.0625, 139.96875, 111.875, 84.75, 56.65625, 77.8125, 226.6875, 198.59375, 170.5, 142.40625, 114.3125, 87.1875, 59.09375, 80.25, 229.125, 201.03125, 172.9375, 144.84375, 116.75, 89.625, 61.53125, 82.59375, 231.46875, 203.375, 175.28125, 147.1875, 119.09375, 91.96875, 63.875, 85.03125, 233.90625, 205.8125, 177.71875, 149.625, 121.53125, 94.40625, 66.3125, 87.375, 236.25, 208.15625, 180.0625, 151.96875, 123.875, 96.75, 68.65625];
    #[rustfmt::skip]
    pub const OCV_REMAP_F32_LINEAR_TRANSPARENT_DST_ZEROS: [f32; 64] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 72.791664, 57.9375, 43.083332, 28.229168, 14.34375, 0.0, 0.0, 0.0, 74.229164, 59.375, 44.520836, 29.666668, 15.78125, 0.0, 0.0, 0.0, 75.666664, 60.8125, 45.958336, 31.104168, 17.21875, 0.0, 0.0, 0.0, 77.104164, 62.25, 47.395836, 32.541668, 18.65625, 0.0, 0.0, 0.0, 78.447914, 63.59375, 48.739582, 33.885418, 20.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    #[rustfmt::skip]
    pub const OCV_REMAP_F64_LINEAR_FRAC_CONSTANT: [f64; 64] = [23.53125, 73.15625, 63.79166666666667, 54.427083333333336, 45.0625, 35.697916666666664, 26.65625, 17.291666666666664, 24.34375, 73.96875, 64.60416666666667, 55.239583333333336, 45.875, 36.510416666666664, 27.46875, 18.104166666666664, 25.125, 74.75, 65.38541666666667, 56.02083333333334, 46.65625, 37.291666666666664, 28.249999999999996, 18.885416666666664, 25.9375, 75.5625, 66.19791666666667, 56.833333333333336, 47.46875, 38.104166666666664, 29.062499999999996, 19.697916666666664, 26.75, 76.375, 67.01041666666667, 57.64583333333334, 48.28125, 38.916666666666664, 29.875, 20.510416666666664, 27.53125, 77.15625, 67.79166666666667, 58.427083333333336, 49.0625, 39.697916666666664, 30.656249999999996, 21.291666666666664, 28.34375, 77.96875, 68.60416666666667, 59.239583333333336, 49.875, 40.510416666666664, 31.468749999999996, 22.104166666666664, 29.125, 78.75, 69.38541666666667, 60.02083333333334, 50.65625, 41.291666666666664, 32.25, 22.885416666666664];
    #[rustfmt::skip]
    pub const OCV_REMAP_I16_LINEAR_FRAC_CONSTANT: [i16; 64] = [-6893, 12311, 8687, 5063, 1439, -2185, -5684, -9308, -6579, 12626, 9002, 5378, 1754, -1870, -5370, -8994, -6277, 12928, 9304, 5680, 2056, -1568, -5067, -8691, -5962, 13243, 9619, 5994, 2370, -1254, -4753, -8377, -5648, 13557, 9933, 6309, 2685, -939, -4438, -8062, -5345, 13859, 10235, 6611, 2987, -637, -4136, -7760, -5031, 14174, 10550, 6926, 3302, -322, -3822, -7446, -4729, 14476, 10852, 7228, 3604, -20, -3519, -7143];
    #[rustfmt::skip]
    pub const OCV_REMAP_I16_LINEAR_OUT_REPLICATE: [i16; 64] = [-15226, -15226, -15226, 13799, 9800, 5801, 1802, -2197, -14839, -14839, -14839, 14186, 10187, 6188, 2189, -1810, -14452, -14452, -14452, 14573, 10574, 6575, 2576, -1423, -14065, -14065, -14065, 14960, 10961, 6962, 2963, -1036, -13678, -13678, -13678, 15347, 11348, 7349, 3350, -649, -13291, -13291, -13291, 15734, 11735, 7736, 3737, -262, -13291, -13291, -13291, 15734, 11735, 7736, 3737, -262, -13291, -13291, -13291, 15734, 11735, 7736, 3737, -262];
    #[rustfmt::skip]
    pub const OCV_REMAP_TRANSPARENT_MAP_X: [f32; 64] = [-1.5, -0.071428575, 1.3571428, 2.7857144, 4.214286, 5.642857, 7.071429, 8.5, -1.5, -0.071428575, 1.3571428, 2.7857144, 4.214286, 5.642857, 7.071429, 8.5, -1.5, -0.071428575, 1.3571428, 2.7857144, 4.214286, 5.642857, 7.071429, 8.5, -1.5, -0.071428575, 1.3571428, 2.7857144, 4.214286, 5.642857, 7.071429, 8.5, -1.5, -0.071428575, 1.3571428, 2.7857144, 4.214286, 5.642857, 7.071429, 8.5, -1.5, -0.071428575, 1.3571428, 2.7857144, 4.214286, 5.642857, 7.071429, 8.5, -1.5, -0.071428575, 1.3571428, 2.7857144, 4.214286, 5.642857, 7.071429, 8.5, -1.5, -0.071428575, 1.3571428, 2.7857144, 4.214286, 5.642857, 7.071429, 8.5];
    #[rustfmt::skip]
    pub const OCV_REMAP_U16_LINEAR_FRAC_CONSTANT: [u16; 64] = [18143, 56403, 49183, 41963, 34743, 27523, 20552, 13332, 18769, 57030, 49810, 42590, 35370, 28150, 21178, 13958, 19371, 57632, 50412, 43192, 35972, 28752, 21781, 14561, 19998, 58259, 51039, 43818, 36598, 29378, 22407, 15187, 20624, 58885, 51665, 44445, 37225, 30005, 23034, 15814, 21227, 59487, 52267, 45047, 37827, 30607, 23636, 16416, 21853, 60114, 52894, 45674, 38454, 31234, 24262, 17042, 22455, 60716, 53496, 46276, 39056, 31836, 24865, 17645];
    #[rustfmt::skip]
    pub const OCV_REMAP_U8C3_LINEAR_TRANSPARENT_DST_ZEROS: [u8; 126] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 218, 99, 60, 174, 223, 16, 129, 178, 227, 85, 134, 183, 0, 0, 0, 0, 0, 0, 0, 0, 0, 223, 104, 65, 178, 227, 20, 134, 183, 232, 89, 138, 187, 0, 0, 0, 0, 0, 0, 0, 0, 0, 227, 89, 69, 182, 219, 24, 138, 187, 236, 93, 142, 191, 0, 0, 0, 0, 0, 0, 0, 0, 0, 229, 22, 71, 185, 178, 27, 140, 189, 238, 96, 145, 194, 0, 0, 0];
    #[rustfmt::skip]
    pub const OCV_REMAP_U8_LINEAR_FRAC_CONSTANT: [u8; 64] = [71, 219, 191, 163, 135, 107, 80, 52, 73, 222, 194, 166, 138, 110, 82, 54, 75, 224, 196, 168, 140, 112, 85, 57, 78, 227, 199, 171, 142, 114, 87, 59, 80, 229, 201, 173, 145, 117, 90, 62, 83, 231, 203, 175, 147, 119, 92, 64, 85, 234, 206, 178, 150, 122, 94, 66, 87, 236, 208, 180, 152, 124, 97, 69];
    #[rustfmt::skip]
    pub const OCV_REMAP_U8_LINEAR_FRAC_REFLECT: [u8; 64] = [231, 6, 6, 231, 200, 169, 138, 107, 234, 9, 9, 234, 203, 172, 141, 110, 237, 12, 12, 237, 206, 175, 144, 113, 240, 15, 15, 240, 209, 178, 147, 116, 243, 18, 18, 243, 212, 181, 150, 119, 246, 21, 21, 246, 215, 184, 153, 122, 246, 21, 21, 246, 215, 184, 153, 122, 243, 18, 18, 243, 212, 181, 150, 119];
    #[rustfmt::skip]
    pub const OCV_REMAP_U8_LINEAR_FRAC_REFLECT101: [u8; 64] = [71, 219, 191, 163, 135, 107, 80, 52, 73, 222, 194, 166, 138, 110, 82, 54, 75, 224, 196, 168, 140, 112, 85, 57, 78, 227, 199, 171, 142, 114, 87, 59, 80, 229, 201, 173, 145, 117, 90, 62, 83, 231, 203, 175, 147, 119, 92, 64, 85, 234, 206, 178, 150, 122, 94, 66, 87, 236, 208, 180, 152, 124, 97, 69];
    #[rustfmt::skip]
    pub const OCV_REMAP_U8_LINEAR_FRAC_REPLICATE: [u8; 64] = [71, 219, 191, 163, 135, 107, 80, 52, 73, 222, 194, 166, 138, 110, 82, 54, 75, 224, 196, 168, 140, 112, 85, 57, 78, 227, 199, 171, 142, 114, 87, 59, 80, 229, 201, 173, 145, 117, 90, 62, 83, 231, 203, 175, 147, 119, 92, 64, 85, 234, 206, 178, 150, 122, 94, 66, 87, 236, 208, 180, 152, 124, 97, 69];
    #[rustfmt::skip]
    pub const OCV_REMAP_U8_LINEAR_FRAC_WRAP: [u8; 64] = [76, 45, 6, 231, 200, 169, 138, 107, 79, 48, 9, 234, 203, 172, 141, 110, 82, 51, 12, 237, 206, 175, 144, 113, 85, 54, 15, 240, 209, 178, 147, 116, 88, 57, 18, 243, 212, 181, 150, 119, 91, 60, 21, 246, 215, 184, 153, 122, 70, 39, 0, 225, 194, 163, 132, 101, 73, 42, 3, 228, 197, 166, 135, 104];
    #[rustfmt::skip]
    pub const OCV_REMAP_U8_LINEAR_HALF_CONSTANT: [u8; 64] = [114, 211, 180, 149, 118, 87, 56, 25, 117, 214, 183, 152, 121, 90, 59, 26, 120, 217, 186, 155, 124, 93, 62, 28, 123, 220, 189, 158, 127, 96, 65, 29, 126, 223, 192, 161, 130, 99, 68, 31, 129, 226, 195, 164, 133, 102, 71, 32, 132, 229, 198, 167, 136, 105, 74, 34, 71, 120, 104, 89, 73, 58, 42, 22];
    #[rustfmt::skip]
    pub const OCV_REMAP_U8_LINEAR_OUT_CONSTANT: [u8; 64] = [9, 9, 6, 231, 200, 169, 138, 107, 9, 9, 9, 234, 203, 172, 141, 110, 9, 9, 12, 237, 206, 175, 144, 113, 9, 9, 15, 240, 209, 178, 147, 116, 9, 9, 18, 243, 212, 181, 150, 119, 9, 9, 21, 246, 215, 184, 153, 122, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9];
    #[rustfmt::skip]
    pub const OCV_REMAP_U8_LINEAR_OUT_REFLECT101: [u8; 64] = [200, 231, 6, 231, 200, 169, 138, 107, 203, 234, 9, 234, 203, 172, 141, 110, 206, 237, 12, 237, 206, 175, 144, 113, 209, 240, 15, 240, 209, 178, 147, 116, 212, 243, 18, 243, 212, 181, 150, 119, 215, 246, 21, 246, 215, 184, 153, 122, 212, 243, 18, 243, 212, 181, 150, 119, 209, 240, 15, 240, 209, 178, 147, 116];
    #[rustfmt::skip]
    pub const OCV_REMAP_U8_LINEAR_OUT_REPLICATE: [u8; 64] = [6, 6, 6, 231, 200, 169, 138, 107, 9, 9, 9, 234, 203, 172, 141, 110, 12, 12, 12, 237, 206, 175, 144, 113, 15, 15, 15, 240, 209, 178, 147, 116, 18, 18, 18, 243, 212, 181, 150, 119, 21, 21, 21, 246, 215, 184, 153, 122, 21, 21, 21, 246, 215, 184, 153, 122, 21, 21, 21, 246, 215, 184, 153, 122];
    #[rustfmt::skip]
    pub const OCV_REMAP_U8_LINEAR_QUANT: [u8; 6] = [225, 224, 224, 224, 223, 179];
    #[rustfmt::skip]
    pub const OCV_REMAP_U8_LINEAR_QUANT_MAP_X: [f32; 6] = [1.015, 1.016, 1.03125, 1.046, 1.047, 2.5];
    #[rustfmt::skip]
    pub const OCV_REMAP_U8_LINEAR_SMALLER_MAPS_5X5: [u8; 25] = [71, 219, 191, 163, 135, 73, 222, 194, 166, 138, 75, 224, 196, 168, 140, 78, 227, 199, 171, 142, 80, 229, 201, 173, 145];
    #[rustfmt::skip]
    pub const OCV_REMAP_U8_LINEAR_TRANSPARENT_DST_ZEROS: [u8; 64] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 218, 174, 129, 85, 43, 0, 0, 0, 223, 178, 134, 89, 47, 0, 0, 0, 227, 182, 138, 93, 52, 0, 0, 0, 231, 187, 142, 98, 56, 0, 0, 0, 235, 191, 146, 102, 60, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    #[rustfmt::skip]
    pub const OCV_REMAP_U8_NEAREST_HALF_CONSTANT: [u8; 64] = [0, 194, 194, 132, 132, 70, 70, 9, 6, 200, 200, 138, 138, 76, 76, 9, 6, 200, 200, 138, 138, 76, 76, 9, 12, 206, 206, 144, 144, 82, 82, 9, 12, 206, 206, 144, 144, 82, 82, 9, 18, 212, 212, 150, 150, 88, 88, 9, 18, 212, 212, 150, 150, 88, 88, 9, 9, 9, 9, 9, 9, 9, 9, 9];
    #[rustfmt::skip]
    pub const OCV_REMAP_U8_NEAREST_OUT_CONSTANT: [u8; 64] = [9, 9, 6, 231, 200, 169, 138, 107, 9, 9, 9, 234, 203, 172, 141, 110, 9, 9, 12, 237, 206, 175, 144, 113, 9, 9, 15, 240, 209, 178, 147, 116, 9, 9, 18, 243, 212, 181, 150, 119, 9, 9, 21, 246, 215, 184, 153, 122, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9];
    #[rustfmt::skip]
    pub const OCV_REMAP_U8_NEAREST_OUT_REFLECT101: [u8; 64] = [200, 231, 6, 231, 200, 169, 138, 107, 203, 234, 9, 234, 203, 172, 141, 110, 206, 237, 12, 237, 206, 175, 144, 113, 209, 240, 15, 240, 209, 178, 147, 116, 212, 243, 18, 243, 212, 181, 150, 119, 215, 246, 21, 246, 215, 184, 153, 122, 212, 243, 18, 243, 212, 181, 150, 119, 209, 240, 15, 240, 209, 178, 147, 116];
    #[rustfmt::skip]
    pub const OCV_REMAP_U8_NEAREST_OUT_REPLICATE: [u8; 64] = [6, 6, 6, 231, 200, 169, 138, 107, 9, 9, 9, 234, 203, 172, 141, 110, 12, 12, 12, 237, 206, 175, 144, 113, 15, 15, 15, 240, 209, 178, 147, 116, 18, 18, 18, 243, 212, 181, 150, 119, 21, 21, 21, 246, 215, 184, 153, 122, 21, 21, 21, 246, 215, 184, 153, 122, 21, 21, 21, 246, 215, 184, 153, 122];
    #[rustfmt::skip]
    pub const OCV_REMAP_U8_NEAREST_TRANSPARENT_DST_ZEROS: [u8; 64] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 225, 163, 132, 70, 39, 0, 0, 3, 228, 166, 135, 73, 42, 0, 0, 9, 234, 172, 141, 79, 48, 0, 0, 12, 237, 175, 144, 82, 51, 0, 0, 18, 243, 181, 150, 88, 57, 0, 0, 21, 246, 184, 153, 91, 60, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    #[rustfmt::skip]
    pub const OCV_RESIZE_F32C4_DIV7_6X10_TO_5X3_IS_AREA: [f32; 60] = [16.285713, 5.0, 12.0, 19.0, 25.714285, 32.714287, 3.142857, 10.142858, 16.857143, 23.857143, 30.857143, 19.571428, 8.0, 15.0, 22.0, 29.0, 17.428572, 6.142857, 13.142858, 20.142857, 17.142857, 5.8571424, 12.857142, 19.857143, 26.571428, 33.571426, 4.0, 11.0, 17.714287, 24.714285, 31.714285, 11.285714, 8.857142, 15.857143, 22.857143, 29.857143, 18.285713, 7.0, 14.0, 21.0, 18.0, 6.714286, 13.714286, 20.714285, 27.428572, 25.285713, 4.8571424, 11.857142, 18.571428, 25.571428, 32.571426, 3.0, 9.714286, 16.714287, 23.714285, 30.714285, 19.142857, 7.8571424, 14.857143, 21.857143];
    #[rustfmt::skip]
    pub const OCV_RESIZE_F32_5X5_TO_7X7_LINEAR: [f32; 49] = [0.0, 128.57144, 216.14287, 194.0, 171.85715, 149.7143, 132.0, 1.7142859, 130.28574, 217.85715, 195.7143, 173.57144, 151.42857, 133.7143, 3.8571427, 132.42859, 220.0, 197.85715, 175.7143, 153.57144, 135.85715, 6.0, 134.57143, 222.14285, 200.0, 177.85715, 155.7143, 138.0, 8.142857, 136.7143, 224.28572, 202.14285, 180.0, 157.85715, 140.14285, 10.285714, 138.85715, 226.42857, 204.2857, 182.14285, 160.0, 142.28572, 12.0, 140.57143, 228.14285, 206.0, 183.85715, 161.71428, 144.0];
    #[rustfmt::skip]
    pub const OCV_RESIZE_F32_8X8_TO_4X4_LINEAR_IS_AREA: [f32; 16] = [114.0, 180.0, 118.0, 56.0, 120.0, 186.0, 124.0, 62.0, 126.0, 192.0, 130.0, 68.0, 132.0, 198.0, 136.0, 74.0];
    #[rustfmt::skip]
    pub const OCV_RESIZE_F32_8X8_TO_5X5_LINEAR: [f32; 25] = [68.4, 197.99998, 148.4, 98.8, 49.200005, 73.200005, 202.8, 153.2, 103.600006, 54.000008, 78.00001, 207.6, 158.0, 108.4, 58.800003, 82.8, 212.4, 162.8, 113.200005, 63.600002, 87.6, 217.20001, 167.6, 118.0, 68.4];
    #[rustfmt::skip]
    pub const OCV_RESIZE_F32_DIV7_8X18_TO_9X4_IS_AREA: [f32; 36] = [16.285713, 25.714285, 16.857143, 8.0, 17.428572, 26.857143, 18.0, 9.142857, 18.571428, 17.142857, 26.571428, 17.714287, 8.857142, 18.285713, 27.714285, 18.857143, 10.0, 19.428572, 18.0, 27.428572, 18.571428, 9.714286, 19.142857, 28.571428, 19.714285, 10.857142, 11.142857, 18.857143, 28.285715, 19.428572, 10.571428, 20.0, 29.428572, 20.571428, 11.714286, 2.8571427];
    #[rustfmt::skip]
    pub const OCV_RESIZE_F64_8X8_TO_5X5_LINEAR: [f64; 25] = [68.4000027179718, 198.00000077486038, 148.4000000357628, 98.80000299215317, 49.20000594854355, 73.20000261068344, 202.80000066757202, 153.19999992847443, 103.60000288486481, 54.00000584125519, 78.00000268220901, 207.6000007390976, 158.0, 108.40000295639038, 58.80000591278076, 82.80000239610672, 212.4000004529953, 162.7999997138977, 113.20000267028809, 63.60000562667847, 87.60000211000443, 217.200000166893, 167.5999994277954, 118.00000238418579, 68.40000534057617];
    #[rustfmt::skip]
    pub const OCV_RESIZE_I16_8X8_TO_4X4_LINEAR_IS_AREA: [i16; 16] = [-1294, 7220, -778, -8776, -520, 7994, -4, -8002, 254, 8768, 770, -7228, 1028, 9542, 1544, -6454];
    #[rustfmt::skip]
    pub const OCV_RESIZE_I16_8X8_TO_5X5_LINEAR: [i16; 25] = [-7176, 9542, 3144, -3255, -9653, -6557, 10161, 3763, -2636, -9034, -5938, 10780, 4382, -2016, -8415, -5319, 11400, 5001, -1397, -7796, -4700, 12019, 5620, -778, -7176];
    #[rustfmt::skip]
    pub const OCV_RESIZE_I32_NEAREST: [i32; 25] = [0, 225000, 163000, 132000, 70000, 3000, 228000, 166000, 135000, 73000, 9000, 234000, 172000, 141000, 79000, 12000, 237000, 175000, 144000, 82000, 18000, 243000, 181000, 150000, 88000];
    #[rustfmt::skip]
    pub const OCV_RESIZE_I8_NEAREST: [i8; 25] = [-128, 97, 35, 4, -58, -125, 100, 38, 7, -55, -119, 106, 44, 13, -49, -116, 109, 47, 16, -46, -110, 115, 53, 22, -40];
    #[rustfmt::skip]
    pub const OCV_RESIZE_U16_8X8_TO_5X5_LINEAR: [u16; 25] = [17579, 50886, 38139, 25392, 12644, 18812, 52120, 39372, 26625, 13878, 20046, 53353, 40606, 27859, 15112, 21280, 54587, 41840, 29092, 16345, 22513, 55820, 43073, 30326, 17579];
    #[rustfmt::skip]
    pub const OCV_RESIZE_U8C2_8X8_TO_4X4_LINEAR_IS_AREA: [u8; 32] = [114, 35, 180, 229, 118, 167, 56, 105, 120, 41, 186, 235, 124, 173, 62, 111, 126, 47, 192, 177, 130, 179, 68, 117, 132, 53, 198, 119, 136, 185, 74, 123];
    #[rustfmt::skip]
    pub const OCV_RESIZE_U8C3_TO_4X3_LINEAR: [u8; 36] = [86, 39, 88, 192, 241, 34, 137, 186, 203, 83, 132, 181, 92, 45, 94, 198, 247, 40, 143, 192, 209, 89, 138, 187, 98, 51, 100, 204, 141, 46, 149, 198, 215, 95, 144, 193];
    #[rustfmt::skip]
    pub const OCV_RESIZE_U8_5X5_FX0_5_FY0_5: [u8; 4] = [114, 180, 120, 186];
    #[rustfmt::skip]
    pub const OCV_RESIZE_U8_5X5_TO_3X3_LINEAR: [u8; 9] = [76, 195, 143, 81, 200, 148, 86, 205, 153];
    #[rustfmt::skip]
    pub const OCV_RESIZE_U8_5X5_TO_7X7_LINEAR: [u8; 49] = [0, 128, 216, 194, 172, 150, 132, 2, 130, 218, 196, 173, 151, 134, 4, 132, 220, 198, 176, 153, 136, 6, 135, 222, 200, 178, 156, 138, 8, 137, 224, 202, 180, 158, 140, 10, 139, 226, 204, 182, 160, 142, 12, 140, 228, 206, 184, 162, 144];
    #[rustfmt::skip]
    pub const OCV_RESIZE_U8_7X7_FX0_5_FY0_5: [u8; 16] = [114, 180, 118, 72, 120, 186, 124, 78, 126, 192, 130, 84, 130, 196, 134, 88];
    #[rustfmt::skip]
    pub const OCV_RESIZE_U8_8X8_TO_11X13_LINEAR: [u8; 143] = [0, 133, 215, 193, 170, 147, 125, 102, 80, 57, 39, 1, 134, 216, 194, 171, 149, 126, 104, 81, 59, 40, 3, 136, 218, 196, 173, 150, 128, 105, 83, 60, 42, 5, 138, 220, 197, 175, 152, 130, 107, 85, 62, 44, 7, 140, 222, 199, 177, 154, 132, 109, 87, 64, 46, 8, 142, 224, 201, 179, 156, 134, 111, 88, 66, 47, 11, 143, 226, 203, 181, 158, 135, 113, 90, 68, 50, 12, 145, 227, 205, 182, 160, 137, 115, 92, 70, 51, 14, 147, 229, 207, 184, 162, 139, 117, 94, 71, 53, 16, 149, 231, 208, 186, 163, 141, 118, 96, 73, 55, 18, 151, 233, 210, 188, 165, 143, 120, 98, 75, 57, 20, 153, 235, 212, 190, 167, 144, 122, 99, 77, 59, 21, 154, 236, 213, 191, 168, 146, 123, 101, 78, 60];
    #[rustfmt::skip]
    pub const OCV_RESIZE_U8_8X8_TO_11X13_NEAREST: [u8; 143] = [0, 0, 225, 194, 194, 163, 132, 101, 101, 70, 39, 0, 0, 225, 194, 194, 163, 132, 101, 101, 70, 39, 3, 3, 228, 197, 197, 166, 135, 104, 104, 73, 42, 3, 3, 228, 197, 197, 166, 135, 104, 104, 73, 42, 6, 6, 231, 200, 200, 169, 138, 107, 107, 76, 45, 9, 9, 234, 203, 203, 172, 141, 110, 110, 79, 48, 9, 9, 234, 203, 203, 172, 141, 110, 110, 79, 48, 12, 12, 237, 206, 206, 175, 144, 113, 113, 82, 51, 12, 12, 237, 206, 206, 175, 144, 113, 113, 82, 51, 15, 15, 240, 209, 209, 178, 147, 116, 116, 85, 54, 18, 18, 243, 212, 212, 181, 150, 119, 119, 88, 57, 18, 18, 243, 212, 212, 181, 150, 119, 119, 88, 57, 21, 21, 246, 215, 215, 184, 153, 122, 122, 91, 60];
    #[rustfmt::skip]
    pub const OCV_RESIZE_U8_8X8_TO_4X4_LINEAR_IS_AREA: [u8; 16] = [114, 180, 118, 56, 120, 186, 124, 62, 126, 192, 130, 68, 132, 198, 136, 74];
    #[rustfmt::skip]
    pub const OCV_RESIZE_U8_8X8_TO_5X5_LINEAR: [u8; 25] = [68, 198, 148, 99, 49, 73, 203, 153, 103, 54, 78, 208, 158, 108, 59, 83, 212, 163, 113, 63, 87, 217, 167, 118, 68];
    #[rustfmt::skip]
    pub const OCV_RESIZE_U8_8X8_TO_5X5_NEAREST: [u8; 25] = [0, 225, 163, 132, 70, 3, 228, 166, 135, 73, 9, 234, 172, 141, 79, 12, 237, 175, 144, 82, 18, 243, 181, 150, 88];
    #[rustfmt::skip]
    pub const OCV_RESIZE_U8_8X8_TO_8X8_IDENTITY: [u8; 64] = [0, 225, 194, 163, 132, 101, 70, 39, 3, 228, 197, 166, 135, 104, 73, 42, 6, 231, 200, 169, 138, 107, 76, 45, 9, 234, 203, 172, 141, 110, 79, 48, 12, 237, 206, 175, 144, 113, 82, 51, 15, 240, 209, 178, 147, 116, 85, 54, 18, 243, 212, 181, 150, 119, 88, 57, 21, 246, 215, 184, 153, 122, 91, 60];
    #[rustfmt::skip]
    pub const OCV_RESIZE_U8_DSIZE5X0_FX0_5_FY0_5: [u8; 16] = [114, 180, 118, 56, 120, 186, 124, 62, 126, 192, 130, 68, 132, 198, 136, 74];
    #[rustfmt::skip]
    pub const OCV_RESIZE_U8_DSIZE_WITH_FX_IGNORED: [u8; 25] = [68, 198, 148, 99, 49, 73, 203, 153, 103, 54, 78, 208, 158, 108, 59, 83, 212, 163, 113, 63, 87, 217, 167, 118, 68];
    #[rustfmt::skip]
    pub const OCV_RESIZE_U8_FX0_3125_FY0_4375: [u8; 8] = [224, 125, 230, 131, 237, 138, 243, 144];
    #[rustfmt::skip]
    pub const OCV_RESIZE_U8_FX0_3125_FY0_4375_DSIZE: [usize; 2] = [4, 2];
    #[rustfmt::skip]
    pub const OCV_RESIZE_U8_FX0_5_FY0_5: [u8; 16] = [114, 180, 118, 56, 120, 186, 124, 62, 126, 192, 130, 68, 132, 198, 136, 74];
    #[rustfmt::skip]
    pub const OCV_RESIZE_U8_FX0_6_FY0_6: [u8; 25] = [76, 195, 143, 91, 40, 81, 200, 148, 97, 45, 86, 205, 153, 101, 50, 91, 210, 158, 106, 55, 96, 215, 163, 112, 60];
    #[rustfmt::skip]
    pub const OCV_RESIZE_U8_FX0_6_FY0_6_DSIZE: [usize; 2] = [5, 5];
    #[rustfmt::skip]
    pub const OCV_RESIZE_U8_FX1_75_FY1_25_NEAREST: [u8; 140] = [0, 0, 225, 225, 194, 194, 163, 132, 132, 101, 101, 70, 70, 39, 0, 0, 225, 225, 194, 194, 163, 132, 132, 101, 101, 70, 70, 39, 3, 3, 228, 228, 197, 197, 166, 135, 135, 104, 104, 73, 73, 42, 6, 6, 231, 231, 200, 200, 169, 138, 138, 107, 107, 76, 76, 45, 9, 9, 234, 234, 203, 203, 172, 141, 141, 110, 110, 79, 79, 48, 12, 12, 237, 237, 206, 206, 175, 144, 144, 113, 113, 82, 82, 51, 12, 12, 237, 237, 206, 206, 175, 144, 144, 113, 113, 82, 82, 51, 15, 15, 240, 240, 209, 209, 178, 147, 147, 116, 116, 85, 85, 54, 18, 18, 243, 243, 212, 212, 181, 150, 150, 119, 119, 88, 88, 57, 21, 21, 246, 246, 215, 215, 184, 153, 153, 122, 122, 91, 91, 60];
    #[rustfmt::skip]
    pub const OCV_THRESHOLD_F32_BINARY_INV_T127_5_M200_1: [f32; 64] = [2e+02, 0.0, 0.0, 0.0, 0.0, 2e+02, 2e+02, 2e+02, 2e+02, 0.0, 0.0, 0.0, 0.0, 2e+02, 2e+02, 2e+02, 2e+02, 0.0, 0.0, 0.0, 0.0, 2e+02, 2e+02, 2e+02, 2e+02, 0.0, 0.0, 0.0, 0.0, 2e+02, 2e+02, 2e+02, 2e+02, 0.0, 0.0, 0.0, 0.0, 2e+02, 2e+02, 2e+02, 2e+02, 0.0, 0.0, 0.0, 0.0, 2e+02, 2e+02, 2e+02, 2e+02, 0.0, 0.0, 0.0, 0.0, 2e+02, 2e+02, 2e+02, 2e+02, 0.0, 0.0, 0.0, 0.0, 2e+02, 2e+02, 2e+02];
    #[rustfmt::skip]
    pub const OCV_THRESHOLD_F32_BINARY_T127_5_M200_1: [f32; 64] = [0.0, 2e+02, 2e+02, 2e+02, 2e+02, 0.0, 0.0, 0.0, 0.0, 2e+02, 2e+02, 2e+02, 2e+02, 0.0, 0.0, 0.0, 0.0, 2e+02, 2e+02, 2e+02, 2e+02, 0.0, 0.0, 0.0, 0.0, 2e+02, 2e+02, 2e+02, 2e+02, 0.0, 0.0, 0.0, 0.0, 2e+02, 2e+02, 2e+02, 2e+02, 0.0, 0.0, 0.0, 0.0, 2e+02, 2e+02, 2e+02, 2e+02, 0.0, 0.0, 0.0, 0.0, 2e+02, 2e+02, 2e+02, 2e+02, 0.0, 0.0, 0.0, 0.0, 2e+02, 2e+02, 2e+02, 2e+02, 0.0, 0.0, 0.0];
    #[rustfmt::skip]
    pub const OCV_THRESHOLD_F32_TOZERO_INV_T127_5_M200_1: [f32; 64] = [0.0, 0.0, 0.0, 0.0, 0.0, 101.0, 7e+01, 39.0, 3.0, 0.0, 0.0, 0.0, 0.0, 104.0, 73.0, 42.0, 6.0, 0.0, 0.0, 0.0, 0.0, 107.0, 76.0, 45.0, 9.0, 0.0, 0.0, 0.0, 0.0, 1.1e+02, 79.0, 48.0, 12.0, 0.0, 0.0, 0.0, 0.0, 113.0, 82.0, 51.0, 15.0, 0.0, 0.0, 0.0, 0.0, 116.0, 85.0, 54.0, 18.0, 0.0, 0.0, 0.0, 0.0, 119.0, 88.0, 57.0, 21.0, 0.0, 0.0, 0.0, 0.0, 122.0, 91.0, 6e+01];
    #[rustfmt::skip]
    pub const OCV_THRESHOLD_F32_TOZERO_T127_5_M200_1: [f32; 64] = [0.0, 225.0, 194.0, 163.0, 132.0, 0.0, 0.0, 0.0, 0.0, 228.0, 197.0, 166.0, 135.0, 0.0, 0.0, 0.0, 0.0, 231.0, 2e+02, 169.0, 138.0, 0.0, 0.0, 0.0, 0.0, 234.0, 203.0, 172.0, 141.0, 0.0, 0.0, 0.0, 0.0, 237.0, 206.0, 175.0, 144.0, 0.0, 0.0, 0.0, 0.0, 2.4e+02, 209.0, 178.0, 147.0, 0.0, 0.0, 0.0, 0.0, 243.0, 212.0, 181.0, 1.5e+02, 0.0, 0.0, 0.0, 0.0, 246.0, 215.0, 184.0, 153.0, 0.0, 0.0, 0.0];
    #[rustfmt::skip]
    pub const OCV_THRESHOLD_F32_TRUNC_T127_5_M200_1: [f32; 64] = [0.0, 127.5, 127.5, 127.5, 127.5, 101.0, 7e+01, 39.0, 3.0, 127.5, 127.5, 127.5, 127.5, 104.0, 73.0, 42.0, 6.0, 127.5, 127.5, 127.5, 127.5, 107.0, 76.0, 45.0, 9.0, 127.5, 127.5, 127.5, 127.5, 1.1e+02, 79.0, 48.0, 12.0, 127.5, 127.5, 127.5, 127.5, 113.0, 82.0, 51.0, 15.0, 127.5, 127.5, 127.5, 127.5, 116.0, 85.0, 54.0, 18.0, 127.5, 127.5, 127.5, 127.5, 119.0, 88.0, 57.0, 21.0, 127.5, 127.5, 127.5, 127.5, 122.0, 91.0, 6e+01];
    #[rustfmt::skip]
    pub const OCV_THRESHOLD_I16_BINARY_T20_5_M90_6_1: [i16; 64] = [0, 91, 91, 91, 91, 0, 0, 0, 0, 91, 91, 91, 91, 0, 0, 0, 0, 91, 91, 91, 91, 0, 0, 0, 0, 91, 91, 91, 91, 0, 0, 0, 0, 91, 91, 91, 91, 0, 0, 0, 0, 91, 91, 91, 91, 0, 0, 0, 0, 91, 91, 91, 91, 0, 0, 0, 0, 91, 91, 91, 91, 91, 0, 0];
    #[rustfmt::skip]
    pub const OCV_THRESHOLD_U8_BINARY_INV_T127_5_M200_1: [u8; 64] = [200, 0, 0, 0, 0, 200, 200, 200, 200, 0, 0, 0, 0, 200, 200, 200, 200, 0, 0, 0, 0, 200, 200, 200, 200, 0, 0, 0, 0, 200, 200, 200, 200, 0, 0, 0, 0, 200, 200, 200, 200, 0, 0, 0, 0, 200, 200, 200, 200, 0, 0, 0, 0, 200, 200, 200, 200, 0, 0, 0, 0, 200, 200, 200];
    #[rustfmt::skip]
    pub const OCV_THRESHOLD_U8_BINARY_T127_5_M200_1: [u8; 64] = [0, 200, 200, 200, 200, 0, 0, 0, 0, 200, 200, 200, 200, 0, 0, 0, 0, 200, 200, 200, 200, 0, 0, 0, 0, 200, 200, 200, 200, 0, 0, 0, 0, 200, 200, 200, 200, 0, 0, 0, 0, 200, 200, 200, 200, 0, 0, 0, 0, 200, 200, 200, 200, 0, 0, 0, 0, 200, 200, 200, 200, 0, 0, 0];
    #[rustfmt::skip]
    pub const OCV_THRESHOLD_U8_BINARY_T_1_0_M200_1: [u8; 64] = [200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200];
    #[rustfmt::skip]
    pub const OCV_THRESHOLD_U8_TOZERO_INV_T127_5_M200_1: [u8; 64] = [0, 0, 0, 0, 0, 101, 70, 39, 3, 0, 0, 0, 0, 104, 73, 42, 6, 0, 0, 0, 0, 107, 76, 45, 9, 0, 0, 0, 0, 110, 79, 48, 12, 0, 0, 0, 0, 113, 82, 51, 15, 0, 0, 0, 0, 116, 85, 54, 18, 0, 0, 0, 0, 119, 88, 57, 21, 0, 0, 0, 0, 122, 91, 60];
    #[rustfmt::skip]
    pub const OCV_THRESHOLD_U8_TOZERO_T127_5_M200_1: [u8; 64] = [0, 225, 194, 163, 132, 0, 0, 0, 0, 228, 197, 166, 135, 0, 0, 0, 0, 231, 200, 169, 138, 0, 0, 0, 0, 234, 203, 172, 141, 0, 0, 0, 0, 237, 206, 175, 144, 0, 0, 0, 0, 240, 209, 178, 147, 0, 0, 0, 0, 243, 212, 181, 150, 0, 0, 0, 0, 246, 215, 184, 153, 0, 0, 0];
    #[rustfmt::skip]
    pub const OCV_THRESHOLD_U8_TRUNC_T127_5_M200_1: [u8; 64] = [0, 127, 127, 127, 127, 101, 70, 39, 3, 127, 127, 127, 127, 104, 73, 42, 6, 127, 127, 127, 127, 107, 76, 45, 9, 127, 127, 127, 127, 110, 79, 48, 12, 127, 127, 127, 127, 113, 82, 51, 15, 127, 127, 127, 127, 116, 85, 54, 18, 127, 127, 127, 127, 119, 88, 57, 21, 127, 127, 127, 127, 122, 91, 60];
    #[rustfmt::skip]
    pub const OCV_WARP_PERSPECTIVE_F32_PERSP_LINEAR_CONSTANT: [f32; 64] = [73.6875, 129.19727, 100.59082, 75.28418, 53.458984, 34.963867, 20.43457, 10.025391, 86.71875, 217.5625, 186.46875, 155.375, 122.25, 88.25, 52.3125, 15.911133, 69.09375, 223.9375, 192.9375, 160.96875, 127.9375, 94.03125, 58.09375, 17.882812, 51.46875, 230.5, 199.5, 167.53125, 134.6875, 99.8125, 64.0625, 20.126953, 27.0, 237.0625, 206.15625, 174.28125, 140.46875, 105.78125, 70.03125, 24.017578, 16.11914, 227.71875, 212.90625, 181.125, 147.40625, 111.75, 75.125, 26.964844, 18.57129, 203.34375, 219.65625, 181.34668, 135.0, 94.25391, 58.04883, 21.301758, 9.0, 9.0, 9.0, 9.0, 9.0, 9.0, 9.0, 9.0];
    #[rustfmt::skip]
    pub const OCV_WARP_PERSPECTIVE_I16_PERSP_LINEAR_CONSTANT: [i16; 64] = [-933, 6691, 3928, 1590, -298, -1757, -2705, -384, -4813, 12066, 8054, 4043, -230, -4616, -9252, -2362, -7087, 12888, 8889, 4765, 504, -3870, -8506, -2571, -9361, 13734, 9736, 5612, 1375, -3124, -7736, -2745, -12517, 14581, 10594, 6482, 2120, -2354, -6966, -3170, -12994, 13376, 11465, 7365, 3015, -1584, -6309, -3253, -11287, 10231, 12336, 7857, 3269, -597, -3877, -1999, -9, -9, -9, -9, -9, -9, -9, -9];
    #[rustfmt::skip]
    pub const OCV_WARP_PERSPECTIVE_U8_5X5_SCALED_IDENTITY_1E200_LINEAR_CONSTANT: [u8; 25] = [9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9];
    #[rustfmt::skip]
    pub const OCV_WARP_PERSPECTIVE_U8_5X5_SCALED_IDENTITY_1E200_NEAREST_CONSTANT: [u8; 25] = [9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9];
    #[rustfmt::skip]
    pub const OCV_WARP_PERSPECTIVE_U8_5X5_SCALED_IDENTITY_1E_M200_LINEAR_CONSTANT: [u8; 25] = [144, 144, 144, 144, 144, 144, 144, 144, 144, 144, 144, 144, 144, 144, 144, 144, 144, 144, 144, 144, 144, 144, 144, 144, 144];
    #[rustfmt::skip]
    pub const OCV_WARP_PERSPECTIVE_U8_5X5_SCALED_IDENTITY_1E_M200_NEAREST_CONSTANT: [u8; 25] = [144, 144, 144, 144, 144, 144, 144, 144, 144, 144, 144, 144, 144, 144, 144, 144, 144, 144, 144, 144, 144, 144, 144, 144, 144];
    #[rustfmt::skip]
    pub const OCV_WARP_PERSPECTIVE_U8_5X20_W0_COL3_NEAREST_CONSTANT: [u8; 100] = [191, 191, 9, 191, 59, 253, 253, 253, 253, 253, 222, 222, 222, 222, 222, 222, 222, 222, 222, 222, 191, 191, 9, 191, 56, 253, 253, 253, 253, 253, 222, 222, 222, 222, 222, 222, 222, 222, 222, 222, 9, 9, 9, 191, 53, 250, 250, 253, 253, 253, 222, 222, 222, 222, 222, 222, 222, 222, 222, 222, 9, 9, 9, 191, 50, 247, 250, 250, 250, 253, 222, 222, 222, 222, 222, 222, 222, 222, 222, 222, 9, 9, 9, 191, 47, 247, 250, 250, 250, 250, 219, 222, 222, 222, 222, 222, 222, 222, 222, 222];
    #[rustfmt::skip]
    pub const OCV_WARP_PERSPECTIVE_U8_5X20_W0_COL3_NEAREST_REFLECT101: [u8; 100] = [191, 191, 253, 191, 59, 253, 253, 253, 253, 253, 222, 222, 222, 222, 222, 222, 222, 222, 222, 222, 191, 191, 250, 191, 56, 253, 253, 253, 253, 253, 222, 222, 222, 222, 222, 222, 222, 222, 222, 222, 188, 188, 247, 191, 53, 250, 250, 253, 253, 253, 222, 222, 222, 222, 222, 222, 222, 222, 222, 222, 188, 185, 244, 191, 50, 247, 250, 250, 250, 253, 222, 222, 222, 222, 222, 222, 222, 222, 222, 222, 188, 185, 241, 191, 47, 247, 250, 250, 250, 250, 219, 222, 222, 222, 222, 222, 222, 222, 222, 222];
    #[rustfmt::skip]
    pub const OCV_WARP_PERSPECTIVE_U8_5X5_W_1E_M11_NEAREST_CONSTANT: [u8; 25] = [144, 175, 206, 237, 12, 141, 172, 203, 234, 9, 138, 169, 200, 231, 6, 135, 166, 197, 228, 3, 132, 163, 194, 225, 0];
    #[rustfmt::skip]
    pub const OCV_WARP_PERSPECTIVE_U8_5X5_W_M1E_M11_NEAREST_CONSTANT: [u8; 25] = [144, 175, 206, 237, 12, 141, 172, 203, 234, 9, 138, 169, 200, 231, 6, 135, 166, 197, 228, 3, 132, 163, 194, 225, 0];
    #[rustfmt::skip]
    pub const OCV_WARP_PERSPECTIVE_U8_5X5_W_1E_M300_NEAREST_CONSTANT: [u8; 25] = [144, 175, 206, 237, 12, 141, 172, 203, 234, 9, 138, 169, 200, 231, 6, 135, 166, 197, 228, 3, 132, 163, 194, 225, 0];
    #[rustfmt::skip]
    pub const OCV_WARP_PERSPECTIVE_U8_6X7_PERSP_LINEAR_EMPTY_DSIZE: [u8; 42] = [74, 129, 101, 75, 53, 35, 15, 87, 218, 186, 155, 122, 88, 33, 69, 224, 193, 161, 128, 94, 38, 51, 231, 200, 168, 135, 100, 44, 27, 237, 206, 174, 140, 106, 51, 12, 97, 78, 57, 39, 25, 13];
    #[rustfmt::skip]
    pub const OCV_WARP_PERSPECTIVE_U8_6X7_PERSP_NEAREST_EMPTY_DSIZE: [u8; 42] = [0, 225, 194, 9, 9, 9, 9, 3, 228, 197, 166, 135, 104, 9, 6, 231, 200, 169, 138, 107, 9, 9, 234, 203, 172, 141, 110, 9, 12, 237, 206, 175, 144, 113, 85, 9, 9, 9, 9, 9, 9, 9];
    #[rustfmt::skip]
    pub const OCV_WARP_PERSPECTIVE_U8_IDENTITY_LINEAR_CONSTANT: [u8; 64] = [0, 225, 194, 163, 132, 101, 70, 39, 3, 228, 197, 166, 135, 104, 73, 42, 6, 231, 200, 169, 138, 107, 76, 45, 9, 234, 203, 172, 141, 110, 79, 48, 12, 237, 206, 175, 144, 113, 82, 51, 15, 240, 209, 178, 147, 116, 85, 54, 18, 243, 212, 181, 150, 119, 88, 57, 21, 246, 215, 184, 153, 122, 91, 60];
    #[rustfmt::skip]
    pub const OCV_WARP_PERSPECTIVE_U8_IDENTITY_NEAREST_REPLICATE: [u8; 64] = [0, 225, 194, 163, 132, 101, 70, 39, 3, 228, 197, 166, 135, 104, 73, 42, 6, 231, 200, 169, 138, 107, 76, 45, 9, 234, 203, 172, 141, 110, 79, 48, 12, 237, 206, 175, 144, 113, 82, 51, 15, 240, 209, 178, 147, 116, 85, 54, 18, 243, 212, 181, 150, 119, 88, 57, 21, 246, 215, 184, 153, 122, 91, 60];
    #[rustfmt::skip]
    pub const OCV_WARP_PERSPECTIVE_U8_PERSP_LINEAR_CONSTANT: [u8; 64] = [74, 129, 101, 75, 53, 35, 20, 10, 87, 218, 186, 155, 122, 88, 52, 16, 69, 224, 193, 161, 128, 94, 58, 18, 51, 231, 200, 168, 135, 100, 64, 20, 27, 237, 206, 174, 140, 106, 70, 24, 16, 228, 213, 181, 147, 112, 75, 27, 19, 203, 220, 181, 135, 94, 58, 21, 9, 9, 9, 9, 9, 9, 9, 9];
    #[rustfmt::skip]
    pub const OCV_WARP_PERSPECTIVE_U8_PERSP_LINEAR_DSIZE_6X5: [u8; 30] = [74, 129, 101, 75, 53, 35, 87, 218, 186, 155, 122, 88, 69, 224, 193, 161, 128, 94, 51, 231, 200, 168, 135, 100, 27, 237, 206, 174, 140, 106];
    #[rustfmt::skip]
    pub const OCV_WARP_PERSPECTIVE_U8_PERSP_LINEAR_INVERSE_MAP: [u8; 64] = [5, 135, 207, 175, 145, 117, 89, 62, 6, 158, 206, 175, 147, 118, 89, 63, 7, 182, 207, 176, 147, 118, 91, 65, 9, 199, 207, 176, 147, 119, 92, 66, 11, 222, 207, 177, 148, 120, 93, 67, 14, 238, 207, 177, 148, 121, 94, 68, 37, 237, 207, 178, 150, 122, 95, 70, 61, 237, 207, 178, 150, 122, 96, 71];
    #[rustfmt::skip]
    pub const OCV_WARP_PERSPECTIVE_U8_PERSP_LINEAR_REPLICATE: [u8; 64] = [113, 211, 181, 150, 118, 85, 50, 39, 87, 218, 186, 155, 122, 88, 52, 41, 69, 224, 193, 161, 128, 94, 58, 45, 51, 231, 200, 168, 135, 100, 64, 49, 27, 237, 206, 174, 140, 106, 70, 53, 17, 228, 213, 181, 147, 112, 75, 57, 20, 203, 220, 187, 153, 118, 80, 60, 21, 183, 223, 190, 156, 120, 82, 60];
    #[rustfmt::skip]
    pub const OCV_WARP_PERSPECTIVE_U8_PERSP_LINEAR_TRANSPARENT_DST_ZEROS: [u8; 64] = [0, 0, 0, 0, 0, 0, 0, 0, 87, 218, 186, 155, 122, 88, 52, 41, 69, 224, 193, 161, 128, 94, 58, 45, 51, 231, 200, 168, 135, 100, 64, 49, 27, 237, 206, 174, 140, 106, 70, 53, 0, 228, 213, 181, 147, 112, 75, 57, 0, 203, 220, 187, 153, 118, 80, 60, 0, 0, 0, 0, 0, 0, 0, 0];
    #[rustfmt::skip]
    pub const OCV_WARP_PERSPECTIVE_U8_PERSP_NEAREST_CONSTANT: [u8; 64] = [0, 225, 194, 9, 9, 9, 9, 9, 3, 228, 197, 166, 135, 104, 42, 9, 6, 231, 200, 169, 138, 107, 45, 9, 9, 234, 203, 172, 141, 110, 48, 9, 12, 237, 206, 175, 144, 113, 85, 9, 18, 243, 212, 181, 150, 119, 88, 9, 21, 246, 215, 184, 153, 122, 91, 9, 9, 9, 9, 9, 9, 9, 9, 9];
    #[rustfmt::skip]
    pub const OCV_WARP_PERSPECTIVE_U8_PERSP_NEAREST_REPLICATE: [u8; 64] = [0, 225, 194, 163, 132, 70, 39, 39, 3, 228, 197, 166, 135, 104, 42, 42, 6, 231, 200, 169, 138, 107, 45, 45, 9, 234, 203, 172, 141, 110, 48, 48, 12, 237, 206, 175, 144, 113, 85, 54, 18, 243, 212, 181, 150, 119, 88, 57, 21, 246, 215, 184, 153, 122, 91, 60, 21, 246, 215, 184, 153, 122, 91, 60];
    #[rustfmt::skip]
    pub const OCV_WARP_PERSPECTIVE_U8_PERSP_NEAREST_TRANSPARENT_DST_ZEROS: [u8; 64] = [0, 225, 194, 0, 0, 0, 0, 0, 3, 228, 197, 166, 135, 104, 42, 0, 6, 231, 200, 169, 138, 107, 45, 0, 9, 234, 203, 172, 141, 110, 48, 0, 12, 237, 206, 175, 144, 113, 85, 0, 18, 243, 212, 181, 150, 119, 88, 0, 21, 246, 215, 184, 153, 122, 91, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    #[rustfmt::skip]
    pub const OCV_WARP_PERSPECTIVE_U8_SHIFT_LINEAR_CONSTANT: [u8; 64] = [6, 87, 159, 136, 113, 90, 66, 43, 6, 115, 212, 181, 150, 119, 88, 57, 7, 118, 215, 184, 153, 122, 91, 60, 9, 121, 218, 187, 156, 125, 94, 63, 10, 124, 221, 190, 159, 128, 97, 66, 12, 127, 224, 193, 162, 131, 100, 69, 13, 130, 227, 196, 165, 134, 103, 72, 15, 133, 230, 199, 168, 137, 106, 75];
    #[rustfmt::skip]
    pub const OCV_WARP_PERSPECTIVE_U8_SHIFT_LINEAR_REPLICATE: [u8; 64] = [0, 113, 210, 179, 148, 117, 86, 55, 2, 115, 212, 181, 150, 119, 88, 57, 5, 118, 215, 184, 153, 122, 91, 60, 8, 121, 218, 187, 156, 125, 94, 63, 11, 124, 221, 190, 159, 128, 97, 66, 14, 127, 224, 193, 162, 131, 100, 69, 17, 130, 227, 196, 165, 134, 103, 72, 20, 133, 230, 199, 168, 137, 106, 75];
    #[rustfmt::skip]
    pub const OCV_WARP_PERSPECTIVE_U8_SHIFT_NEAREST_CONSTANT: [u8; 64] = [0, 0, 194, 194, 132, 132, 70, 70, 3, 3, 197, 197, 135, 135, 73, 73, 6, 6, 200, 200, 138, 138, 76, 76, 9, 9, 203, 203, 141, 141, 79, 79, 12, 12, 206, 206, 144, 144, 82, 82, 15, 15, 209, 209, 147, 147, 85, 85, 18, 18, 212, 212, 150, 150, 88, 88, 21, 21, 215, 215, 153, 153, 91, 91];
    #[rustfmt::skip]
    pub const OCV_WARP_PERSPECTIVE_U8_WIDE_NEAREST_CONSTANT_ROWS_0_1: [u8; 380] = [14, 28, 28, 42, 42, 56, 56, 70, 70, 84, 84, 98, 105, 112, 112, 126, 126, 140, 140, 154, 154, 168, 168, 182, 189, 196, 196, 210, 217, 224, 224, 238, 238, 1, 1, 15, 15, 29, 36, 43, 43, 57, 57, 71, 71, 85, 92, 99, 106, 113, 113, 127, 127, 141, 141, 155, 162, 169, 176, 183, 183, 197, 197, 211, 211, 225, 225, 239, 239, 2, 2, 16, 16, 30, 30, 44, 44, 58, 58, 72, 72, 86, 93, 100, 100, 114, 121, 128, 128, 142, 142, 156, 163, 170, 170, 184, 191, 198, 198, 212, 212, 226, 233, 240, 240, 3, 10, 17, 17, 31, 31, 45, 52, 59, 59, 73, 80, 87, 87, 101, 101, 115, 122, 129, 129, 143, 143, 157, 157, 171, 171, 185, 185, 199, 199, 213, 213, 227, 227, 241, 241, 4, 4, 18, 18, 32, 32, 46, 46, 60, 60, 74, 74, 88, 88, 102, 102, 116, 116, 130, 130, 144, 151, 158, 165, 172, 172, 186, 186, 200, 200, 214, 221, 228, 235, 242, 242, 5, 5, 19, 19, 33, 40, 47, 54, 61, 61, 75, 75, 89, 51, 58, 65, 72, 79, 86, 93, 100, 107, 114, 121, 128, 135, 142, 149, 156, 163, 170, 177, 184, 191, 198, 205, 212, 219, 226, 233, 240, 247, 3, 10, 17, 24, 31, 38, 45, 52, 59, 66, 73, 80, 87, 94, 101, 108, 115, 122, 129, 136, 143, 150, 157, 164, 171, 178, 185, 192, 199, 206, 213, 220, 227, 234, 241, 248, 4, 11, 18, 25, 32, 39, 46, 53, 60, 67, 74, 81, 88, 95, 102, 109, 116, 123, 130, 137, 144, 151, 158, 165, 172, 179, 186, 193, 200, 207, 214, 221, 228, 235, 242, 249, 5, 12, 19, 26, 33, 40, 47, 54, 61, 68, 75, 82, 89, 96, 103, 110, 117, 124, 131, 138, 145, 152, 159, 166, 173, 180, 187, 194, 201, 208, 215, 222, 229, 236, 243, 250, 6, 13, 20, 27, 34, 41, 48, 55, 62, 69, 76, 83, 90, 97, 104, 111, 118, 125, 132, 139, 146, 153, 160, 167, 174, 181, 188, 195, 202, 209, 216, 223, 230, 237, 244, 0, 7, 14, 21, 28, 35, 42, 49, 56, 63, 70, 77, 84, 91, 98, 105, 112, 119];
    #[rustfmt::skip]
    pub const OCV_WARP_PERSPECTIVE_U8_SINGULAR_M: [u8; 64] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    #[rustfmt::skip]
    pub const OCV_WARP_PERSPECTIVE_U8_SINGULAR_M_CONSTANT_9: [u8; 64] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    #[rustfmt::skip]
    pub const OCV_WARP_PERSPECTIVE_U8_SINGULAR_M_REPLICATE: [u8; 64] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    #[rustfmt::skip]
    pub const OCV_WARP_PERSPECTIVE_U8_W0_LINEAR_CONSTANT: [u8; 64] = [0, 194, 194, 194, 194, 194, 194, 194, 0, 200, 197, 196, 196, 195, 195, 195, 0, 206, 200, 198, 197, 196, 196, 196, 0, 212, 203, 200, 199, 198, 197, 197, 0, 9, 206, 202, 200, 199, 198, 197, 0, 9, 209, 204, 202, 200, 199, 198, 0, 9, 212, 206, 203, 201, 200, 199, 0, 9, 215, 208, 205, 202, 201, 200];
    #[rustfmt::skip]
    pub const OCV_WARP_PERSPECTIVE_U8_W0_NEAREST_CONSTANT: [u8; 64] = [0, 194, 194, 194, 194, 194, 194, 194, 0, 200, 197, 197, 194, 194, 194, 194, 0, 206, 200, 197, 197, 197, 197, 197, 0, 212, 203, 200, 200, 197, 197, 197, 0, 9, 206, 203, 200, 200, 197, 197, 0, 9, 209, 203, 200, 200, 200, 197, 0, 9, 212, 206, 203, 200, 200, 200, 0, 9, 215, 209, 206, 203, 200, 200];
    #[rustfmt::skip]
    pub const OCV_WARP_PERSPECTIVE_U8_W0_NEAREST_REFLECT101: [u8; 64] = [0, 194, 194, 194, 194, 194, 194, 194, 0, 200, 197, 197, 194, 194, 194, 194, 0, 206, 200, 197, 197, 197, 197, 197, 0, 212, 203, 200, 200, 197, 197, 197, 0, 212, 206, 203, 200, 200, 197, 197, 0, 206, 209, 203, 200, 200, 200, 197, 0, 200, 212, 206, 203, 200, 200, 200, 0, 194, 215, 209, 206, 203, 200, 200];
    #[rustfmt::skip]
    pub const OCV_WARP_PERSPECTIVE_U8_ZOOM_LINEAR_TRANSPARENT_DST_ZEROS: [u8; 64] = [0, 0, 143, 200, 161, 122, 84, 45, 0, 0, 146, 204, 165, 126, 87, 49, 0, 0, 150, 207, 169, 130, 91, 52, 0, 0, 154, 211, 172, 134, 95, 56, 0, 0, 158, 215, 176, 137, 99, 60, 0, 0, 161, 219, 180, 141, 102, 64, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    #[rustfmt::skip]
    pub const OCV_WARP_PERSPECTIVE_U8_ZOOM_NEAREST_TRANSPARENT_DST_ZEROS: [u8; 64] = [0, 0, 228, 197, 166, 135, 73, 42, 0, 0, 231, 200, 169, 138, 76, 45, 0, 0, 234, 203, 172, 141, 79, 48, 0, 0, 237, 206, 175, 144, 82, 51, 0, 0, 243, 212, 181, 150, 88, 57, 0, 0, 246, 215, 184, 153, 91, 60, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    #[rustfmt::skip]
    pub const OCV_WARP_PERSPECTIVE_ZOOM_M: [f64; 9] = [0.8, 0.0, 1.5, 0.0, 0.8, -0.5, 0.0, 0.0, 1.0];
}

// ---------------------------------------------------------------------------------------
// imgproc_gaussian_bitexact.py (#229): the getGaussianKernel sweep as f64 bit patterns,
// u8 GaussianBlur on rows of 70 and 72 elements (full outputs, and position-weighted
// checksums sum((i + 1) * v) mod 2^32 for a sweep of sizes, sigmas and borders).
// ---------------------------------------------------------------------------------------

mod ocv_gaussian {
    /// `kernel_f64_hex`: (n, sigma, getGaussianKernel(n, sigma, CV_64F) as f64 bits).
    #[rustfmt::skip]
    pub const KERNEL_SWEEP: &[(i32, f64, &[u64])] = &[(1, 0.0, &[0x3ff0000000000000]), (1, 0.3, &[0x3ff0000000000000]), (1, 0.5, &[0x3ff0000000000000]), (1, 0.8, &[0x3ff0000000000000]), (1, 1.0, &[0x3ff0000000000000]), (1, 1.5, &[0x3ff0000000000000]), (1, 2.0, &[0x3ff0000000000000]), (1, 3.7, &[0x3ff0000000000000]), (2, 0.0, &[0x3fe0000000000000, 0x3fe0000000000000]), (2, 0.3, &[0x3fe0000000000000, 0x3fe0000000000000]), (2, 0.5, &[0x3fe0000000000000, 0x3fe0000000000000]), (2, 0.8, &[0x3fe0000000000000, 0x3fe0000000000000]), (2, 1.0, &[0x3fe0000000000000, 0x3fe0000000000000]), (2, 1.5, &[0x3fe0000000000000, 0x3fe0000000000000]), (2, 2.0, &[0x3fe0000000000000, 0x3fe0000000000000]), (2, 3.7, &[0x3fe0000000000000, 0x3fe0000000000000]), (3, 0.0, &[0x3fd0000000000000, 0x3fe0000000000000, 0x3fd0000000000000]), (3, 0.3, &[0x3f6f6d37c29b03fb, 0x3fefc125907ac9f7, 0x3f6f6d37c29b03fb]), (3, 0.5, &[0x3fbb440a9740f45d, 0x3fe92efd5a2fc2e9, 0x3fbb440a9740f45d]), (3, 0.8, &[0x3fce975d356421cb, 0x3fe0b451654def1a, 0x3fce975d356421cb]), (3, 1.0, &[0x3fd18a571aee9305, 0x3fdceb51ca22d9f7, 0x3fd18a571aee9305]), (3, 1.5, &[0x3fd3b30458900a6c, 0x3fd899f74edfeb29, 0x3fd3b30458900a6c]), (3, 2.0, &[0x3fd46d3ea5dc9585, 0x3fd72582b446d4f8, 0x3fd46d3ea5dc9585]), (3, 3.7, &[0x3fd512720c5ed2d9, 0x3fd5db1be7425a4c, 0x3fd512720c5ed2d9]), (4, 0.0, &[0x3fbc951911b0a11a, 0x3fd8dab9bb93d7b9, 0x3fd8dab9bb93d7b9, 0x3fbc951911b0a11a]), (4, 0.3, &[0x3ebf42e59cdcdadf, 0x3fdffff82f4698c9, 0x3fdffff82f4698c9, 0x3ebf42e59cdcdadf]), (4, 0.5, &[0x3f7680527a405c39, 0x3fdfa5feb616fe8f, 0x3fdfa5feb616fe8f, 0x3f7680527a405c39]), (4, 0.8, &[0x3fb2d3029ce30323, 0x3fdb4b3f58c73f38, 0x3fdb4b3f58c73f38, 0x3fb2d3029ce30323]), (4, 1.0, &[0x3fbf5ef21a125693, 0x3fd82843797b6a5b, 0x3fd82843797b6a5b, 0x3fbf5ef21a125693]), (4, 1.5, &[0x3fc829a0565978df, 0x3fd3eb2fd4d34391, 0x3fd3eb2fd4d34391, 0x3fc829a0565978df]), (4, 2.0, &[0x3fcb8788bea8c9a4, 0x3fd23c3ba0ab9b2e, 0x3fd23c3ba0ab9b2e, 0x3fcb8788bea8c9a4]), (4, 3.7, &[0x3fceaf97de5c345d, 0x3fd0a83410d1e5d1, 0x3fd0a83410d1e5d1, 0x3fceaf97de5c345d]), (5, 0.0, &[0x3fb0000000000000, 0x3fd0000000000000, 0x3fd8000000000000, 0x3fd0000000000000, 0x3fb0000000000000]), (5, 0.3, &[0x3dee76982ee8b609, 0x3f6f6d37c25f2e43, 0x3fefc125903e5473, 0x3f6f6d37c25f2e43, 0x3dee76982ee8b609]), (5, 0.5, &[0x3f314aebe6a24088, 0x3fbb405b9842b206, 0x3fe92b965ef5aaee, 0x3fbb405b9842b206, 0x3f314aebe6a24088]), (5, 0.8, &[0x3f9674b98dfcc804, 0x3fcd3fe2d2cdc43e, 0x3fdff185fb72a2c0, 0x3fcd3fe2d2cdc43e, 0x3f9674b98dfcc804]), (5, 1.0, &[0x3fabe5f0dc491a0f, 0x3fcf41fd54c58786, 0x3fd9c486742831f7, 0x3fcf41fd54c58786, 0x3fabe5f0dc491a0f]), (5, 1.5, &[0x3fbebd74fd47f7b7, 0x3fcdefcdfc59520a, 0x3fd2b1778502b219, 0x3fcdefcdfc59520a, 0x3fbebd74fd47f7b7]), (5, 2.0, &[0x3fc3841be19bb50e, 0x3fcc654baaa1a32e, 0x3fd0169873c2a7c3, 0x3fcc654baaa1a32e, 0x3fc3841be19bb50e]), (5, 3.7, &[0x3fc7c0a69961fa2c, 0x3fca80c5bedeef18, 0x3fcb7d274f7e2d78, 0x3fca80c5bedeef18, 0x3fc7c0a69961fa2c]), (6, 0.0, &[0x3fa55bd9e126fffb, 0x3fc33478fd232427, 0x3fd3ba4845498ded, 0x3fd3ba4845498ded, 0x3fc33478fd232427, 0x3fa55bd9e126fffb]), (6, 0.3, &[0x3cbdfd7a7223b6a3, 0x3ebf42e59cdcdad7, 0x3fdffff82f4698c1, 0x3fdffff82f4698c1, 0x3ebf42e59cdcdad7, 0x3cbdfd7a7223b6a3]), (6, 0.5, &[0x3ebeeaf84a055177, 0x3f76804d0adecb27, 0x3fdfa5f711167251, 0x3fdfa5f711167251, 0x3f76804d0adecb27, 0x3ebeeaf84a055177]), (6, 0.8, &[0x3f6a4bf12fbe89c3, 0x3fb2b4125fc54f77, 0x3fdb1e6385af2f0f, 0x3fdb1e6385af2f0f, 0x3fb2b4125fc54f77, 0x3f6a4bf12fbe89c3]), (6, 1.0, &[0x3f906fe91914a6ab, 0x3fbe5d1f2b868949, 0x3fd761b9a38d1343, 0x3fd761b9a38d1343, 0x3fbe5d1f2b868949, 0x3f906fe91914a6ab]), (6, 1.5, &[0x3fb132a2537ccf89, 0x3fc4ea8a23ce611c, 0x3fd13e1259399b90, 0x3fd13e1259399b90, 0x3fc4ea8a23ce611c, 0x3fb132a2537ccf89]), (6, 2.0, &[0x3fba7c29c16ee9c9, 0x3fc5d54cb071c928, 0x3fccec9e6ed6c1f2, 0x3fccec9e6ed6c1f2, 0x3fc5d54cb071c928, 0x3fba7c29c16ee9c9]), (6, 3.7, &[0x3fc2bf72c20df0e2, 0x3fc5b26a18c532df, 0x3fc78e23252cdc3f, 0x3fc78e23252cdc3f, 0x3fc5b26a18c532df, 0x3fc2bf72c20df0e2]), (7, 0.0, &[0x3fa0000000000000, 0x3fbc000000000000, 0x3fcc000000000000, 0x3fd2000000000000, 0x3fcc000000000000, 0x3fbc000000000000, 0x3fa0000000000000]), (7, 0.3, &[0x3b6cec3dbc7a1384, 0x3dee76982ee8b609, 0x3f6f6d37c25f2e43, 0x3fefc125903e5473, 0x3f6f6d37c25f2e43, 0x3dee76982ee8b609, 0x3b6cec3dbc7a1384]), (7, 0.5, &[0x3e49b9c68a5124f5, 0x3f314aebdfaeca2b, 0x3fbb405b8d4e73ad, 0x3fe92b9654d7941e, 0x3fbb405b8d4e73ad, 0x3f314aebdfaeca2b, 0x3e49b9c68a5124f5]), (7, 0.8, &[0x3f3ce27258cea943, 0x3f966fa84b3e9043, 0x3fcd39491a41f9e1, 0x3fdfea50a329ccc5, 0x3fcd39491a41f9e1, 0x3f966fa84b3e9043, 0x3f3ce27258cea943]), (7, 1.0, &[0x3f7228634ef2bf2f, 0x3faba69ea654530e, 0x3fcefb0b0ccf0c64, 0x3fd98a0a2f2448e1, 0x3fcefb0b0ccf0c64, 0x3faba69ea654530e, 0x3f7228634ef2bf2f]), (7, 1.5, &[0x3fa2c18a51a3e5e7, 0x3fbc7ce552574441, 0x3fcbbe4f897eb627, 0x3fd152db38ecae3e, 0x3fcbbe4f897eb627, 0x3fbc7ce552574441, 0x3fa2c18a51a3e5e7]), (7, 2.0, &[0x3fb1f5f62ecc6329, 0x3fc0c70fc73ef9b2, 0x3fc869471e14678f, 0x3fcba95c068cda51, 0x3fc869471e14678f, 0x3fc0c70fc73ef9b2, 0x3fb1f5f62ecc6329]), (7, 3.7, &[0x3fbe3aba8b6791b8, 0x3fc22499a420ff47, 0x3fc43e6e6c8b9026, 0x3fc4ff35533f4f6f, 0x3fc43e6e6c8b9026, 0x3fc22499a420ff47, 0x3fbe3aba8b6791b8]), (9, 0.0, &[0x3f90000000000000, 0x3faa000000000000, 0x3fbe000000000000, 0x3fc9800000000000, 0x3fce000000000000, 0x3fc9800000000000, 0x3fbe000000000000, 0x3faa000000000000, 0x3f90000000000000]), (9, 0.3, &[0x37eae56b9e18e2a6, 0x3b6cec3dbc7a1384, 0x3dee76982ee8b609, 0x3f6f6d37c25f2e43, 0x3fefc125903e5473, 0x3f6f6d37c25f2e43, 0x3dee76982ee8b609, 0x3b6cec3dbc7a1384, 0x37eae56b9e18e2a6]), (9, 0.5, &[0x3d066e46c1256efb, 0x3e49b9c68a512464, 0x3f314aebdfaec9ca, 0x3fbb405b8d4e7313, 0x3fe92b9654d79390, 0x3fbb405b8d4e7313, 0x3f314aebdfaec9ca, 0x3e49b9c68a512464, 0x3d066e46c1256efb]), (9, 0.8, &[0x3ebf2db66acda2b1, 0x3f3ce26b4fa63178, 0x3f966fa2d4309363, 0x3fcd3941fbf27bfa, 0x3fdfea48dd04691a, 0x3fcd3941fbf27bfa, 0x3f966fa2d4309363, 0x3f3ce26b4fa63178, 0x3ebf2db66acda2b1]), (9, 1.0, &[0x3f218a9c4fd536c6, 0x3f722724cb7eb267, 0x3faba4b99d1799ab, 0x3fcef8eb9ad499ba, 0x3fd9884a307594fb, 0x3fcef8eb9ad499ba, 0x3faba4b99d1799ab, 0x3f722724cb7eb267, 0x3f218a9c4fd536c6]), (9, 1.5, &[0x3f7f304c14f66dc5, 0x3fa2786b1e09d953, 0x3fbc0dd55d6b1bb9, 0x3fcb522697940c33, 0x3fd10f51918c3c2c, 0x3fcb522697940c33, 0x3fbc0dd55d6b1bb9, 0x3fa2786b1e09d953, 0x3f7f304c14f66dc5]), (9, 2.0, &[0x3f9c4b2edd754a9a, 0x3fb0f7df8bcf7483, 0x3fbfb36c70cb525a, 0x3fc70fef927ff566, 0x3fca22092707fbb5, 0x3fc70fef927ff566, 0x3fbfb36c70cb525a, 0x3fb0f7df8bcf7483, 0x3f9c4b2edd754a9a]), (9, 3.7, &[0x3fb3ca546924f88a, 0x3fb98e3a3cf2deeb, 0x3fbeacfa38c1fc17, 0x3fc11d2a289205d2, 0x3fc1c022d00220cf, 0x3fc11d2a289205d2, 0x3fbeacfa38c1fc17, 0x3fb98e3a3cf2deeb, 0x3fb3ca546924f88a]), (11, 0.0, &[0x3f820c2564ee6772, 0x3f9bcb86a082c301, 0x3fb0ab50979aaf94, 0x3fbf2464c62edaf4, 0x3fc6a7e1d504a91d, 0x3fc9ac20a36ea596, 0x3fc6a7e1d504a91d, 0x3fbf2464c62edaf4, 0x3fb0ab50979aaf94, 0x3f9bcb86a082c301, 0x3f820c2564ee6772]), (11, 0.3, &[0x33687f6c22e5e4a6, 0x37eae56b9e18e2a6, 0x3b6cec3dbc7a1384, 0x3dee76982ee8b609, 0x3f6f6d37c25f2e43, 0x3fefc125903e5473, 0x3f6f6d37c25f2e43, 0x3dee76982ee8b609, 0x3b6cec3dbc7a1384, 0x37eae56b9e18e2a6, 0x33687f6c22e5e4a6]), (11, 0.5, &[0x3b66ecfd376e3f43, 0x3d066e46c1256efb, 0x3e49b9c68a512464, 0x3f314aebdfaec9ca, 0x3fbb405b8d4e7313, 0x3fe92b9654d79390, 0x3fbb405b8d4e7313, 0x3f314aebdfaec9ca, 0x3e49b9c68a512464, 0x3d066e46c1256efb, 0x3b66ecfd376e3f43]), (11, 0.8, &[0x3e1c37c1171660b8, 0x3ebf2db66915bd8b, 0x3f3ce26b4e0eaa62, 0x3f966fa2d2f40707, 0x3fcd3941fa562bb1, 0x3fdfea48db421f69, 0x3fcd3941fa562bb1, 0x3f966fa2d2f40707, 0x3f3ce26b4e0eaa62, 0x3ebf2db66915bd8b, 0x3e1c37c1171660b8]), (11, 1.0, &[0x3eb8f16967a38e25, 0x3f218a98e4c27b98, 0x3f72272141eb262a, 0x3faba4b43a11e33b, 0x3fcef8e591be3fd4, 0x3fd9884536c009bd, 0x3fcef8e591be3fd4, 0x3faba4b43a11e33b, 0x3f72272141eb262a, 0x3f218a98e4c27b98, 0x3eb8f16967a38e25]), (11, 1.5, &[0x3f50d956b52a1d6e, 0x3f7f1fe01ae5a5b5, 0x3fa26eb175d83f66, 0x3fbbff0fe8e98418, 0x3fcb43c3f52b19f3, 0x3fd106560aa892bf, 0x3fcb43c3f52b19f3, 0x3fbbff0fe8e98418, 0x3fa26eb175d83f66, 0x3f7f1fe01ae5a5b5, 0x3f50d956b52a1d6e]), (11, 2.0, &[0x3f820c2564ee6772, 0x3f9bcb86a082c301, 0x3fb0ab50979aaf94, 0x3fbf2464c62edaf4, 0x3fc6a7e1d504a91d, 0x3fc9ac20a36ea596, 0x3fc6a7e1d504a91d, 0x3fbf2464c62edaf4, 0x3fb0ab50979aaf94, 0x3f9bcb86a082c301, 0x3f820c2564ee6772]), (11, 3.7, &[0x3fa9a38696aea92f, 0x3fb1ceedef932ca2, 0x3fb6ff038e6d16ed, 0x3fbb9a7d854ba4cb, 0x3fbeccc4f2da326a, 0x3fbff2117d05214d, 0x3fbeccc4f2da326a, 0x3fbb9a7d854ba4cb, 0x3fb6ff038e6d16ed, 0x3fb1ceedef932ca2, 0x3fa9a38696aea92f]), (15, 0.0, &[0x3f70d2c46a814066, 0x3f8600a4b3638a7b, 0x3f98d1b96696e28f, 0x3fa825954ed343f3, 0x3fb4431ed85d4175, 0x3fbd543dae40f820, 0x3fc24ec9c4a6087b, 0x3fc3b69611f1d587, 0x3fc24ec9c4a6087b, 0x3fbd543dae40f820, 0x3fb4431ed85d4175, 0x3fa825954ed343f3, 0x3f98d1b96696e28f, 0x3f8600a4b3638a7b, 0x3f70d2c46a814066]), (15, 0.3, &[0x276318b5d4ee4842, 0x2de5dad5ecf3fa1a, 0x33687f6c22e5e4a6, 0x37eae56b9e18e2a6, 0x3b6cec3dbc7a1384, 0x3dee76982ee8b609, 0x3f6f6d37c25f2e43, 0x3fefc125903e5473, 0x3f6f6d37c25f2e43, 0x3dee76982ee8b609, 0x3b6cec3dbc7a1384, 0x37eae56b9e18e2a6, 0x33687f6c22e5e4a6, 0x2de5dad5ecf3fa1a, 0x276318b5d4ee4842]), (15, 0.5, &[0x371349651fd422d6, 0x396b7771d6917b3e, 0x3b66ecfd376e3f43, 0x3d066e46c1256efb, 0x3e49b9c68a512464, 0x3f314aebdfaec9ca, 0x3fbb405b8d4e7313, 0x3fe92b9654d79390, 0x3fbb405b8d4e7313, 0x3f314aebdfaec9ca, 0x3e49b9c68a512464, 0x3d066e46c1256efb, 0x3b66ecfd376e3f43, 0x396b7771d6917b3e, 0x371349651fd422d6]), (15, 0.8, &[0x3c6b3f1d2fd8f496, 0x3d556991171195f8, 0x3e1c37c117164dd7, 0x3ebf2db66915a8ae, 0x3f3ce26b4e0e970e, 0x3f966fa2d2f3f803, 0x3fcd3941fa561823, 0x3fdfea48db420a0e, 0x3fcd3941fa561823, 0x3f966fa2d2f3f803, 0x3f3ce26b4e0e970e, 0x3ebf2db66915a8ae, 0x3e1c37c117164dd7, 0x3d556991171195f8, 0x3c6b3f1d2fd8f496]), (15, 1.0, &[0x3da41663f150129f, 0x3e3a1880f978d6a0, 0x3eb8f169628bc94b, 0x3f218a98e12d9883, 0x3f7227213e364d22, 0x3faba4b4346cf899, 0x3fcef8e58b6b552a, 0x3fd9884531897785, 0x3fcef8e58b6b552a, 0x3faba4b4346cf899, 0x3f7227213e364d22, 0x3f218a98e12d9883, 0x3eb8f169628bc94b, 0x3e3a1880f978d6a0, 0x3da41663f150129f]), (15, 1.5, &[0x3ed4d216d497bef0, 0x3f17637711df3db9, 0x3f50d886b55f1c31, 0x3f7f1e5fe02a2848, 0x3fa26dcde9fc4825, 0x3fbbfdb64c26745e, 0x3fcb427360915bff, 0x3fd10583df606336, 0x3fcb427360915bff, 0x3fbbfdb64c26745e, 0x3fa26dcde9fc4825, 0x3f7f1e5fe02a2848, 0x3f50d886b55f1c31, 0x3f17637711df3db9, 0x3ed4d216d497bef0]), (15, 2.0, &[0x3f3c99b39f6073c3, 0x3f6227d568d5aa2a, 0x3f81f3a2788387ad, 0x3f9ba5c6907f37d7, 0x3fb094acdf3a03dd, 0x3fbefa18f17a3e6f, 0x3fc6891ca1b1a765, 0x3fc9894299d22239, 0x3fc6891ca1b1a765, 0x3fbefa18f17a3e6f, 0x3fb094acdf3a03dd, 0x3f9ba5c6907f37d7, 0x3f81f3a2788387ad, 0x3f6227d568d5aa2a, 0x3f3c99b39f6073c3]), (15, 3.7, &[0x3f9340014824a850, 0x3f9ef2b5dacfb238, 0x3fa720044e203058, 0x3fb00ff51f441f35, 0x3fb4bdd51473d8cb, 0x3fb8e5ab4d6af154, 0x3fbbc7b8b39c7b45, 0x3fbcd043b6e6d931, 0x3fbbc7b8b39c7b45, 0x3fb8e5ab4d6af154, 0x3fb4bdd51473d8cb, 0x3fb00ff51f441f35, 0x3fa720044e203058, 0x3f9ef2b5dacfb238, 0x3f9340014824a850]), (21, 0.0, &[0x3f5f9b153fc15b37, 0x3f7128d9d79a663f, 0x3f812c0f7eac007f, 0x3f8facd4b62e23bb, 0x3f9aec655ccf5b59, 0x3fa51733bb1fca28, 0x3fae73e6b99f23ac, 0x3fb4430cea9d97ea, 0x3fb8d963c175abea, 0x3fbc1608953dc51d, 0x3fbd4193680f71f3, 0x3fbc1608953dc51d, 0x3fb8d963c175abea, 0x3fb4430cea9d97ea, 0x3fae73e6b99f23ac, 0x3fa51733bb1fca28, 0x3f9aec655ccf5b59, 0x3f8facd4b62e23bb, 0x3f812c0f7eac007f, 0x3f7128d9d79a663f, 0x3f5f9b153fc15b37]), (21, 0.3, &[0x0dd67f298f7bc6fa, 0x175b667a1918b306, 0x1fe057f45b47be47, 0x276318b5d4ee4842, 0x2de5dad5ecf3fa1a, 0x33687f6c22e5e4a6, 0x37eae56b9e18e2a6, 0x3b6cec3dbc7a1384, 0x3dee76982ee8b609, 0x3f6f6d37c25f2e43, 0x3fefc125903e5473, 0x3f6f6d37c25f2e43, 0x3dee76982ee8b609, 0x3b6cec3dbc7a1384, 0x37eae56b9e18e2a6, 0x33687f6c22e5e4a6, 0x2de5dad5ecf3fa1a, 0x276318b5d4ee4842, 0x1fe057f45b47be47, 0x175b667a1918b306, 0x0dd67f298f7bc6fa]), (21, 0.5, &[0x2de152c275618dcc, 0x314ea23fc0a09e55, 0x345fbffdc17562e7, 0x371349651fd422d6, 0x396b7771d6917b3e, 0x3b66ecfd376e3f43, 0x3d066e46c1256efb, 0x3e49b9c68a512464, 0x3f314aebdfaec9ca, 0x3fbb405b8d4e7313, 0x3fe92b9654d79390, 0x3fbb405b8d4e7313, 0x3f314aebdfaec9ca, 0x3e49b9c68a512464, 0x3d066e46c1256efb, 0x3b66ecfd376e3f43, 0x396b7771d6917b3e, 0x371349651fd422d6, 0x345fbffdc17562e7, 0x314ea23fc0a09e55, 0x2de152c275618dcc]), (21, 0.8, &[0x38d380c16992d09c, 0x3a2a00daeb28e63a, 0x3b5d11b5ea62a814, 0x3c6b3f1d2fd8f496, 0x3d556991171195f8, 0x3e1c37c117164dd7, 0x3ebf2db66915a8ae, 0x3f3ce26b4e0e970e, 0x3f966fa2d2f3f803, 0x3fcd3941fa561823, 0x3fdfea48db420a0e, 0x3fcd3941fa561823, 0x3f966fa2d2f3f803, 0x3f3ce26b4e0e970e, 0x3ebf2db66915a8ae, 0x3e1c37c117164dd7, 0x3d556991171195f8, 0x3c6b3f1d2fd8f496, 0x3b5d11b5ea62a814, 0x3a2a00daeb28e63a, 0x38d380c16992d09c]), (21, 1.0, &[0x3b574168449e696a, 0x3c32f67c5cc6d388, 0x3cf6c0df37fe6575, 0x3da41663f1501266, 0x3e3a1880f978d656, 0x3eb8f169628bc904, 0x3f218a98e12d9851, 0x3f7227213e364cee, 0x3faba4b4346cf84a, 0x3fcef8e58b6b54d1, 0x3fd988453189773c, 0x3fcef8e58b6b54d1, 0x3faba4b4346cf84a, 0x3f7227213e364cee, 0x3f218a98e12d9851, 0x3eb8f169628bc904, 0x3e3a1880f978d656, 0x3da41663f1501266, 0x3cf6c0df37fe6575, 0x3c32f67c5cc6d388, 0x3b574168449e696a]), (21, 1.5, &[0x3dd05453615efe52, 0x3e3165ab528b1ad2, 0x3e87c4a7e9838d55, 0x3ed4d21656010ab4, 0x3f17637683abb884, 0x3f50d8864ef324bc, 0x3f7f1e5f22f6f4d0, 0x3fa26dcd79f03e00, 0x3fbbfdb5a1f73ec5, 0x3fcb4272bad4b0e5, 0x3fd1058377e2e3ea, 0x3fcb4272bad4b0e5, 0x3fbbfdb5a1f73ec5, 0x3fa26dcd79f03e00, 0x3f7f1e5f22f6f4d0, 0x3f50d8864ef324bc, 0x3f17637683abb884, 0x3ed4d21656010ab4, 0x3e87c4a7e9838d55, 0x3e3165ab528b1ad2, 0x3dd05453615efe52]), (21, 2.0, &[0x3ea8f16994831557, 0x3ee0c29a734eda05, 0x3f118a990451303f, 0x3f3c989807ff67b9, 0x3f62272162937614, 0x3f81f2f077d7749b, 0x3f9ba4b46bcd11b6, 0x3fb09408768ad0c3, 0x3fbef8e5c9768c74, 0x3fc6883d2d3db254, 0x3fc9884564aef703, 0x3fc6883d2d3db254, 0x3fbef8e5c9768c74, 0x3fb09408768ad0c3, 0x3f9ba4b46bcd11b6, 0x3f81f2f077d7749b, 0x3f62272162937614, 0x3f3c989807ff67b9, 0x3f118a990451303f, 0x3ee0c29a734eda05, 0x3ea8f16994831557]), (21, 3.7, &[0x3f6701a1b38ecd82, 0x3f7706494a793888, 0x3f856b6955d79d8d, 0x3f9285d739eae1bb, 0x3f9dc76a6ad736bd, 0x3fa64060a3f49d8c, 0x3faee93de5faccf8, 0x3fb3f53e6cc6c45f, 0x3fb7f4e46dbc0974, 0x3fbabb1039c2b7c4, 0x3fbbb99ce12682be, 0x3fbabb1039c2b7c4, 0x3fb7f4e46dbc0974, 0x3fb3f53e6cc6c45f, 0x3faee93de5faccf8, 0x3fa64060a3f49d8c, 0x3f9dc76a6ad736bd, 0x3f9285d739eae1bb, 0x3f856b6955d79d8d, 0x3f7706494a793888, 0x3f6701a1b38ecd82]), (31, 0.0, &[0x3f4d199321b45c8b, 0x3f59fc9d06aab41c, 0x3f664bf71156d996, 0x3f72616bf75db275, 0x3f7d1dbc75c34b12, 0x3f862826631a5fc5, 0x3f903326132ea605, 0x3f96c286d051bba3, 0x3f9eb8fcff4adc7d, 0x3fa3ec2b82791fc1, 0x3fa8d333feeec1da, 0x3fadb88f3be92f5a, 0x3fb117f69c6f3e70, 0x3fb2e42ff9c2e468, 0x3fb40f3d93876e24, 0x3fb476fab199e1bb, 0x3fb40f3d93876e24, 0x3fb2e42ff9c2e468, 0x3fb117f69c6f3e70, 0x3fadb88f3be92f5a, 0x3fa8d333feeec1da, 0x3fa3ec2b82791fc1, 0x3f9eb8fcff4adc7d, 0x3f96c286d051bba3, 0x3f903326132ea605, 0x3f862826631a5fc5, 0x3f7d1dbc75c34b12, 0x3f72616bf75db275, 0x3f664bf71156d996, 0x3f59fc9d06aab41c, 0x3f4d199321b45c8b]), (31, 0.3, &[0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0352175d842d5c4c, 0x0dd67f298f7bc6fa, 0x175b667a1918b306, 0x1fe057f45b47be47, 0x276318b5d4ee4842, 0x2de5dad5ecf3fa1a, 0x33687f6c22e5e4a6, 0x37eae56b9e18e2a6, 0x3b6cec3dbc7a1384, 0x3dee76982ee8b609, 0x3f6f6d37c25f2e43, 0x3fefc125903e5473, 0x3f6f6d37c25f2e43, 0x3dee76982ee8b609, 0x3b6cec3dbc7a1384, 0x37eae56b9e18e2a6, 0x33687f6c22e5e4a6, 0x2de5dad5ecf3fa1a, 0x276318b5d4ee4842, 0x1fe057f45b47be47, 0x175b667a1918b306, 0x0dd67f298f7bc6fa, 0x0352175d842d5c4c, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000]), (31, 0.5, &[0x1755b80aa6f4d535, 0x1c915a9c9899f3be, 0x217041075cb29f8f, 0x25f1d869190e1214, 0x2a16f7617206791d, 0x2de152c275618dcc, 0x314ea23fc0a09e55, 0x345fbffdc17562e7, 0x371349651fd422d6, 0x396b7771d6917b3e, 0x3b66ecfd376e3f43, 0x3d066e46c1256efb, 0x3e49b9c68a512464, 0x3f314aebdfaec9ca, 0x3fbb405b8d4e7313, 0x3fe92b9654d79390, 0x3fbb405b8d4e7313, 0x3f314aebdfaec9ca, 0x3e49b9c68a512464, 0x3d066e46c1256efb, 0x3b66ecfd376e3f43, 0x396b7771d6917b3e, 0x371349651fd422d6, 0x345fbffdc17562e7, 0x314ea23fc0a09e55, 0x2de152c275618dcc, 0x2a16f7617206791d, 0x25f1d869190e1214, 0x217041075cb29f8f, 0x1c915a9c9899f3be, 0x1755b80aa6f4d535]), (31, 0.8, &[0x300513189e8a5adf, 0x3210f40a21495bda, 0x33f6de8b2b6adc06, 0x35b9ddaa7c0f7d78, 0x3758875fc0619c8b, 0x38d380c16992d09c, 0x3a2a00daeb28e63a, 0x3b5d11b5ea62a814, 0x3c6b3f1d2fd8f496, 0x3d556991171195f8, 0x3e1c37c117164dd7, 0x3ebf2db66915a8ae, 0x3f3ce26b4e0e970e, 0x3f966fa2d2f3f803, 0x3fcd3941fa561823, 0x3fdfea48db420a0e, 0x3fcd3941fa561823, 0x3f966fa2d2f3f803, 0x3f3ce26b4e0e970e, 0x3ebf2db66915a8ae, 0x3e1c37c117164dd7, 0x3d556991171195f8, 0x3c6b3f1d2fd8f496, 0x3b5d11b5ea62a814, 0x3a2a00daeb28e63a, 0x38d380c16992d09c, 0x3758875fc0619c8b, 0x35b9ddaa7c0f7d78, 0x33f6de8b2b6adc06, 0x3210f40a21495bda, 0x300513189e8a5adf]), (31, 1.0, &[0x35b4b15e074661fe, 0x37039069d19bcd0c, 0x383b37f62ffa6f7b, 0x395bdc9555bff44b, 0x3a64fbd84fd6824e, 0x3b574168449e696a, 0x3c32f67c5cc6d388, 0x3cf6c0df37fe6575, 0x3da41663f1501266, 0x3e3a1880f978d656, 0x3eb8f169628bc904, 0x3f218a98e12d9851, 0x3f7227213e364cee, 0x3faba4b4346cf84a, 0x3fcef8e58b6b54d1, 0x3fd988453189773c, 0x3fcef8e58b6b54d1, 0x3faba4b4346cf84a, 0x3f7227213e364cee, 0x3f218a98e12d9851, 0x3eb8f169628bc904, 0x3e3a1880f978d656, 0x3da41663f1501266, 0x3cf6c0df37fe6575, 0x3c32f67c5cc6d388, 0x3b574168449e696a, 0x3a64fbd84fd6824e, 0x395bdc9555bff44b, 0x383b37f62ffa6f7b, 0x37039069d19bcd0c, 0x35b4b15e074661fe]), (31, 1.5, &[0x3b4f01e05e4672a4, 0x3be30d6e0fd5b467, 0x3c6e064fabf14280, 0x3cee567ef80c6048, 0x3d63a7ac94af2b7a, 0x3dd05453615eea23, 0x3e3165ab528b0552, 0x3e87c4a7e9836ff5, 0x3ed4d2165600f0f8, 0x3f17637683ab9b9b, 0x3f50d8864ef30fea, 0x3f7f1e5f22f6ce59, 0x3fa26dcd79f02738, 0x3fbbfdb5a1f71c2c, 0x3fcb4272bad48f34, 0x3fd1058377e2cee0, 0x3fcb4272bad48f34, 0x3fbbfdb5a1f71c2c, 0x3fa26dcd79f02738, 0x3f7f1e5f22f6ce59, 0x3f50d8864ef30fea, 0x3f17637683ab9b9b, 0x3ed4d2165600f0f8, 0x3e87c4a7e9836ff5, 0x3e3165ab528b0552, 0x3dd05453615eea23, 0x3d63a7ac94af2b7a, 0x3cee567ef80c6048, 0x3c6e064fabf14280, 0x3be30d6e0fd5b467, 0x3b4f01e05e4672a4]), (31, 2.0, &[0x3d4121483257ebc1, 0x3d941663f31db178, 0x3de258556ae47e9b, 0x3e2a1880fbd08821, 0x3e6ce8ec392509a4, 0x3ea8f16964c8fd6c, 0x3ee0c29a533d0be2, 0x3f118a98e2c0b4ce, 0x3f3c9897d147e64e, 0x3f6227213fd776a1, 0x3f81f2f0557f5272, 0x3f9ba4b436e83afe, 0x3fb0940856d21e9d, 0x3fbef8e58e331765, 0x3fc6883d022086cd, 0x3fc9884533d43676, 0x3fc6883d022086cd, 0x3fbef8e58e331765, 0x3fb0940856d21e9d, 0x3f9ba4b436e83afe, 0x3f81f2f0557f5272, 0x3f6227213fd776a1, 0x3f3c9897d147e64e, 0x3f118a98e2c0b4ce, 0x3ee0c29a533d0be2, 0x3ea8f16964c8fd6c, 0x3e6ce8ec392509a4, 0x3e2a1880fbd08821, 0x3de258556ae47e9b, 0x3d941663f31db178, 0x3d4121483257ebc1]), (31, 3.7, &[0x3efe824d90957c2d, 0x3f15ff2ab519ecf4, 0x3f2d7c0fb0f21f35, 0x3f425e64b94b50f2, 0x3f554664c1fdb374, 0x3f66e7c0869fbb55, 0x3f76ec62e1228ec6, 0x3f8553511caa50d2, 0x3f9271012fd63657, 0x3f9da5eaedd878cd, 0x3fa62758daaba8aa, 0x3faec6786362479a, 0x3fb3decb19236e74, 0x3fb7d9f19cb63fe5, 0x3fba9cfe8bd78ed5, 0x3fbb9a6cdc4caf5b, 0x3fba9cfe8bd78ed5, 0x3fb7d9f19cb63fe5, 0x3fb3decb19236e74, 0x3faec6786362479a, 0x3fa62758daaba8aa, 0x3f9da5eaedd878cd, 0x3f9271012fd63657, 0x3f8553511caa50d2, 0x3f76ec62e1228ec6, 0x3f66e7c0869fbb55, 0x3f554664c1fdb374, 0x3f425e64b94b50f2, 0x3f2d7c0fb0f21f35, 0x3f15ff2ab519ecf4, 0x3efe824d90957c2d])];
    /// `blur_full` / `u8_9x70_k7_sigma2_reflect101`.
    #[rustfmt::skip]
    pub const BLUR_U8_9X70_K7_SIGMA2_REFLECT101: [u8; 630] = [102, 105, 109, 114, 114, 115, 115, 112, 108, 110, 106, 108, 110, 112, 115, 115, 114, 118, 119, 124, 126, 130, 130, 130, 128, 124, 118, 116, 117, 123, 126, 130, 133, 130, 130, 131, 135, 138, 140, 149, 151, 153, 154, 154, 155, 152, 141, 131, 122, 122, 126, 139, 138, 135, 129, 117, 111, 114, 113, 119, 130, 133, 139, 143, 135, 130, 124, 119, 118, 117, 107, 109, 111, 114, 112, 112, 114, 112, 110, 112, 109, 111, 113, 115, 119, 118, 116, 119, 119, 123, 125, 129, 128, 128, 126, 122, 117, 116, 116, 122, 123, 127, 131, 129, 130, 131, 134, 136, 139, 147, 150, 153, 155, 156, 155, 153, 142, 132, 122, 122, 125, 137, 136, 134, 130, 120, 115, 119, 119, 123, 131, 133, 138, 141, 134, 129, 124, 118, 116, 115, 117, 118, 118, 119, 116, 115, 116, 115, 114, 116, 112, 113, 114, 116, 120, 121, 120, 121, 120, 121, 123, 125, 126, 128, 128, 125, 122, 119, 118, 119, 119, 122, 125, 126, 129, 129, 131, 131, 134, 143, 148, 154, 156, 157, 154, 152, 142, 132, 121, 118, 117, 127, 127, 130, 130, 127, 124, 131, 130, 131, 134, 132, 133, 134, 129, 126, 123, 117, 114, 114, 128, 128, 124, 121, 116, 114, 115, 117, 120, 123, 121, 122, 122, 123, 126, 126, 124, 123, 121, 119, 120, 122, 125, 128, 130, 131, 130, 126, 123, 120, 118, 118, 119, 121, 123, 123, 123, 123, 127, 137, 145, 153, 156, 158, 152, 151, 142, 132, 120, 113, 108, 114, 116, 124, 131, 135, 137, 144, 143, 141, 137, 132, 128, 128, 126, 125, 124, 119, 115, 115, 134, 134, 128, 123, 117, 115, 118, 123, 127, 130, 129, 129, 128, 130, 132, 131, 127, 124, 121, 118, 119, 121, 125, 129, 132, 133, 134, 130, 127, 123, 120, 119, 119, 120, 122, 121, 119, 119, 122, 130, 140, 150, 154, 157, 149, 150, 141, 131, 120, 109, 98, 102, 104, 119, 131, 143, 149, 157, 156, 152, 146, 138, 131, 128, 125, 125, 124, 121, 119, 120, 133, 132, 125, 119, 114, 112, 116, 123, 130, 136, 136, 136, 134, 134, 135, 134, 131, 128, 124, 120, 120, 120, 125, 130, 133, 135, 136, 133, 130, 125, 122, 120, 118, 119, 120, 120, 118, 119, 123, 128, 138, 146, 150, 154, 145, 146, 137, 127, 116, 102, 90, 92, 96, 118, 135, 150, 158, 162, 159, 156, 149, 143, 133, 127, 124, 123, 122, 121, 121, 122, 127, 127, 121, 116, 113, 112, 117, 126, 134, 139, 140, 139, 137, 136, 136, 135, 134, 132, 129, 126, 124, 123, 125, 128, 131, 133, 137, 136, 135, 133, 130, 127, 126, 124, 125, 127, 126, 128, 129, 129, 136, 141, 144, 149, 140, 142, 134, 124, 114, 98, 84, 86, 92, 119, 138, 156, 166, 165, 161, 158, 153, 150, 139, 129, 122, 116, 116, 119, 122, 124, 120, 120, 115, 110, 108, 109, 115, 125, 135, 142, 145, 146, 143, 142, 139, 137, 135, 133, 130, 127, 125, 124, 125, 127, 130, 134, 138, 141, 142, 142, 138, 135, 133, 129, 129, 132, 131, 134, 133, 129, 134, 136, 137, 144, 136, 138, 131, 121, 114, 97, 83, 84, 91, 121, 141, 160, 170, 165, 160, 158, 156, 156, 144, 132, 121, 113, 112, 118, 125, 128, 117, 117, 113, 109, 109, 111, 117, 126, 135, 142, 145, 145, 141, 139, 137, 135, 134, 133, 130, 127, 124, 123, 125, 128, 133, 136, 141, 143, 144, 145, 142, 138, 137, 132, 131, 134, 133, 137, 135, 130, 134, 133, 133, 140, 133, 136, 129, 120, 113, 96, 81, 82, 89, 120, 141, 161, 170, 163, 158, 157, 156, 157, 146, 133, 121, 111, 110, 118, 127, 130];
    /// `blur_full` / `u8c3_5x24_k5_sigma0_reflect101`.
    #[rustfmt::skip]
    pub const BLUR_U8C3_5X24_K5_SIGMA0_REFLECT101: [u8; 360] = [86, 123, 172, 88, 129, 170, 99, 146, 155, 116, 165, 134, 121, 170, 131, 113, 162, 139, 106, 155, 140, 109, 158, 135, 114, 163, 124, 106, 155, 124, 91, 132, 141, 94, 111, 152, 107, 100, 149, 115, 100, 147, 116, 109, 142, 109, 126, 125, 106, 141, 110, 120, 137, 116, 135, 110, 127, 140, 93, 130, 141, 110, 127, 145, 136, 117, 145, 138, 107, 143, 132, 105, 94, 117, 166, 95, 124, 165, 103, 142, 151, 117, 162, 131, 120, 168, 129, 112, 161, 137, 106, 154, 136, 111, 156, 131, 117, 160, 123, 109, 154, 126, 96, 136, 146, 100, 117, 158, 113, 107, 156, 119, 108, 153, 119, 117, 143, 114, 131, 123, 107, 139, 109, 111, 133, 116, 123, 114, 130, 129, 100, 135, 128, 111, 132, 129, 131, 122, 132, 132, 112, 133, 126, 109, 114, 111, 154, 114, 116, 153, 118, 133, 141, 123, 155, 124, 119, 164, 125, 110, 159, 132, 107, 152, 125, 114, 146, 116, 123, 144, 116, 118, 145, 127, 106, 140, 147, 110, 130, 161, 121, 124, 163, 122, 126, 158, 122, 132, 143, 123, 134, 121, 116, 132, 108, 108, 132, 112, 110, 128, 125, 116, 117, 134, 115, 116, 132, 111, 126, 124, 114, 127, 121, 117, 122, 121, 137, 116, 141, 139, 116, 141, 139, 126, 131, 131, 148, 117, 118, 160, 121, 108, 157, 127, 108, 150, 114, 118, 135, 102, 129, 120, 107, 127, 124, 118, 114, 136, 128, 112, 141, 142, 117, 141, 150, 117, 142, 143, 123, 139, 131, 135, 128, 122, 135, 125, 113, 125, 141, 108, 119, 150, 112, 123, 138, 121, 126, 129, 122, 119, 135, 118, 111, 137, 123, 109, 134, 129, 149, 122, 135, 152, 119, 136, 149, 124, 127, 134, 145, 114, 117, 158, 119, 108, 157, 126, 108, 149, 110, 119, 130, 97, 132, 109, 104, 131, 112, 111, 117, 132, 113, 110, 145, 126, 111, 148, 137, 114, 149, 130, 124, 139, 120, 141, 122, 121, 146, 123, 118, 137, 148, 109, 129, 162, 107, 132, 149, 114, 137, 138, 117, 130, 145, 116, 114, 147, 122, 107, 144, 129];
    /// `blur_checksum`: (channels, kw, kh, sigma1, sigma2, border, checksum).
    #[rustfmt::skip]
    pub const BLUR_CHECKSUMS: &[(usize, i32, i32, f64, f64, &str, u32)] = &[(1, 3, 3, 0.0, 0.0, "Reflect101", 25803626), (3, 3, 3, 0.0, 0.0, "Reflect101", 8310688), (1, 5, 5, 0.0, 0.0, "Reflect101", 25760980), (3, 5, 5, 0.0, 0.0, "Reflect101", 8280566), (1, 7, 7, 0.0, 0.0, "Reflect101", 25745820), (3, 7, 7, 0.0, 0.0, "Reflect101", 8274462), (1, 9, 9, 0.0, 0.0, "Reflect101", 25728715), (3, 9, 9, 0.0, 0.0, "Reflect101", 8269710), (1, 11, 11, 0.0, 0.0, "Reflect101", 25701654), (3, 11, 11, 0.0, 0.0, "Reflect101", 8270533), (1, 5, 5, 1.5, 0.0, "Reflect101", 25767188), (3, 5, 5, 1.5, 0.0, "Reflect101", 8273664), (1, 7, 7, 2.0, 2.0, "Reflect101", 25720101), (3, 7, 7, 2.0, 2.0, "Reflect101", 8272044), (1, 13, 13, 3.3, 0.0, "Reflect101", 25627477), (3, 13, 13, 3.3, 0.0, "Reflect101", 8273041), (1, 31, 31, 0.0, 0.0, "Reflect101", 25546880), (3, 31, 31, 0.0, 0.0, "Reflect101", 8274521), (1, 3, 5, 1.5, 0.0, "Reflect101", 25774470), (3, 3, 5, 1.5, 0.0, "Reflect101", 8262411), (1, 7, 3, 0.8, 2.5, "Reflect101", 25789298), (3, 7, 3, 0.8, 2.5, "Reflect101", 8254735), (1, 0, 0, 1.0, 0.0, "Reflect101", 25741742), (3, 0, 0, 1.0, 0.0, "Reflect101", 8277716), (1, 0, 0, 2.2, 0.7, "Reflect101", 25684025), (3, 0, 0, 2.2, 0.7, "Reflect101", 8309189), (1, 3, 3, 0.0, 0.0, "Replicate", 25551559), (3, 3, 3, 0.0, 0.0, "Replicate", 8419771), (1, 5, 5, 0.0, 0.0, "Replicate", 25408834), (3, 5, 5, 0.0, 0.0, "Replicate", 8420148), (1, 7, 7, 0.0, 0.0, "Replicate", 25298405), (3, 7, 7, 0.0, 0.0, "Replicate", 8437802), (1, 9, 9, 0.0, 0.0, "Replicate", 25221714), (3, 9, 9, 0.0, 0.0, "Replicate", 8449436), (1, 11, 11, 0.0, 0.0, "Replicate", 25139142), (3, 11, 11, 0.0, 0.0, "Replicate", 8462263), (1, 5, 5, 1.5, 0.0, "Replicate", 25344799), (3, 5, 5, 1.5, 0.0, "Replicate", 8436887), (1, 7, 7, 2.0, 2.0, "Replicate", 25205970), (3, 7, 7, 2.0, 2.0, "Replicate", 8452686), (1, 13, 13, 3.3, 0.0, "Replicate", 24883401), (3, 13, 13, 3.3, 0.0, "Replicate", 8479276), (1, 31, 31, 0.0, 0.0, "Replicate", 24387888), (3, 31, 31, 0.0, 0.0, "Replicate", 8472582), (1, 3, 5, 1.5, 0.0, "Replicate", 25368546), (3, 3, 5, 1.5, 0.0, "Replicate", 8429121), (1, 7, 3, 0.8, 2.5, "Replicate", 25478220), (3, 7, 3, 0.8, 2.5, "Replicate", 8397654), (1, 0, 0, 1.0, 0.0, "Replicate", 25406761), (3, 0, 0, 1.0, 0.0, "Replicate", 8415968), (1, 0, 0, 2.2, 0.7, "Replicate", 25418559), (3, 0, 0, 2.2, 0.7, "Replicate", 8416977), (1, 3, 3, 0.0, 0.0, "Constant", 24089391), (3, 3, 3, 0.0, 0.0, "Constant", 7372190), (1, 5, 5, 0.0, 0.0, "Constant", 23217080), (3, 5, 5, 0.0, 0.0, "Constant", 6868006), (1, 7, 7, 0.0, 0.0, "Constant", 22218388), (3, 7, 7, 0.0, 0.0, "Constant", 6274563), (1, 9, 9, 0.0, 0.0, "Constant", 21475339), (3, 9, 9, 0.0, 0.0, "Constant", 5840459), (1, 11, 11, 0.0, 0.0, "Constant", 20737949), (3, 11, 11, 0.0, 0.0, "Constant", 5415939), (1, 5, 5, 1.5, 0.0, "Constant", 22572882), (3, 5, 5, 1.5, 0.0, "Constant", 6484438), (1, 7, 7, 2.0, 2.0, "Constant", 21368693), (3, 7, 7, 2.0, 2.0, "Constant", 5783579), (1, 13, 13, 3.3, 0.0, "Constant", 18182201), (3, 13, 13, 3.3, 0.0, "Constant", 4038556), (1, 31, 31, 0.0, 0.0, "Constant", 13812908), (3, 31, 31, 0.0, 0.0, "Constant", 2567789), (1, 3, 5, 1.5, 0.0, "Constant", 22685729), (3, 3, 5, 1.5, 0.0, "Constant", 6573080), (1, 7, 3, 0.8, 2.5, "Constant", 23613994), (3, 7, 3, 0.8, 2.5, "Constant", 7079722), (1, 0, 0, 1.0, 0.0, "Constant", 23291896), (3, 0, 0, 1.0, 0.0, "Constant", 6912812), (1, 0, 0, 2.2, 0.7, "Constant", 23747227), (3, 0, 0, 2.2, 0.7, "Constant", 7063824), (1, 3, 3, 0.0, 0.0, "Reflect", 25551559), (3, 3, 3, 0.0, 0.0, "Reflect", 8419771), (1, 5, 5, 0.0, 0.0, "Reflect", 25469862), (3, 5, 5, 0.0, 0.0, "Reflect", 8392909), (1, 7, 7, 0.0, 0.0, "Reflect", 25456846), (3, 7, 7, 0.0, 0.0, "Reflect", 8382690), (1, 9, 9, 0.0, 0.0, "Reflect", 25447311), (3, 9, 9, 0.0, 0.0, "Reflect", 8372252), (1, 11, 11, 0.0, 0.0, "Reflect", 25437359), (3, 11, 11, 0.0, 0.0, "Reflect", 8363219), (1, 5, 5, 1.5, 0.0, "Reflect", 25462617), (3, 5, 5, 1.5, 0.0, "Reflect", 8385869), (1, 7, 7, 2.0, 2.0, "Reflect", 25450456), (3, 7, 7, 2.0, 2.0, "Reflect", 8373618), (1, 13, 13, 3.3, 0.0, "Reflect", 25391726), (3, 13, 13, 3.3, 0.0, "Reflect", 8341616), (1, 31, 31, 0.0, 0.0, "Reflect", 25319399), (3, 31, 31, 0.0, 0.0, "Reflect", 8333908), (1, 3, 5, 1.5, 0.0, "Reflect", 25469363), (3, 3, 5, 1.5, 0.0, "Reflect", 8384445), (1, 7, 3, 0.8, 2.5, "Reflect", 25481024), (3, 7, 3, 0.8, 2.5, "Reflect", 8395862), (1, 0, 0, 1.0, 0.0, "Reflect", 25465030), (3, 0, 0, 1.0, 0.0, "Reflect", 8392582), (1, 0, 0, 2.2, 0.7, "Reflect", 25472000), (3, 0, 0, 2.2, 0.7, "Reflect", 8399519)];
}
// ---------------------------------------------------------------------------------------
// imgproc_threshold.py (#235): threshold on rows of 80 elements, as [returned thresh,
// sum((i + 1) * (v - type min)) mod 2^32], plus two full outputs.
// ---------------------------------------------------------------------------------------

mod ocv_threshold {
    use purecv::imgproc::ThresholdTypes::{self, *};

    /// `fixed`: (depth, type, thresh, maxval, returned thresh, checksum).
    #[rustfmt::skip]
    pub const FIXED: &[(&str, ThresholdTypes, f64, f64, f64, u32)] = &[("u8", THRESH_BINARY, 127.5, 200.0, 127.0, 5274600), ("u8", THRESH_BINARY_INV, 127.5, 200.0, 127.0, 4997400), ("u8", THRESH_TRUNC, 127.5, 200.0, 127.0, 4845737), ("u8", THRESH_TOZERO, 127.5, 200.0, 127.0, 5057890), ("u8", THRESH_TOZERO_INV, 127.5, 200.0, 127.0, 1496366), ("u8", THRESH_BINARY, -1.0, 200.0, -1.0, 10272000), ("u8", THRESH_BINARY_INV, -1.0, 200.0, -1.0, 0), ("u8", THRESH_TRUNC, -1.0, 200.0, -1.0, 0), ("u8", THRESH_TOZERO, -1.0, 200.0, -1.0, 6554256), ("u8", THRESH_TOZERO_INV, -1.0, 200.0, -1.0, 0), ("u8", THRESH_BINARY, -0.5, 254.6, -1.0, 13096800), ("u8", THRESH_BINARY_INV, -0.5, 254.6, -1.0, 0), ("u8", THRESH_TRUNC, -0.5, 254.6, -1.0, 0), ("u8", THRESH_TOZERO, -0.5, 254.6, -1.0, 6554256), ("u8", THRESH_TOZERO_INV, -0.5, 254.6, -1.0, 0), ("u8", THRESH_BINARY, 254.9, 1.5, 254.0, 258), ("u8", THRESH_BINARY_INV, 254.9, 1.5, 254.0, 102462), ("u8", THRESH_TRUNC, 254.9, 1.5, 254.0, 6554127), ("u8", THRESH_TOZERO, 254.9, 1.5, 254.0, 32895), ("u8", THRESH_TOZERO_INV, 254.9, 1.5, 254.0, 6521361), ("u8", THRESH_BINARY, 255.0, 300.0, 255.0, 0), ("u8", THRESH_BINARY_INV, 255.0, 300.0, 255.0, 13096800), ("u8", THRESH_TRUNC, 255.0, 300.0, 255.0, 6554256), ("u8", THRESH_TOZERO, 255.0, 300.0, 255.0, 0), ("u8", THRESH_TOZERO_INV, 255.0, 300.0, 255.0, 6554256), ("u8", THRESH_BINARY, 0.0, 2.5, 0.0, 102390), ("u8", THRESH_BINARY_INV, 0.0, 2.5, 0.0, 330), ("u8", THRESH_TRUNC, 0.0, 2.5, 0.0, 0), ("u8", THRESH_TOZERO, 0.0, 2.5, 0.0, 6554256), ("u8", THRESH_TOZERO_INV, 0.0, 2.5, 0.0, 0), ("u8", THRESH_BINARY, 100.7, 3.5, 100.0, 125088), ("u8", THRESH_BINARY_INV, 100.7, 3.5, 100.0, 80352), ("u8", THRESH_TRUNC, 100.7, 3.5, 100.0, 4055129), ("u8", THRESH_TOZERO, 100.7, 3.5, 100.0, 5626327), ("u8", THRESH_TOZERO_INV, 100.7, 3.5, 100.0, 927929), ("u8", THRESH_BINARY, 300.0, -7.0, 300.0, 0), ("u8", THRESH_BINARY_INV, 300.0, -7.0, 300.0, 0), ("u8", THRESH_TRUNC, 300.0, -7.0, 300.0, 6554256), ("u8", THRESH_TOZERO, 300.0, -7.0, 300.0, 0), ("u8", THRESH_TOZERO_INV, 300.0, -7.0, 300.0, 6554256), ("i16", THRESH_BINARY, 20.5, 90.6, 20.0, 1685378437), ("i16", THRESH_BINARY_INV, 20.5, 90.6, 20.0, 1685224283), ("i16", THRESH_TRUNC, 20.5, 90.6, 20.0, 1473721636), ("i16", THRESH_TOZERO, 20.5, 90.6, 20.0, 1903368376), ("i16", THRESH_TOZERO_INV, 20.5, 90.6, 20.0, 1473191096), ("i16", THRESH_BINARY, -40000.0, 5.5, -40000.0, 1683272640), ("i16", THRESH_BINARY_INV, -40000.0, 5.5, -40000.0, 1682964480), ("i16", THRESH_TRUNC, -40000.0, 5.5, -40000.0, 1682964480), ("i16", THRESH_TOZERO, -40000.0, 5.5, -40000.0, 1693594992), ("i16", THRESH_TOZERO_INV, -40000.0, 5.5, -40000.0, 1682964480), ("i16", THRESH_BINARY, 32767.0, 100.0, 32767.0, 1682964480), ("i16", THRESH_BINARY_INV, 32767.0, 100.0, 32767.0, 1688100480), ("i16", THRESH_TRUNC, 32767.0, 100.0, 32767.0, 1693594992), ("i16", THRESH_TOZERO, 32767.0, 100.0, 32767.0, 1682964480), ("i16", THRESH_TOZERO_INV, 32767.0, 100.0, 32767.0, 1693594992), ("i16", THRESH_BINARY, 1000.2, 40000.0, 1000.0, 2514558173), ("i16", THRESH_BINARY_INV, 1000.2, 40000.0, 1000.0, 2534283907), ("i16", THRESH_TRUNC, 1000.2, 40000.0, 1000.0, 1499265812), ("i16", THRESH_TOZERO, 1000.2, 40000.0, 1000.0, 1902672660), ("i16", THRESH_TOZERO_INV, 1000.2, 40000.0, 1000.0, 1473886812), ("u16", THRESH_BINARY, 30000.5, 1000.5, 30000.0, 29013000), ("u16", THRESH_BINARY_INV, 30000.5, 1000.5, 30000.0, 22347000), ("u16", THRESH_TRUNC, 30000.5, 1000.5, 30000.0, 1172509177), ("u16", THRESH_TOZERO, 30000.5, 1000.5, 30000.0, 1382324615), ("u16", THRESH_TOZERO_INV, 30000.5, 1000.5, 30000.0, 302119177), ("u16", THRESH_BINARY, -3.0, 7.0, -3.0, 359520), ("u16", THRESH_BINARY_INV, -3.0, 7.0, -3.0, 0), ("u16", THRESH_TRUNC, -3.0, 7.0, -3.0, 0), ("u16", THRESH_TOZERO, -3.0, 7.0, -3.0, 1684443792), ("u16", THRESH_TOZERO_INV, -3.0, 7.0, -3.0, 0), ("u16", THRESH_BINARY, 65535.0, 70000.0, 65535.0, 0), ("u16", THRESH_BINARY_INV, 65535.0, 70000.0, 65535.0, 3365877600), ("u16", THRESH_TRUNC, 65535.0, 70000.0, 65535.0, 1684443792), ("u16", THRESH_TOZERO, 65535.0, 70000.0, 65535.0, 0), ("u16", THRESH_TOZERO_INV, 65535.0, 70000.0, 65535.0, 1684443792)];
    /// `auto`: (image, method, type, maxval, returned thresh, checksum).
    #[rustfmt::skip]
    pub const AUTO: &[(&str, &str, ThresholdTypes, f64, f64, u32)] = &[("u8", "otsu", THRESH_BINARY, 255.0, 123.0, 6980370), ("skew", "otsu", THRESH_BINARY, 200.0, 117.0, 8214400), ("u16", "otsu", THRESH_BINARY, 60000.0, 31611.0, 1642440000), ("u8", "triangle", THRESH_BINARY, 255.0, 151.0, 5569965), ("skew", "triangle", THRESH_BINARY, 200.0, 198.0, 8214400), ("u8", "otsu", THRESH_BINARY_INV, 255.0, 123.0, 6116430), ("skew", "otsu", THRESH_BINARY_INV, 200.0, 117.0, 2057600), ("u16", "otsu", THRESH_BINARY_INV, 60000.0, 31611.0, 1439160000), ("u8", "triangle", THRESH_BINARY_INV, 255.0, 151.0, 7526835), ("skew", "triangle", THRESH_BINARY_INV, 200.0, 198.0, 2057600), ("u8", "otsu", THRESH_TRUNC, 255.0, 123.0, 4737772), ("skew", "otsu", THRESH_TRUNC, 200.0, 117.0, 5436736), ("u16", "otsu", THRESH_TRUNC, 60000.0, 31611.0, 1217607404), ("u8", "triangle", THRESH_TRUNC, 255.0, 151.0, 5433058), ("skew", "triangle", THRESH_TRUNC, 200.0, 198.0, 8763568), ("u8", "otsu", THRESH_TOZERO, 255.0, 123.0, 5183486), ("skew", "otsu", THRESH_TOZERO, 200.0, 117.0, 9030256), ("u16", "otsu", THRESH_TOZERO, 60000.0, 31611.0, 1332155902), ("u8", "triangle", THRESH_TOZERO, 255.0, 151.0, 4419491), ("skew", "triangle", THRESH_TOZERO, 200.0, 198.0, 9030256), ("u8", "otsu", THRESH_TOZERO_INV, 255.0, 123.0, 1370770), ("skew", "otsu", THRESH_TOZERO_INV, 200.0, 117.0, 631312), ("u16", "otsu", THRESH_TOZERO_INV, 60000.0, 31611.0, 352287890), ("u8", "triangle", THRESH_TOZERO_INV, 255.0, 151.0, 2134765), ("skew", "triangle", THRESH_TOZERO_INV, 200.0, 198.0, 631312)];
    /// `full_u8_binary_t-1_m200`: returned thresh -1.0.
    #[rustfmt::skip]
    pub const FULL_U8_BINARY_T_1_M200: [u8; 320] = [200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200];
    pub const FULL_U8_BINARY_T_1_M200_RET: f64 = -1.0;
    /// `full_skew_triangle_binary`: returned thresh 198.0.
    #[rustfmt::skip]
    pub const FULL_SKEW_TRIANGLE_BINARY: [u8; 320] = [0, 255, 255, 255, 255, 0, 255, 255, 255, 255, 0, 255, 255, 255, 255, 0, 255, 255, 255, 255, 0, 255, 255, 255, 255, 0, 255, 255, 255, 255, 0, 255, 255, 255, 255, 0, 255, 255, 255, 255, 0, 255, 255, 255, 255, 0, 255, 255, 255, 255, 0, 255, 255, 255, 255, 0, 255, 255, 255, 255, 0, 255, 255, 255, 255, 0, 255, 255, 255, 255, 0, 255, 255, 255, 255, 0, 255, 255, 255, 255, 255, 255, 255, 255, 0, 255, 255, 255, 255, 0, 255, 255, 255, 255, 0, 255, 255, 255, 255, 0, 255, 255, 255, 255, 0, 255, 255, 255, 255, 0, 255, 255, 255, 255, 0, 255, 255, 255, 255, 0, 255, 255, 255, 255, 0, 255, 255, 255, 255, 0, 255, 255, 255, 255, 0, 255, 255, 255, 255, 0, 255, 255, 255, 255, 0, 255, 255, 255, 255, 0, 255, 255, 255, 255, 0, 255, 255, 255, 255, 0, 255, 255, 255, 0, 255, 255, 255, 255, 0, 255, 255, 255, 255, 0, 255, 255, 255, 255, 0, 255, 255, 255, 255, 0, 255, 255, 255, 255, 0, 255, 255, 255, 255, 0, 255, 255, 255, 255, 0, 255, 255, 255, 255, 0, 255, 255, 255, 255, 0, 255, 255, 255, 255, 0, 255, 255, 255, 255, 0, 255, 255, 255, 255, 0, 255, 255, 255, 255, 0, 255, 255, 255, 255, 0, 255, 255, 255, 255, 0, 255, 255, 255, 0, 255, 255, 255, 255, 0, 255, 255, 255, 255, 0, 255, 255, 255, 255, 0, 255, 255, 255, 255, 0, 255, 255, 255, 255, 0, 255, 255, 255, 255, 0, 255, 255, 255, 255, 0, 255, 255, 255, 255, 0, 255, 255, 255, 255, 0, 255, 255, 255, 255, 0, 255, 255, 255, 255, 0, 255, 255, 255, 255, 0, 255, 255, 255, 255, 0, 255, 255, 255, 255, 0, 255, 255, 255, 255, 0, 255, 255];
    pub const FULL_SKEW_TRIANGLE_BINARY_RET: f64 = 198.0;
}

// ---------------------------------------------------------------------------------------
// imgproc_morph_kernels.py (#233): MORPH_ELLIPSE for every size 1x1..15x15 as '0'/'1'
// strings, and erode/dilate with an empty kernel for 1-3 iterations and three borders.
// ---------------------------------------------------------------------------------------

mod ocv_morph_kernels {
    /// `ellipse`: (width, height, row-major elements).
    #[rustfmt::skip]
    pub const ELLIPSE: &[(usize, usize, &str)] = &[(1, 1, "1"), (2, 1, "01"), (3, 1, "010"), (4, 1, "0010"), (5, 1, "00100"), (6, 1, "000100"), (7, 1, "0001000"), (8, 1, "00001000"), (9, 1, "000010000"), (10, 1, "0000010000"), (11, 1, "00000100000"), (12, 1, "000000100000"), (13, 1, "0000001000000"), (14, 1, "00000001000000"), (15, 1, "000000010000000"), (1, 2, "11"), (2, 2, "0111"), (3, 2, "010111"), (4, 2, "00101111"), (5, 2, "0010011111"), (6, 2, "000100111111"), (7, 2, "00010001111111"), (8, 2, "0000100011111111"), (9, 2, "000010000111111111"), (10, 2, "00000100001111111111"), (11, 2, "0000010000011111111111"), (12, 2, "000000100000111111111111"), (13, 2, "00000010000001111111111111"), (14, 2, "0000000100000011111111111111"), (15, 2, "000000010000000111111111111111"), (1, 3, "111"), (2, 3, "011101"), (3, 3, "010111010"), (4, 3, "001011110010"), (5, 3, "001001111100100"), (6, 3, "000100111111000100"), (7, 3, "000100011111110001000"), (8, 3, "000010001111111100001000"), (9, 3, "000010000111111111000010000"), (10, 3, "000001000011111111110000010000"), (11, 3, "000001000001111111111100000100000"), (12, 3, "000000100000111111111111000000100000"), (13, 3, "000000100000011111111111110000001000000"), (14, 3, "000000010000001111111111111100000001000000"), (15, 3, "000000010000000111111111111111000000010000000"), (1, 4, "1111"), (2, 4, "01111111"), (3, 4, "010111111111"), (4, 4, "0010111111111111"), (5, 4, "00100111111111111111"), (6, 4, "000100111111111111111111"), (7, 4, "0001000111111111111111111111"), (8, 4, "00001000011111111111111101111111"), (9, 4, "000010000011111110111111111011111110"), (10, 4, "0000010000011111111111111111110111111111"), (11, 4, "00000100000011111111101111111111101111111110"), (12, 4, "000000100000011111111111111111111111011111111111"), (13, 4, "0000001000000011111111111011111111111110111111111110"), (14, 4, "00000001000000011111111111111111111111111101111111111111"), (15, 4, "000000010000000011111111111110111111111111111011111111111110"), (1, 5, "11111"), (2, 5, "0111111101"), (3, 5, "010111111111010"), (4, 5, "00101111111111110010"), (5, 5, "0010011111111111111100100"), (6, 5, "000100111111111111111111000100"), (7, 5, "00010001111111111111111111110001000"), (8, 5, "0000100001111111111111110111111100001000"), (9, 5, "000010000011111110111111111011111110000010000"), (10, 5, "00000100000111111111111111111101111111110000010000"), (11, 5, "0000010000001111111110111111111110111111111000000100000"), (12, 5, "000000100000011111111111111111111111011111111111000000100000"), (13, 5, "00000010000000111111111110111111111111101111111111100000001000000"), (14, 5, "0000000100000001111111111111111111111111110111111111111100000001000000"), (15, 5, "000000010000000011111111111110111111111111111011111111111110000000010000000"), (1, 6, "111111"), (2, 6, "011111111111"), (3, 6, "010111111111111111"), (4, 6, "001001111111111111110111"), (5, 6, "001000111011111111111111101110"), (6, 6, "000100011111111111111111111111011111"), (7, 6, "000100001111101111111111111111111110111110"), (8, 6, "000010000111111111111111111111111111111101111111"), (9, 6, "000010000011111110111111111111111111111111111011111110"), (10, 6, "000001000001111111111111111111111111111111111111110111111111"), (11, 6, "000001000000111111111011111111111111111111111111111111101111111110"), (12, 6, "000000100000001111111110111111111111111111111111111111111111001111111110"), (13, 6, "000000100000000111111111001111111111111111111111111111111111111110011111111100"), (14, 6, "000000010000000011111111111011111111111111111111111111111111111111111100111111111110"), (15, 6, "000000010000000001111111111100111111111111111111111111111111111111111111111001111111111100"), (1, 7, "1111111"), (2, 7, "01111111111101"), (3, 7, "010111111111111111010"), (4, 7, "0010011111111111111101110010"), (5, 7, "00100011101111111111111110111000100"), (6, 7, "000100011111111111111111111111011111000100"), (7, 7, "0001000011111011111111111111111111101111100001000"), (8, 7, "00001000011111111111111111111111111111110111111100001000"), (9, 7, "000010000011111110111111111111111111111111111011111110000010000"), (10, 7, "0000010000011111111111111111111111111111111111111101111111110000010000"), (11, 7, "00000100000011111111101111111111111111111111111111111110111111111000000100000"), (12, 7, "000000100000001111111110111111111111111111111111111111111111001111111110000000100000"), (13, 7, "0000001000000001111111110011111111111111111111111111111111111111100111111111000000001000000"), (14, 7, "00000001000000001111111111101111111111111111111111111111111111111111110011111111111000000001000000"), (15, 7, "000000010000000001111111111100111111111111111111111111111111111111111111111001111111111100000000010000000"), (1, 8, "11111111"), (2, 8, "0111111111111111"), (3, 8, "010111111111111111111111"), (4, 8, "00100111111111111111111111110111"), (5, 8, "0010001110111111111111111111111111101110"), (6, 8, "000100011111111111111111111111111111111111011111"), (7, 8, "00010000111110111111111111111111111111111111111110111110"), (8, 8, "0000100001111111011111111111111111111111111111110111111101111111"), (9, 8, "000010000011111110011111110111111111111111111111111111011111110011111110"), (10, 8, "00000100000011111110011111111111111111111111111111111111111101111111110011111110"), (11, 8, "0000010000000111111100011111111101111111111111111111111111111111110111111111000111111100"), (12, 8, "000000100000001111111110011111111111111111111111111111111111111111111111011111111111001111111110"), (13, 8, "00000010000000011111111100011111111111011111111111111111111111111111111111111101111111111100011111111100"), (14, 8, "0000000100000000111111111110011111111111111111111111111111111111111111111111111111110111111111111100111111111110"), (15, 8, "000000010000000001111111111100011111111111110111111111111111111111111111111111111111111111011111111111110001111111111100"), (1, 9, "111111111"), (2, 9, "011111111111111101"), (3, 9, "010111111111111111111111010"), (4, 9, "001001111111111111111111111101110010"), (5, 9, "001000111011111111111111111111111110111000100"), (6, 9, "000100011111111111111111111111111111111111011111000100"), (7, 9, "000100001111101111111111111111111111111111111111101111100001000"), (8, 9, "000010000111111101111111111111111111111111111111011111110111111100001000"), (9, 9, "000010000011111110011111110111111111111111111111111111011111110011111110000010000"), (10, 9, "000001000000111111100111111111111111111111111111111111111111011111111100111111100000010000"), (11, 9, "000001000000011111110001111111110111111111111111111111111111111111011111111100011111110000000100000"), (12, 9, "000000100000001111111110011111111111111111111111111111111111111111111111011111111111001111111110000000100000"), (13, 9, "000000100000000111111111000111111111110111111111111111111111111111111111111111011111111111000111111111000000001000000"), (14, 9, "000000010000000011111111111001111111111111111111111111111111111111111111111111111111011111111111110011111111111000000001000000"), (15, 9, "000000010000000001111111111100011111111111110111111111111111111111111111111111111111111111011111111111110001111111111100000000010000000"), (1, 10, "1111111111"), (2, 10, "01111111111111111111"), (3, 10, "010111111111111111111111111111"), (4, 10, "0010011111111111111111111111111111110111"), (5, 10, "00100011101111111111111111111111111111111111101110"), (6, 10, "000100011111011111111111111111111111111111111111011111011111"), (7, 10, "0001000011111001111101111111111111111111111111111111111101111100111110"), (8, 10, "00001000001111100111111111111111111111111111111111111111111111110111111100111110"), (9, 10, "000010000001111100011111110111111111111111111111111111111111111111111111011111110001111100"), (10, 10, "0000010000001111111001111111111111111111111111111111111111111111111111111111111101111111110011111110"), (11, 10, "00000100000001111111000111111111011111111111111111111111111111111111111111111111111111110111111111000111111100"), (12, 10, "000000100000001111111110011111111111011111111111111111111111111111111111111111111111011111111111011111111111001111111110"), (13, 10, "0000001000000001111111110001111111111100111111111110111111111111111111111111111111111111111011111111111001111111111100011111111100"), (14, 10, "00000001000000000111111111000111111111111101111111111111111111111111111111111111111111111111111111011111111111110111111111111100011111111100"), (15, 10, "000000010000000000111111111000011111111111110011111111111110111111111111111111111111111111111111111111111011111111111110011111111111110000111111111000"), (1, 11, "11111111111"), (2, 11, "0111111111111111111101"), (3, 11, "010111111111111111111111111111010"), (4, 11, "00100111111111111111111111111111111101110010"), (5, 11, "0010001110111111111111111111111111111111111110111000100"), (6, 11, "000100011111011111111111111111111111111111111111011111011111000100"), (7, 11, "00010000111110011111011111111111111111111111111111111111011111001111100001000"), (8, 11, "0000100000111110011111111111111111111111111111111111111111111111011111110011111000001000"), (9, 11, "000010000001111100011111110111111111111111111111111111111111111111111111011111110001111100000010000"), (10, 11, "00000100000011111110011111111111111111111111111111111111111111111111111111111111011111111100111111100000010000"), (11, 11, "0000010000000111111100011111111101111111111111111111111111111111111111111111111111111111011111111100011111110000000100000"), (12, 11, "000000100000001111111110011111111111011111111111111111111111111111111111111111111111011111111111011111111111001111111110000000100000"), (13, 11, "00000010000000011111111100011111111111001111111111101111111111111111111111111111111111111110111111111110011111111111000111111111000000001000000"), (14, 11, "0000000100000000011111111100011111111111110111111111111111111111111111111111111111111111111111111101111111111111011111111111110001111111110000000001000000"), (15, 11, "000000010000000000111111111000011111111111110011111111111110111111111111111111111111111111111111111111111011111111111110011111111111110000111111111000000000010000000"), (1, 12, "111111111111"), (2, 12, "011111111111111111111111"), (3, 12, "010111111111111111111111111111111111"), (4, 12, "001001110111111111111111111111111111111101110111"), (5, 12, "001000111001110111111111111111111111111111111111110111001110"), (6, 12, "000100011111011111111111111111111111111111111111111111111111011111011111"), (7, 12, "000100001111100111110111111111111111111111111111111111111111111111111101111100111110"), (8, 12, "000010000011111001111111011111111111111111111111111111111111111111111111011111110111111100111110"), (9, 12, "000010000001111100011111110011111110111111111111111111111111111111111111111111111011111110011111110001111100"), (10, 12, "000001000000111111100111111111011111111111111111111111111111111111111111111111111111111111011111111101111111110011111110"), (11, 12, "000001000000011111110001111111110011111111101111111111111111111111111111111111111111111111111111111011111111100111111111000111111100"), (12, 12, "000000100000000111111100001111111110011111111111111111111111111111111111111111111111111111111111111111111111011111111111001111111110000111111100"), (13, 12, "000000100000000011111110000011111111100011111111111011111111111111111111111111111111111111111111111111111111111111111011111111111000111111111000001111111000"), (14, 12, "000000010000000001111111110000111111111110011111111111111111111111111111111111111111111111111111111111111111111111111111111111011111111111110011111111111000011111111100"), (15, 12, "000000010000000000111111111000001111111111100011111111111110111111111111111111111111111111111111111111111111111111111111111111111111111011111111111110001111111111100000111111111000"), (1, 13, "1111111111111"), (2, 13, "01111111111111111111111101"), (3, 13, "010111111111111111111111111111111111010"), (4, 13, "0010011101111111111111111111111111111111011101110010"), (5, 13, "00100011100111011111111111111111111111111111111111011100111000100"), (6, 13, "000100011111011111111111111111111111111111111111111111111111011111011111000100"), (7, 13, "0001000011111001111101111111111111111111111111111111111111111111111111011111001111100001000"), (8, 13, "00001000001111100111111101111111111111111111111111111111111111111111111101111111011111110011111000001000"), (9, 13, "000010000001111100011111110011111110111111111111111111111111111111111111111111111011111110011111110001111100000010000"), (10, 13, "0000010000001111111001111111110111111111111111111111111111111111111111111111111111111111110111111111011111111100111111100000010000"), (11, 13, "00000100000001111111000111111111001111111110111111111111111111111111111111111111111111111111111111101111111110011111111100011111110000000100000"), (12, 13, "000000100000000111111100001111111110011111111111111111111111111111111111111111111111111111111111111111111111011111111111001111111110000111111100000000100000"), (13, 13, "0000001000000000111111100000111111111000111111111110111111111111111111111111111111111111111111111111111111111111111110111111111110001111111110000011111110000000001000000"), (14, 13, "00000001000000000111111111000011111111111001111111111111111111111111111111111111111111111111111111111111111111111111111111111101111111111111001111111111100001111111110000000001000000"), (15, 13, "000000010000000000111111111000001111111111100011111111111110111111111111111111111111111111111111111111111111111111111111111111111111111011111111111110001111111111100000111111111000000000010000000"), (1, 14, "11111111111111"), (2, 14, "0111111111111111111111111111"), (3, 14, "010111111111111111111111111111111111111111"), (4, 14, "00100111011111111111111111111111111111111111111101110111"), (5, 14, "0010001110011101111111111111111111111111111111111111111111110111001110"), (6, 14, "000100011111011111011111111111111111111111111111111111111111111111011111011111011111"), (7, 14, "00010000111110011111001111101111111111111111111111111111111111111111111111111011111001111100111110"), (8, 14, "0000100000111110011111110111111111111111111111111111111111111111111111111111111111111111011111110111111100111110"), (9, 14, "000010000001111100011111110011111110111111111111111111111111111111111111111111111111111111111111111011111110011111110001111100"), (10, 14, "00000100000011111110001111111001111111111111111111111111111111111111111111111111111111111111111111111111111111011111111100111111100011111110"), (11, 14, "0000010000000111111100001111111000111111111011111111111111111111111111111111111111111111111111111111111111111111111111111011111111100011111110000111111100"), (12, 14, "000000100000000111111100001111111110011111111111011111111111111111111111111111111111111111111111111111111111111111111111011111111111011111111111001111111110000111111100"), (13, 14, "00000010000000001111111000001111111110001111111111100111111111110111111111111111111111111111111111111111111111111111111111111111110111111111110011111111111000111111111000001111111000"), (14, 14, "0000000100000000011111111100001111111111100111111111111101111111111111111111111111111111111111111111111111111111111111111111111111111111111101111111111111011111111111110011111111111000011111111100"), (15, 14, "000000010000000000111111111000001111111111100011111111111110011111111111110111111111111111111111111111111111111111111111111111111111111111111111111111011111111111110011111111111110001111111111100000111111111000"), (1, 15, "111111111111111"), (2, 15, "011111111111111111111111111101"), (3, 15, "010111111111111111111111111111111111111111010"), (4, 15, "001001110111111111111111111111111111111111111111011101110010"), (5, 15, "001000111001110111111111111111111111111111111111111111111111011100111000100"), (6, 15, "000100011111011111011111111111111111111111111111111111111111111111011111011111011111000100"), (7, 15, "000100001111100111110011111011111111111111111111111111111111111111111111111110111110011111001111100001000"), (8, 15, "000010000011111001111111011111111111111111111111111111111111111111111111111111111111111101111111011111110011111000001000"), (9, 15, "000010000001111100011111110011111110111111111111111111111111111111111111111111111111111111111111111011111110011111110001111100000010000"), (10, 15, "000001000000111111100011111110011111111111111111111111111111111111111111111111111111111111111111111111111111110111111111001111111000111111100000010000"), (11, 15, "000001000000011111110000111111100011111111101111111111111111111111111111111111111111111111111111111111111111111111111111101111111110001111111000011111110000000100000"), (12, 15, "000000100000000111111100001111111110011111111111011111111111111111111111111111111111111111111111111111111111111111111111011111111111011111111111001111111110000111111100000000100000"), (13, 15, "000000100000000011111110000011111111100011111111111001111111111101111111111111111111111111111111111111111111111111111111111111111101111111111100111111111110001111111110000011111110000000001000000"), (14, 15, "000000010000000001111111110000111111111110011111111111110111111111111111111111111111111111111111111111111111111111111111111111111111111111110111111111111101111111111111001111111111100001111111110000000001000000"), (15, 15, "000000010000000000111111111000001111111111100011111111111110011111111111110111111111111111111111111111111111111111111111111111111111111111111111111111011111111111110011111111111110001111111111100000111111111000000000010000000")];
    /// `empty_kernel`: (erode?, iterations, border, output).
    #[rustfmt::skip]
    pub const EMPTY_KERNEL: &[(bool, usize, &str, [u8; 64])] = &[(true, 1, "Constant", [0, 0, 163, 132, 101, 70, 39, 39, 0, 0, 163, 132, 101, 70, 39, 39, 3, 3, 166, 135, 104, 73, 42, 42, 6, 6, 169, 138, 107, 76, 45, 45, 9, 9, 172, 141, 110, 79, 48, 48, 12, 12, 175, 144, 113, 82, 51, 51, 15, 15, 178, 147, 116, 85, 54, 54, 18, 18, 181, 150, 119, 88, 57, 57]), (false, 1, "Constant", [228, 228, 228, 197, 166, 135, 104, 73, 231, 231, 231, 200, 169, 138, 107, 76, 234, 234, 234, 203, 172, 141, 110, 79, 237, 237, 237, 206, 175, 144, 113, 82, 240, 240, 240, 209, 178, 147, 116, 85, 243, 243, 243, 212, 181, 150, 119, 88, 246, 246, 246, 215, 184, 153, 122, 91, 246, 246, 246, 215, 184, 153, 122, 91]), (true, 1, "Replicate", [0, 0, 163, 132, 101, 70, 39, 39, 0, 0, 163, 132, 101, 70, 39, 39, 3, 3, 166, 135, 104, 73, 42, 42, 6, 6, 169, 138, 107, 76, 45, 45, 9, 9, 172, 141, 110, 79, 48, 48, 12, 12, 175, 144, 113, 82, 51, 51, 15, 15, 178, 147, 116, 85, 54, 54, 18, 18, 181, 150, 119, 88, 57, 57]), (false, 1, "Replicate", [228, 228, 228, 197, 166, 135, 104, 73, 231, 231, 231, 200, 169, 138, 107, 76, 234, 234, 234, 203, 172, 141, 110, 79, 237, 237, 237, 206, 175, 144, 113, 82, 240, 240, 240, 209, 178, 147, 116, 85, 243, 243, 243, 212, 181, 150, 119, 88, 246, 246, 246, 215, 184, 153, 122, 91, 246, 246, 246, 215, 184, 153, 122, 91]), (true, 1, "Reflect101", [0, 0, 163, 132, 101, 70, 39, 39, 0, 0, 163, 132, 101, 70, 39, 39, 3, 3, 166, 135, 104, 73, 42, 42, 6, 6, 169, 138, 107, 76, 45, 45, 9, 9, 172, 141, 110, 79, 48, 48, 12, 12, 175, 144, 113, 82, 51, 51, 15, 15, 178, 147, 116, 85, 54, 54, 18, 18, 181, 150, 119, 88, 57, 57]), (false, 1, "Reflect101", [228, 228, 228, 197, 166, 135, 104, 73, 231, 231, 231, 200, 169, 138, 107, 76, 234, 234, 234, 203, 172, 141, 110, 79, 237, 237, 237, 206, 175, 144, 113, 82, 240, 240, 240, 209, 178, 147, 116, 85, 243, 243, 243, 212, 181, 150, 119, 88, 246, 246, 246, 215, 184, 153, 122, 91, 246, 246, 246, 215, 184, 153, 122, 91]), (true, 2, "Constant", [0, 0, 0, 101, 70, 39, 39, 39, 0, 0, 0, 101, 70, 39, 39, 39, 0, 0, 0, 101, 70, 39, 39, 39, 3, 3, 3, 104, 73, 42, 42, 42, 6, 6, 6, 107, 76, 45, 45, 45, 9, 9, 9, 110, 79, 48, 48, 48, 12, 12, 12, 113, 82, 51, 51, 51, 15, 15, 15, 116, 85, 54, 54, 54]), (false, 2, "Constant", [231, 231, 231, 231, 200, 169, 138, 107, 234, 234, 234, 234, 203, 172, 141, 110, 237, 237, 237, 237, 206, 175, 144, 113, 240, 240, 240, 240, 209, 178, 147, 116, 243, 243, 243, 243, 212, 181, 150, 119, 246, 246, 246, 246, 215, 184, 153, 122, 246, 246, 246, 246, 215, 184, 153, 122, 246, 246, 246, 246, 215, 184, 153, 122]), (true, 2, "Replicate", [0, 0, 0, 101, 70, 39, 39, 39, 0, 0, 0, 101, 70, 39, 39, 39, 0, 0, 0, 101, 70, 39, 39, 39, 3, 3, 3, 104, 73, 42, 42, 42, 6, 6, 6, 107, 76, 45, 45, 45, 9, 9, 9, 110, 79, 48, 48, 48, 12, 12, 12, 113, 82, 51, 51, 51, 15, 15, 15, 116, 85, 54, 54, 54]), (false, 2, "Replicate", [231, 231, 231, 231, 200, 169, 138, 107, 234, 234, 234, 234, 203, 172, 141, 110, 237, 237, 237, 237, 206, 175, 144, 113, 240, 240, 240, 240, 209, 178, 147, 116, 243, 243, 243, 243, 212, 181, 150, 119, 246, 246, 246, 246, 215, 184, 153, 122, 246, 246, 246, 246, 215, 184, 153, 122, 246, 246, 246, 246, 215, 184, 153, 122]), (true, 2, "Reflect101", [0, 0, 0, 101, 70, 39, 39, 39, 0, 0, 0, 101, 70, 39, 39, 39, 0, 0, 0, 101, 70, 39, 39, 39, 3, 3, 3, 104, 73, 42, 42, 42, 6, 6, 6, 107, 76, 45, 45, 45, 9, 9, 9, 110, 79, 48, 48, 48, 12, 12, 12, 113, 82, 51, 51, 51, 15, 15, 15, 116, 85, 54, 54, 54]), (false, 2, "Reflect101", [231, 231, 231, 231, 200, 169, 138, 107, 234, 234, 234, 234, 203, 172, 141, 110, 237, 237, 237, 237, 206, 175, 144, 113, 240, 240, 240, 240, 209, 178, 147, 116, 243, 243, 243, 243, 212, 181, 150, 119, 246, 246, 246, 246, 215, 184, 153, 122, 246, 246, 246, 246, 215, 184, 153, 122, 246, 246, 246, 246, 215, 184, 153, 122]), (true, 3, "Constant", [0, 0, 0, 0, 39, 39, 39, 39, 0, 0, 0, 0, 39, 39, 39, 39, 0, 0, 0, 0, 39, 39, 39, 39, 0, 0, 0, 0, 39, 39, 39, 39, 3, 3, 3, 3, 42, 42, 42, 42, 6, 6, 6, 6, 45, 45, 45, 45, 9, 9, 9, 9, 48, 48, 48, 48, 12, 12, 12, 12, 51, 51, 51, 51]), (false, 3, "Constant", [234, 234, 234, 234, 234, 203, 172, 141, 237, 237, 237, 237, 237, 206, 175, 144, 240, 240, 240, 240, 240, 209, 178, 147, 243, 243, 243, 243, 243, 212, 181, 150, 246, 246, 246, 246, 246, 215, 184, 153, 246, 246, 246, 246, 246, 215, 184, 153, 246, 246, 246, 246, 246, 215, 184, 153, 246, 246, 246, 246, 246, 215, 184, 153]), (true, 3, "Replicate", [0, 0, 0, 0, 39, 39, 39, 39, 0, 0, 0, 0, 39, 39, 39, 39, 0, 0, 0, 0, 39, 39, 39, 39, 0, 0, 0, 0, 39, 39, 39, 39, 3, 3, 3, 3, 42, 42, 42, 42, 6, 6, 6, 6, 45, 45, 45, 45, 9, 9, 9, 9, 48, 48, 48, 48, 12, 12, 12, 12, 51, 51, 51, 51]), (false, 3, "Replicate", [234, 234, 234, 234, 234, 203, 172, 141, 237, 237, 237, 237, 237, 206, 175, 144, 240, 240, 240, 240, 240, 209, 178, 147, 243, 243, 243, 243, 243, 212, 181, 150, 246, 246, 246, 246, 246, 215, 184, 153, 246, 246, 246, 246, 246, 215, 184, 153, 246, 246, 246, 246, 246, 215, 184, 153, 246, 246, 246, 246, 246, 215, 184, 153]), (true, 3, "Reflect101", [0, 0, 0, 0, 39, 39, 39, 39, 0, 0, 0, 0, 39, 39, 39, 39, 0, 0, 0, 0, 39, 39, 39, 39, 0, 0, 0, 0, 39, 39, 39, 39, 3, 3, 3, 3, 42, 42, 42, 42, 6, 6, 6, 6, 45, 45, 45, 45, 9, 9, 9, 9, 48, 48, 48, 48, 12, 12, 12, 12, 51, 51, 51, 51]), (false, 3, "Reflect101", [234, 234, 234, 234, 234, 203, 172, 141, 237, 237, 237, 237, 237, 206, 175, 144, 240, 240, 240, 240, 240, 209, 178, 147, 243, 243, 243, 243, 243, 212, 181, 150, 246, 246, 246, 246, 246, 215, 184, 153, 246, 246, 246, 246, 246, 215, 184, 153, 246, 246, 246, 246, 246, 215, 184, 153, 246, 246, 246, 246, 246, 215, 184, 153])];
}

// ---------------------------------------------------------------------------------------
// imgproc_deriv_kernels.py (#232): getDerivKernels for ksize -1..33, dx and dy 0..3, both
// normalize values (None where OpenCV raises), and float Sobel / Laplacian of large
// kernels and ksize 1 on a 12x40 image.
// ---------------------------------------------------------------------------------------

mod ocv_deriv_kernels {
    /// `sweep`: (ksize, dx, dy, normalize, Some((kx, ky)) or None if OpenCV rejects).
    #[allow(clippy::type_complexity)]
    #[rustfmt::skip]
    pub const SWEEP: &[(i32, i32, i32, bool, Option<(&[f64], &[f64])>)] = &[(-1, 0, 0, false, None), (-1, 0, 0, true, None), (-1, 0, 1, false, Some((&[3.0, 10.0, 3.0], &[-1.0, 0.0, 1.0]))), (-1, 0, 1, true, Some((&[0.09375, 0.3125, 0.09375], &[-1.0, 0.0, 1.0]))), (-1, 0, 2, false, None), (-1, 0, 2, true, None), (-1, 0, 3, false, None), (-1, 0, 3, true, None), (-1, 1, 0, false, Some((&[-1.0, 0.0, 1.0], &[3.0, 10.0, 3.0]))), (-1, 1, 0, true, Some((&[-1.0, 0.0, 1.0], &[0.09375, 0.3125, 0.09375]))), (-1, 1, 1, false, None), (-1, 1, 1, true, None), (-1, 1, 2, false, None), (-1, 1, 2, true, None), (-1, 1, 3, false, None), (-1, 1, 3, true, None), (-1, 2, 0, false, None), (-1, 2, 0, true, None), (-1, 2, 1, false, None), (-1, 2, 1, true, None), (-1, 2, 2, false, None), (-1, 2, 2, true, None), (-1, 2, 3, false, None), (-1, 2, 3, true, None), (-1, 3, 0, false, None), (-1, 3, 0, true, None), (-1, 3, 1, false, None), (-1, 3, 1, true, None), (-1, 3, 2, false, None), (-1, 3, 2, true, None), (-1, 3, 3, false, None), (-1, 3, 3, true, None), (0, 0, 0, false, None), (0, 0, 0, true, None), (0, 0, 1, false, Some((&[3.0, 10.0, 3.0], &[-1.0, 0.0, 1.0]))), (0, 0, 1, true, Some((&[0.09375, 0.3125, 0.09375], &[-1.0, 0.0, 1.0]))), (0, 0, 2, false, None), (0, 0, 2, true, None), (0, 0, 3, false, None), (0, 0, 3, true, None), (0, 1, 0, false, Some((&[-1.0, 0.0, 1.0], &[3.0, 10.0, 3.0]))), (0, 1, 0, true, Some((&[-1.0, 0.0, 1.0], &[0.09375, 0.3125, 0.09375]))), (0, 1, 1, false, None), (0, 1, 1, true, None), (0, 1, 2, false, None), (0, 1, 2, true, None), (0, 1, 3, false, None), (0, 1, 3, true, None), (0, 2, 0, false, None), (0, 2, 0, true, None), (0, 2, 1, false, None), (0, 2, 1, true, None), (0, 2, 2, false, None), (0, 2, 2, true, None), (0, 2, 3, false, None), (0, 2, 3, true, None), (0, 3, 0, false, None), (0, 3, 0, true, None), (0, 3, 1, false, None), (0, 3, 1, true, None), (0, 3, 2, false, None), (0, 3, 2, true, None), (0, 3, 3, false, None), (0, 3, 3, true, None), (1, 0, 0, false, None), (1, 0, 0, true, None), (1, 0, 1, false, Some((&[1.0], &[-1.0, 0.0, 1.0]))), (1, 0, 1, true, Some((&[1.0], &[-0.5, 0.0, 0.5]))), (1, 0, 2, false, Some((&[1.0], &[1.0, -2.0, 1.0]))), (1, 0, 2, true, Some((&[1.0], &[1.0, -2.0, 1.0]))), (1, 0, 3, false, None), (1, 0, 3, true, None), (1, 1, 0, false, Some((&[-1.0, 0.0, 1.0], &[1.0]))), (1, 1, 0, true, Some((&[-0.5, 0.0, 0.5], &[1.0]))), (1, 1, 1, false, Some((&[-1.0, 0.0, 1.0], &[-1.0, 0.0, 1.0]))), (1, 1, 1, true, Some((&[-0.5, 0.0, 0.5], &[-0.5, 0.0, 0.5]))), (1, 1, 2, false, Some((&[-1.0, 0.0, 1.0], &[1.0, -2.0, 1.0]))), (1, 1, 2, true, Some((&[-0.5, 0.0, 0.5], &[1.0, -2.0, 1.0]))), (1, 1, 3, false, None), (1, 1, 3, true, None), (1, 2, 0, false, Some((&[1.0, -2.0, 1.0], &[1.0]))), (1, 2, 0, true, Some((&[1.0, -2.0, 1.0], &[1.0]))), (1, 2, 1, false, Some((&[1.0, -2.0, 1.0], &[-1.0, 0.0, 1.0]))), (1, 2, 1, true, Some((&[1.0, -2.0, 1.0], &[-0.5, 0.0, 0.5]))), (1, 2, 2, false, Some((&[1.0, -2.0, 1.0], &[1.0, -2.0, 1.0]))), (1, 2, 2, true, Some((&[1.0, -2.0, 1.0], &[1.0, -2.0, 1.0]))), (1, 2, 3, false, None), (1, 2, 3, true, None), (1, 3, 0, false, None), (1, 3, 0, true, None), (1, 3, 1, false, None), (1, 3, 1, true, None), (1, 3, 2, false, None), (1, 3, 2, true, None), (1, 3, 3, false, None), (1, 3, 3, true, None), (2, 0, 0, false, None), (2, 0, 0, true, None), (2, 0, 1, false, None), (2, 0, 1, true, None), (2, 0, 2, false, None), (2, 0, 2, true, None), (2, 0, 3, false, None), (2, 0, 3, true, None), (2, 1, 0, false, None), (2, 1, 0, true, None), (2, 1, 1, false, None), (2, 1, 1, true, None), (2, 1, 2, false, None), (2, 1, 2, true, None), (2, 1, 3, false, None), (2, 1, 3, true, None), (2, 2, 0, false, None), (2, 2, 0, true, None), (2, 2, 1, false, None), (2, 2, 1, true, None), (2, 2, 2, false, None), (2, 2, 2, true, None), (2, 2, 3, false, None), (2, 2, 3, true, None), (2, 3, 0, false, None), (2, 3, 0, true, None), (2, 3, 1, false, None), (2, 3, 1, true, None), (2, 3, 2, false, None), (2, 3, 2, true, None), (2, 3, 3, false, None), (2, 3, 3, true, None), (3, 0, 0, false, None), (3, 0, 0, true, None), (3, 0, 1, false, Some((&[1.0, 2.0, 1.0], &[-1.0, 0.0, 1.0]))), (3, 0, 1, true, Some((&[0.25, 0.5, 0.25], &[-0.5, 0.0, 0.5]))), (3, 0, 2, false, Some((&[1.0, 2.0, 1.0], &[1.0, -2.0, 1.0]))), (3, 0, 2, true, Some((&[0.25, 0.5, 0.25], &[1.0, -2.0, 1.0]))), (3, 0, 3, false, None), (3, 0, 3, true, None), (3, 1, 0, false, Some((&[-1.0, 0.0, 1.0], &[1.0, 2.0, 1.0]))), (3, 1, 0, true, Some((&[-0.5, 0.0, 0.5], &[0.25, 0.5, 0.25]))), (3, 1, 1, false, Some((&[-1.0, 0.0, 1.0], &[-1.0, 0.0, 1.0]))), (3, 1, 1, true, Some((&[-0.5, 0.0, 0.5], &[-0.5, 0.0, 0.5]))), (3, 1, 2, false, Some((&[-1.0, 0.0, 1.0], &[1.0, -2.0, 1.0]))), (3, 1, 2, true, Some((&[-0.5, 0.0, 0.5], &[1.0, -2.0, 1.0]))), (3, 1, 3, false, None), (3, 1, 3, true, None), (3, 2, 0, false, Some((&[1.0, -2.0, 1.0], &[1.0, 2.0, 1.0]))), (3, 2, 0, true, Some((&[1.0, -2.0, 1.0], &[0.25, 0.5, 0.25]))), (3, 2, 1, false, Some((&[1.0, -2.0, 1.0], &[-1.0, 0.0, 1.0]))), (3, 2, 1, true, Some((&[1.0, -2.0, 1.0], &[-0.5, 0.0, 0.5]))), (3, 2, 2, false, Some((&[1.0, -2.0, 1.0], &[1.0, -2.0, 1.0]))), (3, 2, 2, true, Some((&[1.0, -2.0, 1.0], &[1.0, -2.0, 1.0]))), (3, 2, 3, false, None), (3, 2, 3, true, None), (3, 3, 0, false, None), (3, 3, 0, true, None), (3, 3, 1, false, None), (3, 3, 1, true, None), (3, 3, 2, false, None), (3, 3, 2, true, None), (3, 3, 3, false, None), (3, 3, 3, true, None), (5, 0, 0, false, None), (5, 0, 0, true, None), (5, 0, 1, false, Some((&[1.0, 4.0, 6.0, 4.0, 1.0], &[-1.0, -2.0, 0.0, 2.0, 1.0]))), (5, 0, 1, true, Some((&[0.0625, 0.25, 0.375, 0.25, 0.0625], &[-0.125, -0.25, 0.0, 0.25, 0.125]))), (5, 0, 2, false, Some((&[1.0, 4.0, 6.0, 4.0, 1.0], &[1.0, 0.0, -2.0, 0.0, 1.0]))), (5, 0, 2, true, Some((&[0.0625, 0.25, 0.375, 0.25, 0.0625], &[0.25, 0.0, -0.5, 0.0, 0.25]))), (5, 0, 3, false, Some((&[1.0, 4.0, 6.0, 4.0, 1.0], &[-1.0, 2.0, 0.0, -2.0, 1.0]))), (5, 0, 3, true, Some((&[0.0625, 0.25, 0.375, 0.25, 0.0625], &[-0.5, 1.0, 0.0, -1.0, 0.5]))), (5, 1, 0, false, Some((&[-1.0, -2.0, 0.0, 2.0, 1.0], &[1.0, 4.0, 6.0, 4.0, 1.0]))), (5, 1, 0, true, Some((&[-0.125, -0.25, 0.0, 0.25, 0.125], &[0.0625, 0.25, 0.375, 0.25, 0.0625]))), (5, 1, 1, false, Some((&[-1.0, -2.0, 0.0, 2.0, 1.0], &[-1.0, -2.0, 0.0, 2.0, 1.0]))), (5, 1, 1, true, Some((&[-0.125, -0.25, 0.0, 0.25, 0.125], &[-0.125, -0.25, 0.0, 0.25, 0.125]))), (5, 1, 2, false, Some((&[-1.0, -2.0, 0.0, 2.0, 1.0], &[1.0, 0.0, -2.0, 0.0, 1.0]))), (5, 1, 2, true, Some((&[-0.125, -0.25, 0.0, 0.25, 0.125], &[0.25, 0.0, -0.5, 0.0, 0.25]))), (5, 1, 3, false, Some((&[-1.0, -2.0, 0.0, 2.0, 1.0], &[-1.0, 2.0, 0.0, -2.0, 1.0]))), (5, 1, 3, true, Some((&[-0.125, -0.25, 0.0, 0.25, 0.125], &[-0.5, 1.0, 0.0, -1.0, 0.5]))), (5, 2, 0, false, Some((&[1.0, 0.0, -2.0, 0.0, 1.0], &[1.0, 4.0, 6.0, 4.0, 1.0]))), (5, 2, 0, true, Some((&[0.25, 0.0, -0.5, 0.0, 0.25], &[0.0625, 0.25, 0.375, 0.25, 0.0625]))), (5, 2, 1, false, Some((&[1.0, 0.0, -2.0, 0.0, 1.0], &[-1.0, -2.0, 0.0, 2.0, 1.0]))), (5, 2, 1, true, Some((&[0.25, 0.0, -0.5, 0.0, 0.25], &[-0.125, -0.25, 0.0, 0.25, 0.125]))), (5, 2, 2, false, Some((&[1.0, 0.0, -2.0, 0.0, 1.0], &[1.0, 0.0, -2.0, 0.0, 1.0]))), (5, 2, 2, true, Some((&[0.25, 0.0, -0.5, 0.0, 0.25], &[0.25, 0.0, -0.5, 0.0, 0.25]))), (5, 2, 3, false, Some((&[1.0, 0.0, -2.0, 0.0, 1.0], &[-1.0, 2.0, 0.0, -2.0, 1.0]))), (5, 2, 3, true, Some((&[0.25, 0.0, -0.5, 0.0, 0.25], &[-0.5, 1.0, 0.0, -1.0, 0.5]))), (5, 3, 0, false, Some((&[-1.0, 2.0, 0.0, -2.0, 1.0], &[1.0, 4.0, 6.0, 4.0, 1.0]))), (5, 3, 0, true, Some((&[-0.5, 1.0, 0.0, -1.0, 0.5], &[0.0625, 0.25, 0.375, 0.25, 0.0625]))), (5, 3, 1, false, Some((&[-1.0, 2.0, 0.0, -2.0, 1.0], &[-1.0, -2.0, 0.0, 2.0, 1.0]))), (5, 3, 1, true, Some((&[-0.5, 1.0, 0.0, -1.0, 0.5], &[-0.125, -0.25, 0.0, 0.25, 0.125]))), (5, 3, 2, false, Some((&[-1.0, 2.0, 0.0, -2.0, 1.0], &[1.0, 0.0, -2.0, 0.0, 1.0]))), (5, 3, 2, true, Some((&[-0.5, 1.0, 0.0, -1.0, 0.5], &[0.25, 0.0, -0.5, 0.0, 0.25]))), (5, 3, 3, false, Some((&[-1.0, 2.0, 0.0, -2.0, 1.0], &[-1.0, 2.0, 0.0, -2.0, 1.0]))), (5, 3, 3, true, Some((&[-0.5, 1.0, 0.0, -1.0, 0.5], &[-0.5, 1.0, 0.0, -1.0, 0.5]))), (7, 0, 0, false, None), (7, 0, 0, true, None), (7, 0, 1, false, Some((&[1.0, 6.0, 15.0, 20.0, 15.0, 6.0, 1.0], &[-1.0, -4.0, -5.0, 0.0, 5.0, 4.0, 1.0]))), (7, 0, 1, true, Some((&[0.015625, 0.09375, 0.234375, 0.3125, 0.234375, 0.09375, 0.015625], &[-0.03125, -0.125, -0.15625, 0.0, 0.15625, 0.125, 0.03125]))), (7, 0, 2, false, Some((&[1.0, 6.0, 15.0, 20.0, 15.0, 6.0, 1.0], &[1.0, 2.0, -1.0, -4.0, -1.0, 2.0, 1.0]))), (7, 0, 2, true, Some((&[0.015625, 0.09375, 0.234375, 0.3125, 0.234375, 0.09375, 0.015625], &[0.0625, 0.125, -0.0625, -0.25, -0.0625, 0.125, 0.0625]))), (7, 0, 3, false, Some((&[1.0, 6.0, 15.0, 20.0, 15.0, 6.0, 1.0], &[-1.0, 0.0, 3.0, 0.0, -3.0, 0.0, 1.0]))), (7, 0, 3, true, Some((&[0.015625, 0.09375, 0.234375, 0.3125, 0.234375, 0.09375, 0.015625], &[-0.125, 0.0, 0.375, 0.0, -0.375, 0.0, 0.125]))), (7, 1, 0, false, Some((&[-1.0, -4.0, -5.0, 0.0, 5.0, 4.0, 1.0], &[1.0, 6.0, 15.0, 20.0, 15.0, 6.0, 1.0]))), (7, 1, 0, true, Some((&[-0.03125, -0.125, -0.15625, 0.0, 0.15625, 0.125, 0.03125], &[0.015625, 0.09375, 0.234375, 0.3125, 0.234375, 0.09375, 0.015625]))), (7, 1, 1, false, Some((&[-1.0, -4.0, -5.0, 0.0, 5.0, 4.0, 1.0], &[-1.0, -4.0, -5.0, 0.0, 5.0, 4.0, 1.0]))), (7, 1, 1, true, Some((&[-0.03125, -0.125, -0.15625, 0.0, 0.15625, 0.125, 0.03125], &[-0.03125, -0.125, -0.15625, 0.0, 0.15625, 0.125, 0.03125]))), (7, 1, 2, false, Some((&[-1.0, -4.0, -5.0, 0.0, 5.0, 4.0, 1.0], &[1.0, 2.0, -1.0, -4.0, -1.0, 2.0, 1.0]))), (7, 1, 2, true, Some((&[-0.03125, -0.125, -0.15625, 0.0, 0.15625, 0.125, 0.03125], &[0.0625, 0.125, -0.0625, -0.25, -0.0625, 0.125, 0.0625]))), (7, 1, 3, false, Some((&[-1.0, -4.0, -5.0, 0.0, 5.0, 4.0, 1.0], &[-1.0, 0.0, 3.0, 0.0, -3.0, 0.0, 1.0]))), (7, 1, 3, true, Some((&[-0.03125, -0.125, -0.15625, 0.0, 0.15625, 0.125, 0.03125], &[-0.125, 0.0, 0.375, 0.0, -0.375, 0.0, 0.125]))), (7, 2, 0, false, Some((&[1.0, 2.0, -1.0, -4.0, -1.0, 2.0, 1.0], &[1.0, 6.0, 15.0, 20.0, 15.0, 6.0, 1.0]))), (7, 2, 0, true, Some((&[0.0625, 0.125, -0.0625, -0.25, -0.0625, 0.125, 0.0625], &[0.015625, 0.09375, 0.234375, 0.3125, 0.234375, 0.09375, 0.015625]))), (7, 2, 1, false, Some((&[1.0, 2.0, -1.0, -4.0, -1.0, 2.0, 1.0], &[-1.0, -4.0, -5.0, 0.0, 5.0, 4.0, 1.0]))), (7, 2, 1, true, Some((&[0.0625, 0.125, -0.0625, -0.25, -0.0625, 0.125, 0.0625], &[-0.03125, -0.125, -0.15625, 0.0, 0.15625, 0.125, 0.03125]))), (7, 2, 2, false, Some((&[1.0, 2.0, -1.0, -4.0, -1.0, 2.0, 1.0], &[1.0, 2.0, -1.0, -4.0, -1.0, 2.0, 1.0]))), (7, 2, 2, true, Some((&[0.0625, 0.125, -0.0625, -0.25, -0.0625, 0.125, 0.0625], &[0.0625, 0.125, -0.0625, -0.25, -0.0625, 0.125, 0.0625]))), (7, 2, 3, false, Some((&[1.0, 2.0, -1.0, -4.0, -1.0, 2.0, 1.0], &[-1.0, 0.0, 3.0, 0.0, -3.0, 0.0, 1.0]))), (7, 2, 3, true, Some((&[0.0625, 0.125, -0.0625, -0.25, -0.0625, 0.125, 0.0625], &[-0.125, 0.0, 0.375, 0.0, -0.375, 0.0, 0.125]))), (7, 3, 0, false, Some((&[-1.0, 0.0, 3.0, 0.0, -3.0, 0.0, 1.0], &[1.0, 6.0, 15.0, 20.0, 15.0, 6.0, 1.0]))), (7, 3, 0, true, Some((&[-0.125, 0.0, 0.375, 0.0, -0.375, 0.0, 0.125], &[0.015625, 0.09375, 0.234375, 0.3125, 0.234375, 0.09375, 0.015625]))), (7, 3, 1, false, Some((&[-1.0, 0.0, 3.0, 0.0, -3.0, 0.0, 1.0], &[-1.0, -4.0, -5.0, 0.0, 5.0, 4.0, 1.0]))), (7, 3, 1, true, Some((&[-0.125, 0.0, 0.375, 0.0, -0.375, 0.0, 0.125], &[-0.03125, -0.125, -0.15625, 0.0, 0.15625, 0.125, 0.03125]))), (7, 3, 2, false, Some((&[-1.0, 0.0, 3.0, 0.0, -3.0, 0.0, 1.0], &[1.0, 2.0, -1.0, -4.0, -1.0, 2.0, 1.0]))), (7, 3, 2, true, Some((&[-0.125, 0.0, 0.375, 0.0, -0.375, 0.0, 0.125], &[0.0625, 0.125, -0.0625, -0.25, -0.0625, 0.125, 0.0625]))), (7, 3, 3, false, Some((&[-1.0, 0.0, 3.0, 0.0, -3.0, 0.0, 1.0], &[-1.0, 0.0, 3.0, 0.0, -3.0, 0.0, 1.0]))), (7, 3, 3, true, Some((&[-0.125, 0.0, 0.375, 0.0, -0.375, 0.0, 0.125], &[-0.125, 0.0, 0.375, 0.0, -0.375, 0.0, 0.125]))), (9, 0, 0, false, None), (9, 0, 0, true, None), (9, 0, 1, false, Some((&[1.0, 8.0, 28.0, 56.0, 70.0, 56.0, 28.0, 8.0, 1.0], &[-1.0, -6.0, -14.0, -14.0, 0.0, 14.0, 14.0, 6.0, 1.0]))), (9, 0, 1, true, Some((&[0.00390625, 0.03125, 0.109375, 0.21875, 0.2734375, 0.21875, 0.109375, 0.03125, 0.00390625], &[-0.0078125, -0.046875, -0.109375, -0.109375, 0.0, 0.109375, 0.109375, 0.046875, 0.0078125]))), (9, 0, 2, false, Some((&[1.0, 8.0, 28.0, 56.0, 70.0, 56.0, 28.0, 8.0, 1.0], &[1.0, 4.0, 4.0, -4.0, -10.0, -4.0, 4.0, 4.0, 1.0]))), (9, 0, 2, true, Some((&[0.00390625, 0.03125, 0.109375, 0.21875, 0.2734375, 0.21875, 0.109375, 0.03125, 0.00390625], &[0.015625, 0.0625, 0.0625, -0.0625, -0.15625, -0.0625, 0.0625, 0.0625, 0.015625]))), (9, 0, 3, false, Some((&[1.0, 8.0, 28.0, 56.0, 70.0, 56.0, 28.0, 8.0, 1.0], &[-1.0, -2.0, 2.0, 6.0, 0.0, -6.0, -2.0, 2.0, 1.0]))), (9, 0, 3, true, Some((&[0.00390625, 0.03125, 0.109375, 0.21875, 0.2734375, 0.21875, 0.109375, 0.03125, 0.00390625], &[-0.03125, -0.0625, 0.0625, 0.1875, 0.0, -0.1875, -0.0625, 0.0625, 0.03125]))), (9, 1, 0, false, Some((&[-1.0, -6.0, -14.0, -14.0, 0.0, 14.0, 14.0, 6.0, 1.0], &[1.0, 8.0, 28.0, 56.0, 70.0, 56.0, 28.0, 8.0, 1.0]))), (9, 1, 0, true, Some((&[-0.0078125, -0.046875, -0.109375, -0.109375, 0.0, 0.109375, 0.109375, 0.046875, 0.0078125], &[0.00390625, 0.03125, 0.109375, 0.21875, 0.2734375, 0.21875, 0.109375, 0.03125, 0.00390625]))), (9, 1, 1, false, Some((&[-1.0, -6.0, -14.0, -14.0, 0.0, 14.0, 14.0, 6.0, 1.0], &[-1.0, -6.0, -14.0, -14.0, 0.0, 14.0, 14.0, 6.0, 1.0]))), (9, 1, 1, true, Some((&[-0.0078125, -0.046875, -0.109375, -0.109375, 0.0, 0.109375, 0.109375, 0.046875, 0.0078125], &[-0.0078125, -0.046875, -0.109375, -0.109375, 0.0, 0.109375, 0.109375, 0.046875, 0.0078125]))), (9, 1, 2, false, Some((&[-1.0, -6.0, -14.0, -14.0, 0.0, 14.0, 14.0, 6.0, 1.0], &[1.0, 4.0, 4.0, -4.0, -10.0, -4.0, 4.0, 4.0, 1.0]))), (9, 1, 2, true, Some((&[-0.0078125, -0.046875, -0.109375, -0.109375, 0.0, 0.109375, 0.109375, 0.046875, 0.0078125], &[0.015625, 0.0625, 0.0625, -0.0625, -0.15625, -0.0625, 0.0625, 0.0625, 0.015625]))), (9, 1, 3, false, Some((&[-1.0, -6.0, -14.0, -14.0, 0.0, 14.0, 14.0, 6.0, 1.0], &[-1.0, -2.0, 2.0, 6.0, 0.0, -6.0, -2.0, 2.0, 1.0]))), (9, 1, 3, true, Some((&[-0.0078125, -0.046875, -0.109375, -0.109375, 0.0, 0.109375, 0.109375, 0.046875, 0.0078125], &[-0.03125, -0.0625, 0.0625, 0.1875, 0.0, -0.1875, -0.0625, 0.0625, 0.03125]))), (9, 2, 0, false, Some((&[1.0, 4.0, 4.0, -4.0, -10.0, -4.0, 4.0, 4.0, 1.0], &[1.0, 8.0, 28.0, 56.0, 70.0, 56.0, 28.0, 8.0, 1.0]))), (9, 2, 0, true, Some((&[0.015625, 0.0625, 0.0625, -0.0625, -0.15625, -0.0625, 0.0625, 0.0625, 0.015625], &[0.00390625, 0.03125, 0.109375, 0.21875, 0.2734375, 0.21875, 0.109375, 0.03125, 0.00390625]))), (9, 2, 1, false, Some((&[1.0, 4.0, 4.0, -4.0, -10.0, -4.0, 4.0, 4.0, 1.0], &[-1.0, -6.0, -14.0, -14.0, 0.0, 14.0, 14.0, 6.0, 1.0]))), (9, 2, 1, true, Some((&[0.015625, 0.0625, 0.0625, -0.0625, -0.15625, -0.0625, 0.0625, 0.0625, 0.015625], &[-0.0078125, -0.046875, -0.109375, -0.109375, 0.0, 0.109375, 0.109375, 0.046875, 0.0078125]))), (9, 2, 2, false, Some((&[1.0, 4.0, 4.0, -4.0, -10.0, -4.0, 4.0, 4.0, 1.0], &[1.0, 4.0, 4.0, -4.0, -10.0, -4.0, 4.0, 4.0, 1.0]))), (9, 2, 2, true, Some((&[0.015625, 0.0625, 0.0625, -0.0625, -0.15625, -0.0625, 0.0625, 0.0625, 0.015625], &[0.015625, 0.0625, 0.0625, -0.0625, -0.15625, -0.0625, 0.0625, 0.0625, 0.015625]))), (9, 2, 3, false, Some((&[1.0, 4.0, 4.0, -4.0, -10.0, -4.0, 4.0, 4.0, 1.0], &[-1.0, -2.0, 2.0, 6.0, 0.0, -6.0, -2.0, 2.0, 1.0]))), (9, 2, 3, true, Some((&[0.015625, 0.0625, 0.0625, -0.0625, -0.15625, -0.0625, 0.0625, 0.0625, 0.015625], &[-0.03125, -0.0625, 0.0625, 0.1875, 0.0, -0.1875, -0.0625, 0.0625, 0.03125]))), (9, 3, 0, false, Some((&[-1.0, -2.0, 2.0, 6.0, 0.0, -6.0, -2.0, 2.0, 1.0], &[1.0, 8.0, 28.0, 56.0, 70.0, 56.0, 28.0, 8.0, 1.0]))), (9, 3, 0, true, Some((&[-0.03125, -0.0625, 0.0625, 0.1875, 0.0, -0.1875, -0.0625, 0.0625, 0.03125], &[0.00390625, 0.03125, 0.109375, 0.21875, 0.2734375, 0.21875, 0.109375, 0.03125, 0.00390625]))), (9, 3, 1, false, Some((&[-1.0, -2.0, 2.0, 6.0, 0.0, -6.0, -2.0, 2.0, 1.0], &[-1.0, -6.0, -14.0, -14.0, 0.0, 14.0, 14.0, 6.0, 1.0]))), (9, 3, 1, true, Some((&[-0.03125, -0.0625, 0.0625, 0.1875, 0.0, -0.1875, -0.0625, 0.0625, 0.03125], &[-0.0078125, -0.046875, -0.109375, -0.109375, 0.0, 0.109375, 0.109375, 0.046875, 0.0078125]))), (9, 3, 2, false, Some((&[-1.0, -2.0, 2.0, 6.0, 0.0, -6.0, -2.0, 2.0, 1.0], &[1.0, 4.0, 4.0, -4.0, -10.0, -4.0, 4.0, 4.0, 1.0]))), (9, 3, 2, true, Some((&[-0.03125, -0.0625, 0.0625, 0.1875, 0.0, -0.1875, -0.0625, 0.0625, 0.03125], &[0.015625, 0.0625, 0.0625, -0.0625, -0.15625, -0.0625, 0.0625, 0.0625, 0.015625]))), (9, 3, 3, false, Some((&[-1.0, -2.0, 2.0, 6.0, 0.0, -6.0, -2.0, 2.0, 1.0], &[-1.0, -2.0, 2.0, 6.0, 0.0, -6.0, -2.0, 2.0, 1.0]))), (9, 3, 3, true, Some((&[-0.03125, -0.0625, 0.0625, 0.1875, 0.0, -0.1875, -0.0625, 0.0625, 0.03125], &[-0.03125, -0.0625, 0.0625, 0.1875, 0.0, -0.1875, -0.0625, 0.0625, 0.03125]))), (15, 0, 0, false, None), (15, 0, 0, true, None), (15, 0, 1, false, Some((&[1.0, 14.0, 91.0, 364.0, 1001.0, 2002.0, 3003.0, 3432.0, 3003.0, 2002.0, 1001.0, 364.0, 91.0, 14.0, 1.0], &[-1.0, -12.0, -65.0, -208.0, -429.0, -572.0, -429.0, 0.0, 429.0, 572.0, 429.0, 208.0, 65.0, 12.0, 1.0]))), (15, 0, 1, true, Some((&[6.103515625e-05, 0.0008544921875, 0.00555419921875, 0.022216796875, 0.06109619140625, 0.1221923828125, 0.18328857421875, 0.20947265625, 0.18328857421875, 0.1221923828125, 0.06109619140625, 0.022216796875, 0.00555419921875, 0.0008544921875, 6.103515625e-05], &[-0.0001220703125, -0.00146484375, -0.0079345703125, -0.025390625, -0.0523681640625, -0.06982421875, -0.0523681640625, 0.0, 0.0523681640625, 0.06982421875, 0.0523681640625, 0.025390625, 0.0079345703125, 0.00146484375, 0.0001220703125]))), (15, 0, 2, false, Some((&[1.0, 14.0, 91.0, 364.0, 1001.0, 2002.0, 3003.0, 3432.0, 3003.0, 2002.0, 1001.0, 364.0, 91.0, 14.0, 1.0], &[1.0, 10.0, 43.0, 100.0, 121.0, 22.0, -165.0, -264.0, -165.0, 22.0, 121.0, 100.0, 43.0, 10.0, 1.0]))), (15, 0, 2, true, Some((&[6.103515625e-05, 0.0008544921875, 0.00555419921875, 0.022216796875, 0.06109619140625, 0.1221923828125, 0.18328857421875, 0.20947265625, 0.18328857421875, 0.1221923828125, 0.06109619140625, 0.022216796875, 0.00555419921875, 0.0008544921875, 6.103515625e-05], &[0.000244140625, 0.00244140625, 0.010498046875, 0.0244140625, 0.029541015625, 0.00537109375, -0.040283203125, -0.064453125, -0.040283203125, 0.00537109375, 0.029541015625, 0.0244140625, 0.010498046875, 0.00244140625, 0.000244140625]))), (15, 0, 3, false, Some((&[1.0, 14.0, 91.0, 364.0, 1001.0, 2002.0, 3003.0, 3432.0, 3003.0, 2002.0, 1001.0, 364.0, 91.0, 14.0, 1.0], &[-1.0, -8.0, -25.0, -32.0, 11.0, 88.0, 99.0, 0.0, -99.0, -88.0, -11.0, 32.0, 25.0, 8.0, 1.0]))), (15, 0, 3, true, Some((&[6.103515625e-05, 0.0008544921875, 0.00555419921875, 0.022216796875, 0.06109619140625, 0.1221923828125, 0.18328857421875, 0.20947265625, 0.18328857421875, 0.1221923828125, 0.06109619140625, 0.022216796875, 0.00555419921875, 0.0008544921875, 6.103515625e-05], &[-0.00048828125, -0.00390625, -0.01220703125, -0.015625, 0.00537109375, 0.04296875, 0.04833984375, 0.0, -0.04833984375, -0.04296875, -0.00537109375, 0.015625, 0.01220703125, 0.00390625, 0.00048828125]))), (15, 1, 0, false, Some((&[-1.0, -12.0, -65.0, -208.0, -429.0, -572.0, -429.0, 0.0, 429.0, 572.0, 429.0, 208.0, 65.0, 12.0, 1.0], &[1.0, 14.0, 91.0, 364.0, 1001.0, 2002.0, 3003.0, 3432.0, 3003.0, 2002.0, 1001.0, 364.0, 91.0, 14.0, 1.0]))), (15, 1, 0, true, Some((&[-0.0001220703125, -0.00146484375, -0.0079345703125, -0.025390625, -0.0523681640625, -0.06982421875, -0.0523681640625, 0.0, 0.0523681640625, 0.06982421875, 0.0523681640625, 0.025390625, 0.0079345703125, 0.00146484375, 0.0001220703125], &[6.103515625e-05, 0.0008544921875, 0.00555419921875, 0.022216796875, 0.06109619140625, 0.1221923828125, 0.18328857421875, 0.20947265625, 0.18328857421875, 0.1221923828125, 0.06109619140625, 0.022216796875, 0.00555419921875, 0.0008544921875, 6.103515625e-05]))), (15, 1, 1, false, Some((&[-1.0, -12.0, -65.0, -208.0, -429.0, -572.0, -429.0, 0.0, 429.0, 572.0, 429.0, 208.0, 65.0, 12.0, 1.0], &[-1.0, -12.0, -65.0, -208.0, -429.0, -572.0, -429.0, 0.0, 429.0, 572.0, 429.0, 208.0, 65.0, 12.0, 1.0]))), (15, 1, 1, true, Some((&[-0.0001220703125, -0.00146484375, -0.0079345703125, -0.025390625, -0.0523681640625, -0.06982421875, -0.0523681640625, 0.0, 0.0523681640625, 0.06982421875, 0.0523681640625, 0.025390625, 0.0079345703125, 0.00146484375, 0.0001220703125], &[-0.0001220703125, -0.00146484375, -0.0079345703125, -0.025390625, -0.0523681640625, -0.06982421875, -0.0523681640625, 0.0, 0.0523681640625, 0.06982421875, 0.0523681640625, 0.025390625, 0.0079345703125, 0.00146484375, 0.0001220703125]))), (15, 1, 2, false, Some((&[-1.0, -12.0, -65.0, -208.0, -429.0, -572.0, -429.0, 0.0, 429.0, 572.0, 429.0, 208.0, 65.0, 12.0, 1.0], &[1.0, 10.0, 43.0, 100.0, 121.0, 22.0, -165.0, -264.0, -165.0, 22.0, 121.0, 100.0, 43.0, 10.0, 1.0]))), (15, 1, 2, true, Some((&[-0.0001220703125, -0.00146484375, -0.0079345703125, -0.025390625, -0.0523681640625, -0.06982421875, -0.0523681640625, 0.0, 0.0523681640625, 0.06982421875, 0.0523681640625, 0.025390625, 0.0079345703125, 0.00146484375, 0.0001220703125], &[0.000244140625, 0.00244140625, 0.010498046875, 0.0244140625, 0.029541015625, 0.00537109375, -0.040283203125, -0.064453125, -0.040283203125, 0.00537109375, 0.029541015625, 0.0244140625, 0.010498046875, 0.00244140625, 0.000244140625]))), (15, 1, 3, false, Some((&[-1.0, -12.0, -65.0, -208.0, -429.0, -572.0, -429.0, 0.0, 429.0, 572.0, 429.0, 208.0, 65.0, 12.0, 1.0], &[-1.0, -8.0, -25.0, -32.0, 11.0, 88.0, 99.0, 0.0, -99.0, -88.0, -11.0, 32.0, 25.0, 8.0, 1.0]))), (15, 1, 3, true, Some((&[-0.0001220703125, -0.00146484375, -0.0079345703125, -0.025390625, -0.0523681640625, -0.06982421875, -0.0523681640625, 0.0, 0.0523681640625, 0.06982421875, 0.0523681640625, 0.025390625, 0.0079345703125, 0.00146484375, 0.0001220703125], &[-0.00048828125, -0.00390625, -0.01220703125, -0.015625, 0.00537109375, 0.04296875, 0.04833984375, 0.0, -0.04833984375, -0.04296875, -0.00537109375, 0.015625, 0.01220703125, 0.00390625, 0.00048828125]))), (15, 2, 0, false, Some((&[1.0, 10.0, 43.0, 100.0, 121.0, 22.0, -165.0, -264.0, -165.0, 22.0, 121.0, 100.0, 43.0, 10.0, 1.0], &[1.0, 14.0, 91.0, 364.0, 1001.0, 2002.0, 3003.0, 3432.0, 3003.0, 2002.0, 1001.0, 364.0, 91.0, 14.0, 1.0]))), (15, 2, 0, true, Some((&[0.000244140625, 0.00244140625, 0.010498046875, 0.0244140625, 0.029541015625, 0.00537109375, -0.040283203125, -0.064453125, -0.040283203125, 0.00537109375, 0.029541015625, 0.0244140625, 0.010498046875, 0.00244140625, 0.000244140625], &[6.103515625e-05, 0.0008544921875, 0.00555419921875, 0.022216796875, 0.06109619140625, 0.1221923828125, 0.18328857421875, 0.20947265625, 0.18328857421875, 0.1221923828125, 0.06109619140625, 0.022216796875, 0.00555419921875, 0.0008544921875, 6.103515625e-05]))), (15, 2, 1, false, Some((&[1.0, 10.0, 43.0, 100.0, 121.0, 22.0, -165.0, -264.0, -165.0, 22.0, 121.0, 100.0, 43.0, 10.0, 1.0], &[-1.0, -12.0, -65.0, -208.0, -429.0, -572.0, -429.0, 0.0, 429.0, 572.0, 429.0, 208.0, 65.0, 12.0, 1.0]))), (15, 2, 1, true, Some((&[0.000244140625, 0.00244140625, 0.010498046875, 0.0244140625, 0.029541015625, 0.00537109375, -0.040283203125, -0.064453125, -0.040283203125, 0.00537109375, 0.029541015625, 0.0244140625, 0.010498046875, 0.00244140625, 0.000244140625], &[-0.0001220703125, -0.00146484375, -0.0079345703125, -0.025390625, -0.0523681640625, -0.06982421875, -0.0523681640625, 0.0, 0.0523681640625, 0.06982421875, 0.0523681640625, 0.025390625, 0.0079345703125, 0.00146484375, 0.0001220703125]))), (15, 2, 2, false, Some((&[1.0, 10.0, 43.0, 100.0, 121.0, 22.0, -165.0, -264.0, -165.0, 22.0, 121.0, 100.0, 43.0, 10.0, 1.0], &[1.0, 10.0, 43.0, 100.0, 121.0, 22.0, -165.0, -264.0, -165.0, 22.0, 121.0, 100.0, 43.0, 10.0, 1.0]))), (15, 2, 2, true, Some((&[0.000244140625, 0.00244140625, 0.010498046875, 0.0244140625, 0.029541015625, 0.00537109375, -0.040283203125, -0.064453125, -0.040283203125, 0.00537109375, 0.029541015625, 0.0244140625, 0.010498046875, 0.00244140625, 0.000244140625], &[0.000244140625, 0.00244140625, 0.010498046875, 0.0244140625, 0.029541015625, 0.00537109375, -0.040283203125, -0.064453125, -0.040283203125, 0.00537109375, 0.029541015625, 0.0244140625, 0.010498046875, 0.00244140625, 0.000244140625]))), (15, 2, 3, false, Some((&[1.0, 10.0, 43.0, 100.0, 121.0, 22.0, -165.0, -264.0, -165.0, 22.0, 121.0, 100.0, 43.0, 10.0, 1.0], &[-1.0, -8.0, -25.0, -32.0, 11.0, 88.0, 99.0, 0.0, -99.0, -88.0, -11.0, 32.0, 25.0, 8.0, 1.0]))), (15, 2, 3, true, Some((&[0.000244140625, 0.00244140625, 0.010498046875, 0.0244140625, 0.029541015625, 0.00537109375, -0.040283203125, -0.064453125, -0.040283203125, 0.00537109375, 0.029541015625, 0.0244140625, 0.010498046875, 0.00244140625, 0.000244140625], &[-0.00048828125, -0.00390625, -0.01220703125, -0.015625, 0.00537109375, 0.04296875, 0.04833984375, 0.0, -0.04833984375, -0.04296875, -0.00537109375, 0.015625, 0.01220703125, 0.00390625, 0.00048828125]))), (15, 3, 0, false, Some((&[-1.0, -8.0, -25.0, -32.0, 11.0, 88.0, 99.0, 0.0, -99.0, -88.0, -11.0, 32.0, 25.0, 8.0, 1.0], &[1.0, 14.0, 91.0, 364.0, 1001.0, 2002.0, 3003.0, 3432.0, 3003.0, 2002.0, 1001.0, 364.0, 91.0, 14.0, 1.0]))), (15, 3, 0, true, Some((&[-0.00048828125, -0.00390625, -0.01220703125, -0.015625, 0.00537109375, 0.04296875, 0.04833984375, 0.0, -0.04833984375, -0.04296875, -0.00537109375, 0.015625, 0.01220703125, 0.00390625, 0.00048828125], &[6.103515625e-05, 0.0008544921875, 0.00555419921875, 0.022216796875, 0.06109619140625, 0.1221923828125, 0.18328857421875, 0.20947265625, 0.18328857421875, 0.1221923828125, 0.06109619140625, 0.022216796875, 0.00555419921875, 0.0008544921875, 6.103515625e-05]))), (15, 3, 1, false, Some((&[-1.0, -8.0, -25.0, -32.0, 11.0, 88.0, 99.0, 0.0, -99.0, -88.0, -11.0, 32.0, 25.0, 8.0, 1.0], &[-1.0, -12.0, -65.0, -208.0, -429.0, -572.0, -429.0, 0.0, 429.0, 572.0, 429.0, 208.0, 65.0, 12.0, 1.0]))), (15, 3, 1, true, Some((&[-0.00048828125, -0.00390625, -0.01220703125, -0.015625, 0.00537109375, 0.04296875, 0.04833984375, 0.0, -0.04833984375, -0.04296875, -0.00537109375, 0.015625, 0.01220703125, 0.00390625, 0.00048828125], &[-0.0001220703125, -0.00146484375, -0.0079345703125, -0.025390625, -0.0523681640625, -0.06982421875, -0.0523681640625, 0.0, 0.0523681640625, 0.06982421875, 0.0523681640625, 0.025390625, 0.0079345703125, 0.00146484375, 0.0001220703125]))), (15, 3, 2, false, Some((&[-1.0, -8.0, -25.0, -32.0, 11.0, 88.0, 99.0, 0.0, -99.0, -88.0, -11.0, 32.0, 25.0, 8.0, 1.0], &[1.0, 10.0, 43.0, 100.0, 121.0, 22.0, -165.0, -264.0, -165.0, 22.0, 121.0, 100.0, 43.0, 10.0, 1.0]))), (15, 3, 2, true, Some((&[-0.00048828125, -0.00390625, -0.01220703125, -0.015625, 0.00537109375, 0.04296875, 0.04833984375, 0.0, -0.04833984375, -0.04296875, -0.00537109375, 0.015625, 0.01220703125, 0.00390625, 0.00048828125], &[0.000244140625, 0.00244140625, 0.010498046875, 0.0244140625, 0.029541015625, 0.00537109375, -0.040283203125, -0.064453125, -0.040283203125, 0.00537109375, 0.029541015625, 0.0244140625, 0.010498046875, 0.00244140625, 0.000244140625]))), (15, 3, 3, false, Some((&[-1.0, -8.0, -25.0, -32.0, 11.0, 88.0, 99.0, 0.0, -99.0, -88.0, -11.0, 32.0, 25.0, 8.0, 1.0], &[-1.0, -8.0, -25.0, -32.0, 11.0, 88.0, 99.0, 0.0, -99.0, -88.0, -11.0, 32.0, 25.0, 8.0, 1.0]))), (15, 3, 3, true, Some((&[-0.00048828125, -0.00390625, -0.01220703125, -0.015625, 0.00537109375, 0.04296875, 0.04833984375, 0.0, -0.04833984375, -0.04296875, -0.00537109375, 0.015625, 0.01220703125, 0.00390625, 0.00048828125], &[-0.00048828125, -0.00390625, -0.01220703125, -0.015625, 0.00537109375, 0.04296875, 0.04833984375, 0.0, -0.04833984375, -0.04296875, -0.00537109375, 0.015625, 0.01220703125, 0.00390625, 0.00048828125]))), (31, 0, 0, false, None), (31, 0, 0, true, None), (31, 0, 1, false, Some((&[1.0, 30.0, 435.0, 4060.0, 27405.0, 142506.0, 593775.0, 2035800.0, 5852925.0, 14307150.0, 30045015.0, 54627300.0, 86493225.0, 119759850.0, 145422675.0, 155117520.0, 145422675.0, 119759850.0, 86493225.0, 54627300.0, 30045015.0, 14307150.0, 5852925.0, 2035800.0, 593775.0, 142506.0, 27405.0, 4060.0, 435.0, 30.0, 1.0], &[-1.0, -28.0, -377.0, -3248.0, -20097.0, -95004.0, -356265.0, -1085760.0, -2731365.0, -5722860.0, -10015005.0, -14567280.0, -17298645.0, -15967980.0, -9694845.0, 0.0, 9694845.0, 15967980.0, 17298645.0, 14567280.0, 10015005.0, 5722860.0, 2731365.0, 1085760.0, 356265.0, 95004.0, 20097.0, 3248.0, 377.0, 28.0, 1.0]))), (31, 0, 1, true, Some((&[9.313225746154785e-10, 2.7939677238464355e-08, 4.0512531995773315e-07, 3.7811696529388428e-06, 2.552289515733719e-05, 0.00013271905481815338, 0.0005529960617423058, 0.0018959864974021912, 0.0054509611800313, 0.013324571773409843, 0.02798160072416067, 0.05087563768029213, 0.08055309299379587, 0.11153505183756351, 0.13543542008846998, 0.14446444809436798, 0.13543542008846998, 0.11153505183756351, 0.08055309299379587, 0.05087563768029213, 0.02798160072416067, 0.013324571773409843, 0.0054509611800313, 0.0018959864974021912, 0.0005529960617423058, 0.00013271905481815338, 2.552289515733719e-05, 3.7811696529388428e-06, 4.0512531995773315e-07, 2.7939677238464355e-08, 9.313225746154785e-10], &[-1.862645149230957e-09, -5.21540641784668e-08, -7.022172212600708e-07, -6.0498714447021484e-06, -3.7433579564094543e-05, -0.00017695873975753784, -0.0006635952740907669, -0.002022385597229004, -0.005087563768029213, -0.010659657418727875, -0.01865440048277378, -0.027133673429489136, -0.03222123719751835, -0.029742680490016937, -0.018058056011795998, 0.0, 0.018058056011795998, 0.029742680490016937, 0.03222123719751835, 0.027133673429489136, 0.01865440048277378, 0.010659657418727875, 0.005087563768029213, 0.002022385597229004, 0.0006635952740907669, 0.00017695873975753784, 3.7433579564094543e-05, 6.0498714447021484e-06, 7.022172212600708e-07, 5.21540641784668e-08, 1.862645149230957e-09]))), (31, 0, 2, false, Some((&[1.0, 30.0, 435.0, 4060.0, 27405.0, 142506.0, 593775.0, 2035800.0, 5852925.0, 14307150.0, 30045015.0, 54627300.0, 86493225.0, 119759850.0, 145422675.0, 155117520.0, 145422675.0, 119759850.0, 86493225.0, 54627300.0, 30045015.0, 14307150.0, 5852925.0, 2035800.0, 593775.0, 142506.0, 27405.0, 4060.0, 435.0, 30.0, 1.0], &[1.0, 26.0, 323.0, 2548.0, 14301.0, 60606.0, 200655.0, 528840.0, 1116765.0, 1874730.0, 2417415.0, 2134860.0, 596505.0, -1927170.0, -4345965.0, -5348880.0, -4345965.0, -1927170.0, 596505.0, 2134860.0, 2417415.0, 1874730.0, 1116765.0, 528840.0, 200655.0, 60606.0, 14301.0, 2548.0, 323.0, 26.0, 1.0]))), (31, 0, 2, true, Some((&[9.313225746154785e-10, 2.7939677238464355e-08, 4.0512531995773315e-07, 3.7811696529388428e-06, 2.552289515733719e-05, 0.00013271905481815338, 0.0005529960617423058, 0.0018959864974021912, 0.0054509611800313, 0.013324571773409843, 0.02798160072416067, 0.05087563768029213, 0.08055309299379587, 0.11153505183756351, 0.13543542008846998, 0.14446444809436798, 0.13543542008846998, 0.11153505183756351, 0.08055309299379587, 0.05087563768029213, 0.02798160072416067, 0.013324571773409843, 0.0054509611800313, 0.0018959864974021912, 0.0005529960617423058, 0.00013271905481815338, 2.552289515733719e-05, 3.7811696529388428e-06, 4.0512531995773315e-07, 2.7939677238464355e-08, 9.313225746154785e-10], &[3.725290298461914e-09, 9.685754776000977e-08, 1.2032687664031982e-06, 9.492039680480957e-06, 5.327537655830383e-05, 0.00022577494382858276, 0.0007474981248378754, 0.0019700825214385986, 0.0041602738201618195, 0.006983913481235504, 0.009005572646856308, 0.007952973246574402, 0.002222154289484024, -0.007179267704486847, -0.016189981251955032, -0.019926130771636963, -0.016189981251955032, -0.007179267704486847, 0.002222154289484024, 0.007952973246574402, 0.009005572646856308, 0.006983913481235504, 0.0041602738201618195, 0.0019700825214385986, 0.0007474981248378754, 0.00022577494382858276, 5.327537655830383e-05, 9.492039680480957e-06, 1.2032687664031982e-06, 9.685754776000977e-08, 3.725290298461914e-09]))), (31, 0, 3, false, Some((&[1.0, 30.0, 435.0, 4060.0, 27405.0, 142506.0, 593775.0, 2035800.0, 5852925.0, 14307150.0, 30045015.0, 54627300.0, 86493225.0, 119759850.0, 145422675.0, 155117520.0, 145422675.0, 119759850.0, 86493225.0, 54627300.0, 30045015.0, 14307150.0, 5852925.0, 2035800.0, 593775.0, 142506.0, 27405.0, 4060.0, 435.0, 30.0, 1.0], &[-1.0, -24.0, -273.0, -1952.0, -9801.0, -36504.0, -103545.0, -224640.0, -363285.0, -394680.0, -148005.0, 430560.0, 1107795.0, 1415880.0, 1002915.0, 0.0, -1002915.0, -1415880.0, -1107795.0, -430560.0, 148005.0, 394680.0, 363285.0, 224640.0, 103545.0, 36504.0, 9801.0, 1952.0, 273.0, 24.0, 1.0]))), (31, 0, 3, true, Some((&[9.313225746154785e-10, 2.7939677238464355e-08, 4.0512531995773315e-07, 3.7811696529388428e-06, 2.552289515733719e-05, 0.00013271905481815338, 0.0005529960617423058, 0.0018959864974021912, 0.0054509611800313, 0.013324571773409843, 0.02798160072416067, 0.05087563768029213, 0.08055309299379587, 0.11153505183756351, 0.13543542008846998, 0.14446444809436798, 0.13543542008846998, 0.11153505183756351, 0.08055309299379587, 0.05087563768029213, 0.02798160072416067, 0.013324571773409843, 0.0054509611800313, 0.0018959864974021912, 0.0005529960617423058, 0.00013271905481815338, 2.552289515733719e-05, 3.7811696529388428e-06, 4.0512531995773315e-07, 2.7939677238464355e-08, 9.313225746154785e-10], &[-7.450580596923828e-09, -1.7881393432617188e-07, -2.034008502960205e-06, -1.4543533325195312e-05, -7.302314043045044e-05, -0.0002719759941101074, -0.0007714703679084778, -0.0016736984252929688, -0.002706684172153473, -0.0029405951499938965, -0.0011027231812477112, 0.0032079219818115234, 0.008253715932369232, 0.01054912805557251, 0.007472299039363861, 0.0, -0.007472299039363861, -0.01054912805557251, -0.008253715932369232, -0.0032079219818115234, 0.0011027231812477112, 0.0029405951499938965, 0.002706684172153473, 0.0016736984252929688, 0.0007714703679084778, 0.0002719759941101074, 7.302314043045044e-05, 1.4543533325195312e-05, 2.034008502960205e-06, 1.7881393432617188e-07, 7.450580596923828e-09]))), (31, 1, 0, false, Some((&[-1.0, -28.0, -377.0, -3248.0, -20097.0, -95004.0, -356265.0, -1085760.0, -2731365.0, -5722860.0, -10015005.0, -14567280.0, -17298645.0, -15967980.0, -9694845.0, 0.0, 9694845.0, 15967980.0, 17298645.0, 14567280.0, 10015005.0, 5722860.0, 2731365.0, 1085760.0, 356265.0, 95004.0, 20097.0, 3248.0, 377.0, 28.0, 1.0], &[1.0, 30.0, 435.0, 4060.0, 27405.0, 142506.0, 593775.0, 2035800.0, 5852925.0, 14307150.0, 30045015.0, 54627300.0, 86493225.0, 119759850.0, 145422675.0, 155117520.0, 145422675.0, 119759850.0, 86493225.0, 54627300.0, 30045015.0, 14307150.0, 5852925.0, 2035800.0, 593775.0, 142506.0, 27405.0, 4060.0, 435.0, 30.0, 1.0]))), (31, 1, 0, true, Some((&[-1.862645149230957e-09, -5.21540641784668e-08, -7.022172212600708e-07, -6.0498714447021484e-06, -3.7433579564094543e-05, -0.00017695873975753784, -0.0006635952740907669, -0.002022385597229004, -0.005087563768029213, -0.010659657418727875, -0.01865440048277378, -0.027133673429489136, -0.03222123719751835, -0.029742680490016937, -0.018058056011795998, 0.0, 0.018058056011795998, 0.029742680490016937, 0.03222123719751835, 0.027133673429489136, 0.01865440048277378, 0.010659657418727875, 0.005087563768029213, 0.002022385597229004, 0.0006635952740907669, 0.00017695873975753784, 3.7433579564094543e-05, 6.0498714447021484e-06, 7.022172212600708e-07, 5.21540641784668e-08, 1.862645149230957e-09], &[9.313225746154785e-10, 2.7939677238464355e-08, 4.0512531995773315e-07, 3.7811696529388428e-06, 2.552289515733719e-05, 0.00013271905481815338, 0.0005529960617423058, 0.0018959864974021912, 0.0054509611800313, 0.013324571773409843, 0.02798160072416067, 0.05087563768029213, 0.08055309299379587, 0.11153505183756351, 0.13543542008846998, 0.14446444809436798, 0.13543542008846998, 0.11153505183756351, 0.08055309299379587, 0.05087563768029213, 0.02798160072416067, 0.013324571773409843, 0.0054509611800313, 0.0018959864974021912, 0.0005529960617423058, 0.00013271905481815338, 2.552289515733719e-05, 3.7811696529388428e-06, 4.0512531995773315e-07, 2.7939677238464355e-08, 9.313225746154785e-10]))), (31, 1, 1, false, Some((&[-1.0, -28.0, -377.0, -3248.0, -20097.0, -95004.0, -356265.0, -1085760.0, -2731365.0, -5722860.0, -10015005.0, -14567280.0, -17298645.0, -15967980.0, -9694845.0, 0.0, 9694845.0, 15967980.0, 17298645.0, 14567280.0, 10015005.0, 5722860.0, 2731365.0, 1085760.0, 356265.0, 95004.0, 20097.0, 3248.0, 377.0, 28.0, 1.0], &[-1.0, -28.0, -377.0, -3248.0, -20097.0, -95004.0, -356265.0, -1085760.0, -2731365.0, -5722860.0, -10015005.0, -14567280.0, -17298645.0, -15967980.0, -9694845.0, 0.0, 9694845.0, 15967980.0, 17298645.0, 14567280.0, 10015005.0, 5722860.0, 2731365.0, 1085760.0, 356265.0, 95004.0, 20097.0, 3248.0, 377.0, 28.0, 1.0]))), (31, 1, 1, true, Some((&[-1.862645149230957e-09, -5.21540641784668e-08, -7.022172212600708e-07, -6.0498714447021484e-06, -3.7433579564094543e-05, -0.00017695873975753784, -0.0006635952740907669, -0.002022385597229004, -0.005087563768029213, -0.010659657418727875, -0.01865440048277378, -0.027133673429489136, -0.03222123719751835, -0.029742680490016937, -0.018058056011795998, 0.0, 0.018058056011795998, 0.029742680490016937, 0.03222123719751835, 0.027133673429489136, 0.01865440048277378, 0.010659657418727875, 0.005087563768029213, 0.002022385597229004, 0.0006635952740907669, 0.00017695873975753784, 3.7433579564094543e-05, 6.0498714447021484e-06, 7.022172212600708e-07, 5.21540641784668e-08, 1.862645149230957e-09], &[-1.862645149230957e-09, -5.21540641784668e-08, -7.022172212600708e-07, -6.0498714447021484e-06, -3.7433579564094543e-05, -0.00017695873975753784, -0.0006635952740907669, -0.002022385597229004, -0.005087563768029213, -0.010659657418727875, -0.01865440048277378, -0.027133673429489136, -0.03222123719751835, -0.029742680490016937, -0.018058056011795998, 0.0, 0.018058056011795998, 0.029742680490016937, 0.03222123719751835, 0.027133673429489136, 0.01865440048277378, 0.010659657418727875, 0.005087563768029213, 0.002022385597229004, 0.0006635952740907669, 0.00017695873975753784, 3.7433579564094543e-05, 6.0498714447021484e-06, 7.022172212600708e-07, 5.21540641784668e-08, 1.862645149230957e-09]))), (31, 1, 2, false, Some((&[-1.0, -28.0, -377.0, -3248.0, -20097.0, -95004.0, -356265.0, -1085760.0, -2731365.0, -5722860.0, -10015005.0, -14567280.0, -17298645.0, -15967980.0, -9694845.0, 0.0, 9694845.0, 15967980.0, 17298645.0, 14567280.0, 10015005.0, 5722860.0, 2731365.0, 1085760.0, 356265.0, 95004.0, 20097.0, 3248.0, 377.0, 28.0, 1.0], &[1.0, 26.0, 323.0, 2548.0, 14301.0, 60606.0, 200655.0, 528840.0, 1116765.0, 1874730.0, 2417415.0, 2134860.0, 596505.0, -1927170.0, -4345965.0, -5348880.0, -4345965.0, -1927170.0, 596505.0, 2134860.0, 2417415.0, 1874730.0, 1116765.0, 528840.0, 200655.0, 60606.0, 14301.0, 2548.0, 323.0, 26.0, 1.0]))), (31, 1, 2, true, Some((&[-1.862645149230957e-09, -5.21540641784668e-08, -7.022172212600708e-07, -6.0498714447021484e-06, -3.7433579564094543e-05, -0.00017695873975753784, -0.0006635952740907669, -0.002022385597229004, -0.005087563768029213, -0.010659657418727875, -0.01865440048277378, -0.027133673429489136, -0.03222123719751835, -0.029742680490016937, -0.018058056011795998, 0.0, 0.018058056011795998, 0.029742680490016937, 0.03222123719751835, 0.027133673429489136, 0.01865440048277378, 0.010659657418727875, 0.005087563768029213, 0.002022385597229004, 0.0006635952740907669, 0.00017695873975753784, 3.7433579564094543e-05, 6.0498714447021484e-06, 7.022172212600708e-07, 5.21540641784668e-08, 1.862645149230957e-09], &[3.725290298461914e-09, 9.685754776000977e-08, 1.2032687664031982e-06, 9.492039680480957e-06, 5.327537655830383e-05, 0.00022577494382858276, 0.0007474981248378754, 0.0019700825214385986, 0.0041602738201618195, 0.006983913481235504, 0.009005572646856308, 0.007952973246574402, 0.002222154289484024, -0.007179267704486847, -0.016189981251955032, -0.019926130771636963, -0.016189981251955032, -0.007179267704486847, 0.002222154289484024, 0.007952973246574402, 0.009005572646856308, 0.006983913481235504, 0.0041602738201618195, 0.0019700825214385986, 0.0007474981248378754, 0.00022577494382858276, 5.327537655830383e-05, 9.492039680480957e-06, 1.2032687664031982e-06, 9.685754776000977e-08, 3.725290298461914e-09]))), (31, 1, 3, false, Some((&[-1.0, -28.0, -377.0, -3248.0, -20097.0, -95004.0, -356265.0, -1085760.0, -2731365.0, -5722860.0, -10015005.0, -14567280.0, -17298645.0, -15967980.0, -9694845.0, 0.0, 9694845.0, 15967980.0, 17298645.0, 14567280.0, 10015005.0, 5722860.0, 2731365.0, 1085760.0, 356265.0, 95004.0, 20097.0, 3248.0, 377.0, 28.0, 1.0], &[-1.0, -24.0, -273.0, -1952.0, -9801.0, -36504.0, -103545.0, -224640.0, -363285.0, -394680.0, -148005.0, 430560.0, 1107795.0, 1415880.0, 1002915.0, 0.0, -1002915.0, -1415880.0, -1107795.0, -430560.0, 148005.0, 394680.0, 363285.0, 224640.0, 103545.0, 36504.0, 9801.0, 1952.0, 273.0, 24.0, 1.0]))), (31, 1, 3, true, Some((&[-1.862645149230957e-09, -5.21540641784668e-08, -7.022172212600708e-07, -6.0498714447021484e-06, -3.7433579564094543e-05, -0.00017695873975753784, -0.0006635952740907669, -0.002022385597229004, -0.005087563768029213, -0.010659657418727875, -0.01865440048277378, -0.027133673429489136, -0.03222123719751835, -0.029742680490016937, -0.018058056011795998, 0.0, 0.018058056011795998, 0.029742680490016937, 0.03222123719751835, 0.027133673429489136, 0.01865440048277378, 0.010659657418727875, 0.005087563768029213, 0.002022385597229004, 0.0006635952740907669, 0.00017695873975753784, 3.7433579564094543e-05, 6.0498714447021484e-06, 7.022172212600708e-07, 5.21540641784668e-08, 1.862645149230957e-09], &[-7.450580596923828e-09, -1.7881393432617188e-07, -2.034008502960205e-06, -1.4543533325195312e-05, -7.302314043045044e-05, -0.0002719759941101074, -0.0007714703679084778, -0.0016736984252929688, -0.002706684172153473, -0.0029405951499938965, -0.0011027231812477112, 0.0032079219818115234, 0.008253715932369232, 0.01054912805557251, 0.007472299039363861, 0.0, -0.007472299039363861, -0.01054912805557251, -0.008253715932369232, -0.0032079219818115234, 0.0011027231812477112, 0.0029405951499938965, 0.002706684172153473, 0.0016736984252929688, 0.0007714703679084778, 0.0002719759941101074, 7.302314043045044e-05, 1.4543533325195312e-05, 2.034008502960205e-06, 1.7881393432617188e-07, 7.450580596923828e-09]))), (31, 2, 0, false, Some((&[1.0, 26.0, 323.0, 2548.0, 14301.0, 60606.0, 200655.0, 528840.0, 1116765.0, 1874730.0, 2417415.0, 2134860.0, 596505.0, -1927170.0, -4345965.0, -5348880.0, -4345965.0, -1927170.0, 596505.0, 2134860.0, 2417415.0, 1874730.0, 1116765.0, 528840.0, 200655.0, 60606.0, 14301.0, 2548.0, 323.0, 26.0, 1.0], &[1.0, 30.0, 435.0, 4060.0, 27405.0, 142506.0, 593775.0, 2035800.0, 5852925.0, 14307150.0, 30045015.0, 54627300.0, 86493225.0, 119759850.0, 145422675.0, 155117520.0, 145422675.0, 119759850.0, 86493225.0, 54627300.0, 30045015.0, 14307150.0, 5852925.0, 2035800.0, 593775.0, 142506.0, 27405.0, 4060.0, 435.0, 30.0, 1.0]))), (31, 2, 0, true, Some((&[3.725290298461914e-09, 9.685754776000977e-08, 1.2032687664031982e-06, 9.492039680480957e-06, 5.327537655830383e-05, 0.00022577494382858276, 0.0007474981248378754, 0.0019700825214385986, 0.0041602738201618195, 0.006983913481235504, 0.009005572646856308, 0.007952973246574402, 0.002222154289484024, -0.007179267704486847, -0.016189981251955032, -0.019926130771636963, -0.016189981251955032, -0.007179267704486847, 0.002222154289484024, 0.007952973246574402, 0.009005572646856308, 0.006983913481235504, 0.0041602738201618195, 0.0019700825214385986, 0.0007474981248378754, 0.00022577494382858276, 5.327537655830383e-05, 9.492039680480957e-06, 1.2032687664031982e-06, 9.685754776000977e-08, 3.725290298461914e-09], &[9.313225746154785e-10, 2.7939677238464355e-08, 4.0512531995773315e-07, 3.7811696529388428e-06, 2.552289515733719e-05, 0.00013271905481815338, 0.0005529960617423058, 0.0018959864974021912, 0.0054509611800313, 0.013324571773409843, 0.02798160072416067, 0.05087563768029213, 0.08055309299379587, 0.11153505183756351, 0.13543542008846998, 0.14446444809436798, 0.13543542008846998, 0.11153505183756351, 0.08055309299379587, 0.05087563768029213, 0.02798160072416067, 0.013324571773409843, 0.0054509611800313, 0.0018959864974021912, 0.0005529960617423058, 0.00013271905481815338, 2.552289515733719e-05, 3.7811696529388428e-06, 4.0512531995773315e-07, 2.7939677238464355e-08, 9.313225746154785e-10]))), (31, 2, 1, false, Some((&[1.0, 26.0, 323.0, 2548.0, 14301.0, 60606.0, 200655.0, 528840.0, 1116765.0, 1874730.0, 2417415.0, 2134860.0, 596505.0, -1927170.0, -4345965.0, -5348880.0, -4345965.0, -1927170.0, 596505.0, 2134860.0, 2417415.0, 1874730.0, 1116765.0, 528840.0, 200655.0, 60606.0, 14301.0, 2548.0, 323.0, 26.0, 1.0], &[-1.0, -28.0, -377.0, -3248.0, -20097.0, -95004.0, -356265.0, -1085760.0, -2731365.0, -5722860.0, -10015005.0, -14567280.0, -17298645.0, -15967980.0, -9694845.0, 0.0, 9694845.0, 15967980.0, 17298645.0, 14567280.0, 10015005.0, 5722860.0, 2731365.0, 1085760.0, 356265.0, 95004.0, 20097.0, 3248.0, 377.0, 28.0, 1.0]))), (31, 2, 1, true, Some((&[3.725290298461914e-09, 9.685754776000977e-08, 1.2032687664031982e-06, 9.492039680480957e-06, 5.327537655830383e-05, 0.00022577494382858276, 0.0007474981248378754, 0.0019700825214385986, 0.0041602738201618195, 0.006983913481235504, 0.009005572646856308, 0.007952973246574402, 0.002222154289484024, -0.007179267704486847, -0.016189981251955032, -0.019926130771636963, -0.016189981251955032, -0.007179267704486847, 0.002222154289484024, 0.007952973246574402, 0.009005572646856308, 0.006983913481235504, 0.0041602738201618195, 0.0019700825214385986, 0.0007474981248378754, 0.00022577494382858276, 5.327537655830383e-05, 9.492039680480957e-06, 1.2032687664031982e-06, 9.685754776000977e-08, 3.725290298461914e-09], &[-1.862645149230957e-09, -5.21540641784668e-08, -7.022172212600708e-07, -6.0498714447021484e-06, -3.7433579564094543e-05, -0.00017695873975753784, -0.0006635952740907669, -0.002022385597229004, -0.005087563768029213, -0.010659657418727875, -0.01865440048277378, -0.027133673429489136, -0.03222123719751835, -0.029742680490016937, -0.018058056011795998, 0.0, 0.018058056011795998, 0.029742680490016937, 0.03222123719751835, 0.027133673429489136, 0.01865440048277378, 0.010659657418727875, 0.005087563768029213, 0.002022385597229004, 0.0006635952740907669, 0.00017695873975753784, 3.7433579564094543e-05, 6.0498714447021484e-06, 7.022172212600708e-07, 5.21540641784668e-08, 1.862645149230957e-09]))), (31, 2, 2, false, Some((&[1.0, 26.0, 323.0, 2548.0, 14301.0, 60606.0, 200655.0, 528840.0, 1116765.0, 1874730.0, 2417415.0, 2134860.0, 596505.0, -1927170.0, -4345965.0, -5348880.0, -4345965.0, -1927170.0, 596505.0, 2134860.0, 2417415.0, 1874730.0, 1116765.0, 528840.0, 200655.0, 60606.0, 14301.0, 2548.0, 323.0, 26.0, 1.0], &[1.0, 26.0, 323.0, 2548.0, 14301.0, 60606.0, 200655.0, 528840.0, 1116765.0, 1874730.0, 2417415.0, 2134860.0, 596505.0, -1927170.0, -4345965.0, -5348880.0, -4345965.0, -1927170.0, 596505.0, 2134860.0, 2417415.0, 1874730.0, 1116765.0, 528840.0, 200655.0, 60606.0, 14301.0, 2548.0, 323.0, 26.0, 1.0]))), (31, 2, 2, true, Some((&[3.725290298461914e-09, 9.685754776000977e-08, 1.2032687664031982e-06, 9.492039680480957e-06, 5.327537655830383e-05, 0.00022577494382858276, 0.0007474981248378754, 0.0019700825214385986, 0.0041602738201618195, 0.006983913481235504, 0.009005572646856308, 0.007952973246574402, 0.002222154289484024, -0.007179267704486847, -0.016189981251955032, -0.019926130771636963, -0.016189981251955032, -0.007179267704486847, 0.002222154289484024, 0.007952973246574402, 0.009005572646856308, 0.006983913481235504, 0.0041602738201618195, 0.0019700825214385986, 0.0007474981248378754, 0.00022577494382858276, 5.327537655830383e-05, 9.492039680480957e-06, 1.2032687664031982e-06, 9.685754776000977e-08, 3.725290298461914e-09], &[3.725290298461914e-09, 9.685754776000977e-08, 1.2032687664031982e-06, 9.492039680480957e-06, 5.327537655830383e-05, 0.00022577494382858276, 0.0007474981248378754, 0.0019700825214385986, 0.0041602738201618195, 0.006983913481235504, 0.009005572646856308, 0.007952973246574402, 0.002222154289484024, -0.007179267704486847, -0.016189981251955032, -0.019926130771636963, -0.016189981251955032, -0.007179267704486847, 0.002222154289484024, 0.007952973246574402, 0.009005572646856308, 0.006983913481235504, 0.0041602738201618195, 0.0019700825214385986, 0.0007474981248378754, 0.00022577494382858276, 5.327537655830383e-05, 9.492039680480957e-06, 1.2032687664031982e-06, 9.685754776000977e-08, 3.725290298461914e-09]))), (31, 2, 3, false, Some((&[1.0, 26.0, 323.0, 2548.0, 14301.0, 60606.0, 200655.0, 528840.0, 1116765.0, 1874730.0, 2417415.0, 2134860.0, 596505.0, -1927170.0, -4345965.0, -5348880.0, -4345965.0, -1927170.0, 596505.0, 2134860.0, 2417415.0, 1874730.0, 1116765.0, 528840.0, 200655.0, 60606.0, 14301.0, 2548.0, 323.0, 26.0, 1.0], &[-1.0, -24.0, -273.0, -1952.0, -9801.0, -36504.0, -103545.0, -224640.0, -363285.0, -394680.0, -148005.0, 430560.0, 1107795.0, 1415880.0, 1002915.0, 0.0, -1002915.0, -1415880.0, -1107795.0, -430560.0, 148005.0, 394680.0, 363285.0, 224640.0, 103545.0, 36504.0, 9801.0, 1952.0, 273.0, 24.0, 1.0]))), (31, 2, 3, true, Some((&[3.725290298461914e-09, 9.685754776000977e-08, 1.2032687664031982e-06, 9.492039680480957e-06, 5.327537655830383e-05, 0.00022577494382858276, 0.0007474981248378754, 0.0019700825214385986, 0.0041602738201618195, 0.006983913481235504, 0.009005572646856308, 0.007952973246574402, 0.002222154289484024, -0.007179267704486847, -0.016189981251955032, -0.019926130771636963, -0.016189981251955032, -0.007179267704486847, 0.002222154289484024, 0.007952973246574402, 0.009005572646856308, 0.006983913481235504, 0.0041602738201618195, 0.0019700825214385986, 0.0007474981248378754, 0.00022577494382858276, 5.327537655830383e-05, 9.492039680480957e-06, 1.2032687664031982e-06, 9.685754776000977e-08, 3.725290298461914e-09], &[-7.450580596923828e-09, -1.7881393432617188e-07, -2.034008502960205e-06, -1.4543533325195312e-05, -7.302314043045044e-05, -0.0002719759941101074, -0.0007714703679084778, -0.0016736984252929688, -0.002706684172153473, -0.0029405951499938965, -0.0011027231812477112, 0.0032079219818115234, 0.008253715932369232, 0.01054912805557251, 0.007472299039363861, 0.0, -0.007472299039363861, -0.01054912805557251, -0.008253715932369232, -0.0032079219818115234, 0.0011027231812477112, 0.0029405951499938965, 0.002706684172153473, 0.0016736984252929688, 0.0007714703679084778, 0.0002719759941101074, 7.302314043045044e-05, 1.4543533325195312e-05, 2.034008502960205e-06, 1.7881393432617188e-07, 7.450580596923828e-09]))), (31, 3, 0, false, Some((&[-1.0, -24.0, -273.0, -1952.0, -9801.0, -36504.0, -103545.0, -224640.0, -363285.0, -394680.0, -148005.0, 430560.0, 1107795.0, 1415880.0, 1002915.0, 0.0, -1002915.0, -1415880.0, -1107795.0, -430560.0, 148005.0, 394680.0, 363285.0, 224640.0, 103545.0, 36504.0, 9801.0, 1952.0, 273.0, 24.0, 1.0], &[1.0, 30.0, 435.0, 4060.0, 27405.0, 142506.0, 593775.0, 2035800.0, 5852925.0, 14307150.0, 30045015.0, 54627300.0, 86493225.0, 119759850.0, 145422675.0, 155117520.0, 145422675.0, 119759850.0, 86493225.0, 54627300.0, 30045015.0, 14307150.0, 5852925.0, 2035800.0, 593775.0, 142506.0, 27405.0, 4060.0, 435.0, 30.0, 1.0]))), (31, 3, 0, true, Some((&[-7.450580596923828e-09, -1.7881393432617188e-07, -2.034008502960205e-06, -1.4543533325195312e-05, -7.302314043045044e-05, -0.0002719759941101074, -0.0007714703679084778, -0.0016736984252929688, -0.002706684172153473, -0.0029405951499938965, -0.0011027231812477112, 0.0032079219818115234, 0.008253715932369232, 0.01054912805557251, 0.007472299039363861, 0.0, -0.007472299039363861, -0.01054912805557251, -0.008253715932369232, -0.0032079219818115234, 0.0011027231812477112, 0.0029405951499938965, 0.002706684172153473, 0.0016736984252929688, 0.0007714703679084778, 0.0002719759941101074, 7.302314043045044e-05, 1.4543533325195312e-05, 2.034008502960205e-06, 1.7881393432617188e-07, 7.450580596923828e-09], &[9.313225746154785e-10, 2.7939677238464355e-08, 4.0512531995773315e-07, 3.7811696529388428e-06, 2.552289515733719e-05, 0.00013271905481815338, 0.0005529960617423058, 0.0018959864974021912, 0.0054509611800313, 0.013324571773409843, 0.02798160072416067, 0.05087563768029213, 0.08055309299379587, 0.11153505183756351, 0.13543542008846998, 0.14446444809436798, 0.13543542008846998, 0.11153505183756351, 0.08055309299379587, 0.05087563768029213, 0.02798160072416067, 0.013324571773409843, 0.0054509611800313, 0.0018959864974021912, 0.0005529960617423058, 0.00013271905481815338, 2.552289515733719e-05, 3.7811696529388428e-06, 4.0512531995773315e-07, 2.7939677238464355e-08, 9.313225746154785e-10]))), (31, 3, 1, false, Some((&[-1.0, -24.0, -273.0, -1952.0, -9801.0, -36504.0, -103545.0, -224640.0, -363285.0, -394680.0, -148005.0, 430560.0, 1107795.0, 1415880.0, 1002915.0, 0.0, -1002915.0, -1415880.0, -1107795.0, -430560.0, 148005.0, 394680.0, 363285.0, 224640.0, 103545.0, 36504.0, 9801.0, 1952.0, 273.0, 24.0, 1.0], &[-1.0, -28.0, -377.0, -3248.0, -20097.0, -95004.0, -356265.0, -1085760.0, -2731365.0, -5722860.0, -10015005.0, -14567280.0, -17298645.0, -15967980.0, -9694845.0, 0.0, 9694845.0, 15967980.0, 17298645.0, 14567280.0, 10015005.0, 5722860.0, 2731365.0, 1085760.0, 356265.0, 95004.0, 20097.0, 3248.0, 377.0, 28.0, 1.0]))), (31, 3, 1, true, Some((&[-7.450580596923828e-09, -1.7881393432617188e-07, -2.034008502960205e-06, -1.4543533325195312e-05, -7.302314043045044e-05, -0.0002719759941101074, -0.0007714703679084778, -0.0016736984252929688, -0.002706684172153473, -0.0029405951499938965, -0.0011027231812477112, 0.0032079219818115234, 0.008253715932369232, 0.01054912805557251, 0.007472299039363861, 0.0, -0.007472299039363861, -0.01054912805557251, -0.008253715932369232, -0.0032079219818115234, 0.0011027231812477112, 0.0029405951499938965, 0.002706684172153473, 0.0016736984252929688, 0.0007714703679084778, 0.0002719759941101074, 7.302314043045044e-05, 1.4543533325195312e-05, 2.034008502960205e-06, 1.7881393432617188e-07, 7.450580596923828e-09], &[-1.862645149230957e-09, -5.21540641784668e-08, -7.022172212600708e-07, -6.0498714447021484e-06, -3.7433579564094543e-05, -0.00017695873975753784, -0.0006635952740907669, -0.002022385597229004, -0.005087563768029213, -0.010659657418727875, -0.01865440048277378, -0.027133673429489136, -0.03222123719751835, -0.029742680490016937, -0.018058056011795998, 0.0, 0.018058056011795998, 0.029742680490016937, 0.03222123719751835, 0.027133673429489136, 0.01865440048277378, 0.010659657418727875, 0.005087563768029213, 0.002022385597229004, 0.0006635952740907669, 0.00017695873975753784, 3.7433579564094543e-05, 6.0498714447021484e-06, 7.022172212600708e-07, 5.21540641784668e-08, 1.862645149230957e-09]))), (31, 3, 2, false, Some((&[-1.0, -24.0, -273.0, -1952.0, -9801.0, -36504.0, -103545.0, -224640.0, -363285.0, -394680.0, -148005.0, 430560.0, 1107795.0, 1415880.0, 1002915.0, 0.0, -1002915.0, -1415880.0, -1107795.0, -430560.0, 148005.0, 394680.0, 363285.0, 224640.0, 103545.0, 36504.0, 9801.0, 1952.0, 273.0, 24.0, 1.0], &[1.0, 26.0, 323.0, 2548.0, 14301.0, 60606.0, 200655.0, 528840.0, 1116765.0, 1874730.0, 2417415.0, 2134860.0, 596505.0, -1927170.0, -4345965.0, -5348880.0, -4345965.0, -1927170.0, 596505.0, 2134860.0, 2417415.0, 1874730.0, 1116765.0, 528840.0, 200655.0, 60606.0, 14301.0, 2548.0, 323.0, 26.0, 1.0]))), (31, 3, 2, true, Some((&[-7.450580596923828e-09, -1.7881393432617188e-07, -2.034008502960205e-06, -1.4543533325195312e-05, -7.302314043045044e-05, -0.0002719759941101074, -0.0007714703679084778, -0.0016736984252929688, -0.002706684172153473, -0.0029405951499938965, -0.0011027231812477112, 0.0032079219818115234, 0.008253715932369232, 0.01054912805557251, 0.007472299039363861, 0.0, -0.007472299039363861, -0.01054912805557251, -0.008253715932369232, -0.0032079219818115234, 0.0011027231812477112, 0.0029405951499938965, 0.002706684172153473, 0.0016736984252929688, 0.0007714703679084778, 0.0002719759941101074, 7.302314043045044e-05, 1.4543533325195312e-05, 2.034008502960205e-06, 1.7881393432617188e-07, 7.450580596923828e-09], &[3.725290298461914e-09, 9.685754776000977e-08, 1.2032687664031982e-06, 9.492039680480957e-06, 5.327537655830383e-05, 0.00022577494382858276, 0.0007474981248378754, 0.0019700825214385986, 0.0041602738201618195, 0.006983913481235504, 0.009005572646856308, 0.007952973246574402, 0.002222154289484024, -0.007179267704486847, -0.016189981251955032, -0.019926130771636963, -0.016189981251955032, -0.007179267704486847, 0.002222154289484024, 0.007952973246574402, 0.009005572646856308, 0.006983913481235504, 0.0041602738201618195, 0.0019700825214385986, 0.0007474981248378754, 0.00022577494382858276, 5.327537655830383e-05, 9.492039680480957e-06, 1.2032687664031982e-06, 9.685754776000977e-08, 3.725290298461914e-09]))), (31, 3, 3, false, Some((&[-1.0, -24.0, -273.0, -1952.0, -9801.0, -36504.0, -103545.0, -224640.0, -363285.0, -394680.0, -148005.0, 430560.0, 1107795.0, 1415880.0, 1002915.0, 0.0, -1002915.0, -1415880.0, -1107795.0, -430560.0, 148005.0, 394680.0, 363285.0, 224640.0, 103545.0, 36504.0, 9801.0, 1952.0, 273.0, 24.0, 1.0], &[-1.0, -24.0, -273.0, -1952.0, -9801.0, -36504.0, -103545.0, -224640.0, -363285.0, -394680.0, -148005.0, 430560.0, 1107795.0, 1415880.0, 1002915.0, 0.0, -1002915.0, -1415880.0, -1107795.0, -430560.0, 148005.0, 394680.0, 363285.0, 224640.0, 103545.0, 36504.0, 9801.0, 1952.0, 273.0, 24.0, 1.0]))), (31, 3, 3, true, Some((&[-7.450580596923828e-09, -1.7881393432617188e-07, -2.034008502960205e-06, -1.4543533325195312e-05, -7.302314043045044e-05, -0.0002719759941101074, -0.0007714703679084778, -0.0016736984252929688, -0.002706684172153473, -0.0029405951499938965, -0.0011027231812477112, 0.0032079219818115234, 0.008253715932369232, 0.01054912805557251, 0.007472299039363861, 0.0, -0.007472299039363861, -0.01054912805557251, -0.008253715932369232, -0.0032079219818115234, 0.0011027231812477112, 0.0029405951499938965, 0.002706684172153473, 0.0016736984252929688, 0.0007714703679084778, 0.0002719759941101074, 7.302314043045044e-05, 1.4543533325195312e-05, 2.034008502960205e-06, 1.7881393432617188e-07, 7.450580596923828e-09], &[-7.450580596923828e-09, -1.7881393432617188e-07, -2.034008502960205e-06, -1.4543533325195312e-05, -7.302314043045044e-05, -0.0002719759941101074, -0.0007714703679084778, -0.0016736984252929688, -0.002706684172153473, -0.0029405951499938965, -0.0011027231812477112, 0.0032079219818115234, 0.008253715932369232, 0.01054912805557251, 0.007472299039363861, 0.0, -0.007472299039363861, -0.01054912805557251, -0.008253715932369232, -0.0032079219818115234, 0.0011027231812477112, 0.0029405951499938965, 0.002706684172153473, 0.0016736984252929688, 0.0007714703679084778, 0.0002719759941101074, 7.302314043045044e-05, 1.4543533325195312e-05, 2.034008502960205e-06, 1.7881393432617188e-07, 7.450580596923828e-09]))), (33, 0, 0, false, None), (33, 0, 0, true, None), (33, 0, 1, false, None), (33, 0, 1, true, None), (33, 0, 2, false, None), (33, 0, 2, true, None), (33, 0, 3, false, None), (33, 0, 3, true, None), (33, 1, 0, false, None), (33, 1, 0, true, None), (33, 1, 1, false, None), (33, 1, 1, true, None), (33, 1, 2, false, None), (33, 1, 2, true, None), (33, 1, 3, false, None), (33, 1, 3, true, None), (33, 2, 0, false, None), (33, 2, 0, true, None), (33, 2, 1, false, None), (33, 2, 1, true, None), (33, 2, 2, false, None), (33, 2, 2, true, None), (33, 2, 3, false, None), (33, 2, 3, true, None), (33, 3, 0, false, None), (33, 3, 0, true, None), (33, 3, 1, false, None), (33, 3, 1, true, None), (33, 3, 2, false, None), (33, 3, 2, true, None), (33, 3, 3, false, None), (33, 3, 3, true, None)];
    /// `sobel_f32_12x40_dx1_dy0_k9`.
    #[rustfmt::skip]
    pub const SOBEL_F32_12X40_DX1_DY0_K9: [f32; 480] = [0.0, 171440.0, 297856.0, 213872.0, -33280.0, -146944.0, -27648.0, 74752.0, -56832.0, -223232.0, -100352.0, 174080.0, 246784.0, 108032.0, -54784.0, -100352.0, 37888.0, 221696.0, 241152.0, 124416.0, 46592.0, 45056.0, 14336.0, -110080.0, -259072.0, -318464.0, -267264.0, -108032.0, 198656.0, 487424.0, 401408.0, -19456.0, -239616.0, -78336.0, 59904.0, 72704.0, 234352.0, 424320.0, 330160.0, 0.0, 0.0, 143132.0, 236896.0, 145612.0, -69376.0, -143104.0, -4352.0, 101632.0, -31488.0, -205568.0, -98560.0, 157952.0, 223232.0, 101120.0, -35328.0, -94464.0, -12800.0, 142848.0, 191232.0, 104704.0, 30720.0, 48384.0, 67840.0, -20480.0, -171264.0, -244992.0, -209408.0, -93440.0, 132096.0, 355840.0, 296192.0, -17664.0, -155904.0, -768.0, 81664.0, 27648.0, 126156.0, 299360.0, 253212.0, 0.0, 0.0, 75368.0, 81472.0, -31096.0, -160768.0, -130816.0, 56832.0, 171520.0, 33024.0, -167936.0, -112640.0, 100096.0, 167936.0, 102912.0, 29184.0, -58624.0, -100608.0, -19968.0, 76032.0, 58368.0, -1280.0, 39168.0, 137472.0, 128512.0, 7936.0, -78592.0, -90624.0, -75264.0, -16896.0, 62976.0, 56576.0, -10496.0, 35328.0, 163072.0, 128512.0, -47872.0, -93816.0, 11072.0, 61800.0, 0.0, 0.0, -92.0, -98400.0, -231692.0, -253696.0, -102144.0, 139264.0, 262912.0, 115456.0, -130304.0, -155648.0, 10496.0, 117760.0, 131584.0, 102912.0, -12288.0, -146944.0, -145408.0, -38656.0, 7680.0, -17408.0, 26880.0, 146688.0, 191232.0, 122624.0, 30976.0, -43008.0, -100352.0, -140544.0, -165888.0, -133632.0, 2048.0, 177152.0, 250880.0, 148224.0, -66048.0, -234764.0, -244064.0, -132188.0, 0.0, 0.0, -54272.0, -222720.0, -356096.0, -286976.0, -46080.0, 229888.0, 356864.0, 200448.0, -86784.0, -187136.0, -56576.0, 93184.0, 143360.0, 96512.0, -29440.0, -161024.0, -191232.0, -110848.0, -29440.0, -256.0, 59648.0, 165632.0, 200448.0, 119808.0, -10752.0, -116224.0, -154880.0, -168704.0, -195072.0, -151040.0, 1024.0, 131328.0, 147712.0, 94976.0, -22016.0, -205056.0, -301824.0, -204544.0, 0.0, 0.0, -68608.0, -253184.0, -368128.0, -246528.0, 34304.0, 315648.0, 430080.0, 268288.0, -22528.0, -153344.0, -64256.0, 62720.0, 80128.0, -2304.0, -94208.0, -152320.0, -175360.0, -134912.0, -48640.0, 24320.0, 105984.0, 202496.0, 209408.0, 80128.0, -86784.0, -167680.0, -146432.0, -114944.0, -109824.0, -77568.0, -35072.0, -43264.0, -52992.0, -512.0, 26624.0, -58368.0, -151296.0, -123904.0, 0.0, 0.0, -59648.0, -224768.0, -312576.0, -167936.0, 120320.0, 379904.0, 452608.0, 288000.0, 56064.0, -46336.0, -35584.0, -27392.0, -59904.0, -92416.0, -83456.0, -75264.0, -116736.0, -138752.0, -81152.0, 3840.0, 88320.0, 176896.0, 191744.0, 78080.0, -60672.0, -92416.0, -45056.0, -36096.0, -67072.0, -68864.0, -69376.0, -102400.0, -105728.0, -50944.0, 20736.0, 76288.0, 79616.0, 36096.0, 0.0, 0.0, -61440.0, -194048.0, -251904.0, -101888.0, 182784.0, 410112.0, 418304.0, 249600.0, 120832.0, 86016.0, -7424.0, -168960.0, -228608.0, -119552.0, 37632.0, 77056.0, -32768.0, -147712.0, -141056.0, -55552.0, 28928.0, 110848.0, 153344.0, 88576.0, -14080.0, -19712.0, 42496.0, 20992.0, -91904.0, -132352.0, -35584.0, 77056.0, 76288.0, -27904.0, -49408.0, 121088.0, 265728.0, 192512.0, 0.0, 0.0, -63652.0, -158880.0, -209652.0, -90368.0, 185344.0, 396544.0, 354560.0, 187648.0, 148480.0, 171008.0, 11264.0, -261632.0, -342272.0, -138752.0, 128256.0, 201216.0, 50432.0, -128768.0, -158464.0, -72448.0, 7936.0, 72192.0, 114432.0, 57088.0, -50688.0, -49408.0, 45312.0, 39424.0, -107520.0, -162048.0, 36864.0, 289280.0, 277760.0, 17920.0, -104448.0, 114956.0, 354656.0, 288860.0, 0.0, 0.0, -22632.0, -78912.0, -173448.0, -138496.0, 115200.0, 330240.0, 281088.0, 144896.0, 150016.0, 174592.0, 20224.0, -222208.0, -317184.0, -174592.0, 70912.0, 192512.0, 105984.0, -48896.0, -89600.0, -18688.0, 31232.0, 35584.0, 36352.0, -3840.0, -63744.0, -36352.0, 41728.0, 28672.0, -75776.0, -111616.0, 40448.0, 253184.0, 256512.0, 48640.0, -47360.0, 128120.0, 328640.0, 277656.0, 0.0, 0.0, 53476.0, 28832.0, -136908.0, -203008.0, 18432.0, 236800.0, 208128.0, 130304.0, 153600.0, 135168.0, 16640.0, -103680.0, -184832.0, -186624.0, -62208.0, 92160.0, 125696.0, 42496.0, -7168.0, 38656.0, 52736.0, -26880.0, -80384.0, -43264.0, 40448.0, 113664.0, 95488.0, 9216.0, -27136.0, -30976.0, -38400.0, 3840.0, 56064.0, 66304.0, 92672.0, 164660.0, 226976.0, 182756.0, 0.0, 0.0, 93264.0, 81024.0, -119664.0, -231424.0, -26624.0, 190464.0, 174080.0, 128512.0, 158720.0, 113664.0, 11776.0, -41472.0, -107520.0, -181248.0, -126464.0, 35840.0, 127488.0, 79360.0, 22528.0, 56832.0, 57856.0, -61952.0, -140288.0, -52224.0, 118272.0, 215040.0, 135168.0, 0.0, -5120.0, 6656.0, -88576.0, -141312.0, -60416.0, 73216.0, 167936.0, 183952.0, 168576.0, 125520.0, 0.0];
    /// `sobel_f32_12x40_dx0_dy2_k1`.
    #[rustfmt::skip]
    pub const SOBEL_F32_12X40_DX0_DY2_K1: [f32; 480] = [222.0, 228.0, -278.0, 240.0, 246.0, -260.0, 258.0, 264.0, 270.0, -236.0, -230.0, -224.0, -218.0, -212.0, 306.0, -200.0, 318.0, -188.0, -182.0, 336.0, -170.0, -164.0, -158.0, -152.0, 366.0, -140.0, -134.0, -128.0, -122.0, -116.0, 402.0, -104.0, 414.0, -92.0, 426.0, 432.0, -74.0, -68.0, -62.0, -56.0, 0.0, -256.0, 256.0, -256.0, -256.0, 256.0, -256.0, -256.0, -256.0, 256.0, 256.0, 256.0, 256.0, 256.0, -256.0, 256.0, -256.0, 0.0, 0.0, -256.0, 0.0, 0.0, 0.0, 256.0, -256.0, 256.0, 0.0, 256.0, 256.0, 0.0, -256.0, 0.0, -256.0, 0.0, -256.0, -256.0, 0.0, 0.0, 0.0, 0.0, -256.0, 256.0, 0.0, 256.0, 256.0, -256.0, 256.0, 256.0, 256.0, -256.0, -256.0, -256.0, -256.0, -256.0, 0.0, -256.0, 256.0, 256.0, 256.0, 0.0, 256.0, 256.0, 0.0, -256.0, 0.0, -256.0, 256.0, -256.0, -256.0, 256.0, 0.0, 0.0, 0.0, 256.0, 0.0, 0.0, 256.0, 0.0, 0.0, 0.0, 256.0, 0.0, -256.0, -256.0, -256.0, 256.0, -256.0, -256.0, -256.0, 256.0, 256.0, 256.0, 0.0, 256.0, 256.0, 256.0, -256.0, -256.0, -256.0, 256.0, -256.0, -256.0, 256.0, 0.0, 0.0, 0.0, -256.0, 0.0, 0.0, -256.0, 0.0, 0.0, 0.0, -256.0, 0.0, 0.0, -256.0, 0.0, 0.0, 0.0, -256.0, -256.0, 256.0, 256.0, 256.0, -256.0, 256.0, 256.0, 256.0, -256.0, -256.0, -256.0, 256.0, -256.0, -256.0, -256.0, 0.0, 256.0, 0.0, -256.0, 0.0, 0.0, -256.0, 256.0, 256.0, 256.0, 0.0, 0.0, 0.0, 0.0, 0.0, 256.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 256.0, 256.0, -256.0, -256.0, -256.0, 256.0, -256.0, -256.0, -256.0, 256.0, 256.0, 256.0, -256.0, 256.0, 256.0, 0.0, 256.0, -256.0, 256.0, 0.0, 256.0, 256.0, 0.0, -256.0, -256.0, -256.0, 0.0, 256.0, 256.0, 0.0, 256.0, -256.0, 256.0, 0.0, 0.0, 0.0, 0.0, 0.0, 256.0, 0.0, -256.0, -256.0, 256.0, 256.0, 256.0, -256.0, 256.0, 256.0, 256.0, -256.0, -256.0, -256.0, 256.0, -256.0, -256.0, 256.0, -256.0, 0.0, -256.0, 256.0, -256.0, -256.0, 256.0, 0.0, 0.0, 0.0, 256.0, -256.0, -256.0, 256.0, -256.0, 0.0, -256.0, 0.0, 256.0, 256.0, 0.0, 256.0, -256.0, 0.0, 256.0, 256.0, -256.0, -256.0, -256.0, 256.0, -256.0, -256.0, -256.0, 0.0, 256.0, 256.0, -256.0, 0.0, 0.0, -256.0, 256.0, 256.0, 256.0, -256.0, 0.0, 0.0, -256.0, 0.0, 256.0, 0.0, -256.0, 0.0, 0.0, -256.0, 0.0, 0.0, 0.0, 256.0, -256.0, -256.0, 0.0, -256.0, 0.0, 256.0, 0.0, -256.0, 256.0, 256.0, 256.0, -256.0, 256.0, 256.0, 256.0, 256.0, -256.0, -256.0, 256.0, 256.0, 256.0, 0.0, -256.0, -256.0, -256.0, 0.0, 256.0, 256.0, 0.0, 256.0, -256.0, 256.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -256.0, 0.0, 0.0, 0.0, 0.0, 0.0, -256.0, -256.0, 256.0, -256.0, 0.0, -256.0, 256.0, -256.0, -256.0, -256.0, -256.0, 256.0, 0.0, -256.0, -256.0, -256.0, 256.0, 0.0, 0.0, 0.0, 256.0, -256.0, -256.0, 256.0, -256.0, 0.0, -256.0, 0.0, 256.0, 256.0, 0.0, 256.0, 256.0, 0.0, 0.0, 0.0, 0.0, 256.0, 0.0, 0.0, 0.0, 256.0, -256.0, 256.0, -256.0, 256.0, -256.0, 256.0, 256.0, 0.0, 256.0, -256.0, 256.0, 0.0, 256.0, 256.0, -256.0, 256.0, 256.0, 256.0, -256.0, 0.0, 0.0, -256.0, 0.0, 0.0, 0.0, 256.0, -256.0, -256.0, 0.0, -256.0, -256.0, 256.0, 0.0, 0.0, 0.0, -256.0, 0.0, 0.0, 0.0, -222.0, 284.0, -234.0, 272.0, -246.0, 260.0, -258.0, -264.0, 242.0, -276.0, 230.0, -288.0, 218.0, -300.0, -306.0, 200.0, -318.0, -324.0, -330.0, 176.0, 170.0, 164.0, 158.0, 152.0, 146.0, 140.0, -378.0, 128.0, 122.0, 116.0, 110.0, 104.0, -414.0, 92.0, 86.0, 80.0, 74.0, 68.0, 62.0, 56.0];
    /// `sobel_f32_12x40_dx1_dy1_k1`.
    #[rustfmt::skip]
    pub const SOBEL_F32_12X40_DX1_DY1_K1: [f32; 480] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -244.0, 12.0, 12.0, 12.0, 12.0, 12.0, 12.0, 12.0, 12.0, 12.0, 12.0, 12.0, 12.0, 12.0, 12.0, -244.0, -244.0, 268.0, 12.0, -244.0, 12.0, 268.0, 268.0, 12.0, -244.0, 12.0, 268.0, -244.0, 12.0, 12.0, 12.0, 12.0, 12.0, 268.0, -244.0, -244.0, 12.0, 12.0, 0.0, 0.0, 268.0, 12.0, -244.0, 12.0, 12.0, 12.0, 12.0, 12.0, 12.0, 12.0, 12.0, 12.0, -244.0, 12.0, 268.0, 12.0, 12.0, -244.0, 12.0, 268.0, -244.0, 12.0, 12.0, 12.0, 268.0, 12.0, 12.0, 12.0, -244.0, -244.0, 12.0, 268.0, 12.0, -244.0, 268.0, 12.0, -244.0, 12.0, 0.0, 0.0, 12.0, -244.0, 12.0, 12.0, 12.0, 12.0, 12.0, 12.0, 12.0, 12.0, -244.0, 12.0, 268.0, 12.0, 12.0, 12.0, 12.0, 12.0, 12.0, 12.0, 12.0, -244.0, -244.0, 12.0, 268.0, 12.0, -244.0, 268.0, 12.0, -244.0, 12.0, 268.0, 12.0, -244.0, 268.0, 12.0, -244.0, 12.0, 0.0, 0.0, 12.0, 12.0, 12.0, 12.0, 12.0, 12.0, 12.0, 12.0, 12.0, 12.0, 12.0, 12.0, 12.0, 12.0, -244.0, 12.0, 12.0, 12.0, 12.0, -244.0, 268.0, 268.0, 12.0, 12.0, -244.0, -244.0, 12.0, 12.0, 12.0, 268.0, 12.0, -244.0, 12.0, 12.0, 12.0, 12.0, 12.0, 12.0, 0.0, 0.0, 12.0, 12.0, 12.0, 12.0, 12.0, 12.0, 12.0, 12.0, 12.0, 12.0, 12.0, 12.0, 12.0, -244.0, 12.0, 268.0, 12.0, -244.0, 12.0, 268.0, -244.0, 12.0, 268.0, 12.0, -244.0, 12.0, 268.0, -244.0, 12.0, 268.0, 12.0, -244.0, -244.0, 12.0, 12.0, 12.0, 268.0, 12.0, 0.0, 0.0, 12.0, 12.0, 12.0, 12.0, 12.0, 12.0, 12.0, 12.0, 12.0, 12.0, 12.0, 12.0, 12.0, 12.0, 12.0, -244.0, 12.0, 268.0, 12.0, 12.0, 12.0, -244.0, -244.0, 12.0, 268.0, 268.0, 12.0, 12.0, 12.0, -244.0, 12.0, 12.0, 12.0, 268.0, -244.0, 12.0, 268.0, -244.0, 0.0, 0.0, 12.0, 12.0, 12.0, 12.0, 12.0, 12.0, 12.0, -244.0, 12.0, 268.0, 12.0, -244.0, -244.0, 268.0, 268.0, 12.0, 12.0, 12.0, -244.0, -244.0, 268.0, 12.0, 12.0, 12.0, 12.0, 12.0, -244.0, 268.0, 12.0, -244.0, 12.0, 268.0, 268.0, 12.0, -244.0, 12.0, 12.0, 12.0, 0.0, 0.0, -244.0, 12.0, 12.0, 12.0, 12.0, 12.0, 12.0, 12.0, 12.0, 12.0, 12.0, 12.0, 12.0, -244.0, 12.0, 268.0, 12.0, -244.0, 12.0, 268.0, -244.0, 12.0, 268.0, 12.0, -244.0, -244.0, 12.0, 12.0, 12.0, 12.0, 12.0, 268.0, 12.0, -244.0, 12.0, 12.0, 12.0, 268.0, 0.0, 0.0, 12.0, 268.0, 12.0, -244.0, 12.0, 12.0, 12.0, 12.0, 12.0, -244.0, 12.0, 268.0, 12.0, 12.0, -244.0, -244.0, 12.0, 268.0, 268.0, 12.0, 12.0, 12.0, -244.0, 12.0, 12.0, 12.0, 268.0, -244.0, 12.0, 268.0, -244.0, -244.0, 12.0, 12.0, 268.0, 12.0, -244.0, 12.0, 0.0, 0.0, 12.0, 12.0, 12.0, 12.0, 12.0, 12.0, -244.0, 12.0, 268.0, 12.0, -244.0, 12.0, 268.0, 12.0, 12.0, 12.0, 12.0, 12.0, -244.0, -244.0, 268.0, 12.0, -244.0, 12.0, 268.0, 268.0, 12.0, -244.0, 12.0, 268.0, 12.0, -244.0, -244.0, 12.0, 268.0, 12.0, -244.0, 12.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    /// `laplacian_f32_12x40_k7`.
    #[rustfmt::skip]
    pub const LAPLACIAN_F32_12X40_K7: [f32; 480] = [17888.0, 21984.0, 14512.0, -9216.0, -14080.0, 1536.0, 11008.0, 5120.0, -8960.0, 1536.0, 28416.0, 21504.0, 4352.0, 3584.0, 768.0, 8192.0, 12544.0, -9728.0, -29952.0, -29696.0, -25344.0, -28160.0, -22784.0, -5120.0, 11520.0, 22016.0, 24320.0, 32768.0, 44288.0, 27136.0, -14592.0, -28672.0, 9472.0, 33280.0, 13056.0, 15360.0, 23808.0, -9904.0, -35040.0, -34528.0, 13024.0, 19200.0, 15376.0, -5632.0, -10240.0, 3072.0, 10752.0, 4096.0, -10752.0, -1536.0, 23040.0, 12800.0, -6656.0, -4608.0, -4096.0, 3072.0, 16384.0, 11264.0, -3584.0, -7680.0, -1024.0, 1024.0, -5120.0, -12288.0, -8704.0, 7168.0, 14848.0, 18432.0, 27648.0, 17408.0, -17408.0, -30720.0, 2048.0, 19456.0, -4608.0, -512.0, 19968.0, -272.0, -22784.0, -24288.0, 4912.0, 7568.0, 3480.0, -7168.0, -4736.0, 5888.0, 10368.0, 2560.0, -13440.0, -6912.0, 13952.0, 2048.0, -16000.0, -5888.0, -896.0, -4608.0, 8064.0, 23296.0, 20608.0, 11776.0, 16256.0, 26368.0, 17024.0, -10752.0, -22656.0, -13056.0, -12672.0, -19968.0, -14976.0, -9472.0, -15744.0, -16896.0, -2688.0, -3840.0, -27520.0, -23552.0, 3456.0, 6376.0, -4112.0, -7088.0, -7424.0, -13312.0, -19328.0, -12800.0, 0.0, 8192.0, 10240.0, 2048.0, -14336.0, -10240.0, 10240.0, 8192.0, -512.0, 8192.0, 5120.0, -13824.0, -14848.0, 0.0, 4096.0, -5120.0, -7680.0, 6144.0, 15360.0, 10752.0, 6656.0, -4096.0, -22528.0, -30720.0, -30208.0, -20480.0, 3584.0, 19968.0, 9216.0, -13824.0, -27648.0, -29696.0, -19968.0, -384.0, 10240.0, 9984.0, -13312.0, -22528.0, -25088.0, -7680.0, 6144.0, 9728.0, 10240.0, 2048.0, -14336.0, -12288.0, 8192.0, 16896.0, 14336.0, 9728.0, -2560.0, -14848.0, -15360.0, -7680.0, -2048.0, -5632.0, -7680.0, 1536.0, 6656.0, 7680.0, 11264.0, 4608.0, 2048.0, 12800.0, 11776.0, 10240.0, 28160.0, 38400.0, 19456.0, -1024.0, -1536.0, -9216.0, -15872.0, 8960.0, 30208.0, 31232.0, -1792.0, -12800.0, -16512.0, 0.0, 9728.0, 10240.0, 9728.0, 0.0, -17920.0, -17920.0, 0.0, 9216.0, 4096.0, -8192.0, -11776.0, -1024.0, 3584.0, 3072.0, 11776.0, 14848.0, 10752.0, 11264.0, 512.0, -19456.0, -25088.0, -12800.0, 12288.0, 31232.0, 30720.0, 26624.0, 20480.0, 8704.0, 6656.0, 21504.0, 36864.0, 28672.0, 15872.0, 24960.0, 34304.0, 34048.0, 11776.0, -1536.0, -9984.0, 2560.0, 10240.0, 10240.0, 8192.0, -4096.0, -20480.0, -18432.0, -6144.0, -4096.0, -10752.0, -19968.0, -15872.0, 2048.0, 8192.0, 5632.0, 10752.0, 9216.0, -2048.0, -3584.0, -3072.0, -13312.0, -19968.0, -12800.0, -4096.0, -8192.0, -14848.0, -12288.0, -17408.0, -28672.0, -14336.0, 18432.0, 31744.0, 26624.0, 19456.0, 7168.0, 3584.0, 8192.0, 15104.0, 4608.0, -1920.0, 8192.0, 13824.0, 12288.0, 6656.0, -6144.0, -10752.0, 0.0, -1536.0, -14336.0, -11264.0, -512.0, 2560.0, -2048.0, -9728.0, -13312.0, -9728.0, -3584.0, -3072.0, -1536.0, 8704.0, 14336.0, 10240.0, 3072.0, -8192.0, -23040.0, -36864.0, -37376.0, -22528.0, -13824.0, -12288.0, -13312.0, -22528.0, -13824.0, 0.0, -20352.0, -30208.0, -20736.0, 0.0, 0.0, 3072.0, 10240.0, 16384.0, 15872.0, 4096.0, -11776.0, -6144.0, 12288.0, 0.0, -24576.0, -14336.0, 16896.0, 29184.0, 9728.0, -18944.0, -31232.0, -21504.0, 512.0, 11264.0, 10752.0, 14848.0, 9728.0, -4608.0, -4096.0, 9728.0, 16384.0, 3072.0, -6144.0, 16384.0, 34304.0, 10752.0, -31744.0, -50688.0, -20992.0, 9216.0, -13056.0, -36352.0, -35328.0, -12336.0, -5008.0, -3352.0, -7168.0, 6784.0, 16640.0, 384.0, -18944.0, -11648.0, 4864.0, -3712.0, -19968.0, -16768.0, 2816.0, 22912.0, 22528.0, 4736.0, -7424.0, -4224.0, 4608.0, 640.0, -8448.0, -6784.0, -12288.0, -25472.0, -13056.0, 18304.0, 30720.0, 22656.0, 17152.0, 27520.0, 40960.0, 24192.0, -14080.0, -24704.0, 1536.0, 21120.0, 5784.0, -18928.0, -27472.0, -992.0, 5888.0, -5008.0, -23040.0, -1536.0, 17920.0, 1536.0, -8704.0, 4608.0, 7168.0, -2560.0, 2048.0, 3072.0, -7680.0, -3072.0, 10752.0, 14848.0, 9728.0, 2048.0, 2048.0, 2048.0, -9728.0, -12800.0, 0.0, 4608.0, 5120.0, 4096.0, -10240.0, -8192.0, 3072.0, -9216.0, -9728.0, 5632.0, 8704.0, 11776.0, 10240.0, 3584.0, 7312.0, 4864.0, -2080.0, 9504.0, 15392.0, -1072.0, -24576.0, -1280.0, 19968.0, 4352.0, 3072.0, 22272.0, 14848.0, -768.0, 14336.0, 19200.0, -5632.0, -15104.0, -3072.0, 5888.0, 2560.0, -6912.0, 0.0, 15104.0, 5632.0, -2816.0, 19456.0, 33536.0, 20992.0, -6912.0, -38912.0, -29952.0, -8704.0, -33536.0, -44032.0, -12544.0, 14848.0, 25856.0, 9216.0, -10496.0, 4144.0, 16096.0, 12256.0];
}

// ---------------------------------------------------------------------------------------
// imgproc_median_blur.py (#230): which (depth, channels, ksize) medianBlur accepts, and
// outputs on the wide pattern (checksums sum((i+1)*v) mod 2^32, two full outputs).
// ---------------------------------------------------------------------------------------

mod ocv_median_blur {
    /// `acceptance`: (depth, channels, ksize, accepted).
    #[rustfmt::skip]
    pub const ACCEPTANCE: &[(&str, usize, i32, bool)] = &[("u8", 1, -1, false), ("u8", 1, 0, false), ("u8", 1, 1, true), ("u8", 1, 2, false), ("u8", 1, 3, true), ("u8", 1, 5, true), ("u8", 1, 7, true), ("u8", 1, 9, true), ("u8", 2, -1, false), ("u8", 2, 0, false), ("u8", 2, 1, true), ("u8", 2, 2, false), ("u8", 2, 3, true), ("u8", 2, 5, true), ("u8", 2, 7, false), ("u8", 2, 9, false), ("u8", 3, -1, false), ("u8", 3, 0, false), ("u8", 3, 1, true), ("u8", 3, 2, false), ("u8", 3, 3, true), ("u8", 3, 5, true), ("u8", 3, 7, true), ("u8", 3, 9, true), ("u8", 4, -1, false), ("u8", 4, 0, false), ("u8", 4, 1, true), ("u8", 4, 2, false), ("u8", 4, 3, true), ("u8", 4, 5, true), ("u8", 4, 7, true), ("u8", 4, 9, true), ("i8", 1, -1, false), ("i8", 1, 0, false), ("i8", 1, 1, true), ("i8", 1, 2, false), ("i8", 1, 3, false), ("i8", 1, 5, false), ("i8", 1, 7, false), ("i8", 1, 9, false), ("i8", 2, -1, false), ("i8", 2, 0, false), ("i8", 2, 1, true), ("i8", 2, 2, false), ("i8", 2, 3, false), ("i8", 2, 5, false), ("i8", 2, 7, false), ("i8", 2, 9, false), ("i8", 3, -1, false), ("i8", 3, 0, false), ("i8", 3, 1, true), ("i8", 3, 2, false), ("i8", 3, 3, false), ("i8", 3, 5, false), ("i8", 3, 7, false), ("i8", 3, 9, false), ("i8", 4, -1, false), ("i8", 4, 0, false), ("i8", 4, 1, true), ("i8", 4, 2, false), ("i8", 4, 3, false), ("i8", 4, 5, false), ("i8", 4, 7, false), ("i8", 4, 9, false), ("u16", 1, -1, false), ("u16", 1, 0, false), ("u16", 1, 1, true), ("u16", 1, 2, false), ("u16", 1, 3, true), ("u16", 1, 5, true), ("u16", 1, 7, false), ("u16", 1, 9, false), ("u16", 2, -1, false), ("u16", 2, 0, false), ("u16", 2, 1, true), ("u16", 2, 2, false), ("u16", 2, 3, true), ("u16", 2, 5, true), ("u16", 2, 7, false), ("u16", 2, 9, false), ("u16", 3, -1, false), ("u16", 3, 0, false), ("u16", 3, 1, true), ("u16", 3, 2, false), ("u16", 3, 3, true), ("u16", 3, 5, true), ("u16", 3, 7, false), ("u16", 3, 9, false), ("u16", 4, -1, false), ("u16", 4, 0, false), ("u16", 4, 1, true), ("u16", 4, 2, false), ("u16", 4, 3, true), ("u16", 4, 5, true), ("u16", 4, 7, false), ("u16", 4, 9, false), ("i16", 1, -1, false), ("i16", 1, 0, false), ("i16", 1, 1, true), ("i16", 1, 2, false), ("i16", 1, 3, true), ("i16", 1, 5, true), ("i16", 1, 7, false), ("i16", 1, 9, false), ("i16", 2, -1, false), ("i16", 2, 0, false), ("i16", 2, 1, true), ("i16", 2, 2, false), ("i16", 2, 3, true), ("i16", 2, 5, true), ("i16", 2, 7, false), ("i16", 2, 9, false), ("i16", 3, -1, false), ("i16", 3, 0, false), ("i16", 3, 1, true), ("i16", 3, 2, false), ("i16", 3, 3, true), ("i16", 3, 5, true), ("i16", 3, 7, false), ("i16", 3, 9, false), ("i16", 4, -1, false), ("i16", 4, 0, false), ("i16", 4, 1, true), ("i16", 4, 2, false), ("i16", 4, 3, true), ("i16", 4, 5, true), ("i16", 4, 7, false), ("i16", 4, 9, false), ("i32", 1, -1, false), ("i32", 1, 0, false), ("i32", 1, 1, true), ("i32", 1, 2, false), ("i32", 1, 3, false), ("i32", 1, 5, false), ("i32", 1, 7, false), ("i32", 1, 9, false), ("i32", 2, -1, false), ("i32", 2, 0, false), ("i32", 2, 1, true), ("i32", 2, 2, false), ("i32", 2, 3, false), ("i32", 2, 5, false), ("i32", 2, 7, false), ("i32", 2, 9, false), ("i32", 3, -1, false), ("i32", 3, 0, false), ("i32", 3, 1, true), ("i32", 3, 2, false), ("i32", 3, 3, false), ("i32", 3, 5, false), ("i32", 3, 7, false), ("i32", 3, 9, false), ("i32", 4, -1, false), ("i32", 4, 0, false), ("i32", 4, 1, true), ("i32", 4, 2, false), ("i32", 4, 3, false), ("i32", 4, 5, false), ("i32", 4, 7, false), ("i32", 4, 9, false), ("f32", 1, -1, false), ("f32", 1, 0, false), ("f32", 1, 1, true), ("f32", 1, 2, false), ("f32", 1, 3, true), ("f32", 1, 5, true), ("f32", 1, 7, false), ("f32", 1, 9, false), ("f32", 2, -1, false), ("f32", 2, 0, false), ("f32", 2, 1, true), ("f32", 2, 2, false), ("f32", 2, 3, true), ("f32", 2, 5, true), ("f32", 2, 7, false), ("f32", 2, 9, false), ("f32", 3, -1, false), ("f32", 3, 0, false), ("f32", 3, 1, true), ("f32", 3, 2, false), ("f32", 3, 3, true), ("f32", 3, 5, true), ("f32", 3, 7, false), ("f32", 3, 9, false), ("f32", 4, -1, false), ("f32", 4, 0, false), ("f32", 4, 1, true), ("f32", 4, 2, false), ("f32", 4, 3, true), ("f32", 4, 5, true), ("f32", 4, 7, false), ("f32", 4, 9, false), ("f64", 1, -1, false), ("f64", 1, 0, false), ("f64", 1, 1, true), ("f64", 1, 2, false), ("f64", 1, 3, false), ("f64", 1, 5, false), ("f64", 1, 7, false), ("f64", 1, 9, false), ("f64", 2, -1, false), ("f64", 2, 0, false), ("f64", 2, 1, true), ("f64", 2, 2, false), ("f64", 2, 3, false), ("f64", 2, 5, false), ("f64", 2, 7, false), ("f64", 2, 9, false), ("f64", 3, -1, false), ("f64", 3, 0, false), ("f64", 3, 1, true), ("f64", 3, 2, false), ("f64", 3, 3, false), ("f64", 3, 5, false), ("f64", 3, 7, false), ("f64", 3, 9, false), ("f64", 4, -1, false), ("f64", 4, 0, false), ("f64", 4, 1, true), ("f64", 4, 2, false), ("f64", 4, 3, false), ("f64", 4, 5, false), ("f64", 4, 7, false), ("f64", 4, 9, false)];
    /// `checksums`: (depth, channels, ksize, checksum) on the 9x70 pattern.
    #[rustfmt::skip]
    pub const CHECKSUMS: &[(&str, usize, i32, u32)] = &[("u8", 1, 1, 25471788), ("u8", 1, 3, 25110733), ("u8", 1, 5, 24617194), ("u8", 1, 7, 24185032), ("u8", 1, 9, 23972009), ("u8", 1, 15, 23085667), ("u8", 1, 21, 22080617), ("u8", 3, 3, 224340280), ("u8", 3, 5, 222000796), ("u8", 3, 7, 221129663), ("u8", 3, 9, 219987311), ("u8", 4, 3, 401018580), ("u8", 4, 5, 399202946), ("u8", 4, 7, 399932966), ("u8", 2, 3, 98399880), ("u8", 2, 5, 96866109), ("u16", 1, 3, 2158491085), ("u16", 1, 5, 2031651562), ("i16", 3, 3, 4194262856), ("i16", 3, 5, 3897148388)];
    /// `u8_9x70_k7`.
    #[rustfmt::skip]
    pub const U8_9X70_K7: [u8; 630] = [77, 77, 80, 80, 80, 80, 80, 80, 116, 116, 116, 116, 125, 116, 125, 133, 109, 133, 133, 189, 189, 145, 117, 145, 117, 113, 113, 93, 113, 113, 101, 101, 101, 80, 101, 101, 147, 147, 179, 185, 180, 182, 182, 191, 187, 173, 69, 99, 94, 94, 84, 116, 113, 116, 149, 116, 93, 93, 81, 110, 148, 94, 141, 148, 148, 148, 141, 91, 91, 91, 77, 80, 80, 80, 80, 80, 80, 83, 116, 116, 116, 116, 125, 124, 125, 133, 121, 125, 133, 159, 145, 124, 117, 124, 117, 101, 101, 93, 111, 111, 101, 101, 109, 101, 109, 109, 129, 129, 157, 180, 180, 180, 173, 184, 179, 173, 143, 133, 99, 99, 84, 116, 104, 116, 149, 133, 113, 115, 110, 125, 148, 110, 125, 148, 148, 148, 117, 94, 91, 91, 95, 95, 104, 104, 104, 104, 92, 103, 116, 116, 116, 116, 125, 116, 125, 124, 117, 124, 124, 123, 123, 121, 117, 123, 117, 105, 107, 101, 107, 107, 101, 104, 109, 104, 109, 109, 119, 119, 149, 157, 157, 169, 169, 179, 173, 173, 143, 133, 104, 99, 69, 109, 99, 113, 149, 133, 116, 133, 125, 139, 148, 129, 139, 148, 148, 141, 129, 109, 104, 91, 111, 111, 111, 111, 104, 104, 103, 106, 116, 116, 116, 125, 133, 125, 133, 133, 124, 124, 124, 123, 123, 123, 124, 124, 117, 117, 117, 111, 113, 111, 109, 109, 109, 111, 114, 109, 114, 118, 135, 151, 153, 157, 157, 170, 163, 169, 143, 130, 109, 99, 67, 104, 94, 113, 133, 139, 133, 149, 139, 139, 148, 139, 139, 148, 141, 139, 139, 119, 119, 117, 111, 123, 123, 126, 145, 149, 149, 142, 123, 137, 135, 134, 134, 134, 134, 131, 125, 124, 123, 121, 121, 123, 125, 124, 127, 138, 138, 138, 131, 147, 127, 127, 127, 127, 125, 119, 118, 129, 135, 145, 149, 149, 149, 163, 153, 163, 143, 123, 109, 99, 61, 99, 94, 113, 133, 150, 150, 157, 153, 156, 157, 141, 139, 139, 129, 129, 129, 119, 139, 145, 120, 120, 120, 120, 104, 106, 106, 120, 123, 123, 135, 134, 135, 135, 135, 134, 125, 124, 124, 117, 117, 117, 124, 124, 127, 138, 153, 147, 131, 125, 125, 125, 125, 121, 121, 120, 119, 129, 129, 130, 145, 145, 143, 156, 143, 156, 143, 119, 104, 94, 53, 99, 95, 114, 133, 153, 156, 168, 156, 156, 139, 139, 129, 120, 117, 117, 117, 117, 117, 141, 120, 120, 120, 120, 104, 106, 106, 120, 120, 120, 120, 120, 104, 124, 131, 131, 124, 124, 124, 124, 124, 117, 117, 124, 124, 124, 138, 131, 111, 120, 120, 120, 121, 120, 120, 127, 129, 145, 129, 129, 145, 143, 130, 145, 130, 149, 133, 117, 103, 53, 49, 99, 99, 119, 113, 156, 167, 179, 168, 157, 138, 139, 125, 109, 120, 109, 104, 104, 83, 83, 120, 120, 120, 95, 60, 60, 60, 106, 120, 109, 120, 120, 109, 131, 131, 124, 124, 124, 117, 124, 117, 117, 109, 117, 107, 105, 107, 107, 104, 107, 107, 120, 121, 120, 120, 151, 173, 151, 120, 120, 149, 135, 120, 133, 117, 143, 130, 114, 103, 45, 45, 104, 104, 124, 109, 156, 173, 184, 173, 168, 129, 138, 120, 120, 129, 119, 85, 83, 60, 60, 120, 120, 120, 82, 60, 60, 60, 106, 120, 109, 109, 109, 104, 104, 109, 104, 109, 109, 109, 124, 109, 109, 109, 107, 107, 107, 107, 107, 104, 120, 120, 120, 147, 120, 127, 188, 188, 188, 135, 120, 149, 130, 117, 120, 104, 130, 117, 113, 93, 45, 45, 109, 109, 124, 109, 109, 179, 189, 177, 177, 104, 120, 120, 120, 138, 120, 73, 73, 60, 60];
    /// `f32_5x24_k5`.
    #[rustfmt::skip]
    pub const F32_5X24_K5: [f32; 120] = [2.25, 12.25, 12.25, 13.0, 13.0, 12.25, 10.5, 9.0, 9.0, 22.0, 24.25, 24.25, 22.0, 24.25, 20.25, 20.25, 26.25, 24.25, 23.75, 40.25, 40.25, 24.25, 23.75, 22.25, 12.25, 12.25, 13.0, 23.75, 24.5, 13.0, 13.0, 13.75, 13.75, 22.0, 24.25, 22.0, 22.0, 24.25, 20.25, 20.25, 26.25, 24.25, 24.25, 35.75, 34.25, 24.25, 29.25, 22.25, 20.75, 20.75, 20.75, 23.75, 19.0, 12.25, 13.0, 16.0, 16.0, 22.0, 24.25, 24.25, 24.25, 26.25, 26.25, 24.0, 24.0, 24.0, 24.0, 23.75, 24.0, 24.0, 23.75, 22.25, 30.75, 24.5, 23.75, 23.75, 19.0, 8.25, 16.0, 16.0, 16.0, 28.5, 27.25, 28.5, 28.5, 31.25, 27.25, 26.5, 24.0, 24.0, 24.0, 22.25, 23.75, 24.0, 22.25, 19.75, 40.0, 38.25, 19.0, 19.0, 10.5, 8.0, 10.5, 16.0, 16.0, 32.25, 32.25, 35.0, 35.0, 39.0, 31.25, 31.25, 24.0, 24.0, 24.0, 22.25, 24.0, 24.0, 22.25, 22.25];
}

// ---------------------------------------------------------------------------------------
// imgproc_bilateral.py (#231): which (depth, channels) bilateralFilter accepts, and full
// outputs on the 9x70 wide pattern (f32: pattern / 4 - 7) for u8 and f32, 1 and 3 channels.
// ---------------------------------------------------------------------------------------

mod ocv_bilateral {
    use purecv::core::types::BorderTypes;
    /// `acceptance`: (depth, channels, accepted).
    #[rustfmt::skip]
    pub const ACCEPTANCE: &[(&str, usize, bool)] = &[("u8", 1, true), ("u8", 2, false), ("u8", 3, true), ("u8", 4, false), ("i8", 1, false), ("i8", 2, false), ("i8", 3, false), ("i8", 4, false), ("u16", 1, false), ("u16", 2, false), ("u16", 3, false), ("u16", 4, false), ("i16", 1, false), ("i16", 2, false), ("i16", 3, false), ("i16", 4, false), ("i32", 1, false), ("i32", 2, false), ("i32", 3, false), ("i32", 4, false), ("f32", 1, true), ("f32", 2, false), ("f32", 3, true), ("f32", 4, false), ("f64", 1, false), ("f64", 2, false), ("f64", 3, false), ("f64", 4, false)];
    /// `outputs` for u8: (channels, d, sigma_color, sigma_space, border, output).
    #[allow(clippy::type_complexity)]
    #[rustfmt::skip]
    pub const U8: &[(usize, i32, f64, f64, BorderTypes, &[u8])] = &[(1, 5, 50.0, 50.0, BorderTypes::Reflect101, &[31, 35, 142, 71, 76, 161, 54, 40, 72, 179, 111, 126, 202, 116, 83, 145, 40, 166, 199, 96, 201, 169, 205, 121, 60, 92, 131, 89, 69, 120, 44, 204, 28, 70, 36, 37, 53, 187, 175, 191, 45, 224, 224, 48, 193, 180, 194, 59, 22, 19, 76, 237, 227, 226, 111, 84, 82, 139, 71, 69, 87, 193, 182, 184, 37, 182, 177, 179, 87, 76, 99, 146, 30, 176, 185, 46, 175, 146, 189, 71, 22, 27, 113, 26, 206, 48, 159, 103, 128, 196, 129, 110, 161, 60, 221, 39, 103, 45, 42, 76, 201, 176, 200, 48, 213, 209, 43, 178, 157, 177, 44, 216, 218, 43, 187, 176, 195, 58, 248, 19, 81, 235, 229, 30, 123, 87, 95, 159, 89, 78, 109, 218, 195, 208, 49, 205, 194, 33, 139, 95, 176, 31, 130, 63, 69, 159, 56, 45, 82, 190, 133, 152, 206, 151, 127, 181, 66, 44, 49, 122, 55, 48, 87, 198, 166, 201, 55, 203, 195, 50, 163, 132, 159, 45, 186, 185, 39, 151, 130, 153, 42, 202, 202, 39, 178, 167, 188, 60, 247, 23, 82, 238, 231, 41, 135, 105, 114, 178, 116, 103, 137, 51, 217, 220, 81, 48, 218, 59, 186, 151, 81, 127, 218, 169, 184, 43, 176, 151, 201, 88, 44, 52, 143, 54, 63, 94, 199, 159, 186, 58, 187, 174, 43, 145, 105, 138, 199, 160, 156, 186, 113, 86, 112, 176, 153, 155, 181, 120, 103, 125, 204, 184, 189, 31, 168, 157, 180, 57, 247, 22, 85, 25, 234, 41, 154, 126, 137, 195, 145, 135, 163, 67, 47, 61, 118, 75, 64, 104, 28, 188, 174, 223, 109, 61, 60, 156, 57, 52, 96, 209, 157, 183, 57, 188, 172, 209, 127, 83, 110, 179, 125, 116, 164, 80, 65, 81, 149, 100, 100, 138, 68, 41, 70, 143, 111, 117, 156, 88, 77, 97, 191, 167, 172, 213, 157, 147, 172, 54, 247, 24, 88, 26, 234, 50, 172, 146, 158, 209, 173, 166, 190, 100, 74, 93, 158, 117, 112, 145, 72, 39, 62, 102, 209, 154, 175, 40, 177, 158, 216, 107, 70, 80, 179, 92, 85, 146, 53, 192, 41, 115, 54, 59, 102, 220, 198, 220, 93, 56, 51, 94, 28, 200, 34, 110, 71, 80, 126, 64, 52, 71, 174, 146, 154, 207, 146, 136, 164, 51, 246, 26, 91, 28, 30, 59, 186, 166, 179, 49, 200, 194, 213, 137, 111, 132, 193, 163, 160, 190, 124, 93, 137, 202, 86, 45, 51, 152, 58, 60, 112, 224, 185, 215, 85, 215, 205, 72, 184, 138, 178, 51, 185, 186, 58, 174, 138, 178, 60, 200, 209, 56, 199, 171, 193, 72, 49, 52, 95, 43, 224, 51, 154, 124, 134, 200, 134, 125, 155, 48, 245, 28, 96, 34, 36, 69, 204, 187, 198, 62, 217, 218, 68, 175, 148, 170, 44, 192, 192, 48, 180, 148, 34, 79, 190, 142, 168, 36, 177, 164, 223, 123, 84, 109, 206, 127, 122, 190, 91, 74, 91, 183, 121, 126, 179, 104, 74, 112, 196, 158, 170, 217, 152, 129, 165, 53, 221, 229, 73, 229, 219, 42, 137, 106, 118, 189, 123, 116, 149, 46, 245, 29, 99, 41, 40, 79, 219, 203, 217, 66, 237, 235, 68, 208, 183, 198, 61, 28, 30, 73, 217, 199, 108, 185, 71, 35, 44, 149, 58, 58, 120, 46, 198, 224, 102, 60, 59, 94, 219, 202, 220, 100, 78, 69, 112, 53, 213, 62, 146, 124, 131, 171, 115, 114, 124, 216, 213, 220, 74, 216, 216, 213, 121, 103, 107, 178, 117, 112, 145, 46, 245, 30, 102, 45, 45, 85, 227, 213, 221, 74, 56, 55, 75, 213, 206, 43, 89, 45, 54, 106, 54, 36]), (1, 9, 30.0, 4.0, BorderTypes::Replicate, &[5, 33, 146, 70, 70, 160, 56, 37, 61, 179, 116, 121, 200, 114, 96, 127, 12, 199, 204, 41, 206, 197, 226, 111, 73, 86, 176, 90, 84, 140, 23, 221, 13, 99, 18, 17, 79, 211, 189, 213, 62, 230, 229, 56, 206, 185, 203, 66, 8, 9, 80, 237, 223, 241, 114, 60, 66, 137, 59, 47, 76, 196, 156, 165, 10, 165, 154, 194, 73, 32, 109, 145, 20, 183, 183, 42, 179, 162, 187, 61, 22, 27, 107, 18, 219, 34, 156, 106, 122, 205, 124, 109, 167, 50, 229, 36, 105, 42, 32, 86, 216, 178, 207, 51, 218, 212, 44, 190, 159, 193, 49, 218, 219, 49, 195, 176, 199, 63, 241, 12, 82, 241, 228, 29, 129, 74, 87, 158, 78, 65, 114, 222, 185, 198, 45, 202, 191, 20, 140, 83, 214, 20, 125, 60, 63, 162, 55, 40, 70, 191, 142, 157, 223, 148, 133, 185, 61, 24, 34, 123, 40, 35, 85, 215, 175, 198, 53, 214, 206, 31, 166, 125, 159, 19, 187, 186, 22, 156, 121, 166, 32, 200, 203, 39, 184, 166, 193, 59, 243, 15, 85, 244, 232, 33, 146, 95, 113, 184, 109, 93, 150, 38, 222, 231, 95, 20, 229, 61, 194, 151, 78, 118, 218, 178, 183, 38, 182, 169, 199, 78, 38, 52, 138, 50, 38, 91, 210, 173, 196, 38, 205, 198, 29, 142, 100, 129, 223, 157, 152, 216, 112, 75, 110, 211, 145, 146, 213, 120, 88, 137, 229, 178, 184, 30, 171, 155, 186, 54, 246, 18, 88, 17, 235, 40, 166, 117, 136, 210, 139, 126, 184, 68, 32, 46, 143, 58, 52, 117, 21, 206, 188, 216, 102, 47, 54, 160, 54, 44, 84, 208, 173, 191, 40, 195, 182, 228, 123, 77, 107, 201, 123, 117, 185, 69, 38, 62, 169, 93, 91, 165, 57, 32, 61, 173, 102, 107, 186, 86, 58, 108, 212, 158, 165, 225, 159, 144, 178, 50, 248, 21, 93, 20, 238, 51, 184, 138, 159, 232, 168, 157, 215, 105, 61, 84, 189, 106, 103, 173, 62, 28, 47, 89, 205, 169, 179, 37, 179, 171, 211, 96, 61, 80, 176, 90, 79, 144, 38, 223, 33, 117, 40, 38, 108, 228, 209, 229, 103, 40, 38, 107, 25, 215, 27, 126, 61, 69, 149, 54, 37, 79, 192, 137, 146, 216, 145, 131, 171, 45, 248, 23, 99, 25, 22, 63, 202, 159, 182, 39, 196, 188, 237, 143, 100, 129, 224, 156, 156, 216, 121, 83, 152, 193, 75, 38, 49, 154, 53, 48, 101, 226, 201, 221, 67, 230, 225, 48, 193, 141, 185, 39, 204, 202, 36, 172, 136, 175, 44, 214, 217, 57, 197, 174, 214, 80, 34, 40, 107, 35, 232, 54, 168, 116, 128, 201, 131, 119, 164, 42, 248, 25, 105, 29, 27, 79, 219, 181, 204, 50, 222, 219, 39, 183, 138, 174, 35, 201, 204, 35, 177, 146, 23, 62, 187, 156, 172, 36, 175, 171, 227, 114, 85, 105, 215, 124, 120, 206, 93, 55, 90, 203, 118, 120, 205, 98, 61, 107, 221, 155, 164, 222, 141, 117, 172, 45, 220, 227, 67, 224, 215, 39, 141, 99, 112, 188, 117, 108, 158, 40, 248, 28, 110, 34, 33, 93, 231, 203, 224, 74, 240, 239, 69, 219, 186, 216, 73, 22, 25, 80, 215, 202, 122, 171, 56, 30, 45, 145, 52, 51, 117, 22, 225, 238, 100, 36, 36, 99, 239, 220, 240, 109, 41, 43, 121, 35, 238, 40, 155, 95, 101, 185, 95, 80, 114, 229, 195, 207, 41, 206, 196, 230, 115, 85, 100, 178, 105, 99, 152, 38, 248, 31, 115, 38, 38, 105, 239, 220, 238, 96, 34, 34, 101, 240, 223, 18, 121, 50, 53, 140, 36, 20]), (1, 0, 25.0, 2.0, BorderTypes::Constant, &[2, 15, 146, 70, 70, 162, 45, 15, 56, 181, 117, 123, 209, 113, 92, 132, 3, 198, 205, 26, 206, 196, 235, 112, 64, 84, 186, 89, 81, 143, 7, 219, 3, 98, 9, 7, 76, 209, 180, 208, 50, 231, 230, 46, 203, 181, 203, 62, 2, 3, 86, 236, 225, 241, 114, 53, 67, 145, 53, 20, 79, 205, 156, 169, 1, 168, 156, 201, 78, 8, 119, 145, 8, 190, 191, 26, 179, 165, 191, 61, 6, 9, 107, 7, 230, 24, 159, 108, 119, 204, 120, 113, 170, 36, 237, 16, 106, 22, 17, 86, 216, 177, 208, 45, 221, 220, 31, 185, 152, 185, 31, 219, 219, 35, 193, 172, 198, 60, 249, 6, 90, 240, 230, 11, 128, 78, 88, 167, 83, 65, 112, 232, 192, 208, 37, 209, 201, 6, 140, 89, 224, 7, 126, 60, 63, 163, 51, 38, 70, 196, 144, 154, 234, 149, 135, 185, 63, 20, 30, 119, 34, 30, 93, 216, 175, 202, 46, 215, 213, 28, 164, 125, 161, 13, 191, 190, 14, 154, 121, 159, 24, 202, 204, 29, 182, 163, 191, 58, 251, 11, 93, 243, 235, 27, 144, 98, 111, 192, 111, 96, 147, 33, 225, 239, 89, 17, 242, 62, 197, 152, 85, 119, 229, 181, 186, 36, 180, 169, 204, 79, 35, 43, 144, 44, 37, 88, 216, 174, 198, 33, 202, 200, 25, 145, 101, 132, 226, 155, 154, 218, 110, 73, 112, 212, 148, 150, 214, 121, 90, 130, 226, 181, 185, 24, 170, 153, 184, 54, 251, 14, 98, 14, 239, 35, 161, 119, 134, 216, 140, 127, 182, 65, 31, 46, 136, 60, 54, 117, 5, 208, 197, 228, 100, 49, 54, 162, 51, 44, 86, 215, 174, 187, 40, 191, 184, 233, 125, 79, 109, 202, 118, 116, 190, 70, 37, 62, 167, 92, 92, 165, 55, 25, 62, 171, 106, 110, 180, 87, 60, 102, 212, 160, 167, 237, 156, 142, 177, 49, 251, 17, 103, 17, 242, 47, 179, 140, 157, 234, 169, 159, 215, 102, 57, 87, 183, 109, 105, 172, 58, 9, 32, 91, 213, 170, 178, 33, 179, 173, 221, 97, 62, 75, 180, 85, 80, 145, 37, 226, 28, 117, 34, 33, 110, 235, 209, 235, 101, 35, 36, 106, 16, 217, 20, 125, 63, 70, 142, 54, 36, 73, 189, 139, 148, 229, 143, 131, 170, 44, 250, 20, 108, 21, 20, 61, 197, 160, 180, 34, 198, 191, 241, 141, 97, 131, 220, 159, 158, 219, 119, 83, 160, 204, 75, 36, 46, 157, 51, 47, 103, 231, 203, 218, 70, 230, 228, 49, 188, 144, 185, 33, 203, 203, 32, 176, 136, 174, 38, 220, 220, 48, 201, 173, 214, 79, 27, 35, 104, 28, 237, 46, 164, 117, 130, 218, 129, 120, 164, 40, 250, 23, 111, 26, 25, 75, 213, 181, 202, 44, 225, 222, 39, 179, 138, 175, 25, 206, 208, 28, 178, 147, 3, 64, 192, 159, 171, 19, 178, 175, 232, 114, 87, 104, 217, 126, 125, 208, 89, 48, 91, 201, 119, 120, 203, 102, 62, 106, 224, 159, 164, 231, 149, 122, 169, 29, 229, 234, 66, 233, 221, 16, 139, 99, 114, 205, 117, 111, 159, 33, 249, 20, 115, 27, 26, 89, 226, 200, 222, 68, 243, 244, 65, 215, 181, 213, 69, 7, 10, 77, 225, 208, 120, 182, 51, 10, 30, 149, 48, 44, 118, 2, 224, 238, 106, 15, 15, 104, 239, 212, 241, 113, 26, 28, 121, 13, 236, 22, 157, 97, 101, 184, 96, 73, 120, 234, 198, 210, 21, 211, 197, 237, 117, 80, 101, 194, 108, 103, 155, 24, 249, 16, 118, 29, 27, 100, 237, 217, 237, 92, 17, 18, 99, 239, 216, 3, 122, 43, 50, 142, 22, 4]), (1, -1, 0.0, 0.0, BorderTypes::Reflect101, &[0, 37, 148, 77, 80, 157, 52, 21, 64, 181, 116, 125, 208, 109, 84, 133, 0, 197, 212, 45, 208, 189, 244, 117, 64, 85, 180, 93, 80, 141, 20, 229, 0, 101, 20, 13, 80, 221, 180, 213, 64, 245, 244, 61, 208, 173, 212, 69, 0, 5, 84, 237, 208, 253, 116, 53, 64, 149, 52, 29, 80, 205, 148, 165, 0, 165, 148, 205, 80, 29, 111, 151, 9, 197, 203, 27, 181, 153, 199, 63, 1, 13, 99, 3, 237, 33, 159, 103, 121, 213, 123, 107, 165, 41, 247, 15, 113, 29, 19, 83, 221, 177, 207, 55, 233, 229, 43, 187, 149, 185, 39, 223, 225, 45, 195, 163, 205, 65, 255, 7, 89, 245, 219, 11, 133, 73, 87, 175, 81, 61, 115, 243, 189, 209, 47, 215, 201, 5, 139, 91, 222, 9, 126, 61, 70, 153, 54, 29, 78, 201, 142, 157, 246, 153, 134, 189, 62, 9, 30, 125, 38, 25, 86, 221, 174, 201, 46, 221, 214, 25, 166, 125, 158, 9, 190, 189, 6, 153, 118, 157, 14, 201, 206, 29, 182, 153, 198, 61, 254, 9, 94, 253, 230, 25, 150, 93, 110, 201, 110, 93, 150, 25, 230, 253, 94, 9, 254, 61, 198, 153, 77, 123, 243, 181, 193, 23, 183, 161, 213, 83, 27, 45, 137, 47, 31, 89, 221, 171, 195, 37, 209, 199, 7, 145, 101, 131, 235, 157, 153, 223, 111, 73, 109, 219, 147, 149, 225, 119, 87, 129, 245, 179, 187, 13, 169, 143, 191, 57, 253, 11, 99, 5, 241, 39, 167, 113, 133, 227, 139, 125, 185, 63, 15, 41, 141, 59, 51, 117, 1, 215, 188, 237, 104, 45, 60, 149, 56, 37, 92, 221, 168, 189, 28, 197, 184, 245, 124, 77, 104, 205, 124, 117, 184, 69, 28, 61, 168, 93, 92, 165, 56, 21, 60, 173, 104, 109, 188, 85, 56, 101, 220, 157, 168, 253, 156, 133, 184, 53, 252, 13, 104, 13, 252, 53, 184, 133, 156, 253, 168, 157, 220, 101, 56, 85, 188, 109, 104, 173, 60, 21, 43, 95, 221, 165, 183, 19, 185, 169, 227, 103, 53, 77, 175, 91, 81, 145, 27, 239, 13, 117, 39, 35, 105, 249, 211, 247, 101, 29, 31, 107, 1, 225, 11, 127, 61, 69, 151, 51, 25, 73, 195, 135, 149, 237, 143, 123, 177, 49, 251, 15, 109, 21, 7, 67, 201, 153, 179, 23, 197, 189, 255, 139, 97, 129, 235, 159, 157, 229, 119, 83, 154, 209, 82, 29, 50, 145, 58, 45, 106, 241, 194, 221, 66, 241, 234, 45, 186, 145, 178, 29, 210, 209, 26, 173, 138, 177, 34, 221, 226, 49, 202, 173, 218, 81, 18, 29, 114, 17, 250, 45, 170, 113, 130, 221, 130, 113, 170, 45, 250, 17, 114, 29, 18, 81, 218, 173, 202, 49, 226, 221, 34, 177, 138, 173, 26, 209, 210, 29, 178, 145, 9, 67, 199, 149, 173, 15, 187, 177, 241, 123, 79, 109, 213, 135, 131, 201, 89, 51, 87, 197, 125, 127, 203, 97, 65, 107, 223, 157, 165, 247, 147, 121, 169, 35, 231, 245, 77, 239, 219, 17, 145, 91, 111, 205, 117, 103, 163, 41, 249, 19, 119, 37, 29, 95, 235, 193, 225, 75, 255, 253, 69, 215, 179, 217, 73, 3, 7, 85, 237, 207, 120, 181, 60, 13, 40, 141, 60, 53, 120, 5, 220, 253, 104, 29, 28, 101, 248, 213, 252, 109, 40, 45, 124, 21, 248, 37, 156, 93, 104, 189, 92, 69, 120, 245, 188, 205, 40, 205, 188, 245, 120, 69, 92, 189, 104, 93, 156, 37, 248, 21, 124, 45, 40, 109, 252, 213, 248, 101, 28, 29, 104, 253, 220, 5, 120, 53, 60, 141, 40, 13]), (1, 1, 40.0, 3.0, BorderTypes::Reflect101, &[22, 27, 134, 86, 85, 144, 42, 41, 51, 165, 126, 123, 193, 98, 103, 113, 1, 198, 199, 45, 192, 196, 218, 91, 81, 67, 153, 78, 78, 112, 21, 206, 4, 74, 22, 23, 55, 197, 180, 193, 49, 235, 235, 51, 195, 180, 202, 62, 9, 7, 84, 235, 224, 238, 120, 69, 74, 159, 61, 52, 89, 215, 172, 176, 23, 175, 173, 190, 88, 61, 132, 135, 11, 199, 199, 29, 168, 172, 183, 51, 15, 13, 90, 11, 233, 38, 141, 118, 117, 196, 120, 121, 152, 52, 236, 30, 105, 36, 37, 74, 198, 192, 187, 55, 222, 221, 43, 179, 162, 178, 39, 224, 224, 45, 189, 174, 198, 65, 255, 10, 86, 239, 225, 18, 127, 81, 86, 170, 78, 71, 108, 221, 200, 203, 47, 200, 206, 20, 128, 109, 220, 13, 112, 73, 71, 140, 47, 48, 65, 185, 156, 153, 233, 146, 150, 171, 52, 28, 27, 115, 40, 42, 75, 200, 190, 183, 59, 210, 209, 40, 156, 140, 149, 24, 190, 189, 20, 145, 131, 149, 25, 202, 205, 29, 176, 164, 191, 61, 254, 12, 91, 244, 235, 25, 143, 102, 108, 196, 108, 103, 142, 40, 228, 235, 90, 29, 239, 61, 175, 171, 101, 109, 227, 193, 187, 25, 172, 178, 197, 70, 44, 41, 126, 45, 47, 79, 203, 186, 181, 44, 200, 199, 17, 132, 118, 123, 214, 160, 160, 200, 102, 88, 101, 196, 152, 152, 204, 113, 99, 122, 227, 185, 185, 21, 163, 153, 184, 57, 253, 13, 95, 12, 241, 39, 160, 123, 130, 222, 138, 134, 178, 55, 38, 44, 135, 60, 68, 108, 16, 201, 210, 220, 92, 60, 58, 136, 51, 54, 79, 205, 184, 178, 31, 189, 196, 228, 111, 98, 96, 188, 125, 126, 164, 64, 52, 58, 159, 97, 97, 157, 48, 46, 52, 165, 110, 111, 182, 79, 68, 94, 213, 164, 168, 240, 152, 143, 177, 53, 252, 15, 100, 15, 247, 53, 177, 143, 152, 236, 168, 165, 213, 93, 69, 79, 181, 111, 111, 164, 51, 47, 67, 82, 205, 180, 174, 21, 177, 183, 211, 90, 72, 71, 161, 92, 94, 132, 33, 234, 22, 106, 46, 47, 95, 229, 224, 227, 93, 42, 43, 99, 18, 210, 27, 119, 68, 70, 145, 46, 47, 66, 188, 143, 148, 232, 140, 132, 170, 49, 251, 17, 105, 20, 20, 61, 194, 164, 173, 34, 195, 196, 234, 131, 110, 122, 213, 162, 162, 206, 110, 99, 176, 192, 69, 47, 44, 132, 57, 59, 94, 225, 212, 208, 69, 236, 235, 49, 169, 164, 161, 36, 205, 205, 36, 161, 156, 165, 47, 215, 216, 63, 182, 187, 195, 74, 36, 37, 108, 33, 237, 45, 163, 122, 128, 217, 128, 121, 164, 45, 250, 19, 110, 29, 25, 75, 211, 184, 196, 49, 225, 222, 48, 169, 152, 165, 41, 200, 201, 44, 168, 160, 33, 55, 182, 166, 162, 17, 181, 188, 226, 109, 100, 100, 199, 138, 139, 185, 79, 73, 79, 179, 132, 131, 184, 88, 89, 96, 201, 166, 166, 225, 141, 135, 159, 50, 227, 231, 77, 223, 224, 29, 138, 101, 108, 200, 116, 111, 157, 41, 249, 20, 115, 38, 35, 90, 228, 205, 218, 75, 246, 245, 69, 207, 193, 195, 66, 18, 18, 79, 217, 216, 139, 164, 46, 32, 31, 128, 62, 64, 108, 9, 233, 239, 98, 37, 38, 97, 234, 233, 237, 109, 55, 56, 129, 41, 248, 58, 163, 115, 117, 203, 102, 96, 130, 230, 212, 215, 60, 214, 210, 230, 126, 89, 97, 194, 110, 104, 154, 40, 249, 21, 116, 43, 40, 96, 236, 216, 230, 82, 35, 34, 81, 229, 212, 7, 92, 46, 46, 112, 31, 29]), (3, 5, 50.0, 50.0, BorderTypes::Reflect101, &[5, 54, 103, 28, 77, 126, 145, 194, 243, 71, 120, 169, 73, 122, 171, 154, 203, 252, 52, 101, 150, 28, 77, 126, 65, 114, 163, 194, 243, 36, 125, 174, 223, 118, 167, 216, 213, 6, 55, 108, 157, 206, 90, 139, 188, 126, 175, 224, 7, 56, 105, 192, 241, 34, 212, 5, 54, 45, 94, 143, 212, 5, 54, 179, 228, 21, 241, 34, 83, 112, 161, 210, 60, 109, 158, 90, 139, 188, 180, 229, 22, 94, 143, 192, 84, 133, 182, 140, 189, 238, 14, 63, 112, 220, 13, 62, 10, 59, 108, 99, 148, 197, 17, 66, 115, 21, 70, 119, 75, 124, 173, 217, 10, 59, 185, 234, 27, 219, 12, 61, 54, 103, 152, 234, 27, 76, 234, 27, 76, 49, 98, 147, 212, 5, 54, 176, 225, 18, 210, 3, 52, 64, 113, 162, 5, 54, 103, 6, 55, 104, 90, 139, 188, 240, 33, 82, 221, 14, 63, 243, 36, 85, 126, 175, 224, 66, 115, 164, 67, 116, 165, 149, 198, 247, 60, 109, 158, 41, 90, 139, 72, 121, 170, 195, 244, 37, 148, 197, 246, 172, 221, 14, 2, 51, 100, 169, 218, 11, 148, 197, 246, 202, 251, 44, 85, 134, 183, 30, 79, 128, 111, 160, 209, 147, 196, 245, 11, 60, 109, 196, 245, 38, 197, 246, 39, 31, 80, 129, 186, 235, 28, 153, 202, 251, 195, 244, 37, 68, 117, 166, 7, 56, 105, 10, 59, 108, 105, 154, 203, 8, 57, 106, 237, 30, 79, 32, 81, 130, 163, 212, 5, 106, 155, 204, 120, 169, 218, 212, 5, 54, 121, 170, 219, 107, 156, 205, 169, 218, 11, 42, 91, 140, 244, 37, 86, 22, 71, 120, 107, 156, 205, 27, 76, 125, 23, 72, 121, 82, 131, 180, 220, 13, 62, 171, 220, 13, 215, 8, 57, 53, 102, 151, 229, 22, 71, 230, 23, 72, 40, 89, 138, 185, 234, 27, 150, 199, 248, 184, 233, 26, 39, 88, 137, 228, 21, 70, 229, 22, 71, 44, 93, 142, 190, 239, 32, 171, 220, 13, 198, 247, 40, 63, 112, 161, 254, 47, 96, 7, 56, 105, 91, 140, 189, 241, 34, 83, 226, 19, 68, 17, 66, 115, 132, 181, 230, 75, 124, 173, 85, 134, 183, 178, 227, 20, 83, 132, 181, 64, 113, 162, 110, 159, 208, 238, 31, 80, 190, 239, 32, 215, 8, 57, 46, 95, 144, 214, 7, 56, 201, 250, 43, 5, 54, 103, 141, 190, 239, 87, 136, 185, 222, 15, 64, 11, 60, 109, 128, 177, 226, 63, 112, 161, 65, 114, 163, 153, 202, 251, 54, 103, 152, 32, 81, 130, 75, 124, 173, 196, 245, 38, 143, 192, 241, 148, 197, 246, 243, 36, 85, 147, 196, 245, 139, 188, 237, 184, 233, 26, 61, 110, 159, 16, 65, 114, 33, 82, 131, 123, 172, 221, 33, 82, 131, 25, 74, 123, 91, 140, 189, 227, 20, 69, 180, 229, 22, 195, 244, 37, 37, 86, 135, 222, 15, 64, 219, 12, 61, 22, 71, 120, 167, 216, 9, 116, 165, 214, 167, 216, 9, 10, 59, 108, 187, 236, 29, 189, 238, 31, 9, 58, 107, 150, 199, 248, 123, 172, 221, 151, 200, 249, 20, 69, 118, 196, 245, 38, 196, 245, 38, 31, 80, 129, 184, 233, 26, 145, 194, 243, 192, 241, 34, 61, 110, 159, 254, 47, 96, 9, 58, 107, 94, 143, 192, 243, 36, 85, 234, 27, 76, 28, 77, 126, 139, 188, 237, 95, 144, 193, 108, 157, 206, 195, 244, 37, 110, 159, 208, 97, 146, 195, 140, 189, 238, 22, 71, 120, 233, 26, 75, 246, 39, 88, 90, 139, 188, 14, 63, 112, 252, 45, 94, 56, 105, 154, 198, 247, 40, 145, 194, 243, 79, 128, 177, 121, 170, 219, 237, 30, 79, 184, 233, 26, 189, 238, 31, 27, 76, 125, 183, 232, 25, 168, 217, 10, 220, 13, 62, 83, 132, 181, 32, 81, 130, 41, 90, 139, 145, 194, 243, 41, 90, 139, 38, 87, 136, 86, 135, 184, 227, 20, 69, 177, 226, 19, 195, 244, 37, 35, 84, 133, 209, 2, 51, 193, 242, 35, 13, 62, 111, 138, 187, 236, 101, 150, 199, 136, 185, 234, 229, 22, 71, 152, 201, 250, 154, 203, 252, 219, 12, 61, 113, 162, 211, 68, 117, 166, 113, 162, 211, 219, 12, 61, 145, 194, 243, 144, 193, 242, 225, 18, 67, 121, 170, 219, 92, 141, 190, 123, 172, 221, 239, 32, 81, 183, 232, 25, 185, 234, 27, 21, 70, 119, 181, 230, 23, 143, 192, 241, 189, 238, 31, 57, 106, 155, 253, 46, 95, 10, 59, 108, 99, 148, 197, 13, 62, 111, 241, 34, 83, 38, 87, 136, 175, 224, 17, 116, 165, 214, 131, 180, 229, 233, 26, 75, 135, 184, 233, 128, 177, 226, 185, 234, 27, 56, 105, 154, 24, 73, 122, 49, 98, 147, 136, 185, 234, 54, 103, 152, 56, 105, 154, 111, 160, 209, 5, 54, 103, 215, 8, 57, 188, 237, 30, 234, 27, 76, 104, 153, 202, 48, 97, 146, 56, 105, 154, 149, 198, 247, 54, 103, 152, 40, 89, 138, 91, 140, 189, 223, 16, 65, 178, 227, 20, 185, 234, 27, 39, 88, 137, 188, 237, 30, 190, 239, 32, 239, 32, 81, 122, 171, 220, 83, 132, 181, 111, 160, 209, 200, 249, 42, 117, 166, 215, 116, 165, 214, 190, 239, 32, 69, 118, 167, 34, 83, 132, 66, 115, 164, 168, 217, 10, 93, 142, 191, 95, 144, 193, 165, 214, 7, 61, 110, 159, 16, 65, 114, 62, 111, 160, 173, 222, 15, 108, 157, 206, 105, 154, 203, 188, 237, 30, 89, 138, 187, 60, 109, 158, 94, 143, 192, 226, 19, 68, 149, 198, 247, 177, 226, 19, 245, 38, 87, 144, 193, 242, 137, 186, 235, 184, 233, 26, 53, 102, 151, 252, 45, 94, 13, 62, 111, 104, 153, 202, 14, 63, 112, 244, 37, 86, 52, 101, 150, 184, 233, 26, 135, 184, 233, 148, 197, 246, 247, 40, 89, 177, 226, 19, 148, 197, 246, 223, 16, 65, 96, 145, 194, 57, 106, 155, 92, 141, 190, 183, 232, 25, 106, 155, 204, 108, 157, 206, 173, 222, 15, 63, 112, 161, 14, 63, 112, 44, 93, 142, 94, 143, 192, 225, 18, 67, 174, 223, 16, 181, 230, 23, 23, 72, 121, 182, 231, 24, 172, 221, 14, 228, 21, 70, 100, 149, 198, 58, 107, 156, 77, 126, 175, 184, 233, 26, 82, 131, 180, 83, 132, 181, 138, 187, 236, 27, 76, 125, 239, 32, 81, 24, 73, 122, 116, 165, 214, 33, 82, 131, 34, 83, 132, 108, 157, 206, 247, 40, 89, 216, 9, 58, 246, 39, 88, 96, 145, 194, 31, 80, 129, 32, 81, 130, 101, 150, 199, 11, 60, 109, 222, 15, 64, 11, 60, 109, 120, 169, 218, 66, 115, 164, 64, 113, 162, 147, 196, 245, 56, 105, 154, 31, 80, 129, 65, 114, 163, 189, 238, 31, 136, 185, 234, 143, 192, 241, 237, 30, 79, 138, 187, 236, 127, 176, 225, 177, 226, 19, 48, 97, 146, 251, 44, 93, 17, 66, 115, 109, 158, 207, 18, 67, 116, 17, 66, 115, 66, 115, 164, 188, 237, 30, 149, 198, 247, 186, 235, 28, 29, 78, 127, 188, 237, 30, 188, 237, 30, 248, 41, 90, 134, 183, 232, 97, 146, 195, 132, 181, 230, 229, 22, 71, 164, 213, 6, 153, 202, 251, 222, 15, 64, 122, 171, 220, 78, 127, 176, 150, 199, 248, 214, 7, 56, 80, 129, 178, 33, 82, 131, 49, 98, 147, 145, 194, 243, 54, 103, 152, 48, 97, 146, 108, 157, 206, 233, 26, 75, 188, 237, 30, 227, 20, 69, 74, 123, 172, 232, 25, 74, 237, 30, 79, 42, 91, 140, 187, 236, 29, 145, 194, 243, 185, 234, 27, 28, 77, 126, 210, 3, 52, 209, 2, 51, 30, 79, 128, 178, 227, 20, 132, 181, 230, 175, 224, 17, 32, 81, 130, 223, 16, 65, 228, 21, 70, 42, 91, 140, 197, 246, 39, 174, 223, 16, 221, 14, 63, 74, 123, 172, 27, 76, 125, 26, 75, 124, 113, 162, 211, 26, 75, 124, 243, 36, 85, 38, 87, 136, 176, 225, 18, 117, 166, 215, 128, 177, 226, 229, 22, 71, 126, 175, 224, 117, 166, 215, 173, 222, 15, 44, 93, 142, 250, 43, 92, 20, 69, 118, 114, 163, 212, 25, 74, 123, 24, 73, 122, 81, 130, 179, 226, 19, 68, 183, 232, 25, 193, 242, 35, 49, 98, 147, 230, 23, 72, 229, 22, 71, 37, 86, 135, 176, 225, 18, 135, 184, 233, 176, 225, 18, 20, 69, 118, 213, 6, 55, 214, 7, 56, 23, 72, 121, 178, 227, 20, 135, 184, 233, 11, 60, 109, 69, 118, 167, 193, 242, 35, 149, 198, 247, 180, 229, 22, 20, 69, 118, 183, 232, 25, 177, 226, 19, 238, 31, 80, 116, 165, 214, 79, 128, 177, 109, 158, 207, 218, 11, 60, 130, 179, 228, 130, 179, 228, 197, 246, 39, 90, 139, 188, 54, 103, 152, 90, 139, 188, 193, 242, 35, 122, 171, 220, 124, 173, 222, 200, 249, 42, 102, 151, 200, 64, 113, 162, 106, 155, 204, 222, 15, 64, 156, 205, 254, 169, 218, 11, 243, 36, 85, 144, 193, 242, 121, 170, 219, 170, 219, 12, 32, 81, 130, 237, 30, 79, 241, 34, 83, 77, 126, 175, 240, 33, 82, 227, 20, 69, 20, 69, 118, 138, 187, 236, 96, 145, 194, 112, 161, 210, 201, 250, 43, 114, 163, 212, 108, 157, 206, 167, 216, 9, 41, 90, 139, 249, 42, 91, 22, 71, 120, 117, 166, 215, 32, 81, 130, 30, 79, 128, 93, 142, 191, 231, 24, 73, 192, 241, 34, 228, 21, 70, 75, 124, 173, 250, 43, 92, 249, 42, 91, 68, 117, 166, 218, 11, 60, 177, 226, 19, 217, 10, 59, 69, 118, 167, 7, 56, 105, 9, 58, 107, 81, 130, 179, 235, 28, 77, 212, 5, 54, 125, 174, 223, 187, 236, 29, 65, 114, 163, 24, 73, 122, 43, 92, 141, 144, 193, 242, 55, 104, 153, 51, 100, 149, 117, 166, 215, 6, 55, 104, 224, 17, 66, 241, 34, 83, 108, 157, 206, 29, 78, 127, 29, 78, 127, 99, 148, 197, 248, 41, 90, 218, 11, 60, 249, 42, 91, 110, 159, 208, 42, 91, 140, 39, 88, 137, 122, 171, 220, 31, 80, 129, 248, 41, 90, 39, 88, 137, 156, 205, 254, 98, 147, 196, 97, 146, 195, 179, 228, 21, 99, 148, 197, 76, 125, 174, 118, 167, 216, 237, 30, 79, 194, 243, 36, 201, 250, 43, 45, 94, 143, 201, 250, 43, 194, 243, 36, 235, 28, 77, 118, 167, 216, 83, 132, 181, 97, 146, 195, 198, 247, 40, 106, 155, 204, 105, 154, 203, 155, 204, 253, 39, 88, 137, 249, 42, 91, 22, 71, 120, 118, 167, 216, 35, 84, 133, 34, 83, 132, 97, 146, 195, 242, 35, 84, 225, 18, 67, 242, 35, 84, 91, 140, 189, 29, 78, 127, 31, 80, 129, 98, 147, 196, 245, 38, 87, 218, 11, 60, 6, 55, 104, 118, 167, 216, 60, 109, 158, 60, 109, 158, 141, 190, 239, 42, 91, 140, 22, 71, 120]), (3, 9, 30.0, 4.0, BorderTypes::Replicate, &[1, 50, 99, 37, 86, 135, 150, 199, 248, 77, 126, 175, 77, 126, 175, 154, 203, 252, 56, 105, 154, 23, 72, 121, 62, 111, 160, 182, 231, 24, 117, 166, 215, 123, 172, 221, 208, 1, 50, 112, 161, 210, 86, 135, 184, 131, 180, 229, 1, 50, 99, 195, 244, 37, 211, 4, 53, 43, 92, 141, 210, 3, 52, 190, 239, 32, 244, 37, 86, 116, 165, 214, 66, 115, 164, 86, 135, 184, 179, 228, 21, 89, 138, 187, 84, 133, 182, 142, 191, 240, 19, 68, 117, 227, 20, 69, 5, 54, 103, 101, 150, 199, 16, 65, 114, 13, 62, 111, 81, 130, 179, 220, 13, 62, 182, 231, 24, 217, 10, 59, 63, 112, 161, 244, 37, 86, 244, 37, 86, 62, 111, 160, 211, 4, 53, 173, 222, 15, 210, 3, 52, 68, 117, 166, 3, 52, 101, 5, 54, 103, 84, 133, 182, 240, 33, 82, 210, 3, 52, 249, 42, 91, 116, 165, 214, 55, 104, 153, 61, 110, 159, 147, 196, 245, 55, 104, 153, 30, 79, 128, 79, 128, 177, 204, 253, 46, 148, 197, 246, 165, 214, 7, 2, 51, 100, 165, 214, 7, 147, 196, 245, 204, 253, 46, 82, 131, 180, 29, 78, 127, 112, 161, 210, 148, 197, 246, 6, 55, 104, 194, 243, 36, 197, 246, 39, 25, 74, 123, 184, 233, 26, 153, 202, 251, 196, 245, 38, 62, 111, 160, 6, 55, 104, 13, 62, 111, 101, 150, 199, 4, 53, 102, 239, 32, 81, 32, 81, 130, 163, 212, 5, 104, 153, 202, 122, 171, 220, 211, 4, 53, 120, 169, 218, 112, 161, 210, 171, 220, 13, 40, 89, 138, 244, 37, 86, 18, 67, 116, 110, 159, 208, 26, 75, 124, 22, 71, 120, 85, 134, 183, 222, 15, 64, 173, 222, 15, 216, 9, 58, 56, 105, 154, 227, 20, 69, 225, 18, 67, 44, 93, 142, 185, 234, 27, 151, 200, 249, 184, 233, 26, 42, 91, 140, 222, 15, 64, 224, 17, 66, 49, 98, 147, 193, 242, 35, 171, 220, 13, 198, 247, 40, 65, 114, 163, 252, 45, 94, 7, 56, 105, 88, 137, 186, 246, 39, 88, 219, 12, 61, 11, 60, 109, 132, 181, 230, 69, 118, 167, 86, 135, 184, 174, 223, 16, 80, 129, 178, 62, 111, 160, 114, 163, 212, 242, 35, 84, 191, 240, 33, 213, 6, 55, 50, 99, 148, 215, 8, 57, 201, 250, 43, 5, 54, 103, 146, 195, 244, 88, 137, 186, 223, 16, 65, 4, 53, 102, 124, 173, 222, 62, 111, 160, 70, 119, 168, 153, 202, 251, 56, 105, 154, 27, 76, 125, 74, 123, 172, 195, 244, 37, 141, 190, 239, 152, 201, 250, 243, 36, 85, 148, 197, 246, 134, 183, 232, 191, 240, 33, 63, 112, 161, 10, 59, 108, 32, 81, 130, 121, 170, 219, 38, 87, 136, 31, 80, 129, 87, 136, 185, 220, 13, 62, 176, 225, 18, 195, 244, 37, 43, 92, 141, 222, 15, 64, 221, 14, 63, 24, 73, 122, 167, 216, 9, 123, 172, 221, 164, 213, 6, 11, 60, 109, 187, 236, 29, 187, 236, 29, 12, 61, 110, 151, 200, 249, 118, 167, 216, 154, 203, 252, 16, 65, 114, 196, 245, 38, 199, 248, 41, 30, 79, 128, 182, 231, 24, 149, 198, 247, 195, 244, 37, 61, 110, 159, 252, 45, 94, 9, 58, 107, 93, 142, 191, 250, 43, 92, 234, 27, 76, 21, 70, 119, 148, 197, 246, 93, 142, 191, 112, 161, 210, 195, 244, 37, 110, 159, 208, 92, 141, 190, 148, 197, 246, 26, 75, 124, 230, 23, 72, 249, 42, 91, 97, 146, 195, 7, 56, 105, 252, 45, 94, 60, 109, 158, 201, 250, 43, 151, 200, 249, 78, 127, 176, 119, 168, 217, 238, 31, 80, 184, 233, 26, 189, 238, 31, 24, 73, 122, 184, 233, 26, 169, 218, 11, 218, 11, 60, 83, 132, 181, 29, 78, 127, 45, 94, 143, 138, 187, 236, 45, 94, 143, 31, 80, 129, 89, 138, 187, 221, 14, 63, 175, 224, 17, 195, 244, 37, 35, 84, 133, 211, 4, 53, 195, 244, 37, 14, 63, 112, 141, 190, 239, 102, 151, 200, 132, 181, 230, 232, 25, 74, 153, 202, 251, 152, 201, 250, 223, 16, 65, 110, 159, 208, 71, 120, 169, 109, 158, 207, 222, 15, 64, 148, 197, 246, 149, 198, 247, 226, 19, 68, 117, 166, 215, 85, 134, 183, 129, 178, 227, 244, 37, 86, 180, 229, 22, 187, 236, 29, 16, 65, 114, 173, 222, 15, 143, 192, 241, 189, 238, 31, 57, 106, 155, 251, 44, 93, 11, 60, 109, 99, 148, 197, 10, 59, 108, 243, 36, 85, 37, 86, 135, 173, 222, 15, 114, 163, 212, 134, 183, 232, 225, 18, 67, 140, 189, 238, 124, 173, 222, 186, 235, 28, 61, 110, 159, 17, 66, 115, 44, 93, 142, 141, 190, 239, 57, 106, 155, 53, 102, 151, 114, 163, 212, 7, 56, 105, 215, 8, 57, 188, 237, 30, 233, 26, 75, 104, 153, 202, 48, 97, 146, 57, 106, 155, 149, 198, 247, 55, 104, 153, 38, 87, 136, 90, 139, 188, 222, 15, 64, 170, 219, 12, 190, 239, 32, 30, 79, 128, 192, 241, 34, 185, 234, 27, 241, 34, 83, 125, 174, 223, 81, 130, 179, 107, 156, 205, 199, 248, 41, 122, 171, 220, 118, 167, 216, 182, 231, 24, 67, 116, 165, 29, 78, 127, 62, 111, 160, 171, 220, 13, 96, 145, 194, 94, 143, 192, 167, 216, 9, 57, 106, 155, 20, 69, 118, 60, 109, 158, 173, 222, 15, 108, 157, 206, 110, 159, 208, 187, 236, 29, 84, 133, 182, 54, 103, 152, 103, 152, 201, 222, 15, 64, 152, 201, 250, 173, 222, 15, 248, 41, 90, 151, 200, 249, 134, 183, 232, 183, 232, 25, 53, 102, 151, 252, 45, 94, 13, 62, 111, 104, 153, 202, 14, 63, 112, 248, 41, 90, 51, 100, 149, 184, 233, 26, 135, 184, 233, 152, 201, 250, 253, 46, 95, 175, 224, 17, 152, 201, 250, 223, 16, 65, 100, 149, 198, 57, 106, 155, 89, 138, 187, 184, 233, 26, 108, 157, 206, 105, 154, 203, 175, 224, 17, 60, 109, 158, 21, 70, 119, 43, 92, 141, 93, 142, 191, 221, 14, 63, 173, 222, 15, 182, 231, 24, 22, 71, 120, 182, 231, 24, 172, 221, 14, 225, 18, 67, 102, 151, 200, 50, 99, 148, 79, 128, 177, 179, 228, 21, 90, 139, 188, 82, 131, 180, 141, 190, 239, 30, 79, 128, 240, 33, 82, 18, 67, 116, 118, 167, 216, 36, 85, 134, 34, 83, 132, 107, 156, 205, 247, 40, 89, 215, 8, 57, 245, 38, 87, 101, 150, 199, 31, 80, 129, 30, 79, 128, 105, 154, 203, 7, 56, 105, 224, 17, 66, 13, 62, 111, 122, 171, 220, 63, 112, 161, 69, 118, 167, 149, 198, 247, 52, 101, 150, 23, 72, 121, 74, 123, 172, 194, 243, 36, 134, 183, 232, 146, 195, 244, 237, 30, 79, 143, 192, 241, 124, 173, 222, 177, 226, 19, 49, 98, 147, 251, 44, 93, 16, 65, 114, 108, 157, 206, 19, 68, 117, 13, 62, 111, 66, 115, 164, 197, 246, 39, 150, 199, 248, 180, 229, 22, 27, 76, 125, 195, 244, 37, 188, 237, 30, 253, 46, 95, 139, 188, 237, 98, 147, 196, 132, 181, 230, 232, 25, 74, 166, 215, 8, 151, 200, 249, 227, 20, 69, 117, 166, 215, 84, 133, 182, 153, 202, 251, 213, 6, 55, 79, 128, 177, 29, 78, 127, 51, 100, 149, 145, 194, 243, 55, 104, 153, 49, 98, 147, 108, 157, 206, 240, 33, 82, 191, 240, 33, 223, 16, 65, 68, 117, 166, 242, 35, 84, 237, 30, 79, 41, 90, 139, 188, 237, 30, 141, 190, 239, 181, 230, 23, 33, 82, 131, 210, 3, 52, 210, 3, 52, 30, 79, 128, 175, 224, 17, 136, 185, 234, 175, 224, 17, 33, 82, 131, 223, 16, 65, 224, 17, 66, 50, 99, 148, 196, 245, 38, 173, 222, 15, 223, 16, 65, 76, 125, 174, 20, 69, 118, 30, 79, 128, 112, 161, 210, 21, 70, 119, 245, 38, 87, 46, 95, 144, 175, 224, 17, 114, 163, 212, 128, 177, 226, 223, 16, 65, 130, 179, 228, 112, 161, 210, 172, 221, 14, 44, 93, 142, 250, 43, 92, 18, 67, 116, 114, 163, 212, 27, 76, 125, 19, 68, 117, 82, 131, 180, 220, 13, 62, 175, 224, 17, 197, 246, 39, 44, 93, 142, 223, 16, 65, 222, 15, 64, 30, 79, 128, 179, 228, 21, 136, 185, 234, 175, 224, 17, 26, 75, 124, 213, 6, 55, 212, 5, 54, 27, 76, 125, 176, 225, 18, 145, 194, 243, 10, 59, 108, 62, 111, 160, 190, 239, 32, 146, 195, 244, 177, 226, 19, 17, 66, 115, 183, 232, 25, 178, 227, 20, 239, 32, 81, 119, 168, 217, 80, 129, 178, 108, 157, 206, 219, 12, 61, 134, 183, 232, 132, 181, 230, 196, 245, 38, 92, 141, 190, 44, 93, 142, 91, 140, 189, 198, 247, 40, 122, 171, 220, 123, 172, 221, 199, 248, 41, 103, 152, 201, 63, 112, 161, 103, 152, 201, 224, 17, 66, 155, 204, 253, 169, 218, 11, 242, 35, 84, 147, 196, 245, 119, 168, 217, 173, 222, 15, 34, 83, 132, 234, 27, 76, 244, 37, 86, 75, 124, 173, 242, 35, 84, 224, 17, 66, 20, 69, 118, 143, 192, 241, 94, 143, 192, 111, 160, 209, 197, 246, 39, 114, 163, 212, 102, 151, 200, 169, 218, 11, 40, 89, 138, 250, 43, 92, 20, 69, 118, 117, 166, 215, 36, 85, 134, 29, 78, 127, 101, 150, 199, 239, 32, 81, 193, 242, 35, 223, 16, 65, 75, 124, 173, 252, 45, 94, 252, 45, 94, 69, 118, 167, 219, 12, 61, 179, 228, 21, 217, 10, 59, 69, 118, 167, 5, 54, 103, 8, 57, 106, 83, 132, 181, 233, 26, 75, 208, 1, 50, 120, 169, 218, 180, 229, 22, 59, 108, 157, 14, 63, 112, 44, 93, 142, 142, 191, 240, 56, 105, 154, 53, 102, 151, 119, 168, 217, 5, 54, 103, 221, 14, 63, 250, 43, 92, 104, 153, 202, 29, 78, 127, 29, 78, 127, 100, 149, 198, 248, 41, 90, 213, 6, 55, 250, 43, 92, 111, 160, 209, 40, 89, 138, 41, 90, 139, 123, 172, 221, 26, 75, 124, 248, 41, 90, 34, 83, 132, 156, 205, 254, 96, 145, 194, 101, 150, 199, 188, 237, 30, 94, 143, 192, 71, 120, 169, 120, 169, 218, 244, 37, 86, 191, 240, 33, 202, 251, 44, 39, 88, 137, 202, 251, 44, 191, 240, 33, 245, 38, 87, 119, 168, 217, 71, 120, 169, 95, 144, 193, 189, 238, 31, 102, 151, 200, 96, 145, 194, 155, 204, 253, 37, 86, 135, 249, 42, 91, 23, 72, 121, 120, 169, 218, 41, 90, 139, 39, 88, 137, 110, 159, 208, 250, 43, 92, 216, 9, 58, 249, 42, 91, 102, 151, 200, 29, 78, 127, 29, 78, 127, 103, 152, 201, 253, 46, 95, 219, 12, 61, 5, 54, 103, 122, 171, 220, 54, 103, 152, 57, 106, 155, 141, 190, 239, 42, 91, 140, 13, 62, 111]), (3, 0, 25.0, 2.0, BorderTypes::Constant, &[3, 52, 101, 37, 86, 135, 150, 199, 248, 76, 125, 174, 77, 126, 175, 154, 203, 252, 54, 103, 152, 24, 73, 122, 63, 112, 161, 183, 232, 25, 117, 166, 215, 122, 171, 220, 208, 1, 50, 109, 158, 207, 85, 134, 183, 133, 182, 231, 2, 51, 100, 195, 244, 37, 211, 4, 53, 41, 90, 139, 210, 3, 52, 190, 239, 32, 245, 38, 87, 115, 164, 213, 64, 113, 162, 86, 135, 184, 179, 228, 21, 89, 138, 187, 83, 132, 181, 140, 189, 238, 21, 70, 119, 226, 19, 68, 4, 53, 102, 101, 150, 199, 16, 65, 114, 13, 62, 111, 80, 129, 178, 221, 14, 63, 183, 232, 25, 216, 9, 58, 63, 112, 161, 244, 37, 86, 243, 36, 85, 60, 109, 158, 210, 3, 52, 172, 221, 14, 211, 4, 53, 66, 115, 164, 4, 53, 102, 6, 55, 104, 87, 136, 185, 239, 32, 81, 211, 4, 53, 251, 44, 93, 116, 165, 214, 56, 105, 154, 63, 112, 161, 149, 198, 247, 55, 104, 153, 28, 77, 126, 81, 130, 179, 203, 252, 45, 149, 198, 247, 165, 214, 7, 2, 51, 100, 165, 214, 7, 146, 195, 244, 202, 251, 44, 82, 131, 180, 29, 78, 127, 114, 163, 212, 150, 199, 248, 8, 57, 106, 197, 246, 39, 199, 248, 41, 25, 74, 123, 183, 232, 25, 154, 203, 252, 198, 247, 40, 65, 114, 163, 4, 53, 102, 10, 59, 108, 101, 150, 199, 4, 53, 102, 238, 31, 80, 33, 82, 131, 161, 210, 3, 104, 153, 202, 121, 170, 219, 211, 4, 53, 122, 171, 220, 112, 161, 210, 168, 217, 10, 40, 89, 138, 245, 38, 87, 17, 66, 115, 112, 161, 210, 26, 75, 124, 22, 71, 120, 82, 131, 180, 221, 14, 63, 174, 223, 16, 211, 4, 53, 54, 103, 152, 230, 23, 72, 228, 21, 70, 44, 93, 142, 186, 235, 28, 152, 201, 250, 184, 233, 26, 40, 89, 138, 223, 16, 65, 225, 18, 67, 44, 93, 142, 195, 244, 37, 167, 216, 9, 200, 249, 42, 64, 113, 162, 253, 46, 95, 7, 56, 105, 90, 139, 188, 245, 38, 87, 220, 13, 62, 12, 61, 110, 132, 181, 230, 73, 122, 171, 86, 135, 184, 175, 224, 17, 82, 131, 180, 60, 109, 158, 115, 164, 213, 243, 36, 85, 189, 238, 31, 211, 4, 53, 48, 97, 146, 213, 6, 55, 202, 251, 44, 5, 54, 103, 142, 191, 240, 88, 137, 186, 224, 17, 66, 8, 57, 106, 124, 173, 222, 62, 111, 160, 68, 117, 166, 153, 202, 251, 56, 105, 154, 28, 77, 126, 78, 127, 176, 199, 248, 41, 142, 191, 240, 154, 203, 252, 244, 37, 86, 151, 200, 249, 134, 183, 232, 189, 238, 31, 64, 113, 162, 8, 57, 106, 32, 81, 130, 122, 171, 220, 37, 86, 135, 29, 78, 127, 87, 136, 185, 221, 14, 63, 174, 223, 16, 200, 249, 42, 46, 95, 144, 221, 14, 63, 219, 12, 61, 23, 72, 121, 166, 215, 8, 122, 171, 220, 162, 211, 4, 10, 59, 108, 189, 238, 31, 188, 237, 30, 9, 58, 107, 152, 201, 250, 119, 168, 217, 154, 203, 252, 15, 64, 113, 200, 249, 42, 202, 251, 44, 28, 77, 126, 183, 232, 25, 151, 200, 249, 196, 245, 38, 61, 110, 159, 253, 46, 95, 9, 58, 107, 94, 143, 192, 250, 43, 92, 232, 25, 74, 24, 73, 122, 148, 197, 246, 93, 142, 191, 111, 160, 209, 201, 250, 43, 111, 160, 209, 93, 142, 191, 150, 199, 248, 24, 73, 122, 231, 24, 73, 251, 44, 93, 94, 143, 192, 6, 55, 104, 254, 47, 96, 59, 108, 157, 200, 249, 42, 151, 200, 249, 78, 127, 176, 122, 171, 220, 240, 33, 82, 183, 232, 25, 190, 239, 32, 25, 74, 123, 183, 232, 25, 164, 213, 6, 217, 10, 59, 83, 132, 181, 27, 76, 125, 45, 94, 143, 139, 188, 237, 44, 93, 142, 32, 81, 130, 87, 136, 185, 223, 16, 65, 170, 219, 12, 197, 246, 39, 36, 85, 134, 210, 3, 52, 198, 247, 40, 9, 58, 107, 143, 192, 241, 102, 151, 200, 132, 181, 230, 235, 28, 77, 155, 204, 253, 155, 204, 253, 222, 15, 64, 110, 159, 208, 71, 120, 169, 110, 159, 208, 221, 14, 63, 148, 197, 246, 149, 198, 247, 226, 19, 68, 118, 167, 216, 87, 136, 185, 127, 176, 225, 244, 37, 86, 180, 229, 22, 187, 236, 29, 15, 64, 113, 172, 221, 14, 144, 193, 242, 190, 239, 32, 57, 106, 155, 253, 46, 95, 11, 60, 109, 99, 148, 197, 9, 58, 107, 243, 36, 85, 38, 87, 136, 170, 219, 12, 113, 162, 211, 134, 183, 232, 227, 20, 69, 138, 187, 236, 126, 175, 224, 187, 236, 29, 61, 110, 159, 18, 67, 116, 44, 93, 142, 140, 189, 238, 56, 105, 154, 54, 103, 152, 115, 164, 213, 3, 52, 101, 216, 9, 58, 188, 237, 30, 237, 30, 79, 102, 151, 200, 48, 97, 146, 58, 107, 156, 149, 198, 247, 55, 104, 153, 37, 86, 135, 92, 141, 190, 221, 14, 63, 171, 220, 13, 190, 239, 32, 30, 79, 128, 192, 241, 34, 186, 235, 28, 242, 35, 84, 126, 175, 224, 78, 127, 176, 108, 157, 206, 201, 250, 43, 121, 170, 219, 118, 167, 216, 183, 232, 25, 68, 117, 166, 29, 78, 127, 62, 111, 160, 170, 219, 12, 95, 144, 193, 95, 144, 193, 167, 216, 9, 57, 106, 155, 18, 67, 116, 61, 110, 159, 174, 223, 16, 107, 156, 205, 110, 159, 208, 188, 237, 30, 85, 134, 183, 54, 103, 152, 101, 150, 199, 220, 13, 62, 155, 204, 253, 171, 220, 13, 251, 44, 93, 152, 201, 250, 134, 183, 232, 183, 232, 25, 53, 102, 151, 252, 45, 94, 13, 62, 111, 104, 153, 202, 13, 62, 111, 250, 43, 92, 53, 102, 151, 182, 231, 24, 134, 183, 232, 154, 203, 252, 253, 46, 95, 171, 220, 13, 154, 203, 252, 222, 15, 64, 98, 147, 196, 57, 106, 155, 89, 138, 187, 186, 235, 28, 108, 157, 206, 107, 156, 205, 174, 223, 16, 59, 108, 157, 22, 71, 120, 43, 92, 141, 95, 144, 193, 220, 13, 62, 169, 218, 11, 183, 232, 25, 21, 70, 119, 183, 232, 25, 172, 221, 14, 227, 20, 69, 103, 152, 201, 53, 102, 151, 78, 127, 176, 177, 226, 19, 88, 137, 186, 84, 133, 182, 143, 192, 241, 28, 77, 126, 240, 33, 82, 17, 66, 115, 118, 167, 216, 36, 85, 134, 34, 83, 132, 106, 155, 204, 248, 41, 90, 213, 6, 55, 246, 39, 88, 100, 149, 198, 31, 80, 129, 32, 81, 130, 106, 155, 204, 4, 53, 102, 222, 15, 64, 13, 62, 111, 125, 174, 223, 63, 112, 161, 69, 118, 167, 150, 199, 248, 52, 101, 150, 22, 71, 120, 75, 124, 173, 192, 241, 34, 136, 185, 234, 148, 197, 246, 237, 30, 79, 141, 190, 239, 124, 173, 222, 176, 225, 18, 49, 98, 147, 251, 44, 93, 15, 64, 113, 109, 158, 207, 19, 68, 117, 11, 60, 109, 67, 116, 165, 199, 248, 41, 153, 202, 251, 179, 228, 21, 23, 72, 121, 195, 244, 37, 188, 237, 30, 254, 47, 96, 137, 186, 235, 97, 146, 195, 133, 182, 231, 233, 26, 75, 162, 211, 4, 156, 205, 254, 230, 23, 72, 117, 166, 215, 83, 132, 181, 154, 203, 252, 212, 5, 54, 82, 131, 180, 28, 77, 126, 51, 100, 149, 146, 195, 244, 56, 105, 154, 48, 97, 146, 106, 155, 204, 240, 33, 82, 192, 241, 34, 220, 13, 62, 69, 118, 167, 240, 33, 82, 237, 30, 79, 45, 94, 143, 185, 234, 27, 145, 194, 243, 181, 230, 23, 32, 81, 130, 209, 2, 51, 209, 2, 51, 28, 77, 126, 176, 225, 18, 137, 186, 235, 174, 223, 16, 33, 82, 131, 223, 16, 65, 224, 17, 66, 49, 98, 147, 200, 249, 42, 171, 220, 13, 221, 14, 63, 78, 127, 176, 19, 68, 117, 28, 77, 126, 112, 161, 210, 20, 69, 118, 247, 40, 89, 47, 96, 145, 170, 219, 12, 114, 163, 212, 130, 179, 228, 223, 16, 65, 129, 178, 227, 114, 163, 212, 171, 220, 13, 45, 94, 143, 250, 43, 92, 18, 67, 116, 114, 163, 212, 26, 75, 124, 19, 68, 117, 81, 130, 179, 219, 12, 61, 177, 226, 19, 199, 248, 41, 47, 96, 145, 224, 17, 66, 221, 14, 63, 32, 81, 130, 178, 227, 20, 136, 185, 234, 175, 224, 17, 26, 75, 124, 211, 4, 53, 210, 3, 52, 28, 77, 126, 176, 225, 18, 144, 193, 242, 9, 58, 107, 66, 115, 164, 197, 246, 39, 146, 195, 244, 175, 224, 17, 16, 65, 114, 183, 232, 25, 178, 227, 20, 240, 33, 82, 120, 169, 218, 77, 126, 175, 107, 156, 205, 217, 10, 59, 134, 183, 232, 133, 182, 231, 199, 248, 41, 89, 138, 187, 49, 98, 147, 88, 137, 186, 198, 247, 40, 124, 173, 222, 124, 173, 222, 201, 250, 43, 101, 150, 199, 65, 114, 163, 103, 152, 201, 223, 16, 65, 156, 205, 254, 165, 214, 7, 246, 39, 88, 148, 197, 246, 121, 170, 219, 171, 220, 13, 32, 81, 130, 234, 27, 76, 242, 35, 84, 74, 123, 172, 242, 35, 84, 220, 13, 62, 18, 67, 116, 143, 192, 241, 92, 141, 190, 112, 161, 210, 203, 252, 45, 116, 165, 214, 105, 154, 203, 167, 216, 9, 42, 91, 140, 250, 43, 92, 20, 69, 118, 118, 167, 216, 35, 84, 133, 29, 78, 127, 95, 144, 193, 234, 27, 76, 195, 244, 37, 224, 17, 66, 74, 123, 172, 253, 46, 95, 254, 47, 96, 70, 119, 168, 218, 11, 60, 177, 226, 19, 217, 10, 59, 72, 121, 170, 5, 54, 103, 6, 55, 104, 83, 132, 181, 235, 28, 77, 207, 0, 49, 120, 169, 218, 182, 231, 24, 61, 110, 159, 15, 64, 113, 42, 91, 140, 143, 192, 241, 56, 105, 154, 54, 103, 152, 120, 169, 218, 5, 54, 103, 219, 12, 61, 250, 43, 92, 105, 154, 203, 29, 78, 127, 29, 78, 127, 100, 149, 198, 249, 42, 91, 213, 6, 55, 251, 44, 93, 112, 161, 210, 40, 89, 138, 41, 90, 139, 125, 174, 223, 24, 73, 122, 248, 41, 90, 35, 84, 133, 156, 205, 254, 96, 145, 194, 100, 149, 198, 190, 239, 32, 94, 143, 192, 70, 119, 168, 120, 169, 218, 243, 36, 85, 190, 239, 32, 204, 253, 46, 38, 87, 136, 204, 253, 46, 190, 239, 32, 245, 38, 87, 118, 167, 216, 70, 119, 168, 93, 142, 191, 191, 240, 33, 104, 153, 202, 97, 146, 195, 156, 205, 254, 39, 88, 137, 249, 42, 91, 21, 70, 119, 120, 169, 218, 40, 89, 138, 38, 87, 136, 107, 156, 205, 250, 43, 92, 216, 9, 58, 249, 42, 91, 102, 151, 200, 29, 78, 127, 30, 79, 128, 103, 152, 201, 253, 46, 95, 218, 11, 60, 5, 54, 103, 121, 170, 219, 55, 104, 153, 58, 107, 156, 142, 191, 240, 40, 89, 138, 14, 63, 112]), (3, -1, 0.0, 0.0, BorderTypes::Reflect101, &[0, 49, 98, 37, 86, 135, 148, 197, 246, 77, 126, 175, 80, 129, 178, 157, 206, 255, 52, 101, 150, 21, 70, 119, 64, 113, 162, 181, 230, 23, 116, 165, 214, 125, 174, 223, 208, 1, 50, 109, 158, 207, 84, 133, 182, 133, 182, 231, 0, 49, 98, 197, 246, 39, 212, 5, 54, 45, 94, 143, 208, 1, 50, 189, 238, 31, 244, 37, 86, 117, 166, 215, 64, 113, 162, 85, 134, 183, 180, 229, 22, 93, 142, 191, 80, 129, 178, 141, 190, 239, 20, 69, 118, 229, 22, 71, 0, 49, 98, 101, 150, 199, 20, 69, 118, 13, 62, 111, 80, 129, 178, 221, 14, 63, 180, 229, 22, 213, 6, 55, 64, 113, 162, 245, 38, 87, 244, 37, 86, 61, 110, 159, 208, 1, 50, 173, 222, 15, 212, 5, 54, 69, 118, 167, 0, 49, 98, 5, 54, 103, 84, 133, 182, 237, 30, 79, 208, 1, 50, 253, 46, 95, 116, 165, 214, 53, 102, 151, 64, 113, 162, 149, 198, 247, 52, 101, 150, 29, 78, 127, 80, 129, 178, 205, 254, 47, 148, 197, 246, 165, 214, 7, 0, 49, 98, 165, 214, 7, 148, 197, 246, 205, 254, 47, 80, 129, 178, 29, 78, 127, 111, 160, 209, 151, 200, 249, 9, 58, 107, 197, 246, 39, 203, 252, 45, 27, 76, 125, 181, 230, 23, 153, 202, 251, 199, 248, 41, 63, 112, 161, 1, 50, 99, 13, 62, 111, 99, 148, 197, 3, 52, 101, 237, 30, 79, 33, 82, 131, 159, 208, 1, 103, 152, 201, 121, 170, 219, 213, 6, 55, 123, 172, 221, 107, 156, 205, 165, 214, 7, 41, 90, 139, 247, 40, 89, 15, 64, 113, 113, 162, 211, 29, 78, 127, 19, 68, 117, 83, 132, 181, 221, 14, 63, 177, 226, 19, 207, 0, 49, 55, 104, 153, 233, 26, 75, 229, 22, 71, 43, 92, 141, 187, 236, 29, 149, 198, 247, 185, 234, 27, 39, 88, 137, 223, 16, 65, 225, 18, 67, 45, 94, 143, 195, 244, 37, 163, 212, 5, 205, 254, 47, 65, 114, 163, 255, 48, 97, 7, 56, 105, 89, 138, 187, 245, 38, 87, 219, 12, 61, 11, 60, 109, 133, 182, 231, 73, 122, 171, 87, 136, 185, 175, 224, 17, 81, 130, 179, 61, 110, 159, 115, 164, 213, 243, 36, 85, 189, 238, 31, 209, 2, 51, 47, 96, 145, 215, 8, 57, 201, 250, 43, 5, 54, 103, 139, 188, 237, 91, 140, 189, 222, 15, 64, 9, 58, 107, 126, 175, 224, 61, 110, 159, 70, 119, 168, 153, 202, 251, 54, 103, 152, 29, 78, 127, 78, 127, 176, 201, 250, 43, 142, 191, 240, 157, 206, 255, 246, 39, 88, 153, 202, 251, 134, 183, 232, 189, 238, 31, 62, 111, 160, 9, 58, 107, 30, 79, 128, 125, 174, 223, 38, 87, 136, 25, 74, 123, 86, 135, 184, 221, 14, 63, 174, 223, 16, 201, 250, 43, 46, 95, 144, 221, 14, 63, 214, 7, 56, 25, 74, 123, 166, 215, 8, 125, 174, 223, 158, 207, 0, 9, 58, 107, 190, 239, 32, 189, 238, 31, 6, 55, 104, 153, 202, 251, 118, 167, 216, 157, 206, 255, 14, 63, 112, 201, 250, 43, 206, 255, 48, 29, 78, 127, 182, 231, 24, 153, 202, 251, 198, 247, 40, 61, 110, 159, 254, 47, 96, 9, 58, 107, 94, 143, 192, 253, 46, 95, 230, 23, 72, 25, 74, 123, 150, 199, 248, 93, 142, 191, 110, 159, 208, 201, 250, 43, 110, 159, 208, 93, 142, 191, 150, 199, 248, 25, 74, 123, 230, 23, 72, 253, 46, 95, 94, 143, 192, 9, 58, 107, 254, 47, 96, 61, 110, 159, 198, 247, 40, 153, 202, 251, 77, 126, 175, 123, 172, 221, 243, 36, 85, 181, 230, 23, 193, 242, 35, 23, 72, 121, 183, 232, 25, 161, 210, 3, 213, 6, 55, 83, 132, 181, 27, 76, 125, 45, 94, 143, 137, 186, 235, 47, 96, 145, 31, 80, 129, 89, 138, 187, 221, 14, 63, 171, 220, 13, 195, 244, 37, 37, 86, 135, 209, 2, 51, 199, 248, 41, 7, 56, 105, 145, 194, 243, 101, 150, 199, 131, 180, 229, 235, 28, 77, 157, 206, 255, 153, 202, 251, 223, 16, 65, 111, 160, 209, 73, 122, 171, 109, 158, 207, 219, 12, 61, 147, 196, 245, 149, 198, 247, 225, 18, 67, 119, 168, 217, 87, 136, 185, 129, 178, 227, 245, 38, 87, 179, 228, 21, 187, 236, 29, 13, 62, 111, 169, 218, 11, 143, 192, 241, 191, 240, 33, 57, 106, 155, 253, 46, 95, 11, 60, 109, 99, 148, 197, 5, 54, 103, 241, 34, 83, 39, 88, 137, 167, 216, 9, 113, 162, 211, 133, 182, 231, 227, 20, 69, 139, 188, 237, 125, 174, 223, 185, 234, 27, 63, 112, 161, 15, 64, 113, 41, 90, 139, 141, 190, 239, 59, 108, 157, 51, 100, 149, 117, 166, 215, 1, 50, 99, 215, 8, 57, 188, 237, 30, 237, 30, 79, 104, 153, 202, 45, 94, 143, 60, 109, 158, 149, 198, 247, 56, 105, 154, 37, 86, 135, 92, 141, 190, 221, 14, 63, 168, 217, 10, 189, 238, 31, 28, 77, 126, 197, 246, 39, 184, 233, 26, 245, 38, 87, 124, 173, 222, 77, 126, 175, 104, 153, 202, 205, 254, 47, 124, 173, 222, 117, 166, 215, 184, 233, 26, 69, 118, 167, 28, 77, 126, 61, 110, 159, 168, 217, 10, 93, 142, 191, 92, 141, 190, 165, 214, 7, 56, 105, 154, 21, 70, 119, 60, 109, 158, 173, 222, 15, 104, 153, 202, 109, 158, 207, 188, 237, 30, 85, 134, 183, 56, 105, 154, 101, 150, 199, 220, 13, 62, 157, 206, 255, 168, 217, 10, 253, 46, 95, 156, 205, 254, 133, 182, 231, 184, 233, 26, 53, 102, 151, 252, 45, 94, 13, 62, 111, 104, 153, 202, 13, 62, 111, 252, 45, 94, 53, 102, 151, 184, 233, 26, 133, 182, 231, 156, 205, 254, 253, 46, 95, 168, 217, 10, 157, 206, 255, 220, 13, 62, 101, 150, 199, 56, 105, 154, 85, 134, 183, 188, 237, 30, 109, 158, 207, 104, 153, 202, 173, 222, 15, 60, 109, 158, 21, 70, 119, 43, 92, 141, 95, 144, 193, 221, 14, 63, 165, 214, 7, 183, 232, 25, 19, 68, 117, 185, 234, 27, 169, 218, 11, 227, 20, 69, 103, 152, 201, 53, 102, 151, 77, 126, 175, 175, 224, 17, 91, 140, 189, 81, 130, 179, 145, 194, 243, 27, 76, 125, 239, 32, 81, 13, 62, 111, 117, 166, 215, 39, 88, 137, 35, 84, 133, 105, 154, 203, 249, 42, 91, 211, 4, 53, 247, 40, 89, 101, 150, 199, 29, 78, 127, 31, 80, 129, 107, 156, 205, 1, 50, 99, 225, 18, 67, 11, 60, 109, 127, 176, 225, 61, 110, 159, 69, 118, 167, 151, 200, 249, 51, 100, 149, 25, 74, 123, 73, 122, 171, 195, 244, 37, 135, 184, 233, 149, 198, 247, 237, 30, 79, 143, 192, 241, 123, 172, 221, 177, 226, 19, 49, 98, 147, 251, 44, 93, 15, 64, 113, 109, 158, 207, 21, 70, 119, 7, 56, 105, 67, 116, 165, 201, 250, 43, 153, 202, 251, 179, 228, 21, 23, 72, 121, 197, 246, 39, 189, 238, 31, 255, 48, 97, 139, 188, 237, 97, 146, 195, 129, 178, 227, 235, 28, 77, 159, 208, 1, 157, 206, 255, 229, 22, 71, 119, 168, 217, 83, 132, 181, 154, 203, 252, 209, 2, 51, 82, 131, 180, 29, 78, 127, 50, 99, 148, 145, 194, 243, 58, 107, 156, 45, 94, 143, 106, 155, 204, 241, 34, 83, 194, 243, 36, 221, 14, 63, 66, 115, 164, 241, 34, 83, 234, 27, 76, 45, 94, 143, 186, 235, 28, 145, 194, 243, 178, 227, 20, 29, 78, 127, 210, 3, 52, 209, 2, 51, 26, 75, 124, 173, 222, 15, 138, 187, 236, 177, 226, 19, 34, 83, 132, 221, 14, 63, 226, 19, 68, 49, 98, 147, 202, 251, 44, 173, 222, 15, 218, 11, 60, 81, 130, 179, 18, 67, 116, 29, 78, 127, 114, 163, 212, 17, 66, 115, 250, 43, 92, 45, 94, 143, 170, 219, 12, 113, 162, 211, 130, 179, 228, 221, 14, 63, 130, 179, 228, 113, 162, 211, 170, 219, 12, 45, 94, 143, 250, 43, 92, 17, 66, 115, 114, 163, 212, 29, 78, 127, 18, 67, 116, 81, 130, 179, 218, 11, 60, 173, 222, 15, 202, 251, 44, 49, 98, 147, 226, 19, 68, 221, 14, 63, 34, 83, 132, 177, 226, 19, 138, 187, 236, 173, 222, 15, 26, 75, 124, 209, 2, 51, 210, 3, 52, 29, 78, 127, 178, 227, 20, 145, 194, 243, 9, 58, 107, 67, 116, 165, 199, 248, 41, 149, 198, 247, 173, 222, 15, 15, 64, 113, 187, 236, 29, 177, 226, 19, 241, 34, 83, 123, 172, 221, 79, 128, 177, 109, 158, 207, 213, 6, 55, 135, 184, 233, 131, 180, 229, 201, 250, 43, 89, 138, 187, 51, 100, 149, 87, 136, 185, 197, 246, 39, 125, 174, 223, 127, 176, 225, 203, 252, 45, 97, 146, 195, 65, 114, 163, 107, 156, 205, 223, 16, 65, 157, 206, 255, 165, 214, 7, 247, 40, 89, 147, 196, 245, 121, 170, 219, 169, 218, 11, 35, 84, 133, 231, 24, 73, 245, 38, 87, 77, 126, 175, 239, 32, 81, 219, 12, 61, 17, 66, 115, 145, 194, 243, 91, 140, 189, 111, 160, 209, 205, 254, 47, 117, 166, 215, 103, 152, 201, 163, 212, 5, 41, 90, 139, 249, 42, 91, 19, 68, 117, 119, 168, 217, 37, 86, 135, 29, 78, 127, 95, 144, 193, 235, 28, 77, 193, 242, 35, 225, 18, 67, 75, 124, 173, 255, 48, 97, 253, 46, 95, 69, 118, 167, 215, 8, 57, 179, 228, 21, 217, 10, 59, 73, 122, 171, 3, 52, 101, 7, 56, 105, 85, 134, 183, 237, 30, 79, 207, 0, 49, 120, 169, 218, 181, 230, 23, 60, 109, 158, 13, 62, 111, 40, 89, 138, 141, 190, 239, 60, 109, 158, 53, 102, 151, 120, 169, 218, 5, 54, 103, 220, 13, 62, 253, 46, 95, 104, 153, 202, 29, 78, 127, 28, 77, 126, 101, 150, 199, 248, 41, 90, 213, 6, 55, 252, 45, 94, 109, 158, 207, 40, 89, 138, 45, 94, 143, 124, 173, 222, 21, 70, 119, 248, 41, 90, 37, 86, 135, 156, 205, 254, 93, 142, 191, 104, 153, 202, 189, 238, 31, 92, 141, 190, 69, 118, 167, 120, 169, 218, 245, 38, 87, 188, 237, 30, 205, 254, 47, 40, 89, 138, 205, 254, 47, 188, 237, 30, 245, 38, 87, 120, 169, 218, 69, 118, 167, 92, 141, 190, 189, 238, 31, 104, 153, 202, 93, 142, 191, 156, 205, 254, 37, 86, 135, 248, 41, 90, 21, 70, 119, 124, 173, 222, 45, 94, 143, 40, 89, 138, 109, 158, 207, 252, 45, 94, 213, 6, 55, 248, 41, 90, 101, 150, 199, 28, 77, 126, 29, 78, 127, 104, 153, 202, 253, 46, 95, 220, 13, 62, 5, 54, 103, 120, 169, 218, 53, 102, 151, 60, 109, 158, 141, 190, 239, 40, 89, 138, 13, 62, 111]), (3, 1, 40.0, 3.0, BorderTypes::Reflect101, &[1, 50, 99, 36, 85, 134, 148, 197, 246, 78, 127, 176, 79, 128, 177, 157, 206, 255, 50, 99, 148, 23, 72, 121, 64, 113, 162, 181, 230, 23, 120, 169, 218, 121, 170, 219, 208, 1, 50, 105, 154, 203, 88, 137, 186, 133, 182, 231, 0, 49, 98, 197, 246, 39, 212, 5, 54, 45, 94, 143, 208, 1, 50, 189, 238, 31, 244, 37, 86, 117, 166, 215, 69, 118, 167, 80, 129, 178, 180, 229, 22, 88, 137, 186, 85, 134, 183, 141, 190, 239, 20, 69, 118, 229, 22, 71, 0, 49, 98, 101, 150, 199, 17, 66, 115, 16, 65, 114, 79, 128, 177, 221, 14, 63, 180, 229, 22, 213, 6, 55, 58, 107, 156, 240, 33, 82, 239, 32, 81, 53, 102, 151, 208, 1, 50, 167, 216, 9, 212, 5, 54, 66, 115, 164, 2, 51, 100, 5, 54, 103, 87, 136, 185, 241, 34, 83, 215, 8, 57, 253, 46, 95, 124, 173, 222, 62, 111, 160, 65, 114, 163, 149, 198, 247, 52, 101, 150, 35, 84, 133, 82, 131, 180, 205, 254, 47, 148, 197, 246, 165, 214, 7, 0, 49, 98, 165, 214, 7, 148, 197, 246, 205, 254, 47, 80, 129, 178, 29, 78, 127, 112, 161, 210, 151, 200, 249, 9, 58, 107, 200, 249, 42, 200, 249, 42, 27, 76, 125, 181, 230, 23, 153, 202, 251, 199, 248, 41, 63, 112, 161, 6, 55, 104, 8, 57, 106, 99, 148, 197, 3, 52, 101, 237, 30, 79, 33, 82, 131, 159, 208, 1, 108, 157, 206, 116, 165, 214, 213, 6, 55, 118, 167, 216, 112, 161, 210, 165, 214, 7, 41, 90, 139, 247, 40, 89, 15, 64, 113, 113, 162, 211, 25, 74, 123, 23, 72, 121, 83, 132, 181, 221, 14, 63, 177, 226, 19, 207, 0, 49, 55, 104, 153, 231, 24, 73, 231, 24, 73, 43, 92, 141, 187, 236, 29, 147, 196, 245, 185, 234, 27, 39, 88, 137, 226, 19, 68, 227, 20, 69, 45, 94, 143, 189, 238, 31, 168, 217, 10, 202, 251, 44, 65, 114, 163, 255, 48, 97, 7, 56, 105, 89, 138, 187, 244, 37, 86, 220, 13, 62, 16, 65, 114, 133, 182, 231, 77, 126, 175, 83, 132, 181, 178, 227, 20, 77, 126, 175, 65, 114, 163, 115, 164, 213, 243, 36, 85, 189, 238, 31, 209, 2, 51, 47, 96, 145, 215, 8, 57, 201, 250, 43, 5, 54, 103, 139, 188, 237, 91, 140, 189, 222, 15, 64, 9, 58, 107, 126, 175, 224, 65, 114, 163, 66, 115, 164, 153, 202, 251, 50, 99, 148, 33, 82, 131, 78, 127, 176, 201, 250, 43, 147, 196, 245, 152, 201, 250, 246, 39, 88, 148, 197, 246, 139, 188, 237, 189, 238, 31, 62, 111, 160, 14, 63, 112, 25, 74, 123, 125, 174, 223, 33, 82, 131, 30, 79, 128, 86, 135, 184, 221, 14, 63, 177, 226, 19, 198, 247, 40, 46, 95, 144, 218, 11, 60, 217, 10, 59, 25, 74, 123, 166, 215, 8, 125, 174, 223, 158, 207, 0, 9, 58, 107, 190, 239, 32, 189, 238, 31, 7, 56, 105, 151, 200, 249, 119, 168, 217, 154, 203, 252, 18, 67, 116, 201, 250, 43, 201, 250, 43, 29, 78, 127, 182, 231, 24, 149, 198, 247, 198, 247, 40, 61, 110, 159, 254, 47, 96, 9, 58, 107, 94, 143, 192, 247, 40, 89, 232, 25, 74, 25, 74, 123, 145, 194, 243, 97, 146, 195, 106, 155, 204, 198, 247, 40, 106, 155, 204, 98, 147, 196, 149, 198, 247, 26, 75, 124, 234, 27, 76, 249, 42, 91, 94, 143, 192, 9, 58, 107, 254, 47, 96, 61, 110, 159, 198, 247, 40, 153, 202, 251, 77, 126, 175, 123, 172, 221, 243, 36, 85, 186, 235, 28, 188, 237, 30, 23, 72, 121, 179, 228, 21, 165, 214, 7, 213, 6, 55, 83, 132, 181, 32, 81, 130, 40, 89, 138, 137, 186, 235, 42, 91, 140, 36, 85, 134, 89, 138, 187, 221, 14, 63, 175, 224, 17, 191, 240, 33, 37, 86, 135, 209, 2, 51, 199, 248, 41, 7, 56, 105, 145, 194, 243, 103, 152, 201, 129, 178, 227, 235, 28, 77, 155, 204, 253, 155, 204, 253, 223, 16, 65, 110, 159, 208, 74, 123, 172, 108, 157, 206, 219, 12, 61, 148, 197, 246, 148, 197, 246, 225, 18, 67, 117, 166, 215, 89, 138, 187, 129, 178, 227, 241, 34, 83, 185, 234, 27, 184, 233, 26, 18, 67, 116, 174, 223, 16, 143, 192, 241, 191, 240, 33, 57, 106, 155, 253, 46, 95, 11, 60, 109, 99, 148, 197, 9, 58, 107, 241, 34, 83, 39, 88, 137, 172, 221, 14, 116, 165, 214, 129, 178, 227, 230, 23, 72, 133, 182, 231, 130, 179, 228, 185, 234, 27, 63, 112, 161, 19, 68, 117, 38, 87, 136, 141, 190, 239, 55, 104, 153, 55, 104, 153, 117, 166, 215, 1, 50, 99, 215, 8, 57, 188, 237, 30, 237, 30, 79, 104, 153, 202, 50, 99, 148, 55, 104, 153, 149, 198, 247, 51, 100, 149, 42, 91, 140, 92, 141, 190, 221, 14, 63, 173, 222, 15, 184, 233, 26, 28, 77, 126, 192, 241, 34, 189, 238, 31, 245, 38, 87, 124, 173, 222, 80, 129, 178, 101, 150, 199, 205, 254, 47, 121, 170, 219, 120, 169, 218, 184, 233, 26, 69, 118, 167, 30, 79, 128, 60, 109, 158, 168, 217, 10, 93, 142, 191, 92, 141, 190, 165, 214, 7, 55, 104, 153, 23, 72, 121, 59, 108, 157, 173, 222, 15, 106, 155, 204, 107, 156, 205, 188, 237, 30, 83, 132, 181, 58, 107, 156, 101, 150, 199, 224, 17, 66, 153, 202, 251, 173, 222, 15, 248, 41, 90, 149, 198, 247, 135, 184, 233, 184, 233, 26, 53, 102, 151, 252, 45, 94, 13, 62, 111, 104, 153, 202, 13, 62, 111, 248, 41, 90, 53, 102, 151, 184, 233, 26, 136, 185, 234, 149, 198, 247, 250, 43, 92, 170, 219, 12, 155, 204, 253, 221, 14, 63, 101, 150, 199, 58, 107, 156, 83, 132, 181, 188, 237, 30, 107, 156, 205, 106, 155, 204, 173, 222, 15, 59, 108, 157, 22, 71, 120, 43, 92, 141, 95, 144, 193, 221, 14, 63, 170, 219, 12, 178, 227, 20, 19, 68, 117, 180, 229, 22, 174, 223, 16, 227, 20, 69, 103, 152, 201, 57, 106, 155, 73, 122, 171, 175, 224, 17, 87, 136, 185, 85, 134, 183, 145, 194, 243, 27, 76, 125, 239, 32, 81, 13, 62, 111, 117, 166, 215, 37, 86, 135, 37, 86, 135, 105, 154, 203, 248, 41, 90, 212, 5, 54, 246, 39, 88, 101, 150, 199, 30, 79, 128, 30, 79, 128, 107, 156, 205, 1, 50, 99, 225, 18, 67, 11, 60, 109, 127, 176, 225, 65, 114, 163, 66, 115, 164, 150, 199, 248, 48, 97, 146, 30, 79, 128, 73, 122, 171, 191, 240, 33, 139, 188, 237, 142, 191, 240, 237, 30, 79, 141, 190, 239, 125, 174, 223, 177, 226, 19, 49, 98, 147, 251, 44, 93, 15, 64, 113, 109, 158, 207, 19, 68, 117, 14, 63, 112, 67, 116, 165, 196, 245, 38, 148, 197, 246, 183, 232, 25, 26, 75, 124, 192, 241, 34, 193, 242, 35, 254, 47, 96, 138, 187, 236, 99, 148, 197, 127, 176, 225, 235, 28, 77, 159, 208, 1, 157, 206, 255, 229, 22, 71, 118, 167, 216, 85, 134, 183, 154, 203, 252, 209, 2, 51, 82, 131, 180, 34, 83, 132, 45, 94, 143, 145, 194, 243, 53, 102, 151, 50, 99, 148, 106, 155, 204, 241, 34, 83, 194, 243, 36, 221, 14, 63, 66, 115, 164, 238, 31, 80, 237, 30, 79, 45, 94, 143, 186, 235, 28, 145, 194, 243, 178, 227, 20, 29, 78, 127, 210, 3, 52, 209, 2, 51, 26, 75, 124, 173, 222, 15, 138, 187, 236, 177, 226, 19, 34, 83, 132, 223, 16, 65, 224, 17, 66, 49, 98, 147, 200, 249, 42, 175, 224, 17, 218, 11, 60, 81, 130, 179, 23, 72, 121, 25, 74, 123, 114, 163, 212, 18, 67, 116, 248, 41, 90, 45, 94, 143, 174, 223, 16, 117, 166, 215, 127, 176, 225, 226, 19, 68, 127, 176, 225, 116, 165, 214, 170, 219, 12, 45, 94, 143, 250, 43, 92, 17, 66, 115, 114, 163, 212, 27, 76, 125, 20, 69, 118, 81, 130, 179, 223, 16, 65, 179, 228, 21, 196, 245, 38, 49, 98, 147, 225, 18, 67, 224, 17, 66, 35, 84, 133, 177, 226, 19, 138, 187, 236, 173, 222, 15, 26, 75, 124, 209, 2, 51, 210, 3, 52, 29, 78, 127, 178, 227, 20, 145, 194, 243, 9, 58, 107, 67, 116, 165, 199, 248, 41, 149, 198, 247, 173, 222, 15, 15, 64, 113, 183, 232, 25, 181, 230, 23, 241, 34, 83, 123, 172, 221, 81, 130, 179, 107, 156, 205, 213, 6, 55, 133, 182, 231, 133, 182, 231, 201, 250, 43, 88, 137, 186, 52, 101, 150, 86, 135, 184, 197, 246, 39, 126, 175, 224, 126, 175, 224, 203, 252, 45, 95, 144, 193, 67, 116, 165, 107, 156, 205, 223, 16, 65, 157, 206, 255, 165, 214, 7, 247, 40, 89, 144, 193, 242, 124, 173, 222, 169, 218, 11, 35, 84, 133, 236, 29, 78, 240, 33, 82, 77, 126, 175, 234, 27, 76, 225, 18, 67, 20, 69, 118, 141, 190, 239, 94, 143, 192, 108, 157, 206, 200, 249, 42, 114, 163, 212, 106, 155, 204, 166, 215, 8, 41, 90, 139, 249, 42, 91, 19, 68, 117, 119, 168, 217, 35, 84, 133, 31, 80, 129, 95, 144, 193, 235, 28, 77, 188, 237, 30, 229, 22, 71, 75, 124, 173, 253, 46, 95, 253, 46, 95, 69, 118, 167, 216, 9, 58, 179, 228, 21, 217, 10, 59, 73, 122, 171, 5, 54, 103, 5, 54, 103, 85, 134, 183, 235, 28, 77, 211, 4, 53, 120, 169, 218, 181, 230, 23, 60, 109, 158, 16, 65, 114, 37, 86, 135, 141, 190, 239, 57, 106, 155, 56, 105, 154, 120, 169, 218, 5, 54, 103, 221, 14, 63, 252, 45, 94, 104, 153, 202, 29, 78, 127, 28, 77, 126, 101, 150, 199, 247, 40, 89, 215, 8, 57, 251, 44, 93, 109, 158, 207, 42, 91, 140, 43, 92, 141, 124, 173, 222, 21, 70, 119, 248, 41, 90, 37, 86, 135, 156, 205, 254, 97, 146, 195, 100, 149, 198, 189, 238, 31, 88, 137, 186, 73, 122, 171, 120, 169, 218, 245, 38, 87, 193, 242, 35, 200, 249, 42, 41, 90, 139, 200, 249, 42, 193, 242, 35, 245, 38, 87, 126, 175, 224, 78, 127, 176, 96, 145, 194, 197, 246, 39, 107, 156, 205, 100, 149, 198, 156, 205, 254, 40, 89, 138, 249, 42, 91, 20, 69, 118, 121, 170, 219, 40, 89, 138, 37, 86, 135, 102, 151, 200, 244, 37, 86, 215, 8, 57, 241, 34, 83, 95, 144, 193, 28, 77, 126, 29, 78, 127, 102, 151, 200, 250, 43, 92, 221, 14, 63, 5, 54, 103, 120, 169, 218, 56, 105, 154, 57, 106, 155, 141, 190, 239, 37, 86, 135, 18, 67, 116])];
    /// `outputs` for f32: (channels, d, sigma_color, sigma_space, border, output).
    #[allow(clippy::type_complexity)]
    #[rustfmt::skip]
    pub const F32: &[(usize, i32, f64, f64, BorderTypes, &[f32])] = &[(1, 5, 50.0, 50.0, BorderTypes::Reflect101, &[21.718435, 8.711407, 19.592842, 19.546352, 20.902924, 23.425438, 15.052202, 21.137886, 19.199265, 23.150618, 15.365865, 18.518661, 22.750015, 24.205664, 17.67447, 27.221336, 16.226906, 22.028738, 26.934101, 30.134094, 30.945646, 26.191801, 26.702374, 31.352953, 21.662798, 23.871473, 11.668897, 18.151236, 15.184768, 17.896091, 23.686438, 33.579426, 18.880493, 18.299858, 19.245241, 22.579264, 18.964615, 29.661745, 32.653065, 33.040295, 25.802977, 39.24375, 39.362747, 26.606344, 34.532722, 34.93289, 32.525146, 21.39081, 14.230504, 8.667549, 17.978182, 42.49506, 40.439705, 30.599773, 20.263357, 18.747196, 17.953537, 21.178663, 15.928442, 15.406124, 23.135275, 29.60339, 38.47975, 34.245625, 23.193237, 26.680574, 31.84229, 23.648005, 19.377638, 23.251642, 11.376139, 22.136234, 16.012838, 24.46117, 26.438581, 17.260914, 25.746729, 17.834671, 26.466536, 18.019331, 15.513755, 13.445511, 22.850855, 14.837173, 27.140285, 15.131728, 25.7083, 19.984228, 24.902178, 25.778563, 25.530224, 25.841635, 27.613325, 21.938704, 30.970066, 15.493093, 23.042786, 15.106355, 16.982801, 20.191252, 29.791313, 27.409723, 31.208488, 21.935917, 30.04302, 29.020254, 23.621119, 30.292084, 29.598, 29.996008, 27.54055, 36.83532, 37.350796, 24.78677, 33.16907, 33.980335, 35.529324, 20.899797, 30.482176, 8.801903, 22.898748, 36.106293, 41.57635, 20.351278, 22.214987, 16.8243, 20.253492, 23.890375, 18.933708, 18.195986, 22.832638, 33.851387, 34.175472, 35.21208, 23.459818, 28.61166, 28.855808, 21.788736, 21.709105, 19.88641, 23.274069, 15.898367, 24.762794, 21.085674, 19.257198, 22.719814, 15.376876, 22.378675, 21.418713, 26.557253, 19.592455, 23.94178, 24.381279, 27.265331, 21.97339, 27.75043, 17.271408, 22.062967, 17.91746, 19.819609, 19.930874, 21.405804, 23.230751, 26.82584, 23.41834, 30.72206, 26.825834, 27.107534, 25.049385, 26.073788, 25.960785, 24.609812, 24.205606, 26.887922, 28.646542, 28.52955, 25.904564, 27.178452, 23.032984, 28.127224, 27.33146, 36.10116, 33.35134, 26.238628, 30.552195, 31.888952, 33.959312, 24.453861, 30.110962, 12.84946, 19.5044, 33.828487, 36.27024, 23.71784, 21.585747, 21.055471, 25.092169, 29.302938, 25.127193, 21.013968, 25.924473, 24.851738, 30.050056, 27.30246, 24.62906, 20.203953, 26.811754, 20.932764, 25.842215, 19.750435, 26.306381, 28.726067, 28.710466, 24.981697, 28.520905, 16.41826, 26.132551, 19.748053, 29.578909, 22.635386, 21.661781, 17.040913, 22.980194, 17.499514, 27.332727, 24.062595, 27.105556, 22.466837, 24.915407, 24.639286, 23.803452, 20.734951, 21.466196, 25.0824, 27.107096, 25.985146, 29.04639, 28.248993, 27.328724, 26.16271, 20.827621, 24.618671, 20.394138, 25.277546, 30.260138, 30.829252, 26.901176, 22.908627, 23.672972, 25.264593, 32.6778, 34.544353, 36.52034, 27.05304, 31.510033, 29.409122, 32.107746, 23.375336, 34.07914, 9.834114, 16.414814, 16.497334, 30.642237, 18.68155, 25.930603, 26.05112, 30.804443, 31.686396, 32.408894, 29.01332, 26.042543, 21.35576, 17.740473, 20.008053, 18.896122, 20.702475, 18.639336, 21.956509, 15.191588, 21.5336, 28.484346, 32.124725, 27.884117, 26.07985, 16.807306, 21.693666, 15.84263, 24.225399, 24.905117, 31.591845, 21.55139, 27.656729, 21.932558, 29.632515, 25.818552, 28.369993, 28.536598, 25.203224, 23.551495, 22.044586, 24.167912, 22.40482, 21.376045, 23.25675, 26.66036, 25.809277, 21.467213, 25.153704, 24.997929, 16.105946, 19.926895, 15.7909565, 20.95706, 18.214441, 23.707327, 24.965664, 21.798874, 18.64554, 19.924025, 22.413475, 30.52612, 37.034172, 35.672417, 34.72125, 32.427814, 31.05356, 30.258087, 22.289988, 33.713272, 10.514088, 13.404435, 10.744058, 23.763851, 18.12277, 30.277565, 31.04381, 32.36177, 34.204906, 35.578007, 37.009644, 30.298676, 22.415411, 20.173178, 22.78908, 21.703615, 24.941673, 27.934782, 18.226944, 21.183977, 16.334875, 28.039711, 26.231045, 31.54907, 20.834177, 26.091969, 15.436002, 26.56113, 21.869936, 33.037815, 27.649023, 28.32483, 21.111965, 28.181442, 24.448166, 26.209488, 29.45989, 20.95013, 26.170458, 17.716223, 22.217667, 20.199644, 23.6907, 23.56908, 29.75066, 28.153955, 29.13688, 26.85537, 21.835436, 18.167961, 23.81024, 14.579381, 23.60612, 17.195263, 20.046959, 17.08562, 18.99949, 16.89618, 18.104654, 15.930636, 19.453756, 28.508015, 31.537828, 34.914772, 34.497883, 33.322575, 28.56018, 28.410437, 21.197844, 33.363068, 11.187707, 10.486157, 6.0357027, 9.986747, 17.535772, 30.596827, 31.881767, 33.94954, 30.037258, 38.905617, 36.8868, 34.76379, 27.778706, 26.183363, 25.394213, 29.144293, 29.045788, 28.432983, 27.649626, 22.874437, 27.021658, 21.05364, 29.390917, 22.404236, 22.272858, 14.348084, 20.699144, 16.298943, 26.012789, 28.382673, 32.741604, 27.96161, 35.725533, 27.103035, 31.91808, 29.67648, 26.061632, 31.260395, 20.280153, 29.323185, 22.484539, 23.753405, 23.422012, 26.351591, 27.860802, 27.595316, 28.78558, 28.29188, 26.777147, 28.33327, 27.391947, 31.18104, 23.750738, 26.065935, 21.494614, 18.428444, 16.88141, 20.724115, 17.438305, 26.600079, 20.666998, 26.636059, 26.038437, 30.132061, 34.28099, 30.110344, 26.063831, 26.564924, 20.098925, 33.028748, 11.854927, 11.800702, 4.9445004, 9.295655, 16.902296, 35.0295, 36.86093, 35.58868, 31.531652, 34.042385, 36.80809, 32.694126, 33.113625, 27.961945, 27.978153, 26.209469, 24.456528, 24.664776, 27.065283, 28.932959, 24.548471, 21.063395, 20.004238, 26.5932, 17.064278, 23.876163, 14.487823, 26.94819, 23.862717, 32.287514, 27.972595, 29.576729, 28.480341, 32.74741, 25.960615, 24.779076, 29.384825, 22.779337, 31.11681, 22.063025, 27.757984, 22.780464, 23.271935, 24.355282, 24.01435, 24.773556, 26.445211, 29.111162, 30.419212, 32.427715, 34.399986, 27.685766, 29.73926, 28.529678, 24.515995, 32.204674, 31.62434, 26.13602, 34.563957, 33.650764, 23.178589, 25.709633, 21.378607, 26.07879, 30.954908, 27.400106, 23.954796, 25.008669, 19.170778, 32.760517, 12.426083, 12.914049, 6.6561937, 8.190533, 19.733423, 38.779804, 41.066154, 40.325413, 27.327929, 36.40657, 35.82048, 30.08851, 37.216187, 32.67905, 29.596817, 17.678001, 12.847082, 13.489779, 20.52084, 29.831974, 29.028933, 16.405968, 24.882395, 18.924124, 19.749718, 12.72677, 20.10877, 16.611008, 22.719616, 26.257751, 25.858423, 27.915985, 33.06271, 24.254417, 26.874592, 26.46803, 21.879324, 33.15329, 26.652672, 32.84852, 21.811354, 26.975199, 23.234087, 19.61581, 19.677189, 22.188972, 22.671072, 25.906569, 32.701782, 34.674973, 27.967777, 30.30059, 29.25553, 27.187593, 32.145508, 31.755835, 35.370766, 31.387016, 34.517162, 38.649017, 29.723246, 22.971724, 23.43312, 24.104074, 29.327387, 26.09955, 23.00018, 24.208433, 18.64304, 32.587803, 12.7300625, 13.480655, 7.463024, 9.118615, 21.319517, 40.613937, 42.998062, 38.911587, 25.909742, 27.628935, 27.290007, 25.189241, 33.558365, 37.20273, 25.975822, 14.242798, 10.087924, 11.46303, 13.302249, 22.609732, 27.358362]), (1, 9, 30.0, 4.0, BorderTypes::Replicate, &[4.488805, 9.3665, 19.871016, 15.259915, 15.703427, 21.196716, 14.968087, 13.045642, 16.37415, 25.833012, 22.00247, 23.67279, 28.0466, 21.713737, 20.301609, 24.434025, 13.11974, 30.505936, 33.616024, 20.254732, 35.413322, 33.183094, 36.617393, 24.925417, 20.030212, 20.8349, 25.530632, 20.02904, 19.226725, 24.158228, 12.115833, 30.973589, 8.353344, 17.393602, 10.365722, 11.403896, 19.995916, 34.02518, 33.38048, 38.18623, 26.619122, 41.57971, 41.61756, 26.133017, 38.233276, 33.23365, 34.250362, 16.785446, 8.965702, 7.868472, 17.113989, 39.82705, 35.773724, 38.958755, 26.033192, 18.226995, 16.398764, 20.033594, 15.672389, 16.195065, 20.433867, 28.849213, 26.005922, 29.92516, 14.796279, 29.550528, 25.531334, 28.325546, 16.723919, 11.231405, 17.384151, 21.030878, 12.240748, 25.5351, 25.216923, 13.73757, 23.406317, 22.531633, 25.649479, 17.55821, 14.904228, 16.5886, 22.886444, 14.50374, 30.630444, 17.370716, 24.994513, 22.764803, 25.478697, 32.930897, 28.25105, 25.100142, 28.616917, 19.215513, 33.298515, 16.097342, 22.136316, 16.526108, 16.388811, 19.366117, 29.5269, 27.943882, 28.718912, 14.85785, 32.106586, 31.607725, 18.234392, 31.010418, 30.73734, 35.460148, 22.785053, 39.113758, 39.611347, 25.334505, 37.176888, 32.7939, 33.674347, 17.169977, 38.013756, 7.8588095, 17.218937, 40.259224, 35.78263, 15.959603, 27.569841, 20.854723, 19.519575, 23.357655, 19.425333, 19.484138, 23.651785, 32.212624, 29.118715, 31.73873, 18.53203, 32.40342, 29.860657, 13.247645, 21.988766, 16.660238, 29.898083, 12.942962, 22.448044, 17.292828, 17.846119, 23.801798, 16.765308, 14.521125, 18.261303, 28.632357, 24.373835, 26.193264, 31.284046, 25.568932, 23.719856, 28.155066, 18.034388, 15.067264, 16.703285, 24.884645, 18.15953, 17.554398, 20.921667, 33.078007, 28.71585, 29.390505, 17.375103, 30.211275, 28.714302, 14.849429, 25.316309, 23.910723, 25.890133, 12.409309, 27.298567, 27.563732, 15.299863, 27.314722, 27.523876, 31.423801, 19.477577, 36.20988, 37.25368, 24.674072, 35.330944, 32.172337, 33.59151, 17.476141, 37.779907, 8.353439, 16.535551, 39.99046, 35.025875, 16.080648, 28.821472, 23.432682, 22.696972, 27.317986, 23.495256, 23.141165, 27.19646, 17.907047, 33.05979, 34.878822, 22.085873, 15.734854, 34.65943, 18.256248, 27.513178, 22.491812, 19.445599, 22.781923, 32.032196, 27.180843, 27.333992, 14.696609, 26.779142, 25.36148, 29.292469, 20.402061, 16.643314, 18.897287, 26.441114, 17.80781, 16.284575, 20.831903, 31.577023, 27.29614, 29.01634, 17.194498, 31.203594, 30.443096, 16.807419, 25.951073, 22.202549, 25.30914, 33.690548, 26.241077, 25.182178, 31.937872, 22.114481, 19.873302, 22.807234, 30.91624, 24.155231, 23.594812, 30.166824, 24.995312, 23.886644, 27.54694, 36.42758, 32.938015, 34.60004, 24.041945, 33.796177, 31.327864, 33.265152, 16.980526, 37.32645, 8.297042, 15.801951, 8.536162, 34.24513, 16.522198, 29.694859, 25.12672, 26.435984, 32.477966, 26.98229, 26.323467, 30.855633, 22.662804, 17.225029, 20.184586, 25.737566, 19.02153, 17.883219, 23.877226, 14.379714, 29.050701, 28.547493, 32.663475, 22.77618, 16.711246, 17.684362, 26.098885, 18.393082, 16.694069, 21.492477, 31.871687, 28.47852, 30.15061, 17.92833, 30.61254, 29.958052, 34.015663, 23.7103, 20.94197, 23.116175, 28.264313, 23.76509, 22.941862, 29.369312, 19.94526, 17.662312, 19.793715, 29.78279, 21.394283, 21.794634, 27.831926, 19.356733, 16.200747, 18.71234, 28.707159, 21.282913, 21.293169, 28.298395, 21.645767, 19.892002, 25.52578, 33.123497, 30.21167, 31.82462, 36.46755, 31.481293, 29.62419, 32.666187, 17.634245, 36.66711, 8.252916, 15.779635, 8.349057, 33.632545, 17.137814, 30.78195, 27.824316, 31.225903, 37.032555, 30.80754, 29.983862, 35.015587, 27.163286, 21.529833, 22.737806, 29.358688, 21.598398, 21.151613, 28.180182, 18.521318, 15.807908, 17.375536, 20.817179, 29.195608, 25.583582, 26.877846, 14.4832, 27.202158, 26.33719, 31.868616, 22.766758, 21.031223, 23.170252, 29.603064, 22.13411, 21.28503, 25.88065, 17.498302, 33.854637, 16.036802, 23.092323, 16.381895, 16.19378, 21.96675, 33.863895, 32.584408, 34.410114, 24.74045, 18.336742, 18.169538, 24.186481, 15.943439, 30.646894, 15.684338, 24.363657, 18.438179, 19.847437, 24.756378, 19.293507, 17.463776, 23.132296, 31.473549, 28.24762, 29.040966, 34.154217, 29.143614, 27.868183, 31.33542, 16.79176, 35.052525, 7.805442, 15.133219, 8.747576, 9.990539, 17.231157, 32.77825, 31.19586, 34.70223, 24.047897, 34.40126, 32.8162, 37.83895, 29.784689, 25.203798, 25.033564, 32.389664, 24.982996, 25.24669, 31.163122, 22.988869, 19.690586, 24.334429, 28.300127, 18.80472, 14.218233, 15.509846, 23.485624, 16.64652, 16.12232, 22.146404, 35.256687, 32.17472, 33.90203, 20.393417, 34.22741, 34.164295, 18.451483, 32.263683, 28.879261, 30.90693, 17.55502, 30.09671, 28.811577, 15.613678, 27.211369, 26.24367, 28.867683, 18.600964, 32.71082, 32.63799, 19.135849, 28.605658, 27.914051, 31.625666, 20.153154, 17.460707, 17.828247, 23.294704, 16.837072, 35.120365, 20.448956, 30.19488, 26.681341, 27.813776, 31.353828, 26.99708, 26.227102, 30.036964, 15.985132, 34.316612, 7.5530844, 14.61727, 9.087119, 10.554769, 18.528543, 35.322838, 33.589737, 37.098568, 24.81685, 37.734406, 36.698524, 19.003788, 32.33492, 28.693636, 28.436216, 15.548542, 28.00549, 28.18925, 13.656175, 25.117636, 22.9872, 14.345302, 16.603851, 25.753504, 21.77739, 22.564344, 11.786732, 23.797281, 25.156507, 33.926647, 24.633682, 22.223213, 25.04925, 32.89231, 25.247221, 24.7889, 32.550205, 23.80783, 20.781702, 23.036291, 30.231134, 22.70542, 21.923422, 28.090885, 19.725601, 18.930435, 22.196167, 33.274677, 27.090628, 26.898888, 31.850695, 25.78735, 24.733187, 28.624947, 18.55465, 35.118774, 37.30578, 21.643438, 36.560314, 34.229244, 18.47152, 28.789005, 25.667625, 25.760704, 28.908016, 25.126526, 24.788834, 28.226553, 15.267734, 33.716724, 7.7844214, 14.879837, 9.431398, 11.581189, 20.388247, 37.618607, 35.68787, 39.656948, 25.358871, 40.7206, 40.219147, 21.186598, 35.763203, 31.828575, 32.630196, 19.663897, 13.280343, 12.368141, 17.019632, 28.11008, 26.050749, 20.236504, 23.832088, 15.397835, 11.29032, 12.261449, 18.559338, 13.329932, 14.500984, 22.637924, 13.811522, 34.384724, 37.61361, 21.167269, 16.311768, 16.320688, 23.363276, 38.69556, 35.305004, 38.425205, 23.400883, 15.121913, 14.717123, 20.6275, 12.875739, 34.26449, 16.750895, 27.390387, 22.413374, 22.398104, 28.89934, 22.963093, 22.357912, 26.485508, 36.55089, 32.746033, 36.907993, 19.828604, 36.646976, 33.03498, 35.65215, 27.401846, 23.956068, 23.594122, 27.51049, 22.965761, 22.986073, 26.685934, 14.651957, 33.249798, 8.36201, 15.100021, 10.154824, 12.476205, 22.13693, 39.554447, 37.36597, 41.783546, 25.978977, 16.862242, 16.095598, 23.694704, 38.94735, 34.813183, 12.429939, 22.546007, 14.513946, 13.274506, 18.400446, 9.592118, 6.653758]), (1, 0, 25.0, 2.0, BorderTypes::Constant, &[1.7992619, 4.7159057, 16.360516, 9.756687, 10.453304, 17.082722, 8.045438, 6.3031316, 9.241218, 20.854029, 14.485139, 15.344705, 26.616022, 14.145614, 11.659806, 16.551607, 4.886745, 25.361332, 28.726217, 8.163956, 30.091509, 27.32659, 34.26776, 16.889107, 10.295532, 11.143691, 22.085842, 10.142912, 9.926986, 17.73749, 6.246493, 30.712614, 3.7557688, 12.250881, 3.7305782, 3.758055, 11.719885, 31.568192, 26.255648, 33.373024, 11.789509, 40.678074, 40.857998, 11.168347, 34.40396, 27.219757, 33.490604, 8.336618, 2.3555202, 2.0269203, 9.4155445, 40.11455, 36.24417, 40.13782, 14.814124, 9.258774, 10.448536, 14.859143, 9.089566, 7.7260504, 11.641992, 30.06654, 23.206024, 26.152597, 5.199355, 24.1987, 20.484358, 28.12803, 9.142413, 4.1072965, 10.897719, 19.737343, 7.7638354, 27.404924, 28.516773, 9.879243, 25.171656, 22.38659, 26.68742, 12.799411, 7.949639, 8.625739, 15.2098, 8.298083, 32.509384, 10.140718, 24.502565, 17.861324, 20.088482, 32.336487, 21.205847, 19.89244, 27.91077, 12.603324, 35.70825, 9.877748, 18.762562, 10.242761, 9.166248, 16.577023, 32.39978, 28.173779, 32.5206, 12.919161, 35.836178, 36.04173, 13.043227, 30.95724, 26.57848, 32.32557, 14.843075, 39.744778, 40.181858, 15.038824, 35.206318, 30.132637, 35.788525, 12.026616, 41.882614, 3.1995587, 12.951199, 43.767815, 40.242413, 8.530886, 21.271553, 15.210305, 16.851334, 22.503744, 16.30372, 14.555034, 19.374485, 36.519337, 32.31692, 34.842262, 11.623477, 33.658585, 30.443502, 7.5161934, 19.414356, 9.4245615, 28.310528, 8.145168, 23.202623, 16.147629, 16.243725, 23.380297, 14.520072, 13.029082, 18.090614, 30.0202, 24.533752, 25.440203, 35.01853, 26.164772, 24.533487, 30.332874, 16.928202, 11.699895, 13.14167, 23.497938, 14.67301, 13.552391, 20.537176, 33.775105, 29.62859, 32.446873, 15.551941, 33.23472, 32.913265, 13.866315, 27.853628, 24.539408, 27.425537, 12.064545, 32.316605, 32.739132, 13.7288, 28.145529, 24.87428, 30.257114, 17.387688, 38.619957, 39.521084, 18.728575, 35.640713, 31.276865, 36.427574, 15.0019865, 43.422905, 4.2469563, 15.965248, 44.99029, 41.56918, 12.310391, 26.653292, 21.141632, 23.69484, 28.645462, 23.651682, 22.404905, 26.43797, 14.592349, 36.696606, 39.35625, 19.473742, 11.223549, 36.61156, 15.020307, 27.833612, 17.934107, 11.798242, 22.059473, 36.51338, 29.880335, 30.325848, 13.313068, 28.685928, 27.288097, 32.136883, 20.050236, 13.78, 14.09654, 23.24553, 15.650644, 15.008856, 20.596783, 33.493484, 28.855, 30.54059, 12.858443, 30.891624, 30.804514, 11.385722, 27.46982, 23.004015, 26.034111, 36.42794, 27.470583, 26.449886, 32.79129, 21.709076, 18.458735, 22.414467, 32.956375, 27.603556, 27.94398, 32.590763, 23.525303, 20.950586, 26.208654, 37.379654, 36.197296, 37.680653, 20.061022, 34.41269, 30.288786, 35.452198, 15.629839, 43.353928, 4.473615, 15.400449, 3.962787, 40.541855, 12.681771, 28.782734, 24.77721, 28.392138, 33.74792, 29.85543, 27.810709, 30.55459, 19.231562, 13.751954, 14.498913, 24.48361, 16.812521, 16.22899, 21.57435, 8.099807, 25.663334, 26.50567, 35.358616, 22.429062, 16.175499, 16.328545, 22.312395, 15.49214, 15.317554, 22.188017, 34.217552, 29.860683, 31.513456, 15.621545, 32.58219, 32.048706, 37.416077, 25.502306, 18.856104, 21.088997, 32.332832, 21.474182, 21.752491, 31.001799, 19.082712, 16.233837, 19.803633, 30.487747, 21.13033, 19.634851, 27.933994, 15.662949, 12.348515, 16.411003, 26.095694, 21.658033, 21.888403, 26.264608, 18.287556, 16.574993, 21.744995, 34.975185, 33.22514, 35.34766, 38.126217, 32.84363, 28.948708, 33.963924, 14.694762, 43.324364, 4.3928943, 13.742353, 3.9684093, 39.37747, 12.883179, 32.305534, 28.767448, 32.609734, 38.30609, 34.92152, 32.884743, 35.296818, 23.425255, 17.66949, 19.515919, 29.50517, 22.780678, 21.908136, 28.102169, 13.96186, 6.643097, 9.39795, 18.702972, 34.256706, 28.28313, 28.684444, 12.340207, 29.188686, 29.267193, 35.55593, 24.424831, 19.382668, 20.630772, 30.073708, 21.22177, 20.973597, 28.22504, 15.939264, 35.4497, 12.94947, 23.258802, 14.737687, 14.4717245, 22.8989, 36.768105, 34.396122, 37.39692, 22.946754, 16.120575, 15.679693, 21.772432, 10.781243, 33.10317, 11.601888, 21.921877, 17.069578, 16.733614, 23.197994, 14.143899, 13.11738, 18.763988, 31.620789, 29.794622, 32.61212, 35.869312, 31.080639, 27.462883, 31.840088, 13.741402, 42.72353, 4.2484035, 12.6515465, 4.351154, 5.8793397, 13.815183, 35.06455, 31.992943, 36.669422, 23.031902, 38.99839, 37.56376, 40.25565, 28.78889, 23.299522, 25.156588, 33.765285, 27.611404, 27.97103, 34.31215, 20.505413, 11.798195, 19.56122, 29.83883, 18.264103, 12.761816, 13.420125, 21.317236, 15.121091, 15.37295, 23.642542, 38.12201, 34.61234, 36.798615, 20.05568, 38.099155, 36.902775, 17.459263, 32.68799, 27.968313, 30.18938, 13.419549, 31.48507, 31.581333, 13.027747, 29.651058, 26.810156, 30.781734, 15.595558, 34.780224, 34.75635, 16.458656, 32.65383, 29.24721, 32.686462, 18.33685, 11.672059, 12.540009, 20.565355, 9.947574, 38.510334, 15.409815, 28.85548, 26.425222, 28.788013, 32.937523, 28.769297, 25.496326, 29.427326, 12.734932, 41.50525, 4.9784856, 12.413047, 5.065184, 7.0159645, 14.994999, 38.081226, 35.415554, 39.722004, 20.843983, 41.739353, 40.82204, 19.300941, 33.74127, 28.525236, 30.697601, 13.658623, 32.547203, 32.75577, 12.369088, 27.18402, 19.360981, 5.0260963, 11.285201, 27.076653, 21.574173, 23.319092, 8.166737, 26.292572, 26.422617, 35.332527, 23.656208, 18.623537, 21.488535, 33.914383, 22.727356, 21.642778, 32.247616, 18.277899, 14.011304, 17.399067, 30.269876, 19.188694, 19.113798, 30.299437, 18.013762, 15.050926, 20.460594, 34.9045, 26.453482, 27.518417, 36.754597, 25.510351, 22.42598, 28.316252, 11.47811, 36.226173, 38.522667, 13.787748, 39.765556, 36.47289, 9.959007, 24.300081, 19.676697, 22.291016, 29.232885, 23.43121, 20.620718, 25.589226, 9.638648, 39.85581, 4.429958, 11.087189, 4.9596434, 6.5050683, 14.108377, 39.70081, 36.698486, 41.40387, 17.913347, 43.64009, 43.172905, 17.573364, 37.51079, 31.422398, 34.202812, 14.2718725, 6.2651143, 6.9621663, 14.417315, 32.59249, 25.575031, 9.441015, 18.687534, 8.263881, 5.363649, 6.450582, 13.667969, 8.220324, 8.523323, 16.314278, 6.262492, 33.507244, 38.011, 15.026553, 7.5902596, 7.410832, 14.443215, 36.382908, 32.524292, 36.394855, 15.536799, 8.04312, 8.084388, 14.893816, 6.6207056, 32.523804, 8.565101, 22.027637, 15.136045, 16.661928, 27.090206, 15.545392, 13.087979, 18.06071, 36.652714, 29.044086, 32.49365, 7.8057013, 34.019997, 30.085196, 36.55949, 17.285952, 12.359595, 15.292518, 23.50371, 16.544432, 14.526951, 20.205055, 6.3331985, 36.93611, 3.3618598, 9.437005, 4.424035, 5.2143846, 12.593556, 40.924576, 36.528793, 42.145607, 14.854724, 5.909564, 6.0020375, 14.916609, 39.415855, 32.905197, 5.061288, 14.258115, 5.8338675, 5.966984, 15.474419, 5.0146427, 2.821773]), (1, -1, 0.0, 0.0, BorderTypes::Reflect101, &[-7.0, 2.25, 30.2678, 12.485272, 12.746138, 32.108982, 6.0999246, -1.6793202, 8.894638, 38.250137, 22.103586, 24.146242, 45.0, 20.17188, 14.0, 26.25, -7.0, 42.25201, 46.052452, 4.25, 45.354572, 40.250034, 54.0, 22.25, 9.000003, 14.285973, 38.0, 16.204329, 13.2737055, 28.25, -2.0000026, 50.06887, -6.999995, 18.25, -2.2029443, -3.5470576, 13.0, 48.214024, 38.467613, 46.285973, 9.0, 54.157433, 54.092506, 8.248373, 45.057003, 36.123474, 45.59608, 9.793538, -6.5645995, -5.6097713, 14.461926, 52.53237, 45.074005, 56.249817, 22.000618, 6.28753, 9.083052, 30.25, 6.128517, 0.25000024, 12.999955, 44.249016, 30.000307, 34.24973, -7.0, 34.24973, 30.000307, 43.94144, 13.040038, 0.25, 20.749998, 30.615494, -4.75, 42.47157, 43.518166, -0.31742537, 38.29761, 31.281757, 42.86181, 8.810555, -6.7322974, -3.7805614, 17.785097, -6.2369733, 52.25, 1.2499999, 32.75, 18.750097, 23.441307, 46.069508, 23.814445, 19.750713, 34.25, 3.25, 54.749996, -3.2490876, 21.249994, 0.19194244, -2.0581913, 13.60261, 48.333134, 37.229816, 44.750916, 6.75, 51.00527, 50.494724, 3.7499998, 39.600895, 30.479156, 39.144028, 2.75, 48.910084, 49.089806, 4.25, 41.76296, 33.750015, 44.23867, 9.230611, 56.637836, -5.2741404, 15.258763, 54.24906, 47.750053, -4.245914, 26.25, 11.197495, 14.833538, 36.75, 13.316048, 8.193476, 21.749998, 53.74465, 40.250443, 45.305878, 4.75, 46.69024, 43.417507, -5.7499995, 27.752214, 15.709962, 48.5, -4.75, 24.336998, 8.3535795, 10.397408, 31.25, 6.5001464, 0.25000003, 12.679005, 43.137066, 28.50201, 32.172318, 54.5, 31.32536, 26.500036, 40.25, 8.5, -4.7499967, 0.66018933, 24.000961, 2.4014473, -0.7400696, 14.500003, 48.25, 36.5, 43.250008, 4.499813, 48.049686, 46.754578, -0.910041, 34.486786, 24.24669, 32.535995, -4.75, 40.407444, 40.342556, -5.5, 31.141937, 22.582205, 32.0895, -3.5, 43.519302, 44.228485, 0.25, 38.50016, 31.250471, 42.499855, 8.25, 56.473984, -4.7499995, 16.5, 56.08739, 50.501186, -0.75, 30.500002, 16.090244, 20.647165, 43.25, 20.500803, 16.238096, 30.5, -0.7897719, 50.506065, 56.250004, 16.5, -4.75, 56.5, 8.210228, 42.500164, 31.244377, 12.25, 23.897375, 53.589962, 38.27008, 41.215755, -1.25, 38.761944, 33.25, 46.33281, 13.629205, -0.24989061, 4.3030767, 27.2505, 4.6959186, 0.7508137, 15.25, 48.25, 35.75, 41.790783, 2.2151158, 45.017372, 42.813698, -5.2499332, 29.248962, 18.25, 25.751036, 51.74718, 31.999456, 31.527077, 48.686012, 20.699207, 11.243742, 20.30378, 47.75, 29.92432, 30.075678, 49.25, 22.69549, 14.629659, 25.212605, 54.25, 37.879414, 39.600964, -3.7491863, 35.24954, 28.755764, 40.75, 7.2499995, 56.250004, -4.2789245, 17.75, -5.5455074, 53.261887, 2.75, 34.75, 21.087008, 26.296675, 49.75, 27.682568, 24.25342, 39.25, 8.621023, -3.2102284, 3.2512436, 28.25, 7.5982494, 5.9362946, 22.24393, -6.7499943, 46.74963, 40.0, 52.39237, 18.936033, 4.2520094, 7.9231668, 30.250002, 7.062113, 2.2500348, 15.958779, 48.318058, 35.000008, 40.283176, 0.0002090658, 42.20431, 39.01, 54.25, 24.0, 12.25, 19.006075, 44.397434, 23.69539, 22.44141, 39.001217, 10.214024, 8.316639e-15, 8.285975, 34.977127, 16.221066, 16.093306, 34.237785, 7.076028, -1.7897785, 7.9298835, 36.25, 19.271675, 19.978325, 40.0, 14.372675, 6.8199787, 18.247004, 48.0, 32.192127, 34.980976, 56.249184, 31.998444, 26.287788, 38.999996, 6.25, 55.999996, -3.75, 19.0, -3.8761268, 55.96249, 6.25, 39.000004, 26.25, 31.84072, 56.25, 34.958107, 32.28744, 48.0, 18.067432, 7.127808, 14.262394, 40.0, 19.978325, 19.276031, 36.249508, 8.0, -1.7500137, 3.75, 16.801249, 48.23828, 34.250107, 38.802685, -2.25, 39.205444, 35.250786, 49.59267, 18.894005, 6.25, 12.228161, 36.752815, 15.684108, 13.314903, 29.25, -0.25096968, 52.75, -3.7484708, 22.373129, 2.4549994, 1.9661669, 19.26221, 55.19666, 45.75, 54.80335, 18.15514, 0.5306653, 0.57572347, 19.748781, -6.7352138, 49.12102, -4.225006, 24.75, 8.401735, 10.0982485, 30.75, 5.930208, -0.8448533, 11.249813, 41.75, 26.573986, 30.276508, 52.25, 28.773895, 23.872917, 37.25, 5.25, 55.75, -3.2210758, 20.25, -1.9374748, -5.054487, 9.75, 43.25, 31.412998, 37.589985, -1.25, 42.09825, 40.401726, 56.75, 27.673668, 17.421825, 25.327984, 51.75, 32.575676, 32.42463, 50.249977, 22.75, 13.75, 31.5, 45.225636, 13.504851, 0.2500033, 5.535557, 29.249998, 7.462974, 4.2596445, 19.337227, 53.24794, 41.5, 48.15514, 9.522872, 53.047054, 51.70294, 4.2499332, 39.465233, 29.25, 37.535995, 0.28928128, 45.40373, 45.23114, -0.4360114, 36.32586, 27.5, 37.17414, 1.3198116, 48.567936, 49.228325, 5.2499332, 43.500183, 36.067574, 47.628803, 13.249992, -2.4623096, 0.20810492, 21.5, -2.6509848, 55.477123, 4.249993, 35.5, 21.127697, 25.661238, 48.249996, 25.385725, 21.425037, 35.5, 4.25, 55.500004, -2.7479827, 21.5, 0.22251159, -2.3132818, 13.25, 47.49982, 36.41004, 43.43619, 5.25, 49.228325, 48.521675, 1.5, 37.30704, 27.516798, 36.467426, -0.5000002, 45.342556, 45.40746, 0.24999945, 37.5, 29.25, -4.75, 9.647806, 42.785038, 30.250158, 36.263935, -3.1825745, 39.65061, 37.275414, 53.24931, 23.601778, 12.75, 20.089346, 46.334026, 26.505272, 25.994728, 43.248928, 15.212304, 5.7499995, 14.797591, 42.25533, 24.409891, 24.505735, 43.892784, 17.263027, 9.249999, 19.736975, 48.63882, 32.29768, 34.115116, 54.749996, 29.750025, 23.19025, 35.41425, 1.7498353, 50.756557, 54.19024, 12.249999, 52.824905, 47.74753, -2.75, 29.249998, 15.809757, 20.90175, 44.25, 22.041698, 18.810642, 33.75074, 3.2693892, 55.274567, -2.2858665, 22.741238, 2.2764275, 0.35208902, 16.749998, 51.736973, 41.306553, 49.252274, 11.75, 56.589806, 56.410202, 10.25, 46.939896, 37.533794, 47.346935, 11.249994, -6.0052714, -5.494728, 14.249999, 52.250004, 44.75, 23.0, 38.250114, 8.240243, -3.7496367, 3.029391, 28.391018, 7.7452645, 6.383836, 23.266365, -5.75, 48.0, 56.25, 19.314974, 0.15744403, 0.092555955, 18.225676, 55.07586, 46.25, 55.92414, 20.250986, 3.2716749, 3.978325, 24.267803, -1.7498183, 55.0, 2.2498183, 32.10407, 16.28751, 18.958107, 40.25, 16.004503, 10.250001, 23.104067, 54.244377, 40.00031, 44.24973, 3.0, 44.254684, 40.00031, 54.25, 23.0, 10.250002, 15.898698, 40.251625, 18.884262, 16.41052, 32.365177, 2.7063468, 55.171192, -2.0628989, 23.538073, 3.7806962, 2.9218223, 20.240736, 55.923584, 46.274303, 55.075855, 18.25, 0.092555955, 0.15744403, 19.0, 56.25, 47.557346, -5.75, 23.0, 6.452954, 7.7970557, 28.25, 3.0000021, -3.75]), (1, 1, 40.0, 3.0, BorderTypes::Reflect101, &[6.4688597, 15.304995, 9.238493, 26.139507, 27.013157, 11.963641, 20.024063, 12.921128, 23.160027, 18.962362, 15.983384, 18.034262, 26.166838, 13.929964, 29.542057, 8.754934, 20.541794, 28.241714, 30.62091, 32.86992, 29.966833, 36.399582, 38.200375, 17.091238, 25.188387, 10.615359, 22.889418, 13.306679, 10.740965, 14.356799, 26.83924, 32.203842, 20.748528, 5.294082, 13.948082, 12.2739, 10.9452505, 37.420876, 38.56045, 36.364063, 17.473307, 46.581936, 46.774544, 17.704264, 36.64594, 38.853336, 38.134914, 11.599767, 7.9519925, -2.262542, 16.0176, 46.394993, 49.689022, 34.41947, 25.776623, 11.737011, 14.525965, 24.796469, 11.932653, 7.005642, 18.96062, 40.41566, 37.600937, 32.655163, 10.113305, 33.225468, 38.741158, 21.722202, 21.340014, 11.25982, 24.99373, 11.552627, 20.690584, 25.18939, 26.0054, 25.455843, 19.432974, 24.848133, 23.280695, 22.196325, 7.571911, 10.334799, 19.42575, 16.98318, 25.547712, 25.862965, 13.411717, 22.523718, 26.516212, 26.743328, 27.029987, 23.452332, 26.139168, 26.841352, 29.32732, 18.688105, 12.838106, 12.688084, 10.214124, 15.734388, 31.16321, 40.915756, 28.59059, 18.351942, 36.82779, 36.518036, 15.154008, 32.602642, 33.876007, 32.203434, 14.111657, 43.646072, 43.915764, 15.632437, 34.90394, 37.34752, 37.0184, 20.433958, 37.511215, 3.3993993, 16.626331, 47.674976, 44.18706, 14.88241, 18.46545, 14.764831, 17.902922, 28.574425, 16.29924, 11.825363, 23.989902, 37.44694, 43.843494, 38.862152, 16.432932, 31.30236, 38.802567, 17.044598, 20.104233, 20.505747, 21.552435, 19.780067, 15.761168, 22.600973, 24.720812, 11.046803, 20.549135, 14.695665, 26.181757, 23.444324, 22.055456, 25.23027, 34.437878, 24.220255, 30.327654, 20.85715, 21.686668, 9.178225, 13.978535, 15.612582, 15.862859, 12.724206, 16.622234, 29.947706, 40.22854, 26.007265, 28.402628, 32.32882, 31.562305, 22.36763, 27.127811, 27.92184, 25.4843, 17.721209, 35.15757, 35.03766, 16.273252, 24.222357, 26.12546, 25.085968, 17.245285, 38.327118, 38.99342, 11.667791, 31.7839, 34.840446, 35.163315, 19.365461, 45.51901, 4.085523, 17.780516, 43.461845, 46.73775, 10.035397, 22.78935, 19.788063, 23.59868, 35.070927, 23.606329, 19.80524, 22.730064, 20.452137, 37.916374, 40.744938, 17.804531, 15.063585, 32.603817, 19.68478, 25.143131, 35.72319, 27.598665, 26.435732, 33.88725, 31.716743, 23.19368, 24.504507, 20.19888, 26.8073, 26.600529, 27.295216, 14.102189, 18.26769, 18.340933, 18.687136, 14.889981, 28.43604, 29.077347, 29.84846, 23.747244, 27.193748, 28.1554, 26.909075, 18.960142, 21.60424, 21.988089, 28.681286, 33.22365, 35.65545, 34.75286, 30.818756, 23.449417, 14.924606, 22.985033, 30.520718, 33.178894, 33.619534, 32.56746, 25.55188, 18.37163, 27.80227, 38.584595, 41.211155, 34.075054, 16.4597, 28.669199, 32.330128, 33.31428, 18.289482, 45.227417, 4.7665825, 9.617827, 11.308299, 42.145863, 13.633454, 27.119726, 24.808102, 29.291714, 41.574425, 30.910692, 27.781912, 31.405645, 11.158807, 8.091297, 14.267961, 20.000854, 11.05327, 17.743187, 14.153382, 15.524809, 21.954208, 34.908302, 32.755905, 32.48591, 18.635113, 22.157501, 10.024469, 21.122751, 16.674969, 29.585917, 28.596464, 28.619806, 21.866034, 25.577803, 24.362207, 32.741074, 34.71235, 26.589542, 26.196873, 22.075184, 24.780695, 27.438314, 25.866583, 20.06193, 22.842094, 13.15922, 20.681831, 26.670536, 19.698254, 19.465294, 26.020617, 9.772606, 10.296962, 10.661397, 28.164358, 22.464975, 23.57643, 31.830978, 17.119394, 10.614522, 20.725138, 40.126442, 35.740715, 38.20013, 41.02143, 34.973534, 29.816568, 31.471413, 17.206102, 44.94087, 5.4423957, 10.864347, 5.4474816, 35.627743, 17.224295, 31.456482, 29.824919, 34.982082, 40.273636, 38.212257, 35.755405, 40.087833, 20.738363, 10.634587, 17.137146, 31.77556, 23.599613, 22.490519, 28.098236, 10.68407, 11.088366, 19.764032, 30.314146, 28.527037, 27.791218, 20.397894, 23.516693, 20.983147, 28.746208, 29.94438, 32.391724, 20.62436, 26.194374, 16.704683, 29.752594, 27.356537, 20.76056, 23.938995, 26.272583, 19.51658, 13.674959, 16.207588, 15.162166, 21.09141, 37.262966, 40.72865, 37.12888, 20.00269, 12.811282, 13.112235, 11.481605, 14.747087, 25.17494, 17.358948, 16.7191, 11.747949, 13.530366, 22.556423, 8.684441, 9.912703, 13.645963, 33.943962, 30.26713, 33.398735, 44.102417, 31.783012, 27.299782, 29.634813, 16.115416, 44.659378, 6.1127834, 12.117827, 1.3913252, 3.8764079, 11.800654, 35.79952, 34.83851, 31.149414, 19.785194, 36.55208, 43.725735, 40.364666, 30.315866, 20.891727, 28.06926, 34.40331, 36.14297, 35.70421, 32.40415, 25.508263, 17.359287, 26.96093, 25.587416, 27.083788, 14.661266, 19.587814, 9.028938, 21.690306, 18.646177, 32.98759, 33.77277, 35.16395, 29.596298, 35.03517, 35.672832, 34.77047, 29.332083, 20.620394, 33.0896, 19.110437, 25.088606, 28.894762, 28.882236, 23.914474, 28.957457, 31.246527, 29.844622, 25.207182, 33.017334, 33.862057, 28.58782, 27.008348, 39.91299, 30.75033, 15.2443695, 8.893255, 11.2203665, 13.288863, 16.68145, 33.20988, 15.093763, 27.768047, 24.790377, 28.594551, 40.09893, 28.589836, 24.779785, 27.804583, 15.017521, 44.38297, 6.7775683, 13.378268, 3.44262, 0.98082715, 15.213039, 40.148727, 39.84885, 36.763744, 16.711924, 43.971077, 43.304493, 23.037922, 30.047043, 31.14558, 29.17734, 22.007214, 30.644737, 30.581656, 23.402145, 30.422922, 32.56653, 11.9222355, 23.216364, 23.191393, 23.845547, 17.619522, 22.49233, 21.784344, 30.66502, 33.313038, 26.510054, 27.138277, 34.11533, 26.249416, 30.335293, 29.431465, 23.54282, 28.675703, 19.708755, 28.019602, 22.878788, 27.819252, 28.251762, 24.679604, 20.154043, 22.408075, 22.386509, 30.397537, 35.80805, 37.584206, 36.679688, 32.727726, 26.902494, 27.67007, 23.862217, 37.431385, 39.480484, 23.844358, 38.0977, 43.76169, 17.786106, 21.598625, 19.310427, 23.787651, 36.102413, 25.393946, 22.256601, 25.98081, 13.912527, 44.111645, 7.436582, 14.645654, 5.4910865, 3.7013395, 18.623957, 44.503994, 44.855927, 42.38343, 23.176428, 43.473495, 42.987682, 21.67414, 39.665092, 41.396126, 31.085001, 13.032683, 5.5286756, 6.6321096, 15.792511, 35.475933, 39.581272, 19.598997, 19.338533, 22.290337, 11.107896, 17.283882, 8.191523, 22.198061, 20.398436, 24.860563, 17.914694, 31.799387, 36.280163, 31.074883, 13.21473, 12.774505, 29.703001, 34.241886, 38.990044, 34.85288, 30.823793, 14.451342, 15.363956, 23.238264, 17.051054, 23.61995, 21.123358, 30.589815, 25.958755, 28.214333, 37.771515, 24.482056, 18.927588, 30.369535, 31.672691, 47.793606, 42.266582, 18.9079, 41.67223, 46.624847, 31.773561, 27.927826, 16.015966, 20.917128, 33.789505, 23.512983, 20.73306, 24.901432, 13.272767, 43.975582, 7.853569, 15.39438, 6.7278666, 5.31319, 20.52787, 47.06202, 47.870796, 45.570694, 17.121233, 15.770684, 16.067759, 16.860899, 45.29814, 40.33412, 22.968723, 10.115244, 4.872834, 6.132343, 14.268063, 18.841837, 11.250177]), (3, 5, 50.0, 50.0, BorderTypes::Reflect101, &[12.679046, 14.747091, 26.997087, 3.8813128, 16.131313, 28.381311, 24.555922, 36.80592, 43.52995, 12.853579, 25.103579, 31.81956, 14.112373, 26.362373, 33.23888, 27.11822, 39.368217, 37.030037, 8.864618, 21.114618, 31.10841, 8.086205, 20.336203, 26.514782, 13.285141, 25.535141, 34.347713, 35.24167, 47.491665, 10.072815, 17.160685, 28.468254, 38.35912, 21.399649, 32.831112, 42.66329, 31.47605, 6.398953, 18.648954, 21.97239, 30.916859, 43.16686, 14.804439, 22.443394, 34.693394, 24.058615, 33.3202, 26.296328, 9.041646, 17.768944, 26.661633, 30.434803, 37.230618, 12.601766, 35.21648, 4.399029, 12.346659, 24.697573, 25.843597, 34.884483, 40.351456, 3.834973, 12.182546, 32.036266, 35.83694, 12.738427, 32.11831, 17.447351, 18.283447, 21.790436, 25.2101, 26.67572, 13.796922, 19.407642, 26.892893, 18.04134, 26.751783, 34.346107, 19.529402, 31.7794, 23.632082, 14.915658, 24.795431, 35.32422, 10.916713, 20.6883, 31.421926, 15.919673, 24.413961, 36.66396, 15.559056, 17.19008, 23.607117, 39.212234, 4.774573, 11.177924, 10.837794, 12.622073, 20.375376, 10.68946, 13.986949, 26.236948, 12.34577, 13.346481, 23.791311, 16.206995, 12.456585, 22.851313, 9.80709, 16.251389, 22.427956, 33.995182, 17.004623, 14.123792, 36.32529, 42.601128, 11.333317, 39.860405, 14.820697, 13.078863, 14.2629, 14.583534, 21.342169, 43.64664, 5.359694, 12.7123785, 43.90039, 5.5841656, 12.70369, 14.847488, 15.536099, 22.926268, 39.412422, 21.277582, 6.5526567, 37.651646, 44.74627, 6.8428173, 36.19461, 25.158472, 7.009611, 12.966505, 19.058346, 27.064138, 13.725985, 10.082983, 22.332985, 6.727545, 10.511501, 22.761501, 13.742852, 19.526127, 31.776125, 47.79715, 2.3620403, 14.61204, 46.260345, 0.4066727, 12.656675, 34.61967, 4.4099574, 16.659958, 19.577589, 29.71305, 41.963047, 16.340317, 26.614416, 38.86442, 14.727244, 26.97724, 36.842037, 20.565657, 32.815655, 31.076614, 12.198445, 24.448446, 34.50548, 11.890048, 24.140047, 35.648785, 17.998117, 27.027548, 38.074795, 36.871098, 41.42275, 10.833653, 33.123135, 35.04981, 23.361084, 37.29792, 38.939163, 5.9708505, 17.034136, 12.618273, 22.067873, 35.186813, 41.107315, 6.8116317, 30.848928, 35.574, 24.796211, 34.889538, 47.13954, 13.569754, 15.596785, 27.846785, 36.128105, 16.442505, 28.692507, 38.628716, 14.464399, 25.531952, 37.781948, 26.41631, 37.926155, 47.485798, 7.1901455, 15.714169, 26.351849, 34.662876, 46.912876, 14.646498, 36.674023, 48.924026, 11.506459, 7.837362, 20.087362, 29.467949, 35.0376, 47.287598, 12.594699, 21.805674, 34.05567, 33.65687, 36.81203, 45.03553, 7.913017, 12.637864, 24.88786, 33.611015, 3.2709591, 15.520957, 25.047823, 6.827775, 13.433072, 25.683073, 21.15955, 29.349197, 41.599197, 9.760748, 12.195922, 24.445923, 32.05175, 15.478785, 19.617067, 9.226558, 19.017122, 29.003435, 31.852335, 38.355476, 9.923269, 15.778503, 25.48322, 30.194632, 21.750303, 32.04712, 36.75049, 35.713448, 1.8948389, 14.144838, 21.427357, 30.878222, 37.749233, 19.10074, 27.368248, 32.506886, 32.09982, 34.95115, 11.890427, 15.4683, 20.104773, 29.581137, 37.159523, 14.859312, 17.452961, 8.317849, 17.316212, 26.861433, 17.517536, 25.422985, 32.818916, 8.959407, 17.043928, 28.322636, 10.902474, 15.476849, 27.726849, 13.329237, 21.088068, 29.373627, 36.961678, 6.8499994, 12.450488, 33.070263, 34.82678, 5.2467513, 39.00849, 4.7080708, 10.505456, 12.196844, 15.638692, 22.878105, 35.291477, 8.245789, 13.969768, 33.824554, 12.974411, 14.175178, 13.872847, 15.805923, 25.403975, 35.73407, 41.105858, 12.899396, 27.977547, 38.732063, 41.837727, 35.54369, 40.73105, 12.903648, 17.730099, 15.10288, 24.719387, 42.26296, 11.994902, 11.759908, 42.776478, 12.52585, 12.129576, 13.337285, 15.477072, 22.130762, 37.75768, 44.05134, 3.8237164, 36.702404, 44.08565, 6.2595987, 39.63654, 46.130203, 5.8675575, 12.678602, 18.688456, 26.685463, 34.23174, 10.165021, 19.599, 6.8705997, 10.698548, 22.948547, 16.905092, 20.4873, 32.737305, 41.240574, 2.8746598, 15.124659, 47.001987, 1.1045914, 13.35459, 15.145498, 11.270244, 23.52024, 21.03039, 31.221668, 40.59381, 15.202671, 27.452671, 38.465233, 17.398378, 29.648378, 39.376232, 30.746225, 39.330753, 16.448572, 16.017157, 28.267159, 38.048748, 14.695666, 25.246506, 36.29912, 19.09479, 30.082556, 36.39418, 40.52204, 11.255968, 16.616268, 38.65959, 37.394127, 8.9100685, 42.13223, 5.1611023, 11.19706, 13.6707535, 18.061087, 23.973057, 34.994408, 7.4797683, 12.349398, 37.660076, 41.99497, 10.899429, 13.47569, 16.462883, 25.804762, 23.900972, 36.150974, 40.971077, 16.895464, 27.960335, 37.211903, 23.723392, 16.665777, 22.17315, 10.71577, 13.405413, 25.65541, 22.915525, 32.94023, 40.33391, 12.882483, 22.879171, 29.786926, 12.382904, 24.632902, 31.809696, 26.313229, 38.56323, 36.299904, 9.016794, 21.266796, 29.825905, 10.654367, 20.077791, 25.774206, 15.258298, 26.238838, 34.19033, 35.918514, 38.255775, 13.569722, 21.234638, 32.221363, 37.79682, 27.077389, 38.328587, 44.231236, 25.779158, 10.892148, 23.142149, 26.773977, 37.046783, 43.080105, 20.17428, 29.72134, 35.616135, 33.35391, 31.881832, 17.073832, 11.671985, 22.216215, 29.934784, 12.546864, 20.590055, 26.297691, 10.761796, 18.583395, 28.69481, 17.722395, 27.74679, 34.5281, 12.82438, 19.004463, 30.278107, 13.13791, 19.56818, 28.095734, 16.170856, 24.751465, 28.60628, 32.906315, 17.907701, 16.027418, 30.640432, 34.547997, 18.96166, 36.862953, 29.008772, 14.441923, 16.90754, 20.535109, 25.848076, 34.50667, 9.295343, 16.685339, 33.24845, 7.133836, 15.338394, 18.839272, 17.193027, 26.01803, 30.887852, 32.44917, 9.600357, 20.702951, 29.25019, 30.68564, 30.90829, 36.77961, 7.9890394, 20.14636, 17.767128, 23.600687, 35.25548, 34.970993, 11.911947, 35.556034, 34.04778, 18.874483, 17.086008, 18.562443, 25.20002, 26.160719, 36.856808, 42.9088, 23.412224, 35.662224, 41.735874, 27.0074, 37.658936, 43.786114, 18.664362, 17.260355, 24.338902, 40.70504, 38.628788, 10.879797, 39.52891, 41.75035, 3.3503442, 14.089096, 18.651882, 22.669205, 36.527016, 45.679707, 9.104461, 31.224806, 43.474804, 27.011576, 38.26826, 44.613205, 7.704317, 15.666462, 20.626158, 29.098516, 34.15527, 9.914157, 19.463097, 11.108424, 11.313528, 23.563528, 15.524826, 21.036808, 33.286804, 38.44509, 4.4751296, 16.72513, 42.52975, 2.6856577, 14.935656, 17.634785, 14.083489, 25.014814, 22.451925, 33.830437, 39.40076, 19.164637, 31.414639, 40.78941, 21.601196, 32.91854, 41.903915, 33.922462, 36.84899, 22.498127, 21.22769, 32.463737, 39.086723, 18.947296, 31.197292, 40.659008, 21.891205, 31.260077, 40.12466, 17.752409, 18.94858, 27.7249, 37.750385, 8.323457, 17.002474, 30.017889, 11.01007, 17.505556, 16.637556, 19.599352, 29.570776, 15.939195, 16.912098, 27.15105, 28.536097, 16.457697, 20.797575, 12.826217, 22.347548, 28.707207, 34.4998, 36.612545, 19.478167, 23.714964, 35.050327, 39.89162, 18.958765, 21.196283, 31.689209, 23.81304, 32.746353, 40.32992, 33.954975, 12.163008, 17.557533, 32.97102, 42.123962, 11.332245, 36.293415, 45.54624, 9.956163, 7.0794578, 19.329458, 27.325375, 34.266502, 43.07654, 8.120378, 27.662054, 36.198208, 12.714846, 36.70329, 15.555231, 11.230482, 16.118195, 25.723833, 32.805443, 11.712482, 18.173424, 26.70863, 10.296213, 20.199371, 30.079628, 23.526754, 34.469494, 37.445232, 10.951733, 20.86157, 30.941736, 19.971107, 21.491764, 29.642153, 17.958227, 27.065388, 33.710796, 32.657444, 19.129904, 13.8565855, 29.326859, 33.190395, 17.391726, 34.534863, 36.94534, 11.883393, 15.200811, 22.244244, 29.228813, 27.648054, 23.584763, 15.541938, 30.93986, 36.746643, 18.180088, 13.881237, 18.24872, 26.812838, 23.208212, 33.06684, 34.3329, 20.07387, 26.03512, 33.68618, 23.85883, 33.51384, 36.639618, 36.23729, 17.562668, 20.107172, 25.407917, 33.755558, 41.222973, 24.660112, 32.747536, 40.149563, 33.0193, 13.995153, 17.049665, 18.539986, 28.447205, 35.45687, 17.4078, 24.625507, 31.232729, 18.146358, 28.226006, 35.347755, 28.986267, 22.74966, 17.13183, 26.187492, 35.55511, 37.503056, 26.713707, 36.19617, 38.414856, 29.931799, 22.615671, 21.439615, 21.312403, 32.62237, 40.916866, 20.427229, 30.058939, 42.308945, 22.039629, 32.28006, 39.656693, 36.024227, 21.15109, 16.562086, 38.273663, 42.032215, 10.022924, 38.99363, 43.703358, 7.126994, 16.166033, 17.725378, 20.966108, 35.706863, 45.86163, 15.285396, 29.163052, 41.41305, 36.35624, 37.17344, 47.03559, 9.464261, 14.899501, 19.815565, 28.244257, 39.38519, 9.261413, 19.117647, 7.445747, 11.343468, 23.593468, 14.632792, 21.980137, 34.230133, 14.332398, 10.640728, 22.890728, 36.286396, 5.9883094, 16.01528, 11.267746, 15.957938, 25.762733, 31.48972, 40.800274, 20.398775, 23.722675, 35.037903, 43.47034, 25.968517, 36.30315, 41.617065, 39.352116, 21.134226, 18.132187, 27.110968, 37.36612, 39.33818, 24.688313, 35.0679, 40.248226, 30.666435, 33.218277, 29.61068, 14.73345, 21.409742, 32.295254, 12.323662, 18.044336, 28.46609, 14.118146, 19.813717, 31.01896, 17.694336, 27.21578, 35.971283, 15.350262, 23.749556, 33.154892, 13.113394, 22.896364, 32.74645, 16.588419, 24.381039, 30.98837, 6.0905557, 14.928186, 25.333185, 24.134516, 19.39024, 18.256887, 32.3582, 29.406311, 26.053545, 39.807487, 6.222938, 15.537928, 20.769142, 28.931866, 34.676136, 16.912134, 20.892353, 27.1333, 10.027054, 22.277052, 29.408964, 25.263636, 37.513634, 35.193058, 9.107976, 21.357979, 28.456448, 14.498843, 18.79353, 25.1175, 17.608418, 25.921417, 31.824226, 39.407463, 11.176091, 12.718784, 29.81607, 38.30571, 14.856556, 34.94943, 39.617588, 9.911815, 13.333584, 22.187248, 28.328604, 36.32167, 41.616833, 11.214882, 32.439198, 36.286617, 20.546381, 32.44891, 18.421137, 18.523403, 22.344791, 30.82133, 34.780792, 17.842958, 23.863693, 30.67238, 19.354397, 30.155415, 34.24449, 32.30679, 37.873627, 19.174953, 19.927425, 30.196445, 34.91052, 18.091908, 28.111456, 32.884495, 30.168804, 38.25747, 20.704073, 16.777447, 23.664701, 32.710285, 20.66118, 21.63367, 29.204031, 18.47285, 24.530485, 32.257034, 26.113457, 29.74108, 25.318693, 18.999954, 26.992853, 34.83473, 18.85716, 26.961823, 34.800804, 22.317278, 29.540508, 24.547157, 13.26114, 21.789679, 29.881666, 8.531236, 18.066755, 26.897995, 14.286219, 21.266579, 30.303398, 24.280478, 31.096321, 26.350739, 20.000513, 31.181116, 37.79867, 21.326714, 32.509098, 38.939762, 27.630602, 34.100018, 29.441502, 15.827752, 26.872948, 37.76591, 15.517897, 24.17931, 35.341724, 18.212019, 28.055655, 38.724297, 36.675076, 20.871841, 13.958264, 31.212574, 40.526333, 35.079536, 37.095627, 41.553455, 17.105574, 39.031727, 14.578517, 17.301558, 29.835588, 40.27601, 39.462135, 28.242304, 39.41788, 42.359673, 35.44607, 45.223373, 12.034501, 14.140345, 19.011442, 27.3954, 39.230793, 8.951272, 18.91165, 7.7549424, 11.779523, 24.029524, 13.885119, 22.97281, 35.222813, 7.8302946, 11.979179, 24.22918, 26.903873, 9.114935, 18.609354, 10.614841, 18.31688, 26.815884, 34.695045, 39.952457, 18.998669, 27.543795, 38.608105, 38.05803, 29.269278, 39.728382, 39.083946, 38.11505, 22.051834, 18.264688, 36.93552, 37.066555, 18.347319, 30.046402, 38.125706, 34.87883, 37.40882, 20.421822, 16.90299, 18.065485, 27.52919, 35.85765, 14.991192, 23.748468, 34.841576, 18.069933, 27.156647, 36.203136, 28.247414, 35.755657, 19.474722, 20.666075, 30.55985, 35.66416, 21.1548, 29.244816, 34.483864, 24.433374, 31.601307, 26.688948, 14.44198, 23.029654, 31.05216, 8.122301, 17.703562, 27.596527, 19.92049, 16.405159, 27.254679, 19.7313, 28.269043, 36.737446, 39.553043, 11.267358, 12.964513, 28.838125, 37.47071, 13.868177, 34.078712, 43.069187, 7.8558464, 6.111473, 18.361473, 26.370598, 34.49591, 43.5868, 8.176917, 29.99303, 39.0605, 8.128285, 41.539207, 7.322044, 13.718617, 20.232018, 28.634659, 34.572044, 18.855618, 21.05613, 26.715954, 14.506789, 25.34585, 31.535246, 34.24071, 35.32562, 12.5548725, 17.892054, 27.087181, 34.07951, 18.379559, 24.797947, 31.57673, 24.103313, 32.63806, 34.318245, 14.965592, 18.427458, 29.598803, 28.10458, 23.099253, 20.566782, 9.686299, 18.40415, 27.892084, 18.00744, 27.55207, 31.953947, 12.894714, 18.963533, 30.256475, 16.558481, 20.634863, 30.47724, 16.70947, 24.331484, 28.901543, 35.10976, 12.940922, 18.813868, 38.312286, 13.648257, 16.531609, 34.98991, 12.556779, 18.620546, 17.196259, 20.909681, 27.454172, 15.626032, 19.209784, 30.100342, 11.650341, 19.01621, 28.653673, 15.942879, 21.531317, 28.224955, 5.8775253, 14.688869, 24.1752, 28.477983, 13.583664, 16.53331, 9.524636, 15.561591, 24.49853, 15.739829, 24.490667, 33.415695, 13.101281, 23.67722, 34.597588, 15.292366, 25.827826, 36.86503, 18.304144, 29.576313, 38.145542, 13.121486, 21.303926, 32.505882, 11.12372, 18.438265, 29.890154, 13.578509, 22.508114, 31.87081, 33.500877, 36.50417, 22.583584, 27.054047, 37.47459, 39.05054, 29.322561, 39.019592, 42.89775, 42.11431, 14.731054, 18.614246, 28.176903, 37.950817, 44.96564, 25.888386, 37.189262, 43.228817, 33.56978, 43.453266, 10.029465, 13.386644, 18.21001, 26.547388, 39.06552, 8.636536, 18.69885, 8.053954, 12.196108, 24.446108, 13.2241955, 23.998894, 36.24889, 3.3345737, 13.273224, 25.523222, 6.5162716, 13.162572, 24.848967, 11.042895, 19.722359, 29.44273, 36.289627, 41.29388, 7.6485157, 30.149035, 41.5929, 33.510754, 37.78285, 44.831818, 13.296613, 21.00059, 19.282768, 23.614422, 40.335415, 36.26217, 9.46861, 39.269756, 33.564255, 12.874552, 39.571686, 17.367317, 16.112194, 23.18675, 32.364723, 38.600166, 21.40741, 30.571804, 36.88998, 22.164242, 32.328777, 35.867542, 34.892265, 17.574858, 16.75087, 32.367214, 29.864925, 17.290335, 25.212841, 33.30592, 34.971195, 33.94538, 16.583656, 15.710672, 21.213345, 30.9849, 37.94018, 19.257563, 25.215576, 33.563377, 19.6776, 30.369831, 38.917835, 37.579193, 8.224772, 12.176911, 16.371204, 26.080696, 35.171917, 11.866777, 18.536598, 25.442638, 7.9656706, 20.21567, 28.847178, 24.273212, 36.523216, 34.214367, 9.480439, 21.73044, 28.899727, 16.968204, 20.883295, 27.152702, 21.347681, 29.506453, 35.27431, 39.985294, 6.565402, 15.85042, 33.34288, 30.852602, 16.17985, 44.028393, 10.934734, 13.333667, 19.542566, 24.156544, 33.32927, 38.935787, 9.839771, 15.6933565, 36.024696, 19.978186, 18.371244, 19.399899, 23.280546, 32.99056, 36.37304, 38.00838, 15.271804, 18.824083, 28.607462, 32.319073, 35.08535, 36.646076, 13.644502, 13.446967, 20.262907, 28.955896, 30.183735, 13.330172, 14.535371, 30.295614, 13.489769, 14.580647, 19.302095, 20.77, 28.753574, 33.74966, 34.80569, 12.348465, 22.135466, 28.430408, 32.32984, 33.25759, 28.546686, 13.872456, 21.300182, 19.597654, 28.35775, 34.6864, 10.1653185, 14.800641, 35.95781, 12.289723, 16.50243, 17.499817, 20.443045, 23.26474, 37.16818, 29.178188, 15.157515, 31.937122, 36.358658, 12.343392, 31.81249, 16.410887, 14.364418, 13.667658, 20.34672, 26.256886, 13.587205, 17.19105, 28.533615, 11.553639, 18.756323, 30.235867, 16.228556, 23.73742, 33.495186, 11.989579, 15.60712, 27.14327, 30.806366, 11.361678, 17.830576, 13.3334, 18.343283, 28.101868, 31.003248, 36.001015, 22.944239, 23.468027, 34.84108, 43.489445, 25.282877, 35.79231, 41.251137, 44.779034, 16.612597, 18.259087, 25.705917, 36.35815, 44.653824, 23.15194, 34.51396, 40.735775, 31.672955, 41.454277, 13.52124, 12.635898, 17.407324, 25.695503, 38.88916, 8.317177, 18.479109, 8.341088, 12.591107, 24.841106, 14.383112, 25.245213, 37.49521, 2.7163818, 14.966382, 27.216383, 6.477735, 14.316013, 26.566015, 11.373654, 20.707779, 29.91047, 41.280396, 20.877892, 12.079427, 38.93974, 40.01357, 9.359359, 39.37681, 36.75382, 10.096666, 22.06129, 18.723433, 24.309793, 39.9615, 14.594913, 13.376616, 43.79172, 12.060766, 14.326915, 27.295935, 17.302881, 26.282124, 35.43133, 34.52325, 12.887086, 24.378626, 33.61291, 35.259506, 33.134163, 34.390522, 12.047395, 17.966713, 16.385075, 23.726433, 31.44312, 8.144738, 12.445279, 31.554626, 8.058643, 12.312279, 19.1689, 17.272434, 26.180561, 33.6603, 28.515055, 14.287181, 23.002874, 31.605413, 35.295544, 10.359014, 15.78212, 23.78034, 14.749893, 25.672009, 35.474457, 36.02007, 39.42134, 8.278229, 21.142769, 33.39277, 33.308838, 33.258614, 45.50861, 10.827719, 5.1313095, 17.38131, 26.683104, 34.635094, 43.97868, 8.229904, 31.663857, 40.894352, 9.9142885, 39.551693, 10.579509, 16.831467, 22.727644, 31.7008, 39.37506, 20.538782, 21.07502, 31.57678, 21.200397, 29.00252, 39.45452, 42.715847, 5.6052847, 14.324607, 21.995981, 31.290815, 41.17042, 20.796461, 29.86372, 39.740623, 36.657806, 40.693157, 16.436691, 17.266819, 26.804844, 36.10585, 22.323202, 22.577381, 28.481852, 17.175474, 26.535763, 35.64978, 35.05594, 38.658806, 14.509323, 19.471931, 29.924725, 37.687805, 20.554976, 31.037199, 38.703247, 33.82799, 40.567905, 15.081728, 19.813389, 29.083921, 37.956345, 16.613663, 23.007685, 30.61935, 21.695698, 30.023653, 40.183235, 36.99917, 10.660415, 15.046599, 27.005798, 35.573757, 43.52561, 34.508312, 34.337555, 13.787343, 42.234062, 17.02392, 18.439428, 26.584232, 37.647488, 32.372757, 23.777773, 32.539238, 37.194942, 32.461258, 34.94746, 12.643634, 17.4632, 18.006369, 27.5598, 39.170624, 12.335402, 14.908113, 37.59655, 11.083765, 17.204098, 17.12842, 21.644041, 30.929842, 40.699474, 9.22226, 15.650826, 40.682224, 8.814862, 14.058393, 17.384077, 15.342401, 25.274588, 23.462713, 33.870834, 40.150692, 19.557175, 31.807175, 41.35309, 22.517244, 33.919685, 43.203186, 36.963726, 40.381958, 17.689806, 23.39142, 34.820465, 41.755707, 21.584759, 33.83476, 41.20718, 30.197115, 40.09754, 12.058521, 12.24029, 17.004587, 26.68465, 38.76961, 8.059972, 18.31923, 8.5018635, 12.85139, 25.10139, 15.277293, 26.225824, 38.475826, 4.5014777, 16.75148, 29.00148, 5.532216, 15.880064, 28.130062, 14.043456, 22.084911, 32.693607, 44.80566, 8.108067, 12.343193, 41.66651, 34.503742, 9.020882, 46.20017, 10.506096, 11.566709, 17.429575, 19.111952, 28.235588, 42.028713, 7.179915, 17.017805, 41.40446, 6.56162, 16.50005, 20.40503, 18.27669, 26.740253, 44.780613, 5.9912677, 12.112269, 36.0964, 35.461845, 7.253904, 36.056686, 6.3186955, 11.593048, 10.753404, 17.976284, 26.710188, 7.499649, 11.856312, 23.113598, 7.9043565, 12.127615, 24.377615, 13.442351, 19.439293, 29.697746, 35.84886, 7.0663943, 16.274803, 37.96715, 8.179476, 12.430163, 16.942787, 29.19279, 36.928192, 34.941933, 39.116993, 7.880354, 13.0483675, 25.298367, 34.15547, 6.755999, 19.006, 25.392895, 6.287879, 18.53788, 28.598026, 23.705963, 35.955963, 33.943035, 9.756143, 22.006144, 29.117083, 13.936903, 21.22094, 27.681171, 21.439526, 30.120262, 37.323658, 25.842087, 12.735576, 24.985577, 36.19338, 18.84179, 19.474977, 38.722687, 3.1998825, 15.449884, 18.85254, 26.414816, 38.664818, 22.452753, 17.878273, 30.128271, 20.410582, 21.217823, 31.09017, 16.868443, 26.530077, 35.506786, 38.226852, 17.696478, 16.243507, 38.897175, 9.707916, 21.957916, 38.00585, 17.186726, 16.52311, 17.360998, 27.087559, 35.59322, 21.00655, 24.564625, 34.19805, 16.138943, 24.153316, 34.143505, 18.575886, 29.511658, 37.515625, 12.243023, 21.010094, 29.114052, 25.346758, 19.19818, 31.448181, 16.04271, 20.496685, 30.170637, 24.605824, 34.219273, 46.469273, 26.015724, 31.406223, 35.784096, 27.90141, 33.751476, 38.249245, 32.623096, 37.730698, 14.776259, 24.403368, 33.43144, 41.04287, 24.35374, 34.16396, 36.638874, 21.318789, 29.929728, 33.800735, 37.88143, 16.136889, 15.365979, 39.10164, 28.792849, 12.130321, 41.91718, 33.23709, 9.856272, 24.044462, 22.230663, 28.893057, 41.53936, 32.017567, 9.098961, 42.58514, 25.412941, 11.20152, 33.6097, 12.29279, 17.153337, 21.006527, 32.02521, 37.15666, 20.578066, 31.148895, 42.22268, 20.395449, 32.64545, 41.22697, 35.53818, 39.535748, 17.513592, 22.648169, 34.898167, 43.11576, 20.629704, 32.8797, 40.300198, 23.80469, 34.92572, 30.31065, 12.006077, 16.629562, 26.3462, 38.883392, 7.344449, 19.594452, 8.621238, 13.08592, 25.33592, 15.85937, 26.86125, 39.11125, 5.4737864, 17.723787, 29.973787, 6.7817173, 17.08105, 29.331049, 15.013236, 22.057833, 34.30783, 45.932503, 6.1291313, 13.769017, 48.012096, 9.411734, 10.522889, 43.64521, 12.424541, 13.370578, 15.839721, 17.87817, 30.12817, 23.95292, 14.561798, 26.811798, 23.260698, 14.423886, 26.67389, 15.252208, 16.863222, 29.113222, 36.63288, 11.194327, 12.757627, 43.569485, 4.518498, 10.971785, 20.604507, 14.922332, 21.92535, 11.124059, 19.33408, 31.584082, 6.287731, 15.684126, 27.934128, 8.0313, 17.576607, 29.826607, 13.827737, 22.98707, 35.23707, 14.507707, 17.475368, 27.13855, 21.816744, 10.666359, 22.916359]), (3, 9, 30.0, 4.0, BorderTypes::Replicate, &[-3.922774, 7.562367, 19.80818, 2.3295314, 14.199715, 26.427364, 26.156422, 38.38804, 49.954067, 10.929001, 23.118034, 35.245186, 10.86124, 23.078602, 35.16925, 28.580238, 40.830227, 50.72208, 7.265558, 19.487095, 31.604536, 3.7605026, 15.923857, 28.09742, 8.864648, 21.067549, 33.11103, 38.103893, 48.55301, 2.732561, 20.63431, 32.83402, 44.52357, 21.79646, 34.002174, 45.706387, 44.595417, -1.732853, 7.9081273, 20.910192, 33.09207, 45.09387, 16.86944, 28.932037, 40.967472, 22.157787, 34.33535, 45.578686, -0.54295236, 9.594923, 21.792557, 40.397545, 48.03353, 2.7716372, 44.419773, -1.9707314, 6.8803844, 5.1365647, 16.226528, 28.22894, 46.07928, -1.5573084, 7.7019873, 39.713856, 46.336205, 2.3207536, 48.1135, 0.75888485, 11.361928, 18.474918, 30.576471, 41.80051, 12.00861, 23.771948, 35.78421, 14.613821, 26.658022, 38.621338, 37.205345, 47.816895, 2.5104048, 15.387063, 27.512478, 39.445805, 13.6965475, 25.738352, 37.744656, 23.304377, 35.488594, 46.105236, 1.5008553, 12.533821, 24.735706, 45.134186, -1.0874573, 10.385067, -1.2292202, 9.12302, 21.343824, 15.625984, 27.628584, 39.269352, -0.13297072, 10.844184, 23.047266, -0.24398649, 10.40506, 22.605894, 12.196908, 24.091564, 35.945587, 46.387074, -1.0692571, 9.160817, 39.000168, 47.00809, 2.1496732, 48.760624, -0.038527347, 10.072681, 10.070952, 20.758354, 32.67907, 49.818115, 0.80829173, 11.88634, 49.644604, 0.7915086, 11.664489, 8.163446, 18.765444, 30.52173, 47.32853, 0.056920502, 8.5519495, 38.2545, 47.672016, 0.15664363, 45.156834, -0.366899, 8.126075, 8.667679, 20.367218, 32.28357, 0.1988898, 8.575, 20.790348, 0.34367272, 8.880599, 21.120594, 11.85714, 23.182863, 35.43287, 49.435764, 0.8521953, 13.102195, 49.030888, -0.98474383, 11.10866, 50.41167, 1.6441654, 13.833625, 19.721895, 31.695518, 43.596886, 9.836488, 21.390621, 33.58459, 10.663432, 22.693277, 34.882484, 24.206148, 36.43464, 48.17449, 8.939789, 21.083178, 33.25867, 6.575132, 18.442755, 30.619558, 12.618249, 24.693573, 36.575356, 40.260548, 50.882904, 2.8338554, 26.764475, 38.958706, 46.86182, 36.690304, 48.16569, 0.82727826, -0.9195424, 8.886488, 20.999773, 36.891914, 48.51122, 0.93235904, 26.75659, 38.964546, 47.3497, 40.60313, 51.706367, 3.0080705, 10.834641, 22.958303, 34.898903, 2.3444521, 14.28385, 26.49774, 18.976572, 31.116625, 42.953144, 23.85797, 36.064407, 46.825027, 0.95487994, 12.131375, 24.348467, 39.21646, 50.239933, 5.0237293, 39.507298, 51.416656, 3.9396334, 4.755202, 16.816948, 28.99855, 38.964783, 50.91952, 2.7468166, 27.275229, 39.514393, 47.66974, 38.915745, 49.891163, 2.2570958, 9.008618, 21.06253, 33.043446, 2.111209, 12.265819, 24.443771, 3.4455771, 14.060478, 26.23807, 19.161636, 31.304304, 43.03009, 1.4818671, 11.401118, 23.612051, 44.164593, 1.4559385, 11.4857855, 4.5058503, 15.614201, 27.730894, 36.910107, 47.39825, 4.9800467, 17.717081, 29.774843, 41.33606, 20.394346, 32.519806, 43.106037, 44.891174, -0.6177276, 7.504098, 21.016804, 33.073925, 43.60974, 18.245676, 30.265432, 41.709915, 37.762035, 47.26382, 3.9122477, 8.140909, 19.181356, 31.266743, 47.4233, 3.5098574, 13.377804, 6.605676, 16.692274, 28.852423, 18.012785, 30.17456, 41.760555, 6.421464, 17.8356, 29.963615, 4.8383336, 15.44614, 27.59848, 14.099166, 26.10495, 38.038326, 45.473007, -1.5700244, 9.742276, 35.697136, 43.37224, 0.99838567, 45.391125, -0.05759215, 9.708134, 6.5677605, 18.25514, 30.320808, 44.726063, -0.2885404, 10.348133, 44.528988, 0.39218745, 9.927881, 6.0383506, 17.42896, 29.540615, 39.02121, 47.15777, 2.8957496, 25.613487, 37.726734, 46.550797, 39.74947, 47.07559, 3.0577998, 7.78911, 17.769442, 29.809929, 49.47876, 1.2644311, 11.052968, 49.47732, 1.2824922, 11.066797, 7.3198333, 17.241076, 29.06965, 39.618584, 48.331554, 1.0854024, 38.075417, 48.40759, 0.9636816, 39.54171, 47.04833, 1.0639699, 8.322927, 19.917885, 31.83776, 46.82762, 3.633689, 14.869369, 0.4916552, 9.403906, 21.638315, 12.320572, 23.737503, 35.961994, 49.6003, 1.8072046, 13.999192, 49.390682, 0.12328517, 12.0503025, 7.191215, 13.895345, 26.111166, 22.484694, 34.549652, 46.07288, 12.980227, 24.779177, 36.90208, 15.128752, 27.23732, 39.263454, 35.549267, 46.9346, 8.020407, 13.361752, 25.491909, 37.54209, 10.492997, 22.436035, 34.525394, 19.6529, 31.783037, 43.15442, 45.12154, 3.7932677, 12.586999, 38.797817, 49.24354, 1.8981823, 45.924263, 6.3259697, 10.070358, 5.59013, 16.948711, 28.885738, 45.57336, 6.5577555, 10.337452, 39.625813, 50.098965, 2.3299627, 1.0590285, 11.873509, 24.056843, 23.80408, 36.008476, 46.762703, 13.028968, 25.146996, 37.186962, 45.081886, 0.72372615, 10.743411, 1.5704446, 12.047688, 24.247133, 21.52917, 33.70725, 44.998875, 8.628908, 20.62843, 32.692158, 9.307812, 21.403976, 33.36756, 27.753271, 39.988422, 48.002598, 7.1768117, 19.307915, 31.351633, 4.23369, 16.206718, 28.337128, 10.682858, 22.80527, 34.64222, 38.711853, 48.556465, 1.6499782, 23.932806, 36.14063, 46.383526, 25.158464, 37.369175, 46.58441, 44.23707, 2.51952, 12.401488, 25.191797, 37.394146, 47.605053, 22.934486, 35.11403, 46.12073, 38.868004, 48.68325, 3.5569575, 8.994911, 20.77406, 32.76652, 1.996697, 12.225207, 24.402683, 3.79195, 14.973801, 27.106983, 20.236877, 32.37316, 42.851055, 5.5315075, 16.853071, 28.9641, 4.704818, 15.269639, 27.414665, 13.702657, 25.612556, 37.49999, 48.314667, 1.8764693, 11.045516, 37.604122, 47.673313, 2.2707205, 38.242016, 45.974213, 1.5890057, 8.168443, 19.791676, 31.898724, 47.16716, 0.49514166, 10.552706, 45.82409, 0.7222355, 9.646489, 3.5570579, 14.6579685, 26.811777, 35.29797, 44.743668, 1.6738417, 20.930677, 33.051353, 43.777596, 35.16924, 44.858437, 1.6113014, 0.9082801, 11.390561, 23.577091, 37.73585, 46.920887, 1.7109823, 38.09266, 47.123756, 3.2026749, 2.2750401, 12.5419445, 24.713928, 26.21386, 38.40254, 48.327114, 21.273746, 33.35485, 44.383907, 27.306513, 39.456017, 47.13826, 5.832906, 14.143801, 26.255966, 40.232887, 48.03772, 2.9315913, 40.205856, 47.891933, 2.530861, 6.48166, 15.243624, 27.169704, 38.98102, 49.24182, 1.3786416, 27.900991, 39.99398, 44.634865, 39.458515, 48.84907, 1.3146542, 8.02703, 19.502934, 31.454002, 47.911633, 4.4003706, 15.60511, 1.2011216, 10.146438, 22.382631, 12.698802, 24.2377, 36.452183, 48.979256, 2.72368, 14.834184, 49.010822, 1.2254835, 12.926725, 5.60132, 15.125331, 27.331017, 24.869375, 36.988102, 47.601215, 16.842817, 28.805212, 40.636803, 20.069487, 32.2466, 43.920506, 38.347202, 49.260845, 3.4378393, 19.292183, 31.4274, 43.154434, 16.57692, 28.591791, 40.4419, 24.953367, 37.127007, 47.001846, 5.643659, 16.49258, 28.608969, 48.26882, 2.5239305, 12.317938, 46.448154, 3.4656858, 13.379564, 16.16554, 28.138672, 39.544796, 1.9694011, 11.799651, 23.918886, 44.54617, 2.9234707, 12.982454, 9.098683, 20.96259, 32.971657, 40.30584, 49.08704, 5.197584, 26.032387, 38.242973, 49.33561, 12.695001, 24.643269, 36.630863, 19.61954, 31.77097, 42.954605, 44.203594, 2.9214208, 11.908055, 38.417137, 49.45611, 2.5146055, 38.369698, 49.58612, 1.419197, 4.030456, 15.808109, 27.941198, 38.67611, 50.120857, 1.3650197, 37.35312, 48.95953, 1.9415183, 44.924564, 5.555578, 9.907081, 12.284122, 24.330223, 36.00794, 5.044506, 16.301937, 28.421267, 8.056329, 19.505007, 31.57938, 23.164377, 35.302303, 45.993988, 7.362245, 18.891882, 30.985073, 5.1183906, 16.192202, 28.327824, 15.207207, 27.199755, 38.953476, 46.209946, 2.4810839, 10.498681, 38.466846, 49.146816, 2.8560688, 39.768436, 48.078156, 2.6416063, 4.7795753, 16.389019, 28.492783, 45.539238, -0.7937318, 8.088187, 39.562157, 47.404793, 2.1898282, 4.6559143, 13.09429, 25.261826, 22.962572, 35.121616, 44.963043, 16.652245, 28.675745, 40.247227, 21.289558, 33.413216, 44.093052, 47.57301, 0.30015394, 11.249821, 25.243847, 37.419994, 46.493614, 23.865534, 36.04356, 45.14639, 46.68087, -1.0104587, 9.769296, 18.710802, 30.788342, 42.05873, 11.881774, 23.760153, 35.630024, 18.203863, 30.287514, 41.38029, 45.75978, -0.31773812, 9.552001, 23.798252, 35.99194, 46.16025, 24.49905, 36.701717, 47.198902, 46.69592, 2.3725183, 11.634345, 21.184889, 33.29397, 44.77521, 15.715714, 27.691875, 39.45341, 24.31278, 36.446213, 47.12059, 49.071117, 2.7147143, 12.77997, 38.816685, 48.988358, 3.1232185, 38.968845, 49.034786, 2.4890602, 5.940699, 13.235458, 25.196297, 38.206566, 49.194046, 2.079341, 26.653208, 38.75185, 46.44451, 38.728188, 48.933727, 1.0440189, 7.4046454, 18.868578, 30.851023, 48.90288, 5.1866755, 16.372051, 1.4022089, 10.755167, 22.985695, 12.995932, 24.65075, 36.765503, 1.5229306, 10.051823, 22.287886, 47.74624, 1.9286525, 13.619889, 6.036804, 16.74564, 28.910631, 37.63916, 47.51626, 4.520378, 20.600492, 32.69959, 43.991413, 23.69531, 35.888508, 46.5155, 48.359135, 5.04603, 11.620677, 24.26477, 36.433453, 47.203762, 22.104282, 34.219265, 45.307304, 39.18263, 48.729332, 3.867292, 11.715504, 23.303976, 35.268944, 4.847898, 14.726158, 26.865501, 7.363729, 18.157444, 30.18151, 23.71563, 35.85229, 45.752266, 8.520682, 20.098637, 32.04225, 7.279849, 18.775717, 30.846786, 20.212812, 32.34469, 43.67144, 2.4061666, 11.897326, 24.10199, 44.93777, -0.79683524, 8.967176, 39.016376, 48.085163, 3.4370348, 45.583206, 1.9088848, 10.944935, 17.43314, 29.55003, 41.00586, 5.875657, 17.72072, 29.799973, 7.176476, 19.209791, 31.120892, 26.782679, 38.98551, 46.277046, 7.1752996, 19.148262, 31.065819, 5.4425325, 17.18635, 29.258251, 13.736157, 25.81475, 37.364834, 46.749855, 3.4245179, 10.593922, 37.698654, 47.92643, 2.4917288, 39.29825, 47.879025, 3.5004423, 6.0841403, 16.686987, 28.832176, 39.674477, 48.72144, 3.0483649, 38.386818, 48.44657, 2.3569021, 47.586025, 4.3641067, 13.630676, 20.958223, 33.09499, 44.095085, 12.478639, 24.446163, 36.29011, 18.113153, 30.201376, 41.68469, 40.46171, 48.49049, 3.308231, 21.297, 33.468594, 44.583817, 19.845753, 32.014107, 43.261574, 38.713306, 48.24194, 2.5110624, 11.088321, 22.898836, 34.845024, 5.8128753, 16.288666, 28.415041, 9.939501, 21.521566, 33.563076, 36.297684, 45.878513, 2.276239, 15.245469, 27.229517, 38.959503, 14.820316, 26.768562, 38.486874, 35.440945, 45.6493, 0.9555097, 8.655273, 20.242596, 32.16874, 4.15415, 14.853858, 26.97269, 9.234352, 21.078285, 33.00051, 36.685894, 46.90688, 0.7728158, 17.021713, 29.105585, 40.68882, 18.159399, 30.247488, 41.927765, 38.638412, 46.557095, 5.6409264, 14.658213, 26.606104, 38.52145, 9.379363, 21.134623, 33.161324, 19.718525, 31.729982, 43.339943, 48.356598, 2.9421847, 11.383542, 27.213915, 39.398766, 48.3612, 38.124985, 49.135708, 4.664905, 48.181942, 4.5210667, 12.460227, 27.4848, 39.69235, 47.461224, 25.407192, 37.522415, 47.02515, 38.062828, 48.646862, 1.2859766, 7.3473973, 18.58021, 30.594137, 49.64943, 5.8333497, 17.050983, 1.6211282, 11.3466215, 23.572615, 13.96612, 25.710625, 37.82931, 1.2045193, 11.097613, 23.332018, 45.420277, 2.9655569, 14.548204, 7.5442624, 18.870878, 30.974026, 38.926407, 48.600197, 2.788443, 23.830097, 35.96108, 46.285507, 26.584442, 38.754333, 47.180687, 50.113483, 3.605887, 13.319753, 37.972424, 48.76416, 3.857126, 26.22084, 38.374386, 47.608986, 49.912426, 2.8148556, 12.040059, 18.826954, 30.707273, 42.264, 10.189311, 21.552835, 33.555904, 14.053341, 25.82912, 37.552166, 37.822697, 45.788826, 1.6824092, 17.375523, 29.43085, 40.867428, 17.31075, 29.361132, 41.00512, 37.764885, 46.656372, 4.844343, 9.308362, 21.050234, 33.143044, 3.3637278, 14.002832, 26.2179, 6.552815, 18.19905, 30.315224, 14.712422, 26.802862, 38.40582, 44.406567, 3.5311387, 10.576796, 37.645874, 49.17374, 2.240801, 37.939728, 49.183014, 0.7516399, 3.9791894, 15.52598, 27.656504, 37.33762, 48.267708, 0.1683061, 37.04398, 48.405827, 0.8012594, 46.32991, 2.4833014, 10.487916, 15.524585, 27.568521, 38.92034, 10.073483, 21.359983, 33.373352, 13.554779, 25.231909, 37.16205, 38.47638, 47.88075, 4.5429664, 15.156296, 27.120659, 38.932243, 13.044641, 24.91024, 36.86383, 23.554512, 35.722347, 45.875504, 5.4999914, 16.059765, 28.17761, 47.39824, 2.0954535, 11.890103, 4.62771, 14.460392, 26.64606, 20.12317, 32.25202, 43.662457, 5.289723, 16.903177, 29.047287, 4.9600663, 16.425745, 28.591993, 18.302877, 30.399872, 42.042126, 45.97472, 1.75219, 12.304317, 48.312965, 2.0212727, 10.857237, 47.224174, 1.6623162, 12.507988, 18.118973, 30.100132, 41.783985, 6.106882, 16.499708, 28.64034, 5.60442, 16.277729, 28.383736, 18.349213, 30.404324, 41.800194, 3.9504178, 12.839487, 24.979244, 46.508835, 1.5572846, 10.918017, 3.5060592, 13.470968, 25.615328, 21.32431, 33.47386, 44.37199, 9.09998, 20.802498, 32.79789, 10.72947, 22.453665, 34.483337, 24.35567, 36.537437, 46.59935, 8.575747, 20.011168, 32.12962, 5.538123, 16.113272, 28.288616, 14.138814, 25.90829, 37.84439, 39.72569, 49.06908, 4.0385566, 24.515427, 36.673687, 47.50628, 25.62738, 37.835823, 47.908367, 48.800705, 6.2131715, 12.082981, 25.734156, 37.946632, 47.782703, 23.638447, 35.745655, 46.441864, 37.962536, 48.7226, 3.0502455, 6.6462035, 17.884287, 29.97841, 49.05194, 5.69759, 17.041388, 1.4098186, 11.745592, 23.96688, 15.129336, 27.001791, 39.117535, 1.7297478, 12.296511, 24.529207, 1.3201278, 11.574098, 23.792719, 9.415721, 21.12654, 33.169777, 40.19229, 47.99194, 3.0688138, 26.01503, 38.125854, 46.279213, 39.219902, 49.074917, 3.0411954, 9.117452, 16.466396, 28.458626, 40.01553, 49.007694, 3.1179426, 39.325054, 48.392773, 3.3453293, 49.52336, 2.2971056, 13.529275, 24.258879, 36.30314, 46.299637, 17.540733, 29.41902, 41.022568, 21.203585, 33.27886, 44.096653, 46.985237, 0.46220917, 11.4717045, 34.904266, 44.878887, 3.9853258, 24.484608, 36.666573, 45.704205, 45.131584, -1.0523056, 9.877701, 20.925802, 33.03217, 44.697826, 13.54618, 25.51522, 37.55406, 25.94571, 38.16791, 48.36478, 43.997112, 6.000873, 9.50537, 12.1620035, 24.26929, 36.104557, 3.7698576, 15.573372, 27.71573, 5.9242563, 17.95942, 30.017696, 25.50302, 37.709232, 46.08951, 7.2113047, 19.20518, 31.20814, 6.2142606, 17.961308, 30.042538, 16.452536, 28.520645, 39.988483, 47.964035, 1.2265114, 11.840407, 38.860672, 44.855568, 2.078204, 49.10191, 1.042572, 11.618819, 10.908541, 22.471605, 34.515358, 49.066853, 2.9777286, 13.387159, 49.145016, 2.305546, 12.590164, 7.631343, 18.72313, 30.848034, 40.161842, 48.94895, 3.550494, 22.644094, 34.74146, 44.98, 39.66771, 47.81641, 4.401699, 5.487443, 16.43625, 28.584625, 46.011837, 2.8253953, 9.524564, 45.02971, 2.3415103, 9.088664, 4.46816, 15.535459, 27.7144, 37.53583, 46.439384, 4.3590636, 23.44505, 35.565975, 46.54386, 37.156628, 46.228565, 3.7696593, 7.1752677, 17.876625, 30.005026, 48.286976, 1.1603161, 10.926386, 47.93262, 0.70348936, 10.773594, 9.16522, 20.83479, 32.864506, 37.87468, 46.55788, 1.15684, 36.940144, 46.991234, 1.2230637, 48.28108, 2.8131242, 11.444633, 13.178786, 25.109829, 37.029022, 5.249074, 15.050837, 27.191751, 5.5685625, 16.205095, 28.330965, 17.652529, 29.696218, 40.97888, 5.53807, 15.442197, 27.612791, 48.580654, 3.7407188, 13.998637, 9.320897, 20.470356, 32.56428, 38.256935, 48.689487, 4.3585734, 21.280375, 33.379845, 44.91987, 23.027233, 35.20887, 46.388493, 47.70319, 7.093887, 10.730407, 23.614323, 35.820522, 46.70434, 21.745018, 33.839104, 45.236248, 37.124874, 47.93731, 3.7921906, 6.0613103, 17.293968, 29.438084, 49.31598, 5.4158607, 16.95139, 1.3280966, 12.160388, 24.385017, 16.496778, 28.466526, 40.606174, 2.407137, 13.429544, 25.662064, 1.9633856, 12.845258, 25.061214, 12.012533, 23.82882, 35.79152, 49.572243, 2.3152661, 12.210372, 38.820393, 47.842834, 2.6079464, 40.367744, 47.263706, 2.7201328, 9.168049, 19.053144, 31.012278, 50.159492, 1.8365543, 12.098803, 50.160038, 2.325673, 12.174655, 6.3837566, 16.375652, 28.49978, 38.19336, 46.586235, 2.0807443, 22.776224, 34.834305, 45.212612, 36.25507, 44.050983, 2.6255367, 4.262563, 15.309265, 27.460476, 45.225723, -0.04577496, 9.054629, 45.524765, -0.74697936, 9.347136, 3.582534, 15.046245, 27.231817, 36.16197, 42.21372, 5.018094, 25.65791, 37.843758, 49.470623, 1.0870494, 12.667933, 24.84883, 9.358904, 21.482864, 33.46579, 38.306522, 48.70964, 1.7609591, 25.892012, 38.11976, 46.799984, 37.352695, 48.987843, 1.3249143, 3.2969189, 15.140509, 27.328194, 37.327446, 48.767773, 1.4628851, 36.89101, 47.516857, 2.2031732, 47.350784, 0.79230136, 11.82639, 18.470505, 30.51191, 41.651184, 14.214733, 25.85299, 37.822258, 17.967491, 29.866087, 41.554832, 48.90263, 1.6110035, 11.401514, 20.11013, 32.17363, 43.22014, 20.285421, 32.348095, 43.854984, 40.53466, 46.442894, 3.7800112, 15.940055, 27.608618, 39.62701, 9.809403, 20.629911, 32.764336, 15.1951065, 26.956226, 38.954998, 41.222263, 47.574, 5.12146, 20.43016, 32.556488, 44.170265, 20.57798, 32.719875, 44.216232, 39.90838, 45.775352, 4.1168485, 15.941087, 27.927244, 39.874886, 9.827085, 21.444609, 33.517555, 18.581161, 30.604532, 42.414097, 49.635906, 1.9980468, 12.416254, 25.714945, 37.90551, 47.549618, 36.256744, 47.376675, 3.2874873, 45.290413, 2.031838, 11.859088, 21.868677, 34.04094, 43.90092, 19.168196, 31.266367, 42.14592, 38.201992, 49.129463, 2.206142, 7.1039124, 17.694448, 29.807543, 48.961143, 4.176192, 12.428173, 48.667843, 4.838806, 13.481154, 9.8917055, 21.579187, 33.39503, 49.12573, 5.770005, 13.6551, 49.57917, 5.611557, 12.484212, 7.3354445, 16.556156, 28.718748, 23.358072, 35.510002, 45.69056, 18.230867, 30.209442, 42.056133, 20.556896, 32.721222, 44.47072, 38.673195, 49.634575, 3.0664876, 21.459526, 33.659782, 45.201153, 19.788595, 31.863495, 43.631474, 36.51713, 47.460896, 5.7263255, 5.5629478, 16.807865, 28.973448, 49.513172, 5.151723, 16.869339, 1.5914468, 12.678031, 24.906874, 17.84941, 29.875402, 41.9836, 3.1830578, 14.528908, 26.769386, 3.259549, 14.314418, 26.536934, 14.761576, 26.623451, 38.556087, 50.250256, 2.231196, 13.197135, 40.822838, 46.773895, 3.6342182, 50.684334, 1.8518339, 12.3377695, 12.053172, 23.003365, 34.894024, 50.585045, 2.8318648, 14.151464, 50.634396, 2.686448, 14.087961, 10.8968935, 22.146065, 34.151722, 49.246212, 0.63416547, 11.559104, 37.426903, 44.07921, 1.7840254, 47.610996, -0.2848564, 10.638722, 12.121152, 23.884104, 35.915348, 2.3002863, 12.135943, 24.333412, 2.240671, 12.928782, 25.130705, 12.714249, 24.757828, 36.830524, 40.605106, -1.8607024, 9.7381735, 43.09507, -3.6874497, 7.7806444, 22.145065, 34.383366, 46.178814, 37.14697, 48.41262, 3.0276206, 7.9190474, 20.098516, 32.167576, 1.9828157, 14.008906, 26.198921, 4.588435, 16.759415, 28.909351, 24.476267, 36.71435, 46.959312, 6.7471924, 18.826448, 30.95481, 6.697839, 18.550356, 30.697325, 19.841429, 31.92354, 43.630318, 4.8643723, 12.427993, 24.646648, 49.097374, 0.14381948, 11.624822, 48.917953, 1.8658539, 13.784178, 16.762474, 28.674646, 40.75224, 6.167843, 16.033289, 28.240753, 5.9635754, 15.7156105, 27.927794, 16.727974, 28.532999, 40.604057, 50.652634, 2.4631176, 14.141135, 49.568256, 0.5975644, 11.497065, 50.279064, 2.3360064, 14.032389, 18.238361, 30.180096, 42.104053, 5.5331035, 16.784447, 28.990072, 6.012977, 17.452389, 29.654594, 20.71659, 32.825108, 44.519524, 3.8039405, 14.5188265, 26.744108, 48.829857, 2.7788334, 14.456442, 5.962423, 16.921558, 29.102224, 26.405176, 38.57316, 48.63976, 16.574282, 28.610113, 40.555653, 18.102673, 30.268038, 42.08415, 38.25005, 48.577034, 2.4545135, 16.670805, 28.73958, 40.60022, 13.895351, 25.648056, 37.566933, 19.242413, 31.315777, 42.26753, 49.656757, 4.5687, 13.631717, 41.183853, 52.0101, 3.0769997, 42.363678, 52.393806, 3.488864, 5.0974846, 15.800085, 27.852455, 42.37982, 52.59485, 3.5208278, 41.528088, 52.38445, 3.451779, 50.09242, 5.2865405, 14.410327, 20.26266, 32.369167, 43.590263, 15.805056, 27.626797, 39.625935, 18.400637, 30.54687, 42.514065, 38.25638, 49.51959, 4.1552196, 19.237234, 31.44763, 43.317944, 17.75395, 29.825119, 41.72385, 25.905771, 38.07984, 48.011707, 5.177632, 16.365887, 28.553757, 49.658947, 4.9156504, 16.800499, 2.0934703, 13.247489, 25.481775, 19.469826, 31.545303, 43.795296, 4.269096, 15.743103, 27.9931, 4.569367, 15.804126, 28.029331, 17.259798, 29.173645, 41.14139, 50.179394, 2.3575802, 13.903755, 49.7794, 0.57614183, 11.422187, 51.079647, 1.9360247, 13.516259, 15.44868, 26.949, 38.734886, 5.711733, 14.738942, 26.911386, 5.29256, 14.603265, 26.80768, 16.684566, 28.391693, 40.211422, 49.262115, 2.1628857, 14.018446, 48.523014, -0.35879388, 11.257202, 2.321597, 11.031916, 23.244923, 20.525553, 32.599434, 44.16696, 6.32496, 18.061453, 30.226494, 6.8070965, 18.76106, 30.937664, 24.440235, 36.64749, 48.138985, 2.5153, 14.410331, 26.64797, -0.78079593, 10.823193, 23.067608]), (3, 0, 25.0, 2.0, BorderTypes::Constant, &[-1.2790363, 2.76584, 6.886624, 0.87445956, 8.778213, 16.713099, 27.480734, 39.72902, 51.73688, 10.613397, 22.626394, 34.61286, 10.505991, 22.582975, 34.62168, 30.554203, 42.80419, 54.312393, 5.3420815, 16.350998, 27.346148, 1.939705, 9.546053, 17.147636, 7.5125437, 19.108202, 30.681986, 40.402397, 52.430096, 2.1354706, 21.326117, 33.56649, 45.676422, 23.047888, 35.291695, 47.451305, 37.73589, -2.4289849, 7.073005, 21.184725, 33.41085, 45.634712, 15.949757, 28.006134, 40.047382, 23.111832, 35.356472, 47.146797, -0.9876686, 4.2755113, 9.805797, 39.197018, 50.040848, 0.093462385, 38.801037, -4.103617, 5.4418807, 2.9199371, 12.4715185, 22.156013, 40.39623, -3.914779, 6.119231, 38.741493, 49.335007, -0.19394621, 48.652016, 0.47773808, 11.844312, 18.69002, 30.906372, 42.751575, 9.98186, 21.432182, 32.95167, 13.425729, 25.523726, 37.60898, 38.68309, 50.261337, 0.0084101, 14.4950905, 26.688143, 38.848995, 12.442851, 24.486305, 36.52814, 23.476114, 35.717743, 47.236523, -0.3180278, 6.160335, 12.887524, 42.462944, -2.7665536, 7.9238563, -1.4480087, 4.234782, 10.363647, 15.382918, 27.534153, 39.465687, -0.704301, 6.91307, 14.783439, -0.80964977, 6.310815, 13.701014, 11.111804, 22.946772, 34.786453, 41.218246, -2.1553273, 7.504255, 38.68538, 50.24736, 0.3626858, 42.373882, -1.5787495, 8.100711, 6.4926915, 17.292828, 28.350664, 49.27112, -0.24221303, 11.345074, 49.13724, -0.23667504, 11.252878, 5.1511674, 15.887468, 26.811897, 40.609375, -1.4766594, 6.9127703, 38.41679, 50.209736, -0.5961684, 39.45562, -1.2013762, 6.784172, 7.849803, 19.411827, 31.060238, -1.5571257, 4.2809796, 10.882613, -1.6851238, 4.7645617, 11.980742, 13.657807, 25.561115, 37.64705, 49.022556, 0.11314806, 11.86849, 45.06915, -1.3881868, 9.648548, 51.163635, 0.95085657, 13.034537, 20.485117, 32.711506, 44.91287, 8.556676, 19.461876, 30.426092, 11.069918, 22.79155, 34.519756, 23.330763, 35.579967, 47.229378, 8.387504, 19.444418, 30.49239, 3.692848, 11.354167, 19.085896, 12.775787, 24.82213, 36.861877, 41.430927, 52.30456, 2.394479, 27.406845, 39.644955, 50.351868, 36.598083, 48.233215, -1.8015702, -0.95270157, 3.0186737, 7.7066107, 36.852257, 48.5772, -1.448375, 27.68806, 39.930744, 50.49537, 42.40436, 54.1471, 3.3198254, 12.584333, 24.466387, 36.318634, 1.1112705, 5.7982326, 10.502681, 22.516794, 34.743206, 46.936085, 26.724367, 38.97122, 50.927643, -0.8282738, 7.898866, 16.863684, 41.32483, 53.46158, 2.5297766, 41.119915, 53.28889, 2.142913, 2.5154438, 12.868512, 23.212885, 39.509697, 51.646996, 0.90634555, 30.285622, 42.53506, 52.829525, 40.19428, 52.161274, 1.0223544, 8.323774, 20.287666, 32.236702, -1.4598929, 6.816699, 15.437572, -1.1654215, 7.9171824, 17.33539, 19.604979, 31.821218, 44.061356, -0.9535298, 7.120711, 15.849529, 47.718616, -0.19129565, 11.258328, 1.9826901, 12.255072, 22.694275, 36.61248, 48.506386, -1.5106617, 18.263819, 30.491688, 42.50472, 21.026974, 33.26894, 45.217117, 42.933117, -4.4460926, 5.8876357, 21.433516, 33.673508, 45.689144, 19.925953, 32.148254, 44.243694, 37.258884, 48.91016, -1.1960773, 5.1502714, 15.798867, 26.691542, 50.623756, 1.49662, 13.138542, 1.728625, 10.476376, 19.71145, 18.505228, 30.736422, 42.79336, 2.203463, 12.125164, 22.316177, 0.8146894, 10.333817, 20.16476, 14.126137, 26.270086, 38.39079, 45.464314, -3.2416956, 8.144704, 35.104416, 46.219246, -3.6332026, 44.949368, -2.7884192, 8.035844, 5.064687, 16.439888, 27.956903, 46.656807, -1.7302643, 9.613625, 47.096645, -1.7043302, 9.667484, 3.0385268, 13.707482, 24.57603, 39.177002, 50.54161, 0.8199046, 27.779434, 40.02594, 51.682205, 39.377987, 50.792015, 0.89962864, 3.651543, 13.413752, 23.693884, 48.83288, 0.02766545, 10.939039, 48.657875, 0.048850708, 10.7744, 3.1928394, 13.803808, 24.7305, 39.828762, 51.448082, 0.54427433, 38.024208, 50.01016, -0.75650305, 40.407093, 51.854164, 1.0603174, 7.404477, 19.21593, 31.162882, 52.80071, 4.1728306, 16.130457, -1.9634155, 7.021533, 17.037182, 14.500894, 26.561613, 38.776325, 51.320797, 1.0049418, 13.161293, 49.596107, -0.4399317, 11.449702, 0.93988687, 8.600479, 17.606964, 22.870434, 35.109707, 47.145042, 13.283049, 25.403376, 37.53032, 15.711241, 27.93376, 40.12296, 38.67164, 50.64322, 1.619809, 14.322342, 26.517082, 38.68792, 10.412375, 22.35253, 34.313137, 19.995386, 32.23287, 44.361248, 50.240105, 1.1085582, 12.5282135, 39.798294, 50.90897, 0.96533537, 45.611313, -1.3341032, 8.930464, 3.2873979, 14.223344, 25.45229, 45.090252, -0.9388858, 9.027283, 41.932655, 53.25539, 2.865697, -0.90804285, 7.15544, 15.690055, 25.699348, 37.943924, 49.910545, 15.433519, 27.563627, 39.658253, 42.330563, -0.59154844, 9.584684, -0.8011731, 7.4498196, 16.202353, 22.680656, 34.921604, 46.949078, 8.033732, 20.19564, 32.389057, 8.522481, 20.741236, 32.93623, 29.69545, 41.945454, 52.702896, 5.784351, 17.98183, 30.162281, 3.9162571, 15.895678, 27.92284, 10.276234, 22.498962, 34.66166, 40.351772, 51.852093, 1.343197, 25.863647, 38.110027, 49.854908, 27.751762, 39.999657, 51.61643, 49.48552, 1.4789797, 13.030374, 27.13312, 39.379154, 51.22658, 24.487782, 36.72895, 48.63394, 38.596478, 50.31841, -0.24195655, 9.118444, 21.252005, 33.415016, 0.13733077, 11.440347, 23.246534, 1.766082, 13.629396, 25.634958, 21.448175, 33.69457, 45.74022, 2.7129447, 14.640874, 26.719568, 1.890067, 13.593952, 25.55023, 15.619579, 27.825115, 39.977303, 50.372715, 1.3487791, 12.056238, 37.64835, 49.391666, -1.062746, 39.502197, 50.237167, 0.5715785, 5.9959517, 17.973892, 30.110611, 47.851017, -2.3639302, 9.1538725, 47.64794, -2.9028788, 8.767277, 2.3712935, 13.995146, 25.932064, 34.669735, 46.239914, -3.6125157, 20.284212, 32.523052, 44.061428, 35.59068, 47.430244, -2.843284, -1.5067751, 9.630345, 21.41781, 38.7696, 49.931335, -0.038823105, 39.34288, 50.778584, 0.56101054, -1.0398465, 9.799659, 21.456553, 27.36244, 39.6107, 51.182167, 22.50158, 34.74317, 46.815174, 28.19231, 40.439045, 51.871315, 2.143977, 12.336815, 23.940449, 40.801044, 51.89268, 1.5905458, 40.788918, 51.870056, 1.5181599, 1.4194555, 12.635787, 24.473715, 39.187096, 51.18751, 0.101455286, 29.234043, 41.480545, 51.379818, 39.951298, 51.74114, 0.7204591, 6.810132, 18.798111, 30.975384, 53.861855, 4.543078, 16.567127, -1.8865103, 8.954048, 20.947668, 15.429582, 27.54036, 39.788128, 51.85654, 1.8275807, 14.072047, 51.517506, 0.5623252, 12.708856, 1.7963332, 12.847954, 24.797503, 25.568306, 37.811947, 49.55603, 17.877504, 30.10662, 42.29179, 20.530651, 32.773556, 44.898228, 39.586372, 51.152523, 1.4665022, 20.388132, 32.62939, 44.761326, 17.152685, 29.377268, 41.553623, 25.912678, 38.15735, 49.891632, 3.701213, 15.072742, 26.984756, 50.173126, 0.057128325, 11.6319895, 50.855682, 1.2964218, 13.264535, 14.214226, 26.399841, 38.532818, 0.47549134, 11.310135, 23.102507, 50.610104, 3.5767052, 15.033602, 8.586029, 20.6714, 32.825867, 41.892838, 53.541237, 3.0806417, 27.107174, 39.35421, 51.023018, 14.722394, 26.588854, 38.512238, 21.24472, 33.478943, 45.485344, 50.238976, 0.5556934, 12.082872, 39.414017, 51.416843, 0.55976814, 39.46, 51.566685, 0.28162846, 2.8518584, 15.029247, 27.26524, 38.41525, 50.495564, -0.61334634, 37.373375, 49.39338, -1.0602751, 47.05942, -2.0024986, 8.147055, 12.191883, 24.411453, 36.557976, 3.1933334, 15.211557, 27.450264, 4.369151, 16.51309, 28.747967, 25.835588, 38.080456, 49.839466, 5.0431323, 17.109766, 29.344666, 3.7324355, 15.625951, 27.863724, 14.788312, 26.997766, 39.14155, 50.167393, 0.6115045, 11.627468, 38.371136, 50.184742, -0.18822576, 40.210888, 51.426765, 1.1114894, 2.3119466, 14.465197, 26.708216, 44.89777, -3.7813892, 6.0446873, 40.954586, 52.04037, 1.8825198, 0.7452352, 12.257259, 24.502657, 23.600082, 35.840378, 47.115067, 17.514046, 29.725267, 41.818066, 23.20651, 35.44162, 47.290134, 49.747196, -0.84833646, 11.007309, 27.006685, 39.25238, 50.666092, 26.545198, 38.790974, 50.10906, 47.85191, -2.9290233, 9.031464, 18.751759, 30.989588, 42.95307, 11.507673, 23.706797, 35.863495, 19.218437, 31.454058, 43.4289, 47.917458, -2.4616377, 8.938041, 25.936255, 38.182613, 49.586445, 26.717117, 38.96431, 50.600647, 48.8945, -1.0658575, 10.116671, 22.568872, 34.81338, 46.95632, 15.8650675, 28.085987, 40.28638, 24.177841, 36.42144, 48.452793, 49.87101, 0.21095851, 11.493118, 39.508453, 51.338093, 0.7219548, 39.60756, 51.4263, 0.6206102, 0.7970486, 11.6558895, 23.883177, 38.301495, 50.43038, -0.19825946, 28.112432, 40.358147, 51.42901, 39.440845, 51.448524, 0.38124472, 6.279855, 18.265308, 30.484823, 54.291786, 4.8028617, 16.823866, -1.4211069, 9.776278, 22.026066, 16.434929, 28.581022, 40.831024, -1.9546176, 9.221784, 21.47132, 51.701633, 1.4642013, 13.562497, 2.773505, 14.605895, 26.84566, 37.371582, 49.231434, 0.40590185, 22.191816, 34.43288, 46.482773, 24.713388, 36.959087, 48.829594, 51.633167, 2.2705584, 12.563682, 25.286972, 37.530518, 49.28608, 23.652287, 35.890232, 47.86867, 39.08142, 50.66262, 0.9038426, 10.138343, 22.23992, 34.468964, 3.3019812, 14.507753, 26.754637, 5.5802608, 17.58042, 29.817095, 23.123423, 35.361607, 47.13166, 8.669081, 20.766827, 32.98567, 7.173106, 19.259935, 31.48774, 20.811441, 33.04805, 45.097153, -0.8262033, 6.978162, 15.364602, 36.454544, -2.2110515, 6.469207, 39.774853, 49.471405, 1.8769019, 48.60147, -1.0006547, 10.6659775, 16.734964, 28.957579, 41.03324, 5.95846, 18.068554, 30.29786, 6.6728773, 18.879095, 31.090267, 28.424568, 40.67457, 50.704655, 5.9358444, 18.155745, 30.368938, 5.0980363, 17.205458, 29.434286, 13.379114, 25.594833, 37.675564, 48.47468, -1.9743658, 9.379716, 38.529827, 50.293163, 0.058628567, 39.315907, 51.124176, 0.333609, 4.52556, 16.390074, 28.627554, 39.58981, 51.27539, 0.651504, 39.695156, 51.453773, 0.9643888, 51.23574, 1.1411332, 12.848531, 21.56532, 33.80069, 45.5814, 12.505999, 24.702808, 36.887257, 19.082327, 31.315796, 43.429714, 41.46302, 52.40129, 2.2296739, 21.27097, 33.51826, 45.576263, 20.885872, 33.127037, 45.23706, 39.480923, 50.822178, 0.55324936, 10.888951, 23.044605, 35.24298, 4.3873644, 16.013285, 28.248384, 9.351199, 21.437555, 33.646152, 36.50805, 47.983047, -1.2358801, 15.135221, 27.342237, 39.492645, 14.808005, 27.02637, 39.157036, 35.609592, 47.23444, -2.2225463, 7.3695345, 19.535234, 31.74627, 0.9462989, 12.9335375, 25.170021, 8.782827, 20.975014, 33.17305, 36.956184, 48.789436, -1.3304181, 18.944153, 31.182812, 43.300735, 20.071169, 32.312386, 44.45654, 39.385834, 51.228825, 1.456459, 14.878889, 27.104239, 39.332756, 8.91054, 21.052055, 33.2923, 18.039164, 30.268602, 42.40898, 50.915806, 1.610532, 11.894035, 28.59764, 40.843082, 51.765778, 38.07875, 50.054947, 0.027386317, 51.978867, 1.9505401, 13.470686, 28.459522, 40.706924, 51.82273, 26.512058, 38.755764, 50.38808, 38.547977, 50.62455, -0.2737628, 5.297928, 17.269884, 29.497843, 54.486965, 4.5613704, 16.63419, -1.1119634, 10.321632, 22.571348, 17.56862, 29.747854, 41.997856, -1.5736369, 10.146248, 22.395985, 50.984062, 2.238888, 14.310292, 4.7028627, 16.772036, 29.001986, 38.754147, 50.60844, 0.17402333, 25.567816, 37.811214, 49.468403, 28.083738, 40.330578, 51.391632, 51.40348, 1.1076628, 12.61093, 38.95165, 50.79578, 1.0925117, 28.19278, 40.43597, 51.513416, 50.15117, -0.23737034, 10.999909, 18.343937, 30.55725, 42.685818, 8.416412, 20.515053, 32.742065, 14.628486, 26.83651, 39.025288, 37.05735, 48.29595, -1.410897, 18.91352, 31.139233, 43.188408, 18.118797, 30.345453, 42.411194, 37.044273, 48.66569, -1.0587764, 8.587551, 20.349846, 32.1927, 0.58251697, 7.1724524, 13.911954, 5.868391, 14.727693, 23.799425, 15.377391, 27.575825, 39.691483, 48.555256, -1.2828197, 9.775438, 37.6194, 49.584198, -0.885481, 38.18388, 50.310402, -0.88520926, 2.0389447, 14.222763, 26.459454, 37.653587, 49.713387, -1.5248728, 37.0698, 48.991936, -1.7919282, 49.704735, -0.9096393, 10.602262, 16.063593, 28.283287, 40.30971, 9.681591, 21.760847, 33.982754, 11.904444, 24.092876, 36.28553, 38.828995, 50.654583, -0.022007473, 14.168783, 26.37831, 38.547832, 13.112896, 25.295815, 37.493324, 24.8361, 37.077602, 48.587154, 4.504607, 16.218197, 28.45743, 50.11753, 0.9190268, 12.120242, 1.3626953, 13.1186075, 25.362677, 21.162945, 33.40681, 45.48868, 2.5964928, 14.699905, 26.94028, 2.3703308, 14.434827, 26.676308, 19.663727, 31.893661, 44.04347, 50.416107, 0.7627594, 12.539118, 49.988827, -0.14478923, 10.89334, 50.90048, 0.28338587, 12.295402, 17.909773, 30.123724, 42.257587, 3.7703183, 15.442492, 27.677715, 3.5291398, 15.300437, 27.53616, 18.605223, 30.833904, 42.87581, -0.61345494, 10.696177, 22.939638, 48.163414, -1.7564791, 9.690624, 0.13041018, 11.943437, 24.186172, 21.728535, 33.968555, 45.933556, 9.35303, 21.523096, 33.751297, 10.885719, 23.079844, 35.31136, 25.280184, 37.52433, 49.57368, 7.3609295, 19.481897, 31.727232, 3.9459195, 15.743635, 27.98894, 11.634908, 23.800283, 36.021446, 38.473747, 49.903908, -0.08104969, 25.646217, 37.88944, 49.695816, 27.228338, 39.474136, 51.06466, 51.790993, 1.2421635, 12.681675, 26.259855, 38.506176, 50.175034, 24.632784, 36.8748, 48.796474, 37.290016, 49.36205, -1.242612, 4.4286885, 16.388285, 28.614763, 54.333652, 4.2935147, 16.397402, -0.89628834, 10.785716, 23.035334, 18.71307, 30.918703, 43.16871, -0.807172, 11.211283, 23.461124, -0.7146093, 11.025831, 23.274591, 7.471543, 19.63315, 31.844683, 40.034275, 51.54165, 0.93832684, 27.937603, 40.18283, 50.83092, 39.226326, 51.10585, 0.395783, 4.367357, 14.609853, 26.830153, 40.07847, 51.104088, 1.1144494, 39.17541, 50.38764, 0.20599325, 52.116245, 1.4651512, 13.387427, 24.59399, 36.83143, 48.493908, 16.935751, 29.153027, 41.254753, 22.916548, 35.15712, 46.96567, 47.701862, -2.56498, 9.224999, 35.409267, 47.0651, -1.9401118, 26.182962, 38.427586, 49.078983, 47.53758, -2.9368548, 8.971826, 21.037113, 33.273674, 45.23904, 13.8921385, 25.918997, 37.93451, 26.418987, 38.665123, 50.033844, 42.919304, -2.4373224, 7.3880057, 11.4185505, 23.622488, 35.779755, 3.229526, 15.149879, 27.17294, 4.602503, 16.77542, 28.944393, 27.89993, 40.149925, 50.899143, 6.026885, 18.191702, 30.370136, 5.6443143, 17.645754, 29.777319, 17.213835, 29.433254, 41.48043, 50.64574, -0.18400224, 11.747354, 39.34621, 49.591915, 0.23520963, 49.471447, -1.1567553, 10.386951, 11.103653, 23.200235, 35.392136, 50.836678, 0.31681246, 12.007624, 50.999733, 0.64848316, 12.226508, 7.113019, 18.955477, 31.078392, 39.932262, 51.262028, 1.2887076, 24.142336, 36.38166, 47.862816, 40.12977, 51.689926, 1.5038829, 2.7371817, 14.495416, 26.502707, 45.207726, -3.604922, 6.5710917, 45.56838, -2.7310414, 6.9682603, 2.3423932, 14.013229, 25.997252, 38.325993, 49.829945, -0.06566019, 22.513592, 34.748463, 46.32694, 36.391438, 47.51009, -1.5688596, 4.5616283, 16.200066, 28.227425, 49.534756, -0.9761631, 10.606281, 49.250328, -0.8596605, 10.569378, 6.43229, 18.39828, 30.531754, 38.949745, 49.979885, -0.20809762, 37.37956, 49.18901, -1.3377284, 48.440002, -1.0891321, 10.0300665, 12.540138, 24.720015, 36.891384, 2.0319955, 13.481069, 25.409592, 3.8068712, 15.436001, 27.450558, 17.359873, 29.580082, 41.70332, 2.2012358, 13.552426, 25.516363, 51.140938, 1.4822656, 13.350232, 5.8284025, 17.735455, 29.869848, 37.45924, 49.201332, 0.2763787, 22.034966, 34.271515, 46.365154, 24.53221, 36.777206, 48.816216, 50.4001, 0.43598497, 11.394328, 24.15913, 36.404625, 48.360275, 22.547895, 34.788353, 46.837975, 36.255936, 48.302067, -1.8278337, 3.7955513, 15.64442, 27.787678, 54.080727, 4.0934134, 16.216639, -0.11983597, 11.423993, 23.492737, 19.540586, 31.757946, 44.00772, 0.21286742, 12.24324, 24.366146, 0.5753535, 12.313608, 24.359386, 10.418836, 22.597078, 34.795444, 49.592037, -0.18875863, 10.648979, 39.644386, 51.334297, 0.9383485, 40.596554, 51.57223, 1.3675573, 5.08241, 16.644726, 28.734732, 51.64624, 1.0339351, 12.571796, 51.086548, 0.39130035, 11.979061, 5.307379, 16.21504, 28.14075, 37.67836, 48.892742, -0.7966337, 23.514359, 35.7521, 47.409954, 36.743088, 48.22978, -1.8782784, 1.2597286, 12.863082, 24.781605, 46.53899, -3.6561267, 7.8082376, 47.093716, -3.1382844, 8.35606, 1.8332534, 13.309219, 25.053934, 36.908768, 47.4824, -0.67715555, 25.444708, 37.687725, 49.366375, 0.25330088, 4.248539, 8.362391, 9.091138, 20.860697, 32.632923, 39.142918, 50.58709, 0.099321954, 27.838367, 40.08691, 50.687557, 37.81626, 49.98786, -0.8021148, 1.0556303, 10.999024, 20.99247, 37.880123, 49.962154, -1.0787547, 37.603905, 49.5779, -1.1544313, 49.739082, 0.5372161, 12.053685, 19.895533, 32.120564, 44.149597, 15.462884, 27.534788, 39.672108, 18.304203, 30.516598, 42.68371, 47.158543, -1.5413147, 9.663282, 22.11629, 34.355057, 46.42429, 22.18529, 34.424576, 46.451225, 41.776005, 51.91396, 3.0388453, 15.26133, 27.414398, 39.57018, 7.4154816, 18.712393, 30.228228, 15.166693, 27.31264, 39.462227, 41.35172, 51.99598, 2.3675592, 21.653002, 33.896088, 46.00575, 21.723104, 33.968273, 46.06118, 41.09945, 51.462185, 2.0742316, 17.539846, 29.73582, 41.885777, 9.707896, 21.528843, 33.472843, 18.911507, 31.120094, 43.21158, 48.163933, -1.2028146, 10.360185, 27.974228, 40.218773, 51.46015, 37.113007, 48.706985, 0.4512251, 49.66122, 0.13884525, 11.680243, 24.953852, 37.197754, 48.29139, 21.459723, 33.69346, 45.56286, 37.239075, 48.921024, -1.108425, 3.4357255, 13.622817, 24.156935, 49.742462, 0.8660289, 12.196386, 50.88103, 1.4686604, 13.068121, 8.5896435, 20.614521, 32.716793, 50.901745, 1.3650186, 12.945033, 49.110065, 1.1321731, 11.920524, 1.6662935, 10.269651, 19.55021, 24.47509, 36.719086, 48.52041, 18.407557, 30.619698, 42.79728, 21.507952, 33.75197, 45.90429, 41.6957, 52.835026, 3.1885014, 22.133596, 34.379444, 46.478504, 20.43395, 32.67037, 44.77306, 35.654972, 47.744358, -1.9752765, 3.0710146, 14.048878, 25.319649, 53.586468, 3.8861923, 15.942211, 0.31565464, 10.627279, 21.360844, 20.533964, 32.76088, 45.009674, 1.2639555, 12.683032, 24.1429, 1.6222738, 12.332795, 23.217, 13.553106, 25.738537, 37.91235, 49.36651, -0.18990293, 11.218532, 40.586914, 51.535446, 1.3817185, 49.648693, 0.06728617, 11.296439, 9.4028015, 21.234709, 33.257515, 52.529827, 2.1146424, 14.081311, 52.708607, 2.1383615, 14.17613, 9.724878, 21.37412, 33.323532, 47.85132, -1.1170864, 10.099872, 37.116325, 48.273804, -1.5201501, 45.8713, -2.7541335, 8.478405, 10.269885, 22.28787, 34.312065, -1.3092006, 7.4175797, 16.694855, -0.33403707, 8.484664, 17.85503, 12.115858, 24.256432, 36.378483, 45.085964, -2.188768, 9.171114, 36.15183, -2.5156763, 6.4642706, 20.948982, 33.18818, 45.17232, 39.584263, 51.347157, 1.4066337, 6.232047, 17.519096, 28.802502, 0.6635806, 7.782645, 14.92376, 2.7233572, 12.695414, 22.657816, 27.30038, 39.550156, 51.098095, 5.8429704, 17.262875, 28.684038, 5.6959925, 16.457832, 27.295235, 20.506222, 32.730377, 44.77175, 0.38116893, 3.8787355, 8.289087, 45.650654, -1.0270703, 9.943532, 50.198154, 0.27290082, 12.242397, 18.861311, 31.049332, 43.240444, 2.1717968, 8.790394, 15.85236, 2.1891975, 8.890187, 15.967142, 18.550556, 30.72948, 42.89831, 50.614674, 1.6249297, 13.153999, 42.879444, 0.32388178, 9.607136, 50.841335, 1.6753052, 13.328754, 20.090965, 32.30511, 44.463028, 3.0208387, 12.1908655, 21.500053, 3.1779125, 13.026652, 22.984694, 21.99398, 34.235657, 46.350887, 1.4439651, 8.307272, 15.428807, 48.550163, 1.2794317, 12.560066, 3.526147, 11.705171, 20.14485, 28.273514, 40.51942, 52.03135, 16.887508, 29.021755, 41.09606, 18.532362, 30.733307, 42.796413, 38.726944, 50.446083, 0.20758152, 17.240326, 29.3927, 41.44312, 12.730137, 24.329256, 35.96543, 20.873955, 33.105164, 44.951443, 49.717, 1.0557895, 12.409775, 40.884586, 52.386803, 1.6630214, 42.670086, 53.943275, 3.2642295, 2.4565873, 10.630194, 19.242168, 42.69643, 53.683964, 3.28186, 41.224903, 52.60455, 2.155433, 50.08194, 1.460178, 12.873481, 21.13119, 33.366417, 45.426285, 14.364972, 26.108088, 37.862324, 18.714327, 30.915524, 43.084194, 41.594353, 53.360798, 3.3438163, 20.08122, 32.318356, 44.45914, 18.408615, 30.606762, 42.71933, 25.934149, 38.177914, 48.934586, 2.2915277, 11.3618145, 20.691881, 52.531303, 3.6714838, 15.523531, 0.52343976, 8.904016, 17.592226, 21.486729, 33.718025, 45.96616, 2.3839438, 13.098859, 23.86524, 2.581162, 12.595926, 22.730427, 16.26087, 28.454794, 40.6103, 50.861797, 0.6711141, 12.494053, 45.312157, -0.85843533, 9.606012, 51.04469, 0.756417, 12.552208, 14.327104, 26.404617, 38.507927, 2.594041, 9.506689, 17.05203, 2.5868123, 9.717108, 17.459486, 16.27499, 28.368425, 40.45691, 50.256443, 0.41607463, 12.324924, 43.75597, -2.1151223, 8.515494, -0.6816665, 4.3224087, 9.900747, 20.662909, 32.886078, 44.888123, 4.701423, 15.671647, 26.68271, 5.798744, 17.22917, 28.699604, 25.336365, 37.577744, 49.584873, 2.0778778, 10.60795, 19.25006, 0.2076352, 4.163758, 8.295942]), (3, -1, 0.0, 0.0, BorderTypes::Reflect101, &[-7.0, 5.25, 17.5, 2.2499998, 14.5, 26.749998, 30.04148, 42.29148, 54.541477, 12.284529, 24.534529, 36.784527, 12.96547, 25.21547, 37.46547, 32.247, 44.496998, 56.747, 6.0403886, 18.290388, 30.540386, -1.75, 10.5, 22.75, 8.910733, 21.160732, 33.410732, 38.25, 50.5, -1.25, 22.0, 34.25, 46.5, 24.25, 36.5, 48.75, 45.0, -6.75, 5.5, 20.25, 32.5, 44.75, 14.0, 26.25, 38.5, 26.25, 38.5, 50.75, -7.0, 5.25, 17.5, 42.25, 54.5, 2.75, 46.08822, -5.661785, 6.5882154, 4.25, 16.5, 28.75, 45.00231, -6.7476883, 5.5023117, 40.25, 52.5, 0.75, 54.0, 2.25, 14.5, 22.25, 34.5, 46.75, 9.0, 21.25, 33.5, 14.25, 26.5, 38.75, 38.0, 50.25, -1.5, 16.25, 28.5, 40.75, 13.04148, 25.29148, 37.541477, 28.25, 40.5, 52.75, -2.0, 10.25, 22.5, 50.25, -1.5, 10.75, -7.0, 5.25, 17.5, 18.25, 30.5, 42.75, -2.0000012, 10.25, 22.5, -3.749999, 8.500002, 20.750002, 13.0, 25.25, 37.5, 48.25, -3.5, 8.75, 38.000813, 50.250813, -1.4991862, 46.25, -5.5, 6.75, 9.0, 21.25, 33.5, 54.171486, 2.4214878, 14.671488, 54.078514, 2.3285122, 14.578511, 8.25, 20.5, 32.75, 45.001503, -6.748499, 5.5015016, 36.25, 48.5, -3.25, 45.9985, -5.7515016, 6.4984984, 10.236702, 22.486702, 34.736702, -6.9993286, 5.250671, 17.500671, -5.6074076, 6.642593, 18.892591, 14.001338, 26.251337, 38.501335, 52.25, 0.50000006, 12.75, 45.0, -6.75, 5.5, 56.25, 4.5, 16.75, 22.0, 34.25, 46.5, 6.25, 18.5, 30.75, 9.0, 21.25, 33.5, 30.25, 42.5, 54.75, 6.0, 18.25, 30.5, 0.25, 12.5, 24.75, 13.0, 25.25, 37.5, 44.25, 56.5, 4.75, 30.0, 42.25, 54.5, 34.25, 46.499996, -5.2499995, -7.0, 5.25, 17.5, 34.25, 46.499996, -5.2499995, 30.0, 42.25, 54.5, 44.24189, 56.49189, 4.7418914, 12.999999, 25.249998, 37.499996, 0.25, 12.5, 24.75, 20.749998, 33.0, 45.249996, 30.73311, 42.983112, 55.233112, -4.75, 7.5, 19.75, 42.250034, 54.500034, 2.7500322, 43.74997, 55.99997, 4.249968, -0.25132272, 11.998676, 24.248676, 38.26863, 50.518627, -1.2313704, 31.25, 43.499996, 55.749996, 42.797592, 55.047596, 3.2975934, 8.79913, 21.04913, 33.29913, -6.7499995, 5.5, 17.749998, -3.7499998, 8.499999, 20.749998, 17.749998, 29.999998, 42.249996, -6.25, 5.9999995, 18.25, 52.25, 0.5, 12.749999, 1.2499999, 13.499999, 25.75, 32.75, 44.999996, -6.7499995, 18.749998, 30.999998, 43.25, 23.27202, 35.52202, 47.77202, 46.200592, -5.5494065, 6.700594, 23.779064, 36.029064, 48.279064, 19.75, 32.0, 44.249996, 34.25, 46.499996, -5.2499995, 3.2499998, 15.499999, 27.749998, 54.749996, 2.9999998, 15.25, -3.2499998, 8.999999, 21.25, 21.25, 33.5, 45.749996, 0.25, 12.5, 24.749998, -2.2499804, 10.000019, 22.25002, 13.731148, 25.981148, 38.231148, 48.249996, -3.5, 8.75, 37.25, 49.499996, -2.2499998, 44.75, -7.0, 5.2499995, 6.7499995, 19.0, 31.25, 51.244095, -0.5059008, 11.744099, 50.255898, -1.4940991, 10.7559, 3.7499998, 16.0, 28.25, 39.73137, 51.981365, 0.23136996, 30.253588, 42.50359, 54.75359, 39.26828, 51.51828, -0.23172024, 2.75, 14.999999, 27.25, 48.823906, -2.9260957, 9.323905, 49.176094, -2.5739045, 9.676096, 4.2499995, 16.5, 28.749998, 41.75, 53.999996, 2.2499998, 33.75, 45.999996, -5.7499995, 44.25, 56.5, 4.7499995, 9.25, 21.500002, 33.750004, 56.66666, 4.916665, 17.166664, -5.249018, 7.000982, 19.250982, 15.250001, 27.5, 39.75, 54.25, 2.4999998, 14.749999, 47.75, -4.0, 8.25, -4.2499995, 8.0, 20.249998, 26.249998, 38.499996, 50.75, 11.249999, 23.5, 35.75, 14.750012, 27.000011, 39.25001, 36.749996, 48.999996, -2.75, 13.250007, 25.500008, 37.750008, 8.25, 20.5, 32.75, 21.749998, 33.999996, 46.25, 53.75, 2.0, 14.249999, 40.25, 52.499996, 0.74999994, 45.250008, -6.499993, 5.750007, 4.75, 16.999998, 29.249998, 46.749992, -5.000007, 7.2499924, 43.25359, 55.50359, 3.7535877, -5.7499995, 6.4999995, 18.749998, 27.75, 40.0, 52.250004, 15.749999, 28.0, 40.25, 48.5, -3.25, 9.0, -4.75, 7.5, 19.75, 24.47867, 36.728672, 48.978676, 8.25, 20.5, 32.75, 10.5, 22.75, 35.0, 31.25, 43.499996, 55.75, 6.4999995, 18.749998, 30.999998, 0.25, 12.5, 24.75, 12.500406, 24.750406, 37.000404, 43.196655, 55.44665, 3.696653, 28.5, 40.75, 53.0, 32.248497, 44.498497, 56.7485, 54.5, 2.75, 15.0, 31.251501, 43.5015, 55.751503, 26.5, 38.75, 51.0, 40.25, 52.5, 0.75, 8.5, 20.75, 33.0, -4.75, 7.5, 19.75, 0.50000066, 12.750001, 25.0, 24.19321, 36.44321, 48.69321, 2.4456658, 14.695665, 26.945665, -0.75, 11.5, 23.75, 14.5, 26.75, 39.0, 48.25, -3.5, 8.75, 36.5, 48.75, -3.0, 43.25, 55.5, 3.75, 4.5, 16.75, 29.0, 48.25, -3.5000012, 8.75, 46.500004, -5.249999, 7.0000014, -0.7500221, 11.499978, 23.749977, 34.5, 46.75, -5.0, 24.25, 36.5, 48.75, 32.5, 44.75, -7.0, -4.75, 7.5, 19.75, 40.421486, 52.671486, 0.92148775, 40.32851, 52.57851, 0.8285122, -5.5, 6.75, 19.0, 31.24743, 43.49743, 55.74743, 22.554333, 34.804333, 47.05433, 32.248497, 44.498497, 56.7485, -3.5, 8.75, 21.0, 43.25067, 55.500675, 3.75067, 44.499332, 56.749332, 4.9993305, 0.25, 12.5, 24.75, 38.5, 50.75, -1.0, 31.25, 43.5, 55.75, 42.499996, 54.749996, 2.9999998, 8.250001, 20.500002, 32.75, 56.488792, 4.738789, 16.98879, -4.75, 7.5, 19.75, 16.5, 28.749998, 40.999996, 56.25, 4.5, 16.75, 50.5, -1.25, 11.0, -0.75, 11.5, 23.75, 30.5, 42.75, 55.0, 16.249977, 28.499977, 40.749977, 20.51885, 32.76885, 45.01885, 43.25, 55.5, 3.75, 20.5, 32.75, 44.999996, 16.25, 28.5, 40.75, 30.5, 42.75, 55.0, -0.75, 11.5, 23.75, 50.5, -1.25, 11.0, 56.25, 4.5, 16.75, 16.5, 28.75, 41.0, -4.75, 7.5, 19.75, 56.5, 4.75, 17.0, 8.25, 20.5, 32.75, 42.5, 54.749996, 2.9999998, 31.25, 43.5, 55.75, 12.25, 24.5, 36.75, 23.76885, 36.01885, 48.26885, 53.749977, 1.9999778, 14.249977, 38.25, 50.5, -1.25, 41.25, 53.5, 1.75, -1.25, 11.0, 23.25, 38.75, 50.999996, -0.74999994, 33.25, 45.5, -6.25, 46.25, -5.5, 6.75, 13.749594, 25.999592, 38.24959, -0.25, 12.0, 24.25, 4.2710447, 16.521044, 28.771044, 27.25, 39.5, 51.75, 4.7289553, 16.978956, 29.228954, 0.75, 13.0, 25.25, 15.25, 27.5, 39.75, 48.25, -3.5, 8.75, 35.75, 48.0, -3.75, 41.75, 54.0, 2.25, 2.3043334, 14.554332, 26.804333, 45.25, -6.5, 5.75, 42.75, 55.0, 3.25, -5.25, 7.0, 19.25, 29.25, 41.5, 53.75, 18.25, 30.5, 42.75, 25.75, 38.0, 50.25, 51.75, -1.4812986e-24, 12.25, 32.243305, 44.49331, 56.74331, 31.256695, 43.506695, 55.756695, 48.75, -3.0, 9.25, 20.728956, 32.978954, 45.228954, 11.25, 23.5, 35.75, 20.271046, 32.521046, 44.771046, 47.75, -4.0, 8.25, 29.83226, 42.082256, 54.332256, 30.167736, 42.417736, 54.667736, 49.25, -2.5, 9.75, 22.695665, 34.945667, 47.195663, 14.696653, 26.946653, 39.196655, 25.25, 37.5, 49.75, 54.25, 2.5, 14.75, 37.75, 50.0, -1.75, 39.75, 52.0, 0.24999999, -3.75, 8.5, 20.75, 35.25, 47.5, -4.25, 28.75, 41.0, 53.25, 40.749996, 52.999996, 1.2499999, 7.25, 19.5, 31.75, 56.250004, 4.5, 16.750002, -4.250006, 7.9999948, 20.249996, 17.749998, 29.999998, 42.25, -5.7499914, 6.5000076, 18.750008, 53.25, 1.5, 13.75, 2.75, 15.0, 27.25, 34.75, 47.0, -4.75, 21.228672, 33.478672, 45.728672, 26.250006, 38.500004, 50.750008, 49.75, -2.0, 10.25, 27.749994, 39.999996, 52.249996, 24.25, 36.5, 48.75, 39.25, 51.5, -0.25, 8.75, 21.0, 33.25, -3.25, 9.0, 21.25, 3.25, 15.5, 27.75, 28.25, 40.5, 52.75, 7.75, 20.0, 32.25, 5.75, 18.0, 30.25, 22.25, 34.5, 46.75, -6.7499995, 5.5, 17.749998, 46.75, -5.0, 7.25, 40.0, 52.25, 0.5, 52.25002, 0.5000195, 12.750019, 19.0, 31.25, 43.5, 4.25, 16.5, 28.75, 7.9984984, 20.248499, 32.4985, 30.25, 42.5, 54.75, 7.00138, 19.251379, 31.50138, 2.25, 14.5, 26.75, 16.0, 28.25, 40.5, 48.25002, -3.4999778, 8.750021, 35.0, 47.25, -4.5, 40.25, 52.5, 0.75, 7.8596304e-36, 12.25, 24.5, 42.25, 54.5, 2.75, 39.0, 51.25, -0.5, 54.25, 2.5, 14.75, 24.0, 36.25, 48.5, 12.25, 24.5, 36.75, 19.0, 31.25, 43.5, 44.25, 56.5, 4.75, 24.0, 36.25, 48.5, 22.250002, 34.500004, 46.750004, 39.0, 51.25, -0.5, 10.25, 22.5, 34.75, 0.0, 12.25, 24.5, 8.25, 20.5, 32.75, 35.0, 47.25, -4.5, 16.171488, 28.421488, 40.671486, 16.078512, 28.32851, 40.57851, 34.25, 46.5, -5.25, 7.0015016, 19.251503, 31.501501, -1.75, 10.5, 22.75, 7.9984984, 20.248499, 32.4985, 36.25, 48.5, -3.25, 19.000671, 31.250671, 43.50067, 20.24933, 32.499332, 44.74933, 40.0, 52.25, 0.5, 14.303348, 26.553347, 38.80335, 6.9995933, 19.249594, 31.499594, 18.25, 30.5, 42.75, 48.0, -3.75, 8.5, 32.25, 44.5, 56.75, 35.0, 47.25, -4.5, 56.25, 4.5, 16.75, 32.0, 44.25, 56.5, 26.25, 38.5, 50.75, 39.0, 51.249996, -0.5, 6.25, 18.500002, 30.750002, 56.000004, 4.2500005, 16.5, -3.7499998, 8.499999, 20.75, 18.999998, 31.249996, 43.499996, -3.7500193, 8.499981, 20.74998, 56.0, 4.25, 16.5, 6.25, 18.5, 30.75, 39.0, 51.25, -0.5, 26.250002, 38.500004, 50.750004, 31.978672, 44.228672, 56.478672, 56.25, 4.5, 16.75, 35.0, 47.25, -4.5, 32.25, 44.5, 56.75, 48.0, -3.75, 8.5, 18.245928, 30.495926, 42.745926, 7.000001, 19.25, 31.500002, 14.25, 26.5, 38.75, 40.0, 52.25, 0.5, 20.24933, 32.499332, 44.74933, 19.000671, 31.250671, 43.50067, 36.25, 48.5, -3.25, 8.0, 20.249998, 32.499996, -1.75, 10.5, 22.75, 3.75, 16.0, 28.25, 16.75, 29.0, 41.249996, 48.25, -3.5, 8.75, 34.25, 46.5, -5.25, 38.771046, 51.021046, -0.7289554, -2.25, 10.0, 22.25, 39.23059, 51.48059, -0.26941064, 35.25, 47.5, -4.25, 49.749973, -2.000022, 10.249977, 18.77133, 31.021332, 43.271328, 6.25, 18.5, 30.75, 12.25, 24.5, 36.75, 36.75, 49.0, -2.75, 15.75, 28.0, 40.25, 13.25, 25.5, 37.75, 29.25, 41.5, 53.75, -0.25, 12.0, 24.25, 52.75, 1.0, 13.25, -3.75, 8.5, 20.75, 22.250002, 34.500004, 46.750004, 2.7433062, 14.993306, 27.243307, 1.7566942, 14.006695, 26.256695, 19.25, 31.5, 43.75, 55.228954, 3.4789553, 15.728956, 45.75, -6.0, 6.25, 54.77104, 3.0210445, 15.271044, 18.25, 30.5, 42.75, 0.33257782, 12.582578, 24.832577, 0.6677393, 12.917738, 25.167738, 19.75, 32.0, 44.25, -6.75, 5.5, 17.75, 49.25, -2.5000007, 9.749999, -4.25, 8.0, 20.25, 24.75, 37.0, 49.25, 8.25, 20.5, 32.75, 10.25, 22.5, 34.75, 30.75, 43.0, 55.25, 5.7504063, 18.000406, 30.250406, -0.75, 11.5, 23.75, 11.25, 23.5, 35.75, 41.75, 54.0, 2.25, 26.749592, 38.99959, 51.24959, 30.24999, 42.49999, 54.74999, 52.25, 0.5, 12.75, 28.75001, 41.000008, 53.25001, 23.750002, 36.000004, 48.25, 37.249996, 49.499996, -2.25, 5.25, 17.5, 29.75, 55.750004, 4.0, 16.25, -3.2499943, 9.000007, 21.250008, 20.25, 32.499996, 44.749996, -1.7713374, 10.4786625, 22.728662, -5.2499776, 7.000022, 19.250021, 9.75, 22.0, 34.25, 43.25, 55.5, 3.75, 31.27133, 43.52133, 55.771336, 37.749977, 49.999973, -1.750022, -1.25, 11.0, 23.25, 42.25, 54.5, 2.75, 40.25, 52.5, 0.75, 56.75, 5.0, 17.25, 27.695665, 39.945663, 52.19566, 17.254068, 29.50407, 41.754066, 25.25, 37.5, 49.75, 51.75, 0.0, 12.25, 32.75, 45.0, -6.75, 32.25, 44.5, 56.75, 50.25, -1.5, 10.75, 22.75, 35.0, 47.249996, 13.75, 26.0, 38.25, 31.5, 43.75, 56.0, 45.249996, -6.4999995, 5.7499995, 13.5, 25.75, 38.0, 0.25, 12.5, 24.75, 5.5, 17.75, 30.0, 29.25, 41.5, 53.75, 7.4999995, 19.75, 32.0, 4.25, 16.5, 28.75, 19.478672, 31.728672, 43.978672, 53.250004, 1.5, 13.75, 41.5, 53.75, 2.0, 48.25, -3.5, 8.75, 9.5, 21.75, 34.0, 53.25, 1.499999, 13.749999, 51.500004, -0.24999891, 12.000001, 4.25, 16.5, 28.75, 39.5, 51.75, -4.1266746e-09, 29.25, 41.5, 53.75, 37.5, 49.75, -2.0, 0.25, 12.5, 24.75, 45.42149, -6.328512, 5.921488, 45.328514, -6.4214873, 5.8285117, -0.5, 11.75, 24.0, 36.251503, 48.5015, -3.2484987, 27.5, 39.75, 52.0, 37.248497, 49.498497, -2.2515016, 1.4995936, 13.749594, 25.999592, 48.30392, -3.4460802, 8.80392, 49.499332, -2.2506697, 9.9993305, 5.25, 17.5, 29.75, 43.5, 55.75, 4.0, 36.245926, 48.495926, -3.2540705, 47.500004, -4.2499995, 8.000001, 13.25, 25.5, 37.75, -2.5, 9.75, 22.0, 0.25, 12.5, 24.75, 21.5, 33.75, 46.0, -2.75, 9.5, 21.75, 55.5, 3.75, 16.0, 4.25, 16.5, 28.75, 35.5, 47.75, -4.0, 21.196651, 33.446655, 45.69665, 25.500359, 37.75036, 50.00036, 48.25, -3.5, 8.75, 25.5, 37.75, 50.0, 21.254068, 33.504066, 45.754066, 35.5, 47.75, -4.0, 4.25, 16.500002, 28.750002, 55.500004, 3.7500002, 16.0, -2.75, 9.5, 21.75, 21.499998, 33.749996, 45.999996, 0.25, 12.5, 24.75, -2.4786706, 9.771331, 22.021332, 13.25, 25.5, 37.75, 47.5, -4.25, 8.0, 36.250023, 48.50002, -3.2499776, 43.5, 55.75, 4.0, 5.25, 17.5, 29.75, 49.499332, -2.2506697, 9.9993305, 48.25067, -3.4993303, 8.75067, 1.5, 13.75, 26.0, 37.301933, 49.551933, -2.198066, 27.554333, 39.804333, 52.054333, 36.251522, 48.501526, -3.2484765, -0.5, 11.75, 24.0, 45.328514, -6.4214873, 5.8285117, 45.42149, -6.328512, 5.921488, 0.25, 12.5, 24.75, 37.499996, 49.749996, -2.0, 29.25, 41.5, 53.75, -4.75, 7.4999995, 19.75, 9.749999, 22.0, 34.25, 42.749996, 54.999996, 3.2499998, 30.249998, 42.5, 54.749996, 36.249996, 48.5, -3.2499998, -3.248677, 9.001323, 21.251322, 39.73137, 51.98137, 0.23137052, 37.25, 49.499996, -2.2499998, 53.25, 1.4999999, 13.75, 23.731148, 35.981148, 48.231148, 12.749999, 25.0, 37.25, 20.249641, 32.49964, 44.749645, 46.25, -5.5, 6.7499995, 26.744099, 38.9941, 51.244095, 25.7559, 38.005898, 50.255898, 43.25, 55.499996, 3.7499998, 15.23137, 27.481369, 39.73137, 5.7499995, 17.999998, 30.249998, 14.768629, 27.01863, 39.268627, 42.249996, 54.5, 2.75, 24.323904, 36.573906, 48.823906, 24.661562, 36.911564, 49.16156, 43.749996, 56.0, 4.2499995, 17.25, 29.499998, 41.75, 9.249999, 21.499998, 33.75, 19.75, 32.0, 44.249996, 48.702408, -3.0475934, 9.202407, 32.20087, 44.450874, 56.700874, 34.25, 46.499996, -5.2499995, 54.749996, 2.9999998, 15.25, 29.75, 41.999996, 54.249996, 23.20087, 35.45087, 47.70087, 35.253586, 47.50359, -4.2464128, 1.75, 14.0, 26.249998, 50.75, -1.0, 11.249999, 54.249992, 2.4999928, 14.749992, 12.249999, 24.499998, 36.749996, 52.750004, 1.0000072, 13.250007, 47.75, -4.0, 8.25, -2.75, 9.5, 21.749998, 29.249998, 41.499996, 53.75, 15.799131, 28.049131, 40.29913, 20.7976, 33.0476, 45.2976, 44.249996, 56.5, 4.75, 22.246405, 34.496407, 46.746407, 18.79913, 31.04913, 43.29913, 33.750004, 46.0, -5.749999, 3.25, 15.5, 27.75, 55.26049, 3.510487, 15.760488, -2.2509823, 9.999017, 22.249018, 22.75, 35.0, 47.25, 2.2688508, 14.518851, 26.76885, 0.25, 12.5, 24.750002, 16.75, 29.0, 41.249996, 51.749996, -1.8197213e-13, 12.249999, 41.249996, 53.499996, 1.75, 49.25, -2.4999998, 9.749999, 11.75, 23.999998, 36.249996, 56.676098, 4.926096, 17.176096, 56.323906, 4.5739045, 16.823906, 10.25, 22.499998, 34.749996, 46.76897, -4.981031, 7.2689695, 37.702393, 49.95239, -1.7976103, 47.24999, -4.500013, 7.7499866, 11.249999, 23.5, 35.75, -6.2440987, 6.0059004, 18.2559, -5.255901, 6.994099, 19.244099, 14.249999, 26.5, 38.75, 52.250004, 0.5, 12.75, 44.75, -7.0, 5.2499995, 23.0, 35.25, 47.5, 38.249996, 50.499996, -1.2499999, 8.000002, 20.250002, 32.500004, -3.75, 8.5, 20.75, 3.0, 15.25, 27.5, 28.252998, 40.503, 52.753, 7.95961, 20.20961, 32.45961, 6.2500014, 18.500002, 30.750002, 23.04148, 35.29148, 47.54148, -5.75, 6.5, 18.75, 48.0, -3.75, 8.5, 56.25, 4.5, 16.75, 19.000814, 31.250813, 43.500813, 0.1714878, 12.421488, 24.671488, 0.0785122, 12.328511, 24.57851, 18.25, 30.5, 42.75, 55.001503, 3.2515016, 15.501501, 46.25, -5.5, 6.75, 55.998497, 4.2484984, 16.498499, 20.25, 32.5, 44.75, 3.00067, 15.25067, 27.500671, 4.2493305, 16.49933, 28.749332, 24.04148, 36.29148, 48.54148, -1.75, 10.5, 22.75, 55.0, 3.25, 15.5, 2.25, 14.5, 26.75, 32.089268, 44.339268, 56.589268, 16.25, 28.5, 40.75, 19.0, 31.25, 43.5, 40.25, 52.5, 0.75, 16.0, 28.25, 40.5, 10.25, 22.5, 34.75, 23.089268, 35.339268, 47.589268, 54.25, 2.5, 14.75, 40.0, 52.25, 0.5, 44.249996, 56.5, 4.75, 3.0, 15.25, 27.5, 44.249996, 56.5, 4.75, 40.0, 52.25, 0.5, 54.25, 2.5, 14.75, 23.0, 35.25, 47.5, 10.25, 22.5, 34.75, 15.910733, 28.160734, 40.410732, 40.25, 52.5, 0.75, 18.910732, 31.16073, 43.410732, 16.25, 28.5, 40.75, 32.0, 44.25, 56.5, 2.2632992, 14.513299, 26.7633, 55.13619, 3.3861861, 15.636187, -1.893127, 10.356873, 22.606874, 23.99866, 36.24866, 48.498657, 4.2493305, 16.499332, 28.749332, 2.9591744, 15.209173, 27.459173, 20.25, 32.5, 44.75, 55.998497, 4.2484984, 16.498499, 46.25, -5.5, 6.75, 55.001503, 3.2515016, 15.501501, 18.25, 30.5, 42.75, 0.0785122, 12.328511, 24.57851, 0.1714878, 12.421488, 24.671488, 19.0, 31.25, 43.5, 56.25, 4.5, 16.75, 47.957775, -3.7922213, 8.457778, -5.75, 6.5, 18.75, 23.0, 35.25, 47.5, 6.2500014, 18.500002, 30.750002, 7.999999, 20.25, 32.5, 28.25, 40.5, 52.75, 2.9999998, 15.25, 27.499998, -3.75, 8.5, 20.75]), (3, 1, 40.0, 3.0, BorderTypes::Reflect101, &[0.31341708, 12.563417, 24.813416, 3.043147, 15.293149, 27.54315, 22.230703, 34.480705, 46.730705, 16.821342, 29.07134, 38.202408, 16.85878, 29.108778, 38.298065, 23.857233, 36.10723, 48.357235, 6.3715243, 18.621523, 27.588968, 4.6518054, 16.901808, 29.151808, 7.7532887, 20.003288, 26.761871, 32.522438, 44.772438, 8.244079, 21.479752, 33.72975, 42.374043, 20.83565, 32.318165, 44.56817, 41.89482, -2.039711, 10.21029, 14.924695, 26.165354, 38.41535, 21.149218, 29.671038, 41.921036, 17.62264, 29.87264, 42.122643, -2.6860971, 9.563903, 17.111105, 39.3784, 41.437828, 8.473532, 41.601013, 7.3822603, 9.158951, 15.445155, 10.488044, 22.738045, 40.77165, 5.871277, 7.938114, 39.49962, 37.041477, 8.322986, 48.45397, 15.206945, 11.333903, 14.037755, 24.84166, 37.09166, 17.465178, 24.262335, 36.512337, 8.249659, 20.499659, 30.772316, 32.23731, 44.48731, 11.884894, 10.915879, 23.165876, 33.342754, 11.669341, 23.919338, 36.169342, 18.72641, 30.976408, 43.22641, 14.351933, 7.873919, 20.12392, 36.07665, 9.586332, 10.344227, 11.774843, 4.57197, 16.82197, 9.185641, 21.43564, 33.685642, 6.56409, 10.583604, 22.833603, 6.324038, 10.501008, 22.751007, 6.731732, 17.600931, 29.850931, 43.804195, 16.03623, 6.8782225, 38.18701, 37.3605, 12.672933, 42.031742, 15.464781, 5.3319325, 8.002889, 16.17413, 28.42413, 50.34189, 0.46922252, 12.719223, 50.50038, 0.65621704, 12.906217, 8.439643, 16.747974, 28.997972, 41.69498, 16.54985, 4.816974, 35.82091, 41.022617, -3.6790946, 43.160408, 18.39613, 6.1110578, 8.291277, 19.281092, 31.531092, 7.4289527, 8.074813, 20.324814, -4.302309, 7.9476905, 20.19769, 13.705912, 24.464725, 36.714725, 50.896404, 0.4444965, 12.694496, 49.26345, -2.486547, 9.7634535, 39.225582, 2.63891, 14.888909, 22.69222, 33.775898, 46.025898, 10.763969, 23.013968, 35.263966, 12.322838, 24.572838, 36.822838, 26.226154, 38.476154, 36.855534, 9.065008, 21.315008, 33.56501, 6.494292, 18.744293, 30.994291, 15.342168, 27.592167, 38.724392, 43.989563, 41.751255, 12.573394, 33.762897, 46.012897, 31.952961, 35.154682, 34.162136, 5.816717, 0.48147947, 12.73148, 23.35969, 35.302677, 35.040462, 6.110932, 34.119213, 46.369213, 33.32895, 39.88879, 52.138786, 12.259775, 16.445091, 28.69509, 39.61907, 9.803187, 22.053188, 34.30319, 25.563469, 36.79747, 49.04747, 24.409184, 36.659184, 48.909184, -0.016844304, 12.233156, 23.377102, 40.832943, 53.08294, 5.2639976, 40.904415, 53.154415, 5.4573216, 4.7710633, 17.021063, 25.9694, 33.663124, 45.913124, 10.310971, 31.097952, 43.347954, 40.06182, 37.551506, 49.801506, 13.30955, 7.239339, 19.48934, 25.70425, -1.2449266, 11.005074, 23.255074, -0.89817613, 11.351824, 23.601826, 13.647769, 21.379272, 33.629272, 7.260176, 10.852725, 23.102724, 36.163467, 4.8697166, 17.119715, 11.75022, 17.222197, 25.4017, 27.402119, 39.65212, 3.1113563, 20.183552, 32.433548, 38.404438, 19.721308, 30.209438, 42.45944, 41.24659, -0.6767945, 11.573205, 20.1407, 30.778746, 43.028748, 20.469868, 32.719864, 38.67278, 31.584326, 39.023014, 5.7408433, 15.910454, 18.072214, 28.150171, 37.714912, 9.584808, 17.222633, 10.146514, 15.1227665, 26.632082, 13.673971, 25.923971, 34.23176, 6.3165364, 15.631526, 27.881523, 5.601542, 15.0303135, 27.280313, 11.709483, 22.425737, 34.67574, 39.596745, 9.483863, 8.764764, 39.20616, 31.964844, 5.4550967, 35.77051, 7.364998, 5.580894, 9.816045, 17.373512, 29.623512, 44.4155, 4.41757, 12.230728, 43.79679, 4.3061576, 12.006514, 6.3997307, 15.780632, 27.025919, 37.75474, 42.60267, 14.409672, 29.62955, 41.879547, 39.288597, 37.33753, 41.809216, 14.325199, 5.1323395, 14.785255, 26.13104, 48.36107, 3.233151, 11.220003, 48.54531, 3.3970506, 11.271471, 6.4022074, 16.273506, 27.704847, 38.398495, 45.698883, -0.2883561, 37.950462, 50.200462, 2.6141655, 40.810925, 47.69267, 2.2800555, 11.69739, 21.33244, 32.656075, 42.061584, 5.922342, 18.172342, 0.8792073, 8.595649, 20.845648, 14.376072, 25.060362, 37.31036, 51.9906, 1.5844868, 13.834487, 47.066296, -2.0957618, 10.154238, 7.234914, 9.116752, 21.366755, 23.388002, 35.638004, 47.888004, 13.818235, 26.068235, 38.318233, 14.445688, 26.695686, 37.337296, 36.778873, 49.028877, 8.242807, 12.58975, 24.839748, 35.552822, 11.242995, 23.492996, 35.742996, 19.858282, 31.027714, 43.277714, 44.15779, 15.053694, 14.085001, 42.032085, 34.385006, 8.905063, 45.73691, 7.8640857, 8.826932, 7.770348, 15.337693, 27.587692, 37.85434, 10.7295, 8.028842, 43.210995, 39.888138, 10.535495, 0.82915354, 13.079153, 23.99351, 21.510473, 33.760475, 42.253616, 20.446085, 32.696083, 44.946083, 33.782166, 1.5600256, 13.810026, 6.16537, 10.728434, 22.978434, 17.902077, 28.426125, 40.676125, 13.393922, 25.64392, 35.147476, 13.578923, 25.828924, 35.143463, 22.623932, 34.87393, 47.123928, 7.5749764, 19.824978, 28.87259, 6.6464224, 18.896423, 29.906853, 11.348135, 21.497612, 29.607697, 37.74606, 49.996063, 13.038413, 29.306055, 41.556057, 49.78269, 29.066357, 40.427197, 52.677197, 50.215446, 7.7250533, 19.975054, 27.544819, 38.845585, 51.095585, 28.00835, 39.215897, 47.330017, 34.904037, 47.154034, 10.582298, 8.150276, 17.445736, 24.821642, 2.0350382, 14.28504, 25.791681, 3.1930392, 15.443039, 26.874048, 15.646319, 26.84187, 39.09187, 7.347843, 17.129961, 29.379961, 5.686209, 17.936209, 29.586163, 9.6009865, 19.938875, 28.759872, 41.41559, 6.234813, 11.017232, 39.86653, 44.278038, 3.6622064, 38.25853, 50.50853, 4.322076, 15.665572, 19.353006, 30.281385, 42.494846, -1.9492517, 10.300748, 41.55655, -2.2656317, 9.984367, 11.161784, 14.269539, 24.995169, 32.32024, 38.461285, 8.002993, 23.07389, 35.32389, 32.194454, 30.567766, 36.39082, 6.8386173, 5.0343137, 11.839353, 22.000422, 39.95026, 47.60539, 5.6771674, 39.917843, 47.432507, 5.7610607, 3.8424115, 10.327522, 21.862583, 26.701176, 38.95118, 46.924473, 25.862137, 38.112137, 50.362137, 27.777971, 40.027973, 47.75494, 5.5009046, 11.573351, 23.198261, 42.12888, 49.97733, 3.059907, 42.72679, 50.474266, 3.733308, 1.1053873, 13.355388, 24.259169, 37.592487, 49.842487, 2.88591, 31.839733, 44.08973, 41.30749, 41.397247, 53.64725, 6.2049036, 10.8103285, 20.351387, 31.63337, 50.15779, 5.575507, 17.825506, 1.1599576, 8.973965, 21.223963, 15.773826, 26.381058, 38.631054, 48.19338, 3.1133766, 15.363377, 49.79167, 0.5279305, 12.777929, 2.4058943, 11.494174, 23.744171, 25.93448, 38.18448, 45.23288, 18.974834, 31.224836, 43.47484, 20.022673, 32.27267, 42.970394, 39.53118, 46.01209, 5.2232227, 20.010546, 32.260548, 42.918827, 19.099201, 31.349201, 43.5992, 24.748552, 36.99855, 44.686623, 11.55996, 13.997291, 26.247292, 44.734917, 6.273947, 13.9236355, 47.511547, 1.4241735, 13.674172, 15.608128, 25.84051, 38.09051, 10.936525, 12.238398, 24.488398, 38.384865, 12.029009, 18.621492, 11.710152, 20.299156, 31.240932, 37.903362, 50.153362, 15.376433, 29.300144, 40.91353, 41.83771, 20.182644, 30.64578, 41.108913, 19.609573, 28.729284, 40.979286, 48.35946, 10.830639, 16.54705, 38.90181, 47.263577, 2.5666857, 37.687603, 49.937603, 2.3515537, 3.7707317, 16.020733, 25.003414, 34.034473, 46.28447, -1.0520431, 34.808506, 42.58821, -1.4858911, 40.79855, 4.183241, 9.185427, 12.640115, 20.570515, 30.533298, 5.9050164, 18.155018, 29.322517, 6.6065154, 18.856514, 29.92592, 19.646847, 30.309042, 42.55904, 7.5329065, 19.782906, 30.981163, 7.0179667, 19.267967, 30.634113, 14.882356, 22.129396, 31.45064, 42.32031, 6.231585, 11.137836, 37.507637, 45.18084, 1.5513415, 36.91083, 49.16083, 2.2878501, 10.867007, 18.60405, 28.04782, 38.684372, 7.126921, 8.971828, 40.219154, 41.48107, 7.469118, 1.4742011, 13.724202, 23.994421, 22.192343, 33.729202, 45.9792, 21.210426, 33.460426, 43.245476, 21.507717, 32.765385, 41.800312, 44.62833, 7.9148703, 14.128257, 29.166147, 40.300213, 52.550217, 28.856525, 40.106907, 52.356903, 41.01293, 5.436992, 11.092005, 16.108679, 27.283636, 35.83385, 15.00375, 27.25375, 39.50375, 15.815269, 27.061209, 35.478832, 39.280502, 5.169458, 10.033534, 28.076134, 39.835968, 48.334564, 28.334455, 40.06655, 48.48374, 40.22944, 7.2389746, 11.486921, 21.172607, 32.70485, 44.95485, 18.083254, 30.333252, 42.583252, 23.477648, 34.891735, 47.14174, 45.090134, 4.052981, 12.701995, 40.15885, 49.862587, 4.9230304, 38.951817, 51.201813, -0.11045683, 5.1421576, 10.866906, 21.363749, 35.08019, 47.33019, 8.060407, 29.735455, 41.98546, 47.15349, 39.616257, 51.866257, 4.3572497, 9.926946, 19.371807, 30.610683, 49.98885, 5.365229, 17.615227, 1.4376299, 9.350103, 21.600103, 14.732209, 26.98221, 39.232212, 7.4516225, 8.437241, 20.68724, 47.04621, 2.4415505, 14.691551, 5.7280755, 14.9156065, 26.042418, 34.417603, 46.6676, 6.4750605, 22.928965, 35.178967, 44.98404, 25.239218, 36.940605, 49.190605, 51.085976, 7.2480507, 13.397308, 25.348194, 36.98576, 45.038162, 25.687662, 37.93766, 47.814713, 36.812588, 41.61245, 12.692289, 6.912587, 19.162588, 30.23547, 5.52018, 14.537226, 26.787224, 8.41551, 16.988995, 29.238995, 21.273237, 33.52324, 41.299286, 8.933419, 21.18342, 33.433422, 13.563675, 22.787378, 35.03738, 15.25833, 27.50833, 35.67558, 4.4046445, 10.671822, 22.305904, 30.225124, -0.6721541, 11.577847, 40.2772, 38.634605, 5.704406, 46.69744, 10.429276, 15.219778, 17.700682, 23.671072, 35.921074, 9.931782, 22.181782, 31.728317, 10.317723, 22.567722, 31.790886, 21.567856, 33.817856, 46.067856, 8.812958, 21.062958, 30.224314, 8.233109, 20.483109, 30.063656, 14.560492, 20.82262, 33.07262, 42.782078, 6.0888743, 11.166465, 36.480503, 44.32687, 0.22198905, 35.662163, 47.912163, 0.62029815, 5.837085, 18.087084, 25.121473, 38.59659, 50.846584, 3.4139512, 39.770298, 48.089252, 3.5945575, 48.50739, 11.321371, 17.001804, 18.909159, 28.451973, 40.701973, 19.311243, 29.470638, 39.63003, 16.026066, 28.276064, 35.67004, 38.63743, 50.88743, 14.0367985, 22.01529, 33.528217, 42.954937, 22.185411, 34.435413, 40.817997, 33.629242, 45.879242, 9.555126, 12.9921, 22.075626, 32.472023, 8.63665, 18.42541, 30.67541, 11.623048, 20.670332, 30.973722, 32.1911, 38.923412, 6.4190006, 16.87144, 29.12144, 38.979244, 16.762552, 29.012552, 38.860832, 31.513828, 37.719612, 6.1377807, 5.3823996, 17.632399, 28.358387, 7.229604, 16.534466, 28.784466, 6.2879176, 18.537918, 29.38982, 33.62951, 39.104916, 8.831161, 19.948051, 32.198055, 42.20445, 20.511738, 32.761738, 43.065937, 37.361347, 42.24022, 12.81675, 13.100402, 25.3504, 36.178886, 10.279923, 22.529922, 34.779926, 16.44002, 27.806992, 40.05699, 49.11786, 5.45206, 11.5779705, 31.095505, 42.839226, 42.896835, 36.895866, 46.5816, 9.243439, 47.45078, 5.7176814, 15.200387, 29.897337, 41.458904, 48.867855, 28.024784, 40.274784, 50.04293, 37.837597, 50.087597, 2.5161865, 9.047272, 18.393734, 29.588024, 49.81013, 5.1500993, 17.400099, 1.713348, 9.725115, 21.975115, 15.980569, 28.230568, 40.480568, 1.7460668, 9.7324505, 21.982452, 41.296616, 4.657216, 16.907217, 9.101729, 18.391665, 29.565403, 37.80756, 50.05756, 2.5941133, 28.06967, 40.31967, 50.02504, 29.324257, 40.867317, 48.650707, 47.110992, 5.1060996, 14.47759, 37.536114, 47.1187, 9.748811, 30.507812, 42.228706, 42.3645, 49.703674, 5.7838626, 12.267452, 16.337145, 27.65393, 39.90393, 10.440229, 22.690231, 34.94023, 13.030176, 25.280178, 36.021828, 37.292828, 42.8113, 12.305587, 18.537325, 30.787327, 37.168327, 20.010612, 32.26061, 42.118958, 33.565277, 39.658993, 8.342922, 6.157515, 18.407515, 29.152927, 7.3803606, 16.885769, 29.135769, 12.256967, 24.506968, 35.630917, 15.329125, 21.732433, 33.982433, 42.79986, 5.8279576, 11.122453, 35.466915, 43.494267, -0.8406273, 34.4871, 46.7371, -0.70610213, 2.7706363, 15.020636, 24.011904, 35.216488, 47.46649, -0.03490434, 36.28308, 44.425587, -0.048766054, 44.35613, 7.1690598, 12.601906, 17.27848, 23.834564, 36.084564, 12.521866, 24.771866, 34.337986, 12.817027, 22.991365, 30.637016, 30.977036, 43.227036, 5.8847733, 17.790009, 27.886787, 35.072243, 18.982622, 29.311434, 39.640244, 21.77779, 32.76379, 45.01379, 11.231973, 16.325478, 27.139189, 36.65457, 5.4317136, 17.681713, 9.347779, 13.857984, 24.90811, 14.883404, 27.133404, 36.053127, 8.528951, 18.404501, 30.654503, 8.443534, 18.316252, 30.566254, 14.628052, 24.60166, 33.270466, 47.123425, 4.460488, 13.230571, 48.847397, 0.41913053, 12.669132, 46.54598, 4.319434, 12.88158, 13.528214, 23.568987, 31.878532, 7.398165, 16.83649, 29.08649, 7.622465, 16.952518, 29.202518, 12.452762, 24.702763, 32.820156, 5.104609, 11.016407, 22.724405, 31.738358, 5.2194505, 11.719157, 9.082946, 11.221126, 23.471125, 18.125736, 30.375736, 38.26876, 10.689408, 22.939407, 35.189407, 11.365734, 23.615734, 35.865734, 24.318213, 36.568214, 44.049255, 5.360319, 17.610317, 29.860321, 7.8856025, 16.632904, 28.882902, 9.511995, 21.761995, 32.898563, 38.262157, 44.73719, 4.2590337, 28.127914, 40.377914, 50.35359, 28.35617, 40.012676, 47.724762, 51.777905, 1.3538514, 13.603852, 27.769579, 39.48745, 51.73745, 25.387705, 37.637707, 47.502865, 36.061214, 48.31122, 0.68171555, 8.171344, 17.417213, 28.565416, 49.621574, 4.930112, 17.18011, 1.9882367, 10.100019, 22.350021, 17.232208, 29.48221, 41.732212, -1.2196039, 11.0303955, 23.280396, 2.4870262, 10.531835, 22.781834, 8.000445, 20.250444, 31.581821, 40.506634, 46.679913, 6.6272225, 31.17965, 43.42965, 40.81274, 38.238926, 50.488926, 11.001625, 7.9972024, 14.147898, 24.571915, 39.726986, 47.80591, 0.777596, 41.86453, 45.91144, 7.2856216, 47.276836, 6.130382, 14.598344, 23.47583, 34.656338, 42.67807, 20.745945, 32.99594, 45.245945, 21.147818, 32.489365, 40.821167, 42.748013, 11.239717, 11.792181, 33.92189, 36.147797, 10.109044, 28.549364, 39.534214, 42.971714, 42.410706, 7.0579987, 12.581302, 18.153006, 29.347654, 38.028908, 17.658335, 29.908335, 42.15833, 28.560951, 39.050518, 51.300514, 40.643196, -1.5074675, 10.742533, 12.365709, 20.428738, 30.399778, 6.503379, 18.75338, 29.834303, 7.0621986, 19.312199, 28.430538, 20.579056, 32.829056, 45.079052, 10.073206, 22.323206, 31.584658, 9.766427, 22.016426, 31.561405, 18.24618, 24.101326, 36.351326, 47.72806, 11.623452, 16.26042, 41.364452, 38.070724, 6.582548, 42.503834, 8.549769, 11.6541605, 18.603828, 18.673395, 27.528088, 48.6536, 3.2660713, 15.516072, 47.80464, 2.9939165, 15.2439165, 13.61605, 20.082548, 28.677786, 34.5461, 46.7961, 10.859146, 28.800808, 39.79226, 37.750538, 32.861, 45.111, 9.715896, 9.394237, 16.629005, 25.875315, 40.908127, -3.9242432, 8.325756, 40.70902, -3.9784212, 8.27158, 8.867685, 16.224703, 25.735254, 34.139004, 41.506714, 9.323737, 25.726948, 37.173107, 36.45729, 35.050526, 42.07074, 10.257377, 13.247501, 16.413065, 27.08804, 43.320763, -0.6930203, 11.556978, 43.293148, 1.8198677, 10.393248, 16.603664, 20.209423, 31.179874, 38.494698, 50.744698, 5.203579, 39.649246, 43.187225, 4.3240185, 38.52144, 8.924243, 7.994593, 11.367817, 22.248343, 34.498344, 5.5413194, 14.537009, 26.78701, 6.577159, 15.272555, 27.522552, 18.08019, 30.33019, 42.58019, 11.40207, 13.002364, 25.252363, 39.90136, 3.0586715, 15.308671, 7.5537276, 16.437466, 27.442102, 35.637074, 47.887074, 7.4682317, 22.788647, 35.038647, 44.922832, 24.65074, 36.387966, 48.63797, 48.878754, 5.3929815, 11.11607, 24.664486, 36.410015, 48.660015, 22.740747, 34.990746, 44.94858, 34.287064, 46.537064, -1.1461649, 7.2991853, 16.442284, 27.542871, 49.423122, 4.705264, 16.955265, 2.2633905, 10.4758, 22.7258, 18.487196, 30.737196, 42.987198, 1.0126972, 13.262697, 25.512695, -0.15534978, 12.094649, 24.344648, 11.661168, 22.755136, 35.00514, 47.069378, 7.414224, 9.227856, 39.85273, 48.74499, 4.8031855, 39.71275, 47.430866, 1.0027394, 7.3958406, 17.249115, 28.681372, 49.061363, 3.5765507, 11.77356, 48.375366, 3.0985456, 11.406568, 12.800853, 15.8989725, 26.866098, 35.208443, 40.306633, 11.656891, 26.505075, 38.755077, 35.980576, 34.28428, 39.78582, 10.660602, 10.994552, 14.341615, 25.29212, 39.026222, -1.4049392, 6.731847, 39.679993, -4.187785, 8.062215, 11.776812, 15.221475, 26.1323, 35.522472, 41.945034, 11.412865, 27.043663, 38.673332, 38.250496, 3.9903193, 16.24032, 28.490322, 8.713198, 18.512405, 26.43414, 37.45163, 49.701626, 13.071039, 29.993378, 42.243378, 38.955276, 31.832817, 44.082817, 8.724262, 1.7708213, 14.020823, 22.994917, 36.424072, 48.674072, 1.0406774, 37.700527, 46.164055, 1.3463284, 47.917362, 10.179997, 16.030527, 19.889723, 28.97705, 41.22705, 19.486418, 30.158745, 40.83107, 19.47049, 26.956678, 39.206676, 41.91299, -0.52435344, 11.725647, 25.367428, 35.768833, 48.01883, 25.828035, 37.050053, 45.91591, 37.64337, 49.89337, 12.905247, 15.361077, 24.911625, 32.27673, 13.665629, 23.920805, 36.170803, 15.192163, 24.563856, 31.726389, 36.715412, 48.965412, 12.242385, 23.179731, 34.69899, 43.80287, 23.143728, 34.703854, 43.987682, 38.27504, 50.525032, 14.032118, 13.447611, 25.69761, 32.889072, 17.871826, 27.659573, 39.909573, 14.91024, 25.905752, 34.78937, 42.319424, 1.533551, 13.783551, 28.653965, 39.49965, 42.83641, 35.242306, 38.17078, 10.665541, 46.415028, 13.330697, 14.724113, 25.756258, 37.15167, 45.84404, 23.839256, 36.089256, 41.219814, 32.940044, 38.680428, 8.590514, 13.823656, 16.644241, 27.338055, 44.882725, 5.6337123, 13.443338, 46.5573, 6.671436, 14.266665, 15.039182, 22.964918, 35.21492, 44.34311, 4.999862, 12.231693, 48.354206, 3.6968262, 11.927814, 8.945432, 11.368308, 23.618309, 24.237759, 36.48776, 43.886673, 18.630486, 30.880487, 43.130486, 20.11509, 32.36509, 43.137146, 41.294453, 47.359436, 6.793209, 21.954603, 34.2046, 44.893333, 20.085121, 32.335125, 42.381416, 32.66535, 44.915356, 4.955321, 6.430821, 15.468979, 26.520395, 49.214756, 4.475552, 16.725552, 2.539869, 10.853368, 23.103367, 19.745724, 31.995724, 44.245724, 3.2451622, 15.495162, 27.745161, 2.409442, 14.659442, 26.909443, 15.23725, 26.269253, 38.519253, 50.43852, 3.5563917, 12.278195, 41.2134, 38.62777, 1.7133999, 49.04634, 10.133814, 11.556809, 14.435426, 22.593554, 34.843555, 49.467297, 4.054703, 16.304705, 49.123123, 3.7534447, 16.003445, 13.144555, 21.030249, 33.28025, 47.296043, 8.094884, 9.847146, 39.68391, 32.158638, 6.574486, 37.992542, 9.43241, 7.889979, 9.585375, 20.272213, 32.522213, 1.2817559, 10.399888, 22.649887, 1.5933871, 10.708551, 22.958551, 12.856161, 23.171833, 35.42183, 44.06802, 2.6425807, 10.847735, 46.727432, -1.564411, 10.685589, 21.67372, 33.92372, 34.701466, 32.55642, 44.80642, 8.657113, 6.528715, 18.778713, 25.710882, 2.3931262, 14.643126, 26.893126, 3.7818701, 16.031872, 25.263468, 19.54913, 31.79913, 44.04913, 11.33889, 23.588892, 32.89564, 11.222673, 23.472673, 32.81374, 18.692707, 27.163654, 39.41366, 5.875152, 10.5395, 22.789501, 44.55118, 1.962375, 14.212375, 49.222637, 4.120951, 16.37095, 17.83564, 23.638565, 35.888565, 5.4521165, 17.702116, 29.952116, 5.5752716, 17.825272, 30.075272, 18.119076, 27.564478, 33.447365, 47.071945, 2.8802, 15.1301985, 48.780457, 1.1912471, 13.441247, 47.445156, 3.6961598, 15.94616, 19.905401, 29.608038, 34.64168, 9.776094, 22.026094, 34.276093, 10.224405, 22.474405, 34.724403, 20.512535, 32.762535, 36.93129, 11.966252, 18.099361, 30.349361, 36.088753, 7.915179, 20.16518, 14.426291, 21.617075, 33.867077, 26.280087, 36.93685, 49.186848, 23.693737, 35.943737, 48.193737, 20.564108, 32.814106, 34.90549, 40.19, 40.320454, 8.625802, 20.037493, 32.28749, 42.80032, 17.91621, 30.166212, 42.416214, 21.833832, 32.424038, 34.618507, 40.79504, 10.632191, 16.961584, 43.95079, 43.51178, 4.4507904, 43.533028, 46.149906, 4.8696103, 9.363643, 21.613642, 32.371872, 43.40721, 45.448555, 4.7349405, 43.61756, 42.14716, 4.1175585, 37.882065, 9.673612, 16.275827, 24.358923, 35.637714, 47.887714, 15.525408, 27.775408, 40.025406, 17.475521, 29.72552, 40.548347, 41.30321, 53.55321, 5.669568, 20.423899, 32.673897, 43.305412, 19.682877, 31.932878, 44.182877, 27.639074, 39.889072, 36.761673, 6.320309, 15.270288, 27.520288, 49.142094, 4.386642, 16.63664, 2.52607, 10.940979, 23.190979, 20.304407, 32.55441, 44.80441, 4.5693803, 16.81938, 29.06938, 3.7494721, 15.999472, 28.249472, 16.891045, 27.858446, 40.108444, 51.24345, 0.67427164, 12.924273, 50.22946, 7.8644953, 10.729458, 49.612213, -0.8761217, 11.373878, 13.4087105, 24.220802, 36.470802, 10.71688, 13.801588, 26.051588, 10.477454, 13.760029, 26.01003, 13.148512, 23.833195, 36.083195, 49.301754, -1.0580852, 11.191915, 45.335068, 7.7600646, 10.560067, 12.533738, 4.824886, 17.074886, 14.111843, 26.361841, 38.611843, 4.465565, 16.715567, 28.965567, 4.78705, 17.03705, 29.287052, 18.320019, 30.57002, 42.82002, 8.205462, 12.747802, 24.997803, 4.438247, 10.948235, 23.198233])];
}
/// Values from `scripts/opencv_ref/imgproc_deriv_precision.py` (OpenCV 4.10.0, IPP off).
mod ocv_deriv_precision {
    /// `laplacian_scale_delta`, 10x24 wide pattern, reflect-101.
    #[rustfmt::skip]
    pub const LAPLACIAN_F32_K7_S0_25_D3_5: [f32; 240] = [4475.5, 5499.5, 3631.5, -2300.5, -3516.5, 387.5, 2755.5, 1283.5, -2236.5, 387.5, 7107.5, 5379.5, 1091.5, 899.5, 195.5, 2051.5, 3139.5, -2428.5, -7484.5, -7420.5, -6332.5, -7336.5, -6964.5, -5556.5, 3259.5, 4803.5, 3847.5, -1404.5, -2556.5, 771.5, 2691.5, 1027.5, -2684.5, -380.5, 5763.5, 3203.5, -1660.5, -1148.5, -1020.5, 771.5, 4099.5, 2819.5, -892.5, -1916.5, -252.5, -64.5, -1596.5, -2228.5, 1231.5, 1895.5, 873.5, -1788.5, -1180.5, 1475.5, 2595.5, 643.5, -3356.5, -1724.5, 3491.5, 515.5, -3996.5, -1468.5, -220.5, -1148.5, 2019.5, 5827.5, 5155.5, 2947.5, 4067.5, 6205.5, 4607.5, 2583.5, -1852.5, -3324.5, -4828.5, -3196.5, 3.5, 2051.5, 2563.5, 515.5, -3580.5, -2556.5, 2563.5, 2051.5, -124.5, 2051.5, 1283.5, -3452.5, -3708.5, 3.5, 1027.5, -1276.5, -1916.5, 1059.5, 2563.5, 1987.5, -3324.5, -5628.5, -6268.5, -1916.5, 1539.5, 2435.5, 2563.5, 515.5, -3580.5, -3068.5, 2051.5, 4227.5, 3587.5, 2435.5, -636.5, -3708.5, -3836.5, -1916.5, -508.5, -1404.5, -1916.5, -60.5, -508.5, -2172.5, -444.5, -3196.5, -4124.5, 3.5, 2435.5, 2563.5, 2435.5, 3.5, -4476.5, -4476.5, 3.5, 2307.5, 1027.5, -2044.5, -2940.5, -252.5, 899.5, 771.5, 2947.5, 3715.5, 2691.5, 2531.5, -636.5, -3772.5, 2947.5, -380.5, -2492.5, 643.5, 2563.5, 2563.5, 2051.5, -1020.5, -5116.5, -4604.5, -1532.5, -1020.5, -2684.5, -4988.5, -3964.5, 515.5, 2051.5, 1411.5, 2691.5, 2307.5, -508.5, -1276.5, -1660.5, -2556.5, 3959.5, 1055.5, -1026.5, 1283.5, 2723.5, 2627.5, 1507.5, -1660.5, -2780.5, 195.5, 99.5, -3068.5, -2524.5, -188.5, 611.5, 131.5, -988.5, -1596.5, -1180.5, -636.5, -1500.5, -2326.5, -1272.5, -336.5, -372.5, -828.5, 95.5, 2435.5, 3203.5, 2819.5, 899.5, -2556.5, -892.5, 4355.5, 899.5, -6140.5, -3324.5, 4867.5, 8067.5, 3587.5, -3580.5, -6908.5, -4348.5, 1155.5, 2819.5, 871.5, 1347.5, 2683.5, -4404.5, -3060.5, 311.5, 3075.5, 3523.5, 2947.5, 579.5, -3324.5, -1084.5, 4739.5, 67.5, -8444.5, -5180.5, 5251.5, 10819.5, 6147.5, -4156.5, -9596.5, -5308.5, 2819.5, 4547.5, 1743.5, 2491.5, 4219.5];
    #[rustfmt::skip]
    pub const LAPLACIAN_U8_K7_S0_003_D127_5: [u8; 240] = [181, 193, 171, 100, 85, 132, 161, 143, 101, 132, 213, 192, 141, 138, 130, 152, 165, 98, 38, 38, 51, 39, 44, 61, 167, 185, 174, 111, 97, 137, 160, 140, 95, 123, 197, 166, 108, 114, 115, 137, 177, 161, 117, 104, 124, 127, 108, 101, 142, 150, 138, 106, 113, 145, 159, 135, 87, 107, 169, 134, 80, 110, 125, 114, 152, 197, 189, 163, 176, 202, 183, 158, 105, 88, 70, 89, 128, 152, 158, 134, 84, 97, 158, 152, 126, 152, 143, 86, 83, 128, 140, 112, 104, 140, 158, 151, 88, 60, 52, 104, 146, 157, 158, 134, 84, 91, 152, 178, 171, 157, 120, 83, 81, 104, 121, 111, 104, 127, 121, 101, 122, 89, 78, 128, 157, 158, 157, 128, 74, 74, 128, 155, 140, 103, 92, 124, 138, 137, 163, 172, 160, 158, 120, 82, 163, 123, 98, 135, 158, 158, 152, 115, 66, 72, 109, 115, 95, 68, 80, 134, 152, 144, 160, 155, 121, 112, 108, 97, 175, 140, 115, 143, 160, 159, 146, 108, 94, 130, 129, 91, 97, 125, 135, 129, 116, 108, 113, 120, 109, 100, 112, 123, 123, 118, 129, 157, 166, 161, 138, 97, 117, 180, 138, 54, 88, 186, 224, 171, 84, 45, 75, 141, 161, 138, 144, 160, 75, 91, 131, 164, 170, 163, 134, 88, 114, 184, 128, 26, 65, 190, 255, 201, 78, 12, 64, 161, 182, 148, 157, 178];
    #[rustfmt::skip]
    pub const LAPLACIAN_U8_K5_S0_001_D100_5: [u8; 240] = [102, 102, 101, 99, 99, 101, 101, 101, 100, 100, 104, 102, 100, 103, 101, 102, 102, 97, 96, 98, 98, 96, 97, 100, 100, 102, 103, 100, 99, 101, 101, 101, 99, 99, 104, 102, 99, 101, 99, 100, 103, 102, 100, 99, 101, 101, 100, 100, 100, 102, 102, 100, 100, 101, 101, 101, 99, 99, 103, 100, 97, 100, 101, 100, 102, 104, 104, 102, 103, 105, 103, 100, 101, 99, 98, 99, 101, 101, 101, 101, 99, 99, 102, 101, 100, 102, 103, 99, 98, 100, 100, 100, 98, 100, 102, 101, 100, 98, 98, 101, 101, 101, 101, 101, 99, 99, 102, 102, 102, 102, 100, 98, 99, 100, 100, 99, 99, 100, 100, 99, 102, 100, 99, 101, 101, 101, 101, 101, 99, 99, 101, 101, 101, 100, 100, 102, 102, 100, 102, 103, 103, 104, 101, 98, 102, 100, 99, 101, 101, 101, 101, 101, 98, 98, 100, 100, 100, 98, 98, 102, 102, 100, 102, 102, 99, 99, 100, 100, 104, 101, 100, 101, 101, 101, 101, 100, 99, 101, 101, 99, 100, 101, 100, 100, 100, 101, 100, 100, 100, 99, 100, 100, 101, 100, 100, 101, 101, 101, 101, 99, 100, 104, 102, 98, 100, 104, 104, 102, 99, 98, 98, 101, 103, 101, 101, 102, 98, 99, 101, 102, 101, 101, 101, 99, 99, 103, 100, 96, 98, 101, 104, 103, 99, 97, 99, 103, 101, 99, 101, 102];
    /// 12x24 saddle 2^14 * ((x - 12)^2 - (y - 6)^2), ksize 7, scale 1, delta 1.
    #[rustfmt::skip]
    pub const LAPLACIAN_F32_SADDLE_K7_D1: [f32; 288] = [-1.5099494e+08, -5.033165e+07, 1.006633e+08, 1.5099494e+08, 1.5099494e+08, 1.5099494e+08, 1.5099494e+08, 1.5099494e+08, 1.5099494e+08, 1.5099494e+08, 1.5099494e+08, 1.5099494e+08, 1.5099494e+08, 1.5099494e+08, 1.5099494e+08, 1.5099494e+08, 1.5099494e+08, 1.5099494e+08, 1.5099494e+08, 1.5099494e+08, 1.5099494e+08, 1.048576e+08, -3.3554432e+07, -1.2582912e+08, -2.013266e+08, -1.006633e+08, 5.033165e+07, 1.006633e+08, 1.006633e+08, 1.006633e+08, 1.006633e+08, 1.006633e+08, 1.006633e+08, 1.006633e+08, 1.006633e+08, 1.006633e+08, 1.006633e+08, 1.006633e+08, 1.006633e+08, 1.006633e+08, 1.006633e+08, 1.006633e+08, 1.006633e+08, 1.006633e+08, 1.006633e+08, 5.452595e+07, -8.388608e+07, -1.7616077e+08, -2.7682406e+08, -1.7616077e+08, -2.5165824e+07, 2.5165824e+07, 2.5165824e+07, 2.5165824e+07, 2.5165824e+07, 2.5165824e+07, 2.5165824e+07, 2.5165824e+07, 2.5165824e+07, 2.5165824e+07, 2.5165824e+07, 2.5165824e+07, 2.5165824e+07, 2.5165824e+07, 2.5165824e+07, 2.5165824e+07, 2.5165824e+07, 2.5165824e+07, 2.5165824e+07, -2.097152e+07, -1.5938355e+08, -2.5165824e+08, -3.019899e+08, -2.013266e+08, -5.033165e+07, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, -4.6137344e+07, -1.8454938e+08, -2.7682406e+08, -3.019899e+08, -2.013266e+08, -5.033165e+07, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, -4.6137344e+07, -1.8454938e+08, -2.7682406e+08, -3.019899e+08, -2.013266e+08, -5.033165e+07, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, -4.6137344e+07, -1.8454938e+08, -2.7682406e+08, -3.019899e+08, -2.013266e+08, -5.033165e+07, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, -4.6137344e+07, -1.8454938e+08, -2.7682406e+08, -3.019899e+08, -2.013266e+08, -5.033165e+07, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, -4.6137344e+07, -1.8454938e+08, -2.7682406e+08, -3.019899e+08, -2.013266e+08, -5.033165e+07, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, -4.6137344e+07, -1.8454938e+08, -2.7682406e+08, -2.8101837e+08, -1.8035507e+08, -2.9360128e+07, 2.097152e+07, 2.097152e+07, 2.097152e+07, 2.097152e+07, 2.097152e+07, 2.097152e+07, 2.097152e+07, 2.097152e+07, 2.097152e+07, 2.097152e+07, 2.097152e+07, 2.097152e+07, 2.097152e+07, 2.097152e+07, 2.097152e+07, 2.097152e+07, 2.097152e+07, 2.097152e+07, -2.5165824e+07, -1.6357786e+08, -2.5585254e+08, -2.181038e+08, -1.1744051e+08, 3.3554432e+07, 8.388608e+07, 8.388608e+07, 8.388608e+07, 8.388608e+07, 8.388608e+07, 8.388608e+07, 8.388608e+07, 8.388608e+07, 8.388608e+07, 8.388608e+07, 8.388608e+07, 8.388608e+07, 8.388608e+07, 8.388608e+07, 8.388608e+07, 8.388608e+07, 8.388608e+07, 8.388608e+07, 3.7748736e+07, -1.006633e+08, -1.9293798e+08, -1.7616077e+08, -7.549747e+07, 7.549747e+07, 1.2582912e+08, 1.2582912e+08, 1.2582912e+08, 1.2582912e+08, 1.2582912e+08, 1.2582912e+08, 1.2582912e+08, 1.2582912e+08, 1.2582912e+08, 1.2582912e+08, 1.2582912e+08, 1.2582912e+08, 1.2582912e+08, 1.2582912e+08, 1.2582912e+08, 1.2582912e+08, 1.2582912e+08, 1.2582912e+08, 7.969178e+07, -5.8720256e+07, -1.5099494e+08];
    #[rustfmt::skip]
    pub const LAPLACIAN_I16_K7_S0_003_D3_5: [i16; 240] = [5370, 6599, 4357, -2761, -4220, 464, 3306, 1540, -2684, 464, 8528, 6455, 1309, 1079, 234, 2461, 3767, -2915, -8982, -8905, -7600, -8804, -8358, -6668, 3911, 5764, 4616, -1686, -3068, 925, 3229, 1232, -3222, -457, 6916, 3844, -1993, -1379, -1225, 925, 4919, 3383, -1072, -2300, -304, -78, -1916, -2675, 1477, 2274, 1048, -2147, -1417, 1770, 3114, 772, -4028, -2070, 4189, 618, -4796, -1763, -265, -1379, 2423, 6992, 6186, 3536, 4880, 7446, 5528, 3100, -2224, -3990, -5795, -3836, 4, 2461, 3076, 618, -4297, -3068, 3076, 2461, -150, 2461, 1540, -4144, -4451, 4, 1232, -1532, -2300, 1271, 3076, 2384, -3990, -6755, -7523, -2300, 1847, 2922, 3076, 618, -4297, -3683, 2461, 5072, 4304, 2922, -764, -4451, -4604, -2300, -611, -1686, -2300, -73, -611, -2608, -534, -3836, -4950, 4, 2922, 3076, 2922, 4, -5372, -5372, 4, 2768, 1232, -2454, -3529, -304, 1079, 925, 3536, 4458, 3229, 3037, -764, -4528, 3536, -457, -2992, 772, 3076, 3076, 2461, -1225, -6140, -5526, -1840, -1225, -3222, -5987, -4758, 618, 2461, 1693, 3229, 2768, -611, -1532, -1993, -3068, 4751, 1266, -1232, 1540, 3268, 3152, 1808, -1993, -3337, 234, 119, -3683, -3030, -227, 733, 157, -1187, -1916, -1417, -764, -1801, -2792, -1528, -404, -448, -995, 114, 2922, 3844, 3383, 1079, -3068, -1072, 5226, 1079, -7369, -3990, 5840, 9680, 4304, -4297, -8291, -5219, 1386, 3383, 1045, 1616, 3220, -5286, -3673, 373, 3690, 4228, 3536, 695, -3990, -1302, 5687, 80, -10134, -6217, 6301, 12983, 7376, -4988, -11516, -6371, 3383, 5456, 2092, 2989, 5063];
    /// ksize 1 and 3 (OpenCV's filter2D path, dispatch off), 10x24 wide pattern, reflect-101:
    /// (ksize, scale, delta, output).
    #[rustfmt::skip]
    pub const LAPLACIAN_K1_K3_U8: [(i32, f64, f64, [u8; 240]); 6] = [
        (1, 0.3, 0.5, [89, 91, 0, 95, 96, 0, 100, 102, 104, 0, 0, 0, 0, 0, 115, 0, 195, 0, 0, 200, 0, 0, 0, 31, 24, 0, 176, 0, 0, 176, 0, 0, 0, 100, 100, 100, 23, 176, 0, 176, 0, 23, 23, 0, 23, 23, 0, 152, 0, 176, 0, 100, 100, 0, 100, 100, 100, 0, 0, 0, 0, 0, 23, 0, 100, 100, 100, 0, 100, 100, 23, 0, 105, 23, 0, 0, 0, 176, 0, 0, 0, 100, 100, 100, 0, 100, 100, 100, 0, 0, 0, 176, 0, 0, 176, 0, 0, 0, 100, 100, 100, 0, 100, 100, 100, 0, 0, 0, 176, 0, 0, 0, 23, 100, 23, 0, 23, 23, 0, 146, 108, 100, 0, 0, 0, 176, 0, 0, 0, 100, 100, 100, 0, 100, 100, 0, 176, 0, 176, 0, 100, 100, 23, 0, 0, 0, 100, 100, 100, 0, 100, 100, 100, 0, 0, 0, 176, 0, 0, 176, 0, 23, 0, 176, 0, 0, 176, 0, 112, 100, 0, 0, 0, 176, 0, 0, 0, 23, 100, 100, 0, 23, 23, 0, 100, 100, 100, 0, 23, 23, 0, 64, 37, 0, 100, 100, 100, 0, 100, 100, 23, 176, 0, 0, 100, 100, 100, 23, 0, 0, 0, 23, 100, 100, 0, 139, 0, 185, 0, 0, 0, 178, 0, 0, 0, 0, 92, 90, 0, 0, 0, 160, 4, 79, 0, 152, 0, 0, 147, 0]),
        (1, 0.7, 0.0, [207, 211, 0, 220, 224, 0, 232, 237, 241, 0, 0, 0, 0, 0, 255, 0, 255, 0, 0, 255, 0, 0, 0, 71, 56, 0, 255, 0, 0, 255, 0, 0, 0, 231, 231, 231, 52, 255, 0, 255, 0, 52, 52, 0, 52, 52, 0, 255, 0, 255, 0, 231, 231, 0, 231, 231, 231, 0, 0, 0, 0, 0, 52, 0, 231, 231, 231, 0, 231, 231, 52, 0, 244, 52, 0, 0, 0, 255, 0, 0, 0, 231, 231, 231, 0, 231, 231, 231, 0, 0, 0, 255, 0, 0, 255, 0, 0, 0, 231, 231, 231, 0, 231, 231, 231, 0, 0, 0, 255, 0, 0, 0, 52, 231, 52, 0, 52, 52, 0, 255, 252, 231, 0, 0, 0, 255, 0, 0, 0, 231, 231, 231, 0, 231, 231, 0, 255, 0, 255, 0, 231, 231, 52, 0, 0, 0, 231, 231, 231, 0, 231, 231, 231, 0, 0, 0, 255, 0, 0, 255, 0, 52, 0, 255, 0, 0, 255, 0, 255, 231, 0, 0, 0, 255, 0, 0, 0, 52, 231, 231, 0, 52, 52, 0, 231, 231, 231, 0, 52, 52, 0, 148, 85, 0, 231, 231, 231, 0, 231, 231, 52, 255, 0, 0, 231, 231, 231, 52, 0, 0, 0, 52, 231, 231, 0, 255, 0, 255, 0, 0, 0, 255, 0, 0, 0, 0, 213, 209, 0, 0, 0, 255, 8, 183, 0, 255, 0, 0, 255, 0]),
        (1, 1.0, 0.5, [255, 255, 0, 255, 255, 0, 255, 255, 255, 0, 0, 0, 0, 0, 255, 0, 255, 0, 0, 255, 0, 0, 0, 102, 80, 0, 255, 0, 0, 255, 0, 0, 0, 255, 255, 255, 74, 255, 0, 255, 0, 74, 74, 0, 74, 74, 0, 255, 0, 255, 0, 255, 255, 0, 255, 255, 255, 0, 0, 0, 0, 0, 74, 0, 255, 255, 255, 0, 255, 255, 74, 0, 255, 74, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 0, 255, 255, 255, 0, 0, 0, 255, 0, 0, 255, 0, 0, 0, 255, 255, 255, 0, 255, 255, 255, 0, 0, 0, 255, 0, 0, 0, 74, 255, 74, 0, 74, 74, 0, 255, 255, 255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 0, 255, 255, 0, 255, 0, 255, 0, 255, 255, 74, 0, 0, 0, 255, 255, 255, 0, 255, 255, 255, 0, 0, 0, 255, 0, 0, 255, 0, 74, 0, 255, 0, 0, 255, 0, 255, 255, 0, 0, 0, 255, 0, 0, 0, 74, 255, 255, 0, 74, 74, 0, 255, 255, 255, 0, 74, 74, 0, 212, 122, 0, 255, 255, 255, 0, 255, 255, 74, 255, 0, 0, 255, 255, 255, 74, 0, 0, 0, 74, 255, 255, 0, 255, 0, 255, 0, 0, 0, 255, 0, 0, 0, 0, 255, 255, 0, 0, 0, 255, 12, 255, 0, 255, 0, 0, 255, 0]),
        (3, 0.3, 0.5, [255, 56, 63, 70, 77, 84, 92, 255, 106, 0, 0, 0, 0, 142, 0, 156, 164, 0, 0, 185, 0, 0, 0, 116, 0, 0, 89, 0, 0, 89, 0, 0, 0, 89, 255, 255, 89, 255, 0, 89, 0, 0, 0, 0, 0, 89, 0, 255, 0, 243, 89, 243, 89, 89, 89, 255, 89, 0, 0, 0, 0, 0, 0, 0, 89, 255, 243, 89, 243, 243, 89, 0, 111, 89, 0, 0, 0, 89, 0, 0, 0, 89, 255, 243, 89, 243, 255, 89, 0, 0, 0, 89, 0, 0, 243, 0, 0, 0, 89, 255, 89, 89, 89, 255, 89, 0, 0, 0, 89, 0, 0, 0, 89, 89, 89, 0, 0, 0, 0, 0, 255, 89, 0, 0, 0, 89, 0, 0, 0, 89, 255, 89, 89, 89, 243, 89, 243, 0, 243, 89, 243, 243, 89, 0, 0, 0, 89, 255, 89, 89, 89, 255, 89, 0, 0, 0, 89, 0, 0, 89, 0, 0, 0, 89, 0, 0, 243, 0, 255, 89, 0, 0, 0, 89, 0, 0, 0, 89, 243, 89, 0, 0, 0, 0, 89, 255, 89, 0, 0, 0, 0, 0, 0, 0, 89, 255, 89, 89, 89, 255, 89, 255, 0, 0, 89, 255, 243, 89, 0, 0, 0, 89, 243, 243, 89, 248, 0, 123, 0, 0, 0, 94, 0, 0, 0, 65, 58, 51, 0, 0, 0, 255, 15, 255, 0, 255, 0, 0, 0, 0]),
        (3, 0.7, 0.0, [255, 129, 146, 162, 179, 196, 213, 255, 246, 0, 0, 0, 0, 255, 0, 255, 255, 0, 0, 255, 0, 0, 0, 255, 0, 0, 207, 0, 0, 207, 0, 0, 0, 207, 255, 255, 207, 255, 0, 207, 0, 0, 0, 0, 0, 207, 0, 255, 0, 255, 207, 255, 207, 207, 207, 255, 207, 0, 0, 0, 0, 0, 0, 0, 207, 255, 255, 207, 255, 255, 207, 0, 255, 207, 0, 0, 0, 207, 0, 0, 0, 207, 255, 255, 207, 255, 255, 207, 0, 0, 0, 207, 0, 0, 255, 0, 0, 0, 207, 255, 207, 207, 207, 255, 207, 0, 0, 0, 207, 0, 0, 0, 207, 207, 207, 0, 0, 0, 0, 0, 255, 207, 0, 0, 0, 207, 0, 0, 0, 207, 255, 207, 207, 207, 255, 207, 255, 0, 255, 207, 255, 255, 207, 0, 0, 0, 207, 255, 207, 207, 207, 255, 207, 0, 0, 0, 207, 0, 0, 207, 0, 0, 0, 207, 0, 0, 255, 0, 255, 207, 0, 0, 0, 207, 0, 0, 0, 207, 255, 207, 0, 0, 0, 0, 207, 255, 207, 0, 0, 0, 0, 0, 0, 0, 207, 255, 207, 207, 207, 255, 207, 255, 0, 0, 207, 255, 255, 207, 0, 0, 0, 207, 255, 255, 207, 255, 0, 255, 0, 0, 0, 218, 0, 0, 0, 151, 134, 118, 0, 0, 0, 255, 34, 255, 0, 255, 0, 0, 0, 0]),
        (3, 1.0, 0.5, [255, 184, 208, 232, 255, 255, 255, 255, 255, 0, 0, 0, 0, 255, 0, 255, 255, 0, 0, 255, 0, 0, 0, 255, 0, 0, 255, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255, 255, 0, 255, 0, 0, 0, 0, 0, 255, 0, 255, 0, 255, 255, 255, 255, 255, 255, 255, 255, 0, 0, 0, 0, 0, 0, 0, 255, 255, 255, 255, 255, 255, 255, 0, 255, 255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255, 255, 255, 255, 0, 0, 0, 255, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255, 255, 255, 255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 0, 0, 0, 0, 0, 255, 255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255, 255, 255, 255, 255, 0, 255, 255, 255, 255, 255, 0, 0, 0, 255, 255, 255, 255, 255, 255, 255, 0, 0, 0, 255, 0, 0, 255, 0, 0, 0, 255, 0, 0, 255, 0, 255, 255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 0, 0, 0, 0, 255, 255, 255, 0, 0, 0, 0, 0, 0, 0, 255, 255, 255, 255, 255, 255, 255, 255, 0, 0, 255, 255, 255, 255, 0, 0, 0, 255, 255, 255, 255, 255, 0, 255, 0, 0, 0, 255, 0, 0, 0, 216, 192, 168, 0, 0, 0, 255, 48, 255, 0, 255, 0, 0, 0, 0]),
    ];
    /// As above.
    #[rustfmt::skip]
    pub const LAPLACIAN_K1_K3_I16: [(i32, f64, f64, [i16; 240]); 6] = [
        (1, 0.3, 0.5, [8881, 9060, -13800, 9420, 9600, -13260, 9960, 10140, 10320, -12540, -4680, -4500, -12000, -4140, 11400, -11460, 19440, -11100, -10920, 19980, -10560, -2699, -10200, 3061, 2400, -13140, 17580, -13140, -13140, 17580, -13140, -5460, -13140, 9900, 9901, 9901, 2220, 17581, -20820, 17580, -13140, 2220, 2220, -13140, 2220, 2220, -5460, 15120, -20460, 17580, -5460, 9900, 9900, -13140, 9901, 9900, 9900, -13140, -5460, -5460, -13140, -5460, 2221, -13140, 9900, 9901, 9900, -5460, 9900, 9900, 2220, -15780, 10440, 2221, -13140, -5460, -13140, 17580, -13140, -5460, -13140, 9900, 9900, 9900, -5460, 9900, 9900, 9900, -13140, -5460, -13140, 17580, -13140, -13140, 17581, -8280, -4740, -13140, 9901, 9900, 9901, -13140, 9901, 9900, 9900, -13140, -5460, -13140, 17580, -13140, -5460, -13140, 2220, 9900, 2220, -13140, 2220, 2220, -13140, 14580, 10800, 9900, -13140, -5460, -13140, 17580, -13140, -5460, -13140, 9900, 9900, 9900, -13140, 9900, 9900, -5460, 17580, -20820, 17581, -5460, 9900, 9900, 2221, -16320, -4380, -13140, 9900, 9900, 9900, -13140, 9900, 9900, 9901, -13140, -5460, -13140, 17580, -13140, -13140, 17580, -13140, 2221, -13140, 17580, -13140, -13140, 17580, -8820, 11161, 9900, -13140, -5460, -13140, 17581, -13140, -5460, -13140, 2221, 9900, 9900, -13140, 2220, 2220, -13140, 9900, 9900, 9901, -13140, 2220, 2220, -13140, 6360, 3661, -13140, 9900, 9901, 9900, -13140, 9900, 9901, 2220, 17580, -13140, -13140, 9900, 9900, 9900, 2220, -13140, -5460, -13140, 2220, 9900, 9900, -5460, 13860, -18180, 18420, -12480, -4980, -12840, 17700, -13200, -5700, -13560, -6060, 9120, 8941, -14280, -6780, -14640, 15901, 360, 7860, 1, 15180, -15720, -15900, 14640, -20160]),
        (1, 0.7, 0.0, [20720, 21140, -32200, 21980, 22400, -30940, 23240, 23660, 24080, -29260, -10920, -10500, -28000, -9660, 26600, -26740, 32767, -25900, -25480, 32767, -24640, -6300, -23800, 7140, 5600, -30660, 32767, -30660, -30660, 32767, -30660, -12740, -30660, 23100, 23100, 23100, 5180, 32767, -32768, 32767, -30660, 5180, 5180, -30660, 5180, 5180, -12740, 32767, -32768, 32767, -12740, 23100, 23100, -30660, 23100, 23100, 23100, -30660, -12740, -12740, -30660, -12740, 5180, -30660, 23100, 23100, 23100, -12740, 23100, 23100, 5180, -32768, 24360, 5180, -30660, -12740, -30660, 32767, -30660, -12740, -30660, 23100, 23100, 23100, -12740, 23100, 23100, 23100, -30660, -12740, -30660, 32767, -30660, -30660, 32767, -19320, -11060, -30660, 23100, 23100, 23100, -30660, 23100, 23100, 23100, -30660, -12740, -30660, 32767, -30660, -12740, -30660, 5180, 23100, 5180, -30660, 5180, 5180, -30660, 32767, 25200, 23100, -30660, -12740, -30660, 32767, -30660, -12740, -30660, 23100, 23100, 23100, -30660, 23100, 23100, -12740, 32767, -32768, 32767, -12740, 23100, 23100, 5180, -32768, -10220, -30660, 23100, 23100, 23100, -30660, 23100, 23100, 23100, -30660, -12740, -30660, 32767, -30660, -30660, 32767, -30660, 5180, -30660, 32767, -30660, -30660, 32767, -20580, 26040, 23100, -30660, -12740, -30660, 32767, -30660, -12740, -30660, 5180, 23100, 23100, -30660, 5180, 5180, -30660, 23100, 23100, 23100, -30660, 5180, 5180, -30660, 14840, 8540, -30660, 23100, 23100, 23100, -30660, 23100, 23100, 5180, 32767, -30660, -30660, 23100, 23100, 23100, 5180, -30660, -12740, -30660, 5180, 23100, 23100, -12740, 32340, -32768, 32767, -29120, -11620, -29960, 32767, -30800, -13300, -31640, -14140, 21280, 20860, -32768, -15820, -32768, 32767, 840, 18340, 0, 32767, -32768, -32768, 32767, -32768]),
        (1, 1.0, 0.5, [29600, 30200, -32768, 31400, 32000, -32768, 32767, 32767, 32767, -32768, -15600, -15000, -32768, -13800, 32767, -32768, 32767, -32768, -32768, 32767, -32768, -9000, -32768, 10200, 8000, -32768, 32767, -32768, -32768, 32767, -32768, -18200, -32768, 32767, 32767, 32767, 7400, 32767, -32768, 32767, -32768, 7400, 7400, -32768, 7400, 7400, -18200, 32767, -32768, 32767, -18200, 32767, 32767, -32768, 32767, 32767, 32767, -32768, -18200, -18200, -32768, -18200, 7400, -32768, 32767, 32767, 32767, -18200, 32767, 32767, 7400, -32768, 32767, 7400, -32768, -18200, -32768, 32767, -32768, -18200, -32768, 32767, 32767, 32767, -18200, 32767, 32767, 32767, -32768, -18200, -32768, 32767, -32768, -32768, 32767, -27600, -15800, -32768, 32767, 32767, 32767, -32768, 32767, 32767, 32767, -32768, -18200, -32768, 32767, -32768, -18200, -32768, 7400, 32767, 7400, -32768, 7400, 7400, -32768, 32767, 32767, 32767, -32768, -18200, -32768, 32767, -32768, -18200, -32768, 32767, 32767, 32767, -32768, 32767, 32767, -18200, 32767, -32768, 32767, -18200, 32767, 32767, 7400, -32768, -14600, -32768, 32767, 32767, 32767, -32768, 32767, 32767, 32767, -32768, -18200, -32768, 32767, -32768, -32768, 32767, -32768, 7400, -32768, 32767, -32768, -32768, 32767, -29400, 32767, 32767, -32768, -18200, -32768, 32767, -32768, -18200, -32768, 7400, 32767, 32767, -32768, 7400, 7400, -32768, 32767, 32767, 32767, -32768, 7400, 7400, -32768, 21200, 12200, -32768, 32767, 32767, 32767, -32768, 32767, 32767, 7400, 32767, -32768, -32768, 32767, 32767, 32767, 7400, -32768, -18200, -32768, 7400, 32767, 32767, -18200, 32767, -32768, 32767, -32768, -16600, -32768, 32767, -32768, -19000, -32768, -20200, 30400, 29800, -32768, -22600, -32768, 32767, 1200, 26200, 0, 32767, -32768, -32768, 32767, -32768]),
        (3, 0.3, 0.5, [32767, 5520, 6240, 6960, 7680, 8400, 9121, 32767, 10561, -19440, -18720, -18000, -32768, 14160, -15840, 15600, 16321, -13680, -12960, 18480, -11520, -10800, -32768, 11520, -21120, -6480, 8881, -21840, -21840, 8880, -21840, -21840, -21840, 8881, 32767, 32767, 8880, 32767, -21840, 8880, -6480, -6480, -6480, -21840, -6480, 8880, -6480, 29760, -20400, 24241, 8880, 24240, 8880, 8880, 8881, 32767, 8880, -21840, -21840, -21840, -32768, -6480, -21840, -6480, 8881, 32767, 24240, 8880, 24240, 24240, 8880, -32400, 11040, 8880, -32768, -21840, -21840, 8880, -21840, -21840, -21840, 8880, 32767, 24240, 8880, 24240, 32767, 8880, -21840, -21840, -21840, 8880, -21840, -21840, 24241, -2399, -18960, -21840, 8880, 32767, 8881, 8880, 8881, 32767, 8880, -21840, -21840, -21840, 8880, -21840, -21840, -32768, 8880, 8880, 8881, -21840, -6480, -6480, -6480, -3120, 32767, 8880, -21840, -21840, -21840, 8880, -21840, -21840, -21840, 8880, 32767, 8880, 8880, 8881, 24240, 8881, 24240, -21840, 24241, 8880, 24240, 24240, 8880, -32768, -17520, -21840, 8880, 32767, 8880, 8881, 8881, 32767, 8880, -21840, -21840, -21840, 8881, -21840, -21840, 8880, -6480, -21840, -6480, 8880, -21840, -21840, 24240, -4560, 32767, 8881, -21840, -21840, -21840, 8881, -21840, -21840, -32768, 8880, 24240, 8880, -6479, -6480, -6479, -6479, 8880, 32767, 8880, -6479, -6480, -6480, -21840, -5280, -16080, -6480, 8881, 32767, 8880, 8880, 8881, 32767, 8880, 32767, -21840, -21840, 8880, 32767, 24240, 8880, -32768, -21840, -32768, 8880, 24240, 24240, 8880, 24720, -12000, 12240, -19200, -19920, -20640, 9361, -22080, -22800, -32768, 6480, 5760, 5040, -26400, -27120, -27840, 32767, 1440, 31441, 0, 30000, -32160, -32768, -2880, -18480]),
        (3, 0.7, 0.0, [32767, 12880, 14560, 16240, 17920, 19600, 21280, 32767, 24640, -32768, -32768, -32768, -32768, 32767, -32768, 32767, 32767, -31920, -30240, 32767, -26880, -25200, -32768, 26880, -32768, -15120, 20720, -32768, -32768, 20720, -32768, -32768, -32768, 20720, 32767, 32767, 20720, 32767, -32768, 20720, -15120, -15120, -15120, -32768, -15120, 20720, -15120, 32767, -32768, 32767, 20720, 32767, 20720, 20720, 20720, 32767, 20720, -32768, -32768, -32768, -32768, -15120, -32768, -15120, 20720, 32767, 32767, 20720, 32767, 32767, 20720, -32768, 25760, 20720, -32768, -32768, -32768, 20720, -32768, -32768, -32768, 20720, 32767, 32767, 20720, 32767, 32767, 20720, -32768, -32768, -32768, 20720, -32768, -32768, 32767, -5600, -32768, -32768, 20720, 32767, 20720, 20720, 20720, 32767, 20720, -32768, -32768, -32768, 20720, -32768, -32768, -32768, 20720, 20720, 20720, -32768, -15120, -15120, -15120, -7280, 32767, 20720, -32768, -32768, -32768, 20720, -32768, -32768, -32768, 20720, 32767, 20720, 20720, 20720, 32767, 20720, 32767, -32768, 32767, 20720, 32767, 32767, 20720, -32768, -32768, -32768, 20720, 32767, 20720, 20720, 20720, 32767, 20720, -32768, -32768, -32768, 20720, -32768, -32768, 20720, -15120, -32768, -15120, 20720, -32768, -32768, 32767, -10640, 32767, 20720, -32768, -32768, -32768, 20720, -32768, -32768, -32768, 20720, 32767, 20720, -15120, -15120, -15120, -15120, 20720, 32767, 20720, -15120, -15120, -15120, -32768, -12320, -32768, -15120, 20720, 32767, 20720, 20720, 20720, 32767, 20720, 32767, -32768, -32768, 20720, 32767, 32767, 20720, -32768, -32768, -32768, 20720, 32767, 32767, 20720, 32767, -28000, 28560, -32768, -32768, -32768, 21840, -32768, -32768, -32768, 15120, 13440, 11760, -32768, -32768, -32768, 32767, 3360, 32767, 0, 32767, -32768, -32768, -6720, -32768]),
        (3, 1.0, 0.5, [32767, 18400, 20800, 23200, 25600, 28000, 30400, 32767, 32767, -32768, -32768, -32768, -32768, 32767, -32768, 32767, 32767, -32768, -32768, 32767, -32768, -32768, -32768, 32767, -32768, -21600, 29600, -32768, -32768, 29600, -32768, -32768, -32768, 29600, 32767, 32767, 29600, 32767, -32768, 29600, -21600, -21600, -21600, -32768, -21600, 29600, -21600, 32767, -32768, 32767, 29600, 32767, 29600, 29600, 29600, 32767, 29600, -32768, -32768, -32768, -32768, -21600, -32768, -21600, 29600, 32767, 32767, 29600, 32767, 32767, 29600, -32768, 32767, 29600, -32768, -32768, -32768, 29600, -32768, -32768, -32768, 29600, 32767, 32767, 29600, 32767, 32767, 29600, -32768, -32768, -32768, 29600, -32768, -32768, 32767, -8000, -32768, -32768, 29600, 32767, 29600, 29600, 29600, 32767, 29600, -32768, -32768, -32768, 29600, -32768, -32768, -32768, 29600, 29600, 29600, -32768, -21600, -21600, -21600, -10400, 32767, 29600, -32768, -32768, -32768, 29600, -32768, -32768, -32768, 29600, 32767, 29600, 29600, 29600, 32767, 29600, 32767, -32768, 32767, 29600, 32767, 32767, 29600, -32768, -32768, -32768, 29600, 32767, 29600, 29600, 29600, 32767, 29600, -32768, -32768, -32768, 29600, -32768, -32768, 29600, -21600, -32768, -21600, 29600, -32768, -32768, 32767, -15200, 32767, 29600, -32768, -32768, -32768, 29600, -32768, -32768, -32768, 29600, 32767, 29600, -21600, -21600, -21600, -21600, 29600, 32767, 29600, -21600, -21600, -21600, -32768, -17600, -32768, -21600, 29600, 32767, 29600, 29600, 29600, 32767, 29600, 32767, -32768, -32768, 29600, 32767, 32767, 29600, -32768, -32768, -32768, 29600, 32767, 32767, 29600, 32767, -32768, 32767, -32768, -32768, -32768, 31200, -32768, -32768, -32768, 21600, 19200, 16800, -32768, -32768, -32768, 32767, 4800, 32767, 0, 32767, -32768, -32768, -9600, -32768]),
    ];
    /// As above.
    #[rustfmt::skip]
    pub const LAPLACIAN_K1_K3_F32: [(i32, f64, f64, [f32; 240]); 6] = [
        (1, 0.3, 0.5, [89.3, 91.100006, -137.5, 94.7, 96.5, -132.1, 100.100006, 101.9, 103.7, -124.9, -46.300007, -44.499992, -119.500015, -40.899998, 114.50001, -114.1, 194.90001, -110.49999, -108.7, 200.29999, -105.10001, -26.499996, -101.5, 31.100002, 24.5, -130.90002, 176.3, -130.90001, -130.9, 176.29999, -130.90001, -54.1, -130.9, 99.5, 99.50001, 99.5, 22.700005, 176.30002, -207.70003, 176.3, -130.9, 22.7, 22.699997, -130.9, 22.7, 22.7, -54.100006, 151.70001, -204.10002, 176.30002, -54.100014, 99.50001, 99.50001, -130.90001, 99.5, 99.5, 99.5, -130.9, -54.1, -54.100006, -130.9, -54.1, 22.700005, -130.9, 99.5, 99.5, 99.50001, -54.1, 99.5, 99.5, 22.700003, -157.3, 104.90001, 22.700005, -130.9, -54.100006, -130.90001, 176.3, -130.9, -54.100006, -130.9, 99.5, 99.5, 99.5, -54.100006, 99.5, 99.5, 99.5, -130.90001, -54.100014, -130.90001, 176.3, -130.90001, -130.9, 176.3, -82.3, -46.899986, -130.90002, 99.5, 99.5, 99.5, -130.90001, 99.5, 99.5, 99.50001, -130.90002, -54.1, -130.9, 176.3, -130.90001, -54.09999, -130.90001, 22.7, 99.5, 22.700006, -130.90001, 22.700005, 22.699993, -130.90001, 146.29999, 108.5, 99.5, -130.9, -54.10001, -130.90001, 176.3, -130.90002, -54.09999, -130.90001, 99.50001, 99.5, 99.5, -130.90001, 99.50001, 99.5, -54.1, 176.3, -207.70003, 176.30002, -54.100006, 99.5, 99.5, 22.699993, -162.70001, -43.300003, -130.9, 99.5, 99.5, 99.5, -130.9, 99.5, 99.5, 99.50001, -130.9, -54.100002, -130.90001, 176.3, -130.9, -130.90001, 176.3, -130.90001, 22.7, -130.90001, 176.3, -130.90001, -130.9, 176.29999, -87.7, 112.100006, 99.5, -130.90001, -54.1, -130.90001, 176.3, -130.9, -54.1, -130.9, 22.7, 99.5, 99.5, -130.90001, 22.700016, 22.699997, -130.90001, 99.5, 99.5, 99.500015, -130.90001, 22.700008, 22.69999, -130.90001, 64.100006, 37.100006, -130.90001, 99.5, 99.5, 99.50001, -130.90001, 99.500015, 99.50001, 22.700005, 176.29999, -130.9, -130.90001, 99.5, 99.5, 99.50001, 22.7, -130.90001, -54.099987, -130.90002, 22.700008, 99.5, 99.5, -54.1, 139.1, -181.30002, 184.70001, -124.30002, -49.300003, -127.90001, 177.5, -131.5, -56.500008, -135.1, -60.100006, 91.7, 89.899994, -142.30002, -67.3, -145.90001, 159.50002, 4.0999985, 79.100006, 0.5, 152.3, -156.70001, -158.50002, 146.90001, -201.1]),
        (1, 0.7, 0.0, [207.2, 211.4, -322.0, 219.8, 223.99997, -309.40002, 232.40001, 236.6, 240.8, -292.6, -109.2, -105.00002, -280.0, -96.59998, 265.99997, -267.4, 453.59998, -258.99997, -254.8, 466.19995, -246.39993, -63.000008, -238.00003, 71.399994, 56.0, -306.6, 410.2, -306.59998, -306.59998, 410.19998, -306.6, -127.399994, -306.6, 231.0, 231.0, 231.0, 51.80001, 410.19998, -485.8, 410.2, -306.59998, 51.799984, 51.800003, -306.59995, 51.799988, 51.799988, -127.399994, 352.8, -477.4, 410.19998, -127.39998, 230.99998, 230.99997, -306.6, 230.99998, 231.0, 231.0, -306.59998, -127.40002, -127.40001, -306.59998, -127.399994, 51.80002, -306.60004, 231.00002, 231.0, 231.0, -127.4, 231.0, 231.0, 51.799995, -368.19995, 243.6, 51.799973, -306.59998, -127.40001, -306.59995, 410.19995, -306.59998, -127.4, -306.59998, 231.0, 231.0, 231.0, -127.40002, 231.0, 231.0, 231.0, -306.59998, -127.399994, -306.6, 410.2, -306.60004, -306.60004, 410.2, -193.20001, -110.59998, -306.6, 231.00002, 231.0, 230.99997, -306.59998, 231.0, 231.0, 230.99997, -306.59998, -127.39999, -306.6, 410.2, -306.59998, -127.40004, -306.6, 51.800026, 231.0, 51.80001, -306.6, 51.800007, 51.800003, -306.60004, 340.2, 251.99997, 231.0, -306.6, -127.399994, -306.59998, 410.2, -306.6, -127.399994, -306.59998, 230.99997, 231.0, 231.0, -306.59998, 230.99998, 231.0, -127.40001, 410.2, -485.80005, 410.2, -127.399994, 231.0, 231.0, 51.800003, -380.80002, -102.19997, -306.60004, 231.00002, 231.0, 231.0, -306.6, 231.0, 231.0, 231.0, -306.6, -127.400024, -306.59998, 410.2, -306.59998, -306.60004, 410.2, -306.6, 51.8, -306.6, 410.19998, -306.60004, -306.6, 410.2, -205.79999, 260.4, 231.00002, -306.60004, -127.39997, -306.6, 410.2, -306.59998, -127.40002, -306.59998, 51.8, 231.0, 231.0, -306.59998, 51.799984, 51.799995, -306.59998, 230.99998, 230.99998, 231.0, -306.59998, 51.799995, 51.799988, -306.59998, 148.39996, 85.399994, -306.6, 231.0, 231.0, 231.0, -306.59998, 231.0, 231.0, 51.799988, 410.2, -306.60004, -306.59998, 231.0, 230.99998, 231.0, 51.800007, -306.59998, -127.39999, -306.59998, 51.800007, 230.99998, 231.0, -127.399994, 323.39996, -424.2, 429.8, -291.19998, -116.2, -299.59998, 413.0, -308.0, -133.0, -316.4, -141.4, 212.8, 208.59999, -333.2, -158.19998, -341.59998, 371.0, 8.399979, 183.4, -0.000015258789, 354.19998, -366.8, -371.0, 341.6, -470.39996]),
        (1, 1.0, 0.5, [296.5, 302.5, -459.5, 314.5, 320.5, -441.5, 332.5, 338.5, 344.5, -417.5, -155.5, -149.5, -399.5, -137.5, 380.5, -381.5, 648.5, -369.5, -363.5, 666.5, -351.5, -89.5, -339.5, 102.5, 80.5, -437.5, 586.5, -437.5, -437.5, 586.5, -437.5, -181.5, -437.5, 330.5, 330.5, 330.5, 74.5, 586.5, -693.5, 586.5, -437.5, 74.5, 74.5, -437.5, 74.5, 74.5, -181.5, 504.5, -681.5, 586.5, -181.5, 330.5, 330.5, -437.5, 330.5, 330.5, 330.5, -437.5, -181.5, -181.5, -437.5, -181.5, 74.5, -437.5, 330.5, 330.5, 330.5, -181.5, 330.5, 330.5, 74.5, -525.5, 348.5, 74.5, -437.5, -181.5, -437.5, 586.5, -437.5, -181.5, -437.5, 330.5, 330.5, 330.5, -181.5, 330.5, 330.5, 330.5, -437.5, -181.5, -437.5, 586.5, -437.5, -437.5, 586.5, -275.5, -157.5, -437.5, 330.5, 330.5, 330.5, -437.5, 330.5, 330.5, 330.5, -437.5, -181.5, -437.5, 586.5, -437.5, -181.5, -437.5, 74.5, 330.5, 74.5, -437.5, 74.5, 74.5, -437.5, 486.5, 360.5, 330.5, -437.5, -181.5, -437.5, 586.5, -437.5, -181.5, -437.5, 330.5, 330.5, 330.5, -437.5, 330.5, 330.5, -181.5, 586.5, -693.5, 586.5, -181.5, 330.5, 330.5, 74.5, -543.5, -145.5, -437.5, 330.5, 330.5, 330.5, -437.5, 330.5, 330.5, 330.5, -437.5, -181.5, -437.5, 586.5, -437.5, -437.5, 586.5, -437.5, 74.5, -437.5, 586.5, -437.5, -437.5, 586.5, -293.5, 372.5, 330.5, -437.5, -181.5, -437.5, 586.5, -437.5, -181.5, -437.5, 74.5, 330.5, 330.5, -437.5, 74.5, 74.5, -437.5, 330.5, 330.5, 330.5, -437.5, 74.5, 74.5, -437.5, 212.5, 122.5, -437.5, 330.5, 330.5, 330.5, -437.5, 330.5, 330.5, 74.5, 586.5, -437.5, -437.5, 330.5, 330.5, 330.5, 74.5, -437.5, -181.5, -437.5, 74.5, 330.5, 330.5, -181.5, 462.5, -605.5, 614.5, -415.5, -165.5, -427.5, 590.5, -439.5, -189.5, -451.5, -201.5, 304.5, 298.5, -475.5, -225.5, -487.5, 530.5, 12.5, 262.5, 0.5, 506.5, -523.5, -529.5, 488.5, -671.5]),
        (3, 0.3, 0.5, [362.90002, 55.700012, 62.900017, 70.100006, 77.30002, 84.5, 91.7, 406.1, 106.100006, -193.90002, -186.70001, -179.5, -479.50003, 142.1, -157.9, 156.5, 163.70001, -136.30002, -129.10002, 185.30002, -114.700005, -107.49998, -407.50003, 115.70001, -210.70004, -64.30002, 89.3, -217.9, -217.89998, 89.299995, -217.90002, -217.90001, -217.9, 89.3, 396.50003, 396.50003, 89.299995, 396.50003, -217.90005, 89.3, -64.3, -64.3, -64.30002, -217.90001, -64.3, 89.3, -64.30002, 298.10004, -203.50005, 242.90001, 89.3, 242.9, 89.30002, 89.3, 89.3, 396.5, 89.3, -217.90002, -217.90001, -217.9, -525.10004, -64.3, -217.9, -64.29999, 89.30001, 396.5, 242.90001, 89.30002, 242.9, 242.90001, 89.299995, -323.5, 110.900024, 89.30001, -371.5, -217.90002, -217.9, 89.3, -217.90001, -217.90001, -217.9, 89.29999, 396.50003, 242.90001, 89.29999, 242.9, 396.50003, 89.3, -217.90004, -217.90002, -217.90002, 89.3, -217.9, -217.90002, 242.9, -23.499992, -189.1, -217.90005, 89.30002, 396.5, 89.30002, 89.30001, 89.3, 396.50003, 89.30001, -217.90001, -217.90004, -217.90002, 89.3, -217.9, -217.9, -371.49997, 89.3, 89.3, 89.30001, -217.90002, -64.299995, -64.3, -64.3, -30.700008, 432.5, 89.3, -217.90002, -217.90004, -217.90002, 89.30001, -217.90002, -217.9, -217.90005, 89.29999, 396.5, 89.3, 89.29999, 89.3, 242.90001, 89.30002, 242.9, -217.90004, 242.90002, 89.299995, 242.90001, 242.90002, 89.299995, -345.10004, -174.70001, -217.90002, 89.30002, 396.5, 89.3, 89.300026, 89.299995, 396.50003, 89.30001, -217.90002, -217.9, -217.90001, 89.299995, -217.9, -217.90002, 89.3, -64.30001, -217.90001, -64.299995, 89.299995, -217.9, -217.90001, 242.90001, -45.100006, 446.9, 89.3, -217.89998, -217.9, -217.90002, 89.3, -217.90001, -217.90002, -371.50003, 89.29999, 242.90001, 89.299995, -64.299995, -64.29998, -64.30002, -64.3, 89.3, 396.50003, 89.3, -64.29999, -64.299995, -64.30001, -217.9, -52.300003, -160.30002, -64.300026, 89.30001, 396.5, 89.3, 89.29998, 89.30001, 396.5, 89.30001, 396.5, -217.9, -217.9, 89.299995, 396.50003, 242.9, 89.3, -371.5, -217.9, -371.50006, 89.3, 242.90002, 242.9, 89.30002, 247.70001, -119.5, 122.899994, -191.50002, -198.70001, -205.9, 94.1, -220.3, -227.50003, -541.9, 65.29999, 58.09999, 50.89997, -263.50003, -270.7, -277.90002, 329.30002, 14.899994, 314.90002, 0.49999237, 300.50003, -321.10004, -328.30005, -28.300009, -184.30005]),
        (3, 0.7, 0.0, [845.6, 128.8, 145.59998, 162.4, 179.19997, 195.99994, 212.80002, 946.4, 246.4, -453.59998, -436.79993, -420.0, -1120.0, 330.39996, -369.59998, 363.99994, 380.8, -319.19998, -302.4, 431.19995, -268.79993, -252.0, -952.00006, 268.8, -492.8, -151.19998, 207.2, -509.59998, -509.5999, 207.19998, -509.59995, -509.60004, -509.60007, 207.20001, 923.99994, 924.0, 207.20001, 924.0, -509.59995, 207.19998, -151.19995, -151.20001, -151.19998, -509.5999, -151.19998, 207.19998, -151.19998, 694.4001, -475.99994, 565.6, 207.2, 565.6, 207.19997, 207.19995, 207.2, 924.0, 207.2, -509.60004, -509.60004, -509.60004, -1226.3999, -151.20003, -509.59995, -151.20007, 207.20001, 924.0, 565.5999, 207.19998, 565.6, 565.60004, 207.19998, -756.0, 257.6, 207.19997, -867.99994, -509.59998, -509.59998, 207.20001, -509.59998, -509.59998, -509.59995, 207.20001, 924.0, 565.60004, 207.19998, 565.60004, 924.0, 207.2, -509.59998, -509.60004, -509.60004, 207.19998, -509.60004, -509.60007, 565.6, -56.0, -442.3999, -509.59995, 207.20001, 923.9999, 207.20001, 207.19998, 207.2, 923.99994, 207.19995, -509.59998, -509.59998, -509.60004, 207.19998, -509.59995, -509.59998, -868.0, 207.20004, 207.20004, 207.20003, -509.6, -151.19997, -151.20001, -151.20004, -72.79999, 1008.0, 207.19998, -509.59995, -509.60004, -509.59998, 207.19998, -509.59998, -509.59995, -509.6, 207.20001, 924.0, 207.20001, 207.20001, 207.20001, 565.6, 207.20001, 565.6, -509.60004, 565.6, 207.19997, 565.6, 565.60004, 207.2, -806.39996, -408.8, -509.60007, 207.20001, 924.0, 207.2, 207.19994, 207.2, 924.0, 207.20001, -509.59995, -509.60004, -509.6, 207.19998, -509.6, -509.6, 207.19998, -151.20001, -509.60004, -151.19998, 207.2, -509.60004, -509.60007, 565.60004, -106.400024, 1041.6, 207.20001, -509.60004, -509.59998, -509.59995, 207.2, -509.5999, -509.60004, -867.99994, 207.20001, 565.6, 207.20003, -151.19995, -151.20001, -151.19998, -151.19998, 207.19998, 923.99994, 207.2, -151.19995, -151.2, -151.20003, -509.59995, -123.20006, -375.2, -151.19997, 207.19998, 924.0, 207.19998, 207.20003, 207.19998, 924.0, 207.2, 924.0, -509.6, -509.59995, 207.2, 924.0, 565.6, 207.20001, -868.0, -509.59988, -868.0, 207.20001, 565.6, 565.6, 207.20004, 576.7999, -280.00003, 285.6, -447.99997, -464.8, -481.6, 218.4, -515.2, -532.0, -1265.6001, 151.20001, 134.39996, 117.59999, -616.0, -632.8, -649.6, 767.19995, 33.599976, 733.6, -0.000015258789, 700.0, -750.4, -767.2001, -67.200005, -431.20007]),
        (3, 1.0, 0.5, [1208.5, 184.5, 208.5, 232.5, 256.5, 280.5, 304.5, 1352.5, 352.5, -647.5, -623.5, -599.5, -1599.5, 472.5, -527.5, 520.5, 544.5, -455.5, -431.5, 616.5, -383.5, -359.5, -1359.5, 384.5, -703.5, -215.5, 296.5, -727.5, -727.5, 296.5, -727.5, -727.5, -727.5, 296.5, 1320.5, 1320.5, 296.5, 1320.5, -727.5, 296.5, -215.5, -215.5, -215.5, -727.5, -215.5, 296.5, -215.5, 992.5, -679.5, 808.5, 296.5, 808.5, 296.5, 296.5, 296.5, 1320.5, 296.5, -727.5, -727.5, -727.5, -1751.5, -215.5, -727.5, -215.5, 296.5, 1320.5, 808.5, 296.5, 808.5, 808.5, 296.5, -1079.5, 368.5, 296.5, -1239.5, -727.5, -727.5, 296.5, -727.5, -727.5, -727.5, 296.5, 1320.5, 808.5, 296.5, 808.5, 1320.5, 296.5, -727.5, -727.5, -727.5, 296.5, -727.5, -727.5, 808.5, -79.5, -631.5, -727.5, 296.5, 1320.5, 296.5, 296.5, 296.5, 1320.5, 296.5, -727.5, -727.5, -727.5, 296.5, -727.5, -727.5, -1239.5, 296.5, 296.5, 296.5, -727.5, -215.5, -215.5, -215.5, -103.5, 1440.5, 296.5, -727.5, -727.5, -727.5, 296.5, -727.5, -727.5, -727.5, 296.5, 1320.5, 296.5, 296.5, 296.5, 808.5, 296.5, 808.5, -727.5, 808.5, 296.5, 808.5, 808.5, 296.5, -1151.5, -583.5, -727.5, 296.5, 1320.5, 296.5, 296.5, 296.5, 1320.5, 296.5, -727.5, -727.5, -727.5, 296.5, -727.5, -727.5, 296.5, -215.5, -727.5, -215.5, 296.5, -727.5, -727.5, 808.5, -151.5, 1488.5, 296.5, -727.5, -727.5, -727.5, 296.5, -727.5, -727.5, -1239.5, 296.5, 808.5, 296.5, -215.5, -215.5, -215.5, -215.5, 296.5, 1320.5, 296.5, -215.5, -215.5, -215.5, -727.5, -175.5, -535.5, -215.5, 296.5, 1320.5, 296.5, 296.5, 296.5, 1320.5, 296.5, 1320.5, -727.5, -727.5, 296.5, 1320.5, 808.5, 296.5, -1239.5, -727.5, -1239.5, 296.5, 808.5, 808.5, 296.5, 824.5, -399.5, 408.5, -639.5, -663.5, -687.5, 312.5, -735.5, -759.5, -1807.5, 216.5, 192.5, 168.5, -879.5, -903.5, -927.5, 1096.5, 48.5, 1048.5, 0.5, 1000.5, -1071.5, -1095.5, -95.5, -615.5]),
    ];
    /// The pattern / 7 as f64:
    /// (ksize, scale, delta, output).
    #[rustfmt::skip]
    pub const LAPLACIAN_K1_K3_F64: [(i32, f64, f64, [f64; 240]); 2] = [
        (1, 0.3, 0.1, [12.78571478979928, 13.042857657160079, -19.614286497661045, 13.55714339188167, 13.814286259242465, -18.842857895578653, 14.328571993964058, 14.585714861324856, 14.842857728685651, -17.814286426135475, -6.585714551380704, -6.328571684019906, -17.042857824053087, -5.814285949298312, 16.385714932850426, -16.271429221970696, 27.871429674965995, -15.757143487249103, -15.500000619888304, 28.642858277048383, -14.985714885166713, -3.7571430104119434, -14.471429150445113, 4.471428745133531, 3.5285715648106173, -18.67142931733813, 25.214286712237765, -18.671429317338124, -18.671429317338127, 25.214286712237765, -18.671429317338127, -7.700000309944155, -18.671429317338124, 14.242857704843791, 14.242857704843793, 14.242857704843793, 3.2714286974498235, 25.214286712237765, -29.642858324732096, 25.214286712237765, -18.67142931733813, 3.2714286974498212, 3.2714286974498195, -18.671429317338124, 3.2714286974498172, 3.27142869744982, -7.700000309944156, 21.700000858306886, -29.128572590010506, 25.214286712237765, -7.700000309944151, 14.242857704843795, 14.242857704843793, -18.671429317338127, 14.242857704843793, 14.242857704843793, 14.242857704843793, -18.67142931733813, -7.700000309944151, -7.700000309944149, -18.67142931733813, -7.700000309944151, 3.27142869744982, -18.671429317338127, 14.242857704843793, 14.242857704843791, 14.242857704843793, -7.700000309944155, 14.242857704843793, 14.242857704843793, 3.271428697449821, -22.442858038629808, 15.014286306926184, 3.2714286974498172, -18.671429317338124, -7.7000003099441505, -18.67142931733813, 25.21428671223777, -18.671429317338124, -7.700000309944153, -18.671429317338124, 14.242857704843793, 14.242857704843793, 14.242857704843793, -7.700000309944155, 14.242857704843793, 14.242857704843793, 14.242857704843795, -18.671429317338127, -7.70000030994415, -18.67142931733813, 25.21428671223777, -18.671429317338127, -18.67142931733812, 25.21428671223777, -11.728571898596629, -6.671428840500974, -18.671429317338117, 14.242857704843793, 14.242857704843793, 14.242857704843795, -18.671429317338124, 14.242857704843791, 14.242857704843793, 14.242857704843795, -18.671429317338127, -7.7000003099441505, -18.671429317338124, 25.214286712237765, -18.671429317338127, -7.7000003099441505, -18.671429317338124, 3.271428697449819, 14.242857704843795, 3.271428697449819, -18.671429317338124, 3.271428697449818, 3.2714286974498172, -18.671429317338124, 20.92857225622449, 15.528572041647774, 14.242857704843793, -18.671429317338127, -7.700000309944155, -18.671429317338124, 25.214286712237765, -18.671429317338127, -7.700000309944152, -18.67142931733813, 14.242857704843797, 14.242857704843793, 14.242857704843795, -18.671429317338124, 14.242857704843793, 14.242857704843795, -7.700000309944154, 25.214286712237772, -29.642858324732106, 25.214286712237765, -7.700000309944157, 14.242857704843795, 14.242857704843793, 3.2714286974498186, -23.214286640712192, -6.157143105779373, -18.671429317338127, 14.242857704843797, 14.242857704843793, 14.242857704843793, -18.671429317338127, 14.242857704843793, 14.242857704843791, 14.242857704843797, -18.67142931733813, -7.700000309944152, -18.67142931733813, 25.214286712237765, -18.671429317338127, -18.671429317338127, 25.21428671223777, -18.671429317338127, 3.2714286974498195, -18.67142931733812, 25.214286712237765, -18.671429317338124, -18.671429317338124, 25.214286712237765, -12.50000050067902, 16.042857776369367, 14.242857704843793, -18.671429317338127, -7.70000030994415, -18.671429317338127, 25.214286712237765, -18.671429317338127, -7.7000003099441505, -18.67142931733813, 3.2714286974498212, 14.242857704843793, 14.242857704843795, -18.671429317338124, 3.271428697449823, 3.271428697449819, -18.671429317338127, 14.242857704843797, 14.242857704843793, 14.242857704843791, -18.671429317338124, 3.2714286974498186, 3.2714286974498217, -18.671429317338127, 9.185714646748131, 5.328571636336191, -18.67142931733813, 14.242857704843791, 14.242857704843793, 14.242857704843793, -18.671429317338127, 14.242857704843793, 14.242857704843793, 3.2714286974498235, 25.214286712237765, -18.67142931733812, -18.671429317338138, 14.242857704843791, 14.242857704843793, 14.242857704843793, 3.2714286974498212, -18.67142931733813, -7.700000309944148, -18.671429317338127, 3.2714286974498203, 14.242857704843793, 14.242857704843793, -7.700000309944156, 19.900000786781312, -25.871429603440426, 26.41428675992148, -17.728572137015206, -7.01428599698203, -18.2428578717368, 25.385715290478295, -18.757143606458392, -8.042857466425211, -19.27142934117999, -8.557143201146802, 13.12857194628034, 12.87142907891955, -20.30000081062316, -9.585714670589997, -20.81428654534476, 22.814286616870337, 0.6142857347215909, 11.328571874754768, 0.10000000000000142, 21.785715147427148, -22.35714374950954, -22.61428661687033, 21.01428654534476, -28.700001144409182]),
        (3, 0.3, 0.1, [51.87143062864031, 7.98571459906442, 9.014286068507609, 10.042857537950788, 11.071429007393974, 12.100000476837163, 13.128571946280344, 58.04285944529943, 15.185714885166714, -27.671429674966, -26.642858205522817, -25.614286736079624, -68.47143129621233, 20.32857223238263, -22.52857232775007, 22.385715171269005, 23.41428664071219, -19.44285791942051, -18.41428644997733, 26.500001049041746, -16.35714351109096, -15.328572041647767, -58.18571660178047, 16.557143511090963, -30.07142977033343, -9.157143224988673, 12.78571478979928, -31.10000123977661, -31.100001239776613, 12.785714789799282, -31.100001239776613, -31.100001239776613, -31.100001239776603, 12.78571478979928, 56.671430819375175, 56.671430819375175, 12.785714789799282, 56.671430819375175, -31.100001239776603, 12.78571478979928, -9.15714322498867, -9.157143224988662, -9.157143224988662, -31.100001239776603, -9.15714322498867, 12.785714789799279, -9.157143224988666, 42.614287403651645, -29.04285830089024, 34.72857280458723, 12.785714789799286, 34.72857280458723, 12.785714789799282, 12.785714789799279, 12.785714789799282, 56.671430819375175, 12.785714789799282, -31.10000123977662, -31.100001239776603, -31.100001239776606, -74.98571726935252, -9.15714322498867, -31.10000123977661, -9.157143224988662, 12.785714789799277, 56.671430819375175, 34.72857280458722, 12.785714789799279, 34.72857280458723, 34.72857280458723, 12.785714789799279, -46.185716124943326, 15.87142919812883, 12.785714789799279, -53.04285925456457, -31.100001239776617, -31.100001239776617, 12.78571478979928, -31.10000123977661, -31.100001239776613, -31.100001239776606, 12.785714789799275, 56.671430819375175, 34.72857280458723, 12.785714789799275, 34.72857280458723, 56.671430819375175, 12.785714789799286, -31.100001239776617, -31.100001239776606, -31.10000123977661, 12.785714789799284, -31.100001239776617, -31.100001239776603, 34.72857280458723, -3.3285715648106233, -26.985715362003873, -31.100001239776592, 12.785714789799284, 56.671430819375175, 12.785714789799286, 12.785714789799286, 12.785714789799282, 56.671430819375175, 12.78571478979928, -31.100001239776617, -31.10000123977661, -31.10000123977661, 12.785714789799282, -31.10000123977661, -31.10000123977661, -53.04285925456456, 12.785714789799279, 12.785714789799286, 12.785714789799282, -31.10000123977661, -9.157143224988669, -9.157143224988666, -9.157143224988658, -4.357143034253802, 61.8142881665911, 12.785714789799284, -31.100001239776613, -31.10000123977662, -31.100001239776603, 12.785714789799282, -31.100001239776603, -31.100001239776613, -31.100001239776617, 12.785714789799282, 56.67143081937519, 12.785714789799284, 12.78571478979929, 12.785714789799284, 34.72857280458724, 12.785714789799282, 34.72857280458723, -31.10000123977662, 34.72857280458723, 12.785714789799275, 34.72857280458723, 34.72857280458723, 12.785714789799282, -49.27143053327287, -24.928572423117508, -31.100001239776613, 12.785714789799284, 56.671430819375175, 12.785714789799279, 12.785714789799279, 12.785714789799275, 56.671430819375175, 12.785714789799282, -31.100001239776617, -31.100001239776617, -31.10000123977662, 12.785714789799279, -31.100001239776624, -31.100001239776617, 12.78571478979928, -9.157143224988666, -31.10000123977661, -9.157143224988655, 12.78571478979928, -31.100001239776613, -31.100001239776617, 34.72857280458723, -6.414285973140174, 63.87143110547747, 12.78571478979928, -31.100001239776606, -31.10000123977661, -31.10000123977662, 12.785714789799282, -31.100001239776617, -31.100001239776613, -53.04285925456457, 12.785714789799272, 34.72857280458724, 12.785714789799286, -9.157143224988648, -9.157143224988658, -9.157143224988664, -9.157143224988658, 12.785714789799284, 56.671430819375175, 12.78571478979928, -9.157143224988666, -9.157143224988666, -9.157143224988658, -31.100001239776603, -7.442857442583357, -22.871429484231136, -9.157143224988666, 12.78571478979928, 56.671430819375175, 12.785714789799279, 12.785714789799286, 12.78571478979928, 56.67143081937518, 12.785714789799279, 56.671430819375175, -31.1000012397766, -31.100001239776624, 12.785714789799279, 56.671430819375175, 34.72857280458724, 12.785714789799282, -53.04285925456456, -31.100001239776603, -53.04285925456456, 12.785714789799282, 34.72857280458723, 34.72857280458722, 12.785714789799279, 35.41428711754936, -17.042857824053076, 17.585714980534142, -27.328572518484926, -28.35714398792812, -29.3857154573713, 13.471429102761405, -31.442858396257677, -32.471429865700856, -77.38571736471995, 9.357143224988668, 8.328571755545484, 7.300000286102296, -37.614287212916764, -38.64285868235997, -39.67143015180315, 47.07143043790545, 2.1571429388863628, 45.01428749901908, 0.09999999999999964, 42.95714456013271, -45.84285896846226, -46.87143043790544, -4.014285877772741, -26.300001049041747]),
    ];
    /// The pattern * 200 as a 10x8 three-channel u16 image, replicated border:
    /// (ksize, scale, delta, output).
    #[rustfmt::skip]
    pub const LAPLACIAN_K1_K3_U16C3: [(i32, f64, f64, [u16; 240]); 2] = [
        (1, 0.3, 0.5, [11280, 9420, 0, 1080, 1260, 0, 16980, 17160, 17340, 0, 0, 0, 0, 0, 18420, 3241, 18780, 0, 0, 19321, 0, 0, 0, 901, 5160, 0, 16440, 0, 0, 24600, 0, 0, 0, 24600, 24600, 39960, 9241, 24600, 0, 24600, 0, 9240, 0, 0, 0, 840, 2881, 20281, 0, 19020, 1620, 24600, 9240, 0, 24600, 24600, 24600, 0, 0, 0, 0, 0, 0, 0, 24600, 24600, 24600, 0, 24601, 15661, 2340, 0, 21600, 4200, 0, 0, 0, 39960, 0, 0, 0, 24600, 24600, 24600, 0, 24600, 24600, 24600, 0, 0, 0, 24601, 0, 0, 17160, 3841, 0, 0, 18060, 24600, 24600, 0, 24600, 24600, 24600, 0, 0, 0, 39960, 0, 0, 0, 9240, 24600, 9240, 0, 0, 0, 0, 18660, 22680, 20640, 0, 0, 0, 39960, 0, 0, 0, 24600, 24600, 24600, 0, 9241, 24601, 0, 24600, 0, 24600, 0, 39961, 14041, 720, 0, 0, 0, 19140, 24600, 24600, 0, 24600, 24600, 24600, 0, 0, 0, 24600, 0, 0, 24600, 0, 9241, 0, 24600, 0, 0, 15540, 2221, 23760, 21720, 0, 0, 0, 39960, 0, 0, 0, 9240, 24600, 24600, 0, 0, 0, 0, 24600, 24600, 24600, 0, 0, 0, 0, 1680, 0, 0, 20220, 24600, 24600, 0, 9240, 24600, 24600, 24601, 0, 0, 9240, 39961, 39961, 9241, 0, 0, 0, 9240, 24601, 27781, 0, 16500, 0, 15960, 0, 2041, 0, 32400, 0, 0, 0, 961, 16140, 15961, 0, 0, 0, 30600, 0, 14880, 0, 14520, 0, 0, 3300, 0]),
        (3, 0.3, 0.5, [46200, 38760, 0, 4320, 5040, 0, 37200, 37920, 7920, 0, 0, 10080, 0, 0, 12241, 12961, 44400, 0, 0, 46560, 0, 0, 0, 2521, 0, 0, 65535, 0, 0, 36960, 0, 0, 0, 36961, 36960, 36960, 36960, 36960, 0, 65535, 0, 6240, 6240, 0, 6240, 3360, 0, 50401, 0, 65535, 0, 36960, 36960, 6241, 36960, 36960, 0, 0, 0, 6241, 0, 0, 0, 0, 6240, 65535, 36960, 6240, 36960, 62640, 9360, 0, 24961, 0, 0, 0, 0, 36960, 0, 0, 0, 6241, 36960, 36960, 36961, 36960, 36960, 6241, 0, 0, 0, 36960, 0, 0, 65535, 0, 0, 0, 10800, 36960, 36960, 36961, 36960, 36960, 0, 0, 0, 0, 36960, 0, 0, 0, 0, 6241, 6240, 0, 36960, 0, 0, 43920, 29280, 21121, 0, 0, 0, 36960, 0, 0, 0, 0, 36960, 36961, 6241, 36960, 36960, 0, 65535, 0, 65535, 6240, 36960, 56161, 2880, 0, 0, 0, 15121, 36960, 36960, 36961, 36960, 36960, 0, 0, 0, 0, 36960, 0, 0, 36960, 0, 0, 0, 36960, 0, 0, 62160, 0, 33600, 25440, 0, 0, 0, 36960, 0, 0, 0, 0, 6241, 6241, 0, 36960, 36960, 0, 6241, 36961, 6241, 0, 6240, 21120, 0, 6720, 5040, 0, 19440, 65535, 36960, 36960, 36960, 36960, 0, 65535, 0, 0, 6240, 36960, 36960, 36960, 0, 0, 0, 6240, 36960, 49680, 0, 65535, 0, 32040, 0, 8161, 0, 65535, 0, 0, 0, 3841, 3120, 2401, 0, 961, 241, 65535, 0, 0, 0, 58081, 0, 0, 14281, 0]),
    ];
}

// ---------------------------------------------------------------------------------------
// #157: exact OpenCV 4.10.0 outputs on the 192x192 reference image (FNV-1a 0xf5e2871e, the
// ORB fixture's image). Fixtures: `scripts/opencv_ref/imgproc_reference_image.py`, which
// writes each output to `tests/data/imgproc_reference_image/<case>.bin`.
// ---------------------------------------------------------------------------------------

/// "lowbias32" hash; twin of `hash32()` in `gen_orb_descriptors.js` / `_features2d_common.py`.
fn ref_hash32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^ (x >> 16)
}

/// The 192x192 reference image of #157 (`orb_ref_image()` in `_features2d_common.py`).
fn reference_image() -> Matrix<u8> {
    let (w, h) = (192u32, 192u32);
    let mut data = Vec::with_capacity((w * h) as usize);
    for y in 0..h {
        for x in 0..w {
            let coarse = ref_hash32(((y >> 3) * 64 + (x >> 3)) ^ 0x9e37_79b9) & 0xff;
            let fine = ref_hash32((y * w + x) ^ 0x85eb_ca6b) & 0x3f;
            let mut v = ((coarse * 3) >> 2) + fine;
            if (20..84).contains(&x) && (28..92).contains(&y) {
                v = 255 - v;
            }
            if (100..172).contains(&x) && (56..124).contains(&y) {
                v = (v >> 1) + 96;
            }
            if (48..144).contains(&x) && (132..176).contains(&y) {
                v ^= 0x5a;
            }
            data.push((v & 0xff) as u8);
        }
    }
    Matrix::from_vec(h as usize, w as usize, 1, data)
}

fn fnv1a32(bytes: &[u8]) -> u32 {
    let mut h = 0x811c_9dc5u32;
    for &b in bytes {
        h ^= b as u32;
        h = h.wrapping_mul(0x0100_0193);
    }
    h
}

/// Exact equality with an OpenCV fixture; on a mismatch, names both FNV-1a hashes, the
/// number of differing pixels and the first one (row, column, purecv, OpenCV).
fn assert_reference_output(what: &str, got: &Matrix<u8>, expected: &[u8]) {
    assert_eq!(
        (got.rows, got.cols, got.channels),
        (192, 192, 1),
        "{what}: shape"
    );
    if got.data == expected {
        return;
    }
    let differ = got
        .data
        .iter()
        .zip(expected)
        .filter(|(a, b)| a != b)
        .count();
    let i = got
        .data
        .iter()
        .zip(expected)
        .position(|(a, b)| a != b)
        .unwrap();
    panic!(
        "{what}: FNV-1a 0x{:08x}, OpenCV 0x{:08x}; {differ} pixels differ, the first at \
         (row {}, col {}): purecv {}, OpenCV {}",
        fnv1a32(&got.data),
        fnv1a32(expected),
        i / 192,
        i % 192,
        got.data[i],
        expected[i]
    );
}

/// Corner responses on the generic CPU path (`imgproc_feature.py`, "corners").
#[allow(clippy::approx_constant, clippy::excessive_precision)]
mod ocv_corners {
    #[rustfmt::skip]
    pub const HARRIS_U8_B3_K3_0_04: [f32; 256] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -2.9198084e-06, -3.2117874e-05, 8.467451e-05, -0.0007036738, -0.0016818097, -0.0016818097, -0.0016818097, -0.0016818097, -0.0007036738, 8.467451e-05, -3.2117874e-05, -2.9198084e-06, 0.0, 0.0, 0.0, 0.0, -3.2117874e-05, 0.0014599038, 0.01052299, 0.0061578765, -0.0067272387, -0.0067272387, -0.0067272387, -0.0067272387, 0.0061578765, 0.01052299, 0.0014599038, -3.2117874e-05, 0.0, 0.0, 0.0, 0.0, 8.467451e-05, 0.01052299, 0.03677791, 0.02776446, -0.0067272387, -0.0067272387, -0.0067272387, -0.0067272387, 0.02776446, 0.03677791, 0.01052299, 8.467451e-05, 0.0, 0.0, 0.0, 0.0, -0.0007036738, 0.0061578765, 0.02776446, 0.024289887, -0.0016818097, -0.0016818097, -0.0016818097, -0.0016818097, 0.024289887, 0.02776446, 0.0061578765, -0.0007036738, 0.0, 0.0, 0.0, 0.0, -0.0016818097, -0.0067272387, -0.0067272387, -0.0016818097, 0.0, 0.0, 0.0, 0.0, -0.0016818097, -0.0067272387, -0.0067272387, -0.0016818097, 0.0, 0.0, 0.0, 0.0, -0.0016818097, -0.0067272387, -0.0067272387, -0.0016818097, 0.0, 0.0, 0.0, 0.0, -0.0016818097, -0.0067272387, -0.0067272387, -0.0016818097, 0.0, 0.0, 0.0, 0.0, -0.0016818097, -0.0067272387, -0.0067272387, -0.0016818097, 0.0, 0.0, 0.0, 0.0, -0.0016818097, -0.0067272387, -0.0067272387, -0.0016818097, 0.0, 0.0, 0.0, 0.0, -0.0016818097, -0.0067272387, -0.0067272387, -0.0016818097, 0.0, 0.0, 0.0, 0.0, -0.0016818097, -0.0067272387, -0.0067272387, -0.0016818097, 0.0, 0.0, 0.0, 0.0, -0.0007036738, 0.0061578765, 0.02776446, 0.024289887, -0.0016818097, -0.0016818097, -0.0016818097, -0.0016818097, 0.024289887, 0.02776446, 0.0061578765, -0.0007036738, 0.0, 0.0, 0.0, 0.0, 8.467451e-05, 0.01052299, 0.03677791, 0.02776446, -0.0067272387, -0.0067272387, -0.0067272387, -0.0067272387, 0.02776446, 0.03677791, 0.01052299, 8.467451e-05, 0.0, 0.0, 0.0, 0.0, -3.2117874e-05, 0.0014599038, 0.01052299, 0.0061578765, -0.0067272387, -0.0067272387, -0.0067272387, -0.0067272387, 0.0061578765, 0.01052299, 0.0014599038, -3.2117874e-05, 0.0, 0.0, 0.0, 0.0, -2.9198084e-06, -3.2117874e-05, 8.467451e-05, -0.0007036738, -0.0016818097, -0.0016818097, -0.0016818097, -0.0016818097, -0.0007036738, 8.467451e-05, -3.2117874e-05, -2.9198084e-06, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    #[rustfmt::skip]
    pub const HARRIS_F32_B5_K3_0_04: [f32; 256] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1600.0, -17600.0, 46400.0, -94400.0, -440000.0, -1.5504e+06, -2.56e+06, -2.56e+06, -1.5504e+06, -440000.0, -94400.0, 46400.0, -17600.0, -1600.0, 0.0, 0.0, -17600.0, 800000.0, 5.7664e+06, 9.9136e+06, 1.32416e+07, 3.4256e+06, -1.024e+07, -1.024e+07, 3.4256e+06, 1.32416e+07, 9.9136e+06, 5.7664e+06, 800000.0, -17600.0, 0.0, 0.0, 46400.0, 5.7664e+06, 2.01536e+07, 3.37216e+07, 4.64704e+07, 2.46864e+07, -1.024e+07, -1.024e+07, 2.46864e+07, 4.64704e+07, 3.37216e+07, 2.01536e+07, 5.7664e+06, 46400.0, 0.0, 0.0, -94400.0, 9.9136e+06, 3.37216e+07, 5.67104e+07, 7.888e+07, 4.57424e+07, -1.024e+07, -1.024e+07, 4.57424e+07, 7.888e+07, 5.67104e+07, 3.37216e+07, 9.9136e+06, -94400.0, 0.0, 0.0, -440000.0, 1.32416e+07, 4.64704e+07, 7.888e+07, 1.104704e+08, 6.65936e+07, -1.024e+07, -1.024e+07, 6.65936e+07, 1.104704e+08, 7.888e+07, 4.64704e+07, 1.32416e+07, -440000.0, 0.0, 0.0, -1.5504e+06, 3.4256e+06, 2.46864e+07, 4.57424e+07, 6.65936e+07, 4.39536e+07, -2.56e+06, -2.56e+06, 4.39536e+07, 6.65936e+07, 4.57424e+07, 2.46864e+07, 3.4256e+06, -1.5504e+06, 0.0, 0.0, -2.56e+06, -1.024e+07, -1.024e+07, -1.024e+07, -1.024e+07, -2.56e+06, 0.0, 0.0, -2.56e+06, -1.024e+07, -1.024e+07, -1.024e+07, -1.024e+07, -2.56e+06, 0.0, 0.0, -2.56e+06, -1.024e+07, -1.024e+07, -1.024e+07, -1.024e+07, -2.56e+06, 0.0, 0.0, -2.56e+06, -1.024e+07, -1.024e+07, -1.024e+07, -1.024e+07, -2.56e+06, 0.0, 0.0, -1.5504e+06, 3.4256e+06, 2.46864e+07, 4.57424e+07, 6.65936e+07, 4.39536e+07, -2.56e+06, -2.56e+06, 4.39536e+07, 6.65936e+07, 4.57424e+07, 2.46864e+07, 3.4256e+06, -1.5504e+06, 0.0, 0.0, -440000.0, 1.32416e+07, 4.64704e+07, 7.888e+07, 1.104704e+08, 6.65936e+07, -1.024e+07, -1.024e+07, 6.65936e+07, 1.104704e+08, 7.888e+07, 4.64704e+07, 1.32416e+07, -440000.0, 0.0, 0.0, -94400.0, 9.9136e+06, 3.37216e+07, 5.67104e+07, 7.888e+07, 4.57424e+07, -1.024e+07, -1.024e+07, 4.57424e+07, 7.888e+07, 5.67104e+07, 3.37216e+07, 9.9136e+06, -94400.0, 0.0, 0.0, 46400.0, 5.7664e+06, 2.01536e+07, 3.37216e+07, 4.64704e+07, 2.46864e+07, -1.024e+07, -1.024e+07, 2.46864e+07, 4.64704e+07, 3.37216e+07, 2.01536e+07, 5.7664e+06, 46400.0, 0.0, 0.0, -17600.0, 800000.0, 5.7664e+06, 9.9136e+06, 1.32416e+07, 3.4256e+06, -1.024e+07, -1.024e+07, 3.4256e+06, 1.32416e+07, 9.9136e+06, 5.7664e+06, 800000.0, -17600.0, 0.0, 0.0, -1600.0, -17600.0, 46400.0, -94400.0, -440000.0, -1.5504e+06, -2.56e+06, -2.56e+06, -1.5504e+06, -440000.0, -94400.0, 46400.0, -17600.0, -1600.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    #[rustfmt::skip]
    pub const HARRIS_F32_B3_SCHARR_0_04: [f32; 256] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -62500.01, -3.070217e+06, -1.2847996e+07, -6.961807e+07, -1.1377782e+08, -1.1377782e+08, -1.1377782e+08, -1.1377782e+08, -6.961807e+07, -1.2847996e+07, -3.070217e+06, -62500.01, 0.0, 0.0, 0.0, 0.0, -3.070214e+06, 1.9734874e+08, 8.8515136e+08, 5.030286e+08, -4.551113e+08, -4.551113e+08, -4.551113e+08, -4.551113e+08, 5.030286e+08, 8.8515136e+08, 1.9734874e+08, -3.070214e+06, 0.0, 0.0, 0.0, 0.0, -1.2847988e+07, 8.8515136e+08, 2.7360161e+09, 2.0197699e+09, -4.551113e+08, -4.551113e+08, -4.551113e+08, -4.551113e+08, 2.0197699e+09, 2.7360161e+09, 8.8515136e+08, -1.2847988e+07, 0.0, 0.0, 0.0, 0.0, -6.961806e+07, 5.030286e+08, 2.0197699e+09, 1.7409256e+09, -1.1377782e+08, -1.1377782e+08, -1.1377782e+08, -1.1377782e+08, 1.7409256e+09, 2.0197699e+09, 5.030286e+08, -6.961806e+07, 0.0, 0.0, 0.0, 0.0, -1.1377782e+08, -4.551113e+08, -4.551113e+08, -1.1377782e+08, 0.0, 0.0, 0.0, 0.0, -1.1377782e+08, -4.551113e+08, -4.551113e+08, -1.1377782e+08, 0.0, 0.0, 0.0, 0.0, -1.1377782e+08, -4.551113e+08, -4.551113e+08, -1.1377782e+08, 0.0, 0.0, 0.0, 0.0, -1.1377782e+08, -4.551113e+08, -4.551113e+08, -1.1377782e+08, 0.0, 0.0, 0.0, 0.0, -1.1377782e+08, -4.551113e+08, -4.551113e+08, -1.1377782e+08, 0.0, 0.0, 0.0, 0.0, -1.1377782e+08, -4.551113e+08, -4.551113e+08, -1.1377782e+08, 0.0, 0.0, 0.0, 0.0, -1.1377782e+08, -4.551113e+08, -4.551113e+08, -1.1377782e+08, 0.0, 0.0, 0.0, 0.0, -1.1377782e+08, -4.551113e+08, -4.551113e+08, -1.1377782e+08, 0.0, 0.0, 0.0, 0.0, -6.961806e+07, 5.030286e+08, 2.0197699e+09, 1.7409256e+09, -1.1377782e+08, -1.1377782e+08, -1.1377782e+08, -1.1377782e+08, 1.7409256e+09, 2.0197699e+09, 5.030286e+08, -6.961806e+07, 0.0, 0.0, 0.0, 0.0, -1.2847988e+07, 8.8515136e+08, 2.7360161e+09, 2.0197699e+09, -4.551113e+08, -4.551113e+08, -4.551113e+08, -4.551113e+08, 2.0197699e+09, 2.7360161e+09, 8.8515136e+08, -1.2847988e+07, 0.0, 0.0, 0.0, 0.0, -3.070214e+06, 1.9734874e+08, 8.8515136e+08, 5.030286e+08, -4.551113e+08, -4.551113e+08, -4.551113e+08, -4.551113e+08, 5.030286e+08, 8.8515136e+08, 1.9734874e+08, -3.070214e+06, 0.0, 0.0, 0.0, 0.0, -62500.01, -3.070217e+06, -1.2847996e+07, -6.961807e+07, -1.1377782e+08, -1.1377782e+08, -1.1377782e+08, -1.1377782e+08, -6.961807e+07, -1.2847996e+07, -3.070217e+06, -62500.01, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    #[rustfmt::skip]
    pub const HARRIS_F32_B3_K5_0_06: [f32; 256] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -72.33799, -22231.871, -380184.12, -1.822314e+06, -5.653407e+06, -9.695291e+06, -1.066667e+07, -1.066667e+07, -9.695291e+06, -5.653407e+06, -1.822314e+06, -380184.12, -22231.871, -72.33799, 0.0, 0.0, -22231.87, -4.2679415e+06, -3.614299e+07, -7.34655e+07, -4.1923712e+08, -9.4884205e+08, -1.0666671e+09, -1.0666671e+09, -9.4884205e+08, -4.1923712e+08, -7.34655e+07, -3.614299e+07, -4.2679415e+06, -22231.87, 0.0, 0.0, -380184.25, -3.6143e+07, 4.9384064e+07, 1.3100372e+09, 3.8729984e+08, -3.1633203e+09, -3.8506678e+09, -3.8506678e+09, -3.1633203e+09, 3.8729984e+08, 1.3100372e+09, 4.9384064e+07, -3.6143e+07, -380184.25, 0.0, 0.0, -1.8223146e+06, -7.34655e+07, 1.3100372e+09, 6.634063e+09, 5.8842993e+09, -2.4397868e+09, -3.8506678e+09, -3.8506678e+09, -2.4397868e+09, 5.8842993e+09, 6.634063e+09, 1.3100372e+09, -7.34655e+07, -1.8223146e+06, 0.0, 0.0, -5.653407e+06, -4.1923712e+08, 3.873001e+08, 5.8843003e+09, 6.7015977e+09, 3.169984e+07, -1.0666671e+09, -1.0666671e+09, 3.169984e+07, 6.7015977e+09, 5.8843003e+09, 3.873001e+08, -4.1923712e+08, -5.653407e+06, 0.0, 0.0, -9.695291e+06, -9.488417e+08, -3.1633193e+09, -2.4397855e+09, 3.1700224e+07, 1.0916507e+08, -1.066667e+07, -1.066667e+07, 1.0916507e+08, 3.1700224e+07, -2.4397855e+09, -3.1633193e+09, -9.488417e+08, -9.695291e+06, 0.0, 0.0, -1.066667e+07, -1.0666668e+09, -3.8506668e+09, -3.8506668e+09, -1.0666668e+09, -1.066667e+07, 0.0, 0.0, -1.066667e+07, -1.0666668e+09, -3.8506668e+09, -3.8506668e+09, -1.0666668e+09, -1.066667e+07, 0.0, 0.0, -1.066667e+07, -1.0666668e+09, -3.8506668e+09, -3.8506668e+09, -1.0666668e+09, -1.066667e+07, 0.0, 0.0, -1.066667e+07, -1.0666668e+09, -3.8506668e+09, -3.8506668e+09, -1.0666668e+09, -1.066667e+07, 0.0, 0.0, -9.695291e+06, -9.488417e+08, -3.1633193e+09, -2.4397855e+09, 3.1700224e+07, 1.0916507e+08, -1.066667e+07, -1.066667e+07, 1.0916507e+08, 3.1700224e+07, -2.4397855e+09, -3.1633193e+09, -9.488417e+08, -9.695291e+06, 0.0, 0.0, -5.653407e+06, -4.1923712e+08, 3.873001e+08, 5.8843003e+09, 6.7015977e+09, 3.169984e+07, -1.0666671e+09, -1.0666671e+09, 3.169984e+07, 6.7015977e+09, 5.8843003e+09, 3.873001e+08, -4.1923712e+08, -5.653407e+06, 0.0, 0.0, -1.8223146e+06, -7.34655e+07, 1.3100372e+09, 6.634063e+09, 5.8842993e+09, -2.4397868e+09, -3.8506678e+09, -3.8506678e+09, -2.4397868e+09, 5.8842993e+09, 6.634063e+09, 1.3100372e+09, -7.34655e+07, -1.8223146e+06, 0.0, 0.0, -380184.25, -3.6143e+07, 4.9384064e+07, 1.3100372e+09, 3.8729984e+08, -3.1633203e+09, -3.8506678e+09, -3.8506678e+09, -3.1633203e+09, 3.8729984e+08, 1.3100372e+09, 4.9384064e+07, -3.6143e+07, -380184.25, 0.0, 0.0, -22231.87, -4.2679415e+06, -3.614299e+07, -7.34655e+07, -4.1923712e+08, -9.4884205e+08, -1.0666671e+09, -1.0666671e+09, -9.4884205e+08, -4.1923712e+08, -7.34655e+07, -3.614299e+07, -4.2679415e+06, -22231.87, 0.0, 0.0, -72.33799, -22231.871, -380184.12, -1.822314e+06, -5.653407e+06, -9.695291e+06, -1.066667e+07, -1.066667e+07, -9.695291e+06, -5.653407e+06, -1.822314e+06, -380184.12, -22231.871, -72.33799, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    #[rustfmt::skip]
    pub const HARRIS_F32_B3_K3_REPLICATE: [f32; 256] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -12345.683, -135802.38, 358025.25, -2.9753088e+06, -7.111114e+06, -7.111114e+06, -7.111114e+06, -7.111114e+06, -2.9753088e+06, 358025.25, -135802.38, -12345.683, 0.0, 0.0, 0.0, 0.0, -135802.5, 6.1728415e+06, 4.449384e+07, 2.6037052e+07, -2.8444456e+07, -2.8444456e+07, -2.8444456e+07, -2.8444456e+07, 2.6037052e+07, 4.449384e+07, 6.1728415e+06, -135802.5, 0.0, 0.0, 0.0, 0.0, 358025.0, 4.449383e+07, 1.5550622e+08, 1.17395096e+08, -2.8444456e+07, -2.8444456e+07, -2.8444456e+07, -2.8444456e+07, 1.17395096e+08, 1.5550622e+08, 4.449383e+07, 358025.0, 0.0, 0.0, 0.0, 0.0, -2.975309e+06, 2.603704e+07, 1.17395096e+08, 1.0270374e+08, -7.111114e+06, -7.111114e+06, -7.111114e+06, -7.111114e+06, 1.0270374e+08, 1.17395096e+08, 2.603704e+07, -2.975309e+06, 0.0, 0.0, 0.0, 0.0, -7.111114e+06, -2.8444456e+07, -2.8444456e+07, -7.111114e+06, 0.0, 0.0, 0.0, 0.0, -7.111114e+06, -2.8444456e+07, -2.8444456e+07, -7.111114e+06, 0.0, 0.0, 0.0, 0.0, -7.111114e+06, -2.8444456e+07, -2.8444456e+07, -7.111114e+06, 0.0, 0.0, 0.0, 0.0, -7.111114e+06, -2.8444456e+07, -2.8444456e+07, -7.111114e+06, 0.0, 0.0, 0.0, 0.0, -7.111114e+06, -2.8444456e+07, -2.8444456e+07, -7.111114e+06, 0.0, 0.0, 0.0, 0.0, -7.111114e+06, -2.8444456e+07, -2.8444456e+07, -7.111114e+06, 0.0, 0.0, 0.0, 0.0, -7.111114e+06, -2.8444456e+07, -2.8444456e+07, -7.111114e+06, 0.0, 0.0, 0.0, 0.0, -7.111114e+06, -2.8444456e+07, -2.8444456e+07, -7.111114e+06, 0.0, 0.0, 0.0, 0.0, -2.975309e+06, 2.603704e+07, 1.17395096e+08, 1.0270374e+08, -7.111114e+06, -7.111114e+06, -7.111114e+06, -7.111114e+06, 1.0270374e+08, 1.17395096e+08, 2.603704e+07, -2.975309e+06, 0.0, 0.0, 0.0, 0.0, 358025.0, 4.449383e+07, 1.5550622e+08, 1.17395096e+08, -2.8444456e+07, -2.8444456e+07, -2.8444456e+07, -2.8444456e+07, 1.17395096e+08, 1.5550622e+08, 4.449383e+07, 358025.0, 0.0, 0.0, 0.0, 0.0, -135802.5, 6.1728415e+06, 4.449384e+07, 2.6037052e+07, -2.8444456e+07, -2.8444456e+07, -2.8444456e+07, -2.8444456e+07, 2.6037052e+07, 4.449384e+07, 6.1728415e+06, -135802.5, 0.0, 0.0, 0.0, 0.0, -12345.683, -135802.38, 358025.25, -2.9753088e+06, -7.111114e+06, -7.111114e+06, -7.111114e+06, -7.111114e+06, -2.9753088e+06, 358025.25, -135802.38, -12345.683, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    #[rustfmt::skip]
    pub const HARRIS_F32_B2_EVEN: [f32; 256] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -62500.0, -687500.0, -4.3125e+06, -1.6e+07, -1.6e+07, -1.6e+07, -1.6e+07, -1.6e+07, -4.3125e+06, -687500.0, -62500.0, 0.0, 0.0, 0.0, 0.0, 0.0, -687500.0, 3.125e+07, 8.28125e+07, -6.4e+07, -6.4e+07, -6.4e+07, -6.4e+07, -6.4e+07, 8.28125e+07, 3.125e+07, -687500.0, 0.0, 0.0, 0.0, 0.0, 0.0, -4.3125e+06, 8.28125e+07, 1.734375e+08, -1.6e+07, -1.6e+07, -1.6e+07, -1.6e+07, -1.6e+07, 1.734375e+08, 8.28125e+07, -4.3125e+06, 0.0, 0.0, 0.0, 0.0, 0.0, -1.6e+07, -6.4e+07, -1.6e+07, 0.0, 0.0, 0.0, 0.0, 0.0, -1.6e+07, -6.4e+07, -1.6e+07, 0.0, 0.0, 0.0, 0.0, 0.0, -1.6e+07, -6.4e+07, -1.6e+07, 0.0, 0.0, 0.0, 0.0, 0.0, -1.6e+07, -6.4e+07, -1.6e+07, 0.0, 0.0, 0.0, 0.0, 0.0, -1.6e+07, -6.4e+07, -1.6e+07, 0.0, 0.0, 0.0, 0.0, 0.0, -1.6e+07, -6.4e+07, -1.6e+07, 0.0, 0.0, 0.0, 0.0, 0.0, -1.6e+07, -6.4e+07, -1.6e+07, 0.0, 0.0, 0.0, 0.0, 0.0, -1.6e+07, -6.4e+07, -1.6e+07, 0.0, 0.0, 0.0, 0.0, 0.0, -1.6e+07, -6.4e+07, -1.6e+07, 0.0, 0.0, 0.0, 0.0, 0.0, -1.6e+07, -6.4e+07, -1.6e+07, 0.0, 0.0, 0.0, 0.0, 0.0, -4.3125e+06, 8.28125e+07, 1.734375e+08, -1.6e+07, -1.6e+07, -1.6e+07, -1.6e+07, -1.6e+07, 1.734375e+08, 8.28125e+07, -4.3125e+06, 0.0, 0.0, 0.0, 0.0, 0.0, -687500.0, 3.125e+07, 8.28125e+07, -6.4e+07, -6.4e+07, -6.4e+07, -6.4e+07, -6.4e+07, 8.28125e+07, 3.125e+07, -687500.0, 0.0, 0.0, 0.0, 0.0, 0.0, -62500.0, -687500.0, -4.3125e+06, -1.6e+07, -1.6e+07, -1.6e+07, -1.6e+07, -1.6e+07, -4.3125e+06, -687500.0, -62500.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    #[rustfmt::skip]
    pub const MIN_EIGEN_U8_B3_K3: [f32; 256] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0014658701, 0.00577081, 0.0033160448, 0.0, 0.0, 0.0, 0.0, 0.0033160448, 0.00577081, 0.0014658701, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0014658701, 0.017087445, 0.057125814, 0.034399882, 0.0, 0.0, 0.0, 0.0, 0.034399882, 0.057125814, 0.017087445, 0.0014658701, 0.0, 0.0, 0.0, 0.0, 0.00577081, 0.057125814, 0.15378702, 0.100546405, 0.0, 0.0, 0.0, 0.0, 0.100546405, 0.15378702, 0.057125814, 0.00577081, 0.0, 0.0, 0.0, 0.0, 0.0033160448, 0.034399882, 0.100546405, 0.13669957, 0.0, 0.0, 0.0, 0.0, 0.13669957, 0.100546405, 0.034399882, 0.0033160448, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0033160448, 0.034399882, 0.100546405, 0.13669957, 0.0, 0.0, 0.0, 0.0, 0.13669957, 0.100546405, 0.034399882, 0.0033160448, 0.0, 0.0, 0.0, 0.0, 0.00577081, 0.057125814, 0.15378702, 0.100546405, 0.0, 0.0, 0.0, 0.0, 0.100546405, 0.15378702, 0.057125814, 0.00577081, 0.0, 0.0, 0.0, 0.0, 0.0014658701, 0.017087445, 0.057125814, 0.034399882, 0.0, 0.0, 0.0, 0.0, 0.034399882, 0.057125814, 0.017087445, 0.0014658701, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0014658701, 0.00577081, 0.0033160448, 0.0, 0.0, 0.0, 0.0, 0.0033160448, 0.00577081, 0.0014658701, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    #[rustfmt::skip]
    pub const MIN_EIGEN_F32_B5_K3: [f32; 256] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 34.314575, 135.08899, 160.39221, 171.57275, 87.52173, 0.0, 0.0, 87.52173, 171.57275, 160.39221, 135.08899, 34.314575, 0.0, 0.0, 0.0, 34.314575, 400.0, 1337.2583, 1622.2913, 1740.356, 894.9292, 0.0, 0.0, 894.9292, 1740.356, 1622.2913, 1337.2583, 400.0, 34.314575, 0.0, 0.0, 135.08899, 1337.2583, 3600.0, 4537.2583, 4822.291, 2481.1768, 0.0, 0.0, 2481.1768, 4822.291, 4537.2583, 3600.0, 1337.2583, 135.08899, 0.0, 0.0, 160.39221, 1622.2913, 4537.2583, 6800.0, 7737.2583, 4063.3345, 0.0, 0.0, 4063.3345, 7737.2583, 6800.0, 4537.2583, 1622.2913, 160.39221, 0.0, 0.0, 171.57275, 1740.356, 4822.291, 7737.2583, 10000.0, 5639.2983, 0.0, 0.0, 5639.2983, 10000.0, 7737.2583, 4822.291, 1740.356, 171.57275, 0.0, 0.0, 87.52173, 894.9292, 2481.1768, 4063.3345, 5639.2983, 6400.0, 0.0, 0.0, 6400.0, 5639.2983, 4063.3345, 2481.1768, 894.9292, 87.52173, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 87.52173, 894.9292, 2481.1768, 4063.3345, 5639.2983, 6400.0, 0.0, 0.0, 6400.0, 5639.2983, 4063.3345, 2481.1768, 894.9292, 87.52173, 0.0, 0.0, 171.57275, 1740.356, 4822.291, 7737.2583, 10000.0, 5639.2983, 0.0, 0.0, 5639.2983, 10000.0, 7737.2583, 4822.291, 1740.356, 171.57275, 0.0, 0.0, 160.39221, 1622.2913, 4537.2583, 6800.0, 7737.2583, 4063.3345, 0.0, 0.0, 4063.3345, 7737.2583, 6800.0, 4537.2583, 1622.2913, 160.39221, 0.0, 0.0, 135.08899, 1337.2583, 3600.0, 4537.2583, 4822.291, 2481.1768, 0.0, 0.0, 2481.1768, 4822.291, 4537.2583, 3600.0, 1337.2583, 135.08899, 0.0, 0.0, 34.314575, 400.0, 1337.2583, 1622.2913, 1740.356, 894.9292, 0.0, 0.0, 894.9292, 1740.356, 1622.2913, 1337.2583, 400.0, 34.314575, 0.0, 0.0, 0.0, 34.314575, 135.08899, 160.39221, 171.57275, 87.52173, 0.0, 0.0, 87.52173, 171.57275, 160.39221, 135.08899, 34.314575, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    #[rustfmt::skip]
    pub const PRE_CORNER_U8_K3: [f32; 256] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.090462945, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.090462945, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.090462945, -0.54277766, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.54277766, -0.090462945, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.090462945, -0.54277766, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.54277766, -0.090462945, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.090462945, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.090462945, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    #[rustfmt::skip]
    pub const PRE_CORNER_F32_K5: [f32; 256] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -39062.5, -429687.5, -468750.0, 0.0, 0.0, 0.0, 0.0, -468750.0, -429687.5, -39062.5, 0.0, 0.0, 0.0, 0.0, 0.0, -39062.5, -3.515625e+06, -2.3203126e+07, -2.1679686e+07, 0.0, 0.0, 0.0, 0.0, -2.1679686e+07, -2.3203126e+07, -3.515625e+06, -39062.5, 0.0, 0.0, 0.0, 0.0, -429687.5, -2.3203126e+07, -8.507813e+07, -5.2851564e+07, 0.0, 0.0, 0.0, 0.0, -5.2851564e+07, -8.507813e+07, -2.3203126e+07, -429687.5, 0.0, 0.0, 0.0, 0.0, -468750.0, -2.1679686e+07, -5.2851564e+07, -1.40625e+07, 0.0, 0.0, 0.0, 0.0, -1.40625e+07, -5.2851564e+07, -2.1679686e+07, -468750.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -468750.0, -2.1679686e+07, -5.2851564e+07, -1.40625e+07, 0.0, 0.0, 0.0, 0.0, -1.40625e+07, -5.2851564e+07, -2.1679686e+07, -468750.0, 0.0, 0.0, 0.0, 0.0, -429687.5, -2.3203126e+07, -8.507813e+07, -5.2851564e+07, 0.0, 0.0, 0.0, 0.0, -5.2851564e+07, -8.507813e+07, -2.3203126e+07, -429687.5, 0.0, 0.0, 0.0, 0.0, -39062.5, -3.515625e+06, -2.3203126e+07, -2.1679686e+07, 0.0, 0.0, 0.0, 0.0, -2.1679686e+07, -2.3203126e+07, -3.515625e+06, -39062.5, 0.0, 0.0, 0.0, 0.0, 0.0, -39062.5, -429687.5, -468750.0, 0.0, 0.0, 0.0, 0.0, -468750.0, -429687.5, -39062.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    #[rustfmt::skip]
    pub const MIXED_HARRIS_U8_B3_K3: [f32; 256] = [-5.449063e-09, -5.449063e-09, -1.2260391e-08, -1.2260391e-08, -1.2260391e-08, -1.2260391e-08, -1.2260391e-08, -1.2260391e-08, -1.2260391e-08, -1.2260391e-08, -1.2260391e-08, -1.2260391e-08, -1.2260391e-08, -1.2260391e-08, -5.449063e-09, -5.449063e-09, -5.449063e-09, -5.449063e-09, -1.2260391e-08, -1.2260391e-08, -1.2260391e-08, -1.2260391e-08, -1.2260391e-08, -1.2260391e-08, -1.2260391e-08, -1.2260391e-08, -1.2260391e-08, -1.2260391e-08, -1.2260391e-08, -1.2260391e-08, -5.449063e-09, -5.449063e-09, -5.449063e-09, -5.449063e-09, -1.6136403e-07, 3.6708989e-06, 6.2780804e-05, -0.00013400677, -0.00037118088, -0.00037118088, -0.00037118085, -0.00037118085, -0.00014788395, 1.6278398e-05, -2.4512756e-06, 3.8292507e-07, -5.449063e-09, -5.449063e-09, -5.449063e-09, -5.449063e-09, -1.325897e-05, 0.00036978064, 0.002716743, 0.001554131, -0.0015870385, -0.0015870385, -0.0015870383, -0.0015870383, 0.0014505504, 0.0023749806, 0.0003510603, -1.4674788e-06, -5.449063e-09, -5.449063e-09, -5.449063e-09, -5.449063e-09, 3.0498486e-06, 0.0026790202, 0.009507548, 0.0071723983, -0.0015870385, -0.0015870385, -0.0015870383, -0.0015870383, 0.006202819, 0.008177941, 0.002380069, 3.3362885e-05, -5.449063e-09, -5.449063e-09, -5.449063e-09, -5.449063e-09, -0.00021817544, 0.0014839647, 0.00709696, 0.0062738652, -0.00037118088, -0.00037118088, -0.00037118085, -0.00037118085, 0.0054337895, 0.0062393183, 0.0014550778, -0.00013046632, -5.449063e-09, -5.449063e-09, -5.449063e-09, -5.449063e-09, -0.00048083614, -0.0019136446, -0.0019136446, -0.00048083614, -1.2260391e-08, -1.2260391e-08, -1.2260391e-08, -1.2260391e-08, -0.00034162676, -0.0013583329, -0.0013583329, -0.00034162676, -5.449063e-09, -5.449063e-09, -5.449063e-09, -5.449063e-09, -0.00048083614, -0.0019136446, -0.0019136446, -0.00048083614, -1.2260391e-08, -1.2260391e-08, -1.2260391e-08, -1.2260391e-08, -0.00034162676, -0.0013583329, -0.0013583329, -0.00034162676, -5.449063e-09, -5.449063e-09, -5.449063e-09, -5.449063e-09, -0.00048083614, -0.0019136446, -0.0019136446, -0.00048083614, -1.2260391e-08, -1.2260391e-08, -1.2260391e-08, -1.2260391e-08, -0.00034162676, -0.0013583329, -0.0013583329, -0.00034162676, -5.449063e-09, -5.449063e-09, -5.449063e-09, -5.449063e-09, -0.00048083614, -0.0019136446, -0.0019136446, -0.00048083614, -1.2260391e-08, -1.2260391e-08, -1.2260391e-08, -1.2260391e-08, -0.00034162676, -0.0013583329, -0.0013583329, -0.00034162676, -5.449063e-09, -5.449063e-09, -5.449063e-09, -5.449063e-09, -0.00021817544, 0.0014839647, 0.00709696, 0.0062738652, -0.00037118088, -0.00037118088, -0.00037118085, -0.00037118085, 0.0054337895, 0.0062393183, 0.0014550778, -0.00013046632, -5.449063e-09, -5.449063e-09, -5.449063e-09, -5.449063e-09, 3.0498486e-06, 0.0026790202, 0.009507548, 0.0071723983, -0.0015870385, -0.0015870385, -0.0015870383, -0.0015870383, 0.006202819, 0.008177941, 0.002380069, 3.3362885e-05, -5.449063e-09, -5.449063e-09, -5.449063e-09, -5.449063e-09, -1.325897e-05, 0.00036978064, 0.002716743, 0.001554131, -0.0015870385, -0.0015870385, -0.0015870383, -0.0015870383, 0.0014505504, 0.0023749806, 0.0003510603, -1.4674788e-06, -5.449063e-09, -5.449063e-09, -5.449063e-09, -5.449063e-09, -1.6136403e-07, 3.6708989e-06, 6.2780804e-05, -0.00013400677, -0.00037118088, -0.00037118088, -0.00037118085, -0.00037118085, -0.00014788395, 1.6278398e-05, -2.4512756e-06, 3.8292507e-07, -5.449063e-09, -5.449063e-09, -5.449063e-09, -5.449063e-09, -1.2260391e-08, -1.2260391e-08, -1.2260391e-08, -1.2260391e-08, -1.2260391e-08, -1.2260391e-08, -1.2260391e-08, -1.2260391e-08, -1.2260391e-08, -1.2260391e-08, -1.2260391e-08, -1.2260391e-08, -5.449063e-09, -5.449063e-09, -5.449063e-09, -5.449063e-09, -1.2260391e-08, -1.2260391e-08, -1.2260391e-08, -1.2260391e-08, -1.2260391e-08, -1.2260391e-08, -1.2260391e-08, -1.2260391e-08, -1.2260391e-08, -1.2260391e-08, -1.2260391e-08, -1.2260391e-08, -5.449063e-09, -5.449063e-09];
    #[rustfmt::skip]
    pub const MIXED_MIN_EIGEN_U8_B3_K3: [f32; 256] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.00019576494, 0.0012801783, 0.0036839135, 0.002115056, 0.00036840513, 0.00036840513, 0.00036840513, 0.00036840513, 0.0018643737, 0.0027191956, 0.0009018965, 0.00027487823, 0.0, 0.0, 0.0, 0.0, 0.00069406256, 0.0085136965, 0.028905142, 0.017295413, 0.0001842156, 0.0001842156, 0.00018420815, 0.00018420815, 0.016700357, 0.027240235, 0.008539999, 0.0008818032, 0.0, 0.0, 0.0, 0.0, 0.0027606022, 0.027678318, 0.07517355, 0.051636904, 0.0001842156, 0.0001842156, 0.00018420815, 0.00018420815, 0.04685832, 0.07509953, 0.028380457, 0.0029211286, 0.0, 0.0, 0.0, 0.0, 0.0016175695, 0.016812846, 0.04879529, 0.0668714, 0.00036840513, 0.00036840513, 0.00036840513, 0.00036840513, 0.066813946, 0.049781468, 0.01691129, 0.0016370155, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0016175695, 0.016812846, 0.04879529, 0.0668714, 0.00036840513, 0.00036840513, 0.00036840513, 0.00036840513, 0.066813946, 0.049781468, 0.01691129, 0.0016370155, 0.0, 0.0, 0.0, 0.0, 0.0027606022, 0.027678318, 0.07517355, 0.051636904, 0.0001842156, 0.0001842156, 0.00018420815, 0.00018420815, 0.04685832, 0.07509953, 0.028380457, 0.0029211286, 0.0, 0.0, 0.0, 0.0, 0.00069406256, 0.0085136965, 0.028905142, 0.017295413, 0.0001842156, 0.0001842156, 0.00018420815, 0.00018420815, 0.016700357, 0.027240235, 0.008539999, 0.0008818032, 0.0, 0.0, 0.0, 0.0, 0.00019576494, 0.0012801783, 0.0036839135, 0.002115056, 0.00036840513, 0.00036840513, 0.00036840513, 0.00036840513, 0.0018643737, 0.0027191956, 0.0009018965, 0.00027487823, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    #[rustfmt::skip]
    pub const ASYM_HARRIS_F32_B3_K3_CONSTANT: [f32; 99] = [7901.0293, 13714.871, -7965.8657, 4652.4146, 10066.719, 2526.8154, 440.17877, -4.7387667, -4.7387667, 39.58022, 22.829998, 26465.31, 44692.09, -7965.8657, 25081.766, 36367.926, 13326.992, 1493.238, -4.7387667, -4.7387667, 68.44062, 39.58022, 15463.646, 27695.979, -1213.1239, 17520.797, 20027.08, 4441.8027, -507.5744, 0.0, 0.0, -4.7387667, -4.7387667, 15463.646, 27695.979, -1213.1239, 17520.797, 20027.08, 4447.1733, -502.0531, -3.7998147, -40.300278, 2806.3706, 2124.838, 20600.469, 35815.066, -4852.4956, 20027.078, 26528.664, 7602.4307, 73.60828, -51.891083, 2232.3113, 36012.84, 24907.498, 6902.2773, 12816.259, -4852.4956, 4441.8027, 7590.449, 1094.1543, -6.684067, 36.11847, 15549.136, 83272.484, 58626.715, 994.6144, 1601.1766, -1213.1239, -507.57434, 61.077515, 30.776596, 8.633228, 950.8517, 28198.2, 74956.75, 53106.645, 39.58022, 68.44062, -4.7387667, -4.7387667, -4.7387667, 15.538136, 28.250195, 3270.6086, 24001.39, 94858.61, 66520.58, 22.829998, 39.58022, -4.7387667, -4.7387667, -4.7387667, 8.300034, 15.066944, 794.33026, 2803.422, 41278.367, 32103.889];
    #[rustfmt::skip]
    pub const ASYM_EIGEN_F32_B3_K3_REPLICATE: [f32; 594] = [522.4489, 0.0, 0.0, 1.0, -1.0, 0.0, 522.4489, 0.0, 0.0, 1.0, -1.0, 0.0, 522.4489, 0.0, 0.0, 1.0, -1.0, 0.0, 453.42087, 32.746914, -0.13048363, 0.9914505, -0.9914505, -0.13048363, 306.2469, 56.56489, -0.30517745, 0.9522955, -0.9522955, -0.30517745, 168.33044, 20.331686, -0.6339889, 0.77334213, -0.77334213, -0.6339889, 48.628117, 2.1655357, -0.90130323, 0.43318874, -0.43318874, -0.90130323, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 348.2993, 0.0, 0.0, 1.0, -1.0, 0.0, 348.2993, 0.0, 0.0, 1.0, -1.0, 0.0, 348.2993, 0.0, 0.0, 1.0, -1.0, 0.0, 306.44205, 85.39468, -0.2010659, 0.9795777, -0.9795777, -0.2010659, 246.71202, 130.61224, -0.7071068, 0.7071067, -0.7071067, -0.7071068, 212.70718, 48.517303, -0.92387956, 0.38268343, -0.38268343, -0.92387956, 96.68612, 4.9011865, -0.9870874, 0.16018225, -0.16018225, -0.9870874, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 174.14964, 0.0, 0.0, 1.0, -1.0, 0.0, 174.14964, 0.0, 0.0, 1.0, -1.0, 0.0, 174.14964, 0.0, 0.0, 1.0, -1.0, 0.0, 181.4059, 116.09977, -0.7071069, 0.7071067, -0.7071067, -0.7071069, 306.44208, 85.39468, -0.9795777, 0.20106587, -0.20106587, -0.9795777, 304.57083, 29.216028, -0.9870875, 0.16018224, -0.16018224, -0.9870875, 149.56462, 2.8163326, -0.99723023, 0.07437623, -0.07437623, -0.99723023, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 174.14964, 0.0, 0.0, 1.0, -1.0, 0.0, 174.14964, 0.0, 0.0, 1.0, -1.0, 0.0, 174.14964, 0.0, 0.0, 1.0, -1.0, 0.0, 181.4059, 116.09977, 0.7071069, 0.7071067, 0.7071067, -0.7071069, 306.44208, 85.39468, 0.9795777, 0.20106587, 0.20106587, -0.9795777, 304.60742, 29.23502, 0.9870721, 0.16027668, 0.16027668, -0.9870721, 149.63342, 2.8612015, 0.9972305, 0.0743728, 0.0743728, -0.9972305, 10.4014635, 0.05516836, 0.7189217, 0.69509107, 0.69509107, -0.7189217, 60.828156, 1.9272195, 0.3861217, 0.92244786, 0.92244786, -0.3861217, 132.02917, 8.2023945, 0.14494827, 0.98943925, 0.98943925, -0.14494827, 202.2605, 5.1623845, 0.047457557, 0.99887323, 0.99887323, -0.047457557, 348.2993, 0.0, 0.0, 1.0, -1.0, 0.0, 348.2993, 0.0, 0.0, 1.0, -1.0, 0.0, 348.2993, 0.0, 0.0, 1.0, -1.0, 0.0, 306.44205, 85.39468, 0.2010659, 0.9795777, 0.9795777, -0.2010659, 246.71202, 130.61224, 0.7071068, 0.7071067, 0.7071067, -0.7071068, 213.08224, 48.525772, 0.92385787, 0.38273573, 0.38273573, -0.92385787, 97.34633, 5.0658116, 0.9872783, 0.15900189, 0.15900189, -0.9872783, 62.99588, 1.8459531, 0.9237076, 0.38309824, 0.38309824, -0.9237076, 192.74869, 21.069052, 0.7076693, 0.7065438, 0.7065438, -0.7076693, 292.7642, 79.30435, 0.36690372, 0.9302589, 0.9302589, -0.36690372, 414.7168, 52.026905, 0.10548946, 0.9944204, 0.9944204, -0.10548946, 348.2993, 0.0, 0.0, 1.0, -1.0, 0.0, 348.2993, 0.0, 0.0, 1.0, -1.0, 0.0, 348.2993, 0.0, 0.0, 1.0, -1.0, 0.0, 304.5708, 29.216028, 0.16018225, 0.9870874, 0.9870874, -0.16018225, 212.70718, 48.517303, 0.38268346, 0.9238795, 0.9238795, -0.38268346, 131.32996, 14.838696, 0.7098217, 0.70438135, 0.70438135, -0.7098217, 43.772842, 1.7401979, 0.9296031, 0.36856213, 0.36856213, -0.9296031, 144.83542, 6.5812554, 0.9840616, 0.17782784, 0.17782784, -0.9840616, 317.49158, 67.66462, 0.91794544, 0.39670664, 0.39670664, -0.91794544, 350.74658, 194.43085, 0.7437708, 0.66843474, 0.66843474, -0.7437708, 416.7829, 139.90642, 0.14544623, 0.9893662, 0.9893662, -0.14544623, 174.14964, 0.0, 0.0, 1.0, -1.0, 0.0, 174.14964, 0.0, 0.0, 1.0, -1.0, 0.0, 174.14964, 0.0, 0.0, 1.0, -1.0, 0.0, 149.5646, 2.8163323, 0.07437624, 0.99723023, 0.99723023, -0.07437624, 96.68611, 4.901186, 0.16018227, 0.9870874, 0.9870874, -0.16018227, 42.7886, 2.6493225, 0.4010567, 0.91605324, 0.91605324, -0.4010567, 8.898914, 1.4517101, 0.8251916, 0.56485295, 0.56485295, -0.8251916, 174.5862, 13.556378, 0.9999317, 0.011685938, 0.011685938, -0.9999317, 391.40744, 96.356766, -0.9999955, 0.002989667, -0.002989667, -0.9999955, 397.30917, 182.7773, -0.99749035, 0.07080229, -0.07080229, -0.99749035, 279.0038, 209.55064, -0.54840493, 0.83621293, -0.83621293, -0.54840493, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.6949341, 0.0014944626, 0.9981447, 0.060886856, 0.060886856, -0.9981447, 3.5827188, 0.10945816, -0.9992313, 0.03920198, -0.03920198, -0.9992313, 129.20877, 14.304274, -0.9914437, 0.13053527, -0.13053527, -0.9914437, 423.89816, 42.20876, -0.9415646, 0.33683243, -0.33683243, -0.9415646, 498.19122, 46.493645, -0.9370673, 0.3491489, -0.3491489, -0.9370673, 455.31897, 29.118736, -0.9110626, 0.412268, -0.412268, -0.9110626, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3.1587648, 0.0010992292, 0.9989617, 0.045558263, 0.045558263, -0.9989617, 3.7747138, 0.075626604, -0.9998778, 0.015633399, -0.015633399, -0.9998778, 53.106884, 13.58699, -0.84961045, 0.52741075, -0.52741075, -0.84961045, 411.62253, 12.550991, -0.8412716, 0.54061276, -0.54061276, -0.8412716, 548.547, 19.464426, -0.8639671, 0.50354826, -0.50354826, -0.8639671, 637.34204, 12.354202, -0.8797567, 0.4754242, -0.4754242, -0.8797567];
    #[rustfmt::skip]
    pub const ASYM_PRE_CORNER_F32_K3_CONSTANT: [f32; 99] = [-6367.347, 0.0, 0.0, 0.0, -4104.956, -6.1035156e-05, 0.0, 0.0, 0.0, 0.0, -209.91252, -20151.602, 0.0, 0.0, 0.0, -13434.401, -2239.0674, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -20151.602, 0.0, 0.0, 0.0, -13434.401, -2239.0674, 0.0, -0.3928578, 89.85504, -4856.64, -4854.9307, -3358.6003, 0.0, 0.0, 0.0, -2239.067, -6.1035156e-05, -1.6071417, -3.9489832, -3373.661, -26847.28, -33167.766, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.11152156, -2.2827945, 26.868021, -26.87179, -21.03715, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.13119522, -2.5779874, -4084.058, -19599.3, -13498.044, -209.91252, 0.0, 0.0, 0.0, 0.0, 0.0, 38.85679, -270.7183, 1179.4451, 2621.1367, -29181.574];
    #[rustfmt::skip]
    pub const ASYM_HARRIS_U8_B2_K3: [f32; 99] = [-0.0015499563, -0.0015499563, -0.0015499563, -0.0015499563, 0.007047456, 0.0024278623, -0.00014530832, 0.0, 0.0, 0.0, 0.0, -0.0015499563, -0.0015499563, -0.0015499563, -0.0015499563, 0.007047456, 0.0024278623, -0.00014530832, 0.0, 0.0, 0.0, 0.0, -0.0015499563, -0.0015499563, -0.0015499563, -0.0015499563, 0.01680128, 0.008022235, -0.0004177615, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.0015499556, -0.0061998223, -0.0015499556, 0.0, 0.0, 0.0, 0.0, -0.0015499563, -0.0015499563, -0.0015499563, -0.0015499563, 0.01680128, 0.008022235, -0.00041317276, 7.387069e-09, -1.079946e-05, -0.00012486675, -0.0008503649, -0.006199825, -0.006199825, -0.006199825, -0.006199825, 0.008022233, 0.0030272594, -6.807654e-05, 1.9940012e-07, -0.00014698267, 0.006223225, 0.017218828, -0.0015499563, -0.0015499563, -0.0015499563, -0.0015499563, -0.0004177619, -6.659972e-05, -9.300111e-07, 2.9707715e-07, -0.0010183877, 0.015953694, 0.036219098, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -2.8406308e-07, -3.1973173e-08, 0.00015810085, 0.009849697, 0.019182656, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -4.2651138e-07, -3.5882368e-07, -0.00014269866, 0.0038515092, 0.018317068];
    #[rustfmt::skip]
    pub const ASYM_MIN_EIGEN_U8_B2_K3: [f32; 99] = [0.0, 0.0, 0.0, 0.0, 0.050339706, 0.022008747, 0.001794979, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.050339706, 0.022008747, 0.001794979, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0984237, 0.04106848, 0.0038796365, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0984237, 0.04106848, 0.0039153025, 7.6057186e-05, 9.3510374e-05, 0.0031721666, 0.0057131127, 0.0, 0.0, 0.0, 0.0, 0.041068465, 0.02460593, 0.0021251962, 0.00023955619, 0.0031154864, 0.03507307, 0.060091212, 0.0, 0.0, 0.0, 0.0, 0.0038796365, 0.0021108575, 0.0005113231, 0.00023838063, 0.0053210333, 0.057038695, 0.14146334, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.1222437e-07, 0.00016005756, 0.010127895, 0.043379664, 0.079124466, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4.631933e-06, 8.51145e-05, 0.0023880117, 0.028178558, 0.07570054];
    #[rustfmt::skip]
    pub const ASYM_HARRIS_U8_B4_K3: [f32; 99] = [-0.0015499563, -0.0015499563, -0.0015499563, 0.0072934213, 0.011314375, 0.006434436, 0.0013607529, -5.676109e-05, 0.0, 0.0, 0.0, -0.0015499563, -0.0015499563, -0.0015499563, 0.0072934213, 0.011314375, 0.006434436, 0.0013607529, -5.676109e-05, 0.0, 0.0, 0.0, -0.00038748907, -0.00038748907, -0.00038748907, 0.004890535, 0.006950962, 0.003920677, 0.0008419564, -0.00011503576, 0.0, 0.0, 0.0, -0.0015499563, -0.0015499563, -0.0015499563, 0.010936348, 0.01666354, 0.010114867, 0.0033709384, 0.00012343258, -7.187111e-06, 2.789394e-05, -2.3559842e-06, -0.0015499563, -0.0015499563, -0.0015499563, 0.00868104, 0.013412265, 0.007984182, 0.002357402, 7.339896e-05, 0.00040306058, 0.0029500385, 0.004629894, -0.0015499563, -0.0015499563, -0.0015499563, 0.004815232, 0.00797531, 0.004792093, 0.0013885126, 3.8967526e-05, 0.0028039329, 0.010174061, 0.018954646, -0.0015499563, -0.0015499563, -0.0015499563, 0.00090098754, 0.002344611, 0.0014156139, 0.00022763401, 0.00050094514, 0.008509709, 0.021328948, 0.04517649, -0.00038748907, -0.00038748907, -0.00038748907, -0.00020471838, -2.2326072e-05, 5.4576325e-05, 2.1240478e-05, 0.00027328767, 0.006013955, 0.015409505, 0.033969007, 0.0, 0.0, 0.0, 0.0, 0.0, -8.6780396e-08, -4.6072557e-08, 4.5458e-05, 0.0017906594, 0.007390974, 0.01478554];
    #[rustfmt::skip]
    pub const ASYM_MIN_EIGEN_U8_B4_K3: [f32; 99] = [0.0, 0.0, 0.0, 0.0522144, 0.08561163, 0.057158317, 0.017103925, 0.0015783682, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0522144, 0.08561163, 0.057158317, 0.017103925, 0.0015783682, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.061796773, 0.060234055, 0.0366382, 0.012670167, 0.0012247525, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0768935, 0.12918112, 0.079981044, 0.030776456, 0.0051531307, 0.00082028564, 0.0030905567, 0.0034919828, 0.0, 0.0, 0.0, 0.06159581, 0.10457519, 0.06978074, 0.025026206, 0.004821781, 0.008954085, 0.030224238, 0.03491102, 0.0, 0.0, 0.0, 0.03751324, 0.069777146, 0.055501614, 0.020778302, 0.004874617, 0.028712504, 0.07926066, 0.09970724, 0.0, 0.0, 0.0, 0.013276957, 0.024948731, 0.021169052, 0.0068905856, 0.00995104, 0.062255826, 0.14656149, 0.20133948, 0.0, 0.0, 0.0, 0.0012914166, 0.0024666227, 0.0032411832, 0.0020693354, 0.0072187223, 0.040865622, 0.091919914, 0.12696083, 0.0, 0.0, 0.0, 0.0, 0.0, 1.9525178e-06, 6.20872e-05, 0.004012689, 0.018573284, 0.044526987, 0.058139727];
    #[rustfmt::skip]
    pub const ASYM_HARRIS_U8_B3_SCHARR: [f32; 99] = [-0.04408764, -0.04408764, -0.04408764, 0.1282829, 0.17367011, 0.0207794, -0.0025687583, 0.0, 0.0, 0.0, 0.0, -0.01102191, -0.01102191, -0.01102191, 0.10895018, 0.13236523, 0.03384736, -0.0029001874, 0.0, 0.0, 0.0, 0.0, -0.01102191, -0.01102191, -0.01102191, 0.16864733, 0.1956596, 0.04872952, -0.0067440574, 0.0, 0.0, 0.0, 0.0, -0.01102191, -0.01102191, -0.01102191, 0.16864733, 0.1956596, 0.048757765, -0.0066331634, -5.9528693e-06, -0.0005420202, -0.002416248, -0.0105451755, -0.04408764, -0.04408764, -0.04408764, 0.19565958, 0.26504394, 0.08588055, -0.0010284712, -0.0007012092, 0.045059998, 0.18222676, 0.14834258, -0.04408764, -0.04408764, -0.04408764, 0.048729505, 0.08574657, 0.01960221, -0.00012448285, -0.0040973853, 0.18826373, 0.5584625, 0.6810407, -0.01102191, -0.01102191, -0.01102191, -0.0067440574, -0.0012446144, 0.00029638765, 6.0296603e-05, -0.0022913907, 0.35389125, 0.6941775, 1.1359754, 0.0, 0.0, 0.0, 0.0, 0.0, -2.5011198e-06, -1.525297e-06, -0.00340109, 0.08000354, 0.1394575, 0.28488863, 0.0, 0.0, 0.0, 0.0, 0.0, -3.010066e-06, -1.5413673e-06, -0.0039916653, 0.050289106, 0.1557047, 0.29241508];
    #[rustfmt::skip]
    pub const ASYM_MIN_EIGEN_U8_B3_SCHARR: [f32; 99] = [0.0, 0.0, 0.0, 0.18415833, 0.26498896, 0.06297693, 0.0011346638, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.2524529, 0.24426547, 0.0846158, 0.0038683563, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.34995094, 0.2662307, 0.09741384, 0.0046096444, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.34995094, 0.2662307, 0.09744531, 0.004876271, 0.0002717534, 0.0054328293, 0.012615457, 0.0072830915, 0.0, 0.0, 0.0, 0.2662306, 0.4183007, 0.17087984, 0.009470969, 0.0043828413, 0.106384456, 0.24836561, 0.17752331, 0.0, 0.0, 0.0, 0.09741384, 0.17084803, 0.069466844, 0.004905626, 0.009534508, 0.2515951, 0.5934211, 0.56291854, 0.0, 0.0, 0.0, 0.0046096146, 0.008566543, 0.008190572, 0.004526929, 0.021048337, 0.36448428, 0.67018825, 0.989978, 0.0, 0.0, 0.0, 0.0, 0.0, 7.148832e-06, 0.00031325454, 0.009754002, 0.12464726, 0.1775291, 0.260247, 0.0, 0.0, 0.0, 0.0, 0.0, 6.4675696e-06, 0.00032515684, 0.0014689416, 0.09915823, 0.18544191, 0.24521166];
    #[rustfmt::skip]
    pub const ASYM_HARRIS_U8_B3_K0: [f32; 99] = [-0.70540226, -0.70540226, -0.70540226, 2.0525265, 2.7787218, 0.3324704, -0.041100133, 0.0, 0.0, 0.0, 0.0, -0.17635056, -0.17635056, -0.17635056, 1.7432029, 2.1178436, 0.5415578, -0.046403, 0.0, 0.0, 0.0, 0.0, -0.17635056, -0.17635056, -0.17635056, 2.6983573, 3.1305535, 0.7796723, -0.10790492, 0.0, 0.0, 0.0, 0.0, -0.17635056, -0.17635056, -0.17635056, 2.6983573, 3.1305535, 0.78012425, -0.106130615, -9.524591e-05, -0.008672323, -0.038659967, -0.16872281, -0.70540226, -0.70540226, -0.70540226, 3.1305532, 4.240703, 1.3740888, -0.016455539, -0.011219347, 0.72095996, 2.9156282, 2.3734813, -0.70540226, -0.70540226, -0.70540226, 0.7796721, 1.3719451, 0.31363535, -0.0019917255, -0.065558165, 3.0122197, 8.9354, 10.896651, -0.17635056, -0.17635056, -0.17635056, -0.10790492, -0.01991383, 0.0047422023, 0.00096474565, -0.03666225, 5.66226, 11.10684, 18.175606, 0.0, 0.0, 0.0, 0.0, 0.0, -4.0017916e-05, -2.4404751e-05, -0.05441744, 1.2800566, 2.23132, 4.558218, 0.0, 0.0, 0.0, 0.0, 0.0, -4.8161055e-05, -2.4661877e-05, -0.063866645, 0.8046257, 2.4912753, 4.6786413];
    #[rustfmt::skip]
    pub const ASYM_MIN_EIGEN_U8_B3_K0: [f32; 99] = [0.0, 0.0, 0.0, 0.7366333, 1.0599558, 0.2519077, 0.0045386553, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0098116, 0.97706187, 0.3384632, 0.015473425, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.3998038, 1.0649228, 0.38965535, 0.018438578, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.3998038, 1.0649228, 0.38978124, 0.019505084, 0.0010870136, 0.021731317, 0.05046183, 0.029132366, 0.0, 0.0, 0.0, 1.0649225, 1.6732028, 0.68351936, 0.037883878, 0.017531365, 0.42553782, 0.99346244, 0.71009326, 0.0, 0.0, 0.0, 0.38965535, 0.6833921, 0.27786738, 0.019622505, 0.038138032, 1.0063804, 2.3736844, 2.2516742, 0.0, 0.0, 0.0, 0.018438458, 0.034266174, 0.03276229, 0.018107716, 0.08419335, 1.4579371, 2.680753, 3.959912, 0.0, 0.0, 0.0, 0.0, 0.0, 2.8595328e-05, 0.0012530182, 0.03901601, 0.49858904, 0.7101164, 1.040988, 0.0, 0.0, 0.0, 0.0, 0.0, 2.5870278e-05, 0.0013006274, 0.0058757663, 0.3966329, 0.74176764, 0.98084664];
    #[rustfmt::skip]
    pub const ASYM_HARRIS_U8_B3_K1: [f32; 99] = [-0.0027554776, -0.0027554776, -0.0027554776, 0.010409579, 0.018063683, 0.0048986254, -0.00030616406, 0.0, 0.0, 0.0, 0.0, -0.0006888694, -0.0006888694, -0.0006888694, 0.0076541016, 0.010639203, 0.0038270517, -0.00030616406, 0.0, 0.0, 0.0, 0.0, -0.0006888694, -0.0006888694, -0.0006888694, 0.012552728, 0.016150158, 0.005817118, -0.00068886904, 0.0, 0.0, 0.0, 0.0, -0.0006888694, -0.0006888694, -0.0006888694, 0.012552728, 0.016150158, 0.005817118, -0.00064843846, -2.7472476e-08, -0.00022353759, -0.00065489125, -0.0016222773, -0.0027554776, -0.0027554776, -0.0027554776, 0.016150156, 0.023804259, 0.010661468, -0.00024492707, -9.687021e-05, 0.012227625, 0.023109024, 0.021466281, -0.0027554776, -0.0027554776, -0.0027554776, 0.005817117, 0.010639203, 0.004576797, -4.5703888e-05, -0.00047643716, 0.027753051, 0.0513621, 0.06677558, -0.0006888694, -0.0006888694, -0.0006888694, -0.0006888694, -0.00030616415, -1.5773432e-05, 6.082949e-07, -0.0013372273, 0.058002267, 0.07642709, 0.13604139, 0.0, 0.0, 0.0, 0.0, 0.0, -1.7326418e-07, -5.5656358e-08, -0.0007435228, 0.021659035, 0.021651484, 0.041957095, 0.0, 0.0, 0.0, 0.0, 0.0, -2.0628339e-07, -4.7470138e-08, -0.00074441766, 0.032262586, 0.032246478, 0.028542515];
    #[rustfmt::skip]
    pub const ASYM_MIN_EIGEN_U8_B3_K1: [f32; 99] = [0.0, 0.0, 0.0, 0.05124913, 0.08748773, 0.033417344, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.060452536, 0.06936844, 0.030499287, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.08748773, 0.0771612, 0.035319574, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.08748773, 0.0771612, 0.035319574, 0.0003349185, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.07716121, 0.13123159, 0.06941737, 0.00082595646, 0.0012448356, 0.07460304, 0.101643145, 0.07074839, 0.0, 0.0, 0.0, 0.03531955, 0.06936842, 0.044156272, 0.0008811299, 0.0016963631, 0.118163235, 0.189281, 0.1704901, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0015122406, 0.00035968388, 0.001064539, 0.1832586, 0.2379672, 0.3754367, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 9.809004e-05, 0.00014553219, 0.08288847, 0.08297655, 0.11663596, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.00010411476, 0.00014390796, 0.099375874, 0.09941426, 0.07444191];
    #[rustfmt::skip]
    pub const ASYM_HARRIS_U8_B3_K5: [f32; 99] = [-0.04408764, -0.04408764, 0.005538918, 0.30228332, 0.24698362, 0.006272793, -0.013175746, -0.00015979056, 0.0, 0.0, 0.0, -0.017221734, -0.017221734, 0.020316357, 0.24061894, 0.17100698, -0.024063565, -0.020700626, -0.00023834509, 0.0, 0.0, 0.0, -0.024799298, -0.024799298, 0.043524347, 0.48114207, 0.45264173, 0.07642205, -0.020608762, 0.00028055056, -4.635119e-05, -8.4284664e-05, -0.00028596533, -0.0833532, -0.0833532, 0.04005289, 0.85315174, 0.9028851, 0.2526881, -0.0009624809, 0.004232942, -0.0036524385, 0.023580194, 6.7308545e-05, -0.24868184, -0.24868184, -0.115694165, 0.7040222, 0.75301564, 0.18407932, 0.0038730446, -0.00013115164, 0.03494831, 0.502975, 0.42205605, -0.24868184, -0.24868184, -0.18951559, 0.13481629, 0.17794931, 0.023847807, 0.00072392216, 0.023087591, 0.4738159, 1.6563536, 1.9672148, -0.06888694, -0.06888694, -0.059973247, -0.017581929, 0.0014580339, -0.0011873939, 0.002690983, 0.037859138, 0.69689214, 1.7857141, 2.4774597, -0.0006888694, -0.0006888694, -0.0006211531, -0.0003289387, -4.8478818e-05, 6.9841655e-05, 7.7154924e-05, -0.030632433, -0.065618575, 0.16353601, 0.25177974, 0.0, 0.0, 0.0, 0.0, -1.6594609e-07, -1.3407004e-06, -0.00020272219, -0.03061573, -0.107135065, 0.2938295, 0.35482955];
    #[rustfmt::skip]
    pub const ASYM_MIN_EIGEN_U8_B3_K5: [f32; 99] = [0.0, 0.0, 0.05048281, 0.34122765, 0.24421853, 0.065672696, 0.009200603, 0.000346981, 0.0, 0.0, 0.0, 0.0, 0.0, 0.06252167, 0.30726227, 0.18518358, 0.053037405, 0.007886261, 0.00029814616, 0.0, 0.0, 0.0, 0.0, 0.0, 0.09576464, 0.5362586, 0.3379718, 0.12773538, 0.022276938, 0.0074696057, 0.00050458126, 0.0026770718, 0.0019822083, 0.0, 0.0, 0.09203732, 0.7719544, 0.596813, 0.22867328, 0.041673362, 0.032511316, 0.012359276, 0.06783417, 0.050525248, 0.0, 0.0, 0.05225396, 0.45578456, 0.5257908, 0.20175004, 0.036556304, 0.022358239, 0.08623946, 0.36982214, 0.29413342, 0.0, 0.0, 0.018475056, 0.1611185, 0.19663888, 0.06782052, 0.018548131, 0.06722212, 0.35071105, 0.93011355, 0.9175909, 0.0, 0.0, 0.0031039119, 0.027230263, 0.03190133, 0.009699851, 0.025860697, 0.08579463, 0.4278466, 0.9743475, 1.2189751, 0.0, 0.0, 0.00011865795, 0.0010480359, 0.001988113, 0.004008608, 0.0048839115, 0.017829478, 0.07791209, 0.17866325, 0.21962953, 0.0, 0.0, 0.0, 0.0, 1.5487894e-06, 5.335384e-05, 0.00062130764, 0.01198709, 0.058314085, 0.23873103, 0.26021373];
    #[rustfmt::skip]
    pub const ASYM_HARRIS_U8_B7_K7: [f32; 99] = [8.06409, 19.80104, 29.61243, 25.777206, 18.998259, 12.786837, 8.336058, 5.9169893, 3.7071993, 0.87952787, 0.04602007, 12.491536, 33.584633, 52.704437, 47.1233, 36.02108, 26.338167, 19.979164, 16.382084, 9.726678, 2.3017766, 0.38510603, 12.3061285, 39.74277, 65.6416, 59.56703, 46.804634, 36.697075, 28.965578, 25.349403, 15.940755, 6.229212, 3.8383572, 8.794118, 32.049973, 54.160984, 49.30227, 39.857986, 34.253384, 27.938076, 25.67918, 20.201893, 15.119514, 13.852095, 6.1880226, 26.196836, 45.42817, 41.638596, 35.118073, 34.544403, 31.61359, 29.758823, 29.023876, 28.72696, 28.520947, 2.7742968, 16.857811, 30.434076, 27.954378, 24.796772, 28.241802, 28.033993, 28.803791, 33.197544, 37.356804, 38.0935, -1.5190973, 6.8844404, 15.148842, 14.152809, 14.840354, 23.692074, 27.32878, 29.82135, 40.260918, 49.80253, 51.6771, -5.0167456, -0.9610195, 3.4501247, 3.984602, 8.62727, 23.26593, 28.192022, 28.833, 40.168037, 51.38205, 53.68048, -6.1453953, -3.9668353, -1.2372084, -0.07264471, 6.242797, 23.17308, 28.042639, 27.660051, 37.778786, 48.25371, 50.424957];
    #[rustfmt::skip]
    pub const ASYM_MIN_EIGEN_U8_B7_K7: [f32; 99] = [1.9074267, 4.2742157, 4.139572, 3.3687353, 2.5832562, 1.8708622, 1.3667078, 1.1250181, 1.0517741, 0.85050213, 0.09362969, 1.8414598, 4.492041, 7.5443873, 6.3126454, 4.8787885, 3.6137688, 2.8096635, 2.5490065, 2.3935294, 0.97722054, 0.27152133, 1.5618906, 3.8099136, 6.752882, 7.421463, 7.0584784, 5.2335606, 3.909093, 3.7216733, 2.8869185, 1.4037049, 0.97254395, 1.2948189, 3.1751142, 5.597763, 6.0806346, 5.9501095, 4.803342, 3.5298543, 3.4837818, 3.0132446, 2.4505959, 2.2965019, 1.0979285, 2.6955338, 4.756803, 5.1893597, 5.380364, 4.90423, 3.8241553, 3.817044, 3.7656446, 3.6991637, 3.6764822, 0.80548716, 2.0194497, 3.544886, 3.8086944, 4.023609, 4.067405, 3.324347, 3.56085, 3.818268, 3.9537802, 3.9730663, 0.4314289, 1.1483526, 2.020423, 2.1391919, 2.568748, 3.587118, 3.2489347, 3.6426175, 4.1824927, 4.4193034, 4.45398, 0.16705513, 0.46469355, 0.8208232, 0.87674284, 1.6440051, 3.7938008, 3.3566923, 3.5058277, 3.84296, 4.016595, 4.045249, 0.0717473, 0.2004757, 0.34657812, 0.37550735, 1.2923043, 3.9691672, 3.3369384, 3.3473423, 3.5123086, 3.6454315, 3.670909];
    #[rustfmt::skip]
    pub const ASYM_EIGEN_U8_B3_K3: [f32; 594] = [0.2624632, 0.0, 0.0, 1.0, -1.0, 0.0, 0.2624632, 0.0, 0.0, 1.0, -1.0, 0.0, 0.2624632, 0.0, 0.0, 1.0, -1.0, 0.0, 0.23781823, 0.046516918, -0.26693356, 0.96371496, -0.96371496, -0.26693356, 0.19775248, 0.06471071, -0.6463749, 0.76302004, -0.76302004, -0.6463749, 0.16084842, 0.014127042, -0.8506508, 0.52573115, -0.52573115, -0.8506508, 0.06469144, 0.00092435157, -0.9637149, 0.2669336, -0.2669336, -0.9637149, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1312316, 0.0, 0.0, 1.0, -1.0, 0.0, 0.1312316, 0.0, 0.0, 1.0, -1.0, 0.0, 0.1312316, 0.0, 0.0, 1.0, -1.0, 0.0, 0.12526235, 0.06611706, -0.47185782, 0.88167465, -0.88167465, -0.47185782, 0.16950746, 0.06014782, -0.94868326, 0.3162278, -0.3162278, -0.94868326, 0.16631639, 0.019595023, -0.97324896, 0.22975294, -0.22975294, -0.97324896, 0.080154665, 0.0018650711, -0.99443513, 0.105350815, -0.105350815, -0.99443513, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1312316, 0.0, 0.0, 1.0, -1.0, 0.0, 0.1312316, 0.0, 0.0, 1.0, -1.0, 0.0, 0.1312316, 0.0, 0.0, 1.0, -1.0, 0.0, 0.13669957, 0.08748773, -0.70710665, 0.70710695, -0.70710695, -0.70710665, 0.23092136, 0.06434971, -0.9795777, 0.2010659, -0.2010659, -0.9795777, 0.22951128, 0.02201593, -0.9870874, 0.16018225, -0.16018225, -0.9870874, 0.11270537, 0.002122265, -0.99723023, 0.07437623, -0.07437623, -0.99723023, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1312316, 0.0, 0.0, 1.0, -1.0, 0.0, 0.1312316, 0.0, 0.0, 1.0, -1.0, 0.0, 0.1312316, 0.0, 0.0, 1.0, -1.0, 0.0, 0.13669957, 0.08748773, 0.70710665, 0.70710695, 0.70710695, -0.70710665, 0.23092136, 0.06434971, 0.9795777, 0.2010659, 0.2010659, -0.9795777, 0.22953883, 0.02203024, 0.9870721, 0.16027671, 0.16027671, -0.9870721, 0.112757206, 0.002156076, 0.9972305, 0.074372806, 0.074372806, -0.9972305, 0.00783809, 4.157288e-05, 0.7189217, 0.695091, 0.695091, -0.7189217, 0.045837454, 0.0014522691, 0.38612163, 0.92244786, 0.92244786, -0.38612163, 0.10510803, 0.005457581, 0.16094293, 0.9869637, 0.9869637, -0.16094293, 0.13854966, 0.0036738701, 0.17989583, 0.9836857, 0.9836857, -0.17989583, 0.2624632, 0.0, 0.0, 1.0, -1.0, 0.0, 0.2624632, 0.0, 0.0, 1.0, -1.0, 0.0, 0.2624632, 0.0, 0.0, 1.0, -1.0, 0.0, 0.2309214, 0.0643497, 0.20106584, 0.9795777, 0.9795777, -0.20106584, 0.18591143, 0.0984237, 0.7071067, 0.7071068, 0.7071068, -0.7071067, 0.16056946, 0.036566906, 0.9238578, 0.38273582, 0.38273582, -0.9238578, 0.073355936, 0.0038173737, 0.9872783, 0.15900189, 0.15900189, -0.9872783, 0.047470957, 0.0013910303, 0.9237076, 0.38309827, 0.38309827, -0.9237076, 0.14524701, 0.015876718, 0.70766926, 0.70654386, 0.70654386, -0.70766926, 0.23601867, 0.05340082, 0.3844203, 0.92315817, 0.92315817, -0.3844203, 0.3136479, 0.040081926, 0.38384303, 0.9233984, 0.9233984, -0.38384303, 0.2624632, 0.0, 0.0, 1.0, -1.0, 0.0, 0.2624632, 0.0, 0.0, 1.0, -1.0, 0.0, 0.2624632, 0.0, 0.0, 1.0, -1.0, 0.0, 0.22951132, 0.022015925, 0.16018222, 0.9870875, 0.9870875, -0.16018222, 0.16028687, 0.036560528, 0.3826834, 0.92387956, 0.92387956, -0.3826834, 0.098964535, 0.011181795, 0.7098217, 0.7043814, 0.7043814, -0.7098217, 0.032985304, 0.0013113369, 0.9296031, 0.36856213, 0.36856213, -0.9296031, 0.109141655, 0.0049593463, 0.9840616, 0.17782791, 0.17782791, -0.9840616, 0.23924781, 0.0509891, 0.9179454, 0.39670676, 0.39670676, -0.9179454, 0.27789792, 0.14032672, 0.70657295, 0.7076402, 0.7076402, -0.70657295, 0.3472376, 0.13529739, 0.589739, 0.8075939, 0.8075939, -0.589739, 0.1312316, 0.0, 0.0, 1.0, -1.0, 0.0, 0.1312316, 0.0, 0.0, 1.0, -1.0, 0.0, 0.1312316, 0.0, 0.0, 1.0, -1.0, 0.0, 0.11270539, 0.002122265, 0.07437622, 0.99723023, 0.99723023, -0.07437622, 0.072858445, 0.0036933196, 0.16018222, 0.9870875, 0.9870875, -0.16018222, 0.032243628, 0.001996415, 0.4010566, 0.9160533, 0.9160533, -0.4010566, 0.0067058327, 0.0010939452, 0.8251916, 0.56485295, 0.56485295, -0.8251916, 0.13156053, 0.0102155, 0.9999317, 0.011685977, 0.011685977, -0.9999317, 0.29494756, 0.07261027, -0.9999955, 0.0029896125, -0.0029896125, -0.9999955, 0.29415888, 0.16330242, -0.999996, 0.0028270853, -0.0028270853, -0.999996, 0.32971776, 0.21551321, -0.9994421, 0.033399146, -0.033399146, -0.9994421, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0019717712, 3.1102447e-06, 0.99883634, 0.048228618, 0.048228618, -0.99883634, 0.0026667411, 7.323059e-05, -0.99929357, 0.03758124, -0.03758124, -0.99929357, 0.10451954, 0.00466156, -0.993847, 0.11076141, -0.11076141, -0.993847, 0.3032843, 0.022347331, -0.9838046, 0.17924422, -0.17924422, -0.9838046, 0.30343625, 0.04692476, -0.9805646, 0.19619656, -0.19619656, -0.9805646, 0.40392527, 0.058420014, -0.97350854, 0.22865067, -0.22865067, -0.97350854, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0021617424, 2.8095685e-06, 0.99886924, 0.04754234, 0.04754234, -0.99886924, 0.0027262692, 7.521732e-05, 0.9996838, -0.025145568, -0.025145568, -0.9996838, 0.077974774, 0.0015220107, -0.9319491, 0.36258924, -0.36258924, -0.9319491, 0.30561993, 0.015509175, -0.91556567, 0.40216857, -0.40216857, -0.91556567, 0.31461304, 0.056745023, -0.8837198, 0.4680164, -0.4680164, -0.8837198, 0.46866065, 0.06979897, -0.8901754, 0.45561793, -0.45561793, -0.8901754];
    #[rustfmt::skip]
    pub const ASYM_EIGEN_U8_B2_K5: [f32; 594] = [0.7873898, 0.0, 0.0, 1.0, -1.0, 0.0, 0.7873898, 0.0, 0.0, 1.0, -1.0, 0.0, 0.7873898, 0.0, 0.0, 1.0, -1.0, 0.0, 0.7681252, 0.065400705, -0.20106584, 0.9795777, -0.9795777, -0.20106584, 1.2223134, 0.24789076, -0.8416218, 0.5400674, -0.5400674, -0.8416218, 1.8121421, 0.10096858, -0.9632196, 0.2687156, -0.2687156, -0.9632196, 0.96174717, 0.016338345, -0.98741496, 0.15815088, -0.15815088, -0.98741496, 0.09472375, 0.0006241956, -0.99513334, 0.098537646, -0.098537646, -0.99513334, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.7873898, 0.0, 0.0, 1.0, -1.0, 0.0, 0.7873898, 0.0, 0.0, 1.0, -1.0, 0.0, 0.7873898, 0.0, 0.0, 1.0, -1.0, 0.0, 0.7681252, 0.065400705, -0.20106584, 0.9795777, -0.9795777, -0.20106584, 1.2223134, 0.24789076, -0.8416218, 0.5400674, -0.5400674, -0.8416218, 1.8121421, 0.10096858, -0.9632196, 0.2687156, -0.2687156, -0.9632196, 0.96174717, 0.016338345, -0.98741496, 0.15815088, -0.15815088, -0.98741496, 0.09472375, 0.0006241956, -0.99513334, 0.098537646, -0.098537646, -0.99513334, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.98423725, 0.0, 0.0, 1.0, -1.0, 0.0, 0.98423725, 0.0, 0.0, 1.0, -1.0, 0.0, 0.98423725, 0.0, 0.0, 1.0, -1.0, 0.0, 0.98466647, 0.08184689, -0.25784186, 0.9661871, -0.9661871, -0.25784186, 1.8542886, 0.22952583, -0.85550994, 0.5177863, -0.5177863, -0.85550994, 2.7623622, 0.071932904, -0.96042603, 0.2785352, -0.2785352, -0.96042603, 1.4595184, 0.009147723, -0.98582274, 0.16779014, -0.16779014, -0.98582274, 0.14345703, 0.00033384355, -0.99443513, 0.10535083, -0.10535083, -0.99443513, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.3936949, 0.0, 0.0, 1.0, -1.0, 0.0, 0.3936949, 0.0, 0.0, 1.0, -1.0, 0.0, 0.3936949, 0.0, 0.0, 1.0, -1.0, 0.0, 0.3698579, 0.1730104, 0.0, 1.0, -1.0, 0.0, 1.730104, 0.26605165, 1.0, 0.0, 0.0, -1.0, 3.1111636, 0.111930154, -0.9999998, 0.00055984315, -0.00055984315, -0.9999998, 1.7262938, 0.019488612, -0.99999833, 0.0018190751, -0.0018190751, -0.99999833, 0.17267805, 0.0013537847, -0.99998796, 0.0049050837, -0.0049050837, -0.99998796, 0.01991088, 1.9044342e-05, 0.512752, 0.8585368, 0.8585368, -0.512752, 0.08966785, 0.0010036975, 0.31642637, 0.9486171, 0.9486171, -0.31642637, 0.17766899, 0.0031161897, 0.106258616, 0.9943385, 0.9943385, -0.106258616, 1.9684744, 0.0, 0.0, 1.0, -1.0, 0.0, 1.9684744, 0.0, 0.0, 1.0, -1.0, 0.0, 1.9684744, 0.0, 0.0, 1.0, -1.0, 0.0, 1.8928328, 0.08948265, 0.1553888, 0.9878534, 0.9878534, -0.1553888, 2.2160716, 0.44444466, 0.70710665, 0.7071069, 0.7071069, -0.70710665, 2.734137, 0.20358093, 0.92737955, 0.3741219, 0.3741219, -0.92737955, 1.3738718, 0.032359708, 0.97652346, 0.2154112, 0.2154112, -0.97652346, 0.1449325, 0.006295407, 0.98561, 0.16903506, 0.16903506, -0.98561, 0.2870537, 0.0013367583, 0.6889742, 0.72478586, 0.72478586, -0.6889742, 1.0532293, 0.024937162, 0.47522688, 0.8798633, 0.8798633, -0.47522688, 1.8298457, 0.080238186, 0.17243917, 0.98502016, 0.98502016, -0.17243917, 3.543254, 0.0, 0.0, 1.0, -1.0, 0.0, 3.543254, 0.0, 0.0, 1.0, -1.0, 0.0, 3.543254, 0.0, 0.0, 1.0, -1.0, 0.0, 3.3519711, 0.032882493, 0.08369508, 0.99649143, 0.99649143, -0.08369508, 2.7525578, 0.20322993, 0.37478736, 0.9271108, 0.9271108, -0.37478736, 1.866819, 0.12342839, 0.70377517, 0.7104228, 0.7104228, -0.70377517, 0.6785731, 0.021376105, 0.8804272, 0.47418135, 0.47418135, -0.8804272, 0.13615245, 0.0030527413, 0.93268, 0.36070493, 0.36070493, -0.93268, 1.0374864, 0.023765614, 0.8599025, 0.51045835, 0.51045835, -0.8599025, 2.801613, 0.16515598, 0.69708484, 0.7169886, 0.7169886, -0.69708484, 3.558936, 0.4513651, 0.3061909, 0.95197016, 0.95197016, -0.3061909, 1.9684744, 0.0, 0.0, 1.0, -1.0, 0.0, 1.9684744, 0.0, 0.0, 1.0, -1.0, 0.0, 1.9684744, 0.0, 0.0, 1.0, -1.0, 0.0, 1.8539071, 0.005378707, 0.049979053, 0.99875027, 0.99875027, -0.049979053, 1.3974534, 0.032766506, 0.22189736, 0.97507, 0.97507, -0.22189736, 0.7058571, 0.016030269, 0.4650749, 0.8852714, 0.8852714, -0.4650749, 0.17118178, 0.0031583388, 0.6828811, 0.73052955, 0.73052955, -0.6828811, 0.16630176, 0.004181752, 0.9765834, 0.21513899, 0.21513899, -0.9765834, 1.7756544, 0.07762708, 0.97763664, 0.21030135, 0.21030135, -0.97763664, 3.6157625, 0.41388184, 0.939819, 0.34167272, 0.34167272, -0.939819, 2.4004574, 0.979834, 0.7090099, 0.7051985, 0.7051985, -0.7090099, 0.19684745, 0.0, 0.0, 1.0, -1.0, 0.0, 0.19684745, 0.0, 0.0, 1.0, -1.0, 0.0, 0.19684745, 0.0, 0.0, 1.0, -1.0, 0.0, 0.185109, 0.00020442402, 0.031204334, 0.99951303, 0.99951303, -0.031204334, 0.13561046, 0.0012600399, 0.13870119, 0.9903343, 0.9903343, -0.13870119, 0.059644308, 0.0013314534, 0.27249032, 0.9621585, 0.9621585, -0.27249032, 0.010824437, 0.0036583056, 0.51559275, 0.85683376, 0.85683376, -0.51559275, 0.15965618, 0.0021863836, -0.9999537, 0.009624975, -0.009624975, -0.9999537, 1.8880912, 0.036482334, -0.99620175, 0.0870752, -0.0870752, -0.99620175, 3.8920066, 0.15384892, -0.9913793, 0.13102315, -0.13102315, -0.9913793, 2.170525, 0.3413131, -0.98333365, 0.18181011, -0.18181011, -0.98333365, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0031384132, 2.5665627e-06, 0.9996333, 0.02707865, 0.02707865, -0.9996333, 0.009926314, 7.8252095e-05, 0.9975467, 0.07000435, 0.07000435, -0.9975467, 0.10651058, 0.0008354049, -0.9963644, 0.08519354, -0.08519354, -0.9963644, 1.4351559, 0.020481514, -0.98988426, 0.14187732, -0.14187732, -0.98988426, 3.3614097, 0.09661412, -0.9823835, 0.18687622, -0.18687622, -0.9823835, 2.041098, 0.2795483, -0.9707972, 0.23990166, -0.23990166, -0.9707972];
    #[rustfmt::skip]
    pub const ASYM_PRE_CORNER_U8_K1: [f32; 99] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.9880966, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.9880966, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.0014640522, 0.111975275, -2.1105094, 0.121147975, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -4.3422213e-05, 0.00055580435, -0.00055580435, 0.00013460885, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -6.296221e-05, 0.036497816, -1.5460006, 0.00013460885, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -2.3158515e-05, -0.0013909582, 1.1485064, -0.0];
    #[rustfmt::skip]
    pub const ASYM_PRE_CORNER_U8_K3: [f32; 99] = [0.0, 0.0, 0.0, 0.0, 0.09263405, 0.030878019, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.27790216, -0.046317026, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.27790216, -0.046317026, 0.0, -8.126588e-06, 0.0018587271, -0.1004638, 0.034639582, 0.0, 0.0, 0.0, 0.0, -0.046317026, 0.0, -3.324513e-05, -8.1688035e-05, -0.06978709, -0.5553591, 0.10718301, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -2.306805e-06, -4.7221656e-05, 0.00055580435, -0.00055580435, 0.00013460885, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -2.7138883e-06, -5.3327905e-05, -0.08448226, -0.40542838, -0.05924382, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -4.1816496e-05, -2.4492841e-05, 0.032049935, 0.5674439, 0.0];
    #[rustfmt::skip]
    pub const ASYM_PRE_CORNER_U8_K5: [f32; 99] = [0.0, 0.0, 0.0, 0.18092589, 1.1941109, 0.54277766, 0.012061726, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.7381776, -0.9234457, -0.18816292, -0.0028948141, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.43422213, -1.6319515, -0.6694258, -0.014474071, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.43422213, -1.6319515, -0.65781456, -0.01110995, 3.31264e-05, -0.0016452185, -0.023240248, -0.041400094, 0.0, 0.0, 0.0, -1.6319515, -2.627044, -0.69913065, -0.010569687, -0.00020195098, -0.16284879, -1.2661839, -1.8852158, 0.0, 0.0, 0.0, -0.6694258, -0.7164665, -0.09330249, -0.0013401279, -0.016335823, -1.1415582, -4.6986885, -4.295808, 0.0, 0.0, 0.0, -0.014474071, -0.013267898, 0.0016440565, 6.7242705e-05, -0.03969082, -1.8378782, -4.144734, -0.08229902, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0208178e-05, -0.0001733991, -0.010037729, -0.2865343, -0.84166336, -1.3254553, 0.0, 0.0, 0.0, 0.0, 0.0, -1.9474975e-05, -0.00022085679, 0.01382637, 1.0153877, 3.0198672, 0.0];
    #[rustfmt::skip]
    pub const ASYM_PRE_CORNER_U8_K7: [f32; 99] = [0.0, 0.0, 0.45973268, 10.398715, 30.648846, 16.054157, 1.2770352, 0.007297344, 0.0, 0.0, 0.0, 0.0, 0.0, -4.5845037, -11.317197, -4.266458, 1.0158231, 0.16160825, 0.0011081711, 0.0, 0.0, 0.0, 0.0, 0.0, -2.558213, -19.177895, -44.295143, -21.709242, -1.5253726, 0.026512133, -0.0017826322, -0.013477021, -0.024699993, 0.0, 0.0, -4.2021847, -27.48011, -59.542835, -28.378437, -1.6849196, 0.17966379, -0.4108327, -2.5282478, -4.3571334, 0.0, 0.0, -16.416447, -54.593254, -60.66727, -20.413145, -0.9755612, -0.013666599, -8.263434, -36.996643, -55.65142, 0.0, 0.0, -8.431914, -24.815115, -20.121447, -4.7992315, -0.04572715, -2.109933, -35.713554, -95.82482, -93.03919, 0.0, 0.0, -0.6665649, -1.8799331, -1.1138631, -0.14662209, 0.10616613, -3.5474355, -47.912647, -77.57126, -6.9868917, 0.0, 0.0, -0.0037994436, -0.010527625, 0.0074472427, 0.016208868, 0.022289908, -0.5062802, -5.2240996, -11.392545, -9.552002, 0.0, 0.0, 0.0, 0.0, -1.3825062e-05, -0.0011615028, 0.008048673, 1.935323, 27.885733, 45.965652, 0.0];
    #[rustfmt::skip]
    pub const ASYM_HARRIS_F32_B2_K3: [f32; 99] = [-2729.5293, -2729.5293, -2729.5293, -2729.5293, 12410.83, 4275.5493, -255.89337, 0.0, 0.0, 0.0, 0.0, -2729.5293, -2729.5293, -2729.5293, -2729.5293, 12410.83, 4275.5493, -255.89337, 0.0, 0.0, 0.0, 0.0, -2729.5293, -2729.5293, -2729.5293, -2729.5293, 29587.672, 14127.443, -735.6935, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -2729.5293, -10918.117, -2729.5293, 0.0, 0.0, 0.0, 0.0, -2729.5293, -2729.5293, -2729.5293, -2729.5293, 29587.672, 14127.443, -727.6124, 0.013008885, -19.018229, -219.89441, -1497.5234, -10918.117, -10918.117, -10918.117, -10918.117, 14127.443, 5331.1074, -119.88562, 0.351151, -258.84204, 10959.322, 30322.975, -2729.5293, -2729.5293, -2729.5293, -2729.5293, -735.6935, -117.28458, -1.6377907, 0.5231642, -1793.4182, 28095.035, 63783.15, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.5002457, -0.056306124, 278.42017, 17345.697, 33781.38, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.7511021, -0.63190186, -251.29778, 6782.662, 32257.049];
    #[rustfmt::skip]
    pub const ASYM_MIN_EIGEN_F32_B2_K3: [f32; 99] = [0.0, 0.0, 0.0, 0.0, 66.802826, 29.206482, 2.3820038, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 66.802826, 29.206482, 2.3820038, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 130.61224, 54.49951, 5.1484375, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 130.61224, 54.49951, 5.195755, 0.10093087, 0.124093056, 4.2095947, 7.581558, 0.0, 0.0, 0.0, 0.0, 54.49951, 32.653046, 2.820221, 0.31790072, 4.134369, 46.543365, 79.74347, 0.0, 0.0, 0.0, 0.0, 5.1484375, 2.8011894, 0.6785469, 0.31634104, 7.0612335, 75.69266, 187.72758, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.00014913082, 0.21240282, 13.440109, 57.56659, 105.00145, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.006146431, 0.112950325, 3.168991, 37.39412, 100.45772];
    #[rustfmt::skip]
    pub const ASYM_HARRIS_F32_B4_K3: [f32; 99] = [-2729.5293, -2729.5293, -2729.5293, 12843.982, 19925.031, 11331.277, 2396.334, -99.958374, 0.0, 0.0, 0.0, -2729.5293, -2729.5293, -2729.5293, 12843.982, 19925.031, 11331.277, 2396.334, -99.958374, 0.0, 0.0, 0.0, -682.3823, -682.3823, -682.3823, 8612.41, 12240.898, 6904.456, 1482.7153, -202.58224, 0.0, 0.0, 0.0, -2729.5293, -2729.5293, -2729.5293, 19259.31, 29345.105, 17812.65, 5936.3447, 217.36923, -12.656754, 49.122253, -4.1488647, -2729.5293, -2729.5293, -2729.5293, 15287.631, 23619.492, 14060.439, 4151.47, 129.25818, 709.8043, 5195.124, 8153.412, -2729.5293, -2729.5293, -2729.5293, 8479.799, 14044.814, 8439.051, 2445.2207, 68.62323, 4937.828, 17916.895, 33379.824, -2729.5293, -2729.5293, -2729.5293, 1586.6716, 4128.9453, 2492.9478, 400.87164, 882.18256, 14985.909, 37561.062, 79557.47, -682.3823, -682.3823, -682.3823, -360.51648, -39.316956, 96.11096, 37.405247, 481.26935, 10590.797, 27136.703, 59820.68, 0.0, 0.0, 0.0, 0.0, 0.0, -0.15282345, -0.08113548, 80.05307, 3153.4194, 13015.782, 26037.889];
    #[rustfmt::skip]
    pub const ASYM_MIN_EIGEN_F32_B4_K3: [f32; 99] = [0.0, 0.0, 0.0, 69.29062, 113.6101, 75.851395, 22.697594, 2.0945625, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 69.29062, 113.6101, 75.851395, 22.697594, 2.0945625, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 82.00683, 79.93303, 48.62037, 16.81382, 1.6252975, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 102.04082, 171.42856, 106.13806, 40.8416, 6.8384132, 1.0885506, 4.1012917, 4.633995, 0.0, 0.0, 0.0, 81.740135, 138.77551, 92.60186, 33.2108, 6.3987007, 11.882435, 40.10878, 46.32834, 0.0, 0.0, 0.0, 49.7816, 92.59711, 73.65289, 27.573643, 6.4688187, 38.102646, 105.1821, 132.31555, 0.0, 0.0, 0.0, 17.619064, 33.107986, 28.092194, 9.144085, 13.205429, 82.616, 194.49307, 267.1857, 0.0, 0.0, 0.0, 1.7137642, 3.2733116, 4.301178, 2.7460918, 9.57954, 54.230354, 121.981476, 168.48221, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0025909543, 0.082392335, 5.324997, 24.647522, 59.089134, 77.15381];
    #[rustfmt::skip]
    pub const ASYM_HARRIS_F32_B3_SCHARR: [f32; 99] = [-77639.93, -77639.93, -77639.93, 225911.02, 305839.47, 36593.297, -4523.6807, 0.0, 0.0, 0.0, 0.0, -19409.982, -19409.982, -19409.982, 191865.28, 233100.0, 59606.43, -5107.338, 0.0, 0.0, 0.0, 0.0, -19409.982, -19409.982, -19409.982, 296994.16, 344563.66, 85814.445, -11876.535, 0.0, 0.0, 0.0, 0.0, -19409.982, -19409.982, -19409.982, 296994.16, 344563.66, 85864.18, -11681.25, -10.48321, -954.51733, -4255.1035, -18570.447, -77639.93, -77639.93, -77639.93, 344563.75, 466752.12, 151238.75, -1811.1777, -1234.8552, 79352.3, 320908.1, 261236.75, -77639.93, -77639.93, -77639.93, 85814.48, 151002.89, 34520.203, -219.21973, -7215.65, 331539.34, 983473.0, 1.1993381e+06, -19409.982, -19409.982, -19409.982, -11876.529, -2191.8096, 521.94946, 106.184555, -4035.2344, 623215.7, 1.2224725e+06, 2.0004951e+06, 0.0, 0.0, 0.0, 0.0, 0.0, -4.404564, -2.6861043, -5989.4473, 140889.22, 245589.78, 501699.53, 0.0, 0.0, 0.0, 0.0, 0.0, -5.300835, -2.7144084, -7029.4697, 88560.99, 274201.66, 514953.9];
    #[rustfmt::skip]
    pub const ASYM_MIN_EIGEN_F32_B3_SCHARR: [f32; 99] = [0.0, 0.0, 0.0, 244.38556, 351.65112, 83.57297, 1.5057678, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 335.01526, 324.1502, 112.288574, 5.1334534, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 464.3991, 353.2989, 129.27203, 6.1171875, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 464.3991, 353.2989, 129.31384, 6.4710083, 0.36062813, 7.2095795, 16.741241, 9.664978, 0.0, 0.0, 0.0, 353.29898, 555.102, 226.76447, 12.568375, 5.8162155, 141.17651, 329.59128, 235.58075, 0.0, 0.0, 0.0, 129.27222, 226.72232, 92.1853, 6.5099716, 12.652679, 333.87695, 787.49384, 747.016, 0.0, 0.0, 0.0, 6.1171875, 11.368149, 10.869225, 6.0074177, 27.932007, 483.68536, 889.3671, 1313.7411, 0.0, 0.0, 0.0, 0.0, 0.0, 0.009485722, 0.4157014, 12.943909, 165.41193, 235.58838, 345.35846, 0.0, 0.0, 0.0, 0.0, 0.0, 0.008581638, 0.4314947, 1.9493408, 131.58704, 246.08899, 325.40588];
    #[rustfmt::skip]
    pub const ASYM_HARRIS_F32_B3_K0: [f32; 99] = [-1.2422389e+06, -1.2422389e+06, -1.2422389e+06, 3.6145762e+06, 4.8934315e+06, 585492.75, -72378.89, 0.0, 0.0, 0.0, 0.0, -310559.72, -310559.72, -310559.72, 3.0698445e+06, 3.7296e+06, 953702.9, -81717.41, 0.0, 0.0, 0.0, 0.0, -310559.72, -310559.72, -310559.72, 4.7519065e+06, 5.5130185e+06, 1.3730311e+06, -190024.56, 0.0, 0.0, 0.0, 0.0, -310559.72, -310559.72, -310559.72, 4.7519065e+06, 5.5130185e+06, 1.3738269e+06, -186900.0, -167.73135, -15272.277, -68081.66, -297127.16, -1.2422389e+06, -1.2422389e+06, -1.2422389e+06, 5.51302e+06, 7.468034e+06, 2.41982e+06, -28978.844, -19757.684, 1.2696368e+06, 5.1345295e+06, 4.179788e+06, -1.2422389e+06, -1.2422389e+06, -1.2422389e+06, 1.3730316e+06, 2.4160462e+06, 552323.25, -3507.5156, -115450.4, 5.3046295e+06, 1.5735568e+07, 1.918941e+07, -310559.72, -310559.72, -310559.72, -190024.47, -35068.953, 8351.191, 1698.9529, -64563.75, 9.971451e+06, 1.955956e+07, 3.2007922e+07, 0.0, 0.0, 0.0, 0.0, 0.0, -70.47302, -42.97767, -95831.16, 2.2542275e+06, 3.9294365e+06, 8.0271925e+06, 0.0, 0.0, 0.0, 0.0, 0.0, -84.81336, -43.430534, -112471.516, 1.4169759e+06, 4.3872265e+06, 8.2392625e+06];
    #[rustfmt::skip]
    pub const ASYM_MIN_EIGEN_F32_B3_K0: [f32; 99] = [0.0, 0.0, 0.0, 977.54224, 1406.6045, 334.29187, 6.0230713, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1340.061, 1296.6008, 449.1543, 20.533813, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1857.5964, 1413.1956, 517.08813, 24.46875, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1857.5964, 1413.1956, 517.2554, 25.884033, 1.4425125, 28.838318, 66.964966, 38.659912, 0.0, 0.0, 0.0, 1413.1959, 2220.408, 907.05786, 50.2735, 23.264862, 564.70605, 1318.3651, 942.323, 0.0, 0.0, 0.0, 517.08887, 906.8893, 368.7412, 26.039886, 50.610718, 1335.5078, 3149.9753, 2988.064, 0.0, 0.0, 0.0, 24.46875, 45.472595, 43.4769, 24.02967, 111.72803, 1934.7415, 3557.4685, 5254.9644, 0.0, 0.0, 0.0, 0.0, 0.0, 0.037942886, 1.6628056, 51.775635, 661.6477, 942.3535, 1381.4338, 0.0, 0.0, 0.0, 0.0, 0.0, 0.034326553, 1.7259789, 7.7973633, 526.34814, 984.35596, 1301.6235];
    #[rustfmt::skip]
    pub const ASYM_HARRIS_F32_B3_K1: [f32; 99] = [-4852.4956, -4852.4956, -4852.4956, 18331.656, 31810.809, 8626.66, -539.1664, 0.0, 0.0, 0.0, 0.0, -1213.1239, -1213.1239, -1213.1239, 13479.158, 18736.03, 6739.5776, -539.1664, 0.0, 0.0, 0.0, 0.0, -1213.1239, -1213.1239, -1213.1239, 22105.818, 28441.023, 10244.159, -1213.1243, 0.0, 0.0, 0.0, 0.0, -1213.1239, -1213.1239, -1213.1239, 22105.818, 28441.023, 10244.159, -1141.9243, -0.048380062, -393.65784, -1153.2876, -2856.8894, -4852.4956, -4852.4956, -4852.4956, 28441.023, 41920.18, 18775.236, -431.32574, -170.59189, 21533.293, 40695.836, 37802.91, -4852.4956, -4852.4956, -4852.4956, 10244.161, 18736.03, 8059.908, -80.486275, -839.0234, 48874.152, 90450.55, 117594.266, -1213.1239, -1213.1239, -1213.1239, -1213.1239, -539.1662, -27.777534, 1.0712297, -2354.9067, 102144.15, 134590.95, 239573.95, 0.0, 0.0, 0.0, 0.0, 0.0, -0.3051247, -0.09801328, -1309.3716, 38142.37, 38129.066, 73888.016, 0.0, 0.0, 0.0, 0.0, 0.0, -0.36327264, -0.083597064, -1310.9475, 56815.613, 56787.258, 50264.45];
    #[rustfmt::skip]
    pub const ASYM_MIN_EIGEN_F32_B3_K1: [f32; 99] = [0.0, 0.0, 0.0, 68.00969, 116.09978, 44.34616, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 80.22297, 92.05471, 40.473793, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 116.09977, 102.39604, 46.870514, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 116.09977, 102.39604, 46.870514, 0.44444275, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 102.39607, 174.14966, 92.11965, 1.096077, 1.6519432, 99.00126, 134.88457, 93.88602, 0.0, 0.0, 0.0, 46.870514, 92.05473, 58.597164, 1.1692963, 2.2511444, 156.8074, 251.1836, 226.24733, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0068016, 0.4773153, 1.4126587, 243.19159, 315.7921, 498.21982, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.13016939, 0.19311523, 109.99635, 110.113266, 154.78065, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.13816452, 0.190979, 131.87582, 131.9268, 98.787445];
    #[rustfmt::skip]
    pub const ASYM_HARRIS_F32_B3_K5: [f32; 99] = [-77639.93, -77639.93, 9754.273, 532331.94, 434946.94, 11046.656, -23202.977, -281.3972, 0.0, 0.0, 0.0, -30328.1, -30328.1, 35777.86, 423738.8, 301149.44, -42376.83, -36454.566, -419.73465, 0.0, 0.0, 0.0, -43672.46, -43672.46, 76647.984, 847308.9, 797118.6, 134582.06, -36292.79, 494.0598, -81.62608, -148.42825, -503.5954, -146787.98, -146787.98, 70534.66, 1.5024312e+06, 1.5900139e+06, 444992.97, -1694.9609, 7454.367, -6432.076, 41525.61, 118.60156, -437937.66, -437937.66, -203741.45, 1.2398088e+06, 1.3260882e+06, 324170.5, 6820.5977, -230.97266, 61545.344, 885757.5, 743256.8, -437937.66, -437937.66, -333743.72, 237416.4, 313375.2, 41996.86, 1274.8633, 40658.08, 834407.2, 2.9169e+06, 3.4643378e+06, -121312.375, -121312.375, -105615.055, -30962.398, 2567.6602, -2091.0488, 4738.921, 66671.305, 1.2272528e+06, 3.1447082e+06, 4.3628975e+06, -1213.1239, -1213.1239, -1093.8732, -579.27295, -85.373, 122.99369, 135.87268, -53944.86, -115556.78, 287992.94, 443393.25, 0.0, 0.0, 0.0, 0.0, -0.2922372, -2.361024, -357.00116, -53915.445, -188668.88, 517444.53, 624868.0];
    #[rustfmt::skip]
    pub const ASYM_MIN_EIGEN_F32_B3_K5: [f32; 99] = [0.0, 0.0, 66.992676, 452.82288, 324.08777, 87.15045, 12.209564, 0.46045685, 0.0, 0.0, 0.0, 0.0, 0.0, 82.96884, 407.7495, 245.74615, 70.38281, 10.465454, 0.3956566, 0.0, 0.0, 0.0, 0.0, 0.0, 127.08353, 711.63684, 448.5022, 169.51013, 29.562439, 9.912468, 0.66959953, 3.5525742, 2.630478, 0.0, 0.0, 122.13727, 1024.415, 791.99506, 303.45886, 55.302307, 43.143837, 16.401245, 90.01868, 67.04907, 0.0, 0.0, 69.34302, 604.8446, 697.74567, 267.73047, 48.51169, 29.670258, 114.4433, 490.76917, 390.32703, 0.0, 0.0, 24.51709, 213.81079, 260.9477, 90.00061, 24.614166, 89.20654, 465.40784, 1234.2986, 1217.6807, 0.0, 0.0, 4.1191406, 36.13568, 42.33432, 12.87207, 34.318207, 113.85297, 567.7699, 1292.9987, 1617.6294, 0.0, 0.0, 0.1574707, 1.3907928, 2.6383095, 5.319584, 6.4811554, 23.660461, 103.392456, 237.09363, 291.45728, 0.0, 0.0, 0.0, 0.0, 0.0020551682, 0.070803165, 0.82450485, 15.90741, 77.38489, 316.8058, 345.3141];
    #[rustfmt::skip]
    pub const ASYM_HARRIS_F32_B7_K7: [f32; 99] = [1.420116e+07, 3.487036e+07, 5.214858e+07, 4.539461e+07, 3.3456632e+07, 2.251809e+07, 1.4680106e+07, 1.0420036e+07, 6.528515e+06, 1.5488811e+06, 81043.0, 2.1998058e+07, 5.914378e+07, 9.2814456e+07, 8.298586e+07, 6.343444e+07, 4.6382484e+07, 3.518405e+07, 2.8849458e+07, 1.712904e+07, 4.0535138e+06, 678186.2, 2.167155e+07, 6.99885e+07, 1.155973e+08, 1.04899736e+08, 8.242469e+07, 6.4624908e+07, 5.100947e+07, 4.464125e+07, 2.807226e+07, 1.0969872e+07, 6.759489e+06, 1.5486768e+07, 5.6441176e+07, 9.5379496e+07, 8.682311e+07, 7.019139e+07, 6.0321468e+07, 4.9199984e+07, 4.5221984e+07, 3.5576276e+07, 2.6626026e+07, 2.4394048e+07, 1.0897336e+07, 4.613359e+07, 8.000068e+07, 7.33271e+07, 6.184421e+07, 6.0833956e+07, 5.5672704e+07, 5.2406388e+07, 5.111212e+07, 5.0589244e+07, 5.022644e+07, 4.885639e+06, 2.9687228e+07, 5.3595532e+07, 4.922869e+07, 4.3668024e+07, 4.973485e+07, 4.9368896e+07, 5.0724544e+07, 5.84621e+07, 6.578671e+07, 6.7084056e+07, -2.675186e+06, 1.2123749e+07, 2.6677664e+07, 2.4923616e+07, 2.6134404e+07, 4.172261e+07, 4.812699e+07, 5.2516496e+07, 7.090097e+07, 8.77041e+07, 9.100529e+07, -8.834672e+06, -1.692393e+06, 6.075796e+06, 7.0170335e+06, 1.5192937e+07, 4.097215e+07, 4.964719e+07, 5.077598e+07, 7.073739e+07, 9.048571e+07, 9.453333e+07, -1.0822268e+07, -6.985742e+06, -2.1787705e+06, -127930.5, 1.0993791e+07, 4.0808644e+07, 4.9384116e+07, 4.8710384e+07, 6.652983e+07, 8.497658e+07, 8.8800216e+07];
    #[rustfmt::skip]
    pub const ASYM_MIN_EIGEN_F32_B7_K7: [f32; 99] = [2531.2327, 5672.0576, 5493.38, 4470.448, 3428.0864, 2482.7095, 1813.6763, 1492.9443, 1395.7468, 1128.651, 124.25037, 2443.6914, 5961.1226, 10011.709, 8377.136, 6474.35, 4795.6177, 3728.5376, 3382.635, 3176.3108, 1296.8114, 360.31995, 2072.6934, 5055.91, 8961.349, 9848.583, 9366.887, 6945.1465, 5187.5264, 4938.8125, 3831.0586, 1862.7739, 1290.605, 1718.2773, 4213.505, 7428.459, 8069.249, 7896.037, 6374.2295, 4684.2593, 4623.12, 3998.6982, 3252.0398, 3047.5515, 1456.9971, 3577.084, 6312.4717, 6886.491, 7139.9614, 6508.112, 5074.8105, 5065.372, 4997.1636, 4908.9404, 4878.8403, 1068.9141, 2679.8916, 4704.2085, 5054.2905, 5339.492, 5397.6113, 4411.5425, 4725.3926, 5066.997, 5246.8267, 5272.4214, 572.5244, 1523.9116, 2681.1826, 2838.7944, 3408.8323, 4760.2505, 4311.4683, 4833.9014, 5550.3384, 5864.5947, 5910.6113, 221.68848, 616.6675, 1089.2661, 1163.4727, 2181.6611, 5034.5273, 4454.4673, 4652.376, 5099.763, 5330.1836, 5368.209, 95.211914, 266.04004, 459.92383, 498.31348, 1714.9402, 5267.246, 4428.2534, 4442.059, 4660.9766, 4837.6367, 4871.4453];
    #[rustfmt::skip]
    pub const ASYM_EIGEN_F32_B3_K3: [f32; 594] = [348.2993, 0.0, 0.0, 1.0, -1.0, 0.0, 348.2993, 0.0, 0.0, 1.0, -1.0, 0.0, 348.2993, 0.0, 0.0, 1.0, -1.0, 0.0, 315.5944, 61.729847, -0.2669336, 0.9637149, -0.9637149, -0.2669336, 262.42557, 85.87374, -0.64637494, 0.76302, -0.76302, -0.64637494, 213.4524, 18.747152, -0.85065085, 0.5257311, -0.5257311, -0.85065085, 85.84818, 1.2266529, -0.9637149, 0.2669336, -0.2669336, -0.9637149, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 174.14964, 0.0, 0.0, 1.0, -1.0, 0.0, 174.14964, 0.0, 0.0, 1.0, -1.0, 0.0, 174.14964, 0.0, 0.0, 1.0, -1.0, 0.0, 166.22821, 87.740036, -0.471858, 0.8816746, -0.8816746, -0.471858, 224.94331, 79.81859, -0.9486833, 0.31622773, -0.31622773, -0.9486833, 220.70863, 26.00339, -0.973249, 0.22975291, -0.22975291, -0.973249, 106.368515, 2.475026, -0.99443513, 0.105350815, -0.105350815, -0.99443513, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 174.14964, 0.0, 0.0, 1.0, -1.0, 0.0, 174.14964, 0.0, 0.0, 1.0, -1.0, 0.0, 174.14964, 0.0, 0.0, 1.0, -1.0, 0.0, 181.4059, 116.09977, -0.7071069, 0.7071067, -0.7071067, -0.7071069, 306.44208, 85.39468, -0.9795777, 0.20106587, -0.20106587, -0.9795777, 304.57083, 29.216028, -0.9870875, 0.16018224, -0.16018224, -0.9870875, 149.56462, 2.8163326, -0.99723023, 0.07437623, -0.07437623, -0.99723023, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 174.14964, 0.0, 0.0, 1.0, -1.0, 0.0, 174.14964, 0.0, 0.0, 1.0, -1.0, 0.0, 174.14964, 0.0, 0.0, 1.0, -1.0, 0.0, 181.4059, 116.09977, 0.7071069, 0.7071067, 0.7071067, -0.7071069, 306.44208, 85.39468, 0.9795777, 0.20106587, 0.20106587, -0.9795777, 304.60742, 29.23502, 0.9870721, 0.16027668, 0.16027668, -0.9870721, 149.63342, 2.8612015, 0.9972305, 0.0743728, 0.0743728, -0.9972305, 10.4014635, 0.05516836, 0.7189217, 0.69509107, 0.69509107, -0.7189217, 60.828156, 1.9272195, 0.3861217, 0.92244786, 0.92244786, -0.3861217, 139.4826, 7.242431, 0.16094294, 0.9869637, 0.9869637, -0.16094294, 183.861, 4.875376, 0.17989585, 0.9836857, 0.9836857, -0.17989585, 348.2993, 0.0, 0.0, 1.0, -1.0, 0.0, 348.2993, 0.0, 0.0, 1.0, -1.0, 0.0, 348.2993, 0.0, 0.0, 1.0, -1.0, 0.0, 306.44205, 85.39468, 0.2010659, 0.9795777, 0.9795777, -0.2010659, 246.71202, 130.61224, 0.7071068, 0.7071067, 0.7071067, -0.7071068, 213.08224, 48.525772, 0.92385787, 0.38273573, 0.38273573, -0.92385787, 97.34633, 5.0658116, 0.9872783, 0.15900189, 0.15900189, -0.9872783, 62.99588, 1.8459531, 0.9237076, 0.38309824, 0.38309824, -0.9237076, 192.74869, 21.069052, 0.7076693, 0.7065438, 0.7065438, -0.7076693, 313.20636, 70.86505, 0.3844203, 0.92315817, 0.92315817, -0.3844203, 416.22345, 53.190353, 0.38384306, 0.9233984, 0.9233984, -0.38384306, 348.2993, 0.0, 0.0, 1.0, -1.0, 0.0, 348.2993, 0.0, 0.0, 1.0, -1.0, 0.0, 348.2993, 0.0, 0.0, 1.0, -1.0, 0.0, 304.5708, 29.216028, 0.16018225, 0.9870874, 0.9870874, -0.16018225, 212.70718, 48.517303, 0.38268346, 0.9238795, 0.9238795, -0.38268346, 131.32996, 14.838696, 0.7098217, 0.70438135, 0.70438135, -0.7098217, 43.772842, 1.7401979, 0.9296031, 0.36856213, 0.36856213, -0.9296031, 144.83542, 6.5812554, 0.9840616, 0.17782784, 0.17782784, -0.9840616, 317.49158, 67.66462, 0.91794544, 0.39670664, 0.39670664, -0.91794544, 368.78183, 186.21928, 0.70657307, 0.7076401, 0.7076401, -0.70657307, 460.79837, 179.54517, 0.58973914, 0.80759376, 0.80759376, -0.58973914, 174.14964, 0.0, 0.0, 1.0, -1.0, 0.0, 174.14964, 0.0, 0.0, 1.0, -1.0, 0.0, 174.14964, 0.0, 0.0, 1.0, -1.0, 0.0, 149.5646, 2.8163323, 0.07437624, 0.99723023, 0.99723023, -0.07437624, 96.68611, 4.901186, 0.16018227, 0.9870874, 0.9870874, -0.16018227, 42.7886, 2.6493225, 0.4010567, 0.91605324, 0.91605324, -0.4010567, 8.898914, 1.4517101, 0.8251916, 0.56485295, 0.56485295, -0.8251916, 174.5862, 13.556378, 0.9999317, 0.011685938, 0.011685938, -0.9999317, 391.40744, 96.356766, -0.9999955, 0.002989667, -0.002989667, -0.9999955, 390.36084, 216.70892, -0.999996, 0.002827178, -0.002827178, -0.999996, 437.54895, 285.99475, -0.9994421, 0.033399258, -0.033399258, -0.9994421, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.6166205, 0.0041274154, 0.99883634, 0.048228614, 0.048228614, -0.99883634, 3.5388744, 0.09717985, -0.99929357, 0.037581198, -0.037581198, -0.99929357, 138.70169, 6.1860757, -0.993847, 0.11076141, -0.11076141, -0.993847, 402.47067, 29.65581, -0.98380464, 0.17924419, -0.17924419, -0.98380464, 402.6723, 62.27106, -0.9805646, 0.19619654, -0.19619654, -0.9805646, 536.02545, 77.525734, -0.97350854, 0.22865061, -0.22865061, -0.97350854, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.8687203, 0.003728435, 0.99886924, 0.047542483, 0.047542483, -0.99886924, 3.6178703, 0.099816345, -0.9996838, 0.0251454, -0.0251454, -0.9996838, 103.47569, 2.0197704, -0.9319491, 0.36258918, -0.36258918, -0.9319491, 405.57013, 20.581297, -0.91556567, 0.4021685, -0.4021685, -0.91556567, 417.50436, 75.30295, -0.8837198, 0.4680163, -0.4680163, -0.8837198, 621.9319, 92.62608, -0.89017546, 0.45561785, -0.45561785, -0.89017546];
    #[rustfmt::skip]
    pub const ASYM_EIGEN_F32_B2_K5: [f32; 594] = [1044.898, 0.0, 0.0, 1.0, -1.0, 0.0, 1044.898, 0.0, 0.0, 1.0, -1.0, 0.0, 1044.898, 0.0, 0.0, 1.0, -1.0, 0.0, 1019.33295, 86.789406, -0.20106587, 0.9795777, -0.9795777, -0.20106587, 1622.0591, 328.96097, -0.8416219, 0.54006726, -0.54006726, -0.8416219, 2404.7856, 133.98933, -0.9632196, 0.26871556, -0.26871556, -0.9632196, 1276.2772, 21.681643, -0.98741496, 0.15815085, -0.15815085, -0.98741496, 125.70228, 0.82833236, -0.99513334, 0.0985376, -0.0985376, -0.99513334, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1044.898, 0.0, 0.0, 1.0, -1.0, 0.0, 1044.898, 0.0, 0.0, 1.0, -1.0, 0.0, 1044.898, 0.0, 0.0, 1.0, -1.0, 0.0, 1019.33295, 86.789406, -0.20106587, 0.9795777, -0.9795777, -0.20106587, 1622.0591, 328.96097, -0.8416219, 0.54006726, -0.54006726, -0.8416219, 2404.7856, 133.98933, -0.9632196, 0.26871556, -0.26871556, -0.9632196, 1276.2772, 21.681643, -0.98741496, 0.15815085, -0.15815085, -0.98741496, 125.70228, 0.82833236, -0.99513334, 0.0985376, -0.0985376, -0.99513334, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1306.1224, 0.0, 0.0, 1.0, -1.0, 0.0, 1306.1224, 0.0, 0.0, 1.0, -1.0, 0.0, 1306.1224, 0.0, 0.0, 1.0, -1.0, 0.0, 1306.6919, 108.61416, -0.2578419, 0.9661871, -0.9661871, -0.2578419, 2460.7158, 304.58994, -0.85551, 0.51778626, -0.51778626, -0.85551, 3665.7664, 95.45779, -0.96042603, 0.27853516, -0.27853516, -0.96042603, 1936.84, 12.139397, -0.98582274, 0.16779011, -0.16779011, -0.98582274, 190.3733, 0.4430233, -0.99443513, 0.1053508, -0.1053508, -0.99443513, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 522.449, 0.0, 0.0, 1.0, -1.0, 0.0, 522.449, 0.0, 0.0, 1.0, -1.0, 0.0, 522.449, 0.0, 0.0, 1.0, -1.0, 0.0, 490.81628, 229.59184, 0.0, 1.0, -1.0, 0.0, 2295.9182, 353.06116, 1.0, 0.0, 0.0, -1.0, 4128.64, 148.53578, -0.9999998, 0.0005598431, -0.0005598431, -0.9999998, 2290.862, 25.862171, -0.99999833, 0.0018190731, -0.0018190731, -0.99999833, 229.1508, 1.7965268, -0.99998796, 0.004905067, -0.004905067, -0.99998796, 26.42255, 0.025271842, 0.51275194, 0.8585368, 0.8585368, -0.51275194, 118.99284, 1.3319466, 0.3164264, 0.94861704, 0.94861704, -0.3164264, 235.77393, 4.1353106, 0.10625859, 0.9943385, 0.9943385, -0.10625859, 2612.2446, 0.0, 0.0, 1.0, -1.0, 0.0, 2612.2446, 0.0, 0.0, 1.0, -1.0, 0.0, 2612.2446, 0.0, 0.0, 1.0, -1.0, 0.0, 2511.8647, 118.747116, 0.15538885, 0.9878534, 0.9878534, -0.15538885, 2940.816, 589.7958, 0.7071068, 0.70710677, 0.70710677, -0.7071068, 3628.31, 270.15997, 0.92737955, 0.37412187, 0.37412187, -0.92737955, 1823.1833, 42.942635, 0.97652346, 0.21541119, 0.21541119, -0.97652346, 192.3313, 8.354261, 0.98561, 0.16903508, 0.16903508, -0.98561, 380.93195, 1.7739214, 0.6889742, 0.72478586, 0.72478586, -0.6889742, 1397.6776, 33.092587, 0.4752269, 0.87986326, 0.87986326, -0.4752269, 2428.279, 106.4793, 0.17243916, 0.98502016, 0.98502016, -0.17243916, 4702.0405, 0.0, 0.0, 1.0, -1.0, 0.0, 4702.0405, 0.0, 0.0, 1.0, -1.0, 0.0, 4702.0405, 0.0, 0.0, 1.0, -1.0, 0.0, 4448.1997, 43.636417, 0.08369509, 0.99649143, 0.99649143, -0.08369509, 3652.754, 269.69418, 0.37478745, 0.9271108, 0.9271108, -0.37478745, 2477.3438, 163.7944, 0.70377517, 0.71042275, 0.71042275, -0.70377517, 900.4938, 28.366947, 0.8804272, 0.47418135, 0.47418135, -0.8804272, 180.67981, 4.0511127, 0.93267995, 0.36070496, 0.36070496, -0.93267995, 1376.7865, 31.537897, 0.8599025, 0.5104583, 0.5104583, -0.8599025, 3717.854, 219.16862, 0.6970849, 0.71698856, 0.71698856, -0.6970849, 4722.8525, 598.98, 0.3061909, 0.95197016, 0.95197016, -0.3061909, 2612.2446, 0.0, 0.0, 1.0, -1.0, 0.0, 2612.2446, 0.0, 0.0, 1.0, -1.0, 0.0, 2612.2446, 0.0, 0.0, 1.0, -1.0, 0.0, 2460.2087, 7.1377654, 0.04997906, 0.99875027, 0.99875027, -0.04997906, 1854.4762, 43.482464, 0.22189745, 0.97507, 0.97507, -0.22189745, 936.7007, 21.272789, 0.465075, 0.8852713, 0.8852713, -0.465075, 227.16513, 4.191243, 0.6828812, 0.7305295, 0.7305295, -0.6828812, 220.68915, 5.5493546, 0.9765834, 0.21513905, 0.21513905, -0.9765834, 2356.3657, 103.01428, 0.97763664, 0.21030131, 0.21030131, -0.97763664, 4798.2637, 549.23785, 0.939819, 0.34167272, 0.34167272, -0.939819, 3185.5046, 1300.2793, 0.7090099, 0.7051985, 0.7051985, -0.7090099, 261.2245, 0.0, 0.0, 1.0, -1.0, 0.0, 261.2245, 0.0, 0.0, 1.0, -1.0, 0.0, 261.2245, 0.0, 0.0, 1.0, -1.0, 0.0, 245.64706, 0.271279, 0.031204341, 0.99951303, 0.99951303, -0.031204341, 179.9605, 1.6721232, 0.13870123, 0.9903343, 0.9903343, -0.13870123, 79.15038, 1.766892, 0.2724904, 0.9621585, 0.9621585, -0.2724904, 14.364466, 4.854719, 0.5155929, 0.8568337, 0.8568337, -0.5155929, 211.87021, 2.9014215, -0.9999537, 0.00962497, -0.00962497, -0.9999537, 2505.5737, 48.41352, -0.99620175, 0.08707522, -0.08707522, -0.99620175, 5164.851, 204.16379, -0.9913793, 0.13102312, -0.13102312, -0.9913793, 2880.3745, 452.9365, -0.98333365, 0.18181008, -0.18181008, -0.98333365, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4.164802, 0.0034058967, 0.9996333, 0.027078504, 0.027078504, -0.9996333, 13.172621, 0.1038438, 0.9975467, 0.07000432, 0.07000432, -0.9975467, 141.34386, 1.1086171, -0.9963644, 0.08519356, -0.08519356, -0.9963644, 1904.5098, 27.17979, -0.98988426, 0.14187734, -0.14187734, -0.98988426, 4460.7266, 128.2108, -0.9823835, 0.18687624, -0.18687624, -0.9823835, 2708.6199, 370.9721, -0.9707972, 0.23990169, -0.23990169, -0.9707972];
    #[rustfmt::skip]
    pub const ASYM_PRE_CORNER_F32_K1: [f32; 99] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -47766.766, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -47766.766, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -70.77552, 5413.131, -102026.66, 5856.558, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -2.0991304, 26.86907, -26.871859, 6.5072975, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -3.0437257, 1764.3859, -74737.06, 6.5072656, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.1195341, -67.24202, 55521.33, -0.0];
    #[rustfmt::skip]
    pub const ASYM_PRE_CORNER_F32_K3: [f32; 99] = [0.0, 0.0, 0.0, 0.0, 4478.134, 1492.7114, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -13434.401, -2239.0674, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -13434.401, -2239.0674, 0.0, -0.3928578, 89.85504, -4856.64, 1674.553, 0.0, 0.0, 0.0, 0.0, -2239.067, -6.1035156e-05, -1.6071417, -3.9489832, -3373.661, -26847.28, 5181.4604, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.11152156, -2.2827945, 26.868021, -26.87179, 6.507238, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.13119522, -2.5779874, -4084.058, -19599.3, -2863.977, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -2.0214934, -1.1840388, 1549.3645, 27431.486, 0.0];
    #[rustfmt::skip]
    pub const ASYM_PRE_CORNER_F32_K5: [f32; 99] = [0.0, 0.0, 0.0, 8746.355, 57725.93, 26239.057, 583.09033, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -35685.125, -44641.387, -9096.207, -139.94168, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -20991.25, -78892.11, -32361.512, -699.7082, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -20991.25, -78892.11, -31800.2, -537.0796, 1.6014042, -79.53345, -1123.4841, -2001.3716, 0.0, 0.0, 0.0, -78892.11, -126997.05, -33797.504, -510.96182, -9.762604, -7872.4688, -61210.098, -91135.48, 0.0, 0.0, 0.0, -32361.508, -34635.562, -4510.4473, -64.7847, -789.7091, -55185.434, -227144.95, -207668.8, 0.0, 0.0, 0.0, -699.7084, -641.3993, 79.47729, 3.2506554, -1918.7422, -88847.07, -200365.55, -3978.5122, 0.0, 0.0, 0.0, 0.0, 0.0, -0.49348038, -8.382494, -485.24628, -13851.7, -40687.86, -64075.457, 0.0, 0.0, 0.0, 0.0, 0.0, -0.94145954, -10.676681, 668.3974, 49086.066, 145987.05, 0.0];
    #[rustfmt::skip]
    pub const ASYM_PRE_CORNER_F32_K7: [f32; 99] = [1.6374153e-09, 1.6374153e-09, 22224.498, 502696.78, 1.4816325e+06, 776093.25, 61734.703, 352.7699, 1.7347235e-18, 1.7347235e-18, 1.7347235e-18, 0.054301053, 0.054301053, -221624.92, -547098.2, -206249.78, 49107.156, 7812.5137, 53.571297, 1.7347235e-18, 1.7347235e-18, 1.7347235e-18, 0.023472063, 0.023472063, -123669.625, -927101.6, -2.1413242e+06, -1.0494728e+06, -73739.86, 1281.6544, -86.17641, -651.50916, -1194.0521, 0.040856183, 0.040856183, -203142.81, -1.328449e+06, -2.8784312e+06, -1.3718762e+06, -81452.72, 8685.34, -19860.55, -122221.06, -210633.39, 0.17905724, 0.17905724, -793606.9, -2.6391582e+06, -2.932789e+06, -986816.0, -47160.785, -660.6797, -399472.66, -1.7884994e+06, -2.690312e+06, 0.07006587, 0.07006587, -407617.25, -1.1996172e+06, -972714.9, -232005.36, -2210.5527, -101998.766, -1.7264716e+06, -4.632382e+06, -4.49772e+06, -0.0029194115, -0.0029194115, -32223.215, -90880.12, -53846.58, -7088.037, 5132.3047, -171490.86, -2.3162025e+06, -3.7499648e+06, -337761.84, -0.00044375047, -0.00044375047, -183.67387, -508.92896, 360.0157, 783.5718, 1077.5416, -24474.727, -252544.33, -550740.4, -461764.9, 1.7347235e-18, 1.7347235e-18, 1.7347235e-18, 1.7347235e-18, -0.66832894, -56.14957, 389.08926, 93557.766, 1.3480576e+06, 2.2220808e+06, 1.7666935e-10];
}

/// Corners and qualities, `(x, y, quality)`, of goodFeaturesToTrackWithQuality on the generic
/// CPU path (`imgproc_feature.py`, "good_features_to_track").
#[allow(clippy::approx_constant, clippy::excessive_precision)]
mod ocv_good_features {
    #[rustfmt::skip]
    pub const F32_MAX10_Q0_01_D3: &[(f32, f32, f32)] = &[(19.0, 20.0, 9025.0), (12.0, 20.0, 9025.0), (19.0, 13.0, 9025.0), (12.0, 13.0, 9025.0), (9.0, 9.0, 7225.001), (3.0, 9.0, 7225.001), (9.0, 3.0, 7225.001), (3.0, 3.0, 7225.001)];
    #[rustfmt::skip]
    pub const F32_MAX10_Q0_01_D3_HARRIS: &[(f32, f32, f32)] = &[(19.0, 20.0, 1.2666075e+08), (12.0, 20.0, 1.2666075e+08), (19.0, 13.0, 1.2666075e+08), (12.0, 13.0, 1.2666075e+08), (9.0, 9.0, 8.117521e+07), (3.0, 9.0, 8.117521e+07), (9.0, 3.0, 8.117521e+07), (3.0, 3.0, 8.117521e+07)];
    #[rustfmt::skip]
    pub const F32_MAX3_Q0_01_D3: &[(f32, f32, f32)] = &[(19.0, 20.0, 9025.0), (12.0, 20.0, 9025.0), (19.0, 13.0, 9025.0)];
    #[rustfmt::skip]
    pub const F32_MAX0_Q0_01_D3: &[(f32, f32, f32)] = &[(19.0, 20.0, 9025.0), (12.0, 20.0, 9025.0), (19.0, 13.0, 9025.0), (12.0, 13.0, 9025.0), (9.0, 9.0, 7225.001), (3.0, 9.0, 7225.001), (9.0, 3.0, 7225.001), (3.0, 3.0, 7225.001)];
    #[rustfmt::skip]
    pub const F32_MAX10_Q0_01_D0: &[(f32, f32, f32)] = &[(19.0, 20.0, 9025.0), (12.0, 20.0, 9025.0), (19.0, 13.0, 9025.0), (12.0, 13.0, 9025.0), (9.0, 9.0, 7225.001), (3.0, 9.0, 7225.001), (9.0, 3.0, 7225.001), (3.0, 3.0, 7225.001)];
    #[rustfmt::skip]
    pub const F32_MAX10_Q0_5_D3: &[(f32, f32, f32)] = &[(19.0, 20.0, 9025.0), (12.0, 20.0, 9025.0), (19.0, 13.0, 9025.0), (12.0, 13.0, 9025.0), (9.0, 9.0, 7225.001), (3.0, 9.0, 7225.001), (9.0, 3.0, 7225.001), (3.0, 3.0, 7225.001)];
    #[rustfmt::skip]
    pub const F32_MAX10_Q0_01_D3_B5: &[(f32, f32, f32)] = &[(18.0, 19.0, 9025.0), (13.0, 19.0, 9025.0), (18.0, 14.0, 9025.0), (13.0, 14.0, 9025.0), (8.0, 8.0, 7225.0), (4.0, 8.0, 7225.0), (8.0, 4.0, 7225.0), (4.0, 4.0, 7225.0)];
    #[rustfmt::skip]
    pub const U8_MAX10_Q0_01_D3: &[(f32, f32, f32)] = &[(19.0, 20.0, 0.13879278), (12.0, 20.0, 0.13879278), (19.0, 13.0, 0.13879278), (12.0, 13.0, 0.13879278), (9.0, 9.0, 0.111111134), (9.0, 3.0, 0.111111134), (3.0, 9.0, 0.11111113), (3.0, 3.0, 0.11111113)];
    #[rustfmt::skip]
    pub const TILTED_U8: &[(f32, f32, f32)] = &[(12.0, 13.0, 0.034679256), (19.0, 20.0, 0.03466665), (12.0, 20.0, 0.03450256), (19.0, 13.0, 0.03446749), (3.0, 3.0, 0.027759314), (9.0, 9.0, 0.027745072), (3.0, 9.0, 0.027584583), (9.0, 3.0, 0.02754571)];
    #[rustfmt::skip]
    pub const TILTED_F32: &[(f32, f32, f32)] = &[(12.0, 13.0, 2255.0188), (19.0, 20.0, 2254.1992), (12.0, 20.0, 2243.5288), (19.0, 13.0, 2241.2485), (3.0, 3.0, 1805.0496), (9.0, 9.0, 1804.1233), (3.0, 9.0, 1793.6873), (9.0, 3.0, 1791.1594)];
    #[rustfmt::skip]
    pub const TILTED_F32_NAN: &[(f32, f32, f32)] = &[(12.0, 13.0, 2255.0188), (19.0, 20.0, 2254.1992), (12.0, 20.0, 2243.5288), (19.0, 13.0, 2241.2485), (3.0, 3.0, 1805.0496), (3.0, 9.0, 1793.6873), (9.0, 3.0, 1791.1594), (8.0, 8.0, 1604.1003)];
    #[rustfmt::skip]
    pub const TILTED_U8_HARRIS: &[(f32, f32, f32)] = &[(12.0, 13.0, 0.0020849633), (12.0, 20.0, 0.0019427605), (19.0, 13.0, 0.0018043013), (19.0, 20.0, 0.0016695869), (3.0, 3.0, 0.0013526538), (3.0, 9.0, 0.0012505035), (9.0, 3.0, 0.0011513501), (9.0, 9.0, 0.0010551943)];
    #[rustfmt::skip]
    pub const TILTED_F32_HARRIS: &[(f32, f32, f32)] = &[(12.0, 13.0, 8.815746e+06), (12.0, 20.0, 8.2144775e+06), (19.0, 13.0, 7.6290395e+06), (19.0, 20.0, 7.0594325e+06), (3.0, 3.0, 5.7193595e+06), (3.0, 9.0, 5.2874415e+06), (9.0, 3.0, 4.8681965e+06), (9.0, 9.0, 4.461625e+06)];
    #[rustfmt::skip]
    pub const TILTED_U8_B2: &[(f32, f32, f32)] = &[(13.0, 14.0, 0.03468898), (19.0, 20.0, 0.03468451), (13.0, 20.0, 0.034605272), (19.0, 14.0, 0.034592427), (4.0, 4.0, 0.027768753), (9.0, 9.0, 0.027763736), (4.0, 9.0, 0.027685735), (9.0, 4.0, 0.027671441)];
    #[rustfmt::skip]
    pub const TILTED_U8_G5: &[(f32, f32, f32)] = &[(13.0, 14.0, 0.22371621), (18.0, 19.0, 0.22360605), (13.0, 19.0, 0.22242497), (18.0, 14.0, 0.22212385), (4.0, 4.0, 0.17907384), (8.0, 8.0, 0.17894918), (4.0, 8.0, 0.17780016), (8.0, 4.0, 0.17746711)];
    #[rustfmt::skip]
    pub const TILTED_U8_SCHARR: &[(f32, f32, f32)] = &[(12.0, 13.0, 0.14739159), (19.0, 20.0, 0.14734116), (12.0, 20.0, 0.1466848), (19.0, 13.0, 0.14654452), (3.0, 3.0, 0.11798171), (9.0, 9.0, 0.117924735), (3.0, 9.0, 0.11728278), (9.0, 3.0, 0.117127284)];
    #[rustfmt::skip]
    pub const TILTED_U8_Q0_9_MASK_LEFT: &[(f32, f32, f32)] = &[(3.0, 3.0, 0.027759314), (9.0, 9.0, 0.027745072), (3.0, 9.0, 0.027584583), (9.0, 3.0, 0.02754571)];
    #[rustfmt::skip]
    pub const TILTED_U8_MASK_NO_BEST: &[(f32, f32, f32)] = &[(19.0, 20.0, 0.03466665), (12.0, 20.0, 0.03450256), (19.0, 13.0, 0.03446749), (3.0, 3.0, 0.027759314), (9.0, 9.0, 0.027745072), (3.0, 9.0, 0.027584583), (9.0, 3.0, 0.02754571)];
    #[rustfmt::skip]
    pub const RAMP_U8_HARRIS_MASK_INNER_Q1_5: &[(f32, f32, f32)] = &[(8.0, 7.0, -1.5136284e-06), (6.0, 7.0, -1.5136284e-06), (4.0, 7.0, -1.5136284e-06), (8.0, 5.0, -1.5136284e-06), (6.0, 5.0, -1.5136284e-06), (4.0, 5.0, -1.5136284e-06), (8.0, 3.0, -1.5136284e-06), (6.0, 3.0, -1.5136284e-06), (4.0, 3.0, -1.5136284e-06), (8.0, 1.0, -1.5136284e-06), (6.0, 1.0, -1.5136284e-06), (4.0, 1.0, -1.5136284e-06)];
    #[rustfmt::skip]
    pub const NOISE_U8_MAX0_D0_5: &[(f32, f32, f32)] = &[(1.0, 11.0, 0.075047515), (36.0, 30.0, 0.036337793), (3.0, 30.0, 0.036337793), (11.0, 29.0, 0.036337793), (11.0, 28.0, 0.036337793), (19.0, 26.0, 0.036337793), (19.0, 25.0, 0.036337793), (27.0, 23.0, 0.036337793), (27.0, 22.0, 0.036337793), (35.0, 21.0, 0.036337793), (2.0, 21.0, 0.036337793), (35.0, 20.0, 0.036337793), (2.0, 20.0, 0.036337793), (10.0, 18.0, 0.036337793), (10.0, 17.0, 0.036337793), (18.0, 16.0, 0.036337793), (18.0, 15.0, 0.036337793), (26.0, 13.0, 0.036337793), (26.0, 12.0, 0.036337793), (34.0, 10.0, 0.036337793), (34.0, 9.0, 0.036337793), (9.0, 8.0, 0.036337793), (9.0, 7.0, 0.036337793), (17.0, 5.0, 0.036337793), (17.0, 4.0, 0.036337793), (25.0, 3.0, 0.036337793), (25.0, 2.0, 0.036337793)];
    #[rustfmt::skip]
    pub const NOISE_U8_MAX0_D2_5: &[(f32, f32, f32)] = &[(1.0, 11.0, 0.075047515), (36.0, 30.0, 0.036337793), (3.0, 30.0, 0.036337793), (11.0, 29.0, 0.036337793), (19.0, 26.0, 0.036337793), (27.0, 23.0, 0.036337793), (35.0, 21.0, 0.036337793), (2.0, 21.0, 0.036337793), (10.0, 18.0, 0.036337793), (18.0, 16.0, 0.036337793), (26.0, 13.0, 0.036337793), (34.0, 10.0, 0.036337793), (9.0, 8.0, 0.036337793), (17.0, 5.0, 0.036337793), (25.0, 3.0, 0.036337793)];
    #[rustfmt::skip]
    pub const NOISE_U8_MAX0_D12_5: &[(f32, f32, f32)] = &[(1.0, 11.0, 0.075047515), (36.0, 30.0, 0.036337793), (3.0, 30.0, 0.036337793), (19.0, 26.0, 0.036337793), (26.0, 13.0, 0.036337793), (17.0, 4.0, 0.036337793)];
    #[rustfmt::skip]
    pub const NOISE_U8_MAX0_D100: &[(f32, f32, f32)] = &[(1.0, 11.0, 0.075047515)];
    #[rustfmt::skip]
    pub const TILES_U8_MAX0_D0_5: &[(f32, f32, f32)] = &[(40.0, 32.0, 0.13123158), (39.0, 32.0, 0.13123158), (36.0, 32.0, 0.13123158), (35.0, 32.0, 0.13123158), (32.0, 32.0, 0.13123158), (31.0, 32.0, 0.13123158), (28.0, 32.0, 0.13123158), (27.0, 32.0, 0.13123158), (24.0, 32.0, 0.13123158), (23.0, 32.0, 0.13123158), (20.0, 32.0, 0.13123158), (19.0, 32.0, 0.13123158), (16.0, 32.0, 0.13123158), (15.0, 32.0, 0.13123158), (12.0, 32.0, 0.13123158), (11.0, 32.0, 0.13123158), (8.0, 32.0, 0.13123158), (7.0, 32.0, 0.13123158), (4.0, 32.0, 0.13123158), (3.0, 32.0, 0.13123158), (40.0, 31.0, 0.13123158), (39.0, 31.0, 0.13123158), (36.0, 31.0, 0.13123158), (35.0, 31.0, 0.13123158), (32.0, 31.0, 0.13123158), (31.0, 31.0, 0.13123158), (28.0, 31.0, 0.13123158), (27.0, 31.0, 0.13123158), (24.0, 31.0, 0.13123158), (23.0, 31.0, 0.13123158), (20.0, 31.0, 0.13123158), (19.0, 31.0, 0.13123158), (16.0, 31.0, 0.13123158), (15.0, 31.0, 0.13123158), (12.0, 31.0, 0.13123158), (11.0, 31.0, 0.13123158), (8.0, 31.0, 0.13123158), (7.0, 31.0, 0.13123158), (4.0, 31.0, 0.13123158), (3.0, 31.0, 0.13123158), (40.0, 28.0, 0.13123158), (39.0, 28.0, 0.13123158), (36.0, 28.0, 0.13123158), (35.0, 28.0, 0.13123158), (32.0, 28.0, 0.13123158), (31.0, 28.0, 0.13123158), (28.0, 28.0, 0.13123158), (27.0, 28.0, 0.13123158), (24.0, 28.0, 0.13123158), (23.0, 28.0, 0.13123158), (20.0, 28.0, 0.13123158), (19.0, 28.0, 0.13123158), (16.0, 28.0, 0.13123158), (15.0, 28.0, 0.13123158), (12.0, 28.0, 0.13123158), (11.0, 28.0, 0.13123158), (8.0, 28.0, 0.13123158), (7.0, 28.0, 0.13123158), (4.0, 28.0, 0.13123158), (3.0, 28.0, 0.13123158), (40.0, 27.0, 0.13123158), (39.0, 27.0, 0.13123158), (36.0, 27.0, 0.13123158), (35.0, 27.0, 0.13123158), (32.0, 27.0, 0.13123158), (31.0, 27.0, 0.13123158), (28.0, 27.0, 0.13123158), (27.0, 27.0, 0.13123158), (24.0, 27.0, 0.13123158), (23.0, 27.0, 0.13123158), (20.0, 27.0, 0.13123158), (19.0, 27.0, 0.13123158), (16.0, 27.0, 0.13123158), (15.0, 27.0, 0.13123158), (12.0, 27.0, 0.13123158), (11.0, 27.0, 0.13123158), (8.0, 27.0, 0.13123158), (7.0, 27.0, 0.13123158), (4.0, 27.0, 0.13123158), (3.0, 27.0, 0.13123158), (40.0, 24.0, 0.13123158), (39.0, 24.0, 0.13123158), (36.0, 24.0, 0.13123158), (35.0, 24.0, 0.13123158), (32.0, 24.0, 0.13123158), (31.0, 24.0, 0.13123158), (28.0, 24.0, 0.13123158), (27.0, 24.0, 0.13123158), (24.0, 24.0, 0.13123158), (23.0, 24.0, 0.13123158), (20.0, 24.0, 0.13123158), (19.0, 24.0, 0.13123158), (16.0, 24.0, 0.13123158), (15.0, 24.0, 0.13123158), (12.0, 24.0, 0.13123158), (11.0, 24.0, 0.13123158), (8.0, 24.0, 0.13123158), (7.0, 24.0, 0.13123158), (4.0, 24.0, 0.13123158), (3.0, 24.0, 0.13123158), (40.0, 23.0, 0.13123158), (39.0, 23.0, 0.13123158), (36.0, 23.0, 0.13123158), (35.0, 23.0, 0.13123158), (32.0, 23.0, 0.13123158), (31.0, 23.0, 0.13123158), (28.0, 23.0, 0.13123158), (27.0, 23.0, 0.13123158), (24.0, 23.0, 0.13123158), (23.0, 23.0, 0.13123158), (20.0, 23.0, 0.13123158), (19.0, 23.0, 0.13123158), (16.0, 23.0, 0.13123158), (15.0, 23.0, 0.13123158), (12.0, 23.0, 0.13123158), (11.0, 23.0, 0.13123158), (8.0, 23.0, 0.13123158), (7.0, 23.0, 0.13123158), (4.0, 23.0, 0.13123158), (3.0, 23.0, 0.13123158), (40.0, 20.0, 0.13123158), (39.0, 20.0, 0.13123158), (36.0, 20.0, 0.13123158), (35.0, 20.0, 0.13123158), (32.0, 20.0, 0.13123158), (31.0, 20.0, 0.13123158), (28.0, 20.0, 0.13123158), (27.0, 20.0, 0.13123158), (24.0, 20.0, 0.13123158), (23.0, 20.0, 0.13123158), (20.0, 20.0, 0.13123158), (19.0, 20.0, 0.13123158), (16.0, 20.0, 0.13123158), (15.0, 20.0, 0.13123158), (12.0, 20.0, 0.13123158), (11.0, 20.0, 0.13123158), (8.0, 20.0, 0.13123158), (7.0, 20.0, 0.13123158), (4.0, 20.0, 0.13123158), (3.0, 20.0, 0.13123158), (40.0, 19.0, 0.13123158), (39.0, 19.0, 0.13123158), (36.0, 19.0, 0.13123158), (35.0, 19.0, 0.13123158), (32.0, 19.0, 0.13123158), (31.0, 19.0, 0.13123158), (28.0, 19.0, 0.13123158), (27.0, 19.0, 0.13123158), (24.0, 19.0, 0.13123158), (23.0, 19.0, 0.13123158), (20.0, 19.0, 0.13123158), (19.0, 19.0, 0.13123158), (16.0, 19.0, 0.13123158), (15.0, 19.0, 0.13123158), (12.0, 19.0, 0.13123158), (11.0, 19.0, 0.13123158), (8.0, 19.0, 0.13123158), (7.0, 19.0, 0.13123158), (4.0, 19.0, 0.13123158), (3.0, 19.0, 0.13123158), (40.0, 16.0, 0.13123158), (39.0, 16.0, 0.13123158), (36.0, 16.0, 0.13123158), (35.0, 16.0, 0.13123158), (32.0, 16.0, 0.13123158), (31.0, 16.0, 0.13123158), (28.0, 16.0, 0.13123158), (27.0, 16.0, 0.13123158), (24.0, 16.0, 0.13123158), (23.0, 16.0, 0.13123158), (20.0, 16.0, 0.13123158), (19.0, 16.0, 0.13123158), (16.0, 16.0, 0.13123158), (15.0, 16.0, 0.13123158), (12.0, 16.0, 0.13123158), (11.0, 16.0, 0.13123158), (8.0, 16.0, 0.13123158), (7.0, 16.0, 0.13123158), (4.0, 16.0, 0.13123158), (3.0, 16.0, 0.13123158), (40.0, 15.0, 0.13123158), (39.0, 15.0, 0.13123158), (36.0, 15.0, 0.13123158), (35.0, 15.0, 0.13123158), (32.0, 15.0, 0.13123158), (31.0, 15.0, 0.13123158), (28.0, 15.0, 0.13123158), (27.0, 15.0, 0.13123158), (24.0, 15.0, 0.13123158), (23.0, 15.0, 0.13123158), (20.0, 15.0, 0.13123158), (19.0, 15.0, 0.13123158), (16.0, 15.0, 0.13123158), (15.0, 15.0, 0.13123158), (12.0, 15.0, 0.13123158), (11.0, 15.0, 0.13123158), (8.0, 15.0, 0.13123158), (7.0, 15.0, 0.13123158), (4.0, 15.0, 0.13123158), (3.0, 15.0, 0.13123158), (40.0, 12.0, 0.13123158), (39.0, 12.0, 0.13123158), (36.0, 12.0, 0.13123158), (35.0, 12.0, 0.13123158), (32.0, 12.0, 0.13123158), (31.0, 12.0, 0.13123158), (28.0, 12.0, 0.13123158), (27.0, 12.0, 0.13123158), (24.0, 12.0, 0.13123158), (23.0, 12.0, 0.13123158), (20.0, 12.0, 0.13123158), (19.0, 12.0, 0.13123158), (16.0, 12.0, 0.13123158), (15.0, 12.0, 0.13123158), (12.0, 12.0, 0.13123158), (11.0, 12.0, 0.13123158), (8.0, 12.0, 0.13123158), (7.0, 12.0, 0.13123158), (4.0, 12.0, 0.13123158), (3.0, 12.0, 0.13123158), (40.0, 11.0, 0.13123158), (39.0, 11.0, 0.13123158), (36.0, 11.0, 0.13123158), (35.0, 11.0, 0.13123158), (32.0, 11.0, 0.13123158), (31.0, 11.0, 0.13123158), (28.0, 11.0, 0.13123158), (27.0, 11.0, 0.13123158), (24.0, 11.0, 0.13123158), (23.0, 11.0, 0.13123158), (20.0, 11.0, 0.13123158), (19.0, 11.0, 0.13123158), (16.0, 11.0, 0.13123158), (15.0, 11.0, 0.13123158), (12.0, 11.0, 0.13123158), (11.0, 11.0, 0.13123158), (8.0, 11.0, 0.13123158), (7.0, 11.0, 0.13123158), (4.0, 11.0, 0.13123158), (3.0, 11.0, 0.13123158), (40.0, 8.0, 0.13123158), (39.0, 8.0, 0.13123158), (36.0, 8.0, 0.13123158), (35.0, 8.0, 0.13123158), (32.0, 8.0, 0.13123158), (31.0, 8.0, 0.13123158), (28.0, 8.0, 0.13123158), (27.0, 8.0, 0.13123158), (24.0, 8.0, 0.13123158), (23.0, 8.0, 0.13123158), (20.0, 8.0, 0.13123158), (19.0, 8.0, 0.13123158), (16.0, 8.0, 0.13123158), (15.0, 8.0, 0.13123158), (12.0, 8.0, 0.13123158), (11.0, 8.0, 0.13123158), (8.0, 8.0, 0.13123158), (7.0, 8.0, 0.13123158), (4.0, 8.0, 0.13123158), (3.0, 8.0, 0.13123158), (40.0, 7.0, 0.13123158), (39.0, 7.0, 0.13123158), (36.0, 7.0, 0.13123158), (35.0, 7.0, 0.13123158), (32.0, 7.0, 0.13123158), (31.0, 7.0, 0.13123158), (28.0, 7.0, 0.13123158), (27.0, 7.0, 0.13123158), (24.0, 7.0, 0.13123158), (23.0, 7.0, 0.13123158), (20.0, 7.0, 0.13123158), (19.0, 7.0, 0.13123158), (16.0, 7.0, 0.13123158), (15.0, 7.0, 0.13123158), (12.0, 7.0, 0.13123158), (11.0, 7.0, 0.13123158), (8.0, 7.0, 0.13123158), (7.0, 7.0, 0.13123158), (4.0, 7.0, 0.13123158), (3.0, 7.0, 0.13123158), (40.0, 4.0, 0.13123158), (39.0, 4.0, 0.13123158), (36.0, 4.0, 0.13123158), (35.0, 4.0, 0.13123158), (32.0, 4.0, 0.13123158), (31.0, 4.0, 0.13123158), (28.0, 4.0, 0.13123158), (27.0, 4.0, 0.13123158), (24.0, 4.0, 0.13123158), (23.0, 4.0, 0.13123158), (20.0, 4.0, 0.13123158), (19.0, 4.0, 0.13123158), (16.0, 4.0, 0.13123158), (15.0, 4.0, 0.13123158), (12.0, 4.0, 0.13123158), (11.0, 4.0, 0.13123158), (8.0, 4.0, 0.13123158), (7.0, 4.0, 0.13123158), (4.0, 4.0, 0.13123158), (3.0, 4.0, 0.13123158), (40.0, 3.0, 0.13123158), (39.0, 3.0, 0.13123158), (36.0, 3.0, 0.13123158), (35.0, 3.0, 0.13123158), (32.0, 3.0, 0.13123158), (31.0, 3.0, 0.13123158), (28.0, 3.0, 0.13123158), (27.0, 3.0, 0.13123158), (24.0, 3.0, 0.13123158), (23.0, 3.0, 0.13123158), (20.0, 3.0, 0.13123158), (19.0, 3.0, 0.13123158), (16.0, 3.0, 0.13123158), (15.0, 3.0, 0.13123158), (12.0, 3.0, 0.13123158), (11.0, 3.0, 0.13123158), (8.0, 3.0, 0.13123158), (7.0, 3.0, 0.13123158), (4.0, 3.0, 0.13123158), (3.0, 3.0, 0.13123158), (38.0, 34.0, 0.08748773), (34.0, 34.0, 0.08748773), (30.0, 34.0, 0.08748773), (26.0, 34.0, 0.08748773), (22.0, 34.0, 0.08748773), (18.0, 34.0, 0.08748773), (14.0, 34.0, 0.08748773), (10.0, 34.0, 0.08748773), (6.0, 34.0, 0.08748773), (2.0, 34.0, 0.08748773), (41.0, 34.0, 0.08748772)];
    #[rustfmt::skip]
    pub const TILES_U8_MAX0_D2_5: &[(f32, f32, f32)] = &[(40.0, 32.0, 0.13123158), (36.0, 32.0, 0.13123158), (32.0, 32.0, 0.13123158), (28.0, 32.0, 0.13123158), (24.0, 32.0, 0.13123158), (20.0, 32.0, 0.13123158), (16.0, 32.0, 0.13123158), (12.0, 32.0, 0.13123158), (8.0, 32.0, 0.13123158), (4.0, 32.0, 0.13123158), (40.0, 28.0, 0.13123158), (36.0, 28.0, 0.13123158), (32.0, 28.0, 0.13123158), (28.0, 28.0, 0.13123158), (24.0, 28.0, 0.13123158), (20.0, 28.0, 0.13123158), (16.0, 28.0, 0.13123158), (12.0, 28.0, 0.13123158), (8.0, 28.0, 0.13123158), (4.0, 28.0, 0.13123158), (40.0, 24.0, 0.13123158), (36.0, 24.0, 0.13123158), (32.0, 24.0, 0.13123158), (28.0, 24.0, 0.13123158), (24.0, 24.0, 0.13123158), (20.0, 24.0, 0.13123158), (16.0, 24.0, 0.13123158), (12.0, 24.0, 0.13123158), (8.0, 24.0, 0.13123158), (4.0, 24.0, 0.13123158), (40.0, 20.0, 0.13123158), (36.0, 20.0, 0.13123158), (32.0, 20.0, 0.13123158), (28.0, 20.0, 0.13123158), (24.0, 20.0, 0.13123158), (20.0, 20.0, 0.13123158), (16.0, 20.0, 0.13123158), (12.0, 20.0, 0.13123158), (8.0, 20.0, 0.13123158), (4.0, 20.0, 0.13123158), (40.0, 16.0, 0.13123158), (36.0, 16.0, 0.13123158), (32.0, 16.0, 0.13123158), (28.0, 16.0, 0.13123158), (24.0, 16.0, 0.13123158), (20.0, 16.0, 0.13123158), (16.0, 16.0, 0.13123158), (12.0, 16.0, 0.13123158), (8.0, 16.0, 0.13123158), (4.0, 16.0, 0.13123158), (40.0, 12.0, 0.13123158), (36.0, 12.0, 0.13123158), (32.0, 12.0, 0.13123158), (28.0, 12.0, 0.13123158), (24.0, 12.0, 0.13123158), (20.0, 12.0, 0.13123158), (16.0, 12.0, 0.13123158), (12.0, 12.0, 0.13123158), (8.0, 12.0, 0.13123158), (4.0, 12.0, 0.13123158), (40.0, 8.0, 0.13123158), (36.0, 8.0, 0.13123158), (32.0, 8.0, 0.13123158), (28.0, 8.0, 0.13123158), (24.0, 8.0, 0.13123158), (20.0, 8.0, 0.13123158), (16.0, 8.0, 0.13123158), (12.0, 8.0, 0.13123158), (8.0, 8.0, 0.13123158), (4.0, 8.0, 0.13123158), (40.0, 4.0, 0.13123158), (36.0, 4.0, 0.13123158), (32.0, 4.0, 0.13123158), (28.0, 4.0, 0.13123158), (24.0, 4.0, 0.13123158), (20.0, 4.0, 0.13123158), (16.0, 4.0, 0.13123158), (12.0, 4.0, 0.13123158), (8.0, 4.0, 0.13123158), (4.0, 4.0, 0.13123158), (38.0, 34.0, 0.08748773), (34.0, 34.0, 0.08748773), (30.0, 34.0, 0.08748773), (26.0, 34.0, 0.08748773), (22.0, 34.0, 0.08748773), (18.0, 34.0, 0.08748773), (14.0, 34.0, 0.08748773), (10.0, 34.0, 0.08748773), (6.0, 34.0, 0.08748773), (2.0, 34.0, 0.08748773)];
    #[rustfmt::skip]
    pub const TILES_U8_MAX15_D6_5: &[(f32, f32, f32)] = &[(40.0, 32.0, 0.13123158), (32.0, 32.0, 0.13123158), (24.0, 32.0, 0.13123158), (16.0, 32.0, 0.13123158), (8.0, 32.0, 0.13123158), (3.0, 27.0, 0.13123158), (40.0, 24.0, 0.13123158), (32.0, 24.0, 0.13123158), (24.0, 24.0, 0.13123158), (16.0, 24.0, 0.13123158), (8.0, 20.0, 0.13123158), (40.0, 16.0, 0.13123158), (32.0, 16.0, 0.13123158), (24.0, 16.0, 0.13123158), (16.0, 16.0, 0.13123158)];
}

/// Corners, `(x, y)`, refined by cornerSubPix (`imgproc_feature.py`, "corner_sub_pix").
#[allow(clippy::approx_constant, clippy::excessive_precision)]
mod ocv_corner_sub_pix {
    #[rustfmt::skip]
    pub const F32_WIN3_ZERO1: &[(f32, f32)] = &[(3.4999137, 3.4999137), (11.499913, 3.5000863), (3.5000863, 11.500087), (11.500087, 11.500087)];
    #[rustfmt::skip]
    pub const F32_WIN2_ONE_ITER: &[(f32, f32)] = &[(3.5666766, 3.5666766), (11.346961, 3.6530392), (3.7579787, 11.512815), (11.433323, 11.433323)];
    #[rustfmt::skip]
    pub const U8_WIN3X2: &[(f32, f32)] = &[(4.6027126, 3.6290064), (12.337652, 3.5316834), (4.570961, 10.351115), (12.373293, 10.454198), (4.6028666, 3.6289575), (4.57095, 10.351094), (12.337775, 3.5317183), (3.7278323, 14.168541), (1.0, 2.0), (12.0, 17.0), (0.0, 0.0), (9.0, 17.0), (19.0, 8.0)];
    #[rustfmt::skip]
    pub const U8_WIN2X4: &[(f32, f32)] = &[(4.585602, 3.633441), (12.386772, 3.572829), (4.527472, 10.332178), (12.451129, 10.396738), (2.0, 2.0), (2.0, 9.0), (12.386726, 3.5725923), (3.0, 16.0), (1.6709046, 2.5437412), (12.0, 17.0), (0.0, 0.0), (9.0, 17.0), (19.0, 8.0)];
    #[rustfmt::skip]
    pub const U8_WIN1X1: &[(f32, f32)] = &[(4.6014433, 3.7426093), (12.0, 5.0), (4.512354, 10.095736), (12.239719, 10.419208), (2.0, 2.0), (2.0, 9.0), (13.25, 2.5)];
    #[rustfmt::skip]
    pub const U8_LARGEST_WIN7X6: &[(f32, f32)] = &[(7.28753, 6.3723645), (4.0522346, 6.6762624), (7.2874856, 6.372607)];
    #[rustfmt::skip]
    pub const U8_WIN3X2_ZONE0X0: &[(f32, f32)] = &[(4.6030526, 3.6290221), (12.337517, 3.5318112), (4.5713563, 10.35107), (12.373066, 10.454111), (4.6025796, 3.6289058), (4.570889, 10.351188), (12.337845, 3.531655)];
    #[rustfmt::skip]
    pub const U8_WIN3X2_ZONE1X1: &[(f32, f32)] = &[(4.5213823, 3.565787), (12.4761305, 3.4340503), (4.470918, 10.4309225), (12.532365, 10.569462), (4.5215755, 3.5657084), (4.470891, 10.430907), (12.476412, 3.4339802)];
    #[rustfmt::skip]
    pub const U8_WIN3X2_ZONE2X1: &[(f32, f32)] = &[(4.523407, 3.5832646), (12.474111, 3.4160612), (4.473044, 10.4125595), (12.530008, 10.588329), (4.523578, 3.5831873), (4.4729266, 10.412533), (12.474159, 3.4160469)];
    #[rustfmt::skip]
    pub const U8_EDGES_ONE_ITER: &[(f32, f32)] = &[(1.5775176, 2.6036134), (17.418081, 8.398196), (3.906496, 1.1104625), (12.094173, 15.884508)];
    #[rustfmt::skip]
    pub const U8_WIN3X2_COUNT1: &[(f32, f32)] = &[(4.5415573, 3.7075667), (12.41256, 3.7348309), (4.5863886, 10.315801), (12.36778, 10.512508), (4.4985805, 3.4626374), (4.327088, 9.813669), (12.324272, 3.3966026), (3.7278323, 14.168541), (1.0, 2.0), (12.100264, 15.679178), (1.5324109, 0.8867857), (9.100264, 15.679178), (17.27678, 8.358422)];
    #[rustfmt::skip]
    pub const U8_WIN3X2_COUNT2: &[(f32, f32)] = &[(4.616201, 3.6228688), (12.334547, 3.5272765), (4.5678406, 10.352717), (12.3712435, 10.448831), (4.6233087, 3.6389096), (4.5689054, 10.196732), (12.332685, 3.541056), (3.7278323, 14.168541), (1.0, 2.0), (12.0, 17.0), (0.0, 0.0), (9.0, 17.0), (19.0, 8.0)];
    #[rustfmt::skip]
    pub const U8_WIN3X2_COUNT3: &[(f32, f32)] = &[(4.6000867, 3.6299706), (12.338109, 3.5321076), (4.571776, 10.35112), (12.3739605, 10.454662), (4.59891, 3.6290882), (4.567587, 10.349115), (12.339137, 3.531019), (3.7278323, 14.168541), (1.0, 2.0), (12.0, 17.0), (0.0, 0.0), (9.0, 17.0), (19.0, 8.0)];
    #[rustfmt::skip]
    pub const F32_WIN3X2: &[(f32, f32)] = &[(4.6027126, 3.6290064), (12.337652, 3.5316834), (4.5709605, 10.351115), (12.373293, 10.454198), (4.602867, 3.6289575), (4.57095, 10.351094), (12.337775, 3.5317183), (3.7278373, 14.1685295), (1.0, 2.0), (12.0, 17.0), (0.0, 0.0), (9.0, 17.0), (19.0, 8.0)];
    #[rustfmt::skip]
    pub const F32_WIN2X4: &[(f32, f32)] = &[(4.585602, 3.633441), (12.386772, 3.572829), (4.527472, 10.332179), (12.451129, 10.396739), (2.0, 2.0), (2.0, 9.0), (12.386726, 3.5725923), (3.0, 16.0), (1.6709046, 2.5437415), (12.0, 17.0), (0.0, 0.0), (9.0, 17.0), (19.0, 8.0)];
    #[rustfmt::skip]
    pub const F32_WIN1X1: &[(f32, f32)] = &[(4.601444, 3.7426088), (12.0, 5.0), (4.512354, 10.095736), (12.239721, 10.419207), (2.0, 2.0), (2.0, 9.0), (13.25, 2.5)];
    #[rustfmt::skip]
    pub const F32_LARGEST_WIN7X6: &[(f32, f32)] = &[(7.28753, 6.3723645), (4.0522346, 6.676263), (7.2874856, 6.3726077)];
    #[rustfmt::skip]
    pub const F32_WIN3X2_ZONE0X0: &[(f32, f32)] = &[(4.6030526, 3.6290221), (12.337517, 3.5318115), (4.5713563, 10.35107), (12.373066, 10.454111), (4.6025796, 3.6289058), (4.570889, 10.351188), (12.337845, 3.531655)];
    #[rustfmt::skip]
    pub const F32_WIN3X2_ZONE1X1: &[(f32, f32)] = &[(4.5213823, 3.565787), (12.4761305, 3.4340503), (4.470918, 10.4309225), (12.532366, 10.569462), (4.5215755, 3.5657084), (4.4708905, 10.430907), (12.476412, 3.4339805)];
    #[rustfmt::skip]
    pub const F32_WIN3X2_ZONE2X1: &[(f32, f32)] = &[(4.523407, 3.5832644), (12.474111, 3.4160612), (4.473044, 10.4125595), (12.530008, 10.58833), (4.5235786, 3.5831878), (4.4729266, 10.412534), (12.474159, 3.4160466)];
    #[rustfmt::skip]
    pub const F32_EDGES_ONE_ITER: &[(f32, f32)] = &[(1.5775173, 2.6036136), (17.418081, 8.398195), (3.9064953, 1.110465), (12.094174, 15.884506)];
    #[rustfmt::skip]
    pub const F32_WIN3X2_COUNT1: &[(f32, f32)] = &[(4.5415983, 3.7075841), (12.412611, 3.7348168), (4.586432, 10.315791), (12.367839, 10.512515), (4.4985805, 3.4626374), (4.327088, 9.813669), (12.324272, 3.3966026), (3.7278373, 14.1685295), (1.0, 2.0), (12.1002655, 15.679175), (1.5324116, 0.88678545), (9.100263, 15.679179), (17.276781, 8.35842)];
    #[rustfmt::skip]
    pub const F32_WIN3X2_COUNT2: &[(f32, f32)] = &[(4.6161914, 3.622871), (12.334534, 3.5272741), (4.567832, 10.352716), (12.371231, 10.448831), (4.6233087, 3.6389096), (4.5689054, 10.196732), (12.3326845, 3.541056), (3.7278373, 14.1685295), (1.0, 2.0), (12.0, 17.0), (0.0, 0.0), (9.0, 17.0), (19.0, 8.0)];
    #[rustfmt::skip]
    pub const F32_WIN3X2_COUNT3: &[(f32, f32)] = &[(4.600089, 3.6299698), (12.338111, 3.532108), (4.571778, 10.35112), (12.373963, 10.454662), (4.5989103, 3.6290882), (4.567587, 10.349115), (12.339137, 3.531019), (3.7278373, 14.1685295), (1.0, 2.0), (12.0, 17.0), (0.0, 0.0), (9.0, 17.0), (19.0, 8.0)];
    #[rustfmt::skip]
    pub const U8_NEXT_POINT_ROUNDED_INSIDE: &[(f32, f32)] = &[(3.2473493, -0.44316426)];
    #[rustfmt::skip]
    pub const U8_NEXT_POINT_ROUNDED_OUTSIDE: &[(f32, f32)] = &[(15.0, 14.25)];
    #[rustfmt::skip]
    pub const F32_LOW_CONTRAST_2_20: &[(f32, f32)] = &[(4.6027126, 3.6290064), (12.337652, 3.5316834), (4.5709605, 10.351115), (12.373293, 10.454198)];
    #[rustfmt::skip]
    pub const F32_LOW_CONTRAST_2_34: &[(f32, f32)] = &[(4.0, 4.0), (12.0, 5.0), (5.0, 10.0), (13.0, 11.0)];
    #[rustfmt::skip]
    pub const U8_MOVES_OF_THE_WINDOW: &[(f32, f32)] = &[(7.5, 7.5), (7.5, 7.5), (7.5, 7.5), (5.25, 7.5)];
    #[rustfmt::skip]
    pub const F32_NAN: &[(f32, f32)] = &[(4.6027126, 3.6290064), (12.412611, 3.7348168), (4.5709605, 10.351115), (12.373293, 10.454198), (4.602867, 3.6289575), (4.57095, 10.351094), (13.25, 2.5)];
    #[rustfmt::skip]
    pub const SLOW_COUNT1: &[(f32, f32)] = &[(8.845246, 10.524361), (8.98595, 10.571699)];
    #[rustfmt::skip]
    pub const SLOW_COUNT99: &[(f32, f32)] = &[(8.75666, 10.5), (8.732839, 10.5)];
    #[rustfmt::skip]
    pub const SLOW_COUNT100: &[(f32, f32)] = &[(8.756656, 10.5), (8.7328415, 10.5)];
    #[rustfmt::skip]
    pub const SLOW_COUNT5_EPS100: &[(f32, f32)] = &[(8.760705, 10.50111), (8.74428, 10.503143)];
    #[rustfmt::skip]
    pub const SLOW_EPS0_01_COUNT1: &[(f32, f32)] = &[(8.754778, 10.499486), (8.735277, 10.500673)];
}

mod ocv_reference_image {
    pub const GAUSSIAN_7X7_S2: &[u8] =
        include_bytes!("data/imgproc_reference_image/gaussian_7x7_s2.bin");
    pub const BLUR_3X3: &[u8] = include_bytes!("data/imgproc_reference_image/blur_3x3.bin");
    pub const BLUR_5X5: &[u8] = include_bytes!("data/imgproc_reference_image/blur_5x5.bin");
    pub const SOBEL_DX1_K3_S1: &[u8] =
        include_bytes!("data/imgproc_reference_image/sobel_dx1_k3_s1.bin");
    pub const SOBEL_DX1_K3_S0_25: &[u8] =
        include_bytes!("data/imgproc_reference_image/sobel_dx1_k3_s0_25.bin");
    pub const LAPLACIAN_K3: &[u8] = include_bytes!("data/imgproc_reference_image/laplacian_k3.bin");
    pub const BOX_FILTER_3X3_UNNORMALIZED: &[u8] =
        include_bytes!("data/imgproc_reference_image/box_filter_3x3_unnormalized.bin");
    pub const THRESHOLD_BINARY_127_300: &[u8] =
        include_bytes!("data/imgproc_reference_image/threshold_binary_127_300.bin");
    pub const THRESHOLD_BINARY_127_200_6: &[u8] =
        include_bytes!("data/imgproc_reference_image/threshold_binary_127_200_6.bin");
    pub const THRESHOLD_BINARY_M1_255: &[u8] =
        include_bytes!("data/imgproc_reference_image/threshold_binary_m1_255.bin");
    pub const WARP_PERSPECTIVE_LINEAR_T0_5_0_25_REPLICATE: &[u8] = include_bytes!(
        "data/imgproc_reference_image/warp_perspective_linear_t0_5_0_25_replicate.bin"
    );
}

#[test]
fn reference_image_is_the_orb_fixture_image() {
    assert_eq!(fnv1a32(&reference_image().data), 0xf5e2_871e);
}

/// `gaussian_blur` 7x7, sigma 2, on a whole Mat: OpenCV's bit-exact 8U path (fixture
/// `gaussian_7x7_s2`, FNV-1a 0xbdd4e952). The ORB-path value 0x14ba8ae3 quoted in #157 is
/// OpenCV's float `sepFilter2D` path, which a submatrix takes; it belongs to the
/// features2d step of #268.
#[test]
fn reference_image_gaussian_blur_7x7_sigma_2_matches_opencv() {
    let img = reference_image();
    let g = gaussian_blur(&img, Size2i::new(7, 7), 2.0, 2.0, B101).unwrap();
    assert_reference_output("gaussian 7x7 s2", &g, ocv_reference_image::GAUSSIAN_7X7_S2);
}

#[test]
fn reference_image_blur_matches_opencv() {
    let img = reference_image();
    let c = Point2i::new(-1, -1);
    let b3 = blur(&img, Size2i::new(3, 3), c, B101).unwrap();
    assert_reference_output("blur 3x3", &b3, ocv_reference_image::BLUR_3X3);
    let b5 = blur(&img, Size2i::new(5, 5), c, B101).unwrap();
    assert_reference_output("blur 5x5", &b5, ocv_reference_image::BLUR_5X5);
}

#[test]
fn reference_image_u8_sobel_and_laplacian_match_opencv() {
    let img = reference_image();
    let s1 = sobel(&img, 1, 0, 3, 1.0, 0.0, B101).unwrap();
    assert_reference_output(
        "sobel dx k3 scale 1",
        &s1,
        ocv_reference_image::SOBEL_DX1_K3_S1,
    );
    let s025 = sobel(&img, 1, 0, 3, 0.25, 0.0, B101).unwrap();
    assert_reference_output(
        "sobel dx k3 scale 0.25",
        &s025,
        ocv_reference_image::SOBEL_DX1_K3_S0_25,
    );
    let l = laplacian(&img, 3, 1.0, 0.0, B101).unwrap();
    assert_reference_output("laplacian k3", &l, ocv_reference_image::LAPLACIAN_K3);
}

#[test]
fn reference_image_box_filter_unnormalized_matches_opencv() {
    let img = reference_image();
    let b = box_filter(&img, Size2i::new(3, 3), Point2i::new(-1, -1), false, B101).unwrap();
    assert_reference_output(
        "box filter 3x3 unnormalized",
        &b,
        ocv_reference_image::BOX_FILTER_3X3_UNNORMALIZED,
    );
}

#[test]
fn reference_image_threshold_matches_opencv() {
    let img = reference_image();
    let bin = ThresholdTypes::THRESH_BINARY;
    let (_, t300) = threshold(&img, 127.0, 300.0, bin).unwrap();
    assert_reference_output(
        "threshold 127 maxval 300",
        &t300,
        ocv_reference_image::THRESHOLD_BINARY_127_300,
    );
    let (_, t2006) = threshold(&img, 127.0, 200.6, bin).unwrap();
    assert_reference_output(
        "threshold 127 maxval 200.6",
        &t2006,
        ocv_reference_image::THRESHOLD_BINARY_127_200_6,
    );
    let (_, tm1) = threshold(&img, -1.0, 255.0, bin).unwrap();
    assert_reference_output(
        "threshold -1 maxval 255",
        &tm1,
        ocv_reference_image::THRESHOLD_BINARY_M1_255,
    );
}

/// u8 linear warp by (0.5, 0.25) with a replicate border: OpenCV's fixed-point coordinates
/// and weights (#237). It matches in every build: the scalar and simd builds share one path.
#[test]
fn reference_image_warp_perspective_translation_matches_opencv() {
    let img = reference_image();
    let m = m3([1.0, 0.0, 0.5, 0.0, 1.0, 0.25, 0.0, 0.0, 1.0]);
    let w = warp_perspective(
        &img,
        &m,
        Size2i::new(192, 192),
        InterpolationFlags::Linear,
        BorderTypes::Replicate,
        Scalar::all(0u8),
    )
    .unwrap();
    assert_reference_output(
        "warp_perspective linear (0.5, 0.25) replicate",
        &w,
        ocv_reference_image::WARP_PERSPECTIVE_LINEAR_T0_5_0_25_REPLICATE,
    );
}
