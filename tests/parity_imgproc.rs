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
use purecv::core::{Matrix, Point2f};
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
/// Flipped by the fix for #231; the integer truncation it also hits is #157.
#[test]
#[ignore = "diverges from OpenCV 4.10.0, see #231"]
fn bilateral_filter_matches_opencv() {
    let src = pattern_u8(8, 8, 1);
    let d = bilateral_filter(&src, 5, 50.0, 50.0, B101).unwrap();
    assert_eq!(d.data, OCV_BILATERAL_FILTER_U8_D5_SC50_SS50.to_vec());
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

/// OpenCV's 8U INTER_LINEAR uses 11-bit fixed-point coefficients; purecv's f64 path differs by 1.
#[test]
#[ignore = "diverges from OpenCV 4.10.0, see #236"]
fn resize_u8_linear_matches_opencv_fixed_point() {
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

/// purecv rounds float outputs to integers (`interpolated.round()` for every `T`).
#[test]
#[ignore = "diverges from OpenCV 4.10.0, see #236"]
fn resize_f32_keeps_fractions() {
    let src = to_f32(&pattern_u8(8, 8, 1));
    let dst = resize(&src, Size::new(5, 5)).unwrap();
    assert_close(
        &dst.data,
        &OCV_RESIZE_F32_8X8_TO_5X5_LINEAR,
        1e-5,
        "f32 8x8 -> 5x5",
    );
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
#[ignore = "diverges from OpenCV 4.10.0, see #190"]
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

/// OpenCV quantises map coordinates to 1/32 pixel (INTER_BITS = 5) and, for 8U, blends with
/// 15-bit fixed-point weights. purecv uses the exact fraction (and truncates on the scalar path).
#[test]
#[ignore = "diverges from OpenCV 4.10.0, see #237"]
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
#[ignore = "diverges from OpenCV 4.10.0, see #237"]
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
#[ignore = "diverges from OpenCV 4.10.0, see #190"]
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

/// purecv rounds float pyramid outputs to integers.
#[test]
#[ignore = "diverges from OpenCV 4.10.0, see #238"]
fn pyr_down_f32_keeps_fractions() {
    let dst = pyr_down(&to_f32(&pattern_u8(8, 8, 1)), None, B101).unwrap();
    assert_close(&dst.data, &OCV_PYRAMIDS_DOWN_F32_8X8, 1e-6, "f32");
}

/// OpenCV's pyrUp has its own right/bottom edge rule (and supports odd destination sizes by
/// replicating the last row/column); purecv's reflect-101 of the source differs there.
#[test]
#[ignore = "diverges from OpenCV 4.10.0, see #238"]
fn pyr_up_u8_matches_opencv() {
    let dst = pyr_up(&pattern_u8(6, 6, 1), None, B101).unwrap();
    assert_eq!(dst.data, OCV_PYRAMIDS_UP_U8_6X6.to_vec());
}

/// OpenCV's `FixPtCast` (`(x + 128) >> 8`, an arithmetic shift) rounds -36.5 to -36; purecv's
/// `round()` gives -37.
#[test]
#[ignore = "diverges from OpenCV 4.10.0, see #190"]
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
// cvt_color (imgproc_color_hist.py, "cvt_color", "rgb2gray_exhaustive")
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

/// OpenCV 4.10.0 `RGB2Gray<uchar>`: `(9798 R + 19235 G + 3735 B + 16384) >> 15`. The script
/// checks that this formula equals `cv2.cvtColor` on all 2^24 triples. purecv differs on 21,247
/// triples without `simd` (f32 coefficients) and on 2,231,218 with `simd` (8-bit 77/150/29).
#[test]
#[ignore = "diverges from OpenCV 4.10.0, see #191"]
fn cvt_color_rgb_to_gray_exhaustive() {
    let mut src = Matrix::<u8>::new(4096, 4096, 3);
    for i in 0..(1usize << 24) {
        src.data[i * 3] = (i >> 16) as u8;
        src.data[i * 3 + 1] = (i >> 8) as u8;
        src.data[i * 3 + 2] = i as u8;
    }
    let gray = cvt_color(&src, ColorConversionCode::COLOR_RGB2GRAY).unwrap();
    let mut mismatches = 0usize;
    for i in 0..(1usize << 24) {
        let (r, g, b) = (i >> 16 & 255, i >> 8 & 255, i & 255);
        let expected = ((r * 9798 + g * 19235 + b * 3735 + (1 << 14)) >> 15) as u8;
        mismatches += usize::from(gray.data[i] != expected);
    }
    assert_eq!(mismatches, 0);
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
    let cases: [(&str, Matrix<f32>, &[f32]); 6] = [
        (
            "scale 1",
            calc_back_project(&[&img], &[0], &[8], &h8, &[r256()], 1.0).unwrap(),
            &OCV_CALC_BACK_PROJECT_U8_8BINS_SCALE1,
        ),
        (
            "scale 0.5",
            calc_back_project(&[&img], &[0], &[8], &h8, &[r256()], 0.5).unwrap(),
            &OCV_CALC_BACK_PROJECT_U8_8BINS_SCALE0_5,
        ),
        (
            "scale 50",
            calc_back_project(&[&img], &[0], &[8], &h8, &[r256()], 50.0).unwrap(),
            &OCV_CALC_BACK_PROJECT_U8_8BINS_SCALE50_SATURATES,
        ),
        (
            "out of range",
            calc_back_project(&[&img], &[0], &[4], &h4, &[uni(50.0, 200.0)], 1.0).unwrap(),
            &OCV_CALC_BACK_PROJECT_U8_4BINS_50_200_OUT_OF_RANGE_ZERO,
        ),
        (
            "f32 src",
            calc_back_project(&[&to_f32(&img)], &[0], &[8], &h8, &[r256()], 1.0).unwrap(),
            &OCV_CALC_BACK_PROJECT_F32_8BINS_SCALE1,
        ),
        (
            "2-D",
            calc_back_project(&[&img3], &[0, 2], &[4, 4], &h2, &[r256(), r256()], 1.0).unwrap(),
            &OCV_CALC_BACK_PROJECT_U8C3_CH0_CH2_SCALE1,
        ),
    ];
    for (what, bp, expected) in cases {
        assert_close(&bp.data, expected, 0.0, what);
    }
}

/// OpenCV writes the back projection in the images' depth: u8 images get
/// `saturate_cast<uchar>(h * scale)` (rounded), f32 images get the unclamped product.
/// purecv always returns f32, unrounded, clamped to [0, 255].
#[test]
#[ignore = "diverges from OpenCV 4.10.0, see #240"]
fn calc_back_project_output_depth() {
    let img = pattern_u8(8, 8, 1);
    let h8 = calc_hist(&[&img], &[0], None, &[8], &[uni(0.0, 256.0)], false, None).unwrap();
    let u = calc_back_project(&[&img], &[0], &[8], &h8, &[uni(0.0, 256.0)], 0.3).unwrap();
    assert_close(
        &u.data,
        &OCV_CALC_BACK_PROJECT_U8_8BINS_SCALE0_3,
        0.0,
        "u8 rounds",
    );
    let f = calc_back_project(&[&to_f32(&img)], &[0], &[8], &h8, &[uni(0.0, 256.0)], 50.0).unwrap();
    assert_close(
        &f.data,
        &OCV_CALC_BACK_PROJECT_F32_8BINS_SCALE50,
        0.0,
        "f32 not clamped",
    );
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
#[ignore = "diverges from OpenCV 4.10.0, see #239"]
fn hist_comp_methods_discriminants_match_opencv() {
    assert_eq!(HistCompMethods::Intersection as i32, 2);
    assert_eq!(HistCompMethods::Bhattacharyya as i32, 3);
    assert_eq!(HistCompMethods::ChiSqrAlt as i32, 4);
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
#[ignore = "diverges from OpenCV 4.10.0, see #190"]
fn equalize_hist_ties_round_half_to_even() {
    let src = Matrix::from_vec(1, 7, 1, vec![0u8, 10, 20, 30, 40, 50, 60]);
    assert_eq!(
        equalize_hist(&src).unwrap().data,
        OCV_EQUALIZE_HIST_U8_TIE_HALF_EVEN.to_vec()
    );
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
#[ignore = "diverges from OpenCV 4.10.0, see #241"]
fn clahe_pads_like_opencv() {
    let c = Clahe::new(0.0, Size2i::new(2, 2));
    assert_eq!(
        c.apply_u8(&pattern_quad(30, 29)).unwrap().data,
        OCV_CLAHE_U8_30X29_CLIP0_0_TILES2X2.to_vec()
    );
}

/// OpenCV computes the LUT and the bilinear blend in `float` and rounds half to even.
#[test]
#[ignore = "diverges from OpenCV 4.10.0, see #190"]
fn clahe_rounding_matches_opencv() {
    let c = Clahe::new(2.0, Size2i::new(4, 4));
    assert_eq!(
        c.apply_u8(&pattern_quad(32, 32)).unwrap().data,
        OCV_CLAHE_U8_32X32_CLIP2_0_TILES4X4.to_vec()
    );
}

// ---------------------------------------------------------------------------------------
// canny (imgproc_feature.py, "canny")
// ---------------------------------------------------------------------------------------

/// OpenCV: single-pixel edges (`m > left && m >= right` non-maximum suppression on CV_16S
/// Sobel with BORDER_REPLICATE), and border pixels can be edges.
#[test]
#[ignore = "diverges from OpenCV 4.10.0, see #242"]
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

// ---------------------------------------------------------------------------------------
// corner responses, good_features_to_track, corner_sub_pix (imgproc_feature.py)
// ---------------------------------------------------------------------------------------

/// OpenCV scales the Sobel derivatives by 1 / (2^(ksize-1) * block_size) (and 1/255 for 8U)
/// and sums the block without normalising, so its responses are smaller by a constant factor.
#[test]
#[ignore = "diverges from OpenCV 4.10.0, see #243"]
fn corner_responses_are_normalised_like_opencv() {
    let sq = to_f32(&square_u8(16, 20, 220, 4, 12));
    let h = corner_harris(&sq, 3, 3, 0.04, B101).unwrap();
    assert_close(&h.data, &OCV_CORNERS_HARRIS_F32_B3_K3_0_04, 1e-4, "harris");
    let m = corner_min_eigen_val(&sq, 3, 3, B101).unwrap();
    assert_close(&m.data, &OCV_CORNERS_MIN_EIGEN_F32_B3_K3, 1e-4, "min eigen");
    let ev = corner_eigen_vals_and_vecs(&sq, 3, 3, B101).unwrap();
    let eigenvalues: Vec<f32> = ev.data.chunks(6).flat_map(|p| [p[0], p[1]]).collect();
    let expected: Vec<f32> = OCV_CORNERS_EIGEN_VALS_VECS_F32_B3_K3
        .chunks(6)
        .flat_map(|p| [p[0], p[1]])
        .collect();
    assert_close(&eigenvalues, &expected, 1e-4, "eigenvalues");
}

/// The eigenvectors of `corner_eigen_vals_and_vecs` match OpenCV's up to sign wherever the
/// first eigenvalue is not negligible (the eigenvalues themselves differ by the constant factor
/// of `corner_responses_are_normalised_like_opencv`, #243).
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

/// OpenCV computes D2x, D2y and Dxy with second-order Sobel kernels on the image and scales by
/// 1 / 2^(3*(ksize-1)); purecv differentiates the first derivatives again.
#[test]
#[ignore = "diverges from OpenCV 4.10.0, see #243"]
fn pre_corner_detect_matches_opencv() {
    let sq = to_f32(&square_u8(16, 20, 220, 4, 12));
    let d = pre_corner_detect(&sq, 3, B101).unwrap();
    assert_close(&d.data, &OCV_CORNERS_PRE_CORNER_F32_K3, 1e-4, "pre corner");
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

fn sorted_points(v: &[f32]) -> Vec<(i32, i32)> {
    let mut p: Vec<(i32, i32)> = v.chunks(2).map(|c| (c[0] as i32, c[1] as i32)).collect();
    p.sort();
    p
}

/// Same corners as OpenCV (the order of equal responses differs, see the ignored test).
#[test]
fn good_features_to_track_finds_opencv_corners() {
    let img = two_squares();
    let got = good_features_to_track(&img, 10, 0.01, 3.0, 3, false, 0.04).unwrap();
    let flat: Vec<f32> = got.iter().flat_map(|p| [p.x, p.y]).collect();
    assert_eq!(
        sorted_points(&flat),
        sorted_points(&OCV_GOOD_FEATURES_TO_TRACK_F32_MAX10_Q0_01_D3)
    );
}

/// OpenCV sorts equal responses by address, later pixels first (`greaterThanPtr`).
#[test]
#[ignore = "diverges from OpenCV 4.10.0, see #244"]
fn good_features_to_track_orders_ties_like_opencv() {
    let img = two_squares();
    let got = good_features_to_track(&img, 3, 0.01, 3.0, 3, false, 0.04).unwrap();
    let flat: Vec<f32> = got.iter().flat_map(|p| [p.x, p.y]).collect();
    assert_eq!(flat, OCV_GOOD_FEATURES_TO_TRACK_F32_MAX3_Q0_01_D3.to_vec());
}

/// OpenCV weights the window with a Gaussian, takes central differences of a sub-pixel patch
/// (`getRectSubPix`) and resets corners that move more than the window.
#[test]
#[ignore = "diverges from OpenCV 4.10.0, see #245"]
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
    assert_close(&flat, &OCV_CORNER_SUB_PIX_F32_WIN2_ZERO_1, 1e-4, "refined");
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
/// `numrho = cvRound((2 * (w + h) + 1) / rho)`.
#[test]
#[ignore = "diverges from OpenCV 4.10.0, see #246"]
fn hough_lines_order_and_rho_bins_match_opencv() {
    let img = lines_image();
    let pi = std::f64::consts::PI;
    let got: Vec<f32> = hough_lines(&img, 1.0, pi / 180.0, 15, 0.0, pi)
        .unwrap()
        .concat();
    assert_close(&got, &OCV_HOUGH_LINES_RHO1_THETA_PI180_T15, 1e-6, "order");
    let rho2: Vec<f32> = hough_lines(&img, 2.0, pi / 90.0, 10, 0.0, pi)
        .unwrap()
        .concat();
    assert_close(&rho2, &OCV_HOUGH_LINES_RHO2_THETA_PI90_T10, 1e-6, "rho 2");
}

/// OpenCV seeds its shuffle with `RNG((uint64)-1)`, so `HoughLinesP` is deterministic.
#[test]
#[ignore = "diverges from OpenCV 4.10.0, see #247"]
fn hough_lines_p_is_deterministic_like_opencv() {
    let img = lines_image();
    let got = hough_lines_p(&img, 1.0, std::f64::consts::PI / 180.0, 10, 5.0, 2.0).unwrap();
    let flat: Vec<i32> = got.iter().flatten().copied().collect();
    assert_eq!(
        flat,
        OCV_HOUGH_LINES_P_RHO1_THETA_PI180_T10_LEN5_GAP2.to_vec()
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
/// `maxRadius <= 0` meaning the image size; `dp <= 0` is an error. purecv panics on dp = 0.
#[test]
#[ignore = "diverges from OpenCV 4.10.0, see #248"]
fn hough_circles_matches_opencv() {
    let img = ring();
    let got: Vec<f32> = hough_circles(&img, 1.0, 10.0, 100.0, 10.0, 5, 15)
        .unwrap()
        .concat();
    assert_close(
        &got,
        &OCV_HOUGH_CIRCLES_GRADIENT_DP1_MD10_P100_P10_R5_15,
        1e-4,
        "r 5..15",
    );
    let unbounded: Vec<f32> = hough_circles(&img, 1.0, 10.0, 100.0, 10.0, 0, 0)
        .unwrap()
        .concat();
    assert_close(
        &unbounded,
        &OCV_HOUGH_CIRCLES_GRADIENT_DP1_MD10_P100_P10_R0_0,
        1e-4,
        "r 0..0",
    );
    assert!(
        hough_circles(&img, 0.0, 10.0, 100.0, 10.0, 0, 0).is_err(),
        "dp = 0"
    );
}

/// `imgproc_hough_circles_args.py`: OpenCV raises `StsOutOfRange` (-211) when `dp`,
/// `minDist`, `param1` or `param2` is not positive. purecv returned circles or panicked
/// (`dp = 0`); it now returns an error. The algorithm itself is still #248.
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
    pub const OCV_CLAHE_U8_16X16_CLIP2_TILES4X4: [u8; 256] = [32, 64, 175, 108, 112, 191, 96, 52, 80, 195, 112, 124, 215, 108, 80, 128, 128, 175, 48, 207, 215, 36, 207, 163, 191, 52, 239, 251, 48, 235, 191, 255, 239, 48, 143, 76, 80, 143, 48, 255, 48, 163, 80, 92, 159, 64, 32, 96, 104, 135, 251, 179, 183, 243, 155, 120, 157, 13, 207, 213, 20, 185, 155, 219, 199, 247, 104, 34, 36, 112, 247, 221, 255, 116, 48, 54, 144, 40, 16, 64, 56, 100, 207, 131, 137, 205, 124, 88, 118, 232, 171, 182, 249, 171, 135, 195, 159, 207, 64, 247, 247, 64, 207, 179, 223, 96, 16, 32, 104, 12, 239, 48, 28, 60, 175, 103, 106, 164, 76, 44, 86, 196, 143, 151, 215, 128, 100, 163, 128, 175, 32, 211, 207, 34, 167, 145, 183, 48, 239, 245, 80, 231, 207, 255, 243, 32, 139, 60, 64, 129, 44, 255, 46, 164, 108, 117, 181, 102, 64, 124, 96, 143, 255, 179, 175, 231, 128, 104, 151, 28, 207, 219, 32, 191, 159, 223, 219, 251, 112, 37, 38, 95, 243, 215, 14, 124, 72, 79, 141, 53, 24, 88, 64, 112, 223, 147, 143, 213, 104, 78, 112, 223, 159, 167, 4, 157, 136, 183, 179, 223, 76, 249, 251, 71, 227, 191, 221, 85, 20, 34, 104, 29, 251, 56, 32, 80, 191, 120, 120, 179, 80, 44, 80, 195, 112, 132, 207, 120, 96, 159, 159, 191, 48, 231, 231, 36, 191, 151, 191, 48, 239, 255, 64, 235, 207, 32];
    #[rustfmt::skip]
    pub const OCV_CLAHE_U8_30X29_CLIP0_0_TILES2X2: [u8; 870] = [1, 37, 148, 76, 81, 159, 54, 26, 68, 182, 117, 127, 209, 109, 85, 135, 2, 197, 213, 46, 208, 189, 244, 119, 65, 85, 181, 94, 80, 110, 148, 4, 188, 192, 15, 166, 136, 178, 36, 228, 238, 65, 221, 195, 245, 112, 52, 68, 157, 64, 45, 101, 230, 174, 193, 36, 203, 190, 222, 4, 114, 44, 48, 125, 21, 246, 34, 146, 84, 95, 174, 74, 50, 102, 224, 164, 178, 13, 173, 156, 211, 83, 30, 49, 148, 58, 47, 76, 114, 225, 154, 159, 237, 133, 102, 143, 2, 194, 205, 30, 186, 161, 212, 77, 20, 34, 123, 29, 13, 67, 192, 141, 160, 4, 169, 158, 188, 225, 81, 10, 15, 94, 243, 214, 254, 112, 49, 60, 141, 41, 17, 68, 187, 131, 144, 235, 140, 123, 176, 48, 252, 17, 115, 26, 15, 44, 81, 192, 120, 125, 204, 99, 68, 108, 223, 160, 171, 252, 152, 128, 177, 43, 240, 255, 89, 251, 234, 32, 159, 107, 128, 226, 137, 125, 154, 192, 48, 232, 237, 60, 209, 178, 220, 78, 16, 27, 106, 7, 239, 33, 154, 97, 110, 199, 106, 88, 143, 16, 219, 238, 79, 248, 236, 10, 48, 159, 88, 94, 170, 64, 34, 73, 189, 128, 137, 218, 118, 96, 143, 11, 206, 222, 54, 218, 198, 254, 126, 73, 95, 189, 103, 90, 120, 159, 15, 199, 204, 26, 174, 143, 185, 45, 238, 248, 71, 230, 205, 254, 121, 62, 75, 165, 72, 53, 109, 237, 183, 204, 45, 215, 200, 232, 15, 125, 54, 60, 136, 30, 254, 40, 155, 95, 102, 183, 85, 61, 109, 232, 172, 186, 21, 182, 164, 221, 91, 38, 60, 156, 70, 55, 88, 125, 237, 166, 170, 245, 140, 108, 151, 12, 205, 214, 38, 196, 171, 220, 87, 29, 42, 132, 38, 20, 75, 202, 150, 171, 13, 180, 166, 199, 236, 93, 21, 25, 101, 251, 220, 7, 122, 60, 68, 150, 51, 27, 74, 198, 140, 153, 241, 150, 132, 186, 57, 6, 28, 123, 35, 22, 54, 93, 203, 132, 135, 212, 105, 74, 118, 233, 171, 179, 5, 162, 138, 186, 53, 250, 9, 98, 5, 241, 41, 169, 117, 138, 233, 147, 133, 166, 202, 58, 241, 244, 67, 216, 186, 229, 89, 26, 34, 116, 18, 248, 41, 165, 104, 119, 208, 115, 97, 152, 25, 227, 249, 88, 2, 242, 20, 58, 168, 98, 100, 177, 70, 41, 85, 200, 137, 145, 226, 129, 103, 152, 20, 215, 230, 65, 226, 207, 7, 136, 82, 103, 199, 112, 98, 132, 168, 24, 207, 211, 33, 182, 152, 195, 55, 247, 255, 82, 238, 213, 7, 131, 71, 85, 175, 82, 64, 118, 245, 193, 213, 55, 222, 209, 240, 24, 134, 63, 67, 144, 38, 8, 50, 166, 102, 111, 193, 95, 69, 119, 240, 183, 196, 31, 193, 174, 229, 100, 50, 70, 166, 78, 66, 97, 134, 243, 173, 177, 254, 149, 120, 162, 21, 212, 221, 49, 205, 180, 229, 96, 38, 52, 142, 49, 31, 84, 211, 160, 182, 22, 189, 177, 206, 243, 100, 28, 32, 110, 4, 229, 17, 132, 68, 77, 160, 61, 35, 85, 206, 149, 163, 252, 159, 141, 196, 68, 15, 37, 133, 46, 33, 63, 99, 210, 139, 144, 221, 116, 85, 129, 240, 178, 188, 15, 171, 147, 196, 63, 3, 18, 106, 15, 251, 52, 180, 125, 148, 241, 156, 144, 172, 210, 66, 250, 254, 78, 225, 196, 237, 97, 33, 44, 126, 26, 1, 52, 174, 113, 129, 216, 125, 105, 163, 35, 235, 2, 96, 10, 254, 28, 66, 176, 105, 111, 187, 82, 51, 93, 207, 146, 155, 235, 138, 112, 163, 29, 223, 238, 73, 235, 215, 17, 146, 90, 110, 208, 119, 107, 139, 176, 31, 214, 221, 42, 192, 163, 203, 64, 255, 10, 90, 246, 222, 17, 140, 81, 94, 186, 89, 72, 128, 255, 203, 220, 66, 230, 217, 249, 31, 144, 71, 79, 154, 48, 18, 58, 174, 113, 121, 201, 102, 80, 129, 250, 192, 205, 41, 202, 185, 237, 108, 60, 79, 178, 87, 74, 105, 144, 254, 183, 188, 10, 159, 130, 169, 29, 222, 230, 56, 211, 191, 237, 103, 49, 63, 152, 58, 41, 92, 218, 170, 192, 33, 201, 188, 214, 254, 112, 39, 42, 122, 15, 237, 23, 140, 80, 87, 168, 69, 47, 92, 212, 159, 174, 4, 169, 151, 205, 75, 26, 49, 143, 57, 44, 71, 112, 221, 152, 154, 230, 126, 92, 136, 250, 190, 198, 23, 180, 158, 204, 70, 14, 28, 115, 24, 3, 63, 189, 137, 158, 252, 167, 153, 183, 221, 79, 5, 10, 86, 234, 203, 245, 107, 46, 54, 135, 35, 12, 60, 184, 124, 139, 224, 136, 114, 174, 46, 246, 12, 105, 22, 6, 39, 79, 188, 118, 122, 197, 89, 58, 102, 216, 156, 165, 243, 148, 122, 172, 40, 233, 248, 83, 244, 222, 29, 155, 99, 121, 215, 133, 116, 152, 188, 42, 226, 230, 52, 199, 169, 210, 72, 11, 19, 98, 1, 231, 26, 151, 88, 102, 195, 97, 81, 138, 7, 209, 231, 72, 241, 225];
    #[rustfmt::skip]
    pub const OCV_CLAHE_U8_30X29_CLIP40_0_TILES8X8: [u8; 870] = [16, 64, 191, 104, 104, 195, 80, 40, 72, 195, 112, 124, 215, 108, 80, 136, 8, 215, 239, 72, 215, 183, 255, 128, 80, 108, 223, 128, 96, 128, 191, 48, 219, 223, 24, 207, 151, 191, 48, 239, 251, 48, 235, 191, 255, 128, 80, 112, 167, 80, 52, 112, 243, 183, 227, 48, 255, 223, 239, 48, 159, 72, 72, 136, 32, 255, 40, 159, 80, 92, 159, 64, 32, 104, 247, 179, 207, 28, 175, 147, 223, 96, 32, 60, 159, 80, 48, 104, 151, 251, 185, 189, 243, 143, 111, 151, 9, 207, 213, 20, 185, 155, 218, 88, 32, 52, 137, 34, 13, 72, 193, 138, 165, 12, 184, 161, 207, 247, 112, 30, 28, 108, 247, 221, 255, 114, 48, 54, 144, 40, 16, 66, 187, 134, 144, 237, 132, 114, 167, 46, 251, 16, 128, 26, 12, 56, 112, 223, 141, 143, 205, 120, 76, 116, 232, 171, 182, 249, 171, 135, 185, 46, 242, 255, 78, 243, 225, 32, 156, 102, 133, 219, 154, 134, 159, 223, 80, 247, 247, 56, 207, 179, 223, 92, 16, 32, 104, 12, 239, 40, 167, 84, 96, 179, 80, 60, 143, 12, 199, 223, 64, 243, 215, 24, 72, 171, 106, 110, 163, 64, 35, 80, 196, 143, 151, 215, 128, 100, 152, 12, 201, 211, 48, 205, 190, 255, 120, 62, 88, 187, 107, 86, 128, 167, 32, 205, 203, 28, 167, 145, 183, 46, 239, 245, 80, 231, 207, 253, 116, 58, 64, 161, 60, 46, 104, 237, 187, 207, 64, 217, 203, 231, 32, 143, 62, 64, 126, 40, 255, 44, 164, 108, 117, 181, 102, 64, 116, 233, 176, 191, 16, 183, 167, 231, 103, 50, 84, 171, 105, 82, 80, 143, 255, 167, 167, 231, 128, 104, 151, 24, 207, 219, 32, 191, 159, 223, 104, 28, 48, 132, 32, 12, 96, 223, 159, 187, 32, 207, 175, 203, 251, 96, 30, 34, 88, 243, 215, 6, 123, 72, 79, 141, 53, 24, 83, 203, 143, 159, 251, 153, 138, 203, 68, 10, 36, 135, 52, 28, 56, 96, 215, 133, 132, 211, 96, 72, 108, 223, 159, 167, 4, 157, 136, 185, 52, 253, 8, 106, 4, 245, 48, 177, 124, 139, 247, 143, 128, 163, 219, 76, 249, 251, 58, 227, 182, 221, 82, 20, 34, 104, 29, 251, 50, 169, 115, 131, 211, 124, 108, 171, 35, 229, 255, 80, 12, 243, 16, 80, 191, 104, 104, 167, 64, 32, 72, 191, 112, 132, 207, 120, 96, 159, 40, 219, 239, 68, 223, 203, 32, 147, 72, 88, 175, 96, 64, 135, 183, 28, 219, 225, 26, 183, 149, 189, 46, 243, 255, 68, 239, 215, 19, 140, 80, 96, 186, 88, 72, 135, 249, 185, 205, 44, 215, 191, 239, 24, 143, 66, 68, 151, 40, 12, 44, 155, 88, 98, 191, 92, 72, 122, 243, 189, 199, 40, 191, 175, 231, 106, 52, 68, 175, 72, 56, 88, 143, 255, 179, 187, 255, 175, 128, 165, 24, 215, 228, 42, 221, 187, 241, 106, 51, 68, 144, 54, 35, 96, 220, 165, 197, 28, 215, 191, 191, 255, 112, 32, 40, 112, 16, 239, 24, 143, 64, 80, 151, 60, 32, 96, 231, 155, 175, 255, 151, 128, 207, 80, 16, 44, 143, 64, 32, 60, 108, 207, 148, 159, 220, 128, 95, 136, 248, 191, 200, 10, 178, 151, 208, 72, 10, 24, 113, 12, 249, 56, 178, 124, 152, 255, 171, 147, 167, 207, 72, 251, 255, 86, 231, 205, 239, 98, 32, 40, 132, 30, 8, 54, 171, 114, 120, 215, 112, 96, 151, 32, 239, 6, 120, 16, 255, 20, 76, 187, 111, 118, 184, 104, 60, 100, 216, 155, 167, 235, 158, 124, 171, 30, 224, 235, 59, 225, 208, 16, 143, 92, 126, 215, 147, 124, 128, 191, 48, 219, 223, 36, 191, 163, 207, 76, 255, 16, 88, 251, 223, 24, 152, 68, 80, 163, 64, 44, 128, 255, 191, 219, 64, 239, 207, 247, 40, 139, 79, 88, 146, 52, 21, 64, 178, 124, 133, 199, 114, 88, 140, 255, 189, 199, 36, 193, 178, 243, 109, 52, 79, 179, 97, 74, 96, 136, 255, 179, 183, 14, 159, 134, 167, 26, 215, 225, 64, 219, 199, 245, 108, 50, 56, 153, 52, 38, 96, 227, 175, 193, 48, 201, 187, 199, 255, 112, 37, 46, 115, 36, 245, 28, 142, 80, 95, 165, 92, 60, 112, 229, 172, 187, 12, 179, 163, 227, 94, 36, 65, 147, 83, 62, 48, 112, 223, 143, 151, 223, 128, 96, 136, 255, 175, 195, 16, 183, 159, 223, 104, 28, 48, 132, 32, 12, 96, 215, 144, 163, 255, 179, 151, 179, 227, 76, 15, 24, 79, 243, 206, 249, 112, 48, 64, 130, 47, 20, 83, 201, 133, 151, 241, 143, 128, 203, 62, 249, 16, 108, 36, 8, 48, 88, 199, 122, 128, 193, 96, 64, 104, 215, 151, 167, 243, 153, 128, 185, 48, 237, 255, 84, 247, 231, 40, 169, 100, 122, 215, 140, 112, 167, 211, 68, 240, 241, 47, 203, 168, 211, 73, 12, 25, 94, 9, 227, 35, 157, 85, 96, 190, 94, 78, 147, 12, 195, 225, 60, 239, 219];
    #[rustfmt::skip]
    pub const OCV_CLAHE_U8_32X32_CLIP2_0_TILES4X4: [u8; 1024] = [8, 48, 159, 88, 92, 170, 61, 28, 72, 188, 122, 129, 211, 110, 86, 132, 4, 193, 212, 48, 203, 181, 244, 116, 68, 88, 183, 98, 84, 147, 24, 231, 124, 159, 12, 195, 199, 22, 173, 144, 183, 42, 234, 240, 60, 226, 198, 246, 110, 54, 71, 152, 64, 44, 99, 227, 173, 198, 39, 212, 199, 255, 139, 88, 227, 12, 128, 52, 56, 137, 26, 250, 36, 155, 86, 94, 175, 76, 52, 98, 225, 162, 174, 16, 163, 148, 210, 82, 32, 57, 148, 64, 48, 120, 247, 203, 88, 128, 231, 163, 171, 242, 140, 108, 149, 8, 200, 207, 28, 188, 164, 212, 76, 22, 36, 120, 28, 12, 69, 189, 139, 165, 7, 173, 163, 223, 108, 52, 195, 231, 92, 16, 24, 102, 249, 216, 255, 119, 51, 58, 143, 43, 20, 68, 183, 129, 142, 235, 131, 117, 171, 50, 251, 20, 120, 28, 12, 76, 219, 167, 50, 90, 198, 133, 137, 206, 103, 73, 111, 228, 164, 171, 250, 156, 129, 177, 42, 240, 255, 89, 248, 232, 33, 159, 110, 130, 226, 140, 128, 190, 68, 16, 159, 196, 52, 237, 241, 63, 211, 181, 222, 82, 18, 26, 105, 12, 240, 34, 152, 95, 108, 198, 103, 88, 140, 16, 220, 240, 80, 249, 236, 44, 178, 129, 12, 50, 165, 92, 96, 172, 66, 35, 76, 191, 128, 137, 216, 122, 96, 144, 12, 203, 221, 57, 216, 196, 253, 127, 76, 97, 191, 110, 93, 154, 32, 239, 126, 163, 18, 199, 203, 26, 175, 144, 186, 47, 238, 246, 72, 230, 204, 253, 122, 61, 78, 166, 74, 55, 110, 237, 185, 208, 46, 218, 203, 10, 141, 96, 234, 16, 127, 54, 58, 137, 30, 253, 43, 157, 96, 103, 180, 90, 62, 110, 231, 172, 188, 24, 184, 166, 221, 94, 40, 65, 158, 74, 62, 122, 254, 210, 85, 125, 237, 163, 167, 248, 138, 107, 150, 14, 201, 210, 40, 194, 170, 218, 92, 30, 43, 138, 36, 21, 78, 203, 152, 175, 14, 180, 168, 233, 113, 67, 196, 236, 86, 18, 22, 99, 250, 219, 8, 122, 61, 70, 144, 54, 30, 79, 197, 143, 158, 245, 153, 136, 191, 59, 8, 30, 125, 36, 24, 84, 226, 172, 48, 84, 199, 124, 131, 210, 102, 74, 114, 231, 164, 172, 8, 160, 138, 188, 52, 252, 13, 107, 4, 242, 41, 174, 120, 140, 238, 144, 128, 191, 80, 28, 160, 199, 53, 243, 247, 62, 214, 185, 224, 90, 26, 36, 116, 22, 248, 44, 163, 109, 124, 212, 118, 101, 155, 26, 231, 250, 91, 7, 244, 53, 185, 133, 17, 54, 164, 91, 99, 175, 68, 42, 82, 197, 134, 142, 222, 130, 108, 153, 20, 215, 229, 65, 225, 210, 8, 137, 86, 108, 198, 117, 100, 166, 42, 248, 127, 164, 22, 207, 211, 33, 182, 151, 193, 56, 245, 255, 84, 240, 215, 11, 131, 70, 87, 176, 82, 62, 120, 246, 195, 219, 59, 230, 216, 23, 152, 108, 243, 22, 135, 62, 66, 143, 40, 9, 52, 166, 105, 114, 191, 99, 72, 120, 240, 178, 196, 30, 191, 172, 228, 102, 50, 74, 168, 85, 74, 132, 12, 221, 96, 136, 247, 174, 178, 254, 150, 120, 162, 24, 216, 223, 50, 209, 181, 228, 96, 36, 51, 139, 44, 28, 84, 213, 160, 184, 25, 195, 185, 244, 125, 78, 207, 247, 105, 31, 35, 113, 7, 229, 19, 136, 71, 80, 161, 64, 37, 85, 208, 145, 158, 252, 148, 135, 193, 67, 18, 40, 135, 49, 38, 103, 237, 191, 66, 106, 211, 142, 146, 223, 121, 88, 132, 245, 183, 193, 16, 175, 149, 196, 60, 5, 18, 103, 8, 248, 50, 175, 126, 150, 247, 163, 150, 210, 98, 43, 175, 211, 72, 251, 255, 83, 228, 199, 239, 104, 36, 44, 131, 30, 6, 53, 167, 112, 125, 216, 112, 98, 154, 35, 237, 8, 106, 18, 255, 68, 207, 155, 32, 71, 179, 111, 115, 188, 86, 56, 96, 213, 149, 158, 238, 143, 116, 162, 27, 224, 238, 71, 229, 214, 16, 142, 94, 118, 215, 130, 118, 182, 56, 8, 142, 179, 35, 216, 224, 46, 192, 166, 204, 67, 255, 12, 92, 250, 226, 19, 137, 79, 92, 180, 85, 70, 125, 255, 204, 227, 68, 238, 226, 34, 168, 120, 251, 34, 146, 73, 81, 157, 48, 20, 60, 177, 114, 124, 202, 108, 82, 129, 249, 188, 205, 40, 200, 180, 238, 112, 62, 84, 178, 95, 82, 142, 21, 228, 108, 145, 255, 185, 189, 12, 161, 130, 172, 33, 224, 232, 58, 216, 190, 238, 107, 46, 62, 151, 58, 39, 94, 222, 171, 192, 32, 202, 191, 249, 130, 84, 218, 255, 111, 42, 46, 122, 14, 240, 27, 141, 82, 88, 165, 75, 47, 96, 216, 157, 173, 9, 168, 151, 206, 80, 26, 48, 142, 61, 46, 104, 240, 193, 70, 110, 226, 152, 156, 233, 127, 95, 136, 253, 187, 195, 25, 179, 155, 204, 77, 16, 29, 124, 22, 7, 64, 189, 138, 161, 252, 166, 150, 219, 95, 49, 186, 226, 77, 8, 12, 85, 239, 205, 249, 107, 47, 56, 130, 39, 15, 64, 182, 130, 144, 232, 140, 124, 177, 44, 247, 16, 111, 21, 9, 69, 207, 156, 40, 76, 191, 116, 120, 201, 92, 60, 102, 218, 149, 156, 243, 144, 124, 173, 38, 238, 254, 94, 247, 230, 28, 161, 104, 126, 223, 129, 112, 175, 64, 12, 151, 191, 44, 231, 235, 52, 204, 173, 211, 77, 12, 20, 100, 7, 233, 30, 149, 97, 113, 201, 108, 90, 144, 13, 217, 236, 75, 243, 227, 36, 167, 116, 8, 44, 155, 80, 84, 165, 56, 28, 68, 182, 117, 125, 203, 113, 93, 140, 6, 202, 217, 56, 215, 198, 250, 126, 72, 91, 182, 97, 80, 143, 24, 231, 116, 155, 12, 195, 203, 23, 167, 136, 175, 42, 230, 240, 68, 224, 197, 251, 118, 58, 79, 172, 76, 52, 109, 234, 181, 203, 40, 214, 195, 255, 131, 84];
    #[rustfmt::skip]
    pub const OCV_CLAHE_U8_32X32_CLIP40_0_TILES8X8: [u8; 1024] = [16, 64, 191, 104, 104, 195, 80, 40, 72, 195, 112, 124, 215, 108, 80, 136, 8, 215, 239, 72, 215, 183, 255, 128, 80, 108, 223, 116, 80, 143, 16, 223, 128, 191, 48, 219, 223, 24, 207, 151, 191, 48, 239, 251, 48, 235, 191, 255, 128, 80, 112, 167, 80, 52, 112, 243, 183, 227, 48, 239, 199, 255, 128, 80, 239, 48, 159, 72, 72, 136, 32, 255, 40, 159, 80, 92, 159, 64, 32, 104, 247, 179, 207, 28, 175, 147, 223, 96, 32, 60, 159, 72, 40, 116, 239, 191, 104, 151, 251, 185, 189, 243, 143, 111, 151, 9, 207, 213, 20, 185, 155, 218, 88, 32, 52, 137, 34, 13, 72, 193, 138, 165, 12, 178, 159, 218, 100, 52, 207, 247, 112, 30, 28, 108, 247, 221, 255, 114, 48, 54, 144, 40, 16, 66, 187, 134, 144, 237, 132, 114, 167, 46, 251, 16, 128, 24, 8, 72, 207, 167, 56, 112, 223, 141, 143, 205, 120, 76, 116, 232, 171, 182, 249, 171, 135, 185, 46, 242, 255, 78, 243, 225, 32, 156, 102, 133, 219, 148, 126, 190, 72, 24, 159, 223, 80, 247, 247, 56, 207, 179, 223, 92, 16, 32, 104, 12, 239, 40, 167, 84, 96, 179, 80, 60, 143, 12, 199, 223, 64, 243, 223, 56, 191, 143, 24, 72, 171, 106, 110, 163, 64, 35, 80, 196, 143, 151, 215, 128, 100, 152, 12, 201, 211, 48, 205, 190, 255, 120, 62, 88, 187, 105, 92, 156, 44, 251, 128, 167, 32, 205, 203, 28, 167, 145, 183, 46, 239, 245, 80, 231, 207, 253, 116, 58, 64, 161, 60, 46, 104, 237, 187, 207, 64, 215, 199, 8, 143, 104, 231, 32, 143, 62, 64, 126, 40, 255, 44, 164, 108, 117, 181, 102, 64, 116, 233, 176, 191, 16, 183, 167, 231, 103, 50, 84, 171, 95, 66, 125, 255, 207, 80, 143, 255, 167, 167, 231, 128, 104, 151, 24, 207, 219, 32, 191, 159, 223, 104, 28, 48, 132, 32, 12, 96, 223, 159, 187, 32, 199, 167, 243, 112, 64, 203, 251, 96, 30, 34, 88, 243, 215, 6, 123, 72, 79, 141, 53, 24, 83, 203, 143, 159, 251, 153, 138, 203, 68, 10, 36, 135, 47, 28, 87, 223, 175, 56, 96, 215, 133, 132, 211, 96, 72, 108, 223, 159, 167, 4, 157, 136, 185, 52, 253, 8, 106, 4, 245, 48, 177, 124, 139, 247, 143, 128, 191, 72, 32, 163, 219, 76, 249, 251, 58, 227, 182, 221, 82, 20, 34, 104, 29, 251, 50, 169, 115, 131, 211, 124, 108, 171, 35, 229, 255, 80, 9, 241, 51, 187, 139, 16, 80, 191, 104, 104, 167, 64, 32, 72, 191, 112, 132, 207, 120, 96, 159, 40, 219, 239, 68, 223, 203, 32, 147, 72, 88, 175, 100, 80, 167, 48, 255, 135, 183, 28, 219, 225, 26, 183, 149, 189, 46, 243, 255, 68, 239, 215, 19, 140, 80, 96, 186, 88, 72, 135, 249, 185, 205, 44, 217, 205, 16, 159, 112, 239, 24, 143, 66, 68, 151, 40, 12, 44, 155, 88, 98, 191, 92, 72, 122, 243, 189, 199, 40, 191, 175, 231, 106, 52, 68, 175, 74, 60, 126, 8, 223, 88, 143, 255, 179, 187, 255, 175, 128, 165, 24, 215, 228, 42, 221, 187, 241, 106, 51, 68, 144, 54, 35, 96, 220, 165, 197, 28, 209, 183, 245, 124, 76, 191, 255, 112, 32, 40, 112, 16, 239, 24, 143, 64, 80, 151, 60, 32, 96, 231, 155, 175, 255, 151, 128, 207, 80, 16, 44, 143, 60, 32, 112, 239, 191, 60, 108, 207, 148, 159, 220, 128, 95, 136, 248, 191, 200, 10, 178, 151, 208, 72, 10, 24, 113, 12, 249, 56, 178, 124, 152, 255, 168, 151, 212, 96, 48, 167, 207, 72, 251, 255, 86, 231, 205, 239, 98, 32, 40, 132, 30, 8, 54, 171, 114, 120, 215, 112, 96, 151, 32, 239, 6, 120, 16, 255, 64, 199, 159, 20, 76, 187, 111, 118, 184, 104, 60, 100, 216, 155, 167, 235, 158, 124, 171, 30, 224, 235, 59, 225, 208, 16, 143, 92, 126, 215, 142, 118, 180, 60, 12, 128, 191, 48, 219, 223, 36, 191, 163, 207, 76, 255, 16, 88, 251, 223, 24, 152, 68, 80, 163, 64, 44, 128, 255, 191, 219, 64, 239, 215, 44, 175, 128, 247, 40, 139, 79, 88, 146, 52, 21, 64, 178, 124, 133, 199, 114, 88, 140, 255, 189, 199, 36, 193, 178, 243, 109, 52, 79, 179, 95, 80, 142, 28, 235, 96, 136, 255, 179, 183, 14, 159, 134, 167, 26, 215, 225, 64, 219, 199, 245, 108, 50, 56, 153, 52, 38, 96, 227, 175, 193, 48, 199, 183, 247, 128, 88, 199, 255, 112, 37, 46, 115, 36, 245, 28, 142, 80, 95, 165, 92, 60, 112, 229, 172, 187, 12, 179, 163, 227, 94, 36, 65, 147, 73, 46, 107, 239, 191, 48, 112, 223, 143, 151, 223, 128, 96, 136, 255, 175, 195, 16, 183, 159, 223, 104, 28, 48, 132, 32, 12, 96, 215, 144, 163, 255, 171, 143, 223, 96, 48, 179, 227, 72, 12, 22, 82, 243, 209, 249, 106, 48, 59, 126, 41, 16, 76, 197, 138, 155, 246, 147, 131, 195, 55, 247, 13, 108, 22, 6, 68, 207, 159, 40, 80, 199, 122, 124, 207, 96, 68, 100, 211, 143, 151, 243, 141, 120, 171, 40, 243, 255, 96, 247, 231, 32, 159, 104, 118, 223, 122, 108, 173, 56, 16, 155, 211, 68, 243, 247, 56, 227, 180, 217, 76, 12, 22, 88, 9, 227, 29, 151, 100, 120, 196, 106, 87, 147, 12, 207, 234, 60, 245, 223, 34, 171, 124, 16, 80, 191, 104, 104, 167, 64, 32, 72, 191, 112, 124, 191, 96, 64, 132, 16, 199, 223, 48, 199, 175, 255, 120, 48, 68, 159, 84, 64, 151, 32, 239, 143, 191, 32, 227, 231, 20, 175, 139, 183, 44, 239, 247, 48, 211, 175, 251, 120, 56, 80, 171, 64, 44, 112, 223, 151, 175, 16, 195, 183, 255, 143, 96];
    #[rustfmt::skip]
    pub const OCV_CORNERS_EIGEN_VALS_VECS_F32_B3_K3: [f32; 1536] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 555.55566, 0.0, 0.70710677, 0.70710677, 0.70710677, -0.70710677, 3238.0151, 95.3183, 0.38268346, 0.9238795, 0.9238795, -0.38268346, 7402.5317, 375.24713, 0.16018224, 0.9870875, 0.9870875, -0.16018224, 11451.043, 215.6255, 0.074376225, 0.99723023, 0.99723023, -0.074376225, 13333.336, 0.0, 0.0, 1.0, -1.0, 0.0, 13333.336, 0.0, 0.0, 1.0, -1.0, 0.0, 13333.336, 0.0, 0.0, 1.0, -1.0, 0.0, 13333.336, 0.0, 0.0, 1.0, -1.0, 0.0, 11451.043, 215.6255, -0.074376225, 0.99723023, -0.99723023, -0.074376225, 7402.5317, 375.24713, -0.16018224, 0.9870875, -0.9870875, -0.16018224, 3238.0151, 95.3183, -0.38268346, 0.9238795, -0.9238795, -0.38268346, 555.55566, 0.0, -0.70710677, 0.70710677, -0.70710677, -0.70710677, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3238.0156, 95.31828, 0.9238795, 0.38268343, 0.38268343, -0.9238795, 10000.001, 1111.1113, 0.7071068, 0.70710677, 0.70710677, -0.7071068, 16285.3955, 3714.6074, 0.38268343, 0.9238795, 0.9238795, -0.38268343, 23318.707, 2236.8528, 0.16018222, 0.9870875, 0.9870875, -0.16018222, 26666.672, 0.0, 0.0, 1.0, -1.0, 0.0, 26666.672, 0.0, 0.0, 1.0, -1.0, 0.0, 26666.672, 0.0, 0.0, 1.0, -1.0, 0.0, 26666.672, 0.0, 0.0, 1.0, -1.0, 0.0, 23318.707, 2236.8528, -0.16018222, 0.9870875, -0.9870875, -0.16018222, 16285.3955, 3714.6074, -0.38268343, 0.9238795, -0.9238795, -0.38268343, 10000.001, 1111.1113, -0.7071068, 0.70710677, -0.70710677, -0.7071068, 3238.0156, 95.31828, -0.9238795, 0.38268343, -0.38268343, -0.9238795, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 7402.532, 375.24713, 0.9870874, 0.16018224, 0.16018224, -0.9870874, 16285.396, 3714.6067, 0.92387956, 0.3826834, 0.3826834, -0.92387956, 18888.893, 10000.002, 0.7071068, 0.70710677, 0.70710677, -0.7071068, 23461.973, 6538.0312, 0.20106585, 0.9795777, 0.9795777, -0.20106585, 26666.672, 0.0, 0.0, 1.0, -1.0, 0.0, 26666.672, 0.0, 0.0, 1.0, -1.0, 0.0, 26666.672, 0.0, 0.0, 1.0, -1.0, 0.0, 26666.672, 0.0, 0.0, 1.0, -1.0, 0.0, 23461.973, 6538.0312, -0.20106585, 0.9795777, -0.9795777, -0.20106585, 18888.893, 10000.002, -0.7071068, 0.70710677, -0.70710677, -0.7071068, 16285.396, 3714.6067, -0.92387956, 0.3826834, -0.3826834, -0.92387956, 7402.532, 375.24713, -0.9870874, 0.16018224, -0.16018224, -0.9870874, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 11451.043, 215.62549, 0.99723023, 0.074376225, 0.074376225, -0.99723023, 23318.707, 2236.8523, 0.9870875, 0.16018224, 0.16018224, -0.9870875, 23461.975, 6538.031, 0.9795777, 0.20106587, 0.20106587, -0.9795777, 13888.891, 8888.891, 0.70710677, 0.70710677, 0.70710677, -0.70710677, 13333.336, 0.0, 0.0, 1.0, -1.0, 0.0, 13333.336, 0.0, 0.0, 1.0, -1.0, 0.0, 13333.336, 0.0, 0.0, 1.0, -1.0, 0.0, 13333.336, 0.0, 0.0, 1.0, -1.0, 0.0, 13888.891, 8888.891, -0.70710677, 0.70710677, -0.70710677, -0.70710677, 23461.975, 6538.031, -0.9795777, 0.20106587, -0.20106587, -0.9795777, 23318.707, 2236.8523, -0.9870875, 0.16018224, -0.16018224, -0.9870875, 11451.043, 215.62549, -0.99723023, 0.074376225, -0.074376225, -0.99723023, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 13333.336, 0.0, 1.0, 0.0, 0.0, -1.0, 26666.672, 0.0, 1.0, 0.0, 0.0, -1.0, 26666.672, 0.0, 1.0, 0.0, 0.0, -1.0, 13333.336, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 13333.336, 0.0, 1.0, 0.0, 0.0, -1.0, 26666.672, 0.0, 1.0, 0.0, 0.0, -1.0, 26666.672, 0.0, 1.0, 0.0, 0.0, -1.0, 13333.336, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 13333.336, 0.0, 1.0, 0.0, 0.0, -1.0, 26666.672, 0.0, 1.0, 0.0, 0.0, -1.0, 26666.672, 0.0, 1.0, 0.0, 0.0, -1.0, 13333.336, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 13333.336, 0.0, 1.0, 0.0, 0.0, -1.0, 26666.672, 0.0, 1.0, 0.0, 0.0, -1.0, 26666.672, 0.0, 1.0, 0.0, 0.0, -1.0, 13333.336, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 13333.336, 0.0, 1.0, 0.0, 0.0, -1.0, 26666.672, 0.0, 1.0, 0.0, 0.0, -1.0, 26666.672, 0.0, 1.0, 0.0, 0.0, -1.0, 13333.336, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 13333.336, 0.0, 1.0, 0.0, 0.0, -1.0, 26666.672, 0.0, 1.0, 0.0, 0.0, -1.0, 26666.672, 0.0, 1.0, 0.0, 0.0, -1.0, 13333.336, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 13333.336, 0.0, 1.0, 0.0, 0.0, -1.0, 26666.672, 0.0, 1.0, 0.0, 0.0, -1.0, 26666.672, 0.0, 1.0, 0.0, 0.0, -1.0, 13333.336, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 13333.336, 0.0, 1.0, 0.0, 0.0, -1.0, 26666.672, 0.0, 1.0, 0.0, 0.0, -1.0, 26666.672, 0.0, 1.0, 0.0, 0.0, -1.0, 13333.336, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 11451.043, 215.62549, -0.99723023, 0.074376225, -0.074376225, -0.99723023, 23318.707, 2236.8523, -0.9870875, 0.16018224, -0.16018224, -0.9870875, 23461.975, 6538.031, -0.9795777, 0.20106587, -0.20106587, -0.9795777, 13888.891, 8888.891, -0.70710677, 0.70710677, -0.70710677, -0.70710677, 13333.336, 0.0, 0.0, 1.0, -1.0, 0.0, 13333.336, 0.0, 0.0, 1.0, -1.0, 0.0, 13333.336, 0.0, 0.0, 1.0, -1.0, 0.0, 13333.336, 0.0, 0.0, 1.0, -1.0, 0.0, 13888.891, 8888.891, 0.70710677, 0.70710677, 0.70710677, -0.70710677, 23461.975, 6538.031, 0.9795777, 0.20106587, 0.20106587, -0.9795777, 23318.707, 2236.8523, 0.9870875, 0.16018224, 0.16018224, -0.9870875, 11451.043, 215.62549, 0.99723023, 0.074376225, 0.074376225, -0.99723023, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 7402.532, 375.24713, -0.9870874, 0.16018224, -0.16018224, -0.9870874, 16285.396, 3714.6067, -0.92387956, 0.3826834, -0.3826834, -0.92387956, 18888.893, 10000.002, -0.7071068, 0.70710677, -0.70710677, -0.7071068, 23461.973, 6538.0312, -0.20106585, 0.9795777, -0.9795777, -0.20106585, 26666.672, 0.0, 0.0, 1.0, -1.0, 0.0, 26666.672, 0.0, 0.0, 1.0, -1.0, 0.0, 26666.672, 0.0, 0.0, 1.0, -1.0, 0.0, 26666.672, 0.0, 0.0, 1.0, -1.0, 0.0, 23461.973, 6538.0312, 0.20106585, 0.9795777, 0.9795777, -0.20106585, 18888.893, 10000.002, 0.7071068, 0.70710677, 0.70710677, -0.7071068, 16285.396, 3714.6067, 0.92387956, 0.3826834, 0.3826834, -0.92387956, 7402.532, 375.24713, 0.9870874, 0.16018224, 0.16018224, -0.9870874, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3238.0156, 95.31828, -0.9238795, 0.38268343, -0.38268343, -0.9238795, 10000.001, 1111.1113, -0.7071068, 0.70710677, -0.70710677, -0.7071068, 16285.3955, 3714.6074, -0.38268343, 0.9238795, -0.9238795, -0.38268343, 23318.707, 2236.8528, -0.16018222, 0.9870875, -0.9870875, -0.16018222, 26666.672, 0.0, 0.0, 1.0, -1.0, 0.0, 26666.672, 0.0, 0.0, 1.0, -1.0, 0.0, 26666.672, 0.0, 0.0, 1.0, -1.0, 0.0, 26666.672, 0.0, 0.0, 1.0, -1.0, 0.0, 23318.707, 2236.8528, 0.16018222, 0.9870875, 0.9870875, -0.16018222, 16285.3955, 3714.6074, 0.38268343, 0.9238795, 0.9238795, -0.38268343, 10000.001, 1111.1113, 0.7071068, 0.70710677, 0.70710677, -0.7071068, 3238.0156, 95.31828, 0.9238795, 0.38268343, 0.38268343, -0.9238795, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 555.55566, 0.0, -0.70710677, 0.70710677, -0.70710677, -0.70710677, 3238.0151, 95.3183, -0.38268346, 0.9238795, -0.9238795, -0.38268346, 7402.5317, 375.24713, -0.16018224, 0.9870875, -0.9870875, -0.16018224, 11451.043, 215.6255, -0.074376225, 0.99723023, -0.99723023, -0.074376225, 13333.336, 0.0, 0.0, 1.0, -1.0, 0.0, 13333.336, 0.0, 0.0, 1.0, -1.0, 0.0, 13333.336, 0.0, 0.0, 1.0, -1.0, 0.0, 13333.336, 0.0, 0.0, 1.0, -1.0, 0.0, 11451.043, 215.6255, 0.074376225, 0.99723023, 0.99723023, -0.074376225, 7402.5317, 375.24713, 0.16018224, 0.9870875, 0.9870875, -0.16018224, 3238.0151, 95.3183, 0.38268346, 0.9238795, 0.9238795, -0.38268346, 555.55566, 0.0, 0.70710677, 0.70710677, 0.70710677, -0.70710677, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    #[rustfmt::skip]
    pub const OCV_CORNERS_HARRIS_F32_B3_K3_0_04: [f32; 256] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -12345.684, -135802.34, 358025.25, -2975308.8, -7111113.5, -7111113.5, -7111113.5, -7111113.5, -2975308.8, 358025.25, -135802.34, -12345.684, 0.0, 0.0, 0.0, 0.0, -135802.47, 6172841.5, 4.449384e+07, 26037052.0, -28444454.0, -28444454.0, -28444454.0, -28444454.0, 26037052.0, 4.449384e+07, 6172841.5, -135802.47, 0.0, 0.0, 0.0, 0.0, 358025.0, 4.449383e+07, 1.5550622e+08, 117395096.0, -28444454.0, -28444454.0, -28444454.0, -28444454.0, 117395096.0, 1.5550622e+08, 4.449383e+07, 358025.0, 0.0, 0.0, 0.0, 0.0, -2975309.0, 2.603704e+07, 117395096.0, 1.0270374e+08, -7111113.5, -7111113.5, -7111113.5, -7111113.5, 1.0270374e+08, 117395096.0, 2.603704e+07, -2975309.0, 0.0, 0.0, 0.0, 0.0, -7111113.5, -28444454.0, -28444454.0, -7111113.5, 0.0, 0.0, 0.0, 0.0, -7111113.5, -28444454.0, -28444454.0, -7111113.5, 0.0, 0.0, 0.0, 0.0, -7111113.5, -28444454.0, -28444454.0, -7111113.5, 0.0, 0.0, 0.0, 0.0, -7111113.5, -28444454.0, -28444454.0, -7111113.5, 0.0, 0.0, 0.0, 0.0, -7111113.5, -28444454.0, -28444454.0, -7111113.5, 0.0, 0.0, 0.0, 0.0, -7111113.5, -28444454.0, -28444454.0, -7111113.5, 0.0, 0.0, 0.0, 0.0, -7111113.5, -28444454.0, -28444454.0, -7111113.5, 0.0, 0.0, 0.0, 0.0, -7111113.5, -28444454.0, -28444454.0, -7111113.5, 0.0, 0.0, 0.0, 0.0, -2975309.0, 2.603704e+07, 117395096.0, 1.0270374e+08, -7111113.5, -7111113.5, -7111113.5, -7111113.5, 1.0270374e+08, 117395096.0, 2.603704e+07, -2975309.0, 0.0, 0.0, 0.0, 0.0, 358025.0, 4.449383e+07, 1.5550622e+08, 117395096.0, -28444454.0, -28444454.0, -28444454.0, -28444454.0, 117395096.0, 1.5550622e+08, 4.449383e+07, 358025.0, 0.0, 0.0, 0.0, 0.0, -135802.47, 6172841.5, 4.449384e+07, 26037052.0, -28444454.0, -28444454.0, -28444454.0, -28444454.0, 26037052.0, 4.449384e+07, 6172841.5, -135802.47, 0.0, 0.0, 0.0, 0.0, -12345.684, -135802.34, 358025.25, -2975308.8, -7111113.5, -7111113.5, -7111113.5, -7111113.5, -2975308.8, 358025.25, -135802.34, -12345.684, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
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
    pub const OCV_REMAP_F32_LINEAR_FRAC_CONSTANT: [f32; 64] = [70.59375, 219.46875, 191.375, 163.28125, 135.1875, 107.09375, 79.96875, 51.875, 73.03125, 221.90625, 193.8125, 165.71875, 137.625, 109.53125, 82.40625, 54.3125, 75.375, 224.25, 196.15625, 168.0625, 139.96875, 111.875, 84.75, 56.65625, 77.8125, 226.6875, 198.59375, 170.5, 142.40625, 114.3125, 87.1875, 59.09375, 80.25, 229.125, 201.03125, 172.9375, 144.84375, 116.75, 89.625, 61.53125, 82.59375, 231.46875, 203.375, 175.28125, 147.1875, 119.09375, 91.96875, 63.875, 85.03125, 233.90625, 205.8125, 177.71875, 149.625, 121.53125, 94.40625, 66.3125, 87.375, 236.25, 208.15625, 180.0625, 151.96875, 123.875, 96.75, 68.65625];
    #[rustfmt::skip]
    pub const OCV_REMAP_U8_LINEAR_FRAC_CONSTANT: [u8; 64] = [71, 219, 191, 163, 135, 107, 80, 52, 73, 222, 194, 166, 138, 110, 82, 54, 75, 224, 196, 168, 140, 112, 85, 57, 78, 227, 199, 171, 142, 114, 87, 59, 80, 229, 201, 173, 145, 117, 90, 62, 83, 231, 203, 175, 147, 119, 92, 64, 85, 234, 206, 178, 150, 122, 94, 66, 87, 236, 208, 180, 152, 124, 97, 69];
    #[rustfmt::skip]
    pub const OCV_REMAP_U8_LINEAR_FRAC_REFLECT: [u8; 64] = [231, 6, 6, 231, 200, 169, 138, 107, 234, 9, 9, 234, 203, 172, 141, 110, 237, 12, 12, 237, 206, 175, 144, 113, 240, 15, 15, 240, 209, 178, 147, 116, 243, 18, 18, 243, 212, 181, 150, 119, 246, 21, 21, 246, 215, 184, 153, 122, 246, 21, 21, 246, 215, 184, 153, 122, 243, 18, 18, 243, 212, 181, 150, 119];
    #[rustfmt::skip]
    pub const OCV_REMAP_U8_LINEAR_FRAC_WRAP: [u8; 64] = [76, 45, 6, 231, 200, 169, 138, 107, 79, 48, 9, 234, 203, 172, 141, 110, 82, 51, 12, 237, 206, 175, 144, 113, 85, 54, 15, 240, 209, 178, 147, 116, 88, 57, 18, 243, 212, 181, 150, 119, 91, 60, 21, 246, 215, 184, 153, 122, 70, 39, 0, 225, 194, 163, 132, 101, 73, 42, 3, 228, 197, 166, 135, 104];
    #[rustfmt::skip]
    pub const OCV_REMAP_U8_LINEAR_OUT_CONSTANT: [u8; 64] = [9, 9, 6, 231, 200, 169, 138, 107, 9, 9, 9, 234, 203, 172, 141, 110, 9, 9, 12, 237, 206, 175, 144, 113, 9, 9, 15, 240, 209, 178, 147, 116, 9, 9, 18, 243, 212, 181, 150, 119, 9, 9, 21, 246, 215, 184, 153, 122, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9];
    #[rustfmt::skip]
    pub const OCV_REMAP_U8_LINEAR_OUT_REFLECT101: [u8; 64] = [200, 231, 6, 231, 200, 169, 138, 107, 203, 234, 9, 234, 203, 172, 141, 110, 206, 237, 12, 237, 206, 175, 144, 113, 209, 240, 15, 240, 209, 178, 147, 116, 212, 243, 18, 243, 212, 181, 150, 119, 215, 246, 21, 246, 215, 184, 153, 122, 212, 243, 18, 243, 212, 181, 150, 119, 209, 240, 15, 240, 209, 178, 147, 116];
    #[rustfmt::skip]
    pub const OCV_REMAP_U8_LINEAR_OUT_REPLICATE: [u8; 64] = [6, 6, 6, 231, 200, 169, 138, 107, 9, 9, 9, 234, 203, 172, 141, 110, 12, 12, 12, 237, 206, 175, 144, 113, 15, 15, 15, 240, 209, 178, 147, 116, 18, 18, 18, 243, 212, 181, 150, 119, 21, 21, 21, 246, 215, 184, 153, 122, 21, 21, 21, 246, 215, 184, 153, 122, 21, 21, 21, 246, 215, 184, 153, 122];
    #[rustfmt::skip]
    pub const OCV_REMAP_U8_NEAREST_HALF_CONSTANT: [u8; 64] = [0, 194, 194, 132, 132, 70, 70, 9, 6, 200, 200, 138, 138, 76, 76, 9, 6, 200, 200, 138, 138, 76, 76, 9, 12, 206, 206, 144, 144, 82, 82, 9, 12, 206, 206, 144, 144, 82, 82, 9, 18, 212, 212, 150, 150, 88, 88, 9, 18, 212, 212, 150, 150, 88, 88, 9, 9, 9, 9, 9, 9, 9, 9, 9];
    #[rustfmt::skip]
    pub const OCV_REMAP_U8_NEAREST_OUT_CONSTANT: [u8; 64] = [9, 9, 6, 231, 200, 169, 138, 107, 9, 9, 9, 234, 203, 172, 141, 110, 9, 9, 12, 237, 206, 175, 144, 113, 9, 9, 15, 240, 209, 178, 147, 116, 9, 9, 18, 243, 212, 181, 150, 119, 9, 9, 21, 246, 215, 184, 153, 122, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9];
    #[rustfmt::skip]
    pub const OCV_REMAP_U8_NEAREST_OUT_REFLECT101: [u8; 64] = [200, 231, 6, 231, 200, 169, 138, 107, 203, 234, 9, 234, 203, 172, 141, 110, 206, 237, 12, 237, 206, 175, 144, 113, 209, 240, 15, 240, 209, 178, 147, 116, 212, 243, 18, 243, 212, 181, 150, 119, 215, 246, 21, 246, 215, 184, 153, 122, 212, 243, 18, 243, 212, 181, 150, 119, 209, 240, 15, 240, 209, 178, 147, 116];
    #[rustfmt::skip]
    pub const OCV_REMAP_U8_NEAREST_OUT_REPLICATE: [u8; 64] = [6, 6, 6, 231, 200, 169, 138, 107, 9, 9, 9, 234, 203, 172, 141, 110, 12, 12, 12, 237, 206, 175, 144, 113, 15, 15, 15, 240, 209, 178, 147, 116, 18, 18, 18, 243, 212, 181, 150, 119, 21, 21, 21, 246, 215, 184, 153, 122, 21, 21, 21, 246, 215, 184, 153, 122, 21, 21, 21, 246, 215, 184, 153, 122];
    #[rustfmt::skip]
    pub const OCV_RESIZE_F32_8X8_TO_5X5_LINEAR: [f32; 25] = [68.4, 197.99998, 148.4, 98.8, 49.200005, 73.200005, 202.8, 153.2, 103.600006, 54.000008, 78.00001, 207.6, 158.0, 108.4, 58.800003, 82.8, 212.4, 162.8, 113.200005, 63.600002, 87.6, 217.20001, 167.6, 118.0, 68.4];
    #[rustfmt::skip]
    pub const OCV_RESIZE_U8C3_TO_4X3_LINEAR: [u8; 36] = [86, 39, 88, 192, 241, 34, 137, 186, 203, 83, 132, 181, 92, 45, 94, 198, 247, 40, 143, 192, 209, 89, 138, 187, 98, 51, 100, 204, 141, 46, 149, 198, 215, 95, 144, 193];
    #[rustfmt::skip]
    pub const OCV_RESIZE_U8_5X5_TO_3X3_LINEAR: [u8; 9] = [76, 195, 143, 81, 200, 148, 86, 205, 153];
    #[rustfmt::skip]
    pub const OCV_RESIZE_U8_5X5_TO_7X7_LINEAR: [u8; 49] = [0, 128, 216, 194, 172, 150, 132, 2, 130, 218, 196, 173, 151, 134, 4, 132, 220, 198, 176, 153, 136, 6, 135, 222, 200, 178, 156, 138, 8, 137, 224, 202, 180, 158, 140, 10, 139, 226, 204, 182, 160, 142, 12, 140, 228, 206, 184, 162, 144];
    #[rustfmt::skip]
    pub const OCV_RESIZE_U8_8X8_TO_4X4_LINEAR_IS_AREA: [u8; 16] = [114, 180, 118, 56, 120, 186, 124, 62, 126, 192, 130, 68, 132, 198, 136, 74];
    #[rustfmt::skip]
    pub const OCV_RESIZE_U8_8X8_TO_5X5_LINEAR: [u8; 25] = [68, 198, 148, 99, 49, 73, 203, 153, 103, 54, 78, 208, 158, 108, 59, 83, 212, 163, 113, 63, 87, 217, 167, 118, 68];
    #[rustfmt::skip]
    pub const OCV_RESIZE_U8_8X8_TO_8X8_IDENTITY: [u8; 64] = [0, 225, 194, 163, 132, 101, 70, 39, 3, 228, 197, 166, 135, 104, 73, 42, 6, 231, 200, 169, 138, 107, 76, 45, 9, 234, 203, 172, 141, 110, 79, 48, 12, 237, 206, 175, 144, 113, 82, 51, 15, 240, 209, 178, 147, 116, 85, 54, 18, 243, 212, 181, 150, 119, 88, 57, 21, 246, 215, 184, 153, 122, 91, 60];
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
    pub const OCV_WARP_PERSPECTIVE_U8_IDENTITY_LINEAR_CONSTANT: [u8; 64] = [0, 225, 194, 163, 132, 101, 70, 39, 3, 228, 197, 166, 135, 104, 73, 42, 6, 231, 200, 169, 138, 107, 76, 45, 9, 234, 203, 172, 141, 110, 79, 48, 12, 237, 206, 175, 144, 113, 82, 51, 15, 240, 209, 178, 147, 116, 85, 54, 18, 243, 212, 181, 150, 119, 88, 57, 21, 246, 215, 184, 153, 122, 91, 60];
    #[rustfmt::skip]
    pub const OCV_WARP_PERSPECTIVE_U8_IDENTITY_NEAREST_REPLICATE: [u8; 64] = [0, 225, 194, 163, 132, 101, 70, 39, 3, 228, 197, 166, 135, 104, 73, 42, 6, 231, 200, 169, 138, 107, 76, 45, 9, 234, 203, 172, 141, 110, 79, 48, 12, 237, 206, 175, 144, 113, 82, 51, 15, 240, 209, 178, 147, 116, 85, 54, 18, 243, 212, 181, 150, 119, 88, 57, 21, 246, 215, 184, 153, 122, 91, 60];
    #[rustfmt::skip]
    pub const OCV_WARP_PERSPECTIVE_U8_PERSP_LINEAR_CONSTANT: [u8; 64] = [74, 129, 101, 75, 53, 35, 20, 10, 87, 218, 186, 155, 122, 88, 52, 16, 69, 224, 193, 161, 128, 94, 58, 18, 51, 231, 200, 168, 135, 100, 64, 20, 27, 237, 206, 174, 140, 106, 70, 24, 16, 228, 213, 181, 147, 112, 75, 27, 19, 203, 220, 181, 135, 94, 58, 21, 9, 9, 9, 9, 9, 9, 9, 9];
    #[rustfmt::skip]
    pub const OCV_WARP_PERSPECTIVE_U8_PERSP_NEAREST_CONSTANT: [u8; 64] = [0, 225, 194, 9, 9, 9, 9, 9, 3, 228, 197, 166, 135, 104, 42, 9, 6, 231, 200, 169, 138, 107, 45, 9, 9, 234, 203, 172, 141, 110, 48, 9, 12, 237, 206, 175, 144, 113, 85, 9, 18, 243, 212, 181, 150, 119, 88, 9, 21, 246, 215, 184, 153, 122, 91, 9, 9, 9, 9, 9, 9, 9, 9, 9];
    #[rustfmt::skip]
    pub const OCV_WARP_PERSPECTIVE_U8_PERSP_NEAREST_REPLICATE: [u8; 64] = [0, 225, 194, 163, 132, 70, 39, 39, 3, 228, 197, 166, 135, 104, 42, 42, 6, 231, 200, 169, 138, 107, 45, 45, 9, 234, 203, 172, 141, 110, 48, 48, 12, 237, 206, 175, 144, 113, 85, 54, 18, 243, 212, 181, 150, 119, 88, 57, 21, 246, 215, 184, 153, 122, 91, 60, 21, 246, 215, 184, 153, 122, 91, 60];
    #[rustfmt::skip]
    pub const OCV_WARP_PERSPECTIVE_U8_SHIFT_NEAREST_CONSTANT: [u8; 64] = [0, 0, 194, 194, 132, 132, 70, 70, 3, 3, 197, 197, 135, 135, 73, 73, 6, 6, 200, 200, 138, 138, 76, 76, 9, 9, 203, 203, 141, 141, 79, 79, 12, 12, 206, 206, 144, 144, 82, 82, 15, 15, 209, 209, 147, 147, 85, 85, 18, 18, 212, 212, 150, 150, 88, 88, 21, 21, 215, 215, 153, 153, 91, 91];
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
