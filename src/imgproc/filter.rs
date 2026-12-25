/*
 *  filter.rs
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

use alloc::{format, string::ToString, vec, vec::Vec};
#[allow(unused_imports)]
use num_traits::Float;

use crate::core::error::Result;
use crate::core::saturate::{round_half_even, SaturateCast};
use crate::core::types::BorderTypes;
use crate::core::utils::border_interpolate;
use crate::core::{Matrix, Point2i, PureCvError, Size2i};
use core::any::TypeId;
use core::iter::Sum;
use num_traits::{FromPrimitive, NumCast, ToPrimitive};

#[cfg(not(feature = "parallel"))]
use crate::core::utils::ParIterFallback;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

/// Returns `InvalidInput` when `border_type` is one of `rejected`, the borders for which
/// OpenCV 4.10.0 raises in the function `name`.
///
/// OpenCV raises for Wrap when `FilterEngine` is initialised
/// (<https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/filter.dispatch.cpp#L130>),
/// and for Transparent in `borderInterpolate`
/// (<https://github.com/opencv/opencv/blob/4.10.0/modules/core/src/copy.cpp#L791>).
pub(crate) fn reject_borders(
    name: &str,
    border_type: BorderTypes,
    rejected: &[BorderTypes],
) -> Result<()> {
    if rejected.contains(&border_type) {
        return Err(PureCvError::InvalidInput(format!(
            "{name}: border_type {border_type:?} is not supported, as in OpenCV"
        )));
    }
    Ok(())
}

/// Blurs an image using the box filter.
///
/// * `src` - Input image.
/// * `ksize` - Blurring kernel size.
/// * `anchor` - Anchor point; default value Point(-1,-1) means that the anchor is at the kernel center.
/// * `border_type` - Pixel extrapolation method.
///
/// # Errors
///
/// Returns `InvalidInput` for [`BorderTypes::Wrap`], and for [`BorderTypes::Transparent`] unless
/// the kernel is 1x1, as OpenCV raises an error
/// (<https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/filter.dispatch.cpp#L130>,
/// <https://github.com/opencv/opencv/blob/4.10.0/modules/core/src/copy.cpp#L791>).
///
/// A 1x1 kernel with `Transparent` returns the source: it needs no pixel outside the image, so
/// OpenCV builds no border table
/// (<https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/filter.simd.hpp#L145-L149>),
/// and `borderInterpolate` returns a position inside the image before it looks at the border
/// (<https://github.com/opencv/opencv/blob/4.10.0/modules/core/src/copy.cpp#L757-L759>).
pub fn blur<T>(
    src: &Matrix<T>,
    ksize: Size2i,
    anchor: Point2i,
    border_type: BorderTypes,
) -> Result<Matrix<T>>
where
    T: Default + Clone + ToPrimitive + FromPrimitive + NumCast + SaturateCast + Copy + Send + Sync,
{
    let rejected: &[BorderTypes] = if ksize == Size2i::new(1, 1) {
        &[BorderTypes::Wrap]
    } else {
        &[BorderTypes::Wrap, BorderTypes::Transparent]
    };
    reject_borders("blur", border_type, rejected)?;
    box_filter(src, ksize, anchor, true, border_type)
}

/// Blurs an image using the box filter.
///
/// * `src` - Input image.
/// * `ksize` - Blurring kernel size.
/// * `anchor` - Anchor point.
/// * `normalize` - Flag, specifying whether the kernel is normalized by its area or not.
/// * `border_type` - Pixel extrapolation method.
///
/// # Errors
///
/// Returns `InvalidInput` for [`BorderTypes::Wrap`], and for [`BorderTypes::Transparent`] unless
/// the kernel is 1x1, as OpenCV raises an error
/// (<https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/filter.dispatch.cpp#L130>,
/// <https://github.com/opencv/opencv/blob/4.10.0/modules/core/src/copy.cpp#L791>).
///
/// A 1x1 kernel with `Transparent` returns the source: it needs no pixel outside the image, so
/// OpenCV builds no border table
/// (<https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/filter.simd.hpp#L145-L149>),
/// and `borderInterpolate` returns a position inside the image before it looks at the border
/// (<https://github.com/opencv/opencv/blob/4.10.0/modules/core/src/copy.cpp#L757-L759>).
pub fn box_filter<T>(
    src: &Matrix<T>,
    ksize: Size2i,
    anchor: Point2i,
    normalize: bool,
    border_type: BorderTypes,
) -> Result<Matrix<T>>
where
    T: Default + Clone + ToPrimitive + FromPrimitive + NumCast + SaturateCast + Copy + Send + Sync,
{
    let rejected: &[BorderTypes] = if ksize == Size2i::new(1, 1) {
        &[BorderTypes::Wrap]
    } else {
        &[BorderTypes::Wrap, BorderTypes::Transparent]
    };
    reject_borders("box_filter", border_type, rejected)?;
    let rows = src.rows;
    let cols = src.cols;
    let channels = src.channels;
    let rows_i32 = rows as i32;
    let cols_i32 = cols as i32;

    let anchor_x = if anchor.x == -1 {
        ksize.width / 2
    } else {
        anchor.x
    };
    let anchor_y = if anchor.y == -1 {
        ksize.height / 2
    } else {
        anchor.y
    };

    // Intermediate buffer as f64 to avoid overflow and precision issues
    let mut temp = Matrix::<f64>::new(rows, cols, channels);

    // Horizontal pass
    let temp_data = &mut temp.data;
    temp_data
        .par_chunks_mut(cols * channels)
        .enumerate()
        .for_each(|(y, row_data)| {
            for (x, pixel) in row_data.chunks_exact_mut(channels).enumerate() {
                let x_i32 = x as i32;
                for (c, comp) in pixel.iter_mut().enumerate() {
                    let mut sum = 0.0;
                    for kx in 0..ksize.width {
                        let src_x =
                            border_interpolate(x_i32 + kx - anchor_x, cols_i32, border_type);
                        if src_x >= 0 {
                            if let Some(val) = src.at(y as i32, src_x, c) {
                                sum += val.to_f64().unwrap_or(0.0);
                            }
                        }
                    }
                    *comp = sum;
                }
            }
        });

    let mut dst = Matrix::<T>::new(rows, cols, channels);
    let inv_area = if normalize {
        1.0 / (ksize.width * ksize.height) as f64
    } else {
        1.0
    };

    // Vertical pass
    dst.data
        .par_chunks_mut(cols * channels)
        .enumerate()
        .for_each(|(y, row_data)| {
            let y_i32 = y as i32;
            for (x, pixel) in row_data.chunks_exact_mut(channels).enumerate() {
                for (c, comp) in pixel.iter_mut().enumerate() {
                    let mut sum = 0.0;
                    for ky in 0..ksize.height {
                        let src_y =
                            border_interpolate(y_i32 + ky - anchor_y, rows_i32, border_type);
                        if src_y >= 0 {
                            if let Some(&val) = temp.at(src_y, x as i32, c) {
                                sum += val;
                            }
                        }
                    }
                    let final_val = sum * inv_area;
                    *comp = T::saturate_from_f64(final_val);
                }
            }
        });

    Ok(dst)
}

/// Returns Gaussian filter coefficients, as OpenCV's `getGaussianKernel(n, sigma, CV_64F)`.
///
/// * `n` - Kernel size. Even sizes are accepted: the two middle taps take the peak value.
/// * `sigma` - Gaussian standard deviation. When `sigma <= 0` it is derived from `n` as
///   `0.3 * ((n - 1) * 0.5 - 1) + 0.8`, except for `n` = 1, 3, 5, 7 and 9, which return
///   OpenCV's fixed binomial tables (`[0.25, 0.5, 0.25]`, ..., `[4, 13, 30, 51, 60, ...] / 256`).
///
/// Returns an empty vector for `n <= 0`.
///
/// Port of `getGaussianKernelBitExact`:
/// <https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/smooth.dispatch.cpp#L81-L198>
pub fn get_gaussian_kernel(n: i32, sigma: f64) -> Vec<f64> {
    if n <= 0 {
        return vec![];
    }
    let n = n as usize;

    if sigma <= 0.0 {
        let table: Option<&[f64]> = match n {
            1 => Some(&[1.0]),
            3 => Some(&[0.25, 0.5, 0.25]),
            5 => Some(&[0.0625, 0.25, 0.375, 0.25, 0.0625]),
            7 => Some(&[
                0.03125, 0.109375, 0.21875, 0.28125, 0.21875, 0.109375, 0.03125,
            ]),
            9 => Some(&[
                4.0 / 256.0,
                13.0 / 256.0,
                30.0 / 256.0,
                51.0 / 256.0,
                60.0 / 256.0,
                51.0 / 256.0,
                30.0 / 256.0,
                13.0 / 256.0,
                4.0 / 256.0,
            ]),
            _ => None,
        };
        if let Some(t) = table {
            return t.to_vec();
        }
    }

    // OpenCV evaluates these steps in softdouble (IEEE-754 binary64, round to nearest),
    // so the same sequence of f64 operations gives the same bits. `n * 0.15 + 0.35` is a
    // fused multiply-add (`mulAdd`), i.e. `((n - 1) * 0.5 - 1) * 0.3 + 0.8`.
    let sigma_x = if sigma > 0.0 {
        sigma
    } else {
        Float::mul_add(n as f64, 0.15, 0.35)
    };
    let scale2x = -0.125 / (sigma_x * sigma_x);

    // Taps at x = 1 - n, 3 - n, ... (twice the distance from the centre).
    let half = (n - 1) / 2;
    let mut values = Vec::with_capacity(half);
    let mut sum = 0.0_f64;
    for i in 0..half {
        let x = 1 - n as i64 + 2 * i as i64;
        let t = soft_exp((x * x) as f64 * scale2x);
        values.push(t);
        sum += t;
    }
    sum *= 2.0;
    sum += 1.0; // the centre tap, exp(0)
    if n.is_multiple_of(2) {
        sum += 1.0; // the second centre tap of an even kernel
    }

    let mul1 = 1.0 / sum;
    let mut kernel = vec![0.0; n];
    for (i, v) in values.iter().enumerate() {
        let t = v * mul1;
        kernel[i] = t;
        kernel[n - 1 - i] = t;
    }
    kernel[half] = mul1;
    if n.is_multiple_of(2) {
        kernel[half + 1] = mul1;
    }
    kernel
}

/// `2^(i / 64)` for `i` in `0..64`, as OpenCV's `expTab` (raw binary64 bits).
const SOFT_EXP_TAB: [u64; 64] = [
    0x3ff0000000000000,
    0x3ff02c9a3e778061,
    0x3ff059b0d3158574,
    0x3ff0874518759bc8,
    0x3ff0b5586cf9890f,
    0x3ff0e3ec32d3d1a2,
    0x3ff11301d0125b51,
    0x3ff1429aaea92de0,
    0x3ff172b83c7d517b,
    0x3ff1a35beb6fcb75,
    0x3ff1d4873168b9aa,
    0x3ff2063b88628cd6,
    0x3ff2387a6e756238,
    0x3ff26b4565e27cdd,
    0x3ff29e9df51fdee1,
    0x3ff2d285a6e4030b,
    0x3ff306fe0a31b715,
    0x3ff33c08b26416ff,
    0x3ff371a7373aa9cb,
    0x3ff3a7db34e59ff7,
    0x3ff3dea64c123422,
    0x3ff4160a21f72e2a,
    0x3ff44e086061892d,
    0x3ff486a2b5c13cd0,
    0x3ff4bfdad5362a27,
    0x3ff4f9b2769d2ca7,
    0x3ff5342b569d4f82,
    0x3ff56f4736b527da,
    0x3ff5ab07dd485429,
    0x3ff5e76f15ad2148,
    0x3ff6247eb03a5585,
    0x3ff6623882552225,
    0x3ff6a09e667f3bcd,
    0x3ff6dfb23c651a2f,
    0x3ff71f75e8ec5f74,
    0x3ff75feb564267c9,
    0x3ff7a11473eb0187,
    0x3ff7e2f336cf4e62,
    0x3ff82589994cce13,
    0x3ff868d99b4492ed,
    0x3ff8ace5422aa0db,
    0x3ff8f1ae99157736,
    0x3ff93737b0cdc5e5,
    0x3ff97d829fde4e50,
    0x3ff9c49182a3f090,
    0x3ffa0c667b5de565,
    0x3ffa5503b23e255d,
    0x3ffa9e6b5579fdbf,
    0x3ffae89f995ad3ad,
    0x3ffb33a2b84f15fb,
    0x3ffb7f76f2fb5e47,
    0x3ffbcc1e904bc1d2,
    0x3ffc199bdd85529c,
    0x3ffc67f12e57d14b,
    0x3ffcb720dcef9069,
    0x3ffd072d4a07897c,
    0x3ffd5818dcfba487,
    0x3ffda9e603db3285,
    0x3ffdfc97337b9b5f,
    0x3ffe502ee78b3ff6,
    0x3ffea4afa2a490da,
    0x3ffefa1bee615a27,
    0x3fff50765b6e4540,
    0x3fffa7c1819e90d8,
];

/// `exp` as OpenCV's `softdouble` computes it (`f64_exp`): a 64-entry table of `2^(i/64)`
/// and a degree-5 polynomial, every step one IEEE-754 binary64 operation. It is not
/// correctly rounded, and differs from libm's `exp` by up to a few hundred ulps, so the
/// bit-exact Gaussian kernel needs this port instead of `f64::exp`.
/// <https://github.com/opencv/opencv/blob/4.10.0/modules/core/src/softfloat.cpp#L3535-L3566>
fn soft_exp(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x.is_infinite() {
        return if x > 0.0 { x } else { 0.0 };
    }
    // EXPPOLY_32F_A0 and the polynomial coefficients, divided by it as OpenCV does.
    let a0c = f64::from_bits(0x3f83ce0f3e46f431);
    let p5 = 1.0 / a0c;
    let p4 = f64::from_bits(0x3fe62e42fefa39f1) / a0c;
    let p3 = f64::from_bits(0x3fcebfbdff82a45a) / a0c;
    let p2 = f64::from_bits(0x3fac6b08d81fec75) / a0c;
    let p1 = f64::from_bits(0x3f83b2a72b4f3cd3) / a0c;
    let p0 = f64::from_bits(0x3f55e7aa1566c2a4) / a0c;
    let prescale = f64::from_bits(0x3ff71547652b82fe) * 64.0; // 64 / ln 2
    let postscale = 1.0 / 64.0;
    let max_val = 3000.0 * 64.0;

    let biased_exp = (x.to_bits() >> 52) & 0x7ff;
    let mut x0 = if biased_exp > 1023 + 10 {
        if x.is_sign_negative() {
            -max_val
        } else {
            max_val
        }
    } else {
        x * prescale
    };
    let r = round_half_even(x0);
    let val0 = r as i32;
    let t = ((val0 >> 6) + 1023).clamp(0, 2047) as u64;
    let buf = f64::from_bits(t << 52);
    x0 = (x0 - r) * postscale;
    let poly = ((((p0 * x0 + p1) * x0 + p2) * x0 + p3) * x0 + p4) * x0 + p5;
    buf * a0c * f64::from_bits(SOFT_EXP_TAB[(val0 & 63) as usize]) * poly
}

/// The fixed-point taps OpenCV uses for the Gaussian blur of `u8` images (`ufixedpoint16`,
/// `fraction_bits` 8) and `u16` images (`ufixedpoint32`, 16): `getGaussianKernelFixedPoint_ED`,
/// an error-diffusion rounding of the bit-exact kernel whose taps sum to exactly
/// `1 << fraction_bits`. `kernel` must have an odd length.
/// <https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/smooth.dispatch.cpp#L223-L258>
fn gaussian_kernel_fixed(kernel: &[f64], fraction_bits: u32) -> Vec<u32> {
    let one = 1_i64 << fraction_bits;
    let n = kernel.len();
    let half = n / 2;
    let mut fixed = vec![0_i64; n];
    let mut err = 0.0_f64;
    let mut sum = 0_i64;
    for i in 0..half {
        let adj = kernel[i] * one as f64 + err;
        // cvRound(softdouble): round half to even.
        let v = round_half_even(adj) as i64;
        err = adj - v as f64;
        fixed[i] = v;
        fixed[n - 1 - i] = v;
        sum += v;
    }
    fixed[half] = one - 2 * sum;
    // For valid kernels every tap is in 0..=one.
    fixed.into_iter().map(|v| v as u32).collect()
}

/// `createGaussianKernels`: sigma2 = sigma1 when `sigma2 <= 0`; a non-positive size is
/// derived from its sigma (`cvRound(sigma * (u8 ? 3 : 4) * 2 + 1) | 1`); both sizes must
/// then be positive and odd.
/// <https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/smooth.dispatch.cpp#L280-L304>
fn gaussian_kernel_sizes(
    ksize: Size2i,
    sigma1: f64,
    sigma2: f64,
    is_u8: bool,
) -> Result<(Size2i, f64, f64)> {
    let sigma2 = if sigma2 <= 0.0 { sigma1 } else { sigma2 };
    let factor = if is_u8 { 3.0 } else { 4.0 };
    // cvRound gives INT_MIN for a value outside int (x86 cvtsd2si), so an infinite sigma or one
    // whose size overflows int fails the check below, as in OpenCV, before any allocation.
    // Below 2147483647.5 the rounded value fits (2147483647.5 itself rounds to an even 2^31).
    let auto = |s: f64| -> i32 {
        let v = s * factor * 2.0 + 1.0;
        if v.is_finite() && v < 2_147_483_647.5 {
            i32::saturate_from_f64(v) | 1
        } else {
            i32::MIN
        }
    };
    let mut ksize = ksize;
    if ksize.width <= 0 && sigma1 > 0.0 {
        ksize.width = auto(sigma1);
    }
    if ksize.height <= 0 && sigma2 > 0.0 {
        ksize.height = auto(sigma2);
    }
    if ksize.width <= 0 || ksize.width % 2 != 1 || ksize.height <= 0 || ksize.height % 2 != 1 {
        return Err(PureCvError::InvalidInput(format!(
            "gaussian_blur: kernel size {}x{} must be positive and odd",
            ksize.width, ksize.height
        )));
    }
    Ok((ksize, sigma1.max(0.0), sigma2.max(0.0)))
}

/// 8-bit Gaussian blur through OpenCV's bit-exact fixed-point path
/// (`GaussianBlurFixedPoint`): the horizontal pass accumulates `u8 * ufixedpoint16` taps
/// exactly, the vertical pass multiplies by the second kernel (16 fractional bits) and the
/// result is rounded half up (`(v + 2^15) >> 16`).
fn gaussian_blur_u8_fixed(
    src: &[u8],
    rows: usize,
    cols: usize,
    channels: usize,
    kx: &[u32],
    ky: &[u32],
    border_type: BorderTypes,
) -> Vec<u8> {
    let rows_i32 = rows as i32;
    let cols_i32 = cols as i32;
    let row_stride = cols * channels;
    let rx = (kx.len() / 2) as i32;
    let ry = (ky.len() / 2) as i32;

    // Source column of each horizontal tap, per output column (-1: constant zero).
    let col_map: Vec<i32> = (0..cols_i32)
        .flat_map(|x| (0..kx.len() as i32).map(move |k| x + k - rx))
        .map(|sx| border_interpolate(sx, cols_i32, border_type))
        .collect();

    let mut tmp = vec![0_u32; rows * row_stride];
    tmp.par_chunks_mut(row_stride)
        .enumerate()
        .for_each(|(y, out)| {
            let src_row = &src[y * row_stride..(y + 1) * row_stride];
            for (x, px) in out.chunks_exact_mut(channels).enumerate() {
                let taps = &col_map[x * kx.len()..(x + 1) * kx.len()];
                for (c, acc) in px.iter_mut().enumerate() {
                    let mut s = 0_u32;
                    for (&sx, &w) in taps.iter().zip(kx) {
                        if sx >= 0 {
                            s += w * src_row[sx as usize * channels + c] as u32;
                        }
                    }
                    *acc = s;
                }
            }
        });

    let mut dst = vec![0_u8; rows * row_stride];
    dst.par_chunks_mut(row_stride)
        .enumerate()
        .for_each(|(y, out)| {
            let src_rows: Vec<i32> = (0..ky.len() as i32)
                .map(|k| border_interpolate(y as i32 + k - ry, rows_i32, border_type))
                .collect();
            for (i, o) in out.iter_mut().enumerate() {
                let mut s = 0_u32;
                for (&sy, &w) in src_rows.iter().zip(ky) {
                    if sy >= 0 {
                        s += w * tmp[sy as usize * row_stride + i];
                    }
                }
                *o = ((s + (1 << 15)) >> 16).min(255) as u8;
            }
        });
    dst
}

/// Blurs an image using a Gaussian filter.
///
/// * `src` - Input image.
/// * `ksize` - Gaussian kernel size. `ksize.width` and `ksize.height` can differ but they both
///   must be positive and odd, or zero (or negative) to derive them from the sigmas.
/// * `sigma1` - Gaussian kernel standard deviation in X direction; `<= 0` derives it from the
///   kernel size (see [`get_gaussian_kernel`]).
/// * `sigma2` - Gaussian kernel standard deviation in Y direction; `<= 0` means `sigma1`.
/// * `border_type` - Pixel extrapolation method; see the errors below for `Wrap` and
///   `Transparent`.
///
/// As in OpenCV 4.10.0, `u8` images take the bit-exact fixed-point path (8-bit kernel taps,
/// rounded result), other types a separable floating-point convolution. OpenCV has a fixed-point
/// path for `u16` too, so a `u16` result can differ from OpenCV's by a few units. With a border
/// other than `Constant`, a 1-pixel dimension shrinks its kernel to 1, and a 1x1 kernel copies.
///
/// # Errors
/// Returns [`PureCvError::InvalidInput`] when a kernel size is even, or non-positive with a
/// non-positive or NaN sigma, or when a size derived from an infinite or very large sigma
/// does not fit in `i32` (OpenCV fails its assert in all these cases).
///
/// Also returns `InvalidInput`, where OpenCV raises an error:
///
/// * for [`BorderTypes::Wrap`], unless `T` is `u8` or `u16`
///   (<https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/filter.dispatch.cpp#L130>,
///   reached through `sepFilter2D`,
///   <https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/smooth.dispatch.cpp#L785>).
///   In OpenCV `u8` and `u16` take a fixed-point path, which does not use that filter engine
///   (<https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/smooth.dispatch.cpp#L657-L704>,
///   <https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/smooth.dispatch.cpp#L705-L755>);
/// * for [`BorderTypes::Transparent`]
///   (<https://github.com/opencv/opencv/blob/4.10.0/modules/core/src/copy.cpp#L791>).
///
/// The exceptions are a 1x1 kernel and, for `Transparent`, a row that OpenCV copies:
///
/// * when `ksize` is 1x1, or becomes 1x1 through a 1-pixel dimension, both borders return the
///   source, which OpenCV copies before it filters
///   (<https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/smooth.dispatch.cpp#L632-L636>);
/// * when the 1x1 size is derived from a small sigma, OpenCV has passed that copy. `Transparent`
///   returns the source, since no pixel outside the image is needed: the fixed-point path does
///   not interpolate a border for one tap, horizontal or vertical
///   (<https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/smooth.simd.hpp#L1932-L1938>,
///   <https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/smooth.simd.hpp#L2017-L2025>),
///   and the filter engine builds no border table
///   (<https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/filter.simd.hpp#L145-L149>)
///   and asks `borderInterpolate` only for positions inside the image
///   (<https://github.com/opencv/opencv/blob/4.10.0/modules/core/src/copy.cpp#L757-L759>).
///   `Wrap` is still an error unless `T` is `u8` or `u16`;
/// * for `u8` and `u16`, when the kernel height is or becomes 1, the width is 7 or more, and the
///   sigma is so small that the centre tap is exactly 1 in fixed point (7x1 with sigma 0.05),
///   `Transparent` returns the source: OpenCV copies each row without reading a border
///   (<https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/smooth.simd.hpp#L1959-L1962>).
///   The taps have 8 fractional bits for `u8` and 16 for `u16`. With 3 or 5 taps OpenCV has no
///   such copy, and raises.
pub fn gaussian_blur<T>(
    src: &Matrix<T>,
    ksize: Size2i,
    sigma1: f64,
    sigma2: f64,
    border_type: BorderTypes,
) -> Result<Matrix<T>>
where
    T: Default
        + Clone
        + ToPrimitive
        + FromPrimitive
        + NumCast
        + SaturateCast
        + Copy
        + Send
        + Sync
        + 'static,
{
    let rows = src.rows;
    let cols = src.cols;
    let channels = src.channels;
    let rows_i32 = rows as i32;
    let cols_i32 = cols as i32;
    let is_u8 = TypeId::of::<T>() == TypeId::of::<u8>();

    // https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/smooth.dispatch.cpp#L623-L637
    let mut ksize = ksize;
    if border_type != BorderTypes::Constant {
        if rows == 1 {
            ksize.height = 1;
        }
        if cols == 1 {
            ksize.width = 1;
        }
    }
    if ksize.width == 1 && ksize.height == 1 {
        return Ok(src.clone());
    }

    let (ksize, sigma1, sigma2) = gaussian_kernel_sizes(ksize, sigma1, sigma2, is_u8)?;
    let is_u16 = TypeId::of::<T>() == TypeId::of::<u16>();
    if border_type == BorderTypes::Transparent && ksize != Size2i::new(1, 1) {
        // OpenCV copies the rows (`hlineSmooth1N1`) when the centre one of 7 or more taps is 1:
        // https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/smooth.simd.hpp#L1959-L1962
        let copies_rows = (is_u8 || is_u16) && ksize.height == 1 && ksize.width >= 7 && {
            let bits = if is_u8 { 8 } else { 16 };
            let taps = gaussian_kernel_fixed(&get_gaussian_kernel(ksize.width, sigma1), bits);
            taps[taps.len() / 2] == 1 << bits
        };
        if copies_rows {
            return Ok(src.clone());
        }
        reject_borders("gaussian_blur", border_type, &[BorderTypes::Transparent])?;
    }
    if !is_u8 && !is_u16 {
        reject_borders("gaussian_blur", border_type, &[BorderTypes::Wrap])?;
    }
    let kx = get_gaussian_kernel(ksize.width, sigma1);
    let ky = if ksize.height == ksize.width && (sigma1 - sigma2).abs() < f64::EPSILON {
        kx.clone()
    } else {
        get_gaussian_kernel(ksize.height, sigma2)
    };

    if is_u8 {
        let fkx = gaussian_kernel_fixed(&kx, 8);
        let fky = gaussian_kernel_fixed(&ky, 8);
        let data: Vec<u8> = src.data.iter().map(|v| v.to_u8().unwrap_or(0)).collect();
        let out = gaussian_blur_u8_fixed(&data, rows, cols, channels, &fkx, &fky, border_type);
        let data = out
            .into_iter()
            .map(|v| T::from_u8(v).unwrap_or_default())
            .collect();
        return Ok(Matrix::from_vec(rows, cols, channels, data));
    }

    // Horizontal pass
    let mut temp = Matrix::<f64>::new(rows, cols, channels);
    let radius_x = ksize.width / 2;

    temp.data
        .par_chunks_mut(cols * channels)
        .enumerate()
        .for_each(|(y, row_data)| {
            let y_i32 = y as i32;
            for (x, pixel) in row_data.chunks_exact_mut(channels).enumerate() {
                let x_i32 = x as i32;
                for (c, comp) in pixel.iter_mut().enumerate() {
                    let mut sum = 0.0;
                    for k in 0..ksize.width {
                        let src_x = border_interpolate(x_i32 + k - radius_x, cols_i32, border_type);
                        if src_x >= 0 {
                            if let Some(val) = src.at(y_i32, src_x, c) {
                                sum += val.to_f64().unwrap_or(0.0) * kx[k as usize];
                            }
                        }
                    }
                    *comp = sum;
                }
            }
        });

    // Vertical pass
    let mut dst = Matrix::<T>::new(rows, cols, channels);
    let radius_y = ksize.height / 2;

    dst.data
        .par_chunks_mut(cols * channels)
        .enumerate()
        .for_each(|(y, row_data)| {
            let y_i32 = y as i32;
            for (x, pixel) in row_data.chunks_exact_mut(channels).enumerate() {
                let x_i32 = x as i32;
                for (c, comp) in pixel.iter_mut().enumerate() {
                    let mut sum = 0.0;
                    for k in 0..ksize.height {
                        let src_y = border_interpolate(y_i32 + k - radius_y, rows_i32, border_type);
                        if src_y >= 0 {
                            if let Some(&val) = temp.at(src_y, x_i32, c) {
                                sum += val * ky[k as usize];
                            }
                        }
                    }
                    *comp = T::saturate_from_f64(sum);
                }
            }
        });

    Ok(dst)
}

/// Blurs an image using the median filter, as OpenCV's `medianBlur`.
///
/// Each output element is the median of the `ksize` x `ksize` window around it, channel by
/// channel. Pixels outside the image repeat the nearest edge pixel (OpenCV's
/// `BORDER_REPLICATE`; the border is not configurable, as in OpenCV).
///
/// * `src` - Input matrix.
/// * `ksize` - Aperture linear size; it must be odd and positive, for example 1, 3, 5, 7.
///   `ksize == 1` returns a copy of `src`.
///
/// # Errors
///
/// Returns `InvalidInput` where OpenCV raises an error: an empty `src`, an even or
/// non-positive `ksize`, `ksize` 3 or 5 on elements other than `u8`, `u16`, `i16` and `f32`,
/// and `ksize >= 7` on anything but `u8` with 1, 3 or 4 channels.
///
/// Reference: <https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/median_blur.dispatch.cpp#L279-L310>
pub fn median_blur<T>(src: &Matrix<T>, ksize: i32) -> Result<Matrix<T>>
where
    T: Default + Clone + PartialOrd + Send + Sync + Copy + ToPrimitive + 'static,
{
    use super::depth::{depth_of, Depth};

    if src.data.is_empty() {
        return Err(PureCvError::InvalidInput(
            "median_blur needs a non-empty source".to_string(),
        ));
    }
    if ksize < 1 || ksize % 2 == 0 {
        return Err(PureCvError::InvalidInput(
            "median_blur needs an odd, positive kernel size".to_string(),
        ));
    }
    if ksize == 1 {
        return Ok(src.clone());
    }
    let depth = depth_of::<T>();
    let supported = if ksize <= 5 {
        matches!(
            depth,
            Some(Depth::U8 | Depth::U16 | Depth::I16 | Depth::F32)
        )
    } else {
        depth == Some(Depth::U8) && matches!(src.channels, 1 | 3 | 4)
    };
    if !supported {
        return Err(PureCvError::InvalidInput(
            "median_blur supports u8, u16, i16 and f32 for ksize 3 and 5, and only u8 with \
             1, 3 or 4 channels for larger sizes"
                .to_string(),
        ));
    }

    let rows = src.rows;
    let cols = src.cols;
    let channels = src.channels;
    let rows_i32 = rows as i32;
    let cols_i32 = cols as i32;
    let radius = ksize / 2;

    let mut dst = Matrix::<T>::new(rows, cols, channels);

    dst.data
        .par_chunks_mut(cols * channels)
        .enumerate()
        .for_each(|(y, row_data)| {
            let y_i32 = y as i32;
            let mut neighbors = Vec::with_capacity((ksize * ksize) as usize);

            for (x, pixel) in row_data.chunks_exact_mut(channels).enumerate() {
                let x_i32 = x as i32;
                for (c, comp) in pixel.iter_mut().enumerate() {
                    neighbors.clear();
                    for ky in 0..ksize {
                        for kx in 0..ksize {
                            let src_y = (y_i32 + ky - radius).clamp(0, rows_i32 - 1);
                            let src_x = (x_i32 + kx - radius).clamp(0, cols_i32 - 1);

                            if let Some(&val) = src.at(src_y, src_x, c) {
                                neighbors.push(val);
                            }
                        }
                    }
                    let mid = neighbors.len() / 2;
                    let (_, median, _) = neighbors.select_nth_unstable_by(mid, |a, b| {
                        a.partial_cmp(b).unwrap_or(core::cmp::Ordering::Equal)
                    });
                    *comp = *median;
                }
            }
        });

    Ok(dst)
}

/// Applies the bilateral filter to an image, as OpenCV's `bilateralFilter`.
///
/// Each output pixel is a weighted mean of the pixels within `radius` of it (a circular
/// window), weighted by a Gaussian of the spatial distance and a Gaussian of the colour
/// distance, the sum of the absolute channel differences. As in OpenCV:
///
/// * `sigma_color` or `sigma_space` <= 0 is taken as 1;
/// * the radius is `d / 2`, or `round(sigma_space * 1.5)` when `d <= 0`, and at least 1;
/// * `u8` images use a colour-weight table and round the result; `f32` images interpolate
///   a 4096-bin-per-channel exponential table over the image's value range, and an image
///   whose values span less than `f32::EPSILON` is copied.
///
/// One `f32` case has no OpenCV value to match. OpenCV sizes the table from the image before
/// padding and reads it without a clamp, so a colour distance past the table (a constant
/// border far from the image's values, for instance) reads past its end. purecv evaluates
/// the Gaussian of such a distance directly instead. Every distance inside the table uses
/// OpenCV's interpolation.
///
/// Weights and sums are accumulated in `f32` in OpenCV's order (its scalar path). OpenCV's
/// SIMD paths fuse multiply-adds, so a `u8` result can differ by 1 where the mean falls
/// within an `f32` rounding error of a half.
///
/// * `src` - Source `u8` or `f32` image with 1 or 3 channels.
/// * `d` - Diameter of each pixel neighborhood; if non-positive, it is computed from `sigma_space`.
/// * `sigma_color` - Filter sigma in the color space.
/// * `sigma_space` - Filter sigma in the coordinate space.
/// * `border_type` - Border mode used to extrapolate pixels outside of the image; `Transparent`
///   is an error, see below.
///
/// # Errors
///
/// Returns `InvalidInput`, where OpenCV raises an error, for an empty `src`, an element
/// type other than `u8` and `f32`, or a channel count other than 1 and 3.
///
/// Also returns `InvalidInput` for [`BorderTypes::Transparent`], as OpenCV raises an error
/// (<https://github.com/opencv/opencv/blob/4.10.0/modules/core/src/copy.cpp#L791>)
/// when it pads the image with `copyMakeBorder`
/// (<https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/bilateral_filter.dispatch.cpp#L184>,
/// <https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/bilateral_filter.dispatch.cpp#L260>).
/// An `f32` image whose values span less than `f32::EPSILON` is the exception: OpenCV copies
/// it before the padding
/// (<https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/bilateral_filter.dispatch.cpp#L251-L256>).
/// [`BorderTypes::Wrap`] is accepted: `copyMakeBorder` supports it
/// (<https://github.com/opencv/opencv/blob/4.10.0/modules/core/src/copy.cpp#L780-L787>).
///
/// Reference: <https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/bilateral_filter.dispatch.cpp#L155-L430>
pub fn bilateral_filter<T>(
    src: &Matrix<T>,
    d: i32,
    sigma_color: f64,
    sigma_space: f64,
    border_type: BorderTypes,
) -> Result<Matrix<T>>
where
    T: Default
        + Clone
        + PartialOrd
        + Send
        + Sync
        + Copy
        + ToPrimitive
        + FromPrimitive
        + Sum
        + 'static,
{
    use super::depth::{depth_of, Depth};

    if src.data.is_empty() {
        return Err(PureCvError::InvalidInput(
            "bilateral_filter needs a non-empty source".to_string(),
        ));
    }
    let is_u8 = match depth_of::<T>() {
        Some(Depth::U8) => true,
        Some(Depth::F32) => false,
        _ => {
            return Err(PureCvError::InvalidInput(
                "bilateral_filter is only implemented for u8 and f32 images".to_string(),
            ))
        }
    };
    let cn = src.channels;
    if cn != 1 && cn != 3 {
        return Err(PureCvError::InvalidInput(format!(
            "bilateral_filter needs 1 or 3 channels, got {cn}"
        )));
    }
    // f32 is checked after the copy of a uniform image, as in OpenCV.
    if is_u8 {
        reject_borders("bilateral_filter", border_type, &[BorderTypes::Transparent])?;
    }

    let rows = src.rows;
    let cols = src.cols;
    let values: Vec<f32> = src.data.iter().map(|v| v.to_f32().unwrap_or(0.0)).collect();

    let sigma_color = if sigma_color <= 0.0 { 1.0 } else { sigma_color };
    let sigma_space = if sigma_space <= 0.0 { 1.0 } else { sigma_space };
    let color_coeff = -0.5 / (sigma_color * sigma_color);
    let space_coeff = -0.5 / (sigma_space * sigma_space);
    let radius = if d <= 0 {
        i32::saturate_from_f64(sigma_space * 1.5)
    } else {
        d / 2
    }
    .max(1);

    // f32: the exponential table over the value range, or a copy for a flat image.
    let mut exp_lut = Vec::new();
    let mut scale_index = 0.0f32;
    // The largest index whose interpolation stays inside the table (`idx + 1 <= bins + 1`).
    let mut max_idx = 0.0f32;
    if !is_u8 {
        let (min, max) = values.iter().fold((f64::MAX, f64::MIN), |(lo, hi), &v| {
            let v = v as f64;
            (if v < lo { v } else { lo }, if v > hi { v } else { hi })
        });
        if (min - max).abs() < f32::EPSILON as f64 {
            return Ok(src.clone());
        }
        reject_borders("bilateral_filter", border_type, &[BorderTypes::Transparent])?;
        let bins = (1usize << 12) * cn;
        let len = (max - min) as f32 * cn as f32;
        scale_index = bins as f32 / len;
        exp_lut = vec![0.0f32; bins + 2];
        max_idx = bins as f32;
        let mut last = 1.0f32;
        for (i, e) in exp_lut.iter_mut().enumerate() {
            if last > 0.0 {
                let val = (i as f32 / scale_index) as f64;
                *e = Float::exp(val * val * color_coeff) as f32;
                last = *e;
            }
        }
    }
    // u8: the colour weight of each L1 distance 0..=255*cn.
    let color_lut: Vec<f32> = if is_u8 {
        (0..256 * cn)
            .map(|i| Float::exp(((i * i) as f64) * color_coeff) as f32)
            .collect()
    } else {
        Vec::new()
    };

    // The circular window, row by row; f32 leaves the centre to the final division.
    let mut window: Vec<(i32, i32, f32)> = Vec::new();
    for i in -radius..=radius {
        for j in -radius..=radius {
            let r = Float::sqrt((i * i + j * j) as f64);
            if r > radius as f64 || (!is_u8 && i == 0 && j == 0) {
                continue;
            }
            window.push((i, j, Float::exp(r * r * space_coeff) as f32));
        }
    }

    // OpenCV filters a copy padded with copyMakeBorder (zeros for a constant border).
    let pad = radius as usize;
    let pcols = cols + 2 * pad;
    let prows = rows + 2 * pad;
    let mut padded = vec![0.0f32; prows * pcols * cn];
    for py in 0..prows {
        let sy = border_interpolate(py as i32 - radius, rows as i32, border_type);
        if sy < 0 {
            continue;
        }
        for px in 0..pcols {
            let sx = border_interpolate(px as i32 - radius, cols as i32, border_type);
            if sx < 0 {
                continue;
            }
            let s = (sy as usize * cols + sx as usize) * cn;
            let t = (py * pcols + px) * cn;
            padded[t..t + cn].copy_from_slice(&values[s..s + cn]);
        }
    }

    let mut dst = Matrix::<T>::new(rows, cols, cn);
    dst.data
        .par_chunks_mut(cols * cn)
        .enumerate()
        .for_each(|(y, row_data)| {
            let at = |dy: i32, x: usize, dx: i32| -> &[f32] {
                let py = (y as i32 + radius + dy) as usize;
                let px = (x as i32 + radius + dx) as usize;
                let o = (py * pcols + px) * cn;
                &padded[o..o + cn]
            };
            for (x, pixel) in row_data.chunks_exact_mut(cn).enumerate() {
                let center = at(0, x, 0);
                let mut sum = [0.0f32; 3];
                let mut wsum = 0.0f32;
                for &(dy, dx, sw) in &window {
                    let v = at(dy, x, dx);
                    if is_u8 {
                        let dist: usize = (0..cn)
                            .map(|c| (v[c] as i32 - center[c] as i32).unsigned_abs() as usize)
                            .sum();
                        let w = sw * color_lut[dist];
                        wsum += w;
                        for c in 0..cn {
                            sum[c] += v[c] * w;
                        }
                    } else {
                        if v.iter().any(|a| a.is_nan()) {
                            continue;
                        }
                        let center_nan = center.iter().any(|a| a.is_nan());
                        let mut dist = 0.0f32;
                        for c in 0..cn {
                            dist += (v[c] - center[c]).abs();
                        }
                        let mut alpha = dist * scale_index;
                        let idx = Float::floor(alpha);
                        alpha -= idx;
                        let color_w = if center_nan {
                            1.0
                        } else if idx <= max_idx {
                            // Inside the table: OpenCV's interpolation, unchanged.
                            let idx = idx as usize;
                            exp_lut[idx] + alpha * (exp_lut[idx + 1] - exp_lut[idx])
                        } else {
                            // Past the table (a constant border far from the image's range):
                            // OpenCV reads past its table there, so evaluate the Gaussian of
                            // the distance directly, in f64.
                            let dist: f64 = (0..cn)
                                .map(|c| Float::abs(v[c] as f64 - center[c] as f64))
                                .sum();
                            Float::exp(dist * dist * color_coeff) as f32
                        };
                        let w = sw * color_w;
                        wsum += w;
                        for c in 0..cn {
                            sum[c] += v[c] * w;
                        }
                    }
                }
                for (c, comp) in pixel.iter_mut().enumerate() {
                    let out = if is_u8 {
                        let q = if cn == 1 {
                            sum[0] / wsum
                        } else {
                            sum[c] * (1.0 / wsum)
                        };
                        round_half_even(q as f64) as f32
                    } else if center.iter().any(|a| a.is_nan()) {
                        if cn == 1 {
                            sum[0] / wsum
                        } else {
                            sum[c] * (1.0 / wsum)
                        }
                    } else if cn == 1 {
                        (sum[0] + center[0]) / (wsum + 1.0)
                    } else {
                        (sum[c] + center[c]) * (1.0 / (wsum + 1.0))
                    };
                    *comp = T::from_f32(out).unwrap_or_default();
                }
            }
        });

    Ok(dst)
}
