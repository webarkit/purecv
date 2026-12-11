/*
 *  threshold.rs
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

use alloc::string::ToString;
use alloc::vec;
use core::any::TypeId;

use crate::core::error::{PureCvError, Result};
use crate::core::saturate::SaturateCast;
use crate::core::simd::SimdElement;
use crate::core::Matrix;
use num_traits::{Float, FromPrimitive, NumCast, ToPrimitive};

#[cfg(feature = "parallel")]
use rayon::prelude::*;

/// Thresholding types.
#[derive(Debug, Clone, Copy, PartialEq)]
#[allow(non_camel_case_types)]
pub enum ThresholdTypes {
    /// \f[dst(x,y) = \fork{maxval}{if dst(x,y) > thresh}{0}{otherwise}\f]
    THRESH_BINARY = 0,
    /// \f[dst(x,y) = \fork{0}{if dst(x,y) > thresh}{maxval}{otherwise}\f]
    THRESH_BINARY_INV = 1,
    /// \f[dst(x,y) = \fork{threshold}{if dst(x,y) > thresh}{src(x,y)}{otherwise}\f]
    THRESH_TRUNC = 2,
    /// \f[dst(x,y) = \fork{src(x,y)}{if dst(x,y) > thresh}{0}{otherwise}\f]
    THRESH_TOZERO = 3,
    /// \f[dst(x,y) = \fork{0}{if dst(x,y) > thresh}{src(x,y)}{otherwise}\f]
    THRESH_TOZERO_INV = 4,
    /// Flag to use Otsu algorithm to choose the optimal threshold value.
    ///
    /// A Rust enum cannot hold `THRESH_BINARY | THRESH_OTSU`: [`threshold`] rejects this
    /// value; use [`threshold_with`] and [`AutoThreshold::Otsu`].
    THRESH_OTSU = 8,
    /// Flag to use Triangle algorithm to choose the optimal threshold value.
    ///
    /// [`threshold`] rejects this value; use [`threshold_with`] and
    /// [`AutoThreshold::Triangle`].
    THRESH_TRIANGLE = 16,
}

/// How [`threshold_with`] chooses the threshold: OpenCV's `THRESH_OTSU` and
/// `THRESH_TRIANGLE` flags, kept apart from [`ThresholdTypes`] so that they can be combined
/// with any of the five threshold types.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AutoThreshold {
    /// Use the `thresh` argument.
    #[default]
    None,
    /// Otsu's method (`THRESH_OTSU`): single-channel `u8` or `u16` images.
    Otsu,
    /// The triangle method (`THRESH_TRIANGLE`): single-channel `u8` images.
    Triangle,
}

/// The element depths OpenCV accepts in `threshold`, `median_blur` and `bilateral_filter`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Depth {
    U8,
    I16,
    U16,
    F32,
    F64,
}

pub(crate) fn depth_of<T: 'static>() -> Option<Depth> {
    let id = TypeId::of::<T>();
    if id == TypeId::of::<u8>() {
        Some(Depth::U8)
    } else if id == TypeId::of::<i16>() {
        Some(Depth::I16)
    } else if id == TypeId::of::<u16>() {
        Some(Depth::U16)
    } else if id == TypeId::of::<f32>() {
        Some(Depth::F32)
    } else if id == TypeId::of::<f64>() {
        Some(Depth::F64)
    } else {
        None
    }
}

/// Applies a fixed-level threshold to each array element.
///
/// The function applies fixed-level thresholding to a multiple-channel array.
/// The function is typically used to get a bi-level (binary) image out of a
/// grayscale image or for removing a noise, that is, filtering out pixels
/// with too small or too large values. There are several types of thresholding
/// the function supports. They are determined by type parameter.
///
/// * `src` - Input matrix: `u8`, `i16`, `u16`, `f32` or `f64`, as in OpenCV.
/// * `thresh` - Threshold value. On integer types it is floored (`cvFloor`).
/// * `maxval` - Maximum value to use with the `BINARY` and `BINARY_INV` thresholding types.
///   On integer types it is rounded half to even and saturated (`saturate_cast(cvRound)`).
/// * `threshold_type` - Thresholding type.
///
/// Returns the threshold used (floored on integer types) and the result.
///
/// For Otsu's or the triangle method, use [`threshold_with`].
///
/// # Errors
/// Returns [`PureCvError::InvalidInput`] for `THRESH_OTSU` / `THRESH_TRIANGLE` (see
/// [`threshold_with`]) and for element types OpenCV rejects (`i8`, `i32`, ...).
///
/// # Performance
///
/// For `u8` matrices with the `simd` feature enabled, uses a SIMD-accelerated
/// kernel for binary thresholding. Combined with `parallel`, achieves ~2.1x
/// speedup on 1024x1024 images.
pub fn threshold<T>(
    src: &Matrix<T>,
    thresh: f64,
    maxval: f64,
    threshold_type: ThresholdTypes,
) -> Result<(f64, Matrix<T>)>
where
    T: Default
        + Clone
        + Copy
        + PartialOrd
        + ToPrimitive
        + FromPrimitive
        + NumCast
        + Send
        + Sync
        + SimdElement,
{
    match threshold_type {
        ThresholdTypes::THRESH_OTSU | ThresholdTypes::THRESH_TRIANGLE => {
            Err(PureCvError::InvalidInput(
                "threshold: THRESH_OTSU and THRESH_TRIANGLE are flags; use threshold_with \
                 with AutoThreshold::Otsu or AutoThreshold::Triangle"
                    .to_string(),
            ))
        }
        _ => threshold_with(src, thresh, maxval, threshold_type, AutoThreshold::None),
    }
}

/// [`threshold`] with an automatic threshold, as OpenCV's `threshold` with the
/// `THRESH_OTSU` or `THRESH_TRIANGLE` flag added to `threshold_type`.
///
/// With [`AutoThreshold::Otsu`] or [`AutoThreshold::Triangle`] the `thresh` argument is
/// ignored and the computed threshold is used and returned.
///
/// # Errors
/// Returns [`PureCvError::InvalidInput`] when `threshold_type` is not one of the five
/// threshold types, for element types OpenCV rejects, and when the automatic method does
/// not support the image (Otsu: single-channel `u8` or `u16`; triangle: single-channel `u8`).
///
/// # Example
/// ```
/// use purecv::core::Matrix;
/// use purecv::imgproc::{threshold_with, AutoThreshold, ThresholdTypes};
///
/// let src = Matrix::from_vec(1, 6, 1, vec![10_u8, 12, 11, 200, 210, 205]);
/// let (t, dst) =
///     threshold_with(&src, 0.0, 255.0, ThresholdTypes::THRESH_BINARY, AutoThreshold::Otsu)
///         .unwrap();
/// assert_eq!(t, 12.0);
/// assert_eq!(dst.data, vec![0, 0, 0, 255, 255, 255]);
/// ```
pub fn threshold_with<T>(
    src: &Matrix<T>,
    thresh: f64,
    maxval: f64,
    threshold_type: ThresholdTypes,
    auto: AutoThreshold,
) -> Result<(f64, Matrix<T>)>
where
    T: Default
        + Clone
        + Copy
        + PartialOrd
        + ToPrimitive
        + FromPrimitive
        + NumCast
        + Send
        + Sync
        + SimdElement,
{
    let type_val = threshold_type as i32;
    if !(0..=4).contains(&type_val) {
        return Err(PureCvError::InvalidInput(
            "threshold_with: threshold_type must be BINARY, BINARY_INV, TRUNC, TOZERO or \
             TOZERO_INV; pass the automatic method as AutoThreshold"
                .to_string(),
        ));
    }
    let depth = depth_of::<T>().ok_or_else(|| {
        PureCvError::InvalidInput(
            "threshold: supported element types are u8, i16, u16, f32 and f64".to_string(),
        )
    })?;

    // https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/thresh.cpp#L1551-L1569
    let mut thresh = thresh;
    match auto {
        AutoThreshold::None => {}
        AutoThreshold::Otsu => {
            if src.channels != 1 || !matches!(depth, Depth::U8 | Depth::U16) {
                return Err(PureCvError::InvalidInput(
                    "threshold: Otsu needs a single-channel u8 or u16 image".to_string(),
                ));
            }
            let n = if depth == Depth::U8 { 256 } else { 65536 };
            thresh = otsu_threshold(&src.data, n);
        }
        AutoThreshold::Triangle => {
            if src.channels != 1 || depth != Depth::U8 {
                return Err(PureCvError::InvalidInput(
                    "threshold: the triangle method needs a single-channel u8 image".to_string(),
                ));
            }
            thresh = triangle_threshold(&src.data);
        }
    }

    let mut maxval = maxval;
    let integer_range = match depth {
        Depth::U8 => Some((0, u8::MAX as i32)),
        Depth::I16 => Some((i16::MIN as i32, i16::MAX as i32)),
        Depth::U16 => Some((0, u16::MAX as i32)),
        Depth::F32 | Depth::F64 => None,
    };
    // Integer depths: https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/thresh.cpp#L1571-L1652
    if let Some((lo, hi)) = integer_range {
        // cvFloor / cvRound to int; `as` saturates at the i32 bounds.
        let ithresh = Float::floor(thresh) as i32;
        thresh = ithresh as f64;
        let mut imaxval = i32::saturate_from_f64(maxval);
        if type_val == ThresholdTypes::THRESH_TRUNC as i32 {
            imaxval = ithresh;
        }
        let imaxval = imaxval.clamp(lo, hi);

        if ithresh < lo || ithresh >= hi {
            let binary = ThresholdTypes::THRESH_BINARY as i32;
            let binary_inv = ThresholdTypes::THRESH_BINARY_INV as i32;
            let trunc = ThresholdTypes::THRESH_TRUNC as i32;
            let tozero = ThresholdTypes::THRESH_TOZERO as i32;
            let tozero_inv = ThresholdTypes::THRESH_TOZERO_INV as i32;
            let fills = type_val == binary
                || type_val == binary_inv
                || ((type_val == trunc || type_val == tozero_inv) && ithresh < lo)
                || (type_val == tozero && ithresh >= hi);
            let dst = if fills {
                let v = if type_val == binary {
                    if ithresh >= hi {
                        0
                    } else {
                        imaxval
                    }
                } else if type_val == binary_inv {
                    if ithresh >= hi {
                        imaxval
                    } else {
                        0
                    }
                } else {
                    0
                };
                let v = T::from_i32(v).unwrap_or_default();
                Matrix::from_vec(src.rows, src.cols, src.channels, vec![v; src.data.len()])
            } else {
                src.clone()
            };
            return Ok((thresh, dst));
        }
        maxval = imaxval as f64;
    }

    let dst = apply_threshold(src, thresh, maxval, type_val);
    Ok((thresh, dst))
}

/// The five threshold types with `thresh` and `maxval` already adjusted to the depth (on
/// integer depths both are integers inside the type's range, so the u8 SIMD kernel's own
/// clamping does not change them).
fn apply_threshold<T>(src: &Matrix<T>, thresh: f64, maxval: f64, type_val: i32) -> Matrix<T>
where
    T: Default + Clone + Copy + ToPrimitive + FromPrimitive + Send + Sync + SimdElement,
{
    let rows = src.rows;
    let cols = src.cols;
    let channels = src.channels;
    let mut dst = Matrix::<T>::new(rows, cols, channels);

    // SIMD fast path: process entire buffer when the type supports it.
    #[cfg(feature = "simd")]
    {
        if T::has_simd() {
            #[cfg(feature = "parallel")]
            {
                let row_len = cols * channels;
                if row_len > 0 {
                    dst.data
                        .par_chunks_exact_mut(row_len)
                        .zip(src.data.par_chunks_exact(row_len))
                        .for_each(|(dst_row, src_row)| {
                            T::simd_threshold(dst_row, src_row, thresh, maxval, type_val as u8);
                        });
                }
            }
            #[cfg(not(feature = "parallel"))]
            {
                T::simd_threshold(&mut dst.data, &src.data, thresh, maxval, type_val as u8);
            }
            return dst;
        }
    }

    let apply = |v: &T| -> T {
        let x = v.to_f64().unwrap_or(0.0);
        let r = match type_val {
            0 => {
                if x > thresh {
                    maxval
                } else {
                    0.0
                }
            }
            1 => {
                if x > thresh {
                    0.0
                } else {
                    maxval
                }
            }
            2 => {
                if x > thresh {
                    thresh
                } else {
                    x
                }
            }
            3 => {
                if x > thresh {
                    x
                } else {
                    0.0
                }
            }
            _ => {
                if x > thresh {
                    0.0
                } else {
                    x
                }
            }
        };
        // Integer depths only produce integers inside the type's range here.
        T::from_f64(r).unwrap_or_default()
    };

    #[cfg(feature = "parallel")]
    dst.data
        .par_iter_mut()
        .zip(src.data.par_iter())
        .for_each(|(d, s)| *d = apply(s));
    #[cfg(not(feature = "parallel"))]
    for (d, s) in dst.data.iter_mut().zip(src.data.iter()) {
        *d = apply(s);
    }
    dst
}

/// `getThreshVal_Otsu` over `n` histogram bins (256 for `u8`, 65536 for `u16`).
/// <https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/thresh.cpp#L1126-L1193>
fn otsu_threshold<T: ToPrimitive>(data: &[T], n: usize) -> f64 {
    let mut h = vec![0_i64; n];
    for v in data {
        h[v.to_usize().unwrap_or(0).min(n - 1)] += 1;
    }
    let scale = 1.0 / data.len() as f64;
    let mut mu = 0.0_f64;
    for (i, &c) in h.iter().enumerate() {
        mu += i as f64 * c as f64;
    }
    mu *= scale;

    let eps = f32::EPSILON as f64;
    let (mut mu1, mut q1) = (0.0_f64, 0.0_f64);
    let (mut max_sigma, mut max_val) = (0.0_f64, 0.0_f64);
    for (i, &c) in h.iter().enumerate() {
        let p_i = c as f64 * scale;
        mu1 *= q1;
        q1 += p_i;
        let q2 = 1.0 - q1;
        if q1.min(q2) < eps || q1.max(q2) > 1.0 - eps {
            continue;
        }
        mu1 = (mu1 + i as f64 * p_i) / q1;
        let mu2 = (mu - q1 * mu1) / q2;
        let sigma = q1 * q2 * (mu1 - mu2) * (mu1 - mu2);
        if sigma > max_sigma {
            max_sigma = sigma;
            max_val = i as f64;
        }
    }
    max_val
}

/// `getThreshVal_Triangle_8u`.
/// <https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/thresh.cpp#L1229-L1341>
fn triangle_threshold<T: ToPrimitive>(data: &[T]) -> f64 {
    const N: usize = 256;
    let mut h = [0_i64; N];
    for v in data {
        h[v.to_usize().unwrap_or(0).min(N - 1)] += 1;
    }

    let mut left_bound = h.iter().position(|&c| c > 0).unwrap_or(0);
    left_bound = left_bound.saturating_sub(1);
    let mut right_bound = (1..N).rev().find(|&i| h[i] > 0).unwrap_or(0);
    if right_bound < N - 1 {
        right_bound += 1;
    }
    let (mut max_ind, mut max) = (0_usize, 0_i64);
    for (i, &c) in h.iter().enumerate() {
        if c > max {
            max = c;
            max_ind = i;
        }
    }

    let mut flipped = false;
    if (max_ind as i64 - left_bound as i64) < (right_bound as i64 - max_ind as i64) {
        flipped = true;
        h.reverse();
        left_bound = N - 1 - right_bound;
        max_ind = N - 1 - max_ind;
    }

    let mut thresh = left_bound as f64;
    let a = max as f64;
    let b = left_bound as f64 - max_ind as f64;
    let mut dist = 0.0_f64;
    for (i, &c) in h.iter().enumerate().take(max_ind + 1).skip(left_bound + 1) {
        let tempdist = a * i as f64 + b * c as f64;
        if tempdist > dist {
            dist = tempdist;
            thresh = i as f64;
        }
    }
    thresh -= 1.0;
    if flipped {
        thresh = (N - 1) as f64 - thresh;
    }
    thresh
}
