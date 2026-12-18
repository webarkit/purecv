/*
 *  pyramid.rs
 *  purecv
 *
 *  This file is part of purecv - OpenCV.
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

//! Gaussian image pyramid operations: [`pyr_down`], [`pyr_up`], [`build_pyramid`].
//!
//! These functions implement the classical Gaussian pyramid using the 5-tap
//! kernel `[1, 4, 6, 4, 1]` (sum = 16, outer product sum = 256), as OpenCV's
//! `pyrDown_` and `pyrUp_` do
//! ([`pyramids.cpp`](https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/pyramids.cpp#L883-L1156)).
//!
//! Supported element types are OpenCV's: `u8`, `u16`, `i16`, `f32` and `f64`. Integer
//! outputs are rounded to the nearest integer (ties towards positive infinity, as OpenCV's
//! `FixPtCast`); float outputs are not rounded.

use alloc::{format, string::ToString, vec, vec::Vec};
use core::ops::{Add, Mul};

use crate::core::error::{PureCvError, Result};
use crate::core::simd::SimdElement;
use crate::core::types::{BorderTypes, Size};
use crate::core::utils::border_interpolate;
use crate::core::Matrix;
use crate::imgproc::depth::{depth_of, Depth};
use num_traits::{FromPrimitive, ToPrimitive};

#[cfg(feature = "parallel")]
use rayon::prelude::*;

// ---------------------------------------------------------------------------
//  Shared helpers
// ---------------------------------------------------------------------------

/// The accumulator of one depth: `i32` for the integer depths (OpenCV's `FixPtCast`
/// work type), `f32` / `f64` for the float depths (`FltCast` sums in the element type).
trait Acc: Copy + Send + Sync + Add<Output = Self> + Mul<Output = Self> {
    const TWO: Self;
    const FOUR: Self;
    const SIX: Self;
    const SEVEN: Self;
    const EIGHT: Self;
}

macro_rules! impl_acc {
    ($($t:ty => $two:expr, $four:expr, $six:expr, $seven:expr, $eight:expr;)*) => {$(
        impl Acc for $t {
            const TWO: Self = $two;
            const FOUR: Self = $four;
            const SIX: Self = $six;
            const SEVEN: Self = $seven;
            const EIGHT: Self = $eight;
        }
    )*};
}

impl_acc! {
    i32 => 2, 4, 6, 7, 8;
    f32 => 2.0, 4.0, 6.0, 7.0, 8.0;
    f64 => 2.0, 4.0, 6.0, 7.0, 8.0;
}

/// OpenCV's `FixPtCast`
/// ([`pyramids.cpp` L53-L58](https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/pyramids.cpp#L53-L58)):
/// `sum / 2^shift` rounded to the nearest integer. The shift is arithmetic, so a tie goes up,
/// also for a negative sum (-36.5 gives -36).
fn round_shift(sum: i32, shift: u32) -> i32 {
    (sum + (1 << (shift - 1))) >> shift
}

/// The depths `pyrDown` / `pyrUp` dispatch on
/// ([`pyrDown` L1439-L1451](https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/pyramids.cpp#L1439-L1451),
/// [`pyrUp` L1542-L1554](https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/pyramids.cpp#L1542-L1554));
/// anything else is `StsUnsupportedFormat`.
fn pyramid_depth<T: 'static>(name: &str) -> Result<Depth> {
    match depth_of::<T>() {
        Some(d @ (Depth::U8 | Depth::U16 | Depth::I16 | Depth::F32 | Depth::F64)) => Ok(d),
        _ => Err(PureCvError::InvalidInput(format!(
            "{name}: supported element types are u8, u16, i16, f32 and f64"
        ))),
    }
}

/// `pyrDown` asserts `borderType != BORDER_CONSTANT`, and `borderInterpolate` rejects
/// everything but replicate, reflect, reflect-101 and wrap (`BORDER_TRANSPARENT` and
/// `BORDER_ISOLATED` included).
fn check_down_border(name: &str, border_type: BorderTypes) -> Result<()> {
    use BorderTypes::{Reflect, Reflect101, Replicate, Wrap};
    if matches!(border_type, Replicate | Reflect | Reflect101 | Wrap) {
        return Ok(());
    }
    Err(PureCvError::InvalidInput(format!(
        "{name}: border_type must be Replicate, Reflect, Reflect101 or Wrap, not {border_type:?}"
    )))
}

/// A non-empty source whose buffer holds `rows * cols * channels` elements and whose
/// dimensions fit OpenCV's `int`.
fn check_source<T>(name: &str, src: &Matrix<T>) -> Result<()> {
    if src.rows == 0 || src.cols == 0 || src.channels == 0 {
        return Err(PureCvError::InvalidInput(format!(
            "{name}: the source must not be empty"
        )));
    }
    let len = src
        .rows
        .checked_mul(src.cols)
        .and_then(|n| n.checked_mul(src.channels));
    if len != Some(src.data.len()) {
        return Err(PureCvError::InvalidInput(format!(
            "{name}: the source buffer does not hold rows * cols * channels elements"
        )));
    }
    check_int(name, src.cols, src.rows)
}

/// Both sides fit OpenCV's `int`.
fn check_int(name: &str, width: usize, height: usize) -> Result<()> {
    if i32::try_from(width).is_err() || i32::try_from(height).is_err() {
        return Err(PureCvError::InvalidInput(format!(
            "{name}: {width}x{height} does not fit an i32 size"
        )));
    }
    Ok(())
}

/// Runs `f(row_index, row)` over the rows of `buf`, in parallel when `parallel` is on.
fn for_each_row<W: Send>(buf: &mut [W], row_len: usize, f: impl Fn(usize, &mut [W]) + Sync + Send) {
    #[cfg(feature = "parallel")]
    buf.par_chunks_mut(row_len)
        .enumerate()
        .for_each(|(i, row)| f(i, row));
    #[cfg(not(feature = "parallel"))]
    buf.chunks_mut(row_len)
        .enumerate()
        .for_each(|(i, row)| f(i, row));
}

// ---------------------------------------------------------------------------
//  pyr_down
// ---------------------------------------------------------------------------

/// Blurs an image and downsamples it (Gaussian pyramid downscale), as OpenCV's `pyrDown`.
///
/// The function convolves the source with the separable 5-tap kernel `[1, 4, 6, 4, 1]`
/// and keeps every other row and column.
///
/// # Arguments
/// * `src`         - Input image: `u8`, `u16`, `i16`, `f32` or `f64`, any channel count.
/// * `dst_size`    - Size of the output image. `None` defaults to
///   `((src.cols + 1) / 2, (src.rows + 1) / 2)`. An explicit size must satisfy
///   `|dst_size.width * 2 - src.cols| <= 2` and `|dst_size.height * 2 - src.rows| <= 2`;
///   OpenCV's border tables then decide the extra right columns, so they match `cv::pyrDown`.
/// * `border_type` - Border interpolation: `Replicate`, `Reflect`, `Reflect101` or `Wrap`.
///
/// Integer outputs are rounded to the nearest integer, ties up (-36.5 gives -36); `f32` and `f64` are not rounded.
///
/// # Errors
/// Returns [`PureCvError::InvalidInput`] for an empty source (`pyrDown_` asserts a non-empty
/// size), a `dst_size` outside the rule above, `Constant`, `Transparent` and `Isolated`
/// borders, and element types OpenCV's `pyrDown` does not support (`i8`, `i32`, `u32`, `i64`,
/// `u64`). A `dst_size` with a zero side is also rejected; this is a purecv restriction
/// (OpenCV treats an empty size as the default), pass `None` for the default size.
pub fn pyr_down<T>(
    src: &Matrix<T>,
    dst_size: Option<Size<usize>>,
    border_type: BorderTypes,
) -> Result<Matrix<T>>
where
    T: Default + Clone + Copy + Send + Sync + ToPrimitive + FromPrimitive + SimdElement + 'static,
{
    // https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/pyramids.cpp#L1411-L1454
    check_down_border("pyr_down", border_type)?;
    let depth = pyramid_depth::<T>("pyr_down")?;
    check_source("pyr_down", src)?;
    let dsz = dst_size.unwrap_or(Size::new(src.cols.div_ceil(2), src.rows.div_ceil(2)));
    // https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/pyramids.cpp#L895-L897
    let fits = |d: usize, s: usize| d > 0 && (d as u128 * 2).abs_diff(s as u128) <= 2;
    if !fits(dsz.width, src.cols) || !fits(dsz.height, src.rows) {
        return Err(PureCvError::InvalidInput(format!(
            "pyr_down: dst_size {}x{} must be within 2 of half of {}x{} in each direction",
            dsz.width, dsz.height, src.cols, src.rows
        )));
    }
    Ok(match depth {
        Depth::F32 => down_kernel(
            src,
            dsz,
            border_type,
            |v: T| v.to_f32().unwrap_or(0.0),
            |s: f32| T::from_f32(s * (1.0 / 256.0)).unwrap_or_default(),
        ),
        Depth::F64 => down_kernel(
            src,
            dsz,
            border_type,
            |v: T| v.to_f64().unwrap_or(0.0),
            |s: f64| T::from_f64(s * (1.0 / 256.0)).unwrap_or_default(),
        ),
        _ => down_kernel(
            src,
            dsz,
            border_type,
            |v: T| v.to_i32().unwrap_or(0),
            // Unreachable fallback: the output is a normalised weighted average of in-range
            // values, so it always fits `T`.
            |s: i32| T::from_i32(round_shift(s, 8)).unwrap_or_default(),
        ),
    })
}

/// `pyrDown_` and `PyrDownInvoker`
/// ([`pyramids.cpp` L883-L1038](https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/pyramids.cpp#L883-L1038)),
/// with every sum grouped as OpenCV's scalar code groups it.
fn down_kernel<T, W>(
    src: &Matrix<T>,
    dsz: Size<usize>,
    border_type: BorderTypes,
    load: impl Fn(T) -> W + Sync + Send,
    cast: impl Fn(W) -> T + Sync + Send,
) -> Matrix<T>
where
    T: Copy + Default + Send + Sync,
    W: Acc + Default,
{
    let cn = src.channels;
    let (sw, sh) = (src.cols, src.rows);
    let (dw, dh) = (dsz.width, dsz.height);
    let row_len = dw * cn;

    // Column taps, in source pixels. Column 0 uses `tabL`; columns below `width0` read the
    // source directly; the remaining right columns use `tabR`, which is indexed per element
    // (`x_++`): the k-th of them is centred on `2 * width0 + k`, not on `2 * dx`.
    let width0 = ((sw as i64 - 3) / 2 + 1).min(dw as i64);
    let right_start = width0.max(1);
    let taps: Vec<[usize; 5]> = (0..dw as i64)
        .map(|dx| {
            let centre = if dx < right_start {
                2 * dx
            } else {
                2 * width0 + (dx - right_start)
            };
            core::array::from_fn(|k| {
                border_interpolate((centre + k as i64 - 2) as i32, sw as i32, border_type).max(0)
                    as usize
            })
        })
        .collect();

    // Horizontal pass over every source row.
    let mut tmp = vec![W::default(); sh * row_len];
    for_each_row(&mut tmp, row_len, |y, out| {
        let s = &src.data[y * sw * cn..(y + 1) * sw * cn];
        for (dx, t) in taps.iter().enumerate() {
            for c in 0..cn {
                let at = |i: usize| load(s[t[i] * cn + c]);
                out[dx * cn + c] = at(2) * W::SIX + (at(1) + at(3)) * W::FOUR + at(0) + at(4);
            }
        }
    });

    // Vertical pass: plain `borderInterpolate` on the rows.
    let mut dst = Matrix::<T>::new(dh, dw, cn);
    for_each_row(&mut dst.data, row_len, |dy, out| {
        let row = |k: i64| {
            let r = border_interpolate((2 * dy as i64 + k - 2) as i32, sh as i32, border_type)
                .max(0) as usize;
            &tmp[r * row_len..(r + 1) * row_len]
        };
        let (r0, r1, r2, r3, r4) = (row(0), row(1), row(2), row(3), row(4));
        let rows = r0.iter().zip(r1).zip(r2).zip(r3).zip(r4);
        for (o, ((((&v0, &v1), &v2), &v3), &v4)) in out.iter_mut().zip(rows) {
            *o = cast(v2 * W::SIX + (v1 + v3) * W::FOUR + v0 + v4);
        }
    });
    dst
}

// ---------------------------------------------------------------------------
//  pyr_up
// ---------------------------------------------------------------------------

/// Upsamples an image and then blurs it (Gaussian pyramid upscale), as OpenCV's `pyrUp`.
///
/// The function upsamples the source by inserting zeros and convolves the result with the
/// 5-tap kernel `[1, 4, 6, 4, 1]` scaled by 4. The last source row and column follow
/// OpenCV's own edge rule (`src[n-2] + 7*src[n-1]`, then `8*src[n-1]`).
///
/// # Arguments
/// * `src`         - Input image: `u8`, `u16`, `i16`, `f32` or `f64`, any channel count.
/// * `dst_size`    - Size of the output image. `None` defaults to
///   `(src.cols * 2, src.rows * 2)`. An explicit size must satisfy
///   `|dst_size.width - src.cols * 2| == dst_size.width % 2` (and the same for the height):
///   one less crops the last column (row), one more repeats it as OpenCV does.
/// * `border_type` - Must be `Reflect101`, OpenCV's `BORDER_DEFAULT`, the only border
///   `pyrUp` supports.
///
/// Integer outputs are rounded to the nearest integer, ties up (-36.5 gives -36); `f32` and `f64` are not rounded.
///
/// # Errors
/// Returns [`PureCvError::InvalidInput`] for a `dst_size` outside the rule above, any border
/// other than `Reflect101`, and element types OpenCV's `pyrUp` does not support (`i8`, `i32`,
/// `u32`, `i64`, `u64`). An empty source is rejected too; this is a purecv restriction, not
/// OpenCV parity (`pyrUp` has no such assertion and returns an empty image).
pub fn pyr_up<T>(
    src: &Matrix<T>,
    dst_size: Option<Size<usize>>,
    border_type: BorderTypes,
) -> Result<Matrix<T>>
where
    T: Default + Clone + Copy + Send + Sync + ToPrimitive + FromPrimitive + SimdElement + 'static,
{
    // https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/pyramids.cpp#L1518-L1557
    if border_type != BorderTypes::Reflect101 {
        return Err(PureCvError::InvalidInput(format!(
            "pyr_up: only the default border (Reflect101) is supported, got {border_type:?}"
        )));
    }
    let depth = pyramid_depth::<T>("pyr_up")?;
    check_source("pyr_up", src)?;
    let dsz = dst_size.unwrap_or(Size::new(src.cols * 2, src.rows * 2));
    // https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/pyramids.cpp#L1060-L1061
    let fits = |d: usize, s: usize| (d as u128).abs_diff(s as u128 * 2) == (d % 2) as u128;
    if !fits(dsz.width, src.cols) || !fits(dsz.height, src.rows) {
        return Err(PureCvError::InvalidInput(format!(
            "pyr_up: dst_size {}x{} must be twice {}x{}, or one more or less when odd",
            dsz.width, dsz.height, src.cols, src.rows
        )));
    }
    check_int("pyr_up", dsz.width, dsz.height)?;
    Ok(match depth {
        Depth::F32 => up_kernel(
            src,
            dsz,
            |v: T| v.to_f32().unwrap_or(0.0),
            |s: f32| T::from_f32(s * (1.0 / 64.0)).unwrap_or_default(),
        ),
        Depth::F64 => up_kernel(
            src,
            dsz,
            |v: T| v.to_f64().unwrap_or(0.0),
            |s: f64| T::from_f64(s * (1.0 / 64.0)).unwrap_or_default(),
        ),
        _ => up_kernel(
            src,
            dsz,
            |v: T| v.to_i32().unwrap_or(0),
            // Unreachable fallback: the output is a normalised weighted average of in-range
            // values, so it always fits `T`.
            |s: i32| T::from_i32(round_shift(s, 6)).unwrap_or_default(),
        ),
    })
}

/// `pyrUp_`
/// ([`pyramids.cpp` L1042-L1156](https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/pyramids.cpp#L1042-L1156)),
/// with every sum grouped as OpenCV's scalar code groups it.
fn up_kernel<T, W>(
    src: &Matrix<T>,
    dsz: Size<usize>,
    load: impl Fn(T) -> W + Sync + Send,
    cast: impl Fn(W) -> T + Sync + Send,
) -> Matrix<T>
where
    T: Copy + Default + Send + Sync,
    W: Acc + Default,
{
    let cn = src.channels;
    let (sw, sh) = (src.cols, src.rows);
    let (dw, dh) = (dsz.width, dsz.height);
    // The horizontal buffer holds `2 * sw` columns, or `dw` when the width is odd and larger.
    let buf_len = dw.max(2 * sw) * cn;

    let mut tmp = vec![W::default(); sh * buf_len];
    for_each_row(&mut tmp, buf_len, |y, out| {
        let s = |x: usize, c: usize| load(src.data[(y * sw + x) * cn + c]);
        for c in 0..cn {
            if sw == 1 {
                // OpenCV fills columns 0 and 1 with `8 * src`; for `dw == 3` it leaves column
                // 2 uninitialised, which is filled here with the same value.
                let v = s(0, c) * W::EIGHT;
                for p in 0..buf_len / cn {
                    out[p * cn + c] = v;
                }
                continue;
            }
            out[c] = s(0, c) * W::SIX + s(1, c) * W::TWO;
            out[cn + c] = (s(0, c) + s(1, c)) * W::FOUR;
            let l = sw - 1;
            out[2 * l * cn + c] = s(l - 1, c) + s(l, c) * W::SEVEN;
            out[(2 * l + 1) * cn + c] = s(l, c) * W::EIGHT;
            if dw > 2 * sw {
                out[(dw - 1) * cn + c] = out[(2 * l + 1) * cn + c];
            }
            for x in 1..l {
                out[2 * x * cn + c] = s(x - 1, c) + s(x, c) * W::SIX + s(x + 1, c);
                out[(2 * x + 1) * cn + c] = (s(x, c) + s(x + 1, c)) * W::FOUR;
            }
        }
    });

    // Source rows of the ring buffer: `borderInterpolate(sy*2, ssize.height*2,
    // BORDER_REFLECT_101)/2`, i.e. row 1 above the top (row 0 for a single row) and the
    // last row below the bottom.
    let src_row = |sy: i64| -> usize {
        if sy < 0 {
            1.min(sh - 1)
        } else if sy as usize >= sh {
            sh - 1
        } else {
            sy as usize
        }
    };
    let row_len = dw * cn;
    let mut dst = Matrix::<T>::new(dh, dw, cn);
    for_each_row(&mut dst.data, row_len, |r, out| {
        // Even rows are `row0 + 6*row1 + row2`, odd rows `4*(row1 + row2)`; an odd extra
        // last row (`dh == 2 * sh + 1`) repeats row `2 * sh - 2`.
        let (y, odd) = if r == 2 * sh {
            (sh - 1, false)
        } else {
            (r / 2, r % 2 == 1)
        };
        let row = |sy: i64| {
            let i = src_row(sy);
            &tmp[i * buf_len..i * buf_len + row_len]
        };
        let (r0, r1, r2) = (row(y as i64 - 1), row(y as i64), row(y as i64 + 1));
        if odd {
            for x in 0..row_len {
                out[x] = cast((r1[x] + r2[x]) * W::FOUR);
            }
        } else {
            for x in 0..row_len {
                out[x] = cast(r0[x] + r1[x] * W::SIX + r2[x]);
            }
        }
    });
    dst
}

// ---------------------------------------------------------------------------
//  build_pyramid
// ---------------------------------------------------------------------------

/// Constructs a Gaussian pyramid for an image, as OpenCV's `buildPyramid`.
///
/// The function builds `max_level + 1` levels of the Gaussian pyramid.
/// Level 0 is the original image, and each subsequent level is the
/// result of [`pyr_down`] applied to the previous level.
///
/// # Arguments
/// * `src`         - Source image (becomes level 0).
/// * `max_level`   - 0-based index of the last (smallest) pyramid level
///   to build. The returned vector has `max_level + 1`
///   elements.
/// * `border_type` - Border interpolation method, as for [`pyr_down`].
///
/// # Errors
/// Returns [`PureCvError::InvalidInput`] for a `Constant` border, even when `max_level` is 0
/// (OpenCV asserts it first), and for whatever [`pyr_down`] rejects when `max_level > 0`.
///
/// # Example
/// ```
/// use purecv::core::Matrix;
/// use purecv::core::types::BorderTypes;
/// use purecv::imgproc::pyramid::build_pyramid;
///
/// let src = Matrix::<u8>::new(64, 64, 1);
/// let pyramid = build_pyramid(&src, 3, BorderTypes::Reflect101).unwrap();
/// assert_eq!(pyramid.len(), 4); // levels 0..3
/// assert_eq!(pyramid[0].rows, 64);
/// assert_eq!(pyramid[1].rows, 32);
/// assert_eq!(pyramid[2].rows, 16);
/// assert_eq!(pyramid[3].rows, 8);
/// ```
pub fn build_pyramid<T>(
    src: &Matrix<T>,
    max_level: usize,
    border_type: BorderTypes,
) -> Result<Vec<Matrix<T>>>
where
    T: Default + Clone + Copy + Send + Sync + ToPrimitive + FromPrimitive + SimdElement + 'static,
{
    // https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/pyramids.cpp#L1675-L1702
    if border_type == BorderTypes::Constant {
        return Err(PureCvError::InvalidInput(
            "build_pyramid: the Constant border is not supported".to_string(),
        ));
    }
    let mut pyramid = Vec::with_capacity(max_level + 1);
    pyramid.push(src.clone());

    for i in 0..max_level {
        let prev = &pyramid[i];
        let next = pyr_down(prev, None, border_type)?;
        pyramid.push(next);
    }

    Ok(pyramid)
}
