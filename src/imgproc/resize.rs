/*
 *  resize.rs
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

//! Image resizing operations: [`resize`] and [`resize_with`], ports of OpenCV's `cv::resize`.

use alloc::{
    format,
    string::{String, ToString},
    vec,
    vec::Vec,
};
use core::ops::{Add, Mul};
#[allow(unused_imports)]
use num_traits::Float;

use crate::core::error::{PureCvError, Result};
use crate::core::saturate::{round_half_even, SaturateCast};
use crate::core::types::Size;
use crate::core::Matrix;
use crate::imgproc::depth::{depth_of, Depth};
use crate::imgproc::geometric::InterpolationFlags;
use num_traits::{FromPrimitive, ToPrimitive};

#[cfg(feature = "parallel")]
use rayon::prelude::*;

/// `INTER_RESIZE_COEF_SCALE`: the 8U INTER_LINEAR coefficients are 11-bit fixed point
/// ([`resize.cpp` L905-L906](https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/resize.cpp#L905-L906)).
const COEF_SCALE: f32 = 2048.0;

/// Resizes an image with bilinear interpolation (OpenCV's `cv::resize` with `INTER_LINEAR`).
///
/// Same as [`resize_with`]`(src, dst_size, 0.0, 0.0, InterpolationFlags::Linear)`: `u8` uses
/// OpenCV's 11-bit fixed-point coefficients, `u16` and `i16` blend in `f32` and round half to
/// even, `f32` and `f64` are not rounded, and an exact 2x downscale averages each 2x2 block as
/// OpenCV does (it switches to `INTER_AREA`), with that path's own rounding (see
/// [`resize_with`]).
///
/// # Arguments
/// * `src`      - Input image: `u8`, `u16`, `i16`, `f32` or `f64`, any channel count.
/// * `dst_size` - Size of the output image.
///
/// # Errors
/// Returns [`PureCvError::InvalidInput`] for an empty source, a `dst_size` with a zero side
/// (OpenCV then needs a positive scale factor; use [`resize_with`]), `u32`, `i64` and `u64`
/// (no OpenCV depth), and `i8` and `i32`, which OpenCV's `INTER_LINEAR` does not support, except
/// when `dst_size` equals the source size (a copy, as in OpenCV).
///
/// # Example
/// ```
/// use purecv::core::{types::Size, Matrix};
/// use purecv::imgproc::resize;
///
/// let src = Matrix::<u8>::from_vec(2, 2, 1, vec![10, 30, 50, 70]);
/// let dst = resize(&src, Size::new(4, 4)).unwrap();
/// assert_eq!((dst.rows, dst.cols), (4, 4));
/// assert_eq!(*dst.at(0, 0, 0).unwrap(), 10);
/// ```
pub fn resize<T>(src: &Matrix<T>, dst_size: Size<usize>) -> Result<Matrix<T>>
where
    T: Default + Clone + Copy + Send + Sync + ToPrimitive + FromPrimitive + 'static,
{
    resize_with(src, dst_size, 0.0, 0.0, InterpolationFlags::Linear)
}

/// Resizes an image, as OpenCV's `cv::resize(src, dst, dsize, fx, fy, interpolation)`
/// ([`resize` L4145-L4190](https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/resize.cpp#L4145-L4190)).
///
/// # Arguments
/// * `src`           - Input image, any channel count.
/// * `dsize`         - Size of the output image. If either side is 0, the size is computed
///   from the scale factors as `(round(src.cols * fx), round(src.rows * fy))`, rounding half
///   to even.
/// * `fx`, `fy`      - Scale factors along x and y. They are only used when `dsize` has a zero
///   side; the sampling then uses `1 / fx` and `1 / fy` themselves, not the ratio of the
///   rounded sizes. Otherwise they are ignored and the scales are `dsize / src size`.
/// * `interpolation` - [`InterpolationFlags::Linear`], [`InterpolationFlags::Nearest`],
///   [`InterpolationFlags::NearestExact`], [`InterpolationFlags::Area`],
///   [`InterpolationFlags::Cubic`] or [`InterpolationFlags::Lanczos4`].
///
/// When the output has the size of the source, the result is a copy for every mode.
///
/// `Linear` follows `hal::resize`: `u8` blends with 11-bit fixed-point coefficients, `u16` and
/// `i16` blend in `f32` and round half to even, `f32` blends in `f32`, `f64` in `f64` with `f32`
/// coefficients; float outputs are not rounded. A scale of exactly 2 in both directions
/// averages 2x2 blocks (`INTER_AREA`), as OpenCV does; a block of `-0.0` can give another sign of
/// zero (see `Area`). `Nearest` takes the source pixel at
/// `floor(x / fx)`, `floor(y / fy)` (OpenCV's `INTER_NEAREST`).
///
/// `NearestExact` is OpenCV's `INTER_NEAREST_EXACT`
/// ([`resizeNN_bitexact` L1211-L1232](https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/resize.cpp#L1211-L1232)):
/// it takes the source pixel nearest to the centre of the output pixel, in 16-bit fixed point.
/// Along a source side `n` and an output side `d`, with integer divisions,
/// `f = ((n << 16) + d / 2) / d` and the index of `x` is `(f * x + f / 2 - n % 2) >> 16`. Only the
/// two sizes count: `fx` and `fy` give the output size and nothing else.
///
/// It differs from OpenCV where OpenCV's behaviour is undefined: the index is computed in `i64`
/// and clamped to `0..=n - 1`, while OpenCV computes it in `int` and only clamps the upper side.
/// * A source side of 32768 or more (or slightly less with a very large output) overflows
///   OpenCV's `int`; here the formula above holds.
/// * An odd source side `n` enlarged to more than about `43690 * n` (a source 1 wide into 43691
///   columns or more) gives negative indices, for the first output pixel or, when `f` is 0, for
///   all of them, and OpenCV reads before the source; here they are clamped to 0.
///
/// `Area` is OpenCV's `INTER_AREA`
/// ([`resize.cpp` L3952-L4012](https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/resize.cpp#L3952-L4012)),
/// with the values of OpenCV's x86 build. The scales are `1 / fx` and `1 / fy`, or
/// `src size / dsize`:
/// * both are integers: the mean of each block of source pixels, any channel count. The sum of a
///   block is an integer for `u8`, `f32` for `u16`, `i16` and `f32`, and `f64` for `f64`. A scale of
///   2 in both directions is the case below, the same as `Linear`;
/// * both are at least 1 but not integers: the mean weighted by the part of each source pixel
///   that the output pixel covers, in `f32` (`f64` for `f64`), 1 to 4 channels. A cell that covers
///   0.001 or less of the source pixel at one of its ends leaves that pixel out;
/// * one is below 1 (a side grows): the blend of `Linear` in both directions with other weights,
///   any channel count. Along a side that grows they repeat each source pixel and only blend in
///   an output pixel that lies across two.
///
/// `u16` and `i16` round half to even, and so does `u8` when both scales are at least 1, except in
/// the 2x case below. When a side grows, `u8` is the fixed point of `Linear`, which truncates its
/// terms before the last rounding, so a tie can go either way. `Area` differs from OpenCV in two
/// cases:
/// * the sum of a `u8` block is `i64`: OpenCV's `int` overflows, which is undefined behaviour, for
///   a block that adds up to 2^31 or more (at least 8.4 million pixels);
/// * for `f32` and `f64`, a mean of zero can have the other sign: a whole 2x2 block of `-0.0`
///   gives `-0.0` for every channel count (`Linear` too), where OpenCV gives `-0.0` only in its
///   SIMD code for `f32`; and with scales that are not integers a sum of products that all
///   underflow to `-0.0` stays `-0.0` in every row, where OpenCV gives `0.0` in the first row of
///   each block of rows that a thread takes.
///
/// `Cubic` is OpenCV's `INTER_CUBIC`
/// ([`resize.cpp` L1936-L2006](https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/resize.cpp#L1936-L2006)):
/// 4 x 4 source pixels with the weights of `A = -0.75`, the pixels of the edge repeated outside the
/// source, any channel count. The weights have 11 bits for `u8` and are `f32` otherwise; the sums
/// are `f32` for `u16`, `i16` and `f32`, and `f64` for `f64`. Integer outputs are rounded and
/// saturated.
///
/// `Lanczos4` is OpenCV's `INTER_LANCZOS4`
/// ([`resize.cpp` L2009-L2100](https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/resize.cpp#L2009-L2100)):
/// the same with 8 x 8 source pixels and the weights of `interpolateLanczos4`
/// ([L918-L947](https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/resize.cpp#L918-L947)).
///
/// The values of `Cubic` and `Lanczos4` are, in every build of purecv, those of OpenCV built with
/// its 128-bit SIMD baseline on x86 (SSE2). That code blends the rows of the first `n / 8 * 8`
/// elements of an output row of `n = cols * channels` (`n / 4 * 4` for `f32`) from the last to the
/// first, for `u8` in `f32` with ties to even; the other elements, and all of `f64`, are blended
/// from the first to the last, for `u8` in fixed point with ties up. In `Lanczos4` only `i16` and
/// `f32` have such blocks: `u8` and `u16` are blended like `f64`, from the first row to the last.
/// The weights of `Lanczos4` take `sin` and `cos` from the platform's `std`, or from `libm` without
/// it; the two give the same weights where it was measured (Windows). Other builds of OpenCV can
/// differ:
/// * without that baseline: `Cubic` by at most 1 for `u8` as far as measured (25 of 673410 values,
///   against the formula of the scalar code) and in the last bits for `u16`, `i16` and `f32`;
///   `Lanczos4` in the last bits for `i16` and `f32`;
/// * with a baseline of wider vectors or with FMA (such as AVX2): the blocks have another size and
///   the multiply-add is fused, so the last bits can differ;
/// * on ARM the order is the same, but the multiply-add of NEON is fused on ARMv8
///   ([`intrin_neon.hpp` L1180-L1199](https://github.com/opencv/opencv/blob/4.10.0/modules/core/include/opencv2/core/hal/intrin_neon.hpp#L1180-L1199)),
///   so the last bits can differ. There, as in an x86 build without SSE4.1 code, `Lanczos4` for
///   `u16` also adds the rows from the last to the first
///   ([L1470-L1502](https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/resize.cpp#L1470-L1502)).
///
/// The exact 2x downscale (`resizeAreaFast_`) rounds differently from the blend of `Linear`:
/// * `u8`, `u16` and `i16` with 1, 3 or 4 channels: a whole 2x2 block is
///   `(a + b + c + d + 2) >> 2`, that is, a tie rounds up (towards +inf, also for negative
///   `i16`) ([`ResizeAreaFastVec` L2864-L2916](https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/resize.cpp#L2864-L2916);
///   the universal-intrinsics helpers round the same way with `v_rshr_pack<2>`,
///   [L2433-L2800](https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/resize.cpp#L2433-L2800));
/// * `u8`, `u16` and `i16` with any other channel count: `saturate_cast(sum * 0.25f)`, half to
///   even ([`resize.cpp` L2969](https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/resize.cpp#L2969));
/// * a block cut by the right or bottom edge, every depth: `saturate_cast((float)sum / count)`
///   over the pixels it has, half to even for `u8`, `u16` and `i16`, unrounded for `f32`, and
///   computed in `f32` for `f64` too
///   ([`resize.cpp` L2993](https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/resize.cpp#L2993));
/// * `f32` and `f64` whole blocks: `sum * 0.25`, unrounded.
///
/// # Errors
/// Returns [`PureCvError::InvalidInput`] for:
/// * an empty source, or one whose data does not hold `rows * cols * channels` elements;
/// * a `dsize` with a zero side and `fx <= 0` or `fy <= 0` (or NaN), or scale factors giving
///   an empty size or one that does not fit an `i32`;
/// * `Linear`, `Area`, `Cubic` or `Lanczos4` on `i8` or `i32` (OpenCV has none of them for `CV_8S`
///   and `CV_32S`), except when the output size equals the source size (a copy, as in OpenCV);
///   `Nearest` and `NearestExact` take both;
/// * `Area` with more than 4 channels when both scales are at least 1 and not both are integers
///   ([`resize.cpp` L3989](https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/resize.cpp#L3989));
/// * `u32`, `i64` and `u64` in every mode (OpenCV has no such depth);
/// * an output with a side that does not fit an `i32`, or too large for one allocation.
///
/// # Example
/// ```
/// use purecv::core::{types::Size, Matrix};
/// use purecv::imgproc::{resize_with, InterpolationFlags};
///
/// let src = Matrix::<u8>::from_vec(2, 4, 1, vec![0, 10, 20, 30, 40, 50, 60, 70]);
/// // Half the size from the scale factors: dsize (0, 0), fx = fy = 0.5.
/// let half = resize_with(&src, Size::new(0, 0), 0.5, 0.5, InterpolationFlags::Linear).unwrap();
/// assert_eq!((half.rows, half.cols), (1, 2));
/// // Nearest neighbour to an explicit size; fx and fy are ignored.
/// let nn = resize_with(&src, Size::new(8, 2), 0.0, 0.0, InterpolationFlags::Nearest).unwrap();
/// assert_eq!(nn.data[..8], [0, 0, 10, 10, 20, 20, 30, 30]);
/// ```
pub fn resize_with<T>(
    src: &Matrix<T>,
    dsize: Size<usize>,
    fx: f64,
    fy: f64,
    interpolation: InterpolationFlags,
) -> Result<Matrix<T>>
where
    T: Default + Clone + Copy + Send + Sync + ToPrimitive + FromPrimitive + 'static,
{
    let Some(depth) = depth_of::<T>() else {
        return Err(PureCvError::InvalidInput(
            "resize: u32, i64 and u64 have no OpenCV depth".to_string(),
        ));
    };
    check_source(src)?;

    // https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/resize.cpp#L4150-L4165
    let (dw, dh, inv_scale_x, inv_scale_y) = if dsize.width == 0 || dsize.height == 0 {
        // NaN fails `inv_scale_x > 0` too.
        if fx.is_nan() || fy.is_nan() || fx <= 0.0 || fy <= 0.0 {
            return Err(PureCvError::InvalidInput(format!(
                "resize: dsize has a zero side, so fx and fy must be positive (got {fx}, {fy})"
            )));
        }
        (
            scaled_side(src.cols, fx)?,
            scaled_side(src.rows, fy)?,
            fx,
            fy,
        )
    } else {
        check_int(dsize.width, dsize.height)?;
        (
            dsize.width,
            dsize.height,
            dsize.width as f64 / src.cols as f64,
            dsize.height as f64 / src.rows as f64,
        )
    };
    let len = dw
        .checked_mul(dh)
        .and_then(|n| n.checked_mul(src.channels))
        .ok_or_else(|| {
            PureCvError::InvalidInput(format!("resize: a {dw}x{dh} output does not fit memory"))
        })?;

    // https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/resize.cpp#L4182-L4187
    if dw == src.cols && dh == src.rows {
        return Ok(src.clone());
    }

    check_buffer_bytes(
        dw,
        dh,
        src.channels,
        core::mem::size_of::<T>(),
        false,
        ALLOC_LIMIT,
    )?;
    match interpolation {
        InterpolationFlags::Nearest => Ok(resize_nn(src, dw, dh, len, inv_scale_x, inv_scale_y)),
        InterpolationFlags::Linear => {
            resize_linear(src, depth, (dw, dh, len), inv_scale_x, inv_scale_y, false)
        }
        InterpolationFlags::Cubic => {
            // The lanes of `VResizeCubicVec_*`, see `resize_taps`.
            let lanes = match depth {
                Depth::U8 | Depth::U16 | Depth::I16 => 8,
                Depth::F32 => 4,
                Depth::I8 | Depth::I32 | Depth::F64 => 0,
            };
            let inv_scale = (inv_scale_x, inv_scale_y);
            resize_taps(src, depth, (dw, dh, len), inv_scale, cubic_weights, lanes)
        }
        InterpolationFlags::Lanczos4 => {
            // `VResizeLanczos4Vec_32f16s` and `_32f`
            // (https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/resize.cpp#L1506-L1565).
            // `u8` has none (L3855-L3876), and the one of `u16` adds the rows in the scalar order
            // (https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/resize.sse4_1.cpp#L189-L226).
            let lanes = match depth {
                Depth::I16 => 8,
                Depth::F32 => 4,
                Depth::U8 | Depth::I8 | Depth::U16 | Depth::I32 | Depth::F64 => 0,
            };
            let inv_scale = (inv_scale_x, inv_scale_y);
            resize_taps(
                src,
                depth,
                (dw, dh, len),
                inv_scale,
                lanczos4_weights,
                lanes,
            )
        }
        InterpolationFlags::Area => {
            resize_linear(src, depth, (dw, dh, len), inv_scale_x, inv_scale_y, true)
        }
        InterpolationFlags::NearestExact => Ok(resize_nn_exact(src, dw, dh, len)),
    }
}

/// A non-empty source whose buffer holds `rows * cols * channels` elements and whose
/// dimensions fit OpenCV's `int` (`CV_Assert(!ssize.empty())`).
fn check_source<T>(src: &Matrix<T>) -> Result<()> {
    if src.rows == 0 || src.cols == 0 || src.channels == 0 {
        return Err(PureCvError::InvalidInput(
            "resize: the source must not be empty".to_string(),
        ));
    }
    let len = src
        .rows
        .checked_mul(src.cols)
        .and_then(|n| n.checked_mul(src.channels));
    if len != Some(src.data.len()) {
        return Err(PureCvError::InvalidInput(
            "resize: the source buffer does not hold rows * cols * channels elements".to_string(),
        ));
    }
    check_int(src.cols, src.rows)
}

/// The largest number of bytes one allocation may take: `isize::MAX`, which is
/// `i32::MAX` on a 32-bit target such as wasm32.
const ALLOC_LIMIT: usize = isize::MAX as usize;

/// Checks that every buffer `resize_with` allocates for a `dw` x `dh` output with `cn`
/// channels of `elem`-byte elements fits one allocation of at most `limit` bytes, so that a
/// wide or tall `dsize` on a 32-bit target (wasm32) returns an error instead of panicking with
/// "capacity overflow".
///
/// Always checked: the output and a `usize` per output column (`x_ofs` of `copy_nearest`). With
/// `linear`, also the tables and rows of the `INTER_LINEAR` blend (`LinearCoeffs` and
/// `linear_kernel`): `xofs` (`usize`) and `alpha` (`[f32; 2]`) per column, `yofs`
/// (`[usize; 2]`) and `beta` (`[f32; 2]`) per row, the coefficients converted to the work
/// type, and two work rows of `dw * cn` elements. The work type has `max(elem, 4)` bytes:
/// `i32` for `u8`, `f32` for `u16`, `i16` and `f32`, `f64` for `f64`.
///
/// `limit` is [`ALLOC_LIMIT`] in `resize_with`; a test passes `i32::MAX` to check the 32-bit
/// case on a 64-bit host.
pub(crate) fn check_buffer_bytes(
    dw: usize,
    dh: usize,
    cn: usize,
    elem: usize,
    linear: bool,
    limit: usize,
) -> Result<()> {
    let work = elem.max(4);
    let row = dw.checked_mul(cn);
    let mut buffers = vec![
        (dw.checked_mul(dh).and_then(|n| n.checked_mul(cn)), elem),
        (Some(dw), core::mem::size_of::<usize>()),
    ];
    if linear {
        buffers.extend([
            (Some(dw), core::mem::size_of::<[f32; 2]>()),
            (Some(dw), 2 * work),
            (Some(dh), core::mem::size_of::<[usize; 2]>()),
            (Some(dh), core::mem::size_of::<[f32; 2]>()),
            (Some(dh), 2 * work),
            (row, work),
        ]);
    }
    check_fits(&buffers, limit, || output_needs(dw, dh, cn, limit))
}

/// [`check_buffer_bytes`] for what `area_tables` allocates beyond the output: the cells of both
/// tables (at most two per source column and row), the start of each output row in its table, and
/// two work rows of `dw * cn` elements.
pub(crate) fn check_area_table_bytes(
    (sw, sh): (usize, usize),
    (dw, dh): (usize, usize),
    cn: usize,
    elem: usize,
    limit: usize,
) -> Result<()> {
    // The largest cell: `W` is `f32` or `f64`.
    let cell = core::mem::size_of::<AreaCell<f64>>();
    check_fits(
        &[
            (sw.checked_mul(2), cell),
            (sh.checked_mul(2), cell),
            (dh.checked_add(1), core::mem::size_of::<usize>()),
            (dw.checked_mul(cn), elem.max(4)),
        ],
        limit,
        || output_needs(dw, dh, cn, limit),
    )
}

/// [`check_buffer_bytes`] for what `area_fast` allocates beyond the output: the offsets of 4 rows
/// of a window `kx` pixels wide.
pub(crate) fn check_area_ofs_bytes(kx: usize, limit: usize) -> Result<()> {
    let buffers = [(kx.checked_mul(4), core::mem::size_of::<usize>())];
    check_fits(&buffers, limit, || {
        format!(
            "resize: an INTER_AREA window {kx} pixels wide needs a buffer larger than {limit} bytes"
        )
    })
}

/// [`check_buffer_bytes`] for what `resize_taps` allocates beyond the output, for `taps` weights
/// per output index: both tables of `Taps`, and `taps` work rows of `dw * cn` elements in one
/// buffer.
pub(crate) fn check_taps_bytes(
    (dw, dh): (usize, usize),
    cn: usize,
    elem: usize,
    taps: usize,
    limit: usize,
) -> Result<()> {
    let work = elem.max(4);
    // `Taps`: `first`, then the weights in the work type.
    let cell = core::mem::size_of::<i64>() + taps * work;
    let rows = dw.checked_mul(cn).and_then(|n| n.checked_mul(taps));
    let buffers = [(Some(dw), cell), (Some(dh), cell), (rows, work)];
    check_fits(&buffers, limit, || output_needs(dw, dh, cn, limit))
}

/// The message of [`check_fits`] for the buffers of a `dw` x `dh` output with `cn` channels.
fn output_needs(dw: usize, dh: usize, cn: usize, limit: usize) -> String {
    format!(
        "resize: a {dw}x{dh} output with {cn} channels needs a buffer larger than {limit} bytes"
    )
}

/// Each `(count, element size)` takes at most `limit` bytes, or the error has the text of
/// `message`; a count of `None` overflowed.
fn check_fits(
    buffers: &[(Option<usize>, usize)],
    limit: usize,
    message: impl FnOnce() -> String,
) -> Result<()> {
    let fits = |&(count, size): &(Option<usize>, usize)| {
        count
            .and_then(|n| n.checked_mul(size))
            .is_some_and(|bytes| bytes <= limit)
    };
    if buffers.iter().all(fits) {
        Ok(())
    } else {
        Err(PureCvError::InvalidInput(message()))
    }
}

/// Both sides fit OpenCV's `int`.
fn check_int(width: usize, height: usize) -> Result<()> {
    if i32::try_from(width).is_err() || i32::try_from(height).is_err() {
        return Err(PureCvError::InvalidInput(format!(
            "resize: {width}x{height} does not fit an i32 size"
        )));
    }
    Ok(())
}

/// `saturate_cast<int>(n * f)`, which must give a positive size (`CV_Assert(!dsize.empty())`).
/// A product past `i32::MAX` is rejected: OpenCV's `cvRound` gives `INT_MIN` there, so the
/// size is empty too.
fn scaled_side(n: usize, f: f64) -> Result<usize> {
    let r = round_half_even(n as f64 * f);
    if r >= 1.0 && r <= i32::MAX as f64 {
        Ok(r as usize)
    } else {
        Err(PureCvError::InvalidInput(format!(
            "resize: {n} * {f} does not give a positive i32 size"
        )))
    }
}

/// Runs `f(row_index, row)` over the rows of `buf`, in parallel when `parallel` is on.
pub(crate) fn for_each_row<W: Send>(
    buf: &mut [W],
    row_len: usize,
    f: impl Fn(usize, &mut [W]) + Sync + Send,
) {
    #[cfg(feature = "parallel")]
    buf.par_chunks_exact_mut(row_len)
        .enumerate()
        .for_each(|(i, row)| f(i, row));
    #[cfg(not(feature = "parallel"))]
    buf.chunks_exact_mut(row_len)
        .enumerate()
        .for_each(|(i, row)| f(i, row));
}

/// [`for_each_row`] with work buffers: `f(&mut state, row_index, row)`, where `init` makes a `state`
/// that many rows share. With `parallel` rayon makes one for each job it splits the rows into, else
/// there is only one. `f` finds in it what an earlier row left, and must not depend on that.
fn for_each_row_init<W: Send, S>(
    buf: &mut [W],
    row_len: usize,
    init: impl Fn() -> S + Sync + Send,
    f: impl Fn(&mut S, usize, &mut [W]) + Sync + Send,
) {
    #[cfg(feature = "parallel")]
    buf.par_chunks_exact_mut(row_len)
        .enumerate()
        .for_each_init(init, |state, (i, row)| f(state, i, row));
    #[cfg(not(feature = "parallel"))]
    {
        let mut state = init();
        buf.chunks_exact_mut(row_len)
            .enumerate()
            .for_each(|(i, row)| f(&mut state, i, row));
    }
}

// ---------------------------------------------------------------------------
//  INTER_NEAREST and INTER_NEAREST_EXACT
// ---------------------------------------------------------------------------

/// `resizeNN`
/// ([`resize.cpp` L970-L1116](https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/resize.cpp#L970-L1116)):
/// `sx = min(cvFloor(x * (1 / inv_scale_x)), cols - 1)`, the same for `sy`.
fn resize_nn<T>(
    src: &Matrix<T>,
    dw: usize,
    dh: usize,
    len: usize,
    inv_scale_x: f64,
    inv_scale_y: f64,
) -> Matrix<T>
where
    T: Default + Copy + Send + Sync,
{
    let (ifx, ify) = (1.0 / inv_scale_x, 1.0 / inv_scale_y);
    copy_nearest(
        src,
        dw,
        dh,
        len,
        |x| floor_index(x as f64 * ifx, src.cols),
        |y| floor_index(y as f64 * ify, src.rows),
    )
}

/// `resizeNN_bitexact`
/// ([`resize.cpp` L1118-L1232](https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/resize.cpp#L1118-L1232)).
fn resize_nn_exact<T>(src: &Matrix<T>, dw: usize, dh: usize, len: usize) -> Matrix<T>
where
    T: Default + Copy + Send + Sync,
{
    copy_nearest(
        src,
        dw,
        dh,
        len,
        exact_index(src.cols, dw),
        exact_index(src.rows, dh),
    )
}

/// The source index of each output index along a side of `n` pixels resized to `d`
/// ([`resize.cpp` L1214-L1227](https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/resize.cpp#L1214-L1227)).
///
/// OpenCV computes it in `int` and only takes `min(sx, n - 1)`. Here it is `i64`, which `n << 16`
/// needs from `n = 32768` on, and clamped at 0 too: an odd `n` with `f <= 1` starts at -1. Both
/// sides fit an `i32` (`check_int`), so nothing overflows.
fn exact_index(n: usize, d: usize) -> impl Fn(usize) -> usize + Sync + Send {
    let (n, d) = (n as i64, d as i64);
    let f = ((n << 16) + d / 2) / d;
    let f0 = f / 2 - n % 2;
    move |x| ((f * x as i64 + f0) >> 16).clamp(0, n - 1) as usize
}

/// Copies the source pixel `(sx_of(x), sy_of(y))` to each output pixel `(x, y)`.
fn copy_nearest<T>(
    src: &Matrix<T>,
    dw: usize,
    dh: usize,
    len: usize,
    sx_of: impl Fn(usize) -> usize,
    sy_of: impl Fn(usize) -> usize + Sync + Send,
) -> Matrix<T>
where
    T: Default + Copy + Send + Sync,
{
    let cn = src.channels;
    let x_ofs: Vec<usize> = (0..dw).map(|x| sx_of(x) * cn).collect();
    let mut data = vec![T::default(); len];
    let src_row_len = src.cols * cn;
    for_each_row(&mut data, dw * cn, |y, row| {
        let sy = sy_of(y);
        let s = &src.data[sy * src_row_len..(sy + 1) * src_row_len];
        for (d, &sx) in row.chunks_exact_mut(cn).zip(&x_ofs) {
            d.copy_from_slice(&s[sx..sx + cn]);
        }
    });
    Matrix::from_vec(dh, dw, cn, data)
}

/// `min(cvFloor(v), n - 1)` for a non-negative `v`.
fn floor_index(v: f64, n: usize) -> usize {
    (v.floor() as usize).min(n - 1)
}

// ---------------------------------------------------------------------------
//  INTER_LINEAR, and the dispatch of INTER_AREA
// ---------------------------------------------------------------------------

/// The `INTER_LINEAR` and (with `area`) `INTER_AREA` parts of `hal::resize`
/// ([`resize.cpp` L3770-L4138](https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/resize.cpp#L3770-L4138)).
fn resize_linear<T>(
    src: &Matrix<T>,
    depth: Depth,
    (dw, dh, len): (usize, usize, usize),
    inv_scale_x: f64,
    inv_scale_y: f64,
    area: bool,
) -> Result<Matrix<T>>
where
    T: Default + Copy + Send + Sync + ToPrimitive + FromPrimitive,
{
    // https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/resize.cpp#L3909-L3915
    let scale_x = 1.0 / inv_scale_x;
    let scale_y = 1.0 / inv_scale_y;
    let (iscale_x, iscale_y) = (round_half_even(scale_x), round_half_even(scale_y));
    let is_area_fast =
        (scale_x - iscale_x).abs() < f64::EPSILON && (scale_y - iscale_y).abs() < f64::EPSILON;
    // An exact 2x downscale is INTER_AREA (`resizeAreaFast_`):
    // https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/resize.cpp#L3952-L3986
    if is_area_fast && iscale_x == 2.0 && iscale_y == 2.0 {
        return area_fast_2x(src, depth, dw, dh, len);
    }
    // "true" area interpolation; if a side grows, INTER_AREA is the linear kernels below with
    // other coefficients.
    if area && scale_x >= 1.0 && scale_y >= 1.0 {
        return if is_area_fast {
            let scale = (iscale_x as usize, iscale_y as usize);
            area_fast(src, depth, scale, dw, dh, len)
        } else {
            area_tables(src, depth, dw, dh, len, scale_x, scale_y)
        };
    }
    check_buffer_bytes(
        dw,
        dh,
        src.channels,
        core::mem::size_of::<T>(),
        true,
        ALLOC_LIMIT,
    )?;

    let (src_size, size) = ((src.cols, src.rows), (dw, dh));
    let c = if area {
        LinearCoeffs::new(
            src_size,
            size,
            |dx| area_coeff(dx, scale_x, inv_scale_x),
            |dy| area_coeff(dy, scale_y, inv_scale_y),
        )
    } else {
        LinearCoeffs::new(
            src_size,
            size,
            |dx| linear_coeff(dx, scale_x),
            |dy| linear_coeff(dy, scale_y),
        )
    };
    let to_f32 = |v: T| v.to_f32().unwrap_or(0.0);
    Ok(match depth {
        // HResizeLinear<uchar, int, short, INTER_RESIZE_COEF_SCALE> and the
        // VResizeLinear<uchar, int, short, FixedPtCast<int, uchar, 22>> specialization.
        Depth::U8 => {
            let fixed = |a: f32| i32::from(i16::saturate_from_f32(a * COEF_SCALE));
            linear_kernel(
                src,
                &c,
                len,
                fixed,
                |s0: T, s1: T, a0: i32, a1: i32| {
                    s0.to_i32().unwrap_or(0) * a0 + s1.to_i32().unwrap_or(0) * a1
                },
                |s: T| s.to_i32().unwrap_or(0) * COEF_SCALE as i32,
                |r0: i32, r1: i32, b0: i32, b1: i32| {
                    // https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/resize.cpp#L1907-L1933
                    let v = (((b0 * (r0 >> 4)) >> 16) + ((b1 * (r1 >> 4)) >> 16) + 2) >> 2;
                    T::from_u8(v as u8).unwrap_or_default()
                },
            )
        }
        // HResizeLinear<ushort|short, float, float, 1>, VResizeLinear with Cast<float, T>.
        Depth::U16 => linear_kernel(
            src,
            &c,
            len,
            |a| a,
            |s0: T, s1: T, a0: f32, a1: f32| to_f32(s0) * a0 + to_f32(s1) * a1,
            to_f32,
            |r0: f32, r1: f32, b0: f32, b1: f32| {
                T::from_u16(u16::saturate_from_f32(r0 * b0 + r1 * b1)).unwrap_or_default()
            },
        ),
        Depth::I16 => linear_kernel(
            src,
            &c,
            len,
            |a| a,
            |s0: T, s1: T, a0: f32, a1: f32| to_f32(s0) * a0 + to_f32(s1) * a1,
            to_f32,
            |r0: f32, r1: f32, b0: f32, b1: f32| {
                T::from_i16(i16::saturate_from_f32(r0 * b0 + r1 * b1)).unwrap_or_default()
            },
        ),
        // HResizeLinear<float, float, float, 1>, VResizeLinear with Cast<float, float>.
        Depth::F32 => linear_kernel(
            src,
            &c,
            len,
            |a| a,
            |s0: T, s1: T, a0: f32, a1: f32| to_f32(s0) * a0 + to_f32(s1) * a1,
            to_f32,
            |r0: f32, r1: f32, b0: f32, b1: f32| T::from_f32(r0 * b0 + r1 * b1).unwrap_or_default(),
        ),
        // HResizeLinear<double, double, float, 1>: f32 coefficients widened to f64.
        Depth::F64 => {
            let to_f64 = |v: T| v.to_f64().unwrap_or(0.0);
            linear_kernel(
                src,
                &c,
                len,
                f64::from,
                |s0: T, s1: T, a0: f64, a1: f64| to_f64(s0) * a0 + to_f64(s1) * a1,
                to_f64,
                |r0: f64, r1: f64, b0: f64, b1: f64| {
                    T::from_f64(r0 * b0 + r1 * b1).unwrap_or_default()
                },
            )
        }
        Depth::I8 | Depth::I32 => return Err(no_linear_depth()),
    })
}

/// `linear_tab`, `cubic_tab`, `lanczos4_tab`, `areafast_tab` and `area_tab` have no CV_8S and
/// CV_32S entries
/// ([`resize.cpp` L3793-L3888](https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/resize.cpp#L3793-L3888)):
/// `CV_Assert(func != 0)`.
fn no_linear_depth() -> PureCvError {
    PureCvError::InvalidInput(
        "resize: INTER_LINEAR, INTER_CUBIC, INTER_AREA and INTER_LANCZOS4 support u8, u16, i16, \
         f32 and f64"
            .to_string(),
    )
}

/// The source index of output index `d` and the fraction past it, which is the second weight of
/// `INTER_LINEAR` and the phase of the kernels with more taps
/// ([`resize.cpp` L4043-L4048](https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/resize.cpp#L4043-L4048)).
fn linear_coeff(d: usize, scale: f64) -> (i64, f32) {
    let f = ((d as f64 + 0.5) * scale - 0.5) as f32;
    let s = f.floor() as i64;
    (s, f - s as f32)
}

/// The source index and the second weight of output index `d` for `INTER_AREA` when a side grows
/// ([`resize.cpp` L4049-L4054](https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/resize.cpp#L4049-L4054)).
fn area_coeff(d: usize, scale: f64, inv_scale: f64) -> (i64, f32) {
    let s = (d as f64 * scale).floor() as i64;
    let f = ((d + 1) as f64 - (s + 1) as f64 * inv_scale) as f32;
    // `f - floor(f)` is not a no-op: `f` can round to 1.0 when `d * scale` falls just below an
    // integer, and the weight is then 0.
    (s, if f <= 0.0 { 0.0 } else { f - f.floor() })
}

/// The `xofs` / `alpha` / `yofs` / `beta` tables of `hal::resize` for the linear kernels
/// ([`resize.cpp` L4041-L4134](https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/resize.cpp#L4041-L4134)),
/// with the coefficients still in `f32` (`cbuf`).
struct LinearCoeffs {
    /// Source column of each destination column (pixels, not channels).
    xofs: Vec<usize>,
    /// `[1 - fx, fx]` of each destination column.
    alpha: Vec<[f32; 2]>,
    /// Destination columns from `xmax` on read a single source column (`S[sx] * ONE`).
    xmax: usize,
    /// The two source rows of each destination row, clipped to the image.
    yofs: Vec<[usize; 2]>,
    /// `[1 - fy, fy]` of each destination row.
    beta: Vec<[f32; 2]>,
}

impl LinearCoeffs {
    /// `coeff_x` and `coeff_y` give the source index and the second weight of each output index.
    fn new(
        (sw, sh): (usize, usize),
        (dw, dh): (usize, usize),
        coeff_x: impl Fn(usize) -> (i64, f32),
        coeff_y: impl Fn(usize) -> (i64, f32),
    ) -> Self {
        let (sw_i, sh_i) = (sw as i64, sh as i64);
        let mut xmax = dw;
        let mut xofs = Vec::with_capacity(dw);
        let mut alpha = Vec::with_capacity(dw);
        for dx in 0..dw {
            let (mut sx, mut fx) = coeff_x(dx);
            if sx < 0 {
                fx = 0.0;
                sx = 0;
            }
            if sx + 1 >= sw_i {
                xmax = xmax.min(dx);
                if sx >= sw_i - 1 {
                    fx = 0.0;
                    sx = sw_i - 1;
                }
            }
            xofs.push(sx as usize);
            alpha.push([1.0 - fx, fx]);
        }
        // `clip(sy, 0, ssize.height)` in `resizeGeneric_Invoker`:
        // https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/resize.cpp#L2155
        let clip = |y: i64| y.clamp(0, sh_i - 1) as usize;
        let mut yofs = Vec::with_capacity(dh);
        let mut beta = Vec::with_capacity(dh);
        for dy in 0..dh {
            let (sy, fy) = coeff_y(dy);
            yofs.push([clip(sy), clip(sy + 1)]);
            beta.push([1.0 - fy, fy]);
        }
        Self {
            xofs,
            alpha,
            xmax,
            yofs,
            beta,
        }
    }
}

/// `resizeGeneric_` with `HResizeLinear` and `VResizeLinear`
/// ([`resize.cpp` L1821-L1933](https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/resize.cpp#L1821-L1933),
/// [L2110-L2210](https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/resize.cpp#L2110-L2210)):
/// each source row is blended horizontally into the work type `W`, then two such rows are
/// blended vertically into `T`.
fn linear_kernel<T, W, A>(
    src: &Matrix<T>,
    c: &LinearCoeffs,
    len: usize,
    coef: impl Fn(f32) -> A,
    hblend: impl Fn(T, T, A, A) -> W + Sync + Send,
    hone: impl Fn(T) -> W + Sync + Send,
    vblend: impl Fn(W, W, A, A) -> T + Sync + Send,
) -> Matrix<T>
where
    T: Default + Copy + Send + Sync,
    W: Default + Copy,
    A: Copy + Send + Sync,
{
    let cn = src.channels;
    let dw = c.xofs.len();
    let alpha: Vec<[A; 2]> = c.alpha.iter().map(|a| [coef(a[0]), coef(a[1])]).collect();
    let beta: Vec<[A; 2]> = c.beta.iter().map(|b| [coef(b[0]), coef(b[1])]).collect();
    let src_row_len = src.cols * cn;
    let hresize = |sy: usize, out: &mut [W]| {
        let s = &src.data[sy * src_row_len..(sy + 1) * src_row_len];
        for (dx, (o, (&sx, a))) in out
            .chunks_exact_mut(cn)
            .zip(c.xofs.iter().zip(&alpha))
            .enumerate()
        {
            let p = sx * cn;
            for (k, o) in o.iter_mut().enumerate() {
                *o = if dx < c.xmax {
                    hblend(s[p + k], s[p + cn + k], a[0], a[1])
                } else {
                    hone(s[p + k])
                };
            }
        }
    };
    let mut data = vec![T::default(); len];
    for_each_row(&mut data, dw * cn, |dy, row| {
        let mut rows = [vec![W::default(); dw * cn], vec![W::default(); dw * cn]];
        let [r0, r1] = &mut rows;
        hresize(c.yofs[dy][0], r0);
        hresize(c.yofs[dy][1], r1);
        let b = beta[dy];
        for ((d, &v0), &v1) in row.iter_mut().zip(r0.iter()).zip(r1.iter()) {
            *d = vblend(v0, v1, b[0], b[1]);
        }
    });
    Matrix::from_vec(c.yofs.len(), dw, cn, data)
}

// ---------------------------------------------------------------------------
//  Kernels with more than two taps: INTER_CUBIC and INTER_LANCZOS4
// ---------------------------------------------------------------------------

/// `interpolateCubic`
/// ([`resize.cpp` L908-L916](https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/resize.cpp#L908-L916)).
fn cubic_weights(x: f32) -> [f32; 4] {
    const A: f32 = -0.75;
    let c0 = ((A * (x + 1.0) - 5.0 * A) * (x + 1.0) + 8.0 * A) * (x + 1.0) - 4.0 * A;
    let c1 = ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0;
    let c2 = ((A + 2.0) * (1.0 - x) - (A + 3.0)) * (1.0 - x) * (1.0 - x) + 1.0;
    [c0, c1, c2, 1.0 - c0 - c1 - c2]
}

/// `interpolateLanczos4`
/// ([`resize.cpp` L918-L947](https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/resize.cpp#L918-L947)):
/// `sin` and `cos` in `f64`, the weights and their sum in `f32`. The weights depend on `x + 3` in
/// `f32` only.
pub(crate) fn lanczos4_weights(x: f32) -> [f32; 8] {
    use core::f64::consts::{FRAC_1_SQRT_2 as S45, PI};
    const CS: [(f64, f64); 8] = [
        (1.0, 0.0),
        (-S45, -S45),
        (0.0, 1.0),
        (S45, -S45),
        (-1.0, 0.0),
        (S45, S45),
        (0.0, -1.0),
        (-S45, S45),
    ];
    let x3 = x + 3.0;
    let y0 = -f64::from(x3) * PI * 0.25;
    let (s0, c0) = (y0.sin(), y0.cos());
    let coeffs: [f32; 8] = core::array::from_fn(|i| {
        let d = x3 - i as f32;
        if d.abs() >= 1e-6 {
            let y = -f64::from(d) * PI * 0.25;
            ((CS[i].0 * s0 + CS[i].1 * c0) / (y * y)) as f32
        } else {
            // The formula tends to 0 / 0: this weight outweighs the others, so it ends up as 1.
            1e30
        }
    });
    // Not `c / sum`: that rounds once, OpenCV twice.
    let inv_sum = 1.0 / sum_first_to_last::<f32, 8>(|i| coeffs[i]);
    coeffs.map(|c| c * inv_sum)
}

/// The `N` source pixels of an output index, from `first` on (it can be outside the source, whose
/// first and last pixels are then repeated), and their weights in the work type.
struct Taps<W, const N: usize> {
    first: i64,
    weights: [W; N],
}

/// `xofs` and `alpha`, or `yofs` and `beta`, of `hal::resize` for `d` output indices
/// ([`resize.cpp` L4041-L4134](https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/resize.cpp#L4041-L4134)).
fn taps_table<W, const N: usize>(
    d: usize,
    scale: f64,
    weights: impl Fn(f32) -> [f32; N],
    coef: impl Fn(f32) -> W,
) -> Vec<Taps<W, N>> {
    (0..d)
        .map(|i| {
            let (s, f) = linear_coeff(i, scale);
            Taps {
                first: s - (N as i64 / 2 - 1),
                weights: weights(f).map(&coef),
            }
        })
        .collect()
}

/// `hal::resize` for a kernel of `N` taps, whose weights at a phase are `weights`.
///
/// `lanes` is the block of OpenCV's vertical SIMD code for this mode and depth in elements, 0 if it
/// has none or one that gives the scalar result: 8 or 4, the 128 bits of the default x86 baseline.
/// That code adds the rows from the last to the first, the scalar code that finishes each row of the
/// output from the first to the last, and the last bits of a float sum depend on it. For `u8` the
/// arithmetic differs too. So the first `n / lanes * lanes` elements of a row must not be computed
/// like the others.
fn resize_taps<T, const N: usize>(
    src: &Matrix<T>,
    depth: Depth,
    (dw, dh, len): (usize, usize, usize),
    (inv_scale_x, inv_scale_y): (f64, f64),
    weights: impl Fn(f32) -> [f32; N],
    lanes: usize,
) -> Result<Matrix<T>>
where
    T: Default + Copy + Send + Sync + ToPrimitive + FromPrimitive,
{
    let elem = core::mem::size_of::<T>();
    check_taps_bytes((dw, dh), src.channels, elem, N, ALLOC_LIMIT)?;
    let (scale_x, scale_y) = (1.0 / inv_scale_x, 1.0 / inv_scale_y);
    // The elements of a row of `n` that are in whole blocks.
    let in_blocks = move |n: usize| n.checked_div(lanes).unwrap_or(0) * lanes;
    Ok(match depth {
        // 11-bit weights in both directions, `int` rows. The `i32` sums fit: over all the phases of
        // the 8 taps they reach 2109474272 with the rounding term.
        Depth::U8 => {
            let fixed = |a: f32| i32::from(i16::saturate_from_f32(a * COEF_SCALE));
            let store = |v: u8| T::from_u8(v).unwrap_or_default();
            taps_kernel(
                src,
                &taps_table(dw, scale_x, &weights, fixed),
                &taps_table(dh, scale_y, &weights, fixed),
                len,
                |v: T| v.to_i32().unwrap_or(0),
                |rows, beta, out| {
                    let (blocks, tail) = out.split_at_mut(in_blocks(out.len()));
                    let start = blocks.len();
                    // `VResizeCubicVec_32s8u`: in f32, a tie rounds to even
                    // (https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/resize.cpp#L1354-L1387).
                    let b = beta.map(|b| b as f32 * (1.0 / (COEF_SCALE * COEF_SCALE)));
                    for (i, d) in blocks.iter_mut().enumerate() {
                        let v = sum_last_to_first::<f32, N>(|k| rows[k][i] as f32 * b[k]);
                        *d = store(u8::saturate_from_f32(v));
                    }
                    // `FixedPtCast<int, uchar, 22>`: a tie rounds up
                    // (https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/resize.cpp#L957-L964).
                    for (i, d) in (start..).zip(tail) {
                        let v = sum_first_to_last::<i32, N>(|k| rows[k][i] * beta[k]);
                        *d = store(((v + (1 << 21)) >> 22).clamp(0, 255) as u8);
                    }
                },
            )
        }
        Depth::U16 | Depth::I16 | Depth::F32 => {
            let xtab = taps_table(dw, scale_x, &weights, |a| a);
            let ytab = taps_table(dh, scale_y, &weights, |a| a);
            let load = |v: T| v.to_f32().unwrap_or(0.0);
            taps_kernel(src, &xtab, &ytab, len, load, |rows, beta, out| {
                blend_rows(rows, beta, in_blocks(out.len()), out, |v| {
                    store_f32(depth, v)
                });
            })
        }
        // `f32` weights widened to `f64`, `VResizeNoVec`.
        Depth::F64 => taps_kernel(
            src,
            &taps_table(dw, scale_x, &weights, f64::from),
            &taps_table(dh, scale_y, &weights, f64::from),
            len,
            |v: T| v.to_f64().unwrap_or(0.0),
            |rows, beta, out| {
                blend_rows(rows, beta, in_blocks(out.len()), out, |v| {
                    T::from_f64(v).unwrap_or_default()
                });
            },
        ),
        Depth::I8 | Depth::I32 => return Err(no_linear_depth()),
    })
}

/// `term(0) + term(1) + ...`, in this order: the scalar code of OpenCV.
#[inline(always)]
fn sum_first_to_last<W: Add<Output = W>, const N: usize>(term: impl Fn(usize) -> W) -> W {
    (1..N).fold(term(0), |sum, k| sum + term(k))
}

/// `term(0) + (term(1) + (... + term(N - 1)))`: the nested `v_muladd` of `VResizeCubicVec_*` and
/// `VResizeLanczos4Vec_*`
/// ([`resize.cpp` L1354-L1565](https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/resize.cpp#L1354-L1565)),
/// which on x86 without FMA are a product and a sum, each rounded.
#[inline(always)]
fn sum_last_to_first<W: Add<Output = W>, const N: usize>(term: impl Fn(usize) -> W) -> W {
    (0..N - 1).rev().fold(term(N - 1), |sum, k| term(k) + sum)
}

/// The vertical pass in floating point: the first `blocks` elements add the rows from the last to
/// the first, the others from the first to the last (see `resize_taps`).
fn blend_rows<T, W, const N: usize>(
    rows: &[&[W]; N],
    beta: &[W; N],
    blocks: usize,
    out: &mut [T],
    store: impl Fn(W) -> T,
) where
    W: Copy + Add<Output = W> + Mul<Output = W>,
{
    let rows = rows.map(|r| &r[..out.len()]);
    let (head, tail) = out.split_at_mut(blocks);
    for (i, d) in head.iter_mut().enumerate() {
        *d = store(sum_last_to_first::<W, N>(|k| rows[k][i] * beta[k]));
    }
    for (i, d) in (blocks..).zip(tail) {
        *d = store(sum_first_to_last::<W, N>(|k| rows[k][i] * beta[k]));
    }
}

/// `min(max(i, 0), n - 1)`.
fn clamp_index(i: i64, n: usize) -> usize {
    i.clamp(0, n as i64 - 1) as usize
}

/// `resizeGeneric_` for a kernel of `N` taps
/// ([`resize.cpp` L2110-L2210](https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/resize.cpp#L2110-L2210)):
/// the source rows are filtered along x into the work type `W`, then `vresize` blends `N` of them
/// with their weights into an output row.
///
/// As in OpenCV, a band of output rows keeps its last `N` filtered rows, so a source row is
/// filtered once per band. The output does not depend on the bands.
fn taps_kernel<T, W, const N: usize>(
    src: &Matrix<T>,
    xtab: &[Taps<W, N>],
    ytab: &[Taps<W, N>],
    len: usize,
    load: impl Fn(T) -> W + Sync + Send,
    vresize: impl Fn(&[&[W]; N], &[W; N], &mut [T]) + Sync + Send,
) -> Matrix<T>
where
    T: Default + Copy + Send + Sync,
    W: Default + Copy + Send + Sync + Add<Output = W> + Mul<Output = W>,
{
    let cn = src.channels;
    let src_row_len = src.cols * cn;
    let row_len = xtab.len() * cn;
    let resize_band = |dy0: usize, band: &mut [T]| {
        let mut buf = vec![W::default(); N * row_len];
        // Source row `sy` is kept in row `sy % N` of `buf`: the rows of an output row are at most
        // `N` consecutive ones, so no two of them share a place.
        let mut held = [None; N];
        for (out, y) in band.chunks_exact_mut(row_len).zip(&ytab[dy0..]) {
            let sy: [usize; N] =
                core::array::from_fn(|k| clamp_index(y.first + k as i64, src.rows));
            for sy in sy {
                if held[sy % N] != Some(sy) {
                    let s = &src.data[sy * src_row_len..(sy + 1) * src_row_len];
                    let row = &mut buf[sy % N * row_len..(sy % N + 1) * row_len];
                    match cn {
                        1 => filter_row::<_, _, N, 1>(s, cn, xtab, row, &load),
                        3 => filter_row::<_, _, N, 3>(s, cn, xtab, row, &load),
                        4 => filter_row::<_, _, N, 4>(s, cn, xtab, row, &load),
                        _ => filter_row::<_, _, N, 0>(s, cn, xtab, row, &load),
                    }
                    held[sy % N] = Some(sy);
                }
            }
            let rows = sy.map(|sy| &buf[sy % N * row_len..(sy % N + 1) * row_len]);
            vresize(&rows, &y.weights, out);
        }
    };
    let mut data = vec![T::default(); len];
    #[cfg(feature = "parallel")]
    {
        // 4 bands per thread; at least 16 rows, because each band filters its first `N` rows anew.
        let band = (ytab.len() / (4 * rayon::current_num_threads())).max(16);
        data.par_chunks_mut(band * row_len)
            .enumerate()
            .for_each(|(i, rows)| resize_band(i * band, rows));
    }
    #[cfg(not(feature = "parallel"))]
    resize_band(0, &mut data);
    Matrix::from_vec(ytab.len(), xtab.len(), cn, data)
}

/// The horizontal pass, `HResizeCubic` and `HResizeLanczos4`
/// ([`resize.cpp` L1936-L1985](https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/resize.cpp#L1936-L1985),
/// [L2009-L2060](https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/resize.cpp#L2009-L2060)):
/// always scalar, the taps added from the first to the last. Where one falls outside the row,
/// OpenCV starts the sum at 0 (L1950-L1970, L2027-L2043), which only shows in the sign of a zero.
///
/// `CN` is `cn` when it is known at compile time, else 0.
fn filter_row<T: Copy, W, const N: usize, const CN: usize>(
    s: &[T],
    cn: usize,
    xtab: &[Taps<W, N>],
    out: &mut [W],
    load: impl Fn(T) -> W,
) where
    W: Default + Copy + Add<Output = W> + Mul<Output = W>,
{
    let cn = if CN == 0 { cn } else { CN };
    let cols = s.len() / cn;
    for (px, x) in out.chunks_exact_mut(cn).zip(xtab) {
        let w = &x.weights;
        if x.first >= 0 && x.first as usize + N <= cols {
            let s = &s[x.first as usize * cn..][..N * cn];
            for (c, d) in px.iter_mut().enumerate() {
                *d = sum_first_to_last::<W, N>(|k| load(s[k * cn + c]) * w[k]);
            }
        } else {
            let at: [usize; N] =
                core::array::from_fn(|k| clamp_index(x.first + k as i64, cols) * cn);
            for (c, d) in px.iter_mut().enumerate() {
                *d = (0..N).fold(W::default(), |sum, k| sum + load(s[at[k] + c]) * w[k]);
            }
        }
    }
}

// ---------------------------------------------------------------------------
//  Exact 2x downscale: INTER_AREA (resizeAreaFast_)
// ---------------------------------------------------------------------------

/// `resizeAreaFast_` for `scale_x == scale_y == 2`
/// ([`resize.cpp` L2863-L3013](https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/resize.cpp#L2863-L3013)).
fn area_fast_2x<T>(
    src: &Matrix<T>,
    depth: Depth,
    dw: usize,
    dh: usize,
    len: usize,
) -> Result<Matrix<T>>
where
    T: Default + Copy + Send + Sync + ToPrimitive + FromPrimitive,
{
    let cn = src.channels;
    Ok(match depth {
        Depth::F32 => {
            let ld = |v: T| v.to_f32().unwrap_or(0.0);
            // `ResizeAreaFastVec_SIMD_32f` (CV_SIMD128, the measured build) sums
            // `(a + b) + (c + d)` on whole 4-lane chunks: the first `w / 4 * 4` columns for one
            // channel, every column for four; the scalar loop of `resizeAreaFast_Invoker` does
            // the rest as `sum += S[ofs[0]] + S[ofs[1]] + S[ofs[2]] + S[ofs[3]]`
            // (https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/resize.cpp#L2801-L2850).
            let w = (src.cols / 2).min(dw) * cn;
            let simd_end = match cn {
                1 => w / 4 * 4,
                4 => w,
                _ => 0,
            };
            area_kernel(
                src,
                dw,
                dh,
                len,
                |j, a, b, c, d| {
                    let sum = if j < simd_end {
                        (ld(a) + ld(b)) + (ld(c) + ld(d))
                    } else {
                        ((ld(a) + ld(b)) + ld(c)) + ld(d)
                    };
                    T::from_f32(sum * 0.25).unwrap_or_default()
                },
                |px| {
                    let sum = px.iter().fold(0.0f32, |s, &v| s + ld(v));
                    T::from_f32(sum / px.len() as f32).unwrap_or_default()
                },
            )
        }
        Depth::F64 => {
            let ld = |v: T| v.to_f64().unwrap_or(0.0);
            area_kernel(
                src,
                dw,
                dh,
                len,
                // `ResizeAreaFastNoVec<double, double>`: the scalar loop only.
                |_, a, b, c, d| {
                    T::from_f64((((ld(a) + ld(b)) + ld(c)) + ld(d)) * 0.25).unwrap_or_default()
                },
                // `(float)sum/count`, even for double.
                |px| {
                    let sum = px.iter().fold(0.0f64, |s, &v| s + ld(v));
                    T::from_f32(sum as f32 / px.len() as f32).unwrap_or_default()
                },
            )
        }
        // u8 (WT = int), u16 and i16 (WT = float, exact for these sums).
        Depth::U8 | Depth::U16 | Depth::I16 => {
            let ld = |v: T| v.to_i32().unwrap_or(0);
            let store = move |v: f32| {
                match depth {
                    Depth::U8 => T::from_u8(u8::saturate_from_f32(v)),
                    Depth::U16 => T::from_u16(u16::saturate_from_f32(v)),
                    Depth::I16 => T::from_i16(i16::saturate_from_f32(v)),
                    Depth::I8 | Depth::I32 | Depth::F32 | Depth::F64 => None,
                }
                .unwrap_or_default()
            };
            // `ResizeAreaFastVec`: `(a + b + c + d + 2) >> 2` for 1, 3 and 4 channels.
            let fast_mode = matches!(cn, 1 | 3 | 4);
            area_kernel(
                src,
                dw,
                dh,
                len,
                |_, a, b, c, d| {
                    let sum = ld(a) + ld(b) + ld(c) + ld(d);
                    if fast_mode {
                        T::from_i32((sum + 2) >> 2).unwrap_or_default()
                    } else {
                        store(sum as f32 * 0.25)
                    }
                },
                |px| {
                    let sum: i32 = px.iter().map(|&v| ld(v)).sum();
                    store(sum as f32 / px.len() as f32)
                },
            )
        }
        Depth::I8 | Depth::I32 => return Err(no_linear_depth()),
    })
}

/// `resizeAreaFast_Invoker` with `scale_x == scale_y == 2`: `full(j, ...)` averages the whole
/// 2x2 window of row element `j` (`S0[i], S0[i + cn], S1[i], S1[i + cn]`), `partial` the pixels
/// of a window cut by the right or bottom edge, in row-major order.
fn area_kernel<T>(
    src: &Matrix<T>,
    dw: usize,
    dh: usize,
    len: usize,
    full: impl Fn(usize, T, T, T, T) -> T + Sync + Send,
    partial: impl Fn(&[T]) -> T + Sync + Send,
) -> Matrix<T>
where
    T: Default + Copy + Send + Sync,
{
    let cn = src.channels;
    let (sw, sh) = (src.cols, src.rows);
    let src_row_len = sw * cn;
    // `dwidth1`: the destination columns whose window lies inside the source.
    let full_cols = (sw / 2).min(dw);
    let mut data = vec![T::default(); len];
    for_each_row(&mut data, dw * cn, |dy, row| {
        let sy0 = dy * 2;
        if sy0 >= sh {
            return; // `D[dx] = 0`
        }
        let s0 = &src.data[sy0 * src_row_len..(sy0 + 1) * src_row_len];
        let w = if sy0 + 2 <= sh { full_cols } else { 0 };
        if w > 0 {
            let s1 = &src.data[(sy0 + 1) * src_row_len..(sy0 + 2) * src_row_len];
            for (j, d) in row[..w * cn].iter_mut().enumerate() {
                let i = (j / cn) * 2 * cn + j % cn;
                *d = full(j, s0[i], s0[i + cn], s1[i], s1[i + cn]);
            }
        }
        let mut px = Vec::with_capacity(4);
        for (j, d) in row.iter_mut().enumerate().skip(w * cn) {
            let sx0 = (j / cn) * 2 * cn + j % cn;
            px.clear();
            for sy in sy0..(sy0 + 2).min(sh) {
                let s = &src.data[sy * src_row_len..(sy + 1) * src_row_len];
                for sx in [sx0, sx0 + cn] {
                    if sx < src_row_len {
                        px.push(s[sx]);
                    }
                }
            }
            if !px.is_empty() {
                *d = partial(&px);
            }
        }
    });
    Matrix::from_vec(dh, dw, cn, data)
}

// ---------------------------------------------------------------------------
//  INTER_AREA: integer scales (resizeAreaFast_) and tables (resizeArea_)
// ---------------------------------------------------------------------------

/// `saturate_cast<T>(float)` for the depths of `INTER_AREA`, `INTER_CUBIC` and `INTER_LANCZOS4`.
fn store_f32<T: Default + FromPrimitive>(depth: Depth, v: f32) -> T {
    match depth {
        Depth::U8 => T::from_u8(u8::saturate_from_f32(v)),
        Depth::U16 => T::from_u16(u16::saturate_from_f32(v)),
        Depth::I16 => T::from_i16(i16::saturate_from_f32(v)),
        Depth::I8 | Depth::I32 | Depth::F32 | Depth::F64 => T::from_f32(v),
    }
    .unwrap_or_default()
}

/// `resizeAreaFast_` for integer scales other than 2 x 2
/// ([`resize.cpp` L2918-L3003](https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/resize.cpp#L2918-L3003)):
/// a whole window is `sum * (1.f / area)`, one cut by the border `(float)sum / count`.
fn area_fast<T>(
    src: &Matrix<T>,
    depth: Depth,
    scale: (usize, usize),
    dw: usize,
    dh: usize,
    len: usize,
) -> Result<Matrix<T>>
where
    T: Default + Copy + Send + Sync + ToPrimitive + FromPrimitive,
{
    let inv_area = 1.0 / (scale.0 as u64 * scale.1 as u64) as f32;
    let to_i32 = |v: T| v.to_i32().unwrap_or(0);
    let to_f32 = |v: T| v.to_f32().unwrap_or(0.0);
    let to_f64 = |v: T| v.to_f64().unwrap_or(0.0);
    let store = move |v: f32| store_f32(depth, v);
    let size = (dw, dh, len);
    check_area_ofs_bytes(scale.0, ALLOC_LIMIT)?;
    Ok(match depth {
        // WT = int; i64 here, so that no window overflows.
        Depth::U8 => area_fast_kernel(
            src,
            scale,
            size,
            |v| i64::from(to_i32(v)),
            |sum| store(sum as f32 * inv_area),
            |sum, count| store(sum as f32 / count as f32),
        ),
        // WT = float. OpenCV adds the four pixels of a group as `int`; their sum is exact in f32.
        Depth::U16 | Depth::I16 => area_fast_kernel(
            src,
            scale,
            size,
            to_f32,
            |sum| store(sum * inv_area),
            |sum, count| store(sum / count as f32),
        ),
        Depth::F32 => area_fast_kernel(
            src,
            scale,
            size,
            to_f32,
            |sum| store(sum * inv_area),
            |sum, count| store(sum / count as f32),
        ),
        Depth::F64 => area_fast_kernel(
            src,
            scale,
            size,
            to_f64,
            |sum: f64| T::from_f64(sum * f64::from(inv_area)).unwrap_or_default(),
            // `(float)sum / count`, even for double.
            |sum, count| store(sum as f32 / count as f32),
        ),
        Depth::I8 | Depth::I32 => return Err(no_linear_depth()),
    })
}

/// `resizeAreaFast_Invoker` with windows of `kx` x `ky` pixels and sums in `W`.
///
/// The pixels of a whole window are taken in row-major order, in groups of 4 that run over the ends
/// of its rows: the four are added first, then go to the sum, and the `area % 4` left are added one
/// by one. That is the unrolled loop of OpenCV
/// ([`resize.cpp` L2961-L2967](https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/resize.cpp#L2961-L2967)),
/// and the rounding of a float sum depends on it: do not add the pixels one by one. The pixels of a
/// window cut by the border are added one by one
/// ([L2973-L2993](https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/resize.cpp#L2973-L2993)).
fn area_fast_kernel<T, W>(
    src: &Matrix<T>,
    (kx, ky): (usize, usize),
    (dw, dh, len): (usize, usize, usize),
    load: impl Fn(T) -> W + Sync + Send,
    full: impl Fn(W) -> T + Sync + Send,
    partial: impl Fn(W, usize) -> T + Sync + Send,
) -> Matrix<T>
where
    T: Default + Copy + Send + Sync,
    W: Default + Copy + Add<Output = W>,
{
    let cn = src.channels;
    let (sw, sh) = (src.cols, src.rows);
    let src_row_len = sw * cn;
    // OpenCV's `ofs`, for the first 4 rows of a window only: they hold whole groups, so every 4 rows
    // use the same offsets, and the last `ky % 4` rows use the start of them.
    let ofs: Vec<usize> = (0..ky.min(4))
        .flat_map(|y| (0..kx).map(move |x| y * src_row_len + x * cn))
        .collect();
    let (fours, _) = ofs.as_chunks::<4>();
    let (last_fours, rest) = ofs[..ky % 4 * kx].as_chunks::<4>();
    let add_groups = |sum: W, groups: &[[usize; 4]], s: &[T]| {
        groups.iter().fold(sum, |sum, &[a, b, c, d]| {
            sum + (load(s[a]) + load(s[b]) + load(s[c]) + load(s[d]))
        })
    };
    let mut data = vec![T::default(); len];
    for_each_row(&mut data, dw * cn, |dy, row| {
        let sy0 = dy * ky;
        let window_rows = sy0.min(sh)..(sy0 + ky).min(sh);
        for (dx, px) in row.chunks_exact_mut(cn).enumerate() {
            let sx0 = dx * kx;
            let cols = sx0.min(sw)..(sx0 + kx).min(sw);
            let count = window_rows.len() * cols.len();
            if count == 0 {
                continue; // `D[dx] = 0`
            }
            let whole = window_rows.len() == ky && cols.len() == kx;
            let start = sy0 * src_row_len + sx0 * cn;
            for (k, d) in px.iter_mut().enumerate() {
                let mut sum = W::default();
                *d = if whole {
                    let mut at = start + k;
                    for _ in 0..ky / 4 {
                        sum = add_groups(sum, fours, &src.data[at..]);
                        at += 4 * src_row_len;
                    }
                    let s = &src.data[at.min(src.data.len())..];
                    sum = add_groups(sum, last_fours, s);
                    for &o in rest {
                        sum = sum + load(s[o]);
                    }
                    full(sum)
                } else {
                    for sy in window_rows.clone() {
                        for sx in cols.clone() {
                            sum = sum + load(src.data[sy * src_row_len + sx * cn + k]);
                        }
                    }
                    partial(sum, count)
                };
            }
        }
    });
    Matrix::from_vec(dh, dw, cn, data)
}

/// `DecimateAlpha`: source index `si` counts for `alpha` in output index `di`.
struct AreaCell<W> {
    si: usize,
    di: usize,
    alpha: W,
}

/// `computeResizeAreaTab`
/// ([`resize.cpp` L3278-L3317](https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/resize.cpp#L3278-L3317))
/// for a side of `n` pixels resized to `d`, with a `scale` of at least 1: the source pixels each
/// output pixel covers, in order, with their weights. `coef` converts the weights to the work type.
///
/// OpenCV asserts that a table has at most `2 * n` cells and that no output pixel is without one.
/// Both hold for `scale >= 1`:
/// * a source pixel is in at most two output pixels, because an output pixel is at least as wide;
/// * an output pixel covers `scale` source pixels and drops at most 0.001 at each end. Only the last
///   one can cover less, when the size comes from a factor `f = 1 / scale`: `d` is `n * f` rounded,
///   at most `n * f + 0.5`, so it still covers `n - (d - 1) * scale >= scale / 2` pixels, half a
///   pixel or more.
///
/// So there is nothing to return an error for. Nothing here panics if they did not hold either: the
/// table is a `Vec`, and an output row without cells would stay 0.
fn area_table<W>(n: usize, d: usize, scale: f64, coef: impl Fn(f32) -> W) -> Vec<AreaCell<W>> {
    let mut tab = Vec::with_capacity(2 * n);
    let mut push = |si, di, alpha: f64| {
        tab.push(AreaCell {
            si,
            di,
            alpha: coef(alpha as f32),
        });
    };
    for di in 0..d {
        let start = di as f64 * scale;
        let end = start + scale;
        let width = scale.min(n as f64 - start);
        let s2 = (end.floor() as usize).min(n - 1);
        let s1 = (start.ceil() as usize).min(s2);
        // `s1 >= 1` here, because `start >= 0`.
        if s1 as f64 - start > 1e-3 {
            push(s1 - 1, di, (s1 as f64 - start) / width);
        }
        for si in s1..s2 {
            push(si, di, 1.0 / width);
        }
        if end - s2 as f64 > 1e-3 {
            push(s2, di, (end - s2 as f64).min(1.0).min(width) / width);
        }
    }
    tab
}

/// `resizeArea_`
/// ([`resize.cpp` L3987-L4011](https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/resize.cpp#L3987-L4011)):
/// at most 4 channels, `f32` sums (`f64` for `f64`).
fn area_tables<T>(
    src: &Matrix<T>,
    depth: Depth,
    dw: usize,
    dh: usize,
    len: usize,
    scale_x: f64,
    scale_y: f64,
) -> Result<Matrix<T>>
where
    T: Default + Copy + Send + Sync + ToPrimitive + FromPrimitive,
{
    if src.channels > 4 {
        return Err(PureCvError::InvalidInput(format!(
            "resize: INTER_AREA with scales that are not integers takes at most 4 channels, got {}",
            src.channels
        )));
    }
    check_area_table_bytes(
        (src.cols, src.rows),
        (dw, dh),
        src.channels,
        core::mem::size_of::<T>(),
        ALLOC_LIMIT,
    )?;
    Ok(match depth {
        Depth::U8 | Depth::U16 | Depth::I16 | Depth::F32 => area_tables_kernel(
            src,
            &area_table(src.cols, dw, scale_x, |a| a),
            &area_table(src.rows, dh, scale_y, |a| a),
            (dw, dh, len),
            |v: T| v.to_f32().unwrap_or(0.0),
            |v| store_f32(depth, v),
        ),
        Depth::F64 => area_tables_kernel(
            src,
            &area_table(src.cols, dw, scale_x, f64::from),
            &area_table(src.rows, dh, scale_y, f64::from),
            (dw, dh, len),
            |v: T| v.to_f64().unwrap_or(0.0),
            |v| T::from_f64(v).unwrap_or_default(),
        ),
        Depth::I8 | Depth::I32 => return Err(no_linear_depth()),
    })
}

/// `ResizeArea_Invoker`
/// ([`resize.cpp` L3127-L3248](https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/resize.cpp#L3127-L3248)):
/// each source row of an output row is reduced along x into `buf`, then added to `sum` with its
/// weight.
///
/// Every output row starts from `beta * buf`, so the result does not depend on the threads.
/// OpenCV does the same, except in the first row of each block of rows a thread takes, which it adds
/// to a row of zeros (L3156-L3157): the same value, but `0.0` where every product is `-0.0`.
fn area_tables_kernel<T, W>(
    src: &Matrix<T>,
    xtab: &[AreaCell<W>],
    ytab: &[AreaCell<W>],
    (dw, dh, len): (usize, usize, usize),
    load: impl Fn(T) -> W + Sync + Send,
    store: impl Fn(W) -> T + Sync + Send,
) -> Matrix<T>
where
    T: Default + Copy + Send + Sync,
    W: Default + Copy + Send + Sync + Add<Output = W> + Mul<Output = W>,
{
    let cn = src.channels;
    let src_row_len = src.cols * cn;
    // `tabofs`: the cells of output row `dy` are `ytab[tabofs[dy]..tabofs[dy + 1]]`.
    let tabofs: Vec<usize> = (0..=dh)
        .map(|dy| ytab.partition_point(|cell| cell.di < dy))
        .collect();
    let mut data = vec![T::default(); len];
    let work_rows = || (vec![W::default(); dw * cn], vec![W::default(); dw * cn]);
    for_each_row_init(&mut data, dw * cn, work_rows, |(buf, sum), dy, row| {
        let cells = &ytab[tabofs[dy]..tabofs[dy + 1]];
        if cells.is_empty() {
            return; // `sum` may hold an earlier row.
        }
        for (j, cell) in cells.iter().enumerate() {
            let s = &src.data[cell.si * src_row_len..(cell.si + 1) * src_row_len];
            match cn {
                1 => reduce_row::<T, W, 1>(s, xtab, buf, &load),
                2 => reduce_row::<T, W, 2>(s, xtab, buf, &load),
                3 => reduce_row::<T, W, 3>(s, xtab, buf, &load),
                _ => reduce_row::<T, W, 4>(s, xtab, buf, &load),
            }
            let beta = cell.alpha;
            if j == 0 {
                for (o, &b) in sum.iter_mut().zip(&*buf) {
                    *o = beta * b;
                }
            } else {
                for (o, &b) in sum.iter_mut().zip(&*buf) {
                    *o = *o + beta * b;
                }
            }
        }
        for (d, &v) in row.iter_mut().zip(&*sum) {
            *d = store(v);
        }
    });
    Matrix::from_vec(dh, dw, cn, data)
}

/// The horizontal pass of `ResizeArea_Invoker` for `CN` channels
/// ([`resize.cpp` L3166-L3212](https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/resize.cpp#L3166-L3212)).
fn reduce_row<T: Copy, W, const CN: usize>(
    s: &[T],
    xtab: &[AreaCell<W>],
    buf: &mut [W],
    load: impl Fn(T) -> W,
) where
    W: Default + Copy + Add<Output = W> + Mul<Output = W>,
{
    buf.fill(W::default());
    let (s, _) = s.as_chunks::<CN>();
    let (buf, _) = buf.as_chunks_mut::<CN>();
    for x in xtab {
        let (s, b) = (&s[x.si], &mut buf[x.di]);
        *b = core::array::from_fn(|k| b[k] + load(s[k]) * x.alpha);
    }
}
