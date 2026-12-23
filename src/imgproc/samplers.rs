/*
 *  samplers.rs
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

//! Sampling of an image at sub-pixel positions, mirroring OpenCV's `samplers.cpp`.

use alloc::{format, vec::Vec};
use core::any::Any;
use core::ops::{Add, Mul};
#[allow(unused_imports)]
use num_traits::Float;

use crate::core::error::{PureCvError, Result};
use crate::core::saturate::round_half_even;
use crate::core::types::{Point2f, Size2i};
use crate::core::Matrix;
use crate::imgproc::depth::{depth_of, Depth};
use crate::imgproc::feature::CornerPixels;

/// Where a patch starts: its first pixel in the image, and the fraction of a pixel after it, which
/// is the weight of the next column (`a`) and row (`b`).
struct PatchOrigin {
    left: i64,
    top: i64,
    a: f32,
    b: f32,
}

/// Extracts a patch around a sub-pixel centre, with bilinear interpolation.
///
/// The pixel `(x, y)` of the patch is the one of the image at
/// `(x + center.x - (patch_size.width - 1) / 2, y + center.y - (patch_size.height - 1) / 2)`.
/// Pixels outside the image replicate its border, so the patch can be partly or fully outside, or
/// larger than the image. Each channel is sampled on its own.
///
/// `S` is the depth of the image and `D` the one of the patch, OpenCV's `patchType`:
///
/// | `S`   | `D`   | arithmetic                                  |
/// |-------|-------|---------------------------------------------|
/// | `u8`  | `u8`  | 16-bit fixed-point weights; halves round up |
/// | `u8`  | `f32` | `f32`, not rounded to integers              |
/// | `f32` | `f32` | `f32`                                       |
///
/// # OpenCV parity
///
/// A port of OpenCV 4.10.0's `getRectSubPix`
/// (<https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/samplers.cpp#L365-L421>),
/// with the values of its generic CPU path, bit for bit.
///
/// * The `u8` patch is not the `f32` one rounded to the nearest even: 0.5 gives 1 and 2.5 gives 3
///   ([`cast_8u`](https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/samplers.cpp#L107-L115)).
/// * From `u8` to `f32` with one channel, a patch inside the image takes a weight of at least
///   0.0001 from the next column, so whole-pixel positions do not give whole values
///   ([L219-L268](https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/samplers.cpp#L219-L268)).
///
/// A stock `cv2` uses Intel IPP for one channel, and its patches differ from that path and from
/// purecv; `cv2.ipp.setUseIPP(False)` gives the values above:
///
/// * Past the top right corner of the image IPP gives wrong border pixels, which can be off by
///   more than 100 levels. From `u8` to `u8` it also does so for a patch wholly to the left of the
///   image and past its top or bottom.
/// * From `u8` to `f32` at whole-pixel positions it has no weight of 0.0001, so whole values
///   stay whole. The difference is at most about 0.026.
/// * Elsewhere, `u8` patches can differ by 1 and `f32` ones in the last bits.
///
/// Two differences from OpenCV: its result is undefined (it can read outside the image) for an empty
/// image, and for a centre that is not finite or so far away that the first column or row of the
/// patch is not an `i32`. Both are errors here.
///
/// # Arguments
/// * `image`      — Image of 1 or 3 channels, `u8` or `f32`.
/// * `patch_size` — Size of the patch. A side of 0 gives an empty patch.
/// * `center`     — Centre of the patch in the image; it can be outside.
///
/// # Errors
///
/// `InvalidInput`, where OpenCV raises an error: another number of channels, another pair of
/// depths, a negative side, and a patch too large to allocate. Also in the two undefined cases
/// above, and when the image has less data than its size needs.
///
/// # Example
///
/// ```
/// use purecv::core::{Matrix, Point2f, Size2i};
/// use purecv::imgproc::get_rect_sub_pix;
///
/// let image = Matrix::from_vec(1, 5, 1, vec![0u8, 1, 2, 3, 4]);
/// let (size, center) = (Size2i::new(3, 1), Point2f::new(1.5, 0.0));
///
/// // The second type is the depth of the patch.
/// let patch = get_rect_sub_pix::<u8, f32>(&image, size, center).unwrap();
/// assert_eq!(patch.data, [0.5, 1.5, 2.5]);
///
/// let patch = get_rect_sub_pix::<u8, u8>(&image, size, center).unwrap();
/// assert_eq!(patch.data, [1, 2, 3]);
/// ```
pub fn get_rect_sub_pix<S, D>(
    image: &Matrix<S>,
    patch_size: Size2i,
    center: Point2f,
) -> Result<Matrix<D>>
where
    S: 'static,
    D: Default + Clone + 'static,
{
    let error = |what: &str| PureCvError::InvalidInput(format!("get_rect_sub_pix: {what}"));
    let cn = image.channels;
    if cn != 1 && cn != 3 {
        return Err(error("the image must have 1 or 3 channels"));
    }
    if !matches!(
        (depth_of::<S>(), depth_of::<D>()),
        (Some(Depth::U8), Some(Depth::U8 | Depth::F32)) | (Some(Depth::F32), Some(Depth::F32))
    ) {
        return Err(error(
            "only u8 to u8, u8 to f32 and f32 to f32 are supported",
        ));
    }
    let len = image.rows.checked_mul(image.cols);
    let len = len.and_then(|len| len.checked_mul(cn));
    let pixels = len.and_then(|len| image.data.get(..len));
    let Some(pixels) = pixels.filter(|pixels| !pixels.is_empty()) else {
        return Err(error(
            "the image must have rows * cols * channels elements, and not be empty",
        ));
    };
    let (Ok(cols), Ok(rows)) = (
        usize::try_from(patch_size.width),
        usize::try_from(patch_size.height),
    ) else {
        return Err(error("the size of the patch must not be negative"));
    };
    let (Some((left, a)), Some((top, b))) = (
        checked_origin(center.x, patch_size.width),
        checked_origin(center.y, patch_size.height),
    ) else {
        return Err(error("the patch must start at a finite position in i32"));
    };
    let origin = PatchOrigin { left, top, a, b };

    let too_large = || error("the patch is too large to allocate");
    let len = rows.checked_mul(cols).and_then(|len| len.checked_mul(cn));
    let len = len.ok_or_else(too_large)?;
    let mut data = Vec::new();
    data.try_reserve_exact(len).map_err(|_| too_large())?;
    data.resize(len, D::default());
    let mut patch = Matrix::from_vec(rows, cols, cn, data);
    if len == 0 {
        return Ok(patch);
    }

    // `pixels` is a prefix of `image.data`, which is a `Vec` of the same type.
    let (len, stride) = (pixels.len(), image.cols);
    let (src, dst): (&dyn Any, &mut dyn Any) = (&image.data, &mut patch.data);
    if let Some(src) = src.downcast_ref::<Vec<f32>>() {
        if let Some(dst) = dst.downcast_mut::<Vec<f32>>() {
            sample_f32(&src[..len], stride, cn, &origin, cols, dst);
        }
    } else if let Some(src) = src.downcast_ref::<Vec<u8>>() {
        let src = &src[..len];
        if let Some(dst) = dst.downcast_mut::<Vec<f32>>() {
            if cn != 1 || !rect_sub_pix_inside_u8(src, stride, &origin, cols, dst) {
                sample_f32(src, stride, cn, &origin, cols, dst);
            }
        } else if let Some(dst) = dst.downcast_mut::<Vec<u8>>() {
            // `scale_fixpt` rounds the weights with cvRound, half to even. `cast_8u` adds a half
            // and shifts, so a half of the result rounds up: it is no cvRound of the f32 patch.
            // https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/samplers.cpp#L105-L115
            let scale = |w: f32| round_half_even(w as f64 * 65536.0) as i32;
            let cast = |v: i32| ((v + (1 << 15)) >> 16) as u8;
            if cn == 1 {
                rect_sub_pix::<_, _, _, 1>(src, stride, &origin, cols, dst, scale, cast);
            } else {
                rect_sub_pix::<_, _, _, 3>(src, stride, &origin, cols, dst, scale, cast);
            }
        }
    }
    Ok(patch)
}

/// The first pixel of a patch of `size >= 0` pixels along one axis, and the fraction of a pixel after
/// it. `None` when OpenCV's `cvFloor` would overflow `int`, also for a NaN.
fn checked_origin(center: f32, size: i32) -> Option<(i64, f32)> {
    let start = center - (size - 1) as f32 * 0.5;
    let first = start.floor();
    let in_i32 = (-2147483648.0..2147483648.0).contains(&first);
    // As OpenCV, subtract the integer: a `start` of -0.0 stays -0.0, while -0.0 - -0.0 is 0.0.
    let first = first as i64;
    in_i32.then_some((first, start - first as f32))
}

/// [`rect_sub_pix`] to `CV_32F`, with 1 or 3 channels.
fn sample_f32<S: Copy + Into<f32>>(
    src: &[S],
    cols: usize,
    channels: usize,
    origin: &PatchOrigin,
    patch_cols: usize,
    patch: &mut [f32],
) {
    if channels == 1 {
        rect_sub_pix::<_, _, _, 1>(src, cols, origin, patch_cols, patch, |w| w, |v| v);
    } else {
        rect_sub_pix::<_, _, _, 3>(src, cols, origin, patch_cols, patch, |w| w, |v| v);
    }
}

/// The patches of `corner_sub_pix`: [`get_rect_sub_pix`] from one channel to `CV_32F`, into a
/// `patch` of `patch_cols` columns that the caller keeps. `src` has `cols` columns.
///
/// `corner_sub_pix` has checked the image, the window and the centre.
///
/// <https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/samplers.cpp#L365-L421>
pub(crate) fn sample_patch(
    src: &CornerPixels,
    cols: usize,
    center: Point2f,
    patch_cols: usize,
    patch: &mut [f32],
) {
    if patch_cols == 0 {
        return;
    }
    let (left, a) = patch_origin(center.x, patch_cols);
    let (top, b) = patch_origin(center.y, patch.len() / patch_cols);
    let origin = PatchOrigin { left, top, a, b };
    match src {
        CornerPixels::U8(data) => {
            if !rect_sub_pix_inside_u8(data, cols, &origin, patch_cols, patch) {
                sample_f32(data, cols, 1, &origin, patch_cols, patch);
            }
        }
        CornerPixels::F32(data) => sample_f32(data, cols, 1, &origin, patch_cols, patch),
    }
}

/// [`checked_origin`] for a centre known to be near the image.
fn patch_origin(center: f32, size: usize) -> (i64, f32) {
    let start = center - (size as f32 - 1.0) * 0.5;
    let first = start.floor() as i32;
    (first as i64, start - first as f32)
}

/// OpenCV's `getRectSubPix_Cn_<_Tp, _DTp, _WTp, ScaleOp, CastOp>` with its `adjustRect`, for `CN`
/// channels: `scale` makes a weight of type `W`, and `cast` a pixel from the weighted sum.
///
/// <https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/samplers.cpp#L48-L216>
fn rect_sub_pix<S, D, W, const CN: usize>(
    src: &[S],
    cols: usize,
    origin: &PatchOrigin,
    patch_cols: usize,
    patch: &mut [D],
    scale: impl Fn(f32) -> W,
    cast: impl Fn(W) -> D,
) where
    S: Copy + Into<W>,
    D: Copy,
    W: Copy + Add<Output = W> + Mul<Output = W>,
{
    let stride = cols * CN;
    if stride == 0 || patch_cols == 0 || src.len() < stride {
        // Leaves the patch as it is. The callers have checked the image and the patch.
        return;
    }
    let (last_col, last_row) = (cols as i64 - 1, (src.len() / stride) as i64 - 1);
    let &PatchOrigin { left, top, a, b } = origin;
    let (a11, a12) = (scale((1.0 - a) * (1.0 - b)), scale(a * (1.0 - b)));
    let (a21, a22) = (scale((1.0 - a) * b), scale(a * b));
    let (b1, b2) = (scale(1.0 - b), scale(b));

    // The columns of the patch with two image columns to interpolate, first..end. Those before
    // take the first image column, and those after the last one.
    let width = patch_cols as i64;
    let first = (-left).clamp(0, width);
    let end = (last_col - left).clamp(first, width);
    let image_col = (left + first).clamp(0, last_col) as usize;
    let (first, end) = (first as usize * CN, end as usize * CN);

    for (y, out) in patch.chunks_exact_mut(patch_cols * CN).enumerate() {
        let y = top + y as i64;
        // Outside the image both rows are the one of the border.
        let inside = (0..last_row).contains(&y);
        let start = y.clamp(0, last_row) as usize * stride;
        let row = &src[start..start + stride];
        let below = if inside {
            &src[start + stride..start + 2 * stride]
        } else {
            row
        };
        let border = |x: usize| -> [D; CN] {
            let x = x * CN;
            core::array::from_fn(|c| cast(row[x + c].into() * b1 + below[x + c].into() * b2))
        };
        out[..first].as_chunks_mut().0.fill(border(0));
        out[end..].as_chunks_mut().0.fill(border(cols - 1));
        // Each window goes from a value to the one of the same channel in the next pixel.
        let pixels = row[image_col * CN..]
            .windows(CN + 1)
            .zip(below[image_col * CN..].windows(CN + 1));
        for (d, (r, s)) in out[first..end].iter_mut().zip(pixels) {
            *d = cast(
                r[0].into() * a11 + r[CN].into() * a12 + s[0].into() * a21 + s[CN].into() * a22,
            );
        }
    }
}

/// OpenCV's `getRectSubPix_8u32f` for a patch inside the image: each column reuses the products
/// of the one before, with a column weight of at least 0.0001. `false` for other patches.
///
/// <https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/samplers.cpp#L219-L268>
fn rect_sub_pix_inside_u8(
    src: &[u8],
    cols: usize,
    origin: &PatchOrigin,
    patch_cols: usize,
    patch: &mut [f32],
) -> bool {
    if cols == 0 || patch_cols == 0 {
        return false;
    }
    let (rows, patch_rows) = (src.len() / cols, patch.len() / patch_cols);
    let &PatchOrigin { left, top, a, b } = origin;
    if left < 0
        || left + patch_cols as i64 >= cols as i64
        || top < 0
        || top + patch_rows as i64 >= rows as i64
    {
        return false;
    }
    let a = if a < 0.0001 { 0.0001 } else { a };
    let (a12, a22) = (a * (1.0 - b), a * b);
    let (b1, b2) = (1.0 - b, b);
    let s = (1.0 - a as f64) / a as f64;

    let (left, top) = (left as usize, top as usize);
    for (y, out) in patch.chunks_exact_mut(patch_cols).enumerate() {
        let start = (top + y) * cols + left;
        let row = &src[start..start + patch_cols + 1];
        let below = &src[start + cols..start + cols + patch_cols + 1];
        let mut prev = (1.0 - a) * (b1 * row[0] as f32 + b2 * below[0] as f32);
        for ((d, &r), &s1) in out.iter_mut().zip(&row[1..]).zip(&below[1..]) {
            let t = a12 * r as f32 + a22 * s1 as f32;
            *d = prev + t;
            prev = (t as f64 * s) as f32;
        }
    }
    true
}
