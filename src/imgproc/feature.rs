/*
 *  feature.rs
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

//! Corner and feature detection functions mirroring OpenCV's `imgproc` feature API.
//!
//! The functions form the following natural pipeline:
//!
//! ```text
//! Sobel or Scharr derivatives
//!     ↓
//! corner_eigen_vals_and_vecs  ← structure tensor Ixx, Ixy, Iyy
//!     ↓                 ↘
//! corner_min_eigen_val   corner_harris
//!     ↘                 ↙
//!     good_features_to_track   ← outputs Vec<Point2f>; `_with` adds a mask and the responses
//!           ↓
//!      corner_sub_pix           ← sub-pixel refinement, from the image itself
//! ```
//!
//! `pre_corner_detect` is an independent simpler map using first + second derivatives.
//!
//! All of them accept `u8` and `f32` images of one channel. The four response functions scale
//! their values as OpenCV does: each describes its factor. The response of a `u8` image is the
//! one of the same image with intensities in `[0, 1]`.

use alloc::{format, vec, vec::Vec};
use core::any::Any;
#[allow(unused_imports)]
use num_traits::Float;

use crate::core::error::{PureCvError, Result};
use crate::core::saturate::round_half_even;
use crate::core::types::{BorderTypes, Point2f, Size2i, TermCriteria, TermType};
use crate::core::utils::border_interpolate;
use crate::core::Matrix;
use crate::imgproc::depth::{depth_of, Depth};
use crate::imgproc::derivatives::{
    column_filter_row_f32, row_filter_f32, scaled_deriv_kernels_f32,
};
use num_traits::{FromPrimitive, NumCast, ToPrimitive};

#[cfg(not(feature = "parallel"))]
use crate::core::utils::ParIterFallback;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

/// OpenCV's `eigen2x2`: `(λ1, λ2, x1, y1, x2, y2)` of the symmetric matrix `[a, b; b, c]`, with
/// λ1 ≥ λ2, computed in `f64`. A matrix close to zero gives short or null eigenvectors.
///
/// <https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/corner.cpp#L158-L213>
#[inline]
fn eigen_2x2(a: f32, b: f32, c: f32) -> [f32; 6] {
    let (a, b, c) = (a as f64, b as f64, c as f64);
    let u = (a + c) * 0.5;
    let v = ((a - c) * (a - c) * 0.25 + b * b).sqrt();
    let (l1, l2) = (u + v, u - v);

    let vector = |l: f64| -> (f32, f32) {
        let mut x = b;
        let mut y = l - a;
        if x.abs() + y.abs() < 1e-4 {
            y = b;
            x = l - c;
            let e = x.abs() + y.abs();
            if e < 1e-4 {
                let e = 1.0 / (e + f32::EPSILON as f64);
                x *= e;
                y *= e;
            }
        }
        let d = 1.0 / (x * x + y * y + f64::EPSILON).sqrt();
        ((x * d) as f32, (y * d) as f32)
    };
    let ((x1, y1), (x2, y2)) = (vector(l1), vector(l2));
    [l1 as f32, l2 as f32, x1, y1, x2, y2]
}

/// The pixels of an image of a depth the corner functions accept.
pub(crate) enum CornerPixels<'a> {
    U8(&'a [u8]),
    F32(&'a [f32]),
}

/// Checks `src` as OpenCV does: `CV_8UC1` or `CV_32FC1`, not empty.
fn corner_pixels<'a, T: 'static>(src: &'a Matrix<T>, name: &str) -> Result<CornerPixels<'a>> {
    let len = match src.rows.checked_mul(src.cols) {
        Some(len) if len > 0 && len <= src.data.len() => len,
        _ => {
            return Err(PureCvError::InvalidInput(format!(
                "{name} needs a non-empty image with rows * cols elements"
            )))
        }
    };
    let image: &dyn Any = src;
    let pixels = match depth_of::<T>() {
        Some(Depth::U8) if src.channels == 1 => image
            .downcast_ref::<Matrix<u8>>()
            .map(|m| CornerPixels::U8(&m.data[..len])),
        Some(Depth::F32) if src.channels == 1 => image
            .downcast_ref::<Matrix<f32>>()
            .map(|m| CornerPixels::F32(&m.data[..len])),
        _ => None,
    };
    pixels.ok_or_else(|| {
        PureCvError::InvalidInput(format!(
            "{name} only supports single-channel u8 and f32 images"
        ))
    })
}

impl CornerPixels<'_> {
    fn row_filter(&self, cols: usize, kernel: &[f32], border_type: BorderTypes) -> Vec<f32> {
        match self {
            Self::U8(data) => row_filter_f32(data, cols, kernel, border_type),
            Self::F32(data) => row_filter_f32(data, cols, kernel, border_type),
        }
    }
}

/// OpenCV's `getRectSubPix` from one channel to `CV_32F`: the `patch` of `patch_cols` columns
/// centred on `center`, with bilinear weights. Pixels outside the image of `cols` columns
/// replicate its border.
///
/// <https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/samplers.cpp#L365-L421>
pub(crate) fn get_rect_sub_pix(
    src: &CornerPixels,
    cols: usize,
    center: Point2f,
    patch_cols: usize,
    patch: &mut [f32],
) {
    match src {
        CornerPixels::U8(data) => {
            if !rect_sub_pix_inside_u8(data, cols, center, patch_cols, patch) {
                rect_sub_pix(data, cols, center, patch_cols, patch);
            }
        }
        CornerPixels::F32(data) => rect_sub_pix(data, cols, center, patch_cols, patch),
    }
}

/// The first pixel of a patch along one axis, and the fraction of a pixel after it.
fn patch_origin(center: f32, size: usize) -> (i64, f32) {
    let start = center - (size as f32 - 1.0) * 0.5;
    let first = start.floor() as i32;
    (first as i64, start - first as f32)
}

/// OpenCV's `getRectSubPix_Cn_<_Tp, float, float>` with its `adjustRect`.
///
/// <https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/samplers.cpp#L48-L216>
fn rect_sub_pix<T: Copy + Into<f32>>(
    src: &[T],
    cols: usize,
    center: Point2f,
    patch_cols: usize,
    patch: &mut [f32],
) {
    if cols == 0 || patch_cols == 0 || src.len() < cols {
        // Leaves the patch as it is. `corner_sub_pix` never gets here: it has checked the image
        // and the window. A public function would have to return an error.
        return;
    }
    let (last_col, last_row) = (cols as i64 - 1, (src.len() / cols) as i64 - 1);
    let (left, a) = patch_origin(center.x, patch_cols);
    let (top, b) = patch_origin(center.y, patch.len() / patch_cols);
    let (a11, a12) = ((1.0 - a) * (1.0 - b), a * (1.0 - b));
    let (a21, a22) = ((1.0 - a) * b, a * b);
    let (b1, b2) = (1.0 - b, b);

    // The columns of the patch with two image columns to interpolate, first..end. Those before
    // take the first image column, and those after the last one.
    let width = patch_cols as i64;
    let first = (-left).clamp(0, width);
    let end = (last_col - left).clamp(first, width);
    let image_col = (left + first).clamp(0, last_col) as usize;
    let (first, end) = (first as usize, end as usize);

    for (y, out) in patch.chunks_exact_mut(patch_cols).enumerate() {
        let y = top + y as i64;
        // Outside the image both rows are the one of the border.
        let inside = (0..last_row).contains(&y);
        let start = y.clamp(0, last_row) as usize * cols;
        let row = &src[start..start + cols];
        let below = if inside {
            &src[start + cols..start + 2 * cols]
        } else {
            row
        };
        let border = |x: usize| row[x].into() * b1 + below[x].into() * b2;
        out[..first].fill(border(0));
        out[end..].fill(border(cols - 1));
        let pixels = row[image_col..]
            .windows(2)
            .zip(below[image_col..].windows(2));
        for (d, (r, s)) in out[first..end].iter_mut().zip(pixels) {
            *d = r[0].into() * a11 + r[1].into() * a12 + s[0].into() * a21 + s[1].into() * a22;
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
    center: Point2f,
    patch_cols: usize,
    patch: &mut [f32],
) -> bool {
    if cols == 0 || patch_cols == 0 {
        return false;
    }
    let (rows, patch_rows) = (src.len() / cols, patch.len() / patch_cols);
    let (left, a) = patch_origin(center.x, patch_cols);
    let (top, b) = patch_origin(center.y, patch_rows);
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

/// OpenCV's `Rect(0, 0, cols, rows).contains(p)` for a `Point2f`: the point is converted to
/// integers first, rounding half to even, so that -0.5 is inside. A NaN is outside.
///
/// <https://github.com/opencv/opencv/blob/4.10.0/modules/core/include/opencv2/core/types.hpp#L1224-L1227>
fn contains_rounded(p: Point2f, rows: usize, cols: usize) -> bool {
    let inside = |v: f32, size: usize| {
        let v = round_half_even(v as f64);
        v >= 0.0 && v < size as f64
    };
    inside(p.x, cols) && inside(p.y, rows)
}

/// The window weights of `cornerSubPix`: a Gaussian, and 0 in the zero zone.
///
/// The exponentials are rounded from `f64`, so that they do not depend on the platform.
/// OpenCV calls the C library's `expf`; the Windows one gives the same values for every window
/// up to 100, and differs in the last bit of a few for larger ones.
///
/// <https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/cornersubpix.cpp#L71-L93>
fn sub_pix_mask(win: (usize, usize), zero_zone: Size2i) -> Vec<f32> {
    let gauss = |half: usize| -> Vec<f32> {
        (0..=2 * half)
            .map(|i| {
                let v = (i as f32 - half as f32) / half as f32;
                (-(v * v) as f64).exp() as f32
            })
            .collect()
    };
    let (gauss_x, gauss_y) = (gauss(win.0), gauss(win.1));
    let mut mask: Vec<f32> = gauss_y
        .iter()
        .flat_map(|vy| gauss_x.iter().map(move |vx| vy * vx))
        .collect();
    if let (Ok(w), Ok(h)) = (
        usize::try_from(zero_zone.width),
        usize::try_from(zero_zone.height),
    ) {
        if w < win.0 && h < win.1 {
            let rows = mask.chunks_exact_mut(gauss_x.len());
            for row in rows.skip(win.1 - h).take(2 * h + 1) {
                row[win.0 - w..=win.0 + w].fill(0.0);
            }
        }
    }
    mask
}

/// The sums of `block` consecutive values of a row, as OpenCV's `RowSum<float, double>`.
///
/// Blocks of 3 and 5 add the terms of each sum; the others update a running sum, whose
/// rounding errors OpenCV keeps too.
///
/// <https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/box_filter.simd.hpp#L64-L172>
fn row_sum(row: &[f32], block: i32, border_type: BorderTypes, dst: &mut [f64]) {
    let cols = row.len() as i32;
    let anchor = block / 2;
    let at = |x: i32| -> f64 {
        let x = border_interpolate(x, cols, border_type);
        usize::try_from(x).map_or(0.0, |x| row[x] as f64)
    };
    if block == 3 || block == 5 {
        let terms = |x: usize| {
            let first = x as i32 - anchor;
            (1..block).fold(at(first), |sum, k| sum + at(first + k))
        };
        let half = anchor as usize;
        let inside = dst.len().saturating_sub(half);
        for x in (0..half.min(dst.len())).chain(inside.max(half)..dst.len()) {
            dst[x] = terms(x);
        }
        let inner = dst.iter_mut().skip(half);
        if block == 3 {
            for (d, w) in inner.zip(row.windows(3)) {
                *d = w[0] as f64 + w[1] as f64 + w[2] as f64;
            }
        } else {
            for (d, w) in inner.zip(row.windows(5)) {
                *d = w[0] as f64 + w[1] as f64 + w[2] as f64 + w[3] as f64 + w[4] as f64;
            }
        }
        return;
    }
    let mut sum = (0..block).fold(0.0, |sum, k| sum + at(k - anchor));
    for (x, d) in dst.iter_mut().enumerate() {
        *d = sum;
        let x = x as i32;
        if x + 1 < cols {
            sum += at(x - anchor + block) - at(x - anchor);
        }
    }
}

/// OpenCV's `cornerEigenValsVecs` up to its box filter: the block sums of `dx²`, `dx·dy` and
/// `dy²` of the scaled derivatives, as three planes of `rows * cols` values.
///
/// <https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/corner.cpp#L237-L314>
fn structure_tensor<T: 'static>(
    src: &Matrix<T>,
    block_size: i32,
    ksize: i32,
    border_type: BorderTypes,
    name: &str,
) -> Result<Vec<f32>> {
    let pixels = corner_pixels(src, name)?;
    if block_size < 1 {
        return Err(PureCvError::InvalidInput(format!(
            "{name}: block_size must be positive"
        )));
    }
    // Checked by the kernels below; a shift by more than 30 would overflow.
    let aperture = if ksize > 0 { ksize.min(31) } else { 3 };
    let mut scale = (1i32 << (aperture - 1)) as f64 * block_size as f64;
    if ksize < 0 {
        scale *= 2.0;
    }
    if matches!(pixels, CornerPixels::U8(_)) {
        scale *= 255.0;
    }
    let scale = 1.0 / scale;
    let (dx_kx, dx_ky) = scaled_deriv_kernels_f32(1, 0, ksize, scale)?;
    let (dy_kx, dy_ky) = scaled_deriv_kernels_f32(0, 1, ksize, scale)?;

    let (rows, cols) = (src.rows, src.cols);
    let dx_rows = pixels.row_filter(cols, &dx_kx, border_type);
    let dy_rows = pixels.row_filter(cols, &dy_kx, border_type);

    // The row pass of the box filter.
    let mut row_sums = vec![0.0f64; dx_rows.len() * 3];
    row_sums
        .par_chunks_mut(cols * 3)
        .enumerate()
        .for_each(|(y, sums)| {
            let mut dx = vec![0.0f32; cols];
            let mut dy = vec![0.0f32; cols];
            let mut product = vec![0.0f32; cols];
            column_filter_row_f32(&dx_rows, y, &dx_ky, border_type, &mut dx);
            column_filter_row_f32(&dy_rows, y, &dy_ky, border_type, &mut dy);
            let factors = [(&dx, &dx), (&dx, &dy), (&dy, &dy)];
            for (sums, (f, g)) in sums.chunks_exact_mut(cols).zip(factors) {
                for ((p, f), g) in product.iter_mut().zip(f).zip(g) {
                    *p = f * g;
                }
                row_sum(&product, block_size, border_type, sums);
            }
        });
    drop((dx_rows, dy_rows));

    // The column pass, OpenCV's `ColumnSum<double, float>`: a running sum down the image, whose
    // rounding errors decide the last bits, so it cannot start again in the middle. The three
    // sums are independent.
    // https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/box_filter.simd.hpp#L175-L272
    let anchor = block_size / 2;
    let zeros = vec![0.0f64; cols];
    let mut tensor = vec![0.0f32; row_sums.len()];
    tensor
        .par_chunks_mut(rows * cols)
        .enumerate()
        .for_each(|(plane, tensor)| {
            let row = |y: i32| -> &[f64] {
                let y = border_interpolate(y, rows as i32, border_type);
                usize::try_from(y).map_or(&zeros[..], |y| {
                    let start = (y * 3 + plane) * cols;
                    &row_sums[start..start + cols]
                })
            };
            let mut sum = vec![0.0f64; cols];
            for k in 0..block_size - 1 {
                for (s, v) in sum.iter_mut().zip(row(k - anchor)) {
                    *s += v;
                }
            }
            for (y, out) in tensor.chunks_exact_mut(cols).enumerate() {
                let first = y as i32 - anchor;
                let (added, removed) = (row(first + (block_size - 1)), row(first));
                for (((out, s), a), r) in out.iter_mut().zip(&mut sum).zip(added).zip(removed) {
                    let total = *s + a;
                    *out = total as f32;
                    *s = total - r;
                }
            }
        });
    Ok(tensor)
}

/// Applies `f` to the three block sums `(Σdx², Σdx·dy, Σdy²)` of every pixel.
fn map_tensor<const N: usize>(
    rows: usize,
    cols: usize,
    tensor: &[f32],
    f: impl Fn(f32, f32, f32) -> [f32; N] + Sync,
) -> Matrix<f32> {
    let mut dst = Matrix::<f32>::new(rows, cols, N);
    dst.data
        .par_chunks_mut(cols * N)
        .enumerate()
        .for_each(|(y, dst_row)| {
            let plane = |i: usize| &tensor[(i * rows + y) * cols..(i * rows + y + 1) * cols];
            let (a, b, c) = (plane(0), plane(1), plane(2));
            for (((d, &a), &b), &c) in dst_row.chunks_mut(N).zip(a).zip(b).zip(c) {
                d.copy_from_slice(&f(a, b, c));
            }
        });
    dst
}

/// Checks the mask of `goodFeaturesToTrack`: one channel and the size of the image.
fn mask_pixels(mask: &Matrix<u8>, rows: usize, cols: usize) -> Result<&[u8]> {
    let same = mask.channels == 1 && (mask.rows, mask.cols) == (rows, cols);
    rows.checked_mul(cols)
        .filter(|_| same)
        .and_then(|len| mask.data.get(..len))
        .ok_or_else(|| {
            PureCvError::InvalidInput(
                "good_features_to_track needs a single-channel mask of the image's size".into(),
            )
        })
}

/// The maximum that OpenCV's `minMaxLoc` finds inside `mask`: NaNs are skipped, and it is 0 when
/// the mask has no value below infinity.
///
/// <https://github.com/opencv/opencv/blob/4.10.0/modules/core/src/minmax.cpp#L1567-L1580>
fn max_response(response: &[f32], mask: Option<&[u8]>) -> f32 {
    let max = |max: f32, v: f32| if v > max { v } else { max };
    let Some(mask) = mask else {
        return response.iter().copied().fold(f32::NEG_INFINITY, max);
    };
    let inside = || response.iter().zip(mask).filter(|(_, &m)| m != 0);
    if inside().any(|(&v, _)| v < f32::INFINITY) {
        inside().map(|(&v, _)| v).fold(f32::NEG_INFINITY, max)
    } else {
        0.0
    }
}

/// The grid of `goodFeaturesToTrack`: the corners taken so far, by cells of `min_distance`
/// pixels, so that only the 3x3 cells around a pixel are searched.
///
/// <https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/featureselect.cpp#L451-L525>
struct CornerGrid {
    cell_size: usize,
    cols: usize,
    /// The last corner of each cell, as its index + 1, or 0.
    last: Vec<usize>,
    /// The corner of the same cell before each corner, in the same form.
    previous: Vec<usize>,
    min_distance_sq: f64,
}

impl CornerGrid {
    /// `min_distance >= 1`. A cell is never larger than the image, which gives the same corners.
    fn new(rows: usize, cols: usize, min_distance: f64) -> Self {
        let cell_size = round_half_even(min_distance.min(rows.max(cols) as f64)) as usize;
        let grid_cols = cols.div_ceil(cell_size);
        Self {
            cell_size,
            cols: grid_cols,
            last: vec![0; rows.div_ceil(cell_size) * grid_cols],
            previous: Vec::new(),
            min_distance_sq: min_distance * min_distance,
        }
    }

    /// Adds the pixel as the next of `corners` and returns `true`, unless one of them is closer
    /// than the distance.
    fn insert(&mut self, y: usize, x: usize, corners: &[Point2f]) -> bool {
        let (cell_y, cell_x) = (y / self.cell_size, x / self.cell_size);
        let grid_rows = self.last.len() / self.cols;
        for gy in cell_y.saturating_sub(1)..(cell_y + 2).min(grid_rows) {
            for gx in cell_x.saturating_sub(1)..(cell_x + 2).min(self.cols) {
                let mut corner = self.last[gy * self.cols + gx];
                while corner != 0 {
                    let p = corners[corner - 1];
                    let (dx, dy) = (x as f32 - p.x, y as f32 - p.y);
                    if ((dx * dx + dy * dy) as f64) < self.min_distance_sq {
                        return false;
                    }
                    corner = self.previous[corner - 1];
                }
            }
        }
        let last = &mut self.last[cell_y * self.cols + cell_x];
        self.previous.push(*last);
        *last = corners.len() + 1;
        true
    }
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/// Calculates eigenvalues and eigenvectors of image blocks for corner detection.
///
/// For each pixel the function sums the products of the image derivatives over a
/// `block_size×block_size` neighbourhood (structure tensor), then finds the eigenvalues and
/// eigenvectors of that 2×2 matrix.
///
/// The output is a **6-channel** `f32` matrix where each pixel stores:
/// `(λ1, λ2, x1, y1, x2, y2)` — eigenvalues sorted so λ1 ≥ λ2, and the
/// corresponding eigenvectors `(x1,y1)`, `(x2,y2)`.
///
/// # OpenCV parity
///
/// A port of the scalar code of OpenCV 4.10.0's `cornerEigenValsAndVecs`
/// (<https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/corner.cpp#L657-L669>). The
/// derivatives are multiplied by `1 / (2^(ksize - 1) * block_size)` (ksize 3 for Scharr, halved
/// again when `ksize < 0`) and by a further `1 / 255` for a `u8` image, and the block is summed,
/// not averaged. The eigenvectors have OpenCV's sign and unit length, except where the block is
/// nearly flat: there they are shorter, and null where it is flat.
///
/// The values are those of OpenCV's generic CPU path, bit for bit. A default `cv2` run, with
/// AVX2 dispatch, can differ in the last bits. The exception is `block_size` 1 with block sums
/// that are not finite (a NaN, infinite or huge pixel): they give NaN in the rest of the column
/// here, while OpenCV starts the column sum again with each batch of rows it filters.
///
/// # Arguments
/// * `src`        — Single-channel `u8` or `f32` image.
/// * `block_size` — Neighbourhood size, odd or even, at least 1.
/// * `ksize`      — Aperture of the Sobel operator: odd, up to 31; `ksize <= 0` is Scharr.
/// * `border_type`— Border extrapolation method. `Wrap` and `Transparent`, which OpenCV rejects,
///   are accepted here: the image wraps around, or is surrounded by zeros.
///
/// # Errors
///
/// `InvalidInput`, where OpenCV raises an error: an image that is not `u8` or `f32`, has more
/// than one channel or is empty, `block_size < 1`, and an even `ksize` or one above 31.
pub fn corner_eigen_vals_and_vecs<T>(
    src: &Matrix<T>,
    block_size: i32,
    ksize: i32,
    border_type: BorderTypes,
) -> Result<Matrix<f32>>
where
    T: Default + Clone + ToPrimitive + FromPrimitive + NumCast + Copy + Send + Sync + 'static,
{
    let name = "corner_eigen_vals_and_vecs";
    let tensor = structure_tensor(src, block_size, ksize, border_type, name)?;
    Ok(map_tensor(src.rows, src.cols, &tensor, eigen_2x2))
}

/// Calculates the minimal eigenvalue of the gradient covariance matrix for each pixel.
///
/// This is the **Shi-Tomasi** corner response function. The output is a single-channel
/// `f32` matrix where larger values indicate stronger corners.
///
/// # OpenCV parity
///
/// A port of the scalar code of OpenCV 4.10.0's `cornerMinEigenVal`
/// (<https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/corner.cpp#L550-L572>). The
/// derivatives are multiplied by `1 / (2^(ksize - 1) * block_size)` (ksize 3 for Scharr, halved
/// again when `ksize < 0`) and by a further `1 / 255` for a `u8` image, and the block is summed,
/// not averaged.
///
/// The values are those of OpenCV's generic CPU path, bit for bit. A default `cv2` run, with
/// AVX2 dispatch, can differ in the last bits. The exception is `block_size` 1 with block sums
/// that are not finite (a NaN, infinite or huge pixel): they give NaN in the rest of the column
/// here, while OpenCV starts the column sum again with each batch of rows it filters.
///
/// # Arguments
/// * `src`        — Single-channel `u8` or `f32` image.
/// * `block_size` — Neighbourhood size, odd or even, at least 1.
/// * `ksize`      — Aperture of the Sobel operator: odd, up to 31; `ksize <= 0` is Scharr.
/// * `border_type`— Border extrapolation method. `Wrap` and `Transparent`, which OpenCV rejects,
///   are accepted here: the image wraps around, or is surrounded by zeros.
///
/// # Errors
///
/// `InvalidInput`, where OpenCV raises an error: an image that is not `u8` or `f32`, has more
/// than one channel or is empty, `block_size < 1`, and an even `ksize` or one above 31.
pub fn corner_min_eigen_val<T>(
    src: &Matrix<T>,
    block_size: i32,
    ksize: i32,
    border_type: BorderTypes,
) -> Result<Matrix<f32>>
where
    T: Default + Clone + ToPrimitive + FromPrimitive + NumCast + Copy + Send + Sync + 'static,
{
    let name = "corner_min_eigen_val";
    let tensor = structure_tensor(src, block_size, ksize, border_type, name)?;
    // https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/corner.cpp#L93-L99
    Ok(map_tensor(src.rows, src.cols, &tensor, |a, b, c| {
        let (a, c) = (a * 0.5, c * 0.5);
        [(a + c) - ((a - c) * (a - c) + b * b).sqrt()]
    }))
}

/// Harris corner detector.
///
/// Computes `det(M) − k · trace(M)²` for each pixel neighbourhood, where `M`
/// is the 2×2 gradient covariance matrix.  Larger positive values indicate
/// corners; large negative values indicate edges; values near zero indicate
/// flat regions.
///
/// # OpenCV parity
///
/// A port of the scalar code of OpenCV 4.10.0's `cornerHarris`
/// (<https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/corner.cpp#L634-L654>). The
/// derivatives are multiplied by `1 / (2^(ksize - 1) * block_size)` (ksize 3 for Scharr, halved
/// again when `ksize < 0`) and by a further `1 / 255` for a `u8` image, and the block is summed,
/// not averaged. `k · trace²` is computed in `f64`; OpenCV's vector code computes it in `f32`,
/// so its output can differ, by less than about 1e-6 of the largest value of the map.
///
/// # Arguments
/// * `src`        — Single-channel `u8` or `f32` image.
/// * `block_size` — Neighbourhood size, odd or even, at least 1.
/// * `ksize`      — Aperture of the Sobel operator: odd, up to 31; `ksize <= 0` is Scharr.
/// * `k`          — Harris detector free parameter (typically 0.04–0.06).
/// * `border_type`— Border extrapolation method. `Wrap` and `Transparent`, which OpenCV rejects,
///   are accepted here: the image wraps around, or is surrounded by zeros.
///
/// # Errors
///
/// `InvalidInput`, where OpenCV raises an error: an image that is not `u8` or `f32`, has more
/// than one channel or is empty, `block_size < 1`, and an even `ksize` or one above 31.
pub fn corner_harris<T>(
    src: &Matrix<T>,
    block_size: i32,
    ksize: i32,
    k: f64,
    border_type: BorderTypes,
) -> Result<Matrix<f32>>
where
    T: Default + Clone + ToPrimitive + FromPrimitive + NumCast + Copy + Send + Sync + 'static,
{
    let tensor = structure_tensor(src, block_size, ksize, border_type, "corner_harris")?;
    // https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/corner.cpp#L147-L153
    Ok(map_tensor(src.rows, src.cols, &tensor, |a, b, c| {
        let trace = (a + c) as f64;
        [((a * c - b * b) as f64 - k * trace * trace) as f32]
    }))
}

/// The parameters of [`good_features_to_track_with`] that have a default in OpenCV.
///
/// ```
/// use purecv::imgproc::GoodFeaturesParams;
///
/// let params = GoodFeaturesParams { gradient_size: 5, ..Default::default() };
/// assert_eq!((params.block_size, params.use_harris_detector), (3, false));
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GoodFeaturesParams {
    /// Neighbourhood size for the structure tensor, at least 1. OpenCV's default is 3.
    pub block_size: i32,
    /// Aperture of the Sobel operator: odd, up to 31; `<= 0` is Scharr. OpenCV's default is 3.
    pub gradient_size: i32,
    /// Use the Harris response (`true`) or the minimal eigenvalue (`false`, the default).
    pub use_harris_detector: bool,
    /// Free parameter of the Harris detector, 0.04 by default.
    pub harris_k: f64,
}

impl Default for GoodFeaturesParams {
    fn default() -> Self {
        Self {
            block_size: 3,
            gradient_size: 3,
            use_harris_detector: false,
            harris_k: 0.04,
        }
    }
}

/// Determines strong corners on an image.
///
/// [`good_features_to_track_with`] without a mask, with derivatives of aperture 3, and without
/// the responses of the corners: see there for the algorithm, the errors and what matches
/// OpenCV.
///
/// # Arguments
/// * `src`                — Single-channel `u8` or `f32` image.
/// * `max_corners`        — Maximum number of corners to return; 0 means unlimited.
/// * `quality_level`      — Fraction of the best corner response; only corners above
///   `quality_level × max_response` are returned.
/// * `min_distance`       — Minimum Euclidean distance between returned corners.
/// * `block_size`         — Neighbourhood size for the structure tensor.
/// * `use_harris_detector`— Use Harris response (`true`) or min eigenvalue (`false`).
/// * `harris_k`           — Harris detector free parameter (used only when
///   `use_harris_detector` is `true`).
///
/// Returns a vector of corner positions sorted by response strength (best first).
pub fn good_features_to_track<T>(
    src: &Matrix<T>,
    max_corners: i32,
    quality_level: f64,
    min_distance: f64,
    block_size: i32,
    use_harris_detector: bool,
    harris_k: f64,
) -> Result<Vec<Point2f>>
where
    T: Default + Clone + ToPrimitive + FromPrimitive + NumCast + Copy + Send + Sync + 'static,
{
    let params = GoodFeaturesParams {
        block_size,
        gradient_size: 3,
        use_harris_detector,
        harris_k,
    };
    good_features_to_track_with(src, max_corners, quality_level, min_distance, None, &params)
        .map(|(corners, _)| corners)
}

/// Determines strong corners on an image, with a mask, and returns their responses too.
///
/// 1. The response of every pixel is [`corner_min_eigen_val`] or [`corner_harris`], with a
///    `Reflect101` border.
/// 2. Responses up to `quality_level × max_response` are dropped, where `max_response` is the
///    largest one inside the mask.
/// 3. The corners are the pixels inside the mask, and not on the outermost ring of the image,
///    whose response is not 0 and is the largest of their 3×3 neighbourhood. Neighbours
///    outside the mask count.
/// 4. They are taken from the strongest to the weakest, and one closer than `min_distance` to a
///    corner already taken is skipped.
///
/// # OpenCV parity
///
/// A port of OpenCV 4.10.0's `goodFeaturesToTrack`
/// (<https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/featureselect.cpp#L382-L548>),
/// with the overload's `cornersQuality` as the second vector. Equal responses are ordered as in
/// OpenCV, the last pixel in row-major order first. With the minimal eigenvalue the result is the
/// one of OpenCV's generic CPU path, bit for bit, with the exception that
/// [`corner_min_eigen_val`] describes. Harris responses can differ in the last bits
/// (see [`corner_harris`]), and so can those of a default `cv2` run, with AVX2 dispatch: corners
/// whose responses are that close can come in another order, or be others. A `min_distance`
/// beyond the range of `int`, undefined in OpenCV, leaves the strongest corner here.
///
/// # Arguments
/// * `src`           — Single-channel `u8` or `f32` image.
/// * `max_corners`   — Maximum number of corners to return; 0 means unlimited.
/// * `quality_level` — Fraction of the best corner response, above 0. With a value of 1 or more
///   and a positive best response no corner is left.
/// * `min_distance`  — Minimum Euclidean distance between returned corners; below 1 there is no
///   limit.
/// * `mask`          — Region where the corners are searched: the pixels that are not 0. One
///   channel, the size of `src`.
/// * `params`        — The other parameters of OpenCV's function, [`GoodFeaturesParams`].
///
/// Returns the corners, the strongest first, and the response of each one. Both are empty for an
/// empty image, of any type.
///
/// # Errors
///
/// `InvalidInput`, where OpenCV raises an error: `quality_level` not above 0, a negative
/// `min_distance`, either of them NaN, a negative `max_corners`, a mask of another size or with
/// more than one channel, an image that is not `u8` or `f32` or has more than one channel, and
/// the `block_size` and `gradient_size` that [`corner_min_eigen_val`] rejects. A 0x0 mask is an
/// error too, unless the image is empty: pass `None` for no mask, where C++ code passes an empty
/// `Mat`.
///
/// # Example
///
/// ```
/// use purecv::core::Matrix;
/// use purecv::imgproc::{good_features_to_track_with, GoodFeaturesParams};
///
/// // A bright square, and a mask that keeps the left half of the image.
/// let (mut img, mut mask) = (Matrix::<u8>::new(16, 16, 1), Matrix::<u8>::new(16, 16, 1));
/// for i in 0..256 {
///     let (y, x) = (i / 16, i % 16);
///     img.data[i] = if (4..12).contains(&y) && (4..12).contains(&x) { 200 } else { 20 };
///     mask.data[i] = u8::from(x < 8);
/// }
/// let params = GoodFeaturesParams::default();
/// let (corners, quality) =
///     good_features_to_track_with(&img, 10, 0.01, 3.0, Some(&mask), &params).unwrap();
/// let corners: Vec<_> = corners.iter().map(|p| (p.x, p.y)).collect();
/// assert_eq!(corners, [(4.0, 11.0), (4.0, 4.0)]);
/// assert_eq!(quality.len(), 2);
/// ```
pub fn good_features_to_track_with<T>(
    src: &Matrix<T>,
    max_corners: i32,
    quality_level: f64,
    min_distance: f64,
    mask: Option<&Matrix<u8>>,
    params: &GoodFeaturesParams,
) -> Result<(Vec<Point2f>, Vec<f32>)>
where
    T: Default + Clone + ToPrimitive + FromPrimitive + NumCast + Copy + Send + Sync + 'static,
{
    // False for a NaN.
    let valid = quality_level > 0.0 && min_distance >= 0.0 && max_corners >= 0;
    if !valid {
        return Err(PureCvError::InvalidInput(
            "good_features_to_track needs quality_level > 0, min_distance >= 0 and max_corners >= 0"
                .into(),
        ));
    }
    let (rows, cols) = (src.rows, src.cols);
    let mask = mask.map(|m| mask_pixels(m, rows, cols)).transpose()?;
    if rows == 0 || cols == 0 {
        return Ok((Vec::new(), Vec::new()));
    }

    let (block_size, ksize) = (params.block_size, params.gradient_size);
    let border = BorderTypes::Reflect101;
    let mut response = if params.use_harris_detector {
        corner_harris(src, block_size, ksize, params.harris_k, border)?
    } else {
        corner_min_eigen_val(src, block_size, ksize, border)?
    }
    .data;

    // THRESH_TOZERO, which also sets a NaN to 0.
    let threshold = (max_response(&response, mask) as f64 * quality_level) as f32;
    response
        .iter_mut()
        .for_each(|v| *v = if *v > threshold { *v } else { 0.0 });

    // The local maxima, as (response, offset).
    let mut candidates: Vec<(f32, usize)> = Vec::new();
    for y in 1..rows.saturating_sub(1) {
        let row = |y: usize| &response[y * cols..(y + 1) * cols];
        let (above, here, below) = (row(y - 1), row(y), row(y + 1));
        let windows = above.windows(3).zip(here.windows(3)).zip(below.windows(3));
        for (x, ((a, h), b)) in windows.enumerate() {
            let v = h[1];
            if v != 0.0 && [a, h, b].iter().all(|w| w.iter().all(|&n| n <= v)) {
                let offset = y * cols + x + 1;
                if mask.is_none_or(|m| m[offset] != 0) {
                    candidates.push((v, offset));
                }
            }
        }
    }
    // https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/featureselect.cpp#L55-L60
    candidates.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(b.1.cmp(&a.1)));

    let limit = match usize::try_from(max_corners) {
        Ok(max) if max > 0 => max,
        _ => usize::MAX,
    };
    let (mut corners, mut quality) = (Vec::new(), Vec::new());
    let mut grid = (min_distance >= 1.0).then(|| CornerGrid::new(rows, cols, min_distance));
    for (v, offset) in candidates {
        let (y, x) = (offset / cols, offset % cols);
        let free = match &mut grid {
            Some(grid) => grid.insert(y, x, &corners),
            None => true,
        };
        if free {
            corners.push(Point2f::new(x as f32, y as f32));
            quality.push(v);
            if corners.len() == limit {
                break;
            }
        }
    }
    Ok((corners, quality))
}

/// Refines the corner locations to sub-pixel accuracy.
///
/// For each corner the algorithm solves the least-squares system of the orthogonality condition
/// `∇I(q) · (q − p) = 0` for the samples `q` of the search window around the corner, and moves
/// the corner to the solution `p`. It repeats this until the corner moves by `criteria.epsilon`
/// pixels or less, or for `criteria.max_count` iterations.
///
/// # OpenCV parity
///
/// A port of OpenCV 4.10.0's `cornerSubPix`
/// (<https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/cornersubpix.cpp#L44-L158>):
///
/// * The samples have Gaussian weights, 1 at the centre and `exp(-1)` at the middle of each side
///   of the window.
/// * The gradients are central differences of a patch of the image, interpolated around the
///   corner at each iteration. The border of the image is replicated.
/// * When the system has no solution, as on a flat area, or the next position is outside the
///   image, the last position is the result.
/// * A corner that ends more than `win_size` away from its start, in x or in y, goes back to it.
///
/// For windows up to 100 the corners are those of OpenCV's generic CPU path, bit for bit,
/// measured with its Windows build. The weights are exponentials rounded from `f64`, while
/// OpenCV calls the C library's `expf`: with a larger window, or another C library, a weight can
/// differ in its last bit. A corner that converges hardly changes then, but one that does not
/// can end elsewhere. A default `cv2` run uses
/// Intel IPP to interpolate, which changes the last bits of the patch: corners that converge
/// differ little, but one that does not can end elsewhere, or go back to its start.
///
/// One difference: all the corners are checked first, and an error leaves every one unchanged.
/// OpenCV checks each corner after it has refined the ones before.
///
/// # Arguments
/// * `src`       — Single-channel `u8` or `f32` image.
/// * `corners`   — Initial corner positions; updated in place. With no corners the function
///   returns before it checks the other arguments, as OpenCV does.
/// * `win_size`  — Half-size of the search window (e.g. `Size2i::new(5, 5)` gives
///   an 11×11 window).
/// * `zero_zone` — Half-size of the dead zone in the window centre, whose samples are not used.
///   Pass `Size2i::new(-1, -1)` to disable it. As in OpenCV, a zone that is negative, or not
///   smaller than the window, in either direction is ignored.
/// * `criteria`  — Termination criteria ([`TermCriteria`]). The count is limited to 1..=100, and
///   is 100 with `TermType::Eps`; a negative epsilon is 0, as with `TermType::Count`.
///
/// # Errors
///
/// `InvalidInput`, where OpenCV raises an error: a `win_size` below 1, an image smaller than
/// `2 * win_size + 5` in either direction, one that is not `u8` or `f32` or has more than one
/// channel, and a corner outside the image. The corner is rounded to integers, half to even,
/// for this check: an x of -0.5 is inside, -0.51 is not.
pub fn corner_sub_pix<T>(
    src: &Matrix<T>,
    corners: &mut [Point2f],
    win_size: Size2i,
    zero_zone: Size2i,
    criteria: TermCriteria,
) -> Result<()>
where
    T: Default + Clone + ToPrimitive + FromPrimitive + NumCast + Copy + Send + Sync + 'static,
{
    if corners.is_empty() {
        return Ok(());
    }
    let (rows, cols) = (src.rows, src.cols);
    let pixels = corner_pixels(src, "corner_sub_pix")?;
    let half_size = |win: i32, size: usize| {
        let win = usize::try_from(win).ok().filter(|&win| win > 0)?;
        (win <= size.checked_sub(5)? / 2).then_some(win)
    };
    let (Some(win_w), Some(win_h)) = (
        half_size(win_size.width, cols),
        half_size(win_size.height, rows),
    ) else {
        return Err(PureCvError::InvalidInput(
            "corner_sub_pix needs a win_size of at least 1 and an image of at least 2 * win_size + 5"
                .into(),
        ));
    };
    if !corners.iter().all(|&p| contains_rounded(p, rows, cols)) {
        return Err(PureCvError::InvalidInput(
            "corner_sub_pix needs corners inside the image".into(),
        ));
    }

    let max_iters = match criteria.type_ {
        TermType::Count | TermType::Both => criteria.max_count.clamp(1, 100),
        TermType::Eps => 100,
    };
    // Not `max`: a NaN stays, and ends the loop after one iteration as in OpenCV.
    let eps = match criteria.type_ {
        TermType::Eps | TermType::Both if criteria.epsilon < 0.0 => 0.0,
        TermType::Eps | TermType::Both => criteria.epsilon,
        TermType::Count => 0.0,
    };
    let eps = eps * eps;

    let mask = sub_pix_mask((win_w, win_h), zero_zone);
    let mask_cols = 2 * win_w + 1;
    // One pixel more than the window on each side, for the central differences.
    let patch_cols = mask_cols + 2;
    let mut patch = vec![0.0f32; patch_cols * (2 * win_h + 3)];

    for corner in corners.iter_mut() {
        let start = *corner;
        let mut current = start;
        for _ in 0..max_iters {
            get_rect_sub_pix(&pixels, cols, current, patch_cols, &mut patch);
            let (mut a, mut b, mut c, mut bb1, mut bb2) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
            let triples = patch.windows(3 * patch_cols).step_by(patch_cols);
            for ((i, mask), triple) in mask.chunks_exact(mask_cols).enumerate().zip(triples) {
                let py = i as f64 - win_h as f64;
                let (above, rest) = triple.split_at(patch_cols);
                let (here, below) = rest.split_at(patch_cols);
                let vertical = above[1..].iter().zip(&below[1..]);
                let samples = mask.iter().zip(here.windows(3)).zip(vertical);
                for (j, ((&m, h), (up, down))) in samples.enumerate() {
                    let m = m as f64;
                    let tgx = (h[2] - h[0]) as f64;
                    let tgy = (down - up) as f64;
                    let gxx = tgx * tgx * m;
                    let gxy = tgx * tgy * m;
                    let gyy = tgy * tgy * m;
                    let px = j as f64 - win_w as f64;
                    a += gxx;
                    b += gxy;
                    c += gyy;
                    bb1 += gxx * px + gxy * py;
                    bb2 += gxy * px + gyy * py;
                }
            }
            let det = a * c - b * b;
            if det.abs() <= f64::EPSILON * f64::EPSILON {
                break;
            }
            let scale = 1.0 / det;
            let next = Point2f::new(
                (current.x as f64 + c * scale * bb1 - b * scale * bb2) as f32,
                (current.y as f64 - b * scale * bb1 + a * scale * bb2) as f32,
            );
            let (dx, dy) = (next.x - current.x, next.y - current.y);
            let err = (dx * dx + dy * dy) as f64;
            if !contains_rounded(next, rows, cols) {
                break;
            }
            current = next;
            // Also stops on a NaN epsilon.
            let moving = err > eps;
            if !moving {
                break;
            }
        }
        let far = (current.x - start.x).abs() > win_w as f32
            || (current.y - start.y).abs() > win_h as f32;
        if !far {
            *corner = current;
        }
    }
    Ok(())
}

/// Calculates a feature map for corner detection.
///
/// Computes `Dx² · Dyy + Dy² · Dxx − 2 · Dx · Dy · Dxy` for each pixel, where `Dx`, `Dy` are
/// the first-order and `Dxx`, `Dyy`, `Dxy` the second-order Sobel derivatives of the image
/// with aperture `ksize`.  Corners are the local extrema of the map.
///
/// # OpenCV parity
///
/// A port of the scalar code of OpenCV 4.10.0's `preCornerDetect`
/// (<https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/corner.cpp#L672-L737>).
/// The map is multiplied by `1 / 2^(3 * (ksize - 1))`, and by a further `1 / 255³` for a `u8`
/// image. OpenCV's vector code adds some terms in another order and rounds that factor to
/// `f32`, so its output can differ, by less than about 1e-6 of the largest value of the map.
///
/// # Arguments
/// * `src`        — Single-channel `u8` or `f32` image.
/// * `ksize`      — Aperture of the Sobel operator: odd, from 1 to 31. Scharr (`ksize <= 0`)
///   has no second-order kernel.
/// * `border_type`— Border extrapolation method. `Wrap` and `Transparent`, which OpenCV rejects,
///   are accepted here: the image wraps around, or is surrounded by zeros.
///
/// # Errors
///
/// `InvalidInput`, where OpenCV raises an error: an image that is not `u8` or `f32`, has more
/// than one channel or is empty, and a `ksize` that is even, below 1 or above 31.
pub fn pre_corner_detect<T>(
    src: &Matrix<T>,
    ksize: i32,
    border_type: BorderTypes,
) -> Result<Matrix<f32>>
where
    T: Default + Clone + ToPrimitive + FromPrimitive + NumCast + Copy + Send + Sync + 'static,
{
    let pixels = corner_pixels(src, "pre_corner_detect")?;
    if ksize <= 0 {
        return Err(PureCvError::InvalidInput(
            "pre_corner_detect: ksize must be positive, Scharr has no second derivative".into(),
        ));
    }
    // The kernels of order 0, 1 and 2, the same along x and y; they check ksize.
    let (k1, k0) = scaled_deriv_kernels_f32(1, 0, ksize, 1.0)?;
    let (k2, _) = scaled_deriv_kernels_f32(2, 0, ksize, 1.0)?;
    let mut factor = (1i32 << (ksize - 1)) as f64;
    if matches!(pixels, CornerPixels::U8(_)) {
        factor *= 255.0;
    }
    let factor = 1.0 / (factor * factor * factor);

    let cols = src.cols;
    let rows0 = pixels.row_filter(cols, &k0, border_type);
    let rows1 = pixels.row_filter(cols, &k1, border_type);
    let rows2 = pixels.row_filter(cols, &k2, border_type);

    let mut dst = Matrix::<f32>::new(src.rows, cols, 1);
    dst.data
        .par_chunks_mut(cols)
        .enumerate()
        .for_each(|(y, dst_row)| {
            let column = |buf: &[f32], kernel: &[f32]| -> Vec<f32> {
                let mut row = vec![0.0f32; cols];
                column_filter_row_f32(buf, y, kernel, border_type, &mut row);
                row
            };
            let (dx, dy) = (column(&rows1, &k0), column(&rows0, &k1));
            let (d2x, d2y) = (column(&rows2, &k0), column(&rows0, &k2));
            let dxy = column(&rows1, &k1);
            let first = dx.iter().zip(&dy);
            let second = d2x.iter().zip(&d2y).zip(&dxy);
            for ((d, (dx, dy)), ((d2x, d2y), dxy)) in dst_row.iter_mut().zip(first).zip(second) {
                let v = dx * dx * d2y + dy * dy * d2x - 2.0 * dx * dy * dxy;
                *d = (factor * v as f64) as f32;
            }
        });
    Ok(dst)
}
