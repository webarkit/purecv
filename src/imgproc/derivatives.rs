/*
 *  derivatives.rs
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

use alloc::{string::ToString, vec, vec::Vec};

use crate::core::error::{PureCvError, Result};
use crate::core::utils::border_interpolate;
use crate::core::{BorderTypes, Matrix, SaturateCast};
use crate::imgproc::filter::reject_borders;
use num_traits::{AsPrimitive, FromPrimitive, NumAssign, NumCast, ToPrimitive};

#[cfg(not(feature = "parallel"))]
use crate::core::utils::ParIterFallback;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

/// Returns the separable Sobel or Scharr kernels `(kx, ky)`, as OpenCV's `getDerivKernels`.
///
/// * `dx`, `dy` - Derivative orders along x and y.
/// * `ksize` - Kernel size: 1 or an odd size up to 31 for Sobel; `ksize <= 0` gives the 3x3
///   Scharr kernels. With `ksize == 1` an axis of non-zero order gets the 3-tap derivative
///   kernel and an axis of order 0 the 1-tap kernel `[1]`.
/// * `normalize` - Scale the kernels so that, applied to an image of floats, they give
///   derivatives on the scale of the input (Sobel: `1 / 2^(size - order - 1)` per axis;
///   Scharr: `1 / 32` for the smoothing axis).
///
/// # Errors
///
/// Returns `InvalidInput`, as OpenCV raises an error, when `ksize` is even or larger than 31,
/// when an order is negative, when `dx + dy == 0`, when an axis's kernel is not larger than
/// its order, or, for Scharr, when `dx + dy != 1`.
///
/// Reference: <https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/deriv.cpp#L56-L173>
pub fn get_deriv_kernels(
    dx: i32,
    dy: i32,
    ksize: i32,
    normalize: bool,
) -> Result<(Vec<f64>, Vec<f64>)> {
    if ksize <= 0 {
        get_scharr_kernels(dx, dy, normalize)
    } else {
        get_sobel_kernels_checked(dx, dy, ksize, normalize)
    }
}

/// Returns the unnormalized derivative kernels `(kx, ky)` used by [`sobel`].
///
/// `ksize == -1` (or any `ksize <= 0`) gives the Scharr kernels. Arguments OpenCV rejects
/// give two empty vectors; [`get_deriv_kernels`] reports them as an error instead.
pub fn get_sobel_kernels(ksize: i32, dx: i32, dy: i32) -> (Vec<f64>, Vec<f64>) {
    get_deriv_kernels(dx, dy, ksize, false).unwrap_or_default()
}

fn get_scharr_kernels(dx: i32, dy: i32, normalize: bool) -> Result<(Vec<f64>, Vec<f64>)> {
    // Matched against the two valid pairs, so that `dx + dy` cannot overflow.
    if !matches!((dx, dy), (1, 0) | (0, 1)) {
        return Err(PureCvError::InvalidInput(
            "Scharr kernels need dx >= 0, dy >= 0 and dx + dy == 1".to_string(),
        ));
    }
    let axis = |order: i32| -> Vec<f64> {
        if order == 0 {
            let scale = if normalize { 1.0 / 32.0 } else { 1.0 };
            vec![3.0 * scale, 10.0 * scale, 3.0 * scale]
        } else {
            vec![-1.0, 0.0, 1.0]
        }
    };
    Ok((axis(dx), axis(dy)))
}

fn get_sobel_kernels_checked(
    dx: i32,
    dy: i32,
    ksize: i32,
    normalize: bool,
) -> Result<(Vec<f64>, Vec<f64>)> {
    if ksize % 2 == 0 || ksize > 31 {
        return Err(PureCvError::InvalidInput(
            "The kernel size must be odd and not larger than 31".to_string(),
        ));
    }
    // `dx == 0 && dy == 0` rather than `dx + dy == 0`, which could overflow.
    if dx < 0 || dy < 0 || (dx == 0 && dy == 0) {
        return Err(PureCvError::InvalidInput(
            "Sobel kernels need dx >= 0, dy >= 0 and dx + dy > 0".to_string(),
        ));
    }
    Ok((
        sobel_axis_kernel(ksize, dx, normalize)?,
        sobel_axis_kernel(ksize, dy, normalize)?,
    ))
}

/// One axis of OpenCV's `getSobelKernels`: binomial smoothing `size - order - 1` times, then
/// `order` finite differences, all in exact integers.
fn sobel_axis_kernel(ksize: i32, order: i32, normalize: bool) -> Result<Vec<f64>> {
    let size = if ksize == 1 && order > 0 { 3 } else { ksize };
    if size <= order {
        return Err(PureCvError::InvalidInput(
            "The kernel size must be larger than the derivative order".to_string(),
        ));
    }
    let n = size as usize;
    let ker: Vec<i64> = match size {
        1 => vec![1],
        3 => match order {
            0 => vec![1, 2, 1],
            1 => vec![-1, 0, 1],
            _ => vec![1, -2, 1],
        },
        _ => {
            let mut k = vec![0i64; n + 1];
            k[0] = 1;
            for _ in 0..(size - order - 1) {
                let mut old = k[0];
                for j in 1..=n {
                    let new = k[j] + k[j - 1];
                    k[j - 1] = old;
                    old = new;
                }
            }
            for _ in 0..order {
                let mut old = -k[0];
                for j in 1..=n {
                    let new = k[j - 1] - k[j];
                    k[j - 1] = old;
                    old = new;
                }
            }
            k.truncate(n);
            k
        }
    };
    let scale = if normalize {
        1.0 / (1u64 << (size - order - 1)) as f64
    } else {
        1.0
    };
    Ok(ker.into_iter().map(|v| v as f64 * scale).collect())
}

/// Calculates the first, second, third, or mixed image derivatives using an extended Sobel operator.
///
/// # OpenCV parity
///
/// As in OpenCV, an `f64` image is filtered in `f64` and any other image through an `f32`
/// intermediate (<https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/deriv.cpp#L427>,
/// <https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/filter.dispatch.cpp#L331>).
/// The output has the type of `src` (there is no `ddepth`). The last bits of a floating-point
/// output can differ: the products are not added in OpenCV's order, and `scale` multiplies the
/// filtered sum, where OpenCV multiplies one of the kernels.
///
/// # Performance
///
/// For `ksize=3`, uses an optimized `fast_deriv_3x3` path. With `T = f32` and the
/// `simd` feature enabled, the interior rows are processed via a SIMD kernel achieving
/// ~4.5x speedup over scalar. Combined with `parallel`, reaches up to 22x total
/// speedup on 1024x1024 images — the highest in the project.
///
/// # Errors
///
/// Returns `InvalidInput` for [`BorderTypes::Wrap`] and [`BorderTypes::Transparent`], as OpenCV
/// raises an error
/// (<https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/filter.dispatch.cpp#L130>,
/// <https://github.com/opencv/opencv/blob/4.10.0/modules/core/src/copy.cpp#L791>), and for
/// orders or a `ksize` that have no kernel (see [`get_deriv_kernels`]).
pub fn sobel<T>(
    src: &Matrix<T>,
    dx: i32,
    dy: i32,
    ksize: i32,
    scale: f64,
    delta: f64,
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
    reject_borders(
        "sobel",
        border_type,
        &[BorderTypes::Wrap, BorderTypes::Transparent],
    )?;
    if core::any::TypeId::of::<T>() == core::any::TypeId::of::<f64>() {
        sobel_with_buffer::<T, f64>(src, dx, dy, ksize, scale, delta, border_type)
    } else {
        sobel_with_buffer::<T, f32>(src, dx, dy, ksize, scale, delta, border_type)
    }
}

/// [`sobel`] with the type `B` of [`sep_filter_2d`]'s intermediate chosen by the caller:
/// `f64` for a user's `f64` image, `f32` for an `f64` copy of an image of another type.
/// 3x3 kernels have no intermediate and do not depend on `B`.
pub(crate) fn sobel_with_buffer<T, B>(
    src: &Matrix<T>,
    dx: i32,
    dy: i32,
    ksize: i32,
    scale: f64,
    delta: f64,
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
    B: FilterBuffer,
    f64: AsPrimitive<B>,
{
    let (kx, ky) = get_deriv_kernels(dx, dy, ksize, false)?;

    if kx.len() == 3 && ky.len() == 3 {
        let mut kx_arr = [0.0; 3];
        let mut ky_arr = [0.0; 3];
        kx_arr.copy_from_slice(&kx);
        ky_arr.copy_from_slice(&ky);
        fast_deriv_3x3(src, kx_arr, ky_arr, scale, delta, border_type)
    } else {
        sep_filter_2d::<T, B>(src, &kx, &ky, scale, delta, border_type)
    }
}

/// Calculates the first x- or y-image derivative using the Scharr operator.
///
/// # Performance
///
/// Uses the same optimized `fast_deriv_3x3` path as [`sobel`] with `ksize=3`.
/// With `parallel`, achieves ~12x speedup on 1024x1024 images.
///
/// # Errors
///
/// Returns `InvalidInput` for [`BorderTypes::Wrap`] and [`BorderTypes::Transparent`], as OpenCV
/// raises an error
/// (<https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/filter.dispatch.cpp#L130>,
/// <https://github.com/opencv/opencv/blob/4.10.0/modules/core/src/copy.cpp#L791>), and for
/// orders other than `(1, 0)` and `(0, 1)`.
pub fn scharr<T>(
    src: &Matrix<T>,
    dx: i32,
    dy: i32,
    scale: f64,
    delta: f64,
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
    reject_borders(
        "scharr",
        border_type,
        &[BorderTypes::Wrap, BorderTypes::Transparent],
    )?;
    sobel(src, dx, dy, -1, scale, delta, border_type)
}

/// Calculates the Laplacian of an image.
///
/// As in OpenCV, an `f64` image is filtered in `f64` and any other image through an `f32`
/// intermediate, and for `ksize >= 5` `scale` and `delta` are applied once, to the sum of the
/// two second derivatives
/// (<https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/deriv.cpp#L831-L874>).
/// The output has the type of `src` (there is no `ddepth`), and its last bits can differ as in
/// [`sobel`].
///
/// For ksize 1 and 3 with `scale != 1`, `u8`, `u16`, `i16`, `f32` and `f64` images take
/// OpenCV's single `filter2D` pass: an `f32` 3x3 kernel multiplied by `scale as f32`, and a sum
/// that starts from `delta`, in `f64` for an `f64` image and in `f32` for the others
/// (<https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/deriv.cpp#L815-L829>).
/// This matches OpenCV's generic CPU path; its AVX2 / FMA3 code rounds the sums differently.
/// With `scale == 1` the terms are added in another order and `delta` comes last, so the last
/// bits of a float output can differ, and an integer output can differ by 1 when `delta` puts
/// the sum next to a rounding tie (0.499). The other types, which OpenCV's `Laplacian`
/// rejects, apply `scale` and `delta` to the sum.
///
/// # Errors
///
/// Returns `InvalidInput` for [`BorderTypes::Wrap`] and [`BorderTypes::Transparent`], as OpenCV
/// raises an error
/// (<https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/filter.dispatch.cpp#L130>,
/// <https://github.com/opencv/opencv/blob/4.10.0/modules/core/src/copy.cpp#L791>), and for
/// a `ksize` that is not an odd number from 1 to 31.
pub fn laplacian<T>(
    src: &Matrix<T>,
    ksize: i32,
    scale: f64,
    delta: f64,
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
    reject_borders(
        "laplacian",
        border_type,
        &[BorderTypes::Wrap, BorderTypes::Transparent],
    )?;
    let id = core::any::TypeId::of::<T>();
    let is_f64 = id == core::any::TypeId::of::<f64>();
    let is_f32 = id == core::any::TypeId::of::<f32>();

    if (ksize == 1 || ksize == 3) && scale != 1.0 {
        let kernel: [f32; 9] = if ksize == 1 {
            [0.0, 1.0, 0.0, 1.0, -4.0, 1.0, 0.0, 1.0, 0.0]
        } else {
            [2.0, 0.0, 2.0, 0.0, -8.0, 0.0, 2.0, 0.0, 2.0]
        };
        let kernel = kernel.map(|k| k * scale as f32);
        if is_f64 {
            return Ok(filter_3x3::<T, f64>(src, &kernel, delta, border_type));
        }
        // The other types fall through: OpenCV has no filter2D for them.
        if is_f32
            || id == core::any::TypeId::of::<u8>()
            || id == core::any::TypeId::of::<u16>()
            || id == core::any::TypeId::of::<i16>()
        {
            return Ok(filter_3x3::<T, f32>(
                src,
                &kernel,
                delta as f32,
                border_type,
            ));
        }
    }

    if ksize == 1 {
        // Discrete Laplacian kernel
        // [0,  1, 0]
        // [1, -4, 1]
        // [0,  1, 0]
        let kernel = vec![0.0, 1.0, 0.0, 1.0, -4.0, 1.0, 0.0, 1.0, 0.0];
        filter_2d(src, &kernel, 3, 3, scale, delta, border_type)
    } else {
        // L = d2I/dx2 + d2I/dy2. As OpenCV does for ksize >= 5, both terms are computed with
        // scale 1 and delta 0, added, and `scale` and `delta` are applied once to the sum, in
        // the final conversion. OpenCV's `convertTo` does that step in f32 (`fma(sum,
        // (float)scale, (float)delta)`) for every work depth except f64, which uses doubles.
        // ksize 3 gets here with scale 1, where the two terms add up to OpenCV's 3x3 kernel, or
        // with a type that OpenCV rejects.
        // https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/deriv.cpp#L787-L874
        // https://github.com/opencv/opencv/blob/4.10.0/modules/core/src/convert_scale.simd.hpp#L231-L288
        let (scale32, delta32) = (scale as f32 as f64, delta as f32 as f64);
        let finish = |sum: f64| -> T {
            if is_f64 {
                T::saturate_from_f64(sum * scale + delta)
            } else {
                let sum = sum as f32 as f64;
                T::saturate_from_f64((sum * scale32 + delta32) as f32 as f64)
            }
        };
        let mut dst = Matrix::<T>::new(src.rows, src.cols, src.channels);
        // Float images compute the terms in their own type (OpenCV's 32F/64F work buffer),
        // which keeps sobel's SIMD f32 path.
        if is_f64 || is_f32 {
            let lx = sobel(src, 2, 0, ksize, 1.0, 0.0, border_type)?;
            let ly = sobel(src, 0, 2, ksize, 1.0, 0.0, border_type)?;
            dst.data
                .par_iter_mut()
                .zip(lx.data.par_iter())
                .zip(ly.data.par_iter())
                .for_each(|((d, x), y)| {
                    *d = finish(
                        ToPrimitive::to_f64(x).unwrap_or(0.0)
                            + ToPrimitive::to_f64(y).unwrap_or(0.0),
                    );
                });
            return Ok(dst);
        }
        // Integer images: both terms in an f64 work image, so that they do not saturate, then
        // converted once. The filter keeps the f32 intermediate of OpenCV's 32F work buffer:
        // the f64 here is not the user's type.
        let src64 = Matrix::from_vec(
            src.rows,
            src.cols,
            src.channels,
            src.data
                .iter()
                .map(|v| ToPrimitive::to_f64(v).unwrap_or(0.0))
                .collect(),
        );
        let lx = sobel_with_buffer::<f64, f32>(&src64, 2, 0, ksize, 1.0, 0.0, border_type)?;
        let ly = sobel_with_buffer::<f64, f32>(&src64, 0, 2, ksize, 1.0, 0.0, border_type)?;
        dst.data
            .par_iter_mut()
            .zip(lx.data.par_iter())
            .zip(ly.data.par_iter())
            .for_each(|((d, x), y)| {
                *d = finish(x + y);
            });

        Ok(dst)
    }
}

/// Element type of [`sep_filter_2d`]'s intermediate: `f32` or `f64`.
pub(crate) trait FilterBuffer:
    NumAssign + NumCast + AsPrimitive<f64> + Default + Send + Sync
{
}
impl FilterBuffer for f32 {}
impl FilterBuffer for f64 {}

// Helper: Separable 2D filter. The horizontal pass runs in `B`. OpenCV's buffer depth is
// max(CV_32F, max(sdepth, ddepth)), i.e. f64 for an f64 image only:
// https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/filter.dispatch.cpp#L331-L379
fn sep_filter_2d<T, B>(
    src: &Matrix<T>,
    kx: &[f64],
    ky: &[f64],
    scale: f64,
    delta: f64,
    border_type: BorderTypes,
) -> Result<Matrix<T>>
where
    T: Default + Clone + ToPrimitive + FromPrimitive + NumCast + SaturateCast + Copy + Send + Sync,
    B: FilterBuffer,
    f64: AsPrimitive<B>,
{
    let rows = src.rows;
    let cols = src.cols;
    let channels = src.channels;
    let rows_i32 = rows as i32;
    let cols_i32 = cols as i32;

    let kx_len = kx.len() as i32;
    let ky_len = ky.len() as i32;
    let anchor_x = kx_len / 2;
    let anchor_y = ky_len / 2;

    let mut temp = Matrix::<B>::new(rows, cols, channels);
    let kx: Vec<B> = kx.iter().map(|&k| k.as_()).collect();

    // Horizontal pass
    temp.data
        .par_chunks_mut(cols * channels)
        .enumerate()
        .for_each(|(y, row_data)| {
            let row_offset = y * cols * channels;

            for (x, pixel) in row_data.chunks_exact_mut(channels).enumerate() {
                let x_i32 = x as i32;
                let is_x_inside = x_i32 >= anchor_x && x_i32 < cols_i32 - (kx_len - anchor_x - 1);

                for (c, comp) in pixel.iter_mut().enumerate() {
                    let mut sum = B::zero();

                    if is_x_inside {
                        // Fast path without boundary checks
                        let start_x = (x_i32 - anchor_x) as usize;
                        let mut src_idx = row_offset + start_x * channels + c;
                        for &k in &kx {
                            let val = <B as NumCast>::from(src.data[src_idx]).unwrap_or(B::zero());
                            sum += val * k;
                            src_idx += channels;
                        }
                    } else {
                        // Slow path with boundary checks
                        for i in 0..kx_len {
                            let src_x =
                                border_interpolate(x_i32 + i - anchor_x, cols_i32, border_type);
                            if src_x >= 0 {
                                let src_idx = row_offset + (src_x as usize) * channels + c;
                                let val =
                                    <B as NumCast>::from(src.data[src_idx]).unwrap_or(B::zero());
                                sum += val * kx[i as usize];
                            }
                        }
                    }
                    *comp = sum;
                }
            }
        });

    // Vertical pass
    let mut dst = Matrix::<T>::new(rows, cols, channels);
    dst.data
        .par_chunks_mut(cols * channels)
        .enumerate()
        .for_each(|(y, row_data)| {
            let y_i32 = y as i32;
            let is_y_inside = y_i32 >= anchor_y && y_i32 < rows_i32 - (ky_len - anchor_y - 1);

            for (x, pixel) in row_data.chunks_exact_mut(channels).enumerate() {
                for (c, comp) in pixel.iter_mut().enumerate() {
                    let mut sum = 0.0;

                    if is_y_inside {
                        // Fast path without boundary checks
                        let start_y = (y_i32 - anchor_y) as usize;
                        let mut temp_idx = (start_y * cols + x) * channels + c;
                        for &k in ky {
                            sum += temp.data[temp_idx].as_() * k;
                            temp_idx += cols * channels;
                        }
                    } else {
                        // Slow path with boundary checks
                        for i in 0..ky_len {
                            let src_y =
                                border_interpolate(y_i32 + i - anchor_y, rows_i32, border_type);
                            if src_y >= 0 {
                                let temp_idx = (src_y as usize * cols + x) * channels + c;
                                sum += temp.data[temp_idx].as_() * ky[i as usize];
                            }
                        }
                    }

                    let final_val = sum * scale + delta;
                    *comp = T::saturate_from_f64(final_val);
                }
            }
        });

    Ok(dst)
}

fn fast_deriv_3x3<T>(
    src: &Matrix<T>,
    kx: [f64; 3],
    ky: [f64; 3],
    scale: f64,
    delta: f64,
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

    let mut dst = Matrix::<T>::new(rows, cols, channels);

    // Pre-multiply kx and ky to get a 3x3 kernel
    let mut k2d = [0.0; 9];
    for y in 0..3 {
        for x in 0..3 {
            k2d[y * 3 + x] = ky[y] * kx[x];
        }
    }

    // SIMD fast-path: when T is f32, convert source rows to f32 slices
    // and use the SIMD 3x3 kernel for interior rows.
    #[cfg(feature = "simd")]
    {
        if core::any::TypeId::of::<T>() == core::any::TypeId::of::<f32>() && rows > 2 && cols > 2 {
            let row_len = cols * channels;

            // Reinterpret src.data as &[f32] — safe because T == f32
            let src_f32: &[f32] = unsafe {
                core::slice::from_raw_parts(src.data.as_ptr() as *const f32, src.data.len())
            };
            let dst_f32: &mut [f32] = unsafe {
                core::slice::from_raw_parts_mut(dst.data.as_mut_ptr() as *mut f32, dst.data.len())
            };

            // Process interior rows with SIMD
            dst_f32
                .par_chunks_mut(row_len)
                .enumerate()
                .for_each(|(y, dst_row)| {
                    let y_i32 = y as i32;
                    let is_y_inside = y_i32 >= 1 && y_i32 < rows_i32 - 1;

                    if is_y_inside {
                        let prev = &src_f32[(y - 1) * row_len..y * row_len];
                        let curr = &src_f32[y * row_len..(y + 1) * row_len];
                        let next = &src_f32[(y + 1) * row_len..(y + 2) * row_len];

                        // Use SIMD for interior columns
                        crate::imgproc::simd::simd_deriv_3x3_row_f32(
                            dst_row, prev, curr, next, &k2d, channels, scale, delta,
                        );

                        // Handle border columns (first and last) with scalar
                        for x in [0usize, cols - 1] {
                            let x_i32 = x as i32;
                            for c in 0..channels {
                                let idx = x * channels + c;
                                let mut sum = 0.0f64;
                                for ky_idx in 0..3i32 {
                                    let src_y = border_interpolate(
                                        y_i32 + ky_idx - 1,
                                        rows_i32,
                                        border_type,
                                    );
                                    if src_y >= 0 {
                                        let y_off = (src_y as usize) * row_len + c;
                                        for kx_idx in 0..3i32 {
                                            let src_x = border_interpolate(
                                                x_i32 + kx_idx - 1,
                                                cols_i32,
                                                border_type,
                                            );
                                            if src_x >= 0 {
                                                sum += src_f32[y_off + (src_x as usize) * channels]
                                                    as f64
                                                    * k2d[(ky_idx * 3 + kx_idx) as usize];
                                            }
                                        }
                                    }
                                }
                                dst_row[idx] = (sum * scale + delta) as f32;
                            }
                        }
                    } else {
                        // Border rows: full scalar fallback
                        for (x, pixel) in dst_row.chunks_exact_mut(channels).enumerate() {
                            let x_i32 = x as i32;
                            for (c, comp) in pixel.iter_mut().enumerate() {
                                let mut sum = 0.0f64;
                                for ky_idx in 0..3i32 {
                                    let src_y = border_interpolate(
                                        y_i32 + ky_idx - 1,
                                        rows_i32,
                                        border_type,
                                    );
                                    if src_y >= 0 {
                                        let y_off = (src_y as usize) * row_len + c;
                                        for kx_idx in 0..3i32 {
                                            let src_x = border_interpolate(
                                                x_i32 + kx_idx - 1,
                                                cols_i32,
                                                border_type,
                                            );
                                            if src_x >= 0 {
                                                sum += src_f32[y_off + (src_x as usize) * channels]
                                                    as f64
                                                    * k2d[(ky_idx * 3 + kx_idx) as usize];
                                            }
                                        }
                                    }
                                }
                                *comp = (sum * scale + delta) as f32;
                            }
                        }
                    }
                });

            // Reinterpret dst_f32 back to dst — already written in-place
            return Ok(dst);
        }
    }

    // Generic scalar fallback (all types)
    dst.data
        .par_chunks_mut(cols * channels)
        .enumerate()
        .for_each(|(y, row_data)| {
            let y_i32 = y as i32;
            let is_y_inside = y_i32 >= 1 && y_i32 < rows_i32 - 1;

            for (x, pixel) in row_data.chunks_exact_mut(channels).enumerate() {
                let x_i32 = x as i32;
                let is_x_inside = x_i32 >= 1 && x_i32 < cols_i32 - 1;

                for (c, comp) in pixel.iter_mut().enumerate() {
                    let mut sum = 0.0;

                    if is_y_inside && is_x_inside {
                        // Fast path
                        let row_prev = (y - 1) * cols * channels + c;
                        let row_curr = y * cols * channels + c;
                        let row_next = (y + 1) * cols * channels + c;

                        let x_prev = (x - 1) * channels;
                        let x_curr = x * channels;
                        let x_next = (x + 1) * channels;

                        // row y-1
                        sum += ToPrimitive::to_f64(&src.data[row_prev + x_prev]).unwrap_or(0.0)
                            * k2d[0];
                        sum += ToPrimitive::to_f64(&src.data[row_prev + x_curr]).unwrap_or(0.0)
                            * k2d[1];
                        sum += ToPrimitive::to_f64(&src.data[row_prev + x_next]).unwrap_or(0.0)
                            * k2d[2];

                        // row y
                        sum += ToPrimitive::to_f64(&src.data[row_curr + x_prev]).unwrap_or(0.0)
                            * k2d[3];
                        sum += ToPrimitive::to_f64(&src.data[row_curr + x_curr]).unwrap_or(0.0)
                            * k2d[4];
                        sum += ToPrimitive::to_f64(&src.data[row_curr + x_next]).unwrap_or(0.0)
                            * k2d[5];

                        // row y+1
                        sum += ToPrimitive::to_f64(&src.data[row_next + x_prev]).unwrap_or(0.0)
                            * k2d[6];
                        sum += ToPrimitive::to_f64(&src.data[row_next + x_curr]).unwrap_or(0.0)
                            * k2d[7];
                        sum += ToPrimitive::to_f64(&src.data[row_next + x_next]).unwrap_or(0.0)
                            * k2d[8];
                    } else {
                        // Slow path
                        for ky_idx in 0..3 {
                            let src_y =
                                border_interpolate(y_i32 + ky_idx - 1, rows_i32, border_type);
                            if src_y >= 0 {
                                let y_offset = (src_y as usize) * cols * channels + c;
                                for kx_idx in 0..3 {
                                    let src_x = border_interpolate(
                                        x_i32 + kx_idx - 1,
                                        cols_i32,
                                        border_type,
                                    );
                                    if src_x >= 0 {
                                        let val = ToPrimitive::to_f64(
                                            &src.data[y_offset + (src_x as usize) * channels],
                                        )
                                        .unwrap_or(0.0);
                                        sum += val * k2d[(ky_idx * 3 + kx_idx) as usize];
                                    }
                                }
                            }
                        }
                    }

                    let final_val = sum * scale + delta;
                    *comp = T::saturate_from_f64(final_val);
                }
            }
        });

    Ok(dst)
}

/// The kernels of OpenCV's `Sobel` / `Scharr` (`ksize <= 0`) with a `CV_32F` output: `f32`
/// coefficients, with `scale` applied to the smoothing kernel before filtering.
///
/// <https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/deriv.cpp#L427-L439>
pub(crate) fn scaled_deriv_kernels_f32(
    dx: i32,
    dy: i32,
    ksize: i32,
    scale: f64,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let (kx, ky) = get_deriv_kernels(dx, dy, ksize, false)?;
    let to_f32 = |k: Vec<f64>, scale: f64| -> Vec<f32> {
        k.into_iter().map(|v| v as f32 * scale as f32).collect()
    };
    Ok(if dx == 0 {
        (to_f32(kx, scale), to_f32(ky, 1.0))
    } else {
        (to_f32(kx, 1.0), to_f32(ky, scale))
    })
}

/// The row pass of OpenCV's `sepFilter2D` on a `u8` or `f32` image of one channel, into an
/// `f32` buffer of the image's size. `kernel` is symmetric or antisymmetric, of odd length.
///
/// A port of the scalar code, which fixes the last bits: an `f32` image and up to 5
/// coefficients take `SymmRowSmallFilter`, anything else `RowFilter`.
///
/// <https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/filter.simd.hpp#L2386-L2577>
pub(crate) fn row_filter_f32<T>(
    src: &[T],
    cols: usize,
    kernel: &[f32],
    border_type: BorderTypes,
) -> Vec<f32>
where
    T: Copy + Into<f32> + Send + Sync + 'static,
{
    let half = kernel.len() / 2;
    let small = kernel.len() <= 5 && core::any::TypeId::of::<T>() == core::any::TypeId::of::<f32>();
    let mut dst = vec![0.0f32; src.len()];
    dst.par_chunks_mut(cols.max(1))
        .enumerate()
        .for_each(|(y, dst_row)| {
            let row = &src[y * cols..(y + 1) * cols];
            let border = |x: i32| -> f32 {
                let x = border_interpolate(x, cols as i32, border_type);
                usize::try_from(x).map_or(0.0, |x| row[x].into())
            };
            // The row with `half` border pixels on each side.
            let mut ext: Vec<f32> = Vec::with_capacity(cols + 2 * half);
            ext.extend((0..half).map(|i| border(i as i32 - half as i32)));
            ext.extend(row.iter().map(|&v| -> f32 { v.into() }));
            ext.extend((0..half).map(|i| border((cols + i) as i32)));
            if small {
                symm_row_small_f32(&ext, kernel, dst_row);
            } else {
                for (d, &v) in dst_row.iter_mut().zip(&ext) {
                    *d = kernel[0] * v;
                }
                for (k, &f) in kernel.iter().enumerate().skip(1) {
                    for (d, &v) in dst_row.iter_mut().zip(&ext[k..]) {
                        *d += f * v;
                    }
                }
            }
        });
    dst
}

/// OpenCV's `SymmRowSmallFilter` for 1, 3 or 5 coefficients. `ext` is the row with its border.
///
/// The scalar loop takes the pixels two at a time, with a shortcut for some kernels. The last
/// pixel of an odd width takes the plain sum, which adds the terms in another order.
fn symm_row_small_f32(ext: &[f32], kernel: &[f32], dst: &mut [f32]) {
    fn apply<const N: usize>(dst: &mut [f32], ext: &[f32], f: impl Fn(&[f32; N]) -> f32) {
        for (d, w) in dst.iter_mut().zip(ext.windows(N)) {
            if let Ok(w) = w.try_into() {
                *d = f(w);
            }
        }
    }

    let half = kernel.len() / 2;
    let kx = &kernel[half..];
    let symmetrical = kernel[0] == kernel[kernel.len() - 1];
    let pairs = dst.len() & !1;
    let (dst, last) = dst.split_at_mut(pairs);
    match (symmetrical, kx) {
        (true, &[k0]) => apply::<1>(dst, ext, |s| s[0] * k0),
        (true, &[k0, k1]) if k0 == 2.0 && k1 == 1.0 => {
            apply::<3>(dst, ext, |s| s[0] + s[1] * 2.0 + s[2]);
        }
        (true, &[k0, k1]) if k0 == -2.0 && k1 == 1.0 => {
            apply::<3>(dst, ext, |s| s[0] - s[1] * 2.0 + s[2]);
        }
        (true, &[k0, k1]) => apply::<3>(dst, ext, |s| s[1] * k0 + (s[0] + s[2]) * k1),
        (true, &[k0, k1, k2]) if k0 == -2.0 && k1 == 0.0 && k2 == 1.0 => {
            apply::<5>(dst, ext, |s| -2.0 * s[2] + s[0] + s[4]);
        }
        (true, &[k0, k1, k2]) => apply::<5>(dst, ext, |s| {
            s[2] * k0 + (s[1] + s[3]) * k1 + (s[0] + s[4]) * k2
        }),
        (false, &[_, k1]) => apply::<3>(dst, ext, |s| (s[2] - s[0]) * k1),
        (false, &[_, k1, k2]) => apply::<5>(dst, ext, |s| (s[3] - s[1]) * k1 + (s[4] - s[0]) * k2),
        _ => {}
    }
    if let Some(d) = last.first_mut() {
        let s = &ext[pairs..];
        *d = kx[0] * s[half];
        for (k, &f) in kx.iter().enumerate().skip(1) {
            let (l, r) = (s[half - k], s[half + k]);
            *d += f * if symmetrical { r + l } else { r - l };
        }
    }
}

/// Row `y` of the column pass that follows [`row_filter_f32`], into `dst`. `buf` is its output.
///
/// A port of the scalar code of OpenCV's `SymmColumnSmallFilter` (3 coefficients) and
/// `SymmColumnFilter` with `delta` 0.
///
/// <https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/filter.simd.hpp#L2652-L2918>
pub(crate) fn column_filter_row_f32(
    buf: &[f32],
    y: usize,
    kernel: &[f32],
    border_type: BorderTypes,
    dst: &mut [f32],
) {
    let cols = dst.len();
    let rows = (buf.len() / cols.max(1)) as i32;
    let half = kernel.len() / 2;
    let ky = &kernel[half..];
    let symmetrical = kernel[0] == kernel[kernel.len() - 1];
    // A row without a source (a constant border) is 0. Only the first and last rows need it.
    let inside = y >= half && y + half < rows as usize;
    let zeros = vec![0.0f32; if inside { 0 } else { cols }];
    let row = |dy: i32| -> &[f32] {
        let y = border_interpolate(y as i32 + dy, rows, border_type);
        usize::try_from(y).map_or(&zeros[..], |y| &buf[y * cols..(y + 1) * cols])
    };

    if let &[k0, k1] = ky {
        let terms = row(-1).iter().zip(row(0)).zip(row(1));
        let dst = dst.iter_mut().zip(terms);
        if !symmetrical {
            dst.for_each(|(d, ((s0, _), s2))| *d = (s2 - s0) * k1);
        } else if k0 == 2.0 && k1 == 1.0 {
            dst.for_each(|(d, ((s0, s1), s2))| *d = s0 + s1 * 2.0 + s2);
        } else if k0 == -2.0 && k1 == 1.0 {
            dst.for_each(|(d, ((s0, s1), s2))| *d = s0 - s1 * 2.0 + s2);
        } else {
            dst.for_each(|(d, ((s0, s1), s2))| *d = (s0 + s2) * k1 + s1 * k0);
        }
        return;
    }
    if symmetrical {
        for (d, s) in dst.iter_mut().zip(row(0)) {
            *d = ky[0] * s;
        }
    } else {
        dst.fill(0.0);
    }
    for (k, &f) in ky.iter().enumerate().skip(1) {
        let terms = row(k as i32).iter().zip(row(-(k as i32)));
        for (d, (below, above)) in dst.iter_mut().zip(terms) {
            *d += f * if symmetrical {
                below + above
            } else {
                below - above
            };
        }
    }
}

// Helper: OpenCV's generic `Filter2D` with a 3x3 kernel. Each sum starts from `delta`, takes
// the non-zero coefficients in row-major order and is kept in `K`, without fused multiply-add:
// the order and the precision of the steps decide the last bits. `K` is f64 for an f64 image
// and f32 for the others (getLinearFilter).
// https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/filter.simd.hpp#L3103-L3253
fn filter_3x3<T, K>(
    src: &Matrix<T>,
    kernel: &[f32; 9],
    delta: K,
    border_type: BorderTypes,
) -> Matrix<T>
where
    T: Default + Clone + NumCast + SaturateCast + Copy + Send + Sync,
    K: FilterBuffer,
{
    let (rows, cols, channels) = (src.rows, src.cols, src.channels);
    let row_len = cols * channels;

    // (row offset, column offset, coefficient)
    let mut coeffs: Vec<(i32, i32, K)> = Vec::with_capacity(9);
    for (i, &k) in kernel.iter().enumerate() {
        if k != 0.0 {
            let k = <K as NumCast>::from(k).unwrap_or(K::zero());
            coeffs.push((i as i32 / 3 - 1, i as i32 % 3 - 1, k));
        }
    }
    let to_k = |v: T| <K as NumCast>::from(v).unwrap_or(K::zero());

    let mut dst = Matrix::<T>::new(rows, cols, channels);
    dst.data
        .par_chunks_mut(row_len.max(1))
        .enumerate()
        .for_each(|(y, dst_row)| {
            // One coefficient at a time over the whole row: every pixel still gets its terms
            // in the order of `coeffs`.
            let mut sums = vec![delta; dst_row.len()];
            for &(dy, dx, k) in &coeffs {
                let src_y = border_interpolate(y as i32 + dy, rows as i32, border_type);
                if src_y < 0 {
                    continue;
                }
                let start = (src_y as usize * row_len).min(src.data.len());
                let end = (start + row_len).min(src.data.len());
                let src_row = &src.data[start..end];

                // Columns whose neighbour is inside the row.
                let (sums_from, src_from) = match dx {
                    -1 => (channels, 0),
                    0 => (0, 0),
                    _ => (0, channels),
                };
                let inside = src_row.get(src_from..).unwrap_or(&[]);
                for (sum, &v) in sums.iter_mut().skip(sums_from).zip(inside) {
                    *sum += k * to_k(v);
                }
                // The first or the last column, whose neighbour comes from the border.
                if dx != 0 {
                    let x = if dx < 0 { 0 } else { cols - 1 };
                    let src_x = border_interpolate(x as i32 + dx, cols as i32, border_type);
                    if src_x >= 0 {
                        for c in 0..channels {
                            if let Some(&v) = src_row.get(src_x as usize * channels + c) {
                                sums[x * channels + c] += k * to_k(v);
                            }
                        }
                    }
                }
            }
            for (d, sum) in dst_row.iter_mut().zip(&sums) {
                *d = T::saturate_from_f64(sum.as_());
            }
        });

    dst
}

// Helper: General 2D filter (for Laplacian ksize=1 or others)
fn filter_2d<T>(
    src: &Matrix<T>,
    kernel: &[f64],
    kw: i32,
    kh: i32,
    scale: f64,
    delta: f64,
    border_type: BorderTypes,
) -> Result<Matrix<T>>
where
    T: Default + Clone + ToPrimitive + FromPrimitive + NumCast + SaturateCast + Copy + Send + Sync,
{
    let rows = src.rows;
    let cols = src.cols;
    let channels = src.channels;
    let rows_i32 = rows as i32;
    let cols_i32 = cols as i32;

    let anchor_x = kw / 2;
    let anchor_y = kh / 2;

    let mut dst = Matrix::<T>::new(rows, cols, channels);

    dst.data
        .par_chunks_mut(cols * channels)
        .enumerate()
        .for_each(|(y, row_data)| {
            let y_i32 = y as i32;
            for (x, pixel) in row_data.chunks_exact_mut(channels).enumerate() {
                let x_i32 = x as i32;
                for (c, comp) in pixel.iter_mut().enumerate() {
                    let mut sum = 0.0;
                    for ky in 0..kh {
                        let src_y =
                            border_interpolate(y_i32 + ky - anchor_y, rows_i32, border_type);
                        for kx in 0..kw {
                            let src_x =
                                border_interpolate(x_i32 + kx - anchor_x, cols_i32, border_type);
                            if let Some(val) = src.at(src_y, src_x, c) {
                                sum += ToPrimitive::to_f64(val).unwrap_or(0.0)
                                    * kernel[(ky * kw + kx) as usize];
                            }
                        }
                    }
                    let final_val = sum * scale + delta;
                    *comp = T::saturate_from_f64(final_val);
                }
            }
        });

    Ok(dst)
}
