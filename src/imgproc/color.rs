/*
 *  color.rs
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

#[cfg(feature = "parallel")]
use rayon::prelude::*;

#[cfg(feature = "simd")]
use crate::imgproc::simd::{
    simd_bgr_to_gray_u8, simd_bgra_to_gray_u8, simd_rgb_to_gray_u8, simd_rgba_to_gray_u8,
};

use crate::core::error::Result;
use crate::core::logging::tags;
use crate::core::Matrix;
use crate::cv_bail;

// ---------------------------------------------------------------------------
//  Fixed-point luma, shared by the scalar rows and the kernels in `simd.rs`
// ---------------------------------------------------------------------------

/// 15-bit luma weights and shift of OpenCV's `RGB2Gray<uchar>`: `RY15`, `GY15`, `BY15` and
/// `gray_shift`. The weights add up to `1 << GRAY_SHIFT`.
/// <https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/color.simd_helpers.hpp#L16-L24>
const RY15: u32 = 9798;
const GY15: u32 = 19235;
const BY15: u32 = 3735;
const GRAY_SHIFT: u32 = 15;

/// Luma of one 8-bit pixel: `(9798 R + 19235 G + 3735 B + 16384) >> 15`, OpenCV's
/// `CV_DESCALE(b*cb + g*cg + r*cr, shift)`. At most 255, so the cast never truncates.
/// <https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/color_rgb.simd.hpp#L660-L748>
///
/// The sum needs 23 bits. To stay in 16 bits, which doubles the lanes the row loops vectorise
/// to, it is taken relative to G, whose weight is `2^15` minus the other two:
/// `G + ((9798 (R - G) + 3735 (B - G) + 16384) >> 15)`. The two weights are then split at bit
/// 7: the sum is `128 * high + low`, and `(128 * high + low) >> 15 == (high + (low >> 7)) >> 8`
/// exactly. `|high|` is at most `255 * 105 + 128` and `|low|` at most `255 * 93`, so neither
/// overflows an `i16`.
#[inline(always)]
pub(crate) fn luma_u8(r: u8, g: u8, b: u8) -> u8 {
    const _: () = assert!(RY15 + GY15 + BY15 == 1 << GRAY_SHIFT);
    const R_HIGH: i16 = (RY15 >> 7) as i16;
    const R_LOW: i16 = (RY15 & 127) as i16;
    const B_HIGH: i16 = (BY15 >> 7) as i16;
    const B_LOW: i16 = (BY15 & 127) as i16;
    /// `16384 / 128`: the rounding term has no low part.
    const HALF: i16 = 1 << (GRAY_SHIFT - 1 - 7);
    let g = i16::from(g);
    let (r, b) = (i16::from(r) - g, i16::from(b) - g);
    let high = r * R_HIGH + b * B_HIGH + HALF;
    let low = r * R_LOW + b * B_LOW;
    (g + ((high + (low >> 7)) >> (GRAY_SHIFT - 7))) as u8
}

/// Rejects what OpenCV's `cvtColor` rejects: a channel count other than `channels`
/// (`VScn::contains(scn)`) and an empty image (`!_src.empty()`).
fn check_input(fn_name: &str, input: &Matrix<u8>, channels: usize) -> Result<()> {
    if input.channels != channels {
        cv_bail!(
            tags::IMGPROC,
            InvalidInput,
            "{}: source must have {} channel(s) (got {})",
            fn_name,
            channels,
            input.channels
        );
    }
    if input.rows == 0 || input.cols == 0 {
        cv_bail!(
            tags::IMGPROC,
            InvalidInput,
            "{}: source must not be empty (got {}x{})",
            fn_name,
            input.rows,
            input.cols
        );
    }
    Ok(())
}

// ---------------------------------------------------------------------------
//  Row-level kernels — SIMD or scalar depending on feature flags
// ---------------------------------------------------------------------------

/// Process one row of RGB→gray conversion.
#[inline(always)]
fn rgb_to_gray_row(out_row: &mut [u8], in_row: &[u8]) {
    #[cfg(feature = "simd")]
    {
        simd_rgb_to_gray_u8(out_row, in_row);
    }
    #[cfg(not(feature = "simd"))]
    {
        for (out_pixel, in_val) in out_row.iter_mut().zip(in_row.as_chunks::<3>().0.iter()) {
            *out_pixel = luma_u8(in_val[0], in_val[1], in_val[2]);
        }
    }
}

/// Process one row of BGR→gray conversion.
#[inline(always)]
fn bgr_to_gray_row(out_row: &mut [u8], in_row: &[u8]) {
    #[cfg(feature = "simd")]
    {
        simd_bgr_to_gray_u8(out_row, in_row);
    }
    #[cfg(not(feature = "simd"))]
    {
        for (out_pixel, in_val) in out_row.iter_mut().zip(in_row.as_chunks::<3>().0.iter()) {
            *out_pixel = luma_u8(in_val[2], in_val[1], in_val[0]);
        }
    }
}

/// Process one row of RGBA→gray conversion (alpha ignored).
#[inline(always)]
fn rgba_to_gray_row(out_row: &mut [u8], in_row: &[u8]) {
    #[cfg(feature = "simd")]
    {
        simd_rgba_to_gray_u8(out_row, in_row);
    }
    #[cfg(not(feature = "simd"))]
    {
        for (out_pixel, in_val) in out_row.iter_mut().zip(in_row.as_chunks::<4>().0.iter()) {
            *out_pixel = luma_u8(in_val[0], in_val[1], in_val[2]);
        }
    }
}

/// Process one row of BGRA→gray conversion (alpha ignored).
#[inline(always)]
fn bgra_to_gray_row(out_row: &mut [u8], in_row: &[u8]) {
    #[cfg(feature = "simd")]
    {
        simd_bgra_to_gray_u8(out_row, in_row);
    }
    #[cfg(not(feature = "simd"))]
    {
        for (out_pixel, in_val) in out_row.iter_mut().zip(in_row.as_chunks::<4>().0.iter()) {
            *out_pixel = luma_u8(in_val[2], in_val[1], in_val[0]);
        }
    }
}

/// Color conversion codes for cvt_color.
/// Mimics OpenCV's cv::ColorConversionCodes.
#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColorConversionCode {
    /// Convert BGR to Grayscale
    COLOR_BGR2GRAY,
    /// Convert RGB to Grayscale
    COLOR_RGB2GRAY,
    /// Convert BGRA to Grayscale
    COLOR_BGRA2GRAY,
    /// Convert RGBA to Grayscale
    COLOR_RGBA2GRAY,
    /// Convert Grayscale to RGB
    COLOR_GRAY2RGB,
    /// Convert Grayscale to BGR
    COLOR_GRAY2BGR,
    /// Convert Grayscale to RGBA
    COLOR_GRAY2RGBA,
    /// Convert Grayscale to BGRA
    COLOR_GRAY2BGRA,
}

/// Converts an image from one color space to another.
///
/// This is the main wrapper function that mimics OpenCV's `cv::cvtColor`.
///
/// The eight conversions match OpenCV 4.10.0 exactly on `u8` images. Unlike `cv::cvtColor`,
/// only `u8` input is supported (OpenCV also takes `CV_16U` and `CV_32F`), and there is no
/// `dstCn` argument.
///
/// # Errors
///
/// `InvalidInput`, naming the conversion function, if `src` does not have the number of
/// channels `code` expects or is empty (no rows or no columns). OpenCV rejects both too.
pub fn cvt_color(src: &Matrix<u8>, code: ColorConversionCode) -> Result<Matrix<u8>> {
    match code {
        ColorConversionCode::COLOR_RGB2GRAY => cvt_color_rgb_to_gray(src),
        ColorConversionCode::COLOR_BGR2GRAY => cvt_color_bgr_to_gray(src),
        ColorConversionCode::COLOR_RGBA2GRAY => cvt_color_rgba_to_gray(src),
        ColorConversionCode::COLOR_BGRA2GRAY => cvt_color_bgra_to_gray(src),
        ColorConversionCode::COLOR_GRAY2RGB => cvt_color_gray_to_rgb(src),
        ColorConversionCode::COLOR_GRAY2BGR => cvt_color_gray_to_bgr(src),
        ColorConversionCode::COLOR_GRAY2RGBA => cvt_color_gray_to_rgba(src),
        ColorConversionCode::COLOR_GRAY2BGRA => cvt_color_gray_to_bgra(src),
    }
}

/// Converts an 8-bit RGB image to an 8-bit Grayscale image.
///
/// `Y = (9798 R + 19235 G + 3735 B + 16384) >> 15`, the 15-bit fixed-point form of
/// `0.299 R + 0.587 G + 0.114 B` that OpenCV 4.10.0 uses for `CV_8U`. The result equals
/// `cv::cvtColor` on every (R, G, B) triple, with or without the `simd` feature.
///
/// # Errors
///
/// `InvalidInput` if `input` does not have 3 channels or is empty, as OpenCV.
///
/// # Performance
///
/// With the `simd` feature enabled, uses fixed-point SIMD arithmetic achieving
/// ~1.9x speedup over scalar. Combined with `parallel`, reaches ~6.6x total
/// speedup on 1024x1024 images.
pub fn cvt_color_rgb_to_gray(input: &Matrix<u8>) -> Result<Matrix<u8>> {
    check_input("cvt_color_rgb_to_gray", input, 3)?;

    let mut output = Matrix::<u8>::new(input.rows, input.cols, 1);
    let out_row_len = output.cols;
    let in_row_len = input.cols * 3;

    #[cfg(feature = "parallel")]
    {
        output
            .data
            .par_chunks_exact_mut(out_row_len)
            .zip(input.data.par_chunks_exact(in_row_len))
            .for_each(|(out_row, in_row)| {
                rgb_to_gray_row(out_row, in_row);
            });
    }

    #[cfg(not(feature = "parallel"))]
    {
        output
            .data
            .chunks_exact_mut(out_row_len)
            .zip(input.data.chunks_exact(in_row_len))
            .for_each(|(out_row, in_row)| {
                rgb_to_gray_row(out_row, in_row);
            });
    }

    Ok(output)
}

/// Converts an 8-bit BGR image to an 8-bit Grayscale image.
///
/// `Y = (9798 R + 19235 G + 3735 B + 16384) >> 15`, the 15-bit fixed-point form of
/// `0.299 R + 0.587 G + 0.114 B` that OpenCV 4.10.0 uses for `CV_8U`. The result equals
/// `cv::cvtColor` on every (R, G, B) triple, with or without the `simd` feature.
///
/// # Errors
///
/// `InvalidInput` if `input` does not have 3 channels or is empty, as OpenCV.
///
/// # Performance
///
/// With the `simd` feature enabled, uses fixed-point SIMD arithmetic.
/// Combined with `parallel`, reaches ~5.7x total speedup on 1024x1024 images.
pub fn cvt_color_bgr_to_gray(input: &Matrix<u8>) -> Result<Matrix<u8>> {
    check_input("cvt_color_bgr_to_gray", input, 3)?;

    let mut output = Matrix::<u8>::new(input.rows, input.cols, 1);
    let out_row_len = output.cols;
    let in_row_len = input.cols * 3;

    #[cfg(feature = "parallel")]
    {
        output
            .data
            .par_chunks_exact_mut(out_row_len)
            .zip(input.data.par_chunks_exact(in_row_len))
            .for_each(|(out_row, in_row)| {
                bgr_to_gray_row(out_row, in_row);
            });
    }

    #[cfg(not(feature = "parallel"))]
    {
        output
            .data
            .chunks_exact_mut(out_row_len)
            .zip(input.data.chunks_exact(in_row_len))
            .for_each(|(out_row, in_row)| {
                bgr_to_gray_row(out_row, in_row);
            });
    }

    Ok(output)
}

/// Converts an 8-bit RGBA image to an 8-bit Grayscale image.
///
/// `Y = (9798 R + 19235 G + 3735 B + 16384) >> 15`, the 15-bit fixed-point form of
/// `0.299 R + 0.587 G + 0.114 B` that OpenCV 4.10.0 uses for `CV_8U`. The result equals
/// `cv::cvtColor` on every (R, G, B) triple, with or without the `simd` feature. Alpha is
/// ignored.
///
/// # Errors
///
/// `InvalidInput` if `input` does not have 4 channels or is empty, as OpenCV.
///
/// # Performance
///
/// With the `simd` feature enabled, uses fixed-point SIMD arithmetic.
/// Combined with `parallel`, reaches ~5.7x total speedup on 1024x1024 images.
pub fn cvt_color_rgba_to_gray(input: &Matrix<u8>) -> Result<Matrix<u8>> {
    check_input("cvt_color_rgba_to_gray", input, 4)?;

    let mut output = Matrix::<u8>::new(input.rows, input.cols, 1);
    let out_row_len = output.cols;
    let in_row_len = input.cols * 4;

    #[cfg(feature = "parallel")]
    {
        output
            .data
            .par_chunks_exact_mut(out_row_len)
            .zip(input.data.par_chunks_exact(in_row_len))
            .for_each(|(out_row, in_row)| {
                rgba_to_gray_row(out_row, in_row);
            });
    }

    #[cfg(not(feature = "parallel"))]
    {
        output
            .data
            .chunks_exact_mut(out_row_len)
            .zip(input.data.chunks_exact(in_row_len))
            .for_each(|(out_row, in_row)| {
                rgba_to_gray_row(out_row, in_row);
            });
    }

    Ok(output)
}

/// Converts an 8-bit BGRA image to an 8-bit Grayscale image.
///
/// `Y = (9798 R + 19235 G + 3735 B + 16384) >> 15`, the 15-bit fixed-point form of
/// `0.299 R + 0.587 G + 0.114 B` that OpenCV 4.10.0 uses for `CV_8U`. The result equals
/// `cv::cvtColor` on every (R, G, B) triple, with or without the `simd` feature. Alpha is
/// ignored.
///
/// # Errors
///
/// `InvalidInput` if `input` does not have 4 channels or is empty, as OpenCV.
///
/// # Performance
///
/// With the `simd` feature enabled, uses fixed-point SIMD arithmetic.
/// Combined with `parallel`, achieves significant speedup on 1024x1024 images.
pub fn cvt_color_bgra_to_gray(input: &Matrix<u8>) -> Result<Matrix<u8>> {
    check_input("cvt_color_bgra_to_gray", input, 4)?;

    let mut output = Matrix::<u8>::new(input.rows, input.cols, 1);
    let out_row_len = output.cols;
    let in_row_len = input.cols * 4;

    #[cfg(feature = "parallel")]
    {
        output
            .data
            .par_chunks_exact_mut(out_row_len)
            .zip(input.data.par_chunks_exact(in_row_len))
            .for_each(|(out_row, in_row)| {
                bgra_to_gray_row(out_row, in_row);
            });
    }

    #[cfg(not(feature = "parallel"))]
    {
        output
            .data
            .chunks_exact_mut(out_row_len)
            .zip(input.data.chunks_exact(in_row_len))
            .for_each(|(out_row, in_row)| {
                bgra_to_gray_row(out_row, in_row);
            });
    }

    Ok(output)
}

/// Converts an 8-bit Grayscale image to an 8-bit RGB image.
///
/// # Errors
///
/// `InvalidInput` if `input` is not single-channel or is empty, as OpenCV.
pub fn cvt_color_gray_to_rgb(input: &Matrix<u8>) -> Result<Matrix<u8>> {
    check_input("cvt_color_gray_to_rgb", input, 1)?;

    let mut output = Matrix::<u8>::new(input.rows, input.cols, 3);
    let out_row_len = output.cols * 3;
    let in_row_len = input.cols;

    #[cfg(feature = "parallel")]
    {
        output
            .data
            .par_chunks_exact_mut(out_row_len)
            .zip(input.data.par_chunks_exact(in_row_len))
            .for_each(|(out_row, in_row)| {
                for (out_val, in_pixel) in
                    out_row.as_chunks_mut::<3>().0.iter_mut().zip(in_row.iter())
                {
                    let v = *in_pixel;
                    out_val[0] = v;
                    out_val[1] = v;
                    out_val[2] = v;
                }
            });
    }

    #[cfg(not(feature = "parallel"))]
    {
        output
            .data
            .chunks_exact_mut(out_row_len)
            .zip(input.data.chunks_exact(in_row_len))
            .for_each(|(out_row, in_row)| {
                for (out_val, in_pixel) in
                    out_row.as_chunks_mut::<3>().0.iter_mut().zip(in_row.iter())
                {
                    let v = *in_pixel;
                    out_val[0] = v;
                    out_val[1] = v;
                    out_val[2] = v;
                }
            });
    }

    Ok(output)
}

/// Converts an 8-bit Grayscale image to an 8-bit BGR image.
///
/// # Errors
///
/// `InvalidInput` if `input` is not single-channel or is empty, as OpenCV.
pub fn cvt_color_gray_to_bgr(input: &Matrix<u8>) -> Result<Matrix<u8>> {
    check_input("cvt_color_gray_to_bgr", input, 1)?;

    let mut output = Matrix::<u8>::new(input.rows, input.cols, 3);
    let out_row_len = output.cols * 3;
    let in_row_len = input.cols;

    #[cfg(feature = "parallel")]
    {
        output
            .data
            .par_chunks_exact_mut(out_row_len)
            .zip(input.data.par_chunks_exact(in_row_len))
            .for_each(|(out_row, in_row)| {
                for (out_val, in_pixel) in
                    out_row.as_chunks_mut::<3>().0.iter_mut().zip(in_row.iter())
                {
                    let v = *in_pixel;
                    out_val[0] = v;
                    out_val[1] = v;
                    out_val[2] = v;
                }
            });
    }

    #[cfg(not(feature = "parallel"))]
    {
        output
            .data
            .chunks_exact_mut(out_row_len)
            .zip(input.data.chunks_exact(in_row_len))
            .for_each(|(out_row, in_row)| {
                for (out_val, in_pixel) in
                    out_row.as_chunks_mut::<3>().0.iter_mut().zip(in_row.iter())
                {
                    let v = *in_pixel;
                    out_val[0] = v;
                    out_val[1] = v;
                    out_val[2] = v;
                }
            });
    }

    Ok(output)
}

/// Converts an 8-bit Grayscale image to an 8-bit RGBA image.
/// Alpha channel is set to 255 (fully opaque).
///
/// # Errors
///
/// `InvalidInput` if `input` is not single-channel or is empty, as OpenCV.
pub fn cvt_color_gray_to_rgba(input: &Matrix<u8>) -> Result<Matrix<u8>> {
    check_input("cvt_color_gray_to_rgba", input, 1)?;

    let mut output = Matrix::<u8>::new(input.rows, input.cols, 4);
    let out_row_len = output.cols * 4;
    let in_row_len = input.cols;

    #[cfg(feature = "parallel")]
    {
        output
            .data
            .par_chunks_exact_mut(out_row_len)
            .zip(input.data.par_chunks_exact(in_row_len))
            .for_each(|(out_row, in_row)| {
                for (out_val, in_pixel) in
                    out_row.as_chunks_mut::<4>().0.iter_mut().zip(in_row.iter())
                {
                    let v = *in_pixel;
                    out_val[0] = v;
                    out_val[1] = v;
                    out_val[2] = v;
                    out_val[3] = 255;
                }
            });
    }

    #[cfg(not(feature = "parallel"))]
    {
        output
            .data
            .chunks_exact_mut(out_row_len)
            .zip(input.data.chunks_exact(in_row_len))
            .for_each(|(out_row, in_row)| {
                for (out_val, in_pixel) in
                    out_row.as_chunks_mut::<4>().0.iter_mut().zip(in_row.iter())
                {
                    let v = *in_pixel;
                    out_val[0] = v;
                    out_val[1] = v;
                    out_val[2] = v;
                    out_val[3] = 255;
                }
            });
    }

    Ok(output)
}

/// Converts an 8-bit Grayscale image to an 8-bit BGRA image.
/// Alpha channel is set to 255 (fully opaque).
///
/// # Errors
///
/// `InvalidInput` if `input` is not single-channel or is empty, as OpenCV.
pub fn cvt_color_gray_to_bgra(input: &Matrix<u8>) -> Result<Matrix<u8>> {
    check_input("cvt_color_gray_to_bgra", input, 1)?;

    let mut output = Matrix::<u8>::new(input.rows, input.cols, 4);
    let out_row_len = output.cols * 4;
    let in_row_len = input.cols;

    #[cfg(feature = "parallel")]
    {
        output
            .data
            .par_chunks_exact_mut(out_row_len)
            .zip(input.data.par_chunks_exact(in_row_len))
            .for_each(|(out_row, in_row)| {
                for (out_val, in_pixel) in
                    out_row.as_chunks_mut::<4>().0.iter_mut().zip(in_row.iter())
                {
                    let v = *in_pixel;
                    out_val[0] = v;
                    out_val[1] = v;
                    out_val[2] = v;
                    out_val[3] = 255;
                }
            });
    }

    #[cfg(not(feature = "parallel"))]
    {
        output
            .data
            .chunks_exact_mut(out_row_len)
            .zip(input.data.chunks_exact(in_row_len))
            .for_each(|(out_row, in_row)| {
                for (out_val, in_pixel) in
                    out_row.as_chunks_mut::<4>().0.iter_mut().zip(in_row.iter())
                {
                    let v = *in_pixel;
                    out_val[0] = v;
                    out_val[1] = v;
                    out_val[2] = v;
                    out_val[3] = 255;
                }
            });
    }

    Ok(output)
}
