/*
 *  histogram.rs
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
 *  Author(s): XiaoPengYouCode https://github.com/XiaoPengYouCode
 *
 */

use core::cmp::Ordering;
use core::ops::Shl;

use alloc::{vec, vec::Vec};
#[allow(unused_imports)]
use num_traits::Float;
use num_traits::ToPrimitive;

use crate::core::error::Result;
use crate::core::logging::tags;
use crate::core::types::{BorderTypes, Size2i};
use crate::core::utils::border_interpolate;
use crate::core::{Matrix, SaturateCast};
use crate::cv_bail;
use crate::cv_err;
use crate::imgproc::depth::{depth_of, Depth};
use crate::imgproc::geometric::cv_round_f32;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

// ---------------------------------------------------------------------------
//  Enums
// ---------------------------------------------------------------------------

/// Comparison method for `compare_hist`.
///
/// Mirrors OpenCV's `HistCompMethods`
/// ([imgproc.hpp L505-L530](https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/include/opencv2/imgproc.hpp#L505-L530)),
/// and the discriminants are OpenCV's: `Correl` = `HISTCMP_CORREL` = 0,
/// `ChiSqr` = `HISTCMP_CHISQR` = 1, `Intersection` = `HISTCMP_INTERSECT` = 2,
/// `Bhattacharyya` = `HISTCMP_BHATTACHARYYA` = 3, `ChiSqrAlt` = `HISTCMP_CHISQR_ALT` = 4
/// and `KullbackLeibler` = `HISTCMP_KL_DIV` = 5. Up to 0.12.0 `ChiSqrAlt`, `Intersection`
/// and `Bhattacharyya` were 2, 3 and 4. OpenCV's `HISTCMP_HELLINGER` synonym of
/// `Bhattacharyya` has no variant of its own.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HistCompMethods {
    Correl = 0,
    ChiSqr = 1,
    Intersection = 2,
    Bhattacharyya = 3,
    ChiSqrAlt = 4,
    KullbackLeibler = 5,
}

/// The range specification for a single histogram dimension.
#[derive(Debug, Clone)]
pub enum RangeSpec {
    Uniform(f32, f32),
    NonUniform(Vec<f32>),
}

// ---------------------------------------------------------------------------
//  Multi-image channel resolution
// ---------------------------------------------------------------------------

/// Resolves a global channel index across multiple images into
/// `(image_index, local_channel_index)`.
///
/// OpenCV semantics: channels are numbered sequentially across images.
fn resolve_channel<T>(global_ch: usize, images: &[&Matrix<T>]) -> Result<(usize, usize)> {
    let mut remaining = global_ch;
    for (img_idx, img) in images.iter().enumerate() {
        if remaining < img.channels {
            return Ok((img_idx, remaining));
        }
        remaining -= img.channels;
    }
    cv_bail!(
        tags::IMGPROC,
        InvalidInput,
        "resolve_channel: global channel {} exceeds total channels {}",
        global_ch,
        images.iter().map(|i| i.channels).sum::<usize>()
    );
}

/// Reads a single pixel value from multi-image channel indexing and converts to `f32`.
#[inline(always)]
fn read_pixel_f32<T: ToPrimitive + Clone + Default>(
    images: &[&Matrix<T>],
    global_ch: usize,
    y: usize,
    x: usize,
) -> Option<f32> {
    let (img_idx, local_ch) = resolve_channel(global_ch, images).ok()?;
    images[img_idx].get(y, x, local_ch)?.to_f32()
}

// ---------------------------------------------------------------------------
//  Bin mapping helpers
// ---------------------------------------------------------------------------

#[inline(always)]
fn uniform_bin(val: f32, range_lo: f32, range_hi: f32, hist_size: usize) -> Option<usize> {
    if hist_size == 0 {
        return None;
    }
    if val < range_lo || val >= range_hi {
        return None;
    }
    let idx = ((val - range_lo) * (hist_size as f32) / (range_hi - range_lo)) as i32;
    Some(idx.clamp(0, hist_size as i32 - 1) as usize)
}

#[inline(always)]
fn nonuniform_bin(val: f32, boundaries: &[f32], hist_size: usize) -> Option<usize> {
    if hist_size == 0 || boundaries.len() <= hist_size {
        return None;
    }
    if val < boundaries[0] || val >= boundaries[hist_size] {
        return None;
    }
    // Find the first boundary that is strictly greater than val,
    // then subtract 1 to get the bin index.
    match boundaries[..=hist_size]
        .binary_search_by(|b| b.partial_cmp(&val).unwrap_or(Ordering::Less))
    {
        Ok(idx) => {
            // val == boundaries[idx]: bin is idx (left-inclusive)
            // bin i = [boundaries[i], boundaries[i+1])
            // If val == b1, it belongs to bin 1: [b1, b2)
            // binary_search finds idx where b[idx] == val
            // So bin = idx. But if idx == 0 and val == b0, bin = 0.
            if idx <= hist_size {
                Some(idx)
            } else {
                None
            }
        }
        Err(idx) => {
            // boundaries[idx-1] <= val < boundaries[idx]
            if idx > 0 && idx <= hist_size {
                Some(idx - 1)
            } else {
                None
            }
        }
    }
}

fn map_bin(val: f32, range: &RangeSpec, hist_size: usize) -> Option<usize> {
    match range {
        RangeSpec::Uniform(lo, hi) => uniform_bin(val, *lo, *hi, hist_size),
        RangeSpec::NonUniform(boundaries) => nonuniform_bin(val, boundaries, hist_size),
    }
}

/// Validates that `hist_size` and `ranges` describe a well-formed set of
/// histogram dimensions, shared by `calc_hist` and `calc_back_project` so
/// the two can't drift: `hist_size[d] > 0`, `Uniform(lo, hi)` satisfies
/// `lo < hi` (also rejects NaN, since `partial_cmp` returns `None` for it),
/// and `NonUniform(boundaries)` has exactly `hist_size[d] + 1` strictly
/// increasing entries.
///
/// `fn_name` is used as the error-message prefix so callers keep their own
/// identity in the message (e.g. `"calc_hist: ..."` vs
/// `"calc_back_project: ..."`).
fn validate_hist_ranges(fn_name: &str, hist_size: &[usize], ranges: &[RangeSpec]) -> Result<()> {
    for (d, &sz) in hist_size.iter().enumerate() {
        if sz == 0 {
            cv_bail!(
                tags::IMGPROC,
                InvalidInput,
                "{}: hist_size[{}] must be > 0 (got 0)",
                fn_name,
                d
            );
        }
        match &ranges[d] {
            RangeSpec::Uniform(lo, hi) => {
                if lo.partial_cmp(hi) != Some(Ordering::Less) {
                    cv_bail!(
                        tags::IMGPROC,
                        InvalidInput,
                        "{}: Uniform range [{}] must satisfy lo < hi (got {} >= {})",
                        fn_name,
                        d,
                        lo,
                        hi
                    );
                }
            }
            RangeSpec::NonUniform(boundaries) => {
                let expected_len = sz.checked_add(1).ok_or_else(|| {
                    cv_err!(
                        tags::IMGPROC,
                        InvalidInput,
                        "{}: hist_size[{}] ({}) is too large (hist_size[{}]+1 overflows)",
                        fn_name,
                        d,
                        sz,
                        d
                    )
                })?;
                if boundaries.len() != expected_len {
                    cv_bail!(
                        tags::IMGPROC,
                        InvalidInput,
                        "{}: NonUniform boundaries[{}] length {} must be hist_size[{}]+1 ({})",
                        fn_name,
                        d,
                        boundaries.len(),
                        d,
                        expected_len
                    );
                }
                for k in 0..boundaries.len() - 1 {
                    if boundaries[k].partial_cmp(&boundaries[k + 1]) != Some(Ordering::Less) {
                        cv_bail!(
                            tags::IMGPROC,
                            InvalidInput,
                            "{}: NonUniform boundaries[{}][{}] ({}) must be < boundaries[{}][{}] ({})",
                            fn_name,
                            d,
                            k,
                            boundaries[k],
                            d,
                            k + 1,
                            boundaries[k + 1]
                        );
                    }
                }
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
//  calc_hist
// ---------------------------------------------------------------------------

/// Calculates a multi-dimensional histogram of a set of images.
///
/// * `images` - Slice of input images (may have multiple channels).
/// * `channels` - Global channel indices used for histogram computation.
///   Channel numbering spans across images: if `images[0]` has 3 channels
///   and `images[1]` has 1 channel, then channel 3 refers to `images[1]`'s channel 0.
/// * `mask` - Optional mask. Must have the same size as `images[0]`.
/// * `hist_size` - Number of bins per dimension.
/// * `ranges` - One `RangeSpec` per dimension. `Uniform(lo, hi)` for uniform bins,
///   `NonUniform(boundaries)` for explicit boundaries.
/// * `accumulate` - If true, adds to the returned histogram rather than clearing.
///   On first call, pass `None` for `hist` or create a zero histogram.
///
/// Returns a flattened `Matrix<f32>` histogram of size `(product(hist_size), 1, 1)`.
pub fn calc_hist<T: ToPrimitive + Clone + Default + Send + Sync>(
    images: &[&Matrix<T>],
    channels: &[usize],
    mask: Option<&Matrix<u8>>,
    hist_size: &[usize],
    ranges: &[RangeSpec],
    accumulate: bool,
    hist: Option<&Matrix<f32>>,
) -> Result<Matrix<f32>> {
    let dims = hist_size.len();
    if dims == 0 {
        cv_bail!(
            tags::IMGPROC,
            InvalidInput,
            "calc_hist: hist_size must not be empty"
        );
    }
    if images.is_empty() {
        cv_bail!(
            tags::IMGPROC,
            InvalidInput,
            "calc_hist: images must not be empty"
        );
    }
    if channels.len() != dims {
        cv_bail!(
            tags::IMGPROC,
            InvalidInput,
            "calc_hist: channels length ({}) must match hist_size length ({})",
            channels.len(),
            dims
        );
    }
    if ranges.len() != dims {
        cv_bail!(
            tags::IMGPROC,
            InvalidInput,
            "calc_hist: ranges length ({}) must match hist_size length ({})",
            ranges.len(),
            dims
        );
    }

    let rows = images[0].rows;
    let cols = images[0].cols;

    for img in images.iter() {
        if img.rows != rows || img.cols != cols {
            cv_bail!(
                tags::IMGPROC,
                InvalidInput,
                "calc_hist: all images must have the same size"
            );
        }
    }

    if let Some(m) = mask {
        if m.rows != rows || m.cols != cols {
            cv_bail!(
                tags::IMGPROC,
                InvalidInput,
                "calc_hist: mask must have the same size as images"
            );
        }
        if m.channels != 1 {
            cv_bail!(
                tags::IMGPROC,
                InvalidInput,
                "calc_hist: mask must be single-channel (got {})",
                m.channels
            );
        }
    }

    // Validate channel indices
    for &ch in channels {
        let _ = resolve_channel(ch, images)?;
    }

    // Validate hist_size and ranges (prevents panics in bin mapping)
    validate_hist_ranges("calc_hist", hist_size, ranges)?;

    let total_bins: usize = hist_size.iter().product();

    // Validate accumulate histogram size to prevent OOB
    if accumulate {
        if let Some(h) = hist {
            let hist_len = h.data.len();
            if hist_len != total_bins {
                cv_bail!(
                    tags::IMGPROC,
                    InvalidInput,
                    "calc_hist: accumulate hist length {} does not match product(hist_size) {}",
                    hist_len,
                    total_bins
                );
            }
        }
    }

    let mut hist_data = if accumulate {
        hist.map(|h| h.data.clone())
            .unwrap_or_else(|| vec![0.0f32; total_bins])
    } else {
        vec![0.0f32; total_bins]
    };

    // Strides (row-major, last dim varies fastest)
    let mut strides = vec![1usize; dims];
    for i in (0..dims - 1).rev() {
        strides[i] = strides[i + 1] * hist_size[i + 1];
    }

    let accumulate_row = |local: &mut [f32], y: usize| {
        for x in 0..cols {
            if let Some(m) = mask {
                if let Some(&v) = m.get(y, x, 0) {
                    if v == 0 {
                        continue;
                    }
                }
            }

            let mut bin_idx = 0usize;
            let mut out_of_range = false;

            for d in 0..dims {
                let val = read_pixel_f32(images, channels[d], y, x).unwrap_or(0.0);
                match map_bin(val, &ranges[d], hist_size[d]) {
                    Some(b) => bin_idx += b * strides[d],
                    None => {
                        out_of_range = true;
                        break;
                    }
                }
            }

            if !out_of_range {
                local[bin_idx] += 1.0;
            }
        }
    };

    #[cfg(feature = "parallel")]
    {
        let partial = (0..rows)
            .into_par_iter()
            .fold(
                || vec![0.0f32; total_bins],
                |mut local, y| {
                    accumulate_row(&mut local, y);
                    local
                },
            )
            .reduce(
                || vec![0.0f32; total_bins],
                |mut a, b| {
                    for (av, bv) in a.iter_mut().zip(b.iter()) {
                        *av += bv;
                    }
                    a
                },
            );
        for (hv, pv) in hist_data.iter_mut().zip(partial.iter()) {
            *hv += pv;
        }
    }

    #[cfg(not(feature = "parallel"))]
    {
        for y in 0..rows {
            accumulate_row(&mut hist_data, y);
        }
    }

    Ok(Matrix::from_vec(total_bins, 1, 1, hist_data))
}

// ---------------------------------------------------------------------------
//  calc_back_project
// ---------------------------------------------------------------------------

/// Calculates the back projection of a histogram.
///
/// * `images` - Slice of input images.
/// * `channels` - Global channel indices (same semantics as `calc_hist`).
/// * `hist_size` - Number of bins per dimension, matching how `hist` was built
///   by `calc_hist`. `hist`'s flattened bin count alone cannot recover this
///   shape unambiguously (e.g. 8 bins could be `[8]`, `[2, 4]`, `[4, 2]`, ...),
///   so it must be supplied explicitly rather than guessed.
/// * `hist` - Input histogram (`f32`, flattened multi-dimensional, size `product(hist_size)`).
/// * `ranges` - One `RangeSpec` per dimension.
/// * `scale` - Scale factor for the output values.
///
/// Returns a single-channel matrix of the size and the depth of the images, like
/// `cv::calcBackProject`
/// ([histogram.cpp L1610-L1641](https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/histogram.cpp#L1610-L1641)).
/// Each pixel is `saturate_cast<T>(h * scale)`, where `h` is the value of the pixel's bin and
/// the product is taken in `f32`, or 0 when the pixel is outside `ranges`:
///
/// - `u8`, `u16`: rounded to nearest with ties to even, then clamped to the range of the type;
/// - `f32`: the plain product, neither rounded nor clamped.
///
/// One result differs from OpenCV: for `u8` and `u16`, a product of 2³¹ or more gives the
/// maximum of the type here and 0 in OpenCV on x86, whose `cvRound` overflows `int` (see
/// [`SaturateCast`]).
///
/// # Errors
///
/// [`PureCvError::InvalidInput`](crate::core::PureCvError::InvalidInput) for any other depth
/// (OpenCV: error -210, `StsUnsupportedFormat`), and when the arguments do not describe a
/// histogram of `hist_size` bins over images of one size.
///
/// # Example
/// ```
/// use purecv::core::Matrix;
/// use purecv::imgproc::{calc_back_project, RangeSpec};
///
/// let img = Matrix::from_vec(1, 4, 1, vec![0u8, 1, 2, 3]);
/// let hist = Matrix::from_vec(3, 1, 1, vec![2.5f32, 3.5, 300.0]);
/// let range = [RangeSpec::Uniform(0.0, 3.0)];
/// let bp = calc_back_project(&[&img], &[0], &[3], &hist, &range, 1.0).unwrap();
/// assert_eq!(bp.data, vec![2u8, 4, 255, 0]);
/// ```
pub fn calc_back_project<T>(
    images: &[&Matrix<T>],
    channels: &[usize],
    hist_size: &[usize],
    hist: &Matrix<f32>,
    ranges: &[RangeSpec],
    scale: f32,
) -> Result<Matrix<T>>
where
    T: ToPrimitive + SaturateCast + Default + Send + Sync + 'static,
{
    if !matches!(depth_of::<T>(), Some(Depth::U8 | Depth::U16 | Depth::F32)) {
        cv_bail!(
            tags::IMGPROC,
            InvalidInput,
            "calc_back_project: images must be u8, u16 or f32"
        );
    }
    let dims = channels.len();
    if dims == 0 {
        cv_bail!(
            tags::IMGPROC,
            InvalidInput,
            "calc_back_project: channels must not be empty"
        );
    }
    if images.is_empty() {
        cv_bail!(
            tags::IMGPROC,
            InvalidInput,
            "calc_back_project: images must not be empty"
        );
    }
    if ranges.len() != dims {
        cv_bail!(
            tags::IMGPROC,
            InvalidInput,
            "calc_back_project: ranges length ({}) must match channels length ({})",
            ranges.len(),
            dims
        );
    }
    if hist_size.len() != dims {
        cv_bail!(
            tags::IMGPROC,
            InvalidInput,
            "calc_back_project: hist_size length ({}) must match channels length ({})",
            hist_size.len(),
            dims
        );
    }
    validate_hist_ranges("calc_back_project", hist_size, ranges)?;

    let rows = images[0].rows;
    let cols = images[0].cols;

    for img in images.iter() {
        if img.rows != rows || img.cols != cols {
            cv_bail!(
                tags::IMGPROC,
                InvalidInput,
                "calc_back_project: all images must have the same size"
            );
        }
    }

    // Resolved once per call, not per pixel: the image and the local channel of each dimension.
    let sources = channels
        .iter()
        .map(|&ch| resolve_channel(ch, images).map(|(img, local_ch)| (images[img], local_ch)))
        .collect::<Result<Vec<_>>>()?;

    let total_bins: usize = hist_size.iter().product();
    if total_bins == 0 {
        cv_bail!(
            tags::IMGPROC,
            InvalidInput,
            "calc_back_project: hist_size must not contain a zero dimension"
        );
    }
    let hist_len = hist.rows * hist.cols * hist.channels;
    if hist_len != total_bins {
        cv_bail!(
            tags::IMGPROC,
            InvalidInput,
            "calc_back_project: hist length {} does not match product(hist_size) {}",
            hist_len,
            total_bins
        );
    }

    let mut strides = vec![1usize; dims];
    for i in (0..dims - 1).rev() {
        strides[i] = strides[i + 1] * hist_size[i + 1];
    }

    let mut dst = Matrix::<T>::new(rows, cols, 1);

    // `chunks_mut`/`par_chunks_mut` panic on a zero chunk size regardless of
    // slice length, so a zero-width input must bail out before reaching them.
    if cols == 0 {
        return Ok(dst);
    }

    let project = |h: f32| T::saturate_from_f32(h * scale);
    // Rounding costs more than a load, so each bin is converted once, as OpenCV does for `u8`
    // (`matH` in `calcBackProj_8u`), unless the histogram has more bins than the image pixels.
    let table: Option<Vec<T>> =
        (total_bins <= dst.data.len()).then(|| hist.data.iter().map(|&h| project(h)).collect());

    let process_row = |(y, dst_row): (usize, &mut [T])| {
        'pixels: for (x, out_pixel) in dst_row.iter_mut().enumerate() {
            let mut bin_idx = 0usize;
            for (d, &(img, ch)) in sources.iter().enumerate() {
                let val = img.get(y, x, ch).and_then(T::to_f32).unwrap_or(0.0);
                match map_bin(val, &ranges[d], hist_size[d]) {
                    Some(bin) => bin_idx += bin * strides[d],
                    // out of range: `dst` is already 0
                    None => continue 'pixels,
                }
            }
            *out_pixel = match &table {
                Some(table) => table[bin_idx],
                None => project(hist.data[bin_idx]),
            };
        }
    };

    #[cfg(feature = "parallel")]
    dst.data
        .par_chunks_mut(cols)
        .enumerate()
        .for_each(process_row);

    #[cfg(not(feature = "parallel"))]
    dst.data.chunks_mut(cols).enumerate().for_each(process_row);

    Ok(dst)
}

// ---------------------------------------------------------------------------
//  compare_hist
// ---------------------------------------------------------------------------

/// Compares two dense histograms using the specified method.
///
/// Both histograms must be single-channel `f32` with the same size.
pub fn compare_hist(h1: &Matrix<f32>, h2: &Matrix<f32>, method: HistCompMethods) -> Result<f64> {
    if h1.channels != 1 || h2.channels != 1 {
        cv_bail!(
            tags::IMGPROC,
            InvalidInput,
            "compare_hist: histograms must be single-channel"
        );
    }

    let len = h1.data.len();
    if len != h2.data.len() {
        cv_bail!(
            tags::IMGPROC,
            InvalidInput,
            "compare_hist: histograms must have the same size ({} vs {})",
            len,
            h2.data.len()
        );
    }
    if len == 0 {
        cv_bail!(
            tags::IMGPROC,
            InvalidInput,
            "compare_hist: histograms must not be empty"
        );
    }

    #[cfg(feature = "simd")]
    {
        if let Some(res) =
            crate::imgproc::simd::simd_compare_hist_f32(&h1.data, &h2.data, method as u8)
        {
            return Ok(res);
        }
    }

    let n = len as f64;

    match method {
        HistCompMethods::Correl => {
            let mut s1 = 0.0f64;
            let mut s2 = 0.0f64;
            let mut s11 = 0.0f64;
            let mut s12 = 0.0f64;
            let mut s22 = 0.0f64;

            for i in 0..len {
                let a = h1.data[i] as f64;
                let b = h2.data[i] as f64;
                s1 += a;
                s2 += b;
                s11 += a * a;
                s22 += b * b;
                s12 += a * b;
            }

            let scale = 1.0 / n;
            let num = s12 - s1 * s2 * scale;
            let denom2 = (s11 - s1 * s1 * scale) * (s22 - s2 * s2 * scale);
            Ok(if denom2.abs() > f64::EPSILON {
                num / denom2.sqrt()
            } else {
                1.0
            })
        }
        HistCompMethods::ChiSqr => {
            let mut result = 0.0f64;
            for i in 0..len {
                let a = h1.data[i] as f64;
                let b = h2.data[i] as f64;
                if a.abs() > f64::EPSILON {
                    let diff = a - b;
                    result += diff * diff / a;
                }
            }
            Ok(result)
        }
        HistCompMethods::ChiSqrAlt => {
            let mut result = 0.0f64;
            for i in 0..len {
                let a = h1.data[i] as f64;
                let b = h2.data[i] as f64;
                let sum = a + b;
                if sum.abs() > f64::EPSILON {
                    let diff = a - b;
                    result += diff * diff / sum;
                }
            }
            Ok(result * 2.0)
        }
        HistCompMethods::Intersection => {
            let mut result = 0.0f64;
            for i in 0..len {
                let a = h1.data[i] as f64;
                let b = h2.data[i] as f64;
                result += a.min(b);
            }
            Ok(result)
        }
        HistCompMethods::Bhattacharyya => {
            let mut s1 = 0.0f64;
            let mut s2 = 0.0f64;
            let mut bc = 0.0f64;

            for i in 0..len {
                let a = h1.data[i] as f64;
                let b = h2.data[i] as f64;
                s1 += a;
                s2 += b;
                bc += (a * b).sqrt();
            }

            let norm = s1 * s2;
            let norm_factor = if norm.abs() > f64::EPSILON {
                1.0 / norm.sqrt()
            } else {
                1.0
            };

            Ok(((1.0 - bc * norm_factor).max(0.0)).sqrt())
        }
        HistCompMethods::KullbackLeibler => {
            let mut result = 0.0f64;
            for i in 0..len {
                let p = h1.data[i] as f64;
                let q = h2.data[i] as f64;
                if p.abs() > f64::EPSILON {
                    let q_adj = if q.abs() <= f64::EPSILON { 1e-10 } else { q };
                    result += p * (p / q_adj).ln();
                }
            }
            Ok(result)
        }
    }
}

// ---------------------------------------------------------------------------
//  equalize_hist
// ---------------------------------------------------------------------------

/// Equalizes the histogram of a grayscale image, as OpenCV's `equalizeHist`
/// ([`histogram.cpp` L3436-L3495](https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/histogram.cpp#L3436-L3495)).
///
/// The scale `255 / (total - hist[first])` and the product with the cumulative count are `f32`,
/// and the result is rounded half to even. An image of a single value is returned unchanged.
/// An empty image gives an empty image.
///
/// * `src` - Source 8-bit single-channel image.
pub fn equalize_hist(src: &Matrix<u8>) -> Result<Matrix<u8>> {
    if src.channels != 1 {
        cv_bail!(
            tags::IMGPROC,
            InvalidInput,
            "equalize_hist: source must be single-channel (got {})",
            src.channels
        );
    }

    const HIST_SZ: usize = 256;
    let mut hist = [0u32; HIST_SZ];

    for &val in src.data.iter() {
        hist[val as usize] += 1;
    }

    let mut i = 0;
    while i < HIST_SZ && hist[i] == 0 {
        i += 1;
    }

    if i == HIST_SZ {
        return Ok(Matrix::new(src.rows, src.cols, 1));
    }

    let total = src.rows * src.cols;
    if hist[i] == total as u32 {
        let mut dst = Matrix::<u8>::new(src.rows, src.cols, 1);
        for pixel in dst.data.iter_mut() {
            *pixel = i as u8;
        }
        return Ok(dst);
    }

    let scale = (HIST_SZ as f32 - 1.0) / (total as i64 - i64::from(hist[i])) as f32;
    let mut lut = [0u8; HIST_SZ];
    let mut sum = 0u32;

    lut[i] = 0;
    i += 1;
    for j in i..HIST_SZ {
        sum += hist[j];
        lut[j] = u8::saturate_from_f32(sum as f32 * scale);
    }

    let mut dst = Matrix::<u8>::new(src.rows, src.cols, 1);

    #[cfg(feature = "parallel")]
    {
        dst.data
            .par_iter_mut()
            .zip(src.data.par_iter())
            .for_each(|(d, &s)| {
                *d = lut[s as usize];
            });
    }

    #[cfg(not(feature = "parallel"))]
    {
        for (d, &s) in dst.data.iter_mut().zip(src.data.iter()) {
            *d = lut[s as usize];
        }
    }

    Ok(dst)
}

// ---------------------------------------------------------------------------
//  CLAHE
// ---------------------------------------------------------------------------

/// Contrast Limited Adaptive Histogram Equalization, as OpenCV's `cv::CLAHE`
/// ([`clahe.cpp` L118-L446](https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/clahe.cpp#L118-L446)).
///
/// The tables and the blend between tiles are computed in `f32`, in OpenCV's order, and rounded
/// half to even. As in OpenCV, an image whose sides are not both multiples of the tile grid is
/// padded at the bottom and the right with `BORDER_REFLECT_101` before the tables are built, and
/// a side that is a multiple of the grid then gets a whole extra tile (#241).
///
/// Differences from OpenCV:
/// * [`Clahe::set_bit_shift`] is a purecv extension, for both depths: the histogram has
///   `2^bits >> bit_shift` bins and the blended value is shifted back after it is rounded. The
///   default, 0, is OpenCV's behaviour.
#[derive(Debug, Clone)]
pub struct Clahe {
    clip_limit: f64,
    tiles_x: usize,
    tiles_y: usize,
    bit_shift: i32,
}

impl Clahe {
    pub fn new(clip_limit: f64, tile_grid_size: Size2i) -> Self {
        let tiles_x = tile_grid_size.width.max(0) as usize;
        let tiles_y = tile_grid_size.height.max(0) as usize;
        Self {
            clip_limit,
            tiles_x,
            tiles_y,
            bit_shift: 0,
        }
    }

    pub fn set_clip_limit(&mut self, clip_limit: f64) {
        self.clip_limit = clip_limit;
    }

    pub fn get_clip_limit(&self) -> f64 {
        self.clip_limit
    }

    pub fn set_tiles_grid_size(&mut self, tile_grid_size: Size2i) {
        self.tiles_x = tile_grid_size.width.max(0) as usize;
        self.tiles_y = tile_grid_size.height.max(0) as usize;
    }

    pub fn get_tiles_grid_size(&self) -> Size2i {
        Size2i::new(self.tiles_x as i32, self.tiles_y as i32)
    }

    pub fn set_bit_shift(&mut self, bit_shift: i32) {
        self.bit_shift = bit_shift;
    }

    pub fn get_bit_shift(&self) -> i32 {
        self.bit_shift
    }

    /// Applies CLAHE to a single-channel `u8` or `u16` image.
    ///
    /// The `src` must be `Matrix<u8>` (CV_8UC1) or `Matrix<u16>` (CV_16UC1).
    /// For u16, the function uses bit_shift to reduce the histogram size.
    pub fn apply_u8(&self, src: &Matrix<u8>) -> Result<Matrix<u8>> {
        if src.channels != 1 {
            cv_bail!(
                tags::IMGPROC,
                InvalidInput,
                "Clahe::apply_u8: source must be single-channel (got {})",
                src.channels
            );
        }
        self.apply_impl_u8(src)
    }

    pub fn apply_u16(&self, src: &Matrix<u16>) -> Result<Matrix<u16>> {
        if src.channels != 1 {
            cv_bail!(
                tags::IMGPROC,
                InvalidInput,
                "Clahe::apply_u16: source must be single-channel (got {})",
                src.channels
            );
        }
        self.apply_impl_u16(src)
    }

    fn apply_impl_u8(&self, src: &Matrix<u8>) -> Result<Matrix<u8>> {
        if self.tiles_x == 0 || self.tiles_y == 0 {
            cv_bail!(
                tags::IMGPROC,
                InvalidInput,
                "Clahe::apply_u8: tiles_x and tiles_y must be > 0 (got {}x{})",
                self.tiles_x,
                self.tiles_y
            );
        }
        if self.bit_shift < 0 || self.bit_shift > 7 {
            cv_bail!(
                tags::IMGPROC,
                InvalidInput,
                "Clahe::apply_u8: bit_shift must be in 0..=7 for u8 (got {})",
                self.bit_shift
            );
        }
        if src.rows == 0 || src.cols == 0 {
            cv_bail!(
                tags::IMGPROC,
                InvalidInput,
                "Clahe::apply_u8: source must not be empty"
            );
        }
        let hist_size = 256usize >> self.bit_shift;
        // Defensive: unreachable since bit_shift is validated to 0..=7 above.
        if hist_size == 0 {
            cv_bail!(
                tags::IMGPROC,
                InvalidInput,
                "Clahe::apply_u8: invalid hist_size 0 (bit_shift {})",
                self.bit_shift
            );
        }

        let padded = pad_for_tiles(src, self.tiles_x, self.tiles_y);
        let padded = padded.as_ref().unwrap_or(src);

        let tile_rows = padded.rows / self.tiles_y;
        let tile_cols = padded.cols / self.tiles_x;
        // Defensive: unreachable given a non-empty src and validated tiles,
        // since padding above makes the padded dims divisible by the grid.
        if tile_rows == 0 || tile_cols == 0 {
            cv_bail!(
                tags::IMGPROC,
                InvalidInput,
                "Clahe::apply_u8: tile size must be > 0 (padded {}x{} / tiles {}x{} -> tile {}x{})",
                padded.rows,
                padded.cols,
                self.tiles_x,
                self.tiles_y,
                tile_cols,
                tile_rows
            );
        }
        let tile_size_total = tile_rows * tile_cols;

        let lut_scale = (hist_size - 1) as f32 / tile_size_total as f32;

        let mut clip_limit = 0i32;
        if self.clip_limit > 0.0 {
            clip_limit = (self.clip_limit * tile_size_total as f64 / hist_size as f64) as i32;
            clip_limit = clip_limit.max(1);
        }

        let num_tiles = match self.tiles_x.checked_mul(self.tiles_y) {
            Some(v) => v,
            None => cv_bail!(
                tags::IMGPROC,
                InvalidInput,
                "Clahe::apply_u8: tiles_x * tiles_y overflow"
            ),
        };
        let lut_len = match num_tiles.checked_mul(hist_size) {
            Some(v) => v,
            None => cv_bail!(
                tags::IMGPROC,
                InvalidInput,
                "Clahe::apply_u8: lut size overflow"
            ),
        };
        let mut lut = vec![0u8; lut_len];

        let build_tile_lut = |tile_idx: usize, tile_lut: &mut [u8]| {
            let ty = tile_idx / self.tiles_x;
            let tx = tile_idx % self.tiles_x;
            let y0 = ty * tile_rows;
            let x0 = tx * tile_cols;

            let mut tile_hist = vec![0i32; hist_size];
            for dy in 0..tile_rows {
                for dx in 0..tile_cols {
                    let val = *padded.get(y0 + dy, x0 + dx, 0).unwrap_or(&0) as usize;
                    let bin = val >> self.bit_shift;
                    if bin < hist_size {
                        tile_hist[bin] += 1;
                    }
                }
            }

            clip_and_redistribute(&mut tile_hist, clip_limit, hist_size);

            let mut sum = 0i32;
            for bin in 0..hist_size {
                sum += tile_hist[bin];
                tile_lut[bin] = round_to_u8(sum as f32 * lut_scale);
            }
        };

        #[cfg(feature = "parallel")]
        {
            lut.par_chunks_mut(hist_size)
                .enumerate()
                .for_each(|(tile_idx, tile_lut)| {
                    build_tile_lut(tile_idx, tile_lut);
                });
        }

        #[cfg(not(feature = "parallel"))]
        {
            for (tile_idx, tile_lut) in lut.chunks_mut(hist_size).enumerate() {
                build_tile_lut(tile_idx, tile_lut);
            }
        }

        let mut dst = Matrix::<u8>::new(src.rows, src.cols, 1);
        interpolate_tiles(
            src,
            &mut dst,
            &lut,
            tile_rows,
            tile_cols,
            self.bit_shift,
            self.tiles_x,
            self.tiles_y,
            hist_size,
            round_to_u8,
        );
        Ok(dst)
    }

    fn apply_impl_u16(&self, src: &Matrix<u16>) -> Result<Matrix<u16>> {
        if self.tiles_x == 0 || self.tiles_y == 0 {
            cv_bail!(
                tags::IMGPROC,
                InvalidInput,
                "Clahe::apply_u16: tiles_x and tiles_y must be > 0 (got {}x{})",
                self.tiles_x,
                self.tiles_y
            );
        }
        if self.bit_shift < 0 || self.bit_shift > 15 {
            cv_bail!(
                tags::IMGPROC,
                InvalidInput,
                "Clahe::apply_u16: bit_shift must be in 0..=15 for u16 (got {})",
                self.bit_shift
            );
        }
        if src.rows == 0 || src.cols == 0 {
            cv_bail!(
                tags::IMGPROC,
                InvalidInput,
                "Clahe::apply_u16: source must not be empty"
            );
        }
        let hist_size = 65536usize >> self.bit_shift;
        // Defensive: unreachable since bit_shift is validated to 0..=15 above.
        if hist_size == 0 {
            cv_bail!(
                tags::IMGPROC,
                InvalidInput,
                "Clahe::apply_u16: invalid hist_size 0 (bit_shift {})",
                self.bit_shift
            );
        }

        let padded = pad_for_tiles(src, self.tiles_x, self.tiles_y);
        let padded = padded.as_ref().unwrap_or(src);

        let tile_rows = padded.rows / self.tiles_y;
        let tile_cols = padded.cols / self.tiles_x;
        // Defensive: unreachable given a non-empty src and validated tiles,
        // since padding above makes the padded dims divisible by the grid.
        if tile_rows == 0 || tile_cols == 0 {
            cv_bail!(
                tags::IMGPROC,
                InvalidInput,
                "Clahe::apply_u16: tile size must be > 0 (padded {}x{} / tiles {}x{} -> tile {}x{})",
                padded.rows,
                padded.cols,
                self.tiles_x,
                self.tiles_y,
                tile_cols,
                tile_rows
            );
        }
        let tile_size_total = tile_rows * tile_cols;

        let lut_scale = (hist_size - 1) as f32 / tile_size_total as f32;

        let mut clip_limit = 0i32;
        if self.clip_limit > 0.0 {
            clip_limit = (self.clip_limit * tile_size_total as f64 / hist_size as f64) as i32;
            clip_limit = clip_limit.max(1);
        }

        let num_tiles = match self.tiles_x.checked_mul(self.tiles_y) {
            Some(v) => v,
            None => cv_bail!(
                tags::IMGPROC,
                InvalidInput,
                "Clahe::apply_u16: tiles_x * tiles_y overflow"
            ),
        };
        let lut_len = match num_tiles.checked_mul(hist_size) {
            Some(v) => v,
            None => cv_bail!(
                tags::IMGPROC,
                InvalidInput,
                "Clahe::apply_u16: lut size overflow"
            ),
        };
        let mut lut = vec![0u16; lut_len];

        let build_tile_lut = |tile_idx: usize, tile_lut: &mut [u16]| {
            let ty = tile_idx / self.tiles_x;
            let tx = tile_idx % self.tiles_x;
            let y0 = ty * tile_rows;
            let x0 = tx * tile_cols;

            let mut tile_hist = vec![0i32; hist_size];
            for dy in 0..tile_rows {
                for dx in 0..tile_cols {
                    let val = *padded.get(y0 + dy, x0 + dx, 0).unwrap_or(&0) as usize;
                    let bin = val >> self.bit_shift;
                    if bin < hist_size {
                        tile_hist[bin] += 1;
                    }
                }
            }

            clip_and_redistribute(&mut tile_hist, clip_limit, hist_size);

            let mut sum = 0i32;
            for bin in 0..hist_size {
                sum += tile_hist[bin];
                tile_lut[bin] = round_to_u16(sum as f32 * lut_scale);
            }
        };

        #[cfg(feature = "parallel")]
        {
            lut.par_chunks_mut(hist_size)
                .enumerate()
                .for_each(|(tile_idx, tile_lut)| {
                    build_tile_lut(tile_idx, tile_lut);
                });
        }

        #[cfg(not(feature = "parallel"))]
        {
            for (tile_idx, tile_lut) in lut.chunks_mut(hist_size).enumerate() {
                build_tile_lut(tile_idx, tile_lut);
            }
        }

        let mut dst = Matrix::<u16>::new(src.rows, src.cols, 1);
        interpolate_tiles(
            src,
            &mut dst,
            &lut,
            tile_rows,
            tile_cols,
            self.bit_shift,
            self.tiles_x,
            self.tiles_y,
            hist_size,
            round_to_u16,
        );
        Ok(dst)
    }
}

/// `saturate_cast<uchar>(v)`. Only called on finite values far below 2^31, where it equals
/// [`SaturateCast::saturate_from_f32`]; it is cheaper per pixel.
#[inline(always)]
fn round_to_u8(v: f32) -> u8 {
    cv_round_f32(v).clamp(0, i32::from(u8::MAX)) as u8
}

/// `saturate_cast<ushort>(v)`, see [`round_to_u8`].
#[inline(always)]
fn round_to_u16(v: f32) -> u16 {
    cv_round_f32(v).clamp(0, i32::from(u16::MAX)) as u16
}

fn clip_and_redistribute(tile_hist: &mut [i32], clip_limit: i32, hist_size: usize) {
    if clip_limit <= 0 {
        return;
    }
    // Exact port of OpenCV's CLAHE_CalcLut_Body redistribution (clahe.cpp):
    // uniform batch plus fixed-step residual.
    let mut clipped = 0i32;
    for bin in tile_hist.iter_mut() {
        if *bin > clip_limit {
            clipped += *bin - clip_limit;
            *bin = clip_limit;
        }
    }

    let redist_batch = clipped / hist_size as i32;
    let residual = clipped - redist_batch * hist_size as i32;

    for bin in tile_hist.iter_mut() {
        *bin += redist_batch;
    }

    if residual > 0 {
        let step = (hist_size as i32 / residual).max(1);
        let mut i = 0i32;
        let mut rem = residual;
        while i < hist_size as i32 && rem > 0 {
            tile_hist[i as usize] += 1;
            i += step;
            rem -= 1;
        }
    }
}

/// Computes the pair of tile indices and blend weight for CLAHE's bilinear
/// tile interpolation along one axis.
///
/// `coord_f` is the pixel's tile-space coordinate, already offset by -0.5 so
/// tile centers land on integers. Returns `(idx1, idx2, weight1, weight2)`
/// where `weight1 + weight2` is 1 up to `f32` rounding and both weights are in `[0, 1]`.
///
/// The fraction is derived from the *unclamped* floor of `coord_f` so it
/// always lands in `[0, 1)` - a genuine convex blend. Only the indices used
/// for LUT lookup are clamped to the valid tile range; clamping the index
/// *before* computing the fraction (as an earlier version of this code did)
/// produces fractions outside `[0, 1]` at the first/last tile, extrapolating
/// beyond that tile's LUT instead of blending within it.
#[inline(always)]
pub(crate) fn tile_interp_weights(coord_f: f32, num_tiles: usize) -> (usize, usize, f32, f32) {
    let idx1_raw = coord_f.floor() as i32;
    let weight2 = coord_f - idx1_raw as f32;
    let weight1 = 1.0 - weight2;
    let max_idx = num_tiles as i32 - 1;
    let idx1 = idx1_raw.clamp(0, max_idx) as usize;
    let idx2 = (idx1_raw + 1).clamp(0, max_idx) as usize;
    (idx1, idx2, weight1, weight2)
}

/// Blends the tables of the four tiles around every pixel, as `CLAHE_Interpolation_Body`
/// ([`clahe.cpp` L228-L313](https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/clahe.cpp#L228-L313)):
/// every weight and sum is `f32`, and `round` converts the sum to the depth before the shift.
#[allow(clippy::too_many_arguments)]
fn interpolate_tiles<T>(
    src: &Matrix<T>,
    dst: &mut Matrix<T>,
    lut: &[T],
    tile_rows: usize,
    tile_cols: usize,
    bit_shift: i32,
    tiles_x: usize,
    tiles_y: usize,
    hist_size: usize,
    round: impl Fn(f32) -> T + Sync + Send,
) where
    T: Copy + Send + Sync + Into<f32> + Into<usize> + Shl<i32, Output = T>,
{
    let inv_tw = 1.0f32 / tile_cols as f32;
    let inv_th = 1.0f32 / tile_rows as f32;
    let cols = src.cols;
    let plane_len = tiles_x * hist_size;

    // Per column: the offsets of both tiles in a row of tables, and their weights.
    let columns: Vec<(usize, usize, f32, f32)> = (0..cols)
        .map(|x| {
            let (tx1, tx2, xa1, xa) = tile_interp_weights(x as f32 * inv_tw - 0.5, tiles_x);
            (tx1 * hist_size, tx2 * hist_size, xa1, xa)
        })
        .collect();

    let process_row = |y: usize, dst_row: &mut [T]| {
        let (ty1, ty2, ya1, ya) = tile_interp_weights(y as f32 * inv_th - 0.5, tiles_y);
        let plane1 = &lut[ty1 * plane_len..(ty1 + 1) * plane_len];
        let plane2 = &lut[ty2 * plane_len..(ty2 + 1) * plane_len];
        let at = |plane: &[T], i: usize| -> f32 { plane[i].into() };
        let src_row = src.data.get(y * cols..(y + 1) * cols).unwrap_or(&[]);

        for ((out_pixel, &s), &(off1, off2, xa1, xa)) in
            dst_row.iter_mut().zip(src_row).zip(&columns)
        {
            let s: usize = s.into();
            let bin = s >> bit_shift;
            let (i1, i2) = (off1 + bin, off2 + bin);
            let val = (at(plane1, i1) * xa1 + at(plane1, i2) * xa) * ya1
                + (at(plane2, i1) * xa1 + at(plane2, i2) * xa) * ya;
            *out_pixel = round(val) << bit_shift;
        }
    };

    #[cfg(feature = "parallel")]
    {
        dst.data
            .par_chunks_mut(cols)
            .enumerate()
            .for_each(|(y, dst_row)| {
                process_row(y, dst_row);
            });
    }

    #[cfg(not(feature = "parallel"))]
    {
        for (y, dst_row) in dst.data.chunks_mut(cols).enumerate() {
            process_row(y, dst_row);
        }
    }
}

/// OpenCV's padding before the tables are built
/// ([`clahe.cpp` L364-L385](https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/clahe.cpp#L364-L385)):
/// none if both sides are multiples of the grid; otherwise `tiles_y - rows % tiles_y` rows at the
/// bottom and `tiles_x - cols % tiles_x` columns on the right, `BORDER_REFLECT_101`. A side that
/// is a multiple of the grid then gets a whole extra tile of `tiles` pixels. The padding can be
/// larger than the image; the reflection then folds as `cv::borderInterpolate` does.
fn pad_for_tiles<T: Copy + Default>(
    src: &Matrix<T>,
    tiles_x: usize,
    tiles_y: usize,
) -> Option<Matrix<T>> {
    if src.cols.is_multiple_of(tiles_x) && src.rows.is_multiple_of(tiles_y) {
        return None;
    }
    let new_rows = src.rows + tiles_y - src.rows % tiles_y;
    let new_cols = src.cols + tiles_x - src.cols % tiles_x;
    // The source column of each destination column, interpolated once.
    let cols: Vec<usize> = (0..new_cols)
        .map(|x| border_interpolate(x as i32, src.cols as i32, BorderTypes::Reflect101) as usize)
        .collect();
    let mut dst = Matrix::<T>::new(new_rows, new_cols, 1);
    for (y, dst_row) in dst.data.chunks_mut(new_cols).enumerate() {
        let sy = border_interpolate(y as i32, src.rows as i32, BorderTypes::Reflect101) as usize;
        let src_row = src
            .data
            .get(sy * src.cols..(sy + 1) * src.cols)
            .unwrap_or(&[]);
        for (d, &sx) in dst_row.iter_mut().zip(&cols) {
            *d = src_row.get(sx).copied().unwrap_or_default();
        }
    }
    Some(dst)
}

pub fn create_clahe(clip_limit: f64, tile_grid_size: Size2i) -> Clahe {
    Clahe::new(clip_limit, tile_grid_size)
}
