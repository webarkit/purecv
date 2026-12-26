/*
 *  edge.rs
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

use alloc::vec;
use alloc::vec::Vec;
use core::any::Any;
#[allow(unused_imports)]
use num_traits::Float;

use crate::core::error::{PureCvError, Result};
use crate::core::Matrix;
use crate::imgproc::derivatives::get_deriv_kernels;

#[cfg(not(feature = "parallel"))]
use crate::core::utils::ParIterFallback;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

/// The flag OpenCV still reads in the bits of `aperture_size` (`CV_CANNY_L2_GRADIENT`).
const CV_CANNY_L2_GRADIENT: i32 = i32::MIN;

/// Finds edges in an image using the Canny algorithm, as OpenCV's `Canny`.
///
/// # Arguments
/// * `src` - Input 8-bit single-channel image.
/// * `threshold1` - First threshold for the hysteresis procedure.
/// * `threshold2` - Second threshold for the hysteresis procedure.
/// * `aperture_size` - Aperture size for the Sobel operator: 3, 5, 7, or -1 for Scharr, as
///   in OpenCV. Without `l2_gradient`, the bit `1 << 31` of `aperture_size` turns
///   `l2_gradient` on and is cleared, as OpenCV's `CV_CANNY_L2_GRADIENT`: -1 (every bit set)
///   is then rejected, so Scharr needs `l2_gradient`, and `3 | (1 << 31)` is 3 with L2.
/// * `l2_gradient` - A flag, indicating whether a more accurate L2 norm should be used.
///
/// The output is 255 on edges and 0 elsewhere, the same pixels as OpenCV 4.10.0: CV_16S Sobel
/// derivatives with `BORDER_REPLICATE` (scaled by 1/16, rounded half to even, for aperture 7,
/// whose thresholds are divided by 16 too), the integer L1 or squared L2 magnitude, the
/// direction from the integer `tan 22.5°` test, non-maximum suppression that keeps one pixel
/// of two equal magnitudes, `magnitude > low` and `magnitude > high`, and hysteresis through
/// the 8 neighbours. Pixels on the border of the image can be edges. The thresholds are
/// swapped when the first is larger; with L2 they are limited to 32767 and squared; then they
/// are floored with OpenCV's `cvFloor` as it computes on x86-64, where OpenCV leaves values
/// outside `int` undefined: a NaN threshold or one above `i32::MAX` acts as `i32::MIN` (every
/// local maximum is an edge), and one below `i32::MIN` as `i32::MAX` (no edge). With L2,
/// `min(32767, NaN)` is 32767, as in OpenCV, so a NaN acts as 32767 before it is squared.
///
/// Reference: <https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/canny.cpp#L823-L931>
///
/// # Errors
///
/// `InvalidInput` where OpenCV raises an error: an image that is not `u8`, or an aperture
/// size other than those above. Unlike OpenCV, also an image with more than one channel:
/// OpenCV takes, at each pixel, the channel with the largest magnitude
/// (<https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/canny.cpp#L481-L498>),
/// purecv does not. An image whose data is shorter than `rows * cols` is `InvalidInput`. An
/// image without rows gives an empty output, as in OpenCV; one with rows but no columns is
/// `InvalidInput`, as OpenCV's `Sobel` rejects the empty band
/// (<https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/deriv.cpp#L419>).
pub fn canny<T>(
    src: &Matrix<T>,
    threshold1: f64,
    threshold2: f64,
    aperture_size: i32,
    l2_gradient: bool,
) -> Result<Matrix<u8>>
where
    T: Default
        + Clone
        + num_traits::ToPrimitive
        + num_traits::FromPrimitive
        + num_traits::NumCast
        + Copy
        + Send
        + Sync
        + 'static,
{
    // https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/canny.cpp#L829
    let image: &dyn Any = src;
    let Some(src) = image.downcast_ref::<Matrix<u8>>() else {
        return Err(PureCvError::InvalidInput(
            "Canny only supports 8-bit (u8) images".into(),
        ));
    };
    // https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/canny.cpp#L838-L847
    let (mut aperture_size, mut l2_gradient) = (aperture_size, l2_gradient);
    if !l2_gradient && (aperture_size & CV_CANNY_L2_GRADIENT) == CV_CANNY_L2_GRADIENT {
        aperture_size &= !CV_CANNY_L2_GRADIENT;
        l2_gradient = true;
    }
    if (aperture_size & 1) == 0 || (aperture_size != -1 && !(3..=7).contains(&aperture_size)) {
        return Err(PureCvError::InvalidInput(
            "Aperture size should be odd between 3 and 7, or -1 for Scharr".into(),
        ));
    }
    if src.channels != 1 {
        return Err(PureCvError::InvalidInput(
            "Canny only supports single-channel images".into(),
        ));
    }
    let (rows, cols) = (src.rows, src.cols);
    let len = rows
        .checked_mul(cols)
        .filter(|&len| len <= src.data.len())
        .ok_or_else(|| {
            PureCvError::InvalidInput("Canny needs an image with rows * cols pixels".into())
        })?;
    if rows == 0 {
        return Ok(Matrix::new(rows, cols, 1));
    }
    if cols == 0 {
        return Err(PureCvError::InvalidInput(
            "Canny needs an image with columns".into(),
        ));
    }

    // https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/canny.cpp#L849-L853
    let (mut low, mut high) = (threshold1, threshold2);
    if aperture_size == 7 {
        low /= 16.0;
        high /= 16.0;
    }
    let (dx, dy) = canny_sobel_16s(&src.data[..len], rows, cols, aperture_size)?;
    let edges = canny_16s(&dx, &dy, rows, cols, low, high, l2_gradient)?;
    Ok(Matrix::from_vec(rows, cols, 1, edges))
}

/// The derivatives Canny takes from an 8-bit image, `Sobel(src, dx, CV_16S, 1, 0,
/// aperture_size, scale, 0, BORDER_REPLICATE)` and the same with `0, 1` for `dy`, where scale
/// is 1/16 for aperture 7 and 1 otherwise; -1 is Scharr:
/// <https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/canny.cpp#L371-L380>.
///
/// The kernels are integers, so the sums are exact in `i32`. OpenCV's float path for the
/// scale 1/16 is exact too (the sums times 1/16 fit in an `f32`); its `saturate_cast<short>`
/// rounds half to even. An 8-bit image never saturates `i16`.
pub(crate) fn canny_sobel_16s(
    src: &[u8],
    rows: usize,
    cols: usize,
    aperture_size: i32,
) -> Result<(Vec<i16>, Vec<i16>)> {
    // (derivative, smoothing) kernels: dx is the derivative along a row, then the smoothing
    // along a column, and dy the other way round.
    let (deriv, smooth) = get_deriv_kernels(1, 0, aperture_size, false)?;
    let deriv: Vec<i32> = deriv.into_iter().map(|k| k as i32).collect();
    let smooth: Vec<i32> = smooth.into_iter().map(|k| k as i32).collect();
    let len = rows * cols;

    let mut row_deriv = vec![0i32; len];
    let mut row_smooth = vec![0i32; len];
    row_deriv
        .par_chunks_mut(cols)
        .zip(row_smooth.par_chunks_mut(cols))
        .enumerate()
        .for_each(|(y, (d, s))| {
            let src_row = &src[y * cols..(y + 1) * cols];
            row_filter_replicate(src_row, &deriv, d);
            row_filter_replicate(src_row, &smooth, s);
        });

    let r = smooth.len() / 2;
    let finish = |sum: i32| -> i16 {
        let v = if aperture_size == 7 {
            div16_round_half_even(sum)
        } else {
            sum
        };
        v.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16
    };
    let mut dx = vec![0i16; len];
    let mut dy = vec![0i16; len];
    dx.par_chunks_mut(cols)
        .zip(dy.par_chunks_mut(cols))
        .enumerate()
        .for_each(|(y, (dx_row, dy_row))| {
            // BORDER_REPLICATE rows of the column kernel.
            let mut offsets = [0usize; 7];
            for (i, o) in offsets.iter_mut().take(smooth.len()).enumerate() {
                *o = (y + i).saturating_sub(r).min(rows - 1) * cols;
            }
            let offsets = &offsets[..smooth.len()];
            for x in 0..cols {
                let (mut sx, mut sy) = (0i32, 0i32);
                for ((&o, &ks), &kd) in offsets.iter().zip(&smooth).zip(&deriv) {
                    sx += ks * row_deriv[o + x];
                    sy += kd * row_smooth[o + x];
                }
                dx_row[x] = finish(sx);
                dy_row[x] = finish(sy);
            }
        });
    Ok((dx, dy))
}

/// One row filtered with `kernel` (odd length), `BORDER_REPLICATE`.
fn row_filter_replicate(src: &[u8], kernel: &[i32], dst: &mut [i32]) {
    let n = src.len();
    let r = kernel.len() / 2;
    let clamped = |x: usize| -> i32 {
        kernel
            .iter()
            .enumerate()
            .map(|(i, &k)| k * i32::from(src[(x + i).saturating_sub(r).min(n - 1)]))
            .sum()
    };
    if n > 2 * r {
        for (d, w) in dst[r..n - r].iter_mut().zip(src.windows(kernel.len())) {
            *d = kernel.iter().zip(w).map(|(&k, &v)| k * i32::from(v)).sum();
        }
        for x in (0..r).chain(n - r..n) {
            dst[x] = clamped(x);
        }
    } else {
        for (x, d) in dst.iter_mut().enumerate() {
            *d = clamped(x);
        }
    }
}

/// `cvRound(n / 16.0)`, half to even, for the exact quotient of OpenCV's float path.
fn div16_round_half_even(n: i32) -> i32 {
    let (q, r) = (n >> 4, n & 15);
    q + i32::from(r > 8 || (r == 8 && q & 1 == 1))
}

/// OpenCV's `cvFloor(double)` as the x86-64 builds compute it: `(int)value` truncates and gives
/// `INT_MIN` for NaN and for values out of range; one is subtracted when that is above `value`,
/// so that a value below `INT_MIN` wraps to `INT_MAX`.
/// <https://github.com/opencv/opencv/blob/4.10.0/modules/core/include/opencv2/core/fast_math.hpp#L231-L249>
pub(crate) fn cv_floor(value: f64) -> i32 {
    let t = Float::trunc(value);
    let i = if (-2_147_483_648.0..=2_147_483_647.0).contains(&t) {
        t as i32
    } else {
        i32::MIN
    };
    i.wrapping_sub(i32::from(f64::from(i) > value))
}

/// Canny from CV_16S derivatives `dx`, `dy` of `rows * cols` pixels each (`InvalidInput`
/// otherwise), after the thresholds of
/// aperture 7 are divided by 16: the part both of OpenCV's `Canny` overloads share. Swaps,
/// squares (L2) and floors the thresholds, then runs `parallelCanny` (magnitude, non-maximum
/// suppression), the hysteresis and `finalPass`, and returns 255 on edges, 0 elsewhere.
/// Derivatives without rows or columns give an empty output, as in OpenCV.
///
/// OpenCV runs bands of rows in parallel and then a serial hysteresis from the edges of the
/// bands. The map of each pixel (0 may be an edge, 1 is not, 2 is) does not depend on the
/// bands, and the edges are every pixel connected to a 2 through 0s, whatever the order, so
/// the rows are computed in parallel here and the hysteresis runs once over the whole map.
///
/// <https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/canny.cpp#L855-L856>,
/// <https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/canny.cpp#L884-L930>,
/// <https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/canny.cpp#L356-L685>,
/// <https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/canny.cpp#L713-L754>
pub(crate) fn canny_16s(
    dx: &[i16],
    dy: &[i16],
    rows: usize,
    cols: usize,
    low_thresh: f64,
    high_thresh: f64,
    l2_gradient: bool,
) -> Result<Vec<u8>> {
    let len = rows.checked_mul(cols);
    if len != Some(dx.len()) || len != Some(dy.len()) {
        return Err(PureCvError::InvalidInput(
            "Canny needs dx and dy of rows * cols values each".into(),
        ));
    }
    // OpenCV returns an empty map for derivatives without rows or columns
    // (imgproc_feature.py, "canny", "dx_dy_5x0" and "dx_dy_0x5").
    if dx.is_empty() {
        return Ok(Vec::new());
    }
    let (mut low_thresh, mut high_thresh) = if low_thresh > high_thresh {
        (high_thresh, low_thresh)
    } else {
        (low_thresh, high_thresh)
    };
    if l2_gradient {
        // std::min(32767.0, t), which is 32767 for a NaN t.
        let min = |t: f64| if t < 32767.0 { t } else { 32767.0 };
        low_thresh = min(low_thresh);
        high_thresh = min(high_thresh);
        if low_thresh > 0.0 {
            low_thresh *= low_thresh;
        }
        if high_thresh > 0.0 {
            high_thresh *= high_thresh;
        }
    }
    let low = cv_floor(low_thresh);
    let high = cv_floor(high_thresh);

    // Magnitudes and the map have a frame of one pixel: magnitude 0 and map 1 (never an edge).
    let padded = rows
        .checked_add(2)
        .zip(cols.checked_add(2))
        .and_then(|(r, c)| r.checked_mul(c))
        .ok_or_else(|| PureCvError::InvalidInput("Canny: the image is too large".into()))?;
    let w = cols + 2;
    let mut mag = vec![0i32; padded];
    mag.par_chunks_mut(w).enumerate().for_each(|(i, m)| {
        if i == 0 || i > rows {
            return;
        }
        let (dxr, dyr) = (&dx[(i - 1) * cols..i * cols], &dy[(i - 1) * cols..i * cols]);
        let m = &mut m[1..=cols];
        // OpenCV's int arithmetic; L2 wraps like its SIMD v_mul / v_add for |d| = 32768.
        if l2_gradient {
            for ((m, &x), &y) in m.iter_mut().zip(dxr).zip(dyr) {
                let (x, y) = (i32::from(x), i32::from(y));
                *m = x.wrapping_mul(x).wrapping_add(y.wrapping_mul(y));
            }
        } else {
            for ((m, &x), &y) in m.iter_mut().zip(dxr).zip(dyr) {
                *m = i32::from(x).abs() + i32::from(y).abs();
            }
        }
    });

    // Non-maximum suppression, canny.cpp L596-L640.
    const TG22: i32 = 13573;
    let mut map = vec![1u8; padded];
    map.par_chunks_mut(w).enumerate().for_each(|(i, map_row)| {
        if i == 0 || i > rows {
            return;
        }
        let (prev, cur, next) = (
            &mag[(i - 1) * w..i * w],
            &mag[i * w..(i + 1) * w],
            &mag[(i + 1) * w..(i + 2) * w],
        );
        let (dxr, dyr) = (&dx[(i - 1) * cols..i * cols], &dy[(i - 1) * cols..i * cols]);
        for j in 0..cols {
            let c = j + 1;
            let m = cur[c];
            let mut v = 1;
            if m > low {
                let (xs, ys) = (dxr[j], dyr[j]);
                let x = i32::from(xs).abs();
                let y = i32::from(ys).abs() << 15;
                let tg22x = x.wrapping_mul(TG22);
                let is_max = if y < tg22x {
                    m > cur[c - 1] && m >= cur[c + 1]
                } else {
                    let tg67x = tg22x.wrapping_add(x << 16);
                    if y > tg67x {
                        m > prev[c] && m >= next[c]
                    } else if (xs ^ ys) < 0 {
                        m > prev[c + 1] && m > next[c - 1]
                    } else {
                        m > prev[c - 1] && m > next[c + 1]
                    }
                };
                if is_max {
                    v = if m > high { 2 } else { 0 };
                }
            }
            map_row[c] = v;
        }
    });

    // Hysteresis from every edge, with OpenCV's order of the 8 neighbours (L914-L927).
    let mut stack: Vec<usize> = map
        .iter()
        .enumerate()
        .filter(|&(_, &v)| v == 2)
        .map(|(i, _)| i)
        .collect();
    while let Some(m) = stack.pop() {
        for n in [
            m - w - 1,
            m - w,
            m - w + 1,
            m - 1,
            m + 1,
            m + w - 1,
            m + w,
            m + w + 1,
        ] {
            if map[n] == 0 {
                map[n] = 2;
                stack.push(n);
            }
        }
    }

    // finalPass, L749-L752: 2 becomes 255, 0 and 1 become 0.
    let mut dst = vec![0u8; rows * cols];
    dst.par_chunks_mut(cols).enumerate().for_each(|(y, d)| {
        let start = (y + 1) * w + 1;
        for (o, &v) in d.iter_mut().zip(&map[start..start + cols]) {
            *o = (v >> 1).wrapping_neg();
        }
    });
    Ok(dst)
}
