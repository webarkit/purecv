/*
 *  hough.rs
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

use alloc::{vec, vec::Vec};
use core::cmp::Ordering;
#[allow(unused_imports)]
use num_traits::Float;

use crate::core::constants::CV_PI;
use crate::core::error::{PureCvError, Result};
use crate::core::saturate::round_half_even;
use crate::core::{Matrix, Rng};
use crate::imgproc::edge::{canny_16s, canny_sobel_16s, cv_floor};
use crate::imgproc::geometric::cv_round_f32;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

/// Finds lines in a binary image using the standard Hough transform.
///
/// # Arguments
/// * `image` - 8-bit, single-channel binary source image; every non-zero pixel votes.
/// * `rho` - Distance resolution of the accumulator in pixels.
/// * `theta` - Angle resolution of the accumulator in radians.
/// * `threshold` - Accumulator threshold: only lines with more votes are returned. Zero and
///   negative values are accepted, as in OpenCV (every local maximum is returned).
/// * `min_theta` - Minimum angle to check for lines.
/// * `max_theta` - Maximum angle to check for lines; it may equal `min_theta` (one angle),
///   and both may lie outside `[0, pi]`.
///
/// # Returns
/// `(rho, theta)` for each detected line, sorted by decreasing votes, then by accumulator
/// index (angle first, then radius), as OpenCV 4.10.0 returns them.
///
/// It is a port of OpenCV 4.10.0's `HoughLinesStandard` (scalar path) with the arguments of
/// the public `HoughLines`, which converts `rho` and `theta` to `f32`: `computeNumangle` angles
/// (the last one is dropped when it is about `pi` away from the first),
/// `cvRound((2 * (w + h) + 1) / rho)` radius bins, the `f32` sine and cosine table of
/// `createTrigTable` (the angle accumulated in `f32`), votes at `cvRound` (half to even) of
/// `x * cos + y * sin`, OpenCV's local-maximum test above `threshold`, the order of
/// `hough_cmp_gt`, and the `f32` output formulas. The output is the same as OpenCV's, bit for
/// bit.
///
/// Unlike OpenCV:
/// - a `rho` or `theta` that is not finite and positive (as `f32`) is `InvalidInput`. With
///   `s = 2 * (w + h) + 1`, OpenCV raises an error for most of them (a negative accumulator
///   size: `rho` 0, NaN or tiny, a negative `rho` with `s / |rho| > 2.5`, `theta` 0, NaN or
///   tiny, most negative `theta`s; `std::bad_array_new_length` when a negative `theta` gives
///   -1 or -2 angles). For the others it returns no lines (a negative `rho` with
///   `s / |rho| < 1.5`, an infinite `rho`, a negative `theta` larger than
///   `max_theta - min_theta` in magnitude, which gives no angle), lines with NaN angles (an
///   infinite `theta`) or lines (a negative `theta` when `min_theta == max_theta`). For
///   `1.5 <= s / |rho| <= 2.5` its accumulator has no cells and its votes write through a null
///   pointer;
/// - the multi-scale variant (`srn`, `stn`) and the vote count of each line
///   (`HoughLinesWithAccumulator`) are not supported. There is no `lines_max`, as in the
///   public `HoughLines`, which passes `INT_MAX`.
///
/// References:
/// <https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/hough.cpp#L908-L928>,
/// <https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/hough.cpp#L120-L229>,
/// <https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/hough.cpp#L61-L108>
///
/// # Errors
/// [`PureCvError::InvalidInput`] for a multi-channel image, one whose data is shorter than
/// `rows * cols`, or one whose `2 * (cols + rows) + 1` overflows `usize`; for a `rho` or
/// `theta` that is not finite and positive (see above); for `min_theta > max_theta` or a NaN
/// one (`CV_CheckGE`, L143); and where OpenCV's accumulator gets a negative size
/// (`Mat::zeros`, L175) or cannot be allocated: too many angles or radius bins for `i32`, or
/// for memory. An empty image is accepted and has no lines, as in OpenCV.
pub fn hough_lines(
    image: &Matrix<u8>,
    rho: f64,
    theta: f64,
    threshold: i32,
    min_theta: f64,
    max_theta: f64,
) -> Result<Vec<[f32; 2]>> {
    if image.channels != 1 {
        return Err(PureCvError::InvalidInput(
            "hough_lines requires a single-channel 8-bit image".into(),
        ));
    }
    let (width, height) = (image.cols, image.rows);
    let len = width
        .checked_mul(height)
        .filter(|&len| len <= image.data.len())
        .ok_or_else(|| {
            PureCvError::InvalidInput("hough_lines needs an image with rows * cols pixels".into())
        })?;
    let (rho, theta) = hough_steps("hough_lines", rho, theta)?;
    // HoughLinesStandard, L143: false for a NaN too.
    if !matches!(
        max_theta.partial_cmp(&min_theta),
        Some(Ordering::Greater | Ordering::Equal)
    ) {
        return Err(PureCvError::InvalidInput(
            "hough_lines: max_theta must be greater than or equal to min_theta".into(),
        ));
    }

    // L130 and L140-L146
    let irho = 1.0 / rho;
    let numangle = compute_numangle(min_theta, max_theta, f64::from(theta));
    // (max_rho - min_rho) + 1 = 2 * (w + h) + 1, an int in OpenCV: the fields of a Matrix are
    // public, so it is checked here.
    let span = width
        .checked_add(height)
        .and_then(|s| s.checked_mul(2))
        .and_then(|s| s.checked_add(1))
        .ok_or_else(|| PureCvError::InvalidInput("hough_lines: the image is too large".into()))?;
    let numrho = cv_round_f32(span as f32 / rho);
    // Mat::zeros of (numangle + 2) x (numrho + 2), L175: CV_Assert(s >= 0) in matrix.cpp L246.
    let (rows, stride) = match (numangle.checked_add(2), numrho.checked_add(2)) {
        (Some(rows), Some(stride)) if numangle >= 1 && numrho >= 0 => {
            (rows as usize, stride as usize)
        }
        _ => {
            return Err(PureCvError::InvalidInput(
                "hough_lines: rho and theta give an accumulator of negative size".into(),
            ))
        }
    };
    let numangle = numangle as usize;
    let mut accum = zeroed_vec::<i32>(rows.checked_mul(stride), "hough_lines")?;
    let mut tab_sin = zeroed_vec::<f32>(Some(numangle), "hough_lines")?;
    let mut tab_cos = zeroed_vec::<f32>(Some(numangle), "hough_lines")?;

    // createTrigTable, L83-L93: the angle is accumulated in f32.
    let mut ang = min_theta as f32;
    for (s, c) in tab_sin.iter_mut().zip(tab_cos.iter_mut()) {
        *s = (Float::sin(f64::from(ang)) * f64::from(irho)) as f32;
        *c = (Float::cos(f64::from(ang)) * f64::from(irho)) as f32;
        ang += theta;
    }

    // Stage 1, L186-L197. OpenCV writes wherever the index points; for a finite positive rho
    // it stays inside the accumulator, and purecv drops a vote that would not.
    let offset = (numrho - 1) / 2;
    let stride_i = stride as isize;
    for (i, row) in image.data[..len].chunks_exact(width.max(1)).enumerate() {
        let y = i as f32;
        for (j, &px) in row.iter().enumerate() {
            if px == 0 {
                continue;
            }
            let x = j as f32;
            for (n, (&c, &s)) in tab_cos.iter().zip(tab_sin.iter()).enumerate() {
                let r = cv_round_f32(x * c + y * s).wrapping_add(offset);
                let idx = (n as isize + 1) * stride_i + r as isize + 1;
                if let Some(cell) = usize::try_from(idx).ok().and_then(|k| accum.get_mut(k)) {
                    *cell += 1;
                }
            }
        }
    }

    // Stage 2, findLocalMaximums (L95-L108), L199-L200.
    let mut sort_buf = Vec::new();
    for r in 0..numrho as usize {
        for n in 0..numangle {
            let base = (n + 1) * stride + r + 1;
            let a = accum[base];
            if a > threshold
                && a > accum[base - 1]
                && a >= accum[base + 1]
                && a > accum[base - stride]
                && a >= accum[base + stride]
            {
                sort_buf.push(base);
            }
        }
    }

    // Stage 3, L202-L203.
    sort_hough_cmp_gt(&mut sort_buf, &accum);

    // Stage 4, L205-L228, all in f32 but the index arithmetic.
    let scale = 1.0 / f64::from(numrho + 2);
    let half = (numrho - 1) as f32 * 0.5;
    let min_theta = min_theta as f32;
    let lines = sort_buf
        .iter()
        .map(|&idx| {
            let n = cv_floor(idx as f64 * scale) - 1;
            let r = idx as i64 - i64::from(n + 1) * stride as i64 - 1;
            [(r as f32 - half) * rho, min_theta + n as f32 * theta]
        })
        .collect();
    Ok(lines)
}

/// `rho` and `theta` of the Hough line transforms as the `f32` OpenCV converts them to; both
/// must be finite and positive (`InvalidInput` otherwise, a deviation documented in
/// [`hough_lines`]).
fn hough_steps(name: &str, rho: f64, theta: f64) -> Result<(f32, f32)> {
    let (rho, theta) = (rho as f32, theta as f32);
    if rho.is_finite() && rho > 0.0 && theta.is_finite() && theta > 0.0 {
        Ok((rho, theta))
    } else {
        Err(PureCvError::InvalidInput(alloc::format!(
            "{name}: rho and theta must be finite and positive"
        )))
    }
}

/// `computeNumangle`: the number of angles from `min_theta` to `max_theta`, without the last
/// one when it is about `pi` away from the first (so that a line is not found twice).
/// `cvFloor` gives `i32::MIN` for NaN and values out of range, as on x86-64.
/// <https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/hough.cpp#L71-L81>
fn compute_numangle(min_theta: f64, max_theta: f64, theta_step: f64) -> i32 {
    let mut numangle = cv_floor((max_theta - min_theta) / theta_step).wrapping_add(1);
    if numangle > 1 && Float::abs(CV_PI - f64::from(numangle - 1) * theta_step) < theta_step / 2.0 {
        numangle -= 1;
    }
    numangle
}

/// `hough_cmp_gt`: more votes first, then the smaller accumulator index (a total order).
/// <https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/hough.cpp#L61-L69>
fn sort_hough_cmp_gt(indices: &mut [usize], accum: &[i32]) {
    indices.sort_unstable_by(|&l, &r| accum[r].cmp(&accum[l]).then(l.cmp(&r)));
}

/// `len` zeroed values, or `InvalidInput` when `len` overflowed or cannot be allocated, where
/// OpenCV fails to allocate its buffer.
fn zeroed_vec<T: Clone + Default>(len: Option<usize>, name: &str) -> Result<Vec<T>> {
    let err = || PureCvError::InvalidInput(alloc::format!("{name}: accumulator too large"));
    let len = len.ok_or_else(err)?;
    let mut v = Vec::new();
    v.try_reserve_exact(len).map_err(|_| err())?;
    v.resize(len, T::default());
    Ok(v)
}

/// Finds line segments in a binary image using the probabilistic Hough transform.
///
/// # Arguments
/// * `image` - 8-bit, single-channel binary source image; every non-zero pixel votes.
/// * `rho` - Distance resolution of the accumulator in pixels.
/// * `theta` - Angle resolution of the accumulator in radians.
/// * `threshold` - Accumulator threshold: a point starts a segment when one of its lines has at
///   least that many votes. Zero and negative values are accepted, as in OpenCV.
/// * `min_line_length` - Minimum line length, `cvRound(min_line_length)` (half to even):
///   shorter segments are rejected.
/// * `max_line_gap` - Maximum allowed gap between points on the same line to link them,
///   `cvRound(max_line_gap)`.
///
/// # Returns
/// `[x1, y1, x2, y2]` for each segment, in the order OpenCV 4.10.0 finds them.
///
/// It is a port of OpenCV 4.10.0's `HoughLinesProbabilistic` (scalar path) with the arguments
/// of the public `HoughLinesP`, which converts `rho` and `theta` to `f32`, rounds the two
/// lengths with `cvRound` (NaN and values outside `i32` give `i32::MIN`, as on x86-64) and
/// passes `INT_MAX` as the maximum number of segments: `computeNumangle(0, pi, theta)` angles,
/// `cvRound((2 * (w + h) + 1) / rho)` radius bins, the `f32` sine and cosine table, votes at
/// `cvRound` (half to even) of `x * cos + y * sin`, the walk along the line in 16-bit fixed
/// point with the gap and length tests, and the second walk that removes the votes of the
/// points of a segment. The points are processed in OpenCV's random order: a `cv::RNG` seeded
/// as OpenCV seeds it on each call (`(uint64)-1`, [`Rng::new`]`(u64::MAX)`) picks one of the
/// remaining points, and the last one takes its place. So the result is deterministic and the
/// same as OpenCV's, segment for segment and in the same order; it does not follow the
/// thread RNG (`set_rng_seed` or `set_rng_generator`, with `std`).
///
/// Unlike OpenCV:
/// - a `rho` or `theta` that is not finite and positive (as `f32`) is `InvalidInput`. OpenCV
///   raises an error for most of them (a negative accumulator size: `rho` 0, NaN or tiny, a
///   negative `rho` that gives a negative number of radius bins, `theta` 0, NaN or tiny, a
///   negative `theta` smaller than `pi` in magnitude). For a negative `theta` of `pi` or more
///   in magnitude it has no angle and returns no segments; for an infinite `rho` or `theta`,
///   or a negative `rho` that gives no radius bin, its votes write outside its accumulator;
/// - a `rho` so large that there is no radius bin (`numrho = 0`) is `InvalidInput` too for an
///   image with a non-zero pixel: OpenCV's accumulator then has no cells and its votes write
///   through a null pointer. Without a non-zero pixel there is no vote, and both return no
///   segments;
/// - a vote one cell past the end of the accumulator is dropped, where OpenCV increments the
///   `int` after its buffer (a heap overflow, undefined behaviour). That vote exists when the
///   radius bin of the last angle rounds to `numrho`: for example with one angle (`theta`
///   larger than `2 * pi / 3`), one radius bin and an image wider than `2 * rows + 4`, where
///   the pixels with `cvRound(x / rho) = 1` get no vote, so they start no segment. A vote at
///   radius bin -1 or `numrho` of any other angle goes to the neighbouring angle's row, as in
///   OpenCV's accumulator (bin -1 of the first angle cannot happen);
/// - the walk is computed in `i64`: OpenCV's `int` overflows for an image of 32768 or more
///   rows or columns.
///
/// References:
/// <https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/hough.cpp#L931-L944>,
/// <https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/hough.cpp#L475-L720>,
/// <https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/hough.cpp#L71-L81>
///
/// # Errors
/// [`PureCvError::InvalidInput`] for a multi-channel image (OpenCV: `StsAssert`), one whose
/// data is shorter than `rows * cols`, one whose `2 * (cols + rows) + 1` does not fit in `i32`
/// or that has more than `i32::MAX` non-zero pixels (OpenCV's `int`s); for a `rho` or `theta`
/// that is not finite and positive, or a `rho` that gives no radius bin on an image with a
/// non-zero pixel (see above); where OpenCV's accumulator gets a negative size (`Mat::zeros`,
/// L522: too many angles for `i32`) or cannot be allocated. An empty image, or one without
/// non-zero pixels, is accepted and has no segments, as in OpenCV, for any finite positive
/// `rho` and `theta`.
pub fn hough_lines_p(
    image: &Matrix<u8>,
    rho: f64,
    theta: f64,
    threshold: i32,
    min_line_length: f64,
    max_line_gap: f64,
) -> Result<Vec<[i32; 4]>> {
    const NAME: &str = "hough_lines_p";
    // L566: 16-bit fixed point
    const SHIFT: i64 = 16;
    if image.channels != 1 {
        return Err(PureCvError::InvalidInput(
            "hough_lines_p requires a single-channel 8-bit image".into(),
        ));
    }
    let (width, height) = (image.cols, image.rows);
    let len = width
        .checked_mul(height)
        .filter(|&len| len <= image.data.len())
        .ok_or_else(|| {
            PureCvError::InvalidInput("hough_lines_p needs an image with rows * cols pixels".into())
        })?;
    let (rho, theta) = hough_steps(NAME, rho, theta)?;
    // HoughLinesP, L942
    let line_length = cv_round_f64(min_line_length);
    let line_gap = cv_round_f64(max_line_gap);

    // L482-L491. (width + height) * 2 + 1 is an int in OpenCV: the fields of a Matrix are
    // public, so it is checked here.
    let irho = 1.0 / rho;
    let numangle = compute_numangle(0.0, CV_PI, f64::from(theta));
    let span = width
        .checked_add(height)
        .and_then(|s| s.checked_mul(2))
        .and_then(|s| s.checked_add(1))
        .filter(|&s| s <= i32::MAX as usize)
        .ok_or_else(|| PureCvError::InvalidInput("hough_lines_p: the image is too large".into()))?;
    let numrho = cv_round_f32(span as f32 / rho);
    // Mat::zeros(numangle, numrho), L522: CV_Assert(s >= 0) in matrix.cpp L246. numangle >= 1
    // for a finite positive theta unless cvFloor saturates; numrho 0 (checked below) leaves
    // OpenCV's accumulator without data.
    if numangle < 1 || numrho < 0 {
        return Err(PureCvError::InvalidInput(
            "hough_lines_p: rho and theta give an empty or negative accumulator".into(),
        ));
    }
    let (numangle, stride) = (numangle as usize, numrho as usize);
    let mut accum = zeroed_vec::<i32>(numangle.checked_mul(stride), NAME)?;
    let mut trigtab = zeroed_vec::<[f32; 2]>(Some(numangle), NAME)?;

    // L526-L530
    for (n, t) in trigtab.iter_mut().enumerate() {
        let ang = n as f64 * f64::from(theta);
        t[0] = (Float::cos(ang) * f64::from(irho)) as f32;
        t[1] = (Float::sin(ang) * f64::from(irho)) as f32;
    }

    // Stage 1, L535-L550: span <= i32::MAX, so the coordinates fit in i32 like OpenCV's Point.
    let data = &image.data[..len];
    let mut mask: Vec<u8> = data.iter().map(|&p| u8::from(p != 0)).collect();
    let mut nzloc: Vec<(i32, i32)> = Vec::new();
    for (i, row) in data.chunks_exact(width.max(1)).enumerate() {
        for (j, &px) in row.iter().enumerate() {
            if px != 0 {
                nzloc.push((j as i32, i as i32));
            }
        }
    }
    let total = i32::try_from(nzloc.len()).map_err(|_| {
        PureCvError::InvalidInput("hough_lines_p: more than i32::MAX non-zero pixels".into())
    })?;
    // With numrho 0, OpenCV's first vote writes through the null data pointer of its
    // accumulator; without a non-zero pixel there is no vote and no segment.
    if numrho == 0 && total > 0 {
        return Err(PureCvError::InvalidInput(
            "hough_lines_p: rho is too large: there is no radius bin".into(),
        ));
    }

    // The flat index of the vote of (x, y) at angle n, as OpenCV's `adata[r]` with `adata` at
    // the row of n: r = -1 and r = numrho reach the neighbouring rows. None outside the buffer.
    let offset = (numrho - 1) / 2;
    let cells = accum.len();
    let cell = |n: usize, t: &[f32; 2], x: i32, y: i32| -> Option<usize> {
        let r = cv_round_f32(x as f32 * t[0] + y as f32 * t[1]).wrapping_add(offset);
        usize::try_from((n * stride) as isize + r as isize)
            .ok()
            .filter(|&k| k < cells)
    };

    // Stage 2, L554-L719
    let mut rng = Rng::new(u64::MAX);
    let mut lines = Vec::new();
    for count in (1..=total).rev() {
        // choose a random point out of the remaining ones and move the last one into its slot
        let idx = rng.uniform_i32(0, count) as usize;
        let (j, i) = nzloc[idx];
        nzloc[idx] = nzloc[count as usize - 1];

        // excluded already: it belongs to another segment
        if mask[i as usize * width + j as usize] == 0 {
            continue;
        }

        // update the accumulator, find the most probable line; threshold - 1 wraps for
        // i32::MIN as in OpenCV on x86-64
        let mut max_val = threshold.wrapping_sub(1);
        let mut max_n = 0;
        for (n, t) in trigtab.iter().enumerate() {
            if let Some(c) = cell(n, t, j, i) {
                accum[c] += 1;
                if max_val < accum[c] {
                    max_val = accum[c];
                    max_n = n;
                }
            }
        }
        if max_val < threshold {
            continue;
        }

        // walk from the point in each direction along the line
        let a = -trigtab[max_n][1];
        let b = trigtab[max_n][0];
        let (mut x0, mut y0) = (i64::from(j), i64::from(i));
        let (xflag, dx0, dy0);
        if a.abs() > b.abs() {
            xflag = true;
            dx0 = if a > 0.0 { 1 } else { -1 };
            dy0 = i64::from(cv_round_f32(b * (1 << SHIFT) as f32 / a.abs()));
            y0 = (y0 << SHIFT) + (1 << (SHIFT - 1));
        } else {
            xflag = false;
            dy0 = if b > 0.0 { 1 } else { -1 };
            dx0 = i64::from(cv_round_f32(a * (1 << SHIFT) as f32 / b.abs()));
            x0 = (x0 << SHIFT) + (1 << (SHIFT - 1));
        }
        let point = |x: i64, y: i64| {
            if xflag {
                (x, y >> SHIFT)
            } else {
                (x >> SHIFT, y)
            }
        };
        let pixel = |j1: i64, i1: i64| {
            (j1 >= 0 && i1 >= 0 && (j1 as usize) < width && (i1 as usize) < height)
                .then(|| i1 as usize * width + j1 as usize)
        };

        // OpenCV's Point line_end[2] starts at (0, 0); the first step, the point itself, sets it.
        let mut line_end = [(0i32, 0i32); 2];
        for (k, end) in line_end.iter_mut().enumerate() {
            let (dx, dy) = if k > 0 { (-dx0, -dy0) } else { (dx0, dy0) };
            let (mut x, mut y, mut gap) = (x0, y0, 0i32);
            loop {
                let (j1, i1) = point(x, y);
                let Some(m) = pixel(j1, i1) else { break };
                if mask[m] != 0 {
                    gap = 0;
                    *end = (j1 as i32, i1 as i32);
                } else {
                    gap += 1;
                    if gap > line_gap {
                        break;
                    }
                }
                x += dx;
                y += dy;
            }
        }

        let good_line = (line_end[1].0 - line_end[0].0).abs() >= line_length
            || (line_end[1].1 - line_end[0].1).abs() >= line_length;

        // walk again to the ends, clear the mask and, for a segment, remove its votes; the walk
        // stays on the pixels the first one visited
        for (k, &end) in line_end.iter().enumerate() {
            let (dx, dy) = if k > 0 { (-dx0, -dy0) } else { (dx0, dy0) };
            let (mut x, mut y) = (x0, y0);
            loop {
                let (j1, i1) = point(x, y);
                let Some(m) = pixel(j1, i1) else { break };
                if mask[m] != 0 {
                    if good_line {
                        for (n, t) in trigtab.iter().enumerate() {
                            if let Some(c) = cell(n, t, j1 as i32, i1 as i32) {
                                accum[c] -= 1;
                            }
                        }
                    }
                    mask[m] = 0;
                }
                if (j1, i1) == (i64::from(end.0), i64::from(end.1)) {
                    break;
                }
                x += dx;
                y += dy;
            }
        }

        if good_line {
            lines.push([line_end[0].0, line_end[0].1, line_end[1].0, line_end[1].1]);
            // linesMax is INT_MAX in HoughLinesP
            if lines.len() >= i32::MAX as usize {
                break;
            }
        }
    }

    Ok(lines)
}

/// Finds circles in an 8-bit single-channel image with the Hough gradient method, as OpenCV's
/// `HoughCircles` with `HOUGH_GRADIENT`.
///
/// # Arguments
/// * `image` - 8-bit, single-channel image.
/// * `dp` - Inverse ratio of the accumulator resolution to the image resolution; values below
///   1 are taken as 1.
/// * `min_dist` - Minimum distance between the centres of the detected circles.
/// * `param1` - The higher threshold of the Canny edge detector, `cvRound(param1)`; the lower
///   one is `max(1, cvRound(param1) / 2)`, in integer division.
/// * `param2` - The accumulator threshold for the centres and the radius support.
/// * `min_radius` - Minimum radius; negative values are taken as 0.
/// * `max_radius` - Maximum radius; 0 or less means the largest image dimension, a value not
///   larger than `min_radius` means `min_radius + 2`, and a negative value returns only the
///   centres, with radius 0.
///
/// # Returns
/// `(x, y, radius)` for each circle, in the order OpenCV 4.10.0 returns them: by decreasing
/// radius support (then radius, x and y), or, when only the centres are asked for, by
/// decreasing centre votes. `maxCircles` is not limited, as in the public `HoughCircles`.
///
/// It is a port of OpenCV 4.10.0's `HoughCirclesGradient` with the arguments of the public
/// `HoughCircles` (Sobel aperture 3): `param1` and `param2` rounded with `cvRound` (half to
/// even; NaN and values outside `i32` give `i32::MIN`, as on x86-64), CV_16S Sobel derivatives
/// with `BORDER_REPLICATE`, Canny with the thresholds `max(1, param1 / 2)` and `param1` (L1),
/// votes along both directions of the gradient in 10-bit fixed point, centres at local maxima
/// above `param2` sorted by votes then position, centres at `(x + 0.5) * dp`, the radius from
/// a histogram of the distances to the edges with 10 bins per `dp`, the circles sorted by
/// support, then radius, x and y, and the circles closer than `min_dist` to a better one
/// removed. The outputs are the same as OpenCV's, bit for bit, whatever the number of threads.
///
/// Unlike OpenCV, there is no `method`: `HOUGH_GRADIENT_ALT` is not implemented, and
/// `param3` (the Sobel aperture), which OpenCV 4.10.0 does not make public, is always 3.
/// OpenCV allocates the radius histogram, `round((max_radius - min_radius) / dp * 10)` bins,
/// for each thread; for a very large `max_radius` it may run out of memory where purecv
/// counts only the bins it uses.
///
/// References:
/// <https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/hough.cpp#L2254-L2347>,
/// <https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/hough.cpp#L1635-L1728>,
/// <https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/hough.cpp#L1022-L1632>
///
/// # Errors
/// [`PureCvError::InvalidInput`] where OpenCV raises an error: an empty or multi-channel image
/// (`StsAssert`); `dp`, `min_dist`, `param1` or `param2` not positive (`StsOutOfRange`); a NaN
/// `dp`, which gives the accumulator a negative size (`StsAssert`); a number of radius bins
/// outside `i32`, which OpenCV fails to allocate (`std::bad_array_new_length`); a voting
/// accumulator that cannot be allocated (one per thread at most, as in OpenCV). Also an image
/// whose data is shorter than `rows * cols`.
pub fn hough_circles(
    image: &Matrix<u8>,
    dp: f64,
    min_dist: f64,
    param1: f64,
    param2: f64,
    min_radius: i32,
    max_radius: i32,
) -> Result<Vec<[f32; 3]>> {
    // https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/hough.cpp#L2269
    if image.channels != 1 || image.rows == 0 || image.cols == 0 {
        return Err(PureCvError::InvalidInput(
            "hough_circles needs a non-empty single-channel image".into(),
        ));
    }
    let (rows, cols) = (image.rows, image.cols);
    let len = rows
        .checked_mul(cols)
        .filter(|&len| len <= image.data.len())
        .ok_or_else(|| {
            PureCvError::InvalidInput("hough_circles needs an image with rows * cols pixels".into())
        })?;
    // OpenCV raises StsOutOfRange for these:
    // https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/hough.cpp#L2271-L2283
    if dp <= 0.0 || min_dist <= 0.0 || param1 <= 0.0 {
        return Err(PureCvError::InvalidInput(
            "hough_circles: dp, min_dist and param1 must all be positive".into(),
        ));
    }
    if param2 <= 0.0 {
        return Err(PureCvError::InvalidInput(
            "hough_circles: param2 (the accumulator threshold) must be positive".into(),
        ));
    }
    // https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/hough.cpp#L2278-L2292
    let canny_thresh = cv_round_f64(param1);
    let acc_thresh = cv_round_f64(param2);
    let min_radius = min_radius.max(0);
    let centers_only = max_radius < 0;
    let max_radius = if max_radius <= 0 {
        i32::try_from(rows.max(cols)).unwrap_or(i32::MAX)
    } else if max_radius <= min_radius {
        min_radius.wrapping_add(2)
    } else {
        max_radius
    };

    // HoughCirclesGradient, L1642-L1643: std::max(dp, 1.f) keeps a NaN.
    let dp = dp as f32;
    let dp = if dp < 1.0 { 1.0 } else { dp };
    let idp = 1.0 / dp;
    let min_dist = min_dist as f32;
    // HoughCirclesAccumInvoker, L1128-L1129 and L1136.
    let acols = cv_ceil_f32(cols as f32 * idp);
    let arows = cv_ceil_f32(rows as f32 * idp);
    let (Ok(acols), Ok(arows)) = (usize::try_from(acols), usize::try_from(arows)) else {
        return Err(PureCvError::InvalidInput(
            "hough_circles: the accumulator has a negative size (dp is NaN)".into(),
        ));
    };
    let astep = acols + 2;
    let accum_len = (arows + 2).checked_mul(astep).ok_or_else(|| {
        PureCvError::InvalidInput("hough_circles: the accumulator is too large".into())
    })?;

    let (dx, dy) = canny_sobel_16s(&image.data[..len], rows, cols, 3)?;
    let low = (canny_thresh / 2).max(1);
    let edges = canny_16s(
        &dx,
        &dy,
        rows,
        cols,
        f64::from(low),
        f64::from(canny_thresh),
        false,
    )?;

    // Votes, in bands of rows; the bands' accumulators are summed (a reduction, so that not
    // every band's accumulator is alive at once) and their edge points concatenated in row
    // order, as NZPointSet::toList lists them.
    let grid = AccumGrid {
        acols,
        arows,
        astep,
        idp,
        min_radius,
        max_radius,
    };
    let bands = row_bands(rows);
    type Votes = Result<(Vec<i32>, Vec<(usize, usize)>)>;
    let merge = |left: Votes, right: Votes| -> Votes {
        let ((mut accum, mut points), (a, p)) = (left?, right?);
        for (s, v) in accum.iter_mut().zip(&a) {
            *s = s.wrapping_add(*v);
        }
        points.extend(p);
        Ok((accum, points))
    };
    let voted = map_reduce_ordered(&bands, merge, |&(y0, y1)| {
        let mut accum = zeroed_vec::<i32>(Some(accum_len), "hough_circles")?;
        let mut points = Vec::new();
        for y in y0..y1 {
            let row = y * cols..(y + 1) * cols;
            for (x, ((&e, &vx), &vy)) in edges[row.clone()]
                .iter()
                .zip(&dx[row.clone()])
                .zip(&dy[row])
                .enumerate()
            {
                if e != 0 && grid.vote(&mut accum, x, y, vx, vy) {
                    points.push((x, y));
                }
            }
        }
        Ok((accum, points))
    });
    let Some((accum, points)) = voted.transpose()? else {
        return Ok(Vec::new());
    };
    // L1658-L1660
    if points.is_empty() {
        return Ok(Vec::new());
    }

    // HoughCirclesFindCentersInvoker, L1272-L1288, and the sort of L1681.
    let mut centers = Vec::new();
    for y in 1..=arows {
        for x in 1..=acols {
            let base = y * astep + x;
            let a = accum[base];
            if a > acc_thresh
                && a > accum[base - 1]
                && a >= accum[base + 1]
                && a > accum[base - astep]
                && a >= accum[base + astep]
            {
                centers.push(base);
            }
        }
    }
    if centers.is_empty() {
        return Ok(Vec::new());
    }
    sort_hough_cmp_gt(&mut centers, &accum);

    let center_of = |ofs: usize| {
        let (y, x) = (ofs / astep, ofs % astep);
        ((x as f32 + 0.5) * dp, (y as f32 + 0.5) * dp)
    };
    let min_dist2 = min_dist * min_dist;
    let mut circles: Vec<[f32; 3]> = Vec::new();
    if centers_only {
        // GetCircleCenters, L1329-L1344.
        for &ofs in &centers {
            let (cx, cy) = center_of(ofs);
            let circle = [cx, cy, 0.0];
            if far_from_all(&circles, &circle, min_dist2) {
                circles.push(circle);
            }
        }
        return Ok(circles);
    }

    // HoughCircleEstimateRadiusInvoker, L1393-L1632.
    let n_bins =
        cv_round_f32(max_radius.wrapping_sub(min_radius) as f32 / dp * N_BINS_PER_DR as f32);
    if n_bins < 0 {
        // AutoBuffer<int>(nBins) with a negative size: std::bad_array_new_length.
        return Err(PureCvError::InvalidInput(
            "hough_circles: the radius histogram has more than i32::MAX bins".into(),
        ));
    }
    let nz_sz = i32::try_from(points.len()).unwrap_or(i32::MAX);
    // L1693: a list of the points when there are fewer than maxRadius^2 (int arithmetic),
    // a map of them otherwise.
    let positions = if nz_sz < max_radius.wrapping_mul(max_radius) {
        None
    } else {
        let mut map = vec![false; len];
        for &(x, y) in &points {
            map[y * cols + x] = true;
        }
        Some(map)
    };
    let estimator = RadiusEstimator {
        min_radius,
        max_radius,
        min_radius2: min_radius as f32 * min_radius as f32,
        max_radius2: max_radius as f32 * max_radius as f32,
        dr: dp,
        n_bins,
        acc_thresh,
        rows,
        cols,
    };
    // One set of buffers per worker, as OpenCV's distBuf and bins per thread.
    let estimated = map_ordered_with(&centers, RadiusBuffers::default, |buf, &ofs| {
        let (cx, cy) = center_of(ofs);
        match &positions {
            None => estimator.distances_from_list(&points, cx, cy, &mut buf.r2),
            Some(map) => estimator.distances_from_map(map, cx, cy, &mut buf.r2),
        }
        estimator
            .best_radius(buf)
            .map(|(r, count)| ([cx, cy, r], count))
    });
    let mut estimated: Vec<([f32; 3], i32)> = estimated.into_iter().flatten().collect();
    // cmpAccum, L1031-L1057: more votes, then a larger radius, a smaller x, a smaller y.
    estimated.sort_by(|(l, la), (r, ra)| {
        ra.cmp(la)
            .then(r[2].partial_cmp(&l[2]).unwrap_or(Ordering::Equal))
            .then(l[0].partial_cmp(&r[0]).unwrap_or(Ordering::Equal))
            .then(l[1].partial_cmp(&r[1]).unwrap_or(Ordering::Equal))
    });
    // CreateCircles and RemoveOverlaps, L1363-L1385.
    for (circle, _) in estimated {
        if far_from_all(&circles, &circle, min_dist2) {
            circles.push(circle);
        }
    }
    Ok(circles)
}

/// Bins of the radius histogram per accumulator cell (`nBinsPerDr`).
const N_BINS_PER_DR: i32 = 10;

/// The accumulator of `HoughCirclesAccumInvoker` and its voting.
struct AccumGrid {
    acols: usize,
    arows: usize,
    astep: usize,
    idp: f32,
    min_radius: i32,
    max_radius: i32,
}

impl AccumGrid {
    /// Votes for the edge point `(x, y)` with derivatives `vx`, `vy` along both directions of
    /// the gradient, from `min_radius` to `max_radius` while inside the accumulator, in 10-bit
    /// fixed point; returns whether the point counts (a gradient of magnitude 1 or more).
    /// <https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/hough.cpp#L1192-L1229>
    fn vote(&self, accum: &mut [i32], x: usize, y: usize, vx: i16, vy: i16) -> bool {
        let (vx, vy) = (f32::from(vx), f32::from(vy));
        if vx == 0.0 && vy == 0.0 {
            return false;
        }
        let mag = Float::sqrt(vx * vx + vy * vy);
        if mag < 1.0 {
            return false;
        }
        let idp = self.idp;
        let mut sx = cv_round_f32((vx * idp) * 1024.0 / mag);
        let mut sy = cv_round_f32((vy * idp) * 1024.0 / mag);
        let x0 = cv_round_f32((x as f32 * idp) * 1024.0);
        let y0 = cv_round_f32((y as f32 * idp) * 1024.0);
        let (acols, arows) = (self.acols as u32, self.arows as u32);
        let (min_r, max_r) = (i64::from(self.min_radius), i64::from(self.max_radius));
        for _ in 0..2 {
            let mut x1 = x0.wrapping_add(self.min_radius.wrapping_mul(sx));
            let mut y1 = y0.wrapping_add(self.min_radius.wrapping_mul(sy));
            if sx == 0 && sy == 0 {
                // Every step votes for the same cell: the loop of OpenCV, without its 2^31
                // iterations when max_radius is i32::MAX.
                let (x2, y2) = (x1 >> 10, y1 >> 10);
                if min_r <= max_r && (x2 as u32) < acols && (y2 as u32) < arows {
                    let cell = &mut accum[y2 as usize * self.astep + x2 as usize];
                    *cell = cell.wrapping_add((max_r - min_r + 1) as i32);
                }
            } else {
                let mut r = min_r;
                while r <= max_r {
                    let (x2, y2) = (x1 >> 10, y1 >> 10);
                    if (x2 as u32) >= acols || (y2 as u32) >= arows {
                        break;
                    }
                    let cell = &mut accum[y2 as usize * self.astep + x2 as usize];
                    *cell = cell.wrapping_add(1);
                    x1 = x1.wrapping_add(sx);
                    y1 = y1.wrapping_add(sy);
                    r += 1;
                }
            }
            sx = sx.wrapping_neg();
            sy = sy.wrapping_neg();
        }
        true
    }
}

/// The buffers of the radius estimation, reused from centre to centre: the squared distances,
/// the dense histogram (all zeros between uses), the sorted bins of the sparse histogram and
/// the non-empty bins.
#[derive(Default)]
struct RadiusBuffers {
    r2: Vec<f32>,
    dense: Vec<i32>,
    sorted: Vec<i32>,
    bins: Vec<(i32, i32)>,
}

/// The radius estimation of `HoughCircleEstimateRadiusInvoker` for one centre.
struct RadiusEstimator {
    min_radius: i32,
    max_radius: i32,
    min_radius2: f32,
    max_radius2: f32,
    dr: f32,
    n_bins: i32,
    acc_thresh: i32,
    rows: usize,
    cols: usize,
}

impl RadiusEstimator {
    /// The squared distances in `[min_radius^2, max_radius^2]` from `(cx, cy)` to the edge
    /// points, from the list (`filterCircles<NZPointList>`, L1551-L1563, scalar loop).
    fn distances_from_list(&self, points: &[(usize, usize)], cx: f32, cy: f32, r2s: &mut Vec<f32>) {
        r2s.clear();
        r2s.extend(points.iter().filter_map(|&(x, y)| {
            let (dx, dy) = (cx - x as f32, cy - y as f32);
            let r2 = dx * dx + dy * dy;
            (self.min_radius2 <= r2 && r2 <= self.max_radius2).then_some(r2)
        }));
    }

    /// The same from the map of the points, in the window of `max_radius + 1` around the centre
    /// that `filterCircles<NZPointSet>` scans (L1566-L1632, scalar loop), with its `int`
    /// conversions.
    fn distances_from_map(&self, map: &[bool], cx: f32, cy: f32, r2s: &mut Vec<f32>) {
        let r_outer = self.max_radius.wrapping_add(1) as f32;
        let x_range = (
            cv_trunc_f32(cx - r_outer).max(0),
            cv_trunc_f32(cx + r_outer).min(self.cols as i32),
        );
        let y_range = (
            cv_trunc_f32(cy - r_outer).max(0),
            cv_trunc_f32(cy + r_outer).min(self.rows as i32),
        );
        r2s.clear();
        for y in y_range.0..y_range.1 {
            let dy = cy - y as f32;
            let dy2 = dy * dy;
            let row = &map[y as usize * self.cols..(y as usize + 1) * self.cols];
            for x in x_range.0..x_range.1 {
                if row[x as usize] {
                    let dx = cx - x as f32;
                    let r2 = dx * dx + dy2;
                    if self.min_radius2 <= r2 && r2 <= self.max_radius2 {
                        r2s.push(r2);
                    }
                }
            }
        }
    }

    /// The radius with the best support from the squared distances `r2`, and its support, when
    /// that is above the accumulator threshold (L1430-L1478).
    fn best_radius(&self, buf: &mut RadiusBuffers) -> Option<(f32, i32)> {
        let (mut max_count, mut r_best) = (0i32, 0f32);
        let RadiusBuffers {
            r2,
            dense,
            sorted,
            bins,
        } = buf;
        if !r2.is_empty() && self.n_bins > 0 {
            let n_bins = self.n_bins;
            let bin_of = |r2: f32| {
                let r = Float::sqrt(r2);
                let b = cv_round_f32((r - self.min_radius as f32) / self.dr * N_BINS_PER_DR as f32);
                b.min(n_bins - 1).max(0)
            };
            // The non-empty bins, from the last one down. OpenCV fills all n_bins; this counts
            // them densely when they are few, and sorts the bins of the points otherwise.
            // The buffers are reused from centre to centre; `dense` is all zeros between uses.
            bins.clear();
            if n_bins as usize <= r2.len().saturating_mul(8).max(1 << 16) {
                if dense.len() < n_bins as usize {
                    dense.resize(n_bins as usize, 0);
                }
                for &d in r2.iter() {
                    dense[bin_of(d) as usize] += 1;
                }
                for (b, c) in dense[..n_bins as usize].iter_mut().enumerate().rev() {
                    if *c != 0 {
                        bins.push((b as i32, *c));
                        *c = 0;
                    }
                }
            } else {
                sorted.clear();
                sorted.extend(r2.iter().map(|&d| bin_of(d)));
                sorted.sort_unstable_by(|a, b| b.cmp(a));
                for &b in sorted.iter() {
                    match bins.last_mut() {
                        Some((last, c)) if *last == b => *c += 1,
                        _ => bins.push((b, 1)),
                    }
                }
            }
            // for (j = nBins - 1; j > 0; j--) if (bins[j]) { sum the bins in
            // (j - nBinsPerDr, j]; j ends at max(j - nBinsPerDr, -1) } ...
            let mut j = n_bins - 1;
            let mut p = 0;
            loop {
                while p < bins.len() && bins[p].0 > j {
                    p += 1;
                }
                let Some(&(upbin, _)) = bins.get(p) else {
                    break;
                };
                if upbin <= 0 {
                    break;
                }
                let lo = upbin - N_BINS_PER_DR;
                let mut cur_count = 0;
                while p < bins.len() && bins[p].0 > lo {
                    cur_count += bins[p].1;
                    p += 1;
                }
                let j_end = lo.max(-1);
                let r_cur = (upbin + j_end) as f32 / 2.0 / N_BINS_PER_DR as f32 * self.dr
                    + self.min_radius as f32;
                if (cur_count as f32 * r_best >= max_count as f32 * r_cur)
                    || (r_best < f32::EPSILON && cur_count >= max_count)
                {
                    r_best = r_cur;
                    max_count = cur_count;
                }
                j = j_end - 1;
            }
        }
        (max_count > self.acc_thresh).then_some((r_best, max_count))
    }
}

/// `CheckDistance`: whether `circle` is at least `sqrt(min_dist2)` from every circle kept so far
/// (L1312-L1327).
fn far_from_all(kept: &[[f32; 3]], circle: &[f32; 3], min_dist2: f32) -> bool {
    // `distX * distX + distY * distY < minDist2` rejects; a NaN distance does not.
    !kept.iter().any(|c| {
        let (dx, dy) = (circle[0] - c[0], circle[1] - c[1]);
        dx * dx + dy * dy < min_dist2
    })
}

/// `cvRound(double)` as the measured x86-64 build computes it (`cvtsd2si`): half to even, and
/// `i32::MIN` for NaN and for values outside the `i32` range.
/// <https://github.com/opencv/opencv/blob/4.10.0/modules/core/include/opencv2/core/fast_math.hpp#L199-L221>
fn cv_round_f64(value: f64) -> i32 {
    let r = round_half_even(value);
    if (-2_147_483_648.0..=2_147_483_647.0).contains(&r) {
        r as i32
    } else {
        i32::MIN
    }
}

/// `(int)value` on x86-64 (`cvttss2si`): truncation, and `i32::MIN` for NaN and for values
/// outside the `i32` range.
fn cv_trunc_f32(value: f32) -> i32 {
    let t = Float::trunc(f64::from(value));
    if (-2_147_483_648.0..=2_147_483_647.0).contains(&t) {
        t as i32
    } else {
        i32::MIN
    }
}

/// `cvCeil(float)` of the measured build: `(int)value`, plus one when that is below `value`.
/// <https://github.com/opencv/opencv/blob/4.10.0/modules/core/include/opencv2/core/fast_math.hpp#L379-L397>
fn cv_ceil_f32(value: f32) -> i32 {
    let i = cv_trunc_f32(value);
    i.wrapping_add(i32::from((i as f32) < value))
}

/// Bands of rows for the voting, each with its own accumulator: one per thread (and per 64
/// rows at most) with `parallel`, one otherwise.
fn row_bands(rows: usize) -> Vec<(usize, usize)> {
    #[cfg(feature = "parallel")]
    let n = rayon::current_num_threads().min(rows.div_ceil(64)).max(1);
    #[cfg(not(feature = "parallel"))]
    let n = 1;
    let band = rows.div_ceil(n).max(1);
    (0..rows)
        .step_by(band)
        .map(|y0| (y0, (y0 + band).min(rows)))
        .collect()
}

/// `items.map(f)` in order, with one `init()` state per worker, in parallel with `parallel`.
#[cfg(feature = "parallel")]
fn map_ordered_with<T: Sync, S, R: Send>(
    items: &[T],
    init: impl Fn() -> S + Sync + Send,
    f: impl Fn(&mut S, &T) -> R + Sync + Send,
) -> Vec<R> {
    items.par_iter().map_init(init, f).collect()
}

/// `items.map(f)` in order, with one `init()` state.
#[cfg(not(feature = "parallel"))]
fn map_ordered_with<T, S, R>(
    items: &[T],
    init: impl Fn() -> S,
    f: impl Fn(&mut S, &T) -> R,
) -> Vec<R> {
    let mut state = init();
    items.iter().map(|item| f(&mut state, item)).collect()
}

/// `items.map(f)` folded with `merge`, which must be associative; the items keep their order
/// (left before right). In parallel with `parallel`.
#[cfg(feature = "parallel")]
fn map_reduce_ordered<T: Sync, R: Send>(
    items: &[T],
    merge: impl Fn(R, R) -> R + Sync + Send,
    f: impl Fn(&T) -> R + Sync + Send,
) -> Option<R> {
    items.par_iter().map(f).reduce_with(merge)
}

/// `items.map(f)` folded with `merge`, in order.
#[cfg(not(feature = "parallel"))]
fn map_reduce_ordered<T, R>(
    items: &[T],
    merge: impl Fn(R, R) -> R,
    f: impl Fn(&T) -> R,
) -> Option<R> {
    items.iter().map(f).reduce(merge)
}
