/*
 *  geometric.rs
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

//! Geometric image transformations: [`remap`], [`remap_with`], [`remap_into`],
//! [`warp_perspective`], [`warp_perspective_with`] and [`warp_perspective_into`], ports of OpenCV's
//! `cv::remap` and `cv::warpPerspective`.

use alloc::{format, string::ToString, vec::Vec};
use core::marker::PhantomData;
#[allow(unused_imports)]
use num_traits::Float;

use crate::core::error::{PureCvError, Result};
use crate::core::saturate::{round_half_even, SaturateCast};
use crate::core::simd::SimdElement;
use crate::core::types::{BorderTypes, Scalar, Size2i};
use crate::core::utils::border_interpolate;
use crate::core::Matrix;
use crate::imgproc::depth::{depth_of, Depth};
use crate::imgproc::resize::for_each_row;
use num_traits::{FromPrimitive, ToPrimitive};

/// Interpolation methods (OpenCV's `InterpolationFlags`), with OpenCV's values.
///
/// [`resize_with`](crate::imgproc::resize_with) takes every mode. [`remap`], [`warp_perspective`]
/// and their `_with` and `_into` variants take only `Nearest` and `Linear`. OpenCV's `cv::remap`
/// rejects `INTER_NEAREST_EXACT` too
/// ([`imgwarp.cpp` L1896](https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/imgwarp.cpp#L1896))
/// and, like `cv::warpPerspective`, runs `INTER_AREA` as `INTER_LINEAR`
/// ([L1825](https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/imgwarp.cpp#L1825),
/// [L3397](https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/imgwarp.cpp#L3397)), which
/// purecv leaves to the caller: pass `Linear`.
/// The modes OpenCV has and purecv does not are left to the follow-up issue "imgproc: remap and
/// warp_perspective lack INTER_CUBIC and INTER_LANCZOS4".
///
/// The enum is `#[non_exhaustive]`: OpenCV has one more mode, `INTER_LINEAR_EXACT`, that may be
/// added later ([#193](https://github.com/webarkit/purecv/issues/193)), so a `match` outside purecv
/// needs a wildcard arm. A function given a mode it does not support returns
/// [`PureCvError::InvalidInput`].
///
/// An exhaustive `match` without a wildcard does not compile outside purecv:
///
/// ```compile_fail,E0004
/// use purecv::imgproc::InterpolationFlags;
///
/// fn name(flag: InterpolationFlags) -> &'static str {
///     match flag {
///         InterpolationFlags::Nearest => "nearest",
///         InterpolationFlags::Linear => "linear",
///         InterpolationFlags::Cubic => "cubic",
///         InterpolationFlags::Area => "area",
///         InterpolationFlags::Lanczos4 => "lanczos4",
///         InterpolationFlags::NearestExact => "nearest exact",
///     }
/// }
/// ```
///
/// With a wildcard arm it does:
///
/// ```
/// use purecv::imgproc::InterpolationFlags;
///
/// fn name(flag: InterpolationFlags) -> &'static str {
///     match flag {
///         InterpolationFlags::Nearest => "nearest",
///         InterpolationFlags::Linear => "linear",
///         InterpolationFlags::Cubic => "cubic",
///         InterpolationFlags::Area => "area",
///         InterpolationFlags::Lanczos4 => "lanczos4",
///         InterpolationFlags::NearestExact => "nearest exact",
///         _ => "other",
///     }
/// }
/// assert_eq!(name(InterpolationFlags::Linear), "linear");
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum InterpolationFlags {
    /// Nearest neighbour (`INTER_NEAREST`).
    Nearest = 0,
    /// Bilinear (`INTER_LINEAR`).
    Linear = 1,
    /// Bicubic over 4 x 4 source pixels (`INTER_CUBIC`).
    Cubic = 2,
    /// Mean of the source area under each output pixel; bilinear with its own weights if a side
    /// grows (`INTER_AREA`).
    Area = 3,
    /// Lanczos over 8 x 8 source pixels (`INTER_LANCZOS4`).
    Lanczos4 = 4,
    /// Nearest neighbour of the pixel centre, in fixed point (`INTER_NEAREST_EXACT`).
    NearestExact = 6,
}

/// Rejects the interpolation modes `remap` and `warp_perspective` do not support: all but
/// `Nearest` and `Linear` (see [`InterpolationFlags`]).
fn check_remap_interpolation(name: &str, interpolation: InterpolationFlags) -> Result<()> {
    match interpolation {
        InterpolationFlags::Nearest | InterpolationFlags::Linear => Ok(()),
        _ => Err(PureCvError::InvalidInput(format!(
            "{name}: unsupported interpolation {interpolation:?}"
        ))),
    }
}

// ---------------------------------------------------------------------------
//  Fixed-point coordinates and the bilinear weight tables
// ---------------------------------------------------------------------------

/// `INTER_BITS`: map coordinates are quantised to `1 / INTER_TAB_SIZE` pixel
/// ([`imgproc.hpp` L291-L294](https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/include/opencv2/imgproc.hpp#L291-L294)).
const INTER_BITS: i32 = 5;
/// `INTER_TAB_SIZE`
const INTER_TAB_SIZE: i32 = 1 << INTER_BITS;
/// `INTER_TAB_SIZE2`: one table entry per pair of x and y fractions.
const INTER_TAB_SIZE2: usize = (INTER_TAB_SIZE * INTER_TAB_SIZE) as usize;
/// `INTER_REMAP_COEF_BITS`: the 8U weights are 15-bit fixed point
/// ([`imgwarp.cpp` L127-L128](https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/imgwarp.cpp#L127-L128)).
const INTER_REMAP_COEF_BITS: i32 = 15;
/// `INTER_REMAP_COEF_SCALE`
pub(crate) const INTER_REMAP_COEF_SCALE: i32 = 1 << INTER_REMAP_COEF_BITS;
/// `cv::remap` asserts every side of the source and the destination is below `SHRT_MAX`:
/// the integer part of a coordinate is stored in 16 bits.
const SHRT_MAX: usize = i16::MAX as usize;

/// `BilinearTab_f`: the INTER_LINEAR weights of each 1/32 fraction pair, `[w00, w01, w10, w11]`
/// for the taps `(x, y)`, `(x + 1, y)`, `(x, y + 1)`, `(x + 1, y + 1)`.
pub(crate) static BILINEAR_TAB_F: [[f32; 4]; INTER_TAB_SIZE2] = bilinear_tab_f();
/// `BilinearTab_i`: the same weights in 15-bit fixed point.
pub(crate) static BILINEAR_TAB_I: [[i16; 4]; INTER_TAB_SIZE2] = bilinear_tab_i();

/// `initInterTab1D(INTER_LINEAR)` and the float half of `initInterTab2D`
/// ([`imgwarp.cpp` L146-L150, L190-L249](https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/imgwarp.cpp#L190-L249)):
/// `tab[k1 * 2 + k2] = vy[k1] * vx[k2]` with `v = [1 - f, f]`, `f = i * (1 / 32)`.
const fn bilinear_tab_f() -> [[f32; 4]; INTER_TAB_SIZE2] {
    let scale = 1.0f32 / INTER_TAB_SIZE as f32;
    let n = INTER_TAB_SIZE as usize;
    let mut tab = [[0.0f32; 4]; INTER_TAB_SIZE2];
    let mut i = 0;
    while i < n {
        let fy = i as f32 * scale;
        let vy = [1.0 - fy, fy];
        let mut j = 0;
        while j < n {
            let fx = j as f32 * scale;
            let vx = [1.0 - fx, fx];
            tab[i * n + j] = [vy[0] * vx[0], vy[0] * vx[1], vy[1] * vx[0], vy[1] * vx[1]];
            j += 1;
        }
        i += 1;
    }
    tab
}

/// The fixed-point half of `initInterTab2D`
/// ([`imgwarp.cpp` L244-L266](https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/imgwarp.cpp#L244-L266)):
/// `saturate_cast<short>(v * INTER_REMAP_COEF_SCALE)`, then an entry whose sum is not
/// `INTER_REMAP_COEF_SCALE` gets the difference added to its largest (or taken from its
/// smallest) weight.
///
/// Every `v * 32768` is an integer here, and only entry 0 (`v = [1, 0, 0, 0]`) misses the
/// sum: 32768 saturates to 32767. OpenCV's search for the weight to correct starts at offset
/// `k1 * 2 + k2 = 3` and, with `ksize = 2`, visits offsets 3 to 6; offsets 4 to 6 belong to the
/// next entry, which is not computed yet and reads 0. No weight there is larger or smaller
/// than the 0 at offset 3, so the correction lands on offset 3: entry 0 is
/// `[32767, 0, 0, 1]`. This port reads the not-yet-computed offsets as 0 in the same way.
const fn bilinear_tab_i() -> [[i16; 4]; INTER_TAB_SIZE2] {
    let f = bilinear_tab_f();
    let mut tab = [[0i16; 4]; INTER_TAB_SIZE2];
    let mut e = 0;
    while e < INTER_TAB_SIZE2 {
        let mut isum = 0i32;
        let mut k = 0;
        while k < 4 {
            let v = f[e][k] * INTER_REMAP_COEF_SCALE as f32;
            // saturate_cast<short>; the product is an integer, so no rounding is needed.
            let s = if v >= i16::MAX as f32 {
                i16::MAX
            } else {
                v as i16
            };
            tab[e][k] = s;
            isum += s as i32;
            k += 1;
        }
        if isum != INTER_REMAP_COEF_SCALE {
            let diff = isum - INTER_REMAP_COEF_SCALE;
            // ksize2 = 1: Mk1 = Mk2 = mk1 = mk2 = 1, i.e. offset 3.
            let (mut lo, mut hi) = (3usize, 3usize);
            let mut k1 = 1;
            while k1 < 3 {
                let mut k2 = 1;
                while k2 < 3 {
                    let off = k1 * 2 + k2;
                    let v = if off < 4 { tab[e][off] } else { 0 };
                    let vlo = if lo < 4 { tab[e][lo] } else { 0 };
                    let vhi = if hi < 4 { tab[e][hi] } else { 0 };
                    if v < vlo {
                        lo = off;
                    } else if v > vhi {
                        hi = off;
                    }
                    k2 += 1;
                }
                k1 += 1;
            }
            // A correction aimed past the entry would be overwritten by the next entry.
            if diff < 0 {
                if hi < 4 {
                    tab[e][hi] = (tab[e][hi] as i32 - diff) as i16;
                }
            } else if lo < 4 {
                tab[e][lo] = (tab[e][lo] as i32 - diff) as i16;
            }
        }
        e += 1;
    }
    tab
}

/// A source point in OpenCV's fixed-point form: the integer pixel, saturated to 16 bits as
/// in the `CV_16SC2` map, and the index of its x and y fractions in the weight tables.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct FixedPoint {
    pub(crate) sx: i32,
    pub(crate) sy: i32,
    pub(crate) alpha: usize,
}

impl FixedPoint {
    /// From coordinates already scaled by `INTER_TAB_SIZE` and rounded:
    /// `saturate_cast<short>(X >> INTER_BITS)` and
    /// `(Y & (INTER_TAB_SIZE - 1)) * INTER_TAB_SIZE + (X & (INTER_TAB_SIZE - 1))`.
    pub(crate) fn from_scaled(x: i32, y: i32) -> Self {
        let mask = INTER_TAB_SIZE - 1;
        Self {
            sx: saturate_short(x >> INTER_BITS),
            sy: saturate_short(y >> INTER_BITS),
            alpha: ((y & mask) * INTER_TAB_SIZE + (x & mask)) as usize,
        }
    }
}

fn saturate_short(v: i32) -> i32 {
    v.clamp(i32::from(i16::MIN), i32::from(i16::MAX))
}

/// `cvRound(float)` as the measured x86-64 build computes it (`cvtss2si`): half to even, and
/// `i32::MIN` for NaN and for values outside the `i32` range.
pub(crate) fn cv_round_f32(v: f32) -> i32 {
    // Below 2^22, adding and removing 1.5 * 2^23 rounds to an integer in the FPU's default
    // round-to-nearest-even mode, with no tie check. NaN and larger values take the slow path.
    const MAGIC: f32 = 12_582_912.0;
    if v.abs() < 4_194_304.0 {
        return ((v + MAGIC) - MAGIC) as i32;
    }
    let r = round_half_even(f64::from(v));
    if r >= i32::MIN as f64 && r <= i32::MAX as f64 {
        r as i32
    } else {
        i32::MIN
    }
}

/// `saturate_cast<int>(std::max((double)INT_MIN, std::min((double)INT_MAX, v)))`: half to even;
/// a NaN becomes `INT_MAX`, as `std::min` (and `f64::min`) returns its other argument.
#[inline]
fn cv_round_f64_clamped(v: f64) -> i32 {
    let v = v.min(i32::MAX as f64).max(i32::MIN as f64);
    // |v| <= 2^31 here: adding and removing 1.5 * 2^52 rounds half to even.
    const MAGIC: f64 = 6_755_399_441_055_744.0;
    ((v + MAGIC) - MAGIC) as i32
}

/// The width of the blocks in which `WarpPerspectiveInvoker` walks a `width x height` dst
/// (`BLOCK_SZ = 32`).
fn warp_block_width(width: usize, height: usize) -> usize {
    (1024 / height.min(16)).min(width)
}

/// The fixed-point point of one `f32` map entry, as `RemapInvoker` for planar `CV_32FC1` maps
/// ([`imgwarp.cpp` L1275-L1283](https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/imgwarp.cpp#L1275-L1283))
/// and for a `CV_32FC2` map
/// ([L1315-L1323](https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/imgwarp.cpp#L1315-L1323)):
/// `cvRound(x * INTER_TAB_SIZE)`.
#[inline]
fn linear_map_point(x: f32, y: f32) -> FixedPoint {
    let scale = INTER_TAB_SIZE as f32;
    FixedPoint::from_scaled(cv_round_f32(x * scale), cv_round_f32(y * scale))
}

/// The fixed-point points of dst row `y` of a perspective warp, as `WarpPerspectiveInvoker`
/// ([`WarpPerspectiveInvoker` L3175-L3295](https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/imgwarp.cpp#L3175-L3295)).
///
/// OpenCV walks dst in blocks `bw0` columns wide and starts each block from
/// `X0 = M0 * x + M1 * y + M2` at the block's first column `x`, adding `M0 * x1` for the
/// column `x1` inside the block; the sums are rounded at the same points here. Then
/// `W = W0 + M6 * x1`, `W = W ? INTER_TAB_SIZE / W : 0`, and
/// `X = saturate_cast<int>(clamp((X0 + M0 * x1) * W))`, so a point with `W = 0` maps to (0, 0).
fn warp_row_points(m: &[f64; 9], y: usize, width: usize, bw0: usize, out: &mut Vec<FixedPoint>) {
    let yf = y as f64;
    for xb in (0..width).step_by(bw0) {
        let xf = xb as f64;
        let x0 = m[0] * xf + m[1] * yf + m[2];
        let y0 = m[3] * xf + m[4] * yf + m[5];
        let w0 = m[6] * xf + m[7] * yf + m[8];
        for x1 in 0..bw0.min(width - xb) {
            let x1f = x1 as f64;
            let w = w0 + m[6] * x1f;
            let w = if w != 0.0 {
                f64::from(INTER_TAB_SIZE) / w
            } else {
                0.0
            };
            let sx = cv_round_f64_clamped((x0 + m[0] * x1f) * w);
            let sy = cv_round_f64_clamped((y0 + m[3] * x1f) * w);
            out.push(FixedPoint::from_scaled(sx, sy));
        }
    }
}

/// `invert(M, M)` for a 3x3 `CV_64F` matrix: `DECOMP_LU` takes the closed form for `n <= 3`
/// ([`lapack.cpp` L944-L968](https://github.com/opencv/opencv/blob/4.10.0/modules/core/src/lapack.cpp#L944-L968), zeros at [L994-L995](https://github.com/opencv/opencv/blob/4.10.0/modules/core/src/lapack.cpp#L994-L995)).
/// A singular matrix (`det == 0`) inverts to all zeros.
pub(crate) fn invert_3x3(m: &[f64; 9]) -> [f64; 9] {
    let s = |r: usize, c: usize| m[r * 3 + c];
    let det = s(0, 0) * (s(1, 1) * s(2, 2) - s(1, 2) * s(2, 1))
        - s(0, 1) * (s(1, 0) * s(2, 2) - s(1, 2) * s(2, 0))
        + s(0, 2) * (s(1, 0) * s(2, 1) - s(1, 1) * s(2, 0));
    if det == 0.0 {
        return [0.0; 9];
    }
    let d = 1.0 / det;
    [
        (s(1, 1) * s(2, 2) - s(1, 2) * s(2, 1)) * d,
        (s(0, 2) * s(2, 1) - s(0, 1) * s(2, 2)) * d,
        (s(0, 1) * s(1, 2) - s(0, 2) * s(1, 1)) * d,
        (s(1, 2) * s(2, 0) - s(1, 0) * s(2, 2)) * d,
        (s(0, 0) * s(2, 2) - s(0, 2) * s(2, 0)) * d,
        (s(0, 2) * s(1, 0) - s(0, 0) * s(1, 2)) * d,
        (s(1, 0) * s(2, 1) - s(1, 1) * s(2, 0)) * d,
        (s(0, 1) * s(2, 0) - s(0, 0) * s(2, 1)) * d,
        (s(0, 0) * s(1, 1) - s(0, 1) * s(1, 0)) * d,
    ]
}

// ---------------------------------------------------------------------------
//  The per-depth blends of remapBilinear
// ---------------------------------------------------------------------------

/// One depth's `CastOp` and weight type in `remapBilinear`.
trait LinearBlend<T> {
    /// `castOp(WT(v0 * w[0] + v1 * w[1] + v2 * w[2] + v3 * w[3]))`.
    fn blend(v: [T; 4], alpha: usize) -> T;

    /// The `BORDER_TRANSPARENT` branch for a point on the last row or column: the taps it has
    /// (`Some`) are blended and scaled by `w_tot_ini / w_tot`, the ratio of all four weights
    /// to the weights of the taps present. `None` when those weights sum to 0 (the pixel is
    /// skipped).
    fn blend_partial(v: [Option<T>; 4], alpha: usize) -> Option<T>;
}

/// 8U: `remapBilinear<FixedPtCast<int, uchar, INTER_REMAP_COEF_BITS>, RemapVec_8u, short>`.
struct FixedU8;

/// `FixedPtCast<int, uchar, 15>`: `saturate_cast<uchar>((v + (1 << 14)) >> 15)`.
fn fixed_pt_cast<T: FromPrimitive + Default>(v: i32) -> T {
    let r = (v + (1 << (INTER_REMAP_COEF_BITS - 1))) >> INTER_REMAP_COEF_BITS;
    T::from_u8(r.clamp(0, 255) as u8).unwrap_or_default()
}

impl<T: Copy + Default + ToPrimitive + FromPrimitive> LinearBlend<T> for FixedU8 {
    fn blend(v: [T; 4], alpha: usize) -> T {
        let w = &BILINEAR_TAB_I[alpha];
        let s = |k: usize| v[k].to_i32().unwrap_or(0) * i32::from(w[k]);
        fixed_pt_cast(s(0) + s(1) + s(2) + s(3))
    }

    fn blend_partial(v: [Option<T>; 4], alpha: usize) -> Option<T> {
        let w = BILINEAR_TAB_I[alpha].map(i32::from);
        let (mut w_tot, mut t0) = (0i32, 0i32);
        for (s, &wk) in v.iter().zip(&w) {
            if let Some(s) = s {
                w_tot += wk;
                t0 += s.to_i32().unwrap_or(0) * wk;
            }
        }
        if w_tot == 0 {
            return None;
        }
        let w_tot_ini = w[0] + w[1] + w[2] + w[3];
        // (WT)(t0 * (float)w_tot_ini / w_tot): float arithmetic, truncated back to int.
        let t = (t0 as f32 * w_tot_ini as f32 / w_tot as f32) as i32;
        Some(fixed_pt_cast(t))
    }
}

/// The `Cast<float, T>` of 16U, 16S and 32F.
trait CastFromF32<T> {
    fn cast(v: f32) -> T;
}

struct CastU16;
struct CastI16;
struct CastF32;

impl<T: FromPrimitive + Default> CastFromF32<T> for CastU16 {
    fn cast(v: f32) -> T {
        T::from_u16(u16::saturate_from_f32(v)).unwrap_or_default()
    }
}

impl<T: FromPrimitive + Default> CastFromF32<T> for CastI16 {
    fn cast(v: f32) -> T {
        T::from_i16(i16::saturate_from_f32(v)).unwrap_or_default()
    }
}

impl<T: FromPrimitive + Default> CastFromF32<T> for CastF32 {
    fn cast(v: f32) -> T {
        T::from_f32(v).unwrap_or_default()
    }
}

/// 16U, 16S, 32F: `remapBilinear<Cast<float, T>, RemapNoVec, float>`, the float table and a
/// float accumulator.
struct FloatBlend<C>(PhantomData<C>);

impl<T: Copy + ToPrimitive, C: CastFromF32<T>> LinearBlend<T> for FloatBlend<C> {
    fn blend(v: [T; 4], alpha: usize) -> T {
        let w = &BILINEAR_TAB_F[alpha];
        let s = |k: usize| v[k].to_f32().unwrap_or(0.0) * w[k];
        C::cast(s(0) + s(1) + s(2) + s(3))
    }

    fn blend_partial(v: [Option<T>; 4], alpha: usize) -> Option<T> {
        let w = &BILINEAR_TAB_F[alpha];
        let (mut w_tot, mut t0) = (0.0f32, 0.0f32);
        for (s, &wk) in v.iter().zip(w) {
            if let Some(s) = s {
                w_tot += wk;
                t0 += s.to_f32().unwrap_or(0.0) * wk;
            }
        }
        if w_tot == 0.0 {
            return None;
        }
        let w_tot_ini = w[0] + w[1] + w[2] + w[3];
        Some(C::cast(t0 * w_tot_ini / w_tot))
    }
}

/// 64F: `remapBilinear<Cast<double, double>, RemapNoVec, float>`, the float table and a
/// double accumulator.
struct F64Blend;

impl<T: Copy + Default + ToPrimitive + FromPrimitive> LinearBlend<T> for F64Blend {
    fn blend(v: [T; 4], alpha: usize) -> T {
        let w = &BILINEAR_TAB_F[alpha];
        let s = |k: usize| v[k].to_f64().unwrap_or(0.0) * f64::from(w[k]);
        T::from_f64(s(0) + s(1) + s(2) + s(3)).unwrap_or_default()
    }

    fn blend_partial(v: [Option<T>; 4], alpha: usize) -> Option<T> {
        let w = &BILINEAR_TAB_F[alpha];
        let (mut w_tot, mut t0) = (0.0f64, 0.0f64);
        for (s, &wk) in v.iter().zip(w) {
            if let Some(s) = s {
                w_tot += f64::from(wk);
                t0 += s.to_f64().unwrap_or(0.0) * f64::from(wk);
            }
        }
        if w_tot == 0.0 {
            return None;
        }
        let w_tot_ini = f64::from(w[0]) + f64::from(w[1]) + f64::from(w[2]) + f64::from(w[3]);
        // t0 * (float)w_tot_ini / w_tot
        let t = t0 * f64::from(w_tot_ini as f32) / w_tot;
        Some(T::from_f64(t).unwrap_or_default())
    }
}

// ---------------------------------------------------------------------------
//  Row kernels
// ---------------------------------------------------------------------------

/// The direct blend of [`remap_linear_row`] for `N` channels known at compile time, which needs
/// no loop over slices of run-time length. `top` and `bottom` hold the two taps of a row.
#[inline(always)]
fn blend_pixel<T: Copy, B: LinearBlend<T>, const N: usize>(
    dst: &mut [T],
    top: &[T],
    bottom: &[T],
    alpha: usize,
) {
    let (dst, top, bottom) = (&mut dst[..N], &top[..2 * N], &bottom[..2 * N]);
    for k in 0..N {
        dst[k] = B::blend([top[k], top[k + N], bottom[k], bottom[k + N]], alpha);
    }
}

/// One dst row of `remapBilinear`
/// ([`imgwarp.cpp` L674-L904](https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/imgwarp.cpp#L674-L904)).
///
/// A point whose four taps are inside the source is blended directly. Otherwise:
/// `BORDER_TRANSPARENT` blends a point inside `[0, w-1] x [0, h-1]` from the taps it has and
/// skips the others; `BORDER_CONSTANT` writes the border value when no tap is inside; every
/// other case reads the taps through the border mode, a tap without a source pixel taking the
/// border value.
fn remap_linear_row<T: Copy, B: LinearBlend<T>>(
    dst: &mut [T],
    src: &Matrix<T>,
    points: &[FixedPoint],
    border_mode: BorderTypes,
    border_value: &Scalar<T>,
) {
    let cn = src.channels;
    let (cols, rows) = (src.cols as i32, src.rows as i32);
    // `(unsigned)sx < width1`: negative coordinates fail too. The CV_SIMD128 build narrows
    // width1 to `w - 2` for 8UC3; that only moves points from this direct blend to the
    // border branch, which reads the same taps and gives the same values.
    let width1 = (cols - 1).max(0) as u32;
    let height1 = (rows - 1).max(0) as u32;
    let stride = src.cols * cn;
    let at = |x: i32, y: i32, k: usize| src.data[(y as usize * src.cols + x as usize) * cn + k];
    let cval = |k: usize| border_value.v[k & 3];

    for (d, p) in dst.chunks_exact_mut(cn).zip(points) {
        let (sx, sy, a) = (p.sx, p.sy, p.alpha);
        if (sx as u32) < width1 && (sy as u32) < height1 {
            // Both taps of a row are contiguous: one slice per row, one bounds check each.
            let i0 = sy as usize * stride + sx as usize * cn;
            let top = &src.data[i0..i0 + 2 * cn];
            let bottom = &src.data[i0 + stride..i0 + stride + 2 * cn];
            match cn {
                1 => blend_pixel::<T, B, 1>(d, top, bottom, a),
                3 => blend_pixel::<T, B, 3>(d, top, bottom, a),
                _ => {
                    let (t0, t1) = top.split_at(cn);
                    let (b0, b1) = bottom.split_at(cn);
                    let taps = t0.iter().zip(t1).zip(b0).zip(b1);
                    for (dk, (((&v0, &v1), &v2), &v3)) in d.iter_mut().zip(taps) {
                        *dk = B::blend([v0, v1, v2, v3], a);
                    }
                }
            }
        } else if border_mode == BorderTypes::Transparent {
            // https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/imgwarp.cpp#L788-L812
            if sx >= 0 && sx < cols && sy >= 0 && sy < rows {
                let right = sx < cols - 1;
                let below = sy < rows - 1;
                for (k, dk) in d.iter_mut().enumerate() {
                    let v = [
                        Some(at(sx, sy, k)),
                        right.then(|| at(sx + 1, sy, k)),
                        below.then(|| at(sx, sy + 1, k)),
                        (right && below).then(|| at(sx + 1, sy + 1, k)),
                    ];
                    if let Some(r) = B::blend_partial(v, a) {
                        *dk = r;
                    }
                }
            }
        } else if border_mode == BorderTypes::Constant
            && (sx >= cols || sx + 1 < 0 || sy >= rows || sy + 1 < 0)
        {
            for (k, dk) in d.iter_mut().enumerate() {
                *dk = cval(k);
            }
        } else {
            // `clip` for BORDER_REPLICATE is `borderInterpolate`'s replicate rule.
            let x0 = border_interpolate(sx, cols, border_mode);
            let x1 = border_interpolate(sx + 1, cols, border_mode);
            let y0 = border_interpolate(sy, rows, border_mode);
            let y1 = border_interpolate(sy + 1, rows, border_mode);
            for (k, dk) in d.iter_mut().enumerate() {
                let tap = |x: i32, y: i32| {
                    if x >= 0 && y >= 0 {
                        at(x, y, k)
                    } else {
                        cval(k)
                    }
                };
                *dk = B::blend([tap(x0, y0), tap(x1, y0), tap(x0, y1), tap(x1, y1)], a);
            }
        }
    }
}

/// The nearest source pixel of one `f32` map entry, as `RemapInvoker` for planar `CV_32FC1` maps
/// ([`imgwarp.cpp` L1191-L1217](https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/imgwarp.cpp#L1191-L1217))
/// and for a `CV_32FC2` map (`convertTo(CV_16S)`,
/// [L1184-L1185](https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/imgwarp.cpp#L1184-L1185)):
/// `saturate_cast<short>(x)`, i.e. `cvRound` and a clamp to 16 bits.
#[inline]
fn nearest_map_point(x: f32, y: f32) -> (i32, i32) {
    (
        saturate_short(cv_round_f32(x)),
        saturate_short(cv_round_f32(y)),
    )
}

/// One dst row of nearest-neighbour remapping; `points` are the source pixels of the row, as
/// in the `CV_16SC2` map. Out-of-range points read through the border mode, except with
/// `BORDER_TRANSPARENT`, which skips them
/// ([`remapNearest`](https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/imgwarp.cpp#L330-L430)).
fn remap_nearest_row<T: Copy>(
    dst: &mut [T],
    src: &Matrix<T>,
    points: impl Iterator<Item = (i32, i32)>,
    border_mode: BorderTypes,
    border_value: &Scalar<T>,
) {
    let cn = src.channels;
    let (cols, rows) = (src.cols as i32, src.rows as i32);
    for (d, (ix, iy)) in dst.chunks_exact_mut(cn).zip(points) {
        let (sx, sy) = if ix >= 0 && ix < cols && iy >= 0 && iy < rows {
            (ix, iy)
        } else if border_mode == BorderTypes::Transparent {
            continue;
        } else {
            (
                border_interpolate(ix, cols, border_mode),
                border_interpolate(iy, rows, border_mode),
            )
        };
        // The upper bounds only matter for an empty source, where replicate gives 0.
        if sx >= 0 && sx < cols && sy >= 0 && sy < rows {
            let i = (sy as usize * src.cols + sx as usize) * cn;
            // For one channel a plain store, not a `memcpy` call per pixel.
            if let [d] = d {
                *d = src.data[i];
            } else {
                d.copy_from_slice(&src.data[i..i + cn]);
            }
        } else {
            for (k, dk) in d.iter_mut().enumerate() {
                *dk = border_value.v[k & 3];
            }
        }
    }
}

/// Runs the linear row kernel of `depth` over the rows of `dst`; `points(r, out)` appends the
/// fixed-point points of row `r`.
fn linear_rows<T, P>(
    name: &str,
    dst: &mut [T],
    row_len: usize,
    src: &Matrix<T>,
    points: P,
    border_mode: BorderTypes,
    border_value: &Scalar<T>,
) -> Result<()>
where
    T: Default + Copy + ToPrimitive + FromPrimitive + Send + Sync + 'static,
    P: Fn(usize, &mut Vec<FixedPoint>) + Sync + Send,
{
    let depth = check_depth::<T>(name, InterpolationFlags::Linear)?;
    // `remap`'s linear_tab:
    // https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/imgwarp.cpp#L1738-L1752
    match depth {
        Depth::U8 => {
            run_linear::<T, FixedU8, P>(dst, row_len, src, points, border_mode, border_value)
        }
        Depth::U16 => run_linear::<T, FloatBlend<CastU16>, P>(
            dst,
            row_len,
            src,
            points,
            border_mode,
            border_value,
        ),
        Depth::I16 => run_linear::<T, FloatBlend<CastI16>, P>(
            dst,
            row_len,
            src,
            points,
            border_mode,
            border_value,
        ),
        Depth::F32 => run_linear::<T, FloatBlend<CastF32>, P>(
            dst,
            row_len,
            src,
            points,
            border_mode,
            border_value,
        ),
        Depth::F64 => {
            run_linear::<T, F64Blend, P>(dst, row_len, src, points, border_mode, border_value)
        }
        // `check_depth` rejects these before any caller gets here.
        Depth::I8 | Depth::I32 => {
            debug_assert!(false, "linear_rows reached for i8/i32");
            return Err(linear_depth_error(name));
        }
    }
    Ok(())
}

fn run_linear<T, B, P>(
    dst: &mut [T],
    row_len: usize,
    src: &Matrix<T>,
    points: P,
    border_mode: BorderTypes,
    border_value: &Scalar<T>,
) where
    T: Copy + Send + Sync,
    B: LinearBlend<T>,
    P: Fn(usize, &mut Vec<FixedPoint>) + Sync + Send,
{
    let n = row_len / src.channels;
    for_each_row(dst, row_len, |r, row| {
        let mut pts = Vec::with_capacity(n);
        points(r, &mut pts);
        remap_linear_row::<T, B>(row, src, &pts, border_mode, border_value);
    });
}

// ---------------------------------------------------------------------------
//  Argument checks
// ---------------------------------------------------------------------------

/// OpenCV's depth of `T`; `Linear` has no `i8` and `i32` entry in `remap`'s `linear_tab`
/// (`CV_Assert(ifunc != 0)`).
fn check_depth<T: 'static>(name: &str, interpolation: InterpolationFlags) -> Result<Depth> {
    let depth = depth_of::<T>().ok_or_else(|| {
        PureCvError::InvalidInput(format!("{name}: u32, i64 and u64 have no OpenCV depth"))
    })?;
    if interpolation == InterpolationFlags::Linear && matches!(depth, Depth::I8 | Depth::I32) {
        return Err(linear_depth_error(name));
    }
    Ok(depth)
}

/// The error for `i8` and `i32` with `Linear`, shared by `check_depth` and `linear_rows`.
fn linear_depth_error(name: &str) -> PureCvError {
    PureCvError::InvalidInput(format!("{name}: INTER_LINEAR does not support i8 and i32"))
}

/// `CV_Assert(... src.cols < SHRT_MAX && src.rows < SHRT_MAX)` in `cv::remap`.
fn check_short_side(name: &str, what: &str, cols: usize, rows: usize) -> Result<()> {
    if cols >= SHRT_MAX || rows >= SHRT_MAX {
        return Err(PureCvError::InvalidInput(format!(
            "{name}: every side of {what} must be below {SHRT_MAX} (got {cols}x{rows})"
        )));
    }
    Ok(())
}

/// Rejects a matrix whose data is shorter than `rows * cols * channels`.
fn check_data_len<T>(name: &str, what: &str, m: &Matrix<T>) -> Result<()> {
    let len = m.rows.saturating_mul(m.cols).saturating_mul(m.channels);
    if m.data.len() < len {
        return Err(PureCvError::InvalidInput(format!(
            "{name}: {what} data is shorter than rows * cols * channels"
        )));
    }
    Ok(())
}

/// `cv::Mat::create`: keeps `dst` if it has this shape, and otherwise replaces it with a new matrix
/// of `T::default()` (OpenCV leaves the new pixels uninitialised). `dst` is unchanged if the new
/// matrix cannot be allocated.
fn create_dst<T: Default + Clone>(
    name: &str,
    dst: &mut Matrix<T>,
    rows: usize,
    cols: usize,
    channels: usize,
) -> Result<()> {
    let too_large =
        || PureCvError::InvalidInput(format!("{name}: a {cols}x{rows} dst cannot be allocated"));
    let len = rows
        .checked_mul(cols)
        .and_then(|n| n.checked_mul(channels))
        .ok_or_else(too_large)?;
    if (dst.rows, dst.cols, dst.channels, dst.data.len()) != (rows, cols, channels, len) {
        // Only a probe: `Matrix::new` can take pages the system has already zeroed. Filling a
        // reserved `Vec` here made no measurable difference at 640x480 and was about 10% slower
        // at 3840x2160 (remap, u8, nearest, one channel, medians of 14 alternating runs).
        let probe = Vec::<T>::new().try_reserve_exact(len);
        probe.map_err(|_| too_large())?;
        *dst = Matrix::new(rows, cols, channels);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
//  remap
// ---------------------------------------------------------------------------

/// The maps of [`remap_with`] and [`remap_into`]: the source point of each dst pixel, absolute, or
/// its offset from the dst position with [`WarpFlags::with_relative_map`].
///
/// The enum is `#[non_exhaustive]`: OpenCV's fixed-point `CV_16SC2` maps (with or without their
/// `CV_16UC1` fractions) and `cv::convertMaps`, which makes them, are not supported yet
/// ([#306](https://github.com/webarkit/purecv/issues/306)).
///
/// The formats are those of `cv::remap`'s assertion
/// ([`imgwarp.cpp` L1911-L1912](https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/imgwarp.cpp#L1911-L1912)).
/// Both give the same output for the same coordinates.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub enum RemapMaps<'a> {
    /// Two single-channel maps of the same size: `x`, then `y` (OpenCV's two `CV_32FC1` maps).
    Planar(&'a Matrix<f32>, &'a Matrix<f32>),
    /// One two-channel map of interleaved `x, y` pairs (OpenCV's `CV_32FC2` map with an empty
    /// second map).
    Interleaved(&'a Matrix<f32>),
}

/// Applies a generic geometrical transformation to an image, as OpenCV's `cv::remap` with
/// planar `CV_32FC1` maps: `dst(x, y) = src(map1(x, y), map2(x, y))`. The output has the size of
/// the maps.
///
/// Same as [`remap_with`] with [`RemapMaps::Planar`] and `WarpFlags::default()`; see there for
/// the arithmetic, the border modes and what is not supported.
///
/// # Arguments
///
/// * `src` - Source image, any channel count.
/// * `map1` - The `x` coordinate of each dst pixel, single-channel `f32`.
/// * `map2` - The `y` coordinate of each dst pixel, single-channel `f32`, the size of `map1`.
/// * `interpolation` - [`InterpolationFlags::Linear`] or [`InterpolationFlags::Nearest`]; the
///   other modes are rejected (see [`InterpolationFlags`]).
/// * `border_mode` - Pixel extrapolation method (e.g., `BorderTypes::Constant`).
///   [`BorderTypes::Transparent`] leaves the pixels whose source point is outside the image
///   at `T::default()` (0), whatever `border_value` is; [`remap_into`] keeps those of a dst you
///   pass.
/// * `border_value` - Value used with a constant border (channel `k` takes `v[k % 4]`).
///
/// # Errors
///
/// As [`remap_with`].
///
/// # Examples
///
/// ```
/// use purecv::core::{Matrix, types::{BorderTypes, Scalar}};
/// use purecv::imgproc::geometric::{remap, InterpolationFlags};
///
/// let src = Matrix::<u8>::from_vec(1, 2, 1, vec![0, 100]);
/// let map1 = Matrix::<f32>::from_vec(1, 1, 1, vec![0.25]);
/// let map2 = Matrix::<f32>::new(1, 1, 1);
///
/// let result = remap(
///     &src,
///     &map1,
///     &map2,
///     InterpolationFlags::Linear,
///     BorderTypes::Constant,
///     Scalar::all(0),
/// )
/// .unwrap();
/// assert_eq!(result.data, vec![25]);
/// ```
pub fn remap<T>(
    src: &Matrix<T>,
    map1: &Matrix<f32>,
    map2: &Matrix<f32>,
    interpolation: InterpolationFlags,
    border_mode: BorderTypes,
    border_value: Scalar<T>,
) -> Result<Matrix<T>>
where
    T: Default + Clone + Copy + ToPrimitive + FromPrimitive + Send + Sync + SimdElement,
{
    remap_with(
        src,
        RemapMaps::Planar(map1, map2),
        interpolation,
        WarpFlags::default(),
        border_mode,
        border_value,
    )
}

/// Applies a generic geometrical transformation to an image, as OpenCV's
/// `cv::remap(src, dst, map1, map2, interpolation | flags, borderMode, borderValue)`
/// ([`remap` L1718-L1920](https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/imgwarp.cpp#L1718-L1920)):
/// `dst(x, y) = src(map_x(x, y), map_y(x, y))`, with the coordinates in two single-channel maps or
/// in one two-channel map ([`RemapMaps`]). The output has the size of the maps.
///
/// With `flags.relative_map()` (`WARP_RELATIVE_MAP`) the maps are offsets from the dst position:
/// `dst(x, y) = src(x + map_x(x, y), y + map_y(x, y))`. As in OpenCV
/// ([L354-L361](https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/imgwarp.cpp#L354-L361),
/// [L708-L713](https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/imgwarp.cpp#L708-L713)),
/// the map value is rounded and clamped to 16 bits on its own, and the integer position is added
/// afterwards, without a second clamp. `Linear` gives the pixels of the absolute map
/// `x + map_x` as long as that sum is exact, and it and `map_x` are in the 16-bit range;
/// `Nearest` differs from it where a coordinate is halfway between two pixels, because an offset
/// of 0.5 rounds to 0 in every column, while `x + 0.5` rounds to the even neighbour.
///
/// `Linear` follows OpenCV's fixed-point path: each map coordinate is quantised to 1/32 pixel
/// (`cvRound(x * 32)`), `u8` blends with 15-bit fixed-point weights and rounds with
/// `(v + (1 << 14)) >> 15`, `u16` and `i16` blend in `f32` and round half to even, `f32` blends
/// in `f32` and `f64` in `f64`; float outputs are not rounded. `Nearest` rounds the map
/// coordinates half to even (`cvRound`) and clamps them to 16 bits. A coordinate that does not
/// fit an `i32` (NaN, an infinity, 1e10) counts as far before the first pixel, whatever its
/// sign, as in OpenCV on x86.
///
/// OpenCV's fixed-point `CV_16SC2` maps (with or without their `CV_16UC1` fractions) and
/// `cv::convertMaps`, which makes them, are not supported yet
/// ([#306](https://github.com/webarkit/purecv/issues/306)).
///
/// `flags.inverse_map()` is an error, as in OpenCV: `cv::remap` leaves `WARP_INVERSE_MAP` in the
/// interpolation and stops at "Unknown interpolation method"
/// ([L1896](https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/imgwarp.cpp#L1896)).
///
/// # Border modes
///
/// Constant, replicate, reflect, reflect-101 and wrap behave as in OpenCV.
/// [`BorderTypes::Transparent`] leaves a dst pixel untouched when its source point is outside
/// the image (for `Linear`, outside `[0, w-1] x [0, h-1]`; a point on the last row or column is
/// blended from the taps it has with renormalised weights, as OpenCV does). Here the output is a
/// new matrix, so an untouched pixel is `T::default()` (0), whatever `border_value` is;
/// [`remap_into`] keeps the pixels of a dst you pass.
///
/// # Arguments
///
/// * `src` - Source image, any channel count.
/// * `maps` - The source coordinates of each dst pixel.
/// * `interpolation` - [`InterpolationFlags::Linear`] or [`InterpolationFlags::Nearest`]; the
///   other modes are rejected (see [`InterpolationFlags`]).
/// * `flags` - [`WarpFlags::default`], or with `WARP_RELATIVE_MAP`; `WARP_INVERSE_MAP` is
///   rejected.
/// * `border_mode` - Pixel extrapolation method (e.g., `BorderTypes::Constant`).
/// * `border_value` - Value used with a constant border (channel `k` takes `v[k % 4]`).
///
/// # Errors
///
/// Returns [`PureCvError::InvalidInput`] if:
/// * the two maps of [`RemapMaps::Planar`] differ in size or are not single-channel, the map of
///   [`RemapMaps::Interleaved`] is not two-channel, or the maps are empty;
/// * a side of `src` or of the maps is `32767` or more (OpenCV's `SHRT_MAX` limit);
/// * the data of `src` or of a map is shorter than `rows * cols * channels`;
/// * `T` is `u32`, `i64` or `u64` (no OpenCV depth);
/// * `interpolation` is `Linear` and `T` is `i8` or `i32` (OpenCV has no such kernel), or
///   `src` is empty;
/// * `interpolation` is a mode other than `Linear` and `Nearest` (see [`InterpolationFlags`]);
/// * `flags.inverse_map()` is set.
///
/// # Examples
///
/// ```
/// use purecv::core::{Matrix, types::{BorderTypes, Scalar}};
/// use purecv::imgproc::{remap_with, InterpolationFlags, RemapMaps, WarpFlags};
///
/// let src = Matrix::<u8>::from_vec(1, 2, 1, vec![0, 100]);
/// // One (x, y) pair per dst pixel.
/// let map = Matrix::<f32>::from_vec(1, 2, 2, vec![1.0, 0.0, 0.25, 0.0]);
///
/// let result = remap_with(
///     &src,
///     RemapMaps::Interleaved(&map),
///     InterpolationFlags::Linear,
///     WarpFlags::default(),
///     BorderTypes::Replicate,
///     Scalar::all(0),
/// )
/// .unwrap();
/// assert_eq!(result.data, vec![100, 25]);
///
/// // WARP_RELATIVE_MAP: offsets from the dst position, here one pixel to the right.
/// let right = Matrix::<f32>::from_vec(1, 2, 2, vec![1.0, 0.0, 1.0, 0.0]);
/// let shifted = remap_with(
///     &src,
///     RemapMaps::Interleaved(&right),
///     InterpolationFlags::Nearest,
///     WarpFlags::default().with_relative_map(true),
///     BorderTypes::Constant,
///     Scalar::all(7),
/// )
/// .unwrap();
/// assert_eq!(shifted.data, vec![100, 7]);
/// ```
pub fn remap_with<T>(
    src: &Matrix<T>,
    maps: RemapMaps<'_>,
    interpolation: InterpolationFlags,
    flags: WarpFlags,
    border_mode: BorderTypes,
    border_value: Scalar<T>,
) -> Result<Matrix<T>>
where
    T: Default + Clone + Copy + ToPrimitive + FromPrimitive + Send + Sync + SimdElement,
{
    let (rows, cols) = check_remap_args(src, maps, interpolation, flags)?;
    let mut dst = Matrix::<T>::new(0, 0, src.channels);
    create_dst("remap", &mut dst, rows, cols, src.channels)?;
    remap_core(
        src,
        &mut dst,
        maps,
        interpolation,
        flags.relative_map(),
        border_mode,
        &border_value,
    )?;
    Ok(dst)
}

/// [`remap_with`] into an existing matrix, as `cv::remap` with a `dst` that is already allocated.
///
/// If `dst` has the size of the maps and the channels of `src`, it is written in place, without
/// allocating a new matrix, and [`BorderTypes::Transparent`] keeps the pixels whose source point is
/// outside the image. Every other border mode overwrites the whole `dst`.
///
/// Otherwise (another size or channel count, or data whose length is not
/// `rows * cols * channels`) `*dst` is replaced by a new matrix, as OpenCV's `create` does
/// ([L1799](https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/imgwarp.cpp#L1799)),
/// and the result is that of [`remap_with`]. The pixels a transparent border skips are then
/// `T::default()` (0), where OpenCV leaves them uninitialised.
///
/// # Errors
///
/// As [`remap_with`] (also for an `interpolation` other than `Linear` and `Nearest`), and
/// [`PureCvError::InvalidInput`] if a new `dst` cannot be allocated. `dst`
/// is unchanged after an error.
///
/// # Examples
///
/// ```
/// use purecv::core::{Matrix, types::{BorderTypes, Scalar}};
/// use purecv::imgproc::{remap_into, InterpolationFlags, RemapMaps, WarpFlags};
///
/// let src = Matrix::<u8>::from_vec(1, 2, 1, vec![10, 20]);
/// let map_x = Matrix::<f32>::from_vec(1, 3, 1, vec![1.0, 0.0, 5.0]);
/// let map_y = Matrix::<f32>::new(1, 3, 1);
///
/// // The last point is outside the source: its pixel keeps the 3.
/// let mut dst = Matrix::<u8>::from_vec(1, 3, 1, vec![1, 2, 3]);
/// remap_into(
///     &src,
///     &mut dst,
///     RemapMaps::Planar(&map_x, &map_y),
///     InterpolationFlags::Nearest,
///     WarpFlags::default(),
///     BorderTypes::Transparent,
///     Scalar::all(0),
/// )
/// .unwrap();
/// assert_eq!(dst.data, vec![20, 10, 3]);
/// ```
pub fn remap_into<T>(
    src: &Matrix<T>,
    dst: &mut Matrix<T>,
    maps: RemapMaps<'_>,
    interpolation: InterpolationFlags,
    flags: WarpFlags,
    border_mode: BorderTypes,
    border_value: Scalar<T>,
) -> Result<()>
where
    T: Default + Clone + Copy + ToPrimitive + FromPrimitive + Send + Sync + SimdElement,
{
    let (rows, cols) = check_remap_args(src, maps, interpolation, flags)?;
    create_dst("remap", dst, rows, cols, src.channels)?;
    remap_core(
        src,
        dst,
        maps,
        interpolation,
        flags.relative_map(),
        border_mode,
        &border_value,
    )
}

/// Every check of [`remap_with`] and [`remap_into`]; returns the dst size, `(rows, cols)`.
fn check_remap_args<T: 'static>(
    src: &Matrix<T>,
    maps: RemapMaps<'_>,
    interpolation: InterpolationFlags,
    flags: WarpFlags,
) -> Result<(usize, usize)> {
    let invalid = |what: &str| Err(PureCvError::InvalidInput(what.to_string()));
    check_remap_interpolation("remap", interpolation)?;
    check_depth::<T>("remap", interpolation)?;
    // https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/imgwarp.cpp#L1896
    if flags.inverse_map() {
        return invalid("remap: WARP_INVERSE_MAP is not a remap flag");
    }
    let (rows, cols) = match maps {
        RemapMaps::Planar(map1, map2) => {
            if map1.rows != map2.rows || map1.cols != map2.cols {
                return invalid("map1 and map2 must have the same dimensions");
            }
            if map1.channels != 1 || map2.channels != 1 {
                return invalid("map1 and map2 must be single-channel matrices");
            }
            (map1.rows, map1.cols)
        }
        RemapMaps::Interleaved(map) => {
            if map.channels != 2 {
                return invalid("remap: an interleaved map must have two channels");
            }
            (map.rows, map.cols)
        }
    };
    if rows == 0 || cols == 0 {
        return invalid("remap: the maps must not be empty");
    }
    check_short_side("remap", "the source", src.cols, src.rows)?;
    check_short_side("remap", "the maps", cols, rows)?;
    check_data_len("remap", "the source", src)?;
    match maps {
        RemapMaps::Planar(map1, map2) => {
            check_data_len("remap", "the first map", map1)?;
            check_data_len("remap", "the second map", map2)?;
        }
        RemapMaps::Interleaved(map) => check_data_len("remap", "the map", map)?,
    }
    // A source without channels has nothing to interpolate: its output is empty.
    let empty_src = (src.rows == 0 || src.cols == 0) && src.channels != 0;
    if interpolation == InterpolationFlags::Linear && empty_src {
        return invalid("remap: INTER_LINEAR needs a non-empty source");
    }
    Ok((rows, cols))
}

/// Remaps `src` into `dst`, which has the size of the maps and the channels of `src`. With
/// `relative`, the maps are offsets from the dst position. The arguments have passed
/// [`check_remap_args`].
fn remap_core<T>(
    src: &Matrix<T>,
    dst: &mut Matrix<T>,
    maps: RemapMaps<'_>,
    interpolation: InterpolationFlags,
    relative: bool,
    border_mode: BorderTypes,
    border_value: &Scalar<T>,
) -> Result<()>
where
    T: Default + Copy + ToPrimitive + FromPrimitive + Send + Sync + 'static,
{
    let cols = dst.cols;
    match maps {
        RemapMaps::Planar(map1, map2) => {
            let coords = |r: usize| {
                let row = r * cols..(r + 1) * cols;
                let ys = map2.data[row.clone()].iter();
                map1.data[row].iter().zip(ys).map(|(&x, &y)| (x, y))
            };
            remap_coords(
                src,
                dst,
                coords,
                interpolation,
                relative,
                border_mode,
                border_value,
            )
        }
        RemapMaps::Interleaved(map) => {
            let coords = |r: usize| {
                let (row, _) = map.data[r * cols * 2..(r + 1) * cols * 2].as_chunks::<2>();
                row.iter().map(|&[x, y]| (x, y))
            };
            remap_coords(
                src,
                dst,
                coords,
                interpolation,
                relative,
                border_mode,
                border_value,
            )
        }
    }
}

/// [`remap_core`] for one map format: `coords(r)` yields the `(x, y)` map entries of row `r`.
///
/// A relative map adds the position in the whole dst to the point that is already rounded and
/// saturated to 16 bits
/// ([`remapNearest` L354-L361](https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/imgwarp.cpp#L354-L361),
/// [`remapBilinear` L708-L713](https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/imgwarp.cpp#L708-L713)).
/// The sum stays below 2^16: [`check_remap_args`] limits both sides of dst to 16 bits.
fn remap_coords<T, I, P>(
    src: &Matrix<T>,
    dst: &mut Matrix<T>,
    coords: P,
    interpolation: InterpolationFlags,
    relative: bool,
    border_mode: BorderTypes,
    border_value: &Scalar<T>,
) -> Result<()>
where
    T: Default + Copy + ToPrimitive + FromPrimitive + Send + Sync + 'static,
    I: Iterator<Item = (f32, f32)>,
    P: Fn(usize) -> I + Sync + Send,
{
    let row_len = dst.cols * dst.channels;
    if row_len == 0 {
        return Ok(());
    }
    match interpolation {
        InterpolationFlags::Linear => {
            let points = |r: usize, out: &mut Vec<FixedPoint>| {
                out.extend(coords(r).map(|(x, y)| linear_map_point(x, y)));
                if relative {
                    for (x, p) in (0..).zip(out.iter_mut()) {
                        p.sx += x;
                        p.sy += r as i32;
                    }
                }
            };
            linear_rows(
                "remap",
                &mut dst.data,
                row_len,
                src,
                points,
                border_mode,
                border_value,
            )?;
        }
        _ => {
            for_each_row(&mut dst.data, row_len, |r, row| {
                let points = coords(r).map(|(x, y)| nearest_map_point(x, y));
                if relative {
                    let points = (0..)
                        .zip(points)
                        .map(|(x, (sx, sy))| (sx + x, sy + r as i32));
                    remap_nearest_row(row, src, points, border_mode, border_value);
                } else {
                    remap_nearest_row(row, src, points, border_mode, border_value);
                }
            });
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
//  warp_perspective
// ---------------------------------------------------------------------------

/// Flags of [`warp_perspective_with`] and [`remap_with`], and of their `_into` forms, besides the
/// interpolation (OpenCV packs both into one `int`).
///
/// `WARP_INVERSE_MAP` applies to [`warp_perspective_with`] only; [`remap_with`] rejects it.
/// `WARP_RELATIVE_MAP` applies to [`remap_with`] only; [`warp_perspective_with`] ignores it. Both
/// as in OpenCV.
///
/// There is no member for `WARP_FILL_OUTLIERS`, because neither function acts on it in OpenCV:
/// `cv::warpPerspective` masks it out
/// ([`imgwarp.cpp` L3396](https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/imgwarp.cpp#L3396))
/// and `cv::remap` rejects it as an unknown interpolation
/// ([L1896](https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/imgwarp.cpp#L1896)).
/// Only the C API
/// ([L3643-L3668](https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/imgwarp.cpp#L3643-L3668))
/// and `cv::warpPolar`
/// ([L3792](https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/imgwarp.cpp#L3792),
/// [L3845](https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/imgwarp.cpp#L3845))
/// read it, to choose between a constant border (set) and a transparent one (not set): pass
/// [`BorderTypes::Constant`] or [`BorderTypes::Transparent`] instead.
///
/// The struct is `#[non_exhaustive]`; build it from [`WarpFlags::default`] (no flag set):
///
/// ```
/// use purecv::imgproc::WarpFlags;
///
/// let flags = WarpFlags::default().with_inverse_map(true);
/// assert!(flags.inverse_map());
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct WarpFlags {
    inverse_map: bool,
    relative_map: bool,
}

impl WarpFlags {
    /// Sets `WARP_INVERSE_MAP`: the matrix is the inverse transformation (dst -> src) and is
    /// used as it is instead of being inverted.
    pub const fn with_inverse_map(mut self, inverse_map: bool) -> Self {
        self.inverse_map = inverse_map;
        self
    }

    /// Whether `WARP_INVERSE_MAP` is set.
    pub const fn inverse_map(&self) -> bool {
        self.inverse_map
    }

    /// Sets `WARP_RELATIVE_MAP`: the maps of [`remap_with`] are offsets from the dst position,
    /// `dst(x, y) = src(x + map_x(x, y), y + map_y(x, y))`. [`warp_perspective_with`] ignores it.
    pub const fn with_relative_map(mut self, relative_map: bool) -> Self {
        self.relative_map = relative_map;
        self
    }

    /// Whether `WARP_RELATIVE_MAP` is set.
    pub const fn relative_map(&self) -> bool {
        self.relative_map
    }
}

/// Applies a perspective transformation to an image.
///
/// Same as [`warp_perspective_with`] with `WarpFlags::default()`: `m` is the src -> dst
/// transformation and is inverted first.
///
/// # Arguments
///
/// * `src` - Source image.
/// * `m` - 3x3 perspective transformation matrix (`f64`).
/// * `dsize` - Size of the destination image; the size of `src` if a side is zero or negative.
/// * `flags` - [`InterpolationFlags::Linear`] or [`InterpolationFlags::Nearest`]; the other
///   modes are rejected (see [`InterpolationFlags`]).
/// * `border_mode` - Pixel extrapolation method (e.g., `BorderTypes::Constant`).
///   [`BorderTypes::Transparent`] leaves the pixels whose source point is outside the image
///   at `T::default()` (0), whatever `border_value` is; [`warp_perspective_into`] keeps those of
///   a dst you pass.
/// * `border_value` - Value used in case of a constant border.
///
/// # Errors
///
/// As [`warp_perspective_with`].
///
/// # Examples
///
/// ```
/// use purecv::core::{Matrix, types::{BorderTypes, Scalar, Size2i}};
/// use purecv::imgproc::geometric::{warp_perspective, InterpolationFlags};
///
/// let src = Matrix::<u8>::new(10, 10, 1);
/// let mut m = Matrix::<f64>::new(3, 3, 1);
/// // Set identity matrix for example
/// m.data[0] = 1.0; m.data[4] = 1.0; m.data[8] = 1.0;
///
/// let result = warp_perspective(
///     &src,
///     &m,
///     Size2i::new(10, 10),
///     InterpolationFlags::Linear,
///     BorderTypes::Constant,
///     Scalar::all(0)
/// ).unwrap();
/// ```
pub fn warp_perspective<T>(
    src: &Matrix<T>,
    m: &Matrix<f64>,
    dsize: Size2i,
    flags: InterpolationFlags,
    border_mode: BorderTypes,
    border_value: Scalar<T>,
) -> Result<Matrix<T>>
where
    T: Default + Clone + Copy + ToPrimitive + FromPrimitive + Send + Sync + SimdElement,
{
    warp_perspective_with(
        src,
        m,
        dsize,
        flags,
        WarpFlags::default(),
        border_mode,
        border_value,
    )
}

/// Applies a perspective transformation to an image, as OpenCV's
/// `cv::warpPerspective(src, dst, M, dsize, interpolation | flags, borderMode, borderValue)`
/// ([`warpPerspective` L3371-L3467](https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/imgwarp.cpp#L3371-L3467)).
///
/// `dst(x, y) = src((M'00 x + M'01 y + M'02) / W, (M'10 x + M'11 y + M'12) / W)` with
/// `W = M'20 x + M'21 y + M'22`, where `M'` is `m` inverted, or `m` itself when
/// `flags.inverse_map()` is set (`WARP_INVERSE_MAP`). `m` is inverted as OpenCV does for a 3x3
/// matrix (cofactors over the determinant); a singular `m` inverts to all zeros, so every
/// point maps to (0, 0).
///
/// `Linear` computes the source coordinates in fixed point as OpenCV
/// (`saturate_cast<int>(x * 32 / W)`, a point with `W = 0` maps to (0, 0)) and blends like
/// [`remap`]: `u8` with 15-bit fixed-point weights, `u16` and `i16` in `f32` rounded half to
/// even, `f32` in `f32` and `f64` in `f64`, unrounded. `Nearest` computes `x * (1 / W)` in `f64`
/// and rounds it half to even, as OpenCV; here too a point with `W = 0` maps to (0, 0), and any
/// other `W` is divided by, however small.
///
/// [`BorderTypes::Transparent`] leaves a dst pixel untouched when its source point is outside
/// the image (for `Linear`, outside `[0, w-1] x [0, h-1]`; a point on the last row or column is
/// blended from the pixels it has, as in [`remap`]). Here the output is a new matrix, so an
/// untouched pixel is `T::default()` (0), whatever `border_value` is; [`warp_perspective_into`]
/// keeps the pixels of a dst you pass.
///
/// A `dsize` with a zero or a negative side is empty, and the output then takes the size of
/// `src`, as in OpenCV
/// ([L3388](https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/imgwarp.cpp#L3388),
/// [`Size_::empty`](https://github.com/opencv/opencv/blob/4.10.0/modules/core/include/opencv2/core/types.hpp#L1717-L1721)).
///
/// Of the [`WarpFlags`] only `WARP_INVERSE_MAP` has an effect: OpenCV's `warpPerspective` masks
/// out `WARP_RELATIVE_MAP` and `WARP_FILL_OUTLIERS`
/// ([L3396](https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/imgwarp.cpp#L3396)),
/// so `flags.relative_map()` is ignored here too.
///
/// # Errors
///
/// Returns [`PureCvError::InvalidDimensions`] if `m` is not a 3x3 single-channel matrix, and
/// [`PureCvError::InvalidInput`] if:
/// * `src` is empty, a side of it is `32767` or more (OpenCV's `SHRT_MAX` limit), or its data is
///   shorter than `rows * cols * channels`;
/// * `T` is `u32`, `i64` or `u64` (no OpenCV depth);
/// * `interpolation` is `Linear` and `T` is `i8` or `i32` (OpenCV has no such kernel);
/// * `interpolation` is a mode other than `Linear` and `Nearest` (see [`InterpolationFlags`]);
/// * an output of `dsize` cannot be allocated.
///
/// # Examples
///
/// ```
/// use purecv::core::{Matrix, types::{BorderTypes, Scalar, Size2i}};
/// use purecv::imgproc::{warp_perspective_with, InterpolationFlags, WarpFlags};
///
/// let src = Matrix::<u8>::from_vec(1, 3, 1, vec![10, 20, 30]);
/// // dst -> src: dst(x, y) = src(x + 1, y).
/// let shift = Matrix::from_vec(3, 3, 1, vec![1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
/// let dst = warp_perspective_with(
///     &src,
///     &shift,
///     Size2i::new(3, 1),
///     InterpolationFlags::Linear,
///     WarpFlags::default().with_inverse_map(true),
///     BorderTypes::Constant,
///     Scalar::all(0),
/// )
/// .unwrap();
/// assert_eq!(dst.data, vec![20, 30, 0]);
/// ```
pub fn warp_perspective_with<T>(
    src: &Matrix<T>,
    m: &Matrix<f64>,
    dsize: Size2i,
    interpolation: InterpolationFlags,
    flags: WarpFlags,
    border_mode: BorderTypes,
    border_value: Scalar<T>,
) -> Result<Matrix<T>>
where
    T: Default + Clone + Copy + ToPrimitive + FromPrimitive + Send + Sync + SimdElement,
{
    check_warp_args(src, m, interpolation)?;
    // `dsize.empty() ? src.size() : dsize`
    // https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/imgwarp.cpp#L3388
    let (width, height) = if dsize.width <= 0 || dsize.height <= 0 {
        (src.cols, src.rows)
    } else {
        (dsize.width as usize, dsize.height as usize)
    };
    let mut dst = Matrix::<T>::new(0, 0, src.channels);
    create_dst("warp_perspective", &mut dst, height, width, src.channels)?;
    warp_core(
        src,
        &mut dst,
        m,
        interpolation,
        flags.inverse_map(),
        border_mode,
        &border_value,
    )?;
    Ok(dst)
}

/// [`warp_perspective_with`] into an existing matrix, as `cv::warpPerspective` with a `dst` that is
/// already allocated and `dsize = dst.size()`.
///
/// The output has the size of `dst`; if `dst` is empty (a side is 0) it takes the size of `src`, as
/// with an empty `dsize`
/// ([L3388](https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/imgwarp.cpp#L3388)).
///
/// If `dst` has the channels of `src`, it is written in place, without a new matrix, and
/// [`BorderTypes::Transparent`] keeps the pixels whose source point is outside the image, so
/// several images can be warped into one. Every other border mode overwrites the whole `dst`.
///
/// Otherwise (an empty `dst`, another channel count, or data whose length is not
/// `rows * cols * channels`) `*dst` is replaced by a new matrix, as OpenCV's `create` does on the
/// same line, and the result is that of [`warp_perspective_with`]. The pixels a transparent border
/// skips are then `T::default()` (0), where OpenCV leaves them uninitialised.
///
/// # Errors
///
/// As [`warp_perspective_with`] (also for an `interpolation` other than `Linear` and `Nearest`),
/// and [`PureCvError::InvalidInput`] if a new `dst` cannot be
/// allocated. `dst` is unchanged after an error.
///
/// # Examples
///
/// ```
/// use purecv::core::{Matrix, types::{BorderTypes, Scalar}};
/// use purecv::imgproc::{warp_perspective_into, InterpolationFlags, WarpFlags};
///
/// let src = Matrix::<u8>::from_vec(1, 2, 1, vec![10, 20]);
/// // src -> dst: one pixel to the right.
/// let shift = Matrix::from_vec(3, 3, 1, vec![1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
///
/// let mut dst = Matrix::<u8>::from_vec(1, 4, 1, vec![1, 2, 3, 4]);
/// warp_perspective_into(
///     &src,
///     &mut dst,
///     &shift,
///     InterpolationFlags::Nearest,
///     WarpFlags::default(),
///     BorderTypes::Transparent,
///     Scalar::all(0),
/// )
/// .unwrap();
/// assert_eq!(dst.data, vec![1, 10, 20, 4]);
/// ```
pub fn warp_perspective_into<T>(
    src: &Matrix<T>,
    dst: &mut Matrix<T>,
    m: &Matrix<f64>,
    interpolation: InterpolationFlags,
    flags: WarpFlags,
    border_mode: BorderTypes,
    border_value: Scalar<T>,
) -> Result<()>
where
    T: Default + Clone + Copy + ToPrimitive + FromPrimitive + Send + Sync + SimdElement,
{
    check_warp_args(src, m, interpolation)?;
    let (rows, cols) = if dst.rows == 0 || dst.cols == 0 {
        (src.rows, src.cols)
    } else {
        (dst.rows, dst.cols)
    };
    create_dst("warp_perspective", dst, rows, cols, src.channels)?;
    warp_core(
        src,
        dst,
        m,
        interpolation,
        flags.inverse_map(),
        border_mode,
        &border_value,
    )
}

/// Every check of [`warp_perspective_with`] and [`warp_perspective_into`].
fn check_warp_args<T: 'static>(
    src: &Matrix<T>,
    m: &Matrix<f64>,
    interpolation: InterpolationFlags,
) -> Result<()> {
    check_remap_interpolation("warp_perspective", interpolation)?;
    check_depth::<T>("warp_perspective", interpolation)?;
    if m.rows != 3 || m.cols != 3 || m.channels != 1 || m.data.len() != 9 {
        return Err(PureCvError::InvalidDimensions(
            "Homography matrix must be 3x3 single-channel".to_string(),
        ));
    }
    if src.rows == 0 || src.cols == 0 {
        return Err(PureCvError::InvalidInput(
            "warp_perspective: the source must not be empty".to_string(),
        ));
    }
    check_short_side("warp_perspective", "the source", src.cols, src.rows)?;
    check_data_len("warp_perspective", "the source", src)
}

/// Warps `src` into `dst`, which has the channels of `src`; `m` is the dst -> src transformation if
/// `inverse_map` is set. The arguments have passed [`check_warp_args`].
fn warp_core<T>(
    src: &Matrix<T>,
    dst: &mut Matrix<T>,
    m: &Matrix<f64>,
    interpolation: InterpolationFlags,
    inverse_map: bool,
    border_mode: BorderTypes,
    border_value: &Scalar<T>,
) -> Result<()>
where
    T: Default + Copy + ToPrimitive + FromPrimitive + Send + Sync + 'static,
{
    let (width, height) = (dst.cols, dst.rows);
    let row_len = width * dst.channels;
    if row_len == 0 || height == 0 {
        return Ok(());
    }

    let mut m0 = [0.0f64; 9];
    m0.copy_from_slice(&m.data);
    // https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/imgwarp.cpp#L3462-L3463
    let mi = if inverse_map { m0 } else { invert_3x3(&m0) };

    let bw0 = warp_block_width(width, height);
    match interpolation {
        InterpolationFlags::Linear => {
            let points =
                |r: usize, out: &mut Vec<FixedPoint>| warp_row_points(&mi, r, width, bw0, out);
            linear_rows(
                "warp_perspective",
                &mut dst.data,
                row_len,
                src,
                points,
                border_mode,
                border_value,
            )?;
        }
        _ => {
            for_each_row(&mut dst.data, row_len, |r, row| {
                let points = nearest_warp_points(&mi, r, width, bw0);
                remap_nearest_row(row, src, points.into_iter(), border_mode, border_value);
            });
        }
    }
    Ok(())
}

/// The source pixels of dst row `y` for `Nearest`, as `WarpPerspectiveInvoker`
/// ([`imgwarp.cpp` L3220-L3245](https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/imgwarp.cpp#L3220-L3245)):
/// the coordinates stay in `f64` until they are rounded, with the blocks of [`warp_row_points`],
/// `W = W ? 1 / W : 0` and `saturate_cast<short>(saturate_cast<int>((X0 + M0 * x1) * W))`, so a
/// point with `W = 0` maps to (0, 0).
fn nearest_warp_points(m: &[f64; 9], y: usize, width: usize, bw0: usize) -> Vec<(i32, i32)> {
    let yf = y as f64;
    let mut out = Vec::with_capacity(width);
    for xb in (0..width).step_by(bw0) {
        let xf = xb as f64;
        let x0 = m[0] * xf + m[1] * yf + m[2];
        let y0 = m[3] * xf + m[4] * yf + m[5];
        let w0 = m[6] * xf + m[7] * yf + m[8];
        out.extend((0..bw0.min(width - xb)).map(|x1| {
            let x1f = x1 as f64;
            let w = w0 + m[6] * x1f;
            let w = if w != 0.0 { 1.0 / w } else { 0.0 };
            (
                saturate_short(cv_round_f64_clamped((x0 + m[0] * x1f) * w)),
                saturate_short(cv_round_f64_clamped((y0 + m[3] * x1f) * w)),
            )
        }));
    }
    out
}
