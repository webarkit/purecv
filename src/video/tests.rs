/*
 *  tests.rs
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

#[cfg(test)]
mod video_tests {
    use crate::core::types::{BorderTypes, Point2f, Size2i, TermCriteria, TermType};
    use crate::core::{Matrix, PureCvError};
    use crate::imgproc::derivatives::scharr;
    use crate::video::optical_flow::{
        build_optical_flow_pyramid, calc_optical_flow_pyramid_lk,
        calc_optical_flow_pyramid_lk_with_pyramids, lk_derivatives, lk_iterate,
        normalize_lk_criteria, reflect101_index, LkBounds, LkPatch, OpticalFlowPyramid, FLT_SCALE,
        LK_DET_EPSILON, OPTFLOW_LK_GET_MIN_EIGENVALS, OPTFLOW_USE_INITIAL_FLOW,
    };

    // ------------------------------------------------------------------
    // build_optical_flow_pyramid tests
    // ------------------------------------------------------------------

    #[test]
    fn test_build_pyramid_level_count() {
        let img = Matrix::<u8>::new(64, 64, 1);
        let pyr = build_optical_flow_pyramid(
            &img,
            Size2i::new(5, 5),
            3,
            false,
            BorderTypes::Reflect101,
            BorderTypes::Constant,
        )
        .unwrap();
        // 4 levels: 64×64, 32×32, 16×16, 8×8
        assert_eq!(pyr.levels.len(), 4);
        assert!(pyr.dx.is_empty());
        assert!(pyr.dy.is_empty());
    }

    #[test]
    fn test_build_pyramid_sizes() {
        let img = Matrix::<u8>::new(64, 64, 1);
        let pyr = build_optical_flow_pyramid(
            &img,
            Size2i::new(5, 5),
            3,
            false,
            BorderTypes::Reflect101,
            BorderTypes::Constant,
        )
        .unwrap();
        assert_eq!(pyr.levels[0].rows, 64);
        assert_eq!(pyr.levels[0].cols, 64);
        assert_eq!(pyr.levels[1].rows, 32);
        assert_eq!(pyr.levels[2].rows, 16);
        assert_eq!(pyr.levels[3].rows, 8);
    }

    // miri: ~45s under interpretation. Post-#130 this exercises the Scharr
    // `unsafe` fast path (build_optical_flow_pyramid switched from Sobel to
    // Scharr), still covered by imgproc::tests::test_scharr (f32/ksize -1,
    // ~0.8s under Miri), so no UB coverage is lost here. See
    // .agents/MIRI_PLAN.md §4.
    #[cfg_attr(miri, ignore)]
    #[test]
    fn test_build_pyramid_with_derivatives() {
        let img = Matrix::<u8>::new(64, 64, 1);
        let pyr = build_optical_flow_pyramid(
            &img,
            Size2i::new(5, 5),
            2,
            true,
            BorderTypes::Reflect101,
            BorderTypes::Reflect101,
        )
        .unwrap();
        assert_eq!(pyr.levels.len(), 3); // levels 0, 1, 2
        assert_eq!(pyr.dx.len(), 3);
        assert_eq!(pyr.dy.len(), 3);
        // Derivatives must have the same size as their corresponding level.
        for l in 0..3 {
            assert_eq!(pyr.dx[l].rows, pyr.levels[l].rows);
            assert_eq!(pyr.dx[l].cols, pyr.levels[l].cols);
        }
    }

    // Not Miri-ignored: measured at ~0.8s under Miri (std,simd), well under
    // the >30s exclusion threshold in .agents/MIRI_PLAN.md §4, despite
    // exercising the same unsafe Scharr fast path as
    // test_build_pyramid_with_derivatives.
    #[test]
    fn test_build_pyramid_derivatives_use_scharr() {
        // 5x5 linear ramp v(x, y) = 2*x + y. For a linear ramp the 3x3
        // derivative response at any interior pixel has an exact closed
        // form: Ix = 2*a*sum(ky), Iy = 2*b*sum(ky), where sum(ky) is 4 for
        // Sobel's [1,2,1] smoothing kernel or 16 for Scharr's [3,10,3].
        // purecv#130: this must be 16 (Scharr), not 4 (Sobel).
        let a = 2.0f32;
        let b = 1.0f32;
        let mut data = vec![0u8; 5 * 5];
        for y in 0..5usize {
            for x in 0..5usize {
                data[y * 5 + x] = (a * x as f32 + b * y as f32) as u8;
            }
        }
        let img = Matrix::<u8>::from_vec(5, 5, 1, data);

        let pyr = build_optical_flow_pyramid(
            &img,
            Size2i::new(3, 3),
            0, // single level: pure derivative check, no pyr_down involved
            true,
            BorderTypes::Reflect101,
            BorderTypes::Reflect101,
        )
        .unwrap();

        // Center pixel (2, 2): full 3x3 neighborhood inside the image, so
        // border interpolation never kicks in and the closed form is exact.
        let idx = 2 * 5 + 2;
        let expected_ix = 32.0 * a; // Scharr: 2*a*16
        let expected_iy = 32.0 * b;

        assert!(
            (pyr.dx[0].data[idx] - expected_ix).abs() < 1e-4,
            "expected Ix = {expected_ix} (Scharr), got {}; build_optical_flow_pyramid \
             must use Scharr, not Sobel, derivatives",
            pyr.dx[0].data[idx]
        );
        assert!(
            (pyr.dy[0].data[idx] - expected_iy).abs() < 1e-4,
            "expected Iy = {expected_iy} (Scharr), got {}",
            pyr.dy[0].data[idx]
        );
    }

    #[test]
    fn test_build_pyramid_rejects_multi_channel() {
        let img = Matrix::<u8>::new(64, 64, 3);
        let result = build_optical_flow_pyramid(
            &img,
            Size2i::new(21, 21),
            3,
            false,
            BorderTypes::Reflect101,
            BorderTypes::Constant,
        );
        assert!(result.is_err());
    }

    #[test]
    fn test_build_pyramid_stops_early_when_too_small() {
        // With win_size=33, the 16×16 level is smaller than the window, so the
        // pyramid should stop before reaching max_level=4.
        let img = Matrix::<u8>::new(64, 64, 1);
        let pyr = build_optical_flow_pyramid(
            &img,
            Size2i::new(33, 33),
            4,
            false,
            BorderTypes::Reflect101,
            BorderTypes::Constant,
        )
        .unwrap();
        // Level 0 = 64×64 (≥33 — OK)
        // Level 1 = 32×32 (≥33? No — stop after this level actually)
        // In practice the guard checks *before* downsampling from the current level,
        // so level 1 = 32×32 should not be added.
        assert!(pyr.levels.len() <= 4);
    }

    // ------------------------------------------------------------------
    // calc_optical_flow_pyramid_lk tests
    // ------------------------------------------------------------------

    #[test]
    fn test_lk_empty_points() {
        let prev = Matrix::<u8>::new(64, 64, 1);
        let next = Matrix::<u8>::new(64, 64, 1);
        let criteria = TermCriteria::new(TermType::Both, 20, 0.03);

        let (pts, status, err) = calc_optical_flow_pyramid_lk(
            &prev,
            &next,
            &[],
            None,
            Size2i::new(21, 21),
            3,
            criteria,
            0,
            1e-4,
        )
        .unwrap();
        assert!(pts.is_empty());
        assert!(status.is_empty());
        assert!(err.is_empty());
    }

    #[test]
    fn test_lk_rejects_multi_channel() {
        let prev = Matrix::<u8>::new(64, 64, 3);
        let next = Matrix::<u8>::new(64, 64, 3);
        let criteria = TermCriteria::new(TermType::Both, 20, 0.03);
        let pts = vec![Point2f::new(32.0, 32.0)];

        let result = calc_optical_flow_pyramid_lk(
            &prev,
            &next,
            &pts,
            None,
            Size2i::new(21, 21),
            3,
            criteria,
            0,
            1e-4,
        );
        assert!(result.is_err());
    }

    #[test]
    fn test_lk_rejects_mismatched_dimensions() {
        let prev = Matrix::<u8>::new(64, 64, 1);
        let next = Matrix::<u8>::new(32, 32, 1);
        let criteria = TermCriteria::new(TermType::Both, 20, 0.03);
        let pts = vec![Point2f::new(10.0, 10.0)];

        let result = calc_optical_flow_pyramid_lk(
            &prev,
            &next,
            &pts,
            None,
            Size2i::new(21, 21),
            3,
            criteria,
            0,
            1e-4,
        );
        assert!(result.is_err());
    }

    /// Tracking a stationary point in two identical frames should return a
    /// flow vector close to zero and status = 1.
    // miri: Lucas-Kanade pyramidal iteration — ~62s under interpretation.
    // No `unsafe` on this path. See .agents/MIRI_PLAN.md §4.
    #[cfg_attr(miri, ignore)]
    #[test]
    fn test_lk_stationary_point_identical_frames() {
        // Create a 64×64 frame with a small bright blob so there are gradients.
        let mut data = vec![0u8; 64 * 64];
        // Draw a 5×5 white square at (28, 28) to (32, 32).
        for r in 28..33 {
            for c in 28..33 {
                data[r * 64 + c] = 200;
            }
        }
        let prev = Matrix::<u8>::from_vec(64, 64, 1, data.clone());
        let next = Matrix::<u8>::from_vec(64, 64, 1, data);

        let pts = vec![Point2f::new(30.0, 30.0)];
        let criteria = TermCriteria::new(TermType::Both, 20, 0.03);

        let (next_pts, status, _err) = calc_optical_flow_pyramid_lk(
            &prev,
            &next,
            &pts,
            None,
            Size2i::new(11, 11),
            2,
            criteria,
            0,
            1e-4,
        )
        .unwrap();

        // Point should be tracked successfully.
        assert_eq!(status[0], 1, "point should be tracked in identical frames");
        // The estimated position should be very close to the original.
        let dx = (next_pts[0].x - 30.0).abs();
        let dy = (next_pts[0].y - 30.0).abs();
        assert!(dx < 1.0, "unexpected x displacement: {dx}");
        assert!(dy < 1.0, "unexpected y displacement: {dy}");
    }

    /// Simulate a pure translation of +3 pixels in x by shifting the image.
    // miri: Lucas-Kanade pyramidal iteration — ~105s under interpretation.
    // No `unsafe` on this path. See .agents/MIRI_PLAN.md §4.
    #[cfg_attr(miri, ignore)]
    #[test]
    fn test_lk_pure_translation_x() {
        let rows = 64usize;
        let cols = 64usize;
        let shift = 3usize;

        // Gaussian blob — survives pyramid downsampling and provides good
        // gradients at all scales.
        let cx = 32.0f32;
        let cy = 32.0f32;
        let sigma = 8.0f32;
        let mut prev_data = vec![0u8; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                let dx = c as f32 - cx;
                let dy = r as f32 - cy;
                let val =
                    (200.0 * (-(dx * dx + dy * dy) / (2.0 * sigma * sigma)).exp()).round() as u8;
                prev_data[r * cols + c] = val;
            }
        }

        // next = prev shifted by +shift in x (replicate left border).
        let mut next_data = vec![0u8; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                let src_c = c.saturating_sub(shift);
                next_data[r * cols + c] = prev_data[r * cols + src_c];
            }
        }

        let prev = Matrix::<u8>::from_vec(rows, cols, 1, prev_data);
        let next = Matrix::<u8>::from_vec(rows, cols, 1, next_data);

        let pts = vec![Point2f::new(cx, cy)];
        let criteria = TermCriteria::new(TermType::Both, 30, 0.001);

        let (next_pts, status, _err) = calc_optical_flow_pyramid_lk(
            &prev,
            &next,
            &pts,
            None,
            Size2i::new(15, 15),
            2,
            criteria,
            0,
            1e-4,
        )
        .unwrap();

        assert_eq!(status[0], 1, "point should be tracked");
        let estimated_dx = next_pts[0].x - pts[0].x;
        // Recovered to within ~0.005 px. This used to allow ±1.5 px, which
        // hid #149 (Newton steps 1/32 too small): the estimate was 2.84.
        assert!(
            (estimated_dx - shift as f32).abs() < 0.05,
            "expected flow ~{shift}, got {estimated_dx:.2}"
        );
    }

    /// Test using the `OPTFLOW_LK_GET_MIN_EIGENVALS` flag.
    // miri: Lucas-Kanade pyramidal iteration — ~61s under interpretation.
    // No `unsafe` on this path. See .agents/MIRI_PLAN.md §4.
    #[cfg_attr(miri, ignore)]
    #[test]
    fn test_lk_min_eigenvals_flag() {
        let mut data = vec![0u8; 64 * 64];
        for r in 28..33 {
            for c in 28..33 {
                data[r * 64 + c] = 200;
            }
        }
        let img = Matrix::<u8>::from_vec(64, 64, 1, data);
        let pts = vec![Point2f::new(30.0, 30.0)];
        let criteria = TermCriteria::new(TermType::Both, 20, 0.03);

        let (_, status, eigenvals) = calc_optical_flow_pyramid_lk(
            &img,
            &img,
            &pts,
            None,
            Size2i::new(11, 11),
            2,
            criteria,
            OPTFLOW_LK_GET_MIN_EIGENVALS,
            1e-4,
        )
        .unwrap();

        assert_eq!(status[0], 1);
        // Eigenvalue should be a non-negative finite number for a tracked point.
        assert!(eigenvals[0].is_finite());
        assert!(eigenvals[0] >= 0.0);
    }

    /// Test the `OPTFLOW_USE_INITIAL_FLOW` flag with a good initial guess.
    // miri: Lucas-Kanade pyramidal iteration — ~62s under interpretation.
    // No `unsafe` on this path. See .agents/MIRI_PLAN.md §4.
    #[cfg_attr(miri, ignore)]
    #[test]
    fn test_lk_use_initial_flow() {
        let mut data = vec![0u8; 64 * 64];
        for r in 28..36 {
            for c in 28..36 {
                data[r * 64 + c] = 200;
            }
        }
        let prev = Matrix::<u8>::from_vec(64, 64, 1, data.clone());
        let next = Matrix::<u8>::from_vec(64, 64, 1, data);

        let pts = vec![Point2f::new(32.0, 32.0)];
        // Provide an initial guess equal to the true position (no motion).
        let initial = vec![Point2f::new(32.0, 32.0)];
        let criteria = TermCriteria::new(TermType::Both, 20, 0.03);

        let (next_pts, status, _) = calc_optical_flow_pyramid_lk(
            &prev,
            &next,
            &pts,
            Some(&initial),
            Size2i::new(11, 11),
            2,
            criteria,
            OPTFLOW_USE_INITIAL_FLOW,
            1e-4,
        )
        .unwrap();

        assert_eq!(status[0], 1);
        assert!((next_pts[0].x - 32.0).abs() < 1.0);
    }

    /// `calc_optical_flow_pyramid_lk`'s derivative computation is private,
    /// so pin it through the public interface: independently compute the
    /// documented H-matrix formula from a direct `scharr()` call, and check
    /// it against `err[0]` (min eigenvalue) reported via
    /// OPTFLOW_LK_GET_MIN_EIGENVALS. purecv#130: pins the Scharr operator;
    /// this test failed against the pre-fix Sobel implementation.
    // miri: Lucas-Kanade pyramidal iteration (#182) on three 64x64 runs: ~55s (std) /
    // ~17s (std,simd) under interpretation, over the >30s threshold in
    // .agents/MIRI_PLAN.md §4 since #167.
    // No `unsafe` under std; under simd the Scharr fast path it reaches
    // (fast_deriv_3x3) stays covered by imgproc::tests::test_scharr and
    // test_lk_min_eigen_matches_opencv_scale.
    #[cfg_attr(miri, ignore)]
    #[test]
    fn test_calc_optical_flow_pyramid_lk_uses_scharr_derivatives() {
        // Same textured frame as the module's doc example: an 8x8 bright
        // square gives a genuinely 2D gradient (non-degenerate H) at its
        // edges, unlike a flat region or a pure linear ramp.
        let mut data = vec![0u8; 64 * 64];
        for r in 28..36 {
            for c in 28..36 {
                data[r * 64 + c] = 200;
            }
        }
        let frame = Matrix::<u8>::from_vec(64, 64, 1, data);
        let pt = Point2f::new(32.0, 32.0);
        let win_size = Size2i::new(11, 11);
        let half_win_w = win_size.width / 2;
        let half_win_h = win_size.height / 2;

        // Reference: replicate the documented H-matrix formula using a
        // direct scharr() call — the operator OpenCV actually uses.
        let frame_f32 = frame.convert_to::<f32>().unwrap();
        let ix = scharr(&frame_f32, 1, 0, 1.0, 0.0, BorderTypes::Reflect101).unwrap();
        let iy = scharr(&frame_f32, 0, 1, 1.0, 0.0, BorderTypes::Reflect101).unwrap();

        let px = pt.x as i32;
        let py = pt.y as i32;
        let cols = ix.cols;
        // keep in sync with lk_single_level's H/eigenvalue computation
        // (src/video/optical_flow.rs, near the min_eigen_threshold handling
        // in the single-level LK solver) — this test intentionally
        // duplicates that private formula for black-box verification.
        let mut h00 = 0.0f64;
        let mut h01 = 0.0f64;
        let mut h11 = 0.0f64;
        for dy in -half_win_h..=half_win_h {
            for dx in -half_win_w..=half_win_w {
                let idx = ((py + dy) as usize) * cols + (px + dx) as usize;
                let vx = ix.data[idx] as f64;
                let vy = iy.data[idx] as f64;
                h00 += vx * vx;
                h01 += vx * vy;
                h11 += vy * vy;
            }
        }
        let win_area = ((2 * half_win_w + 1) * (2 * half_win_h + 1)) as f64;
        // purecv#138: H is scaled by OpenCV's FLT_SCALE = 2^-20 as well as by
        // the window area.
        let (h00n, h01n, h11n) = (
            h00 * FLT_SCALE / win_area,
            h01 * FLT_SCALE / win_area,
            h11 * FLT_SCALE / win_area,
        );
        let trace = h00n + h11n;
        let det_n = h00n * h11n - h01n * h01n;
        let disc = (trace * trace - 4.0 * det_n).max(0.0).sqrt();
        let expected_min_eigen = (trace - disc) * 0.5;

        // Actual: what calc_optical_flow_pyramid_lk reports.
        let criteria = TermCriteria::new(TermType::Both, 20, 0.03);
        let (_next_pts, status, err) = calc_optical_flow_pyramid_lk(
            &frame,
            &frame,
            &[pt],
            None,
            win_size,
            0, // max_level: single level keeps point coordinates unscaled
            criteria,
            OPTFLOW_LK_GET_MIN_EIGENVALS,
            0.0, // min_eigen_threshold: accept regardless of scale
        )
        .unwrap();

        assert_eq!(status[0], 1);
        debug_assert!(
            expected_min_eigen > 0.0,
            "test fixture must produce a non-degenerate H matrix"
        );
        let relative_error = (err[0] as f64 - expected_min_eigen).abs() / expected_min_eigen.abs();
        assert!(
            relative_error < 1e-5,
            "expected min_eigen {expected_min_eigen} (Scharr), got {} (relative error {relative_error}); \
             calc_optical_flow_pyramid_lk must use the same Scharr derivatives as scharr()",
            err[0]
        );
    }

    /// Pins the reported minimum eigenvalue to OpenCV's scale — `FLT_SCALE`
    /// (`2^-20`) with the window area as the only other divisor — against a
    /// closed-form value. purecv#138: the pre-fix code omitted `FLT_SCALE`
    /// entirely, and dividing by `2 * win_area` instead of `win_area` would
    /// halve the result, since `min_eigen` already applies the `* 0.5` of the
    /// eigenvalue formula.
    // Not Miri-ignored: measured at ~11.9s under Miri (std,simd), well under
    // the >30s exclusion threshold in .agents/MIRI_PLAN.md §4, despite
    // reaching the same unsafe Scharr fast path as the #130 tests (this one
    // goes through calc_optical_flow_pyramid_lk -> scharr -> fast_deriv_3x3).
    #[test]
    fn test_lk_min_eigen_matches_opencv_scale() {
        // Separable image v(x, y) = f(x) + g(y). For a separable image the
        // Scharr response is exact and depends on one axis only:
        //     Ix(x) = 16 * (f(x+1) - f(x-1)),  Iy(y) = 16 * (g(y+1) - g(y-1))
        // (16 = sum of Scharr's [3,10,3] smoothing kernel).
        // Over the 3x3 window at (32,32): Ix = 160 on the x=31 column only,
        // Iy = 160 on the y=33 row only, so
        //     h00 = h11 = 3*160^2 = 76800,  h01 = 160*160 = 25600
        // and, since h00n == h11n, min_eigen = h00n - |h01n| =
        //     (76800 - 25600) * 2^-20 / 9 = 51200 / 9437184
        let mut data = vec![0u8; 64 * 64];
        for y in 0..64usize {
            for x in 0..64usize {
                let f = if x == 32 || x == 34 { 10u16 } else { 0 };
                let g = if y == 34 { 10u16 } else { 0 };
                data[y * 64 + x] = (f + g) as u8;
            }
        }
        let frame = Matrix::<u8>::from_vec(64, 64, 1, data);
        let criteria = TermCriteria::new(TermType::Both, 20, 0.03);
        let (_next_pts, status, err) = calc_optical_flow_pyramid_lk(
            &frame,
            &frame,
            &[Point2f::new(32.0, 32.0)],
            None,
            Size2i::new(3, 3),
            0, // max_level: single level keeps point coordinates unscaled
            criteria,
            OPTFLOW_LK_GET_MIN_EIGENVALS,
            0.0, // min_eigen_threshold: accept regardless of scale
        )
        .unwrap();

        assert_eq!(status[0], 1);
        // Literal, deliberately not derived from FLT_SCALE: this test must
        // fail if that constant is ever changed, not follow it.
        let expected = 51200.0 / (9.0 * 1048576.0); // 0.005425347222...
        let relative_error = (err[0] as f64 - expected).abs() / expected;
        assert!(
            relative_error < 1e-5,
            "min eigenvalue must be on OpenCV's scale: expected {expected}, got {} \
             (relative error {relative_error})",
            err[0]
        );
    }

    /// Hand-crafted mismatch sequence that oscillates by construction, so
    /// this test needs no real image data. H = identity (h00=h11=1, h01=0),
    /// so inv_det=1 and eta=(bx, by) directly. The closure returns (1.0,
    /// 0.5) on call 1, (-1.0, -0.5) on call 2, and (0.0, 0.0) on every call
    /// after that. Trace:
    ///
    /// - iter 0: eta=(1.0, 0.5) -> u,v=(1.0, 0.5) (not converged; eps=1e-9
    ///   is tiny)
    /// - iter 1: eta=(-1.0, -0.5) -> u,v=(0.0, 0.0) (not converged) — but
    ///   eta_1 + eta_0 = (0, 0) on both axes, so the oscillation fallback
    ///   fires: u,v = (0.0, 0.0) - (-1.0, -0.5) * 0.5 = (0.5, 0.25)
    ///
    /// purecv#131: without the fix, iteration would continue instead — a
    /// 3rd call returning (0, 0) converges immediately at (0.0, 0.0). That
    /// is exactly what Task 1's unfixed `lk_iterate` did, confirmed RED.
    ///
    /// This pins the math directly via `lk_iterate` rather than through a
    /// real-image `calc_optical_flow_pyramid_lk` call because a systematic
    /// search across several synthetic image patterns (periodic gratings,
    /// thin bars, Gaussian dots, random noise, occlusion boundaries) found
    /// no real-image scenario in this codebase that naturally triggers the
    /// oscillation branch — and OpenCV's own test suite has no dedicated
    /// test for this branch either.
    #[test]
    fn test_lk_iterate_applies_oscillation_half_step() {
        let mut call = 0;
        let (u, v, tracked) = lk_iterate(
            1.0,  // h00
            0.0,  // h01
            1.0,  // h11
            1.0,  // inv_det
            0.0,  // init_u
            0.0,  // init_v
            10,   // max_iters
            1e-9, // eps: tiny, never satisfied by these steps
            None, // bounds: pin iteration math without image geometry
            |_u, _v| {
                call += 1;
                match call {
                    1 => (1.0, 0.5),
                    2 => (-1.0, -0.5),
                    _ => (0.0, 0.0),
                }
            },
        );

        assert!(
            (u - 0.5).abs() < 1e-9,
            "expected u = 0.5 (oscillation half-step fallback), got {u}"
        );
        assert!(
            (v - 0.25).abs() < 1e-9,
            "expected v = 0.25 (oscillation half-step fallback), got {v}"
        );
        assert!(tracked, "unbounded walk must stay tracked");
    }

    /// Pins the determinant-degeneracy guard to OpenCV's scale. purecv#142:
    /// the guard compared purecv's raw (unscaled) `det` against
    /// `f64::EPSILON`, while OpenCV compares its `FLT_SCALE`-scaled `D`
    /// against `FLT_EPSILON` -- roughly 10^21 looser, so a window that's
    /// only slightly rank-deficient (not exactly singular) passed through
    /// uncaught.
    ///
    /// This 3x3 window is a near-degenerate case found by direct search:
    /// a minimum-contrast (0/1) vertical edge, with the edge shifted by
    /// one pixel for a single row inside the window. That single-pixel
    /// deviation gives a tiny nonzero y-gradient (with the Scharr
    /// `[3,10,3]`/`[-1,0,1]` kernels purecv uses; see #130), so `det` is
    /// small and positive (114620, confirmed by direct computation)
    /// rather than exactly zero -- large enough that the old
    /// `f64::EPSILON` check accepted it (as a real tracked point,
    /// `status = 1`), but well under OpenCV's effective raw threshold of
    /// `f32::EPSILON / FLT_SCALE^2` = `2^17` = 131072, so it should be
    /// rejected (`status = 0`) like OpenCV would.
    #[test]
    fn test_lk_rejects_near_degenerate_window() {
        let size = 32usize;
        let cy = 16usize;
        let edge_x = 16usize;
        let shift_row = cy - 1;

        let mut data = vec![0u8; size * size];
        for y in 0..size {
            let ex = if y == shift_row { edge_x + 1 } else { edge_x };
            for x in 0..size {
                data[y * size + x] = if x >= ex { 1 } else { 0 };
            }
        }
        let prev = Matrix::<u8>::from_vec(size, size, 1, data.clone());
        let next = Matrix::<u8>::from_vec(size, size, 1, data);

        let pts = vec![Point2f::new(edge_x as f32, cy as f32)];
        let criteria = TermCriteria::new(TermType::Both, 30, 0.03);

        let (_next_pts, status, _err) = calc_optical_flow_pyramid_lk(
            &prev,
            &next,
            &pts,
            None,
            Size2i::new(3, 3),
            0, // max_level: single level, keeps point coordinates unscaled
            criteria,
            0,
            0.0, // min_eigen_threshold: 0 so only the determinant guard can reject
        )
        .unwrap();

        assert_eq!(
            status[0], 0,
            "near-degenerate window (det=114620, well under OpenCV's effective \
             raw threshold of 131072 (2^17)) must be rejected, matching OpenCV"
        );
    }

    /// Accept-side companion to `test_lk_rejects_near_degenerate_window`:
    /// pins the determinant guard from above so it cannot silently start
    /// over-rejecting (e.g. a wrong `FLT_SCALE` power or a flipped
    /// comparison).
    ///
    /// Same minimum-contrast (0/1) vertical edge at x = 16, but the three
    /// window rows (y = 15, 16, 17) put the edge at x = 15, 14, 15. With
    /// purecv's Scharr kernels (#130) this 3x3 window gives `det = 139552`
    /// (exact integer arithmetic, confirmed by direct computation) --
    /// about 6.5% above `LK_DET_EPSILON` = 2^17 = 131072 -- so the point
    /// must still be tracked (`status = 1`).
    #[test]
    fn test_lk_accepts_window_just_above_det_threshold() {
        assert_eq!(LK_DET_EPSILON, 131072.0);

        let size = 32usize;
        let cy = 16usize;
        let edge_x = 16usize;

        let mut data = vec![0u8; size * size];
        for y in 0..size {
            let ex = match y {
                15 | 17 => edge_x - 1,
                16 => edge_x - 2,
                _ => edge_x,
            };
            for x in 0..size {
                data[y * size + x] = if x >= ex { 1 } else { 0 };
            }
        }
        let prev = Matrix::<u8>::from_vec(size, size, 1, data.clone());
        let next = Matrix::<u8>::from_vec(size, size, 1, data);

        let pts = vec![Point2f::new(edge_x as f32, cy as f32)];
        let criteria = TermCriteria::new(TermType::Both, 30, 0.03);

        let (next_pts, status, _err) = calc_optical_flow_pyramid_lk(
            &prev,
            &next,
            &pts,
            None,
            Size2i::new(3, 3),
            0, // max_level: single level, keeps point coordinates unscaled
            criteria,
            0,
            0.0, // min_eigen_threshold: 0 so only the determinant guard can reject
        )
        .unwrap();

        assert_eq!(
            status[0], 1,
            "window with det=139552, just above the effective raw threshold \
             of 131072 (2^17), must still be tracked"
        );
        // Identical frames: the tracked point must not move.
        assert!((next_pts[0].x - pts[0].x).abs() < 1e-3);
        assert!((next_pts[0].y - pts[0].y).abs() < 1e-3);
    }

    // ------------------------------------------------------------------
    // Degenerate coarse pyramid level (#145)
    // ------------------------------------------------------------------

    /// 64x64 texture that only exists at full resolution: a separable
    /// period-3 pattern (`[60, -30, -30]` along each axis around 128).
    ///
    /// A period-3 sequence is a pure `2*pi/3` sinusoid plus DC, and
    /// `pyr_down`'s `[1, 4, 6, 4, 1] / 16` kernel has gain
    /// `(6 + 8 cos(2pi/3) + 2 cos(4pi/3)) / 16 = 1/16` at that frequency.
    /// So level 1 keeps the pattern at 1/16 amplitude, and its gradient
    /// matrix's minimum eigenvalue drops ~256x: 1.318 at level 0 for a 9x9
    /// window vs ~0.005 at level 1.
    fn full_resolution_only_texture() -> Matrix<u8> {
        let size = 64usize;
        let profile = [60i32, -30, -30];
        let mut data = vec![0u8; size * size];
        for y in 0..size {
            for x in 0..size {
                data[y * size + x] = (128 + profile[x % 3] + profile[y % 3]) as u8;
            }
        }
        Matrix::<u8>::from_vec(size, size, 1, data)
    }

    /// Sits between the level-1 (~0.005) and level-0 (1.318) minimum
    /// eigenvalues of `full_resolution_only_texture`, so only level 1 fails.
    const COARSE_ONLY_EIGEN_THRESHOLD: f64 = 0.05;

    /// purecv#145: a window that is degenerate only at a coarse pyramid
    /// level must not lose the point. OpenCV (`lkpyramid.cpp`, the
    /// `minEig < minEigThreshold || D < FLT_EPSILON` branch) only clears
    /// `status` when the failing level is 0; at coarser levels it skips
    /// refinement for that level and continues to the finer ones.
    // miri: Lucas-Kanade pyramidal iteration (#182): ~51s (std) / ~17s (std,simd)
    // under interpretation.
    // No `unsafe` under std; under simd the Scharr fast path it reaches
    // (fast_deriv_3x3) stays covered by imgproc::tests::test_scharr and
    // test_lk_min_eigen_matches_opencv_scale.
    #[cfg_attr(miri, ignore)]
    #[test]
    fn test_lk_coarse_level_degeneracy_does_not_lose_point() {
        let img = full_resolution_only_texture();
        let pts = vec![Point2f::new(32.0, 32.0)];
        let criteria = TermCriteria::new(TermType::Both, 30, 0.01);

        let (next_pts, status, _err) = calc_optical_flow_pyramid_lk(
            &img,
            &img,
            &pts,
            None,
            Size2i::new(9, 9),
            1,
            criteria,
            0,
            COARSE_ONLY_EIGEN_THRESHOLD,
        )
        .unwrap();

        assert_eq!(
            status[0], 1,
            "level 1 is degenerate but level 0 is well-conditioned: the point \
             must still be tracked, matching OpenCV"
        );
        assert!((next_pts[0].x - 32.0).abs() < 1e-3);
        assert!((next_pts[0].y - 32.0).abs() < 1e-3);
    }

    /// purecv#145: when a coarse level is skipped, the flow estimate
    /// propagated into it must carry on (x2) to the next finer level
    /// unchanged, as OpenCV does (it has already written the propagated
    /// guess into `nextPts` before the degeneracy check).
    ///
    /// Identical frames, with an initial guess of one full texture period
    /// (3 px) to the right. Because the texture is 3-periodic, both u = 3
    /// and u = 0 are exact zero-mismatch solutions (integer offsets,
    /// bilinear samples on the lattice), so level 0 stays wherever it
    /// starts. Level 1 is skipped: if the carried guess survives, level 0
    /// starts at u = 3 and returns x = 35; if the estimate is dropped or
    /// reset, it starts at u = 0 and returns x = 32. This doesn't depend on
    /// the Newton step size or iteration count.
    // miri: Lucas-Kanade pyramidal iteration (#182): ~51s (std) / ~17s (std,simd)
    // under interpretation.
    // No `unsafe` under std; under simd the Scharr fast path it reaches
    // (fast_deriv_3x3) stays covered by imgproc::tests::test_scharr and
    // test_lk_min_eigen_matches_opencv_scale.
    #[cfg_attr(miri, ignore)]
    #[test]
    fn test_lk_coarse_level_degeneracy_keeps_propagated_flow() {
        let img = full_resolution_only_texture();
        let pts = vec![Point2f::new(32.0, 32.0)];
        let guess = vec![Point2f::new(35.0, 32.0)];
        let criteria = TermCriteria::new(TermType::Both, 30, 0.01);

        let (next_pts, status, _err) = calc_optical_flow_pyramid_lk(
            &img,
            &img,
            &pts,
            Some(&guess),
            Size2i::new(9, 9),
            1,
            criteria,
            OPTFLOW_USE_INITIAL_FLOW,
            COARSE_ONLY_EIGEN_THRESHOLD,
        )
        .unwrap();

        assert_eq!(status[0], 1);
        assert!(
            (next_pts[0].x - 35.0).abs() < 1e-3,
            "expected x = 35.0 (guess carried through the skipped level), got {}",
            next_pts[0].x
        );
        assert!((next_pts[0].y - 32.0).abs() < 1e-3);
    }

    // ------------------------------------------------------------------
    // Tracking-window sampling for even and non-square win_size (#144)
    // ------------------------------------------------------------------

    /// 33x33 quadratic bowl `I = (x-16)^2 + (y-16)^2` (clamped to 255 far
    /// from the centre, outside anything the tests below sample).
    ///
    /// Scharr of it is exact and linear: `Ix = 16 * (I(x+1) - I(x-1)) =
    /// 64 (x-16)`, likewise `Iy = 64 (y-16)`, and bilinear interpolation of
    /// a linear function is exact, so window sums have closed forms.
    fn quadratic_bowl() -> Matrix<u8> {
        quadratic_bowl_at(16, 16)
    }

    /// `quadratic_bowl` with its centre moved to `(cx, cy)`, i.e. the bowl
    /// translated by `(cx - 16, cy - 16)`.
    fn quadratic_bowl_at(cx: i32, cy: i32) -> Matrix<u8> {
        let size = 33usize;
        let mut data = vec![0u8; size * size];
        for y in 0..size {
            for x in 0..size {
                let (dx, dy) = (x as i32 - cx, y as i32 - cy);
                data[y * size + x] = (dx * dx + dy * dy).min(255) as u8;
            }
        }
        Matrix::<u8>::from_vec(size, size, 1, data)
    }

    /// purecv#144: like OpenCV, the window must hold exactly
    /// `win_size.width x win_size.height` samples at offsets
    /// `k - (n-1)/2`, `k = 0..n` (half-integers for even `n`), and the
    /// eigenvalue is normalised by that same `W*H`.
    ///
    /// On `quadratic_bowl` centred at (16, 16), `H01 = 0` by symmetry and
    /// `H00 / (W*H) = 64^2 * mean(dx^2)`, with `mean(dx^2) = (W^2 - 1) / 12`
    /// over those offsets. After `FLT_SCALE = 2^-20`:
    /// `min_eigen = (min(W, H)^2 - 1) / 3072`.
    ///
    /// The old integer half-window sampled `2*(n/2)+1` pixels, i.e. 11 for
    /// n = 10 and 7 for n = 6, giving 120/3072 and 48/3072 instead.
    // miri: Lucas-Kanade pyramidal iteration (#182): ~36s (std) / ~16s (std,simd)
    // under interpretation.
    // No `unsafe` under std; under simd the Scharr fast path it reaches
    // (fast_deriv_3x3) stays covered by imgproc::tests::test_scharr and
    // test_lk_min_eigen_matches_opencv_scale.
    #[cfg_attr(miri, ignore)]
    #[test]
    fn test_lk_min_eigen_uses_exact_win_size_samples() {
        let img = quadratic_bowl();
        let pts = vec![Point2f::new(16.0, 16.0)];
        let criteria = TermCriteria::new(TermType::Both, 30, 0.01);

        // (width, height, (min(W,H)^2 - 1) / 3072)
        let cases = [
            (9, 9, 80.0 / 3072.0),
            (10, 10, 99.0 / 3072.0),
            (10, 6, 35.0 / 3072.0),
            (6, 10, 35.0 / 3072.0),
        ];
        for (w, h, want) in cases {
            let (_next_pts, status, err) = calc_optical_flow_pyramid_lk(
                &img,
                &img,
                &pts,
                None,
                Size2i::new(w, h),
                0,
                criteria,
                OPTFLOW_LK_GET_MIN_EIGENVALS,
                0.0,
            )
            .unwrap();
            assert_eq!(status[0], 1, "win {w}x{h}");
            assert!(
                (err[0] as f64 - want).abs() < 1e-7,
                "win {w}x{h}: expected min_eigen {want}, got {}",
                err[0]
            );
        }
    }

    /// purecv#144: the tracking error (MAE) must also average over exactly
    /// `W x H` samples at OpenCV's offsets.
    ///
    /// The next frame adds `10 |x - 16|` to `quadratic_bowl`, and zero
    /// iterations keep the tracked point at (16, 16), so the error is
    /// `10 * mean(|dx|)`: `(W^2 - 1) / (4W)` for odd W, `W / 4` for even W
    /// (bilinear interpolation of `|x - 16|` is exact at half-integers).
    /// The old 11-sample window for W = 10 gave 300/11 = 27.27 instead of 25.
    // miri: Lucas-Kanade pyramidal iteration (#182): ~37s (std) / ~17s (std,simd)
    // under interpretation.
    // No `unsafe` under std; under simd the Scharr fast path it reaches
    // (fast_deriv_3x3) stays covered by imgproc::tests::test_scharr and
    // test_lk_min_eigen_matches_opencv_scale.
    #[cfg_attr(miri, ignore)]
    #[test]
    fn test_lk_tracking_error_uses_exact_win_size_samples() {
        let prev = quadratic_bowl();
        let mut next_data = prev.data.clone();
        for y in 0..33usize {
            for x in 0..33usize {
                let add = 10 * (x as i32 - 16).unsigned_abs();
                next_data[y * 33 + x] = (next_data[y * 33 + x] as u32 + add).min(255) as u8;
            }
        }
        let next = Matrix::<u8>::from_vec(33, 33, 1, next_data);
        let pts = vec![Point2f::new(16.0, 16.0)];
        // Zero Newton iterations: the point stays put, isolating the
        // error computation from the flow estimate.
        let criteria = TermCriteria::new(TermType::Count, 0, 0.0);

        // (width, height, 10 * mean(|dx|))
        let cases = [
            (9, 9, 200.0 / 9.0),
            (10, 10, 25.0),
            (10, 6, 25.0),
            (6, 10, 15.0),
        ];
        for (w, h, want) in cases {
            let (next_pts, status, err) = calc_optical_flow_pyramid_lk(
                &prev,
                &next,
                &pts,
                None,
                Size2i::new(w, h),
                0,
                criteria,
                0,
                0.0,
            )
            .unwrap();
            assert_eq!(status[0], 1, "win {w}x{h}");
            assert_eq!((next_pts[0].x, next_pts[0].y), (16.0, 16.0), "win {w}x{h}");
            assert!(
                (err[0] - want).abs() < 1e-4,
                "win {w}x{h}: expected error {want}, got {}",
                err[0]
            );
        }
    }

    /// OpenCV asserts `winSize.width > 2 && winSize.height > 2`
    /// (`lkpyramid.cpp`); smaller windows must be rejected rather than
    /// producing an empty sample set (and a NaN eigenvalue) for `<= 0`.
    #[test]
    fn test_lk_rejects_win_size_below_3() {
        let img = quadratic_bowl();
        let pts = vec![Point2f::new(16.0, 16.0)];
        let criteria = TermCriteria::new(TermType::Both, 30, 0.01);
        for (w, h) in [(2, 5), (5, 2), (0, 0), (-3, 5)] {
            let res = calc_optical_flow_pyramid_lk(
                &img,
                &img,
                &pts,
                None,
                Size2i::new(w, h),
                0,
                criteria,
                0,
                0.0,
            );
            assert!(res.is_err(), "win {w}x{h} must be rejected");
        }
        let ok = calc_optical_flow_pyramid_lk(
            &img,
            &img,
            &pts,
            None,
            Size2i::new(3, 3),
            0,
            criteria,
            0,
            0.0,
        );
        assert!(ok.is_ok(), "win 3x3 is the smallest valid size");
    }

    #[test]
    fn test_lk_rejects_overflowing_window_area() {
        let img = quadratic_bowl();
        let points = [Point2f::new(16.0, 16.0)];
        for pts in [&points[..], &[]] {
            let result = calc_optical_flow_pyramid_lk(
                &img,
                &img,
                pts,
                None,
                Size2i::new(1 << 30, 3),
                0,
                TermCriteria::new(TermType::Both, 30, 0.01),
                0,
                0.0,
            );
            assert!(matches!(result, Err(PureCvError::InvalidInput(_))));
        }
    }

    #[test]
    fn test_lk_prebuilt_rejects_overflowing_window_area() {
        let pyramid = reusable_pyramid(&quadratic_bowl(), Size2i::new(5, 5), true, 0);
        let result = calc_optical_flow_pyramid_lk_with_pyramids(
            &pyramid,
            &pyramid,
            &[Point2f::new(16.0, 16.0)],
            None,
            Size2i::new(46_341, 46_341),
            0,
            TermCriteria::new(TermType::Both, 30, 0.01),
            0,
            0.0,
        );
        assert!(matches!(result, Err(PureCvError::InvalidInput(_))));
    }

    // ------------------------------------------------------------------
    // Newton step scale (#149)
    // ------------------------------------------------------------------

    /// purecv#149: a single LK Newton step must be the full Gauss-Newton
    /// step, not 1/32 of it.
    ///
    /// Next frame = `quadratic_bowl` translated by an integer `(dx, dy)`.
    /// At the first iteration (u = v = 0) every sample is on the lattice,
    /// so with window offsets `(X, Y)`:
    /// `It = (X-dx)^2 + (Y-dy)^2 - X^2 - Y^2 = -2 dx X - 2 dy Y + dx^2 + dy^2`
    /// and the Scharr gradients are `Ix = 64 X`, `Iy = 64 Y`. Over a
    /// symmetric window `sum X = sum X*Y = 0`, so `H = 4096 diag(sum X^2,
    /// sum Y^2)` and `b = -sum [Ix, Iy] * It = 128 (dx sum X^2, dy sum Y^2)`
    /// in raw intensity units. OpenCV carries `It` at the derivatives' x32
    /// scale, so `b` gains a factor 32 and the step is
    /// `32 * 128 / 4096 * (dx, dy) = (dx, dy)` exactly. Without the x32 it
    /// is `(dx, dy) / 32`.
    #[test]
    fn test_lk_single_newton_step_is_exact_on_quadratic_bowl() {
        let prev = quadratic_bowl();
        let pts = vec![Point2f::new(16.0, 16.0)];
        let one_iteration = TermCriteria::new(TermType::Count, 1, 0.0);

        for (dx, dy) in [(1, 0), (0, -1), (2, 1)] {
            let next = quadratic_bowl_at(16 + dx, 16 + dy);
            let (next_pts, status, _err) = calc_optical_flow_pyramid_lk(
                &prev,
                &next,
                &pts,
                None,
                Size2i::new(9, 9),
                0,
                one_iteration,
                0,
                0.0,
            )
            .unwrap();

            assert_eq!(status[0], 1, "shift ({dx}, {dy})");
            let (u, v) = (next_pts[0].x - 16.0, next_pts[0].y - 16.0);
            assert!(
                (u - dx as f32).abs() < 1e-4 && (v - dy as f32).abs() < 1e-4,
                "shift ({dx}, {dy}): one Newton step gave ({u}, {v})"
            );
        }
    }

    /// Smooth texture for end-to-end accuracy checks, evaluated at
    /// `(x - sx, y - sy)` so `(sx, sy)` is an exact sub-pixel translation,
    /// then rounded to u8.
    fn smooth_texture(size: usize, sx: f32, sy: f32) -> Matrix<u8> {
        let mut data = vec![0u8; size * size];
        for y in 0..size {
            for x in 0..size {
                let (xf, yf) = (x as f32 - sx, y as f32 - sy);
                let v = 128.0
                    + 50.0 * (0.15 * xf).sin()
                    + 50.0 * (0.13 * yf).cos()
                    + 20.0 * (0.1 * (xf + yf)).sin();
                data[y * size + x] = v.round() as u8;
            }
        }
        Matrix::<u8>::from_vec(size, size, 1, data)
    }

    /// purecv#149: with OpenCV's `calcOpticalFlowPyrLK` defaults (21x21
    /// window, maxLevel 3, 30 iterations / epsilon 0.01, minEigThreshold
    /// 1e-4), a known sub-pixel translation of a smooth texture must be
    /// recovered to within 0.02 px. Before the fix each Newton step was
    /// 1/32 of the true step, so a 1 px shift came out as ~0.7 px.
    // miri: Lucas-Kanade pyramidal iteration (#182) on a 21x21 window at OpenCV
    // defaults: ~245s (std) / ~87s (std,simd) under interpretation.
    // No `unsafe` under std; under simd the Scharr fast path it reaches
    // (fast_deriv_3x3) stays covered by imgproc::tests::test_scharr and
    // test_lk_min_eigen_matches_opencv_scale.
    #[cfg_attr(miri, ignore)]
    #[test]
    fn test_lk_recovers_subpixel_shift_with_opencv_defaults() {
        let (sx, sy) = (0.6f32, -0.4f32);
        let prev = smooth_texture(128, 0.0, 0.0);
        let next = smooth_texture(128, sx, sy);
        let pts = vec![Point2f::new(64.0, 64.0)];
        let criteria = TermCriteria::new(TermType::Both, 30, 0.01);

        let (next_pts, status, _err) = calc_optical_flow_pyramid_lk(
            &prev,
            &next,
            &pts,
            None,
            Size2i::new(21, 21),
            3,
            criteria,
            0,
            1e-4,
        )
        .unwrap();

        assert_eq!(status[0], 1);
        let (u, v) = (next_pts[0].x - 64.0, next_pts[0].y - 64.0);
        assert!(
            (u - sx).abs() < 0.02 && (v - sy).abs() < 0.02,
            "expected flow ({sx}, {sy}), got ({u}, {v})"
        );
    }

    /// Non-periodic pseudo-random cell texture (xorshift cells 4-12px,
    /// 3x3 mean blur) with integer shifts, on a 150-point grid avoiding the
    /// outer 40px border — the fixture behind purecv#163.
    fn cell_texture(w: usize, h: usize) -> Matrix<u8> {
        let mut seed = 0x1234_5678u32;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        let mut xs = vec![0usize];
        let mut x = 0usize;
        while x < w {
            x += 4 + (next() % 9) as usize;
            xs.push(x.min(w));
        }
        let mut ys = vec![0usize];
        let mut y = 0usize;
        while y < h {
            y += 4 + (next() % 9) as usize;
            ys.push(y.min(h));
        }
        let mut data = vec![0u8; w * h];
        for yy in 0..ys.len() - 1 {
            for xx in 0..xs.len() - 1 {
                let v = if (xx + yy) % 2 == 0 { 30u8 } else { 220u8 };
                for py in ys[yy]..ys[yy + 1] {
                    for px in xs[xx]..xs[xx + 1] {
                        data[py * w + px] = v;
                    }
                }
            }
        }
        let mut blurred = vec![0u8; w * h];
        for y in 0..h {
            for x in 0..w {
                let (mut s, mut n) = (0u32, 0u32);
                for dy in -1i32..=1 {
                    for dx in -1i32..=1 {
                        let (sx, sy) = (x as i32 + dx, y as i32 + dy);
                        if sx >= 0 && sx < w as i32 && sy >= 0 && sy < h as i32 {
                            s += u32::from(data[sy as usize * w + sx as usize]);
                            n += 1;
                        }
                    }
                }
                blurred[y * w + x] = (s / n) as u8;
            }
        }
        Matrix::<u8>::from_vec(h, w, 1, blurred)
    }

    fn shift_image(img: &Matrix<u8>, dx: i32, dy: i32) -> Matrix<u8> {
        let (w, h) = (img.cols, img.rows);
        let mut data = vec![0u8; w * h];
        for y in 0..h as i32 {
            for x in 0..w as i32 {
                let (sx, sy) = (x - dx, y - dy);
                if sx >= 0 && sx < w as i32 && sy >= 0 && sy < h as i32 {
                    data[(y as usize) * w + x as usize] = img.data[(sy as usize) * w + sx as usize];
                }
            }
        }
        Matrix::<u8>::from_vec(h, w, 1, data)
    }

    /// Out-of-image bounds follow the window top-left corner, like OpenCV's
    /// `inextPt = floor(nextPt - halfWin)`: with a 22px window (half 10.5)
    /// on a 64px level, a search centre at x=70 has its corner at 59.5 and
    /// stays tracked, while a centre at x=-15 has its corner at -25.5 and is
    /// lost. Checking the centre instead is off by half a window in both
    /// directions (wrongly rejects right/bottom edges, wrongly admits
    /// left/top ones).
    #[test]
    fn test_lk_bounds_use_window_corner_not_centre() {
        let run = |px: f32, is_finest: bool| {
            let (_, _, tracked) = lk_iterate(
                1.0,
                0.0,
                1.0,
                1.0,
                px,
                32.0,
                10,
                1e-9,
                Some(LkBounds {
                    half_w: 10.5,
                    half_h: 10.5,
                    min_x: -22.0,
                    max_x: 64.0,
                    min_y: -22.0,
                    max_y: 64.0,
                    is_finest,
                }),
                |_u, _v| (0.0, 0.0),
            );
            tracked
        };
        // Corner 59.5 inside [-22, 64): tracked at the finest level.
        assert!(run(70.0, true));
        // Corner -25.5 outside: lost at the finest level...
        assert!(!run(-15.0, true));
        // ...but only skipped (propagated) at coarser levels.
        assert!(run(-15.0, false));
        assert!(run(70.0, false));
    }

    /// `reflect101_index` must agree with the naive mirror loop and terminate
    /// in O(1) on absurd coordinates (the loop form spins ~|i|/n times and
    /// panics on `i32::MIN` in debug).
    #[test]
    fn test_reflect101_matches_mirror_loop_and_is_overflow_safe() {
        for n in [1, 2, 3, 40, 64] {
            for i in (-120..120).chain([
                i32::MIN,
                i32::MIN + 1,
                -1_000_000_007,
                1_000_000_007,
                i32::MAX - 1,
                i32::MAX,
            ]) {
                assert_eq!(
                    reflect101_index(i, n),
                    naive_reflect101(i, n),
                    "i={i} n={n}"
                );
            }
        }
        fn naive_reflect101(i: i32, n: i32) -> usize {
            if n <= 1 {
                return 0;
            }
            // i64 math: no overflow, always terminates.
            let period = (2 * n - 2) as i64;
            let mut v = (i as i64).rem_euclid(period);
            if v >= n as i64 {
                v = period - v;
            }
            v as usize
        }
    }

    /// purecv#163: coarse pyramid levels must not fabricate gradients from
    /// clamped window overhang. 21x21 window, 4 levels, zero-init initial
    /// flow — pre-fix this gave rmse 28.8px with a +4.7px systematic y bias
    /// on shift (10,0); OpenCV 4.10.0 scores rmse 0.0px on identical inputs.
    /// The gate is on the mean error (2.5px), matching OpenCV's own spread
    /// (worst mean component 0.42px across the same shift set).
    // miri: 150-point pyramidal LK — too slow under interpretation.
    #[cfg_attr(miri, ignore)]
    #[test]
    fn test_lk_coarse_window_overhang_matches_opencv() {
        let img0 = cell_texture(320, 240);
        let mut pts = Vec::new();
        for y in (40..200).step_by(16) {
            for x in (40..280).step_by(16) {
                pts.push(Point2f::new(x as f32, y as f32));
            }
        }
        assert_eq!(pts.len(), 150);
        let criteria = TermCriteria::new(TermType::Both, 30, 0.01);
        for (dx, dy) in [(0i32, 0i32), (10, 0), (0, 10), (10, 10)] {
            let img1 = shift_image(&img0, dx, dy);
            let (out, status, _) = calc_optical_flow_pyramid_lk(
                &img0,
                &img1,
                &pts,
                Some(&pts),
                Size2i::new(21, 21),
                3,
                criteria,
                OPTFLOW_USE_INITIAL_FLOW,
                1e-4,
            )
            .unwrap();
            let mut errs = Vec::new();
            for (i, s) in status.iter().enumerate() {
                if *s != 0 {
                    errs.push((
                        out[i].x - pts[i].x - dx as f32,
                        out[i].y - pts[i].y - dy as f32,
                    ));
                }
            }
            assert!(!errs.is_empty(), "shift=({dx},{dy}): all points rejected");
            let n = errs.len() as f32;
            let mx = errs.iter().map(|e| e.0).sum::<f32>() / n;
            let my = errs.iter().map(|e| e.1).sum::<f32>() / n;
            assert!(
                mx.abs() < 2.5 && my.abs() < 2.5,
                "shift=({dx},{dy}): systematic bias ({mx:.3},{my:.3})px over {}/{}",
                errs.len(),
                pts.len()
            );
        }
    }

    /// Extreme caller coordinates must be marked lost before any window samples
    /// are read, including the SIMD path that gathers intensities eagerly.
    // miri: Lucas-Kanade pyramidal iteration (#182): ~49s (std) / ~19s (std,simd)
    // under interpretation.
    // No `unsafe` under std; under simd the Scharr fast path it reaches
    // (fast_deriv_3x3) stays covered by imgproc::tests::test_scharr and
    // test_lk_min_eigen_matches_opencv_scale.
    #[cfg_attr(miri, ignore)]
    #[test]
    fn test_lk_extreme_template_coordinates_are_lost() {
        let image = quadratic_bowl();
        let mut points = vec![Point2f::new(16.0, 16.0)];
        for coordinate in [
            3e9,
            -3e9,
            f32::MAX,
            f32::MIN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
        ] {
            points.push(Point2f::new(coordinate, 16.0));
            points.push(Point2f::new(16.0, coordinate));
        }
        for max_level in [0, 2] {
            for flags in [0, OPTFLOW_LK_GET_MIN_EIGENVALS] {
                let (out, status, errors) = calc_optical_flow_pyramid_lk(
                    &image,
                    &image,
                    &points,
                    None,
                    Size2i::new(5, 5),
                    max_level,
                    TermCriteria::new(TermType::Count, 4, 0.0),
                    flags,
                    1e-4,
                )
                .unwrap();
                assert_eq!(status[0], 1);
                assert_eq!(out[0], points[0]);
                assert!(status[1..].iter().all(|&s| s == 0));
                assert!(errors[1..].iter().all(|&e| e == f32::MAX));
            }
        }
    }

    /// An invalid initial estimate must not reach sampling or report success.
    // miri: Lucas-Kanade pyramidal iteration (#182): ~65s (std) / ~33s (std,simd)
    // under interpretation.
    // No `unsafe` under std; under simd the Scharr fast path it reaches
    // (fast_deriv_3x3) stays covered by imgproc::tests::test_scharr and
    // test_lk_min_eigen_matches_opencv_scale.
    #[cfg_attr(miri, ignore)]
    #[test]
    fn test_lk_extreme_initial_flow_coordinates_are_lost() {
        let image = quadratic_bowl();
        let mut guesses = vec![Point2f::new(16.0, 16.0)];
        for coordinate in [
            3e9,
            -3e9,
            f32::MAX,
            f32::MIN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
        ] {
            guesses.push(Point2f::new(coordinate, 16.0));
            guesses.push(Point2f::new(16.0, coordinate));
        }
        let points = vec![Point2f::new(16.0, 16.0); guesses.len()];
        for max_level in [0, 2] {
            for error_flag in [0, OPTFLOW_LK_GET_MIN_EIGENVALS] {
                let (out, status, errors) = calc_optical_flow_pyramid_lk(
                    &image,
                    &image,
                    &points,
                    Some(&guesses),
                    Size2i::new(5, 5),
                    max_level,
                    TermCriteria::new(TermType::Count, 4, 0.0),
                    OPTFLOW_USE_INITIAL_FLOW | error_flag,
                    1e-4,
                )
                .unwrap();
                assert_eq!(status[0], 1);
                assert_eq!(out, points);
                assert!(status[1..].iter().all(|&s| s == 0));
                assert!(errors[1..].iter().all(|&e| e == f32::MAX));
            }
        }
    }

    /// Keep the samplers overflow-safe independently of the caller's bounds gate.
    #[test]
    fn test_lk_extreme_sampler_coordinates_do_not_overflow() {
        let image = Matrix::from_vec(2, 2, 1, vec![10.0, 20.0, 30.0, 40.0]);
        for coordinate in [3e9, -3e9, f32::MAX, f32::MIN] {
            for (x, y) in [(coordinate, 0.5), (0.5, coordinate)] {
                assert_eq!(
                    LkPatch::new(x, y).sample(&image, 0, 0, BorderTypes::Constant, 9) / 32.0,
                    0.0
                );
                let reflected =
                    LkPatch::new(x, y).sample(&image, 0, 0, BorderTypes::Reflect101, 9) / 32.0;
                assert!((10.0..=40.0).contains(&reflected));
            }
        }
        // The reflection period itself must be computed in widened arithmetic.
        assert_eq!(reflect101_index(i32::MAX, i32::MAX), i32::MAX as usize - 2);
        assert_eq!(
            reflect101_index(i32::MAX - 1, i32::MAX),
            i32::MAX as usize - 1
        );
    }

    /// Non-finite estimates must not enter the mismatch sampling callback.
    #[test]
    fn test_lk_extreme_search_estimates_skip_sampling() {
        for coordinate in [3e9, f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
            for (u, v) in [(coordinate, 0.0), (0.0, coordinate)] {
                for is_finest in [false, true] {
                    let mut sampled = false;
                    let (_, _, tracked) = lk_iterate(
                        1.0,
                        0.0,
                        1.0,
                        1.0,
                        u,
                        v,
                        2,
                        0.0,
                        Some(LkBounds {
                            half_w: 2.0,
                            half_h: 2.0,
                            min_x: -5.0,
                            max_x: 32.0,
                            min_y: -5.0,
                            max_y: 32.0,
                            is_finest,
                        }),
                        |_, _| {
                            sampled = true;
                            (0.0, 0.0)
                        },
                    );
                    assert!(!sampled);
                    assert_eq!(tracked, !is_finest);
                }
            }
        }
    }

    /// Build with the same window as the tracking call, so raw and prebuilt
    /// paths share OpenCV's level cutoff. `deriv_border` is `Constant`,
    /// matching the raw-image path's derivative padding.
    fn reusable_pyramid(
        image: &Matrix<u8>,
        win: Size2i,
        derivatives: bool,
        depth: usize,
    ) -> OpticalFlowPyramid {
        build_optical_flow_pyramid(
            image,
            win,
            depth,
            derivatives,
            BorderTypes::Reflect101,
            BorderTypes::Constant,
        )
        .unwrap()
    }

    fn reusable_texture(rows: usize, cols: usize, shift: usize) -> Matrix<u8> {
        Matrix::from_vec(
            rows,
            cols,
            1,
            (0..rows * cols)
                .map(|i| {
                    let y = i / cols;
                    let x = (i % cols).saturating_sub(shift);
                    ((x * 17 + y * 13 + x * y * 3) % 251) as u8
                })
                .collect(),
        )
    }

    type FlowResult = (Vec<Point2f>, Vec<u8>, Vec<f32>);

    fn assert_same_flow(a: &FlowResult, b: &FlowResult) {
        assert_eq!(a.1, b.1);
        assert_eq!(a.0.len(), b.0.len());
        assert_eq!(a.2.len(), b.2.len());
        for i in 0..a.0.len() {
            assert!(
                (a.0[i].x - b.0[i].x).abs() <= 1e-5,
                "point {i}: {a:?} vs {b:?}"
            );
            assert!((a.0[i].y - b.0[i].y).abs() <= 1e-5);
            if a.1[i] != 0 {
                assert!((a.2[i] - b.2[i]).abs() <= 1e-5 * a.2[i].abs().max(1.0));
            }
        }
    }

    // miri: many combinations of pyramid construction and tracking; too slow
    // under interpretation (#167). No `unsafe` under std; the simd Scharr fast
    // path stays covered by imgproc::tests::test_scharr.
    #[cfg_attr(miri, ignore)]
    #[test]
    fn test_lk_prebuilt_matches_raw_borders_small_images_and_flags() {
        let criteria = TermCriteria::new(TermType::Both, 20, 0.03);
        for (rows, cols) in [(1, 1), (1, 7), (3, 2), (7, 5), (33, 49)] {
            let prev = reusable_texture(rows, cols, 0);
            let next = reusable_texture(rows, cols, 1);
            let points = [
                Point2f::new(cols as f32 / 2.0, rows as f32 / 2.0),
                Point2f::new(-0.25, 0.5),
                Point2f::new(cols as f32 - 0.25, rows as f32 - 0.5),
                Point2f::new(-20.0, -20.0),
            ];
            let guesses: Vec<_> = points
                .iter()
                .map(|p| Point2f::new(p.x + 1.0, p.y))
                .collect();
            for derivatives in [false, true] {
                for win in [Size2i::new(5, 5), Size2i::new(6, 4)] {
                    let prev_pyr = reusable_pyramid(&prev, win, derivatives, 7);
                    let next_pyr = reusable_pyramid(&next, win, !derivatives, 7);
                    for flags in [
                        0,
                        OPTFLOW_USE_INITIAL_FLOW,
                        OPTFLOW_LK_GET_MIN_EIGENVALS,
                        OPTFLOW_USE_INITIAL_FLOW | OPTFLOW_LK_GET_MIN_EIGENVALS,
                    ] {
                        let raw = calc_optical_flow_pyramid_lk(
                            &prev,
                            &next,
                            &points,
                            Some(&guesses),
                            win,
                            7,
                            criteria,
                            flags,
                            1e-4,
                        )
                        .unwrap();
                        let cached = calc_optical_flow_pyramid_lk_with_pyramids(
                            &prev_pyr,
                            &next_pyr,
                            &points,
                            Some(&guesses),
                            win,
                            7,
                            criteria,
                            flags,
                            1e-4,
                        )
                        .unwrap();
                        assert_same_flow(&raw, &cached);
                    }
                }
            }
        }
    }

    // miri: Repeated raw/prebuilt tracking rebuilds pyramids across depth combinations.
    // Keep this numeric regression in ordinary tests; small validation, borrowing,
    // sampler-boundary tests and imgproc::test_scharr retain Miri coverage.
    #[cfg_attr(miri, ignore)]
    #[test]
    fn test_lk_prebuilt_caps_levels_and_preserves_builder_cutoff() {
        let image = reusable_texture(25, 33, 0);
        let points = [Point2f::new(16.0, 12.0)];
        let criteria = TermCriteria::new(TermType::Count, 2, 0.0);
        // OpenCV's cutoff keeps level L+1 only while it is strictly larger than
        // the window: 25x33 with a 9x9 window keeps exactly two levels.
        let shallow = build_optical_flow_pyramid(
            &image,
            Size2i::new(9, 9),
            20,
            true,
            BorderTypes::Reflect101,
            BorderTypes::Constant,
        )
        .unwrap();
        assert_eq!(shallow.levels.len(), 2);
        let deep = reusable_pyramid(&image, Size2i::new(3, 3), false, 20);
        assert!(deep.levels.len() > shallow.levels.len());
        let cap = shallow.levels.len() as i32 - 1;
        for (prev, next) in [(&shallow, &deep), (&deep, &shallow)] {
            for requested in [-1, 0, 1, i32::MAX] {
                let effective = requested.clamp(0, cap);
                let raw = calc_optical_flow_pyramid_lk(
                    &image,
                    &image,
                    &points,
                    None,
                    Size2i::new(5, 5),
                    effective,
                    criteria,
                    0,
                    1e-4,
                )
                .unwrap();
                let cached = calc_optical_flow_pyramid_lk_with_pyramids(
                    prev,
                    next,
                    &points,
                    None,
                    Size2i::new(5, 5),
                    requested,
                    criteria,
                    0,
                    1e-4,
                )
                .unwrap();
                assert_same_flow(&raw, &cached);
            }
        }
    }

    #[test]
    fn test_lk_prebuilt_reuses_derivatives_and_does_not_mutate_shared_buffers() {
        use alloc::borrow::Cow;
        let image = reusable_texture(17, 19, 0);
        let pyramid = reusable_pyramid(&image, Size2i::new(5, 5), true, 2);
        let snapshot = pyramid.clone();
        let pointers: Vec<_> = pyramid
            .levels
            .iter()
            .chain(&pyramid.dx)
            .chain(&pyramid.dy)
            .map(|m| m.data.as_ptr())
            .collect();
        let (dx, dy) = lk_derivatives(&pyramid, 2).unwrap();
        assert!(matches!(dx, Cow::Borrowed(_)));
        assert!(matches!(dy, Cow::Borrowed(_)));
        assert_eq!(dx.as_ptr(), pyramid.dx.as_ptr());
        assert_eq!(dy.as_ptr(), pyramid.dy.as_ptr());
        let points = [Point2f::new(9.0, 8.0), Point2f::new(0.5, 0.5)];
        let track = |prev: &OpticalFlowPyramid, next: &OpticalFlowPyramid| {
            calc_optical_flow_pyramid_lk_with_pyramids(
                prev,
                next,
                &points,
                None,
                Size2i::new(5, 5),
                2,
                TermCriteria::new(TermType::Count, 2, 0.0),
                OPTFLOW_LK_GET_MIN_EIGENVALS,
                1e-4,
            )
            .unwrap()
        };
        let expected = track(&pyramid, &pyramid);
        assert_eq!(expected.1, vec![1, 1]);
        for _ in 0..3 {
            assert_same_flow(&expected, &track(&pyramid, &pyramid));
        }
        assert_eq!(pyramid.levels, snapshot.levels);
        assert_eq!(pyramid.dx, snapshot.dx);
        assert_eq!(pyramid.dy, snapshot.dy);
        assert_eq!(
            pointers,
            pyramid
                .levels
                .iter()
                .chain(&pyramid.dx)
                .chain(&pyramid.dy)
                .map(|m| m.data.as_ptr())
                .collect::<Vec<_>>()
        );

        // An observable derivative override proves the tracker does not recompute
        // supplied Scharr data. Next-image derivatives must not affect the solve.
        let mut zero_derivatives = pyramid.clone();
        for matrix in zero_derivatives
            .dx
            .iter_mut()
            .chain(&mut zero_derivatives.dy)
        {
            matrix.data.fill(0.0);
        }
        assert_eq!(track(&zero_derivatives, &pyramid).1, vec![0, 0]);
        assert_same_flow(&expected, &track(&pyramid, &zero_derivatives));

        let mut no_derivatives = pyramid.clone();
        no_derivatives.dx.clear();
        no_derivatives.dy.clear();
        let (dx, dy) = lk_derivatives(&no_derivatives, 1).unwrap();
        assert!(matches!(dx, Cow::Owned(_)));
        assert!(matches!(dy, Cow::Owned(_)));
        assert_eq!(dx.len(), 1);
        assert_eq!(dx[0], pyramid.dx[0]);
        assert_eq!(dy[0], pyramid.dy[0]);
        assert_same_flow(&expected, &track(&no_derivatives, &pyramid));
        assert!(no_derivatives.dx.is_empty() && no_derivatives.dy.is_empty());
    }

    #[test]
    fn test_lk_prebuilt_uses_supplied_coarse_levels_and_custom_borders() {
        let image = reusable_texture(17, 19, 0);
        let mut pyramid = build_optical_flow_pyramid(
            &image,
            Size2i::new(5, 5),
            1,
            true,
            BorderTypes::Replicate,
            BorderTypes::Constant,
        )
        .unwrap();
        // calcScharrDeriv always uses reflect-101 edges, independent of the
        // `deriv_border` argument (which only pads the stored derivatives).
        assert_eq!(
            pyramid.dx[0],
            scharr::<f32>(&pyramid.levels[0], 1, 0, 1.0, 0.0, BorderTypes::Reflect101,).unwrap()
        );
        let mut next = pyramid.clone();
        // A caller-supplied coarse level must be used rather than regenerated
        // from level zero. One iteration exposes its effect on the final estimate.
        let point = Point2f::new(8.0, 8.0);
        let criteria = TermCriteria::new(TermType::Count, 1, 0.0);
        let track = |prev: &OpticalFlowPyramid, next: &OpticalFlowPyramid| {
            calc_optical_flow_pyramid_lk_with_pyramids(
                prev,
                next,
                &[point],
                None,
                Size2i::new(5, 5),
                1,
                criteria,
                0,
                0.0,
            )
            .unwrap()
        };
        let identity = track(&pyramid, &next);
        assert_eq!(identity.1, vec![1]);
        // Shift the coarse-level target while keeping level zero untouched.
        let coarse = &mut next.levels[1];
        for row in coarse.data.chunks_exact_mut(coarse.cols) {
            row.rotate_right(1);
        }
        let changed = track(&pyramid, &next);
        assert_eq!(changed.1, vec![1]);
        assert!((changed.0[0].x - identity.0[0].x).abs() > 0.01);
        // Supplied border choices also work on repeated calls without mutation.
        let before = pyramid.dx.clone();
        assert_same_flow(&changed, &track(&pyramid, &next));
        assert_eq!(before, pyramid.dx);
        pyramid.dx.clear();
        pyramid.dy.clear();
        assert!(track(&pyramid, &next).0[0].x.is_finite());
    }

    #[test]
    fn test_lk_prebuilt_uses_stored_image_and_derivative_borders() {
        // A window overhanging the bottom-right corner exercises the border
        // extension of both image samples (pyr_border) and supplied derivative
        // samples (deriv_border).
        let prev = reusable_texture(9, 9, 0);
        let next = reusable_texture(9, 9, 1);
        let points = [Point2f::new(8.0, 8.0)];
        let criteria = TermCriteria::new(TermType::Count, 5, 0.0);
        let build = |image: &Matrix<u8>, pyr_border, deriv_border| {
            build_optical_flow_pyramid(image, Size2i::new(5, 5), 0, true, pyr_border, deriv_border)
                .unwrap()
        };
        let track = |prev_pyr: &OpticalFlowPyramid, next_pyr: &OpticalFlowPyramid| {
            calc_optical_flow_pyramid_lk_with_pyramids(
                prev_pyr,
                next_pyr,
                &points,
                None,
                Size2i::new(5, 5),
                0,
                criteria,
                0,
                1e-4,
            )
            .unwrap()
            .0[0]
        };
        let track_borders = |pyr_border, deriv_border| {
            track(
                &build(&prev, pyr_border, deriv_border),
                &build(&next, pyr_border, deriv_border),
            )
        };
        let base = track_borders(BorderTypes::Reflect101, BorderTypes::Constant);
        // `deriv_border` must reach the derivative sampler, not the Scharr
        // convolution (which is always Reflect101).
        let reflected_deriv = track_borders(BorderTypes::Reflect101, BorderTypes::Reflect101);
        assert_ne!(base, reflected_deriv);
        // `pyr_border` must reach the image sampler.
        let replicated_image = track_borders(BorderTypes::Replicate, BorderTypes::Constant);
        assert_ne!(base, replicated_image);
    }

    #[test]
    fn test_lk_prebuilt_rejects_malformed_pyramids() {
        let valid = reusable_pyramid(&reusable_texture(19, 21, 0), Size2i::new(3, 3), true, 2);
        let mut invalid = Vec::new();
        let mut add = |change: fn(&mut OpticalFlowPyramid)| {
            let mut p = valid.clone();
            change(&mut p);
            invalid.push(p);
        };
        add(|p| p.levels.clear());
        add(|p| {
            p.dx.pop();
        });
        add(|p| p.dy.clear());
        add(|p| p.dx.push(p.dx[0].clone()));
        add(|p| p.levels[0] = Matrix::new(0, 11, 1));
        add(|p| p.levels[0].channels = 2);
        add(|p| {
            p.levels[0].data.pop();
        });
        add(|p| p.levels[0].rows = usize::MAX);
        add(|p| p.levels[1] = Matrix::new(4, 6, 1)); // Must be 5x6.
        add(|p| p.dx[0] = Matrix::new(11, 9, 1)); // Same area, wrong shape.
        add(|p| p.dy[0].channels = 2);
        add(|p| {
            p.dy[2].data.pop();
        }); // Invalid even if level is unused.
        let check = |prev: &OpticalFlowPyramid, next: &OpticalFlowPyramid| {
            calc_optical_flow_pyramid_lk_with_pyramids(
                prev,
                next,
                &[],
                None,
                Size2i::new(3, 3),
                0,
                TermCriteria::new(TermType::Count, 1, 0.0),
                0,
                1e-4,
            )
        };
        for pyramid in invalid {
            assert!(check(&pyramid, &valid).is_err());
            assert!(check(&valid, &pyramid).is_err());
        }
        let other = reusable_pyramid(&reusable_texture(11, 9, 0), Size2i::new(3, 3), false, 0);
        assert!(check(&valid, &other).is_err());
        let mut repeated =
            reusable_pyramid(&reusable_texture(1, 1, 0), Size2i::new(3, 3), false, 0);
        repeated.levels.push(repeated.levels[0].clone());
        assert!(check(&repeated, &repeated).is_err());
        assert_eq!(check(&valid, &valid).unwrap(), (vec![], vec![], vec![]));
    }

    #[test]
    fn test_lk_prebuilt_validates_tracking_arguments() {
        let pyramid = reusable_pyramid(&reusable_texture(5, 5, 0), Size2i::new(3, 3), true, 0);
        let points = [Point2f::new(2.0, 2.0)];
        let run = |win, initial, flags| {
            calc_optical_flow_pyramid_lk_with_pyramids(
                &pyramid,
                &pyramid,
                &points,
                initial,
                win,
                0,
                TermCriteria::new(TermType::Count, 1, 0.0),
                flags,
                1e-4,
            )
        };
        assert!(run(Size2i::new(2, 3), None, 0).is_err());
        assert!(run(Size2i::new(3, -1), None, 0).is_err());
        assert!(run(Size2i::new(3, 3), Some(&[]), OPTFLOW_USE_INITIAL_FLOW).is_err());
        assert!(run(Size2i::new(3, 3), Some(&[]), 0).is_ok());
        assert_same_flow(
            &run(Size2i::new(3, 3), None, 0).unwrap(),
            &run(Size2i::new(3, 3), None, OPTFLOW_USE_INITIAL_FLOW).unwrap(),
        );
    }

    #[test]
    fn test_build_pyramid_rejects_invalid_buffers_and_bounds_depth() {
        let image = reusable_texture(3, 3, 0);
        let build = |image, win, depth| {
            build_optical_flow_pyramid(
                image,
                win,
                depth,
                false,
                BorderTypes::Reflect101,
                BorderTypes::Reflect101,
            )
        };
        assert!(build(&image, Size2i::new(2, 3), 0).is_err()); // winSize must be > 2
        assert!(build(&image, Size2i::new(3, -1), 0).is_err());
        let empty = Matrix::new(0, 0, 1);
        assert!(build(&empty, Size2i::new(3, 3), 0).is_err());
        let mut malformed = image.clone();
        malformed.data.pop();
        assert!(build(&malformed, Size2i::new(3, 3), 0).is_err());
        // OpenCV's cutoff caps the depth even for usize::MAX: 9x9 -> 5x5 and
        // ceil(5 / 2) = 3 is not strictly larger than the 3x3 window.
        let bigger = reusable_texture(9, 9, 0);
        let pyramid = build(&bigger, Size2i::new(3, 3), usize::MAX).unwrap();
        assert_eq!(pyramid.levels.len(), 2);
    }

    // Independent OpenCV 4.10.0 references measured with cpp_ref/.venv:
    // opencv-contrib-python 4.10.0.84, IPP/OpenCL disabled, one CPU thread;
    // getBuildInformation(): "Version control: 4.10.0-dirty".
    // Every case uses reusable_texture(9, 9, 0), whose integer formula is
    // (17*x + 13*y + 3*x*y) % 251, and minEigThreshold=1e-4.
    // Python cannot pass vector<Mat> to calcOpticalFlowPyrLK. For asymmetric
    // borders, copyMakeBorder pads each image by 8 using its own border, then
    // raw LK runs at maxLevel=0 with points/guesses translated by (+8,+8).
    // Count=0 isolates MAE (the gradient values do not affect it). Count=1
    // uses a template wholly inside the original image, so its Scharr values
    // equal the unpadded template's. All final target windows fit the original
    // allowed padding. Thus these fixtures do not depend on extra gradients
    // or the enlarged search bounds of the explicitly padded reference images.

    // miri: Twelve border/derivative combinations repeatedly build and sample pyramids.
    // Keep this numeric regression in ordinary tests; small validation, borrowing,
    // sampler-boundary tests and imgproc::test_scharr retain Miri coverage.
    #[cfg_attr(miri, ignore)]
    #[test]
    fn test_lk_opencv_asymmetric_borders_mae() {
        let image = reusable_texture(9, 9, 0);
        let win = Size2i::new(5, 5);
        let points = [
            Point2f::new(0.0, 0.0),
            Point2f::new(8.0, 8.0),
            Point2f::new(0.25, 0.5),
        ];
        for (other, expected) in [
            (BorderTypes::Constant, [28.44, 53.56, 24.47]),
            (BorderTypes::Replicate, [21.24, 43.56, 16.55]),
            (BorderTypes::Wrap, [66.4, 30.32, 62.66]),
        ] {
            for (prev_border, next_border) in [
                (BorderTypes::Reflect101, other),
                (other, BorderTypes::Reflect101),
            ] {
                for derivatives in [false, true] {
                    let build = |border| {
                        build_optical_flow_pyramid(
                            &image,
                            win,
                            0,
                            derivatives,
                            border,
                            BorderTypes::Constant,
                        )
                        .unwrap()
                    };
                    let result = calc_optical_flow_pyramid_lk_with_pyramids(
                        &build(prev_border),
                        &build(next_border),
                        &points,
                        None,
                        win,
                        0,
                        TermCriteria::new(TermType::Count, 0, 0.0),
                        0,
                        1e-4,
                    )
                    .unwrap();
                    assert_eq!(result.1, vec![1; 3]);
                    assert_eq!(result.0, points);
                    for (actual, reference) in result.2.iter().zip(expected) {
                        // Integer/quarter-pixel samples are exact on OpenCV's
                        // x32 intensity scale; only f32 summation can differ.
                        assert!(
                            (actual - reference).abs() < 1e-5,
                            "{prev_border:?} -> {next_border:?}: {actual} vs {reference}"
                        );
                    }
                }
            }
        }
    }

    // miri: Multiple border fixtures exercise full preprocessing and numerical LK steps.
    // Keep this numeric regression in ordinary tests; small validation, borrowing,
    // sampler-boundary tests and imgproc::test_scharr retain Miri coverage.
    #[cfg_attr(miri, ignore)]
    #[test]
    fn test_lk_opencv_asymmetric_borders_step() {
        // One Newton step with an interior template and fractional target
        // guesses exercises the scalar/SIMD mismatch samplers, not just MAE.
        let image = reusable_texture(9, 9, 0);
        let win = Size2i::new(5, 5);
        let points = [Point2f::new(4.0, 4.0); 2];
        let guesses = [Point2f::new(0.25, 0.5), Point2f::new(8.25, 8.5)];
        for (prev_border, next_border, expected) in [
            (
                BorderTypes::Reflect101,
                BorderTypes::Constant,
                [
                    (-0.23009062, 2.2676878, 127.98125),
                    (7.2506332, 9.703224, 117.44375),
                ],
            ),
            (
                BorderTypes::Reflect101,
                BorderTypes::Replicate,
                [
                    (-0.27146053, 2.1477776, 116.19375),
                    (8.652649, 8.673058, 38.36875),
                ],
            ),
            (
                BorderTypes::Reflect101,
                BorderTypes::Wrap,
                [
                    (-0.9690957, 1.3171539, 64.1325),
                    (8.073093, 8.093981, 39.5125),
                ],
            ),
            (
                BorderTypes::Constant,
                BorderTypes::Reflect101,
                [
                    (-0.43229485, 1.9961214, 98.3675),
                    (7.739274, 9.0620575, 63.10625),
                ],
            ),
        ] {
            let build = |border| {
                build_optical_flow_pyramid(&image, win, 0, true, border, BorderTypes::Constant)
                    .unwrap()
            };
            let result = calc_optical_flow_pyramid_lk_with_pyramids(
                &build(prev_border),
                &build(next_border),
                &points,
                Some(&guesses),
                win,
                0,
                TermCriteria::new(TermType::Count, 1, 0.0),
                OPTFLOW_USE_INITIAL_FLOW,
                1e-4,
            )
            .unwrap();
            assert_eq!(result.1, vec![1; 2]);
            for (i, (x, y, error)) in expected.into_iter().enumerate() {
                assert!(
                    (result.0[i].x - x).abs() < 1e-4 && (result.0[i].y - y).abs() < 1e-4,
                    "{prev_border:?} -> {next_border:?}: {:?} vs ({x}, {y})",
                    result.0[i]
                );
                // Both implementations now use quantized samples. The Python
                // reference shifts coordinates by its explicitly padded ROI.
                assert!(
                    (result.2[i] - error).abs() < 1e-5,
                    "{} vs {error}",
                    result.2[i]
                );
            }
        }
    }

    // miri: Ten border combinations rebuild image and Scharr pyramids for numeric comparisons.
    // Keep this numeric regression in ordinary tests; small validation, borrowing,
    // sampler-boundary tests and imgproc::test_scharr retain Miri coverage.
    #[cfg_attr(miri, ignore)]
    #[test]
    fn test_build_pyramid_opencv_padding_does_not_change_pixels() {
        // cv2.buildOpticalFlowPyramid(image, (3,3), 8, withDerivatives=True,
        //     pyrBorder=border, derivBorder=deriv_border) returns these same
        // level-1 pixels and Scharr components for every border below.
        // The generic pyrDown path always uses Reflect101; pyrBorder only
        // pads the resulting level:
        // https://github.com/opencv/opencv/blob/4.10.0/modules/video/src/lkpyramid.cpp#L786-L791
        let image = reusable_texture(9, 9, 0);
        let pixels = [
            24, 48, 87, 125, 149, 43, 72, 118, 159, 179, 74, 110, 159, 139, 101, 104, 147, 154, 77,
            83, 123, 166, 136, 86, 124,
        ];
        let dx = [
            0, 1080, 1292, 986, 0, 0, 1194, 1188, 622, 0, 0, 1225, 341, -610, 0, 0, 794, -853,
            -920, 0, 0, 430, -1220, -546, 0,
        ];
        let dy = [
            0, 0, 0, 0, 0, 872, 986, 948, 212, -396, 1060, 1041, 339, -1000, -1452, 826, 638, -221,
            -530, -88, 0, 0, 0, 0, 0,
        ];
        for border in [
            BorderTypes::Constant,
            BorderTypes::Replicate,
            BorderTypes::Reflect,
            BorderTypes::Reflect101,
            BorderTypes::Wrap,
        ] {
            for deriv_border in [BorderTypes::Constant, BorderTypes::Reflect101] {
                let p = build_optical_flow_pyramid(
                    &image,
                    Size2i::new(3, 3),
                    8,
                    true,
                    border,
                    deriv_border,
                )
                .unwrap();
                assert_eq!(p.levels.len(), 2);
                assert_eq!((p.levels[1].rows, p.levels[1].cols), (5, 5));
                assert_eq!(p.pyr_border, border);
                assert_eq!(p.deriv_border, deriv_border);
                for (matrix, reference) in [(&p.levels[1], pixels), (&p.dx[1], dx), (&p.dy[1], dy)]
                {
                    assert_eq!(
                        matrix.data,
                        reference.map(|v| v as f32),
                        "{border:?} / {deriv_border:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_lk_opencv_final_bounds() {
        // Raw cv2.calcOpticalFlowPyrLK, no explicit padding: preserve the
        // original image bounds. The final MAE gate is flag-dependent:
        // https://github.com/opencv/opencv/blob/4.10.0/modules/video/src/lkpyramid.cpp#L683-L698
        let image = reusable_texture(9, 9, 0);
        let win = Size2i::new(5, 5);
        let point = Point2f::new(4.0, 4.0);
        let pyramid = reusable_pyramid(&image, win, true, 0);
        for (guess, count, mae_status) in [
            (Point2f::new(100.0, 4.0), 0, 0),
            (Point2f::new(4.0, 100.0), 0, 0),
            (Point2f::new(-3.0, 4.0), 0, 1),
            (Point2f::new(-3.01, 4.0), 0, 0),
            (Point2f::new(10.99, 4.0), 0, 1),
            (Point2f::new(11.0, 4.0), 0, 0),
            // The initial window is valid; the ONLY iteration leaves it.
            // cv2 nextPt=(-3.8660216,-2.6718235), status=0 for MAE, 1 for eigenvalues.
            (Point2f::new(-3.0, -3.0), 1, 0),
        ] {
            for eigenvalues in [false, true] {
                let flags = OPTFLOW_USE_INITIAL_FLOW
                    | if eigenvalues {
                        OPTFLOW_LK_GET_MIN_EIGENVALS
                    } else {
                        0
                    };
                let criteria = TermCriteria::new(TermType::Count, count, 0.0);
                let raw = calc_optical_flow_pyramid_lk(
                    &image,
                    &image,
                    &[point],
                    Some(&[guess]),
                    win,
                    0,
                    criteria,
                    flags,
                    1e-4,
                )
                .unwrap();
                let cached = calc_optical_flow_pyramid_lk_with_pyramids(
                    &pyramid,
                    &pyramid,
                    &[point],
                    Some(&[guess]),
                    win,
                    0,
                    criteria,
                    flags,
                    1e-4,
                )
                .unwrap();
                let status = if eigenvalues { 1 } else { mae_status };
                for result in [&raw, &cached] {
                    assert_eq!(
                        result.1,
                        vec![status],
                        "{guess:?}, count={count}, eigenvalues={eigenvalues}"
                    );
                    if eigenvalues {
                        assert!((result.2[0] - 0.11571938).abs() < 1e-7);
                        if count == 1 {
                            assert!((result.0[0].x + 3.8660216).abs() < 1e-5);
                            assert!((result.0[0].y + 2.6718235).abs() < 1e-5);
                        } else {
                            assert!((result.0[0].x - guess.x).abs() < 1e-6);
                            assert!((result.0[0].y - guess.y).abs() < 1e-6);
                        }
                    }
                }
            }
        }
    }
    /// COUNT/EPS normalization is observable even before patch sampling.
    #[test]
    fn test_lk_opencv_criteria_limits() {
        for (kind, count, epsilon, expected_count, expected_epsilon) in [
            (TermType::Count, -7, 999.0, 0, 0.0001),
            (TermType::Count, 101, -2.0, 100, 0.0001),
            (TermType::Eps, -7, -2.0, 30, 0.0),
            (TermType::Eps, 999, 11.0, 30, 100.0),
            (TermType::Both, 0, 0.5, 0, 0.25),
            (TermType::Both, 100, 10.0, 100, 100.0),
        ] {
            assert_eq!(
                normalize_lk_criteria(TermCriteria::new(kind, count, epsilon)),
                (expected_count, expected_epsilon)
            );
        }
        assert!(
            normalize_lk_criteria(TermCriteria::new(TermType::Both, 2, f64::NAN))
                .1
                .is_nan()
        );
    }

    /// A step exactly on the threshold must stop before another sample is read.
    /// Zero epsilon must also stop on a zero step (not wait for oscillation).
    #[test]
    fn test_lk_opencv_inclusive_convergence() {
        // 0.1f32 squared in f64 is below the third threshold; a f32
        // dot product rounds above it. OpenCV explicitly uses Point2f::ddot.
        for (step, epsilon) in [(1.0, 1.0), (0.0, 0.0), (0.1, 0.0100000005)] {
            let mut calls = 0;
            let (x, y, tracked) =
                lk_iterate(1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 4, epsilon, None, |_, _| {
                    calls += 1;
                    if calls == 1 {
                        (step, 0.0)
                    } else {
                        (100.0, 100.0)
                    }
                });
            assert_eq!(calls, 1);
            assert_eq!((x, y, tracked), (step, 0.0, true));
        }
    }

    /// cvRound weights use ties-to-even, while CV_DESCALE rounds half upward
    /// even for negative gradients; substituting float::round changes both.
    #[test]
    fn test_lk_opencv_fixed_point_halfway_samples() {
        let image = Matrix::from_vec(2, 2, 1, vec![0.0, 255.0, 0.0, 255.0]);
        // 0.5/16384 rounds down to an even weight; 1.5/16384 rounds up.
        assert_eq!(
            LkPatch::new(0.5 / 16384.0, 0.0).sample(&image, 0, 0, BorderTypes::Constant, 9),
            0.0
        );
        assert_eq!(
            LkPatch::new(1.5 / 16384.0, 0.0).sample(&image, 0, 0, BorderTypes::Constant, 9),
            1.0
        );
        let gradient = Matrix::from_vec(2, 2, 1, vec![-1.0, 0.0, -2.0, -1.0]);
        assert_eq!(
            LkPatch::new(0.5, 0.0).sample(&gradient, 0, 0, BorderTypes::Constant, 14),
            0.0
        );
        assert_eq!(
            LkPatch::new(0.5, 1.0).sample(&gradient, 0, 0, BorderTypes::Constant, 14),
            -1.0
        );
    }

    #[test]
    fn test_lk_prebuilt_rejects_non_opencv_numeric_values() {
        let image = reusable_texture(9, 9, 0);
        let win = Size2i::new(5, 5);
        let good = reusable_pyramid(&image, win, true, 0);
        for value in [-1.0, 256.0, 0.5, f32::NAN, f32::INFINITY] {
            let mut bad = good.clone();
            bad.levels[0].data[0] = value;
            assert!(calc_optical_flow_pyramid_lk_with_pyramids(
                &bad,
                &good,
                &[Point2f::new(4.0, 4.0)],
                None,
                win,
                0,
                TermCriteria::new(TermType::Count, 0, 0.0),
                0,
                1e-4
            )
            .is_err());
        }
        for value in [-32769.0, 32768.0, -0.5, f32::NAN, f32::INFINITY] {
            for x_component in [false, true] {
                let mut bad = good.clone();
                if x_component {
                    bad.dx[0].data[0] = value;
                } else {
                    bad.dy[0].data[0] = value;
                }
                assert!(calc_optical_flow_pyramid_lk_with_pyramids(
                    &bad,
                    &good,
                    &[Point2f::new(4.0, 4.0)],
                    None,
                    win,
                    0,
                    TermCriteria::new(TermType::Count, 0, 0.0),
                    0,
                    1e-4
                )
                .is_err());
            }
        }
    }

    // Reference for the following public-API cases: unmodified OpenCV 4.10.0
    // (71d3237a093b60a27601c20e9ee6c3e52154e8b1), built out of tree with
    // CV_DISABLE_OPTIMIZATION=ON, CV_ENABLE_INTRINSICS=OFF, WITH_IPP=OFF,
    // WITH_OPENCL=OFF and -ffp-contract=off. No reference runtime is needed.
    // The ordinary float CPU path is the oracle, rather than a platform SIMD
    // reduction. Calls use minEigThreshold=1e-4; the 33x49 texture is
    // (17*x + 13*y + 3*x*y) % 251, shifted right by one with replicated x=0.
    // Source: https://github.com/opencv/opencv/blob/4.10.0/modules/video/src/lkpyramid.cpp#L183-L722
    // and https://github.com/opencv/opencv/blob/4.10.0/modules/video/src/lkpyramid.cpp#L1364-L1372
    // miri: Many termination fixtures run raw, image-only, and derivative-pyramid LK paths.
    // Keep this numeric regression in ordinary tests; small validation, borrowing,
    // sampler-boundary tests and imgproc::test_scharr retain Miri coverage.
    #[cfg_attr(miri, ignore)]
    #[test]
    fn test_lk_opencv_termination_reference() {
        let prev = reusable_texture(33, 49, 0);
        let next = reusable_texture(33, 49, 1);
        let win = Size2i::new(5, 5);
        // Count-only default epsilon, negative/zero epsilon, negative count,
        // 100-count cap, epsilon-only default count, and epsilon upper cap.
        for (kind, count, epsilon, px, py, x, y, mae) in [
            (
                TermType::Count,
                30,
                99.0,
                2.25,
                2.5,
                3.7242084,
                1.9445041,
                2.255,
            ),
            (
                TermType::Both,
                30,
                0.0,
                2.25,
                2.5,
                3.7224483,
                1.9461701,
                2.2525,
            ),
            (
                TermType::Both,
                30,
                -0.5,
                2.25,
                2.5,
                3.7224483,
                1.9461701,
                2.2525,
            ),
            (TermType::Count, -3, 0.0, 2.25, 2.5, 2.25, 2.5, 20.825),
            (TermType::Count, 0, 0.0, 2.25, 2.5, 2.25, 2.5, 20.825),
            (
                TermType::Eps,
                1,
                0.03,
                2.25,
                2.5,
                3.3465457,
                2.3815918,
                0.53125,
            ),
            (
                TermType::Both,
                30,
                0.03,
                2.25,
                2.5,
                3.3465457,
                2.3815918,
                0.53125,
            ),
            (
                TermType::Both,
                30,
                1e+01,
                2.25,
                2.5,
                3.3451042,
                2.4076617,
                0.60875,
            ),
            (
                TermType::Both,
                30,
                2e+01,
                2.25,
                2.5,
                3.3451042,
                2.4076617,
                0.60875,
            ),
            (
                TermType::Count,
                100,
                0.0,
                8.125,
                14.375,
                9.3683815,
                13.540901,
                24.81125,
            ),
            (
                TermType::Count,
                120,
                0.0,
                8.125,
                14.375,
                9.3683815,
                13.540901,
                24.81125,
            ),
            (
                TermType::Eps,
                1,
                0.03,
                8.125,
                14.375,
                9.188091,
                14.111875,
                10.82375,
            ),
            (
                TermType::Both,
                30,
                0.03,
                8.125,
                14.375,
                9.188091,
                14.111875,
                10.82375,
            ),
        ] {
            let criteria = TermCriteria::new(kind, count, epsilon);
            let point = [Point2f::new(px, py)];
            let raw =
                calc_optical_flow_pyramid_lk(&prev, &next, &point, None, win, 0, criteria, 0, 1e-4)
                    .unwrap();
            for actual in [
                raw,
                calc_optical_flow_pyramid_lk_with_pyramids(
                    &reusable_pyramid(&prev, win, false, 0),
                    &reusable_pyramid(&next, win, false, 0),
                    &point,
                    None,
                    win,
                    0,
                    criteria,
                    0,
                    1e-4,
                )
                .unwrap(),
                calc_optical_flow_pyramid_lk_with_pyramids(
                    &reusable_pyramid(&prev, win, true, 0),
                    &reusable_pyramid(&next, win, true, 0),
                    &point,
                    None,
                    win,
                    0,
                    criteria,
                    0,
                    1e-4,
                )
                .unwrap(),
            ] {
                assert_eq!(actual.1, vec![1]);
                assert!(
                    (actual.0[0].x - x).abs() <= 2e-6 && (actual.0[0].y - y).abs() <= 2e-6,
                    "{kind:?}/{count}/{epsilon}: {:?} vs ({x},{y})",
                    actual.0[0]
                );
                assert!(
                    (actual.2[0] - mae).abs() <= 2e-6,
                    "{} vs {mae}",
                    actual.2[0]
                );
            }
        }
    }

    // miri: Window, depth, iteration, and error-mode combinations repeat numerical tracking.
    // Keep this numeric regression in ordinary tests; small validation, borrowing,
    // sampler-boundary tests and imgproc::test_scharr retain Miri coverage.
    #[cfg_attr(miri, ignore)]
    #[test]
    fn test_lk_opencv_quantized_patch_reference() {
        let prev = reusable_texture(33, 49, 0);
        let next = reusable_texture(33, 49, 1);
        // Odd and even rectangular windows, multiple levels, image borders
        // different on each input, and reflected supplied derivatives. These
        // prebuilt cases were measured with the actual C++ vector<Mat> API.
        for (
            width,
            height,
            depth,
            px,
            py,
            gx,
            gy,
            prev_border,
            next_border,
            deriv_border,
            derivatives,
            expected,
        ) in [
            (
                5,
                5,
                0,
                8.12345,
                14.54321,
                9.875,
                13.15,
                BorderTypes::Reflect101,
                BorderTypes::Reflect101,
                BorderTypes::Constant,
                true,
                [
                    (9.875, 13.15, 1, 23.77125, 0.12518662),
                    (9.413567, 14.61436, 1, 23.125, 0.12518662),
                    (9.217219, 14.373382, 1, 5.695, 0.12518662),
                ],
            ),
            (
                4,
                6,
                3,
                20.3333,
                15.6667,
                21.9876,
                14.321,
                BorderTypes::Reflect101,
                BorderTypes::Reflect101,
                BorderTypes::Constant,
                true,
                [
                    (21.9876, 14.321, 1, 44.802082, 0.19799614),
                    (21.664814, 14.663207, 1, 57.795574, 0.19799614),
                    (21.341873, 15.637011, 1, 2.6276042, 0.19799614),
                ],
            ),
            (
                5,
                5,
                2,
                0.33333,
                0.66667,
                1.4,
                -0.4,
                BorderTypes::Constant,
                BorderTypes::Replicate,
                BorderTypes::Reflect101,
                true,
                [
                    (1.4, -0.4, 1, 10.805, 0.014548969),
                    (-0.5400667, -6.8689327, 0, 0.0, 0.0),
                    (0.71386445, 0.39554727, 1, 11.175, 0.014548969),
                ],
            ),
            (
                5,
                5,
                2,
                46.2,
                30.8,
                47.3,
                30.1,
                BorderTypes::Wrap,
                BorderTypes::Constant,
                BorderTypes::Constant,
                false,
                [
                    (47.3, 30.1, 1, 64.03375, 0.1413692),
                    (51.066822, 121.09149, 0, 0.0, 0.0),
                    (51.066822, 121.09149, 0, 0.0, 0.0),
                ],
            ),
        ] {
            let win = Size2i::new(width, height);
            let a = build_optical_flow_pyramid(
                &prev,
                win,
                depth as usize,
                derivatives,
                prev_border,
                deriv_border,
            )
            .unwrap();
            let b = build_optical_flow_pyramid(
                &next,
                win,
                depth as usize,
                derivatives,
                next_border,
                deriv_border,
            )
            .unwrap();
            let points = [Point2f::new(px, py)];
            let guesses = [Point2f::new(gx, gy)];
            for (count, (x, y, status, mae, eigen)) in [0, 1, 20].into_iter().zip(expected) {
                for (error_flag, error) in [(0, mae), (OPTFLOW_LK_GET_MIN_EIGENVALS, eigen)] {
                    let flags = OPTFLOW_USE_INITIAL_FLOW | error_flag;
                    let criteria = TermCriteria::new(TermType::Both, count, 0.03);
                    let actual = calc_optical_flow_pyramid_lk_with_pyramids(
                        &a,
                        &b,
                        &points,
                        Some(&guesses),
                        win,
                        depth,
                        criteria,
                        flags,
                        1e-4,
                    )
                    .unwrap();
                    assert_eq!(actual.1, vec![status]);
                    if status == 1 {
                        assert!(
                            (actual.0[0].x - x).abs() <= 2e-6 && (actual.0[0].y - y).abs() <= 2e-6,
                            "{width}x{height}/{count}/{flags}: {:?} vs ({x},{y})",
                            actual.0[0]
                        );
                        assert!(
                            (actual.2[0] - error).abs() <= 2e-6,
                            "{} vs {error}",
                            actual.2[0]
                        );
                    }
                    if prev_border == BorderTypes::Reflect101
                        && next_border == BorderTypes::Reflect101
                        && deriv_border == BorderTypes::Constant
                    {
                        let raw = calc_optical_flow_pyramid_lk(
                            &prev,
                            &next,
                            &points,
                            Some(&guesses),
                            win,
                            depth,
                            criteria,
                            flags,
                            1e-4,
                        )
                        .unwrap();
                        assert_same_flow(&actual, &raw);
                    }
                }
            }
        }
    }
    /// Generic OpenCV accumulates H from the interpolated int, but stores
    /// derivatives as short before mismatch accumulation. A residual weight
    /// of -1 can put a custom i16 derivative just beyond the short limit.
    /// Measured with the same C++ build as the other numeric references.
    // miri: Six numerical fixtures exercise custom derivatives and repeated LK iterations.
    // Keep this numeric regression in ordinary tests; small validation, borrowing,
    // sampler-boundary tests and imgproc::test_scharr retain Miri coverage.
    #[cfg_attr(miri, ignore)]
    #[test]
    fn test_lk_opencv_custom_i16_patch_storage() {
        let win = Size2i::new(5, 5);
        let mut prev = reusable_pyramid(&reusable_texture(9, 9, 0), win, true, 0);
        let next = reusable_pyramid(&reusable_texture(9, 9, 1), win, true, 0);
        for y in 0..9i32 {
            for x in 0..9i32 {
                let i = (y * 9 + x) as usize;
                prev.dx[0].data[i] = if x % 2 == 1 && y % 2 == 1 {
                    -32768.0
                } else {
                    32767.0
                };
                prev.dy[0].data[i] = ((x * 73 - y * 91) % 600) as f32;
            }
        }
        let points = [Point2f::new(2.0000978, 2.0001)];
        let guesses = [Point2f::new(3.12345, 2.54321)];
        for (count, x, y, mae) in [
            (0, 3.12345, 2.54321, 13.3625),
            (1, 3.1242523, 2.9136558, 20.55625),
            (20, 3.1392732, 7.592804, 80.36),
        ] {
            for (flag, error) in [(0, mae), (OPTFLOW_LK_GET_MIN_EIGENVALS, 0.026640626)] {
                let actual = calc_optical_flow_pyramid_lk_with_pyramids(
                    &prev,
                    &next,
                    &points,
                    Some(&guesses),
                    win,
                    0,
                    TermCriteria::new(TermType::Count, count, 0.0),
                    OPTFLOW_USE_INITIAL_FLOW | flag,
                    1e-4,
                )
                .unwrap();
                assert_eq!(actual.1, vec![1]);
                assert!(
                    (actual.0[0].x - x).abs() <= 2e-6 && (actual.0[0].y - y).abs() <= 2e-6,
                    "{count}: {:?} vs ({x},{y})",
                    actual.0[0]
                );
                assert!(
                    (actual.2[0] - error).abs() <= 2e-6,
                    "{} vs {error}",
                    actual.2[0]
                );
            }
        }
    }

    // ------------------------------------------------------------------
    // D5 (#238): the LK pyramid is built on u8 and must stay byte-identical
    // ------------------------------------------------------------------

    /// Dev's LK pyramid applied `pyr_down::<f32>` to the converted image, and that
    /// `pyr_down` summed the 5x5 binomial in f64 and rounded `sum / 256` to an integer
    /// (`f64::round`, Reflect101 borders). This is a test-local copy of that formula, so the
    /// oracle does not depend on the library code that changed.
    fn dev_rounded_f32_pyr_down(src: &Matrix<f32>) -> Matrix<f32> {
        use crate::core::utils::border_interpolate;
        let (rows, cols) = (src.rows, src.cols);
        let (dst_rows, dst_cols) = (rows.div_ceil(2), cols.div_ceil(2));
        let w = [1.0f64, 4.0, 6.0, 4.0, 1.0];
        let at = |r: i32, c: i32| -> f64 {
            let r = border_interpolate(r, rows as i32, BorderTypes::Reflect101) as usize;
            let c = border_interpolate(c, cols as i32, BorderTypes::Reflect101) as usize;
            f64::from(src.data[r * cols + c])
        };
        let mut data = Vec::with_capacity(dst_rows * dst_cols);
        for dr in 0..dst_rows as i32 {
            for dc in 0..dst_cols as i32 {
                let mut sum = 0.0f64;
                for (ky, wy) in w.iter().enumerate() {
                    let mut h = 0.0f64;
                    for (kx, wx) in w.iter().enumerate() {
                        h += at(2 * dr + ky as i32 - 2, 2 * dc + kx as i32 - 2) * wx;
                    }
                    sum += h * wy;
                }
                data.push((sum / 256.0).round() as f32);
            }
        }
        Matrix::from_vec(dst_rows, dst_cols, 1, data)
    }

    /// Levels the old way: convert to f32, then the rounded f32 `pyr_down` with the
    /// `buildOpticalFlowPyramid` level cutoff.
    fn dev_lk_levels(img: &Matrix<u8>, win: Size2i, max_level: usize) -> Vec<Matrix<f32>> {
        let mut levels = vec![img.convert_to::<f32>().unwrap()];
        for _ in 0..max_level {
            let prev = levels.last().unwrap();
            if prev.rows.div_ceil(2) <= win.height as usize
                || prev.cols.div_ceil(2) <= win.width as usize
            {
                break;
            }
            let next = dev_rounded_f32_pyr_down(prev);
            levels.push(next);
        }
        levels
    }

    #[test]
    fn test_lk_pyramid_on_u8_is_byte_identical_to_the_rounded_f32_levels() {
        let mut seed = 0x9e37_79b9u32;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            (seed >> 24) as u8
        };
        for (rows, cols, win, max_level) in [
            (37, 29, 3, 1),
            (37, 29, 3, 4),
            (29, 37, 3, 4),
            (64, 48, 3, 5),
            (64, 48, 7, 5),
            (33, 33, 3, 0),
            (33, 33, 3, 3),
            (8, 9, 3, 2),
        ] {
            let data: Vec<u8> = (0..rows * cols).map(|_| next()).collect();
            let img = Matrix::from_vec(rows, cols, 1, data);
            let win = Size2i::new(win, win);
            let pyr = build_optical_flow_pyramid(
                &img,
                win,
                max_level,
                false,
                BorderTypes::Reflect101,
                BorderTypes::Constant,
            )
            .unwrap();
            let expected = dev_lk_levels(&img, win, max_level);
            assert_eq!(
                pyr.levels.len(),
                expected.len(),
                "{rows}x{cols} max_level {max_level}"
            );
            for (i, (got, want)) in pyr.levels.iter().zip(&expected).enumerate() {
                assert_eq!((got.rows, got.cols), (want.rows, want.cols), "level {i}");
                let same = got
                    .data
                    .iter()
                    .zip(&want.data)
                    .all(|(a, b)| a.to_bits() == b.to_bits());
                assert!(
                    same,
                    "{rows}x{cols} max_level {max_level}: level {i} differs"
                );
            }
        }
    }
}
