#![cfg(target_arch = "wasm32")]

use purecv_wasm::{
    bilateral_filter, calc_back_project_non_uniform, calc_back_project_uniform, calc_hist_uniform,
    compare_hist, equalize_hist, find_homography_wasm, hist_cmp_bhattacharyya, hist_cmp_chisqr,
    hist_cmp_chisqr_alt, hist_cmp_correl, hist_cmp_intersect, hist_cmp_kl_div, median_blur,
    rodrigues_wasm, solve_pnp_wasm, Mat, MatVector, Point2fVector, Point3fVector, WasmClahe,
};
use purecv_wasm::{canny, wasm_build_pyramid, wasm_pyr_down, wasm_pyr_up};
use wasm_bindgen_test::*;

#[wasm_bindgen_test]
fn test_rodrigues() {
    let src_data = vec![0.0, 0.0, 0.0];
    let mut src = Mat::from_f64_data(3, 1, 1, &src_data).unwrap();

    let dst_data = vec![0.0; 9];
    let mut dst = Mat::from_f64_data(3, 3, 1, &dst_data).unwrap();

    rodrigues_wasm(&src, &mut dst).unwrap();

    let dst_array = dst.data_f64().unwrap();
    assert_eq!(dst_array[0], 1.0);
    assert_eq!(dst_array[4], 1.0);
    assert_eq!(dst_array[8], 1.0);
}

fn rvec_to_rmat(rx: f64, ry: f64, rz: f64) -> [f64; 9] {
    let theta = (rx * rx + ry * ry + rz * rz).sqrt();
    if theta < 1e-8 {
        return [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    }
    let c = theta.cos();
    let s = theta.sin();
    let c1 = 1.0 - c;
    let itheta = 1.0 / theta;
    let x = rx * itheta;
    let y = ry * itheta;
    let z = rz * itheta;
    [
        c + x * x * c1,
        x * y * c1 - z * s,
        x * z * c1 + y * s,
        y * x * c1 + z * s,
        c + y * y * c1,
        y * z * c1 - x * s,
        z * x * c1 - y * s,
        z * y * c1 + x * s,
        c + z * z * c1,
    ]
}

#[wasm_bindgen_test]
fn test_solve_pnp() {
    let rvec_true = [0.1, 0.05, 0.02];
    let tvec_true = [0.0, 0.0, 5.0];
    let k = [800.0, 0.0, 320.0, 0.0, 800.0, 240.0, 0.0, 0.0, 1.0];
    let r = rvec_to_rmat(rvec_true[0], rvec_true[1], rvec_true[2]);

    let raw_obj = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.5, 0.5, 0.5],
        [-0.5, 0.3, 0.2],
    ];

    let mut obj_points = Point3fVector::new();
    let mut img_points = Point2fVector::new();

    for p in &raw_obj {
        obj_points.push(p[0] as f32, p[1] as f32, p[2] as f32);
        let cx = r[0] * p[0] + r[1] * p[1] + r[2] * p[2] + tvec_true[0];
        let cy = r[3] * p[0] + r[4] * p[1] + r[5] * p[2] + tvec_true[1];
        let cz = r[6] * p[0] + r[7] * p[1] + r[8] * p[2] + tvec_true[2];
        let u = k[0] * (cx / cz) + k[2];
        let v = k[4] * (cy / cz) + k[5];
        img_points.push(u as f32, v as f32);
    }

    let camera_matrix = Mat::from_f64_data(3, 3, 1, &k).unwrap();

    let mut rvec = Mat::from_f64_data(3, 1, 1, &vec![0.0; 3]).unwrap();
    let mut tvec = Mat::from_f64_data(3, 1, 1, &vec![0.0; 3]).unwrap();

    solve_pnp_wasm(
        &obj_points,
        &img_points,
        &camera_matrix,
        None,
        &mut rvec,
        &mut tvec,
        false,
        0, // Iterative
    )
    .expect("solve_pnp_wasm failed");

    let tvec_data = tvec.data_f64().unwrap();
    assert!((tvec_data[2] - 5.0).abs() < 1e-2);
}

#[wasm_bindgen_test]
fn test_find_homography() {
    let mut src_points = Point2fVector::new();
    src_points.push(0.0, 0.0);
    src_points.push(1.0, 0.0);
    src_points.push(0.0, 1.0);
    src_points.push(1.0, 1.0);

    let mut dst_points = Point2fVector::new();
    dst_points.push(10.0, 10.0);
    dst_points.push(20.0, 10.0);
    dst_points.push(10.0, 20.0);
    dst_points.push(20.0, 20.0);

    let mut h = Mat::from_f64_data(3, 3, 1, &vec![0.0; 9]).unwrap();

    find_homography_wasm(
        &src_points,
        &dst_points,
        8, // Ransac
        3.0,
    )
    .unwrap();
}

#[wasm_bindgen_test]
fn test_equalize_hist() {
    let data = vec![0, 50, 100, 150, 200, 255];
    let src = Mat::from_u8_data(2, 3, 1, &data).unwrap();
    let eq = equalize_hist(&src).unwrap();
    assert_eq!(eq.rows(), 2);
    assert_eq!(eq.cols(), 3);
}

#[wasm_bindgen_test]
fn test_clahe() {
    let data = vec![128u8; 64];
    let src = Mat::from_u8_data(8, 8, 1, &data).unwrap();
    let mut clahe = WasmClahe::new(40.0, 8, 8);
    assert_eq!(clahe.clip_limit(), 40.0);
    clahe.set_clip_limit(20.0);
    assert_eq!(clahe.clip_limit(), 20.0);
    let dst = clahe.apply(&src).unwrap();
    assert_eq!(dst.rows(), 8);
    assert_eq!(dst.cols(), 8);
}

#[wasm_bindgen_test]
fn test_calc_hist_and_compare() {
    let mut mv = MatVector::new();
    let data = vec![0u8, 1, 2, 3, 4, 5, 6, 7];
    let img = Mat::from_u8_data(2, 4, 1, &data).unwrap();
    mv.push(&img);
    assert_eq!(mv.length(), 1);

    let hist_size = vec![4];
    let ranges = vec![0.0, 8.0];
    let channels = vec![0];
    let h1 = calc_hist_uniform(&mv, &channels, None, &hist_size, &ranges, false, None).unwrap();
    assert_eq!(h1.rows(), 4);
    assert_eq!(h1.cols(), 1);

    let score = compare_hist(&h1, &h1, hist_cmp_correl()).unwrap();
    assert!((score - 1.0).abs() < 1e-4);

    // 8 pixel values (0..8) into 4 bins over [0,8) -> 2 pixels per bin.
    assert_eq!(h1.data_f32().unwrap(), vec![2.0, 2.0, 2.0, 2.0]);

    // accumulate=true should add onto existing_hist, not start from zero.
    let h2 = calc_hist_uniform(&mv, &channels, None, &hist_size, &ranges, true, Some(h1)).unwrap();
    assert_eq!(h2.data_f32().unwrap(), vec![4.0, 4.0, 4.0, 4.0]);
}

#[wasm_bindgen_test]
fn test_calc_back_project_2d_shape() {
    // Regression test: calc_back_project_uniform now requires an explicit
    // hist_size, so the flat 8-bin histogram below is correctly treated as
    // a [2, 4] shape rather than guessed (and previously miscomputed as
    // [1, 8]) from its bin count alone.
    let mut mv = MatVector::new();
    let img = Mat::from_u8_data(1, 1, 2, &[1u8, 7]).unwrap();
    mv.push(&img);

    let hist_data: Vec<f32> = vec![10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0];
    let hist = Mat::from_f32_data(8, 1, 1, &hist_data).unwrap();

    let bp = calc_back_project_uniform(&mv, &[0, 1], &[2, 4], &hist, &[0.0, 2.0, 0.0, 8.0], 1.0)
        .unwrap();
    // channel 0 (value 1, range [0,2), 2 bins) -> bin 1
    // channel 1 (value 7, range [0,8), 4 bins)  -> bin 3
    // flat index with strides [4, 1] -> 1*4 + 3 = 7 -> hist.data[7] = 80.0
    assert_eq!(bp.data_u8().unwrap(), vec![80u8]);
}

/// Back-projects `hist` (8 bins over [0, 8)) onto `img` with both bindings; the non-uniform
/// boundaries 0, 1, ..., 8 describe the same bins as the uniform range.
fn back_project_both(img: &Mat, hist: &[f32], scale: f32) -> [Mat; 2] {
    let mut mv = MatVector::new();
    mv.push(img);
    let hist = Mat::from_f32_data(8, 1, 1, hist).unwrap();
    let edges: Vec<f32> = (0..9).map(|v| v as f32).collect();
    let ranges = js_sys::Array::of1(&js_sys::Float32Array::from(&edges[..]));
    [
        calc_back_project_uniform(&mv, &[0], &[8], &hist, &[0.0, 8.0], scale).unwrap(),
        calc_back_project_non_uniform(&mv, &[0], &[8], &hist, ranges, scale).unwrap(),
    ]
}

// Expected values: scripts/opencv_ref/imgproc_color_hist.py, "calc_back_project",
// `u8_ties_negative`.
#[wasm_bindgen_test]
fn test_calc_back_project_u8_image_returns_u8() {
    let img = Mat::from_u8_data(1, 9, 1, &[0u8, 1, 2, 3, 4, 5, 6, 7, 8]).unwrap();
    let hist = [0.5, 1.5, 2.5, 3.5, -0.5, -3.0, 254.5, 300.0];
    for bp in back_project_both(&img, &hist, 1.0) {
        assert!(bp.data_f32().is_err());
        assert_eq!(bp.data_u8().unwrap(), vec![0u8, 2, 2, 4, 0, 0, 254, 255, 0]);
    }
}

// Expected values: scripts/opencv_ref/imgproc_color_hist.py, "calc_back_project",
// `f32_negative`.
#[wasm_bindgen_test]
fn test_calc_back_project_f32_image_returns_f32() {
    let data: Vec<f32> = (0..9).map(|v| v as f32).collect();
    let img = Mat::from_f32_data(1, 9, 1, &data).unwrap();
    let hist = [-2.5, 0.25, 300.5, -1000.0, 0.1, 70000.0, 1.0, -0.75];
    for bp in back_project_both(&img, &hist, 1.5) {
        assert_eq!(
            bp.data_f32().unwrap(),
            vec![-3.75, 0.375, 450.75, -1500.0, 0.15, 105000.0, 1.5, -1.125, 0.0]
        );
    }
}

#[wasm_bindgen_test]
fn test_calc_back_project_mismatched_image_size_error() {
    let mut mv = MatVector::new();
    mv.push(&Mat::from_u8_data(2, 2, 1, &[0u8, 1, 2, 3]).unwrap());
    mv.push(&Mat::from_u8_data(3, 3, 1, &[0u8; 9]).unwrap());

    let hist = Mat::from_f32_data(4, 1, 1, &[1.0, 2.0, 3.0, 4.0]).unwrap();
    assert!(calc_back_project_uniform(&mv, &[0, 1], &[4], &hist, &[0.0, 4.0], 1.0).is_err());
}

#[wasm_bindgen_test]
fn test_calc_hist_multichannel_mask_error() {
    let mut mv = MatVector::new();
    mv.push(&Mat::from_u8_data(2, 2, 1, &[0u8, 1, 2, 3]).unwrap());

    let mask = Mat::from_u8_data(2, 2, 3, &[1u8; 12]).unwrap();
    assert!(calc_hist_uniform(&mv, &[0], Some(mask), &[4], &[0.0, 4.0], false, None).is_err());
}

#[wasm_bindgen_test]
fn test_median_blur_u8_takes_large_kernels() {
    let src = Mat::from_u8_data(9, 9, 1, &[42u8; 81]).unwrap();
    let dst = median_blur(&src, 7).unwrap();
    assert_eq!(dst.data_u8().unwrap(), vec![42u8; 81]);
    let rgb = Mat::from_u8_data(9, 9, 3, &[7u8; 243]).unwrap();
    assert_eq!(
        median_blur(&rgb, 9).unwrap().data_u8().unwrap(),
        vec![7u8; 243]
    );
}

#[wasm_bindgen_test]
fn test_median_blur_ksize_1_copies_and_f32_limits() {
    let data: Vec<u8> = (0..20).collect();
    let src = Mat::from_u8_data(4, 5, 1, &data).unwrap();
    assert_eq!(median_blur(&src, 1).unwrap().data_u8().unwrap(), data);
    let f = Mat::from_f32_data(4, 5, 1, &[1.5f32; 20]).unwrap();
    assert_eq!(
        median_blur(&f, 5).unwrap().data_f32().unwrap(),
        vec![1.5f32; 20]
    );
    assert!(median_blur(&f, 7).is_err());
    let d = Mat::from_f64_data(4, 5, 1, &[0.0; 20]).unwrap();
    assert!(median_blur(&d, 3).is_err());
}

#[wasm_bindgen_test]
fn test_bilateral_filter_u8_and_channel_limits() {
    let src = Mat::from_u8_data(6, 7, 3, &[90u8; 126]).unwrap();
    let dst = bilateral_filter(&src, 5, 30.0, 30.0, 4).unwrap();
    assert_eq!(dst.data_u8().unwrap(), vec![90u8; 126]);
    let rgba = Mat::from_u8_data(6, 7, 4, &[90u8; 168]).unwrap();
    assert!(bilateral_filter(&rgba, 5, 30.0, 30.0, 4).is_err());
    let f = Mat::from_f32_data(6, 7, 1, &[2.0f32; 42]).unwrap();
    assert_eq!(
        bilateral_filter(&f, 5, 30.0, 30.0, 4)
            .unwrap()
            .data_f32()
            .unwrap(),
        vec![2.0f32; 42]
    );
    let d = Mat::from_f64_data(6, 7, 1, &[0.0; 42]).unwrap();
    assert!(bilateral_filter(&d, 5, 30.0, 30.0, 4).is_err());
}

#[wasm_bindgen_test]
fn test_pyr_down_rejects_constant_border() {
    let src = Mat::from_u8_data(8, 8, 1, &[10u8; 64]).unwrap();
    assert_eq!(
        wasm_pyr_down(&src, 4).unwrap().data_u8().unwrap(),
        vec![10u8; 16]
    );
    assert!(wasm_pyr_down(&src, 0).is_err());
}

#[wasm_bindgen_test]
fn test_pyr_up_accepts_only_reflect_101() {
    let src = Mat::from_u8_data(4, 4, 1, &[10u8; 16]).unwrap();
    assert_eq!(
        wasm_pyr_up(&src, 4).unwrap().data_u8().unwrap(),
        vec![10u8; 64]
    );
    assert!(wasm_pyr_up(&src, 1).is_err());
}

#[wasm_bindgen_test]
fn test_build_pyramid_rejects_constant_border() {
    let src = Mat::from_u8_data(8, 8, 1, &[10u8; 64]).unwrap();
    assert_eq!(wasm_build_pyramid(&src, 2, 4).unwrap().len(), 3);
    assert!(wasm_build_pyramid(&src, 0, 0).is_err());
}

/// The `HIST_CMP_*` constants are OpenCV's `HISTCMP_*` values, and `compareHist` takes them
/// (#239). Expected scores: `scripts/opencv_ref/imgproc_color_hist.py`, "compare_hist".
#[wasm_bindgen_test]
fn test_hist_cmp_constants_match_opencv() {
    assert_eq!(hist_cmp_correl(), 0);
    assert_eq!(hist_cmp_chisqr(), 1);
    assert_eq!(hist_cmp_intersect(), 2);
    assert_eq!(hist_cmp_bhattacharyya(), 3);
    assert_eq!(hist_cmp_chisqr_alt(), 4);
    assert_eq!(hist_cmp_kl_div(), 5);

    let h1 = Mat::from_f32_data(6, 1, 1, &[1.0, 2.0, 3.0, 0.0, 5.0, 0.5]).unwrap();
    let h2 = Mat::from_f32_data(6, 1, 1, &[1.5, 0.0, 3.0, 1.0, 4.0, 0.5]).unwrap();
    for (method, expected) in [
        (hist_cmp_correl(), 0.8117281367244044),
        (hist_cmp_chisqr(), 2.45),
        (hist_cmp_intersect(), 8.5),
        (hist_cmp_bhattacharyya(), 0.37734127902696846),
        (hist_cmp_chisqr_alt(), 6.4222222222222225),
        (hist_cmp_kl_div(), 48.148248869463686),
    ] {
        let score = compare_hist(&h1, &h2, method).unwrap();
        assert!(
            (score - expected).abs() <= 1e-12,
            "method {method}: {score} vs {expected}"
        );
    }
    assert!(compare_hist(&h1, &h2, 6).is_err());
    assert!(compare_hist(&h1, &h2, -1).is_err());
}

/// `canny` takes 8-bit images only, as OpenCV's `Canny` and `cv.Canny` (#242). Expected edges:
/// `scripts/opencv_ref/imgproc_feature.py`, "canny" (`pattern_u8(8, 8)`, thresholds 100 and
/// 200, aperture 3), the same vector as `OCV_CANNY_PATTERN_T100_T200` in
/// `tests/parity_imgproc.rs`.
#[wasm_bindgen_test]
fn test_canny_u8_matches_opencv() {
    // pattern_u8(8, 8) of the script: ((7 * y + 13 * x) * 37) % 256.
    let data: Vec<u8> = (0..64usize)
        .map(|i| (((7 * (i / 8) + 13 * (i % 8)) * 37) % 256) as u8)
        .collect();
    let src = Mat::from_u8_data(8, 8, 1, &data).unwrap();
    let edges = canny(&src, 100.0, 200.0, 3, false).unwrap();
    let mut expected = vec![0u8; 64];
    for y in 0..8 {
        expected[y * 8] = 255;
    }
    assert_eq!(edges.data_u8().unwrap(), expected);
}

/// A pin, green before the binding took u8: the script's "canny" case "f32_rejected" (`cv2.Canny`
/// raises on a float image), and the Rust `edge::canny` already rejected f32, which the old
/// f32-first binding reached. It keeps the f32 rejection from coming back.
#[wasm_bindgen_test]
fn test_canny_rejects_f32() {
    let f = Mat::from_f32_data(8, 8, 1, &[10.0f32; 64]).unwrap();
    assert!(canny(&f, 100.0, 200.0, 3, false).is_err());
}
