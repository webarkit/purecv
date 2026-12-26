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

use super::orb_opencv_ref::{
    ORB_REF_DESCRIPTORS, ORB_REF_HEIGHT, ORB_REF_IMAGE_FNV1A, ORB_REF_KEYPOINTS, ORB_REF_WIDTH,
};
use crate::core::error::PureCvError;
use crate::core::types::{BorderTypes, Point2f};
use crate::core::Matrix;
use crate::features2d::orb::{
    compute_orientation, harris_at, level_scale, precompute_umax, resize_bilinear_legacy,
    PYRAMID_BUILDS,
};
use crate::features2d::KeyPoint;
use crate::features2d::{
    compute_orb_descriptor, FastFeatureDetector, FastType, Orb, ScoreType, BIT_PATTERN_31,
};

#[test]
fn test_keypoint_default() {
    let kp = KeyPoint::default();
    assert_eq!(kp.pt.x, 0.0);
    assert_eq!(kp.pt.y, 0.0);
    assert_eq!(kp.size, 0.0);
    assert_eq!(kp.angle, -1.0);
    assert_eq!(kp.response, 0.0);
    assert_eq!(kp.octave, 0);
    assert_eq!(kp.class_id, -1);
}

#[test]
fn test_keypoint_new() {
    let pt = Point2f::new(10.5, 20.7);
    let kp = KeyPoint::new(pt, 12.0, 45.0, 1.5, 2, 7);
    assert_eq!(kp.pt.x, 10.5);
    assert_eq!(kp.pt.y, 20.7);
    assert_eq!(kp.size, 12.0);
    assert_eq!(kp.angle, 45.0);
    assert_eq!(kp.response, 1.5);
    assert_eq!(kp.octave, 2);
    assert_eq!(kp.class_id, 7);
}

#[test]
fn test_keypoint_convert_to_points() {
    let kps = vec![
        KeyPoint::new(Point2f::new(1.0, 2.0), 10.0, 0.0, 1.0, 0, -1),
        KeyPoint::new(Point2f::new(3.0, 4.0), 10.0, 0.0, 2.0, 0, -1),
    ];
    let pts = KeyPoint::convert_to_points(&kps);
    assert_eq!(pts.len(), 2);
    assert_eq!(pts[0].x, 1.0);
    assert_eq!(pts[0].y, 2.0);
    assert_eq!(pts[1].x, 3.0);
    assert_eq!(pts[1].y, 4.0);
}

#[test]
fn test_keypoint_convert_to_points_masked() {
    let kps = vec![
        KeyPoint::new(Point2f::new(1.0, 2.0), 10.0, 0.0, 1.0, 0, -1),
        KeyPoint::new(Point2f::new(3.0, 4.0), 10.0, 0.0, 2.0, 0, -1),
        KeyPoint::new(Point2f::new(5.0, 6.0), 10.0, 0.0, 3.0, 0, -1),
    ];

    // Valid indices
    let pts = KeyPoint::convert_to_points_masked(&kps, &[2, 0]).unwrap();
    assert_eq!(pts.len(), 2);
    assert_eq!(pts[0].x, 5.0);
    assert_eq!(pts[0].y, 6.0);
    assert_eq!(pts[1].x, 1.0);
    assert_eq!(pts[1].y, 2.0);

    // Negative index error
    let err_neg = KeyPoint::convert_to_points_masked(&kps, &[-1]);
    assert!(err_neg.is_err());

    // Out of bounds error
    let err_out = KeyPoint::convert_to_points_masked(&kps, &[3]);
    assert!(err_out.is_err());
}

#[test]
fn test_keypoint_convert_from_points() {
    let pts = vec![Point2f::new(1.0, 2.0), Point2f::new(3.0, 4.0)];
    let kps = KeyPoint::convert_from_points(&pts, 8.0, 0.5, 1, 3);
    assert_eq!(kps.len(), 2);
    for (i, kp) in kps.iter().enumerate() {
        assert_eq!(kp.pt, pts[i]);
        assert_eq!(kp.size, 8.0);
        assert_eq!(kp.angle, -1.0); // OpenCV default conversion angle is always -1.0
        assert_eq!(kp.response, 0.5);
        assert_eq!(kp.octave, 1);
        assert_eq!(kp.class_id, 3);
    }
}

#[test]
fn test_keypoint_sort_by_response() {
    let mut kps = vec![
        KeyPoint::new(Point2f::default(), 10.0, 0.0, 1.5, 0, -1),
        KeyPoint::new(Point2f::default(), 10.0, 0.0, 0.5, 0, -1),
        KeyPoint::new(Point2f::default(), 10.0, 0.0, 3.0, 0, -1),
    ];

    // Descending sort (default for selecting best)
    KeyPoint::sort_by_response(&mut kps, true);
    assert_eq!(kps[0].response, 3.0);
    assert_eq!(kps[1].response, 1.5);
    assert_eq!(kps[2].response, 0.5);

    // Ascending sort
    KeyPoint::sort_by_response(&mut kps, false);
    assert_eq!(kps[0].response, 0.5);
    assert_eq!(kps[1].response, 1.5);
    assert_eq!(kps[2].response, 3.0);
}

#[test]
fn test_keypoint_retain_best() {
    let mut kps = vec![
        KeyPoint::new(Point2f::default(), 10.0, 0.0, 1.5, 0, -1),
        KeyPoint::new(Point2f::default(), 10.0, 0.0, 0.5, 0, -1),
        KeyPoint::new(Point2f::default(), 10.0, 0.0, 3.0, 0, -1),
    ];

    KeyPoint::retain_best(&mut kps, 2);
    assert_eq!(kps.len(), 2);
    assert_eq!(kps[0].response, 3.0);
    assert_eq!(kps[1].response, 1.5);
}

#[test]
fn test_keypoint_overlap() {
    // 1. Circles too far apart
    let kp1 = KeyPoint::new(Point2f::new(0.0, 0.0), 10.0, 0.0, 0.0, 0, -1);
    let kp2 = KeyPoint::new(Point2f::new(20.0, 0.0), 10.0, 0.0, 0.0, 0, -1);
    assert_eq!(KeyPoint::overlap(&kp1, &kp2), 0.0);

    // 2. One circle completely enclosed inside another
    let kp3 = KeyPoint::new(Point2f::new(0.0, 0.0), 10.0, 0.0, 0.0, 0, -1); // size 10 -> radius 5
    let kp4 = KeyPoint::new(Point2f::new(0.0, 0.0), 20.0, 0.0, 0.0, 0, -1); // size 20 -> radius 10
                                                                            // area_1 = pi * 25, area_2 = pi * 100
                                                                            // enclosed overlap = 25 / 100 = 0.25
    let enclosed_overlap = KeyPoint::overlap(&kp3, &kp4);
    assert!((enclosed_overlap - 0.25).abs() < 1e-5);

    // 3. Partial overlap (distance 4.0, radii 5.0 and 5.0)
    let kp5 = KeyPoint::new(Point2f::new(0.0, 0.0), 10.0, 0.0, 0.0, 0, -1);
    let kp6 = KeyPoint::new(Point2f::new(4.0, 0.0), 10.0, 0.0, 0.0, 0, -1);
    let overlap_val = KeyPoint::overlap(&kp5, &kp6);
    // Calculated theoretical overlap ratio is approx 0.337463
    assert!((overlap_val - 0.337463).abs() < 1e-4);
}

#[test]
fn test_fast_grayscale_validation() {
    use crate::core::Matrix;
    use crate::features2d::FastFeatureDetector;

    // Create a 3-channel matrix (RGB)
    let img = Matrix::<u8>::new(10, 10, 3);
    let detector = FastFeatureDetector::default();
    let res = detector.detect(&img);
    assert!(res.is_err());
    if let Err(e) = res {
        assert!(e.to_string().contains("grayscale"));
    }
}

#[test]
fn test_fast_uniform_image() {
    use crate::core::Matrix;
    use crate::features2d::{FastFeatureDetector, FastType};

    let img = Matrix::<u8>::from_vec(20, 20, 1, vec![128; 400]);

    for fast_type in &[FastType::Type5_8, FastType::Type7_12, FastType::Type9_16] {
        let detector = FastFeatureDetector::new(10, true, *fast_type);
        let kps = detector.detect(&img).unwrap();
        assert_eq!(kps.len(), 0);
    }
}

#[test]
fn test_fast_synthetic_corner() {
    use crate::core::Matrix;
    use crate::features2d::{FastFeatureDetector, FastType};

    // Construct an 11x11 grayscale image with a dark region in the top-left and bright region in the bottom-right
    let rows = 11;
    let cols = 11;
    let mut data = vec![100u8; rows * cols];
    for y in 5..rows {
        for x in 5..cols {
            data[y * cols + x] = 200;
        }
    }
    let img = Matrix::<u8>::from_vec(rows, cols, 1, data.clone());

    // Check FAST-9 (Type9_16)
    let detector_9 = FastFeatureDetector::new(10, false, FastType::Type9_16);
    let kps_9 = detector_9.detect(&img).unwrap();

    println!("Detected Keypoints count: {}", kps_9.len());
    for kp in &kps_9 {
        println!(
            "Keypoint at: ({}, {}), response: {}",
            kp.pt.x, kp.pt.y, kp.response
        );
    }

    assert!(
        !kps_9.is_empty(),
        "FAST-9 should detect at least one keypoint at the corner boundary"
    );

    // Check if the corner is found around the boundary region (5, 5)
    let has_near_boundary = kps_9
        .iter()
        .any(|kp| (kp.pt.x - 5.0).abs() <= 1.0 && (kp.pt.y - 5.0).abs() <= 1.0);
    assert!(has_near_boundary, "FAST-9 keypoint should be near (5, 5)");

    // Check FAST-7 (Type7_12)
    let detector_7 = FastFeatureDetector::new(10, false, FastType::Type7_12);
    let kps_7 = detector_7.detect(&img).unwrap();
    assert!(
        !kps_7.is_empty(),
        "FAST-7 should detect at least one keypoint"
    );

    // Check FAST-5 (Type5_8)
    let detector_5 = FastFeatureDetector::new(10, false, FastType::Type5_8);
    let kps_5 = detector_5.detect(&img).unwrap();
    assert!(
        !kps_5.is_empty(),
        "FAST-5 should detect at least one keypoint"
    );
}

#[test]
fn test_fast_nonmax_suppression() {
    use crate::core::Matrix;
    use crate::features2d::{FastFeatureDetector, FastType};

    let rows = 11;
    let cols = 11;
    let mut data = vec![100u8; rows * cols];
    for y in 5..rows {
        for x in 5..cols {
            data[y * cols + x] = 200;
        }
    }
    let img = Matrix::<u8>::from_vec(rows, cols, 1, data);

    // With NMS
    let detector_nms = FastFeatureDetector::new(10, true, FastType::Type9_16);
    let kps_nms = detector_nms.detect(&img).unwrap();

    // Without NMS
    let detector_no_nms = FastFeatureDetector::new(10, false, FastType::Type9_16);
    let kps_no_nms = detector_no_nms.detect(&img).unwrap();

    assert!(
        kps_no_nms.len() >= kps_nms.len(),
        "Without NMS, we should detect at least as many (and usually more) keypoints than with NMS"
    );
}

#[test]
fn test_orb_pyramid_grayscale_validation() {
    use crate::core::Matrix;
    use crate::features2d::build_orb_pyramid;

    // Create a 3-channel matrix (RGB)
    let img = Matrix::<u8>::new(10, 10, 3);
    let res = build_orb_pyramid(&img, 3, 1.2);
    assert!(res.is_err());
    if let Err(e) = res {
        assert!(e.to_string().contains("grayscale"));
    }
}

// miri: ORB scale-pyramid construction takes ~30s under interpretation.
// No `unsafe` on this path. See .agents/MIRI_PLAN.md §4.
#[cfg_attr(miri, ignore)]
#[test]
fn test_orb_pyramid_dimensions() {
    use crate::core::Matrix;
    use crate::features2d::build_orb_pyramid;

    // Create a 120x120 single-channel matrix
    let img = Matrix::<u8>::new(120, 120, 1);
    let pyr = build_orb_pyramid(&img, 4, 1.2).unwrap();

    assert_eq!(pyr.len(), 4);

    // Level 0: 120x120
    assert_eq!(pyr[0].cols, 120);
    assert_eq!(pyr[0].rows, 120);

    // Level 1: round(120 / 1.2) = 100x100
    assert_eq!(pyr[1].cols, 100);
    assert_eq!(pyr[1].rows, 100);

    // Level 2: round(120 / 1.44) = 83x83
    assert_eq!(pyr[2].cols, 83);
    assert_eq!(pyr[2].rows, 83);

    // Level 3: round(120 / 1.728) = 69x69
    assert_eq!(pyr[3].cols, 69);
    assert_eq!(pyr[3].rows, 69);
}

#[test]
fn test_orb_pyramid_errors() {
    use crate::core::Matrix;
    use crate::features2d::build_orb_pyramid;

    let img = Matrix::<u8>::new(10, 10, 1);

    // Invalid nlevels = 0
    assert!(build_orb_pyramid(&img, 0, 1.2).is_err());

    // Invalid scale_factor <= 1.0
    assert!(build_orb_pyramid(&img, 3, 0.9).is_err());
    assert!(build_orb_pyramid(&img, 3, 1.0).is_err());

    // Image dimension shunk to 0
    assert!(build_orb_pyramid(&img, 20, 1.2).is_err());
}

#[test]
fn test_orb_orientation() {
    use crate::core::Matrix;
    use crate::features2d::{compute_orientation, precompute_umax};

    // Precompute umax for patch size 31 (half size = 15)
    let u_max = precompute_umax(15);
    assert_eq!(u_max.len(), 17);
    assert_eq!(u_max[0], 15); // Center maximum width is 15

    // Create a 40x40 grayscale image filled with 0 (dark)
    let mut img = Matrix::<u8>::new(40, 40, 1);

    // Set a vertical edge: left half (columns < 20) is 0, right half is 255 (bright)
    for y in 0..40 {
        for x in 20..40 {
            img.set(y, x, 0, 255);
        }
    }

    // Keypoint at (20, 20) should have a centroid pointing straight east (0 degrees)
    let angle_east = compute_orientation(&img, 20, 20, 31, &u_max).unwrap();
    // Angle should be very close to 0.0 degrees
    assert!(angle_east.abs() < 1e-3 || (angle_east - 360.0).abs() < 1e-3);

    // Create another image for a horizontal edge: bottom half (rows >= 20) is 255 (bright)
    let mut img2 = Matrix::<u8>::new(40, 40, 1);
    for y in 20..40 {
        for x in 0..40 {
            img2.set(y, x, 0, 255);
        }
    }

    // Keypoint at (20, 20). Since screen Y increases downwards:
    // Bottom half is bright -> centroid is on positive Y axis (downwards in screen coordinates)
    // Positive Y axis corresponds to 90 degrees.
    let angle_south = compute_orientation(&img2, 20, 20, 31, &u_max).unwrap();
    assert!((angle_south - 90.0).abs() < 1.0);
}

#[test]
fn test_orb_descriptors() {
    use crate::core::types::Point2f;
    use crate::core::Matrix;
    use crate::features2d::{compute_orb_descriptor, KeyPoint, BIT_PATTERN_31};

    // Create a simple grayscale image with a gradient
    let mut img = Matrix::<u8>::new(40, 40, 1);
    for y in 0..40 {
        for x in 0..40 {
            img.set(y, x, 0, (x * 5) as u8);
        }
    }

    // Keypoint at (20, 20) with angle = 0.0 degrees
    let mut kp = KeyPoint::new(Point2f::new(20.0, 20.0), 31.0, 0.0, 0.0, 0, -1);
    let desc0 = compute_orb_descriptor(&img, &kp, 31, &BIT_PATTERN_31).unwrap();
    assert_eq!(desc0.len(), 32);

    // Keypoint at same location with angle = 90.0 degrees
    kp.angle = 90.0;
    let desc90 = compute_orb_descriptor(&img, &kp, 31, &BIT_PATTERN_31).unwrap();

    // Rotating the keypoint should steer the pattern, resulting in different descriptor values
    assert_ne!(desc0, desc90);
}

// miri: full ORB detect+describe pipeline takes ~806s under interpretation.
// No `unsafe` on this path. See .agents/MIRI_PLAN.md §4.
#[cfg_attr(miri, ignore)]
#[test]
fn test_orb_full_pipeline() {
    use crate::core::Matrix;
    use crate::features2d::Orb;

    // Create a 100x100 synthetic image with a clear corner to detect
    let mut img = Matrix::<u8>::new(100, 100, 1);
    // Draw a bright square corner
    for y in 40..60 {
        for x in 40..60 {
            img.set(y, x, 0, 255);
        }
    }

    let orb = Orb::default();
    let (kpts, descriptors) = orb.detect_and_compute(&img).unwrap();

    // The pipeline should run and find at least the corners of our square
    assert!(!kpts.is_empty());
    assert_eq!(descriptors.rows, kpts.len());
    assert_eq!(descriptors.cols, 32);

    // All keypoints should have a valid octave and angle
    for kp in kpts.iter() {
        assert!(kp.angle >= 0.0 && kp.angle < 360.0);
        assert!(kp.octave >= 0 && kp.octave < 8);
    }
}

#[test]
fn test_bfmatcher_validation() {
    use crate::core::Matrix;
    use crate::features2d::{BFMatcher, DescriptorMatcher, NormType};

    let matcher = BFMatcher::<f32>::new(NormType::NormHamming, false).unwrap();
    let query = Matrix::<f32>::new(1, 4, 1);
    let train = Matrix::<f32>::new(1, 4, 1);

    // Hamming is invalid for f32, should return InvalidInput error
    let res = matcher.match_descriptors(&query, &train);
    assert!(res.is_err());
}

#[test]
fn test_bfmatcher_hamming_match() {
    use crate::core::Matrix;
    use crate::features2d::{BFMatcher, DescriptorMatcher, NormType};

    let matcher = BFMatcher::<u8>::new(NormType::NormHamming, false).unwrap();

    // Query: 2 descriptors of size 4
    // [0b0000_1111, 0, 0, 0] -> hamming popcount differences
    let query_data = vec![15, 0, 0, 0, 240, 0, 0, 0];
    let query = Matrix::from_vec(2, 4, 1, query_data);

    // Train: 3 descriptors
    let train_data = vec![
        0, 0, 0, 0, // Index 0: dist to Q0=4, to Q1=4
        15, 0, 0, 0, // Index 1: dist to Q0=0, to Q1=8
        240, 0, 0, 0, // Index 2: dist to Q0=8, to Q1=0
    ];
    let train = Matrix::from_vec(3, 4, 1, train_data);

    let matches = matcher.match_descriptors(&query, &train).unwrap();
    assert_eq!(matches.len(), 2);

    assert_eq!(matches[0].query_idx, 0);
    assert_eq!(matches[0].train_idx, 1);
    assert_eq!(matches[0].distance, 0.0);

    assert_eq!(matches[1].query_idx, 1);
    assert_eq!(matches[1].train_idx, 2);
    assert_eq!(matches[1].distance, 0.0);
}

#[test]
fn test_bfmatcher_l2_match() {
    use crate::core::Matrix;
    use crate::features2d::{BFMatcher, DescriptorMatcher, NormType};

    let matcher = BFMatcher::<f32>::new(NormType::NormL2, false).unwrap();

    let query = Matrix::from_vec(2, 3, 1, vec![0.0, 0.0, 0.0, 1.0, 2.0, 3.0]);
    let train = Matrix::from_vec(2, 3, 1, vec![1.0, 2.0, 2.5, 0.1, 0.1, 0.0]);

    let matches = matcher.match_descriptors(&query, &train).unwrap();
    assert_eq!(matches.len(), 2);

    // Q0 closest to T1 (dist = sqrt(0.1^2 + 0.1^2) = 0.1414)
    assert_eq!(matches[0].query_idx, 0);
    assert_eq!(matches[0].train_idx, 1);

    // Q1 closest to T0 (dist = sqrt(0^2 + 0^2 + 0.5^2) = 0.5)
    assert_eq!(matches[1].query_idx, 1);
    assert_eq!(matches[1].train_idx, 0);
    assert_eq!(matches[1].distance, 0.5);
}

#[test]
fn test_bfmatcher_knn() {
    use crate::core::Matrix;
    use crate::features2d::{BFMatcher, DescriptorMatcher, NormType};

    let matcher = BFMatcher::<u8>::new(NormType::NormHamming, false).unwrap();
    let query = Matrix::from_vec(1, 2, 1, vec![0, 0]);
    let train = Matrix::from_vec(
        3,
        2,
        1,
        vec![
            1, 0, // dist = 1
            1, 1, // dist = 2
            0, 0, // dist = 0
        ],
    );

    let knn = matcher.knn_match(&query, &train, 2).unwrap();
    assert_eq!(knn.len(), 1);
    let matches = &knn[0];
    assert_eq!(matches.len(), 2);

    // Nearest should be T2
    assert_eq!(matches[0].train_idx, 2);
    assert_eq!(matches[0].distance, 0.0);

    // Second nearest should be T0
    assert_eq!(matches[1].train_idx, 0);
    assert_eq!(matches[1].distance, 1.0);
}

#[test]
fn test_bfmatcher_cross_check() {
    use crate::core::Matrix;
    use crate::features2d::{BFMatcher, DescriptorMatcher, NormType};

    let matcher = BFMatcher::<u8>::new(NormType::NormHamming, true).unwrap();
    let query = Matrix::from_vec(2, 2, 1, vec![0, 0, 1, 1]);
    let train = Matrix::from_vec(
        2,
        2,
        1,
        vec![
            0, 0, // matches Q0
            0, 0, // also matches Q0
        ],
    );

    let matches = matcher.match_descriptors(&query, &train).unwrap();
    // Q0 matches T0. T0 matches Q0. (Mutual!)
    // Q1 matches T0. T0 matches Q0. (Not Mutual!)
    // Only 1 match should survive
    assert_eq!(matches.len(), 1);
    assert_eq!(matches[0].query_idx, 0);
    assert_eq!(matches[0].train_idx, 0);
}

#[test]
fn test_filter_matches() {
    use crate::features2d::{filter_matches, DMatch};

    let knn = vec![
        vec![DMatch::new(0, 0, 0, 1.0), DMatch::new(0, 1, 0, 2.5)], // ratio 0.4 < 0.6 => should pass
        vec![DMatch::new(1, 0, 0, 2.0), DMatch::new(1, 1, 0, 2.2)], // ratio ~0.9 => should fail
    ];

    let filtered = filter_matches(&knn, 0.6);
    assert_eq!(filtered.len(), 1);
    assert_eq!(filtered[0].query_idx, 0);
}

#[test]
fn test_drawing_primitives() {
    use crate::core::types::Point2f;
    use crate::core::types::Scalar;
    use crate::core::Matrix;
    use crate::features2d::{draw_keypoints, draw_matches, DMatch, KeyPoint};

    let img = Matrix::<u8>::zeros(10, 10, 1);
    let kps = vec![KeyPoint::new(Point2f::new(5.0, 5.0), 4.0, 90.0, 1.0, 0, -1)];

    let drawn_kps = draw_keypoints(&img, &kps, Scalar::all(255)).unwrap();
    assert_eq!(drawn_kps.rows, 10);
    assert_eq!(drawn_kps.cols, 10);
    assert_eq!(drawn_kps.channels, 1);

    // Verify some pixels were set to 255
    let mut num_white_pixels = 0;
    for &val in drawn_kps.as_slice() {
        if val == 255 {
            num_white_pixels += 1;
        }
    }
    assert!(num_white_pixels > 0);

    let img2 = Matrix::<u8>::zeros(10, 10, 1);
    let kps2 = vec![KeyPoint::new(Point2f::new(3.0, 3.0), 4.0, -1.0, 1.0, 0, -1)];
    let matches = vec![DMatch::new(0, 0, 0, 0.0)];

    let drawn_matches = draw_matches(
        &img,
        &kps,
        &img2,
        &kps2,
        &matches,
        Some(Scalar::all(255)),
        Some(Scalar::all(128)),
    )
    .unwrap();
    assert_eq!(drawn_matches.rows, 10);
    assert_eq!(drawn_matches.cols, 20); // 10 + 10
}

#[test]
fn test_orb_level_scales_match_opencv_f64_scales() {
    // (float)pow((double)1.2f, n), as OpenCV's getScale computes it (base 1.2000000476837158,
    // not 1.2); equal to the f64 product rounded once. Cross-checked against opencv.js keypoint
    // sizes (31 * layerScale), e.g. octave 3 = 53.5680046, which only 0x3fdd2f1c produces.
    let want = [
        0x3f80_0000u32,
        0x3f99_999a,
        0x3fb8_51ec,
        0x3fdd_2f1c,
        0x4004_b5de,
        0x401f_40a5,
        0x403f_1a60,
        0x4065_52da,
    ];
    for (n, w) in want.iter().enumerate() {
        // black_box: a constant exponent is folded at compile time and hides the runtime bug.
        assert_eq!(
            level_scale(1.2, std::hint::black_box(n as i32)).to_bits(),
            *w,
            "level {n}"
        );
    }
}

#[test]
fn test_compute_orientation_never_returns_360() {
    // 64x64 zero image, all pixels with x in 33..64 (every row) set to 255, then pixel
    // (33, 33) dimmed to 254 (one below the bright plateau). This gives m_01 = -1 and
    // m_10 = 4_783_544, above the 3_754_937 threshold at which today's f32 atan2/degrees
    // formula rounds to exactly 360.0 (verified on Windows and Linux).
    let mut img = Matrix::<u8>::new(64, 64, 1);
    for y in 0..64 {
        for x in 33..64 {
            img.set(y, x, 0, 255);
        }
    }
    img.set(33, 33, 0, 254);
    let angle = compute_orientation(&img, 32, 32, 61, &precompute_umax(30)).unwrap();
    assert!((0.0..360.0).contains(&angle), "angle = {angle}");
}

/// Pins every bit of `harris_at` to the values it had at commit fb0d1b7 (purecv's own values,
/// not OpenCV's): FNV-1a of the little-endian `f32` bits at every pixel, row by row.
///
/// Up to fb0d1b7 this test compared `harris_at` with `corner_harris`. That function now scales
/// the derivatives and sums the block like OpenCV's `cornerHarris` (#243), while ORB keeps its
/// own response, so the two are no longer comparable.
#[test]
fn test_harris_at_keeps_its_fb0d1b7_bits() {
    for (rows, cols, seed, want) in [(17, 23, 9u64, 606_524_559u32), (9, 12, 3, 3_152_241_446)] {
        let img = lcg_textured(rows, cols, seed);
        let mut bytes = Vec::with_capacity(rows * cols * 4);
        for y in 0..rows {
            for x in 0..cols {
                bytes.extend_from_slice(&harris_at(&img, x, y).to_le_bytes());
            }
        }
        assert_eq!(fnv1a32(&bytes), want, "{rows}x{cols} seed {seed}");
    }
}

fn kp_at(x: f32, y: f32) -> KeyPoint {
    KeyPoint::new(Point2f::new(x, y), 31.0, 0.0, 0.0, 0, -1)
}

#[test]
fn test_orb_rejects_unsupported_first_level() {
    let img = Matrix::<u8>::new(16, 16, 1);
    let mut orb = Orb::default();
    orb.set_first_level(1);
    assert!(matches!(
        orb.detect(&img),
        Err(PureCvError::InvalidInput(_))
    ));
    assert!(matches!(
        orb.detect_and_compute(&img),
        Err(PureCvError::InvalidInput(_))
    ));
    assert!(matches!(
        orb.compute(&img, &[kp_at(8.0, 8.0)]),
        Err(PureCvError::InvalidInput(_))
    ));
}

#[test]
fn test_orb_rejects_unsupported_wta_k_for_descriptors() {
    let img = Matrix::<u8>::new(16, 16, 1);
    for wta_k in [0, 1, 3, 4, 5] {
        let mut orb = Orb::default();
        orb.set_wta_k(wta_k);
        assert!(
            matches!(
                orb.compute(&img, &[kp_at(8.0, 8.0)]),
                Err(PureCvError::InvalidInput(_))
            ),
            "{wta_k}"
        );
        assert!(
            matches!(
                orb.detect_and_compute(&img),
                Err(PureCvError::InvalidInput(_))
            ),
            "{wta_k}"
        );
    }
}

#[test]
fn test_orb_rejects_bad_patch_size() {
    let img = Matrix::<u8>::new(16, 16, 1);
    for p in [0usize, 1] {
        // OpenCV: CV_Assert(patchSize >= 2); today precompute_umax(0) underflows
        let mut orb = Orb::default();
        orb.set_patch_size(p);
        assert!(
            matches!(orb.detect(&img), Err(PureCvError::InvalidInput(_))),
            "{p}"
        );
    }
    let mut orb = Orb::default();
    orb.set_patch_size(21);
    assert!(matches!(
        orb.compute(&img, &[kp_at(8.0, 8.0)]),
        Err(PureCvError::InvalidInput(_))
    ));
    let kp = kp_at(8.0, 8.0);
    assert!(matches!(
        compute_orb_descriptor(&img, &kp, 21, &BIT_PATTERN_31),
        Err(PureCvError::InvalidInput(_))
    ));
    assert!(matches!(
        compute_orb_descriptor(&img, &kp, 31, &BIT_PATTERN_31[..1000]),
        Err(PureCvError::InvalidInput(_))
    ));
}

// miri: two full `detect` runs on 120x160 (see the Miri bounds in Global Constraints). No `unsafe`.
#[cfg_attr(miri, ignore)]
#[test]
fn test_orb_detect_ignores_descriptor_only_params() {
    let img = lcg_textured(120, 160, 1);
    let mut orb = Orb::default();
    orb.set_wta_k(4); // like OpenCV, detect accepts it
    assert!(orb.detect(&img).is_ok());
    orb.set_wta_k(2);
    orb.set_patch_size(21); // orientation honours any patch_size >= 2
    assert!(orb.detect(&img).is_ok());
}

struct Lcg(u64);
impl Lcg {
    fn next_u32(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) as u32
    }
    fn below(&mut self, n: u32) -> u32 {
        self.next_u32() % n
    }
}
/// Mid-gray background, 500 filled rectangles (side 4..=63, value 0..=255), then ±6 noise.
fn lcg_textured(rows: usize, cols: usize, seed: u64) -> Matrix<u8> {
    let mut rng = Lcg(seed);
    let mut buf = vec![128i32; rows * cols];
    for _ in 0..500 {
        let w = 4 + rng.below(60) as usize;
        let h = 4 + rng.below(60) as usize;
        let x0 = rng.below(cols as u32) as usize;
        let y0 = rng.below(rows as u32) as usize;
        let v = rng.below(256) as i32;
        for y in y0..(y0 + h).min(rows) {
            for x in x0..(x0 + w).min(cols) {
                buf[y * cols + x] = v;
            }
        }
    }
    let mut img = Matrix::<u8>::new(rows, cols, 1);
    for (d, s) in img.data.iter_mut().zip(buf.iter()) {
        *d = (s + rng.below(13) as i32 - 6).clamp(0, 255) as u8;
    }
    img
}

/// Standard FNV-1a, 32-bit: offset basis `0x811c_9dc5`, prime `0x0100_0193`.
fn fnv1a32(bytes: &[u8]) -> u32 {
    let mut hash = 0x811c_9dc5u32;
    for &b in bytes {
        hash ^= b as u32;
        hash = hash.wrapping_mul(0x0100_0193);
    }
    hash
}

/// One FNV-1a stream over `kps` in order: for each keypoint, the 24 little-endian bytes of
/// `pt.x`, `pt.y`, `size`, `angle`, `response` (each `to_bits()`), then `octave`.
fn keypoints_fnv(kps: &[KeyPoint]) -> u32 {
    let mut bytes = Vec::with_capacity(kps.len() * 24);
    for kp in kps {
        bytes.extend_from_slice(&kp.pt.x.to_bits().to_le_bytes());
        bytes.extend_from_slice(&kp.pt.y.to_bits().to_le_bytes());
        bytes.extend_from_slice(&kp.size.to_bits().to_le_bytes());
        bytes.extend_from_slice(&kp.angle.to_bits().to_le_bytes());
        bytes.extend_from_slice(&kp.response.to_bits().to_le_bytes());
        bytes.extend_from_slice(&kp.octave.to_le_bytes());
    }
    fnv1a32(&bytes)
}

/// Golden values for `Orb::default()` on `lcg_textured(480, 640, 42)` (per-octave keypoint
/// counts 109, 90, 75, 63, 52, 44, 36, 31). Measured on Windows and WSL Linux, in the default,
/// `--no-default-features --features std`, and `--features simd,parallel` configurations.
const ORB_GOLDEN_COUNT: usize = 500;
const ORB_GOLDEN_KEYPOINTS_FNV: u32 = 0x6d03_920c;
/// The descriptor hash was re-measured (Windows: default, `--no-default-features --features std`,
/// `--features simd,parallel`) when `gaussian_blur` on `u8` moved to OpenCV's bit-exact
/// fixed-point path (#229); the keypoints did not change.
const ORB_GOLDEN_DESCRIPTORS_FNV: u32 = 0x0977_518d;

/// Golden values for `Orb::new(300, 1.5, 4, 20, 0, 2, ScoreType::Fast, 31, 15)` on
/// `lcg_textured(240, 320, 11)`. Measured on Windows and WSL Linux, in the default,
/// `--no-default-features --features std`, and `--features simd,parallel` configurations.
const ORB_GOLDEN_COUNT_FAST_PARAMS: usize = 300;
const ORB_GOLDEN_KEYPOINTS_FNV_FAST_PARAMS: u32 = 0x47a5_4378;
/// Re-measured with the descriptor hash above (#229).
const ORB_GOLDEN_DESCRIPTORS_FNV_FAST_PARAMS: u32 = 0x44ec_0bd1;

// miri: full ORB detect_and_compute on a 640x480 image is far heavier than
// test_orb_full_pipeline (100x100, ~806s under interpretation). No `unsafe` on this path.
// See .agents/MIRI_PLAN.md §4.
#[cfg_attr(miri, ignore)]
#[test]
fn test_orb_detect_and_compute_golden() {
    let img = lcg_textured(480, 640, 42);
    let orb = Orb::default();
    let (kps, desc) = orb.detect_and_compute(&img).unwrap();
    assert_eq!(kps.len(), ORB_GOLDEN_COUNT, "keypoint count");
    assert_eq!(
        keypoints_fnv(&kps),
        ORB_GOLDEN_KEYPOINTS_FNV,
        "keypoints fnv"
    );
    assert_eq!(
        fnv1a32(&desc.data),
        ORB_GOLDEN_DESCRIPTORS_FNV,
        "descriptors fnv"
    );
}

// miri: full ORB detect_and_compute on a 320x240 image is far heavier than
// test_orb_full_pipeline (100x100, ~806s under interpretation). No `unsafe` on this path.
// See .agents/MIRI_PLAN.md §4.
#[cfg_attr(miri, ignore)]
#[test]
fn test_orb_detect_and_compute_golden_fast_params() {
    let img = lcg_textured(240, 320, 11);
    let orb = Orb::new(300, 1.5, 4, 20, 0, 2, ScoreType::Fast, 31, 15);
    let (kps, desc) = orb.detect_and_compute(&img).unwrap();
    assert_eq!(kps.len(), ORB_GOLDEN_COUNT_FAST_PARAMS, "keypoint count");
    assert_eq!(
        keypoints_fnv(&kps),
        ORB_GOLDEN_KEYPOINTS_FNV_FAST_PARAMS,
        "keypoints fnv"
    );
    assert_eq!(
        fnv1a32(&desc.data),
        ORB_GOLDEN_DESCRIPTORS_FNV_FAST_PARAMS,
        "descriptors fnv"
    );
}

#[test]
fn test_orb_detect_and_compute_builds_pyramid_once() {
    let img = Matrix::<u8>::new(16, 16, 1);
    PYRAMID_BUILDS.with(|c| c.set(0));
    Orb::default().detect_and_compute(&img).unwrap();
    assert_eq!(PYRAMID_BUILDS.with(|c| c.get()), 1);
}

// miri: two full ORB pipelines on 240x320. No `unsafe`.
#[cfg_attr(miri, ignore)]
#[test]
fn test_orb_detect_and_compute_equals_detect_then_compute() {
    let img = lcg_textured(240, 320, 7);
    let orb = Orb::default();
    let (kps, desc) = orb.detect_and_compute(&img).unwrap();
    let kps2 = orb.detect(&img).unwrap();
    assert_eq!(kps, kps2);
    assert_eq!(desc.data, orb.compute(&img, &kps2).unwrap().data);
}

#[test]
fn test_orb_compute_rejects_out_of_range_octave() {
    let img = Matrix::<u8>::new(16, 16, 1);
    for octave in [-1, 8] {
        // nlevels is 8
        let kp = [KeyPoint::new(
            Point2f::new(8.0, 8.0),
            31.0,
            0.0,
            0.0,
            octave,
            -1,
        )];
        assert!(
            matches!(
                Orb::default().compute(&img, &kp),
                Err(PureCvError::InvalidInput(_))
            ),
            "{octave}"
        );
    }
}

#[test]
fn test_orb_compute_empty_keypoints() {
    let img = Matrix::<u8>::new(16, 16, 1);
    let desc = Orb::default().compute(&img, &[]).unwrap();
    assert_eq!((desc.rows, desc.cols), (0, 32));
    let mut orb = Orb::default();
    orb.set_wta_k(4);
    assert!(
        orb.compute(&img, &[]).is_err(),
        "parameters are validated even with no keypoints"
    );
}

#[test]
fn test_orb_tiny_images() {
    let mut orb = Orb::default();
    orb.set_nlevels(20);
    assert!(matches!(
        orb.detect_and_compute(&Matrix::<u8>::new(10, 10, 1)),
        Err(PureCvError::InvalidInput(_))
    ));
    let tiny = lcg_textured(12, 12, 1); // valid: levels shrink to 3x3
    let (kps, desc) = Orb::default().detect_and_compute(&tiny).unwrap();
    assert_eq!((kps.len(), desc.rows, desc.cols), (0, 0, 32));
    let kp = [KeyPoint::new(
        Point2f::new(6.0, 6.0),
        31.0,
        10.0,
        0.0,
        7,
        -1,
    )];
    assert_eq!(Orb::default().compute(&tiny, &kp).unwrap().rows, 1);
}

#[test]
fn test_orb_rejects_multichannel_before_params() {
    let img = Matrix::<u8>::new(16, 16, 3);
    let mut orb = Orb::default();
    orb.set_wta_k(4);
    for r in [
        orb.detect(&img).map(|_| ()),
        orb.compute(&img, &[]).map(|_| ()),
        orb.detect_and_compute(&img).map(|_| ()),
    ] {
        assert!(r.unwrap_err().to_string().contains("grayscale"));
    }
}

// ---- purecv#124: OpenCV reference descriptors (fixture: orb_opencv_ref.rs) ----

/// "lowbias32" integer hash; twin of `hash32()` in scripts/opencv_ref/gen_orb_descriptors.js.
fn orb_ref_hash32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^ (x >> 16)
}

/// Deterministic textured reference image; twin of `pixel()` in the generator script.
fn orb_ref_image() -> Matrix<u8> {
    let (w, h) = (ORB_REF_WIDTH as u32, ORB_REF_HEIGHT as u32);
    let mut data = Vec::with_capacity((w * h) as usize);
    for y in 0..h {
        for x in 0..w {
            let coarse = orb_ref_hash32(((y >> 3) * 64 + (x >> 3)) ^ 0x9e37_79b9) & 0xff;
            let fine = orb_ref_hash32((y * w + x) ^ 0x85eb_ca6b) & 0x3f;
            let mut v = ((coarse * 3) >> 2) + fine;
            if (20..84).contains(&x) && (28..92).contains(&y) {
                v = 255 - v;
            }
            if (100..172).contains(&x) && (56..124).contains(&y) {
                v = (v >> 1) + 96;
            }
            if (48..144).contains(&x) && (132..176).contains(&y) {
                v ^= 0x5a;
            }
            data.push((v & 0xff) as u8);
        }
    }
    Matrix::from_vec(h as usize, w as usize, 1, data)
}

// miri: generates and hashes a 36,864-pixel image twice. No `unsafe`.
#[cfg_attr(miri, ignore)]
#[test]
fn test_orb_ref_image_matches_generator() {
    assert_eq!(fnv1a32(&orb_ref_image().data), ORB_REF_IMAGE_FNV1A);
}

/// purecv#124: `Orb::compute` must smooth the level (7x7, sigma 2, `BORDER_REFLECT_101`) before
/// steered BRIEF, as OpenCV does. Measured: mean 50.6 / max 74 bits without the blur, mean 1.15
/// / max 3 with it (0 with a rounding blur).
// miri: pyramid + 7x7 blur of 192x192. No `unsafe`.
#[cfg_attr(miri, ignore)]
#[test]
fn test_orb_compute_matches_opencv_reference() {
    let img = orb_ref_image();
    let kps: Vec<KeyPoint> = ORB_REF_KEYPOINTS
        .iter()
        .map(|&(x, y, a)| KeyPoint::new(Point2f::new(x, y), 31.0, f32::from_bits(a), 0.0, 0, -1))
        .collect();
    let desc = Orb::default().compute(&img, &kps).unwrap();
    let dist: Vec<u32> = desc
        .data
        .chunks_exact(32)
        .zip(ORB_REF_DESCRIPTORS.iter())
        .map(|(r, o)| r.iter().zip(o).map(|(a, b)| (a ^ b).count_ones()).sum())
        .collect();
    let mean = dist.iter().sum::<u32>() as f64 / dist.len() as f64;
    let max = *dist.iter().max().unwrap();
    println!("ORB vs OpenCV 4.10: mean {mean:.2} bits, max {max}");
    // Measured: 0 bits with a rounding blur; mean 1.15 / max 3 with today's truncating
    // gaussian_blur; mean 50.6 / max 74 without any blur.
    assert!(
        max <= 10 && mean <= 2.5,
        "mean {mean:.2}, max {max}, per keypoint {dist:?}"
    );
}

/// purecv#124: only the pyramid levels descriptors are sampled from get blurred; detection
/// (FAST/Harris/orientation, exercised via `detect_and_compute` elsewhere) keeps using the
/// unblurred pyramid. This checks every octave gets its own 7x7/sigma=2/Reflect101 blur.
// miri: 8-level pyramid + 8 blurs on 240x320. No `unsafe`.
#[cfg_attr(miri, ignore)]
#[test]
fn test_orb_compute_blurs_the_keypoint_octave_level() {
    use crate::core::types::Size2i;
    use crate::features2d::build_orb_pyramid;
    use crate::imgproc::gaussian_blur;

    let img = lcg_textured(240, 320, 5);
    let pyr = build_orb_pyramid(&img, 8, 1.2).unwrap();
    let kps: Vec<KeyPoint> = (0..8)
        .map(|o| {
            let s = level_scale(1.2, o);
            let l = &pyr[o as usize];
            KeyPoint::new(
                Point2f::new((l.cols / 2) as f32 * s, (l.rows / 2) as f32 * s),
                31.0,
                30.0,
                0.0,
                o,
                -1,
            )
        })
        .collect();
    let desc = Orb::default().compute(&img, &kps).unwrap();
    for (o, kp) in kps.iter().enumerate() {
        let blurred = gaussian_blur(
            &pyr[o],
            Size2i::new(7, 7),
            2.0,
            2.0,
            BorderTypes::Reflect101,
        )
        .unwrap();
        let s = level_scale(1.2, o as i32);
        let mut lk = kp.clone();
        lk.pt.x /= s;
        lk.pt.y /= s;
        let want = compute_orb_descriptor(&blurred, &lk, 31, &BIT_PATTERN_31).unwrap();
        assert_eq!(&desc.data[o * 32..o * 32 + 32], &want[..], "octave {o}");
    }
}

// Guard against porting jsfeat's per-row FAST candidate-buffer bug (#136): jsfeat
// writes candidates into a per-row buffer 1-based but reads it back 0-based, so
// each row's last detectable candidate is silently dropped. purecv's FAST scans a
// full score map and has no such buffer, so this is not a fix for purecv — it is a
// regression guard that must keep passing if a future refactor ever introduces a
// similar per-row buffer. `28 = cols - 4` is the right-most column `Type9_16` can
// detect and `16 = rows - 4` is the bottom-most detectable row; expected detections
// were cross-checked against opencv.js (same 11 points).
#[test]
fn test_fast_keeps_last_candidate_of_each_row() {
    let rows = 20;
    let cols = 32;
    let background = 20u8;
    let dot = 220u8;
    let dot_coords: [(usize, usize); 11] = [
        (3, 3),
        (15, 3),
        (28, 3),
        (28, 8),
        (3, 12),
        (9, 12),
        (15, 12),
        (21, 12),
        (28, 12),
        (3, 16),
        (28, 16),
    ];

    let mut data = vec![background; rows * cols];
    for &(x, y) in &dot_coords {
        data[y * cols + x] = dot;
    }
    let img = Matrix::<u8>::from_vec(rows, cols, 1, data);

    let mut expected: Vec<(usize, usize)> = dot_coords.to_vec();
    expected.sort_by_key(|&(x, y)| (y, x));

    for nonmax in [true, false] {
        let detector = FastFeatureDetector::new(20, nonmax, FastType::Type9_16);
        let keypoints = detector.detect(&img).unwrap();

        let mut detected: Vec<(usize, usize)> = keypoints
            .iter()
            .map(|kp| (kp.pt.x.round() as usize, kp.pt.y.round() as usize))
            .collect();
        detected.sort_by_key(|&(x, y)| (y, x));

        assert_eq!(
            detected, expected,
            "nonmax={nonmax}: detected keypoints do not match the expected dot coordinates"
        );
    }
}

/// dev's `imgproc::resize` (before #236), kept verbatim as the reference for
/// `resize_bilinear_legacy`: ORB keeps this arithmetic until #193.
fn dev_resize_reference(src: &Matrix<u8>, dst_size: crate::core::types::Size<usize>) -> Matrix<u8> {
    let mut dst = Matrix::<u8>::new(dst_size.height, dst_size.width, src.channels);
    let scale_x = src.cols as f64 / dst_size.width as f64;
    let scale_y = src.rows as f64 / dst_size.height as f64;
    let channels = src.channels;
    let src_cols = src.cols;
    let src_rows = src.rows;
    let src_data = &src.data;
    dst.data
        .chunks_exact_mut(dst_size.width * channels)
        .enumerate()
        .for_each(|(y, row_dst)| {
            let src_y = (y as f64 + 0.5) * scale_y - 0.5;
            let src_y_floor = src_y.floor() as i32;
            let y0 = src_y_floor.clamp(0, src_rows as i32 - 1) as usize;
            let y1 = (src_y_floor + 1).clamp(0, src_rows as i32 - 1) as usize;
            let dy = src_y - src_y_floor as f64;

            for x in 0..dst_size.width {
                let src_x = (x as f64 + 0.5) * scale_x - 0.5;
                let src_x_floor = src_x.floor() as i32;
                let x0 = src_x_floor.clamp(0, src_cols as i32 - 1) as usize;
                let x1 = (src_x_floor + 1).clamp(0, src_cols as i32 - 1) as usize;
                let dx = src_x - src_x_floor as f64;

                for c in 0..channels {
                    let val00 = src_data[y0 * src_cols * channels + x0 * channels + c] as f64;
                    let val10 = src_data[y0 * src_cols * channels + x1 * channels + c] as f64;
                    let val01 = src_data[y1 * src_cols * channels + x0 * channels + c] as f64;
                    let val11 = src_data[y1 * src_cols * channels + x1 * channels + c] as f64;

                    let interpolated = (1.0 - dx) * (1.0 - dy) * val00
                        + dx * (1.0 - dy) * val10
                        + (1.0 - dx) * dy * val01
                        + dx * dy * val11;

                    row_dst[x * channels + c] = interpolated.round() as u8;
                }
            }
        });
    dst
}

/// D4 of #268: ORB's pyramid keeps dev's resize arithmetic until #193. The private helper must
/// equal dev's `resize` on seeded random images, 1 and 3 channels, including the ORB level
/// sizes of a 240x320 image (scale factor 1.2, 8 levels).
#[cfg_attr(miri, ignore)]
#[test]
fn resize_bilinear_legacy_equals_dev_resize() {
    use crate::core::types::Size;
    let mut rng = Lcg(0x5eed_0236);
    let mut cases: Vec<((usize, usize), (usize, usize))> = vec![
        ((8, 8), (5, 5)),
        ((8, 8), (4, 4)),
        ((5, 7), (11, 13)),
        ((37, 53), (17, 29)),
        ((64, 48), (100, 75)),
    ];
    // ORB level sizes: each level is resized from the previous one.
    let (mut rows, mut cols) = (240usize, 320usize);
    for level in 1..8 {
        let inv = 1.0 / level_scale(1.2, level);
        let next = (
            (240.0f32 * inv).round() as usize,
            (320.0f32 * inv).round() as usize,
        );
        cases.push(((rows, cols), next));
        (rows, cols) = next;
    }
    for &((r, c), (dr, dc)) in &cases {
        for channels in [1usize, 3] {
            let data = (0..r * c * channels)
                .map(|_| rng.below(256) as u8)
                .collect();
            let src = Matrix::from_vec(r, c, channels, data);
            let want = dev_resize_reference(&src, Size::new(dc, dr));
            let got = resize_bilinear_legacy(&src, Size::new(dc, dr)).unwrap();
            assert_eq!(got.data, want.data, "{r}x{c}x{channels} -> {dr}x{dc}");
        }
    }
}
