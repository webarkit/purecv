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
mod imgproc_tests {
    use crate::core::saturate::SaturatingOps;
    use crate::core::simd::SimdElement;
    use crate::core::*;
    use crate::imgproc::*;

    #[test]
    fn test_blur() {
        let m = Matrix::from_vec(3, 3, 1, vec![10u8, 10, 10, 10, 10, 10, 10, 10, 10]);
        let ksize = Size2i::new(3, 3);
        let res = blur(&m, ksize, Point2i::new(-1, -1), BorderTypes::Reflect101).unwrap();
        assert_eq!(res.data, vec![10u8; 9]);
    }

    #[test]
    fn test_box_filter() {
        let m = Matrix::from_vec(3, 3, 1, vec![1u8, 1, 1, 1, 1, 1, 1, 1, 1]);
        let ksize = Size2i::new(3, 3);
        // Sum should be 9 for each pixel because of border reflection
        let res = box_filter(
            &m,
            ksize,
            Point2i::new(-1, -1),
            false,
            BorderTypes::Reflect101,
        )
        .unwrap();
        for val in res.data {
            assert_eq!(val, 9u8);
        }
    }

    #[test]
    fn test_gaussian_blur() {
        let m = Matrix::from_vec(5, 5, 1, vec![100u8; 25]);
        let ksize = Size2i::new(3, 3);
        let res = gaussian_blur(&m, ksize, 1.0, 1.0, BorderTypes::Reflect101).unwrap();
        // A flat image stays flat: the kernel sums to one and the result is rounded.
        assert!(res.data.iter().all(|&v| v == 100));
    }

    /// #157: flat u8 images pass through `blur` and `gaussian_blur` unchanged at every level
    /// (truncation turned a flat 255 into 254), and the 7x7 sizes match ORB's.
    #[test]
    fn test_flat_u8_images_survive_blur() {
        // Every level natively; a sample under Miri, which interprets each pixel.
        let step = if cfg!(miri) { 51 } else { 1 };
        for level in (0..=255_u8).step_by(step) {
            let m = Matrix::from_vec(9, 9, 1, vec![level; 81]);
            for k in [3, 5, 7] {
                let ks = Size2i::new(k, k);
                let b = blur(&m, ks, Point2i::new(-1, -1), BorderTypes::Reflect101).unwrap();
                assert!(b.data.iter().all(|&v| v == level), "blur {k} level {level}");
            }
            for (k, s) in [(3, 0.0), (5, 1.5), (7, 2.0)] {
                let ks = Size2i::new(k, k);
                let g = gaussian_blur(&m, ks, s, s, BorderTypes::Reflect101).unwrap();
                assert!(
                    g.data.iter().all(|&v| v == level),
                    "gauss {k} level {level}"
                );
            }
            // #157 names no size for bilateral_filter: 9x9, 1 channel, d = 5, sigmas 10.
            let bf = bilateral_filter(&m, 5, 10.0, 10.0, BorderTypes::Reflect101).unwrap();
            assert!(
                bf.data.iter().all(|&v| v == level),
                "bilateral level {level}"
            );
        }
    }

    /// #157: integer outputs saturate instead of wrapping to 0. On a 0|255 step edge the
    /// 3x3 Sobel dx is 4 * 255 = 1020, which saturates to 255 (u8) and stays exact in i16;
    /// an unnormalised 3x3 box sum of 255 saturates to 255.
    #[test]
    fn test_integer_derivatives_and_box_sum_saturate() {
        let mut data = vec![0_u8; 36];
        for y in 0..6 {
            for x in 3..6 {
                data[y * 6 + x] = 255;
            }
        }
        let step = Matrix::from_vec(6, 6, 1, data);
        let s = sobel(&step, 1, 0, 3, 1.0, 0.0, BorderTypes::Replicate).unwrap();
        assert_eq!(*s.at(2, 2, 0).unwrap(), 255);
        assert_eq!(*s.at(2, 3, 0).unwrap(), 255);
        assert_eq!(*s.at(2, 0, 0).unwrap(), 0);
        let s16 = sobel(
            &step.convert_to::<i16>().unwrap(),
            1,
            0,
            3,
            1.0,
            0.0,
            BorderTypes::Replicate,
        )
        .unwrap();
        assert_eq!(*s16.at(2, 2, 0).unwrap(), 1020);

        let flat = Matrix::from_vec(4, 4, 1, vec![255_u8; 16]);
        let sum = box_filter(
            &flat,
            Size2i::new(3, 3),
            Point2i::new(-1, -1),
            false,
            BorderTypes::Reflect101,
        )
        .unwrap();
        assert!(sum.data.iter().all(|&v| v == 255));
    }

    #[test]
    fn test_median_blur() {
        // Create a 3x3 matrix with an outlier
        let mut data = vec![10u8; 9];
        data[4] = 255; // Center is outlier
        let src = Matrix::from_vec(3, 3, 1, data);

        // Median of [10, 10, 10, 10, 255, 10, 10, 10, 10] is 10
        let blur = median_blur(&src, 3).unwrap();
        assert_eq!(*blur.at(1, 1, 0).unwrap(), 10);
    }

    #[test]
    fn test_bilateral_filter() {
        // Create a 5x5 matrix with an edge
        let mut data = vec![0u8; 25];
        for x in 3..5 {
            for y in 0..5 {
                data[y * 5 + x] = 255;
            }
        }
        let src = Matrix::from_vec(5, 5, 1, data);

        let res = bilateral_filter(&src, 5, 50.0, 50.0, BorderTypes::Reflect101).unwrap();

        // Edge should be preserved.
        // Row 2, Col 2 is x=2, y=2. Value is 0.
        // Row 2, Col 3 is x=3, y=2. Value is 255.
        let val_at_2_2 = *res.at(2, 2, 0).unwrap();
        let val_at_2_3 = *res.at(2, 3, 0).unwrap();

        assert!(val_at_2_2 < 50);
        assert!(val_at_2_3 > 200);
    }

    #[test]
    fn test_sobel() {
        // Vertical edge: left half 0, right half 255
        let mut data = vec![0u8; 100];
        for x in 5..10 {
            for y in 0..10 {
                data[y * 10 + x] = 255;
            }
        }
        let src = Matrix::from_vec(10, 10, 1, data);

        // Sobel dx=1, dy=0 should detect the vertical edge (x direction derivative)
        // With ksize=3, scale=1.0, delta=0.0
        let _res = sobel(&src, 1, 0, 3, 1.0, 0.0, BorderTypes::Reflect101).unwrap();

        // At the edge (x=4 to x=5), the derivative should be high.
        // Neighbors: x=4 (0), x=6 (255) -> 255 - 0 = 255.
        // Sobel dx=1: [-1, 0, 1] smoothed by [1, 2, 1] vertically.
        // Total weight is 4. Result should be around 255 * 4 = 1020,
        // but it's cast back to u8 if T is u8.
        // Let's use f32 to avoid overflow for testing.

        let src_f32: Matrix<f32> =
            Matrix::from_vec(10, 10, 1, src.data.iter().map(|&v| v as f32).collect());
        let res_f32 = sobel(&src_f32, 1, 0, 3, 1.0, 0.0, BorderTypes::Reflect101).unwrap();

        let edge_val = *res_f32.at(5, 5, 0).unwrap();
        assert!(edge_val > 500.0); // 255 * 4 = 1020 expected for Sobel ksize=3
    }

    #[test]
    fn test_scharr() {
        let mut data = [0u8; 100];
        for x in 5..10 {
            for y in 0..10 {
                data[y * 10 + x] = 255;
            }
        }
        let src = Matrix::<f32>::from_vec(10, 10, 1, data.iter().map(|&v| v as f32).collect());

        let res = scharr(&src, 1, 0, 1.0, 0.0, BorderTypes::Reflect101).unwrap();
        let edge_val = *res.at(5, 5, 0).unwrap();
        // Scharr weight for center row is 10, total 3+10+3 = 16.
        // Expected: 255 * 16 = 4080
        assert!(edge_val > 2000.0);
    }

    #[test]
    fn test_laplacian() {
        // Uniform image
        let src = Matrix::<f32>::from_vec(5, 5, 1, vec![100.0; 25]);
        let res = laplacian(&src, 1, 1.0, 0.0, BorderTypes::Reflect101).unwrap();

        // Laplacian of a uniform field should be 0
        for &val in &res.data {
            assert!(val.abs() < 1e-5);
        }

        // Image with a peak at (2, 2)
        let mut src_peak = Matrix::<f64>::new(5, 5, 1);
        src_peak.set(2, 2, 0, 255.0);
        let res_peak = laplacian(&src_peak, 1, 1.0, 0.0, BorderTypes::Reflect101).unwrap();
        // Laplacian [0, 1, 0; 1, -4, 1; 0, 1, 0] * 255 = [..., -4*255, ...] = -1020
        assert!(((*res_peak.at(2, 2, 0).unwrap() + 1020.0f64).abs()) < 1e-5);
    }

    #[test]
    fn test_canny() {
        let mut data = vec![0u8; 100];
        for x in 4..7 {
            for y in 0..10 {
                data[y * 10 + x] = 255;
            }
        }
        let src = Matrix::from_vec(10, 10, 1, data);

        // One-pixel edges at x = 3 and x = 6, on every row: OpenCV keeps the first of two
        // equal magnitudes (imgproc_feature.py, "canny": "stripe_t50_t150").
        let edges = canny(&src, 50.0, 150.0, 3, false).unwrap();

        let row = [0, 0, 0, 255, 0, 0, 255, 0, 0, 0];
        assert_eq!(edges.data, row.repeat(10));
    }

    /// Canny's CV_16S Sobel on the square of the parity tests (20, with 220 in rows and columns
    /// 4..12), against `cv2.Sobel(sq, cv2.CV_16S, 1, 0, ksize=3)` (imgproc_feature.py, "canny":
    /// "sobel_dx_16s_square"); its border, reflect-101, gives the same values as replicate on
    /// this image. The image is symmetric, so dy is the transpose of dx.
    #[test]
    fn test_canny_sobel_16s() {
        #[rustfmt::skip]
        const DX: [i16; 256] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 200, 200, 0, 0, 0, 0, 0, 0, -200, -200, 0, 0, 0, 0, 0, 0, 600, 600, 0, 0, 0, 0, 0, 0, -600, -600, 0, 0, 0, 0, 0, 0, 800, 800, 0, 0, 0, 0, 0, 0, -800, -800, 0, 0, 0, 0, 0, 0, 800, 800, 0, 0, 0, 0, 0, 0, -800, -800, 0, 0, 0, 0, 0, 0, 800, 800, 0, 0, 0, 0, 0, 0, -800, -800, 0, 0, 0, 0, 0, 0, 800, 800, 0, 0, 0, 0, 0, 0, -800, -800, 0, 0, 0, 0, 0, 0, 800, 800, 0, 0, 0, 0, 0, 0, -800, -800, 0, 0, 0, 0, 0, 0, 800, 800, 0, 0, 0, 0, 0, 0, -800, -800, 0, 0, 0, 0, 0, 0, 600, 600, 0, 0, 0, 0, 0, 0, -600, -600, 0, 0, 0, 0, 0, 0, 200, 200, 0, 0, 0, 0, 0, 0, -200, -200, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        let mut sq = vec![20u8; 256];
        for y in 4..12 {
            for x in 4..12 {
                sq[y * 16 + x] = 220;
            }
        }
        let (dx, dy) = crate::imgproc::edge::canny_sobel_16s(&sq, 16, 16, 3).unwrap();
        assert_eq!(dx, DX);
        let dy_t: Vec<i16> = (0..256).map(|i| dy[(i % 16) * 16 + i / 16]).collect();
        assert_eq!(dy_t, DX);
    }

    /// Canny from derivatives: dx and dy must both hold rows * cols values.
    #[test]
    fn test_canny_16s_rejects_wrong_sizes() {
        use crate::imgproc::edge::canny_16s;
        let (a, b) = (vec![0i16; 12], vec![0i16; 11]);
        assert!(canny_16s(&a, &a, 3, 4, 1.0, 2.0, false).is_ok());
        for (dx, dy, rows, cols) in [
            (&a, &b, 3, 4),
            (&b, &a, 3, 4),
            (&b, &b, 3, 4),
            (&a, &a, 4, 4),
        ] {
            assert!(
                matches!(
                    canny_16s(dx, dy, rows, cols, 1.0, 2.0, false),
                    Err(PureCvError::InvalidInput(_))
                ),
                "{} {} {rows}x{cols}",
                dx.len(),
                dy.len()
            );
        }
        assert!(matches!(
            canny_16s(&a, &a, usize::MAX, 2, 1.0, 2.0, false),
            Err(PureCvError::InvalidInput(_))
        ));
    }

    /// `Canny(dx, dy, ...)` of derivatives without columns or rows is an empty output in
    /// OpenCV, not an error (`imgproc_feature.py`, "canny", "dx_dy_5x0" and "dx_dy_0x5").
    #[test]
    fn test_canny_16s_of_an_empty_size_is_empty() {
        use crate::imgproc::edge::canny_16s;
        for (rows, cols) in [(5, 0), (0, 5), (0, 0)] {
            assert_eq!(
                canny_16s(&[], &[], rows, cols, 50.0, 150.0, false).unwrap(),
                Vec::<u8>::new(),
                "{rows}x{cols}"
            );
        }
    }

    #[test]
    fn test_cvt_color() {
        let mut data = vec![0u8; 12];
        // 2x2 RGB image. R,G,B
        data[0] = 255; // Red
        data[4] = 255; // Green
        data[8] = 255; // Blue
        let rgb_src = Matrix::from_vec(2, 2, 3, data);

        let gray = cvt_color(&rgb_src, ColorConversionCode::COLOR_RGB2GRAY).unwrap();

        // cv2's values for pure red, green and blue (`imgproc_color_hist.py`, "cvt_color",
        // "rgb2gray" and "bgr2gray").
        assert_eq!(*gray.at(0, 0, 0).unwrap(), 76, "Red");
        assert_eq!(*gray.at(0, 1, 0).unwrap(), 150, "Green");
        assert_eq!(*gray.at(1, 0, 0).unwrap(), 29, "Blue");
        assert_eq!(*gray.at(1, 1, 0).unwrap(), 0);

        let mut bgr_data = vec![0u8; 12];
        bgr_data[0] = 255; // Blue
        bgr_data[4] = 255; // Green
        bgr_data[8] = 255; // Red
        let bgr_src = Matrix::from_vec(2, 2, 3, bgr_data);

        let gray_bgr = cvt_color(&bgr_src, ColorConversionCode::COLOR_BGR2GRAY).unwrap();
        assert_eq!(*gray_bgr.at(0, 0, 0).unwrap(), 29, "Blue");
        assert_eq!(*gray_bgr.at(0, 1, 0).unwrap(), 150, "Green");
        assert_eq!(*gray_bgr.at(1, 0, 0).unwrap(), 76, "Red");
        assert_eq!(*gray_bgr.at(1, 1, 0).unwrap(), 0);
    }

    #[test]
    fn test_threshold() {
        let data = vec![10u8, 50, 100, 150, 200, 250];
        let src = Matrix::from_vec(1, 6, 1, data);

        // Binary threshold at 127
        let (_, res) = threshold(&src, 127.0, 255.0, ThresholdTypes::THRESH_BINARY).unwrap();
        assert_eq!(res.data, vec![0, 0, 0, 255, 255, 255]);

        // Binary Inv threshold at 127
        let (_, res_inv) =
            threshold(&src, 127.0, 255.0, ThresholdTypes::THRESH_BINARY_INV).unwrap();
        assert_eq!(res_inv.data, vec![255, 255, 255, 0, 0, 0]);

        // Truncate at 127
        let (_, res_trunc) = threshold(&src, 127.0, 255.0, ThresholdTypes::THRESH_TRUNC).unwrap();
        assert_eq!(res_trunc.data, vec![10, 50, 100, 127, 127, 127]);

        // ToZero at 127
        let (_, res_zero) = threshold(&src, 127.0, 255.0, ThresholdTypes::THRESH_TOZERO).unwrap();
        assert_eq!(res_zero.data, vec![0, 0, 0, 150, 200, 250]);

        // ToZero Inv at 127
        let (_, res_zero_inv) =
            threshold(&src, 127.0, 255.0, ThresholdTypes::THRESH_TOZERO_INV).unwrap();
        assert_eq!(res_zero_inv.data, vec![10, 50, 100, 0, 0, 0]);
    }

    // -------------------------------------------------------------------
    //  Color conversion: larger-image equivalence tests
    // -------------------------------------------------------------------

    #[test]
    fn test_cvt_color_rgb_to_gray_large() {
        // 64×64 RGB image with gradient pattern
        let rows = 64;
        let cols = 64;
        let mut data = vec![0u8; rows * cols * 3];
        for i in 0..rows * cols {
            data[i * 3] = (i % 256) as u8; // R
            data[i * 3 + 1] = ((i * 3) % 256) as u8; // G
            data[i * 3 + 2] = ((i * 7) % 256) as u8; // B
        }
        let src = Matrix::from_vec(rows, cols, 3, data.clone());
        let gray = cvt_color(&src, ColorConversionCode::COLOR_RGB2GRAY).unwrap();

        assert_eq!(gray.rows, rows);
        assert_eq!(gray.cols, cols);
        assert_eq!(gray.channels, 1);

        // Verify every pixel is within ±1 of the float formula
        for i in 0..rows * cols {
            let r = data[i * 3] as f32;
            let g = data[i * 3 + 1] as f32;
            let b = data[i * 3 + 2] as f32;
            let expected = (0.299 * r + 0.587 * g + 0.114 * b).round() as i16;
            let actual = gray.data[i] as i16;
            assert!(
                (expected - actual).abs() <= 1,
                "Pixel {i}: expected ~{expected}, got {actual}"
            );
        }
    }

    #[test]
    fn test_cvt_color_bgr_to_gray_large() {
        let rows = 64;
        let cols = 64;
        let mut data = vec![0u8; rows * cols * 3];
        for i in 0..rows * cols {
            data[i * 3] = ((i * 7) % 256) as u8; // B
            data[i * 3 + 1] = ((i * 3) % 256) as u8; // G
            data[i * 3 + 2] = (i % 256) as u8; // R
        }
        let src = Matrix::from_vec(rows, cols, 3, data.clone());
        let gray = cvt_color(&src, ColorConversionCode::COLOR_BGR2GRAY).unwrap();

        for i in 0..rows * cols {
            let b = data[i * 3] as f32;
            let g = data[i * 3 + 1] as f32;
            let r = data[i * 3 + 2] as f32;
            let expected = (0.299 * r + 0.587 * g + 0.114 * b).round() as i16;
            let actual = gray.data[i] as i16;
            assert!(
                (expected - actual).abs() <= 1,
                "Pixel {i}: expected ~{expected}, got {actual}"
            );
        }
    }

    #[test]
    fn test_cvt_color_rgba_to_gray_large() {
        let rows = 32;
        let cols = 32;
        let mut data = vec![0u8; rows * cols * 4];
        for i in 0..rows * cols {
            data[i * 4] = (i % 256) as u8; // R
            data[i * 4 + 1] = ((i * 3) % 256) as u8; // G
            data[i * 4 + 2] = ((i * 7) % 256) as u8; // B
            data[i * 4 + 3] = 255; // A
        }
        let src = Matrix::from_vec(rows, cols, 4, data.clone());
        let gray = cvt_color(&src, ColorConversionCode::COLOR_RGBA2GRAY).unwrap();

        for i in 0..rows * cols {
            let r = data[i * 4] as f32;
            let g = data[i * 4 + 1] as f32;
            let b = data[i * 4 + 2] as f32;
            let expected = (0.299 * r + 0.587 * g + 0.114 * b).round() as i16;
            let actual = gray.data[i] as i16;
            assert!(
                (expected - actual).abs() <= 1,
                "Pixel {i}: expected ~{expected}, got {actual}"
            );
        }
    }

    // -------------------------------------------------------------------
    //  Threshold: all types equivalence tests
    // -------------------------------------------------------------------

    #[test]
    fn test_threshold_all_types_u8() {
        // Larger input to exercise SIMD paths
        let data: Vec<u8> = (0..256).map(|i| i as u8).collect();
        let src = Matrix::from_vec(1, 256, 1, data);

        // BINARY
        let (_, res) = threshold(&src, 127.0, 200.0, ThresholdTypes::THRESH_BINARY).unwrap();
        for i in 0..256 {
            let expected: u8 = if (i as u8) > 127 { 200 } else { 0 };
            assert_eq!(res.data[i], expected, "BINARY mismatch at {i}");
        }

        // BINARY_INV
        let (_, res) = threshold(&src, 127.0, 200.0, ThresholdTypes::THRESH_BINARY_INV).unwrap();
        for i in 0..256 {
            let expected: u8 = if (i as u8) > 127 { 0 } else { 200 };
            assert_eq!(res.data[i], expected, "BINARY_INV mismatch at {i}");
        }

        // TRUNC
        let (_, res) = threshold(&src, 127.0, 200.0, ThresholdTypes::THRESH_TRUNC).unwrap();
        for i in 0..256 {
            let expected: u8 = if (i as u8) > 127 { 127 } else { i as u8 };
            assert_eq!(res.data[i], expected, "TRUNC mismatch at {i}");
        }

        // TOZERO
        let (_, res) = threshold(&src, 127.0, 200.0, ThresholdTypes::THRESH_TOZERO).unwrap();
        for i in 0..256 {
            let expected: u8 = if (i as u8) > 127 { i as u8 } else { 0 };
            assert_eq!(res.data[i], expected, "TOZERO mismatch at {i}");
        }

        // TOZERO_INV
        let (_, res) = threshold(&src, 127.0, 200.0, ThresholdTypes::THRESH_TOZERO_INV).unwrap();
        for i in 0..256 {
            let expected: u8 = if (i as u8) > 127 { 0 } else { i as u8 };
            assert_eq!(res.data[i], expected, "TOZERO_INV mismatch at {i}");
        }
    }

    #[test]
    fn test_threshold_f32() {
        let data: Vec<f32> = (0..100).map(|i| i as f32 * 0.01).collect();
        let src = Matrix::from_vec(1, 100, 1, data);

        let (_, res) = threshold(&src, 0.5, 1.0, ThresholdTypes::THRESH_BINARY).unwrap();
        for i in 0..100 {
            let val = i as f32 * 0.01;
            let expected: f32 = if val > 0.5 { 1.0 } else { 0.0 };
            assert!(
                (res.data[i] - expected).abs() < 1e-5,
                "f32 BINARY mismatch at {i}: expected {expected}, got {}",
                res.data[i]
            );
        }
    }

    // -----------------------------------------------------------------------
    // Gray-to-color conversions
    // -----------------------------------------------------------------------

    #[test]
    fn test_cvt_color_gray_to_rgb() {
        let m = Matrix::from_vec(1, 2, 1, vec![100u8, 200]);
        let r = cvt_color_gray_to_rgb(&m).unwrap();
        assert_eq!(r.channels, 3);
        assert_eq!(r.data, vec![100u8, 100, 100, 200, 200, 200]);
    }

    #[test]
    fn test_cvt_color_gray_to_bgr() {
        let m = Matrix::from_vec(1, 2, 1, vec![100u8, 200]);
        let r = cvt_color_gray_to_bgr(&m).unwrap();
        assert_eq!(r.channels, 3);
        assert_eq!(r.data, vec![100u8, 100, 100, 200, 200, 200]);
    }

    #[test]
    fn test_cvt_color_gray_to_rgba() {
        let m = Matrix::from_vec(1, 2, 1, vec![100u8, 200]);
        let r = cvt_color_gray_to_rgba(&m).unwrap();
        assert_eq!(r.channels, 4);
        assert_eq!(r.data, vec![100u8, 100, 100, 255, 200, 200, 200, 255]);
    }

    #[test]
    fn test_cvt_color_gray_to_bgra() {
        let m = Matrix::from_vec(1, 2, 1, vec![100u8, 200]);
        let r = cvt_color_gray_to_bgra(&m).unwrap();
        assert_eq!(r.channels, 4);
        assert_eq!(r.data, vec![100u8, 100, 100, 255, 200, 200, 200, 255]);
    }

    #[test]
    fn test_gray_to_color_error() {
        // Non-grayscale input (3 channels) should error
        let m = Matrix::from_vec(1, 1, 3, vec![1u8, 2, 3]);
        assert!(cvt_color_gray_to_rgb(&m).is_err());
        assert!(cvt_color_gray_to_bgr(&m).is_err());
        assert!(cvt_color_gray_to_rgba(&m).is_err());
        assert!(cvt_color_gray_to_bgra(&m).is_err());
    }

    /// A wrong channel count and an empty image are `InvalidInput` in all nine functions, and
    /// the message names the function. cv2 rejects both (`imgproc_color_hist.py`, "cvt_color",
    /// "rgb2gray_wrong_channels" and "*_empty_*").
    #[test]
    fn test_cvt_color_invalid_input() {
        type Convert = fn(&Matrix<u8>) -> crate::core::error::Result<Matrix<u8>>;
        let cases: [(&str, usize, ColorConversionCode, Convert); 8] = [
            (
                "cvt_color_rgb_to_gray",
                3,
                ColorConversionCode::COLOR_RGB2GRAY,
                cvt_color_rgb_to_gray,
            ),
            (
                "cvt_color_bgr_to_gray",
                3,
                ColorConversionCode::COLOR_BGR2GRAY,
                cvt_color_bgr_to_gray,
            ),
            (
                "cvt_color_rgba_to_gray",
                4,
                ColorConversionCode::COLOR_RGBA2GRAY,
                cvt_color_rgba_to_gray,
            ),
            (
                "cvt_color_bgra_to_gray",
                4,
                ColorConversionCode::COLOR_BGRA2GRAY,
                cvt_color_bgra_to_gray,
            ),
            (
                "cvt_color_gray_to_rgb",
                1,
                ColorConversionCode::COLOR_GRAY2RGB,
                cvt_color_gray_to_rgb,
            ),
            (
                "cvt_color_gray_to_bgr",
                1,
                ColorConversionCode::COLOR_GRAY2BGR,
                cvt_color_gray_to_bgr,
            ),
            (
                "cvt_color_gray_to_rgba",
                1,
                ColorConversionCode::COLOR_GRAY2RGBA,
                cvt_color_gray_to_rgba,
            ),
            (
                "cvt_color_gray_to_bgra",
                1,
                ColorConversionCode::COLOR_GRAY2BGRA,
                cvt_color_gray_to_bgra,
            ),
        ];
        for (name, channels, code, convert) in cases {
            for (rows, cols, cn, detail) in [
                (2, 2, 2, "(got 2)"),
                (0, 4, channels, "(got 0x4)"),
                (4, 0, channels, "(got 4x0)"),
                (0, 0, channels, "(got 0x0)"),
            ] {
                let src = Matrix::<u8>::new(rows, cols, cn);
                for result in [convert(&src), cvt_color(&src, code)] {
                    match result {
                        Err(PureCvError::InvalidInput(msg)) => assert!(
                            msg.starts_with(&format!("{name}: ")) && msg.ends_with(detail),
                            "{name} {rows}x{cols}x{cn}: {msg}"
                        ),
                        other => panic!("{name} {rows}x{cols}x{cn}: {other:?}"),
                    }
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // Kernel helpers
    // -----------------------------------------------------------------------

    #[test]
    fn test_get_gaussian_kernel() {
        // Single element
        let k = get_gaussian_kernel(1, 1.0);
        assert_eq!(k.len(), 1);
        assert!((k[0] - 1.0).abs() < 1e-9);

        // 3-element kernel: symmetric, sums to ~1.0, center is max
        let k = get_gaussian_kernel(3, 1.0);
        assert_eq!(k.len(), 3);
        let sum: f64 = k.iter().sum();
        assert!((sum - 1.0).abs() < 1e-9);
        assert!((k[0] - k[2]).abs() < 1e-9); // symmetric
        assert!(k[1] > k[0]); // center is max
    }

    #[test]
    fn test_get_sobel_kernels() {
        // dx=1, dy=0: Sobel X derivative
        let (kx, ky) = get_sobel_kernels(3, 1, 0);
        assert_eq!(kx, vec![-1.0, 0.0, 1.0]);
        assert_eq!(ky, vec![1.0, 2.0, 1.0]);

        // dx=0, dy=1: Sobel Y derivative
        let (kx, ky) = get_sobel_kernels(3, 0, 1);
        assert_eq!(kx, vec![1.0, 2.0, 1.0]);
        assert_eq!(ky, vec![-1.0, 0.0, 1.0]);
    }

    // -----------------------------------------------------------------------
    // Feature / corner detection tests
    // -----------------------------------------------------------------------

    /// Build a 20×20 image with a bright square (corners visible at four locations).
    fn make_corner_image() -> Matrix<f32> {
        let rows = 20;
        let cols = 20;
        let mut data = vec![0.0f32; rows * cols];
        // Fill the interior rectangle [6..14, 6..14] with 255.
        for y in 6..14 {
            for x in 6..14 {
                data[y * cols + x] = 255.0;
            }
        }
        Matrix::from_vec(rows, cols, 1, data)
    }

    #[test]
    fn test_corner_harris_uniform_image() {
        // Uniform image → no corners → Harris response should be near zero everywhere.
        let src = Matrix::<f32>::from_vec(10, 10, 1, vec![50.0; 100]);
        let result = corner_harris(&src, 3, 3, 0.04, BorderTypes::Reflect101).unwrap();
        for &v in &result.data {
            assert!(
                v.abs() < 1e-3,
                "uniform image Harris response {v} not near 0"
            );
        }
    }

    #[test]
    fn test_corner_harris_detects_corners() {
        let src = make_corner_image();
        let response = corner_harris(&src, 3, 3, 0.04, BorderTypes::Reflect101).unwrap();

        // The four actual corners of the bright rectangle are at approximately
        // (6,6), (6,13), (13,6), (13,13).  Harris response should be positive there.
        for &(row, col) in &[(6usize, 6usize), (6, 13), (13, 6), (13, 13)] {
            let v = *response.at(row as i32, col as i32, 0).unwrap();
            assert!(
                v > 0.0,
                "expected positive Harris response at ({row},{col}), got {v}"
            );
        }
    }

    #[test]
    fn test_corner_min_eigen_val_uniform() {
        let src = Matrix::<f32>::from_vec(10, 10, 1, vec![128.0; 100]);
        let result = corner_min_eigen_val(&src, 3, 3, BorderTypes::Reflect101).unwrap();
        for &v in &result.data {
            assert!(v.abs() < 1e-3, "uniform image min-eigenval {v} not near 0");
        }
    }

    #[test]
    fn test_corner_min_eigen_val_detects_corners() {
        let src = make_corner_image();
        let response = corner_min_eigen_val(&src, 3, 3, BorderTypes::Reflect101).unwrap();

        // Min-eigenvalue (Shi-Tomasi) should be positive at actual corners.
        for &(row, col) in &[(6usize, 6usize), (6, 13), (13, 6), (13, 13)] {
            let v = *response.at(row as i32, col as i32, 0).unwrap();
            assert!(
                v > 0.0,
                "expected positive min-eigenval at ({row},{col}), got {v}"
            );
        }
    }

    #[test]
    fn test_corner_eigen_vals_and_vecs_shape() {
        let src = make_corner_image();
        let result = corner_eigen_vals_and_vecs(&src, 3, 3, BorderTypes::Reflect101).unwrap();

        // Output must be 6-channel, same spatial size as input.
        assert_eq!(result.rows, src.rows);
        assert_eq!(result.cols, src.cols);
        assert_eq!(result.channels, 6);
    }

    #[test]
    fn test_corner_eigen_vals_and_vecs_ordering() {
        let src = make_corner_image();
        let result = corner_eigen_vals_and_vecs(&src, 3, 3, BorderTypes::Reflect101).unwrap();

        // λ1 ≥ λ2 everywhere.
        for i in 0..src.rows * src.cols {
            let lambda1 = result.data[i * 6];
            let lambda2 = result.data[i * 6 + 1];
            assert!(
                lambda1 >= lambda2 - 1e-5,
                "pixel {i}: λ1={lambda1} < λ2={lambda2}"
            );
        }
    }

    /// Images smaller than the block and the kernels, with every accepted border, and a matrix
    /// whose data is shorter than its size: no panic, and finite values.
    #[test]
    fn test_corner_responses_small_and_malformed_images() {
        let borders = [
            BorderTypes::Constant,
            BorderTypes::Replicate,
            BorderTypes::Reflect,
            BorderTypes::Reflect101,
            BorderTypes::Isolated,
        ];
        for (rows, cols) in [(1, 1), (1, 4), (3, 1), (2, 3)] {
            let data = (0..rows * cols).map(|i| (i * i) as f32).collect();
            let src = Matrix::<f32>::from_vec(rows, cols, 1, data);
            for border in borders {
                for (block, ksize) in [(1, 1), (3, -1), (5, 5), (6, 7)] {
                    let r = corner_eigen_vals_and_vecs(&src, block, ksize, border).unwrap();
                    assert!(r.data.iter().all(|v| v.is_finite()));
                    let r = pre_corner_detect(&src, ksize.max(1), border).unwrap();
                    assert!(r.data.iter().all(|v| v.is_finite()));
                }
            }
        }

        let mut short = Matrix::<u8>::new(4, 4, 1);
        short.data.truncate(15);
        assert!(corner_harris(&short, 3, 3, 0.04, BorderTypes::Reflect101).is_err());
        assert!(pre_corner_detect(&short, 3, BorderTypes::Reflect101).is_err());
    }

    /// OpenCV 4.10.0's corner functions raise for Wrap and Transparent
    /// (`scripts/opencv_ref/imgproc_border_types.py`).
    #[test]
    fn test_corner_responses_reject_wrap_and_transparent() {
        fn check<T>(src: &Matrix<T>)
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
            fn expect(name: &str, res: crate::core::error::Result<Matrix<f32>>) {
                match res {
                    Err(PureCvError::InvalidInput(msg)) => {
                        assert!(msg.starts_with(&format!("{name}:")), "{msg}");
                    }
                    Err(e) => panic!("{name}: {e}"),
                    Ok(_) => panic!("{name} returned Ok"),
                }
            }
            for border in [BorderTypes::Wrap, BorderTypes::Transparent] {
                for (block, ksize) in [(1, 1), (3, 3), (3, -1)] {
                    let res = corner_eigen_vals_and_vecs(src, block, ksize, border);
                    expect("corner_eigen_vals_and_vecs", res);
                    let res = corner_min_eigen_val(src, block, ksize, border);
                    expect("corner_min_eigen_val", res);
                    let res = corner_harris(src, block, ksize, 0.04, border);
                    expect("corner_harris", res);
                }
                for ksize in [1, 3, 5] {
                    expect("pre_corner_detect", pre_corner_detect(src, ksize, border));
                }
            }
        }

        let data: Vec<u8> = (0..12).map(|i| i * 17).collect();
        check(&Matrix::from_vec(3, 4, 1, data.clone()));
        let data = data.iter().map(|&v| f32::from(v)).collect();
        check(&Matrix::<f32>::from_vec(3, 4, 1, data));
    }

    #[test]
    fn test_good_features_to_track_count() {
        let src = make_corner_image();
        let corners = good_features_to_track(&src, 10, 0.01, 3.0, 3, false, 0.04).unwrap();

        // The bright square has 4 visible corners; we should detect at least some.
        assert!(!corners.is_empty(), "expected at least one corner detected");
        assert!(
            corners.len() <= 10,
            "more corners than max_corners: {}",
            corners.len()
        );
    }

    #[test]
    fn test_good_features_to_track_min_distance() {
        let src = make_corner_image();
        let corners = good_features_to_track(&src, 20, 0.01, 5.0, 3, false, 0.04).unwrap();

        // Check that no two corners are within min_distance of each other.
        for i in 0..corners.len() {
            for j in (i + 1)..corners.len() {
                let dx = corners[i].x - corners[j].x;
                let dy = corners[i].y - corners[j].y;
                let dist = ((dx * dx + dy * dy) as f64).sqrt();
                assert!(
                    dist >= 4.9,
                    "corners {i} and {j} are too close: dist={dist:.3}"
                );
            }
        }
    }

    #[test]
    fn test_good_features_to_track_invalid_quality() {
        let src = make_corner_image();
        assert!(good_features_to_track(&src, 10, 0.0, 3.0, 3, false, 0.04).is_err());
        // No response is above 1.5 times the largest one: no corners, as in OpenCV.
        let corners = good_features_to_track(&src, 10, 1.5, 3.0, 3, false, 0.04).unwrap();
        assert!(corners.is_empty());
    }

    #[test]
    fn test_good_features_to_track_odd_input() {
        let src = make_corner_image();
        let params = GoodFeaturesParams::default();
        let track = |src: &Matrix<f32>, distance, mask: Option<&Matrix<u8>>| {
            good_features_to_track_with(src, 0, 0.01, distance, mask, &params)
        };
        // OpenCV's grid cell is an int: a huge distance leaves the strongest corner.
        for distance in [1e10, f64::MAX, f64::INFINITY] {
            assert_eq!(track(&src, distance, None).unwrap().0.len(), 1);
        }

        let mut mask = Matrix::<u8>::new(src.rows, src.cols, 1);
        mask.data.pop();
        assert!(track(&src, 1.0, Some(&mask)).is_err());
        let mut short = src.clone();
        short.data.pop();
        assert!(track(&short, 1.0, None).is_err());

        for odd in [f32::NAN, f32::INFINITY, f32::MAX] {
            let mut src = src.clone();
            src.set(2, 3, 0, odd);
            let (corners, quality) = track(&src, 1.0, None).unwrap();
            assert_eq!(corners.len(), quality.len());
            assert!(quality.iter().all(|q| !q.is_nan()));
        }
    }

    #[test]
    fn test_corner_sub_pix_empty_corners() {
        use crate::core::types::{TermCriteria, TermType};
        let src = make_corner_image();
        let mut corners: Vec<crate::core::Point2f> = Vec::new();
        let result = corner_sub_pix(
            &src,
            &mut corners,
            crate::core::Size2i::new(5, 5),
            crate::core::Size2i::new(-1, -1),
            TermCriteria::new(TermType::Both, 30, 0.01),
        );
        assert!(result.is_ok());
        assert!(corners.is_empty());
    }

    #[test]
    fn test_corner_sub_pix_refines_toward_corner() {
        use crate::core::types::{TermCriteria, TermType};

        let src = make_corner_image();

        // Detect corners first.
        let mut corners = good_features_to_track(&src, 4, 0.01, 3.0, 3, false, 0.04).unwrap();
        if corners.is_empty() {
            return; // no corners detected — skip refinement test
        }

        let initial_x = corners[0].x;
        let initial_y = corners[0].y;

        corner_sub_pix(
            &src,
            &mut corners,
            crate::core::Size2i::new(5, 5),
            crate::core::Size2i::new(-1, -1),
            TermCriteria::new(TermType::Both, 40, 0.001),
        )
        .unwrap();

        let refined_x = corners[0].x;
        let refined_y = corners[0].y;

        // Refined position must remain within the image bounds.
        assert!(
            refined_x >= 0.0 && refined_x < src.cols as f32,
            "refined x {refined_x} out of image width {}",
            src.cols
        );
        assert!(
            refined_y >= 0.0 && refined_y < src.rows as f32,
            "refined y {refined_y} out of image height {}",
            src.rows
        );

        // The refinement should not move the corner by more than win_size pixels.
        let dx = (refined_x - initial_x).abs();
        let dy = (refined_y - initial_y).abs();
        assert!(
            dx <= 6.0 && dy <= 6.0,
            "corner moved too far: Δx={dx:.2}, Δy={dy:.2}"
        );
    }

    /// The private helper of `corner_sub_pix`, exact on 9x11 images: `asymmetric_u8`, and the same
    /// divided by 7 for f32. The values are "get_rect_sub_pix" of
    /// scripts/opencv_ref/imgproc_feature.py, where the last comment of each line names the case.
    #[test]
    #[allow(clippy::approx_constant, clippy::excessive_precision)]
    fn test_sample_patch_matches_opencv() {
        use crate::imgproc::feature::CornerPixels;
        use crate::imgproc::samplers::sample_patch;
        let u8s: Vec<u8> = (0..99)
            .map(|i| match (i / 11, i % 11) {
                (1..5, 0..5) => 200,
                (y @ 5.., x @ 7..) => ((7 * y + 13 * x) * 37 % 256) as u8,
                _ => 40,
            })
            .collect();
        let f32s: Vec<f32> = u8s.iter().map(|&v| v as f32 / 7.0).collect();
        // Columns of the patch, centre, the patch of the u8 image, the patch of the f32 one.
        type Case = (usize, (f32, f32), &'static [f32], &'static [f32]);
        #[rustfmt::skip]
        let cases: &[Case] = &[
            (3, (4.3, 4.85), &[144.00002, 112.79999, 40.0, 40.0, 40.0, 40.0], &[20.57143, 16.114285, 5.7142863, 5.7142863, 5.7142863, 5.7142863]), // inside
            (3, (8.0, 5.5), &[53.9969, 23.022501, 247.99689, 56.996902, 26.022501, 250.99692], &[7.714286, 3.2857144, 35.42857, 8.142858, 3.7142856, 35.857143]), // inside_whole_pixels
            (3, (8.9, 6.9), &[30.30001, 229.6999, 224.3, 33.30001, 140.53992, 217.05997], &[4.328573, 32.81427, 32.04286, 4.757145, 20.07713, 31.008566]), // last_inside
            (3, (9.0, 6.9), &[27.2, 252.2, 221.20001, 30.2, 152.79997, 224.2], &[3.885714, 36.028572, 31.6, 4.3142858, 21.828568, 32.028572]), // last_column
            (3, (0.3, 3.85), &[200.0, 200.00002, 200.00002, 144.00002, 144.00003, 144.00003], &[28.571426, 28.57143, 28.57143, 20.57143, 20.571432, 20.571432]), // left
            (3, (9.6, 6.2), &[160.1001, 231.49998, 219.1, 163.10008, 234.49998, 222.1], &[22.87144, 33.071426, 31.3, 23.300013, 33.5, 31.72857]), // right
            (3, (4.4, 0.2), &[40.0, 40.0, 40.0, 152.0, 107.19999, 40.0], &[5.714286, 5.714286, 5.714286, 21.714287, 15.314284, 5.714286]), // top
            (3, (8.3, 7.9), &[51.899994, 66.98002, 174.22, 53.699993, 22.699995, 68.50004], &[7.4142847, 9.568573, 24.88857, 7.6714277, 3.2428565, 9.78572]), // bottom
            (3, (-0.5, -0.5), &[40.0, 40.0, 40.0, 40.0, 40.0, 40.0], &[5.714286, 5.714286, 5.714286, 5.714286, 5.714286, 5.714286]), // top_left
            (3, (10.45, 8.4), &[116.030014, 225.7, 225.7, 102.249954, 226.0, 226.0], &[16.575716, 32.242855, 32.242855, 14.607136, 32.285713, 32.285713]), // bottom_right
            (3, (-7.6, 4.3), &[200.0, 200.0, 200.0, 71.99997, 71.99997, 71.99997], &[28.571426, 28.571426, 28.571426, 10.285709, 10.285709, 10.285709]), // outside_left
            (3, (15.2, 12.7), &[226.0, 226.0, 226.0, 226.0, 226.0, 226.0], &[32.285713, 32.285713, 32.285713, 32.285713, 32.285713, 32.285713]), // outside_bottom_right
            (13, (5.3, 4.2), &[200.0, 200.0, 200.0, 200.0, 200.0, 151.99998, 40.0, 40.0, 40.0, 40.0, 40.0, 40.0, 40.0, 88.00003, 88.00003, 88.00003, 88.00003, 88.00003, 73.60001, 40.0, 42.940002, 43.289993, 75.35002, 179.08997, 163.89996, 163.89996], &[28.571428, 28.571428, 28.571428, 28.571428, 28.571428, 21.714283, 5.714286, 5.714286, 5.714286, 5.714286, 5.714286, 5.714286, 5.714286, 12.571433, 12.571433, 12.571433, 12.571433, 12.571433, 10.514288, 5.714286, 6.1342864, 6.184285, 10.764288, 25.584278, 23.41428, 23.41428]), // wider_than_the_image
            (3, (8.3, 4.2), &[39.999996, 39.999996, 39.999996, 39.999996, 39.999996, 39.999996, 39.999996, 39.999996, 39.999996, 39.999996, 39.999996, 39.999996, 39.999996, 39.999996, 39.999996, 40.94, 50.1, 79.73996, 45.299995, 91.10004, 239.3, 48.29999, 94.100044, 242.29999, 51.29999, 81.74004, 209.46005, 53.699993, 22.699993, 68.500046, 53.699993, 22.699993, 68.500046], &[5.7142854, 5.7142854, 5.7142854, 5.7142854, 5.7142854, 5.7142854, 5.7142854, 5.7142854, 5.7142854, 5.7142854, 5.7142854, 5.7142854, 5.7142854, 5.7142854, 5.7142854, 5.848571, 7.1571426, 11.391423, 6.471428, 13.014292, 34.185715, 6.8999996, 13.4428625, 34.614285, 7.3285704, 11.677149, 29.922863, 7.671428, 3.2428565, 9.78572, 7.671428, 3.2428565, 9.78572]), // taller_than_the_image
        ];
        for &(patch_cols, (x, y), want_u8, want_f32) in cases {
            let center = Point2f::new(x, y);
            let mut patch = vec![0.0f32; want_u8.len()];
            sample_patch(&CornerPixels::U8(&u8s), 11, center, patch_cols, &mut patch);
            assert_eq!(patch, want_u8, "u8 {x}, {y}");
            sample_patch(
                &CornerPixels::F32(&f32s),
                11,
                center,
                patch_cols,
                &mut patch,
            );
            assert_eq!(patch, want_f32, "f32 {x}, {y}");
        }
    }

    /// The largest and the smallest `i32` as window, data shorter than the image, and pixels
    /// that are not finite or are huge: errors or finite corners, no panic.
    #[test]
    fn test_corner_sub_pix_odd_input() {
        use crate::core::types::{TermCriteria, TermType};
        let src = make_corner_image();
        let refine = |src: &Matrix<f32>, win: i32, zone: i32| {
            let mut corners = [Point2f::new(4.0, 4.0), Point2f::new(0.0, 7.0)];
            let (win, zone) = (Size2i::new(win, win), Size2i::new(zone, zone));
            let criteria = TermCriteria::new(TermType::Both, i32::MAX, -1.0);
            corner_sub_pix(src, &mut corners, win, zone, criteria).map(|()| corners)
        };
        assert!(refine(&src, i32::MAX, -1).is_err());
        assert!(refine(&src, i32::MIN, -1).is_err());
        assert!(refine(&src, 2, i32::MAX).is_ok());
        let mut short = src.clone();
        short.data.pop();
        assert!(refine(&short, 2, -1).is_err());
        for odd in [f32::NAN, f32::INFINITY, f32::MAX] {
            let mut src = src.clone();
            src.set(4, 5, 0, odd);
            let corners = refine(&src, 2, -1).unwrap();
            assert!(corners.iter().all(|p| p.x.is_finite() && p.y.is_finite()));
        }
    }

    #[test]
    fn test_pre_corner_detect_uniform_image() {
        // Uniform image → all derivatives are zero → pre_corner_detect result ≈ 0.
        let src = Matrix::<f32>::from_vec(10, 10, 1, vec![100.0; 100]);
        let result = pre_corner_detect(&src, 3, BorderTypes::Reflect101).unwrap();
        for &v in &result.data {
            assert!(
                v.abs() < 1e-2,
                "uniform image pre_corner_detect {v} not near 0"
            );
        }
    }

    #[test]
    fn test_pre_corner_detect_output_shape() {
        let src = make_corner_image();
        let result = pre_corner_detect(&src, 3, BorderTypes::Reflect101).unwrap();
        assert_eq!(result.rows, src.rows);
        assert_eq!(result.cols, src.cols);
        assert_eq!(result.channels, 1);
    }

    // -------------------------------------------------------------------
    //  Morphological operations
    // -------------------------------------------------------------------

    #[test]
    fn test_get_structuring_element_rect() {
        let kernel = get_structuring_element(
            MorphShapes::Rect,
            types::Size::new(3_usize, 3_usize),
            types::Point::new(-1_i32, -1_i32),
        )
        .unwrap();
        assert_eq!(kernel.rows, 3);
        assert_eq!(kernel.cols, 3);
        // A 3×3 rect kernel should be all 1s
        assert!(kernel.data.iter().all(|&v| v == 1));
    }

    #[test]
    fn test_get_structuring_element_cross() {
        let kernel = get_structuring_element(
            MorphShapes::Cross,
            types::Size::new(5_usize, 5_usize),
            types::Point::new(-1_i32, -1_i32),
        )
        .unwrap();
        assert_eq!(kernel.rows, 5);
        assert_eq!(kernel.cols, 5);

        // Centre row (row 2) should be all 1s
        for c in 0..5 {
            assert_eq!(*kernel.get(2, c, 0).unwrap(), 1, "centre row col {c}");
        }
        // Centre column (col 2) in non-centre rows should be 1
        for r in 0..5 {
            assert_eq!(*kernel.get(r, 2, 0).unwrap(), 1, "centre col row {r}");
        }
        // Corners should be 0
        assert_eq!(*kernel.get(0, 0, 0).unwrap(), 0);
        assert_eq!(*kernel.get(0, 4, 0).unwrap(), 0);
        assert_eq!(*kernel.get(4, 0, 0).unwrap(), 0);
        assert_eq!(*kernel.get(4, 4, 0).unwrap(), 0);
    }

    #[test]
    fn test_get_structuring_element_ellipse() {
        let kernel = get_structuring_element(
            MorphShapes::Ellipse,
            types::Size::new(5_usize, 5_usize),
            types::Point::new(-1_i32, -1_i32),
        )
        .unwrap();
        assert_eq!(kernel.rows, 5);
        assert_eq!(kernel.cols, 5);

        // Centre pixel should always be 1
        assert_eq!(*kernel.get(2, 2, 0).unwrap(), 1);
        // Corners of a 5×5 ellipse should be 0
        assert_eq!(*kernel.get(0, 0, 0).unwrap(), 0);
        assert_eq!(*kernel.get(0, 4, 0).unwrap(), 0);
        assert_eq!(*kernel.get(4, 0, 0).unwrap(), 0);
        assert_eq!(*kernel.get(4, 4, 0).unwrap(), 0);
        // Centre row should be fully filled
        for c in 0..5 {
            assert_eq!(*kernel.get(2, c, 0).unwrap(), 1, "centre row col {c}");
        }
    }

    /// f32 bilateral with a constant (zero) border on an image whose values lie in 100..=101:
    /// the border's colour distance (about 100) is far past the weight table, which OpenCV
    /// sizes from the image's own range and reads without a clamp (undefined there, so there
    /// is no OpenCV value to match). purecv evaluates the Gaussian of such distances directly,
    /// so the zeros get a negligible weight and no pixel is pulled towards 0. Compared to an
    /// exact f64 bilateral filter (circular window, L1 colour distance, as OpenCV).
    #[test]
    fn test_bilateral_f32_constant_border_outside_table() {
        let (rows, cols) = (6usize, 7usize);
        let data: Vec<f32> = (0..rows * cols)
            .map(|i| 100.0 + ((i * 7) % 5) as f32 * 0.25)
            .collect();
        let src = Matrix::from_vec(rows, cols, 1, data.clone());
        let (d, sigma_color, sigma_space) = (5, 10.0, 10.0);
        let dst =
            bilateral_filter(&src, d, sigma_color, sigma_space, BorderTypes::Constant).unwrap();

        let radius = 2i32;
        let at = |y: i32, x: i32| -> f64 {
            if y < 0 || x < 0 || y >= rows as i32 || x >= cols as i32 {
                0.0
            } else {
                data[y as usize * cols + x as usize] as f64
            }
        };
        for y in 0..rows as i32 {
            for x in 0..cols as i32 {
                let c = at(y, x);
                let (mut sum, mut wsum) = (0.0f64, 0.0f64);
                for dy in -radius..=radius {
                    for dx in -radius..=radius {
                        let r2 = (dy * dy + dx * dx) as f64;
                        if r2.sqrt() > radius as f64 {
                            continue;
                        }
                        let v = at(y + dy, x + dx);
                        let dist = (v - c).abs();
                        let w = (-r2 / (2.0 * sigma_space * sigma_space)).exp()
                            * (-dist * dist / (2.0 * sigma_color * sigma_color)).exp();
                        sum += v * w;
                        wsum += w;
                    }
                }
                let expected = sum / wsum;
                let got = dst.data[y as usize * cols + x as usize] as f64;
                assert!(
                    (got - expected).abs() < 1e-3,
                    "({y}, {x}): got {got}, expected {expected}"
                );
            }
        }
    }

    /// A tall one-column ellipse: `r * r` must not overflow `i32` for `r > 46340` (a panic in
    /// a debug build). Every row of a one-column ellipse holds its centre column.
    #[test]
    #[cfg_attr(miri, ignore)] // 92683 rows; the arithmetic is the same at any size
    fn test_get_structuring_element_tall_ellipse_does_not_overflow() {
        let height = 2 * 46341 + 1;
        let kernel = get_structuring_element(
            MorphShapes::Ellipse,
            types::Size::new(1_usize, height),
            types::Point::new(-1_i32, -1_i32),
        )
        .unwrap();
        assert_eq!((kernel.rows, kernel.cols), (height, 1));
        assert!(kernel.data.iter().all(|&v| v == 1));
    }

    /// An empty kernel stands for a `(1 + 2 * iterations)`-square rectangle anchored at
    /// `iterations`. When that side overflows `usize` or the anchor does not fit in `i32`,
    /// erode and dilate return `InvalidInput` before allocating anything.
    #[test]
    fn test_empty_kernel_iterations_overflow_returns_error() {
        let src = Matrix::<u8>::new(4, 4, 1);
        let empty = Matrix::<u8>::new(0, 0, 1);
        let centre = types::Point::new(-1_i32, -1_i32);
        for iterations in [usize::MAX, usize::MAX / 2 + 1, i32::MAX as usize + 1] {
            let e = erode(&src, &empty, centre, iterations, BorderTypes::Constant);
            assert!(
                matches!(e, Err(PureCvError::InvalidInput(_))),
                "erode {iterations}"
            );
            let d = dilate(&src, &empty, centre, iterations, BorderTypes::Constant);
            assert!(
                matches!(d, Err(PureCvError::InvalidInput(_))),
                "dilate {iterations}"
            );
        }
    }

    #[test]
    fn test_erode_basic() {
        // 5×5 image with a bright 3×3 block in the centre
        let mut data = vec![0u8; 25];
        for r in 1..4 {
            for c in 1..4 {
                data[r * 5 + c] = 255;
            }
        }
        let src = Matrix::from_vec(5, 5, 1, data);
        let kernel = get_structuring_element(
            MorphShapes::Rect,
            types::Size::new(3_usize, 3_usize),
            types::Point::new(-1_i32, -1_i32),
        )
        .unwrap();

        let eroded = erode(
            &src,
            &kernel,
            types::Point::new(-1, -1),
            1,
            BorderTypes::Constant,
        )
        .unwrap();

        // After erosion with 3×3 rect, only the very centre pixel survives
        assert_eq!(*eroded.get(2, 2, 0).unwrap(), 255);
        // Edge pixels of the block should be eroded to 0
        assert_eq!(*eroded.get(1, 1, 0).unwrap(), 0);
        assert_eq!(*eroded.get(1, 2, 0).unwrap(), 0);
    }

    /// #234: rectangular kernels take the separable SIMD path under `--features simd`.
    /// Its horizontal padding was sized in pixels but indexed in elements, so any
    /// multichannel input panicked. Rows of at least 64 elements reach the SIMD lanes;
    /// the result must equal a direct min/max over the kernel window.
    #[test]
    fn test_morph_rect_multichannel_wide_rows_match_direct_window() {
        fn direct(
            src: &Matrix<u8>,
            kw: usize,
            kh: usize,
            border: BorderTypes,
            is_erode: bool,
        ) -> Vec<u8> {
            let (rows, cols, ch) = (src.rows as i32, src.cols as i32, src.channels);
            let (ax, ay) = ((kw / 2) as i32, (kh / 2) as i32);
            let mut out = Vec::with_capacity(src.data.len());
            for y in 0..rows {
                for x in 0..cols {
                    for c in 0..ch {
                        let mut acc = if is_erode { u8::MAX } else { u8::MIN };
                        for dy in 0..kh as i32 {
                            for dx in 0..kw as i32 {
                                let (mut sy, mut sx) = (y + dy - ay, x + dx - ax);
                                let inside = sy >= 0 && sy < rows && sx >= 0 && sx < cols;
                                if !inside {
                                    if border == BorderTypes::Constant {
                                        continue;
                                    }
                                    sy = sy.clamp(0, rows - 1);
                                    sx = sx.clamp(0, cols - 1);
                                }
                                let v = *src.get(sy as usize, sx as usize, c).unwrap();
                                acc = if is_erode { acc.min(v) } else { acc.max(v) };
                            }
                        }
                        out.push(acc);
                    }
                }
            }
            out
        }

        for channels in [3_usize, 4] {
            // 24 px * 3 ch = 72 and 24 px * 4 ch = 96 elements per row.
            let (rows, cols) = (5_usize, 24_usize);
            let data: Vec<u8> = (0..rows * cols * channels)
                .map(|i| ((i * 37 + (i / 7) * 11) % 256) as u8)
                .collect();
            let src = Matrix::from_vec(rows, cols, channels, data);
            for (kw, kh) in [(3_usize, 3_usize), (5, 3)] {
                let kernel = get_structuring_element(
                    MorphShapes::Rect,
                    types::Size::new(kw, kh),
                    types::Point::new(-1_i32, -1_i32),
                )
                .unwrap();
                for border in [BorderTypes::Constant, BorderTypes::Replicate] {
                    let anchor = types::Point::new(-1, -1);
                    let e = erode(&src, &kernel, anchor, 1, border).unwrap();
                    let d = dilate(&src, &kernel, anchor, 1, border).unwrap();
                    let ctx = format!("{channels} ch, {kw}x{kh}, {border:?}");
                    assert_eq!(e.data, direct(&src, kw, kh, border, true), "erode {ctx}");
                    assert_eq!(d.data, direct(&src, kw, kh, border, false), "dilate {ctx}");
                }
            }
        }
    }

    #[test]
    fn test_dilate_basic() {
        // 5×5 image with a single bright pixel at the centre
        let mut data = vec![0u8; 25];
        data[2 * 5 + 2] = 255;
        let src = Matrix::from_vec(5, 5, 1, data);
        let kernel = get_structuring_element(
            MorphShapes::Rect,
            types::Size::new(3_usize, 3_usize),
            types::Point::new(-1_i32, -1_i32),
        )
        .unwrap();

        let dilated = dilate(
            &src,
            &kernel,
            types::Point::new(-1, -1),
            1,
            BorderTypes::Constant,
        )
        .unwrap();

        // After dilation with 3×3 rect, the centre pixel should spread to a 3×3 block
        for r in 1..4 {
            for c in 1..4 {
                assert_eq!(
                    *dilated.get(r, c, 0).unwrap(),
                    255,
                    "should be 255 at ({r},{c})"
                );
            }
        }
        // Corners should remain 0
        assert_eq!(*dilated.get(0, 0, 0).unwrap(), 0);
        assert_eq!(*dilated.get(4, 4, 0).unwrap(), 0);
    }

    #[test]
    fn test_erode_iterations() {
        // 7×7 image with a 5×5 bright block in the centre
        let mut data = vec![0u8; 49];
        for r in 1..6 {
            for c in 1..6 {
                data[r * 7 + c] = 255;
            }
        }
        let src = Matrix::from_vec(7, 7, 1, data);
        let kernel = get_structuring_element(
            MorphShapes::Rect,
            types::Size::new(3_usize, 3_usize),
            types::Point::new(-1_i32, -1_i32),
        )
        .unwrap();

        let eroded1 = erode(
            &src,
            &kernel,
            types::Point::new(-1, -1),
            1,
            BorderTypes::Constant,
        )
        .unwrap();
        let eroded2 = erode(
            &src,
            &kernel,
            types::Point::new(-1, -1),
            2,
            BorderTypes::Constant,
        )
        .unwrap();

        // 1 iteration: 5×5 → 3×3 bright block remains
        let sum1: u32 = eroded1.data.iter().map(|&v| v as u32).sum();
        // 2 iterations: 5×5 → 1×1 bright block remains
        let sum2: u32 = eroded2.data.iter().map(|&v| v as u32).sum();

        assert!(sum1 > sum2, "2 iterations should erode more than 1");
        assert_eq!(sum2, 255); // Only centre pixel
    }

    #[test]
    fn test_morphology_ex_open() {
        // Open = erode → dilate → removes isolated bright noise
        let mut data = vec![0u8; 49];
        // Single bright pixel (noise)
        data[3 * 7 + 3] = 255;
        let src = Matrix::from_vec(7, 7, 1, data);
        let kernel = get_structuring_element(
            MorphShapes::Rect,
            types::Size::new(3_usize, 3_usize),
            types::Point::new(-1_i32, -1_i32),
        )
        .unwrap();

        let opened = morphology_ex(
            &src,
            MorphTypes::Open,
            &kernel,
            types::Point::new(-1, -1),
            1,
            BorderTypes::Constant,
        )
        .unwrap();

        // A single pixel should be removed by opening
        assert!(opened.data.iter().all(|&v| v == 0));
    }

    #[test]
    fn test_morphology_ex_close() {
        // Close = dilate → erode → fills isolated dark holes
        let mut data = vec![255u8; 49];
        // Single dark pixel (hole)
        data[3 * 7 + 3] = 0;
        let src = Matrix::from_vec(7, 7, 1, data);
        let kernel = get_structuring_element(
            MorphShapes::Rect,
            types::Size::new(3_usize, 3_usize),
            types::Point::new(-1_i32, -1_i32),
        )
        .unwrap();

        let closed = morphology_ex(
            &src,
            MorphTypes::Close,
            &kernel,
            types::Point::new(-1, -1),
            1,
            BorderTypes::Constant,
        )
        .unwrap();

        // The dark hole should be filled; all interior pixels should be 255
        // (edges may be affected by border)
        assert_eq!(*closed.get(3, 3, 0).unwrap(), 255);
    }

    #[test]
    fn test_morphology_ex_gradient() {
        // Gradient = dilate − erode → detects edges
        let mut data = vec![0u8; 49];
        for r in 2..5 {
            for c in 2..5 {
                data[r * 7 + c] = 255;
            }
        }
        let src = Matrix::from_vec(7, 7, 1, data);
        let kernel = get_structuring_element(
            MorphShapes::Rect,
            types::Size::new(3_usize, 3_usize),
            types::Point::new(-1_i32, -1_i32),
        )
        .unwrap();

        let gradient = morphology_ex(
            &src,
            MorphTypes::Gradient,
            &kernel,
            types::Point::new(-1, -1),
            1,
            BorderTypes::Constant,
        )
        .unwrap();

        // Interior of the block should be 0 (dilate == erode for interior)
        assert_eq!(*gradient.get(3, 3, 0).unwrap(), 0);
        // Edges should be non-zero
        let edge_sum: u32 = gradient.data.iter().map(|&v| v as u32).sum();
        assert!(edge_sum > 0);
    }

    // -------------------------------------------------------------------
    //  Pyramid operations
    // -------------------------------------------------------------------

    #[test]
    fn test_pyr_down_size() {
        let src = Matrix::<u8>::new(8, 8, 1);
        let dst = pyr_down(&src, None, BorderTypes::Reflect101).unwrap();
        assert_eq!(dst.rows, 4);
        assert_eq!(dst.cols, 4);
    }

    #[test]
    fn test_pyr_up_size() {
        let src = Matrix::<u8>::new(4, 4, 1);
        let dst = pyr_up(&src, None, BorderTypes::Reflect101).unwrap();
        assert_eq!(dst.rows, 8);
        assert_eq!(dst.cols, 8);
    }

    #[test]
    fn test_pyr_down_uniform() {
        // A uniform image should remain uniform after pyr_down
        let src = Matrix::<u8>::from_vec(8, 8, 1, vec![100u8; 64]);
        let dst = pyr_down(&src, None, BorderTypes::Reflect101).unwrap();
        for &v in &dst.data {
            assert!(
                (v as i16 - 100).abs() <= 1,
                "Uniform pyr_down should preserve value, got {v}"
            );
        }
    }

    #[test]
    fn test_pyr_down_odd_size() {
        // 7×9 → (7+1)/2 × (9+1)/2 = 4×5
        let src = Matrix::<u8>::new(9, 7, 1);
        let dst = pyr_down(&src, None, BorderTypes::Reflect101).unwrap();
        assert_eq!(dst.rows, 5);
        assert_eq!(dst.cols, 4);
    }

    #[test]
    fn test_build_pyramid_levels() {
        let src = Matrix::<u8>::new(64, 64, 1);
        let pyramid = build_pyramid(&src, 3, BorderTypes::Reflect101).unwrap();
        assert_eq!(pyramid.len(), 4);
        assert_eq!(pyramid[0].rows, 64);
        assert_eq!(pyramid[1].rows, 32);
        assert_eq!(pyramid[2].rows, 16);
        assert_eq!(pyramid[3].rows, 8);
    }

    #[test]
    fn test_build_pyramid_multichannel() {
        let src = Matrix::<u8>::new(32, 32, 3);
        let pyramid = build_pyramid(&src, 2, BorderTypes::Reflect101).unwrap();
        assert_eq!(pyramid.len(), 3);
        assert_eq!(pyramid[0].channels, 3);
        assert_eq!(pyramid[1].channels, 3);
        assert_eq!(pyramid[2].channels, 3);
        assert_eq!(pyramid[1].rows, 16);
        assert_eq!(pyramid[2].rows, 8);
    }

    // -------------------------------------------------------------------
    //  Hough Transform operations
    // -------------------------------------------------------------------

    #[test]
    fn test_hough_lines_rejects_a_size_that_overflows() {
        // The fields are public: 0 rows pass the rows * cols check, but 2 * (w + h) + 1
        // overflows. No allocation.
        let src = Matrix::<u8> {
            rows: 0,
            cols: usize::MAX,
            channels: 1,
            data: Vec::new(),
        };
        let got = hough_lines(&src, 1.0, CV_PI / 180.0, 5, 0.0, CV_PI);
        assert!(matches!(got, Err(PureCvError::InvalidInput(_))), "{got:?}");
    }

    #[test]
    fn test_hough_lines() {
        let mut data = vec![0u8; 100];
        // Draw a diagonal line
        for i in 0..10 {
            data[i * 10 + i] = 255;
        }
        let src = Matrix::from_vec(10, 10, 1, data);

        let lines = hough_lines(&src, 1.0, CV_PI / 180.0, 5, 0.0, CV_PI).unwrap();

        assert!(
            !lines.is_empty(),
            "Hough lines failed to detect the main diagonal line"
        );

        let mut found_diag = false;
        for line in lines {
            let rho = line[0];
            let theta = line[1];
            // Diagonal line from 0,0 to 10,10 should have theta around pi/4 or 3pi/4.
            // Using standard representation, theta ≈ 2.356 (135 degrees) and rho ≈ 0
            if (theta - CV_PI as f32 * 0.75).abs() < 0.1 && rho.abs() < 2.0 {
                found_diag = true;
                break;
            }
        }
        assert!(found_diag, "Did not detect the correct diagonal line");
    }

    #[test]
    fn test_hough_lines_p() {
        let mut data = vec![0u8; 100];
        // Draw a horizontal line segment
        for i in 2..8 {
            data[5 * 10 + i] = 255;
        }
        let src = Matrix::from_vec(10, 10, 1, data);

        // The points are visited in OpenCV's order (its RNG seeded with (uint64)-1 on each
        // call), so the result does not depend on the thread RNG.
        let lines = hough_lines_p(&src, 1.0, CV_PI / 180.0, 3, 5.0, 2.0).unwrap();

        assert!(
            !lines.is_empty(),
            "Hough Lines P failed to detect the line segment"
        );

        let mut found_segment = false;
        for line in lines {
            let (x1, y1, x2, y2) = (line[0], line[1], line[2], line[3]);
            if y1 == 5 && y2 == 5 && (x1 - x2).abs() >= 5 {
                found_segment = true;
                break;
            }
        }
        assert!(
            found_segment,
            "Did not detect the horizontal line segment correctly"
        );
    }

    #[test]
    fn test_hough_circles() {
        let mut data = vec![0u8; 400];
        // Draw a basic circle of radius 5 at center (10, 10) in a 20x20 image
        let cx = 10;
        let cy = 10;
        let r = 5;
        for y in 0..20 {
            for x in 0..20 {
                let dx = x as f32 - cx as f32;
                let dy = y as f32 - cy as f32;
                let dist = (dx * dx + dy * dy).sqrt();
                if (dist - r as f32).abs() < 0.5 {
                    data[y * 20 + x] = 255;
                }
            }
        }

        let src = Matrix::from_vec(20, 20, 1, data);

        let circles = hough_circles(&src, 1.0, 10.0, 10.0, 5.0, 3, 10).unwrap();

        assert!(
            !circles.is_empty(),
            "Hough circles failed to detect the circle"
        );

        let mut found_circle = false;
        for c in circles {
            let cx_f = c[0];
            let cy_f = c[1];
            let r_f = c[2];

            if (cx_f - 10.0).abs() < 2.0 && (cy_f - 10.0).abs() < 2.0 && (r_f - 5.0).abs() < 2.0 {
                found_circle = true;
                break;
            }
        }
        assert!(
            found_circle,
            "Did not detect the circle at the correct location"
        );
    }

    #[test]
    fn test_resize_size() {
        let src = Matrix::<u8>::new(4, 4, 1);
        let dst = resize(&src, Size::new(2, 2)).unwrap();
        assert_eq!(dst.rows, 2);
        assert_eq!(dst.cols, 2);
        assert_eq!(dst.channels, 1);

        let dst2 = resize(&src, Size::new(8, 8)).unwrap();
        assert_eq!(dst2.rows, 8);
        assert_eq!(dst2.cols, 8);
        assert_eq!(dst2.channels, 1);
    }

    #[test]
    fn test_resize_uniform() {
        let src = Matrix::<u8>::from_vec(4, 4, 1, vec![100; 16]);
        let dst = resize(&src, Size::new(8, 8)).unwrap();
        for &val in &dst.data {
            assert_eq!(val, 100);
        }
    }

    #[test]
    fn test_resize_bilinear_interpolation() {
        // Simple 2x2 image:
        // [ 10,  30 ]
        // [ 50,  70 ]
        let src = Matrix::<u8>::from_vec(2, 2, 1, vec![10, 30, 50, 70]);
        // Resize to 4x4 using bilinear interpolation
        let dst = resize(&src, Size::new(4, 4)).unwrap();
        assert_eq!(dst.rows, 4);
        assert_eq!(dst.cols, 4);

        // Verify the 4 corners retain original values due to clamping at boundaries
        assert_eq!(*dst.at(0, 0, 0).unwrap(), 10);
        assert_eq!(*dst.at(0, 3, 0).unwrap(), 30);
        assert_eq!(*dst.at(3, 0, 0).unwrap(), 50);
        assert_eq!(*dst.at(3, 3, 0).unwrap(), 70);

        // Center pixel should be around the average of the whole patch (around 40)
        let center_val = *dst.at(1, 1, 0).unwrap();
        assert!(center_val > 10 && center_val < 70);
    }

    #[test]
    fn test_resize_errors() {
        let src = Matrix::<u8>::new(4, 4, 1);
        assert!(resize(&src, Size::new(0, 4)).is_err());
        assert!(resize(&src, Size::new(4, 0)).is_err());
    }

    #[test]
    fn test_remap_nearest() {
        let src = Matrix::from_vec(3, 3, 1, vec![10u8, 20, 30, 40, 50, 60, 70, 80, 90]);
        let mut map1 = Matrix::<f32>::new(3, 3, 1);
        let mut map2 = Matrix::<f32>::new(3, 3, 1);
        for y in 0..3 {
            for x in 0..3 {
                *map1.at_mut(y, x, 0).unwrap() = (x as f32) + 1.0;
                *map2.at_mut(y, x, 0).unwrap() = y as f32;
            }
        }

        let res = remap(
            &src,
            &map1,
            &map2,
            InterpolationFlags::Nearest,
            BorderTypes::Constant,
            Scalar::all(0u8),
        )
        .unwrap();

        assert_eq!(res.data, vec![20, 30, 0, 50, 60, 0, 80, 90, 0,]);
    }

    #[test]
    fn test_remap_bilinear() {
        let src = Matrix::from_vec(2, 2, 1, vec![10.0f32, 20.0, 30.0, 40.0]);
        let mut map1 = Matrix::<f32>::new(2, 2, 1);
        let mut map2 = Matrix::<f32>::new(2, 2, 1);
        for y in 0..2 {
            for x in 0..2 {
                *map1.at_mut(y, x, 0).unwrap() = 0.5;
                *map2.at_mut(y, x, 0).unwrap() = 0.5;
            }
        }

        let res = remap(
            &src,
            &map1,
            &map2,
            InterpolationFlags::Linear,
            BorderTypes::Constant,
            Scalar::all(0.0f32),
        )
        .unwrap();

        for val in res.data {
            assert!((val - 25.0).abs() < 1e-4);
        }
    }

    #[test]
    fn test_warp_perspective_identity() {
        let src = Matrix::from_vec(2, 2, 1, vec![10u8, 20, 30, 40]);
        let m = Matrix::from_vec(3, 3, 1, vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
        let res = warp_perspective(
            &src,
            &m,
            Size2i::new(2, 2),
            InterpolationFlags::Nearest,
            BorderTypes::Constant,
            Scalar::all(0u8),
        )
        .unwrap();

        assert_eq!(res.data, vec![10, 20, 30, 40]);
    }

    #[test]
    fn test_warp_perspective_translation() {
        let src = Matrix::from_vec(2, 2, 1, vec![10f32, 20.0, 30.0, 40.0]);
        // Translate by dx=1.0, dy=0.0
        let m = Matrix::from_vec(3, 3, 1, vec![1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
        let res = warp_perspective(
            &src,
            &m,
            Size2i::new(2, 2),
            InterpolationFlags::Nearest,
            BorderTypes::Constant,
            Scalar::all(0.0f32),
        )
        .unwrap();

        assert_eq!(res.data, vec![0.0, 10.0, 0.0, 30.0]);
    }

    /// A `dsize` with a zero or a negative side means the source size.
    #[test]
    fn test_warp_perspective_empty_dsize_is_source_size() {
        let src = Matrix::from_vec(2, 3, 1, vec![10u8, 20, 30, 40, 50, 60]);
        let m = Matrix::from_vec(3, 3, 1, vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
        for interp in [InterpolationFlags::Linear, InterpolationFlags::Nearest] {
            for (w, h) in [(0, 0), (0, 5), (5, 0), (-1, 5), (5, i32::MIN)] {
                let dst = warp_perspective(
                    &src,
                    &m,
                    Size2i::new(w, h),
                    interp,
                    BorderTypes::Constant,
                    Scalar::all(0u8),
                )
                .unwrap();
                assert_eq!((dst.rows, dst.cols), (2, 3), "{interp:?} {w}x{h}");
                assert_eq!(dst.data, src.data, "{interp:?} {w}x{h}");
            }
        }
    }

    /// An output that cannot be allocated is an error, not a panic.
    #[test]
    fn test_warp_perspective_huge_dsize() {
        let src = Matrix::from_vec(1, 1, 3, vec![1.0f32, 2.0, 3.0]);
        let m = Matrix::from_vec(3, 3, 1, vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
        let dst = warp_perspective(
            &src,
            &m,
            Size2i::new(i32::MAX, i32::MAX),
            InterpolationFlags::Nearest,
            BorderTypes::Constant,
            Scalar::all(0.0),
        );
        assert!(matches!(dst, Err(PureCvError::InvalidInput(_))));
    }

    /// A source whose data is shorter than its size is an error, not a panic, also where only
    /// `src(0, 0)` is read (a zero `m`, so `W = 0`).
    #[test]
    fn test_warp_perspective_short_source_data() {
        let mut src = Matrix::<u8>::new(3, 3, 1);
        src.data.clear();
        let m = Matrix::<f64>::new(3, 3, 1);
        for interp in [InterpolationFlags::Linear, InterpolationFlags::Nearest] {
            let dst = warp_perspective(
                &src,
                &m,
                Size2i::new(0, 0),
                interp,
                BorderTypes::Constant,
                Scalar::all(0u8),
            );
            assert!(matches!(dst, Err(PureCvError::InvalidInput(_))));
        }
    }

    /// A source or a map whose data is shorter than its size is an error, not a panic, also where
    /// no missing value would be read.
    #[test]
    fn test_remap_short_data() {
        let src = Matrix::from_vec(2, 2, 1, vec![10u8, 20, 30, 40]);
        let map = Matrix::<f32>::new(2, 2, 1);
        let map2 = Matrix::<f32>::new(2, 2, 2);
        let outside = Matrix::from_vec(2, 2, 1, vec![-9.0f32; 4]);
        let mut short_src = src.clone();
        short_src.data.pop();
        let mut short_map = map.clone();
        short_map.data.pop();
        let mut short_map2 = map2.clone();
        short_map2.data.pop();
        let cases = [
            (&short_src, RemapMaps::Planar(&map, &map)),
            (&short_src, RemapMaps::Planar(&outside, &outside)),
            (&short_src, RemapMaps::Interleaved(&map2)),
            (&src, RemapMaps::Planar(&short_map, &map)),
            (&src, RemapMaps::Planar(&map, &short_map)),
            (&src, RemapMaps::Interleaved(&short_map2)),
        ];
        for interp in [InterpolationFlags::Linear, InterpolationFlags::Nearest] {
            for (i, (src, maps)) in cases.into_iter().enumerate() {
                let dst = remap_with(
                    src,
                    maps,
                    interp,
                    WarpFlags::default(),
                    BorderTypes::Constant,
                    Scalar::all(0u8),
                );
                assert!(
                    matches!(dst, Err(PureCvError::InvalidInput(_))),
                    "{interp:?} case {i}"
                );
            }
        }
    }

    /// The border value of channel `k` is `v[k % 4]`, as OpenCV's `borderValue[k & 3]`.
    #[test]
    fn test_remap_more_than_four_channels_constant_border() {
        let src = Matrix::<u8>::new(2, 2, 5);
        let map = Matrix::from_vec(1, 1, 1, vec![-5.0f32]);
        let bv = Scalar::new(1u8, 2, 3, 4);
        for interp in [InterpolationFlags::Linear, InterpolationFlags::Nearest] {
            let dst = remap(&src, &map, &map, interp, BorderTypes::Constant, bv).unwrap();
            assert_eq!(dst.data, vec![1, 2, 3, 4, 1]);
        }
    }

    /// Nearest with an empty source reads only the border value (Linear is rejected).
    #[test]
    fn test_remap_empty_source() {
        let src = Matrix::<u8>::new(0, 0, 1);
        let map = Matrix::from_vec(1, 2, 1, vec![-1.0f32, 3.0]);
        for border in [
            BorderTypes::Constant,
            BorderTypes::Replicate,
            BorderTypes::Reflect101,
        ] {
            let dst = remap(
                &src,
                &map,
                &map,
                InterpolationFlags::Nearest,
                border,
                Scalar::all(7u8),
            )
            .unwrap();
            assert_eq!(dst.data, vec![7, 7], "{border:?}");
        }
        let linear = remap(
            &src,
            &map,
            &map,
            InterpolationFlags::Linear,
            BorderTypes::Constant,
            Scalar::all(7u8),
        );
        assert!(matches!(linear, Err(PureCvError::InvalidInput(_))));
    }

    #[test]
    fn test_compare_hist_simd_coverage() {
        let mut h1 = Matrix::<f32>::new(1, 10, 1);
        let mut h2 = Matrix::<f32>::new(1, 10, 1);
        for i in 0..10 {
            *h1.at_mut(0, i, 0).unwrap() = i as f32;
            *h2.at_mut(0, i, 0).unwrap() = (9 - i) as f32;
        }

        let c = compare_hist(&h1, &h2, HistCompMethods::Correl).unwrap();
        assert!(c > -1.1 && c < 1.1);

        let c = compare_hist(&h1, &h2, HistCompMethods::ChiSqr).unwrap();
        assert!(c >= 0.0);

        let c = compare_hist(&h1, &h2, HistCompMethods::Intersection).unwrap();
        assert!(c >= 0.0);

        let c = compare_hist(&h1, &h2, HistCompMethods::Bhattacharyya).unwrap();
        assert!(c >= 0.0);
    }

    #[test]
    fn test_calc_hist_uniform_1d() {
        let data: Vec<u8> = (0..16).collect();
        let img = Matrix::from_vec(4, 4, 1, data);
        let hist = calc_hist(
            &[&img],
            &[0],
            None,
            &[16],
            &[RangeSpec::Uniform(0.0, 16.0)],
            false,
            None,
        )
        .unwrap();
        assert_eq!(hist.data.len(), 16);
        for &v in hist.data.iter() {
            assert_eq!(v, 1.0);
        }
    }

    #[test]
    fn test_calc_hist_uniform_1d_fewer_bins() {
        let data: Vec<u8> = (0..16).collect();
        let img = Matrix::from_vec(4, 4, 1, data);
        let hist = calc_hist(
            &[&img],
            &[0],
            None,
            &[4],
            &[RangeSpec::Uniform(0.0, 16.0)],
            false,
            None,
        )
        .unwrap();
        assert_eq!(hist.data.len(), 4);
        for &v in hist.data.iter() {
            assert_eq!(v, 4.0);
        }
    }

    #[test]
    fn test_calc_hist_mask() {
        let img = Matrix::from_vec(3, 4, 1, vec![0u8, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]);
        // Partial mask: checkerboard
        let mask = Matrix::from_vec(3, 4, 1, vec![0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1]);
        let h = calc_hist(
            &[&img],
            &[0],
            Some(&mask),
            &[4],
            &[RangeSpec::Uniform(0.0, 12.0)],
            false,
            None,
        )
        .unwrap();
        assert_eq!(h.data, vec![1.0, 2.0, 1.0, 2.0]);

        // All-zero mask: nothing counted
        let img2 = Matrix::from_vec(2, 2, 1, vec![0u8, 1, 2, 3]);
        let mask_zero = Matrix::from_vec(2, 2, 1, vec![0u8; 4]);
        let h = calc_hist(
            &[&img2],
            &[0],
            Some(&mask_zero),
            &[4],
            &[RangeSpec::Uniform(0.0, 4.0)],
            false,
            None,
        )
        .unwrap();
        assert_eq!(h.data, vec![0.0, 0.0, 0.0, 0.0]);

        // All-one mask: all counted
        let mask_one = Matrix::from_vec(2, 2, 1, vec![1u8; 4]);
        let h = calc_hist(
            &[&img2],
            &[0],
            Some(&mask_one),
            &[4],
            &[RangeSpec::Uniform(0.0, 4.0)],
            false,
            None,
        )
        .unwrap();
        assert_eq!(h.data, vec![1.0, 1.0, 1.0, 1.0]);
    }

    #[test]
    fn test_calc_hist_multichannel_mask_error() {
        // Regression test: a mask must be single-channel. Previously only
        // rows/cols were checked, so a multichannel mask was silently
        // accepted and only its channel 0 was ever read.
        let img = Matrix::from_vec(2, 2, 1, vec![0u8, 1, 2, 3]);
        let mask = Matrix::from_vec(2, 2, 3, vec![1u8; 12]);
        assert!(calc_hist(
            &[&img],
            &[0],
            Some(&mask),
            &[4],
            &[RangeSpec::Uniform(0.0, 4.0)],
            false,
            None,
        )
        .is_err());
    }

    #[test]
    fn test_calc_hist_multi_image_channel_indexing() {
        // images[0] has 2 channels, images[1] has 1 channel
        let img0 = Matrix::from_vec(2, 1, 2, vec![10, 20, 30, 40]);
        let img1 = Matrix::from_vec(2, 1, 1, vec![100, 200]);

        let hist = calc_hist(
            &[&img0, &img1],
            &[0, 2],
            None,
            &[2, 2],
            &[
                RangeSpec::Uniform(0.0, 50.0),
                RangeSpec::Uniform(0.0, 250.0),
            ],
            false,
            None,
        )
        .unwrap();

        // pixel(0,0): ch0=10->bin0, ch2=100->bin0 -> idx=0
        // pixel(1,0): ch0=30->bin1, ch2=200->bin1 -> idx=3
        assert_eq!(hist.data[0], 1.0);
        assert_eq!(hist.data[1], 0.0);
        assert_eq!(hist.data[2], 0.0);
        assert_eq!(hist.data[3], 1.0);
    }

    #[test]
    fn test_calc_hist_nonuniform() {
        let data: Vec<u8> = (0..20).collect();
        let img = Matrix::from_vec(4, 5, 1, data);
        // Non-uniform: boundaries [0, 5, 20] -> 2 bins: [0,5) and [5,20)
        let hist = calc_hist(
            &[&img],
            &[0],
            None,
            &[2],
            &[RangeSpec::NonUniform(vec![0.0, 5.0, 20.0])],
            false,
            None,
        )
        .unwrap();
        assert_eq!(hist.data[0], 5.0); // values 0..4
        assert_eq!(hist.data[1], 15.0); // values 5..19
    }

    #[test]
    fn test_calc_back_project() {
        let data: Vec<u8> = vec![0, 1, 2, 3, 4, 5, 6, 7];
        let img = Matrix::from_vec(2, 4, 1, data);
        let hist = Matrix::from_vec(4, 1, 1, vec![10.0, 20.0, 30.0, 40.0]);
        let bp = calc_back_project(
            &[&img],
            &[0],
            &[4],
            &hist,
            &[RangeSpec::Uniform(0.0, 8.0)],
            1.0,
        )
        .unwrap();
        assert_eq!(bp.data, vec![10u8, 10, 20, 20, 30, 30, 40, 40]);
    }

    #[test]
    fn test_calc_back_project_2d_shape() {
        // Regression test: without an explicit hist_size, a flat 8-bin
        // histogram used to have its shape *guessed* from its length alone
        // (infer_hist_size), which silently produced the wrong shape for any
        // non-perfect-power dims (e.g. [2, 4] was inferred as [1, 8]) and
        // corrupted the bin math. hist_size is now required explicitly.
        let img = Matrix::from_vec(1, 1, 2, vec![1u8, 7]);
        let hist = Matrix::from_vec(
            8,
            1,
            1,
            vec![10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0],
        );
        let bp = calc_back_project(
            &[&img],
            &[0, 1],
            &[2, 4],
            &hist,
            &[RangeSpec::Uniform(0.0, 2.0), RangeSpec::Uniform(0.0, 8.0)],
            1.0,
        )
        .unwrap();
        // channel 0 (value 1, range [0,2), 2 bins) -> bin 1
        // channel 1 (value 7, range [0,8), 4 bins)  -> bin 3
        // flat index with strides [4, 1] -> 1*4 + 3 = 7 -> hist.data[7] = 80.0
        assert_eq!(bp.data, vec![80u8]);
    }

    #[test]
    fn test_calc_back_project_hist_size_mismatch_error() {
        let img = Matrix::from_vec(1, 4, 1, vec![0u8, 1, 2, 3]);
        let hist = Matrix::from_vec(4, 1, 1, vec![10.0, 20.0, 30.0, 40.0]);
        assert!(calc_back_project(
            &[&img],
            &[0],
            &[3], // doesn't match hist's 4 bins
            &hist,
            &[RangeSpec::Uniform(0.0, 4.0)],
            1.0,
        )
        .is_err());
    }

    #[test]
    fn test_calc_back_project_invalid_uniform_range_error() {
        // Regression test: calc_back_project used to skip the range
        // validation calc_hist already had (lo < hi, NaN rejection,
        // non-uniform boundary shape/ordering), silently producing a
        // plausible-but-wrong projection instead of an error.
        let img = Matrix::from_vec(1, 4, 1, vec![0u8, 1, 2, 3]);
        let hist = Matrix::from_vec(4, 1, 1, vec![10.0, 20.0, 30.0, 40.0]);

        // NaN bounds: lo.partial_cmp(hi) is None, must be rejected.
        assert!(calc_back_project(
            &[&img],
            &[0],
            &[4],
            &hist,
            &[RangeSpec::Uniform(f32::NAN, f32::NAN)],
            1.0,
        )
        .is_err());

        // lo >= hi.
        assert!(calc_back_project(
            &[&img],
            &[0],
            &[4],
            &hist,
            &[RangeSpec::Uniform(4.0, 0.0)],
            1.0,
        )
        .is_err());
    }

    #[test]
    fn test_calc_back_project_invalid_nonuniform_boundaries_error() {
        let img = Matrix::from_vec(1, 4, 1, vec![0u8, 1, 2, 3]);
        let hist = Matrix::from_vec(4, 1, 1, vec![10.0, 20.0, 30.0, 40.0]);

        // Wrong length: needs hist_size[0] + 1 = 5 boundaries, only 3 given.
        assert!(calc_back_project(
            &[&img],
            &[0],
            &[4],
            &hist,
            &[RangeSpec::NonUniform(vec![0.0, 2.0, 4.0])],
            1.0,
        )
        .is_err());

        // Not strictly increasing.
        assert!(calc_back_project(
            &[&img],
            &[0],
            &[4],
            &hist,
            &[RangeSpec::NonUniform(vec![0.0, 2.0, 1.0, 3.0, 4.0])],
            1.0,
        )
        .is_err());
    }

    #[test]
    fn test_calc_back_project_hist_size_overflow_error() {
        // Regression test: validate_hist_ranges computed hist_size[d] + 1
        // unchecked, so hist_size[d] == usize::MAX panicked with "attempt to
        // add with overflow" instead of returning an InvalidInput error.
        // Confirmed the pre-fix code panics here via std::panic::catch_unwind.
        let img = Matrix::from_vec(1, 1, 1, vec![0u8]);
        let hist = Matrix::from_vec(1, 1, 1, vec![1.0f32]);
        let result = calc_back_project(
            &[&img],
            &[0],
            &[usize::MAX],
            &hist,
            &[RangeSpec::NonUniform(vec![])],
            1.0,
        );
        assert!(result.is_err());
    }

    #[test]
    fn test_compare_hist_correl_identical() {
        let h1 = Matrix::from_vec(4, 1, 1, vec![1.0, 2.0, 3.0, 4.0]);
        let h2 = Matrix::from_vec(4, 1, 1, vec![1.0, 2.0, 3.0, 4.0]);
        let corr = compare_hist(&h1, &h2, HistCompMethods::Correl).unwrap();
        assert!((corr - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_compare_hist_correl_opposite() {
        let h1 = Matrix::from_vec(4, 1, 1, vec![1.0, 2.0, 3.0, 4.0]);
        let h2 = Matrix::from_vec(4, 1, 1, vec![4.0, 3.0, 2.0, 1.0]);
        let corr = compare_hist(&h1, &h2, HistCompMethods::Correl).unwrap();
        assert!((corr - (-1.0)).abs() < 1e-10);
    }

    #[test]
    fn test_compare_hist_intersect() {
        let h1 = Matrix::from_vec(4, 1, 1, vec![1.0, 2.0, 3.0, 4.0]);
        let h2 = Matrix::from_vec(4, 1, 1, vec![4.0, 3.0, 2.0, 1.0]);
        let inter = compare_hist(&h1, &h2, HistCompMethods::Intersection).unwrap();
        assert!((inter - 6.0).abs() < 1e-10);
    }

    #[test]
    fn test_compare_hist_chi_sqr() {
        let h1 = Matrix::from_vec(3, 1, 1, vec![1.0, 2.0, 3.0]);
        let h2 = Matrix::from_vec(3, 1, 1, vec![1.0, 2.0, 3.0]);
        let chi = compare_hist(&h1, &h2, HistCompMethods::ChiSqr).unwrap();
        assert!((chi - 0.0).abs() < 1e-10);
    }

    #[test]
    fn test_compare_hist_bhattacharyya_identical() {
        let h1 = Matrix::from_vec(4, 1, 1, vec![0.25, 0.25, 0.25, 0.25]);
        let h2 = Matrix::from_vec(4, 1, 1, vec![0.25, 0.25, 0.25, 0.25]);
        let bc = compare_hist(&h1, &h2, HistCompMethods::Bhattacharyya).unwrap();
        assert!(bc.abs() < 1e-10);
    }

    #[test]
    fn test_compare_hist_kl_divergence() {
        let h1 = Matrix::from_vec(3, 1, 1, vec![0.5, 0.3, 0.2]);
        let h2 = Matrix::from_vec(3, 1, 1, vec![0.5, 0.3, 0.2]);
        let kl = compare_hist(&h1, &h2, HistCompMethods::KullbackLeibler).unwrap();
        assert!(kl.abs() < 1e-10);
    }

    #[test]
    fn test_equalize_hist_uniform() {
        let img = Matrix::from_vec(4, 4, 1, vec![128u8; 16]);
        let dst = equalize_hist(&img).unwrap();
        for &v in dst.data.iter() {
            assert_eq!(v, 128);
        }
    }

    #[test]
    fn test_equalize_hist_gradient() {
        let data: Vec<u8> = (0..=255).collect();
        let img = Matrix::from_vec(16, 16, 1, data);
        let dst = equalize_hist(&img).unwrap();
        assert_eq!(dst.rows, 16);
        assert_eq!(dst.cols, 16);
        assert_eq!(dst.channels, 1);
        let min_val = *dst.data.iter().min().unwrap();
        let max_val = *dst.data.iter().max().unwrap();
        assert_eq!(min_val, 0);
        assert_eq!(max_val, 255);
    }

    #[test]
    fn test_clahe_basic() {
        let data: Vec<u8> = (0..=255).collect();
        let img = Matrix::from_vec(16, 16, 1, data);
        let clahe = create_clahe(40.0, Size2i::new(4, 4));
        let dst = clahe.apply_u8(&img).unwrap();
        assert_eq!(dst.rows, 16);
        assert_eq!(dst.cols, 16);
        assert_eq!(dst.channels, 1);
        assert_eq!(dst.data.len(), 256);
    }

    // miri: CLAHE on u16 builds 65536-bin histograms and LUTs per tile: ~707s (std)
    // and ~952s (std,simd) under interpretation, over half of each Miri leg
    // (#182). No `unsafe` on either leg: histogram.rs calls neither arithm
    // nor the derivative kernels, and its only simd path is compare_hist.
    #[cfg_attr(miri, ignore)]
    #[test]
    fn test_clahe_u16() {
        let data: Vec<u16> = (0..=1023).collect();
        let img = Matrix::from_vec(32, 32, 1, data);
        let clahe = create_clahe(40.0, Size2i::new(4, 4));
        let dst = clahe.apply_u16(&img).unwrap();
        assert_eq!(dst.rows, 32);
        assert_eq!(dst.cols, 32);
        assert_eq!(dst.channels, 1);
    }

    #[test]
    fn test_calc_hist_2d() {
        let img = Matrix::from_vec(3, 3, 1, vec![0, 1, 2, 3, 4, 5, 6, 7, 8]);
        let hist = calc_hist(
            &[&img, &img],
            &[0, 0],
            None,
            &[3, 3],
            &[RangeSpec::Uniform(0.0, 9.0), RangeSpec::Uniform(0.0, 9.0)],
            false,
            None,
        )
        .unwrap();
        assert_eq!(hist.data.len(), 9);
        assert_eq!(hist.data[0], 3.0);
        assert_eq!(hist.data[1], 0.0);
        assert_eq!(hist.data[2], 0.0);
        assert_eq!(hist.data[3], 0.0);
        assert_eq!(hist.data[4], 3.0);
        assert_eq!(hist.data[5], 0.0);
        assert_eq!(hist.data[6], 0.0);
        assert_eq!(hist.data[7], 0.0);
        assert_eq!(hist.data[8], 3.0);
    }

    #[test]
    fn test_calc_hist_empty_images_error() {
        assert!(calc_hist::<u8>(
            &[],
            &[0],
            None,
            &[4],
            &[RangeSpec::Uniform(0.0, 4.0)],
            false,
            None,
        )
        .is_err());
    }

    #[test]
    fn test_calc_hist_mismatched_channels_error() {
        let img = Matrix::from_vec(2, 2, 1, vec![0u8; 4]);
        assert!(calc_hist(
            &[&img],
            &[0, 1],
            None,
            &[4],
            &[RangeSpec::Uniform(0.0, 4.0)],
            false,
            None,
        )
        .is_err());
    }

    #[test]
    fn test_calc_back_project_empty_channels_error() {
        let img = Matrix::from_vec(2, 2, 1, vec![0u8; 4]);
        let hist = Matrix::from_vec(4, 1, 1, vec![0.0; 4]);
        assert!(calc_back_project::<u8>(
            &[&img],
            &[],
            &[],
            &hist,
            &[RangeSpec::Uniform(0.0, 4.0)],
            1.0,
        )
        .is_err());
    }

    #[test]
    fn test_calc_back_project_zero_width() {
        // Regression test: chunks_mut/par_chunks_mut panic on a zero chunk
        // size regardless of slice length, so a zero-width image must not
        // reach the row-chunking dispatch.
        let img = Matrix::<u8>::from_vec(3, 0, 1, vec![]);
        let hist = Matrix::from_vec(4, 1, 1, vec![0.0; 4]);
        let dst = calc_back_project(
            &[&img],
            &[0],
            &[4],
            &hist,
            &[RangeSpec::Uniform(0.0, 4.0)],
            1.0,
        )
        .unwrap();
        assert_eq!(dst.rows, 3);
        assert_eq!(dst.cols, 0);
        assert_eq!(dst.data.len(), 0);
    }

    #[test]
    fn test_calc_hist_u16_input() {
        let data: Vec<u16> = vec![0, 100, 200, 300, 400, 500];
        let img = Matrix::from_vec(2, 3, 1, data);
        let hist = calc_hist(
            &[&img],
            &[0],
            None,
            &[3],
            &[RangeSpec::Uniform(0.0, 600.0)],
            false,
            None,
        )
        .unwrap();
        assert_eq!(hist.data, vec![2.0, 2.0, 2.0]);
    }

    #[test]
    fn test_calc_hist_f32_input() {
        let data: Vec<f32> = vec![0.5, 1.5, 2.5, 3.5];
        let img = Matrix::from_vec(2, 2, 1, data);
        let hist = calc_hist(
            &[&img],
            &[0],
            None,
            &[4],
            &[RangeSpec::Uniform(0.0, 4.0)],
            false,
            None,
        )
        .unwrap();
        assert_eq!(hist.data, vec![1.0, 1.0, 1.0, 1.0]);
    }

    #[test]
    fn test_calc_hist_boundary_exclusion() {
        let img = Matrix::from_vec(1, 4, 1, vec![0u8, 4, 8, 12]);
        let hist = calc_hist(
            &[&img],
            &[0],
            None,
            &[4],
            &[RangeSpec::Uniform(0.0, 16.0)],
            false,
            None,
        )
        .unwrap();
        assert_eq!(hist.data, vec![1.0, 1.0, 1.0, 1.0]);

        // Value at exact hi boundary should be excluded
        let img2 = Matrix::from_vec(1, 2, 1, vec![4u8, 4]);
        let hist2 = calc_hist(
            &[&img2],
            &[0],
            None,
            &[2],
            &[RangeSpec::Uniform(0.0, 4.0)],
            false,
            None,
        )
        .unwrap();
        assert_eq!(hist2.data, vec![0.0, 0.0]);

        // Value just below hi should be included
        let img3 = Matrix::from_vec(1, 1, 1, vec![3u8]);
        let hist3 = calc_hist(
            &[&img3],
            &[0],
            None,
            &[4],
            &[RangeSpec::Uniform(0.0, 4.0)],
            false,
            None,
        )
        .unwrap();
        assert_eq!(hist3.data[3], 1.0);
    }

    #[test]
    fn test_calc_hist_accumulate() {
        let img = Matrix::from_vec(1, 4, 1, vec![0u8, 1, 2, 3]);
        let h1 = calc_hist(
            &[&img],
            &[0],
            None,
            &[4],
            &[RangeSpec::Uniform(0.0, 4.0)],
            false,
            None,
        )
        .unwrap();
        assert_eq!(h1.data, vec![1.0, 1.0, 1.0, 1.0]);

        let h2 = calc_hist(
            &[&img],
            &[0],
            None,
            &[4],
            &[RangeSpec::Uniform(0.0, 4.0)],
            true,
            Some(&h1),
        )
        .unwrap();
        assert_eq!(h2.data, vec![2.0, 2.0, 2.0, 2.0]);

        let h3 = calc_hist(
            &[&img],
            &[0],
            None,
            &[4],
            &[RangeSpec::Uniform(0.0, 4.0)],
            true,
            Some(&h2),
        )
        .unwrap();
        assert_eq!(h3.data, vec![3.0, 3.0, 3.0, 3.0]);
    }

    #[test]
    fn test_compare_hist_edge_cases() {
        let z = Matrix::from_vec(3, 1, 1, vec![0.0, 0.0, 0.0]);
        assert!((compare_hist(&z, &z, HistCompMethods::Correl).unwrap() - 1.0).abs() < 1e-10);
        assert!((compare_hist(&z, &z, HistCompMethods::Intersection).unwrap()).abs() < 1e-10);
        assert!(
            (compare_hist(&z, &z, HistCompMethods::Bhattacharyya).unwrap() - 1.0).abs() < 1e-10
        );

        let p1 = Matrix::from_vec(4, 1, 1, vec![0.5, 0.25, 0.125, 0.125]);
        let p2 = Matrix::from_vec(4, 1, 1, vec![0.5, 0.25, 0.125, 0.125]);
        assert!((compare_hist(&p1, &p2, HistCompMethods::Correl).unwrap() - 1.0).abs() < 1e-10);
        assert!((compare_hist(&p1, &p2, HistCompMethods::ChiSqr).unwrap()).abs() < 1e-10);
    }

    #[test]
    fn test_calc_back_project_scale() {
        let img = Matrix::from_vec(1, 4, 1, vec![0u8, 1, 2, 3]);
        let hist = Matrix::from_vec(4, 1, 1, vec![10.0, 20.0, 30.0, 40.0]);
        let bp = calc_back_project(
            &[&img],
            &[0],
            &[4],
            &hist,
            &[RangeSpec::Uniform(0.0, 4.0)],
            2.0,
        )
        .unwrap();
        assert_eq!(bp.data, vec![20u8, 40, 60, 80]);
    }

    #[test]
    fn test_calc_hist_errors() {
        let img = Matrix::from_vec(2, 2, 1, vec![0u8; 4]);
        assert!(calc_hist::<u8>(
            &[],
            &[0],
            None,
            &[4],
            &[RangeSpec::Uniform(0.0, 4.0)],
            false,
            None,
        )
        .is_err());
        assert!(calc_hist(
            &[&img],
            &[0, 1],
            None,
            &[4],
            &[RangeSpec::Uniform(0.0, 4.0)],
            false,
            None,
        )
        .is_err());
        let img2 = Matrix::from_vec(3, 3, 1, vec![0u8; 9]);
        assert!(calc_hist(
            &[&img, &img2],
            &[0, 0],
            None,
            &[2, 2],
            &[RangeSpec::Uniform(0.0, 2.0), RangeSpec::Uniform(0.0, 2.0)],
            false,
            None,
        )
        .is_err());
        let hist = Matrix::from_vec(4, 1, 1, vec![0.0; 4]);
        assert!(calc_back_project::<u8>(
            &[&img],
            &[],
            &[],
            &hist,
            &[RangeSpec::Uniform(0.0, 4.0)],
            1.0,
        )
        .is_err());
    }

    #[test]
    fn test_calc_hist_multichannel_select() {
        let img = Matrix::from_vec(
            1,
            3,
            3,
            vec![
                10, 100, 200, // pixel 0
                20, 150, 250, // pixel 1
                30, 50, 100, // pixel 2
            ],
        );
        let hist = calc_hist(
            &[&img],
            &[1],
            None,
            &[3],
            &[RangeSpec::Uniform(0.0, 200.0)],
            false,
            None,
        )
        .unwrap();
        assert_eq!(hist.data, vec![1.0, 1.0, 1.0]);
    }

    #[test]
    fn test_clahe_no_clip() {
        let data: Vec<u8> = (0..=255).collect();
        let img = Matrix::from_vec(16, 16, 1, data);
        let clahe = create_clahe(0.0, Size2i::new(4, 4));
        let dst = clahe.apply_u8(&img).unwrap();
        assert_eq!(dst.data.len(), 256);
    }

    #[test]
    fn test_clahe_tile_interp_weights_are_bounded() {
        // Regression test: the interpolation fraction used to be derived
        // *after* clamping the tile index, which produced weights outside
        // [0, 1] (extrapolation) at the top/left edges - e.g. at y=0 with
        // tile_rows=4, tyf=-0.5 used to yield ya=-0.5, ya1=1.5 instead of a
        // convex blend. Check the invariant holds across the coordinate
        // range that actually occurs (coord_f = pixel*inv_tile_extent - 0.5,
        // for pixel in 0..src_extent), for several tile counts.
        //
        // The weights are f32, as in OpenCV: `w1 = 1.0 - w2` is rounded, so
        // `w1 + w2` may miss 1 by one f32 step.
        use crate::imgproc::histogram::tile_interp_weights;

        for num_tiles in [1usize, 2, 3, 5] {
            let tile_extent = 4usize; // pixels per tile
            let inv = 1.0 / tile_extent as f32;
            let src_extent = num_tiles * tile_extent;

            for pixel in 0..src_extent {
                let coord_f = pixel as f32 * inv - 0.5;
                let (idx1, idx2, w1, w2) = tile_interp_weights(coord_f, num_tiles);

                assert!(
                    (0.0..=1.0).contains(&w1) && (0.0..=1.0).contains(&w2),
                    "weights out of [0,1] at pixel={pixel}, num_tiles={num_tiles}: w1={w1}, w2={w2}"
                );
                assert!(
                    (w1 + w2 - 1.0).abs() <= f32::EPSILON,
                    "weights don't sum to 1 at pixel={pixel}: w1={w1}, w2={w2}"
                );
                assert!(idx1 < num_tiles && idx2 < num_tiles);
            }
        }

        // The exact case from the bug report: y=0, tile_rows=4 -> tyf=-0.5.
        let (idx1, idx2, w1, w2) = tile_interp_weights(-0.5, 2);
        assert_eq!((idx1, idx2), (0, 0)); // both clamp to the first tile
        assert_eq!((w1, w2), (0.5, 0.5)); // exact in f32
    }

    /// OpenCV 4.10.0's derivative filters raise for Wrap and Transparent and accept the other
    /// borders (`scripts/opencv_ref/imgproc_border_types.py`).
    #[test]
    fn test_derivatives_reject_wrap_and_transparent() {
        fn check<T>(src: &Matrix<T>)
        where
            T: Default
                + Clone
                + num_traits::ToPrimitive
                + num_traits::FromPrimitive
                + num_traits::NumCast
                + SaturateCast
                + Copy
                + Send
                + Sync
                + 'static,
        {
            fn expect<T>(name: &str, border: BorderTypes, res: crate::core::error::Result<T>) {
                let rejected = matches!(border, BorderTypes::Wrap | BorderTypes::Transparent);
                match res {
                    Ok(_) => assert!(!rejected, "{name} {border:?} returned Ok"),
                    Err(PureCvError::InvalidInput(msg)) => {
                        assert!(rejected, "{name} {border:?}: {msg}");
                        assert!(msg.starts_with(&format!("{name}:")), "{msg}");
                    }
                    Err(e) => panic!("{name} {border:?}: {e}"),
                }
            }
            for border in [
                BorderTypes::Constant,
                BorderTypes::Replicate,
                BorderTypes::Reflect,
                BorderTypes::Wrap,
                BorderTypes::Reflect101,
                BorderTypes::Transparent,
                BorderTypes::Isolated,
            ] {
                for (dx, dy) in [(1, 0), (0, 1)] {
                    for ksize in [-1, 1, 3, 5, 31] {
                        let res = sobel(src, dx, dy, ksize, 1.0, 0.0, border);
                        expect("sobel", border, res);
                    }
                    expect("scharr", border, scharr(src, dx, dy, 1.0, 0.0, border));
                }
                for ksize in [1, 3, 5] {
                    for scale in [1.0, 2.0] {
                        let res = laplacian(src, ksize, scale, 0.0, border);
                        expect("laplacian", border, res);
                    }
                }
            }
        }

        let data: Vec<u8> = (0..12).map(|i| i * 17).collect();
        check(&Matrix::from_vec(3, 4, 1, data.clone()));
        let data = data.iter().map(|&v| f32::from(v)).collect();
        check(&Matrix::<f32>::from_vec(3, 4, 1, data));
    }

    /// OpenCV 4.10.0's box filters raise for Wrap, and for Transparent unless the kernel is 1x1,
    /// which returns the source (`scripts/opencv_ref/imgproc_border_types.py`).
    #[test]
    fn test_box_filters_reject_wrap_and_transparent() {
        fn check<T>(src: &Matrix<T>)
        where
            T: Default
                + Clone
                + PartialEq
                + core::fmt::Debug
                + num_traits::ToPrimitive
                + num_traits::FromPrimitive
                + num_traits::NumCast
                + SaturateCast
                + Copy
                + Send
                + Sync,
        {
            let anchor = Point2i::new(-1, -1);
            for (width, height) in [(3, 3), (1, 3), (3, 1), (2, 1), (1, 1)] {
                let ksize = Size2i::new(width, height);
                let unit = (width, height) == (1, 1);
                for border in [
                    BorderTypes::Constant,
                    BorderTypes::Replicate,
                    BorderTypes::Reflect,
                    BorderTypes::Wrap,
                    BorderTypes::Reflect101,
                    BorderTypes::Transparent,
                    BorderTypes::Isolated,
                ] {
                    let rejected = border == BorderTypes::Wrap
                        || (border == BorderTypes::Transparent && !unit);
                    let results = [
                        ("blur", blur(src, ksize, anchor, border)),
                        ("box_filter", box_filter(src, ksize, anchor, true, border)),
                        ("box_filter", box_filter(src, ksize, anchor, false, border)),
                    ];
                    for (name, res) in results {
                        let case = format!("{name} {width}x{height} {border:?}");
                        match res {
                            Ok(dst) => {
                                assert!(!rejected, "{case} returned Ok");
                                if border == BorderTypes::Transparent {
                                    assert_eq!(dst.data, src.data, "{case}");
                                }
                            }
                            Err(PureCvError::InvalidInput(msg)) => {
                                assert!(rejected, "{case}: {msg}");
                                assert!(msg.starts_with(&format!("{name}:")), "{case}: {msg}");
                            }
                            Err(e) => panic!("{case}: {e}"),
                        }
                    }
                }
            }
        }

        for (rows, cols) in [(3, 4), (1, 1), (1, 4)] {
            let data: Vec<u8> = (0..rows * cols).map(|i| (i * 17 + 5) as u8).collect();
            let float = data.iter().map(|&v| f32::from(v) + 0.3).collect();
            check(&Matrix::from_vec(rows, cols, 1, data));
            check(&Matrix::<f32>::from_vec(rows, cols, 1, float));
        }
    }

    /// OpenCV 4.10.0's `GaussianBlur` raises for Transparent, and for Wrap unless the image is
    /// `u8` or `u16`. A 1x1 kernel accepts both, except Wrap with `i16`, `f32` and `f64` when
    /// the size comes from the sigma (`scripts/opencv_ref/imgproc_border_types.py`).
    #[test]
    fn test_gaussian_blur_rejects_wrap_and_transparent() {
        /// How the kernel becomes 1x1.
        #[derive(Clone, Copy, PartialEq)]
        enum Unit {
            No,
            /// Given, or shrunk by a 1-pixel side.
            Early,
            /// Derived from a small sigma.
            FromSigma,
        }

        fn check<T>(accepts_wrap: bool)
        where
            T: Default
                + Clone
                + PartialEq
                + core::fmt::Debug
                + num_traits::ToPrimitive
                + num_traits::FromPrimitive
                + num_traits::NumCast
                + SaturateCast
                + Copy
                + Send
                + Sync
                + 'static,
        {
            // (rows, cols), (kernel width, kernel height), sigma, unit
            let cases = [
                ((2, 3), (3, 3), 0.0, Unit::No),
                ((2, 3), (1, 3), 0.0, Unit::No),
                ((2, 3), (3, 1), 0.0, Unit::No),
                ((2, 3), (0, 0), 1.0, Unit::No),
                ((2, 3), (5, 1), 0.05, Unit::No),
                ((1, 4), (3, 3), 0.0, Unit::No),
                ((2, 3), (1, 1), 0.0, Unit::Early),
                ((4, 1), (3, 1), 0.0, Unit::Early),
                ((1, 4), (1, 3), 0.0, Unit::Early),
                ((2, 3), (0, 0), 0.05, Unit::FromSigma),
                ((1, 4), (0, 3), 0.05, Unit::FromSigma),
            ];
            for ((rows, cols), (width, height), sigma, unit) in cases {
                let data = (0..rows * cols)
                    .map(|i| T::from_usize(i * 17 + 5).unwrap())
                    .collect();
                let src = Matrix::<T>::from_vec(rows, cols, 1, data);
                for border in [
                    BorderTypes::Constant,
                    BorderTypes::Replicate,
                    BorderTypes::Reflect,
                    BorderTypes::Wrap,
                    BorderTypes::Reflect101,
                    BorderTypes::Transparent,
                    BorderTypes::Isolated,
                ] {
                    let extra = matches!(border, BorderTypes::Wrap | BorderTypes::Transparent);
                    let rejected = match border {
                        BorderTypes::Wrap => !accepts_wrap && unit != Unit::Early,
                        BorderTypes::Transparent => unit == Unit::No,
                        _ => false,
                    };
                    let case = format!(
                        "{} {rows}x{cols}, kernel {width}x{height}, sigma {sigma}, {border:?}",
                        core::any::type_name::<T>()
                    );
                    match gaussian_blur(&src, Size2i::new(width, height), sigma, 0.0, border) {
                        Ok(dst) => {
                            assert!(!rejected, "{case} returned Ok");
                            if extra && unit != Unit::No {
                                assert_eq!(dst.data, src.data, "{case}");
                            }
                        }
                        Err(PureCvError::InvalidInput(msg)) => {
                            assert!(rejected, "{case}: {msg}");
                            assert!(msg.starts_with("gaussian_blur:"), "{case}: {msg}");
                        }
                        Err(e) => panic!("{case}: {e}"),
                    }
                }
            }
        }

        check::<u8>(true);
        check::<u16>(true);
        check::<i16>(false);
        check::<f32>(false);
        check::<f64>(false);
    }

    /// Transparent with a kernel one row high: from 7 taps on, OpenCV 4.10.0 copies the rows of
    /// `u8` and `u16` images when the centre tap is exactly 1 in fixed point (8 fractional bits
    /// for `u8`, 16 for `u16`), and raises otherwise
    /// (`scripts/opencv_ref/imgproc_border_types.py`).
    #[test]
    fn test_gaussian_blur_transparent_when_opencv_copies_the_rows() {
        // (rows, cols), (kernel width, kernel height), sigmas, accepted for u8, for u16
        let cases = [
            ((2, 3), (7, 1), (0.05, 0.0), true, true),
            ((2, 3), (9, 1), (0.2, 0.0), true, true),
            ((2, 3), (7, 1), (0.204, 0.0), true, true),
            ((2, 3), (7, 1), (0.208, 0.0), true, false),
            ((2, 3), (7, 1), (0.28, 0.0), true, false),
            ((2, 3), (7, 1), (0.29, 0.0), false, false),
            ((2, 3), (7, 1), (2.0, 0.0), false, false),
            ((2, 3), (5, 1), (0.05, 0.0), false, false),
            ((2, 3), (1, 7), (0.05, 0.0), false, false),
            ((2, 3), (7, 7), (0.05, 0.0), false, false),
            // The height becomes 1: from the sigma, and from the single row.
            ((2, 3), (7, 0), (0.05, 0.0), true, true),
            ((1, 4), (7, 7), (0.05, 0.0), true, true),
            // Only the horizontal sigma counts, unless the other one gives the height.
            ((2, 3), (7, 1), (0.05, 3.0), true, true),
            ((2, 3), (7, 1), (3.0, 0.05), false, false),
            ((2, 3), (7, 0), (0.05, 3.0), false, false),
        ];
        for ((rows, cols), (width, height), (sigma1, sigma2), u8_ok, u16_ok) in cases {
            let ksize = Size2i::new(width, height);
            let border = BorderTypes::Transparent;
            let data: Vec<u8> = (0..rows * cols).map(|i| (i * 17 + 5) as u8).collect();
            let case = format!("{rows}x{cols}, kernel {width}x{height}, sigmas {sigma1}, {sigma2}");

            let src = Matrix::<u8>::from_vec(rows, cols, 1, data.clone());
            match gaussian_blur(&src, ksize, sigma1, sigma2, border) {
                Ok(dst) => assert!(u8_ok && dst.data == src.data, "u8 {case}: {:?}", dst.data),
                Err(e) => assert!(
                    !u8_ok && matches!(e, PureCvError::InvalidInput(_)),
                    "u8 {case}: {e}"
                ),
            }
            let wide = data.iter().map(|&v| u16::from(v)).collect();
            let src = Matrix::<u16>::from_vec(rows, cols, 1, wide);
            match gaussian_blur(&src, ksize, sigma1, sigma2, border) {
                Ok(dst) => assert!(u16_ok && dst.data == src.data, "u16 {case}: {:?}", dst.data),
                Err(e) => assert!(
                    !u16_ok && matches!(e, PureCvError::InvalidInput(_)),
                    "u16 {case}: {e}"
                ),
            }
            let float = data.iter().map(|&v| f32::from(v)).collect();
            let src = Matrix::<f32>::from_vec(rows, cols, 1, float);
            let res = gaussian_blur(&src, ksize, sigma1, sigma2, border);
            assert!(
                matches!(res, Err(PureCvError::InvalidInput(_))),
                "f32 {case}"
            );
        }
    }

    /// Where OpenCV 4.10.0 copies the rows, the output is the source on a high-contrast image
    /// too, where the small outer weights of the float kernel would show
    /// (`scripts/opencv_ref/imgproc_border_types.py`, `gaussian_blur_7x1_*_transparent_*`).
    /// On the other side of each limit it raises (the `contrast` cases of the same script).
    #[test]
    fn test_gaussian_blur_transparent_copy_is_the_source() {
        // Alternating columns, and a step at each edge.
        let pattern = [1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 0, 1, 1, 0, 0, 0, 1];
        let ksize = Size2i::new(7, 1);
        let border = BorderTypes::Transparent;

        let data = pattern.iter().map(|&v| v * u8::MAX).collect();
        let src = Matrix::<u8>::from_vec(2, 10, 1, data);
        let dst = gaussian_blur(&src, ksize, 0.28, 0.0, border).unwrap();
        assert_eq!(dst.data, src.data, "u8");
        let res = gaussian_blur(&src, ksize, 0.29, 0.0, border);
        assert!(matches!(res, Err(PureCvError::InvalidInput(_))), "u8");

        let data = pattern.iter().map(|&v| u16::from(v) * u16::MAX).collect();
        let src = Matrix::<u16>::from_vec(2, 10, 1, data);
        let dst = gaussian_blur(&src, ksize, 0.204, 0.0, border).unwrap();
        assert_eq!(dst.data, src.data, "u16");
        let res = gaussian_blur(&src, ksize, 0.208, 0.0, border);
        assert!(matches!(res, Err(PureCvError::InvalidInput(_))), "u16");
    }

    /// Wrap with `u8` and `u16`: OpenCV 4.10.0's values
    /// (`scripts/opencv_ref/imgproc_border_types.py`, `gaussian_blur_3x3_sigma0_wrap_*`).
    /// The `u16` middle column is compared within 1: its value is exactly 162.5, which OpenCV
    /// rounds up and purecv rounds to even. This rounding does not depend on the border.
    #[test]
    fn test_gaussian_blur_wrap_matches_opencv() {
        let ksize = Size2i::new(3, 3);
        let src = Matrix::<u8>::from_vec(2, 3, 1, vec![0, 225, 194, 3, 228, 197]);
        let dst = gaussian_blur(&src, ksize, 0.0, 0.0, BorderTypes::Wrap).unwrap();
        assert_eq!(dst.data, [106, 163, 155, 106, 163, 155]);

        let src = Matrix::<u16>::from_vec(2, 3, 1, vec![0, 225, 194, 3, 228, 197]);
        let dst = gaussian_blur(&src, ksize, 0.0, 0.0, BorderTypes::Wrap).unwrap();
        let expected = [106u16, 163, 155, 106, 163, 155];
        for (i, (a, e)) in dst.data.iter().zip(expected).enumerate() {
            let tolerance = u16::from(i % 3 == 1);
            assert!(a.abs_diff(e) <= tolerance, "element {i}: {a} vs {e}");
        }
    }

    /// OpenCV 4.10.0's `bilateralFilter` raises for Transparent, except for a uniform `f32`
    /// image, which it copies (`scripts/opencv_ref/imgproc_border_types.py`).
    #[test]
    fn test_bilateral_filter_rejects_transparent() {
        fn assert_rejected<T: core::fmt::Debug>(res: Result<Matrix<T>>, case: &str) {
            match res {
                Err(PureCvError::InvalidInput(msg)) => {
                    assert!(msg.starts_with("bilateral_filter:"), "{case}: {msg}")
                }
                Err(e) => panic!("{case}: {e}"),
                Ok(_) => panic!("{case} returned Ok"),
            }
        }

        let data = vec![0u8, 225, 194, 3, 228, 197];
        let float = data.iter().map(|&v| f32::from(v)).collect();
        let src_u8 = Matrix::<u8>::from_vec(2, 3, 1, data);
        let src_f32 = Matrix::<f32>::from_vec(2, 3, 1, float);
        let flat_u8 = Matrix::<u8>::from_vec(2, 3, 1, vec![7; 6]);
        let flat_f32 = Matrix::<f32>::from_vec(2, 3, 1, vec![7.0; 6]);

        let transparent = BorderTypes::Transparent;
        for d in [1, 3, 5, 0] {
            let u8_res = bilateral_filter(&src_u8, d, 50.0, 2.0, transparent);
            assert_rejected(u8_res, &format!("u8 d={d}"));
            let flat_res = bilateral_filter(&flat_u8, d, 50.0, 2.0, transparent);
            assert_rejected(flat_res, &format!("uniform u8 d={d}"));
            let f32_res = bilateral_filter(&src_f32, d, 50.0, 2.0, transparent);
            assert_rejected(f32_res, &format!("f32 d={d}"));
            let copy = bilateral_filter(&flat_f32, d, 50.0, 2.0, transparent).unwrap();
            assert_eq!(copy.data, flat_f32.data, "uniform f32 d={d}");
        }

        for border in [
            BorderTypes::Constant,
            BorderTypes::Replicate,
            BorderTypes::Reflect,
            BorderTypes::Wrap,
            BorderTypes::Reflect101,
            BorderTypes::Isolated,
        ] {
            assert!(bilateral_filter(&src_u8, 3, 50.0, 2.0, border).is_ok());
            assert!(bilateral_filter(&src_f32, 3, 50.0, 2.0, border).is_ok());
        }
    }

    /// Wrap: OpenCV 4.10.0's values, `f32` within 1e-4
    /// (`scripts/opencv_ref/imgproc_border_types.py`, `bilateral_filter_d3_sc50_ss2_wrap_*`).
    #[test]
    fn test_bilateral_filter_wrap_matches_opencv() {
        let data = vec![0u8, 225, 194, 3, 228, 197];
        let float = data.iter().map(|&v| f32::from(v)).collect();

        let src = Matrix::<u8>::from_vec(2, 3, 1, data);
        let dst = bilateral_filter(&src, 3, 50.0, 2.0, BorderTypes::Wrap).unwrap();
        assert_eq!(dst.data, [2, 220, 202, 1, 220, 202]);

        let src = Matrix::<f32>::from_vec(2, 3, 1, float);
        let dst = bilateral_filter(&src, 3, 50.0, 2.0, BorderTypes::Wrap).unwrap();
        let expected = [
            1.949_645_5,
            220.044_11,
            201.955_08,
            1.122_833_4,
            220.015_24,
            201.926_57,
        ];
        for (i, (a, e)) in dst.data.iter().zip(expected).enumerate() {
            assert!((a - e).abs() < 1e-4, "element {i}: {a} vs {e}");
        }
    }

    /// OpenCV 4.10.0's `erode`, `dilate` and `morphologyEx` raise for Wrap and Transparent,
    /// unless `iterations` is 0 or the kernel is 1x1, where they copy the source
    /// (`scripts/opencv_ref/imgproc_border_types.py`).
    #[test]
    fn test_morphology_rejects_wrap_and_transparent() {
        fn check<T>()
        where
            T: Default
                + Clone
                + Copy
                + PartialOrd
                + core::fmt::Debug
                + Send
                + Sync
                + num_traits::Num
                + num_traits::Bounded
                + num_traits::ToPrimitive
                + num_traits::FromPrimitive
                + SimdElement
                + SaturatingOps
                + 'static,
        {
            let data = (0..6).map(|i| T::from_usize(i * 17 + 5).unwrap()).collect();
            let src = Matrix::<T>::from_vec(2, 3, 1, data);
            let zeros = [T::zero(); 6];
            let centre = types::Point::new(-1_i32, -1_i32);
            let element = |shape, width, height| {
                get_structuring_element(shape, types::Size::new(width, height), centre).unwrap()
            };
            let kernels = [
                ("3x3", element(MorphShapes::Rect, 3, 3)),
                ("1x3", element(MorphShapes::Rect, 1, 3)),
                ("3x1", element(MorphShapes::Rect, 3, 1)),
                ("cross", element(MorphShapes::Cross, 3, 3)),
                ("empty", Matrix::<u8>::new(0, 0, 1)),
                ("1x1", element(MorphShapes::Rect, 1, 1)),
            ];
            let ops = [
                MorphTypes::Erode,
                MorphTypes::Dilate,
                MorphTypes::Open,
                MorphTypes::Close,
                MorphTypes::Gradient,
                MorphTypes::TopHat,
                MorphTypes::BlackHat,
            ];
            for (name, kernel) in &kernels {
                for iterations in [0, 1, 2] {
                    let unchanged = iterations == 0 || *name == "1x1";
                    for border in [
                        BorderTypes::Constant,
                        BorderTypes::Replicate,
                        BorderTypes::Reflect,
                        BorderTypes::Wrap,
                        BorderTypes::Reflect101,
                        BorderTypes::Transparent,
                        BorderTypes::Isolated,
                    ] {
                        let extra = matches!(border, BorderTypes::Wrap | BorderTypes::Transparent);
                        let case = format!(
                            "{}, kernel {name}, iterations {iterations}, {border:?}",
                            core::any::type_name::<T>()
                        );
                        // `expected` is the output when the call changes nothing.
                        let verify = |res: Result<Matrix<T>>, expected: &[T], call: &str| match res
                        {
                            Ok(dst) => {
                                assert!(unchanged || !extra, "{call}, {case} returned Ok");
                                if unchanged {
                                    assert_eq!(dst.data, expected, "{call}, {case}");
                                }
                            }
                            Err(PureCvError::InvalidInput(msg)) => {
                                assert!(extra && !unchanged, "{call}, {case}: {msg}");
                                let name = msg.split(':').next().unwrap();
                                if call == "erode" || call == "dilate" {
                                    assert_eq!(name, call, "{case}: {msg}");
                                } else {
                                    assert!(
                                        name == "erode" || name == "dilate",
                                        "{call}, {case}: {msg}"
                                    );
                                }
                            }
                            Err(e) => panic!("{call}, {case}: {e}"),
                        };
                        verify(
                            erode(&src, kernel, centre, iterations, border),
                            &src.data,
                            "erode",
                        );
                        verify(
                            dilate(&src, kernel, centre, iterations, border),
                            &src.data,
                            "dilate",
                        );
                        for op in ops {
                            let expected: &[T] = match op {
                                MorphTypes::Gradient
                                | MorphTypes::TopHat
                                | MorphTypes::BlackHat => &zeros,
                                _ => &src.data,
                            };
                            verify(
                                morphology_ex(&src, op, kernel, centre, iterations, border),
                                expected,
                                &format!("morphology_ex {op:?}"),
                            );
                        }
                    }
                }
            }
        }

        check::<u8>();
        check::<f32>();
    }
}

#[cfg(test)]
mod geometric_internals {
    use crate::imgproc::geometric::{
        cv_round_f32, invert_3x3, FixedPoint, BILINEAR_TAB_F, BILINEAR_TAB_I,
        INTER_REMAP_COEF_SCALE,
    };

    /// Every fixed-point weight is `32 * a * b` for the fractions `a`, `b` in 1/32 (the float
    /// one is `a * b / 1024`), except entry 0, where 32768 saturates to 32767 and OpenCV's
    /// sum correction puts the missing 1 on the last weight.
    #[test]
    fn bilinear_tables_match_opencv_init() {
        for i in 0..32usize {
            for j in 0..32usize {
                let e = i * 32 + j;
                let (ya, yb, xa, xb) = (32 - i, i, 32 - j, j);
                let ints = [ya * xa, ya * xb, yb * xa, yb * xb];
                for k in 0..4 {
                    assert_eq!(BILINEAR_TAB_F[e][k], ints[k] as f32 / 1024.0, "f {e} {k}");
                    if e != 0 {
                        assert_eq!(
                            i32::from(BILINEAR_TAB_I[e][k]),
                            32 * ints[k] as i32,
                            "i {e} {k}"
                        );
                    }
                }
                let sum: i32 = BILINEAR_TAB_I[e].iter().map(|&w| i32::from(w)).sum();
                assert_eq!(sum, INTER_REMAP_COEF_SCALE, "sum {e}");
            }
        }
        assert_eq!(BILINEAR_TAB_I[0], [32767, 0, 0, 1]);
    }

    #[test]
    fn cv_round_f32_fast_path_equals_round_half_even() {
        let reference = |v: f32| {
            let r = crate::core::saturate::round_half_even(f64::from(v));
            if r >= i32::MIN as f64 && r <= i32::MAX as f64 {
                r as i32
            } else {
                i32::MIN
            }
        };
        // Ties and neighbours on both sides of the 2^22 switch, then a sweep of bit patterns.
        let edge = 4_194_304.0f32;
        let mut values = alloc::vec![0.5f32, 1.5, -0.5, -1.5, -0.0];
        for v in [edge - 1.5, edge - 0.5, edge, edge + 0.5, edge + 1.0] {
            values.extend([v, -v]);
        }
        values.extend((0..u32::MAX).step_by(262_147).map(f32::from_bits));
        for v in values {
            assert_eq!(cv_round_f32(v), reference(v), "v = {v:e}");
        }
    }

    #[test]
    fn cv_round_f32_is_half_to_even_and_int_min_outside() {
        assert_eq!(cv_round_f32(2.5), 2);
        assert_eq!(cv_round_f32(3.5), 4);
        assert_eq!(cv_round_f32(-2.5), -2);
        assert_eq!(cv_round_f32(f32::NAN), i32::MIN);
        assert_eq!(cv_round_f32(3.0e9), i32::MIN);
        assert_eq!(cv_round_f32(-3.0e9), i32::MIN);
    }

    #[test]
    fn fixed_point_saturates_to_short_and_splits_the_fraction() {
        let p = FixedPoint::from_scaled(-1, 33);
        assert_eq!((p.sx, p.sy, p.alpha), (-1, 1, 32 + 31));
        let far = FixedPoint::from_scaled(i32::MAX, i32::MIN);
        assert_eq!((far.sx, far.sy), (32767, -32768));
    }

    #[test]
    fn invert_3x3_is_zero_for_a_singular_matrix() {
        assert_eq!(invert_3x3(&[1.0; 9]), [0.0; 9]);
        let inv = invert_3x3(&[2.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 1.0]);
        assert_eq!(inv, [0.5, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0, 0.0, 1.0]);
    }
}

mod resize_internals {
    use crate::imgproc::resize::{
        check_area_ofs_bytes, check_area_table_bytes, check_buffer_bytes, check_taps_bytes,
        lanczos4_weights,
    };

    /// `i32::MAX`: `isize::MAX` on a 32-bit target such as wasm32.
    const LIMIT_32: usize = i32::MAX as usize;

    /// A `dsize` whose sides fit `i32` and whose output fits memory can still need a
    /// coefficient table past `isize::MAX` bytes on a 32-bit target: 300M columns of
    /// `[f32; 2]` are 2.4 GB. That must be an error, not a "capacity overflow" panic.
    #[test]
    fn resize_tables_past_isize_max_on_32_bit_are_rejected() {
        let wide = 300_000_000;
        assert!(check_buffer_bytes(wide, 1, 1, 1, true, LIMIT_32).is_err());
        // Nearest needs one `usize` per column: 600M of them do not fit 32 bits either.
        assert!(check_buffer_bytes(2 * wide, 1, 1, 1, false, LIMIT_32).is_err());
        // The same per-row tables for a tall output.
        assert!(check_buffer_bytes(1, wide, 1, 1, true, LIMIT_32).is_err());
        // The output itself: 1G f64 elements are 8 GB.
        assert!(check_buffer_bytes(1 << 15, 1 << 15, 1, 8, false, LIMIT_32).is_err());
        // A product that overflows `usize` is an error, not a wrap.
        assert!(check_buffer_bytes(usize::MAX, 2, 1, 1, true, usize::MAX).is_err());
        // Ordinary sizes pass, and the same wide output passes with a 64-bit limit.
        assert!(check_buffer_bytes(4096, 4096, 4, 8, true, LIMIT_32).is_ok());
        assert!(check_buffer_bytes(wide, 1, 1, 1, true, isize::MAX as usize).is_ok());
    }

    /// The same for the tables and the work rows of a kernel with 4 taps (INTER_CUBIC).
    #[test]
    fn resize_taps_buffers_past_isize_max_on_32_bit_are_rejected() {
        let check = |size, cn, elem, limit| check_taps_bytes(size, cn, elem, 4, limit);
        let wide = 100_000_000;
        // 24 bytes per output column or row, 40 for f64.
        assert!(check((wide, 1), 1, 1, LIMIT_32).is_err());
        assert!(check((1, wide), 1, 1, LIMIT_32).is_err());
        assert!(check((1, 6 * wide / 10), 1, 1, LIMIT_32).is_ok());
        assert!(check((1, 6 * wide / 10), 1, 8, LIMIT_32).is_err());
        // The four work rows in one buffer, and products past `usize`.
        assert!(check((wide / 4, 1), 6, 1, LIMIT_32).is_err());
        assert!(check((usize::MAX, 1), 2, 1, usize::MAX).is_err());
        assert!(check((usize::MAX / 2, 1), 1, 1, usize::MAX).is_err());
        // Ordinary sizes pass, and the same wide output passes with a 64-bit limit.
        assert!(check((8192, 8192), 4, 8, LIMIT_32).is_ok());
        assert!(check((wide, 1), 1, 1, isize::MAX as usize).is_ok());
        // 8 taps (INTER_LANCZOS4): 40 bytes per output column or row, and eight work rows.
        let check = |size, limit| check_taps_bytes(size, 1, 1, 8, limit);
        assert!(check((6 * wide / 10, 1), LIMIT_32).is_err());
        assert!(check((1, 6 * wide / 10), LIMIT_32).is_err());
        assert!(check((wide / 2, 1), LIMIT_32).is_ok());
    }

    /// The weights of INTER_LANCZOS4 as `f32` bits: phase 0, 4 and 5 steps of 2^-22 on both sides of
    /// a pixel (OpenCV has a special case below 1e-6), and others. `sin` and `cos` are those of std
    /// or of libm by feature: the weights must not depend on it.
    #[test]
    fn lanczos4_weights_match_opencv() {
        // imgproc_geom.py: resize_lanczos4.weights
        #[rustfmt::skip]
        #[allow(clippy::excessive_precision)]
        let expected: [(f32, [u32; 8]); 10] = [
            (0.0, [0x8c255583, 0x0d0385bd, 0x8dba0033, 0x3f800000, 0x0dba0033, 0x8d0385bd, 0x0c255583, 0x00000000]),
            (9.5367431640625e-07, [0x8c255574, 0x0d0385b5, 0x8dba0025, 0x3f800000, 0x0dba0041, 0x8d0385c5, 0x0c255592, 0x81ce9854]),
            (1.1920928955078125e-06, [0xb4000b75, 0x34cbb7d4, 0xb5900ce7, 0x3f800000, 0x35900d02, 0xb4cbb7f4, 0x34000b93, 0xa9c80007]),
            (0.125, [0xbc2501ab, 0x3d0bf2d4, 0xbdc1ecb2, 0x3f78f7f5, 0x3e038acc, 0xbd33c192, 0x3c6d8c67, 0xba84a524]),
            (0.25, [0xbc76a5c9, 0x3d631e7a, 0xbe1bf58e, 0x3f64b51d, 0x3e90bbf3, 0xbdbbb88a, 0x3d00e454, 0xbb821bf1]),
            (0.33333325386047363, [0xbc812555, 0x3d7e950d, 0xbe2ec16d, 0x3f50e8a5, 0x3ec9ca51, 0xbdf97d93, 0x3d2ec16b, 0xbbdcfe8a]),
            (0.5, [0xbc4eeeb1, 0x3d74cb30, 0xbe29fee1, 0x3f1e6ec0, 0x3f1e6ec0, 0xbe29fee1, 0x3d74cb30, 0xbc4eeeb1]),
            (0.75, [0xbb821bf1, 0x3d00e454, 0xbdbbb88a, 0x3e90bbf3, 0x3f64b51d, 0xbe1bf58e, 0x3d631e7a, 0xbc76a5c9]),
            (0.9999988079071045, [0xa9c80007, 0x34000b93, 0xb4cbb7f4, 0x35900d02, 0x3f800000, 0xb5900ce7, 0x34cbb7d4, 0xb4000b75]),
            (0.9999990463256836, [0x81ce9854, 0x0c255592, 0x8d0385c5, 0x0dba0041, 0x3f800000, 0x8dba0025, 0x0d0385b5, 0x8c255574]),
        ];
        for (x, bits) in expected {
            // The script cannot tell a weight of -0.0 from 0.0; `+ 0.0` makes it 0.0 here too.
            let got = lanczos4_weights(x).map(|w| (w + 0.0).to_bits());
            assert_eq!(got, bits, "phase {x}");
        }
    }

    /// The same for the tables of INTER_AREA, which grow with the source.
    #[test]
    fn resize_area_tables_past_isize_max_on_32_bit_are_rejected() {
        let check = check_area_table_bytes;
        let wide = 100_000_000;
        // Two cells per source column or row.
        assert!(check((wide, 1), (10, 1), 1, 1, LIMIT_32).is_err());
        assert!(check((1, wide), (1, 10), 1, 1, LIMIT_32).is_err());
        // One `usize` per output row and one, the work rows, and a product past `usize`.
        assert!(check((1, 1), (1, 6 * wide), 1, 1, LIMIT_32).is_err());
        assert!(check((1, 1), (wide, 1), 4, 8, LIMIT_32).is_err());
        assert!(check((usize::MAX, 1), (1, 1), 1, 1, usize::MAX).is_err());
        assert!(check((1, 1), (1, usize::MAX), 1, 1, usize::MAX).is_err());
        assert!(check((1, 1), (usize::MAX, 1), 2, 1, usize::MAX).is_err());
        // Ordinary sizes pass, and the same wide source passes with a 64-bit limit.
        assert!(check((8192, 8192), (4097, 4097), 4, 8, LIMIT_32).is_ok());
        assert!(check((wide, 1), (10, 1), 1, 1, isize::MAX as usize).is_ok());
        // Integer scales: 4 rows of offsets of a window.
        assert!(check_area_ofs_bytes(6 * wide, LIMIT_32).is_err());
        assert!(check_area_ofs_bytes(usize::MAX, usize::MAX).is_err());
        assert!(check_area_ofs_bytes(8192, LIMIT_32).is_ok());
    }

    /// The message names the sizes: the output and its channels, or the window of INTER_AREA.
    #[test]
    fn resize_buffer_errors_name_the_sizes() {
        let message = |r: crate::core::error::Result<()>| r.unwrap_err().to_string();
        let wide = 300_000_000;
        let output = "resize: a 300000000x2 output with 3 channels needs a buffer larger than \
                      2147483647 bytes";
        for got in [
            message(check_buffer_bytes(wide, 2, 3, 1, true, LIMIT_32)),
            message(check_area_table_bytes((9, 9), (wide, 2), 3, 1, LIMIT_32)),
            message(check_taps_bytes((wide, 2), 3, 1, 4, LIMIT_32)),
        ] {
            assert!(got.ends_with(output), "{got}");
        }
        let got = message(check_area_ofs_bytes(wide, LIMIT_32));
        let window = "resize: an INTER_AREA window 300000000 pixels wide needs a buffer larger \
                      than 2147483647 bytes";
        assert!(got.ends_with(window), "{got}");
    }
}
