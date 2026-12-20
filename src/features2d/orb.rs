/*
 *  orb.rs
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

use super::bit_pattern_31::BIT_PATTERN_31;
use super::fast::{FastFeatureDetector, FastType};
use super::keypoint::KeyPoint;
use crate::core::error::{PureCvError, Result};
use crate::core::types::{BorderTypes, Size, Size2i};
use crate::core::utils::border_interpolate;
use crate::core::Matrix;
use crate::imgproc::gaussian_blur;
use num_traits::{FromPrimitive, ToPrimitive};

#[cfg(feature = "parallel")]
use rayon::prelude::*;

#[cfg(feature = "simd")]
use pulp::Arch;

// Counts calls to `build_orb_pyramid` in tests, so the golden and behaviour tests can assert
// `detect_and_compute` builds the scale pyramid exactly once instead of once per `detect`/
// `compute` call. Thread-local so parallel test threads don't interfere with each other;
// `build_orb_pyramid` always runs on the caller's thread.
#[cfg(test)]
thread_local! {
    pub(crate) static PYRAMID_BUILDS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The type of keypoint scoring for ORB.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScoreType {
    /// Use Harris corner score (OpenCV default).
    Harris,
    /// Use FAST corner score (faster, but slightly less robust).
    Fast,
}

/// Oriented FAST and Rotated BRIEF (ORB) keypoint detector and descriptor extractor.
///
/// Ref: https://docs.opencv.org/4.10.0/db/d95/classcv_1_1ORB.html
///
/// Not every OpenCV `ORB::create` parameter is implemented. Unsupported values are rejected
/// with [`PureCvError::InvalidInput`] by `detect`, `compute` and `detect_and_compute`, rather
/// than being silently ignored or producing wrong or undefined results:
///
/// | Parameter        | Status                                                                                                        |
/// |------------------|----------------------------------------------------------------------------------------------------------------|
/// | `nfeatures`      | Honoured.                                                                                                       |
/// | `scale_factor`   | Honoured.                                                                                                       |
/// | `nlevels`        | Honoured.                                                                                                       |
/// | `edge_threshold` | Honoured.                                                                                                       |
/// | `first_level`    | Only `0` is supported.                                                                                          |
/// | `wta_k`          | Only `2` is supported. Applies only to descriptor extraction (`compute`/`detect_and_compute`); `detect` does not use it, matching OpenCV. |
/// | `score_type`     | Honoured.                                                                                                       |
/// | `patch_size`     | Must be at least `2` for detection (orientation); descriptor extraction additionally requires exactly `31`.    |
/// | `fast_threshold` | Honoured.                                                                                                       |
#[derive(Debug, Clone)]
pub struct Orb {
    nfeatures: usize,
    scale_factor: f32,
    nlevels: usize,
    edge_threshold: i32,
    first_level: usize,
    wta_k: usize,
    score_type: ScoreType,
    patch_size: usize,
    fast_threshold: u8,
}

impl Default for Orb {
    /// Creates an ORB instance with default OpenCV parameters.
    fn default() -> Self {
        Self {
            nfeatures: 500,
            scale_factor: 1.2,
            nlevels: 8,
            edge_threshold: 31,
            first_level: 0,
            wta_k: 2,
            score_type: ScoreType::Harris,
            patch_size: 31,
            fast_threshold: 20,
        }
    }
}

/// Raises `base` to the `n`-th power by repeated multiplication rather than `f64::powi`.
///
/// `f64::powi` uses exponentiation-by-squaring, whose multiplication order (and therefore
/// last-bit rounding) is not guaranteed to match across platforms. Repeated multiplication in a
/// fixed order is. Used by [`level_scale`] and `Orb::get_features_per_level`.
fn pow_f64(base: f64, n: i32) -> f64 {
    let mut result = 1.0f64;
    for _ in 0..n {
        result *= base;
    }
    result
}

/// Computes the ORB pyramid scale factor for a given level.
///
/// Matches OpenCV's `getScale`, which computes `(float)pow((double)scale_factor, level)`.
/// Repeated `f64` multiplication (rather than `f64::powi`) is used so the result is identical
/// across platforms, then rounded once to `f32`.
pub(crate) fn level_scale(scale_factor: f32, level: i32) -> f32 {
    pow_f64(scale_factor as f64, level) as f32
}

/// Smooths a pyramid level before steered BRIEF sampling.
///
/// Matches OpenCV's ORB, which blurs each level it samples descriptors from with a 7x7 kernel,
/// sigma 2, `BORDER_REFLECT_101` (ref:
/// [`orb.cpp` L1224-L1231](https://github.com/opencv/opencv/blob/4.10.0/modules/features2d/src/orb.cpp#L1224-L1231)),
/// before computing descriptors. Only [`Orb::compute_in_pyramid`] calls this; keypoint detection
/// (FAST, Harris, orientation) always uses the unblurred pyramid.
fn blur_for_descriptors(level: &Matrix<u8>) -> Result<Matrix<u8>> {
    gaussian_blur(level, Size2i::new(7, 7), 2.0, 2.0, BorderTypes::Reflect101)
}

impl Orb {
    /// Creates a new ORB instance with customizable parameters.
    ///
    /// * `nfeatures` - The maximum number of features to retain.
    /// * `scale_factor` - Pyramid decimation ratio, greater than 1.
    /// * `nlevels` - The number of pyramid levels.
    /// * `edge_threshold` - This is size of the border where the features are not detected.
    /// * `first_level` - The level of pyramid to put source image to. Only `0` is supported;
    ///   any other value makes `detect`, `compute` and `detect_and_compute` return
    ///   [`PureCvError::InvalidInput`].
    /// * `wta_k` - The number of points that produce each element of the oriented BRIEF
    ///   descriptor. Only `2` is supported: `compute` and `detect_and_compute` return
    ///   [`PureCvError::InvalidInput`] for any other value, while `detect` does not use this
    ///   parameter and accepts any value, matching OpenCV.
    /// * `score_type` - The algorithm used to rank the features.
    /// * `patch_size` - Size of the patch used by the oriented BRIEF descriptor. Must be at
    ///   least `2`; descriptor extraction additionally requires exactly `31`, the size the
    ///   compiled sampling pattern is generated for. Other values make the corresponding
    ///   methods return [`PureCvError::InvalidInput`].
    /// * `fast_threshold` - The FAST threshold.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        nfeatures: usize,
        scale_factor: f32,
        nlevels: usize,
        edge_threshold: i32,
        first_level: usize,
        wta_k: usize,
        score_type: ScoreType,
        patch_size: usize,
        fast_threshold: u8,
    ) -> Self {
        Self {
            nfeatures,
            scale_factor,
            nlevels,
            edge_threshold,
            first_level,
            wta_k,
            score_type,
            patch_size,
            fast_threshold,
        }
    }

    /// Gets the maximum number of features to retain.
    pub fn nfeatures(&self) -> usize {
        self.nfeatures
    }

    /// Sets the maximum number of features to retain.
    pub fn set_nfeatures(&mut self, nfeatures: usize) {
        self.nfeatures = nfeatures;
    }

    /// Gets the pyramid decimation ratio.
    pub fn scale_factor(&self) -> f32 {
        self.scale_factor
    }

    /// Sets the pyramid decimation ratio.
    pub fn set_scale_factor(&mut self, scale_factor: f32) {
        self.scale_factor = scale_factor;
    }

    /// Gets the number of pyramid levels.
    pub fn nlevels(&self) -> usize {
        self.nlevels
    }

    /// Sets the number of pyramid levels.
    pub fn set_nlevels(&mut self, nlevels: usize) {
        self.nlevels = nlevels;
    }

    /// Gets the edge threshold.
    pub fn edge_threshold(&self) -> i32 {
        self.edge_threshold
    }

    /// Sets the edge threshold.
    pub fn set_edge_threshold(&mut self, edge_threshold: i32) {
        self.edge_threshold = edge_threshold;
    }

    /// Gets the first level of the pyramid.
    pub fn first_level(&self) -> usize {
        self.first_level
    }

    /// Sets the first level of the pyramid.
    ///
    /// Only `0` (the default) is supported; any other value makes `detect`, `compute` and
    /// `detect_and_compute` return [`PureCvError::InvalidInput`].
    pub fn set_first_level(&mut self, first_level: usize) {
        self.first_level = first_level;
    }

    /// Gets WTA_K parameter.
    pub fn wta_k(&self) -> usize {
        self.wta_k
    }

    /// Sets WTA_K parameter.
    ///
    /// Only `2` (the default) is supported for descriptor extraction: `compute` and
    /// `detect_and_compute` return [`PureCvError::InvalidInput`] for any other value.
    /// `detect` does not use this parameter and accepts any value, matching OpenCV.
    pub fn set_wta_k(&mut self, wta_k: usize) {
        self.wta_k = wta_k;
    }

    /// Gets the scoring type used.
    pub fn score_type(&self) -> ScoreType {
        self.score_type
    }

    /// Sets the scoring type used.
    pub fn set_score_type(&mut self, score_type: ScoreType) {
        self.score_type = score_type;
    }

    /// Gets the patch size.
    pub fn patch_size(&self) -> usize {
        self.patch_size
    }

    /// Sets the patch size.
    ///
    /// Must be at least `2` for detection (orientation); descriptor extraction additionally
    /// requires exactly `31` (the default), the size the compiled sampling pattern is
    /// generated for. Other values make the corresponding methods return
    /// [`PureCvError::InvalidInput`].
    pub fn set_patch_size(&mut self, patch_size: usize) {
        self.patch_size = patch_size;
    }

    /// Gets the FAST threshold.
    pub fn fast_threshold(&self) -> u8 {
        self.fast_threshold
    }

    /// Sets the FAST threshold.
    pub fn set_fast_threshold(&mut self, fast_threshold: u8) {
        self.fast_threshold = fast_threshold;
    }

    /// Distributes desired keypoints geometrically across scale pyramid levels.
    fn get_features_per_level(&self) -> Vec<usize> {
        let mut nfeatures_per_level = vec![0; self.nlevels];
        let mut sum_features = 0;
        let factor = 1.0 / self.scale_factor;
        let ndesired_first = self.nfeatures as f64 * (1.0 - factor as f64)
            / (1.0 - pow_f64(factor as f64, self.nlevels as i32));
        let mut ndesired = ndesired_first;
        for item in nfeatures_per_level.iter_mut().take(self.nlevels - 1) {
            *item = ndesired.round() as usize;
            sum_features += *item;
            ndesired *= factor as f64;
        }
        nfeatures_per_level[self.nlevels - 1] =
            (self.nfeatures as isize - sum_features as isize).max(0) as usize;
        nfeatures_per_level
    }

    /// Validates the parameters used by keypoint detection.
    ///
    /// `first_level` must be `0` and `patch_size` must be at least `2`; every other parameter
    /// is honoured for any value. See the [`Orb`] struct docs for the full parameter table.
    fn check_detect_params(&self) -> Result<()> {
        if self.first_level != 0 {
            return Err(PureCvError::InvalidInput(format!(
                "ORB first_level = {} is not supported: only first_level = 0 is implemented",
                self.first_level
            )));
        }
        if self.patch_size < 2 {
            return Err(PureCvError::InvalidInput(format!(
                "ORB patch_size = {} is not supported: patch_size must be at least 2",
                self.patch_size
            )));
        }
        Ok(())
    }

    /// Validates the parameters used by descriptor extraction, in addition to
    /// [`Orb::check_detect_params`].
    ///
    /// `wta_k` must be `2` and `patch_size` must be exactly `31`. See the [`Orb`] struct docs
    /// for the full parameter table.
    fn check_descriptor_params(&self) -> Result<()> {
        self.check_detect_params()?;
        if self.wta_k != 2 {
            return Err(PureCvError::InvalidInput(format!(
                "ORB wta_k = {} is not supported: only WTA_K = 2 is implemented (OpenCV also accepts 3 and 4)",
                self.wta_k
            )));
        }
        if self.patch_size != 31 {
            return Err(PureCvError::InvalidInput(format!(
                "ORB patch_size = {} is not supported for descriptors: only patch_size = 31 is implemented",
                self.patch_size
            )));
        }
        Ok(())
    }

    /// Detects keypoints in an image.
    ///
    /// * `image` - Grayscale input image (matrix).
    ///
    /// # Errors
    ///
    /// Returns [`PureCvError::InvalidInput`] if `image` is not single-channel, if
    /// `first_level` is not `0`, or if `patch_size` is less than `2`.
    pub fn detect(&self, image: &Matrix<u8>) -> Result<Vec<KeyPoint>> {
        if image.channels != 1 {
            return Err(PureCvError::InvalidInput(
                "ORB keypoint detection requires a single-channel grayscale image".to_string(),
            ));
        }
        self.check_detect_params()?;

        let pyramid = build_orb_pyramid(image, self.nlevels, self.scale_factor)?;
        self.detect_in_pyramid(&pyramid)
    }

    /// Detects keypoints from an already-built scale pyramid.
    ///
    /// Callers are responsible for validating the image and parameters (see
    /// [`Orb::check_detect_params`]) and for building `pyramid` with [`build_orb_pyramid`]
    /// beforehand; this does not repeat that validation.
    fn detect_in_pyramid(&self, pyramid: &[Matrix<u8>]) -> Result<Vec<KeyPoint>> {
        let nfeatures_per_level = self.get_features_per_level();
        let u_max = precompute_umax(self.patch_size / 2);

        let mut all_keypoints = Vec::new();

        for level in 0..self.nlevels {
            let fast_detector =
                FastFeatureDetector::new(self.fast_threshold, true, FastType::Type9_16);

            let mut level_kpts = fast_detector.detect(&pyramid[level])?;

            // Filter boundary keypoints
            let border = self.edge_threshold as f32;
            let cols = pyramid[level].cols as f32;
            let rows = pyramid[level].rows as f32;
            level_kpts.retain(|kp| {
                kp.pt.x >= border
                    && kp.pt.x < cols - border
                    && kp.pt.y >= border
                    && kp.pt.y < rows - border
            });

            // Harris corner response scoring if requested
            if self.score_type == ScoreType::Harris {
                for kp in level_kpts.iter_mut() {
                    let rx = kp.pt.x.round() as usize;
                    let ry = kp.pt.y.round() as usize;
                    debug_assert!(
                        rx < pyramid[level].cols && ry < pyramid[level].rows,
                        "FAST keypoint ({rx}, {ry}) is outside pyramid level {level} ({}x{})",
                        pyramid[level].cols,
                        pyramid[level].rows
                    );
                    kp.response = harris_at(&pyramid[level], rx, ry);
                }
            }

            // Sort level keypoints descending by response
            level_kpts.sort_by(|a, b| {
                b.response
                    .partial_cmp(&a.response)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });

            // Retain the best target features for this level
            if level_kpts.len() > nfeatures_per_level[level] {
                level_kpts.truncate(nfeatures_per_level[level]);
            }

            // Assign intensity centroid orientation and scale up coordinates
            let scale = level_scale(self.scale_factor, level as i32);
            for kp in level_kpts.iter_mut() {
                let angle = compute_orientation(
                    &pyramid[level],
                    kp.pt.x.round() as usize,
                    kp.pt.y.round() as usize,
                    self.patch_size,
                    &u_max,
                )?;
                kp.angle = angle;
                kp.pt.x *= scale;
                kp.pt.y *= scale;
                kp.octave = level as i32;
            }

            all_keypoints.extend(level_kpts);
        }

        // Sort overall keypoints descending by response and keep best self.nfeatures
        all_keypoints.sort_by(|a, b| {
            b.response
                .partial_cmp(&a.response)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        if all_keypoints.len() > self.nfeatures {
            all_keypoints.truncate(self.nfeatures);
        }

        Ok(all_keypoints)
    }

    /// Computes keypoint descriptors.
    ///
    /// * `image` - Grayscale input image (matrix).
    /// * `keypoints` - Detected keypoints for which to compute descriptors.
    ///
    /// # Errors
    ///
    /// Returns [`PureCvError::InvalidInput`] if `image` is not single-channel, if
    /// `first_level` is not `0`, if `wta_k` is not `2`, or if `patch_size` is not `31`.
    pub fn compute(&self, image: &Matrix<u8>, keypoints: &[KeyPoint]) -> Result<Matrix<u8>> {
        if image.channels != 1 {
            return Err(PureCvError::InvalidInput(
                "ORB descriptor extraction requires a single-channel grayscale image".to_string(),
            ));
        }
        self.check_descriptor_params()?;

        let pyramid = build_orb_pyramid(image, self.nlevels, self.scale_factor)?;
        self.compute_in_pyramid(&pyramid, keypoints)
    }

    /// Computes keypoint descriptors from an already-built scale pyramid.
    ///
    /// Callers are responsible for validating the image and parameters (see
    /// [`Orb::check_descriptor_params`]) and for building `pyramid` with [`build_orb_pyramid`]
    /// beforehand; this does not repeat that validation.
    ///
    /// Like OpenCV, this blurs each pyramid level a keypoint refers to (7x7, sigma 2,
    /// `BORDER_REFLECT_101`, see [`blur_for_descriptors`]) before sampling steered BRIEF from it;
    /// the unblurred `pyramid` passed in is only used to pick which levels need blurring.
    fn compute_in_pyramid(
        &self,
        pyramid: &[Matrix<u8>],
        keypoints: &[KeyPoint],
    ) -> Result<Matrix<u8>> {
        // Validate every keypoint's octave up front, before blurring any level.
        for kp in keypoints {
            let level = kp.octave;
            if level < 0 || level as usize >= self.nlevels {
                return Err(PureCvError::InvalidInput(format!(
                    "Keypoint octave {level} is larger than ORB nlevels {}",
                    self.nlevels
                )));
            }
        }

        // Blur only the levels at least one keypoint refers to, once per level. Detection
        // (FAST/Harris/orientation) runs on the unblurred `pyramid` and never sees this.
        let mut blurred_levels: Vec<Option<Matrix<u8>>> = vec![None; pyramid.len()];
        for kp in keypoints {
            let level = kp.octave as usize;
            if blurred_levels[level].is_none() {
                blurred_levels[level] = Some(blur_for_descriptors(&pyramid[level])?);
            }
        }

        let mut descriptors = Matrix::<u8>::new(keypoints.len(), 32, 1);

        #[cfg(feature = "parallel")]
        {
            descriptors
                .data
                .par_chunks_exact_mut(32)
                .enumerate()
                .try_for_each(|(i, row_desc)| -> Result<()> {
                    let kp = &keypoints[i];
                    let level = kp.octave;
                    let scale = level_scale(self.scale_factor, level);
                    let mut level_kp = kp.clone();
                    level_kp.pt.x /= scale;
                    level_kp.pt.y /= scale;

                    let level_image = blurred_levels[level as usize].as_ref().ok_or_else(|| {
                        PureCvError::InvalidInput(format!(
                            "ORB pyramid level {level} was not blurred before descriptor extraction"
                        ))
                    })?;
                    let desc_bytes = compute_orb_descriptor(
                        level_image,
                        &level_kp,
                        self.patch_size,
                        &BIT_PATTERN_31,
                    )?;
                    row_desc.copy_from_slice(&desc_bytes);
                    Ok(())
                })?;
        }

        #[cfg(not(feature = "parallel"))]
        {
            descriptors
                .data
                .chunks_exact_mut(32)
                .enumerate()
                .try_for_each(|(i, row_desc)| -> Result<()> {
                    let kp = &keypoints[i];
                    let level = kp.octave;
                    let scale = level_scale(self.scale_factor, level);
                    let mut level_kp = kp.clone();
                    level_kp.pt.x /= scale;
                    level_kp.pt.y /= scale;

                    let level_image = blurred_levels[level as usize].as_ref().ok_or_else(|| {
                        PureCvError::InvalidInput(format!(
                            "ORB pyramid level {level} was not blurred before descriptor extraction"
                        ))
                    })?;
                    let desc_bytes = compute_orb_descriptor(
                        level_image,
                        &level_kp,
                        self.patch_size,
                        &BIT_PATTERN_31,
                    )?;
                    row_desc.copy_from_slice(&desc_bytes);
                    Ok(())
                })?;
        }

        Ok(descriptors)
    }

    /// Detects keypoints and computes their descriptors in one pass.
    ///
    /// * `image` - Grayscale input image (matrix).
    ///
    /// # Errors
    ///
    /// Returns [`PureCvError::InvalidInput`] under the same conditions as [`Orb::compute`]
    /// (descriptor extraction has the stricter parameter requirements of the two).
    pub fn detect_and_compute(&self, image: &Matrix<u8>) -> Result<(Vec<KeyPoint>, Matrix<u8>)> {
        if image.channels != 1 {
            return Err(PureCvError::InvalidInput(
                "ORB keypoint detection requires a single-channel grayscale image".to_string(),
            ));
        }
        self.check_descriptor_params()?;

        let pyramid = build_orb_pyramid(image, self.nlevels, self.scale_factor)?;
        let keypoints = self.detect_in_pyramid(&pyramid)?;
        let descriptors = self.compute_in_pyramid(&pyramid, &keypoints)?;
        Ok((keypoints, descriptors))
    }
}

/// Constructs a scale pyramid of grayscale images for ORB keypoint detection.
///
/// * `image` - Grayscale input image.
/// * `nlevels` - The number of pyramid levels.
/// * `scale_factor` - Pyramid decimation ratio, greater than 1.
pub fn build_orb_pyramid(
    image: &Matrix<u8>,
    nlevels: usize,
    scale_factor: f32,
) -> Result<Vec<Matrix<u8>>> {
    #[cfg(test)]
    PYRAMID_BUILDS.with(|c| c.set(c.get() + 1));

    if image.channels != 1 {
        return Err(PureCvError::InvalidInput(
            "ORB pyramid construction requires a single-channel grayscale image".to_string(),
        ));
    }
    if nlevels == 0 {
        return Err(PureCvError::InvalidInput(
            "nlevels must be greater than 0".to_string(),
        ));
    }
    if scale_factor <= 1.0 {
        return Err(PureCvError::InvalidInput(
            "scale_factor must be greater than 1.0".to_string(),
        ));
    }

    let mut pyramid = Vec::with_capacity(nlevels);
    pyramid.push(image.clone());

    for level in 1..nlevels {
        let scale = level_scale(scale_factor, level as i32);
        let inv_scale = 1.0 / scale;

        let cols_level = (image.cols as f32 * inv_scale).round() as usize;
        let rows_level = (image.rows as f32 * inv_scale).round() as usize;

        if cols_level == 0 || rows_level == 0 {
            return Err(PureCvError::InvalidInput(format!(
                "Image dimension has shrunk to 0 at pyramid level {level}. nlevels={nlevels} is too large for image size {}x{}",
                image.cols, image.rows
            )));
        }

        let prev = &pyramid[level - 1];
        let next = resize_bilinear_legacy(prev, Size::new(cols_level, rows_level))?;
        pyramid.push(next);
    }

    Ok(pyramid)
}

/// Bilinear resize with the arithmetic `imgproc::resize` had before #236: pixel-centre
/// sampling with both neighbours clamped to the image, an `f64` blend, then `f64::round`.
///
/// ORB's pyramid keeps it until #193, which ports OpenCV's ORB pyramid: OpenCV builds the levels
/// with `INTER_LINEAR_EXACT`, not with the `INTER_LINEAR` fixed-point path `imgproc::resize`
/// now follows. This helper goes away with #193.
pub(super) fn resize_bilinear_legacy<T>(src: &Matrix<T>, dst_size: Size<usize>) -> Result<Matrix<T>>
where
    T: Default + Clone + Copy + Send + Sync + ToPrimitive + FromPrimitive + 'static,
{
    if dst_size.width == 0 || dst_size.height == 0 {
        return Err(PureCvError::InvalidInput(
            "Destination size must be greater than 0".to_string(),
        ));
    }

    let mut dst = Matrix::<T>::new(dst_size.height, dst_size.width, src.channels);
    let scale_x = src.cols as f64 / dst_size.width as f64;
    let scale_y = src.rows as f64 / dst_size.height as f64;
    let channels = src.channels;
    let src_cols = src.cols;
    let src_rows = src.rows;
    let src_data = &src.data;

    let fill_row = |y: usize, row_dst: &mut [T]| {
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
                let val00 = src_data[y0 * src_cols * channels + x0 * channels + c]
                    .to_f64()
                    .unwrap_or(0.0);
                let val10 = src_data[y0 * src_cols * channels + x1 * channels + c]
                    .to_f64()
                    .unwrap_or(0.0);
                let val01 = src_data[y1 * src_cols * channels + x0 * channels + c]
                    .to_f64()
                    .unwrap_or(0.0);
                let val11 = src_data[y1 * src_cols * channels + x1 * channels + c]
                    .to_f64()
                    .unwrap_or(0.0);

                let interpolated = (1.0 - dx) * (1.0 - dy) * val00
                    + dx * (1.0 - dy) * val10
                    + (1.0 - dx) * dy * val01
                    + dx * dy * val11;

                row_dst[x * channels + c] =
                    T::from_f64(interpolated.round()).unwrap_or_else(T::default);
            }
        }
    };

    #[cfg(feature = "parallel")]
    dst.data
        .par_chunks_exact_mut(dst_size.width * channels)
        .enumerate()
        .for_each(|(y, row_dst)| fill_row(y, row_dst));

    #[cfg(not(feature = "parallel"))]
    dst.data
        .chunks_exact_mut(dst_size.width * channels)
        .enumerate()
        .for_each(|(y, row_dst)| fill_row(y, row_dst));

    Ok(dst)
}

/// Computes the Harris corner response at a single pixel.
///
/// The response of a 3x3 block with `k = 0.04` at row `y`, column `x`, from unscaled integer
/// Sobel derivatives whose products are averaged (`1 / 9`). It is not `corner_harris`, which
/// scales the derivatives and sums the block as OpenCV's `cornerHarris` does, nor OpenCV's
/// ORB, which has its own `HarrisResponses` (a 7x7 block). ORB scores only a few hundred
/// FAST keypoints per level, so evaluating the response at just those points (rather than
/// running the box-filtered Sobel over every pixel of the level) avoids most of the work.
///
/// Ref: https://github.com/opencv/opencv/blob/4.10.0/modules/features2d/src/orb.cpp#L130-L177
///
/// # Preconditions
///
/// `img.channels == 1`, `x < img.cols`, `y < img.rows`.
pub(crate) fn harris_at(img: &Matrix<u8>, x: usize, y: usize) -> f32 {
    let rows = img.rows as i32;
    let cols = img.cols as i32;
    let cx = x as i32;
    let cy = y as i32;
    let data = &img.data;

    // Reflect-101 sample of the (already border-extended) source image.
    let pixel =
        |yy: i32, xx: i32| -> i64 { data[yy as usize * cols as usize + xx as usize] as i64 };

    let mut sxx: i64 = 0;
    let mut sxy: i64 = 0;
    let mut syy: i64 = 0;

    // 3x3 box average of the Sobel derivative products, with a Reflect101 border.
    for dy in -1..=1i32 {
        for dx in -1..=1i32 {
            let by = border_interpolate(cy + dy, rows, BorderTypes::Reflect101);
            let bx = border_interpolate(cx + dx, cols, BorderTypes::Reflect101);

            // 3x3 integer Sobel at (by, bx), with its own Reflect101 border handling.
            let ym = border_interpolate(by - 1, rows, BorderTypes::Reflect101);
            let yp = border_interpolate(by + 1, rows, BorderTypes::Reflect101);
            let xm = border_interpolate(bx - 1, cols, BorderTypes::Reflect101);
            let xp = border_interpolate(bx + 1, cols, BorderTypes::Reflect101);

            let gx = (pixel(ym, xp) - pixel(ym, xm))
                + 2 * (pixel(by, xp) - pixel(by, xm))
                + (pixel(yp, xp) - pixel(yp, xm));
            let gy = (pixel(yp, xm) - pixel(ym, xm))
                + 2 * (pixel(yp, bx) - pixel(ym, bx))
                + (pixel(yp, xp) - pixel(ym, xp));

            sxx += gx * gx;
            sxy += gx * gy;
            syy += gy * gy;
        }
    }

    let a = (sxx as f64 * (1.0 / 9.0)) as f32;
    let b = (sxy as f64 * (1.0 / 9.0)) as f32;
    let c = (syy as f64 * (1.0 / 9.0)) as f32;
    let k = 0.04f64 as f32;
    let det = a * c - b * b;
    let tr = a + c;
    det - k * tr * tr
}

/// Precomputes the row end coordinates for a circular patch of a given half size.
///
/// Ref: https://github.com/opencv/opencv/blob/4.10.0/modules/features2d/src/orb.cpp#L862
pub fn precompute_umax(half_patch_size: usize) -> Vec<i32> {
    let mut umax = vec![0; half_patch_size + 2];
    let vmax = ((half_patch_size as f64) * 2.0_f64.sqrt() / 2.0 + 1.0).floor() as usize;
    let vmin = ((half_patch_size as f64) * 2.0_f64.sqrt() / 2.0).ceil() as usize;

    for (v, val) in umax.iter_mut().enumerate().take(vmax + 1) {
        *val = ((half_patch_size * half_patch_size - v * v) as f64)
            .sqrt()
            .round() as i32;
    }

    let mut v0 = 0;
    for v in (vmin..=half_patch_size).rev() {
        while umax[v0] == umax[v0 + 1] {
            v0 += 1;
        }
        umax[v] = v0 as i32;
        v0 += 1;
    }

    umax
}

/// Computes the orientation (in degrees) of a keypoint's neighborhood using the Intensity Centroid method.
///
/// Ref: https://github.com/opencv/opencv/blob/4.10.0/modules/features2d/src/orb.cpp#L181
pub fn compute_orientation(
    image: &Matrix<u8>,
    x: usize,
    y: usize,
    patch_size: usize,
    u_max: &[i32],
) -> Result<f32> {
    if image.channels != 1 {
        return Err(PureCvError::InvalidInput(
            "Intensity Centroid requires a single-channel grayscale image".to_string(),
        ));
    }

    let half_k = (patch_size / 2) as i32;
    let rows = image.rows as i32;
    let cols = image.cols as i32;

    let cx = x as i32;
    let cy = y as i32;

    if cx - half_k < 0 || cx + half_k >= cols || cy - half_k < 0 || cy + half_k >= rows {
        return Err(PureCvError::InvalidInput(format!(
            "Keypoint coordinate ({x}, {y}) circular patch of size {patch_size} is out of image boundaries"
        )));
    }

    let mut m_10 = 0i64;
    let mut m_01 = 0i64;

    let data = &image.data;
    let center_offset = (cy * cols + cx) as usize;

    #[cfg(feature = "simd")]
    {
        let arch = Arch::new();
        arch.dispatch(|| {
            let mut local_m_10 = 0i64;
            let mut local_m_01 = 0i64;

            // Center row (v = 0)
            let center_start = (center_offset as i32 - half_k) as usize;
            let center_len = (2 * half_k + 1) as usize;
            let center_slice = &data[center_start..center_start + center_len];
            for (i, &val) in center_slice.iter().enumerate() {
                let u = i as i32 - half_k;
                local_m_10 += u as i64 * val as i64;
            }

            // Go line by line in the circular patch (v >= 1)
            for v in 1..=half_k {
                let mut v_sum = 0i64;
                let d = u_max[v as usize];

                let row_plus_start = (center_offset as i32 - d + v * cols) as usize;
                let row_minus_start = (center_offset as i32 - d - v * cols) as usize;
                let len = (2 * d + 1) as usize;

                let slice_plus = &data[row_plus_start..row_plus_start + len];
                let slice_minus = &data[row_minus_start..row_minus_start + len];

                for (i, (&val_plus, &val_minus)) in
                    slice_plus.iter().zip(slice_minus.iter()).enumerate()
                {
                    let u = i as i32 - d;
                    let vp = val_plus as i64;
                    let vm = val_minus as i64;

                    v_sum += vp - vm;
                    local_m_10 += u as i64 * (vp + vm);
                }
                local_m_01 += v as i64 * v_sum;
            }

            m_10 = local_m_10;
            m_01 = local_m_01;
        });
    }

    #[cfg(not(feature = "simd"))]
    {
        // Center row (v = 0)
        for u in -half_k..=half_k {
            let val = data[(center_offset as i32 + u) as usize] as i64;
            m_10 += u as i64 * val;
        }

        // Go line by line in the circular patch (v >= 1)
        for v in 1..=half_k {
            let mut v_sum = 0i64;
            let d = u_max[v as usize];
            for u in -d..=d {
                let offset_plus = (center_offset as i32 + u + v * cols) as usize;
                let offset_minus = (center_offset as i32 + u - v * cols) as usize;
                let val_plus = data[offset_plus] as i64;
                let val_minus = data[offset_minus] as i64;

                v_sum += val_plus - val_minus;
                m_10 += u as i64 * (val_plus + val_minus);
            }
            m_01 += v as i64 * v_sum;
        }
    }

    // f64 atan2/to_degrees, rounded to f32 once, keeps this platform-independent: f32::atan2
    // itself can differ in the last bit between platforms.
    let mut angle_deg = (m_01 as f64).atan2(m_10 as f64).to_degrees();
    if angle_deg < 0.0 {
        angle_deg += 360.0;
    }
    let mut angle = angle_deg as f32;
    if angle >= 360.0 {
        angle -= 360.0;
    }

    Ok(angle)
}

/// Computes the 32-byte steered BRIEF descriptor for a keypoint on a specific image.
///
/// Ref: https://github.com/opencv/opencv/blob/4.10.0/modules/features2d/src/orb.cpp#L220
///
/// `image` is sampled as given; it is not blurred by this function. `Orb::compute` blurs each
/// pyramid level it samples (7x7, sigma 2, `BORDER_REFLECT_101`) before calling this, matching
/// OpenCV. Callers of this function directly who want OpenCV-parity descriptors must pass an
/// already-blurred `image` (see [`gaussian_blur`](crate::imgproc::gaussian_blur) with those
/// parameters).
///
/// * `patch_size` - Must be exactly `31`; the compiled sampling `pattern` (e.g.
///   [`BIT_PATTERN_31`]) is generated for a 31x31 patch.
/// * `pattern` - The BRIEF sampling pattern: 4 `i8` coordinates (`x1, y1, x2, y2`) per bit,
///   256 bits, so it must have at least 1024 entries.
///
/// # Errors
///
/// Returns [`PureCvError::InvalidInput`] if `image` is not single-channel, if `patch_size` is
/// not `31`, or if `pattern` has fewer than 1024 entries.
pub fn compute_orb_descriptor(
    image: &Matrix<u8>,
    keypoint: &KeyPoint,
    patch_size: usize,
    pattern: &[i8],
) -> Result<[u8; 32]> {
    if image.channels != 1 {
        return Err(PureCvError::InvalidInput(
            "Steered BRIEF requires a single-channel grayscale image".to_string(),
        ));
    }
    if patch_size != 31 {
        return Err(PureCvError::InvalidInput(format!(
            "ORB patch_size = {patch_size} is not supported for descriptors: only patch_size = 31 is implemented"
        )));
    }
    if pattern.len() < 1024 {
        return Err(PureCvError::InvalidInput(format!(
            "ORB descriptor sampling pattern has {} entries, but at least 1024 are required (256 bit comparisons x 4 coordinates each)",
            pattern.len()
        )));
    }

    // f64 cos/sin, rounded to f32 once, keeps this platform-independent: f32::cos/f32::sin can
    // differ by 1 ULP between platforms for about 1.3% of angles.
    let angle_rad = (keypoint.angle as f64).to_radians();
    let cos_a = angle_rad.cos() as f32;
    let sin_a = angle_rad.sin() as f32;

    let cx = keypoint.pt.x.round() as i32;
    let cy = keypoint.pt.y.round() as i32;

    let cols = image.cols as i32;
    let rows = image.rows as i32;
    let data = &image.data;

    let get_pixel = |px: i32, py: i32| -> u8 {
        let clamped_x = px.clamp(0, cols - 1) as usize;
        let clamped_y = py.clamp(0, rows - 1) as usize;
        data[clamped_y * cols as usize + clamped_x]
    };

    let mut desc = [0u8; 32];

    #[cfg(feature = "simd")]
    {
        let arch = Arch::new();
        arch.dispatch(|| {
            for (i, val) in desc.iter_mut().enumerate() {
                let mut byte_val = 0u8;
                for bit in 0..8 {
                    let idx = (i * 8 + bit) * 4;

                    let x1 = pattern[idx] as f32;
                    let y1 = pattern[idx + 1] as f32;
                    let x2 = pattern[idx + 2] as f32;
                    let y2 = pattern[idx + 3] as f32;

                    let rx1 = (x1 * cos_a - y1 * sin_a).round() as i32;
                    let ry1 = (x1 * sin_a + y1 * cos_a).round() as i32;

                    let rx2 = (x2 * cos_a - y2 * sin_a).round() as i32;
                    let ry2 = (x2 * sin_a + y2 * cos_a).round() as i32;

                    let val1 = get_pixel(cx + rx1, cy + ry1);
                    let val2 = get_pixel(cx + rx2, cy + ry2);

                    if val1 < val2 {
                        byte_val |= 1 << bit;
                    }
                }
                *val = byte_val;
            }
        });
    }

    #[cfg(not(feature = "simd"))]
    {
        for (i, val) in desc.iter_mut().enumerate() {
            let mut byte_val = 0u8;
            for bit in 0..8 {
                let idx = (i * 8 + bit) * 4;

                let x1 = pattern[idx] as f32;
                let y1 = pattern[idx + 1] as f32;
                let x2 = pattern[idx + 2] as f32;
                let y2 = pattern[idx + 3] as f32;

                let rx1 = (x1 * cos_a - y1 * sin_a).round() as i32;
                let ry1 = (x1 * sin_a + y1 * cos_a).round() as i32;

                let rx2 = (x2 * cos_a - y2 * sin_a).round() as i32;
                let ry2 = (x2 * sin_a + y2 * cos_a).round() as i32;

                let val1 = get_pixel(cx + rx1, cy + ry1);
                let val2 = get_pixel(cx + rx2, cy + ry2);

                if val1 < val2 {
                    byte_val |= 1 << bit;
                }
            }
            *val = byte_val;
        }
    }

    Ok(desc)
}
