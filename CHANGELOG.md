# Changelog - webarkit/purecv

All notable changes to this project will be documented in this file.

## [0.13.0] - 2026-12-26

This release completes the core and imgproc steps of [#268]: the functions of both modules now follow OpenCV 4.10.0 where the parity audit found differences. Many results, bounds and error cases change, so check the list below before you upgrade.

**Breaking changes in core**

- Signatures and bounds: `sum`, `mean` and `determinant` return `Result`, and `copy_make_border` needs `PartialEq` ([#285]); the arithmetic, `*_scalar`, `add_weighted`, `gemm`, `transform`, `normalize`, `reduce` and `convert_to` functions have new trait bounds, and `ReduceTypes` gains `Sum2` ([#284]).
- Output values: integer results round and saturate, and float division by zero follows IEEE ([#284]); `CV_LOG2`, `check_range`, `invert`, `psnr`, `flip_nd`, `get_optimal_dft_size`, `ones`, `eye` and the `copy_make_border` codes follow OpenCV ([#285]); `dft` of real input returns CCS and `idft` no longer scales ([#286]); `kmeans` draws its centers as OpenCV does ([#287]).
- Now an error: scalars on more than 4 channels, the `reduce` type pairs OpenCV rejects and a `dtype` of another depth in `normalize` ([#284]); `sum` and `mean` on more than 4 channels ([#285]); invalid initial labels in `kmeans` ([#287]).

**Breaking changes in imgproc**

- Signatures and bounds: `SaturateCast` or `'static` on the filters and derivatives ([#288]), `SaturatingOps` on `morphology_ex` ([#284]), `'static` on `canny` ([#300]); `InterpolationFlags` is `#[non_exhaustive]` ([#290]); `cvt_color` returns `PureCvError`, `calc_back_project` returns `Matrix<T>` and `HistCompMethods` has OpenCV's numbers ([#296]).
- Output values: filters, derivatives and `threshold` ([#288], [#296]); pyramids, `resize`, `remap` and `warp_perspective` ([#290], [#296], [#305]); RGB to gray, `equalize_hist` and `Clahe` ([#296]); corner responses, `good_features_to_track` and `corner_sub_pix` ([#297]); `canny` and the Hough transforms ([#300]).
- Now `InvalidInput`: element types OpenCV rejects ([#288], [#290], [#296], [#297]), with `canny` on `u8` only ([#300]); invalid parameters and images ([#288], [#290], [#297], [#300], [#305]); borders OpenCV rejects, in the pyramids ([#290]) and `Wrap` and `Transparent` in the filters, morphology and corner responses ([#311]).

**Breaking changes in the wasm package**

- Types: `canny` takes a `u8` Mat ([#300]); `calcBackProjectUniform` and `calcBackProjectNonUniform` return a `u8` Mat for `u8` images ([#296]).
- Values: `HIST_CMP_INTERSECT`, `HIST_CMP_BHATTACHARYYA` and `HIST_CMP_CHISQR_ALT` have OpenCV's numbers ([#296]).
- Errors: the bindings throw for the borders that imgproc now rejects ([#290], [#311]).

The open follow-ups are listed in [#268].

[#268]: https://github.com/webarkit/purecv/issues/268
[#284]: https://github.com/webarkit/purecv/pull/284
[#285]: https://github.com/webarkit/purecv/pull/285
[#286]: https://github.com/webarkit/purecv/pull/286
[#287]: https://github.com/webarkit/purecv/pull/287
[#288]: https://github.com/webarkit/purecv/pull/288
[#290]: https://github.com/webarkit/purecv/pull/290
[#296]: https://github.com/webarkit/purecv/pull/296
[#297]: https://github.com/webarkit/purecv/pull/297
[#300]: https://github.com/webarkit/purecv/pull/300
[#305]: https://github.com/webarkit/purecv/pull/305
[#311]: https://github.com/webarkit/purecv/pull/311

### ⚙️ Miscellaneous Tasks

- *(core)* Satisfy clippy 1.98 in normalize and transform
- *(core)* Merge the PR 284 fixes into the edges branch
- *(core)* Merge the PR 285 border fix into the dft branch
- *(core)* Merge the PR 285 Miri test fix into the dft branch
- *(bench)* Add a kmeans_20000x8_k16 benchmark
- *(bench)* Add a hough_circles_512x512_r10_60 benchmark
- *(bench)* Remap, warp_perspective and corner_sub_pix

### ⚡ Performance

- *(parallel)* Run convert_to_scaled on the Rayon pool
- *(core)* Bring normalize back to its baseline speed
- *(core)* Map reflected border indices in constant time
- *(imgproc)* Keep laplacian's float images on the f32 sobel path
- *(imgproc)* Remap and warp_perspective blend and store whole pixels directly

### 🐛 Bug Fixes

- *(core)* [**breaking**] Saturate integer add, subtract, multiply and absdiff
- *(core)* [**breaking**] Make convert_to round half to even and saturate
- *(core)* [**breaking**] Round integer divide and make float division IEEE
- *(core)* [**breaking**] Round and saturate scalar operands like OpenCV
- *(core)* Restore the UTF-8 comments in the parity tests
- *(core)* [**breaking**] Round and saturate add_weighted integer outputs
- *(core)* Round convert_scale_abs ties to even
- *(core)* [**breaking**] Round normalize output, sort bounds and honour dtype
- *(core)* [**breaking**] Round reduce averages, reject overflowing sums, add reduce_to
- *(core)* [**breaking**] Round and saturate transform integer outputs
- *(core)* Accept a full type code in normalize, tolerate >4 channel scalars, fix stale docs
- *(core)* [**breaking**] Port the fixed-point transform_8u kernel for u8 3 -> 3
- *(core)* [**breaking**] Reject scalar operands on more than four channels
- *(core)* [**breaking**] CV_LOG2 is ln 2, matching cvdef.h
- *(core)* [**breaking**] Check_range upper bound is exclusive
- *(core)* [**breaking**] Match OpenCV edge semantics for initializers, stats, flip_nd, dft size and psnr
- *(core)* [**breaking**] Invert returns a non-zero flag, not the determinant
- *(core)* Invert gives an n x n zero matrix on singular input
- *(core)* [**breaking**] Copy_make_border follows BorderTypes and no longer panics on oversized borders
- *(core)* Check_range rounds integer bounds like OpenCV
- *(core)* Determinant and mean of an empty matrix match OpenCV
- *(core)* Check_range saturates integer bounds outside the int range
- *(core)* Border_interpolate no longer divides by zero on an empty axis
- *(core)* [**breaking**] Idft no longer scales by default
- *(core)* [**breaking**] Dft of real input returns CCS by default
- *(core)* Norm treats an empty mask as no mask, and document i32 wrap
- *(core)* [**breaking**] Kmeans draws centers and clamps criteria like OpenCV
- *(core)* Normalize treats an empty mask as no mask, like norm
- *(core)* Kmeans errors when no attempt has a finite compactness
- *(imgproc)* Size the separable SIMD morphology padding in elements
- *(imgproc)* [**breaking**] Port OpenCV's bit-exact Gaussian kernel and 8-bit blur
- *(imgproc)* Reject non-positive hough_circles arguments instead of panicking
- *(imgproc)* [**breaking**] Round and saturate integer outputs of blur, box_filter and the derivatives
- *(imgproc)* [**breaking**] Follow OpenCV's integer threshold rules and add Otsu and triangle
- *(imgproc)* Round ellipse rows and accept an empty morphology kernel as OpenCV
- *(imgproc)* [**breaking**] Port getDerivKernels with ksize 1, odd sizes up to 31 and normalize
- *(imgproc)* [**breaking**] Give median_blur OpenCV's replicate border, ksize 1 and type rules
- *(imgproc)* [**breaking**] Port OpenCV's bilateral filter: circular window, L1 colour distance
- *(wasm)* Dispatch medianBlur and bilateralFilter on u8 and f32
- *(imgproc)* Apply laplacian's scale and delta once; guard deriv orders and canny's aperture
- *(imgproc)* Keep tall ellipse kernels and empty-kernel substitutes from overflowing
- *(imgproc)* Reject gaussian sizes from sigma that do not fit in i32
- *(imgproc)* Weigh bilateral f32 colour distances past the table by the Gaussian itself
- *(imgproc)* [**breaking**] Port pyrDown/pyrUp edge rules, keep float pyramids unrounded (#238)
- *(wasm)* Document the borders pyrDown, pyrUp and buildPyramid accept
- *(imgproc)* [**breaking**] Port OpenCV's INTER_LINEAR resize, add resize_with (#236)
- *(imgproc)* [**breaking**] Port OpenCV's INTER_LINEAR remap and warpPerspective, add warp_perspective_with (#237)
- *(imgproc)* Reject resize buffers past isize::MAX bytes instead of panicking
- *(imgproc)* [**breaking**] Port OpenCV's 15-bit RGB to gray and return PureCvError from cvt_color (#191)
- *(imgproc)* [**breaking**] Give HistCompMethods OpenCV's discriminants
- *(wasm)* [**breaking**] Number HIST_CMP_* like OpenCV's HISTCMP_*
- *(imgproc)* [**breaking**] Return calc_back_project in the images' depth
- *(imgproc)* [**breaking**] Round nearest warps, pyramids, equalize_hist and Clahe as OpenCV
- *(imgproc)* [**breaking**] Pad Clahe like OpenCV when only one side divides the grid
- *(imgproc)* [**breaking**] Filter f64 images in f64 in sobel and laplacian
- *(imgproc)* [**breaking**] Run laplacian ksize 1 and 3 with a scale as one filter2D
- *(imgproc)* [**breaking**] Scale the corner responses like OpenCV
- *(imgproc)* [**breaking**] Port OpenCV's good_features_to_track, with a mask
- *(imgproc)* [**breaking**] Port OpenCV's cornerSubPix
- *(wasm)* Correct the docs of the corner bindings
- *(imgproc)* [**breaking**] Port OpenCV's Canny
- *(imgproc)* [**breaking**] Port OpenCV's HoughCircles (HOUGH_GRADIENT)
- *(imgproc)* [**breaking**] Port OpenCV's HoughLines (standard transform)
- *(imgproc)* [**breaking**] Port OpenCV's HoughLinesP (probabilistic transform)
- *(wasm)* [**breaking**] Canny takes u8 and the Hough binding docs follow the port
- *(imgproc)* Hough_circles' voting accumulators use fallible allocation
- *(imgproc)* [**breaking**] Warp_perspective follows OpenCV for W = 0 and an empty dsize
- *(imgproc)* [**breaking**] Sobel, scharr and laplacian reject the Wrap and Transparent borders
- *(imgproc)* [**breaking**] Blur and box_filter reject the Wrap and Transparent borders
- *(imgproc)* [**breaking**] The corner responses reject the Wrap and Transparent borders
- *(imgproc)* [**breaking**] Gaussian_blur and bilateral_filter reject the borders OpenCV rejects
- *(imgproc)* [**breaking**] Erode, dilate and morphology_ex reject the Wrap and Transparent borders
- *(imgproc)* Gaussian_blur accepts Transparent where OpenCV copies the rows
- *(imgproc)* Gaussian_blur returns the source where OpenCV copies the rows

### 📚 Documentation

- Add the implementation plan for the core parity fixes
- *(core)* Describe the u16 multiply divergence by its real cause
- *(core)* Correct stale comments and the optimal dft size doc
- *(core)* State purecv's complex-input dft behaviour and bench the CCS path
- *(core)* Correct the i32 norm note and pin kmeans attempts and seeds
- *(core)* Use ASCII in the norm and kmeans comments
- *(imgproc)* State what remap, warp_perspective_with and the 2x resize do not match
- *(imgproc)* State hough_circles' output order and the houghCircles errors
- *(imgproc)* State what the allocation in create_dst was measured to cost
- *(imgproc)* Point the unsupported remap map formats to #306

### 🕸️ WebAssembly & Emscripten

- *(wasm)* GetRectSubPix, and the remap and warpPerspective docs follow the port

### 🚀 Features

- *(core)* Add has_non_zero matching hasNonZero
- *(core)* Add L2SQR, Hamming and the two-array and relative norm
- *(imgproc)* [**breaking**] Remap_with takes two-channel maps
- *(imgproc)* WarpFlags::with_relative_map for remap_with
- *(imgproc)* Remap_into and warp_perspective_into
- *(imgproc)* Get_rect_sub_pix
- *(imgproc)* Resize's other OpenCV 4.10.0 interpolation modes (#268, 6) (#309)

### 🧪 Testing

- *(core)* Separate the u16 multiply overflow from the OpenCV-measured bounds
- *(core)* Keep only measured values in the u16 multiply bounds
- *(core)* Keep the border_interpolate tests fast under Miri
- *(core)* Check the two-array and relative norm against OpenCV's values
- *(imgproc)* Pin #157's reference-image fixtures and flat bilateral levels
- *(imgproc)* Pin warp_perspective with M = 1e200*I and 1e-200*I
- *(imgproc)* Measure laplacian ksize 1 and 3 on OpenCV's generic path
- *(imgproc)* Measure the borders OpenCV's filters reject

## [0.12.0] - 2026-11-02

### ⚙️ Miscellaneous Tasks

- *(calib3d)* Add Criterion benchmarks for LmSolver and solve_pnp

### 🐛 Bug Fixes

- *(core)* [**breaking**] Reject malformed fill targets and pin the RNG exactly
- *(calib3d)* Validate LmSolver inputs and return Result

### 📚 Documentation

- *(core)* Name every saturate_cast target where OpenCV does not clamp

### 🚀 Features

- *(core)* Add a shared saturate_cast (round half to even, then clamp)
- *(core)* Make cv::RNG the default generator for randu/randn/rand_shuffle
- *(calib3d)* Add Levenberg-Marquardt solvers and refine solve_pnp with CvLevMarq

## [0.11.1] - 2026-10-23

### ⚙️ Miscellaneous Tasks

- *(ci)* Shard the Miri UB check with nextest (#182)
- *(opencv_ref)* Read the reference version from cpp_ref/requirements.txt
- *(ci)* Keep Criterion reports out of the rust-cache (#269)
- *(cpp_ref)* Quiet and harden bootstrap.py and the reference guard (#271)

### 📚 Documentation

- Update the Miri plan for the sharded workflow (#182)
- Add OpenCV 4.10.0 parity audit method and issue map (#188)
- Record the issue splits in the parity audit issue map (#205)
- *(core)* Add OpenCV 4.10.0 parity audit for core (#206)
- *(imgproc)* Add OpenCV 4.10.0 parity audit for imgproc (#228)
- *(features2d)* Add OpenCV 4.10.0 parity audit for features2d (#249)
- *(video)* Add OpenCV 4.10.0 parity audit for video
- *(video)* Address Qodo findings on PR #255
- *(video)* Record the filed issues and set the video rows to done
- *(calib3d)* Add OpenCV 4.10.0 parity audit for calib3d
- *(calib3d)* Address Qodo findings on PR #258
- *(calib3d)* Record the filed issues and set the calib3d rows to done
- *(parity)* Freeze the 4.10.0 audit under docs/parity/4.10.0
- Add ADR 0001 for the OpenCV parity audit
- *(parity)* Add agent rules for docs/parity
- Point the agent instructions at the frozen parity folders and the ADR
- Point CLAUDE.md at the frozen parity folders and the ADR
- *(parity)* Address the Qodo review of PR #267
- Explain the OpenCV parity audit in the README and replace the roadmap
- *(parity)* Say how a fix PR retires an ignored divergence test

### 🚜 Refactor

- *(core)* Move KeyPoint and DMatch into core (#207)

### 🧪 Testing

- Exclude Miri-slow CLAHE and LK tests (#182)
- *(video)* Pin build_optical_flow_pyramid and calc_optical_flow_pyramid_lk to OpenCV 4.10.0
- *(calib3d)* Pin find_homography, rodrigues, solve_pnp, solve_pnp_ransac, init_undistort_rectify_map and find_fundamental_mat to OpenCV 4.10.0
- *(parity)* Address the Qodo review of PR #266
- Let the reference guard accept per-version parity folders
- *(parity)* Run the ignored divergence tests as expected failures (#270)

## [0.11.0] - 2026-10-17

### 📚 Documentation

- Link jsfeatNext in the OpenCV reference policy (#181)

### 🚀 Features

- *(video)* [**breaking**] Support precomputed optical-flow pyramids in LK (#167)
  - `OpticalFlowPyramid` gains public `pyr_border` and `deriv_border` fields.
  - `build_optical_flow_pyramid` and the raw LK API share OpenCV 4.10.0's level cutoff (a level is added only while it stays larger than the window), so small images get fewer levels; the builder now requires a window of at least 3x3.
  - `deriv_border` follows OpenCV's `derivBorder`: Scharr always uses Reflect101 and the border only extends the computed derivatives.
  - Termination criteria are normalised like OpenCV: `Count`-only criteria also stop at eps 0.01².
  - Tracking uses OpenCV's fixed-point sampling and f32 arithmetic, so results change numerically.

## [0.10.0] - 2026-10-14

### ⚙️ Miscellaneous Tasks

- Align declared license with LICENSE (LGPL-3.0-or-later) (#168)

### 🐛 Bug Fixes

- *(features2d)* [**breaking**] ORB fixes — pyramid once, Harris at keypoints, blur before BRIEF, reject ignored params (#162)
- *(video)* Match OpenCV border handling in LK window sampling (#164)

### 📚 Documentation

- Declare OpenCV 4.10.0 as the parity reference (#169)

## [0.9.0] - 2026-09-27

### ⚙️ Miscellaneous Tasks

- *(video)* Fix formatting/lint from oscillation half-step change (#131)

### 🐛 Bug Fixes

- *(video)* Use Scharr derivatives in build_optical_flow_pyramid (#130)
- *(video)* Use Scharr derivatives in calc_optical_flow_pyramid_lk (#130)
- *(video)* Match OpenCV LK eigenvalue scale
- *(video)* [**breaking**] Correct LK eigenvalue divisor and pin OpenCV's scale
- *(video)* Add OpenCV's oscillation half-step fallback to LK (#131)
- *(video)* Scale the LK determinant guard to match OpenCV (#142)
- *(video)* Use OpenCV's signed determinant test in the LK guard (#142)
- *(video)* Only lose an LK point when level 0 is degenerate (#145)
- *(video)* Sample exactly win_size pixels in the LK window, like OpenCV (#144)
- *(video)* Scale LK's temporal difference to the Scharr gain (#149)
- *(ci)* Publish to npm via trusted publishing (OIDC) instead of NPM_TOKEN (#129)

### 📚 Documentation

- *(video)* Correct stale Sobel references after Scharr switch (#130)
- Update stale unit test count in README (342 -> 348)
- *(video)* Address Copilot review findings on PR #137
- *(video)* Correct the LK threshold migration factor
- *(video)* Fix dangling trace reference and comment alignment (#131)
- Fix cross-fix staleness found in pre-merge review (#130, #131, #138)
- Address final-review findings for #142 (README count, doc polish)

### 🚜 Refactor

- *(video)* Extract lk_iterate from lk_single_level (#131)

### 🧪 Testing

- *(video)* Pin build_optical_flow_pyramid to Scharr derivatives (#130)
- *(video)* Pin calc_optical_flow_pyramid_lk to Scharr derivatives (#130)
- *(video)* Use relative tolerance for f32 min-eigen comparison (#130)
- *(video)* Pin lk_iterate's oscillation half-step fallback (#131)
- *(video)* Pin near-degenerate LK window rejection to OpenCV's scale (#142)
- *(video)* Correct effective threshold value in test doc comment (#142)
- *(video)* Pin the LK determinant guard from the accept side (#142)
- *(video)* LK must survive a degenerate coarse pyramid level (#145)
- *(video)* Make the #145 propagated-flow test step-size independent
- *(video)* Pin LK window sampling for even and non-square win_size (#144)
- *(video)* Pin the LK Newton step to the full Gauss-Newton step (#149)

## [0.8.0] - 2026-09-02

### ⚙️ Miscellaneous Tasks

- *(ci)* Pin stable toolchain and allow the new chunks_exact_to_as_chunks lint

### ⚡ Performance

- *(imgproc)* SIMD-accelerate compare_hist
- *(imgproc)* SIMD-accelerate compare_hist
- *(ci)* Run the sequential (non-parallel) test suite in CI

### 🐛 Bug Fixes

- *(imgproc)* Address review comments for histogram module
- *(imgproc)* Guard calc_back_project against zero-width images
- *(imgproc)* Address Qodo review comments for SIMD compare_hist
- *(wasm)* Address Qodo review findings on histogram bindings
- Address Qodo review findings on histogram examples

### 📚 Documentation

- Record the release workflow and merge policy in CLAUDE.md
- Add histogram/CLAHE examples (Rust + WASM) and update READMEs

### 🕸️ WebAssembly & Emscripten

- *(wasm)* Expose histogram module bindings

### 🚀 Features

- *(imgproc)* Add histogram module
- *(imgproc)* Add parallel support to histogram module

### 🚜 Refactor

- *(imgproc)* Use as_chunks instead of allowing the new clippy lint

### 🧪 Testing

- *(imgproc)* Move histogram module tests into src/imgproc/tests.rs

## [0.7.1] - 2026-08-10

### ⚙️ Miscellaneous Tasks

- *(ci)* Add Miri UB check workflow (#81)
- *(ci)* Promote the Miri simd leg to a required check (#81)
- *(ci)* Gate releases on the Miri UB checks (#81)

### 📚 Documentation

- *(ci)* Add Miri UB verification plan (#81)
- *(readme)* Add Miri badge, correct SIMD unsafe claim (#81)
- *(ci)* Fix the local reproduction commands in the Miri plan (#81)

### 🧪 Testing

- *(core)* Annotate Miri-slow tests with cfg_attr(miri, ignore) (#81)

## [0.7.0] - 2026-08-07

### ⚙️ Miscellaneous Tasks

- *(core)* Make std an explicit opt-in feature, set MSRV 1.88
- *(ci)* Add no_std build job
- *(core)* Fix formatting in logging.rs (#80)

### 🐛 Bug Fixes

- *(wasm)* Re-enable purecv std feature for the wasm crate

### 📚 Documentation

- Document no_std/embedded support and refresh the README
- *(core)* Document the logging facility in the README (#80)
- *(core)* Add module-level docs for core, imgproc and features (#80)

### 🚀 Features

- *(core)* Compile the core module without the standard library
- *(imgproc)* Compile the imgproc module without the standard library
- *(video,calib3d)* Compile both modules without the standard library
- *(core)* Add OpenCV-style logging facade (#80)
- *(core)* Add basic logger and migrate example applications to logging macros (#80)
- *(core)* Add cv_bail!/cv_err! log-and-return macros (#80)
- *(core)* Add warning logs for solve and solve_pnp_ransac failure cases (#80)
- *(core)* Log input-validation failures in arithm and matrix (#80)
- *(core)* Log input-validation failures across remaining core modules (#80)
- *(video)* Add debug logging inside calc_optical_flow_pyramid_lk (#80)

### 🚜 Refactor

- *(core)* Gate the stdout logger behind the std feature (#80)
- *(imgproc)* Use core::/alloc:: paths for no_std
- *(video,calib3d)* Use core::/alloc:: paths for no_std

### 🧪 Testing

- *(core)* Add build-only no_std smoke-test crate
- *(imgproc)* Exercise gaussian_blur from the no_std smoke crate
- *(video,calib3d)* Smoke-test both modules + document no_std support

## [0.6.1] - 2026-07-08

### 🎨 Styling

- *(examples)* Format rectification.rs example code
- Fix rustdoc formatting (trailing spaces)

### 🐛 Bug Fixes

- *(simd)* Fix imports and clippy warnings with simd feature enabled (#76)

### 💼 Other

- *(wasm)* Remove unnecessary CARGO_HTTP_CHECK_REVOKE override

### 📚 Documentation

- Add PR #78 features to README (remap, undistort, fundamental_mat)
- Improve rustdoc for new calib3d and imgproc geometric functions

### 🕸️ WebAssembly & Emscripten

- *(wasm)* Expose undistort, remap, warp perspective, and add calibration example

### 🚀 Features

- *(calib3d)* Implement camera undistortion, perspective warping, and fundamental matrix estimation (#76)
- *(examples)* Add rectification and perspective warp example (#76)

## [0.6.0] - 2026-06-27

### ⚙️ Miscellaneous Tasks

- Bump version to 0.5.0 in the [workspace.package] section of the Cargo.toml file after releasing

### 📚 Documentation

- *(features2d)* Document differences from OpenCV AKAZE matching and tracking tutorials (#75)
- Improve features2d documentation and update roadmap

### 🚀 Features

- *(features2d)* Implement BFMatcher, DMatch and drawing utilities (#75)

## [0.5.0] - 2026-05-28

### 📚 Documentation

- *(bench)* Document FAST and ORB parallel vs sequential benchmark results (#63)
- *(features2d)* Add fast and orb examples and improve module/global documentation (#64)

### 🕸️ WebAssembly & Emscripten

- *(wasm)* Add features2d exports and SIMD acceleration for ORB and FAST (#71)

### 🚀 Features

- *(features2d)* Add module skeleton and public API (#56)
- *(features2d)* Implement keypoint types and shared utilities
- *(features2d)* Add FAST keypoint detection algorithm
- *(features2d)* Implement complete ORB keypoint and steered BRIEF descriptor pipeline

### 🧪 Testing

- *(imgproc)* Add robust unit tests for generic bilinear resize (#60)

## [0.4.0] - 2026-05-09

### ⚙️ Miscellaneous Tasks

- *(core)* Add calib3d module scaffold
- *(core)* Structure calib3d module with tests and simd stubs

### 🐛 Bug Fixes

- *(calib3d)* Address code review: improve error messages and doc comments
- *(calib3d)* Address PR review comments for pose and homography

### 📚 Documentation

- Add calib3d features and pose estimation example to README (#52)
- Update examples section to list all available examples

### 🕸️ WebAssembly & Emscripten

- *(wasm)* Finalize calib3d bindings and tests (closes #53)
- *(wasm)* Add interactive pose estimation demo and update documentation (#53)

### 🚀 Features

- *(calib3d)* Implement find_homography, rodrigues, solve_pnp, solve_pnp_ransac
- *(calib3d)* Add pose estimation example using solve_pnp and rodrigues (#51)

## [0.3.1] - 2026-05-02

### ⚙️ Miscellaneous Tasks

- *(wasm)* Update CHANGELOG.md, README.md, and package.json to version 0.3.1

### 🐛 Bug Fixes

- *(video)* Fix calc_optical_flow_pyramid_lk doctest using blank image
- *(core, benches, video)* Resolve clippy warnings for data_ptr casts and implicit saturating sub

### 📚 Documentation

- *(core)* Add doc-test example for Scalar::channel_or_default
- *(video)* Improve doc comments on optical_flow example helpers
- *(benchmarks)* Remove accidentally duplicated header from benchmark_results.md
- *(wasm)* Fix outdated api references in readme (fixes #42)

### 🕸️ WebAssembly & Emscripten

- *(wasm)* Add optical flow bindings and webcam demo
- *(wasm)* Expose data_ptr, copy_to, and VecN to JS bindings

### 🚀 Features

- *(core)* Add generic N-dimensional VecN type
- *(core)* Add VecN::new() constructors and Add/Sub<Scalar> for VecN
- *(core)* Add vecn_ops example demonstrating VecN type
- *(core)* Add data_ptr, data_ptr_mut, and copy_to to Matrix<T>
- *(video)* Implement buildOpticalFlowPyramid and calcOpticalFlowPyrLK
- *(video)* Add optical_flow example using real image (butterfly.jpg)
- *(video)* Add multi-frame optical flow example with GIF input
- *(video)* Add parallel and SIMD support to optical flow functions

### 🚜 Refactor

- *(core)* Extract Scalar::channel_or_default, rename verbose test

### 🧪 Testing

- *(video)* Add optical flow benchmarks and update documentation

## [0.3.0] - 2026-04-18

### ⚙️ Miscellaneous Tasks

- *(wasm)* Add license headers to JS/HTML files and finalize benches doc
- Upgrade project license to LGPLv3

### ⚡ Performance

- *(imgproc)* Add benchmarks for corner_harris and hough_transform functions

### ⚡ SIMD Optimizations

- *(simd)* Implement SIMD acceleration for pyramids and morphology

### 🐛 Bug Fixes

- *(examples)* Format println! in hough_transform.rs
- *(benches)* Fix fromatting in imgproc_benches file

### 📚 Documentation

- Update READMEs and CHANGELOG for v0.2.4
- Update README for 0.2 and add Hough Transform / Feature Detection details
- *(bench)* Update benchmark results with hough and feature detection

### 🕸️ WebAssembly & Emscripten

- *(imgproc,wasm)* Implement morphological and pyramid operations #37
- *(wasm)* Add Hough Transform and Feature Detection bindings (#40)
- *(wasm)* Add interactive web examples and demo environment for Hough, Feature Detection, and Pyramids (#40)

### 🚀 Features

- *(imgproc)* Implement corner detection pipeline — cornerSubPix, goodFeaturesToTrack, Harris, Shi-Tomasi, preCornerDetect (#39)
- *(imgproc)* Implement Hough Transform for line and circle detection (#40)

### 🚜 Refactor

- *(hough)* Optimize sorting of detected lines and centers using sort_by_key

## [0.2.3] - 2026-04-05
### Milestone 1: Core Features Enhancement

### 🚀 Features

- *(core)* Add extended mathematical constants CV_E, CV_LN10, and CV_SQRT2

## [0.2.2] - 2026-04-05

### ⚙️ Miscellaneous Tasks

- Ignore build artifacts and target directories in worktrees

### 🐛 Bug Fixes

- *(core)* Gate dft_example behind fft feature in Cargo.toml
- *(core)* Resolve lints and standardize mathematical constants

### 📚 Documentation

- *(core)* Add DFT and LUT usage examples

### 🚀 Features

- *(core)* Add OpenCV mathematical constants
- *(core)* Implement DFT and LUT functions
- *(core)* Expand core operations, solvers, metrics, and transforms

### 🚜 Refactor

- *(core)* Fix formatting

### 🧪 Testing

- *(core)* Add benchmarks for count_non_zero, lut, dft, get_optimal_dft_size

## [0.2.1] - 2026-03-28

### ⚙️ Miscellaneous Tasks

- *(wasm)* Align workspace and npm version to 0.2.1

### 🐛 Bug Fixes

- *(core)* Remove redundant cast and use .copied() in DynamicMatrix
- Linting issue
- *(wasm)* Fix npm publish not including dist-std and dist-simd directories

### 📚 Documentation

- *(simd)* Add per-function SIMD performance documentation
- Add module structure convention for tests.rs and simd.rs

### 🕸️ WebAssembly & Emscripten

- *(core,wasm)* Replace PureCvMatrixF32/U8 with unified Mat type
- *(core,wasm)* Add OpenCV-style MatType constructor to DynamicMatrix and Mat

### 🚀 Features

- *(core)* Implement Scalar improvements and Matrix scalar constructors (closes #21) (#22)

### 🚜 Refactor

- *(core)* Replace panic with Result in matrix type methods
- Fix for formatting issue
- Fix for clippy error
- *(simd)* Split imgproc SIMD helpers into src/imgproc/simd.rs

### 🧪 Testing

- *(core)* Add comprehensive unit tests for Matrix API extensions
- *(core,imgproc)* Add 28 critical unit tests for untested public APIs (#23) (#25)

## [0.2.0] - 2026-03-21

### 🐛 Bug Fixes

- Fmt issue in wasm rust module

### 🚀 Features

- Introduce a WebAssembly module for purecv, including build scripts and a workspace structure.
- Improves to WebAssembly module with dual (standard and SIMD) builds and packaging infrastructure.
- Add GitHub Actions workflows for continuous integration, release management, and package publishing.
- Add a new WebAssembly image processing demo showcasing various filters on a butterfly image.
- Introduce and document the new WebAssembly package, including installation instructions and badge updates in the main README.

### 🚜 Refactor

- *(wasm)* Fix wasm crate metadata and core re-exports
- Improved GitHub Actions workflow for automated releases, including artifact packaging and publishing to Crates.io and NPM.

## [0.1.4] - 2026-03-19

### 🐛 Bug Fixes

- Correct indentation in rust.yml file and fix for wrong command

### 📚 Documentation

- Update README to indicate project is a work in progress

### 🚀 Features

- *(version)* Add the new src/version.rs file
- Add badges to README and update CI workflow for formatting check

### 🚜 Refactor

- Fix in version.rs file for fmt issue
- Fix in version.rs for test failing issue
- *(chore)* Restructure CI workflow to separate code formatting and build steps

## [0.1.3] - 2026-03-17

### ⚡ Performance

- *(imgproc)* Add bilateral_filter and sobel_f32 SIMD benchmarks

### 🐛 Bug Fixes

- *(simd)* Fix simd_dot/simd_sum returning 0.0 and use bool return in macros
- *(simd)* Allow dead code for SimdElement trait and clean up threshold.rs

### 📚 Documentation

- Update README for PR 2 Color + Threshold SIMD changes
- Update README with performance highlights for sobel and bilateral_filter SIMD optimizations

### 🚀 Features

- *(core,imgproc)* Add SIMD acceleration via pulp and full benchmark suite
- *(imgproc)* Add SIMD acceleration for color conversion and threshold
- *(imgproc)* Add threshold example

## [0.1.2] - 2026-03-15

### 🐛 Bug Fixes

- *(core)* Resolve arithm.rs compilation errors and add magnitude/polar functions

### 📚 Documentation

- Add Copilot instructions and project guidelines
- Fix 3-D to 3D in ndarray method doc comments
- Update README with ndarray feature flag and usage examples
- Fix ndarray example to avoid use-after-move
- *(core)* Add documentation and examples to linear algebra functions
- Update contribution guidelines for pre-commit checks and code quality in agents files
- Update README to enhance feature descriptions and clarify dependencies
- Add AGENTS.md for AI coding agents
- Update README to include new functions in linear algebra, sorting, clustering, transforms, and utilities

### 🚀 Features

- Add ndarray interoperability for Matrix via optional feature flag
- *(core)* Implement gemm, trace, dot, cross, check_range, and set_identity
- *(core)* Add randu, randn, and set_rng_seed
- *(arithm)* Add matrix transformation and perspective transformation functions
- *(core)* Add solve_poly, sort, sort_idx, and kmeans functions

### 🚜 Refactor

- *(core)* Fix formatting violations from cargo fmt
- Fix formatting in core arithm
- Fix clippy needless_range_loop warnings in core arithm
- Apply cargo fmt to fix CI formatting check

## [0.1.1] - 2026-03-14

### ⚙️ Miscellaneous Tasks

- Fix clippy warnings in src/core/matrix.rs
- Update repository URL in Cargo.toml and add changelog and CI release configuration files
- Pushing correct github release script
- Add simd feature to Cargo.toml and update CI workflow for dev branch

### 📚 Documentation

- Add CONTRIBUTING and MAINTAINERS guidelines

### 🚀 Features

- Implement MatType and DataType for OpenCV parity

## [0.1.0] - 2026-03-10

## Overview
This changelog documents all changes that occurred from the initial commit through the release of v0.1.0 for the webarkit/purecv repository - a pure Rust computer vision library focusing on the core and imgproc modules of OpenCV.

---

## 1. Project Foundation & Structure

- ✅ Initialized core project structure with Cargo workspace setup
- ✅ Established LGPL-2.1-or-later license
- ✅ Created comprehensive header documentation across all source files
- ✅ Set up GitHub Actions CI/CD workflows (Rust.yml) with formatting checks, build tests, and clippy linting

---

## 2. Core Module Enhancements

### Matrix Operations

- ✅ Implemented `Matrix<T>` generic 2D matrix with row-major memory layout
- ✅ Added factory methods: `zeros()`, `ones()`, `eye()`, `diag()`
- ✅ Added `from_size()` constructor for convenient size-based matrix creation
- ✅ Implemented `convert_to<U>()` for type casting with precision handling
- ✅ Added accessor methods: `get()`, `at()` with i32 indexing, `get_mut()`, `at_mut()`
- ✅ Implemented `flat_index()` for efficient 1D-2D coordinate conversion

### Arithmetic Operations

- ✅ Implemented core arithmetic: `add()`, `subtract()`, `multiply()`, `divide()`
- ✅ Added mathematical functions: `sqrt()`, `exp()`, `log()`, `pow()`
- ✅ Implemented bitwise operations: `bitwise_and()`, `bitwise_or()`, `bitwise_xor()`, `bitwise_not()`
- ✅ Added `absdiff()` for absolute difference
- ✅ Implemented `add_weighted()` for weighted sums
- ✅ Added `convert_scale_abs()` for scaling and absolute value conversion
- ✅ Feature-gated SIMD support with Rayon for parallel operations

### Data Types

- ✅ Added `BorderTypes` enum with REFLECT_101, REPLICATE, WRAP, CONSTANT, etc.

### Statistical Functions

- ✅ Implemented `sum()` and `mean()` per-channel calculations
- ✅ Added `min_max_loc()` for finding min/max values and their locations
- ✅ Implemented `mean_std_dev()` for standard deviation calculations
- ✅ Implemented `norm()` with support for INF, L1, L2 norms
- ✅ Added `normalize()` for MINMAX and norm-based normalization

### Structural Operations

- ✅ Implemented `flip()` for vertical, horizontal, and both-axes flipping
- ✅ Added `transpose()` for matrix transposition
- ✅ Implemented `split()` for channel separation
- ✅ Added `merge()` for channel combination
- ✅ Implemented `repeat()` for pattern repetition
- ✅ Added `reshape()` for matrix dimension changes
- ✅ Implemented `copy_make_border()` for border padding
- ✅ Added `hconcat()` and `vconcat()` for horizontal/vertical concatenation
- ✅ Implemented `mixChannels()` for advanced channel mixing

---

## 3. Image Processing (imgproc) Module

### Color Conversions

- ✅ Implemented `cvt_color()` as main wrapper function
- ✅ Added color space conversions:
    - RGB ↔ Grayscale
    - BGR ↔ Grayscale
    - RGBA/BGRA ↔ Grayscale
    - Grayscale ↔ RGB/BGR/RGBA/BGRA
- ✅ Added `ColorConversionCode` enum for OpenCV-style API

### Filtering Operations

- ✅ Implemented `blur()` and `box_filter()` for box filtering
- ✅ Added `gaussian_blur()` with kernel generation
- ✅ Implemented `median_blur()` for non-linear filtering
- ✅ Added `bilateral_filter()` for edge-preserving smoothing

### Derivative Operations

- ✅ Implemented `sobel()` for Sobel derivatives
- ✅ Added `scharr()` for Scharr operator
- ✅ Implemented `laplacian()` for Laplacian computation
- ✅ Added `get_sobel_kernels()` and `get_deriv_kernel()` utilities

### Edge Detection

- ✅ Implemented `canny()` edge detector with:
    - Gradient computation using Sobel
    - Non-maximum suppression
    - Hysteresis thresholding

### Image Thresholding

- ✅ Implemented `threshold()` function with types:
    - THRESH_BINARY
    - THRESH_BINARY_INV
    - THRESH_TRUNC
    - THRESH_TOZERO
    - THRESH_TOZERO_INV

---

## 4. Performance & Optimization

### Parallelization

- ✅ Integrated Rayon for multi-core processing
- ✅ Feature-gated parallel execution with fallback to sequential
- ✅ Implemented parallel iterator patterns for memory-efficient batch processing

### Algorithmic Optimizations

- ✅ Added `fast_deriv_3x3()` for optimized 3x3 derivative computation
- ✅ Implemented separated filter passes for efficiency
- ✅ Added interior "fast path" with boundary "slow path" separation
- ✅ Optimized chunk-based processing to reduce allocations

### SIMD Support

- ✅ Optional Pulp integration for portable SIMD
- ✅ Feature-gated SIMD dispatch with fallback
- ✅ Auto-vectorization-friendly code patterns

---

## 5. Utility Functions

- ✅ Implemented `border_interpolate()` with multiple border types
- ✅ Added `get_log_level()` and `set_log_level()` for debugging
- ✅ Implemented `ParIterFallback` trait for seamless feature-gated compilation

---

## 6. Testing & Documentation

- ✅ Comprehensive unit test coverage across all modules
- ✅ Integration tests verifying OpenCV parity
- ✅ Benchmark suite with Criterion for performance evaluation
- ✅ Created example programs:
    - arithmetic
    - color_conversion
    - filters
    - structural_ops
- ✅ Added benchmark results documentation

---

## 7. Build & CI/CD

- ✅ Configured Cargo.toml with proper features:
    - parallel
    - wasm
    - simd
- ✅ Set optimization levels:
    - opt-level=3
    - lto=true
    - codegen-units=1
- ✅ Configured panic=abort for WASM/system safety
- ✅ GitHub Actions workflow for automated testing and linting

---

## 8. Documentation & Community

- ✅ Updated README with philosophy, features, and usage examples
- ✅ Added roadmap indicating Phase 1 (Core Foundation) completion
- ✅ Added CI badge for project health visibility
- ✅ Organized examples and data directories

---

## Summary

This development represents a **complete foundation for a production-grade pure Rust computer vision library**, with emphasis on:

- **Safety**: Leveraging Rust's memory safety guarantees
- **Performance**: Through parallelization, SIMD support, and algorithmic optimizations
- **OpenCV API Compatibility**: Familiar interfaces for developers transitioning from OpenCV
- **Extensibility**: Well-structured codebase for future module additions

**v0.1.0** marks the successful completion of **Phase 1 (Core Foundation)**, establishing the core matrix operations, essential image processing functions, and the architectural foundation for future development.