# Maintainers Guide for purecv

This document is intended for the core maintainers of the `webarkit/purecv` repository. It outlines the responsibilities, architectural mandates to enforce during code reviews, and the exact steps required to publish a new release.

## Current Maintainers

* **Walter Perdan** ([@kalwalt](https://github.com/kalwalt)) - Creator & Lead Maintainer

## 1. Code Review & Architectural Mandates

When reviewing Pull Requests, maintainers must ensure that the following core principles of the `purecv` project are strictly upheld:

* **Zero-FFI Policy:** Absolutely no C++ linking, `bindgen`, or `cc` is allowed. Every algorithm must be written in pure, idiomatic Rust.
* **Memory Safety:** Ensure Rust's ownership model is respected. Verify that buffers rely on `Vec<T>` or `Box<[T]>` and that there are no unnecessary memory allocations inside hot loops.
* **Internal Data Layout:** Algorithms must expect and maintain Row-Major contiguous memory within the `Matrix<T>` struct.
* **Feature Gating:** * Concurrency (`parallel` feature via Rayon) must have a sequential fallback.
    * Vectorization (`simd` feature via Pulp) must be optional and gracefully degrade to standard iterators or auto-vectorization when disabled.
    * WebAssembly (`wasm` feature) compatibility must be preserved.
* **Language:** All comments, docstrings, and commit messages **must** be in English.
* **Conventional Commits:** PR titles and commit messages must follow the Conventional Commits specification.
* **Merge commits:** Merge PRs with a merge commit, not "Squash and merge" or "Rebase and merge". The changelog, the release notes and the closing comments on the issues refer to the individual signed commits, and a squash or a rebase replaces them.

## 2. Release Process

Publishing a new version requires a mix of manual changelog curation and automated CI/CD deployment. Follow these steps sequentially:

### Step 1: Pre-Release Checks
1. Ensure you are on the `dev` branch and it is up to date.
2. Verify that all CI checks (Formatting, Clippy, Tests for `parallel` and `simd`) are passing on the latest commit.

### Step 2: Bump the Version
Update the version number in the `Cargo.toml` file of the workspace in [package] and [workspace.package] sections, and in the root `package.json`.

Also check `README.md` and `crates/wasm/README.md` for hardcoded version strings in
installation snippets (e.g. `purecv = "0.6"`) — these don't update automatically and
are easy to miss. Search for the old version number across both files before moving on.

### Step 3: Generate the Local Changelog
We use `git-cliff` to parse the conventional commits and update the historical changelog. Run the following command in the root directory:

```bash
npx git-cliff -u --tag vX.Y.Z --prepend CHANGELOG.md
```

Without `--tag` the heading is `[unreleased]`. `--prepend` leaves out the blank line before
the previous version's heading: add it. For a release with many breaking changes, write a
short summary by hand under the new heading, above the generated sections.

### Step 4: Open the Preparation PR into `dev`
1. Run `npm run build`. It regenerates `crates/wasm/pkg/package.json` with the new version and
   copies `crates/wasm/README.md` to `crates/wasm/pkg/README.md`; both are tracked.
2. Commit the version files, the `crates/wasm/pkg` files and `CHANGELOG.md` as
   `chore(release): prepare for vX.Y.Z`. `cliff.toml` leaves this message out of the changelog.
3. Update the README roadmap and its installation snippets in a separate `doc:` commit, in the
   same PR or in one of its own.
4. Open the PR against `dev` and merge it with a merge commit once CI is green.

### Step 5: Merge `dev` into `main`
Open a PR from `dev` to `main` and merge it with a **merge commit**. A squash or a rebase puts
new commits on `main` that `dev` does not have, and the next release PR replays the old ones.

### Step 6: Tag the Merge Commit
Tag that merge commit on `main` as `vX.Y.Z` and push the tag:

```bash
git fetch origin
git tag vX.Y.Z origin/main
git push origin vX.Y.Z
```

Check that `origin/main` is the merge commit before you tag it. Pushing the tag publishes the
release, and a version published on crates.io or npm cannot be published again.

### Step 7: What `release.yml` Does
The tag starts `.github/workflows/release.yml`. Its `release` job:
1. waits for the checks of the tagged commit: `Build and Test`, `WASM Dual Build`, `Benchmarks`,
   `Miri UB Check (baseline)` and `Miri UB Check (simd)`;
2. generates the release notes from the commits, with `git-cliff --latest --strip header`;
3. downloads the artifacts of the `ci.yml` run for that commit and zips them;
4. creates the GitHub release with these notes, `wasm-package.zip` and `benchmark-reports.zip`.

When it has finished, two jobs publish the packages:
* `publish-crates` runs `cargo publish -p purecv`, with the `CRATES_TOKEN` secret;
* `publish-npm` builds the wasm package with `npm run build:wasm` and publishes
  `@webarkit/purecv-wasm` from `crates/wasm/pkg`, with provenance. It uses npm Trusted
  Publishing, not a token.

### Step 8: Complete the GitHub Release
The generated notes do not contain the summary written by hand in `CHANGELOG.md`, because
git-cliff builds them from the commits. After publication, paste the summary at the top of the
GitHub release. Then check that the new version is on crates.io and npm.
