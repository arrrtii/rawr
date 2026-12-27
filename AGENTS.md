# RAWr Engineering & CI Guidelines

Follow these guidelines alongside the architectural and code-quality rules in [docs/GOLDEN_STANDARDS.md](docs/GOLDEN_STANDARDS.md) on every change so RAWr preserves user data through failures and GitHub Actions CI (`windows-latest`, `ubuntu-latest`, `macos-latest`) stays green without regressions.

## 1. Mandatory Pre-Push Checks

Run the exact CI gates locally before committing or pushing:

```powershell
# 1. Formatting (must produce zero diffs)
cargo fmt --all -- --check

# 2. Clippy with warnings denied across all targets (matches CI RUSTFLAGS="-D warnings")
$env:RUSTFLAGS = "-D warnings"
cargo clippy --workspace --all-targets -- -D warnings

# 3. Full workspace tests (serial for headless wgpu stability)
cargo test --workspace -- --test-threads=1
```

On macOS / Linux:

```bash
cargo fmt --all -- --check
RUSTFLAGS="-D warnings" cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace -- --test-threads=1
```

## 2. Cross-Platform `#[cfg(...)]` Hygiene

CI runs with `RUSTFLAGS="-D warnings"` on **Windows, Ubuntu, and macOS**. A helper function used only on Windows/Linux will fail `dead_code` on macOS (and vice versa).

- Whenever you add OS- or architecture-specific code (`#[cfg(target_os = "...")]`, `#[cfg(unix)]`, `#[cfg(feature = "...")]`), ensure every helper function, import, struct, and constant it calls carries a matching `#[cfg(...)]` gate (or `#[cfg(any(..., test))]` if unit tests exercise it on all platforms).
- Audit every touched `#[cfg(...)]` block before pushing if you cannot run Clippy on all three operating systems locally.

## 3. WGSL Shaders & Windows DX12 WARP (Software GPU) Safety

GitHub Actions `windows-latest` runners have no discrete GPU and execute `HeadlessGpu` on **Microsoft Basic Render Driver (DX12 WARP / `d3d10warp.dll`)**.

- **Always place `workgroupBarrier()` and `storageBarrier()` in unconditional top-level control flow** inside compute shader entry points (brace depth 1) — never inside `if`, `for`, `while`, `loop`, or `switch` blocks. Even when a branch condition is dynamically uniform, `d3d10warp.dll` crashes with `STATUS_ACCESS_VIOLATION` (`0xc0000005`) on conditional barriers. This is enforced automatically by `wgsl_workgroup_barriers_are_top_level_for_dx12_warp_safety` in `crates/rawr-gpu`.
- **Avoid heavy unrolled shader call trees** (e.g. repeating a complex sampling function many times in a single expression): FXC inlines every call site, which explodes WARP JIT compile time and register pressure. Prefer compact loops over duplicated calls.
- **Test GPU & shader changes under the software fallback adapter on Windows** before pushing:
  ```powershell
  $env:RAWR_FORCE_FALLBACK_ADAPTER = "1"
  cargo test -p rawr-gpu --lib -- --test-threads=1
  cargo test -p rawr-app --bin rawr modals_include_web_gallery_and_escape_hides_running_export
  ```
- **Give async GPU test deadlines headroom**: software WARP shader compilation can take 10–20s on a 4-vCPU CI runner, so background GPU tests should use generous wait timeouts (e.g., 60s) before dropping temporary directories.

## 4. UTF-8 File Encoding (Especially on Windows)

- All `.rs`, `.wgsl`, `.toml`, `.yml`, and `.md` files MUST remain valid **UTF-8 (without BOM)**.
- **Never** rewrite source files using Windows PowerShell 5.1 `Get-Content` / `Set-Content` without explicit UTF-8 encoding — PowerShell 5.1 defaults to ANSI / Windows-1252 and silently corrupts non-ASCII literals (e.g. `·`, `—`, Japanese/Ukrainian i18n strings) into double-encoded mojibake (`Â·`, `â€”`, `æ—¥æœ¬èªž`).
- Prefer UTF-8-aware file editing tools, or in PowerShell explicitly use `[System.Text.UTF8Encoding]::new($false)` with `[System.IO.File]::ReadAllText` / `WriteAllText`.
- Verified automatically by `no_utf8_mojibake_in_workspace_sources` and `no_missing_unicode_glyphs_in_app_sources` in `crates/rawr-app`.

## 5. CI vs. Release Workflows

- `.github/workflows/ci.yml` runs **only fast verification checks** (`cargo fmt`, `cargo clippy`, `cargo test`) on commits and pull requests. Do **not** add release packaging or full `--release` artifact builds to `ci.yml`.
- `.github/workflows/release.yml` builds and publishes release packages **only on explicit trigger** (pushing a `v*.*.*` release tag or running `workflow_dispatch`). Never push version tags as part of routine bug-fix or feature commits.
