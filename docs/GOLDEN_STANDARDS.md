# RAWr Golden Engineering Standards

These standards define how code in **RAWr** should be designed, written, tested, and reviewed.
The overarching principle is non-negotiable: **every operation must preserve the photographer's originals, edits, and catalog relationships through failure.**

All CI & platform operational gates in [AGENTS.md](../AGENTS.md) remain mandatory alongside these standards.

---

## 1. Protect Originals Above All Else
- Every operation that creates, replaces, moves, renames, or deletes files MUST establish destination ownership, source collision checks, and conflict resolution **before** writing or removing anything.
- Never allow an export or batch job to overwrite its own source media file or silently collide with another photo's output in the same batch.
- Never allow untrusted or imported document metadata (`.rawr.json`, `.xmp`, `.rawrcomp`, presets, archives) to resolve or delete files outside an application-owned storage boundary. All managed cache references must pass through a centralized validator (e.g., `rawr_ai::resolve_ai_cache_path` / `delete_cached_ai_file`).

## 2. Preserve Recoverable State — Never Silently Overwrite Corrupt Documents
- Missing (`NotFound`), unreadable (I/O / permission error), malformed (parse error), and unsupported-version documents are **distinct states**.
- Never collapse an unreadable or malformed user document (`.rawr.json`, `.rawrcomp`, `preferences.json`) into `Default` and silently overwrite it on the next automatic save.
- Preserve the original bytes untouched on failed load (or copy to a timestamped `.corrupt.<ts>.bak` backup before any explicit user-approved overwrite) and surface a visible, actionable error.

## 3. Track Last Successfully Persisted State
- Dirty tracking represents changes since the **last successful persistence** — never clear dirty state or copy working edits into the "clean" snapshot until persistence returns `Ok(())`.
- Every persistence method returns `Result<_, E>`.
- Prevent destructive document transitions (switching photos, closing the window) from silently discarding failed saves until persistence succeeds or the user explicitly chooses to discard.
- When reverting a previously saved document back to default state (e.g., deleting the last Compose layer in `.rawrcomp`), still persist the update so old edits cannot resurrect on reload.

## 4. Real Fixes, Not Workarounds
- Always fix root causes instead of masking symptoms with silent fallbacks, broad `#[allow(...)]` suppressions, or ignored errors.
- If a full-resolution render, GPU readback, or directory scan cannot satisfy its contract, fail cleanly with a typed error or execute an explicit lossless fallback — never silently crop, silently fall back to a low-res thumbnail during publish/export, or prune catalog relationships after an incomplete scan.

## 5. Keep the UI Thread Responsive (`egui`)
- Never perform unbounded filesystem scans, directory-wide sidecar probes, synchronous subprocess waits, model loading, or heavy lock acquisitions inside `egui` frame/render callbacks.
- Cache cheap metadata snapshots (refreshed lazily on revision changes) and drop expensive GPU/ONNX resources outside mutexes so idle maintenance never stalls frame rendering.
- Maintain strict View → Action separation: UI panels take narrow read-only data + UI-local state and return typed `*Output` / `*Action` commands rather than mutating catalog, filesystem, or GPU state directly inside widget closures.

## 6. Give Every Background Job a Complete Lifecycle
- Every background operation must define:
  1. **Ownership & thread naming** (`std::thread::Builder::new().name("rawr-...")` or bounded worker pool).
  2. **Cancellation** (`Arc<AtomicBool>`) wired to user cancellation and application shutdown (`on_exit` / close interception).
  3. **Stale-result protection** (session tokens / revision checks on UI completions **and** conditional DB updates on persistent side effects so deleted records are never resurrected by late completions).
  4. **Explicit terminal states** (success, error, cancelled, stale) and guaranteed cleanup.
- Every subprocess invocation MUST use `rawr_platform::silent_command` + `run_command_cancellable` / `run_command_with_timeout`, concurrently draining both stdout and stderr with bounded capture so child processes can never deadlock on full pipes or leak console windows on Windows.

## 7. Validate & Bound All External Data
- Validate dimensions, pixel buffer lengths (using checked integer arithmetic), archive paths & decompression limits (rejecting `..`, absolute paths, drive prefixes, and zip bombs), ONNX tensor ranks/shapes/element counts, and cache filenames **before** allocating buffers, indexing slices, or touching the filesystem.
- Verify downloaded runtime artifacts and weights cleanly (content-type, content-length, format headers, staged extraction, and trusted checksum verification where pinned) before atomic promotion into active directories.

## 8. Respect Rendering & Export Contracts
- Preview approximations (proxy resolution, fast thumbnails) must be explicit and opted into.
- Final exports and Publish Services must honor full requested resolution, precision (16-bit pipeline, not 8-bit round-tripped), enabled AI enhancement layers, and exact snapshotted recipes — or return an actionable error.
- Never silently crop oversized images during full-resolution GPU export; validate against `max_texture_dimension_2d` upfront and return a typed error until tiled rendering is implemented.

## 9. Use Typed Domain Errors & Structured Observability
- Library crates (`rawr-core`, `rawr-platform`, `rawr-color`, `rawr-optics`, `rawr-decode`, `rawr-catalog`, `rawr-ai`, `rawr-merge`, `rawr-gpu`, `rawr-export`) must return typed `thiserror` errors carrying operation/path context, not `Result<_, String>`. Translate errors to localized user-facing text only at the `rawr-app` boundary.
- Use `tracing::{error, warn, info, debug}` with structured key-value fields. Never leave `dbg!`, `println!`, or `eprintln!` in production code (outside `build.rs` and tests).
- Never use `.unwrap()` in production code (enforced by `clippy::unwrap_used` with `allow-unwrap-in-tests = true`).
- Only use `let _ = ...` for genuinely intentional best-effort cleanup (e.g., removing a temp file or sending to an already-dropped UI progress receiver); never discard failures on durable writes, sidecar moves, or DB mutations.

## 10. Share Stable Infrastructure — Don't Copy-Paste
- **Atomic file writes**: Use `rawr_platform::fs::{atomic_write_bytes, atomic_write_with, Durability}` — never write ad-hoc `.tmp` + `remove_file` + `rename` loops that truncate or delete existing user files before replacement succeeds.
- **Subprocesses**: Use `rawr_platform::{silent_command, run_command_with_timeout, run_command_cancellable}` — never duplicate `CREATE_NO_WINDOW` or manual `try_wait()` loops.
- **Workspace crates & constants**: Reuse workspace dependencies (e.g., `half::f16` instead of hand-rolled IEEE-754 bit math) and define shared domain limits (`MAX_LOCAL_MASKS`, `MAX_SPOTS`, etc.) in one authoritative crate.

## 11. Organize Around Cohesive Responsibilities & Size Budgets
- Keep crate dependency direction acyclic and intentional (`rawr-platform` isolates OS/FFI plumbing; `rawr-core` holds pure schema/domain types; UI glue stays in `rawr-app`).
- **File size limits (production code, excluding tests)**:
  - **Target**: **≤ 600 lines** per `.rs` file.
  - **Hard cap**: **≤ 1,000 production lines** per `.rs` file (enforced by automated workspace tests). Before crossing ~800 lines, split into a directory module (`feature/mod.rs` + cohesive submodules owning their own state and invariants).
  - **Inline tests**: keep inline `#[cfg(test)] mod tests` concise (**≤ 300 lines**); move larger test suites to sibling `tests.rs` submodules or crate `tests/` integration suites.
- **Function & parameter limits**:
  - Target **≤ 80–120 lines** per function (decompose UI panels by tab/section and pipelines by stage).
  - **Zero new `#[allow(clippy::too_many_arguments)]`** (keep functions ≤ 7 parameters by grouping related inputs into borrowed context/options structs).
- Avoid generic dumping-ground files (`utils.rs`, `helpers.rs`); split by domain responsibility and state ownership.

## 12. Maintain CPU / GPU / WGSL Parity & ABI Safety
- Keep every shader in `shaders/*.wgsl` (no inline WGSL string literals in Rust source).
- Place `workgroupBarrier()` and `storageBarrier()` strictly at unconditional top-level control flow (brace depth 1) inside compute entry points for Windows DX12 WARP safety.
- Every `#[repr(C)] #[derive(Pod, Zeroable)]` GPU uniform or storage struct must have automated `size_of`, `align_of`, and `std::mem::offset_of!` layout tests verifying alignment with its WGSL definition.
- Dynamic workspace tests must cover **every** shader in `shaders/*.wgsl` and **every** UI source file in `crates/rawr-app/src/` — never rely on manually maintained hardcoded filename lists.

## 13. Persist Structured Data & Keep Localization Clean
- Domain crates should return structured descriptors/enums rather than prose sentences that the UI must reverse-parse for translation.
- Preserve legacy deserialization compatibility wherever existing `.rawr.json`, `.xmp`, `.rawrcomp`, or SQLite files depend on older formats.
- Wrap all user-facing presentation text in `tr(...)` / `tr_format!(...)` and keep widget IDs, serialized values, and technical identifiers untranslated.

## 14. Test Failure Paths & Keep CI Authoritative
- Every durability, security, concurrency, or rendering bug fix must ship with a deterministic regression test reproducing the original failure mode.
- When `RAWR_FORCE_FALLBACK_ADAPTER=1` is set (Windows WARP verification), GPU initialization failures **must fail the test** rather than silently skipping.
- Async worker tests must assert terminal completion state (never pass simply because a timeout loop exited).
- Every `unsafe` block or `unsafe impl` requires a `// SAFETY:` justification comment (enforced by `clippy::undocumented_unsafe_blocks`).
- Always pass all pre-push gates in [AGENTS.md](../AGENTS.md): `cargo fmt --all -- --check`, `RUSTFLAGS="-D warnings" cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace -- --test-threads=1`, and Windows DX12 WARP fallback tests.
