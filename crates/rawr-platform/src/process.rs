//! Cross-platform subprocess execution with process-tree ownership, concurrent
//! bounded pipe draining, deadlines, cooperative cancellation, and propagated capture errors.

use std::collections::VecDeque;
use std::io::{self, Read};
use std::process::{Child, Command, Output, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::time::{Duration, Instant};

/// Default upper bound (64 MiB) on retained stdout/stderr bytes per stream when using
/// [`CommandRunOptions::with_timeout`], preventing unbounded memory growth while remaining
/// large enough for full 4K FFmpeg RGBA frame extraction (`3840x2160x4 ≈ 33 MiB`).
pub const DEFAULT_MAX_OUTPUT_BYTES: usize = 64 * 1024 * 1024;

/// Constructs a [`Command`] with `stdin` set to null and `CREATE_NO_WINDOW` on Windows so
/// background probes and media helpers never flash console windows.
pub fn silent_command(program: &str) -> Command {
    let mut cmd = Command::new(program);
    cmd.stdin(Stdio::null());
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    cmd
}

/// Execution policy for [`run_command_cancellable`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CommandRunOptions {
    /// Maximum wall-clock duration before killing and reaping the child process tree.
    pub timeout: Duration,
    /// Optional cap on retained stdout bytes. When `Some(cap)`, the pipe is still drained
    /// continuously to EOF (preventing pipe-buffer deadlocks) while keeping only the last
    /// `cap` bytes. Pass `None` only when explicitly opting into unbounded stdout capture.
    pub max_stdout_bytes: Option<usize>,
    /// Optional cap on retained stderr bytes (draining continuously and retaining tail bytes).
    pub max_stderr_bytes: Option<usize>,
}

impl CommandRunOptions {
    /// Bounded capture ([`DEFAULT_MAX_OUTPUT_BYTES`] per stream) with the given wall-clock `timeout`.
    pub fn with_timeout(timeout: Duration) -> Self {
        Self {
            timeout,
            max_stdout_bytes: Some(DEFAULT_MAX_OUTPUT_BYTES),
            max_stderr_bytes: Some(DEFAULT_MAX_OUTPUT_BYTES),
        }
    }

    /// Unbounded stdout/stderr capture with the given wall-clock `timeout`.
    pub fn unbounded(timeout: Duration) -> Self {
        Self {
            timeout,
            max_stdout_bytes: None,
            max_stderr_bytes: None,
        }
    }
}

pub(crate) fn drain_pipe_bounded(
    mut pipe: impl Read,
    max_bytes: Option<usize>,
) -> io::Result<Vec<u8>> {
    let mut chunk = [0u8; 8192];
    match max_bytes {
        None => {
            let mut out = Vec::new();
            pipe.read_to_end(&mut out)?;
            Ok(out)
        }
        Some(0) => {
            loop {
                match pipe.read(&mut chunk) {
                    Ok(0) => break,
                    Ok(_) => {}
                    Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                    Err(err) => return Err(err),
                }
            }
            Ok(Vec::new())
        }
        Some(cap) => {
            let mut ring = VecDeque::with_capacity(cap.min(64 * 1024));
            loop {
                match pipe.read(&mut chunk) {
                    Ok(0) => break,
                    Ok(n) => {
                        let slice = &chunk[..n];
                        if slice.len() >= cap {
                            ring.clear();
                            ring.extend(&slice[slice.len() - cap..]);
                        } else {
                            let overflow =
                                ring.len().saturating_add(slice.len()).saturating_sub(cap);
                            if overflow > 0 {
                                ring.drain(..overflow);
                            }
                            ring.extend(slice);
                        }
                    }
                    Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                    Err(err) => return Err(err),
                }
            }
            Ok(ring.into_iter().collect())
        }
    }
}

#[cfg(target_os = "windows")]
mod tree {
    use super::*;
    use std::ffi::c_void;
    use std::os::windows::io::AsRawHandle;

    #[allow(unsafe_code)]
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn CreateJobObjectW(lp_job_attributes: *const c_void, lp_name: *const u16) -> *mut c_void;
        fn AssignProcessToJobObject(h_job: *mut c_void, h_process: *mut c_void) -> i32;
        fn TerminateJobObject(h_job: *mut c_void, u_exit_code: u32) -> i32;
        fn CloseHandle(h_object: *mut c_void) -> i32;
    }

    pub(super) struct ProcessTreeGuard {
        job: *mut c_void,
        assigned: bool,
        terminate_on_drop: bool,
    }

    impl ProcessTreeGuard {
        pub(super) fn prepare_command(_cmd: &mut Command) {}

        #[allow(unsafe_code)]
        pub(super) fn attach(child: &mut Child) -> io::Result<Self> {
            // SAFETY: Creates an anonymous Win32 job object with default security attributes.
            let job = unsafe { CreateJobObjectW(std::ptr::null(), std::ptr::null()) };
            if job.is_null() {
                let err = io::Error::last_os_error();
                let _ = child.kill();
                let _ = child.wait();
                return Err(err);
            }
            // SAFETY: `job` is a valid Job handle and `child.as_raw_handle()` is a valid process handle.
            let assigned = unsafe { AssignProcessToJobObject(job, child.as_raw_handle()) } != 0;
            if !assigned {
                let err = io::Error::last_os_error();
                // SAFETY: `job` was created above and is not stored anywhere else.
                unsafe {
                    let _ = CloseHandle(job);
                }
                let _ = child.kill();
                let _ = child.wait();
                return Err(err);
            }
            Ok(Self {
                job,
                assigned: true,
                terminate_on_drop: true,
            })
        }

        #[allow(unsafe_code)]
        pub(super) fn terminate_and_reap(&mut self, child: &mut Child) {
            if self.assigned && !self.job.is_null() {
                // SAFETY: `self.job` is a live Job handle owned by `self`.
                unsafe {
                    let _ = TerminateJobObject(self.job, 1);
                }
            }
            let _ = child.kill();
            let _ = child.wait();
            self.terminate_on_drop = false;
        }

        pub(super) fn disarm(&mut self) {
            self.terminate_on_drop = false;
        }
    }

    impl Drop for ProcessTreeGuard {
        #[allow(unsafe_code)]
        fn drop(&mut self) {
            if !self.job.is_null() {
                if self.terminate_on_drop && self.assigned {
                    // SAFETY: `self.job` is owned exclusively by `self` and valid until `CloseHandle`.
                    unsafe {
                        let _ = TerminateJobObject(self.job, 1);
                    }
                }
                // SAFETY: `self.job` was returned by `CreateJobObjectW` and is closed exactly once here.
                unsafe {
                    let _ = CloseHandle(self.job);
                }
                self.job = std::ptr::null_mut();
            }
        }
    }
}

#[cfg(unix)]
mod tree {
    use super::*;
    use std::os::unix::process::CommandExt;

    pub(super) struct ProcessTreeGuard {
        pid: u32,
        terminate_on_drop: bool,
    }

    impl ProcessTreeGuard {
        pub(super) fn prepare_command(cmd: &mut Command) {
            cmd.process_group(0);
        }

        pub(super) fn attach(child: &mut Child) -> io::Result<Self> {
            Ok(Self {
                pid: child.id(),
                terminate_on_drop: true,
            })
        }

        #[allow(unsafe_code)]
        fn kill_group(pid: u32) {
            if let Ok(pgid) = i32::try_from(pid)
                && pgid > 0
            {
                unsafe extern "C" {
                    fn kill(pid: i32, sig: i32) -> i32;
                }
                const SIGKILL: i32 = 9;
                // SAFETY: `pgid > 0` refers to the dedicated process group created via
                // `CommandExt::process_group(0)` for this child.
                unsafe {
                    let _ = kill(-pgid, SIGKILL);
                }
            }
        }

        pub(super) fn terminate_and_reap(&mut self, child: &mut Child) {
            Self::kill_group(self.pid);
            let _ = child.kill();
            let _ = child.wait();
            self.terminate_on_drop = false;
        }

        pub(super) fn disarm(&mut self) {
            self.terminate_on_drop = false;
        }
    }

    impl Drop for ProcessTreeGuard {
        fn drop(&mut self) {
            if self.terminate_on_drop {
                Self::kill_group(self.pid);
            }
        }
    }
}

#[cfg(not(any(target_os = "windows", unix)))]
mod tree {
    use super::*;

    pub(super) struct ProcessTreeGuard;

    impl ProcessTreeGuard {
        pub(super) fn prepare_command(_cmd: &mut Command) {}
        pub(super) fn attach(_child: &mut Child) -> io::Result<Self> {
            Ok(Self)
        }
        pub(super) fn terminate_and_reap(&mut self, child: &mut Child) {
            let _ = child.kill();
            let _ = child.wait();
        }
        pub(super) fn disarm(&mut self) {}
    }
}

type PipeReaderHandle = (
    mpsc::Receiver<io::Result<Vec<u8>>>,
    std::thread::JoinHandle<()>,
);

fn spawn_pipe_reader<R: Read + Send + 'static>(
    name: &str,
    pipe: Option<R>,
    max_bytes: Option<usize>,
) -> io::Result<PipeReaderHandle> {
    let (tx, rx) = mpsc::channel();
    let handle = std::thread::Builder::new()
        .name(name.to_owned())
        .spawn(move || {
            let result = match pipe {
                Some(p) => drain_pipe_bounded(p, max_bytes),
                None => Ok(Vec::new()),
            };
            let _ = tx.send(result);
        })?;
    Ok((rx, handle))
}

fn collect_pipe_result(
    stream_name: &str,
    rx: &mpsc::Receiver<io::Result<Vec<u8>>>,
    deadline: Instant,
) -> io::Result<Vec<u8>> {
    let wait = deadline.saturating_duration_since(Instant::now());
    match rx.recv_timeout(wait) {
        Ok(res) => res,
        Err(mpsc::RecvTimeoutError::Timeout) => Err(io::Error::new(
            io::ErrorKind::TimedOut,
            format!("subprocess {stream_name} pipe remained open after child exit"),
        )),
        Err(mpsc::RecvTimeoutError::Disconnected) => Err(io::Error::other(format!(
            "subprocess {stream_name} reader thread terminated unexpectedly"
        ))),
    }
}

fn join_pipe_reader_bounded(
    rx: &mpsc::Receiver<io::Result<Vec<u8>>>,
    handle: std::thread::JoinHandle<()>,
    timeout: Duration,
) {
    // Wait up to `timeout` for the pipe reader to observe EOF after process-tree termination
    // before joining so an unexpected unmanaged pipe holder can never deadlock the caller.
    if rx.recv_timeout(timeout).is_ok() {
        let _ = handle.join();
    }
}

/// Runs `cmd` capturing stdout and stderr while enforcing a wall-clock `timeout`.
///
/// Convenience wrapper around [`run_command_cancellable`] using bounded default capture.
pub fn run_command_with_timeout(cmd: &mut Command, timeout: Duration) -> io::Result<Output> {
    run_command_cancellable(cmd, CommandRunOptions::with_timeout(timeout), None)
}

/// Runs `cmd` concurrently draining stdout and stderr on dedicated reader threads while
/// enforcing both `opts.timeout` and cooperative `cancel` checks.
///
/// Guarantees:
/// - Both pipes are drained continuously so verbose children can never deadlock on full OS
///   pipe buffers, even when `max_stdout_bytes` / `max_stderr_bytes` bound retained memory.
/// - Reader thread spawn errors, pipe I/O errors, and lingering inherited-pipe timeouts are
///   propagated rather than silently returning empty output as success.
/// - On cancellation, timeout, or lingering inherited pipes, terminates and reaps the owned
///   child process tree (Win32 Job Object on Windows; dedicated process group on Unix).
pub fn run_command_cancellable(
    cmd: &mut Command,
    opts: CommandRunOptions,
    cancel: Option<&AtomicBool>,
) -> io::Result<Output> {
    if cancel.is_some_and(|flag| flag.load(Ordering::Acquire)) {
        return Err(io::Error::new(
            io::ErrorKind::Interrupted,
            "subprocess cancelled before launch",
        ));
    }

    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    tree::ProcessTreeGuard::prepare_command(cmd);
    let mut child = cmd.spawn()?;
    let mut tree_guard = tree::ProcessTreeGuard::attach(&mut child)?;

    let stdout_pipe = child.stdout.take();
    let stderr_pipe = child.stderr.take();

    let (stdout_rx, stdout_handle) =
        match spawn_pipe_reader("rawr-cmd-stdout", stdout_pipe, opts.max_stdout_bytes) {
            Ok(pair) => pair,
            Err(err) => {
                tree_guard.terminate_and_reap(&mut child);
                return Err(err);
            }
        };
    let (stderr_rx, stderr_handle) =
        match spawn_pipe_reader("rawr-cmd-stderr", stderr_pipe, opts.max_stderr_bytes) {
            Ok(pair) => pair,
            Err(err) => {
                tree_guard.terminate_and_reap(&mut child);
                join_pipe_reader_bounded(&stdout_rx, stdout_handle, Duration::from_secs(2));
                return Err(err);
            }
        };

    let deadline = Instant::now() + opts.timeout;
    let mut poll_sleep = Duration::from_millis(2);

    let status = loop {
        if cancel.is_some_and(|flag| flag.load(Ordering::Acquire)) {
            tree_guard.terminate_and_reap(&mut child);
            join_pipe_reader_bounded(&stdout_rx, stdout_handle, Duration::from_secs(2));
            join_pipe_reader_bounded(&stderr_rx, stderr_handle, Duration::from_secs(2));
            return Err(io::Error::new(
                io::ErrorKind::Interrupted,
                "subprocess cancelled",
            ));
        }

        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) => {
                let now = Instant::now();
                if now >= deadline {
                    tree_guard.terminate_and_reap(&mut child);
                    join_pipe_reader_bounded(&stdout_rx, stdout_handle, Duration::from_secs(2));
                    join_pipe_reader_bounded(&stderr_rx, stderr_handle, Duration::from_secs(2));
                    return Err(io::Error::new(
                        io::ErrorKind::TimedOut,
                        format!(
                            "subprocess timed out after {:.1}s",
                            opts.timeout.as_secs_f64()
                        ),
                    ));
                }
                let remaining = deadline.saturating_duration_since(now);
                std::thread::sleep(poll_sleep.min(remaining));
                poll_sleep = (poll_sleep * 2).min(Duration::from_millis(25));
            }
            Err(err) => {
                tree_guard.terminate_and_reap(&mut child);
                join_pipe_reader_bounded(&stdout_rx, stdout_handle, Duration::from_secs(2));
                join_pipe_reader_bounded(&stderr_rx, stderr_handle, Duration::from_secs(2));
                return Err(err);
            }
        }
    };

    // Once the direct child exits, wait up to the remaining command deadline (bounded to at
    // most 2s once exited, or at least 200ms if the child exited right at the deadline) for
    // buffered OS pipes to flush EOF. If an inherited grandchild holds pipes open past that
    // window, terminate the owned process tree and propagate `TimedOut` rather than returning
    // truncated/empty output as `Ok`.
    let now = Instant::now();
    let remaining = deadline.saturating_duration_since(now);
    let eof_window = remaining.clamp(Duration::from_millis(200), Duration::from_secs(2));
    let pipe_deadline = now + eof_window;

    let stdout_res = collect_pipe_result("stdout", &stdout_rx, pipe_deadline);
    let stderr_res = if stdout_res.is_ok() {
        collect_pipe_result("stderr", &stderr_rx, pipe_deadline)
    } else {
        Ok(Vec::new())
    };

    match (stdout_res, stderr_res) {
        (Ok(stdout), Ok(stderr)) => {
            tree_guard.disarm();
            let _ = stdout_handle.join();
            let _ = stderr_handle.join();
            Ok(Output {
                status,
                stdout,
                stderr,
            })
        }
        (Err(err), _) | (_, Err(err)) => {
            tree_guard.terminate_and_reap(&mut child);
            join_pipe_reader_bounded(&stdout_rx, stdout_handle, Duration::from_secs(2));
            join_pipe_reader_bounded(&stderr_rx, stderr_handle, Duration::from_secs(2));
            Err(err)
        }
    }
}
