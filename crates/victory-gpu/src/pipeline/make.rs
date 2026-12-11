//! Host pipelines are made by workers, not by the title thread that first
//! records a draw with them. Translating a shader and the host driver's
//! compile take from milliseconds to seconds each (structurisation of the
//! biggest compute programs ~0.4 s, some driver compiles 3.4 s), and Grand
//! Theft Auto VI's first world frame wants over 1,200 new pipelines: made
//! on its recording threads, that frame took more than 30 s and the
//! title's GPU watchdog ended the run (decision 0007, "Pipelines made off
//! the title's threads").
//!
//! A first use queues the pipeline and waits for it within a budget per
//! frame, so the cheap ones (menus, one-off passes such as a colour-grading
//! bake) are there at once as before; past the budget a draw or dispatch
//! whose pipeline is not ready is dropped, as an untranslated one is. The
//! budget is one for all the frame's threads (`super::frame_wait`), and a
//! pipeline is waited for one budget in all: one not made within it is not
//! waited for in later frames ([`wait_within`]).
//! Pipelines a draw waits for go ahead of those started early (at the
//! title's creation, because an earlier run drew them).
//!
//! Passes over the screen have workers and a longer wait of their own (see
//! [`screen`], from Belobug 18e57db): the title fills its lighting tables
//! with such draws once, at the world's first frame.
//!
//! shortcut: the budget (half a second of waiting per title frame) is a
//! guess; a pass the title runs only once and whose pipeline takes longer
//! is lost.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use super::Shader;
use super::frame_wait::FrameWait;
use super::host::{GraphicsState, HostPipeline};
use super::screen;

/// What a host pipeline is made from, and the host pipeline once made.
pub(crate) struct Pending {
    shaders: Vec<Arc<Shader>>,
    pub(crate) graphics: Option<Box<GraphicsState>>,
    queued: AtomicBool,
    /// Whether it went into the queue of pipelines a draw waits for, and
    /// whether a worker took it (it may be in both queues).
    now: AtomicBool,
    taken: AtomicBool,
    made: OnceLock<Option<HostPipeline>>,
    /// The Metal pipeline (`VICTORY_GPU=metal`), made where `made` is.
    metal: OnceLock<Option<super::metal::MetalPipeline>>,
    /// `VICTORY_MERGE_DRAWS`: a mesh pipeline's merged-draw variant.
    merged: OnceLock<Option<super::metal::MetalPipeline>>,
    /// `VICTORY_METAL_MESH_PULL`: a mesh pipeline's pull variant.
    pull: OnceLock<Option<super::metal::PullPipeline>>,
    /// A pass over the screen (see [`screen`]).
    screen: bool,
    /// Its shader named by `VICTORY_SKIP_PIPELINES`, if one is: it has no
    /// host pipeline and is never queued.
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    pub(super) skipped_shader: Option<String>,
    /// What identifies it across runs (shader containers and state), and
    /// whether a draw has used it yet.
    pub(crate) key: String,
    used: AtomicBool,
    /// How long draws have waited for it in vain so far, in microseconds
    /// ([`wait`]: one frame's allowance in all, then it is not waited for
    /// again).
    waited_us: AtomicU64,
}

// SAFETY: D3D12 objects are free-threaded; the graphics state (whose input
// elements point into its own names) is only read after creation.
unsafe impl Send for Pending {}
// SAFETY: as above.
unsafe impl Sync for Pending {}

impl Pending {
    pub(crate) fn new(
        shaders: Vec<Arc<Shader>>,
        graphics: Option<Box<GraphicsState>>,
        skip_hashes: &[String],
    ) -> Pending {
        let key = key(&shaders, graphics.as_deref());
        #[cfg(feature = "diagnostics")]
        log("created", &key, || {
            let state = graphics.as_ref().map(|g| g.describe()).unwrap_or_default();
            format!("{shaders:?}\t{state}")
        });
        let skipped_shader = super::skipped_shader(&shaders, skip_hashes).map(str::to_owned);
        let made = OnceLock::new();
        // Publish the completed result before the pipeline can be queued.
        if skipped_shader.is_some() {
            let _ = made.set(None);
        }
        Pending {
            screen: screen::budget().is_some() && screen_pass(&shaders, graphics.as_deref()),
            key,
            shaders,
            graphics,
            queued: AtomicBool::new(false),
            now: AtomicBool::new(false),
            taken: AtomicBool::new(false),
            made,
            metal: OnceLock::new(),
            merged: OnceLock::new(),
            pull: OnceLock::new(),
            skipped_shader,
            used: AtomicBool::new(false),
            waited_us: AtomicU64::new(0),
        }
    }

    fn make(&self) {
        self.made.get_or_init(|| {
            let (started, cpu) = (Instant::now(), super::thread_cpu());
            if crate::metal::on() {
                let made = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    super::metal::MetalPipeline::new(&self.shaders, self.graphics.as_deref())
                })) {
                    Ok(m) => m,
                    Err(e) => {
                        let msg = e
                            .downcast_ref::<&str>()
                            .copied()
                            .or_else(|| e.downcast_ref::<String>().map(String::as_str))
                            .unwrap_or("?");
                        tracing::error!(shaders = ?self.shaders, panic = msg, "metal pipeline panicked");
                        None
                    }
                };
                tracing::debug!(
                    shaders = ?self.shaders,
                    ms = started.elapsed().as_millis() as u64,
                    made = made.is_some(),
                    "metal pipeline made"
                );
                let _ = self.metal.set(made);
                if super::merge_draws() && self.metal.get().is_some_and(|m| m.as_ref().is_some_and(|m| m.mesh)) {
                    let merged = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        super::metal::MetalPipeline::new_merged(&self.shaders, self.graphics.as_deref())
                    }))
                    .ok()
                    .flatten();
                    tracing::debug!(shaders = ?self.shaders, made = merged.is_some(), "metal merged-draw pipeline made");
                    let _ = self.merged.set(merged);
                }
                if super::mesh_pull()
                    && let Some(Some(base)) = self.metal.get()
                    && base.mesh
                {
                    let pull = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        super::metal::PullPipeline::new(&self.shaders, self.graphics.as_deref(), base)
                    }))
                    .ok()
                    .flatten();
                    tracing::debug!(shaders = ?self.shaders, made = pull.is_some(), "metal mesh-pull pipeline made");
                    let _ = self.pull.set(pull);
                }
                return None;
            }
            let made = HostPipeline::new(&self.shaders, self.graphics.as_deref());
            #[cfg(feature = "diagnostics")]
            log_built(&self.key);
            let (user, kernel) = super::thread_cpu_since(cpu);
            tracing::debug!(
                shaders = ?self.shaders,
                ms = started.elapsed().as_millis() as u64,
                user_ms = user,
                kernel_ms = kernel,
                "pipeline made"
            );
            made
        });
        let (lock, done) = &DONE;
        let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
        done.notify_all();
    }
}

/// Whether a pipeline is a pass over the screen (see [`screen`]): a vertex
/// shader without vertex input or depth. Mesh pipelines have no vertex input
/// either and are not meant.
fn screen_pass(shaders: &[Arc<Shader>], graphics: Option<&GraphicsState>) -> bool {
    shaders.iter().any(|s| s.stage == "vertex") && graphics.is_some_and(GraphicsState::screen_pass)
}

/// What identifies a title pipeline across runs: its shader containers
/// and graphics state.
pub(crate) fn key(shaders: &[Arc<Shader>], graphics: Option<&GraphicsState>) -> String {
    let mut key = blake3::Hasher::new();
    for s in shaders {
        key.update(s.stage.as_bytes());
        key.update(s.hash.as_bytes());
    }
    key.update(graphics.map(|g| g.describe()).unwrap_or_default().as_bytes());
    key.finalize().to_hex()[..32].to_owned()
}

/// Why a pipeline has no host pipeline (diagnostics): its shaders that do
/// not translate, else "refused" or "being made"; `None` if it has one.
#[cfg(feature = "diagnostics")]
pub(crate) fn missing(p: &Pending) -> Option<String> {
    match p.made.get() {
        Some(Some(_)) => None,
        None => Some("being made".into()),
        Some(None) => {
            let failed: Vec<String> = p
                .shaders
                .iter()
                .filter(|s| matches!(s.translated.get(), Some(None)))
                .map(|s| format!("{} {}", s.stage, s.hash))
                .collect();
            Some(if failed.is_empty() {
                format!("refused {:?}", p.shaders)
            } else {
                failed.join(" + ")
            })
        }
    }
}

/// Logs the library name of the host pipeline this thread just made or
/// loaded for `key` (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) fn log_built(key: &str) {
    if let Some((name, loaded)) = super::library::LAST.take() {
        log("built", key, || format!("{name}\t{}", if loaded { "loaded" } else { "made" }));
    }
}

/// `VICTORY_PIPELINE_LOG=<file>` (diagnostics): a line per title pipeline
/// key created (`created`, its shaders, its state as described) and first
/// drawn or dispatched with (`used`), and its host pipeline's library name
/// once made or loaded (`built`, also from the pre-build), to compare what
/// a run creates with what the pre-build makes.
#[cfg(feature = "diagnostics")]
fn log(what: &str, key: &str, rest: impl FnOnce() -> String) {
    use std::collections::HashSet;
    use std::io::Write;
    static LOG: Mutex<Option<(std::fs::File, HashSet<String>)>> = Mutex::new(None);
    static PATH: OnceLock<Option<std::ffi::OsString>> = OnceLock::new();
    let Some(path) = PATH.get_or_init(|| std::env::var_os("VICTORY_PIPELINE_LOG")) else {
        return;
    };
    let mut log = LOG.lock().unwrap_or_else(|e| e.into_inner());
    if log.is_none() {
        *log = std::fs::File::create(path).ok().map(|f| (f, HashSet::new()));
    }
    let Some((file, seen)) = log.as_mut() else { return };
    if seen.insert(format!("{what} {key}")) {
        let _ = writeln!(file, "{what}\t{key}\t{}", rest());
    }
}

/// Signalled whenever a worker has made a pipeline.
static DONE: (Mutex<()>, Condvar) = (Mutex::new(()), Condvar::new());

/// Waiting allowed per title frame, over all threads: 500 ms, or
/// `VICTORY_PIPELINE_WAIT_MS` (0 to 500). Shorter trades a frame frozen on a
/// cold compile for its draws missing until the pipeline is made.
fn budget() -> Duration {
    static MS: OnceLock<u64> = OnceLock::new();
    Duration::from_millis(*MS.get_or_init(|| {
        let ms = parse_wait_ms(std::env::var("VICTORY_PIPELINE_WAIT_MS").ok().as_deref());
        tracing::info!(ms, "VICTORY_PIPELINE_WAIT_MS: waiting allowed per frame for pipelines still being made");
        ms
    }))
}

fn parse_wait_ms(v: Option<&str>) -> u64 {
    v.and_then(|v| v.trim().parse::<u64>().ok()).map_or(500, |ms| ms.min(500))
}

/// Pipelines queued and not made yet.
static WAITING: AtomicU64 = AtomicU64::new(0);

/// Pipelines queued and not made yet (for the frame line).
pub(crate) fn waiting() -> u64 {
    WAITING.load(Ordering::Relaxed)
}

/// The host pipeline if it is made (or is made within the frame's budget);
/// queues it on first use.
pub(crate) fn ready(p: &Arc<Pending>) -> Option<&HostPipeline> {
    // Listed for an early start in later runs from its first use, made or
    // not: one a run never got made is the one it should start early.
    if !p.used.swap(true, Ordering::Relaxed) {
        super::library::note_used(&p.key);
        #[cfg(feature = "diagnostics")]
        log("used", &p.key, String::new);
    }
    if p.made.get().is_none() {
        start(p, true);
        wait(p, crate::frame::current());
    }
    p.made.get()?.as_ref()
}

/// The Metal pipeline (`VICTORY_GPU=metal`), queued on first use and waited for
/// within the per-frame budget just like [`ready`].
pub(crate) fn ready_metal(p: &Arc<Pending>) -> Option<&super::metal::MetalPipeline> {
    let _ = ready(p);
    p.metal.get()?.as_ref()
}

/// `p`'s merged-draw variant (`VICTORY_MERGE_DRAWS`), once made.
pub(crate) fn ready_merged(p: &Arc<Pending>) -> Option<&super::metal::MetalPipeline> {
    p.merged.get()?.as_ref()
}

/// `p`'s pull variant (`VICTORY_METAL_MESH_PULL`), once made.
pub(crate) fn ready_pull(p: &Arc<Pending>) -> Option<&super::metal::PullPipeline> {
    p.pull.get()?.as_ref()
}

/// Starts making `p` now, without waiting for it.
pub(crate) fn begin(p: &Arc<Pending>) {
    if !p.shaders.is_empty() {
        start(p, false);
    }
}

/// Whether `p`'s host pipeline is made (`Some(true)`), refused or not
/// translated (`Some(false)`), or not yet (`None`); never waits.
pub(crate) fn state(p: &Pending) -> Option<bool> {
    if crate::metal::on() {
        return p.made.get().map(|_| p.metal.get().is_some_and(Option::is_some));
    }
    p.made.get().map(Option::is_some)
}

/// mac: draws and dispatches left out because their pipeline was not there
/// ([`note_left_out`]), since the last [`take_left_out`]: not made yet, and
/// refused, not translated or skipped. For the Metal frame line: what the
/// short wait for pipelines (`VICTORY_PIPELINE_WAIT_MS`, [`wait_within`])
/// costs in draws is seen nowhere else. Log only.
static LEFT_OUT: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Counts a draw or dispatch left out for want of `p`'s pipeline, by
/// [`state`] (nothing for one that is made: the draw went for another
/// reason).
pub(crate) fn note_left_out(p: &Pending) {
    match state(p) {
        None => LEFT_OUT[0].fetch_add(1, Ordering::Relaxed),
        Some(false) => LEFT_OUT[1].fetch_add(1, Ordering::Relaxed),
        Some(true) => return,
    };
}

/// The draws and dispatches [`note_left_out`] counted since the last call:
/// with a pipeline not made yet, and with one refused.
pub(crate) fn take_left_out() -> [u64; 2] {
    std::array::from_fn(|i| LEFT_OUT[i].swap(0, Ordering::Relaxed))
}

/// Queues `p` for the workers: once, and once more ahead of the early
/// starts if a draw waits for it (`now`) while it is still queued.
fn start(p: &Arc<Pending>, now: bool) {
    if let Some(now) = enqueue(p, now) {
        queue(p.clone(), now);
    }
}

/// Which queue `p` goes into now (true: the one draws wait for), if any.
fn enqueue(p: &Pending, now: bool) -> Option<bool> {
    let first = !p.queued.swap(true, Ordering::Relaxed);
    if first {
        PEAK.fetch_max(WAITING.fetch_add(1, Ordering::Relaxed) + 1, Ordering::Relaxed);
        if p.screen {
            screen::queued();
        }
    }
    let ahead = now && !p.now.swap(true, Ordering::Relaxed);
    (first || ahead && !p.taken.load(Ordering::Relaxed)).then_some(ahead)
}

/// At the title's creation of a pipeline: starts it at once if an earlier
/// run drew with it (during loading, so the world's first frames find it).
pub(crate) fn early(p: &Arc<Pending>) {
    super::library::note_created(&p.key);
    if p.made.get().is_none() && !p.shaders.is_empty() && super::library::wanted_early(&p.key) {
        super::library::EARLY.fetch_add(1, Ordering::Relaxed);
        start(p, false);
    }
}

/// Waits for `p` while frame `frame` has budget left.
fn wait(p: &Pending, frame: u64) {
    if p.screen && wait_long(p) {
        return;
    }
    static FRAME: FrameWait = FrameWait::new();
    wait_within(p, frame, budget(), &FRAME);
}

/// [`wait`] with the waiting a frame is `allowed` and the frames' waiting so
/// far given (`frames`); how long this thread waited.
///
/// The frame's allowance is one for all its threads, taken before the wait
/// and not counted after it (`super::frame_wait`): threads that wait side
/// by side end together. And a pipeline is waited for one allowance in all,
/// over every frame and thread: one that is still not made after that (a
/// compile that takes seconds, or never ends) is not waited for again, and
/// its draws are left out until a worker has made it, where each frame
/// waited its whole allowance for it anew before.
fn wait_within(p: &Pending, frame: u64, allowed: Duration, frames: &FrameWait) -> Duration {
    let own = allowed.saturating_sub(Duration::from_micros(p.waited_us.load(Ordering::Relaxed)));
    if own.is_zero() {
        return Duration::ZERO;
    }
    let started = Instant::now();
    let Some(left) = frames.enter(frame, started, allowed) else {
        return Duration::ZERO;
    };
    let left = left.min(own);
    {
        let (lock, done) = &DONE;
        let mut held = lock.lock().unwrap_or_else(|e| e.into_inner());
        while p.made.get().is_none() {
            let rest = left.saturating_sub(started.elapsed());
            if rest.is_zero() {
                break;
            }
            held = done
                .wait_timeout(held, rest)
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
    }
    let ended = Instant::now();
    let waited = ended.saturating_duration_since(started);
    if p.made.get().is_none() {
        p.waited_us.fetch_add(waited.as_micros() as u64, Ordering::Relaxed);
        if own <= waited {
            tracing::debug!(shaders = ?p.shaders, ms = allowed.as_millis() as u64, "a pipeline was not made within the waiting allowed; not waited for again");
        }
    }
    // The frame line's `pipeline_wait`: how long the frame was held up, counted
    // once for the threads that waited together.
    if let Some(held_up) = frames.leave(frame, ended)
        && crate::metal::on()
    {
        crate::metal::waits::add(crate::metal::waits::Wait::Pipeline, held_up);
    }
    waited
}

/// A screen pass's own wait (see [`screen`]): for `p`, to the end of the
/// time screen passes have before the next present. False if none is left,
/// and `p` waits as the others do.
fn wait_long(p: &Pending) -> bool {
    let Some(left) = screen::left(crate::queue::presented()) else {
        return false;
    };
    let started = Instant::now();
    let (lock, done) = &DONE;
    let mut held = lock.lock().unwrap_or_else(|e| e.into_inner());
    while p.made.get().is_none() {
        let rest = left.saturating_sub(started.elapsed());
        if rest.is_zero() {
            break;
        }
        held = done
            .wait_timeout(held, rest)
            .unwrap_or_else(|e| e.into_inner())
            .0;
    }
    drop(held);
    let made = p.made.get().is_some();
    if !made {
        screen::ran_out();
    }
    let ms = started.elapsed().as_millis() as u64;
    if ms >= 100 {
        tracing::info!(shaders = ?p.shaders, ms, made, "waited for a screen-pass pipeline");
    }
    true
}

/// Pipelines for the workers: those draws wait for, then those started
/// early. The second pair is the screen passes' (see [`screen`]).
type Queues = (Mutex<[VecDeque<Arc<Pending>>; 2]>, Condvar);
static QUEUES: [Queues; 2] = [
    (Mutex::new([VecDeque::new(), VecDeque::new()]), Condvar::new()),
    (Mutex::new([VecDeque::new(), VecDeque::new()]), Condvar::new()),
];

/// Hands `p` to the workers (half the logical processors, 2 to 8, and
/// [`screen::WORKERS`] for screen passes), started on first use.
fn queue(p: Arc<Pending>, now: bool) {
    static WORKERS: [OnceLock<usize>; 2] = [const { OnceLock::new() }; 2];
    let kind = usize::from(p.screen);
    let workers = *WORKERS[kind].get_or_init(|| {
        let n = if p.screen {
            tracing::info!(
                workers = screen::WORKERS,
                wait_s = screen::budget().map_or(0, |b| b.as_secs()),
                "screen-pass pipelines have workers and a wait of their own"
            );
            screen::WORKERS
        } else {
            let max_workers = if crate::metal::on() { 12 } else { 8 };
            std::thread::available_parallelism().map_or(2, |n| (n.get() * 2 / 3).clamp(2, max_workers))
        };
        let name = if p.screen { "victory-pipelines-screen" } else { "victory-pipelines" };
        (0..n)
            .filter(|i| {
                let spawned = std::thread::Builder::new()
                    .name(format!("{name}-{i}"))
                    .spawn(move || work(kind));
                if let Err(e) = &spawned {
                    tracing::warn!(error = %e, "no pipeline worker");
                }
                spawned.is_ok()
            })
            .count()
    });
    if workers == 0 {
        // No worker: made here instead.
        if !p.taken.swap(true, Ordering::Relaxed) {
            p.make();
            WAITING.fetch_sub(1, Ordering::Relaxed);
            if p.screen {
                screen::made();
            }
        }
        return;
    }
    let (lock, work) = &QUEUES[kind];
    lock.lock().unwrap_or_else(|e| e.into_inner())[usize::from(!now)].push_back(p);
    work.notify_one();
}

/// `VICTORY_PIPELINE_WAITED_FAST=1`: a background worker (below normal, so
/// early starts leave the title's threads alone) makes a pipeline a draw waits
/// for at `THREAD_PRIORITY_HIGHEST` and drops back after it. A Wine thread's
/// Mach priority decides its core kind on Apple silicon. Off by default.
fn waited_fast() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("VICTORY_PIPELINE_WAITED_FAST").is_ok_and(|v| v == "1");
        if on {
            tracing::info!("VICTORY_PIPELINE_WAITED_FAST: pipelines a draw waits for are made at THREAD_PRIORITY_HIGHEST");
        }
        on
    })
}

/// Sets the calling thread's Windows priority.
fn set_priority(priority: windows::Win32::System::Threading::THREAD_PRIORITY) {
    // SAFETY: a plain call on our own thread.
    unsafe {
        use windows::Win32::System::Threading::*;
        let _ = SetThreadPriority(GetCurrentThread(), priority);
    }
}

/// A worker: makes queued pipelines (the screen passes if `kind` is 1, else
/// the others), those draws wait for first, and saves the cache when idle
/// (first uses of pipelines made before).
fn work(kind: usize) {
    // Keep non-screen background workers below the title's threads, but leave
    // screen-pass workers (kind == 1) at normal priority on Metal to prevent
    // priority inversion while the render thread waits for a pipeline.
    if kind == 0 || !crate::metal::on() {
        // SAFETY: a plain call on our own thread.
        unsafe {
            use windows::Win32::System::Threading::*;
            let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
        }
    }
    let (lock, work) = &QUEUES[kind];
    loop {
        let p = {
            let mut queues = lock.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if let Some(p) = queues.iter_mut().find_map(VecDeque::pop_front) {
                    break p;
                }
                let (held, waited) = work
                    .wait_timeout(queues, Duration::from_secs(20))
                    .unwrap_or_else(|e| e.into_inner());
                queues = held;
                if waited.timed_out() {
                    drop(queues);
                    super::library::save(false);
                    queues = lock.lock().unwrap_or_else(|e| e.into_inner());
                }
            }
        };
        if p.taken.swap(true, Ordering::Relaxed) {
            continue; // its other queue entry
        }
        // A pipeline a draw waits for is made at THREAD_PRIORITY_HIGHEST (`waited_fast`), so the
        // below-normal worker does not keep the title's frame waiting from an efficiency core.
        let raised = kind == 0 && p.now.load(Ordering::Relaxed) && waited_fast();
        if raised {
            set_priority(windows::Win32::System::Threading::THREAD_PRIORITY_HIGHEST);
        }
        p.make();
        if raised {
            set_priority(windows::Win32::System::Threading::THREAD_PRIORITY_BELOW_NORMAL);
        }
        if p.screen {
            screen::made();
        }
        if WAITING.fetch_sub(1, Ordering::Relaxed) == 1 {
            drained();
        } else {
            super::library::save(false);
        }
    }
}

/// The most pipelines waiting at once since the workers last ran out.
static PEAK: AtomicU64 = AtomicU64::new(0);

/// The workers ran out of work: logged after a batch of 10 or more, and
/// the cache saved (at most every 20 s).
fn drained() {
    use super::library::{EARLY, LOADED, MADE};
    if PEAK.swap(0, Ordering::Relaxed) >= 10 {
        tracing::info!(
            made = MADE.load(Ordering::Relaxed),
            loaded = LOADED.load(Ordering::Relaxed),
            started_early = EARLY.load(Ordering::Relaxed),
            screen_passes = screen::total(),
            "host pipelines all made"
        );
    }
    super::library::save(false);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An early start is queued once; a draw waiting for it puts it ahead,
    /// once, unless a worker has taken it.
    #[test]
    fn draws_go_ahead_of_early_starts() {
        let p = Pending::new(
            Vec::new(),
            None,
            &[],
        );
        assert_eq!(enqueue(&p, false), Some(false));
        assert_eq!(enqueue(&p, false), None);
        assert_eq!(enqueue(&p, true), Some(true));
        assert_eq!(enqueue(&p, true), None);
        let q = Pending::new(
            Vec::new(),
            None,
            &[],
        );
        assert_eq!(enqueue(&q, false), Some(false));
        q.taken.store(true, Ordering::Relaxed);
        assert_eq!(enqueue(&q, true), None);
        let r = Pending::new(
            Vec::new(),
            None,
            &[],
        );
        assert_eq!(enqueue(&r, true), Some(true));
        assert_eq!(enqueue(&r, false), None);
        // Counted as waiting by `enqueue`, never handed to a worker.
        WAITING.fetch_sub(3, Ordering::Relaxed);
    }

    /// A first use queues the pipeline and, within the budget, gets the
    /// worker's answer (here: no host pipeline for no shaders).
    #[test]
    fn first_use_is_made_by_a_worker() {
        let p = Arc::new(Pending::new(
            Vec::new(),
            None,
            &[],
        ));
        assert!(ready(&p).is_none());
        assert!(p.queued.load(Ordering::Relaxed));
        let started = Instant::now();
        while p.made.get().is_none() && started.elapsed() < Duration::from_secs(10) {
            std::thread::yield_now();
        }
        assert!(matches!(p.made.get(), Some(None)));
    }

    /// A pipeline no worker makes (never queued here) is waited for one
    /// allowance in all, and then never again: not in a later frame, whose
    /// allowance stays whole for the others. A frame whose allowance is
    /// used up waits for no pipeline.
    #[test]
    fn a_pipeline_not_made_in_time_is_not_waited_for_again() {
        let never = || Pending::new(Vec::new(), None, &[]);
        let (stuck, other) = (never(), never());
        let frames = FrameWait::new();
        let allowed = Duration::from_millis(30);
        let waited = wait_within(&stuck, 5, allowed, &frames);
        assert!(waited >= allowed, "the whole allowance: {waited:?}");
        assert!(stuck.made.get().is_none());
        // Frame 5 has none left, for any pipeline.
        assert_eq!(wait_within(&other, 5, allowed, &frames), Duration::ZERO);
        assert_eq!(other.waited_us.load(Ordering::Relaxed), 0);
        // Frame 6 has its own, but not for the one that had its turn.
        assert_eq!(wait_within(&stuck, 6, allowed, &frames), Duration::ZERO);
        assert_eq!(frames.enter(6, Instant::now(), allowed), Some(allowed), "frame 6's allowance is untouched");
        assert!(frames.leave(6, Instant::now()).is_some());
        // No waiting allowed at all (`VICTORY_PIPELINE_WAIT_MS=0`): none.
        assert_eq!(wait_within(&other, 7, Duration::ZERO, &frames), Duration::ZERO);
    }

    /// A draw left out is counted by what its pipeline is: not made yet,
    /// or refused (here: made from no shaders); one that is made, not at all.
    #[test]
    fn draws_left_out_are_counted_by_the_pipelines_state() {
        // (Other tests count none: only these.)
        let _ = take_left_out();
        let p = Pending::new(Vec::new(), None, &[]);
        note_left_out(&p);
        note_left_out(&p);
        assert_eq!(take_left_out(), [2, 0], "not made yet");
        p.make();
        assert_eq!(state(&p), Some(false));
        note_left_out(&p);
        assert_eq!(take_left_out(), [0, 1], "refused");
        assert_eq!(take_left_out(), [0, 0], "taken");
    }

    /// A pipeline made while a draw waits for it ends the wait, and what
    /// the frame did not use is left for the next wait in it.
    #[test]
    fn a_wait_ends_when_the_pipeline_is_made() {
        let p = Arc::new(Pending::new(Vec::new(), None, &[]));
        let frames = FrameWait::new();
        let allowed = Duration::from_secs(20);
        let maker = {
            let p = p.clone();
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(20));
                p.make();
            })
        };
        let waited = wait_within(&p, 9, allowed, &frames);
        maker.join().unwrap();
        assert!(p.made.get().is_some());
        assert!(waited < Duration::from_secs(10), "not the whole allowance: {waited:?}");
        assert_eq!(p.waited_us.load(Ordering::Relaxed), 0, "a wait that was met is not held against it");
        let left = frames.enter(9, Instant::now(), allowed).expect("some left");
        assert!(left > Duration::from_secs(10) && left <= allowed, "{left:?}");
        assert!(frames.leave(9, Instant::now()).is_some());
    }

    /// A vertex shader with no vertex input and no depth is a pass over the
    /// screen; a mesh pipeline with the same state is not, nor is a
    /// pipeline without graphics state.
    #[test]
    fn screen_passes_are_told_apart() {
        use windows::Win32::Graphics::Direct3D12::D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        let shader = |stage| {
            Arc::new(Shader {
                stage,
                hash: "0123456789abcdef".into(),
                full_hash: [0; 32],
                size: 0,
                container: Mutex::new(Vec::new()),
                translated: OnceLock::new(),
                spilled: OnceLock::new(),
                options: None,
            })
        };
        let mut state = GraphicsState::default();
        assert!(!state.screen_pass());
        state.topology = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        assert!(state.screen_pass());
        assert!(screen_pass(&[shader("vertex"), shader("pixel")], Some(&state)));
        assert!(!screen_pass(&[shader("mesh"), shader("pixel")], Some(&state)));
        assert!(!screen_pass(&[shader("vertex"), shader("pixel")], None));
        assert!(!screen_pass(&[shader("compute")], None));
    }

    /// In every build, not only with diagnostics.
    #[test]
    fn skipped_pipeline_stays_off_the_queue() {
        let hashes = crate::pipeline::parse_skip_hashes(" 0123456789ABCDEF ");
        let shader = Arc::new(Shader {
            stage: "compute",
            hash: "0123456789abcdef".into(),
            #[cfg(windows)]
            full_hash: [0; 32],
            size: 0,
            container: Mutex::new(Vec::new()),
            translated: OnceLock::new(),
            spilled: OnceLock::new(),
            options: None,
        });
        let cold = Arc::new(Pending::new(vec![shader.clone()], None, &hashes));
        let warm = Arc::new(Pending::new(vec![shader.clone()], None, &hashes));
        assert!(ready(&cold).is_none());
        crate::pipeline::library::note_used(&warm.key);
        early(&warm);
        assert_eq!(
            (
                cold.queued.load(Ordering::Relaxed),
                warm.queued.load(Ordering::Relaxed)
            ),
            (false, false)
        );
        assert!(matches!(cold.made.get(), Some(None)));
        assert!(matches!(warm.made.get(), Some(None)));
        assert!(shader.translated.get().is_none());
    }
}

#[cfg(test)]
mod wait_ms_tests {
    #[test]
    fn parse_wait_ms() {
        assert_eq!(super::parse_wait_ms(None), 500);
        assert_eq!(super::parse_wait_ms(Some("50")), 50);
        assert_eq!(super::parse_wait_ms(Some("0")), 0);
        assert_eq!(super::parse_wait_ms(Some("9000")), 500);
        assert_eq!(super::parse_wait_ms(Some("x")), 500);
    }
}
