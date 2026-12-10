//! mac: why barriers are recorded and how many a wave planner could leave
//! out (`VICTORY_GPU=metal`). Log only: nothing recorded or run changes.
//!
//! In a concurrent compute encoder (`VICTORY_METAL_SERIAL_COMPUTE=0`) every
//! `Kind::Barrier` between two dispatches is a memory barrier that ends the
//! dispatches' overlap, so each one that is not needed costs GPU time.
//!
//! - "metal barriers (5 s)", with `VICTORY_METAL_GPU_TIMES` set or the dry
//!   run on: the title's barrier calls (`crate::list::metal::barrier`) by
//!   what they recorded (nothing, a barrier for resources it names, one for
//!   none), the calls of the last kind by reason (a call may have several),
//!   the barriers recorded for other commands (the console's pipeline sync,
//!   whole-texture copies, texture copy-back at a segment's close), and the
//!   `Kind::Barrier` commands asked for and recorded (one after another is
//!   one).
//! - "metal wave dry run (5 s)", with `VICTORY_METAL_WAVE_DRY_RUN=1` (off by
//!   default): what a planner of compute waves would do with the barriers
//!   that stand between two compute dispatches with nothing else between
//!   (`Stream::dry_gap`). A wave is the dispatches since the last barrier
//!   the planner kept; a barrier is kept where the dispatch after it reads
//!   or writes what the wave wrote, or writes what it read ([`Wave`]), in
//!   the domains (buffers, textures) where they do, and is left out
//!   otherwise (remembered: a later dispatch of the wave that conflicts
//!   still gets it). The accesses are read as the other fork's planner reads
//!   them (`Recording::wave_dry_dispatch`: root views and table slots by GPU
//!   address range or title resource, the rest unknown), with no barrier
//!   held back for a resource it names.
//!
//!   Two counts, as this translator does not say everything that one's
//!   does (which domains a program reaches through the heap, whether one
//!   that binds the page bitmap writes title memory): the cautious one
//!   takes every such program to write any buffer, and a null root view to
//!   be any buffer; the hopeful one takes them to write none. What a port
//!   of the planner saves lies between the two.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

/// `VICTORY_METAL_WAVE_DRY_RUN=1`: the dry run of compute waves.
pub(crate) fn wave_dry() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("VICTORY_METAL_WAVE_DRY_RUN").is_ok_and(|v| v.trim() == "1");
        if on {
            tracing::info!("VICTORY_METAL_WAVE_DRY_RUN=1: compute dispatches' accesses are read and the barriers between them counted (log only)");
        }
        on
    })
}

/// Whether the barrier counts are kept and logged.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_METAL_GPU_TIMES").is_some() || wave_dry())
}

/// Why a barrier call recorded a barrier for no resource (bits).
pub(crate) mod why {
    /// No barrier in the call (`count` 0 or no list).
    pub(crate) const COUNT_ZERO: u32 = 1 << 0;
    /// The enhanced call (`Barrier` of barrier groups), recorded as one for no resource.
    pub(crate) const BARRIER_GROUPS: u32 = 1 << 1;
    /// An aliasing barrier.
    pub(crate) const ALIASING: u32 = 1 << 2;
    /// An unordered-access barrier that names no resource.
    pub(crate) const UAV_NULL: u32 = 1 << 3;
    /// A transition that names no resource.
    pub(crate) const TRANSITION_NULL: u32 = 1 << 4;
    /// A depth texture going to or from unordered access: its twin is synced.
    pub(crate) const DEPTH_TWIN: u32 = 1 << 5;
    /// `VICTORY_METAL_ENHANCED_BARRIERS`: a global barrier of a group that is not a no-op.
    pub(crate) const GROUP_GLOBAL: u32 = 1 << 6;
    /// A texture barrier of a group that names no texture.
    pub(crate) const GROUP_NO_TEXTURE: u32 = 1 << 7;
    /// A group of a kind not known.
    pub(crate) const GROUP_UNKNOWN: u32 = 1 << 8;
}
const WHYS: usize = 9;
const WHY_NAMES: [&str; WHYS] = [
    "count 0",
    "barrier groups unread",
    "aliasing",
    "unordered access of no resource",
    "transition of no resource",
    "depth twin sync",
    "a group's global barrier",
    "a group's texture barrier of no texture",
    "a group of unknown kind",
];

/// What a call with barrier groups recorded (`VICTORY_METAL_ENHANCED_BARRIERS`).
#[derive(Clone, Copy)]
pub(crate) enum Outcome {
    /// Every barrier in it a no-op.
    Nothing,
    /// A barrier for no resource, as without the switch.
    Global,
    /// One of buffers alone or textures alone, or with a hint for compute encoders or render passes.
    Scoped,
    /// One for the Metal textures it names.
    Resources,
    /// One not for resources and with no hint (buffers and textures, compute and render), but no flush of every clear.
    Plain,
}
const OUTCOME_NAMES: [&str; 5] = ["nothing", "a barrier for no resource", "a scoped one", "one for its textures", "a plain one"];
const GROUP_NAMES: [&str; 3] = ["global", "texture", "buffer"];
const HINT_NAMES: [&str; 5] = ["textures only", "buffers only", "none in compute", "none in render", "fragment stage only"];

/// Barriers in groups by kind (global, texture, buffer): given, and left out
/// as no-ops (no sync before or after, or reads on both sides).
static GROUP_GIVEN: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static GROUP_NOOP: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static GROUP_OUTCOME: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
static GROUP_HINTS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// A call with barrier groups read (`crate::list::metal::barrier_groups`):
/// its barriers by kind, those left out as no-ops, what it recorded, and
/// the recorded barrier's hints (`Stream::BARRIER_*_BIT`).
pub(crate) fn groups(given: [u32; 3], noop: [u32; 3], outcome: Outcome, hints: u64) {
    if !on() {
        return;
    }
    for i in 0..3 {
        GROUP_GIVEN[i].fetch_add(u64::from(given[i]), Ordering::Relaxed);
        GROUP_NOOP[i].fetch_add(u64::from(noop[i]), Ordering::Relaxed);
    }
    GROUP_OUTCOME[outcome as usize].fetch_add(1, Ordering::Relaxed);
    use super::Stream;
    let bits = [
        Stream::BARRIER_TEXTURES_BIT,
        Stream::BARRIER_BUFFERS_BIT,
        Stream::BARRIER_NO_COMPUTE_BIT,
        Stream::BARRIER_NO_RENDER_BIT,
        Stream::BARRIER_FRAGMENT_BIT,
    ];
    for (n, bit) in GROUP_HINTS.iter().zip(bits) {
        if hints & bit != 0 {
            n.fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// A barrier recorded for a command other than the title's barrier call.
#[derive(Clone, Copy)]
pub(crate) enum Other {
    /// The console's pipeline sync.
    Sync,
    /// A whole-texture copy (one before, one after).
    Copy,
    /// Texture copy-back at a segment's close (one before, one after).
    Texback,
}
const OTHER_NAMES: [&str; 3] = ["pipeline sync", "texture copies", "texture copy-back"];

static CALLS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static REASONS: [AtomicU64; WHYS] = [const { AtomicU64::new(0) }; WHYS];
static OTHERS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static ASKED: AtomicU64 = AtomicU64::new(0);
static RECORDED: AtomicU64 = AtomicU64::new(0);

/// A barrier call of the title's: whether it recorded a barrier, whether one
/// for no resource, and then why (`why` bits).
pub(crate) fn call(recorded: bool, global: bool, reasons: u32) {
    if !on() {
        return;
    }
    CALLS[if !recorded { 0 } else if global { 2 } else { 1 }].fetch_add(1, Ordering::Relaxed);
    if recorded && global {
        for (i, n) in REASONS.iter().enumerate() {
            if reasons & (1 << i) != 0 {
                n.fetch_add(1, Ordering::Relaxed);
            }
        }
    }
    maybe_log();
}

/// `n` barriers asked for by another command.
pub(crate) fn other(what: Other, n: u64) {
    if on() {
        OTHERS[what as usize].fetch_add(n, Ordering::Relaxed);
    }
}

/// `Stream::barrier`: asked for, and recorded unless the command before was one.
pub(crate) fn stream(recorded: bool) {
    if !on() {
        return;
    }
    ASKED.fetch_add(1, Ordering::Relaxed);
    if recorded {
        RECORDED.fetch_add(1, Ordering::Relaxed);
    }
}

/// Buffers, textures.
const BUF: u8 = 1;
const TEX: u8 = 2;
/// `Access::unknown` and `Access::guessed`: buffer reads, buffer writes,
/// texture reads, texture writes.
pub(crate) const BUF_R: usize = 0;
pub(crate) const BUF_W: usize = 1;
pub(crate) const TEX_R: usize = 2;
pub(crate) const TEX_W: usize = 3;

/// The most ranges or textures a wave lists before it counts as reading or
/// writing any (the other fork's planner has the same).
const WAVE_CAP: usize = 128;

/// What one compute dispatch reads and writes: buffers by GPU address range
/// (end exclusive), textures by title resource.
#[derive(Default)]
pub(crate) struct Access {
    pub(crate) buf_reads: Vec<(u64, u64)>,
    pub(crate) buf_writes: Vec<(u64, u64)>,
    pub(crate) tex_reads: Vec<u64>,
    pub(crate) tex_writes: Vec<u64>,
    /// Reads or writes that may be anywhere in the domain.
    pub(crate) unknown: [bool; 4],
    /// The same where this translator does not say and the cautious count
    /// assumes it (module notes).
    pub(crate) guessed: [bool; 4],
    /// Why `unknown` is set ([`cause`] bits), for the log.
    pub(crate) causes: u32,
}

/// Why a dispatch reads or writes anywhere (bits of `Access::causes`).
pub(crate) mod cause {
    /// Its program has no translation here.
    pub(crate) const UNTRANSLATED: u32 = 1 << 0;
    /// Its program names no resource it uses and no access of the host's.
    pub(crate) const NOTHING_NAMED: u32 = 1 << 1;
    /// It takes views from the resource heap at indices it computes (the title's bindless reads).
    pub(crate) const HEAP: u32 = 1 << 2;
    /// Some of those are unordered access views (bindless writes).
    pub(crate) const HEAP_WRITES: u32 = 1 << 3;
    /// It reads title memory through the page table.
    pub(crate) const MEMORY: u32 = 1 << 4;
    /// It marks the pages it writes through buffer views.
    pub(crate) const VIEW_MARKS: u32 = 1 << 5;
    /// A table range it indexes.
    pub(crate) const INDEXED_RANGE: u32 = 1 << 6;
    /// A table slot whose view is not known (past the heap, forgotten), or a table not in a bound heap.
    pub(crate) const SLOT: u32 = 1 << 7;
    /// A root view or an indirect dispatch's records at no wrapped memory.
    pub(crate) const ADDRESS: u32 = 1 << 8;
}
const CAUSES: usize = 9;
const CAUSE_NAMES: [&str; CAUSES] = [
    "no translation",
    "nothing named",
    "heap indexed (reads)",
    "heap indexed (writes)",
    "title memory",
    "view marks",
    "indexed table range",
    "table slot not known",
    "address not wrapped",
];
static CAUSE_COUNTS: [AtomicU64; CAUSES] = [const { AtomicU64::new(0) }; CAUSES];
/// Dispatches that read or write anywhere for the heap indexed alone
/// (reads, writes): what a translator that told which domains a program
/// reaches through the heap could narrow.
static HEAP_ALONE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

impl Access {
    pub(crate) fn clear(&mut self) {
        self.buf_reads.clear();
        self.buf_writes.clear();
        self.tex_reads.clear();
        self.tex_writes.clear();
        self.unknown = [false; 4];
        self.guessed = [false; 4];
        self.causes = 0;
    }

    /// `unknown`, with `guessed` for the cautious count.
    fn anywhere(&self, cautious: bool) -> [bool; 4] {
        std::array::from_fn(|i| self.unknown[i] || (cautious && self.guessed[i]))
    }
}

fn ranges_overlap(a: &[(u64, u64)], b: &[(u64, u64)]) -> bool {
    a.iter().any(|&(a0, a1)| b.iter().any(|&(b0, b1)| a0 < b1 && b0 < a1))
}

fn any_shared(a: &[u64], b: &[u64]) -> bool {
    a.iter().any(|x| b.contains(x))
}

/// The dispatches since the last barrier the planner kept.
#[derive(Default)]
struct Wave {
    active: bool,
    buf_reads: Vec<(u64, u64)>,
    buf_writes: Vec<(u64, u64)>,
    tex_reads: Vec<u64>,
    tex_writes: Vec<u64>,
    anywhere: [bool; 4],
    /// Domains of barriers left out inside this wave.
    seen: u8,
    /// Whether a barrier of the title's was left out since the planner last
    /// kept one: the next barrier kept stands for it. (One barrier of the
    /// title's may be kept twice, for buffers at one dispatch and for
    /// textures at a later one: the second is counted apart.)
    owed: bool,
}

impl Wave {
    fn clear(&mut self) {
        self.active = false;
        self.owed = false;
        self.clear_domain(BUF | TEX);
    }

    fn clear_domain(&mut self, scope: u8) {
        if scope & BUF != 0 {
            self.buf_reads.clear();
            self.buf_writes.clear();
            self.anywhere[BUF_R] = false;
            self.anywhere[BUF_W] = false;
        }
        if scope & TEX != 0 {
            self.tex_reads.clear();
            self.tex_writes.clear();
            self.anywhere[TEX_R] = false;
            self.anywhere[TEX_W] = false;
        }
        self.seen &= !scope;
    }

    /// The domains where the wave and a dispatch (`acc`, reading or writing
    /// `any` anywhere) conflict, and those where listed ranges or textures
    /// of the two meet (the others conflict on an unknown access alone).
    fn conflicts(&self, acc: &Access, any: [bool; 4]) -> (u8, u8) {
        if !self.active {
            return (0, 0);
        }
        let (mut scope, mut exact) = (0, 0);
        if ranges_overlap(&self.buf_writes, &acc.buf_reads)
            || ranges_overlap(&self.buf_writes, &acc.buf_writes)
            || ranges_overlap(&self.buf_reads, &acc.buf_writes)
        {
            exact |= BUF;
        }
        if any_shared(&self.tex_writes, &acc.tex_reads) || any_shared(&self.tex_writes, &acc.tex_writes) || any_shared(&self.tex_reads, &acc.tex_writes)
        {
            exact |= TEX;
        }
        let wave_w = self.anywhere[BUF_W] || !self.buf_writes.is_empty();
        let wave_rw = wave_w || self.anywhere[BUF_R] || !self.buf_reads.is_empty();
        let acc_w = any[BUF_W] || !acc.buf_writes.is_empty();
        let acc_rw = acc_w || any[BUF_R] || !acc.buf_reads.is_empty();
        if exact & BUF != 0 || (self.anywhere[BUF_W] && acc_rw) || (any[BUF_W] && wave_rw) || (self.anywhere[BUF_R] && acc_w) || (any[BUF_R] && wave_w) {
            scope |= BUF;
        }
        let wave_w = self.anywhere[TEX_W] || !self.tex_writes.is_empty();
        let wave_rw = wave_w || self.anywhere[TEX_R] || !self.tex_reads.is_empty();
        let acc_w = any[TEX_W] || !acc.tex_writes.is_empty();
        let acc_rw = acc_w || any[TEX_R] || !acc.tex_reads.is_empty();
        if exact & TEX != 0 || (self.anywhere[TEX_W] && acc_rw) || (any[TEX_W] && wave_rw) || (self.anywhere[TEX_R] && acc_w) || (any[TEX_R] && wave_w) {
            scope |= TEX;
        }
        (scope, exact)
    }

    fn record(&mut self, acc: &Access, any: [bool; 4]) {
        self.active = true;
        for (mine, theirs) in self.anywhere.iter_mut().zip(any) {
            *mine |= theirs;
        }
        fn ranges(list: &mut Vec<(u64, u64)>, anywhere: &mut bool, more: &[(u64, u64)]) {
            if *anywhere {
                return;
            }
            if list.len() + more.len() > WAVE_CAP {
                *anywhere = true;
                list.clear();
            } else {
                list.extend_from_slice(more);
            }
        }
        fn textures(list: &mut Vec<u64>, anywhere: &mut bool, more: &[u64]) {
            if *anywhere {
                return;
            }
            for &t in more {
                if !list.contains(&t) {
                    if list.len() >= WAVE_CAP {
                        *anywhere = true;
                        list.clear();
                        return;
                    }
                    list.push(t);
                }
            }
        }
        ranges(&mut self.buf_reads, &mut self.anywhere[BUF_R], &acc.buf_reads);
        ranges(&mut self.buf_writes, &mut self.anywhere[BUF_W], &acc.buf_writes);
        textures(&mut self.tex_reads, &mut self.anywhere[TEX_R], &acc.tex_reads);
        textures(&mut self.tex_writes, &mut self.anywhere[TEX_W], &acc.tex_writes);
    }

    /// A dispatch after `pending` domains of barriers since the one before
    /// (0: none between). Whether the planner keeps a barrier before it: in
    /// which domains, whether on listed accesses in one of them, and
    /// whether it is the first kept for the title's barriers it stands for
    /// (not the other domain of one already counted).
    fn dispatch(&mut self, pending: u8, acc: &Access, cautious: bool) -> Option<(u8, bool, bool)> {
        let any = acc.anywhere(cautious);
        let (conflict, exact) = self.conflicts(acc, any);
        let want = pending | self.seen;
        let emit = want & conflict;
        let owed = self.owed || pending != 0;
        if emit != 0 {
            self.clear_domain(emit);
        }
        self.seen = want & !emit;
        self.owed = owed && emit == 0;
        self.record(acc, any);
        (emit != 0).then_some((emit, emit & exact != 0, owed))
    }
}

/// A list's dry run: the waves of the cautious and of the hopeful count.
#[derive(Default)]
pub(crate) struct DryRun {
    waves: [Wave; 2],
    /// For `Recording::wave_dry_dispatch` to fill, kept for its allocations.
    pub(crate) scratch: Access,
}

static DISPATCHES: AtomicU64 = AtomicU64::new(0);
/// Dispatches that follow another with nothing or only barriers between,
/// and those of them with a barrier between.
static FOLLOWING: AtomicU64 = AtomicU64::new(0);
static BETWEEN: AtomicU64 = AtomicU64::new(0);
/// Per count (cautious, hopeful): the title's barriers kept; the planner's
/// barriers for buffers alone, for textures alone, for both; those on
/// unknown accesses alone; and those that are the second scoped barrier of
/// one of the title's already counted as kept.
static KEPT: [[AtomicU64; 6]; 2] = [const { [const { AtomicU64::new(0) }; 6] }; 2];
/// Dispatches by what they may read or write anywhere, and by what the
/// cautious count assumes besides.
static UNKNOWN: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static GUESSED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

impl DryRun {
    /// A compute dispatch with accesses `acc` is recorded next. `gap`
    /// (`Stream::dry_gap`): the barriers between it and the compute dispatch
    /// before it, if only barriers lie between; none: it begins a run.
    pub(crate) fn dispatch(&mut self, gap: Option<u32>, acc: &Access) {
        DISPATCHES.fetch_add(1, Ordering::Relaxed);
        for i in 0..4 {
            if acc.unknown[i] {
                UNKNOWN[i].fetch_add(1, Ordering::Relaxed);
            } else if acc.guessed[i] {
                GUESSED[i].fetch_add(1, Ordering::Relaxed);
            }
        }
        for (i, n) in CAUSE_COUNTS.iter().enumerate() {
            if acc.causes & (1 << i) != 0 {
                n.fetch_add(1, Ordering::Relaxed);
            }
        }
        if acc.causes != 0 && acc.causes & !(cause::HEAP | cause::HEAP_WRITES) == 0 {
            HEAP_ALONE[usize::from(acc.causes & cause::HEAP_WRITES != 0)].fetch_add(1, Ordering::Relaxed);
        }
        let Some(barriers) = gap else {
            for (w, cautious) in self.waves.iter_mut().zip([true, false]) {
                w.clear();
                w.record(acc, acc.anywhere(cautious));
            }
            return;
        };
        FOLLOWING.fetch_add(1, Ordering::Relaxed);
        if barriers != 0 {
            BETWEEN.fetch_add(1, Ordering::Relaxed);
        }
        let pending = if barriers != 0 { BUF | TEX } else { 0 };
        for ((w, cautious), kept) in self.waves.iter_mut().zip([true, false]).zip(&KEPT) {
            if let Some((scope, exact, first)) = w.dispatch(pending, acc, cautious) {
                kept[if first { 0 } else { 5 }].fetch_add(1, Ordering::Relaxed);
                kept[usize::from(scope)].fetch_add(1, Ordering::Relaxed);
                if !exact {
                    kept[4].fetch_add(1, Ordering::Relaxed);
                }
            }
        }
        maybe_log();
    }
}

fn maybe_log() {
    static LAST: Mutex<Option<Instant>> = Mutex::new(None);
    let Ok(mut last) = LAST.try_lock() else { return };
    let now = Instant::now();
    match *last {
        None => {
            *last = Some(now);
            return;
        }
        Some(t) if now.duration_since(t) < Duration::from_secs(5) => return,
        Some(_) => *last = Some(now),
    }
    let take = |n: &AtomicU64| n.swap(0, Ordering::Relaxed);
    let [none, resource, global] = CALLS.each_ref().map(take);
    let mut reasons = String::new();
    for (name, n) in WHY_NAMES.iter().zip(&REASONS) {
        reasons.push_str(&format!(" {name} {};", take(n)));
    }
    let mut others = String::new();
    for (name, n) in OTHER_NAMES.iter().zip(&OTHERS) {
        others.push_str(&format!(" {name} {};", take(n)));
    }
    let (asked, recorded) = (take(&ASKED), take(&RECORDED));
    // With VICTORY_METAL_ENHANCED_BARRIERS: the calls with groups that were read.
    let mut groups = String::new();
    let outcomes = GROUP_OUTCOME.each_ref().map(take);
    if outcomes.iter().any(|&n| n != 0) {
        groups.push_str(&format!(" barrier groups read (VICTORY_METAL_ENHANCED_BARRIERS) in {} calls, barriers given/left out as no-ops:", outcomes.iter().sum::<u64>()));
        for i in 0..3 {
            groups.push_str(&format!(" {} {}/{}{}", GROUP_NAMES[i], take(&GROUP_GIVEN[i]), take(&GROUP_NOOP[i]), if i < 2 { "," } else { ";" }));
        }
        groups.push_str(" the calls recorded:");
        for (name, n) in OUTCOME_NAMES.iter().zip(outcomes) {
            groups.push_str(&format!(" {name} {n},"));
        }
        groups.push_str(" with hints:");
        for (name, n) in HINT_NAMES.iter().zip(&GROUP_HINTS) {
            groups.push_str(&format!(" {name} {},", take(n)));
        }
        groups.pop();
        groups.push(';');
    }
    tracing::info!(
        "metal barriers (5 s): barrier calls {}: recorded nothing {none}, a barrier for resources or with hints {resource}, one for no resource {global}; \
         of the last, by reason (a call may have several):{reasons}{groups} barriers for other commands:{others} barrier commands asked for {asked}, recorded {recorded}",
        none + resource + global,
    );
    if !wave_dry() {
        return;
    }
    let (dispatches, following, between) = (take(&DISPATCHES), take(&FOLLOWING), take(&BETWEEN));
    let share = |n: u64, of: u64| if of == 0 { 0.0 } else { 100.0 * n as f64 / of as f64 };
    let mut counts = String::new();
    for (name, kept) in ["cautious", "hopeful"].iter().zip(&KEPT) {
        let [all, buffers, textures, both, unknown, second] = kept.each_ref().map(take);
        let gone = between.saturating_sub(all);
        counts.push_str(&format!(
            " {name}: kept {all} of the title's, left out {gone} ({:.1}% of those between, {:.1}% of all recorded); the planner's own barriers {} \
             (for buffers {buffers}, textures {textures}, both {both}; {second} of them a second one for a barrier already kept; on unknown accesses alone {unknown});",
            share(gone, between),
            share(gone, recorded),
            all + second,
        ));
    }
    let unknown = UNKNOWN.each_ref().map(take);
    let guessed = GUESSED.each_ref().map(take);
    let mut causes = String::new();
    for (name, n) in CAUSE_NAMES.iter().zip(&CAUSE_COUNTS) {
        causes.push_str(&format!(" {name} {},", take(n)));
    }
    let [heap_reads_alone, heap_writes_alone] = HEAP_ALONE.each_ref().map(take);
    tracing::info!(
        "metal wave dry run (5 s; VICTORY_METAL_WAVE_DRY_RUN): compute dispatches {dispatches}, {following} after another with only barriers or nothing between; \
         barrier commands recorded {recorded}, {between} between two such dispatches ({:.1}%);{counts} dispatches reading or writing anywhere \
         (buffer reads/buffer writes/texture reads/texture writes): {}/{}/{}/{}, and by the cautious count's guess alone {}/{}/{}/{}; \
         dispatches by why they do (one may have several):{causes} for the heap indexed alone: reads {heap_reads_alone}, writes {heap_writes_alone}",
        share(between, recorded),
        unknown[0],
        unknown[1],
        unknown[2],
        unknown[3],
        guessed[0],
        guessed[1],
        guessed[2],
        guessed[3],
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn acc(reads: &[(u64, u64)], writes: &[(u64, u64)], tex_reads: &[u64], tex_writes: &[u64]) -> Access {
        Access { buf_reads: reads.to_vec(), buf_writes: writes.to_vec(), tex_reads: tex_reads.to_vec(), tex_writes: tex_writes.to_vec(), ..Default::default() }
    }

    #[test]
    fn a_barrier_is_kept_where_the_next_dispatch_meets_the_wave() {
        let mut w = Wave::default();
        w.record(&acc(&[], &[(0, 16)], &[], &[7]), [false; 4]);
        // Nothing shared: left out, and remembered.
        assert_eq!(w.dispatch(BUF | TEX, &acc(&[(16, 32)], &[(32, 48)], &[8], &[9]), false), None);
        assert_eq!(w.seen, BUF | TEX);
        // No barrier just before, but it reads what the first wrote: the one left out is kept now, for buffers.
        assert_eq!(w.dispatch(0, &acc(&[(8, 12)], &[], &[], &[]), false), Some((BUF, true, true)));
        assert_eq!(w.seen, TEX);
        // The same barrier of the title's kept again, for textures: a second one, counted apart.
        assert_eq!(w.dispatch(0, &acc(&[], &[], &[7], &[]), false), Some((TEX, true, false)));
        assert_eq!(w.seen, 0);
        // Both waves began again: the same reads conflict no more; a write of a texture read does, at a new barrier.
        assert_eq!(w.dispatch(0, &acc(&[(8, 12)], &[], &[7], &[]), false), None);
        assert_eq!(w.dispatch(BUF | TEX, &acc(&[(8, 12)], &[], &[], &[7]), false), Some((TEX, true, true)));
    }

    #[test]
    fn an_unknown_write_conflicts_with_any_access_of_its_domain() {
        let mut w = Wave::default();
        w.record(&acc(&[(0, 16)], &[], &[1], &[]), [false; 4]);
        let mut a = acc(&[], &[], &[], &[]);
        a.guessed[BUF_W] = true;
        // The hopeful count does not take the guess.
        assert_eq!(w.conflicts(&a, a.anywhere(false)), (0, 0));
        assert_eq!(w.conflicts(&a, a.anywhere(true)), (BUF, 0));
        // Reads alone never conflict.
        assert_eq!(w.dispatch(BUF | TEX, &acc(&[(0, 16)], &[], &[1], &[]), true), None);
    }
}
