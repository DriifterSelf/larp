//! Which of the host's processors the title runs on.
//!
//! The console is uniform: eight cores of one kind with two hardware
//! threads each, seven of them the title's, which are the fourteen
//! processors its masks count. The title places its threads by those
//! numbers with `SetThreadGroupAffinity`, its only placement call (the five
//! recording threads share 8 to 12). On the console that only keeps groups
//! of threads apart; it says nothing about which of a host's cores are the
//! better ones, and a host has kinds: cores with a larger shared cache, or
//! cores of a faster class.
//!
//! `LARP_CORES` says what is done:
//! - `fast`, the default: the threads that run the title are bound to the
//!   host's better cores ([`better`]), with the layer's threads that do a
//!   frame's work beside them, and the title's masks are not passed on: the
//!   host's scheduler spreads those threads over those cores. On hybrid CPUs
//!   with genuine lower-`EfficiencyClass` E-cores (at least two logical
//!   E-processors), non-blocking bulk background workers (`larp-reaper`,
//!   `larp-pipeline-blobs`, `dstorage store`) are isolated to those E-cores
//!   with Windows Thread Director EcoQoS unless `LARP_BG_CORES=free|0|off`
//!   is set, while title and frame threads request High-Performance QoS.
//!   Every other thread (pipeline workers, watchdog/progress control threads,
//!   storage request workers, XMA, and host/driver threads) runs on all the
//!   processors the process was started with. The process itself is not
//!   bound: a thread's mask must lie inside its process's. A new thread
//!   starts with its process's mask, not its creator's (on Windows; Wine's
//!   server does the same), so each thread is bound by itself, before it
//!   runs anything of its own:
//!   - the title's main thread first thing (`spawn_main`'s start, [`title_thread`]);
//!   - every thread a title image creates: the title's `CreateThread` is
//!     this module's, which creates it suspended and binds it ([`CreateThread`]);
//!   - the layer's threads that run title code (the task queues' workers,
//!     delayed deliveries and completions, input callbacks, suspend
//!     routines) as each starts ([`title_thread`]);
//!   - the layer's frame threads as each starts (`larp_gpu::on_frame_thread`);
//!   - the layer's bulk background threads as each starts (`larp_gpu::on_background_thread`,
//!     [`background_thread`]).
//!
//!   A mask a title image gives a thread with `SetThreadAffinityMask` (the
//!   video library's, for its own threads: one console processor) is not
//!   passed on either ([`SetThreadAffinityMask`]): it would take the thread
//!   off those cores, or put it on one processor of them.
//!
//!   A thread the card driver starts from the host's own side under Proton
//!   is not a Windows thread: it takes its creator's mask (Linux), which is
//!   all of the process's processors unless a bound thread created it. A host
//!   whose cores are all alike to the process binds nothing. A CPU whose
//!   fastest cores sit under several third-level caches of one size (a
//!   symmetric multi-CCD part) counts as all alike: binding the title to one
//!   CCD gave more long frames while streaming (#1802).
//! - `ccd`: as `fast`, but on such a CPU the title's threads are bound to the
//!   first CCD that holds all of the console's processors (the placement of
//!   #1223, for CPU-bound runs that gain from one shared cache).
//! - `title`: the process is not bound, and a mask of console processors is
//!   translated: each console processor is one host core, taken in the
//!   host's order, and the thread may run on every hardware thread of the
//!   cores its mask names. (The call as it was put the five recording
//!   threads on two cores and a half on Windows, which numbers a core's two
//!   hardware threads next to each other: the other hardware thread of a
//!   recording thread's core busy for 76 to 84% of its running time, kernel
//!   traces.) A host that cannot give each console processor
//!   a core of its own gets no placement.
//! - `free`: nothing is bound and no mask is passed on.
#![allow(non_snake_case)]
// Title code calls this through its import table, passing pointers the real
// API would trust.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::c_void;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Mutex, OnceLock};

use crate::modules::files::host;
use crate::{HleModule, hle_export};

/// `GROUP_AFFINITY`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct GroupAffinity {
    mask: usize,
    group: u16,
    reserved: [u16; 3],
}

/// Processors the console gives a title, numbered from 0.
const CONSOLE_PROCESSORS: usize = 14;

/// Why the host has no core for each console processor.
#[derive(Clone, Copy)]
enum NoCores {
    /// The host would not describe its cores.
    NotTold,
    /// Its processors are in more than one group: a thread's mask names
    /// processors of one group only.
    Groups,
    /// It has this many cores of its fastest kind, fewer than the console
    /// has processors.
    Few(usize),
}

/// The host's cores of its fastest kind in the host's order, as the mask of
/// each core's processors: the first [`CONSOLE_PROCESSORS`] of them, one
/// for each console processor.
fn cores() -> &'static Result<[u64; CONSOLE_PROCESSORS], NoCores> {
    static CORES: OnceLock<Result<[u64; CONSOLE_PROCESSORS], NoCores>> = OnceLock::new();
    CORES.get_or_init(|| {
        let cores = host_cores();
        match &cores {
            Ok(cores) => tracing::info!(
                "thread placement: a console processor is a host core; console processors 0 to {} are the host's \
                 processors {}",
                CONSOLE_PROCESSORS - 1,
                cores.iter().map(|&core| listed(core)).collect::<Vec<_>>().join(", ")
            ),
            Err(why) => tracing::info!(
                "thread placement: the host has no core for each of the console's {CONSOLE_PROCESSORS} processors \
                 ({}); the title's placement of its threads is not passed on",
                match why {
                    NoCores::NotTold => "it would not describe its cores".to_owned(),
                    NoCores::Groups => "its processors are in more than one group".to_owned(),
                    NoCores::Few(cores) => format!("it has {cores} cores of its fastest kind"),
                }
            ),
        }
        cores
    })
}

/// `RelationProcessorCore`.
const CORE: u32 = 0;
/// `RelationCache`.
const CACHE: u32 = 2;

/// The host's description of itself by `relation`
/// (`GetLogicalProcessorInformationEx`): of each entry, its bytes.
fn described(relation: u32) -> Option<Vec<Vec<u8>>> {
    let describe = host!("kernel32.dll", "GetLogicalProcessorInformationEx": extern "system" fn(u32, *mut u8, *mut u32) -> i32);
    let mut len = 0u32;
    describe(relation, std::ptr::null_mut(), &mut len);
    // (In 8-byte words: the entries hold 8-byte masks.)
    let mut words = vec![0u64; (len as usize).div_ceil(8)];
    if len == 0 || describe(relation, words.as_mut_ptr().cast(), &mut len) == 0 {
        return None;
    }
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).take(len as usize).collect();
    let mut entries = Vec::new();
    let mut at = 0;
    while at + 8 <= bytes.len() {
        let size = word(&bytes, at + 4, 4) as usize;
        if size < 8 || at + size > bytes.len() {
            return None;
        }
        if word(&bytes, at, 4) as u32 == relation {
            entries.push(bytes[at..at + size].to_vec());
        }
        at += size;
    }
    Some(entries)
}

/// The `n` bytes of `bytes` at `at` as a number.
fn word(bytes: &[u8], at: usize, n: usize) -> u64 {
    bytes[at..at + n].iter().rev().fold(0u64, |v, &b| v << 8 | u64::from(b))
}

/// The host's cores: of each, its efficiency class and its processors.
fn classed_cores() -> Result<Vec<(u8, u64)>, NoCores> {
    /// A `SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX` of a core with one group:
    /// relationship and size, flags, efficiency class, 20 reserved bytes,
    /// the group count at 30, the group's mask at 32 and its number at 40.
    const ENTRY: usize = 48;
    let mut found = Vec::new();
    for entry in described(CORE).ok_or(NoCores::NotTold)? {
        if entry.len() < ENTRY {
            return Err(NoCores::NotTold);
        }
        if word(&entry, 30, 2) != 1 || word(&entry, 40, 2) != 0 {
            return Err(NoCores::Groups);
        }
        found.push((entry[9], word(&entry, 32, 8)));
    }
    Ok(found)
}

/// The processors under the largest L3 cache(s), restricted to the fastest core class.
///
/// On symmetric multi-CCD CPUs the equally sized L3 domains are unioned (the
/// cores are all alike), unless `one_domain` (`LARP_CORES=ccd`): then the
/// lowest-numbered domain is picked when it can provide all console
/// processors; otherwise the union is kept.
fn largest_cache_mask(caches: &[(u64, u64)], fast: u64, one_domain: bool) -> u64 {
    let largest = caches
        .iter()
        .filter(|(_, mask)| *mask & fast != 0)
        .map(|(size, _)| *size)
        .max();
    let Some(largest) = largest else {
        return 0;
    };
    let mut masks: Vec<u64> = caches
        .iter()
        .filter(|(size, mask)| *size == largest && *mask & fast != 0)
        .map(|(_, mask)| *mask & fast)
        .collect();
    masks.sort_unstable();
    masks.dedup();
    masks.sort_unstable_by_key(|mask| mask.trailing_zeros());
    if one_domain
        && masks.len() > 1
        && let Some(mask) = masks
            .iter()
            .copied()
            .find(|mask| mask.count_ones() >= CONSOLE_PROCESSORS as u32)
    {
        return mask;
    }
    masks.into_iter().fold(0, |all, mask| all | mask)
}

/// Mask of processors whose `EfficiencyClass` is strictly lower than the host's
/// fastest core class (`0` on uniform-class CPUs such as dual-CCD Ryzen).
fn efficiency_cores_mask(cores: &[(u8, u64)]) -> u64 {
    let Some(fastest) = cores.iter().map(|core| core.0).max() else {
        return 0;
    };
    cores
        .iter()
        .filter(|core| core.0 < fastest)
        .fold(0, |all, core| all | core.1)
}

/// The host's foreground (`better`) and genuine lower-efficiency-class
/// (`efficiency`) processor masks.
fn topology_masks() -> Option<(u64, u64)> {
    /// A cache's entry: its level at 8, its size at 12, its processors'
    /// mask at 40 and their group at 48.
    const ENTRY: usize = 56;
    let cores = classed_cores().ok()?;
    let fastest = cores.iter().map(|core| core.0).max()?;
    let fast = cores.iter().filter(|core| core.0 == fastest).fold(0, |all, core| all | core.1);
    let efficiency = efficiency_cores_mask(&cores);
    // (size, the processors under it) of each third-level cache over them.
    let caches: Vec<(u64, u64)> = described(CACHE)
        .unwrap_or_default()
        .iter()
        .filter(|entry| entry.len() >= ENTRY && entry[8] == 3 && word(entry, 48, 2) == 0)
        .map(|entry| (word(entry, 12, 4), word(entry, 40, 8)))
        .filter(|cache| cache.1 & fast != 0)
        .collect();
    let under = largest_cache_mask(&caches, fast, mode() == Mode::Ccd);
    let better = if under & fast != 0 { under & fast } else { fast };
    Some((better, efficiency))
}

/// Minimum logical processors in the fastest core class for automatic `fast`
/// pinning. Below this (e.g. 4P+8E mobile CPUs with 8 P-threads), the title's
/// 8 recording threads + render/submit/layer threads would oversubscribe the
/// P-cores, so automatic placement falls back to free scheduling unless
/// `LARP_CORES=fast` is explicitly set. 6P+4E (12 P-threads) and 8P+8E
/// (16 P-threads) stay pinned to P-cores so recording workers never spill onto
/// slower E-cores.
const AUTO_BIND_MIN_LOGICAL_CPUS: u32 = 10;

/// Minimum logical efficiency-core processors required to isolate non-blocking
/// background threads (COM reaper, blob/dstorage writers, dstorage workers)
/// strictly to E-cores on hybrid CPUs.
const AUTO_BG_MIN_LOGICAL_CPUS: u32 = 2;

/// What `LARP_CORES` asks for (the module's text).
#[derive(Clone, Copy, Debug, PartialEq)]
enum Mode {
    Fast { explicit: bool },
    /// `fast`, with one CCD picked on a symmetric multi-CCD CPU.
    Ccd,
    Title,
    Free,
}

/// The mode, read when first asked ([`start`]).
fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = parse_mode(std::env::var_os("LARP_CORES").as_deref());
        if mode == Mode::Free {
            tracing::info!("thread placement: LARP_CORES=free; nothing is bound");
        }
        mode
    })
}

/// `LARP_CORES` (`fast`, `title` or `free`), as [`larp_core::switch::word`]
/// reads it: anything else is [`Mode::Fast`] (`explicit: false`).
fn parse_mode(value: Option<&std::ffi::OsStr>) -> Mode {
    match larp_core::switch::word_in("LARP_CORES", value, &["fast", "ccd", "title", "free"]) {
        Some("ccd") => Mode::Ccd,
        Some("title") => Mode::Title,
        Some("free") => Mode::Free,
        Some("fast") => Mode::Fast { explicit: true },
        _ => Mode::Fast { explicit: false },
    }
}

/// Parses `LARP_BG_CORES` via the shared switch reader (`free`/`0`/`off`
/// disables E-core isolation; `ecores`/`auto` or unset keeps it enabled).
fn parse_bg_cores_free(value: Option<&std::ffi::OsStr>) -> bool {
    matches!(
        larp_core::switch::word_in("LARP_BG_CORES", value, &["free", "0", "off", "ecores", "auto"]),
        Some("free" | "0" | "off")
    )
}

/// Whether `LARP_BG_CORES=free|0|off` disables E-core isolation for background threads.
fn bg_cores_free() -> bool {
    parse_bg_cores_free(std::env::var_os("LARP_BG_CORES").as_deref())
}

/// Selected processor masks for a CPU topology:
/// - `fast`: preferred P-cores / L3 domain for title + frame threads
/// - `background`: genuine lower-`EfficiencyClass` E-cores for non-blocking
///   bulk background workers (`larp-reaper`, `larp-pipeline-blobs`, `dstorage store`);
///   `None` on uniform-class CPUs even when multiple L3 domains exist.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Masks {
    fast: Option<usize>,
    background: Option<usize>,
}

/// Pure topology selection helper (unit-tested across hybrid P/E and
/// uniform-class dual-CCD / asymmetric-L3 layouts).
fn select_masks(
    better: u64,
    efficiency: u64,
    allowed: u64,
    explicit_fast: bool,
    bg_free: bool,
) -> Masks {
    let wanted = better & allowed;
    if wanted == 0 || wanted == allowed {
        return Masks { fast: None, background: None };
    }
    // Derive background isolation strictly from lower EfficiencyClass cores,
    // never from uniform-class sibling CCDs outside the preferred L3 domain.
    // Evaluated independently from the P-core auto-bind threshold so mobile
    // hybrids (e.g. 4P+8E) still isolate bulk background work onto E-cores
    // even when foreground threads stay unpinned.
    let e_cores = efficiency & allowed & !wanted;
    let background = (!bg_free && e_cores.count_ones() >= AUTO_BG_MIN_LOGICAL_CPUS)
        .then_some(e_cores as usize);
    // Only apply the hybrid P-core oversubscription guard when lower-class
    // E-cores are present; uniform-class CPUs with asymmetric L3 domains
    // keep their preferred cache domain unconditionally.
    let fast = if !explicit_fast
        && efficiency != 0
        && wanted.count_ones() < AUTO_BIND_MIN_LOGICAL_CPUS
    {
        None
    } else {
        Some(wanted as usize)
    };
    Masks { fast, background }
}
/// Reads the mode and, in [`Mode::Fast`], which processors threads are
/// bound to, and has the layer's frame and background threads bound as they
/// start. Called once, before any title code runs.
pub fn start() {
    let masks = selected();
    if masks.fast.is_some() {
        larp_gpu::on_frame_thread(frame_thread);
        #[cfg(feature = "diagnostics")]
        larp_gpu::on_report(report);
    }
    if masks.background.is_some() {
        larp_gpu::on_background_thread(background_thread);
    }
}

fn selected() -> Masks {
    static SELECTED: OnceLock<Masks> = OnceLock::new();
    *SELECTED.get_or_init(|| match mode() {
        Mode::Fast { explicit } => chosen(explicit),
        Mode::Ccd => chosen(true),
        Mode::Title | Mode::Free => Masks { fast: None, background: None },
    })
}

/// The processors the title's threads and the layer's frame threads are
/// bound to (the module's text): in [`Mode::Fast`] the host's better cores
/// within the process's processors, where they are fewer than those;
/// otherwise none, and nothing is bound.
fn bound_to() -> Option<usize> {
    selected().fast
}

/// Whether hybrid 3-tier placement is active (default on hybrid CPUs with both
/// P-cores and E-cores unless `LARP_CORES=fast` explicitly forces all title
/// threads onto P-cores).
fn tiered_hybrid() -> bool {
    matches!(mode(), Mode::Fast { explicit: false })
        && selected().fast.is_some()
        && selected().background.is_some()
}

/// The processors non-blocking background threads are isolated to on hybrid
/// CPUs (efficiency cores), if available.
fn bg_bound_to() -> Option<usize> {
    selected().background
}

/// Number of physical cores of the host's fastest efficiency class (e.g. `6` on
/// a 6P+4E i5-13400, `8` on an 8P+8E i7/i9 or 8-core Ryzen), or `None` if core
/// topology could not be queried.
pub fn physical_fast_cores() -> Option<usize> {
    let found = classed_cores().ok()?;
    let fastest = found.iter().map(|core| core.0).max()?;
    let count = found.iter().filter(|core| core.0 == fastest && core.1 != 0).count();
    (count > 0).then_some(count)
}

/// Why [`chosen`] leaves every thread unbound when the preferred subset `wanted`
/// cannot partition `allowed`; `None` when `wanted` is a proper non-empty subset.
fn unbound_reason(wanted: u64, allowed: u64) -> Option<&'static str> {
    if wanted == 0 {
        Some("thread placement: none of the host's preferred cores are in the process's processors; nothing is bound")
    } else if wanted == allowed {
        Some("thread placement: the host's cores are all alike to the process; nothing is bound")
    } else {
        None
    }
}

fn chosen(explicit_fast: bool) -> Masks {
    let process = host!("kernel32.dll", "GetCurrentProcess": extern "system" fn() -> *mut c_void)();
    let get = host!("kernel32.dll", "GetProcessAffinityMask": extern "system" fn(*mut c_void, *mut usize, *mut usize) -> i32);
    let (mut allowed, mut system) = (0usize, 0usize);
    if get(process, &mut allowed, &mut system) == 0 {
        tracing::warn!("thread placement: the host would not say the process's processors; nothing is bound");
        return Masks { fast: None, background: None };
    }
    let Some((better, efficiency)) = topology_masks() else {
        tracing::info!("thread placement: the host does not describe its cores in one group; nothing is bound");
        return Masks { fast: None, background: None };
    };
    let allowed_u64 = allowed as u64;
    let wanted = better & allowed_u64;
    if let Some(reason) = unbound_reason(wanted, allowed_u64) {
        tracing::info!(processors = listed(allowed_u64), "{reason}");
        return Masks { fast: None, background: None };
    }
    let masks = select_masks(better, efficiency, allowed_u64, explicit_fast, bg_cores_free());
    if masks.fast.is_none() {
        tracing::info!(
            better = listed(wanted),
            background = masks.background.map(|bg| listed(bg as u64)),
            processors = listed(allowed_u64),
            min_logical = AUTO_BIND_MIN_LOGICAL_CPUS,
            "thread placement: fewer than {AUTO_BIND_MIN_LOGICAL_CPUS} logical P-core processors on hybrid CPU; \
             leaving foreground scheduling free so recording threads do not oversubscribe P-cores (LARP_CORES=fast forces pinning)"
        );
        return masks;
    }
    if let Some(bg) = masks.background {
        if !explicit_fast {
            tracing::info!(
                p_cores = listed(wanted),
                workers = listed(allowed_u64),
                e_cores = listed(bg as u64),
                "thread placement: hybrid 3-tier active â€” critical/frame/elevated threads pinned to P-cores, \
                 normal title workers free across all cores, bulk background/low-priority threads isolated to E-cores \
                 (LARP_CORES=fast forces all title threads to P-cores)"
            );
        } else {
            tracing::info!(
                bound = listed(wanted),
                background = listed(bg as u64),
                free = listed(allowed_u64),
                "thread placement: hybrid dual-cluster active â€” title and frame threads bound to P-cores, \
                 bulk background workers (reaper, blob writer, dstorage store) isolated to E-cores \
                 (LARP_BG_CORES=free to disable E-core isolation)"
            );
        }
    } else {
        tracing::info!(
            bound = listed(wanted),
            free = listed(allowed_u64),
            "thread placement: the title's threads and the layer's frame threads are bound to the host's better cores \
             as each starts; every other thread (pipeline compiles, the layer's writers, storage and XMA, the host \
             libraries' threads) runs on all of the process's processors"
        );
    }
    masks
}

/// Whose a bound thread is.
#[derive(Clone, Copy)]
enum Side {
    Title,
    Layer,
    Background,
}

/// Threads bound so far: the title's, the layer's frame threads, background
/// E-core threads; and binds the host refused.
static BOUND_THREADS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Explicitly disables Windows 11 Thread Director power throttling (High-Performance
/// QoS, `StateMask = 0`) on P-core title/frame threads so Windows never demotes or
/// clock-throttles frame-critical work.
///
/// E-core `Side::Background` threads are NOT given EcoQoS clock throttling: their
/// affinity mask already confines them to lower-`EfficiencyClass` E-cores without
/// cutting execution frequency on disk/cache writes. Silently ignored on older
/// Windows or Wine where `ThreadPowerThrottling` is unsupported.
fn apply_high_perf_qos(thread: *mut c_void) {
    #[cfg(windows)]
    unsafe {
        use windows::Win32::Foundation::HANDLE;
        use windows::Win32::System::Threading::{
            SetThreadInformation, THREAD_POWER_THROTTLING_CURRENT_VERSION,
            THREAD_POWER_THROTTLING_EXECUTION_SPEED, THREAD_POWER_THROTTLING_STATE,
            ThreadPowerThrottling,
        };
        let state = THREAD_POWER_THROTTLING_STATE {
            Version: THREAD_POWER_THROTTLING_CURRENT_VERSION,
            ControlMask: THREAD_POWER_THROTTLING_EXECUTION_SPEED,
            StateMask: 0,
        };
        let _ = SetThreadInformation(
            HANDLE(thread),
            ThreadPowerThrottling,
            (&raw const state).cast(),
            std::mem::size_of::<THREAD_POWER_THROTTLING_STATE>() as u32,
        );
    }
    #[cfg(not(windows))]
    let _ = thread;
}

/// Binds `thread` to `mask`, sets High-Performance QoS on foreground threads, and records the side.
fn bind_mask(thread: *mut c_void, mask: usize, side: Side) {
    let set = host!("kernel32.dll", "SetThreadAffinityMask": extern "system" fn(*mut c_void, usize) -> usize);
    if set(thread, mask) == 0 {
        if BOUND_THREADS[3].fetch_add(1, Relaxed) == 0 {
            tracing::warn!(
                error = %std::io::Error::last_os_error(),
                "thread placement: the host refused to bind a thread; it runs on all of the process's processors"
            );
        }
        return;
    }
    if !matches!(side, Side::Background) {
        apply_high_perf_qos(thread);
    }
    BOUND_THREADS[side as usize].fetch_add(1, Relaxed);
}

/// Binds `thread` to [`bound_to`]'s processors, if any.
fn bind(thread: *mut c_void, side: Side) {
    let Some(mask) = bound_to() else { return };
    bind_mask(thread, mask, side);
}

fn current_thread() -> *mut c_void {
    host!("kernel32.dll", "GetCurrentThread": extern "system" fn() -> *mut c_void)()
}

/// Binds the calling thread, one that runs title code, where the title's
/// threads run (the module's text). Called first by such a thread.
pub fn title_thread() {
    bind(current_thread(), Side::Title);
}

/// [`title_thread`] for a thread of the layer's that does a frame's work
/// (`larp_gpu::on_frame_thread`).
fn frame_thread() {
    bind(current_thread(), Side::Layer);
}

/// Isolates a non-blocking background worker thread (COM reaper, disk writers,
/// dstorage) to the host's efficiency cores on hybrid CPUs.
pub fn background_thread() {
    let Some(mask) = bg_bound_to() else { return };
    bind_mask(current_thread(), mask, Side::Background);
}

/// The report's line, when threads were bound since the last one.
#[cfg(feature = "diagnostics")]
fn report() {
    static SAID: Mutex<[u64; 4]> = Mutex::new([0; 4]);
    let now: [u64; 4] = std::array::from_fn(|i| BOUND_THREADS[i].load(Relaxed));
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    if *said == now {
        return;
    }
    *said = now;
    tracing::debug!(
        "thread placement: bound so far: {} title threads (P), {} layer frame threads (P), \
         {} background threads (E); {} binds refused",
        now[0],
        now[1],
        now[2],
        now[3]
    );
}

/// `CREATE_SUSPENDED`.
const CREATE_SUSPENDED: u32 = 4;

fn resume_created_thread(
    thread: *mut c_void,
    flags: u32,
    resume: impl FnOnce(*mut c_void) -> u32,
    close: impl FnOnce(*mut c_void),
) -> bool {
    if flags & CREATE_SUSPENDED != 0 {
        return true;
    }
    if resume(thread) == u32::MAX {
        close(thread);
        false
    } else {
        true
    }
}

/// A title image's new thread, bound where the title's threads run (the
/// module's text) before it runs: created suspended, bound, then let go
/// unless the title asked for it suspended.
pub extern "system" fn CreateThread(
    attributes: *const c_void,
    stack: usize,
    start: *const c_void,
    parameter: *mut c_void,
    flags: u32,
    id: *mut u32,
) -> *mut c_void {
    let create = host!("kernel32.dll", "CreateThread": extern "system" fn(*const c_void, usize, *const c_void, *mut c_void, u32, *mut u32) -> *mut c_void);
    // In hybrid 3-tier mode, normal-priority title worker threads start free across
    // all cores (P+E) so they never starve in Ready behind critical threads; any
    // thread that elevates priority (>= ABOVE_NORMAL) or touches GPU recording/
    // submit/present hot-paths is immediately promoted and pinned to P-cores.
    if bound_to().is_none() || tiered_hybrid() {
        return create(attributes, stack, start, parameter, flags, id);
    }
    let thread = create(attributes, stack, start, parameter, flags | CREATE_SUSPENDED, id);
    if thread.is_null() {
        return thread;
    }
    bind(thread, Side::Title);
    if !resume_created_thread(
        thread,
        flags,
        |thread| host!("kernel32.dll", "ResumeThread": extern "system" fn(*mut c_void) -> u32)(thread),
        |thread| {
            host!("kernel32.dll", "CloseHandle": extern "system" fn(*mut c_void) -> i32)(thread);
        },
    ) {
        tracing::warn!("thread placement: ResumeThread failed; closing the suspended title thread");
        return std::ptr::null_mut();
    }
    thread
}

/// `THREAD_MODE_BACKGROUND_BEGIN`.
const THREAD_MODE_BACKGROUND_BEGIN: i32 = 0x0001_0000;

/// Intercepts the title's `SetThreadPriority` so that in hybrid 3-tier mode:
/// - elevated threads (`ABOVE_NORMAL=1`, `HIGHEST=2`, `TIME_CRITICAL=15`) are
///   immediately pinned to P-cores with High-Performance QoS (never E-cores);
/// - low-priority threads (`BELOW_NORMAL=-1`, `LOWEST=-2`, `IDLE=-15`, or
///   `THREAD_MODE_BACKGROUND_BEGIN`) are isolated to E-cores with EcoQoS.
pub extern "system" fn SetThreadPriority(thread: *mut c_void, priority: i32) -> i32 {
    let set = host!("kernel32.dll", "SetThreadPriority": extern "system" fn(*mut c_void, i32) -> i32);
    let ok = set(thread, priority);
    if ok != 0 && tiered_hybrid() {
        if (1..=15).contains(&priority) {
            if let Some(p_mask) = bound_to() {
                bind_mask(thread, p_mask, Side::Title);
            }
        } else if priority < 0 || priority == THREAD_MODE_BACKGROUND_BEGIN {
            if let Some(e_mask) = bg_bound_to() {
                bind_mask(thread, e_mask, Side::Background);
            }
        }
    }
    ok
}

/// A title image's mask for a thread: in [`Mode::Fast`] not passed on (the
/// module's text; the answer is the mask the thread is taken to have, the
/// better cores); in the other modes the host's call as it is.
pub extern "system" fn SetThreadAffinityMask(thread: *mut c_void, mask: usize) -> usize {
    static SAID: std::sync::Once = std::sync::Once::new();
    match bound_to() {
        Some(bound) => {
            SAID.call_once(|| {
                tracing::debug!(
                    asked = listed(mask as u64),
                    "thread placement: a title image places a thread with SetThreadAffinityMask; not passed on"
                )
            });
            bound
        }
        None => host!("kernel32.dll", "SetThreadAffinityMask": extern "system" fn(*mut c_void, usize) -> usize)(thread, mask),
    }
}

fn host_cores() -> Result<[u64; CONSOLE_PROCESSORS], NoCores> {
    // (efficiency class, the core's processors)
    let found = classed_cores()?;
    // On a host with two kinds of core, the faster kind (the higher class).
    let fastest = found.iter().map(|core| core.0).max().ok_or(NoCores::NotTold)?;
    let mut masks: Vec<u64> = found.iter().filter(|core| core.0 == fastest && core.1 != 0).map(|core| core.1).collect();
    masks.sort_unstable_by_key(|mask| mask.trailing_zeros());
    if masks.len() < CONSOLE_PROCESSORS {
        return Err(NoCores::Few(masks.len()));
    }
    Ok(std::array::from_fn(|k| masks[k]))
}

/// The processors of `mask` as text: "8-12", "0-7, 13".
fn listed(mask: u64) -> String {
    let mut out: Vec<String> = Vec::new();
    let mut n = 0;
    while n < 64 {
        if mask >> n & 1 == 0 {
            n += 1;
            continue;
        }
        let first = n;
        while n < 64 && mask >> n & 1 == 1 {
            n += 1;
        }
        out.push(if n - 1 == first { format!("{first}") } else { format!("{first}-{}", n - 1) });
    }
    out.join(", ")
}

/// What the layer does with a mask the title places a thread with, in
/// [`Mode::Title`].
enum Placed {
    /// A mask of console processors: these host processors.
    Host(u64),
    /// A mask of console processors on a host with no core for each: the
    /// thread is not placed.
    Dropped,
    /// Not console processors (no processor, or one past the console's:
    /// the title's mask of "all", which it makes from the host's own
    /// count): to the host as it is.
    AsItIs,
}

fn placed(mask: u64) -> Placed {
    if mask == 0 || mask >> CONSOLE_PROCESSORS != 0 {
        return Placed::AsItIs;
    }
    match cores() {
        Ok(cores) => Placed::Host(
            (0..CONSOLE_PROCESSORS).filter(|k| mask >> k & 1 == 1).fold(0, |host, k| host | cores[k]),
        ),
        Err(_) => Placed::Dropped,
    }
}

/// Says each mask of console processors the title places threads with once,
/// with what became of it.
fn said(mask: u64, host: Option<u64>, done: bool) {
    static SAID: Mutex<Vec<u64>> = Mutex::new(Vec::new());
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    if said.contains(&mask) {
        return;
    }
    said.push(mask);
    match host {
        Some(host) => tracing::debug!(
            console = listed(mask),
            host = listed(host),
            accepted = done,
            "thread placement: the title places a thread on console processors; it runs on the host's"
        ),
        None => tracing::debug!(console = listed(mask), "thread placement: the title places a thread on console processors; not passed on"),
    }
}

/// The title's placement of a thread: not passed on, or translated from the
/// console's processors to the host's, by the mode (the module's text).
pub extern "system" fn SetThreadGroupAffinity(
    thread: *mut c_void,
    affinity: *const GroupAffinity,
    previous: *mut GroupAffinity,
) -> i32 {
    let set = host!("kernel32.dll", "SetThreadGroupAffinity": extern "system" fn(*mut c_void, *const GroupAffinity, *mut GroupAffinity) -> i32);
    if affinity.is_null() {
        return set(thread, affinity, previous);
    }
    // SAFETY: the title passes a `GROUP_AFFINITY`.
    let asked = unsafe { affinity.read_unaligned() };
    let placed = if mode() == Mode::Title { placed(asked.mask as u64) } else { Placed::Dropped };
    match placed {
        Placed::AsItIs => set(thread, affinity, previous),
        Placed::Host(mask) => {
            // (The group as the title has it: it reads the thread's own
            // first, and the cores are all of group 0.)
            let host = GroupAffinity { mask: mask as usize, ..asked };
            let done = set(thread, &host, previous);
            said(asked.mask as u64, Some(mask), done != 0);
            done
        }
        Placed::Dropped => {
            said(asked.mask as u64, None, true);
            if previous.is_null() {
                return 1;
            }
            // What the thread has, as the call would have told it.
            let get = host!("kernel32.dll", "GetThreadGroupAffinity": extern "system" fn(*mut c_void, *mut GroupAffinity) -> i32);
            get(thread, previous)
        }
    }
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "placement",
        dlls: &[
            "kernel32.dll",
            "kernelbase.dll",
            "api-ms-win-core-processtopology-*",
            "api-ms-win-core-processthreads-*",
        ],
        exports: vec![
            hle_export!(SetThreadGroupAffinity),
            hle_export!(SetThreadAffinityMask),
            hle_export!(CreateThread),
            hle_export!(SetThreadPriority),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::{
        CONSOLE_PROCESSORS, CREATE_SUSPENDED, Masks, Mode, efficiency_cores_mask,
        largest_cache_mask, parse_mode, resume_created_thread, select_masks, unbound_reason,
    };
    use std::ffi::c_void;
    use std::ffi::OsStr;

    /// A 5950X / 7950X / 9950X: two CCDs of 8 cores (16 processors) under
    /// two 32 MiB caches.
    const FIRST: u64 = 0xffff;
    const SECOND: u64 = 0xffff_0000;

    #[test]
    fn cores_mode_reads_each_word_whatever_its_case() {
        let mode = |v: &str| parse_mode(Some(OsStr::new(v)));
        assert_eq!(parse_mode(None), Mode::Fast { explicit: false }, "unset");
        assert_eq!(mode("fast"), Mode::Fast { explicit: true });
        assert_eq!(mode("title"), Mode::Title);
        assert_eq!(mode("free"), Mode::Free);
        assert_eq!(mode("FREE"), Mode::Free);
        assert_eq!(mode(" Title\r"), Mode::Title);
        assert_eq!(mode("ccd"), Mode::Ccd);
        assert_eq!(mode(" CCD\r"), Mode::Ccd);
    }

    #[test]
    fn cores_mode_reads_empty_and_other_values_as_fast() {
        let mode = |v: &str| parse_mode(Some(OsStr::new(v)));
        for value in ["", " ", "fre", "freely", "1"] {
            assert_eq!(mode(value), Mode::Fast { explicit: false }, "{value:?}");
        }
    }

    #[test]
    fn failed_resume_closes_the_new_thread() {
        let thread = std::ptr::NonNull::<c_void>::dangling().as_ptr();
        let mut closed = std::ptr::null_mut();
        assert!(!resume_created_thread(
            thread,
            0,
            |_| u32::MAX,
            |handle| closed = handle,
        ));
        assert_eq!(closed, thread);
    }

    #[test]
    fn caller_suspended_threads_are_not_resumed_or_closed() {
        let thread = std::ptr::NonNull::<c_void>::dangling().as_ptr();
        assert!(resume_created_thread(
            thread,
            CREATE_SUSPENDED,
            |_| panic!("a caller-suspended thread must stay suspended"),
            |_| panic!("a caller-suspended thread must stay open"),
        ));
    }

    #[test]
    fn symmetric_l3_domains_are_all_alike_by_default() {
        // #1802: binding the title to one CCD gave more long frames.
        assert_eq!(
            largest_cache_mask(&[(32, SECOND), (32, FIRST)], FIRST | SECOND, false),
            FIRST | SECOND
        );
    }

    #[test]
    fn symmetric_l3_domains_choose_one_console_sized_domain_with_ccd() {
        assert_eq!(
            largest_cache_mask(&[(32, SECOND), (32, FIRST)], FIRST | SECOND, true),
            FIRST
        );
    }

    #[test]
    fn symmetric_l3_domains_smaller_than_console_keep_the_union() {
        let first = 0x0fff;
        let second = 0x0fff_0000;
        for one_domain in [false, true] {
            assert_eq!(
                largest_cache_mask(&[(32, first), (32, second)], first | second, one_domain),
                first | second
            );
        }
    }

    #[test]
    fn symmetric_l3_tie_uses_the_exact_console_processor_threshold() {
        let fourteen = (1u64 << CONSOLE_PROCESSORS) - 1;
        let second_fourteen = fourteen << 16;
        assert_eq!(
            largest_cache_mask(&[(32, second_fourteen), (32, fourteen)], fourteen | second_fourteen, true),
            fourteen
        );

        let thirteen = (1u64 << (CONSOLE_PROCESSORS - 1)) - 1;
        let second_thirteen = thirteen << 16;
        assert_eq!(
            largest_cache_mask(&[(32, second_thirteen), (32, thirteen)], thirteen | second_thirteen, true),
            thirteen | second_thirteen
        );
    }

    #[test]
    fn unequal_l3_sizes_keep_the_largest_domain() {
        // An X3D part: the stacked-cache CCD, in either mode.
        for one_domain in [false, true] {
            assert_eq!(
                largest_cache_mask(&[(32, FIRST), (96, SECOND)], FIRST | SECOND, one_domain),
                SECOND
            );
        }
    }

    #[test]
    fn a_single_largest_l3_domain_keeps_existing_selection() {
        let larger_cache = 0x0fff;
        let smaller_cache = 0xffff_0000;
        for one_domain in [false, true] {
            assert_eq!(
                largest_cache_mask(&[(96, larger_cache), (32, smaller_cache)], larger_cache | smaller_cache, one_domain),
                larger_cache
            );
        }
    }

    #[test]
    fn selected_l3_mask_is_limited_to_the_fastest_class() {
        let first = 0xffff;
        let fastest = 0x00ff;
        assert_eq!(largest_cache_mask(&[(96, first)], fastest, false), fastest);
    }

    #[test]
    fn no_l3_cache_data_returns_an_empty_mask() {
        assert_eq!(largest_cache_mask(&[], u64::MAX, false), 0);
    }

    #[test]
    fn hybrid_dual_cluster_selects_p_and_e_masks_correctly() {
        // 4P+8E mobile (8 P-threads + 8 E-threads): foreground stays free unless
        // explicit fast, while bulk background workers still isolate to E-cores.
        let p4 = 0x00FFu64;
        let e8 = 0xFF00u64;
        let all_4p8e = p4 | e8;
        assert_eq!(
            select_masks(p4, e8, all_4p8e, false, false),
            Masks { fast: None, background: Some(0xFF00) }
        );
        assert_eq!(
            select_masks(p4, e8, all_4p8e, false, true),
            Masks { fast: None, background: None }
        );
        assert_eq!(
            select_masks(p4, e8, all_4p8e, true, false),
            Masks { fast: Some(0x00FF), background: Some(0xFF00) }
        );

        // Exact boundary: 9 auto-frees foreground (background still isolates), 10 binds P + E
        let p9 = (1u64 << 9) - 1;
        let all_9_4 = (1u64 << 13) - 1;
        let e_9_4 = all_9_4 & !p9;
        assert_eq!(
            select_masks(p9, e_9_4, all_9_4, false, false),
            Masks { fast: None, background: Some(e_9_4 as usize) }
        );
        assert_eq!(
            select_masks(p9, e_9_4, all_9_4, true, false),
            Masks { fast: Some(p9 as usize), background: Some(e_9_4 as usize) }
        );

        let p10 = (1u64 << 10) - 1;
        let all_10_4 = (1u64 << 14) - 1;
        let e_10_4 = all_10_4 & !p10;
        assert_eq!(
            select_masks(p10, e_10_4, all_10_4, false, false),
            Masks { fast: Some(p10 as usize), background: Some(e_10_4 as usize) }
        );

        // Fewer than 2 E-threads: keeps P-core pinning but disables E-core isolation
        let e1 = 1u64 << 12;
        let p6 = 0x0FFFu64;
        assert_eq!(
            select_masks(p6, e1, p6 | e1, false, false),
            Masks { fast: Some(0x0FFF), background: None }
        );

        // 6P+4E desktop (12 P-threads 0-11, 4 E-cores 12-15)
        let e4 = 0xF000u64;
        let all_6p4e = p6 | e4;
        assert_eq!(
            select_masks(p6, e4, all_6p4e, false, false),
            Masks { fast: Some(0x0FFF), background: Some(0xF000) }
        );
        // Restricted process affinity mask (e.g. only 2 E-cores allowed)
        let restricted = p6 | 0x3000u64;
        assert_eq!(
            select_masks(p6, e4, restricted, false, false),
            Masks { fast: Some(0x0FFF), background: Some(0x3000) }
        );
        // LARP_BG_CORES=free keeps P-core pinning while leaving background free
        assert_eq!(
            select_masks(p6, e4, all_6p4e, false, true),
            Masks { fast: Some(0x0FFF), background: None }
        );

        // 8P+8E desktop (16 P-threads 0-15, 8 E-cores 16-23)
        let p8 = 0xFFFFu64;
        let e8_hi = 0x00FF_0000u64;
        let all_8p8e = p8 | e8_hi;
        assert_eq!(
            select_masks(p8, e8_hi, all_8p8e, false, false),
            Masks { fast: Some(0xFFFF), background: Some(0x00FF_0000) }
        );

        // Uniform CPU: nothing bound
        assert_eq!(
            select_masks(0xFFFF, 0, 0xFFFF, false, false),
            Masks { fast: None, background: None }
        );
    }

    #[test]
    fn uniform_class_asymmetric_l3_keeps_cache_preference_even_under_10_logical() {
        // Uniform efficiency class with an asymmetric 8-thread larger L3 domain
        // (e.g. smaller X3D/asymmetric cache CCD): efficiency == 0, so the hybrid
        // P-core oversubscription guard must not disable cache-domain pinning.
        let larger = 0x00FFu64;
        let smaller = 0xFF00u64;
        assert_eq!(
            select_masks(larger, 0, larger | smaller, false, false),
            Masks { fast: Some(0x00FF), background: None }
        );
    }

    #[test]
    fn bg_cores_switch_parses_case_whitespace_and_unknown_values() {
        use super::parse_bg_cores_free;
        use std::ffi::OsStr;
        let free = |v: &str| parse_bg_cores_free(Some(OsStr::new(v)));
        assert!(!parse_bg_cores_free(None));
        assert!(free("free"));
        assert!(free("FREE"));
        assert!(free(" off\r"));
        assert!(free("0"));
        assert!(!free("ecores"));
        assert!(!free("auto"));
        assert!(!free(""));
        assert!(!free("typo"));
    }

    #[test]
    fn uniform_class_dual_l3_domain_keeps_foreground_cache_preference_and_disables_ecore_isolation() {
        // One efficiency class (0) across two 8C/16T L3 domains (e.g. dual-CCD Ryzen):
        // no lower EfficiencyClass exists, so background/E-core isolation must stay None.
        let allowed = 0xFFFF_FFFFu64;
        let cores = [(0u8, 0x0000_FFFFu64), (0u8, 0xFFFF_0000u64)];
        let efficiency = efficiency_cores_mask(&cores);
        assert_eq!(efficiency, 0);

        let preferred = largest_cache_mask(&[(32, 0x0000_FFFF), (32, 0xFFFF_0000)], allowed, true);
        assert_eq!(preferred, 0x0000_FFFF);
        assert_eq!(
            select_masks(preferred, efficiency, allowed, false, false),
            Masks { fast: Some(0x0000_FFFF), background: None }
        );
    }

    #[test]
    fn unbound_reason_distinguishes_no_preferred_cores_from_all_alike() {
        let preferred_p = 0x0000_FFFFu64;
        let e_only = unbound_reason(preferred_p & 0xFFFF_0000, 0xFFFF_0000)
            .expect("E-only mask stays unbound");
        assert!(e_only.contains("none of the host's preferred cores"), "{e_only}");

        let p_only = unbound_reason(preferred_p & 0x0000_FFFF, 0x0000_FFFF)
            .expect("P-only mask stays unbound");
        assert!(p_only.contains("all alike"), "{p_only}");

        assert_eq!(unbound_reason(preferred_p & 0xFFFF_FFFF, 0xFFFF_FFFF), None);
    }
}
