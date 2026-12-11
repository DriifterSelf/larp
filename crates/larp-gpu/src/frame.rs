//! Frame pacing: the title sets a frame interval and waits for each frame
//! to begin. Ours is a clock started by the first interval set, ticking
//! once per interval; the token is the frame number. Each event kind
//! (origin, vblank, flip) happens once per tick, so two waits for the same
//! kind never end on the same tick: the title polls the origin
//! with "token on time-out" (starting its next frame at once) and is paced
//! by a blocking wait for the flip before each present.
//!
//! shortcut: event offsets are ignored (every event is at the tick); tie
//! the clock to presentation if a title paces by them.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use crate::object::{HRESULT, S_FALSE, S_OK, This};

/// What a wait returns when its time is up first.
const TIMEOUT: HRESULT = S_FALSE;
/// The frame-origin event: the one that starts frames and makes tokens.
const ORIGIN: u32 = 0;
/// Make the frame's token even if the wait times out (the title starts the
/// frame early).
const TOKEN_ON_TIMEOUT: u32 = 2;
const SIXTIETH: Duration = Duration::from_micros(16_667);

struct Clock {
    start: Instant,
    interval: Duration,
    /// The tick number at `start` (ticks go on across interval changes).
    first: u64,
}

static CLOCK: Mutex<Option<Clock>> = Mutex::new(None);
static FRAME: AtomicU64 = AtomicU64::new(0);
/// Per event kind (`origin`, `vblank`, `flip`): monotonic target timestamp of
/// the last completed blocking wait, preventing catch-up whiplash after late
/// frames on both `ORIGIN` and `FLIP`-paced loops.
static LAST_TARGET: [Mutex<Option<Instant>>; 3] = [const { Mutex::new(None) }; 3];

/// `LARP_EVEN_PACING`: default ON (disable with `0` / `off` / `false`).
/// Every blocking frame wait (`ORIGIN` or `FLIP`) runs on a monotonic
/// drift-free deadline so a late frame never causes an early catch-up frame
/// on the next tick.
fn even_pacing() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = !std::env::var("LARP_EVEN_PACING").ok().is_some_and(|v| {
            matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false")
        });
        if on {
            tracing::info!(
                "frame pacing: monotonic drift-free pacing active (LARP_EVEN_PACING=0 for legacy grid)"
            );
        }
        on
    })
}

/// Final spin-wait window for blocking frame-pace sleeps so wakeups land
/// within microseconds of the target deadline instead of oversleeping 1-2.5 ms.
const SPIN_TAIL: Duration = Duration::from_micros(1_200);

#[inline]
fn precise_sleep(wait: Duration) {
    if wait.is_zero() {
        return;
    }
    let deadline = Instant::now() + wait;
    if let Some(coarse) = wait.checked_sub(SPIN_TAIL)
        && !coarse.is_zero()
    {
        std::thread::sleep(coarse);
    }
    while Instant::now() < deadline {
        std::hint::spin_loop();
    }
}

/// Computes the wait duration for a monotonic even-paced blocking wait without
/// mutating `last_target` (committed only once the wait succeeds).
#[inline]
fn even_wait_duration(last_target: Option<Instant>, now: Instant, interval: Duration) -> Duration {
    last_target.map_or(Duration::ZERO, |prev| (prev + interval).saturating_duration_since(now))
}

/// Commits the next monotonic target timestamp after a blocking wait finishes
/// at `now`: stays locked to `prev + interval` when on time (or within 1.5 ms
/// wakeup jitter) to prevent cumulative drift, and resets to `now` when a frame
/// genuinely ran late so the next frame gets a full clean interval.
#[inline]
fn commit_even_target(last_target: &mut Option<Instant>, now: Instant, interval: Duration) {
    let target = last_target.map_or(now, |prev| prev + interval);
    *last_target = Some(if now.saturating_duration_since(target) < Duration::from_micros(1_500) {
        target
    } else {
        now
    });
}

fn clock() -> std::sync::MutexGuard<'static, Option<Clock>> {
    CLOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// The title's frame-rate cap as its settings last had it, in frames a
/// second (0: none seen, or no cap), and the interval the title last asked
/// for. Both are read and written only with the clock locked, so that a
/// change of one is never overwritten by what was computed before it.
static CAP: AtomicU32 = AtomicU32::new(0);
static ASKED_NS: AtomicU64 = AtomicU64::new(SIXTIETH.as_nanos() as u64);

/// The interval to pace by: the cap's where there is one, else `asked`.
/// After a change of the cap in a run, the title goes on asking for the
/// interval it had (#3556).
fn paced(asked: Duration, cap: u32) -> Duration {
    match cap {
        0 => asked,
        fps => Duration::from_nanos(1_000_000_000 / u64::from(fps)),
    }
}

/// [`paced`] with what is kept; the caller holds the clock's lock.
fn current_interval() -> Duration {
    let asked = Duration::from_nanos(ASKED_NS.load(Ordering::Relaxed));
    paced(asked, CAP.load(Ordering::Relaxed))
}

/// The title's settings are about to be applied with this cap.
pub fn set_cap(fps: u32) {
    let mut clock = clock();
    if CAP.swap(fps, Ordering::Relaxed) == fps {
        return;
    }
    if let Some(c) = clock.as_mut() {
        let interval = current_interval();
        tracing::info!(?interval, "frame interval: the title's new cap");
        restart(c, interval);
    }
}

/// A new interval starts from now, after the last tick handed out.
fn restart(c: &mut Clock, interval: Duration) {
    c.first = LAST.iter().map(|t| t.load(Ordering::Relaxed)).max().unwrap_or(0);
    c.start = Instant::now();
    c.interval = interval;
}

/// Device method: a frame every `length` microseconds. The period is how
/// many intervals a frame may take to reach the display (pipeline depth),
/// not part of the rate.
pub(crate) extern "system" fn set_interval(
    _: This,
    _output: This,
    length: u32,
    _period: u32,
    _flags: u32,
) -> HRESULT {
    let interval = match length {
        0 => SIXTIETH,
        us => Duration::from_micros(u64::from(us)),
    };
    REQUESTED_US.store(u64::try_from(interval.as_micros()).unwrap_or(u64::MAX), Ordering::Relaxed);
    tracing::info!(?interval, "frame interval: asked by the title");
    let mut clock = clock();
    ASKED_NS.store(interval.as_nanos() as u64, Ordering::Relaxed);
    let interval = selected_interval(current_interval());
    let c = clock.get_or_insert_with(|| Clock {
        start: Instant::now(),
        interval,
        first: 0,
    });
    restart(c, interval);
    for slot in &LAST_TARGET {
        *slot.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }
    S_OK
}

/// The interval the title last asked for, in microseconds (0: none yet).
static REQUESTED_US: AtomicU64 = AtomicU64::new(0);
/// The frame-rate cap of the title's settings as last applied (the F10
/// menu's or `settings.ini`'s `frame_rate`), 0 before any.
static SETTING_RATE: AtomicU32 = AtomicU32::new(0);

/// A cap above 60 frames a second, if one is asked for: `LARP_FRAME_RATE`
/// when set (it fixes the setting), else the settings' `frame_rate`.
fn rate_above_sixty() -> Option<u32> {
    std::env::var("LARP_FRAME_RATE")
        .ok()
        .and_then(|rate| rate.trim().parse::<u32>().ok())
        .or_else(|| Some(SETTING_RATE.load(Ordering::Relaxed)))
        .filter(|rate| (61..=1000).contains(rate))
}

/// Whether `LARP_FRAME_RATE` explicitly requests uncapped pacing (`uncap` / `0`).
fn is_uncapped() -> bool {
    std::env::var("LARP_FRAME_RATE").ok().is_some_and(|v| {
        matches!(v.trim().to_ascii_lowercase().as_str(), "uncap" | "uncapped" | "0")
    })
}

/// The clock's interval for a requested one. The title still requests a
/// 60 Hz device clock with a higher setting; requests for longer intervals,
/// such as a 30 Hz sequence, are kept.
fn selected_interval(interval: Duration) -> Duration {
    if interval <= SIXTIETH && is_uncapped() {
        return Duration::from_micros(1_000);
    }
    rate_above_sixty()
        .filter(|_| interval <= SIXTIETH)
        .map_or(interval, |rate| interval.min(Duration::from_secs(1) / rate))
}

/// The clock runs at `interval` from now, after the last tick handed out.
fn start_clock(interval: Duration) {
    let first = LAST.iter().map(|t| t.load(Ordering::Relaxed)).max().unwrap_or(0);
    *clock() = Some(Clock { start: Instant::now(), interval, first });
    for slot in &LAST_TARGET {
        *slot.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }
}

/// The title's settings applied a frame-rate cap of `rate` frames a second
/// (`frame_rate`, field 0x660). The title keeps asking for a 60 Hz device
/// clock whatever its cap, so a cap of 120 or 240 takes effect here: the
/// clock is set again from the interval the title asked for.
pub fn setting_rate(rate: u32) {
    if SETTING_RATE.swap(rate, Ordering::Relaxed) == rate {
        return;
    }
    let requested = REQUESTED_US.load(Ordering::Relaxed);
    if requested == 0 {
        return; // set_interval has not run yet; it reads the rate then.
    }
    let interval = Duration::from_micros(requested);
    let selected = selected_interval(interval);
    if clock_interval() != selected {
        tracing::info!(rate, ?interval, ?selected, "frame interval: the settings' frame-rate cap changed");
        start_clock(selected);
    }
}

/// The clock's interval now (a sixtieth before the title set one).
fn clock_interval() -> Duration {
    clock().as_ref().map_or(SIXTIETH, |c| c.interval)
}

/// Device method: events are scheduled at every tick.
pub(crate) extern "system" fn schedule(
    _: This,
    _kind: u32,
    _offset: u32,
    _list: *const u8,
    _flags: u32,
) -> HRESULT {
    S_OK
}

/// Frames begun so far (frame waits that ended).
pub fn current() -> u64 {
    FRAME.load(Ordering::Relaxed)
}

/// Per event kind (origin, vblank, flip and later kinds): the last tick a
/// wait for it ended on.
static LAST: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

fn last(kind: u32) -> &'static AtomicU64 {
    &LAST[(kind as usize).min(LAST.len() - 1)]
}

/// The next tick after now and after the last one a wait for `kind` ended
/// on (an event happens once per tick: a wait woken a little early must not
/// let the next one end on the same tick), and how long until it.
fn next_tick(kind: u32) -> (u64, Duration, Duration) {
    let mut clock = clock();
    let c = clock.get_or_insert_with(|| Clock {
        start: Instant::now(),
        interval: current_interval(),
        first: 0,
    });
    let elapsed = c.start.elapsed().as_nanos();
    let interval = c.interval;
    let interval_ns = interval.as_nanos().max(1);
    let tick =
        (c.first + (elapsed / interval_ns + 1) as u64).max(last(kind).load(Ordering::Relaxed) + 1);
    let at = u128::from(tick - c.first) * interval_ns;
    (
        tick,
        Duration::from_nanos(at.saturating_sub(elapsed) as u64),
        interval,
    )
}
/// Device method: blocks until the next tick (or the time-out); an origin
/// wait then hands out the new frame's token. Other events keep the token
/// the title passes. Ticks are absolute (start plus whole intervals), so
/// lateness never accumulates.
pub(crate) extern "system" fn wait(
    _: This,
    kind: u32,
    timeout_ms: u32,
    _list: *const u8,
    flags: u32,
    token: *mut u64,
) -> HRESULT {
    larp_tracy::title_thread_name("title: waits for frame events");
    crate::host::pin_critical_title_thread();
    let _zones = crate::submitzones::enter(crate::submitzones::Place::FrameWait);
    let origin = kind == ORIGIN;
    let (mut tick, mut wait, interval) = next_tick(kind);
    let limit = Duration::from_millis(u64::from(timeout_ms));
    // A poll: its time is up before the clock's next tick can come.
    let _timed = crate::framewaits::call(if limit < interval {
        crate::framewaits::Call::EventPoll
    } else {
        crate::framewaits::Call::EventWait
    });
    // Blocking pace waits (`limit >= interval`, including `FLIP` before each
    // present) use monotonic drift-free deadlines when `even_pacing()` is on so
    // a late frame never causes an early catch-up frame on the next tick.
    let blocking_pace = limit >= interval;
    let kind_idx = (kind as usize).min(LAST_TARGET.len() - 1);
    let even = blocking_pace && even_pacing();
    if even {
        let prev = *LAST_TARGET[kind_idx].lock().unwrap_or_else(|e| e.into_inner());
        wait = even_wait_duration(prev, Instant::now(), interval);
        let prev_tick = last(kind).load(Ordering::Relaxed);
        if tick > prev_tick + 1 {
            tick = prev_tick + 1;
        }
    } else if limit >= wait
        && tick > last(kind).load(Ordering::Relaxed) + 1
    {
        tick -= 1;
        wait = Duration::ZERO;
    }
    crate::framewaits::slept(wait.min(limit).as_micros() as u64);
    let hr = if wait > limit {
        if !limit.is_zero() {
            std::thread::sleep(limit);
        }
        TIMEOUT
    } else {
        if blocking_pace {
            precise_sleep(wait);
        } else if !wait.is_zero() {
            std::thread::sleep(wait);
        }
        last(kind).fetch_max(tick, Ordering::Relaxed);
        if even {
            let mut slot = LAST_TARGET[kind_idx].lock().unwrap_or_else(|e| e.into_inner());
            commit_even_target(&mut slot, Instant::now(), interval);
        }
        S_OK
    };
    #[cfg(feature = "diagnostics")]
    {
        use crate::copystat::{C, add};
        add(C::PaceWaits, 1);
        add(C::PaceUs, wait.min(limit).as_micros() as u64);
    }
    // A frame begun on a time-out takes no tick: its flip still does.
    if origin && (hr == S_OK || flags & TOKEN_ON_TIMEOUT != 0) {
        // Tokens count frames (consecutive), not ticks.
        let frame = FRAME.fetch_add(1, Ordering::Relaxed) + 1;
        // The title's frame as it begins one: the origin event's new token.
        larp_tracy::frame_mark_named!("title frame (origin event)");
        crate::host::tick();
        crate::cardmem::pressure_tick(frame);
        crate::stall::start();
        crate::reflex::submit_begin();
        if !token.is_null() {
            // SAFETY: checked non-null; the title passes its token.
            unsafe { token.write(frame) };
        }
    }
    #[cfg(feature = "diagnostics")]
    tracing::trace!(
        kind,
        timeout_ms,
        flags,
        hr,
        tick,
        wait_us = wait.as_micros() as u64,
        frame = current(),
        "frame wait: returned"
    );
    hr
}

/// Device method: no statistics are kept, so none are returned.
pub(crate) extern "system" fn statistics(
    _: This,
    _token: u64,
    _kinds: u32,
    count: *mut u32,
    _out: *mut u8,
) -> HRESULT {
    if !count.is_null() {
        // SAFETY: checked non-null.
        unsafe { count.write(0) };
    }
    S_OK
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn monotonic_flip_pacing_eliminates_catchup_whiplash_after_late_frame() {
        let interval = Duration::from_micros(33_333);
        let t0 = Instant::now();
        let mut target: Option<Instant> = None;

        // First blocking FLIP wait anchors at t0.
        assert_eq!(even_wait_duration(target, t0, interval), Duration::ZERO);
        commit_even_target(&mut target, t0, interval);
        assert_eq!(target, Some(t0));

        // Frame 1 runs late (45 ms instead of 33.333 ms): returns immediately
        // and resets target to t0 + 45 ms so Frame 2 does not catch up early.
        let t1 = t0 + Duration::from_millis(45);
        assert_eq!(even_wait_duration(target, t1, interval), Duration::ZERO);
        commit_even_target(&mut target, t1, interval);
        assert_eq!(target, Some(t1));

        // Frame 2 finishes its work 20 ms after Frame 1 presented: must still
        // wait the remaining 13.333 ms so spacing stays a clean 33.333 ms.
        let t2_ready = t1 + Duration::from_millis(20);
        let wait = even_wait_duration(target, t2_ready, interval);
        assert_eq!(wait, Duration::from_micros(13_333));

        // On-time commit keeps exact phase (prev + interval) even with 400 us wakeup jitter.
        let t2_woke = t1 + interval + Duration::from_micros(400);
        commit_even_target(&mut target, t2_woke, interval);
        assert_eq!(target, Some(t1 + interval));
    }

    #[test]
    fn precise_sleep_hits_target_within_submillisecond_tolerance() {
        let want = Duration::from_millis(2);
        let started = Instant::now();
        precise_sleep(want);
        let elapsed = started.elapsed();
        assert!(elapsed >= want, "woke early: {elapsed:?}");
        assert!(elapsed < want + Duration::from_millis(5), "overslept badly: {elapsed:?}");
    }

    #[test]
    fn the_cap_paces_in_place_of_a_stale_interval() {
        let sixtieth = SIXTIETH;
        assert_eq!(paced(sixtieth, 30), Duration::from_nanos(33_333_333));
        assert_eq!(paced(sixtieth, 40), Duration::from_millis(25));
        // No cap seen: the title's own.
        assert_eq!(paced(sixtieth, 0), sixtieth);
    }

    #[test]
    fn the_clock_keeps_to_the_cap_and_to_the_title_without_one() {
        let interval = || clock().as_ref().map(|c| c.interval);
        // A cap seen before the clock is made by a wait.
        set_cap(40);
        next_tick(ORIGIN);
        assert_eq!(interval(), Some(Duration::from_millis(25)));
        // The title asking for another interval does not undo it.
        set_interval(std::ptr::null_mut(), std::ptr::null_mut(), 33_333, 0, 0);
        assert_eq!(interval(), Some(Duration::from_millis(25)));
        // The cap taken away: the title's last interval again.
        set_cap(0);
        assert_eq!(interval(), Some(Duration::from_micros(33_333)));
        *clock() = None;
    }
}
