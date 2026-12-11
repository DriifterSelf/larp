//! Environment-variable feature flags for GPU CPU-overhead optimizations.
//! Every optimization defaults to ON; set `<FLAG>=0` or `<FLAG>=off` to
//! disable it for A/B testing without rebuilding.

use std::sync::OnceLock;

#[inline]
pub(crate) fn env_bool(cell: &OnceLock<bool>, var: &str, label: &str) -> bool {
    *cell.get_or_init(|| {
        let on = flag_on(std::env::var_os(var).as_deref());
        tracing::info!(on, "perf: {label} ({var})");
        on
    })
}

/// Whether a flag's value leaves its optimization on: unset, or anything but
/// `0` / `off`. The value is trimmed first: `set LARP_OPT_COPY_BATCH=0 ` in a
/// `.cmd` keeps the space, and the switch must still turn the path off.
fn flag_on(value: Option<&std::ffi::OsStr>) -> bool {
    value
        .and_then(|v| v.to_str())
        .map(str::trim)
        .is_none_or(|v| v != "0" && !v.eq_ignore_ascii_case("off"))
}

/// `LARP_OVERLAY_OFF_PRESENT` (on unless `0`/`off`): the performance panel
/// is made and drawn into a picture on a thread of its own
/// (`crate::overlay::off_present`); the present takes the last finished
/// picture and never waits for one. Off, both run on the present (about
/// 15 ms at each refresh at 4K). For A/B runs.
#[inline]
pub(crate) fn overlay_off_present() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_OVERLAY_OFF_PRESENT", "overlay: the panel made and drawn off the present")
}

#[inline]
pub(crate) fn fast_heap_tables() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_FAST_HEAP_TABLES", "fast heap table cache")
}

/// `LARP_HEAP_PASS_FAST` (on by default, `=0` turns it off): the heap pass (`crate::draw`) finds the watches a
/// change meets through a sorted index instead of a scan of all of them, and keeps the list of copy spans
/// between passes.
#[inline]
pub(crate) fn heap_pass_fast() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_HEAP_PASS_FAST", "heap pass sorted watch index")
}

#[inline]
pub(crate) fn opt_copy_batch() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_OPT_COPY_BATCH", "copy-upload batching & coalescing")
}

#[inline]
pub(crate) fn opt_view_mirror() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_OPT_VIEW_MIRROR", "descriptor view mirror fast path")
}

#[inline]
pub(crate) fn opt_list_reuse() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_OPT_LIST_REUSE", "command-list reset/recycle fast path")
}

#[inline]
pub(crate) fn opt_release_held() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(
        &ON,
        "LARP_OPT_RELEASE_HELD",
        "non-blocking release_held + bounded COM reaper",
    )
}

/// Whether to install the title's native fence wait detour on supported builds.
pub fn opt_fence_wait() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_OPT_FENCE_WAIT", "title fence wait")
}

#[inline]
pub(crate) fn opt_skip_untouched_lists() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(
        &ON,
        "LARP_OPT_SKIP_UNTOUCHED_LISTS",
        "skip submitting untouched title command lists",
    )
}

/// Whether an opt-in flag is explicitly enabled: trimmed value is set and not
/// `0` / `off` / `false` / `no` / empty.
fn flag_opt_in(value: Option<&std::ffi::OsStr>) -> bool {
    value
        .and_then(|v| v.to_str())
        .map(str::trim)
        .is_some_and(|v| {
            !v.is_empty()
                && v != "0"
                && !v.eq_ignore_ascii_case("off")
                && !v.eq_ignore_ascii_case("false")
                && !v.eq_ignore_ascii_case("no")
        })
}

/// The fed heap's copies as one compute scatter (`crate::heapscatter`)
/// instead of a `CopyBufferRegion` call each. Opt-in (`LARP_OPT_HEAP_SCATTER=1`,
/// default off); promote to default ON after hardware soak across Windows
/// NVIDIA/AMD and Linux/Proton, or remove if superseded.
#[inline]
pub(crate) fn opt_heap_scatter() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = flag_opt_in(std::env::var_os("LARP_OPT_HEAP_SCATTER").as_deref());
        tracing::info!(
            on,
            "perf: fed heap copies as one compute scatter (LARP_OPT_HEAP_SCATTER, opt-in)"
        );
        on
    })
}

#[cfg(test)]
mod tests {
    use super::{flag_on, flag_opt_in};
    use std::ffi::OsStr;

    #[test]
    fn unset_or_other_values_leave_the_optimization_on() {
        assert!(flag_on(None));
        assert!(flag_on(Some(OsStr::new("1"))));
        assert!(flag_on(Some(OsStr::new("on"))));
        assert!(flag_on(Some(OsStr::new(""))));
    }

    #[test]
    fn zero_or_off_turn_it_off_even_with_spaces() {
        for v in ["0", "off", "OFF", "Off", "0 ", " 0", "off ", "\t0\r\n"] {
            assert!(
                !flag_on(Some(OsStr::new(v))),
                "{v:?} should turn the flag off"
            );
        }
    }

    #[test]
    fn opt_in_flags_default_off_and_require_explicit_enable() {
        assert!(!flag_opt_in(None));
        for v in ["", "  ", "0", "0 ", "off", "OFF", "false", "NO", "\t0\r\n"] {
            assert!(
                !flag_opt_in(Some(OsStr::new(v))),
                "{v:?} should leave opt-in flag off"
            );
        }
        for v in ["1", "1 ", " 1", "on", "ON", "true", "yes"] {
            assert!(
                flag_opt_in(Some(OsStr::new(v))),
                "{v:?} should enable opt-in flag"
            );
        }
    }
}
