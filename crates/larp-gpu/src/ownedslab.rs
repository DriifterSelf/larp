//! Host copies of memory the GPU owns outside the title's alias pool
//! (`crate::shadow`'s owned copies), placed in heaps shared by many.
//!
//! Each such copy was a committed buffer of its own. Making one is a call
//! into the kernel, 1 to 3 ms on an RTX 5060, on the title's render thread
//! that binds the view asking for it. A frame reset made about 210 of them
//! in one frame (190 to 370 ms of the reset's stall), and the world's entry
//! 2,320 (640 ms). Placing a buffer in a heap made already takes
//! microseconds.
//!
//! A copy is placed at the next free offset of the heap made last, and a
//! range is never placed twice: a heap is zeroed when it is made, so a copy
//! starts with zeroed bytes, as a committed buffer did. When a copy does not
//! fit, a new heap is made and the last one is let go here: each placed copy
//! holds its heap (`crate::poolheap::hold`), so a heap goes with the last
//! copy in it, after the card is done with that copy. A copy larger than
//! [`LARGEST`] is committed as before, and so is one whose heap or placement
//! the host refuses.
//!
//! **What heaps keep.** A copy that lives on keeps its whole heap, with the
//! ranges of copies gone before it. So the bytes of the copies alive
//! (`Counts::live`) and of the heaps they keep (`Counts::kept`) are
//! counted, and a heap is made only while the heaps kept, with it, stay
//! within twice the copies alive and [`SLACK`] ([`may_grow`]). Past that a
//! copy is committed on its own until copies are let go. So the heaps
//! kept never pass twice the most bytes of copies alive at once, the slack
//! and the heap being filled; a committed buffer each kept the bytes alive.

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_HEAP_DESC, D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS, D3D12_HEAP_PROPERTIES,
    D3D12_HEAP_TYPE_DEFAULT, ID3D12Heap, ID3D12Resource,
};
use windows::core::{GUID, HRESULT, IUnknown, Interface};

/// The bytes of a heap.
const HEAP: u64 = 16 << 20;
/// The largest copy placed: one heap holds 16 of them at least.
const LARGEST: u64 = 1 << 20;
/// A buffer's placement alignment.
const ALIGN: u64 = 1 << 16;
/// What the heaps kept may hold past twice the copies alive.
const SLACK: u64 = 64 << 20;

/// The bytes of copies placed and alive, and of the heaps that hold them
/// (with the one placed in now).
#[derive(Default)]
struct Counts {
    live: AtomicU64,
    kept: AtomicU64,
}

static COUNTS: Counts = Counts {
    live: AtomicU64::new(0),
    kept: AtomicU64::new(0),
};

/// A heap's share of `Counts::kept`, given back when the last copy in it
/// and the heap's turn as the one placed in are over.
struct Book {
    counts: &'static Counts,
}

impl Drop for Book {
    fn drop(&mut self) {
        self.counts.kept.fetch_sub(HEAP, Relaxed);
    }
}

/// Returns a freed `(heap_id, offset, bytes)` range back into its slab state.
trait FreeSink: Send + Sync {
    fn release(&self, heap_id: usize, offset: u64, bytes: u64);
}

#[derive(Clone)]
enum SinkRef {
    Static(&'static dyn FreeSink),
    #[cfg(test)]
    Shared(Arc<dyn FreeSink>),
}

impl SinkRef {
    fn release(&self, heap_id: usize, offset: u64, bytes: u64) {
        match self {
            SinkRef::Static(s) => s.release(heap_id, offset, bytes),
            #[cfg(test)]
            SinkRef::Shared(s) => s.release(heap_id, offset, bytes),
        }
    }
}

/// A copy's place: kept with the copy (or its resource private data), it counts
/// the copy's bytes as alive and returns its `[offset, offset + bytes)` range
/// to the heap's free list when released.
pub(crate) struct Placed {
    counts: &'static Counts,
    sink: SinkRef,
    heap_id: usize,
    offset: u64,
    bytes: u64,
}

impl Drop for Placed {
    fn drop(&mut self) {
        self.counts.live.fetch_sub(self.bytes, Relaxed);
        self.sink.release(self.heap_id, self.offset, self.bytes);
    }
}

/// Where in a heap whose next free offset is `next` a buffer of `size`
/// bytes goes (the offset, and the next free one after it); `None` if it
/// does not fit.
#[cfg_attr(not(test), allow(dead_code))]
fn fit(next: u64, size: u64) -> Option<(u64, u64)> {
    let at = next.checked_next_multiple_of(ALIGN)?;
    let end = at.checked_add(size.checked_next_multiple_of(ALIGN)?)?;
    (end <= HEAP).then_some((at, end))
}

/// Whether one more heap may be made for a copy of `size` bytes, with
/// `live` bytes of copies alive and `kept` bytes of heaps kept.
fn may_grow(live: u64, kept: u64, size: u64) -> bool {
    kept.saturating_add(HEAP)
        <= live
            .saturating_add(size)
            .saturating_mul(2)
            .saturating_add(SLACK)
}

/// One 16 MiB heap with bump-from-pristine (`fresh..HEAP`) and coalesced
/// reusable freed ranges (`free`).
struct SlabHeap<H> {
    heap: H,
    /// Bytes `[fresh, HEAP)` have never been placed and remain zero-initialized.
    fresh: u64,
    /// Freed ranges `[offset, offset + len)` inside `[0, fresh)`, coalesced.
    free: BTreeMap<u64, u64>,
    live_bytes: u64,
    _book: Arc<Book>,
}

impl<H> SlabHeap<H> {
    fn empty(&self) -> bool {
        self.live_bytes == 0
    }
}

struct SlabsState<H> {
    counts: &'static Counts,
    heaps: Vec<Option<SlabHeap<H>>>,
}

impl<H> SlabsState<H> {
    const fn new(counts: &'static Counts) -> Self {
        Self { counts, heaps: Vec::new() }
    }

    /// Finds the fullest existing heap that can fit `bytes`, returning
    /// `(heap_idx, offset, needs_zero)`.
    fn find_fit(&mut self, bytes: u64, allow_reuse: bool) -> Option<(usize, u64, bool)> {
        let mut best: Option<(u64, usize, u64, bool)> = None;
        for (idx, slot) in self.heaps.iter().enumerate() {
            let Some(h) = slot.as_ref() else { continue };
            let remaining = HEAP - h.live_bytes;
            if allow_reuse
                && let Some((&at, _)) = h.free.iter().find(|&(_, &len)| len >= bytes)
            {
                if best.as_ref().is_none_or(|b| remaining < b.0) {
                    best = Some((remaining, idx, at, true));
                }
                continue;
            }
            if h.fresh + bytes <= HEAP && best.as_ref().is_none_or(|b| remaining < b.0) {
                best = Some((remaining, idx, h.fresh, false));
            }
        }
        let (_, idx, at, needs_zero) = best?;
        let h = self.heaps[idx].as_mut()?;
        if needs_zero {
            let len = h.free.remove(&at)?;
            if len > bytes {
                h.free.insert(at + bytes, len - bytes);
            }
        } else {
            h.fresh += bytes;
        }
        h.live_bytes += bytes;
        self.counts.live.fetch_add(bytes, Relaxed);
        Some((idx, at, needs_zero))
    }

    fn install_and_take(&mut self, heap: H, bytes: u64) -> (usize, u64) {
        self.counts.kept.fetch_add(HEAP, Relaxed);
        let book = Arc::new(Book { counts: self.counts });
        self.counts.live.fetch_add(bytes, Relaxed);
        let made = SlabHeap {
            heap,
            fresh: bytes,
            free: BTreeMap::new(),
            live_bytes: bytes,
            _book: book,
        };
        let idx = match self.heaps.iter().position(Option::is_none) {
            Some(i) => {
                self.heaps[i] = Some(made);
                i
            }
            None => {
                self.heaps.push(Some(made));
                self.heaps.len() - 1
            }
        };
        (idx, 0)
    }

    fn release_range(&mut self, heap_id: usize, at: u64, bytes: u64) -> Vec<SlabHeap<H>> {
        let mut trimmed = Vec::new();
        let Some(Some(h)) = self.heaps.get_mut(heap_id) else {
            return trimmed;
        };
        let mut start = at;
        let mut len = bytes;
        if let Some((&prev_at, &prev_len)) = h.free.range(..start).next_back()
            && prev_at + prev_len == start
        {
            h.free.remove(&prev_at);
            start = prev_at;
            len += prev_len;
        }
        if let Some(&next_len) = h.free.get(&(start + len)) {
            h.free.remove(&(start + len));
            len += next_len;
        }
        h.free.insert(start, len);
        h.live_bytes = h.live_bytes.saturating_sub(bytes);

        let empty_count = self
            .heaps
            .iter()
            .filter(|slot| slot.as_ref().is_some_and(SlabHeap::empty))
            .count() as u64;
        let mut empty_bytes = empty_count * HEAP;
        let over_bound = self.counts.kept.load(Relaxed)
            > self
                .counts
                .live
                .load(Relaxed)
                .saturating_mul(2)
                .saturating_add(SLACK);
        let max_empty = if over_bound { HEAP } else { SLACK };
        if empty_bytes > max_empty {
            if self
                .heaps
                .get(heap_id)
                .and_then(Option::as_ref)
                .is_some_and(SlabHeap::empty)
                && let Some(h) = self.heaps[heap_id].take()
            {
                empty_bytes -= HEAP;
                trimmed.push(h);
            }
            for slot in self.heaps.iter_mut().rev() {
                if empty_bytes <= max_empty {
                    break;
                }
                if slot.as_ref().is_some_and(SlabHeap::empty)
                    && let Some(h) = slot.take()
                {
                    empty_bytes -= HEAP;
                    trimmed.push(h);
                }
            }
        }
        trimmed
    }
}

impl<H: Send> FreeSink for Mutex<SlabsState<H>> {
    fn release(&self, heap_id: usize, offset: u64, bytes: u64) {
        let trimmed = self
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .release_range(heap_id, offset, bytes);
        // Drop trimmed heaps outside the slab lock.
        drop(trimmed);
    }
}

fn place_in<H: Clone + Send>(
    state: &Mutex<SlabsState<H>>,
    sink: SinkRef,
    size: u64,
    allow_reuse: bool,
    make: impl FnOnce() -> Option<H>,
) -> Option<(H, u64, bool, Placed)> {
    if size == 0 || size > LARGEST {
        return None;
    }
    let bytes = size.next_multiple_of(ALIGN);
    let counts = {
        let mut s = state.lock().unwrap_or_else(|e| e.into_inner());
        let counts = s.counts;
        if let Some((heap_id, offset, needs_zero)) = s.find_fit(bytes, allow_reuse) {
            let heap = s.heaps[heap_id].as_ref()?.heap.clone();
            return Some((
                heap,
                offset,
                needs_zero,
                Placed { counts, sink, heap_id, offset, bytes },
            ));
        }
        if !may_grow(counts.live.load(Relaxed), counts.kept.load(Relaxed), bytes) {
            return None;
        }
        counts
    };
    let heap = make()?;
    let mut s = state.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((heap_id, offset, needs_zero)) = s.find_fit(bytes, allow_reuse) {
        let existing = s.heaps[heap_id].as_ref()?.heap.clone();
        drop(s);
        drop(heap);
        return Some((
            existing,
            offset,
            needs_zero,
            Placed { counts, sink, heap_id, offset, bytes },
        ));
    }
    if !may_grow(counts.live.load(Relaxed), counts.kept.load(Relaxed), bytes) {
        drop(s);
        drop(heap);
        return None;
    }
    let (heap_id, offset) = s.install_and_take(heap.clone(), bytes);
    Some((heap, offset, false, Placed { counts, sink, heap_id, offset, bytes }))
}

static SLABS: Mutex<SlabsState<ID3D12Heap>> = Mutex::new(SlabsState::new(&COUNTS));

/// A heap, offset in it, whether the range was reused and must be zeroed on
/// the GPU before use, and its [`Placed`] guard; `None` for a copy to commit
/// on its own.
pub(crate) fn place(size: u64) -> Option<(ID3D12Heap, u64, bool, Placed)> {
    if !on() {
        return None;
    }
    let allow_reuse = zero_source().is_some();
    place_in(&SLABS, SinkRef::Static(&SLABS), size, allow_reuse, make)
}

#[repr(C)]
struct SlabTag {
    methods: &'static Methods,
    refs: AtomicU32,
    placed: Placed,
}

#[repr(C)]
struct Methods {
    query: unsafe extern "system" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
}

static METHODS: Methods = Methods {
    query: SlabTag::query,
    add_ref: SlabTag::add_ref,
    release: SlabTag::release,
};

const SLAB_KEY: GUID = GUID::from_u128(0x9c4a_1e72_3b0d_4f85_a127_8d3e_44c9_b201);

impl SlabTag {
    unsafe extern "system" fn query(
        this: *mut c_void,
        iid: *const GUID,
        out: *mut *mut c_void,
    ) -> HRESULT {
        if out.is_null() {
            return windows::Win32::Foundation::E_POINTER;
        }
        // SAFETY: caller pointers and live `SlabTag`.
        unsafe {
            if !iid.is_null() && *iid == IUnknown::IID {
                SlabTag::add_ref(this);
                *out = this;
                return windows::Win32::Foundation::S_OK;
            }
            *out = std::ptr::null_mut();
        }
        windows::Win32::Foundation::E_NOINTERFACE
    }

    unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
        // SAFETY: live `SlabTag`.
        unsafe { &*this.cast::<SlabTag>() }.refs.fetch_add(1, Relaxed) + 1
    }

    unsafe extern "system" fn release(this: *mut c_void) -> u32 {
        // SAFETY: live `SlabTag`.
        let left = unsafe { &*this.cast::<SlabTag>() }
            .refs
            .fetch_sub(1, std::sync::atomic::Ordering::AcqRel)
            - 1;
        if left == 0 {
            // SAFETY: last COM reference, allocated via `Box::into_raw` in `attach`.
            unsafe { drop(Box::from_raw(this.cast::<SlabTag>())) };
        }
        left
    }
}

/// Binds `placed` to `buffer`'s lifetime so the slab range is returned only
/// once D3D12 destroys the resource (after descriptor slots and command lists
/// finish with it).
pub(crate) fn attach(buffer: &ID3D12Resource, placed: Placed) {
    let tag = Box::into_raw(Box::new(SlabTag {
        methods: &METHODS,
        refs: AtomicU32::new(1),
        placed,
    }));
    // SAFETY: `tag`'s first field is its COM vtable; `IUnknown` owns the initial ref.
    let unknown = unsafe { IUnknown::from_raw(tag.cast()) };
    // SAFETY: plain call on a live buffer.
    if unsafe { buffer.SetPrivateDataInterface(&SLAB_KEY, &unknown) }.is_err() {
        // Keep the range reserved while `buffer` may still live.
        std::mem::forget(unknown);
    }
}

static ZERO_QUEUE: Mutex<Vec<(ID3D12Resource, u64, u64)>> = Mutex::new(Vec::new());
static HAS_ZEROS: AtomicBool = AtomicBool::new(false);
static ZERO_SOURCE: OnceLock<ID3D12Resource> = OnceLock::new();

fn zero_source() -> Option<&'static ID3D12Resource> {
    if let Some(buf) = ZERO_SOURCE.get() {
        return Some(buf);
    }
    let host = crate::host::host()?;
    let (buffer, data) = host.upload_buffer(crate::hostmem::Pool::Upload, LARGEST)?;
    // SAFETY: `upload_buffer` mapped `LARGEST` bytes for writing; never modified again.
    unsafe { std::ptr::write_bytes(data, 0, LARGEST as usize) };
    crate::host::name(&buffer, || "owned slab zero source".into());
    let _ = ZERO_SOURCE.set(buffer);
    ZERO_SOURCE.get()
}

/// Queues GPU zeroing of `[at, at + len)` in `buffer` before the next
/// submission uses it.
pub(crate) fn queue_zero_range(buffer: &ID3D12Resource, at: u64, len: u64) {
    if len == 0 {
        return;
    }
    ZERO_QUEUE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push((buffer.clone(), at, len));
    HAS_ZEROS.store(true, std::sync::atomic::Ordering::Release);
}

/// Lock-free check whether reused slab ranges wait for GPU zeroing.
pub(crate) fn has_zeros() -> bool {
    HAS_ZEROS.load(std::sync::atomic::Ordering::Acquire)
}

/// Takes any pending GPU zero ranges and the shared zero upload buffer.
pub(crate) fn take_zeros() -> Option<(&'static ID3D12Resource, Vec<(ID3D12Resource, u64, u64)>)> {
    if !has_zeros() {
        return None;
    }
    let items = {
        let mut q = ZERO_QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        HAS_ZEROS.store(false, std::sync::atomic::Ordering::Release);
        std::mem::take(&mut *q)
    };
    if items.is_empty() {
        return None;
    }
    Some((zero_source()?, items))
}

/// `LARP_OWNED_SLAB=0` (or `off`/`false`/`no`): every such copy committed
/// on its own, as before (rdna2-hybrid valve for A/B; read once).
fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = !std::env::var("LARP_OWNED_SLAB").is_ok_and(|v| {
            matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
        });
        tracing::info!(on, "owned copies: small ones placed in shared heaps (LARP_OWNED_SLAB)");
        on
    })
}

fn make() -> Option<ID3D12Heap> {
    let host = crate::host::host()?;
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: HEAP,
        Properties: D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        },
        Alignment: 0,
        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
    };
    let mut heap: Option<ID3D12Heap> = None;
    // SAFETY: plain creation.
    let made = unsafe { host.device.CreateHeap(&desc, &mut heap) };
    let Some(heap) = made.as_ref().ok().and(heap) else {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!(error = ?made.err(), "host copies: no heap to place them in: each is made on its own (said once)")
        });
        return None;
    };
    crate::hostmem::heap(crate::hostmem::Pool::Copies, &heap);
    crate::residency::set_heap(&host.device, &heap, crate::residency::Priority::Elevated);
    crate::host::name(&heap, || "host copies of memory the GPU owns".to_owned());
    tracing::debug!(
        live_mb = COUNTS.live.load(Relaxed) >> 20,
        kept_mb = (COUNTS.kept.load(Relaxed) + HEAP) >> 20,
        "host copies: a heap made for copies of memory the GPU owns"
    );
    Some(heap)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn counts() -> &'static Counts {
        Box::leak(Box::default())
    }

    struct TestSlabs<H: Send + 'static> {
        state: Arc<Mutex<SlabsState<H>>>,
    }

    impl<H: Clone + Send + 'static> TestSlabs<H> {
        fn new(counts: &'static Counts) -> Self {
            Self {
                state: Arc::new(Mutex::new(SlabsState::new(counts))),
            }
        }

        fn place(&self, size: u64, make: impl FnOnce() -> Option<H>) -> Option<(H, u64, bool, Placed)> {
            let sink = SinkRef::Shared(Arc::clone(&self.state) as Arc<dyn FreeSink>);
            place_in(&self.state, sink, size, true, make)
        }

        fn clear_heaps(&self) {
            self.state.lock().unwrap().heaps.clear();
        }
    }

    #[test]
    fn copies_are_placed_one_after_another_on_64_kib() {
        assert_eq!(fit(0, 1), Some((0, ALIGN)));
        assert_eq!(fit(ALIGN, 3 * ALIGN), Some((ALIGN, 4 * ALIGN)));
        assert_eq!(fit(ALIGN + 1, ALIGN), Some((2 * ALIGN, 3 * ALIGN)));
    }

    #[test]
    fn a_copy_that_does_not_fit_asks_for_a_new_heap() {
        assert_eq!(fit(HEAP - ALIGN, ALIGN), Some((HEAP - ALIGN, HEAP)));
        assert_eq!(fit(HEAP - ALIGN, ALIGN + 1), None);
        assert_eq!(fit(HEAP, 1), None);
        assert_eq!(fit(u64::MAX - 1, ALIGN), None);
    }

    #[test]
    fn the_largest_copy_fits_a_fresh_heap_many_times() {
        const { assert!(LARGEST <= HEAP / 16) };
        assert_eq!(fit(0, LARGEST), Some((0, LARGEST)));
    }

    #[test]
    fn copies_and_heaps_are_counted_until_let_go() {
        let c = counts();
        let slabs = TestSlabs::<u32>::new(c);
        let a = slabs.place(1, || Some(1)).unwrap();
        let b = slabs.place(ALIGN + 1, || unreachable!()).unwrap();
        assert_eq!((a.0, a.1, a.2, b.0, b.1, b.2), (1, 0, false, 1, ALIGN, false));
        assert_eq!(
            (c.live.load(Relaxed), c.kept.load(Relaxed)),
            (3 * ALIGN, HEAP)
        );
        assert!(slabs.place(LARGEST + 1, || unreachable!()).is_none());
        drop((a, b));
        assert_eq!(c.live.load(Relaxed), 0);
        // One empty heap (<= SLACK) stays warm.
        assert_eq!(c.kept.load(Relaxed), HEAP);
        slabs.clear_heaps();
        assert_eq!(c.kept.load(Relaxed), 0);
    }

    #[test]
    fn freed_ranges_coalesce_and_reuse_with_needs_zero_and_trim_excess_empty_heaps() {
        let c = counts();
        let slabs = TestSlabs::<u32>::new(c);
        let mut next_heap = 1u32;
        let mut make_heap = || {
            let id = next_heap;
            next_heap += 1;
            Some(id)
        };

        // Allocate 3 adjacent 64 KiB ranges in heap 1.
        let p0 = slabs.place(ALIGN, &mut make_heap).unwrap();
        let p1 = slabs.place(ALIGN, &mut make_heap).unwrap();
        let p2 = slabs.place(ALIGN, &mut make_heap).unwrap();
        assert_eq!((p0.1, p1.1, p2.1), (0, ALIGN, 2 * ALIGN));
        assert!(!p0.2 && !p1.2 && !p2.2);

        // Free p0 and p2, then p1: all three should coalesce into a single 3*ALIGN free block.
        drop(p0);
        drop(p2);
        drop(p1);
        let coalesced = slabs.place(3 * ALIGN, || unreachable!()).unwrap();
        assert_eq!((coalesced.0, coalesced.1, coalesced.2), (1, 0, true));
        drop(coalesced);

        // Verify empty-heap trimming when excess idle heaps exceed SLACK (64 MiB = 4 heaps).
        let trim_c = counts();
        let trim_slabs = TestSlabs::<u32>::new(trim_c);
        let per_heap = (HEAP / LARGEST) as usize;
        let mut per_heap_items: Vec<Vec<_>> = (0..6)
            .map(|_| {
                (0..per_heap)
                    .map(|_| trim_slabs.place(LARGEST, &mut make_heap).unwrap())
                    .collect()
            })
            .collect();
        assert_eq!(trim_c.kept.load(Relaxed), 6 * HEAP);

        // Drop all 6 heaps: excess empty heaps above SLACK (4 * 16 MiB = 64 MiB) are trimmed.
        per_heap_items.clear();
        assert_eq!(trim_c.live.load(Relaxed), 0);
        assert!(
            trim_c.kept.load(Relaxed) <= SLACK,
            "expected idle heaps trimmed to <= SLACK ({SLACK}), got {}",
            trim_c.kept.load(Relaxed)
        );
    }

    /// Places 200,000 copies of 64 KiB, the `n`th let go `life(n)` copies
    /// later (never for `None`), and checks after each that the heaps kept
    /// stay within twice the most copies alive so far, the slack and the
    /// heap being filled. Returns the copies placed, those left to commit,
    /// and the bytes of copies alive and of heaps kept at the end.
    fn churn(life: impl Fn(u32) -> Option<u32>) -> (u32, u32, u64, u64) {
        let c = counts();
        let slabs = TestSlabs::<u32>::new(c);
        let mut alive: std::collections::BTreeMap<u32, Vec<Placed>> = Default::default();
        let mut forever = Vec::new();
        let (mut placed, mut committed, mut most) = (0, 0, 0);
        for n in 0..200_000u32 {
            alive.remove(&n);
            match slabs.place(ALIGN, || Some(n)) {
                Some((_, _, _, p)) => {
                    placed += 1;
                    match life(n) {
                        Some(l) => alive.entry(n + l.max(1)).or_default().push(p),
                        None => forever.push(p),
                    }
                }
                None => committed += 1,
            }
            let (live, kept) = (c.live.load(Relaxed), c.kept.load(Relaxed));
            most = most.max(live);
            assert!(
                kept <= 2 * most + SLACK + HEAP,
                "kept {kept} most alive {most} at {n}"
            );
        }
        (
            placed,
            committed,
            c.live.load(Relaxed),
            c.kept.load(Relaxed),
        )
    }

    /// Copies let go after a few hundred others, as a frame's are: all are
    /// placed.
    #[test]
    fn short_lived_copies_are_all_placed() {
        let (placed, committed, _, kept) = churn(|n| Some(200 + n % 300));
        assert_eq!((placed, committed), (200_000, 0));
        // Free-list reuse keeps total heaps compact.
        assert!(kept <= 3 * HEAP, "kept {kept}");
    }

    /// Lifetimes from one copy to about 100,000, spread: the heaps kept stay
    /// within the bound, and every copy is placed or committed.
    #[test]
    fn staggered_lifetimes_stay_within_the_bound() {
        let (placed, committed, _, _) = churn(|n| Some(n.wrapping_mul(2_654_435_761) % 100_000));
        assert_eq!(placed + committed, 200_000);
    }

    /// Free-list reuse packs short-lived copies into holes while forever
    /// copies settle, keeping `kept` strictly within `may_grow` (`<= 2*live + SLACK + HEAP`).
    #[test]
    fn copies_kept_for_good_stay_within_bound_with_freelist_reuse() {
        let (placed, committed, live, kept) = churn(|n| (n % 7 != 0).then_some(300));
        assert_eq!(placed + committed, 200_000);
        assert!(placed > 0);
        assert!(kept <= 2 * live + SLACK + HEAP, "kept {kept} live {live}");
    }
}
