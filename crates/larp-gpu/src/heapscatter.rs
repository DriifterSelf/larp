//! The fed heap's copies (`crate::heapfeed`) as a compute scatter of ours
//! instead of a `CopyBufferRegion` call each (`LARP_OPT_HEAP_SCATTER=1`,
//! opt-in).
//!
//! A city frame sends the fed heap 10,000 to 20,000 copies of about 2 KB
//! each, and recording them one call apiece on the copy queue is most of
//! the submission's CPU time. Here a send is a table in upload memory, an
//! entry a copy (where it goes in the heap, where its bytes are in their
//! upload buffer, how many), and a few dispatches on a direct queue of our
//! own that run beside the host queues as the copy queue does: one thread
//! group per entry, a thread per 4-byte word of it.
//!
//! The order of the copies is kept as the copy queue keeps it
//! (`crate::host::copy_runs_core`): a copy all of whose bytes later copies
//! write is left out, the copies of a run write no byte in common, and a
//! UAV barrier stands between runs. Two copies of a run may still meet in
//! one word (their bytes do not): a word the entry fills whole is stored,
//! one it fills in part is changed by an atomic AND that clears its bytes
//! and an atomic OR that sets them, which commute with another copy's
//! atomics on the other bytes of the word, and leave the bytes no copy
//! writes as they were (the card's own bytes among them).
//!
//! Every host submission goes behind the scatter's fence where it goes
//! behind the copy queue's ([`behind`], from `Host::behind_copies`), so a
//! submission's lists and the lists and table of its send are used again,
//! and its upload pieces given back, once it has finished and the scatter's
//! fence has completed, as the copy queue's are. The choice is made once a
//! run, before the first send: if the pipeline cannot be made or a batch
//! overflows 32-bit scatter offsets, the copy queue handles the batch.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::{Interface, s};

use crate::heapfeed::Queued;
use crate::host::{fail, host};

// Written for both compilers `D3DCompile` may be (as `crate::indirect`'s
// clamp): structured word buffers through root descriptors, no byte
// address buffers, no root signature inside.
const SOURCE: &str = r#"
cbuffer Part : register(b0) {
    // The part's entries: from `base` of the table, `count` of them.
    uint base;
    uint count;
};
// An entry: the first byte written in the heap, the first byte read in the
// source, the bytes.
StructuredBuffer<uint4> table : register(t0);
StructuredBuffer<uint> src : register(t1);
RWStructuredBuffer<uint> dst : register(u0);

// The four bytes from byte `at` of the source, all of them inside it: the
// second word is read only where they reach into it.
uint four_at(uint at) {
    uint w = at >> 2;
    uint sh = (at & 3u) * 8u;
    uint lo = src[w];
    if (sh == 0u) {
        return lo;
    }
    return (lo >> sh) | (src[w + 1u] << (32u - sh));
}

[numthreads(64, 1, 1)]
void main(uint3 group : SV_GroupID, uint gi : SV_GroupIndex) {
    if (group.x >= count) {
        return;
    }
    uint4 e = table[base + group.x];
    uint d0 = e.x;
    uint s0 = e.y;
    uint dend = e.x + e.z;
    uint first = d0 >> 2;
    uint last = ((dend - 1u) >> 2) + 1u;
    for (uint w = first + gi; w < last; w += 64u) {
        uint lo = max(w << 2, d0);
        uint rem = dend - lo;
        uint room = 4u - (lo & 3u);
        uint nbytes = min(rem, room);
        if (nbytes == 4u) {
            dst[w] = four_at(s0 + (lo - d0));
        } else {
            uint value = 0u;
            uint mask = 0u;
            for (uint i = 0u; i < nbytes; i++) {
                uint b = lo + i;
                uint sb = s0 + (b - d0);
                uint v = (src[sb >> 2] >> ((sb & 3u) * 8u)) & 0xffu;
                uint sh = (b & 3u) * 8u;
                value |= v << sh;
                mask |= 0xffu << sh;
            }
            uint was;
            InterlockedAnd(dst[w], ~mask, was);
            InterlockedOr(dst[w], value, was);
        }
    }
}
"#;

/// Thread groups of one dispatch, at most (the API's limit in x).
const GROUPS_MOST: u32 = 65_535;

/// The most bytes of one entry: a copy is cut where the heap's place
/// passes a multiple of this, so that a long copy is many thread groups
/// (one group's 64 threads take 4 words each) and not one group looping
/// over it, which a dispatch would wait for. The cuts fall on words.
const CHUNK: u64 = 1024;

/// The root parameters: the part's two constants, the table, the source,
/// the heap.
const ROOT_PART: u32 = 0;
const ROOT_TABLE: u32 = 1;
const ROOT_SOURCE: u32 = 2;
const ROOT_HEAP: u32 = 3;

struct Scatter {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    queue: ID3D12CommandQueue,
    fence: ID3D12Fence,
}

// SAFETY: D3D12 root signatures, pipelines, queues and fences are
// free-threaded.
unsafe impl Send for Scatter {}
// SAFETY: as above.
unsafe impl Sync for Scatter {}

/// The scatter, made at the first call if `LARP_OPT_HEAP_SCATTER` asks for
/// it; `None` for the run otherwise, or if it could not be made (the copy
/// queue then takes the heap's copies, as without the flag).
fn scatter() -> Option<&'static Scatter> {
    static SCATTER: OnceLock<Option<Scatter>> = OnceLock::new();
    SCATTER
        .get_or_init(|| {
            if !crate::perf_flags::opt_heap_scatter() {
                return None;
            }
            match make() {
                Ok(made) => {
                    tracing::info!(
                        "the fed graphics heap's copies go up as one compute scatter a send (LARP_OPT_HEAP_SCATTER)"
                    );
                    Some(made)
                }
                Err(e) => {
                    tracing::warn!(
                        error = %e,
                        "the fed heap's scatter could not be made: its copies go to the copy queue"
                    );
                    None
                }
            }
        })
        .as_ref()
}

/// Whether the fed heap's copies go through the scatter ([`send`]) for the
/// run. Asked first where the first copies are sent, after which the
/// answer does not change.
pub(crate) fn on() -> bool {
    scatter().is_some()
}

fn make() -> windows::core::Result<Scatter> {
    let device = &host().ok_or_else(windows::core::Error::empty)?.device;
    let (root, pso) = pipeline(device)?;
    // SAFETY: plain object creation.
    unsafe {
        let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
            ..Default::default()
        })?;
        crate::host::name(&queue, || "the fed heap's scatter queue".to_owned());
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
        Ok(Scatter {
            root,
            pso,
            queue,
            fence,
        })
    }
}

/// The scatter's root signature and pipeline on `device`.
fn pipeline(
    device: &ID3D12Device,
) -> windows::core::Result<(ID3D12RootSignature, ID3D12PipelineState)> {
    let code = crate::host::compile(SOURCE, s!("main"), s!("cs_5_1"))?;
    let root = crate::host::root_signature_from_params(
        device,
        &[
            crate::host::root_param_constants(0, 2),
            crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, 0),
            crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, 1),
            crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 0),
        ],
    )?;
    // SAFETY: the compiled bytes and the root signature live through the
    // call; plain object creation otherwise.
    unsafe {
        let pso: ID3D12PipelineState =
            device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: code.as_ptr().cast(),
                    BytecodeLength: code.len(),
                },
                ..Default::default()
            })?;
        Ok((root, pso))
    }
}

/// One dispatch's worth of a send: entries `[base, base + count)` of the
/// table, all read from source `source` (an index into the send's copies:
/// the first of them that reads that source), behind a UAV barrier if
/// `barrier` (it begins a run after the first).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Part {
    source: usize,
    base: u32,
    count: u32,
    barrier: bool,
}

/// A send's table and its parts.
#[derive(Debug, Default, PartialEq, Eq)]
struct Plan {
    entries: Vec<[u32; 4]>,
    parts: Vec<Part>,
    runs: usize,
}

/// The plan of `n` copies, copy `i` being `get(i)`: its source's identity
/// (two copies read the same buffer if and only if these are equal), the
/// first byte read there, the first byte written in the heap and the
/// bytes. In the copy queue's runs (`crate::host::copy_runs_core`), each
/// run's entries by source so that a source is one part. `None` if a place
/// or a length does not fit the shader's 32-bit words.
fn plan(n: usize, get: impl Fn(usize) -> (usize, u64, u64, u64)) -> Option<Plan> {
    let runs = crate::host::copy_runs_core(n, |i| {
        let (_, _, at, len) = get(i);
        (0, at, len)
    });
    let fits = |v: u64| u32::try_from(v).ok();
    let mut plan = Plan {
        entries: Vec::with_capacity(n),
        parts: Vec::new(),
        runs: runs.len(),
    };
    for (r, mut run) in runs.into_iter().enumerate() {
        run.retain(|&i| get(i).3 != 0);
        run.sort_by_key(|&i| get(i).0);
        let mut first_of_run = true;
        let mut i = 0;
        while i < run.len() {
            let key = get(run[i]).0;
            let source = run[i];
            let base = plan.entries.len();
            while i < run.len() && get(run[i]).0 == key {
                let (_, offset, at, len) = get(run[i]);
                fits(at.checked_add(len)?)?;
                fits(offset.checked_add(len)?)?;
                let (mut at, mut offset, end) = (at, offset, at + len);
                while at < end {
                    let stop = ((at / CHUNK + 1) * CHUNK).min(end);
                    plan.entries
                        .push([fits(at)?, fits(offset)?, fits(stop - at)?, 0]);
                    offset += stop - at;
                    at = stop;
                }
                i += 1;
            }
            // Parts of at most GROUPS_MOST entries.
            let mut at = base;
            while at < plan.entries.len() {
                let count = (plan.entries.len() - at).min(GROUPS_MOST as usize);
                plan.parts.push(Part {
                    source,
                    base: at as u32,
                    count: count as u32,
                    barrier: r > 0 && first_of_run,
                });
                first_of_run = false;
                at += count;
            }
        }
    }
    Some(plan)
}

/// A list of the scatter's, the submission it went ahead of, the scatter fence
/// value signalled behind its execution, the lease of the allocator it was
/// recorded from, and its table's upload buffer (mapped; its bytes). Used again
/// only once both that submission and that scatter fence value have completed.
struct Kept {
    number: u64,
    scatter_fence: u64,
    lease: Option<crate::allocators::Lease>,
    list: ID3D12GraphicsCommandList,
    table: Option<(ID3D12Resource, *mut u8, u64)>,
}

// SAFETY: D3D12 objects (free-threaded); the table's mapping is written only
// by the thread that took the list out of `KEPT`, under the submission lock.
unsafe impl Send for Kept {}

static KEPT: Mutex<Vec<Kept>> = Mutex::new(Vec::new());

/// Returns whether a kept scatter entry's command list and upload table are
/// idle on both the host submission timeline (`finished_sub`) and the scatter
/// queue's fence (`completed_fence`).
#[inline]
fn kept_ready(
    entry_sub: u64,
    entry_fence: u64,
    finished_sub: u64,
    completed_fence: u64,
) -> bool {
    entry_sub <= finished_sub && entry_fence <= completed_fence
}

/// A kept list whose submission and scatter fence have both finished, or a new
/// one; open.
fn take_list(scatter: &Scatter) -> Option<Kept> {
    let finished = crate::host::submissions().1;
    // SAFETY: plain query on a live D3D12 fence.
    let scatter_done = unsafe { scatter.fence.GetCompletedValue() };
    let mut dropped = Vec::new();
    let found = {
        let mut kept = KEPT.lock().unwrap_or_else(|e| e.into_inner());
        for k in kept
            .iter_mut()
            .filter(|k| kept_ready(k.number, k.scatter_fence, finished, scatter_done))
        {
            if let Some(lease) = k.lease.take() {
                dropped.push(lease);
            }
        }
        kept.iter()
            .position(|k| kept_ready(k.number, k.scatter_fence, finished, scatter_done))
            .map(|i| kept.swap_remove(i))
    };
    // (The leases' allocator resets outside the lock.)
    drop(dropped);
    let mut kept = match found {
        Some(k) => k,
        None => {
            let device = &host()?.device;
            crate::made::at("list", 0);
            let list = crate::allocators::closed_list(crate::allocators::DIRECT, device)
                .inspect_err(|e| tracing::warn!(error = %e, "the fed heap's scatter: no list"))
                .ok()?;
            Kept {
                number: 0,
                scatter_fence: 0,
                lease: None,
                list,
                table: None,
            }
        }
    };
    match crate::submitzones::host(|| {
        crate::allocators::open(crate::allocators::DIRECT, &kept.list)
    }) {
        Ok(lease) => {
            kept.lease = Some(lease);
            Some(kept)
        }
        Err(e) => {
            tracing::warn!(error = %e, "the fed heap's scatter: no list");
            None
        }
    }
}

/// The scatter's fence: the last value signalled monotonically after each
/// scatter execution, and per host queue the value it was told to wait for
/// last, or found reached.
static SENT: AtomicU64 = AtomicU64::new(0);
static WAITED: Mutex<[u64; 2]> = Mutex::new([0; 2]);
static OVERFLOW_WARNED: AtomicBool = AtomicBool::new(false);

/// Since the last line: sends, copies given, entries, runs, dispatches,
/// bytes; waits put on host queues.
static COUNTS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// Ahead of submission `number`'s lists, under the submission lock: the fed
/// heap's copies `queued`, in the order given, into the heap's card buffer
/// `heap`, on the scatter's queue. Returns `true` if handled (including an
/// empty/zero-byte batch), or `false` if the batch cannot be scattered (e.g.
/// 32-bit offset overflow beyond `u32::MAX`) so the caller falls back to the
/// copy queue. Upload buffers remain the caller's to keep until `number` has
/// finished, as for `Host::copy_send`.
pub(crate) fn send(number: u64, queued: &[Queued], heap: &ID3D12Resource) -> bool {
    let _zone = larp_tracy::zone!("heap scatter");
    let Some(scatter) = scatter() else {
        return false;
    };
    if queued.is_empty() {
        return true;
    }
    _zone.value(queued.len() as u64);
    let Some(plan) = ({
        let _zone = larp_tracy::zone!("heap scatter: plan");
        plan(queued.len(), |i| {
            let q = &queued[i];
            (q.buffer.as_raw() as usize, q.offset, q.at, q.len)
        })
    }) else {
        if !OVERFLOW_WARNED.swap(true, Ordering::Relaxed) {
            tracing::warn!(
                "the fed heap's copies exceed 4 GiB (32-bit scatter limit); falling back to the copy queue for overflowing batches"
            );
        }
        return false;
    };
    if plan.entries.is_empty() {
        return true;
    }
    let Some(mut kept) = take_list(scatter) else {
        fail(format_args!("no list for the fed heap's scatter"));
    };
    let bytes = (plan.entries.len() * 16) as u64;
    if kept.table.as_ref().is_none_or(|&(_, _, size)| size < bytes) {
        // Both the submission and scatter fence have finished: the old table is
        // read by nothing.
        let size = bytes.next_power_of_two().max(64 << 10);
        let Some((buffer, data)) =
            host().and_then(|h| h.upload_buffer(crate::hostmem::Pool::Upload, size))
        else {
            fail(format_args!(
                "no upload memory for the fed heap's scatter table"
            ));
        };
        crate::host::name(&buffer, || "the fed heap's scatter table".to_owned());
        kept.table = Some((buffer, data, size));
    }
    let (table, data, _) = kept.table.as_ref().expect("made above");
    // SAFETY: a mapped upload buffer of at least `bytes` bytes, which no list
    // the card may still run reads (its submission and scatter fence finished).
    unsafe {
        std::ptr::copy_nonoverlapping(plan.entries.as_ptr().cast::<u8>(), *data, bytes as usize)
    };
    let list = &kept.list;
    let signal_value = SENT.load(Ordering::Acquire) + 1;
    let mut moved = 0u64;
    // SAFETY: the list is open on this thread's allocator; the table, the
    // sources and the heap live until `number` and `signal_value` have finished.
    let sent = unsafe {
        crate::submitzones::host(|| -> windows::core::Result<()> {
            {
                let _zone = larp_tracy::zone!("heap scatter: record");
                record(
                    list,
                    (&scatter.root, &scatter.pso),
                    &plan,
                    table.GetGPUVirtualAddress(),
                    |i| queued[i].buffer.GetGPUVirtualAddress(),
                    heap.GetGPUVirtualAddress(),
                );
            }
            let _zone = larp_tracy::zone!("heap scatter: close and execute");
            list.Close()?;
            scatter.queue.ExecuteCommandLists(&[Some(list.cast()?)]);
            scatter.queue.Signal(&scatter.fence, signal_value)?;
            Ok(())
        })
    };
    if let Err(e) = sent {
        fail(format_args!(
            "the fed heap's scatter could not be sent ({e})"
        ));
    }
    SENT.store(signal_value, Ordering::Release);
    for e in &plan.entries {
        moved += u64::from(e[2]);
    }
    kept.number = number;
    kept.scatter_fence = signal_value;
    if let Some(lease) = &kept.lease {
        lease.closed();
    }
    KEPT.lock().unwrap_or_else(|e| e.into_inner()).push(kept);
    for (i, v) in [
        1,
        queued.len() as u64,
        plan.entries.len() as u64,
        plan.runs as u64,
        plan.parts.len() as u64,
        moved,
    ]
    .into_iter()
    .enumerate()
    {
        COUNTS[i].fetch_add(v, Ordering::Relaxed);
    }
    larp_tracy::plot!("heap scatter: entries", plan.entries.len());
    larp_tracy::plot!("heap scatter: runs", plan.runs);
    true
}

/// Records `plan` in `list`: its table at card address `table`, the
/// source of the copy of index `i` at `source(i)`, the heap at `heap`.
///
/// # Safety
/// `list` is open; the addresses are of live buffers that stay so until the
/// list has run, the table holding `plan`'s entries.
unsafe fn record(
    list: &ID3D12GraphicsCommandList,
    (root, pso): (&ID3D12RootSignature, &ID3D12PipelineState),
    plan: &Plan,
    table: u64,
    source: impl Fn(usize) -> u64,
    heap: u64,
) {
    // SAFETY: as the caller says.
    unsafe {
        list.SetComputeRootSignature(root);
        list.SetPipelineState(pso);
        list.SetComputeRootShaderResourceView(ROOT_TABLE, table);
        list.SetComputeRootUnorderedAccessView(ROOT_HEAP, heap);
        let mut bound: Option<u64> = None;
        for part in &plan.parts {
            if part.barrier {
                list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
                    Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                    ..Default::default()
                }]);
            }
            let from = source(part.source);
            if bound != Some(from) {
                list.SetComputeRootShaderResourceView(ROOT_SOURCE, from);
                bound = Some(from);
            }
            let constants = [part.base, part.count];
            list.SetComputeRoot32BitConstants(ROOT_PART, 2, constants.as_ptr().cast(), 0);
            list.Dispatch(part.count, 1, 1);
        }
    }
}

/// Host queue `queue` (index `index`) runs nothing sent to it from here on
/// before the scatter has run everything sent to it so far, as
/// `Host::behind_copies` does for the copy queue (and called from it, under
/// the submission lock): a wait on the queue for the last scatter fence value
/// signalled in [`send`] unless this queue waited for as much before or the
/// fence has already reached it.
pub(crate) fn behind(queue: &ID3D12CommandQueue, index: usize) {
    let value = SENT.load(Ordering::Acquire);
    if value == 0 {
        return;
    }
    let Some(scatter) = scatter() else { return };
    let mut waited = WAITED.lock().unwrap_or_else(|e| e.into_inner());
    if value <= waited[index] {
        return;
    }
    waited[index] = value;
    // SAFETY: a plain query on a live fence.
    if unsafe { scatter.fence.GetCompletedValue() } >= value {
        return;
    }
    // SAFETY: a host queue and the scatter's fence, at a value already
    // signalled on the scatter's queue.
    if let Err(e) = unsafe { queue.Wait(&scatter.fence, value) } {
        fail(format_args!(
            "a host queue could not be told to wait for the fed heap's scatter ({e})"
        ));
    }
    COUNTS[6].fetch_add(1, Ordering::Relaxed);
    crate::cardzones::behind(index, crate::cardzones::WAIT_COPY);
}

/// The report's line of the scatter, per frame, when it ran (INFO with
/// `LARP_CARD_TIMES`).
pub(crate) fn line(frames: f64) {
    let c: [u64; 7] = std::array::from_fn(|i| COUNTS[i].swap(0, Ordering::Relaxed));
    if c[0] == 0 {
        return;
    }
    let n = |v: u64| v as f64 / frames;
    let text = format!(
        "the fed heap's scatter per frame (LARP_OPT_HEAP_SCATTER): {:.1} sends of {:.1} copies, {:.1} entries in {:.1} runs, \
         {:.1} dispatches, {:.2} MB; host queues told to wait for it {:.1}",
        n(c[0]),
        n(c[1]),
        n(c[2]),
        n(c[3]),
        n(c[4]),
        c[5] as f64 / 1e6 / frames,
        n(c[6]),
    );
    if crate::cardzones::times() {
        tracing::info!("{text}");
    } else {
        tracing::debug!("{text}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `(source, offset, at, len)` copies, planned.
    fn planned(copies: &[(usize, u64, u64, u64)]) -> Plan {
        plan(copies.len(), |i| copies[i]).expect("fits")
    }

    /// What the heap holds after the plan's entries run in order (each
    /// part's bytes written, run after run), with the source bytes of copy
    /// `i` all equal to `i + 1`: per byte, the copy that wrote it last.
    fn after(copies: &[(usize, u64, u64, u64)], plan: &Plan, size: usize) -> Vec<u8> {
        let mut heap = vec![0u8; size];
        for part in &plan.parts {
            for e in &plan.entries[part.base as usize..(part.base + part.count) as usize] {
                // The copy the entry is a piece of: its bytes inside the
                // copy's, read from the same place of the copy's source.
                let (at, offset, len) = (u64::from(e[0]), u64::from(e[1]), u64::from(e[2]));
                let i = copies
                    .iter()
                    .rposition(|c| {
                        c.0 == copies[part.source].0
                            && c.2 <= at
                            && at + len <= c.2 + c.3
                            && c.1 + (at - c.2) == offset
                    })
                    .expect("an entry is a piece of a copy");
                assert_eq!(
                    copies[i].0, copies[part.source].0,
                    "a part reads one source"
                );
                for b in e[0]..e[0] + e[2] {
                    heap[b as usize] = i as u8 + 1;
                }
            }
        }
        heap
    }

    /// The bytes the copies leave, run on the copy queue in their order.
    fn in_order(copies: &[(usize, u64, u64, u64)], size: usize) -> Vec<u8> {
        let mut heap = vec![0u8; size];
        for (i, c) in copies.iter().enumerate() {
            for b in c.2..c.2 + c.3 {
                heap[b as usize] = i as u8 + 1;
            }
        }
        heap
    }

    #[test]
    fn disjoint_copies_are_one_run_and_a_part_per_source() {
        let copies = [(1, 0, 0, 10), (2, 0, 16, 7), (1, 10, 30, 5), (2, 7, 40, 3)];
        let p = planned(&copies);
        assert_eq!(p.runs, 1);
        assert_eq!(p.entries.len(), 4);
        assert_eq!(p.parts.len(), 2);
        assert!(p.parts.iter().all(|part| !part.barrier));
        assert_eq!(after(&copies, &p, 64), in_order(&copies, 64));
    }

    #[test]
    fn overlapping_copies_keep_the_later_bytes_behind_a_barrier() {
        // The second overwrites the middle of the first, the fourth the end
        // of the third; the edges fall inside words.
        let copies = [(1, 0, 0, 20), (2, 0, 5, 6), (1, 20, 40, 8), (2, 6, 44, 8)];
        let p = planned(&copies);
        assert!(p.runs >= 2);
        assert!(p.parts.iter().skip(1).any(|part| part.barrier));
        assert_eq!(after(&copies, &p, 64), in_order(&copies, 64));
    }

    #[test]
    fn a_copy_later_copies_cover_whole_is_left_out() {
        let copies = [(1, 0, 8, 4), (2, 0, 0, 32)];
        let p = planned(&copies);
        assert_eq!(p.entries, vec![[0, 0, 32, 0]]);
        assert_eq!(after(&copies, &p, 32), in_order(&copies, 32));
    }

    #[test]
    fn copies_of_no_bytes_make_no_entry() {
        let copies = [(1, 0, 0, 0), (1, 0, 4, 4)];
        let p = planned(&copies);
        assert_eq!(p.entries, vec![[4, 0, 4, 0]]);
    }

    #[test]
    fn many_entries_of_a_source_are_cut_into_parts_the_api_allows() {
        let n = GROUPS_MOST as usize + 10;
        let copies: Vec<_> = (0..n)
            .map(|i| (1, (i * 4) as u64, (i * 4) as u64, 4))
            .collect();
        let p = planned(&copies);
        assert_eq!(p.parts.len(), 2);
        assert_eq!(p.parts[0].count, GROUPS_MOST);
        assert_eq!(p.parts[1].base, GROUPS_MOST);
        assert_eq!(p.parts[1].count, 10);
    }

    #[test]
    fn kept_ready_requires_both_submission_and_scatter_fence() {
        // Baseline zeroed entries are immediately ready.
        assert!(kept_ready(0, 0, 0, 0));

        // Exact inclusive bounds on both timelines are ready.
        assert!(kept_ready(7, 4, 7, 4));
        assert!(kept_ready(7, 4, 12, 9));

        // Submission not finished yet: must wait even if scatter fence passed.
        assert!(!kept_ready(8, 4, 7, 4));
        assert!(!kept_ready(8, 0, 7, 100));

        // Scatter fence not completed yet: must wait even if host submission finished.
        assert!(!kept_ready(7, 5, 7, 4));
        assert!(!kept_ready(0, 1, 100, 0));

        // Neither boundary reached yet.
        assert!(!kept_ready(8, 5, 7, 4));

        // 64-bit upper limits behave cleanly without overflow or wraparound.
        assert!(kept_ready(u64::MAX, u64::MAX, u64::MAX, u64::MAX));
        assert!(!kept_ready(u64::MAX, 0, u64::MAX - 1, u64::MAX));
        assert!(!kept_ready(0, u64::MAX, u64::MAX, u64::MAX - 1));
    }

    /// The scatter on the PC's own card: random copies of 1 to 300 bytes at
    /// any byte, from two sources, many of them overlapping, into a heap
    /// whose other bytes must stay as they were; the heap read back is what
    /// the copies run in order leave.
    #[test]
    #[ignore = "requires a D3D12 hardware adapter"]
    fn scatter_on_the_card_leaves_what_the_copies_in_order_leave() {
        use windows::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0};
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
        use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
        use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};

        const HEAP: usize = 1 << 16;
        const SOURCE: usize = 1 << 15;
        let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let sources: [Vec<u8>; 2] =
            std::array::from_fn(|_| (0..SOURCE).map(|_| next() as u8).collect());
        let before: Vec<u8> = (0..HEAP).map(|i| (i * 7 + 3) as u8).collect();
        let mut copies = Vec::new();
        for i in 0..4000 {
            // Some long, which are cut into many entries.
            let len = if i % 50 == 0 {
                1 + next() % 20_000
            } else {
                1 + next() % 300
            };
            // Half of them in a narrow window, so that they overlap often.
            let span = if i % 2 == 0 { 4096 } else { HEAP as u64 - 301 };
            let at = next() % span;
            let offset = next() % (SOURCE as u64 - len);
            copies.push(((next() % 2) as usize, offset, at, len));
        }
        let mut expected = before.clone();
        for &(s, offset, at, len) in &copies {
            let (o, a, l) = (offset as usize, at as usize, len as usize);
            expected[a..a + l].copy_from_slice(&sources[s][o..o + l]);
        }
        let plan = plan(copies.len(), |i| copies[i]).expect("fits");
        eprintln!(
            "{} copies: {} entries in {} runs, {} parts",
            copies.len(),
            plan.entries.len(),
            plan.runs,
            plan.parts.len()
        );

        // SAFETY: every object lives until the fence below is reached; the
        // CPU writes upload buffers before the list runs and reads the
        // read-back buffer after.
        unsafe {
            let mut device: Option<ID3D12Device> = None;
            D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device).unwrap();
            let device = device.unwrap();
            let buffer = |kind: D3D12_HEAP_TYPE, bytes: usize, flags, state| -> ID3D12Resource {
                let mut made = None;
                device
                    .CreateCommittedResource(
                        &D3D12_HEAP_PROPERTIES {
                            Type: kind,
                            ..Default::default()
                        },
                        D3D12_HEAP_FLAG_NONE,
                        &D3D12_RESOURCE_DESC {
                            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                            Width: bytes as u64,
                            Height: 1,
                            DepthOrArraySize: 1,
                            MipLevels: 1,
                            SampleDesc: DXGI_SAMPLE_DESC {
                                Count: 1,
                                Quality: 0,
                            },
                            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                            Flags: flags,
                            ..Default::default()
                        },
                        state,
                        None,
                        &mut made,
                    )
                    .unwrap();
                made.unwrap()
            };
            let upload = |bytes: &[u8]| {
                let b = buffer(
                    D3D12_HEAP_TYPE_UPLOAD,
                    bytes.len(),
                    D3D12_RESOURCE_FLAG_NONE,
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                );
                let mut data = std::ptr::null_mut();
                b.Map(0, None, Some(&mut data)).unwrap();
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), data.cast::<u8>(), bytes.len());
                b
            };
            let src = [upload(&sources[0]), upload(&sources[1])];
            let table = upload(std::slice::from_raw_parts(
                plan.entries.as_ptr().cast::<u8>(),
                plan.entries.len() * 16,
            ));
            let first = upload(&before);
            let heap = buffer(
                D3D12_HEAP_TYPE_DEFAULT,
                HEAP,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_DEST,
            );
            let back = buffer(
                D3D12_HEAP_TYPE_READBACK,
                HEAP,
                D3D12_RESOURCE_FLAG_NONE,
                D3D12_RESOURCE_STATE_COPY_DEST,
            );
            let pipe = pipeline(&device).unwrap();
            let kind = D3D12_COMMAND_LIST_TYPE_DIRECT;
            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: kind,
                    ..Default::default()
                })
                .unwrap();
            let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(kind).unwrap();
            let list: ID3D12GraphicsCommandList =
                device.CreateCommandList(0, kind, &allocator, None).unwrap();
            list.CopyBufferRegion(&heap, 0, &first, 0, HEAP as u64);
            list.ResourceBarrier(&[crate::host::transition(
                &heap,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )]);
            record(
                &list,
                (&pipe.0, &pipe.1),
                &plan,
                table.GetGPUVirtualAddress(),
                |i| src[copies[i].0].GetGPUVirtualAddress(),
                heap.GetGPUVirtualAddress(),
            );
            list.ResourceBarrier(&[crate::host::transition(
                &heap,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            list.CopyBufferRegion(&back, 0, &heap, 0, HEAP as u64);
            list.Close().unwrap();
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
            queue.Signal(&fence, 1).unwrap();
            let event = CreateEventW(None, false, false, None).unwrap();
            fence.SetEventOnCompletion(1, event).unwrap();
            assert_eq!(
                WaitForSingleObject(event, 10_000),
                WAIT_OBJECT_0,
                "the card ran the list"
            );
            CloseHandle(event).unwrap();
            device.GetDeviceRemovedReason().unwrap();
            let mut data = std::ptr::null_mut();
            back.Map(
                0,
                Some(&D3D12_RANGE {
                    Begin: 0,
                    End: HEAP,
                }),
                Some(&mut data),
            )
            .unwrap();
            let got = std::slice::from_raw_parts(data.cast::<u8>(), HEAP).to_vec();
            back.Unmap(0, None);
            let wrong = got.iter().zip(&expected).filter(|(g, e)| g != e).count();
            let first_wrong = got.iter().zip(&expected).position(|(g, e)| g != e);
            assert_eq!(
                wrong, 0,
                "bytes the scatter left wrong, the first at {first_wrong:?}"
            );
        }
    }

    #[test]
    fn long_copies_are_cut_on_words_where_the_heap_passes_a_chunk() {
        let copies = [(1, 3, 5, 3000)];
        let p = planned(&copies);
        assert_eq!(
            p.entries,
            vec![[5, 3, 1019, 0], [1024, 1022, 1024, 0], [2048, 2046, 957, 0]]
        );
        assert_eq!(p.parts.len(), 1);
        assert_eq!(after(&copies, &p, 4096), in_order(&copies, 4096));
    }

    #[test]
    fn places_past_32_bits_are_refused() {
        assert!(plan(1, |_| (1, 0, u64::from(u32::MAX) - 4, 4)).is_some());
        assert!(plan(1, |_| (1, 0, u64::from(u32::MAX) - 2, 8)).is_none());
        assert!(plan(1, |_| (1, 1 << 32, 0, 8)).is_none());
        assert!(plan(1, |_| (1, u64::from(u32::MAX) - 2, 0, 8)).is_none());
    }
}
