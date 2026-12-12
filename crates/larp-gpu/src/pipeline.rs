//! Pipeline states. Both descriptions start as on PC: the root signature,
//! then the shader stages (five for graphics, one for compute); streams
//! carry the rest of the graphics state as subobjects of the standard
//! types.
//!
//! Host pipelines are made on a pipeline's first draw, not at creation:
//! The title creates some 60,000 pipelines in its first 20
//! seconds and draws with a few dozen (decision 0007, step 3). Shader
//! containers are shared by content hash and translated once, on first
//! use (decision 0003).
//!
//! shortcut: only vertex plus pixel pipelines from streams and compute
//! pipelines get host pipelines; mesh, tessellation and geometry stages,
//! and the plain graphics description, keep their containers only. The 32-byte
//! packet after the header stays zero: titles only copy it inline, which
//! our null command-list limits keep from running.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::HashMap;
use std::mem::offset_of;
use std::sync::{Arc, Mutex, OnceLock};

use crate::object::{self, E_INVALIDARG, HRESULT, Iid, Object, PIPELINE, Table, This, guid};
use crate::resource::PAGEABLE_IIDS;

const PIPELINE_IIDS: [Iid; 4] = [
    guid(
        0x765a30f3,
        0xf624,
        0x4c6f,
        [0xa8, 0x28, 0xac, 0xe9, 0x48, 0x62, 0x24, 0x45],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
pub(crate) struct Bytecode {
    code: *const u8,
    size: usize,
}

#[repr(C)]
pub(crate) struct GraphicsHead {
    root: This,
    /// Vertex, pixel, domain, hull, geometry.
    stages: [Bytecode; 5],
}

#[repr(C)]
pub(crate) struct ComputeHead {
    root: This,
    stage: Bytecode,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) struct PipelineKey(pub(crate) [u8; 16]);

impl PipelineKey {
    #[cfg(test)]
    pub(crate) const fn as_bytes(&self) -> &[u8; 16] {
        &self.0
    }

    pub(crate) fn parse(s: &str) -> Option<Self> {
        let bytes = s.as_bytes();
        if bytes.len() != 32 {
            return None;
        }
        let mut out = [0u8; 16];
        for i in 0..16 {
            let hi = hex_nibble(bytes[2 * i])?;
            let lo = hex_nibble(bytes[2 * i + 1])?;
            out[i] = (hi << 4) | lo;
        }
        Some(Self(out))
    }

    pub(crate) fn hex_bytes(&self) -> [u8; 32] {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut out = [0u8; 32];
        for (i, &b) in self.0.iter().enumerate() {
            out[2 * i] = HEX[(b >> 4) as usize];
            out[2 * i + 1] = HEX[(b & 0x0f) as usize];
        }
        out
    }

    pub(crate) fn quad_key(&self) -> Self {
        let mut input = [0u8; 42];
        input[..32].copy_from_slice(&self.hex_bytes());
        input[32..].copy_from_slice(b" quad mask");
        let hash = blake3::hash(&input);
        let mut out = [0u8; 16];
        out.copy_from_slice(&hash.as_bytes()[..16]);
        Self(out)
    }
}

#[inline]
const fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

impl std::fmt::Display for PipelineKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let buf = self.hex_bytes();
        // SAFETY: `hex_bytes` writes only ASCII hex characters.
        let s = unsafe { std::str::from_utf8_unchecked(&buf) };
        f.write_str(s)
    }
}

impl std::fmt::Debug for PipelineKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Display::fmt(self, f)
    }
}

#[cfg(feature = "diagnostics")]
fn extract_entry_name(container: &[u8]) -> Option<&str> {
    const END: &[u8] = b"_Wrapped";
    let end = container.windows(END.len()).position(|w| w == END)? + END.len();
    let start = container[..end]
        .iter()
        .rposition(|b| !(b.is_ascii_alphanumeric() || *b == b'_'))
        .map_or(0, |i| i + 1);
    std::str::from_utf8(&container[start..end]).ok()
}

/// A shader container a title passed, shared by every pipeline with the
/// same bytes.
pub(crate) struct Shader {
    pub(crate) stage: &'static str,
    /// The first 8 bytes of its BLAKE3, as logged.
    pub(crate) hash: String,
    container_len: usize,
    #[cfg(feature = "diagnostics")]
    entry_name: Option<Box<str>>,
    container: Mutex<Option<Vec<u8>>>,
    persisted: std::sync::atomic::AtomicBool,
    translated: OnceLock<Option<Translated>>,
    /// A pixel program's quad mask variant ([`Shader::quad_translated`]).
    quad: OnceLock<Option<Translated>>,
    /// Whether this compute shader is one of the ray-tracing structure builder's
    /// ([`of_builder`]), cached once on first pipeline creation.
    builder: OnceLock<bool>,
    /// The original translation retained once if a replacement's PSO is refused.
    unreplaced: OnceLock<Option<Translated>>,
    /// The original quad-mask translation, when that variant needs the same fallback.
    unreplaced_quad: OnceLock<Option<Translated>>,
}

impl std::fmt::Debug for Shader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} {}", self.stage, self.hash)
    }
}

/// Every container seen, by full content hash.
static SHADERS: Mutex<Option<HashMap<[u8; 32], Arc<Shader>>>> = Mutex::new(None);

/// For the memory lines: containers kept and their bytes, translations
/// kept and the bytes of their host code. None of them is ever let go.
static KEPT: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// What the shader table keeps in memory: containers and their bytes,
/// translations and their bytes.
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn kept() -> [u64; 4] {
    use std::sync::atomic::Ordering::Relaxed;
    [
        KEPT[0].load(Relaxed),
        KEPT[1].load(Relaxed),
        KEPT[2].load(Relaxed),
        KEPT[3].load(Relaxed),
    ]
}

/// The shared container for `bytes`.
fn shader(stage: &'static str, bytes: &[u8]) -> Arc<Shader> {
    shader_hashed(stage, bytes, blake3::hash(bytes))
}

/// `full` was computed from these bytes, not from a pipeline's short recorded name.
fn shader_hashed(stage: &'static str, bytes: &[u8], full: blake3::Hash) -> Arc<Shader> {
    let mut shaders = SHADERS.lock().unwrap_or_else(|e| e.into_inner());
    shaders
        .get_or_insert_with(HashMap::new)
        .entry(*full.as_bytes())
        .or_insert_with(|| {
            KEPT[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            KEPT[1].fetch_add(bytes.len() as u64, std::sync::atomic::Ordering::Relaxed);
            Arc::new(Shader {
                stage,
                hash: full.to_hex()[..16].to_owned(),
                container_len: bytes.len(),
                #[cfg(feature = "diagnostics")]
                entry_name: extract_entry_name(bytes).map(Box::from),
                container: Mutex::new(Some(bytes.to_vec())),
                persisted: std::sync::atomic::AtomicBool::new(false),
                translated: OnceLock::new(),
                quad: OnceLock::new(),
                builder: OnceLock::new(),
                unreplaced: OnceLock::new(),
                unreplaced_quad: OnceLock::new(),
            })
        })
        .clone()
}

/// A translated shader and the console resources its code reads.
pub(crate) struct Translated {
    pub(crate) host: larp_shader::emit::HostShader,
    pub(crate) used: Vec<larp_shader::UsedResource>,
    /// Whether the shader's code can store to buffer memory ([`stores`]);
    /// true when its code is not known.
    pub(crate) stores: bool,
    /// Whether it can store through raw addresses ([`stores_by_address`]);
    /// true when its code is not known.
    pub(crate) stores_by_address: bool,
    /// Whether it can store to textures through unordered access
    /// ([`stores_images`]); true when its code is not known.
    pub(crate) stores_images: bool,
    /// A compute program's thread-group size on the console (`numthreads`;
    /// a host group runs one console group, whatever its own size).
    pub(crate) threads: Option<[u32; 3]>,
    /// Its code is a replacement's (`crate::shader_replace`), not the translation's.
    pub(crate) replaced: bool,
    /// Binding plan derived from this translated shader, initialized lazily
    /// after any `shader_replace::apply` mutation and shared across pipelines.
    pub(super) plan: OnceLock<Arc<host::Plan>>,
}

impl Translated {
    /// Returns the shared binding [`host::Plan`] for this shader, building it
    /// once on first use (after any `shader_replace::apply` mutation).
    pub(crate) fn plan(&self) -> Arc<host::Plan> {
        Arc::clone(self.plan.get_or_init(|| Arc::new(host::Plan::of(self))))
    }
}

impl Shader {
    #[cfg(test)]
    pub(super) fn stub_for_test(stage: &'static str, hash: &str) -> Self {
        Self {
            stage,
            hash: hash.to_owned(),
            container_len: 0,
            #[cfg(feature = "diagnostics")]
            entry_name: None,
            container: Mutex::new(None),
            persisted: std::sync::atomic::AtomicBool::new(false),
            translated: OnceLock::new(),
            quad: OnceLock::new(),
            unreplaced: OnceLock::new(),
            unreplaced_quad: OnceLock::new(),
            builder: OnceLock::new(),
        }
    }

    pub(crate) fn container_len(&self) -> usize {
        self.container_len
    }

    #[cfg(feature = "diagnostics")]
    pub(crate) fn entry_name(&self) -> Option<&str> {
        self.entry_name.as_deref()
    }

    pub(super) fn container_guard(&self) -> std::sync::MutexGuard<'_, Option<Vec<u8>>> {
        self.container.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub(crate) fn with_container<R>(&self, f: impl FnOnce(&[u8]) -> R) -> Option<R> {
        {
            let guard = self.container_guard();
            if let Some(bytes) = guard.as_deref() {
                return Some(f(bytes));
            }
        }
        let reloaded = created::load_shader_bytes(&self.hash)?;
        Some(f(&reloaded))
    }

    fn load_container_vec(&self) -> Option<Vec<u8>> {
        {
            let guard = self.container_guard();
            if let Some(bytes) = guard.as_ref() {
                return Some(bytes.clone());
            }
        }
        created::load_shader_bytes(&self.hash)
    }

    /// Marks this shader as persisted on disk in `created-shaders.bin` and
    /// releases retained container bytes if primary translation has finished.
    pub(crate) fn mark_persisted(&self) {
        self.persisted.store(true, std::sync::atomic::Ordering::SeqCst);
        self.try_release_container();
    }

    fn try_release_container(&self) {
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        if !self.persisted.load(std::sync::atomic::Ordering::Acquire) || self.translated.get().is_none() {
            return;
        }
        let taken = self.container_guard().take();
        if let Some(bytes) = taken {
            KEPT[0].fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
            KEPT[1].fetch_sub(bytes.len() as u64, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// The translation, made on first use; a shader that does not
    /// translate is logged once.
    pub(crate) fn translated(&self) -> Option<&Translated> {
        let out = timed(
            &self.translated,
            || {
                let Some(container) = self.load_container_vec() else {
                    tracing::warn!(
                        stage = self.stage,
                        hash = %self.hash,
                        "shader: container bytes unavailable for translation"
                    );
                    return None;
                };
                let zone = larp_tracy::zone!("shader translation", "{} {}", self.stage, self.hash);
                let mut done = translate(&container, false);
                drop(zone);
                // A program that does not translate, with a replacement whose interface is made
                // from the console layout (`shader_replace::without_translation`).
                let mut without = false;
                if let Err(e) = &done
                    && let Some(t) = untranslated(&container, &self.hash, self.stage)
                {
                    tracing::debug!(
                        stage = self.stage,
                        hash = %self.hash,
                        error = %e,
                        "shader: does not translate, its replacement is used without a translation"
                    );
                    done = Ok(t);
                    without = true;
                }
                // `LARP_SHADER_SAVE=<dir>`: each shader as the title gave it (`.cdxil`) and as
                // translated (`.dxil`), by the hash crash reports name it with
                if let Some(dir) = std::env::var_os("LARP_SHADER_SAVE") {
                    let dir = std::path::PathBuf::from(dir);
                    let _ = std::fs::create_dir_all(&dir);
                    let stem = format!("{}.{}", self.hash, self.stage);
                    let _ = std::fs::write(dir.join(format!("{stem}.cdxil")), &container);
                    if let Ok(t) = &done {
                        let _ = std::fs::write(dir.join(format!("{stem}.dxil")), &t.host.dxil);
                    }
                }
                // Our own code for the program in place of the translation's, its bindings the
                // translation's (`shader_replace`); after the save, which keeps the translator's
                // output.
                match &mut done {
                    Ok(t) => {
                        let applied = crate::shader_replace::apply(&self.hash, self.stage, &mut t.host);
                        t.replaced = applied.is_some();
                        if without && applied.is_none() {
                            done = Err("it does not translate, and its replacement was refused".to_owned());
                        }
                    }
                    Err(_) => crate::shader_replace::untranslated(&self.hash, self.stage),
                }
                if let Ok(t) = &done {
                    crate::halves::translated(&self.hash, self.stage, &t.host);
                    #[cfg(feature = "diagnostics")]
                    if let [made, left] = t.host.lds_meetings
                        && made + left > 0
                    {
                        use std::sync::atomic::Ordering::Relaxed;
                        LDS_MEETINGS[0].fetch_add(1, Relaxed);
                        LDS_MEETINGS[1].fetch_add(u64::from(made), Relaxed);
                        LDS_MEETINGS[2].fetch_add(u64::from(left), Relaxed);
                        tracing::debug!(
                            hash = %self.hash,
                            made,
                            left,
                            "console waves in two host waves: LDS meetings made, and left out where no LDS write lies \
                             since they met"
                        );
                    }
                    KEPT[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    KEPT[3].fetch_add(t.host.dxil.len() as u64, std::sync::atomic::Ordering::Relaxed);
                }
                match &done {
                    Ok(t) => tracing::trace!(
                        stage = self.stage,
                        hash = %self.hash,
                        user_data = t.host.user_data.len(),
                        samplers = t.host.samplers.len(),
                        "shader: translated"
                    ),
                    // One of the title's known ones (#81): counted, and said in one line for all.
                    Err(e) if known::harmless(self.stage, &self.hash, e) => {
                        tracing::debug!(
                            stage = self.stage,
                            hash = %self.hash,
                            error = %e,
                            "shader: does not translate, its pipelines' draws are dropped (known, harmless, see #81)"
                        );
                        known::met();
                    }
                    Err(e) => tracing::warn!(
                        stage = self.stage,
                        hash = %self.hash,
                        error = %e,
                        "shader: does not translate, its pipelines' draws are dropped"
                    ),
                }
                if let Some(e) = larp_shader::emit::live_quads_fell_back() {
                    tracing::debug!(
                        hash = %self.hash,
                        error = %e,
                        "killed lanes: leave at the kill in this program, which does not translate with them going on \
                         with their quad"
                    );
                }
                #[cfg(feature = "diagnostics")]
                if done.is_ok() && self.stage == "pixel" {
                    let kills = larp_shader::emit::live_quad_kills(&container);
                    if kills > 0 {
                        use std::sync::atomic::Ordering::Relaxed;
                        LIVE_QUADS[0].fetch_add(1, Relaxed);
                        LIVE_QUADS[1].fetch_add(kills as u64, Relaxed);
                        tracing::trace!(hash = %self.hash, kills, "killed lanes go on with their quad");
                    }
                }
                #[cfg(feature = "diagnostics")]
                if done.is_ok() {
                    use std::sync::atomic::Ordering::Relaxed;
                    for (k, n) in larp_shader::emit::lane_reads(&container).into_iter().enumerate() {
                        if n > 0 {
                            LANE_READS[2 * k].fetch_add(1, Relaxed);
                            LANE_READS[2 * k + 1].fetch_add(n as u64, Relaxed);
                        }
                    }
                }
                done.ok()
            },
        );
        self.try_release_container();
        out
    }

    /// The original translation without applying a shader replacement. Made once
    /// per shader (and variant), shared by every pipeline that needs the fallback.
    pub(crate) fn translate_unreplaced(&self, quad: bool) -> Option<&Translated> {
        let cell = if quad { &self.unreplaced_quad } else { &self.unreplaced };
        timed(cell, || {
            let zone = larp_tracy::zone!("shader translation (PSO fallback)", "{} {}", self.stage, self.hash);
            let Some(container) = self.load_container_vec() else {
                tracing::warn!(stage = self.stage, hash = %self.hash, "shader fallback translation: container bytes unavailable");
                return None;
            };
            let done = translate(&container, quad);
            drop(zone);
            match done {
                Ok(t) => {
                    KEPT[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    KEPT[3].fetch_add(t.host.dxil.len() as u64, std::sync::atomic::Ordering::Relaxed);
                    Some(t)
                }
                Err(error) => {
                    tracing::warn!(stage = self.stage, hash = %self.hash, %error, "shader fallback translation: does not translate");
                    None
                }
            }
        })
    }

    #[cfg(test)]
    pub(crate) fn for_test(
        stage: &'static str,
        hash: &str,
        translated: Translated,
        unreplaced: Option<Translated>,
    ) -> Arc<Self> {
        let cell = OnceLock::new();
        let _ = cell.set(Some(translated));
        let fallback = OnceLock::new();
        if let Some(unreplaced) = unreplaced {
            let _ = fallback.set(Some(unreplaced));
        }
        Arc::new(Shader {
            stage,
            hash: hash.to_owned(),
            container_len: 0,
            #[cfg(feature = "diagnostics")]
            entry_name: None,
            container: Mutex::new(None),
            persisted: std::sync::atomic::AtomicBool::new(false),
            translated: cell,
            quad: OnceLock::new(),
            unreplaced: fallback,
            unreplaced_quad: OnceLock::new(),
            builder: OnceLock::new(),
        })
    }

    /// A pixel program's quad mask variant, made on first use: its translation
    /// that begins by killing the pixels the draw's quad sample mask leaves out
    /// and is depth-tested after it runs
    /// (`larp_shader::emit::translate_quad_masked`). None for other stages, for
    /// a program that does not translate, and for one whose code is a
    /// replacement's (a replacement has no variant): its draws with a quad
    /// sample mask are drawn whole. Each is said once.
    pub(crate) fn quad_translated(&self) -> Option<&Translated> {
        timed(
            &self.quad,
            || {
                if self.stage != "pixel" || self.translated()?.replaced {
                    if self.stage == "pixel" {
                        tracing::warn!(
                            hash = %self.hash,
                            "quad mask variant: none for a replaced pixel program, its draws with a quad sample \
                             mask are drawn whole"
                        );
                    }
                    return None;
                }
                let Some(container) = self.load_container_vec() else {
                    tracing::warn!(
                        hash = %self.hash,
                        "quad mask variant: container bytes unavailable"
                    );
                    return None;
                };
                let zone = larp_tracy::zone!("shader translation (quad mask variant)", "{}", self.hash);
                let done = translate(&container, true);
                drop(zone);
                match done {
                    Ok(t) => {
                        let first = depth_first(&container);
                        let stores = t.stores || t.stores_images;
                        tracing::trace!(
                            hash = %self.hash,
                            depth_tested_first_on_the_console = first,
                            stores,
                            "quad mask variant: translated"
                        );
                        #[cfg(feature = "diagnostics")]
                        crate::draw::quad_variant_translated(first, stores);
                        Some(t)
                    }
                    Err(e) => {
                        tracing::warn!(
                            hash = %self.hash,
                            error = %e,
                            "quad mask variant: does not translate, draws with a quad sample mask are drawn whole"
                        );
                        None
                    }
                }
            },
        )
    }
}

/// The time taken to have a shader's translation (or its quad mask
/// variant's), in ns since the start: by the thread that made it (with the
/// cache's read and the console program's parse; a variant's includes its
/// program's translation where that was made for it), and by threads that
/// waited for another's to be made. Read by the "host pipelines: all made" line.
pub(crate) static TRANSLATION_NS: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// `cell`'s translation, made by `init` on first use, its time counted in
/// [`TRANSLATION_NS`] unless it was there already.
fn timed(cell: &OnceLock<Option<Translated>>, init: impl FnOnce() -> Option<Translated>) -> Option<&Translated> {
    if let Some(t) = cell.get() {
        return t.as_ref();
    }
    let began = std::time::Instant::now();
    let mut made_here = false;
    let t = cell.get_or_init(|| {
        made_here = true;
        init()
    });
    let ns = u64::try_from(began.elapsed().as_nanos()).unwrap_or(u64::MAX);
    TRANSLATION_NS[usize::from(!made_here)].fetch_add(ns, std::sync::atomic::Ordering::Relaxed);
    t.as_ref()
}

/// Whether the console depth-tests the pixel program of `container` before it
/// runs (its depth control's test-before-the-program bit, 12, with no depth,
/// stencil or coverage export, bits 0 to 2 and 8). For the diagnostics'
/// counts: the translation declares such a program early depth and stencil
/// to the host unless its outputs' kinds forbid it (`larp_shader`
/// `lower::early_depth`), and its quad mask variant does not.
fn depth_first(container: &[u8]) -> bool {
    use larp_shader::{Container, FourCC, HwStage, native::StageIo};
    let Some(programs) = Container::parse(container)
        .ok()
        .and_then(|c| larp_shader::native_programs(c.part(FourCC::DXIL)?.data).ok())
    else {
        return false;
    };
    programs.iter().any(|p| {
        matches!((p.stage, &p.io), (HwStage::Ps, StageIo::Ps { db_shader_control, .. })
            if db_shader_control & 1 << 12 != 0 && db_shader_control & (0b111 | 1 << 8) == 0)
    })
}

fn quad_mask_source(first: &Shader, fallback: bool) -> Option<&Translated> {
    if fallback {
        first.translate_unreplaced(false)
    } else {
        first.translated()
    }
}

/// The pixel stage of the quad mask variant of a pipeline that has none, for
/// its first stage `first` (`larp_shader::emit::quad_mask_ps`): it reads
/// nothing of the title's and stores nothing. On a replacement fallback,
/// `fallback` makes its input signature from the same original translation
/// that the first stage will use.
pub(crate) fn quad_mask_stage(first: &Shader, fallback: bool) -> Option<Arc<Shader>> {
    let source = quad_mask_source(first, fallback)?;
    let host = match larp_shader::emit::quad_mask_ps(&source.host.dxil) {
        Ok(host) => host,
        Err(e) => {
            tracing::warn!(first = %first.hash, error = %e, "quad mask variant: no pixel stage made");
            return None;
        }
    };
    let translated = OnceLock::new();
    let _ = translated.set(Some(Translated {
        host,
        used: Vec::new(),
        stores: false,
        stores_by_address: false,
        stores_images: false,
        threads: None,
        replaced: false,
        plan: OnceLock::new(),
    }));
    Some(Arc::new(Shader {
        stage: "pixel",
        // (not a program's hash: nothing is found by it)
        hash: format!(
            "{}-quad-mask{}",
            first.hash,
            if fallback { "-fallback" } else { "" }
        ),
        container_len: 0,
        #[cfg(feature = "diagnostics")]
        entry_name: None,
        container: Mutex::new(None),
        persisted: std::sync::atomic::AtomicBool::new(true),
        translated,
        quad: OnceLock::new(),
        builder: OnceLock::new(),
        unreplaced: OnceLock::new(),
        unreplaced_quad: OnceLock::new(),
    }))
}

/// For a program that does not translate, what its replacement binds when
/// the folder has one with an interface (`shader_replace::without_translation`),
/// and the console resources its code reads, as [`translate`] gives them.
fn untranslated(container: &[u8], hash: &str, stage: &str) -> Option<Translated> {
    use larp_shader::{Container, FourCC};
    let c = Container::parse(container).ok()?;
    let programs = larp_shader::native_programs(c.part(FourCC::DXIL)?.data).ok()?;
    use larp_shader::HwStage;
    let native = programs.iter().find(|p| matches!(p.stage, HwStage::Vs | HwStage::Ps | HwStage::Ms | HwStage::Cs))?;
    let host = crate::shader_replace::without_translation(hash, stage, native)?;
    Some(native_half(host, programs))
}

/// The translation of `container`, or with `quad_masked` its quad mask variant
/// (`larp_shader::emit::translate_quad_masked`).
fn translate(container: &[u8], quad_masked: bool) -> Result<Translated, String> {
    use larp_shader::{Container, FourCC};
    // The translation depends on it (a view index past a capped heap).
    crate::descriptor::host::probe_view_limit();
    let c = Container::parse(container).map_err(|e| e.to_string())?;
    let programs = match c.part(FourCC::DXIL) {
        Some(part) => larp_shader::native_programs(part.data).map_err(|e| e.to_string())?,
        None => Vec::new(),
    };
    let host = if quad_masked {
        crate::shader_cache::host_shader_quad_masked(container)?
    } else {
        crate::shader_cache::host_shader(container)?
    };
    Ok(native_half(host, programs))
}

/// [`Translated`] of `host` and the console programs of its container.
fn native_half(host: larp_shader::emit::HostShader, programs: Vec<larp_shader::NativeProgram>) -> Translated {
    use larp_shader::HwStage;
    let (stores, stores_by_address, stores_images) = classify_stores(&programs);
    let threads = programs.iter().find_map(|p| match p.io {
        larp_shader::native::StageIo::Cs(cs) => Some(cs.threads),
        _ => None,
    });
    let used = programs
        .into_iter()
        .find(|p| {
            matches!(
                p.stage,
                HwStage::Vs | HwStage::Ps | HwStage::Ms | HwStage::Cs
            )
        })
        .map(|p| p.used)
        .unwrap_or_default();
    Translated {
        host,
        used,
        stores,
        stores_by_address,
        stores_images,
        threads,
        replaced: false,
        plan: OnceLock::new(),
    }
}

/// The console's ray-tracing structure builder (`XboxBvhBuilder.dll`; its programs are the
/// ones with a spilled user-data table) never runs: its calls are answered by host structures
/// (`crate::bvh`), so its stages are dispatched only when those calls are not hooked. Its
/// pipelines are created by the DLL as any other; none gets a host pipeline, and a dispatch of
/// one is dropped (`draw.rs`).
/// Whether `shaders` are a pipeline of the structure builder.
fn of_builder(shaders: &[Arc<Shader>]) -> bool {
    use larp_shader::{Container, FourCC};
    let [shader] = shaders else { return false };
    if shader.stage != "compute" {
        return false;
    }
    *shader.builder.get_or_init(|| {
        shader
            .with_container(|bytes| {
                let Ok(c) = Container::parse(bytes) else {
                    return false;
                };
                c.part(FourCC::DXIL)
                    .and_then(|part| larp_shader::native_programs(part.data).ok())
                    .is_some_and(|programs| programs.iter().any(larp_shader::spill::is_spilled))
            })
            .unwrap_or(false)
    })
}

/// Whether the title's pipeline `this` is one of the structure builder's.
pub(crate) fn is_builder(this: This) -> bool {
    !this.is_null() && pipeline(this).builder
}

/// Single-pass classification of all three write properties across a container's
/// console programs: `(stores, stores_by_address, stores_images)`.
///
/// Decodes each program's GFX10 bytecode once (instead of three separate full
/// decodes), skips opcode-name lookup on encodings that can never store, and
/// short-circuits as soon as all three flags are `true`.
///
/// - `stores`: buffer, typed-buffer, scalar-memory, flat or global store/atomic
///   (excluding scratch), an indirect jump (`s_setpc_b64` / `s_swappc_b64`), or
///   unknown/undecodable instructions.
/// - `stores_by_address`: scalar-memory, flat or global store/atomic (excluding
///   scratch), an indirect jump, or unknown/undecodable instructions.
/// - `stores_images`: image (`Mimg`) store/atomic, or unknown/undecodable
///   instructions.
fn classify_stores(programs: &[larp_shader::NativeProgram]) -> (bool, bool, bool) {
    if programs.is_empty() {
        return (true, true, true);
    }
    let (mut buf_stores, mut addr_stores, mut img_stores) = (false, false, false);
    for program in programs {
        let (b, a, im) = classify_program_stores(&program.code);
        buf_stores |= b;
        addr_stores |= a;
        img_stores |= im;
        if buf_stores && addr_stores && img_stores {
            break;
        }
    }
    (buf_stores, addr_stores, img_stores)
}

fn classify_program_stores(code: &[u8]) -> (bool, bool, bool) {
    use larp_shader::gfx10::{Encoding, decode};
    let Ok(decoded) = decode(code) else {
        return (true, true, true);
    };
    let (mut buf_stores, mut addr_stores, mut img_stores) = (false, false, false);
    for i in &decoded {
        match i.encoding {
            Encoding::Smem | Encoding::Flat | Encoding::Global if !addr_stores => {
                let writes = i.name().is_none_or(|n| {
                    (n.contains("store") || n.contains("atomic")) && !n.contains("scratch")
                });
                if writes {
                    buf_stores = true;
                    addr_stores = true;
                }
            }
            Encoding::Mubuf | Encoding::Mtbuf if !buf_stores => {
                let writes = i.name().is_none_or(|n| {
                    (n.contains("store") || n.contains("atomic")) && !n.contains("scratch")
                });
                if writes {
                    buf_stores = true;
                }
            }
            Encoding::Sop1 if !addr_stores => {
                let indirect = i.name().is_none_or(|n| matches!(n, "s_setpc_b64" | "s_swappc_b64"));
                if indirect {
                    buf_stores = true;
                    addr_stores = true;
                }
            }
            Encoding::Mimg if !img_stores => {
                let writes = i.name().is_none_or(|n| n.contains("store") || n.contains("atomic"));
                if writes {
                    img_stores = true;
                }
            }
            _ => {}
        }
        if buf_stores && addr_stores && img_stores {
            break;
        }
    }
    (buf_stores, addr_stores, img_stores)
}

#[repr(C)]
struct Pipeline {
    object: Object,
    packet: [u32; 8],
    /// Each used stage's container.
    shaders: Vec<Arc<Shader>>,
    /// Whether a list has bound it yet (its shaders are logged then).
    bound: std::sync::atomic::AtomicBool,
    /// What its host pipeline is made from, and the host pipeline once made
    /// (by a worker: the title may release the pipeline meanwhile).
    host: Arc<make::Pending>,
    /// Its quad mask variant's ([`quad_pipeline`]): the one queued at the
    /// start if the list had it (`make::listed`), else queued when a draw
    /// first asks for it.
    quad: OnceLock<Arc<make::Pending>>,
    /// One of the ray-tracing structure builder's ([`of_builder`]): never made nor run.
    builder: bool,
}
const _: () = assert!(offset_of!(Pipeline, packet) == 0x10);

/// Stage names, in description order.
const GRAPHICS_STAGES: [&str; 5] = ["vertex", "pixel", "domain", "hull", "geometry"];

fn pipeline<'a>(this: This) -> &'a Pipeline {
    // SAFETY: the title passes one of our pipelines.
    unsafe { &*this.cast::<Pipeline>() }
}

/// List method: logs each pipeline's shaders the first time a list binds
/// it, so a run lists the shaders its frames need first.
pub(crate) fn bound(this: This) {
    if this.is_null() {
        return;
    }
    let p = pipeline(this);
    if p.bound.swap(true, std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    let frame = crate::frame::current();
    for shader in &p.shaders {
        tracing::trace!(pipeline = ?this, frame, stage = shader.stage, size = shader.container_len(), hash = %shader.hash, "pipeline: first bind");
    }
}

/// The host pipeline of a title pipeline; `None` if one of its shaders does
/// not translate, the host refuses it, or it is still being made (its first
/// use starts that, see [`make`]).
pub(crate) fn host_pipeline<'a>(this: This) -> Option<&'a host::HostPipeline> {
    if this.is_null() {
        return None;
    }
    make::ready(&pipeline(this).host)
}

/// Non-blocking peek of a title pipeline's host pipeline: returns `Some` only
/// if it is already made, without queuing, waiting, or advancing drop tracking.
/// Used by read-only draw probes so a single draw call never invokes
/// [`make::ready`] twice before `prepare`.
pub(crate) fn peek_host_pipeline<'a>(this: This) -> Option<&'a host::HostPipeline> {
    if this.is_null() {
        return None;
    }
    make::peek(&pipeline(this).host)
}

/// The quad mask variant of a title pipeline's host pipeline: its pixel
/// program's variant in place of the program (`Shader::quad_translated`), or a
/// pixel stage that kills by the mask where it has none, and the sample mask
/// all enabled (the quad mask takes the pipeline's place). Queued on first use;
/// `None` while it is being made, or if it cannot be made.
pub(crate) fn quad_pipeline<'a>(this: This) -> Option<&'a host::HostPipeline> {
    if this.is_null() {
        return None;
    }
    let p = pipeline(this);
    make::ready(p.quad.get_or_init(|| make::shared(make::Pending::quad_of(&p.host))))
}

/// Host pipelines queued and not made yet.
pub(crate) fn making() -> u64 {
    make::waiting()
}

/// Host pipelines, for the performance panel: made (compiled by the
/// driver) and loaded from the library since the start; being made now (our
/// translation and the driver's compile), and queued and not made yet.
pub(crate) fn host_counts() -> [u64; 4] {
    use std::sync::atomic::Ordering::Relaxed;
    [blobs::MADE.load(Relaxed), blobs::LOADED.load(Relaxed), make::making_now(), make::waiting()]
}

/// Draws and dispatches dropped since the last [`take_drops`], by reason
/// (diagnostics).
#[cfg(feature = "diagnostics")]
static DROPS: Mutex<Option<HashMap<String, u64>>> = Mutex::new(None);

/// Shader hashes as printed in the pipeline diagnostics.
fn parse_skip_hashes(value: &str) -> Vec<String> {
    value
        .split(',')
        .map(str::trim)
        .filter(|hash| !hash.is_empty())
        .filter_map(|hash| {
            if hash.len() == 16 && hash.bytes().all(|byte| byte.is_ascii_hexdigit()) {
                Some(hash.to_ascii_lowercase())
            } else {
                tracing::warn!(
                    hash,
                    "LARP_SKIP_PIPELINES: expects 16-digit shader hashes, this one is ignored"
                );
                None
            }
        })
        .collect()
}

fn skipped_shader(shaders: &[Arc<Shader>]) -> Option<&str> {
    static HASHES: OnceLock<Vec<String>> = OnceLock::new();
    let hashes = HASHES.get_or_init(|| {
        let value = std::env::var("LARP_SKIP_PIPELINES").unwrap_or_default();
        parse_skip_hashes(&value)
    });
    if hashes.is_empty() {
        return None;
    }
    shaders
        .iter()
        .find(|shader| hashes.contains(&shader.hash))
        .map(|shader| shader.hash.as_str())
}

pub(crate) fn is_skipped(this: This) -> bool {
    !this.is_null() && skipped_shader(&pipeline(this).shaders).is_some()
}

/// Counts a draw or dispatch of `this` intentionally skipped or dropped
/// for want of a host pipeline (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) fn note_drop(this: This) {
    let why = if this.is_null() {
        Some("no pipeline set".to_owned())
    } else {
        let p = pipeline(this);
        skipped_shader(&p.shaders)
            .map(|hash| format!("skipped shader {hash}"))
            .or_else(|| {
                let why = make::missing(&p.host);
                if why.as_deref() == Some("being made") {
                    make::note_dropped(&p.host);
                }
                why
            })
    };
    if let Some(why) = why {
        note_why_of(this, why);
    }
}

/// Counts a draw or dispatch dropped for `why` (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) fn note_why(why: String) {
    note_why_of(std::ptr::null_mut(), why);
}

/// [`note_why`] for a draw or dispatch of `this`: its listing line names
/// the pipeline's programs (and whether they are the structure builder's).
#[cfg(feature = "diagnostics")]
pub(crate) fn note_why_of(this: This, why: String) {
    crate::capture::op(0, || {
        let mut line = format!("DROPPED {why}");
        if !this.is_null() {
            let p = pipeline(this);
            for shader in &p.shaders {
                line.push_str(" | ");
                line.push_str(&shader.hash);
                if p.builder {
                    line.push_str(" (the structure builder's)");
                }
            }
        }
        line
    });
    let mut drops = DROPS.lock().unwrap_or_else(|e| e.into_inner());
    *drops.get_or_insert_with(HashMap::new).entry(why).or_default() += 1;
}

/// The drops counted since the last call, most first (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) fn take_drops() -> Vec<(String, u64)> {
    let drops = DROPS.lock().unwrap_or_else(|e| e.into_inner()).take();
    let mut drops: Vec<(String, u64)> = drops.into_iter().flatten().collect();
    // Frame reports only show the first 40 reasons. Keep ties ordered so
    // a HashMap iteration order change cannot change which reasons appear.
    drops.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    drops
}

/// The stage's container, if it has one.
fn copy(stage: &'static str, code: &Bytecode) -> Option<Arc<Shader>> {
    if code.code.is_null() || code.size == 0 {
        return None;
    }
    // SAFETY: the title passes `size` bytes of shader code.
    Some(shader(stage, unsafe {
        std::slice::from_raw_parts(code.code, code.size)
    }))
}

fn hand_out(
    shaders: Vec<Arc<Shader>>,
    graphics: Option<Arc<host::GraphicsState>>,
    mut record: created::Record,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    tracing::trace!(?shaders, "pipeline: created");
    let host = make::Pending::new(shaders.clone(), graphics);
    let builder = of_builder(&shaders);
    // The structure builder's are never made; every other is queued for
    // the workers now, and listed for the next start.
    let host = if builder || shaders.is_empty() {
        Arc::new(host)
    } else {
        for s in &shaders {
            record.shader(s);
        }
        created::note(host.key(), &record, &shaders);
        make::created(host)
    };
    let quad = OnceLock::new();
    let pipeline = Box::new(Pipeline {
        object: Object::new(&FUNCTIONS),
        packet: [0; 8],
        host,
        quad,
        builder,
        shaders,
        bound: std::sync::atomic::AtomicBool::new(false),
    });
    object::hand_out(PIPELINE, pipeline, iid, &PIPELINE_IIDS, out)
}

/// Device method.
pub(crate) extern "system" fn create_graphics(
    _: This,
    desc: *const GraphicsHead,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    let stages = GRAPHICS_STAGES.iter().zip(&desc.stages);
    let shaders = stages.filter_map(|(s, c)| copy(s, c)).collect();
    hand_out(shaders, None, created::Record::new(false), iid, out)
}

/// Device method.
pub(crate) extern "system" fn create_compute(
    _: This,
    desc: *const ComputeHead,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    hand_out(
        copy("compute", &desc.stage).into_iter().collect(),
        None,
        created::Record::new(false),
        iid,
        out,
    )
}

/// Device method 0x1f0: the plain compute description plus console
/// extensions `(desc, extension count, extensions, iid, out)`.
/// shortcut: the extensions (console shader settings) are ignored, as is
/// the rest of the description.
pub(crate) extern "system" fn create_compute_x(
    this: This,
    desc: *const ComputeHead,
    _extensions: u32,
    _extended: *const u8,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    create_compute(this, desc, iid, out)
}

/// A pipeline described as a stream: its size and the subobjects, each a
/// type then its data, padded to 8 bytes before the next subobject.
#[repr(C)]
pub(crate) struct StreamDesc {
    size: usize,
    stream: *const u8,
}

/// A subobject type's size (type included), and the stage it is if it is a
/// shader. The console numbers amplification and mesh shaders 23 and 24
/// (PC: 24 and 25); its own types from 25 on are not sized yet.
fn subobject(kind: u32) -> Option<(usize, Option<&'static str>)> {
    let stage = |name| Some((24, Some(name)));
    match kind {
        1 => stage("vertex"),
        2 => stage("pixel"),
        3 => stage("domain"),
        4 => stage("hull"),
        5 => stage("geometry"),
        6 => stage("compute"),
        23 => stage("amplification"),
        24 => stage("mesh"),
        0 => Some((16, None)),
        12 | 19 => Some((24, None)),
        7 | 15 => Some((40, None)),
        8 => Some((336, None)),
        10 => Some((48, None)),
        11 => Some((56, None)),
        17 => Some((16, None)),
        21 => Some((64, None)),
        22 => Some((32, None)),
        9 | 13 | 14 | 16 | 18 | 20 => Some((8, None)),
        _ => None,
    }
}

/// Bytes of a subobject the reader uses, excluding its trailing alignment.
/// Blend and sample-description subobjects are padded to 8 bytes for the next
/// subobject, but the final subobject need not include that padding.
fn subobject_data_size(kind: u32, padded_size: usize) -> usize {
    let data_size = match kind {
        8 => std::mem::size_of::<windows::Win32::Graphics::Direct3D12::D3D12_BLEND_DESC>(),
        17 => std::mem::size_of::<windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC>(),
        _ => return padded_size,
    };
    4 + data_size
}

/// The exclusive end of a subobject. A missing alignment tail is allowed
/// only when the subobject's data ends exactly at the end of the stream.
fn subobject_end(at: usize, padded_size: usize, data_size: usize, total: usize) -> Option<usize> {
    let data_end = at.checked_add(data_size)?;
    let padded_end = at.checked_add(padded_size)?;
    if padded_end <= total {
        Some(padded_end)
    } else {
        (data_end == total).then_some(data_end)
    }
}
/// Device method: a pipeline from a stream; the shaders are kept, and the
/// graphics state for the host pipeline.
pub(crate) extern "system" fn create_stream(
    _: This,
    desc: *const StreamDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if desc.stream.is_null() {
        return E_INVALIDARG;
    }
    let mut shaders = Vec::new();
    let mut graphics = host::GraphicsState::default();
    let mut record = created::Record::new(true);
    let mut at = 0;
    while desc
        .size
        .checked_sub(at)
        .is_some_and(|remaining| remaining >= 8)
    {
        // SAFETY: inside the stream the title passes.
        let kind = unsafe { desc.stream.add(at).cast::<u32>().read_unaligned() };
        let Some((size, stage)) = subobject(kind) else {
            tracing::warn!(
                kind,
                at,
                "pipeline subobject: of unknown size, the rest of the description is ignored"
            );
            break;
        };
        let data_size = subobject_data_size(kind, size);
        let Some(end) = subobject_end(at, size, data_size, desc.size) else {
            tracing::warn!(
                kind,
                at,
                size,
                data_size,
                total = desc.size,
                "pipeline subobject: truncated, the description is rejected"
            );
            return E_INVALIDARG;
        };
        if let Some(stage) = stage {
            // SAFETY: `subobject_end` checked that the 24-byte shader
            // subobject fits in `desc.stream`, with its `Bytecode` at +8.
            let code = unsafe { desc.stream.add(at + 8).cast::<Bytecode>().read_unaligned() };
            shaders.extend(copy(stage, &code));
        }
        // SAFETY: the subobject's data bytes, `data_size`, were checked above.
        unsafe {
            if graphics.read(kind, desc.stream.add(at)) {
                record.subobject(kind, desc.stream.add(at), data_size);
            }
        }
        at = end;
    }
    hand_out(shaders, Some(Arc::new(graphics)), record, iid, out)
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &PIPELINE_IIDS).then_some(this);
    object::answer(PIPELINE, iid, found, out)
}
extern "system" fn release(this: This) -> u32 {
    object::release_boxed::<Pipeline>(this)
}

/// IUnknown 3, object 4, device child 1, pipeline 3.
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<PIPELINE, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    Table(f)
};

mod blobs;
pub(crate) use blobs::{WindowsIdentity, set_windows_identity};
mod catalog;
mod created;
pub(crate) mod host;
mod known;
mod make;
mod manifest;
pub(crate) mod samplers;

/// Has the blobs' writer append to the lists of the title's creations
/// (`blobs::save_soon`); called by the host's sweep.
pub(crate) fn save_lists_soon() {
    blobs::save_soon();
}

/// The pipelines' part of the report when the host device is removed
/// (`blobs::removal_note`).
pub(crate) fn removal_note() -> String {
    blobs::removal_note()
}

/// `dump` prints every thread's stack (`larp_loader::dump_stacks`); the
/// stall observer calls it once a run, at its second report of a stall
/// (`crate::stall`).
pub fn stacks_at_stall(dump: fn()) {
    crate::stall::stacks_with(dump);
}

pub use make::configure_graphics_pipeline_residency;
pub use make::configure_preload_threads;

/// Keeps compiled host pipelines, and the list of the pipelines the title
/// creates, in `dir` (a folder of the cache) across runs.
pub fn use_pipeline_cache(dir: std::path::PathBuf) {
    blobs::use_pipeline_cache(dir);
}

/// The title's watchdog heartbeat is at `at` (`larp_loader::watchdog_heartbeat`):
/// while the title's threads wait for pipelines it is fed ([`make`]).
pub fn feed_watchdog_at(at: usize) {
    make::feed_watchdog_at(at);
}

/// Whether the title is kept at its menu while its pipelines are made
/// (`make::holding_input`).
pub fn holding_input() -> bool {
    make::holding_input()
}

/// When the title got its input, the hold above over
/// (`make::input_given_at`); `None` before.
pub fn input_given_at() -> Option<std::time::Instant> {
    make::input_given_at()
}

/// Holds the calling title thread until every queued pipeline is made
/// (`make::wait_until_all_made`).
pub fn wait_until_all_made() {
    make::wait_until_all_made();
}

/// The detour that calls [`wait_until_all_made`] is placed
/// (`make::render_phases_hooked`).
pub fn render_phases_hooked() {
    make::render_phases_hooked();
}

/// Before the host device is made (`blobs::prepare_host`).
pub(crate) fn prepare_host() {
    blobs::prepare_host();
}

/// At the end of a run: the pipelines' blobs still queued are written
/// (`blobs::end`), and the title's creations the lists on disk lack
/// (`created::save`).
pub fn save_pipeline_cache() {
    blobs::end();
    blobs::save_created();
}

/// The diagnostics report's line of the pipeline blobs (`blobs::report`).
#[cfg(feature = "diagnostics")]
pub(crate) fn blobs_report() {
    blobs::report();
}

/// Pixel programs translated (or taken from the cache) whose killed lanes go on with their
/// quad, and their kills (`larp_shader::emit::live_quad_kills`).
#[cfg(feature = "diagnostics")]
static LIVE_QUADS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Compute programs translated (or taken from the cache), not replaced, whose console waves run
/// as two host waves that meet around their LDS accesses, with their meetings made and left out
/// (`larp_shader::emit::HostShader::lds_meetings`).
#[cfg(feature = "diagnostics")]
static LDS_MEETINGS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// The diagnostics report's line of [`LDS_MEETINGS`].
#[cfg(feature = "diagnostics")]
pub(crate) fn lds_meetings_report() {
    use std::sync::atomic::Ordering::Relaxed;
    tracing::debug!(
        "compute programs whose console waves are two host waves meeting around their LDS accesses: {} \
         translated since the start, {} meetings made in them and {} left out where no LDS write lies since \
         they met (each named in a line \"console waves in two host waves\")",
        LDS_MEETINGS[0].load(Relaxed),
        LDS_MEETINGS[1].load(Relaxed),
        LDS_MEETINGS[2].load(Relaxed)
    );
}

/// Programs translated (or taken from the cache) that read other lanes as the console's lanes, and
/// those instructions, by kind (`larp_shader::emit::lane_reads`): pixel reads within a quad,
/// compute samples with implicit derivatives, `ds_bpermute_b32` in a compute wave of 64.
#[cfg(feature = "diagnostics")]
static LANE_READS: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// The diagnostics report's line of [`LANE_READS`].
#[cfg(feature = "diagnostics")]
pub(crate) fn lane_reads_report() {
    use std::sync::atomic::Ordering::Relaxed;
    let n = |k: usize| LANE_READS[k].load(Relaxed);
    tracing::debug!(
        "cross-lane reads as the console's, translated since the start: pixel programs reading within their \
         quads through quad operations (helper lanes included) {} ({} reads); compute programs sampling by \
         gradients from their quads {} ({} samples); compute programs permuting within each half of a wave of \
         64 {} ({} permutes)",
        n(0),
        n(1),
        n(2),
        n(3),
        n(4),
        n(5)
    );
}

/// The diagnostics report's line of [`LIVE_QUADS`].
#[cfg(feature = "diagnostics")]
pub(crate) fn live_quads_report() {
    use std::sync::atomic::Ordering::Relaxed;
    tracing::debug!(
        "pixel programs whose killed lanes go on with their quad (structure::live_quad_sources): {} \
         translated since the start, {} kills in them (each named in a line \"killed lanes go on \
         with their quad\")",
        LIVE_QUADS[0].load(Relaxed),
        LIVE_QUADS[1].load(Relaxed)
    );
}

#[cfg(test)]
mod stream_tests {
    use std::sync::{Arc, OnceLock};

    use super::{
        PIPELINE_IIDS, StreamDesc, Translated, blobs, classify_program_stores, classify_stores,
        create_stream, host, release, subobject_data_size, subobject_end,
    };

    #[test]
    fn create_stream_reads_unaligned_shader_bytecode_without_ub() {
        #[repr(align(8))]
        struct Backing([u8; 32]);

        for offset in [1usize, 4usize] {
            let mut backing = Backing([0u8; 32]);
            let subobject = &mut backing.0[offset..offset + 24];
            subobject[0..4].copy_from_slice(&1u32.to_le_bytes());

            let desc = StreamDesc { size: 24, stream: subobject.as_ptr() };
            let mut out = std::ptr::null();
            let hr = create_stream(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut out);
            assert_eq!(hr, 0, "offset {offset}: expected S_OK");
            assert!(!out.is_null());
            assert_eq!(release(out), 0);
        }
    }

    #[test]
    fn stream_subobject_bounds_allow_only_missing_final_padding() {
        // Blend (336 padded, 332 read) and sample description (16 padded,
        // 12 read) may omit their final 4-byte alignment tail.
        assert_eq!(subobject_data_size(8, 336), 332);
        assert_eq!(subobject_data_size(17, 16), 12);
        assert_eq!(subobject_end(0, 336, 332, 336), Some(336));
        assert_eq!(subobject_end(0, 336, 332, 332), Some(332));
        assert_eq!(subobject_end(0, 16, 12, 12), Some(12));

        // Rasterizer's 48 bytes are its 4-byte type plus 44-byte data, not
        // trailing padding; other subobjects have no optional tail either.
        assert_eq!(subobject_data_size(10, 48), 48);
        assert_eq!(subobject_data_size(9, 8), 8);
        assert_eq!(subobject_end(0, 48, 48, 48), Some(48));
        assert_eq!(subobject_end(0, 8, 8, 8), Some(8));
        assert_eq!(subobject_end(8, 8, 8, 16), Some(16));

        // Partial padding is not enough to start another subobject.
        assert_eq!(subobject_end(0, 336, 332, 333), None);
        assert_eq!(subobject_end(0, 336, 332, 335), None);
        assert_eq!(subobject_end(0, 336, 332, 331), None);
        assert_eq!(subobject_end(0, 16, 12, 13), None);
        assert_eq!(subobject_end(0, 16, 12, 15), None);

        // Checked arithmetic still rejects wrapped offsets and ends.
        assert_eq!(subobject_end(usize::MAX, 8, 4, usize::MAX), None);
        assert_eq!(subobject_end(usize::MAX - 3, 8, 4, usize::MAX), None);
    }

    fn words_to_bytes(words: &[u32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(words.len() * 4);
        for &w in words {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out
    }

    fn reference_three_pass(code: &[u8]) -> (bool, bool, bool) {
        use larp_shader::gfx10::{Encoding, decode};
        let stores = decode(code).map_or(true, |decoded| {
            decoded.iter().any(|i| {
                let name = i.name();
                match i.encoding {
                    Encoding::Mubuf
                    | Encoding::Mtbuf
                    | Encoding::Smem
                    | Encoding::Flat
                    | Encoding::Global => name.is_none_or(|n| {
                        (n.contains("store") || n.contains("atomic")) && !n.contains("scratch")
                    }),
                    Encoding::Sop1 => {
                        name.is_none_or(|n| matches!(n, "s_setpc_b64" | "s_swappc_b64"))
                    }
                    _ => false,
                }
            })
        });
        let stores_by_address = decode(code).map_or(true, |decoded| {
            decoded.iter().any(|i| {
                let name = i.name();
                match i.encoding {
                    Encoding::Smem | Encoding::Flat | Encoding::Global => name.is_none_or(|n| {
                        (n.contains("store") || n.contains("atomic")) && !n.contains("scratch")
                    }),
                    Encoding::Sop1 => {
                        name.is_none_or(|n| matches!(n, "s_setpc_b64" | "s_swappc_b64"))
                    }
                    _ => false,
                }
            })
        });
        let stores_images = decode(code).map_or(true, |decoded| {
            decoded.iter().any(|i| {
                matches!(i.encoding, Encoding::Mimg)
                    && i.name()
                        .is_none_or(|n| n.contains("store") || n.contains("atomic"))
            })
        });
        (stores, stores_by_address, stores_images)
    }

    #[test]
    fn classify_program_stores_matches_three_pass_reference() {
        const END: u32 = 0xBF81_0000; // s_endpgm
        const V_ADD_F32: u32 = 3 << 25; // VOP2 op 3
        const S_MOV_B32: u32 = (0x17D << 23) | (3 << 8);
        const S_SETPC_B64: u32 = (0x17D << 23) | (0x20 << 8);
        const S_SWAPPC_B64: u32 = (0x17D << 23) | (0x21 << 8);
        const S_LOAD_DWORD: [u32; 2] = [0x3D << 26, 0];
        const S_STORE_DWORD: [u32; 2] = [(0x3D << 26) | (0x10 << 18), 0];
        const S_SCRATCH_STORE: [u32; 2] = [(0x3D << 26) | (0x15 << 18), 0];
        const BUF_LOAD: [u32; 2] = [(0x38 << 26) | (0x0C << 18), 0];
        const BUF_STORE: [u32; 2] = [(0x38 << 26) | (0x1C << 18), 0];
        const TBUF_LOAD: [u32; 2] = [0x3A << 26, 0];
        const TBUF_STORE: [u32; 2] = [(0x3A << 26) | (0x04 << 16), 0];
        const GLOBAL_LOAD: [u32; 2] = [(0x37 << 26) | (0x0C << 18) | (2 << 14), 0];
        const GLOBAL_STORE: [u32; 2] = [(0x37 << 26) | (0x1C << 18) | (2 << 14), 0];
        const SCRATCH_STORE: [u32; 2] = [(0x37 << 26) | (0x1C << 18) | (1 << 14), 0];
        const IMG_LOAD: [u32; 2] = [0x3C << 26, 0];
        const IMG_STORE: [u32; 2] = [(0x3C << 26) | (0x08 << 18), 0];
        const IMG_ATOMIC: [u32; 2] = [(0x3C << 26) | (0x11 << 18), 0];
        const UNKNOWN_MUBUF: [u32; 2] = [(0x38 << 26) | (0x7F << 18), 0];

        let cases: &[(&str, Vec<u32>, (bool, bool, bool))] = &[
            ("pure valu/salu", vec![V_ADD_F32, S_MOV_B32, END], (false, false, false)),
            (
                "loads and scratch stores only",
                vec![
                    S_LOAD_DWORD[0], S_LOAD_DWORD[1],
                    S_SCRATCH_STORE[0], S_SCRATCH_STORE[1],
                    BUF_LOAD[0], BUF_LOAD[1],
                    TBUF_LOAD[0], TBUF_LOAD[1],
                    GLOBAL_LOAD[0], GLOBAL_LOAD[1],
                    SCRATCH_STORE[0], SCRATCH_STORE[1],
                    IMG_LOAD[0], IMG_LOAD[1],
                    END,
                ],
                (false, false, false),
            ),
            ("mubuf store", vec![V_ADD_F32, BUF_STORE[0], BUF_STORE[1], END], (true, false, false)),
            ("mtbuf store", vec![TBUF_STORE[0], TBUF_STORE[1], END], (true, false, false)),
            ("smem store", vec![S_STORE_DWORD[0], S_STORE_DWORD[1], END], (true, true, false)),
            ("global store", vec![GLOBAL_STORE[0], GLOBAL_STORE[1], END], (true, true, false)),
            ("indirect s_setpc_b64", vec![S_SETPC_B64, END], (true, true, false)),
            ("indirect s_swappc_b64", vec![S_SWAPPC_B64, END], (true, true, false)),
            ("mimg store", vec![IMG_STORE[0], IMG_STORE[1], END], (false, false, true)),
            ("mimg atomic", vec![IMG_ATOMIC[0], IMG_ATOMIC[1], END], (false, false, true)),
            (
                "mubuf + mimg store",
                vec![BUF_STORE[0], BUF_STORE[1], IMG_STORE[0], IMG_STORE[1], END],
                (true, false, true),
            ),
            (
                "global + mimg store (early break)",
                vec![GLOBAL_STORE[0], GLOBAL_STORE[1], IMG_STORE[0], IMG_STORE[1], V_ADD_F32, END],
                (true, true, true),
            ),
            (
                "unknown mubuf opcode is conservative",
                vec![UNKNOWN_MUBUF[0], UNKNOWN_MUBUF[1], END],
                (true, false, false),
            ),
        ];

        for (label, words, expected) in cases {
            let bytes = words_to_bytes(words);
            let got = classify_program_stores(&bytes);
            let ref_got = reference_three_pass(&bytes);
            assert_eq!(got, *expected, "unexpected classification for {label}");
            assert_eq!(got, ref_got, "mismatch vs 3-pass reference for {label}");
        }

        // Truncated / undecodable bytecode must conservatively return all-true.
        let truncated = &[0xFFu8, 0xFF];
        assert_eq!(classify_program_stores(truncated), (true, true, true));
        assert_eq!(classify_program_stores(truncated), reference_three_pass(truncated));

        // Empty program list must conservatively return all-true.
        assert_eq!(classify_stores(&[]), (true, true, true));
    }

    #[test]
    fn translated_plan_is_built_once_and_shared() {
        use larp_shader::emit::{HostShader, SLOT_MEMORY, SLOT_TABLES, UserData};
        use larp_shader::{HwStage, ResourceType, RootType, UsedResource};

        let translated = Translated {
            host: HostShader {
                stage: HwStage::Ps,
                dxil: vec![0x44, 0x58, 0x42, 0x43],
                user_data: vec![
                    UserData { index: 0, slot: 2, root: RootType::Table, dword: 0 },
                    UserData { index: 1, slot: 5, root: RootType::Table, dword: 0 },
                ],
                samplers: Vec::new(),
                static_samplers: Vec::new(),
                root_cbvs: Vec::new(),
                root_srvs: vec![SLOT_TABLES, SLOT_MEMORY],
                root_uavs: Vec::new(),
                root_indexed_views: Vec::new(),
                half_views: vec![(2, 16), (2, 8)],
                half_accesses: 2,
                constant_reads: Vec::new(),
                slot_views: vec![(2, 4), (5, larp_shader::emit::EVERY_ENTRY)],
                lds_meetings: [0; 2],
            },
            used: vec![
                UsedResource {
                    root: RootType::Table,
                    slot: 2,
                    table_offset_dwords: 16,
                    kind: ResourceType::Srv,
                    lower_bound: 0,
                    stride: 0,
                    dwords: 8,
                    user_data: 0,
                },
                UsedResource {
                    root: RootType::Table,
                    slot: 5,
                    table_offset_dwords: 0,
                    kind: ResourceType::Uav,
                    lower_bound: 0,
                    stride: 16,
                    dwords: 4,
                    user_data: 1,
                },
            ],
            stores: false,
            stores_by_address: false,
            stores_images: false,
            threads: None,
            replaced: false,
            plan: OnceLock::new(),
        };

        let p1 = translated.plan();
        let p2 = translated.plan();
        assert!(Arc::ptr_eq(&p1, &p2), "plan() must reuse a single shared Arc<Plan>");
        let direct = host::Plan::of(&translated);
        assert_eq!(p1.lists, direct.lists);
        assert_eq!(p1.memory, direct.memory);
        assert_eq!(p1.structures, direct.structures);
        assert_eq!(p1.tables.len(), direct.tables.len());
        assert_eq!(p1.tables[0].halves, direct.tables[0].halves);
        assert_eq!(p1.tables[1].every_slot, direct.tables[1].every_slot);
    }

    #[test]
    #[ignore = "release microbenchmark"]
    fn benchmark_pipeline_warm_startup_paths() {
        use std::hint::black_box;
        use std::time::Instant;

        use larp_shader::emit::{HostShader, SLOT_MEMORY, SLOT_TABLES, UserData};
        use larp_shader::{HwStage, ResourceType, RootType, UsedResource};

        // 1) Store classification: 300 realistic ~2,000-inst GFX10 programs
        //    (85% VALU/SALU + buffer/image loads, no stores -> full scan).
        const END: u32 = 0xBF81_0000;
        const V_ADD_F32: u32 = 3 << 25;
        const S_MOV_B32: u32 = (0x17D << 23) | (3 << 8);
        const BUF_LOAD: [u32; 2] = [(0x38 << 26) | (0x0C << 18), 0];
        const IMG_LOAD: [u32; 2] = [0x3C << 26, 0];

        let mut words = Vec::with_capacity(2_200);
        for i in 0..1_800u32 {
            match i % 10 {
                0 => words.extend_from_slice(&BUF_LOAD),
                5 => words.extend_from_slice(&IMG_LOAD),
                2 | 7 => words.push(S_MOV_B32 | (i & 0x3F)),
                _ => words.push(V_ADD_F32 | ((i & 0x3F) << 17) | ((i & 0x3F) << 9) | (i & 0x3F)),
            }
        }
        words.push(END);
        let prog = words_to_bytes(&words);
        let n_progs = 300usize;

        let t0 = Instant::now();
        let mut old_acc = 0usize;
        for _ in 0..n_progs {
            let (a, b, c) = reference_three_pass(black_box(&prog));
            old_acc += usize::from(a) + usize::from(b) + usize::from(c);
        }
        let old_cls = t0.elapsed();

        let t1 = Instant::now();
        let mut new_acc = 0usize;
        for _ in 0..n_progs {
            let (a, b, c) = classify_program_stores(black_box(&prog));
            new_acc += usize::from(a) + usize::from(b) + usize::from(c);
        }
        let new_cls = t1.elapsed();
        assert_eq!(old_acc, new_acc);

        // 2) Plan::of rebuilt per pipeline vs cached Arc<Plan> reuse (20,000 stages)
        let mut used = Vec::new();
        for s in 0..4u8 {
            for k in 0..12u32 {
                used.push(UsedResource {
                    root: RootType::Table,
                    slot: s,
                    table_offset_dwords: k * 8,
                    kind: ResourceType::Srv,
                    lower_bound: k,
                    stride: 0,
                    dwords: 8,
                    user_data: s,
                });
            }
        }
        let translated = Translated {
            host: HostShader {
                stage: HwStage::Ps,
                dxil: vec![0x5Au8; 128 * 1024],
                user_data: (0..4u8)
                    .map(|s| UserData { index: u32::from(s), slot: s, root: RootType::Table, dword: 0 })
                    .collect(),
                samplers: Vec::new(),
                static_samplers: Vec::new(),
                root_cbvs: Vec::new(),
                root_srvs: vec![SLOT_TABLES, SLOT_MEMORY],
                root_uavs: Vec::new(),
                root_indexed_views: Vec::new(),
                half_views: vec![(0, 8), (0, 24), (1, 16), (2, 32)],
                half_accesses: 4,
                constant_reads: Vec::new(),
                slot_views: vec![(0, 1), (0, 7), (1, 3), (3, 10)],
                lds_meetings: [0; 2],
            },
            used,
            stores: false,
            stores_by_address: false,
            stores_images: false,
            threads: None,
            replaced: false,
            plan: OnceLock::new(),
        };
        let n_plans = 20_000usize;
        let t2 = Instant::now();
        let mut old_plan_sum = 0usize;
        for _ in 0..n_plans {
            let p = host::Plan::of(black_box(&translated));
            old_plan_sum += p.tables.len();
        }
        let old_plan = t2.elapsed();

        let _ = translated.plan(); // warm once per unique shader
        let t3 = Instant::now();
        let mut new_plan_sum = 0usize;
        for _ in 0..n_plans {
            let p = black_box(&translated).plan();
            new_plan_sum += p.tables.len();
        }
        let new_plan = t3.elapsed();
        assert_eq!(old_plan_sum, new_plan_sum);

        // 3) blobs::name hashing: Vec::to_vec() copy vs zero-copy slice (4,000 Ã— 2 Ã— 128 KiB = 1 GiB)
        let root_blob = vec![0x33u8; 256];
        let vs = vec![0xAAu8; 128 * 1024];
        let ps = vec![0xBBu8; 128 * 1024];
        let state = "depth true write 1 func 4; cull 3; blend false";
        let n_hashes = 4_000usize;

        let t4 = Instant::now();
        let mut old_hash_acc = 0usize;
        for _ in 0..n_hashes {
            let v = black_box(&vs).to_vec();
            let p = black_box(&ps).to_vec();
            let name = blobs::name("graphics", &root_blob, &super::samplers::Places::none(), &[&v, &p], state);
            old_hash_acc += name.len();
        }
        let old_hash = t4.elapsed();

        let t5 = Instant::now();
        let mut new_hash_acc = 0usize;
        for _ in 0..n_hashes {
            let name = blobs::name("graphics", &root_blob, &super::samplers::Places::none(), &[black_box(&vs), black_box(&ps)], state);
            new_hash_acc += name.len();
        }
        let new_hash = t5.elapsed();
        assert_eq!(old_hash_acc, new_hash_acc);

        println!(
            "classify_stores ({n_progs} x 1800 insts): old={:.2}ms new={:.2}ms ({:.2}x)",
            old_cls.as_secs_f64() * 1e3,
            new_cls.as_secs_f64() * 1e3,
            old_cls.as_secs_f64() / new_cls.as_secs_f64()
        );
        println!(
            "plan reuse ({n_plans} stages): old={:.2}ms new={:.2}ms ({:.2}x)",
            old_plan.as_secs_f64() * 1e3,
            new_plan.as_secs_f64() * 1e3,
            old_plan.as_secs_f64() / new_plan.as_secs_f64()
        );
        println!(
            "blobs::name ({n_hashes} x 256 KiB): old={:.2}ms new={:.2}ms ({:.2}x)",
            old_hash.as_secs_f64() * 1e3,
            new_hash.as_secs_f64() * 1e3,
            old_hash.as_secs_f64() / new_hash.as_secs_f64()
        );
    }
}

#[cfg(test)]
mod key_and_container_tests {
    use super::*;

    #[test]
    fn pipeline_key_parse_format_and_quad_key_parity() {
        let raw = "4c62d289523e020bb8d6062ef4017d4b";
        let upper = raw.to_ascii_uppercase();
        let parsed = PipelineKey::parse(raw).expect("valid lowercase key");
        assert_eq!(PipelineKey::parse(&upper), Some(parsed));
        assert_eq!(parsed.to_string(), raw);
        assert_eq!(format!("{parsed:?}"), raw);
        assert_eq!(PipelineKey::parse(&raw[..31]), None);
        assert_eq!(PipelineKey::parse(&format!("{raw}a")), None);
        assert_eq!(PipelineKey::parse("zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz"), None);

        let expected_quad = &blake3::hash(format!("{raw} quad mask").as_bytes()).to_hex()[..32];
        assert_eq!(parsed.quad_key().to_string(), expected_quad);
    }

    #[test]
    fn shader_container_releases_only_after_persisted_and_translated_and_reloads_from_disk() {
        let dir = std::env::temp_dir().join(format!(
            "larp-shader-release-{}-{}",
            std::process::id(),
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default().as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();

        let payload_a = b"unique test payload A PS_Demo_01_Wrapped \xde\xad\xbe\xef".to_vec();
        let payload_b = b"unique test payload B PS_Demo_02_Wrapped \xca\xfe\xba\xbe".to_vec();
        let before = kept();

        // Order 1: persist first, then finish translation.
        let sa = shader("pixel", &payload_a);
        assert_eq!(sa.container_len(), payload_a.len());
        #[cfg(feature = "diagnostics")]
        assert_eq!(sa.entry_name(), Some("PS_Demo_01_Wrapped"));

        let mut disk = None;
        let noted = Mutex::new(None);
        let mut rec = created::Record::new(false);
        rec.shader(&sa);
        let k = make::key_of(std::iter::once((sa.stage, sa.hash.as_str())), None);
        {
            let mut n = noted.lock().unwrap();
            let inner = n.get_or_insert_with(created::Noted::default);
            inner.note(k, &rec, std::slice::from_ref(&sa));
        }
        assert!(matches!(created::save_in_dir(&dir, &mut disk, &noted), Some(Ok((1, 1)))));
        assert!(sa.container_guard().is_some(), "container must remain before translation finishes");

        let _ = sa.translated.set(None);
        sa.try_release_container();
        assert!(sa.container_guard().is_none(), "container must release once persisted + translated");
        assert_eq!(sa.container_len(), payload_a.len());
        #[cfg(feature = "diagnostics")]
        assert_eq!(sa.entry_name(), Some("PS_Demo_01_Wrapped"));

        // Order 2: finish translation first (container stays!), then persist -> releases!
        let sb = shader("pixel", &payload_b);
        let _ = sb.translated.set(None);
        sb.try_release_container();
        assert!(sb.container_guard().is_some(), "container must remain before persisted on disk");

        let mut rec_b = created::Record::new(false);
        rec_b.shader(&sb);
        let kb = make::key_of(std::iter::once((sb.stage, sb.hash.as_str())), None);
        {
            let mut n = noted.lock().unwrap();
            let inner = n.get_or_insert_with(created::Noted::default);
            inner.note(kb, &rec_b, std::slice::from_ref(&sb));
        }
        assert!(matches!(created::save_in_dir(&dir, &mut disk, &noted), Some(Ok((1, 2)))));
        assert!(sb.container_guard().is_none(), "mark_persisted must release already-translated container");

        let after = kept();
        assert_eq!(after[0], before[0]);
        assert_eq!(after[1], before[1]);

        // Reload on demand from created-shaders.bin by short hash.
        let target_a = u64::from_str_radix(&sa.hash, 16).unwrap();
        let target_b = u64::from_str_radix(&sb.hash, 16).unwrap();
        assert_eq!(created::load_shader_bytes_in(&dir, target_a).as_deref(), Some(payload_a.as_slice()));
        assert_eq!(created::load_shader_bytes_in(&dir, target_b).as_deref(), Some(payload_b.as_slice()));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
