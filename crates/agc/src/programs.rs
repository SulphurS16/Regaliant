//! The game's programs as native ones (docs/native/PLAN.md section 3, "Programs"): translated by
//! `rdna` in the full-native binding (`Spec::numbers`: textures and samplers by the numbers in their
//! descriptors, buffers through the page table, the command's SGPR data by its address in the push
//! constants) and made into the `gpu` layer's pipelines, kept by the program's address and first
//! words. (First form: translated and compiled the first time a command needs them; the plan's form
//! translates them ahead, from the game's files.)

use gpu::{Gpu, Module, Pipeline};
use parking_lot::Mutex;
use rdna::analysis::{Plan, ResKind};
use rdna::translate::{ImageDim, MrtSpec, NumClass, ResSpec, Spec, Stage, FORMAT_RT};
use std::collections::HashMap;
use std::sync::Arc;

/// Words of a program the key holds (its address and these identify it).
const KEY_WORDS: usize = 16;
/// The longest program read (dwords).
pub const MOST_DWORDS: usize = 1 << 17;

/// A program ready for its commands: its pipeline and where its SGPR data's parts go.
pub struct Program {
    pub pipeline: Option<Pipeline>,
    /// Dwords of the SGPR data (`rdna::translate::sgpr_data_dwords`).
    pub sgpr_dwords: u32,
    /// Where the program's address goes in it (`code_base_offset`), and the address block's header
    /// (`addr_info_offset`).
    pub code_at: u32,
    pub header_at: u32,
    /// Why there is no pipeline.
    pub error: Option<String>,
    /// Microseconds to translate and to make the pipeline.
    pub times: (u64, u64),
    /// Its resources as the analysis found them (diagnosis: the descriptors a dispatch reads, said
    /// for a program or an image `dump` names, and in a frame's inventory).
    pub res: Vec<rdna::analysis::Resource>,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Key {
    address: u64,
    first: [u32; KEY_WORDS],
    rsrc2: u32,
    threads: [u32; 3],
}

/// A graphics stage's program: its module and where its SGPR data's parts go.
pub struct Shader {
    pub module: Option<Module>,
    pub sgpr_dwords: u32,
    pub code_at: u32,
    pub header_at: u32,
    pub error: Option<String>,
    pub times: (u64, u64),
    /// What the translation says of its interface: parameters exported (vertex), MRTs written and
    /// inputs read (pixel).
    pub param_mask: u32,
    pub mrt_mask: u32,
    pub in_mask: u32,
    /// It writes memory (buffers or storage images).
    pub writes: bool,
    /// A number of its own for pipeline keys.
    pub id: u64,
    /// Its resources as the analysis found them (diagnosis: the descriptors it reads are said at its
    /// draws for a program `dump` names, and in a frame's inventory, `eval_prov`).
    pub res: Vec<rdna::analysis::Resource>,
}

/// A pointer as a program forms it, evaluated on the processor from its user SGPRs (`user`), the
/// address of the copy that runs (`code`) and the game's memory (`read`); None where a step can't be.
fn eval_ptr(p: &rdna::analysis::Ptr, user: &[u32], code: u64, read: &dyn Fn(u64, &mut [u32]) -> bool) -> Option<u64> {
    use rdna::analysis::Ptr;
    match p {
        Ptr::User(i) => {
            let i = *i as usize;
            Some(*user.get(i)? as u64 | (*user.get(i + 1)? as u64 & 0xFFFF) << 32)
        }
        Ptr::Mem(b, off) => {
            let a = eval_ptr(b, user, code, read)? + *off as u64;
            let mut w = [0u32; 2];
            read(a, &mut w).then(|| w[0] as u64 | (w[1] as u64 & 0xFFFF) << 32)
        }
        Ptr::Pc(o) => Some(code + o),
    }
}

/// A descriptor dword as a program would read it now (its provenance, `rdna::analysis::Prov`,
/// evaluated as `eval_ptr` does); None where it can't be (a table read at a run-time offset).
pub fn eval_prov(p: &rdna::analysis::Prov, user: &[u32], code: u64, read: &dyn Fn(u64, &mut [u32]) -> bool) -> Option<u32> {
    use rdna::analysis::Prov;
    match p {
        Prov::Unknown | Prov::Table(..) => None,
        Prov::User(i) => user.get(*i as usize).copied(),
        Prov::Const(c) => Some(*c),
        Prov::Mem(ptr, off) => {
            let a = eval_ptr(ptr, user, code, read)? + *off as u64;
            let mut w = [0u32];
            read(a, &mut w).then_some(w[0])
        }
        Prov::PtrLo(ptr, bias) => eval_ptr(ptr, user, code, read).map(|a| (a + *bias as u64) as u32),
        Prov::PtrHi(ptr, bias) => eval_ptr(ptr, user, code, read).map(|a| ((a + *bias as u64) >> 32) as u32),
    }
}

/// The locations a rect list's geometry stage outputs (the released renderer's rule): 0-15 beside
/// the vertex stage's own, so that most pixel stages share one; more where a pixel stage reads past
/// them.
pub const RECT_PAD: u32 = 0xFFFF;

pub fn rect_out(param_mask: u32, ps_in: u32) -> u32 {
    if ps_in & !(param_mask | RECT_PAD) == 0 { param_mask | RECT_PAD } else { param_mask | ps_in }
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct ShaderKey {
    address: u64,
    first: [u32; KEY_WORDS],
    rsrc2: u32,
    pixel: Option<crate::draws::PixelFacts>,
    start: Option<u32>,
}

/// What a graphics pipeline is made of: its programs' numbers and its fixed state.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct GfxKey {
    pub vs: u64,
    pub ps: u64,
    pub topology: u8,
    pub colors: [u8; 8],
    pub blend: [crate::draws::Blend; 8],
    pub depth: u8,
    pub clamp: bool,
    /// A rect list's geometry stage: (the vertex stage's outputs, the stage's outputs).
    pub rect: Option<(u32, u32)>,
}

pub struct Programs {
    gpu: &'static Gpu,
    compute: Mutex<HashMap<Key, Arc<Program>>>,
    shaders: Mutex<HashMap<ShaderKey, Arc<Shader>>>,
    pipelines: Mutex<HashMap<GfxKey, Option<Arc<Pipeline>>>>,
    rect_stages: Mutex<HashMap<(u32, u32), Arc<Module>>>,
    next_id: std::sync::atomic::AtomicU64,
    /// Programs made, failed; microseconds translating and making pipelines; the longest making.
    pub counts: [std::sync::atomic::AtomicU64; 5],
    /// Programs whose words (disassembled) and translation are written into a folder as they are made
    /// (diagnosis: the game's code, so the folder is the run's, never published), and the folder.
    dump: (Vec<u64>, Option<std::path::PathBuf>),
}

impl Programs {
    pub fn new(gpu: &'static Gpu, dump: (Vec<u64>, Option<std::path::PathBuf>)) -> Programs {
        Programs { gpu, compute: Mutex::new(HashMap::new()), shaders: Mutex::new(HashMap::new()), pipelines: Mutex::new(HashMap::new()), rect_stages: Mutex::new(HashMap::new()), next_id: std::sync::atomic::AtomicU64::new(1), counts: Default::default(), dump }
    }

    /// Whether `dump` names address `a` (a program's, or a target's whose draws are said).
    pub fn dumps(&self, a: u64) -> bool {
        self.dump.0.contains(&a)
    }

    /// Whether `dump` names anything.
    pub fn dumping(&self) -> bool {
        !self.dump.0.is_empty()
    }

    /// A program's words and translation written out where `dump` asks for them: each translation of it in files of its
    /// own (`-1`, `-2`, ...: a pixel program is translated again for other pixel facts, named at the text's top).
    fn dump(&self, address: u64, stage: &str, insts: &[rdna::Inst], spirv: &[u32], facts: Option<&crate::draws::PixelFacts>) {
        let (list, Some(dir)) = (&self.dump.0, &self.dump.1) else { return };
        if !list.contains(&address) {
            return;
        }
        static MADE: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let n = MADE.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        let mut text = facts.map(|f| format!("; {f:?}\n")).unwrap_or_default();
        text.extend(insts.iter().map(|i| rdna::disasm(i) + "\n"));
        let _ = std::fs::write(dir.join(format!("program-{address:x}-{stage}-{n}.txt")), text);
        let bytes: Vec<u8> = spirv.iter().flat_map(|w| w.to_le_bytes()).collect();
        let _ = std::fs::write(dir.join(format!("program-{address:x}-{stage}-{n}.spv")), bytes);
    }

    /// The compute program at `address` with its group's threads and COMPUTE_PGM_RSRC2; `readable`
    /// dwords from there on may be read (`read`: the game's memory, false where it can't), its first
    /// words always, the rest only to make it.
    pub fn compute(&self, address: u64, threads: [u32; 3], rsrc2: u32, readable: usize, read: &dyn Fn(u64, &mut [u32]) -> bool) -> Arc<Program> {
        let mut first = [0u32; KEY_WORDS];
        let n = readable.min(KEY_WORDS);
        if !read(address, &mut first[..n]) {
            return Arc::new(Program { pipeline: None, sgpr_dwords: 0, code_at: 0, header_at: 0, error: Some(format!("its words at {address:#x} could not be read")), times: (0, 0), res: Vec::new() });
        }
        let key = Key { address, first, rsrc2, threads };
        if let Some(p) = self.compute.lock().get(&key) {
            return p.clone();
        }
        // (Read in pieces, so that a program ending before an unreadable page is read whole.)
        let mut code = vec![0u32; readable];
        let mut got = 0;
        while got < readable {
            let k = (readable - got).min(4096);
            if !read(address + 4 * got as u64, &mut code[got..got + k]) {
                break;
            }
            got += k;
        }
        code.truncate(got);
        let p = Arc::new(self.make_compute(address, &code, threads, rsrc2));
        use std::sync::atomic::Ordering::Relaxed;
        self.counts[if p.pipeline.is_some() { 0 } else { 1 }].fetch_add(1, Relaxed);
        self.counts[2].fetch_add(p.times.0, Relaxed);
        self.counts[3].fetch_add(p.times.1, Relaxed);
        self.counts[4].fetch_max(p.times.1, Relaxed);
        self.compute.lock().insert(key, p.clone());
        p
    }

    fn make_compute(&self, address: u64, code: &[u32], threads: [u32; 3], rsrc2: u32) -> Program {
        let t0 = std::time::Instant::now();
        let failed = |e: String| Program { pipeline: None, sgpr_dwords: 0, code_at: 0, header_at: 0, error: Some(e), times: (t0.elapsed().as_micros() as u64, 0), res: Vec::new() };
        let insts = match rdna::decode_program(code) {
            Ok(i) => i,
            Err(e) => return failed(format!("decoding: {}", e.0)),
        };
        let user = ((rsrc2 >> 1) & 0x1F).min(16) as u16;
        let plan = rdna::analysis::analyze(&insts, user, 0);
        let mut spec = plain_spec(Stage::Compute);
        spec.user_sgprs = user;
        spec.code_base = address;
        spec.wave64 = wave64(&insts);
        spec.cs_local_size = threads;
        spec.cs_rsrc2 = rsrc2;
        spec.resources = resources_for(&insts, &plan);
        // (The wave as one subgroup where the device runs 32 lanes, as the checks translated them.)
        let lanes = self.gpu.caps.lanes;
        spec.wave_sg = (lanes.0..=lanes.1).contains(&32);
        let (out, _layout) = match rdna::translate::native::translate_native(&insts, &plan, &spec) {
            Ok(x) => x,
            Err(e) => return failed(format!("translating: {e}")),
        };
        self.dump(address, "cs", &insts, &out.spirv, None);
        let t1 = std::time::Instant::now();
        let made = self.gpu.module(&out.spirv).and_then(|m| self.gpu.compute(&m, if spec.wave_sg { 32 } else { 0 }));
        let times = ((t1 - t0).as_micros() as u64, t1.elapsed().as_micros() as u64);
        let (sgpr_dwords, code_at, header_at) = (rdna::translate::sgpr_data_dwords(&plan), rdna::translate::code_base_offset(&plan), rdna::translate::addr_info_offset(&plan));
        let res = plan.resources.clone();
        match made {
            Ok(p) => Program { pipeline: Some(p), sgpr_dwords, code_at, header_at, error: None, times, res },
            Err(e) => Program { pipeline: None, sgpr_dwords, code_at, header_at, error: Some(format!("making its pipeline: {e}")), times, res },
        }
    }

    /// A graphics stage's program at `st` (the vertex stage when `pixel` is None, else the pixel
    /// stage with those facts), read as `compute` reads programs. `start`: the user SGPR a vertex
    /// program takes its draw's start instance in (from Vulkan's base instance here).
    pub fn shader(&self, st: &crate::draws::Stage, pixel: Option<&crate::draws::PixelFacts>, start: Option<u32>, readable: usize, read: &dyn Fn(u64, &mut [u32]) -> bool) -> Arc<Shader> {
        let mut first = [0u32; KEY_WORDS];
        let n = readable.min(KEY_WORDS);
        let failed = |e: String| Arc::new(Shader { module: None, sgpr_dwords: 0, code_at: 0, header_at: 0, error: Some(e), times: (0, 0), param_mask: 0, mrt_mask: 0, in_mask: 0, writes: false, id: 0, res: Vec::new() });
        if !read(st.address, &mut first[..n]) {
            return failed(format!("its words at {:#x} could not be read", st.address));
        }
        let key = ShaderKey { address: st.address, first, rsrc2: st.rsrc2, pixel: pixel.cloned(), start };
        if let Some(p) = self.shaders.lock().get(&key) {
            return p.clone();
        }
        let mut code = vec![0u32; readable];
        let mut got = 0;
        while got < readable {
            let k = (readable - got).min(4096);
            if !read(st.address + 4 * got as u64, &mut code[got..got + k]) {
                break;
            }
            got += k;
        }
        code.truncate(got);
        let sh = Arc::new(self.make_shader(st, pixel, start, &code));
        use std::sync::atomic::Ordering::Relaxed;
        self.counts[if sh.module.is_some() { 0 } else { 1 }].fetch_add(1, Relaxed);
        self.counts[2].fetch_add(sh.times.0, Relaxed);
        self.counts[3].fetch_add(sh.times.1, Relaxed);
        self.shaders.lock().insert(key, sh.clone());
        sh
    }

    fn make_shader(&self, st: &crate::draws::Stage, pixel: Option<&crate::draws::PixelFacts>, start: Option<u32>, code: &[u32]) -> Shader {
        let t0 = std::time::Instant::now();
        let id = self.next_id.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let failed = |e: String| Shader { module: None, sgpr_dwords: 0, code_at: 0, header_at: 0, error: Some(e), times: (t0.elapsed().as_micros() as u64, 0), param_mask: 0, mrt_mask: 0, in_mask: 0, writes: false, id, res: Vec::new() };
        let insts = match rdna::decode_program(code) {
            Ok(i) => i,
            Err(e) => return failed(format!("decoding: {}", e.0)),
        };
        let user = st.user_sgprs();
        let user_base = if pixel.is_some() { 0 } else { 8 };
        let plan = rdna::analysis::analyze(&insts, user, user_base);
        let mut spec = plain_spec(if pixel.is_some() { Stage::Fragment } else { Stage::Vertex });
        spec.user_sgprs = user;
        spec.user_base = user_base;
        spec.code_base = st.address;
        spec.wave64 = wave64(&insts);
        spec.resources = resources_for(&insts, &plan);
        spec.barycentric = self.gpu.caps.barycentric;
        spec.base_instance_sgpr = start.filter(|_| pixel.is_none()).map(|s| user_base + s as u16);
        if let Some(f) = pixel {
            spec.wave64 = f.wave64;
            spec.ps_input_addr = f.input_addr;
            spec.ps_inputs = f.inputs.clone();
            spec.mrt = f.mrt;
            spec.early_tests = f.early_tests;
            spec.early_ok = f.early_ok;
        }
        let (out, _layout) = match rdna::translate::native::translate_native(&insts, &plan, &spec) {
            Ok(x) => x,
            Err(e) => return failed(format!("translating: {e}")),
        };
        self.dump(st.address, if pixel.is_some() { "ps" } else { "vs" }, &insts, &out.spirv, pixel);
        let t1 = std::time::Instant::now();
        let module = self.gpu.module(&out.spirv);
        let times = ((t1 - t0).as_micros() as u64, t1.elapsed().as_micros() as u64);
        let (sgpr_dwords, code_at, header_at) = (rdna::translate::sgpr_data_dwords(&plan), rdna::translate::code_base_offset(&plan), rdna::translate::addr_info_offset(&plan));
        match module {
            Ok(m) => Shader { module: Some(m), sgpr_dwords, code_at, header_at, error: None, times, param_mask: out.param_mask, mrt_mask: out.mrt_mask, in_mask: out.in_mask, writes: plan.resources.iter().any(|r| r.written), id, res: plan.resources.clone() },
            Err(e) => Shader { module: None, sgpr_dwords, code_at, header_at, error: Some(format!("its module: {e}")), times, param_mask: 0, mrt_mask: 0, in_mask: 0, writes: false, id, res: Vec::new() },
        }
    }

    /// The graphics pipeline of `vs` and `ps` with the fixed state `key` (made the first time; None:
    /// the device refused it, said once).
    pub fn pipeline(&self, key: &GfxKey, vs: &Shader, ps: Option<&Shader>) -> Result<Arc<Pipeline>, String> {
        if let Some(p) = self.pipelines.lock().get(key) {
            return p.clone().ok_or_else(|| "refused before".to_string());
        }
        let topology = match key.topology {
            0 => gpu::Topology::Points,
            1 => gpu::Topology::Lines,
            2 => gpu::Topology::LineStrip,
            4 => gpu::Topology::TriangleStrip,
            5 => gpu::Topology::TriangleFan,
            _ => gpu::Topology::Triangles,
        };
        let blend = key.blend.map(|b| gpu::Blend { enable: b.enable, color: b.color, alpha: b.alpha, mask: b.mask });
        let gs = match key.rect {
            Some((params, out)) => {
                let m = self.rect_stages.lock().get(&(params, out)).cloned();
                match m {
                    Some(m) => Some(m),
                    None => {
                        let words = rdna::translate::gs::rect_list_gs(params, out);
                        if let (false, Some(dir)) = (self.dump.0.is_empty(), &self.dump.1) {
                            let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
                            let _ = std::fs::write(dir.join(format!("rect-gs-{params:x}-{out:x}.spv")), bytes);
                        }
                        let m = Arc::new(self.gpu.module(&words)?);
                        self.rect_stages.lock().insert((params, out), m.clone());
                        Some(m)
                    }
                }
            }
            None => None,
        };
        let d = gpu::PipelineDesc {
            vertex: vs.module.as_ref(),
            geometry: gs.as_deref(),
            pixel: ps.and_then(|p| p.module.as_ref()),
            topology,
            blend,
            colors: key.colors.map(gpu::Format),
            depth: gpu::Format(key.depth),
            samples: 1,
            wireframe: false,
            clamp_depth: key.clamp,
            alpha_to_coverage: false,
            undrawn: false,
        };
        let t = std::time::Instant::now();
        let r = self.gpu.graphics(&d).map(Arc::new);
        self.counts[3].fetch_add(t.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
        self.counts[4].fetch_max(t.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
        self.pipelines.lock().insert(*key, r.as_ref().ok().cloned());
        r
    }

    pub fn line(&self) -> String {
        use std::sync::atomic::Ordering::Relaxed;
        let c = |i: usize| self.counts[i].load(Relaxed);
        format!("{} compute programs made, {} failed ({:.1} s translating, {:.1} s making pipelines, the longest {:.1} s)", c(0), c(1), c(2) as f64 / 1e6, c(3) as f64 / 1e6, c(4) as f64 / 1e6)
    }
}

/// Whether a program runs 64 lanes a wave: no instruction of it saves or writes EXEC's 32-bit form
/// (as the released renderer and the checks decide it).
fn wave64(insts: &[rdna::Inst]) -> bool {
    !insts.iter().any(|i| i.name().is_some_and(|n| n.ends_with("_saveexec_b32") || n.ends_with("_wrexec_b32")))
}

/// The dimension a program's instructions use on image resource `r`.
fn image_dim(insts: &[rdna::Inst], plan: &Plan, r: usize) -> ImageDim {
    for i in insts {
        if i.enc != rdna::Enc::Mimg {
            continue;
        }
        if plan.inst_res.get(&i.pc).is_some_and(|&(ri, _)| ri == r) {
            return match i.mimg_dim() {
                0 => ImageDim::D1,
                1 => ImageDim::D2,
                2 => ImageDim::D3,
                3 => ImageDim::Cube,
                4 => ImageDim::D1Array,
                5 => ImageDim::D2Array,
                6 => ImageDim::D2Msaa,
                7 => ImageDim::D2MsaaArray,
                _ => ImageDim::D2,
            };
        }
    }
    ImageDim::D2
}

/// The resources' specs (taken over from the released renderer's `native::compile::resources_for`):
/// typed buffers with run-time formats, images by their instructions' dimension (3D and cube reads
/// of images never written: 3D-or-2D and cube-or-2D), float class, colour views.
fn resources_for(insts: &[rdna::Inst], plan: &Plan) -> Vec<ResSpec> {
    plan.resources
        .iter()
        .enumerate()
        .map(|(i, r)| match r.kind {
            ResKind::Buffer => ResSpec::Buffer { format: if r.formatted { FORMAT_RT } else { 0 }, dst_sel: 0 },
            ResKind::Global => ResSpec::Global,
            ResKind::Sampler => ResSpec::Sampler,
            ResKind::Image | ResKind::ImageTable => {
                let dim = image_dim(insts, plan, i);
                let dim = if dim == ImageDim::D3 && r.kind == ResKind::Image && !r.written { ImageDim::D3OrD2 } else { dim };
                let dim = if dim == ImageDim::Cube && r.kind == ResKind::Image && !r.written { ImageDim::CubeOr2D } else { dim };
                ResSpec::Image { dim, class: NumClass::Float, depth: false }
            }
        })
        .collect()
}

/// A stage's spec in the full-native binding before any program's facts (the released renderer's
/// `native_spec_plain`, then `Spec::numbers_form`, with the lean loads and grouped scalar loads the
/// checks translated with).
pub fn plain_spec(stage: Stage) -> Spec {
    let mut s = Spec {
        stage,
        user_sgprs: 0,
        user_base: 0,
        code_base: 0,
        wave64: true,
        ps_input_addr: 0,
        ps_inputs: Vec::new(),
        barycentric: true,
        bary_gs: false,
        mrt: [MrtSpec::default(); 8],
        cs_local_size: [1, 1, 1],
        cs_rsrc2: 0,
        resources: Vec::new(),
        binding_base: 0,
        probe: None,
        dump: None,
        force_dispatcher: false,
        dispatcher_for_loops: false,
        dom_nest: false,
        reg_vars: true,
        lane_guards: true,
        mip_views: true,
        lod_stats: true,
        lod_lean: false,
        early_tests: false,
        early_ok: false,
        per_lane: false,
        lane_votes: false,
        lockstep_off: false,
        sg_waves: false,
        wave_sg: false,
        sg_appends: false,
        known_active: true,
        smem_wide: false,
        lean_loads: true,
        exec_counts: false,
        smem_groups: true,
        hw_bounds: false,
        base_instance_sgpr: None,
        sgpr_pc: None,
        addresses: true,
        batched: false,
        write_marks: false,
        marks_untouched: false,
        touch_test: false,
        mark_twice: false,
        touch_twice: false,
        part_twice: false,
        dep_loads: false,
        marks_part: false,
        marks_held: false,
        marks_call: false,
        sgpr_ubo: 0,
        gpu_loads: 0,
        gpu_res: 0,
        pt_linear: false,
        outlier: None,
        dyn_classes: false,
        dyn_sampled: false,
        smem_unchecked: false,
        numbers: false,
    };
    s.numbers_form();
    s
}
