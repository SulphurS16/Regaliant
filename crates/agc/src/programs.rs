//! The game's programs as native ones (docs/native/PLAN.md section 3, "Programs"): translated by
//! `rdna` in the full-native binding (`Spec::numbers`: textures and samplers by the numbers in their
//! descriptors, buffers through the page table, the command's SGPR data by its address in the push
//! constants) and made into the `gpu` layer's pipelines, kept by the program's address and first
//! words. (First form: translated and compiled the first time a command needs them; the plan's form
//! translates them ahead, from the game's files.)

use gpu::{Gpu, Pipeline};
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
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Key {
    address: u64,
    first: [u32; KEY_WORDS],
    rsrc2: u32,
    threads: [u32; 3],
}

pub struct Programs {
    gpu: &'static Gpu,
    compute: Mutex<HashMap<Key, Arc<Program>>>,
    /// Programs made, failed.
    pub counts: [std::sync::atomic::AtomicU64; 2],
}

impl Programs {
    pub fn new(gpu: &'static Gpu) -> Programs {
        Programs { gpu, compute: Mutex::new(HashMap::new()), counts: Default::default() }
    }

    /// The compute program at `address` with its group's threads and COMPUTE_PGM_RSRC2; `readable`
    /// dwords from there on may be read (`read`: the game's memory, false where it can't), its first
    /// words always, the rest only to make it.
    pub fn compute(&self, address: u64, threads: [u32; 3], rsrc2: u32, readable: usize, read: &dyn Fn(u64, &mut [u32]) -> bool) -> Arc<Program> {
        let mut first = [0u32; KEY_WORDS];
        let n = readable.min(KEY_WORDS);
        if !read(address, &mut first[..n]) {
            return Arc::new(Program { pipeline: None, sgpr_dwords: 0, code_at: 0, header_at: 0, error: Some(format!("its words at {address:#x} could not be read")), times: (0, 0) });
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
        self.counts[if p.pipeline.is_some() { 0 } else { 1 }].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.compute.lock().insert(key, p.clone());
        p
    }

    fn make_compute(&self, address: u64, code: &[u32], threads: [u32; 3], rsrc2: u32) -> Program {
        let t0 = std::time::Instant::now();
        let failed = |e: String| Program { pipeline: None, sgpr_dwords: 0, code_at: 0, header_at: 0, error: Some(e), times: (t0.elapsed().as_micros() as u64, 0) };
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
        let t1 = std::time::Instant::now();
        let made = self.gpu.module(&out.spirv).and_then(|m| self.gpu.compute(&m, if spec.wave_sg { 32 } else { 0 }));
        let times = ((t1 - t0).as_micros() as u64, t1.elapsed().as_micros() as u64);
        let (sgpr_dwords, code_at, header_at) = (rdna::translate::sgpr_data_dwords(&plan), rdna::translate::code_base_offset(&plan), rdna::translate::addr_info_offset(&plan));
        match made {
            Ok(p) => Program { pipeline: Some(p), sgpr_dwords, code_at, header_at, error: None, times },
            Err(e) => Program { pipeline: None, sgpr_dwords, code_at, header_at, error: Some(format!("making its pipeline: {e}")), times },
        }
    }

    pub fn line(&self) -> String {
        use std::sync::atomic::Ordering::Relaxed;
        format!("{} compute programs made, {} failed", self.counts[0].load(Relaxed), self.counts[1].load(Relaxed))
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
        lod_stats: false,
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
