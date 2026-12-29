//! Programs and pipelines.

use super::resources::{compare, vk_format};
use super::{Garbage, Gpu, err};
use crate::{Blend, Format, FormatClass, PipelineDesc, Topology};
use ash::vk;
use std::sync::Arc;

pub struct Module {
    gpu: &'static Gpu,
    pub(crate) raw: vk::ShaderModule,
    /// Which of the pipeline caches keeps what is made of it (a hash of its words: the same in every run).
    pub(crate) shard: usize,
    /// That hash.
    pub(crate) hash: u64,
}

impl Drop for Module {
    fn drop(&mut self) {
        // SAFETY: pipelines don't need their modules once made.
        unsafe { self.gpu.dev.destroy_shader_module(self.raw, None) };
    }
}

pub struct Pipeline {
    gpu: &'static Gpu,
    pub(crate) raw: vk::Pipeline,
    pub(crate) compute: bool,
    /// What it was joined from: the interface has that live as long.
    parts: Vec<Arc<Part>>,
    name: Option<Vec<u8>>,
    /// The compiled programs it shares with others: the driver has them once, as long as one is there.
    _shared: Vec<Arc<super::binary::Held>>,
}

impl Drop for Pipeline {
    fn drop(&mut self) {
        self.gpu.retire(Garbage::Pipeline(self.raw, std::mem::take(&mut self.parts)));
    }
}

impl Pipeline {
    /// What its compiled form is kept by on this device (`Gpu::compute_known`, `graphics_known`). None: it isn't kept.
    pub fn name(&self) -> Option<&[u8]> {
        self.name.as_deref()
    }

    /// What the driver says of its programs (`GPU_STATS=1`): each program's figures by name.
    pub fn stats(&self) -> String {
        let Some(d) = &self.gpu.stats else { return String::new() };
        let mut out = Vec::new();
        // SAFETY: a pipeline made with its statistics kept.
        unsafe {
            for (i, x) in d.get_pipeline_executable_properties(&vk::PipelineInfoKHR::default().pipeline(self.raw)).unwrap_or_default().iter().enumerate() {
                let name = x.name_as_c_str().map(|c| c.to_string_lossy().into_owned()).unwrap_or_default();
                let l = d.get_pipeline_executable_statistics(&vk::PipelineExecutableInfoKHR::default().pipeline(self.raw).executable_index(i as u32)).unwrap_or_default();
                let l: Vec<String> = l.iter().map(|s| format!("{} {}", s.name_as_c_str().map(|c| c.to_string_lossy().into_owned()).unwrap_or_default(), if s.format == vk::PipelineExecutableStatisticFormatKHR::FLOAT64 { s.value.f64.to_string() } else { s.value.u64.to_string() })).collect();
                out.push(format!("{name}: {}", l.join(", ")));
            }
        }
        out.join("; ")
    }

    /// What the driver made of it as it tells it (`GPU_STATS=code`: AMD's its programs' instructions): each representation's name and text.
    pub fn code(&self) -> Vec<(String, String)> {
        let Some(d) = &self.gpu.stats else { return Vec::new() };
        let mut out = Vec::new();
        // SAFETY: a pipeline made with its representations kept; each is asked for its size, then for so many bytes.
        unsafe {
            for (i, x) in d.get_pipeline_executable_properties(&vk::PipelineInfoKHR::default().pipeline(self.raw)).unwrap_or_default().iter().enumerate() {
                let name = x.name_as_c_str().map(|c| c.to_string_lossy().into_owned()).unwrap_or_default();
                let of = vk::PipelineExecutableInfoKHR::default().pipeline(self.raw).executable_index(i as u32);
                let mut l = d.get_pipeline_executable_internal_representations(&of).unwrap_or_default();
                let mut data: Vec<Vec<u8>> = l.iter().map(|r| vec![0u8; r.data_size]).collect();
                l.iter_mut().zip(&mut data).for_each(|(r, b)| r.p_data = b.as_mut_ptr() as *mut _);
                let mut n = l.len() as u32;
                let _ = (d.fp().get_pipeline_executable_internal_representations_khr)(d.device(), &of, &mut n, l.as_mut_ptr());
                out.extend(l.iter().zip(data).map(|(r, b)| (format!("{name}: {}", r.name_as_c_str().map(|c| c.to_string_lossy().into_owned()).unwrap_or_default()), String::from_utf8_lossy(&b).trim_end_matches('\0').to_string())));
            }
        }
        out
    }
}

/// A part of pipelines, made before what it is joined with is known (`Caps::parts`).
pub struct Part {
    gpu: &'static Gpu,
    raw: vk::Pipeline,
}

impl Drop for Part {
    fn drop(&mut self) {
        // SAFETY: pipelines joined from it hold it; none is ever recorded itself.
        unsafe { self.gpu.dev.destroy_pipeline(self.raw, None) };
    }
}

type Lib = vk::GraphicsPipelineLibraryFlagsEXT;

fn factor(f: u8) -> vk::BlendFactor {
    use vk::BlendFactor as F;
    match f {
        1 => F::ZERO,
        2 => F::ONE,
        3 => F::SRC_COLOR,
        4 => F::ONE_MINUS_SRC_COLOR,
        5 => F::SRC_ALPHA,
        6 => F::ONE_MINUS_SRC_ALPHA,
        7 => F::DST_ALPHA,
        8 => F::ONE_MINUS_DST_ALPHA,
        9 => F::DST_COLOR,
        10 => F::ONE_MINUS_DST_COLOR,
        11 => F::SRC_ALPHA_SATURATE,
        14 => F::CONSTANT_COLOR,
        15 => F::ONE_MINUS_CONSTANT_COLOR,
        16 => F::SRC1_COLOR,
        17 => F::ONE_MINUS_SRC1_COLOR,
        18 => F::SRC1_ALPHA,
        19 => F::ONE_MINUS_SRC1_ALPHA,
        // (Beyond Direct3D 11's: the console's constant alpha and its complement, its 19 and 20.)
        20 => F::CONSTANT_ALPHA,
        21 => F::ONE_MINUS_CONSTANT_ALPHA,
        _ => F::ONE,
    }
}

pub(crate) fn topology(t: Topology) -> vk::PrimitiveTopology {
    match t {
        Topology::Points => vk::PrimitiveTopology::POINT_LIST,
        Topology::Lines => vk::PrimitiveTopology::LINE_LIST,
        Topology::LineStrip => vk::PrimitiveTopology::LINE_STRIP,
        Topology::Triangles => vk::PrimitiveTopology::TRIANGLE_LIST,
        Topology::TriangleStrip => vk::PrimitiveTopology::TRIANGLE_STRIP,
        Topology::TriangleFan => vk::PrimitiveTopology::TRIANGLE_FAN,
    }
}

fn operation(o: u8) -> vk::BlendOp {
    match o {
        2 => vk::BlendOp::SUBTRACT,
        3 => vk::BlendOp::REVERSE_SUBTRACT,
        4 => vk::BlendOp::MIN,
        5 => vk::BlendOp::MAX,
        _ => vk::BlendOp::ADD,
    }
}

fn blend(b: &Blend) -> vk::PipelineColorBlendAttachmentState {
    vk::PipelineColorBlendAttachmentState {
        blend_enable: b.enable as u32,
        src_color_blend_factor: factor(b.color[0]),
        dst_color_blend_factor: factor(b.color[1]),
        color_blend_op: operation(b.color[2]),
        src_alpha_blend_factor: factor(b.alpha[0]),
        dst_alpha_blend_factor: factor(b.alpha[1]),
        alpha_blend_op: operation(b.alpha[2]),
        color_write_mask: vk::ColorComponentFlags::from_raw(b.mask as u32 & 15),
    }
}

/// Graphics pipelines and parts made quickly (found in a cache) and slowly (compiled), and their microseconds.
pub static MADE: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];
/// The same by kind (whole, vertex input, before the rasterizer, pixel program, targets and blending), found and compiled each.
pub static KINDS: [std::sync::atomic::AtomicU64; 10] = [const { std::sync::atomic::AtomicU64::new(0) }; 10];

impl Gpu {
    pub fn module(&'static self, spirv: &[u32]) -> Result<Module, String> {
        // `GPU_COLD=1`: as on a first start. No cache, the driver's own included, knows these words (the third one says which
        // tool made them, nothing else).
        static COLD: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
        let cold = COLD.get_or_init(|| std::env::var("GPU_COLD").is_ok_and(|v| v == "1").then(|| std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(1, |d| d.as_secs() as u32)));
        let mut marked = Vec::new();
        let spirv = match cold {
            Some(n) if spirv.len() > 5 => {
                marked.extend_from_slice(spirv);
                marked[2] = *n;
                &marked[..]
            }
            _ => spirv,
        };
        // SAFETY: the words come from this port's own translators, checked by the validator in development.
        let raw = err("program", unsafe { self.dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(spirv), None) })?;
        let hash = spirv.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, w| (h ^ *w as u64).wrapping_mul(0x100_0000_01b3));
        Ok(Module { gpu: self, raw, shard: hash as usize % super::CACHES, hash })
    }

    /// `lanes`: how many have to run together (0: whatever the device likes).
    pub fn compute(&'static self, m: &Module, lanes: u32) -> Result<Pipeline, String> {
        self.compute_of(m.raw, m.shard, m.hash ^ lanes as u64, lanes, None)
    }
    /// The pipeline of that name (`Pipeline::name`) out of its kept form, without its program. None: it isn't kept (any more).
    pub fn compute_known(&'static self, name: &[u8], lanes: u32) -> Option<Pipeline> {
        // (Statistics are asked for with a flag that belongs to the name.)
        self.binaries.as_ref().filter(|_| self.stats.is_none())?;
        self.compute_of(vk::ShaderModule::null(), 0, 0, lanes, Some((name, true))).ok()
    }

    fn compute_of(&'static self, module: vk::ShaderModule, shard: usize, key: u64, lanes: u32, known: Option<(&[u8], bool)>) -> Result<Pipeline, String> {
        let mut size = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default().required_subgroup_size(lanes);
        let mut stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
        if lanes != 0 && self.caps.lanes.0 != self.caps.lanes.1 && (self.caps.lanes.0..=self.caps.lanes.1).contains(&lanes) {
            stage = stage.push_next(&mut size);
        }
        let mut info = vk::ComputePipelineCreateInfo::default().stage(stage).layout(self.layout);
        let at: *mut vk::ComputePipelineCreateInfo = &mut info;
        // SAFETY: the create info above.
        let next = unsafe { &raw mut (*at).p_next };
        let mut run = move |extra: u64, cache: vk::PipelineCache| {
            // SAFETY: the create info above, alive through the call.
            let mut i = unsafe { *at };
            if self.stats.is_some() {
                i.flags |= vk::PipelineCreateFlags::CAPTURE_STATISTICS_KHR | if self.tells_code { vk::PipelineCreateFlags::CAPTURE_INTERNAL_REPRESENTATIONS_KHR } else { vk::PipelineCreateFlags::empty() };
            }
            let mut f2 = vk::PipelineCreateFlags2CreateInfoKHR::default().flags(vk::PipelineCreateFlags2KHR::from_raw(i.flags.as_raw() as u64 | extra));
            if extra != 0 {
                f2.p_next = i.p_next;
                i.p_next = &f2 as *const _ as *const std::ffi::c_void;
            }
            // SAFETY: plain object creation.
            self.compiled(key, || unsafe { self.dev.create_compute_pipelines(cache, &[i], None) }.map(|p| p[0]).map_err(|e| e.1))
        };
        // SAFETY: as above.
        let (raw, name, _shared) = unsafe { self.kept_or_made(at as *const std::ffi::c_void, next, known, (key, shard), &mut run) }.map_err(|e| format!("compute pipeline: {}", why(e)))?;
        Ok(Pipeline { gpu: self, raw, compute: true, parts: vec![], name, _shared })
    }

    /// `f` asks the driver to compile the pipeline of that key; 0: only to take what was kept of one.
    fn compiled(&self, key: u64, f: impl FnOnce() -> Result<vk::Pipeline, vk::Result>) -> Result<vk::Pipeline, vk::Result> {
        if key == 0 {
            return f();
        }
        self.guard.run(key, f).map_err(|b| match b {
            crate::guard::Broken::Refused(e) => e,
            crate::guard::Broken::Crashed => CRASHED,
        })
    }
    /// The program ends as it should: what is being compiled now is no sign of a crash.
    pub fn ended(&self) {
        self.guard.ended();
    }

    /// A pipeline by its name (and whether a refused one is forgotten), or made and kept: with its name. `of`: what it is made of in one number, and which of the caches it goes into where nothing is kept.
    ///
    /// # Safety
    /// As `Binaries::made`.
    unsafe fn kept_or_made(&self, info: *const std::ffi::c_void, next: *mut *const std::ffi::c_void, known: Option<(&[u8], bool)>, of: (u64, usize), run: &mut dyn FnMut(u64, vk::PipelineCache) -> Result<vk::Pipeline, vk::Result>) -> Result<super::binary::Kept, vk::Result> {
        let none = vk::PipelineCache::null();
        match (&self.binaries, &self.apart, known) {
            // SAFETY: the caller's promise.
            (Some(b), _, Some((k, last))) => unsafe { b.known(k, next, &mut |x| run(x, none), last) }.map(|(p, held)| (p, Some(k.to_vec()), held)).map_err(|_| vk::Result::PIPELINE_COMPILE_REQUIRED),
            // SAFETY: the caller's promise.
            (Some(b), _, None) => unsafe { b.made(info, next, &mut |x| run(x, none)) },
            // (By its name alone none can be made there.)
            (None, _, Some(_)) => Err(vk::Result::PIPELINE_COMPILE_REQUIRED),
            (None, Some(a), None) => a.made(of.0, &mut |c| run(0, c)).map(|(p, name)| (p, name, Vec::new())),
            (None, None, None) => run(0, self.caches[of.1]).map(|p| (p, None, Vec::new())),
        }
    }

    /// A whole pipeline, made in one piece.
    pub fn graphics(&'static self, d: &PipelineDesc) -> Result<Pipeline, String> {
        let (raw, name, _shared) = self.make(d, None, None)?;
        Ok(Pipeline { gpu: self, raw, compute: false, parts: vec![], name, _shared })
    }
    /// The pipeline of that name with this state, out of its kept form: `d` names no programs, `stages` which it has (vertex, geometry, pixel). `last`: the driver won't be
    /// asked again if it refuses, and what is compiled then is kept in its place.
    pub fn graphics_known(&'static self, name: &[u8], d: &PipelineDesc, stages: [bool; 3], last: bool) -> Result<Pipeline, super::binary::Unkept> {
        use super::binary::Unkept;
        let b = self.binaries.as_ref().filter(|_| self.stats.is_none()).ok_or(Unkept::Nothing)?;
        if !b.keeps(name) {
            return Err(Unkept::Nothing);
        }
        let (raw, name, _shared) = self.make(d, None, Some((name, stages, last))).map_err(|_| Unkept::Refused)?;
        Ok(Pipeline { gpu: self, raw, compute: false, parts: vec![], name, _shared })
    }
    /// Whether a pipeline of that name is kept.
    pub fn keeps(&self, name: &[u8]) -> bool {
        self.stats.is_none() && (self.binaries.as_ref().is_some_and(|b| b.keeps(name)) || self.apart.as_ref().is_some_and(|b| b.keeps(name)))
    }
    /// How many compiled programs that pipelines share the driver has now.
    pub fn shared_programs(&self) -> usize {
        self.binaries.as_ref().map_or(0, |b| b.shared())
    }
    /// How many kept pipelines the driver refused for good.
    pub fn refused(&self) -> u32 {
        self.binaries.as_ref().map_or(0, |b| b.given_up())
    }

    /// The topology, made ready for pipelines to be joined from parts (programs fetch their vertices themselves).
    pub fn part_input(&'static self, d: &PipelineDesc) -> Result<Part, String> {
        Ok(Part { gpu: self, raw: self.make(d, Some(Lib::VERTEX_INPUT_INTERFACE), None)?.0 })
    }
    /// The programs before the rasterizer, with the size of patches, wireframe and the clamping of depth.
    pub fn part_front(&'static self, d: &PipelineDesc) -> Result<Part, String> {
        Ok(Part { gpu: self, raw: self.make(d, Some(Lib::PRE_RASTERIZATION_SHADERS), None)?.0 })
    }
    /// The pixel program (or that there is none).
    pub fn part_pixel(&'static self, d: &PipelineDesc) -> Result<Part, String> {
        Ok(Part { gpu: self, raw: self.make(d, Some(Lib::FRAGMENT_SHADER), None)?.0 })
    }
    /// The targets' formats, samples and blending.
    pub fn part_output(&'static self, d: &PipelineDesc) -> Result<Part, String> {
        Ok(Part { gpu: self, raw: self.make(d, Some(Lib::FRAGMENT_OUTPUT_INTERFACE), None)?.0 })
    }
    /// One pipeline of the four kinds of part, there at once. (Not kept in the cache for the next run: joining again costs
    /// microseconds, and with every pipeline joined the cache grew to gigabytes.)
    pub fn join(&'static self, parts: [Arc<Part>; 4]) -> Result<Pipeline, String> {
        let raw = parts.each_ref().map(|p| p.raw);
        let mut l = vk::PipelineLibraryCreateInfoKHR::default().libraries(&raw);
        let info = [vk::GraphicsPipelineCreateInfo::default().layout(self.layout).push_next(&mut l)];
        // SAFETY: plain object creation.
        let p = unsafe { self.dev.create_graphics_pipelines(vk::PipelineCache::null(), &info, None) }.map_err(|e| format!("joined pipeline: {}", e.1))?;
        Ok(Pipeline { gpu: self, raw: p[0], compute: false, parts: parts.into(), name: None, _shared: Vec::new() })
    }

    /// `part`: which part alone, None for a whole pipeline. What doesn't belong to a part is ignored by the interface's rules.
    /// `known`: by its name, which stages it has, and whether it is forgotten when refused.
    fn make(&self, d: &PipelineDesc, part: Option<Lib>, known: Option<(&[u8], [bool; 3], bool)>) -> Result<super::binary::Kept, String> {
        let has = |l: Lib| part.is_none_or(|p| p == l);
        let mut stages = Vec::new();
        for (k, (m, s, of)) in [
            (d.vertex, vk::ShaderStageFlags::VERTEX, Lib::PRE_RASTERIZATION_SHADERS),
            (d.geometry, vk::ShaderStageFlags::GEOMETRY, Lib::PRE_RASTERIZATION_SHADERS),
            (d.pixel, vk::ShaderStageFlags::FRAGMENT, Lib::FRAGMENT_SHADER),
        ].into_iter().enumerate() {
            let raw = m.map(|m| m.raw).or(known.filter(|n| n.1[k]).map(|_| vk::ShaderModule::null()));
            if let (Some(raw), true) = (raw, has(of)) {
                stages.push(vk::PipelineShaderStageCreateInfo::default().stage(s).module(raw).name(c"main"));
            }
        }
        let vi = vk::PipelineVertexInputStateCreateInfo::default();
        let ia = vk::PipelineInputAssemblyStateCreateInfo::default().topology(topology(d.topology)).primitive_restart_enable(d.restart);
        let vp = vk::PipelineViewportStateCreateInfo::default();
        let rs = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(if d.wireframe && self.caps.wide_fill { vk::PolygonMode::LINE } else { vk::PolygonMode::FILL })
            .depth_clamp_enable(d.clamp_depth)
            .rasterizer_discard_enable(d.undrawn)
            .line_width(1.0);
        let ms = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::from_raw(d.samples.max(1) as u32)).alpha_to_coverage_enable(d.alpha_to_coverage);
        let ds = vk::PipelineDepthStencilStateCreateInfo::default().max_depth_bounds(1.0);
        let n = d.colors.iter().rposition(|f| *f != Format::NONE).map_or(0, |i| i + 1);
        let formats: Vec<_> = d.colors[..n].iter().map(|&f| vk_format(f)).collect();
        let blends: Vec<_> = (0..n).map(|i| if d.colors[i] == Format::NONE { Default::default() } else { blend(&d.blend[i]) }).collect();
        let cb = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blends);
        use vk::DynamicState as D;
        let dynamic = [
            D::VIEWPORT_WITH_COUNT,
            D::SCISSOR_WITH_COUNT,
            D::CULL_MODE,
            D::FRONT_FACE,
            D::PRIMITIVE_TOPOLOGY,
            D::DEPTH_TEST_ENABLE,
            D::DEPTH_WRITE_ENABLE,
            D::DEPTH_COMPARE_OP,
            D::STENCIL_TEST_ENABLE,
            D::STENCIL_OP,
            D::STENCIL_COMPARE_MASK,
            D::STENCIL_WRITE_MASK,
            D::STENCIL_REFERENCE,
            D::DEPTH_BIAS_ENABLE,
            D::DEPTH_BIAS,
            D::BLEND_CONSTANTS,
            D::DEPTH_CLAMP_ENABLE_EXT,
        ];
        // (The last one only where the device has it.)
        let dy = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic[..dynamic.len() - !self.caps.dynamic_clamp as usize]);
        let depth = vk_format(d.depth);
        let stencil = if d.depth.class() == FormatClass::DepthStencil { depth } else { vk::Format::UNDEFINED };
        let mut ri = vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&formats).depth_attachment_format(depth).stencil_attachment_format(stencil);
        let mut lib = vk::GraphicsPipelineLibraryCreateInfoEXT::default().flags(part.unwrap_or_default());
        let mut info = vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vi)
            .input_assembly_state(&ia)
            .viewport_state(&vp)
            .rasterization_state(&rs)
            .multisample_state(&ms)
            .depth_stencil_state(&ds)
            .color_blend_state(&cb)
            .dynamic_state(&dy)
            .layout(self.layout)
            .push_next(&mut ri);
        if part.is_some() {
            // (Joined without link-time optimization only: nothing more is kept for it.)
            info = info.flags(vk::PipelineCreateFlags::LIBRARY_KHR).push_next(&mut lib);
        }
        let at: *mut vk::GraphicsPipelineCreateInfo = &mut info;
        let shard = d.vertex.or(d.pixel).map_or(0, |m| m.shard);
        // (What it is made of, the same in every run. Those out of their kept form name no programs.)
        let key = if known.is_some() {
            0
        } else {
            use std::hash::{Hash, Hasher};
            let mut h = crate::guard::Fnv::default();
            ([d.vertex, d.geometry, d.pixel].map(|m| m.map_or(0, |m| m.hash)), d.topology, d.restart, d.blend, d.colors, d.depth).hash(&mut h);
            (d.samples, d.wireframe, d.clamp_depth, d.alpha_to_coverage, d.undrawn, part.map_or(0, |p| p.as_raw())).hash(&mut h);
            h.finish().max(1)
        };
        // SAFETY: the create info above.
        let next = unsafe { &raw mut (*at).p_next };
        let mut run = move |extra: u64, cache: vk::PipelineCache| {
            // SAFETY: the create info above, alive through the call.
            let mut i = unsafe { *at };
            if self.stats.is_some() {
                i.flags |= vk::PipelineCreateFlags::CAPTURE_STATISTICS_KHR | if self.tells_code { vk::PipelineCreateFlags::CAPTURE_INTERNAL_REPRESENTATIONS_KHR } else { vk::PipelineCreateFlags::empty() };
            }
            let mut f2 = vk::PipelineCreateFlags2CreateInfoKHR::default().flags(vk::PipelineCreateFlags2KHR::from_raw(i.flags.as_raw() as u64 | extra));
            if extra != 0 {
                f2.p_next = i.p_next;
                i.p_next = &f2 as *const _ as *const std::ffi::c_void;
            }
            // SAFETY: plain object creation.
            self.compiled(key, || unsafe { self.dev.create_graphics_pipelines(cache, &[i], None) }.map(|p| p[0]).map_err(|e| e.1))
        };
        let t = std::time::Instant::now();
        // SAFETY: as above.
        let p = unsafe { self.kept_or_made(at as *const std::ffi::c_void, next, known.map(|n| (n.0, n.2)), (key, shard), &mut run) };
        // (Under 5 ms the driver found it in a cache; over, it compiled.)
        let us = t.elapsed().as_micros() as u64;
        let k = if us < 5000 { 0 } else { 1 };
        MADE[k].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        MADE[2 + k].fetch_add(us, std::sync::atomic::Ordering::Relaxed);
        let kind = match part {
            None => 0,
            Some(l) if l == Lib::VERTEX_INPUT_INTERFACE => 1,
            Some(l) if l == Lib::PRE_RASTERIZATION_SHADERS => 2,
            Some(l) if l == Lib::FRAGMENT_SHADER => 3,
            Some(_) => 4,
        };
        KINDS[kind * 2 + k].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        p.map_err(|e| format!("{}: {}", if part.is_some() { "part of a pipeline" } else { "pipeline" }, why(e)))
    }
}

/// What stands for a crash of the driver among its own answers.
const CRASHED: vk::Result = vk::Result::ERROR_INVALID_SHADER_NV;
fn why(e: vk::Result) -> String {
    if e == CRASHED { "the driver crashes in it".into() } else { e.to_string() }
}

pub(crate) fn stencil_op(o: u8) -> vk::StencilOp {
    use vk::StencilOp as S;
    // Direct3D 11's order, less one.
    [S::KEEP, S::ZERO, S::REPLACE, S::INCREMENT_AND_CLAMP, S::DECREMENT_AND_CLAMP, S::INVERT, S::INCREMENT_AND_WRAP, S::DECREMENT_AND_WRAP][o as usize & 7]
}

pub(crate) fn compare_index(i: u8) -> vk::CompareOp {
    compare(crate::Compare::from_index(i as u32))
}
