//! Compute programs of the renderer's own (not translated from a title's), built here because this crate owns the SPIR-V builder.

use rspirv::binary::Assemble;
use rspirv::dr::{Builder, Instruction, Operand};
use rspirv::spirv::{self, BuiltIn, Capability, Decoration, ExecutionMode, ExecutionModel, FunctionControl, Op, SelectionControl, StorageClass, Word};

fn global(b: &mut Builder, ptr_ty: Word, sc: StorageClass) -> Word {
    let id = b.id();
    b.module_mut().types_global_values.push(Instruction::new(Op::Variable, Some(ptr_ty), Some(id), vec![Operand::StorageClass(sc)]));
    id
}

/// Dwords one item of `copies` stands for at most.
pub const COPY_DWORDS: u32 = 1024;

/// Many small copies in one dispatch: group k carries out item k of a list of 6 dwords each: {from (low, high), to (low, high),
/// how many dwords (`COPY_DWORDS` at most), 1: the first one over and over}. No item may read or write what another writes.
/// Push constants `{the list (low, high)}`, 8-byte aligned; all device addresses, no bindings.
pub fn copies() -> Vec<u32> {
    build_copies().expect("copies kernel")
}

fn build_copies() -> Result<Vec<u32>, rspirv::dr::Error> {
    use rspirv::spirv::{LoopControl, MemoryAccess};
    let lit = Operand::LiteralBit32;
    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(Capability::Shader);
    b.capability(Capability::Int64);
    b.capability(Capability::PhysicalStorageBufferAddresses);
    b.extension("SPV_KHR_physical_storage_buffer");
    b.memory_model(spirv::AddressingModel::PhysicalStorageBuffer64, spirv::MemoryModel::GLSL450);
    let void = b.type_void();
    let bool_ = b.type_bool();
    let u32t = b.type_int(32, 0);
    let u64t = b.type_int(64, 0);
    let (v2, v3) = (b.type_vector(u32t, 2), b.type_vector(u32t, 3));
    let p_dev = b.type_pointer(None, StorageClass::PhysicalStorageBuffer, u32t);
    let p_two = b.type_pointer(None, StorageClass::PhysicalStorageBuffer, v2);
    let pc = b.type_struct(vec![v2]);
    b.decorate(pc, Decoration::Block, []);
    b.member_decorate(pc, 0, Decoration::Offset, [lit(0)]);
    let p_pc = b.type_pointer(None, StorageClass::PushConstant, pc);
    let p_pcv = b.type_pointer(None, StorageClass::PushConstant, v2);
    let (p_in3, p_in1) = (b.type_pointer(None, StorageClass::Input, v3), b.type_pointer(None, StorageClass::Input, u32t));
    let wid = global(&mut b, p_in3, StorageClass::Input);
    b.decorate(wid, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::WorkgroupId)]);
    let lane = global(&mut b, p_in1, StorageClass::Input);
    b.decorate(lane, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::LocalInvocationIndex)]);
    let pcv = global(&mut b, p_pc, StorageClass::PushConstant);
    let (c0, c2, c64) = (b.constant_bit32(u32t, 0), b.constant_bit32(u32t, 2), b.constant_bit32(u32t, 64));
    let [z64, w8, w16, w24] = [0u64, 8, 16, 24].map(|v| b.constant_bit64(u64t, v));
    let fty = b.type_function(void, []);
    let f = b.begin_function(void, None, FunctionControl::NONE, fty)?;
    let l_entry = b.begin_block(None)?;
    let at = b.access_chain(p_pcv, None, pcv, [c0])?;
    let list = b.load(v2, None, at, None, [])?;
    let list = b.bitcast(u64t, None, list)?;
    let g = b.load(v3, None, wid, None, [])?;
    let g = b.composite_extract(u32t, None, g, [0])?;
    let g = b.u_convert(u64t, None, g)?;
    let o = b.i_mul(u64t, None, g, w24)?;
    let item = b.i_add(u64t, None, list, o)?;
    let two = |b: &mut Builder, off: Word| -> Result<Word, rspirv::dr::Error> {
        let a = b.i_add(u64t, None, item, off)?;
        let p = b.convert_u_to_ptr(p_two, None, a)?;
        b.load(v2, None, p, Some(MemoryAccess::ALIGNED), [lit(8)])
    };
    let (from, to, how) = (two(&mut b, z64)?, two(&mut b, w8)?, two(&mut b, w16)?);
    let (from, to) = (b.bitcast(u64t, None, from)?, b.bitcast(u64t, None, to)?);
    let n = b.composite_extract(u32t, None, how, [0])?;
    let same = b.composite_extract(u32t, None, how, [1])?;
    let same = b.i_not_equal(bool_, None, same, c0)?;
    let first = b.load(u32t, None, lane, None, [])?;
    let (l_head, l_body, l_next, l_end, next) = (b.id(), b.id(), b.id(), b.id(), b.id());
    b.branch(l_head)?;
    b.begin_block(Some(l_head))?;
    let i = b.phi(u32t, None, [(first, l_entry), (next, l_next)])?;
    let more = b.u_less_than(bool_, None, i, n)?;
    b.loop_merge(l_end, l_next, LoopControl::NONE, [])?;
    b.branch_conditional(more, l_body, l_end, [])?;
    b.begin_block(Some(l_body))?;
    let o = b.shift_left_logical(u32t, None, i, c2)?;
    let o = b.u_convert(u64t, None, o)?;
    let a = b.select(u64t, None, same, z64, o)?;
    let a = b.i_add(u64t, None, from, a)?;
    let p = b.convert_u_to_ptr(p_dev, None, a)?;
    let v = b.load(u32t, None, p, Some(MemoryAccess::ALIGNED), [lit(4)])?;
    let a = b.i_add(u64t, None, to, o)?;
    let p = b.convert_u_to_ptr(p_dev, None, a)?;
    b.store(p, v, Some(MemoryAccess::ALIGNED), [lit(4)])?;
    b.branch(l_next)?;
    b.begin_block(Some(l_next))?;
    b.i_add(u32t, Some(next), i, c64)?;
    b.branch(l_head)?;
    b.begin_block(Some(l_end))?;
    b.ret()?;
    b.end_function()?;
    b.entry_point(ExecutionModel::GLCompute, f, "main", [wid, lane]);
    b.execution_mode(f, ExecutionMode::LocalSize, [64, 1, 1]);
    Ok(b.module().assemble())
}

/// Groups `lod_report` runs in for all 256 counter banks.
pub const LOD_REPORT_GROUPS: u32 = 4;

/// The LOD statistics as the title reads them (`sceAgcDcbGetLodStats`), written by the GPU: each of
/// the 256 counter banks' finest mip and count of sampling lanes, as translated programs measured
/// them (`translate::native::LOD_PHASES` rounds of 512 dwords: mips in dwords 0-255, counts in 256-511,
/// an eighth of the lanes each: the finest and the sum of all), into the title's buffer's 8-byte entry at
/// 0x40 + 8 * bank: bits 56-59 the mip (15: not sampled), bits 32-55 the count. With `flags` bit 0 the
/// measurements of round `flags >> 8` start again (mip 15, count 0): the next one, the oldest. Push constants
/// `{statistics (low, high), buffer (low, high), flags}`: device addresses; no bindings.
pub fn lod_report() -> Vec<u32> {
    build_lod_report().expect("LOD report kernel")
}

fn build_lod_report() -> Result<Vec<u32>, rspirv::dr::Error> {
    use rspirv::spirv::MemoryAccess;
    let lit = Operand::LiteralBit32;
    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(Capability::Shader);
    b.capability(Capability::Int64);
    b.capability(Capability::PhysicalStorageBufferAddresses);
    b.extension("SPV_KHR_physical_storage_buffer");
    b.memory_model(spirv::AddressingModel::PhysicalStorageBuffer64, spirv::MemoryModel::GLSL450);
    let void = b.type_void();
    let bool_ = b.type_bool();
    let u32t = b.type_int(32, 0);
    let u64t = b.type_int(64, 0);
    let v3 = b.type_vector(u32t, 3);
    let p_dev = b.type_pointer(None, StorageClass::PhysicalStorageBuffer, u32t);
    let pc = b.type_struct(vec![u32t; 5]);
    b.decorate(pc, Decoration::Block, []);
    for k in 0..5u32 {
        b.member_decorate(pc, k, Decoration::Offset, [lit(4 * k)]);
    }
    let p_pc = b.type_pointer(None, StorageClass::PushConstant, pc);
    let p_pcu = b.type_pointer(None, StorageClass::PushConstant, u32t);
    let p_in = b.type_pointer(None, StorageClass::Input, v3);
    let gid = global(&mut b, p_in, StorageClass::Input);
    b.decorate(gid, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::GlobalInvocationId)]);
    let pcv = global(&mut b, p_pc, StorageClass::PushConstant);
    let c = |b: &mut Builder, v: u32| b.constant_bit32(u32t, v);
    let k: Vec<Word> = (0..5).map(|v| c(&mut b, v)).collect();
    let (c15, c24) = (c(&mut b, 15), c(&mut b, 24));
    let (c40, c400, most) = (c(&mut b, 0x40), c(&mut b, 0x400), c(&mut b, 0xFF_FFFF));
    let none = c(&mut b, 15 << 24);
    let c32_64 = b.constant_bit64(u64t, 32);
    let fty = b.type_function(void, []);
    let f = b.begin_function(void, None, FunctionControl::NONE, fty)?;
    b.begin_block(None)?;
    let mut p = [0; 5];
    for (i, v) in p.iter_mut().enumerate() {
        let at = b.access_chain(p_pcu, None, pcv, [k[i]])?;
        *v = b.load(u32t, None, at, None, [])?;
    }
    let wide = |b: &mut Builder, lo: Word, hi: Word| -> Result<Word, rspirv::dr::Error> {
        let l = b.u_convert(u64t, None, lo)?;
        let h = b.u_convert(u64t, None, hi)?;
        let h = b.shift_left_logical(u64t, None, h, c32_64)?;
        b.bitwise_or(u64t, None, h, l)
    };
    let stats = wide(&mut b, p[0], p[1])?;
    let to = wide(&mut b, p[2], p[3])?;
    let g = b.load(v3, None, gid, None, [])?;
    let bank = b.composite_extract(u32t, None, g, [0])?;
    // The address `add` bytes and `scale` (a shift) times the bank past `from`.
    let place = |b: &mut Builder, from: Word, scale: Word, add: Word| -> Result<Word, rspirv::dr::Error> {
        let o = b.shift_left_logical(u32t, None, bank, scale)?;
        let o = b.i_add(u32t, None, o, add)?;
        let o = b.u_convert(u64t, None, o)?;
        let a = b.i_add(u64t, None, from, o)?;
        b.convert_u_to_ptr(p_dev, None, a)
    };
    let aligned = || [lit(4)];
    // (A round nothing was counted in says nothing, whatever its mip.)
    let glsl = b.ext_inst_import("GLSL.std.450");
    let (mut mip, mut count) = (c15, k[0]);
    for round in 0..crate::translate::native::LOD_PHASES {
        let at = 4 * crate::translate::native::LOD_PHASE_DWORDS * round;
        let (m, n) = (c(&mut b, at), c(&mut b, at + 0x400));
        let p_mip = place(&mut b, stats, k[2], m)?;
        let p_count = place(&mut b, stats, k[2], n)?;
        let m = b.load(u32t, None, p_mip, Some(MemoryAccess::ALIGNED), aligned())?;
        let n = b.load(u32t, None, p_count, Some(MemoryAccess::ALIGNED), aligned())?;
        let some = b.i_not_equal(bool_, None, n, k[0])?;
        let m = b.select(u32t, None, some, m, c15)?;
        mip = b.ext_inst(u32t, None, glsl, spirv::GlslStd450Op::UMin as u32, [Operand::IdRef(mip), Operand::IdRef(m)])?;
        count = b.i_add(u32t, None, count, n)?;
    }
    let any = b.i_not_equal(bool_, None, count, k[0])?;
    let fine = b.u_less_than(bool_, None, mip, c15)?;
    let sampled = b.logical_and(bool_, None, any, fine)?;
    let over = b.u_less_than(bool_, None, most, count)?;
    let n = b.select(u32t, None, over, most, count)?;
    let m = b.shift_left_logical(u32t, None, mip, c24)?;
    let e = b.bitwise_or(u32t, None, m, n)?;
    let e = b.select(u32t, None, sampled, e, none)?;
    let c44 = c(&mut b, 0x44);
    let p_lo = place(&mut b, to, k[3], c40)?;
    let p_hi = place(&mut b, to, k[3], c44)?;
    b.store(p_lo, k[0], Some(MemoryAccess::ALIGNED), aligned())?;
    b.store(p_hi, e, Some(MemoryAccess::ALIGNED), aligned())?;
    let again = b.bitwise_and(u32t, None, p[4], k[1])?;
    let again = b.i_not_equal(bool_, None, again, k[0])?;
    let (l_again, l_end) = (b.id(), b.id());
    b.selection_merge(l_end, SelectionControl::NONE)?;
    b.branch_conditional(again, l_again, l_end, [])?;
    b.begin_block(Some(l_again))?;
    let c8 = c(&mut b, 8);
    let round = b.shift_right_logical(u32t, None, p[4], c8)?;
    let bytes = c(&mut b, 4 * crate::translate::native::LOD_PHASE_DWORDS);
    let m = b.i_mul(u32t, None, round, bytes)?;
    let n = b.i_add(u32t, None, m, c400)?;
    let p_mip = place(&mut b, stats, k[2], m)?;
    let p_count = place(&mut b, stats, k[2], n)?;
    b.store(p_mip, c15, Some(MemoryAccess::ALIGNED), aligned())?;
    b.store(p_count, k[0], Some(MemoryAccess::ALIGNED), aligned())?;
    b.branch(l_end)?;
    b.begin_block(Some(l_end))?;
    b.ret()?;
    b.end_function()?;
    b.entry_point(ExecutionModel::GLCompute, f, "main", [gid]);
    b.execution_mode(f, ExecutionMode::LocalSize, [64, 1, 1]);
    Ok(b.module().assemble())
}

/// A vertex stage for checks (`agc`'s `imagecheck`): one triangle over the whole target from the vertex
/// index ((-1, -1), (3, -1), (-1, 3)).
pub fn whole_target_vs() -> Vec<u32> {
    build_whole_target_vs().expect("whole target vertex stage")
}

fn build_whole_target_vs() -> Result<Vec<u32>, rspirv::dr::Error> {
    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(Capability::Shader);
    b.memory_model(spirv::AddressingModel::Logical, spirv::MemoryModel::GLSL450);
    let void = b.type_void();
    let i32t = b.type_int(32, 1);
    let f32t = b.type_float(32, None);
    let v4 = b.type_vector(f32t, 4);
    let p_in = b.type_pointer(None, StorageClass::Input, i32t);
    let p_out = b.type_pointer(None, StorageClass::Output, v4);
    let vid = global(&mut b, p_in, StorageClass::Input);
    b.decorate(vid, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::VertexIndex)]);
    let pos = global(&mut b, p_out, StorageClass::Output);
    b.decorate(pos, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::Position)]);
    let c1 = b.constant_bit32(i32t, 1);
    let c2 = b.constant_bit32(i32t, 2);
    let f0 = b.constant_bit32(f32t, 0.0f32.to_bits());
    let f1 = b.constant_bit32(f32t, 1.0f32.to_bits());
    let f2 = b.constant_bit32(f32t, 2.0f32.to_bits());
    let fty = b.type_function(void, []);
    let f = b.begin_function(void, None, FunctionControl::NONE, fty)?;
    b.begin_block(None)?;
    let i = b.load(i32t, None, vid, None, [])?;
    let s = b.shift_left_logical(i32t, None, i, c1)?;
    let x = b.bitwise_and(i32t, None, s, c2)?;
    let y = b.bitwise_and(i32t, None, i, c2)?;
    let mut xy = Vec::new();
    for v in [x, y] {
        let vf = b.convert_s_to_f(f32t, None, v)?;
        let m = b.f_mul(f32t, None, vf, f2)?;
        xy.push(b.f_sub(f32t, None, m, f1)?);
    }
    let p = b.composite_construct(v4, None, [xy[0], xy[1], f0, f1])?;
    b.store(pos, p, None, [])?;
    b.ret()?;
    b.end_function()?;
    b.entry_point(ExecutionModel::Vertex, f, "main", [vid, pos]);
    Ok(b.module().assemble())
}

#[cfg(test)]
mod tests {
    #[test]
    fn kernels_assemble() {
        for w in [super::copies(), super::lod_report(), super::whole_target_vs()] {
            assert_eq!(w[0], 0x0723_0203);
            rspirv::dr::load_words(&w).expect("parses");
        }
    }
}
