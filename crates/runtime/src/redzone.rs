//! What the game's functions keep below their stack's end.
//!
//! On the console (System V's rules) a function that calls nothing may keep values in the 128 bytes below its stack pointer without moving it: nobody writes
//! there, the system's own handlers step over it. Windows knows no such place: when it hands a fault to the program, it writes the processor's state right below the
//! stack pointer, over whatever lies there. The port makes the game's code fault on purpose (memory that is there once something touches it, buffers in the card's
//! memory that the processor looks at, pages that are watched), so a function in the middle of such work went on with other numbers after it, now and then.
//! (`exception::tests::handled_fault_below_the_stack_pointer` shows what is written. The renderers before 2026-12-24 had such faults handled by a second process for
//! that reason. That it is worth looking at again was found in another port of the owner's.)
//!
//! So these functions get their stack lowered: each that keeps something below it and goes through a pointer is put elsewhere as it is, with the stack pointer 128
//! bytes lower for as long as it keeps something there, and a jump leads from its old place to it.

use iced_x86::{BlockEncoder, BlockEncoderOptions, Code, Decoder, DecoderOptions, FlowControl, Instruction, InstructionBlock, MemoryOperand, Mnemonic, OpKind, Register};
use std::collections::HashMap;

/// So much lower.
const LOW: i64 = 0x80;

/// Where the stack pointer and the frame's stand before an instruction, from where the first stood at the function's start. None: nobody can tell.
#[derive(Clone, Copy, PartialEq, Debug)]
struct At {
    sp: Option<i64>,
    bp: Option<i64>,
}

fn is_sp(r: Register) -> bool {
    matches!(r, Register::RSP | Register::ESP | Register::SP | Register::SPL)
}

/// What an instruction makes of both.
fn after(i: &Instruction, a: At) -> At {
    use Mnemonic::*;
    let mut b = a;
    let to = |k: u32| if i.op_count() > k && i.op_kind(k) == OpKind::Register { i.op_register(k) } else { Register::None };
    let number = |k: u32| match i.op_kind(k) {
        OpKind::Immediate8 | OpKind::Immediate32 | OpKind::Immediate8to64 | OpKind::Immediate32to64 | OpKind::Immediate64 => Some(i.immediate(k) as i64),
        _ => None,
    };
    let place = || -> Option<i64> {
        if i.memory_index() != Register::None {
            return None;
        }
        match i.memory_base() {
            Register::RSP => a.sp.map(|s| s + i.memory_displacement64() as i64),
            Register::RBP => a.bp.map(|s| s + i.memory_displacement64() as i64),
            _ => None,
        }
    };
    match i.mnemonic() {
        Push => b.sp = a.sp.filter(|_| i.stack_pointer_increment() == -8).map(|s| s - 8),
        Pop => {
            b.sp = a.sp.filter(|_| i.stack_pointer_increment() == 8).map(|s| s + 8);
            if to(0) == Register::RBP {
                b.bp = None;
            } else if is_sp(to(0)) {
                b.sp = None;
            }
        }
        Leave => (b.sp, b.bp) = (a.bp.map(|s| s + 8), None),
        Ret | Call => {}
        Sub if to(0) == Register::RSP => b.sp = a.sp.zip(number(1)).map(|(s, n)| s - n),
        Add if to(0) == Register::RSP => b.sp = a.sp.zip(number(1)).map(|(s, n)| s + n),
        Lea if to(0) == Register::RSP => b.sp = place(),
        Lea if to(0) == Register::RBP => b.bp = place(),
        Mov if to(0) == Register::RSP => b.sp = if to(1) == Register::RBP { a.bp } else { None },
        Mov if to(0) == Register::RBP => b.bp = if to(1) == Register::RSP { a.sp } else { None },
        _ => {
            // (Written some other way: nobody can tell.)
            if i.op_count() > 0 && is_sp(to(0)) && !matches!(i.mnemonic(), Cmp | Test) {
                b.sp = None;
            }
            if i.op_count() > 0 && matches!(to(0), Register::RBP | Register::EBP | Register::BP | Register::BPL) && !matches!(i.mnemonic(), Cmp | Test) {
                b.bp = None;
            }
            if i.mnemonic() != Nop && i.is_stack_instruction() && !matches!(i.flow_control(), FlowControl::Call | FlowControl::IndirectCall | FlowControl::Return) {
                b.sp = None;
            }
        }
    }
    b
}

/// The place of a memory operand by the stack: below its end (true), or not; None: not by the stack at all.
fn below(i: &Instruction, a: At) -> Option<bool> {
    if !(0..i.op_count()).any(|k| i.op_kind(k) == OpKind::Memory) {
        return None;
    }
    let d = i.memory_displacement64() as i64;
    match i.memory_base() {
        Register::RSP => Some(d < 0),
        Register::RBP => a.bp.zip(a.sp).map(|(b, s)| b + d < s),
        _ => None,
    }
}

/// The function `code`, which lies at `ip`, as it is to be put at `at`, its stack lowered where it keeps something below it. None: it keeps nothing there, or goes
/// through no pointer meanwhile.
pub fn lowered(code: &[u8], ip: u64, at: u64) -> Option<Result<Vec<u8>, String>> {
    let mut list: Vec<Instruction> = Vec::new();
    let mut dec = Decoder::with_ip(64, code, ip, DecoderOptions::NONE);
    while dec.can_decode() {
        list.push(dec.decode());
    }
    // (Most have nothing of the kind: told without following their ways.)
    let far = |i: &Instruction| {
        let memory = (0..i.op_count()).any(|k| matches!(i.op_kind(k), OpKind::Memory | OpKind::MemorySegRSI | OpKind::MemoryESRDI | OpKind::MemorySegRDI));
        memory && !(matches!(i.memory_base(), Register::RSP | Register::RBP | Register::RIP) && i.memory_index() == Register::None) && i.mnemonic() != Mnemonic::Lea && i.mnemonic() != Mnemonic::Nop
    };
    let by_stack = |i: &Instruction| {
        (0..i.op_count()).any(|k| i.op_kind(k) == OpKind::Memory) && matches!(i.memory_base(), Register::RSP | Register::RBP) && (i.memory_displacement64() as i64) < 0
    };
    if !list.iter().any(far) || !list.iter().any(by_stack) {
        return None;
    }
    let index: HashMap<u64, usize> = list.iter().enumerate().map(|(k, i)| (i.ip(), k)).collect();
    let mut states: Vec<Option<At>> = vec![None; list.len()];
    let mut work = vec![(0usize, At { sp: Some(0), bp: None })];
    let mut odd = None;
    while let Some((k, a)) = work.pop() {
        let Some(i) = list.get(k) else { continue };
        match states[k] {
            Some(b) if b == a => continue,
            Some(b) => {
                // (Two ways lead here with something else known: what both agree on.)
                let c = At { sp: a.sp.filter(|_| a.sp == b.sp), bp: a.bp.filter(|_| a.bp == b.bp) };
                if c == b {
                    continue;
                }
                states[k] = Some(c);
            }
            None => states[k] = Some(a),
        }
        let a = states[k].unwrap();
        if i.is_invalid() {
            odd = Some("it holds what is no instruction");
            continue;
        }
        let b = after(i, a);
        match i.flow_control() {
            FlowControl::Return | FlowControl::Interrupt | FlowControl::Exception => {}
            // (By a table, which leads into the function where it was: it goes on there, with its stack as it was. Whatever is only reached so isn't known here.)
            FlowControl::IndirectBranch => {}
            FlowControl::UnconditionalBranch => work.extend(index.get(&i.near_branch_target()).map(|&t| (t, b))),
            FlowControl::ConditionalBranch => {
                work.extend(index.get(&i.near_branch_target()).map(|&t| (t, b)));
                work.push((k + 1, b));
            }
            _ => work.push((k + 1, b)),
        }
    }
    // Where it stands while it keeps something there.
    let kept: Vec<usize> = (0..list.len()).filter(|&k| states[k].is_some_and(|a| below(&list[k], a) == Some(true))).collect();
    let first = *kept.first()?;
    let Some(here) = states[first].unwrap().sp else { return Some(Err("nobody can tell where its stack ends".into())) };
    if let Some(why) = odd {
        return Some(Err(why.into()));
    }
    if kept.iter().any(|&k| states[k].unwrap().sp != Some(here)) {
        return Some(Err("it keeps something there from two places".into()));
    }
    let mut out = Vec::with_capacity(list.len() + 8);
    // (Those put in between get places of their own, which nothing else has; one before an instruction that is jumped to takes that one's.)
    let mut own = 0x7000_0000_0000u64 + (ip & 0xFFFF_FFFF);
    let mut fresh = || {
        own += 1;
        own
    };
    let step = |by: i64, at: u64| -> Result<Instruction, String> {
        let mut l = Instruction::with2(Code::Lea_r64_m, Register::RSP, MemoryOperand::with_base_displ(Register::RSP, by)).map_err(|e| e.to_string())?;
        l.set_ip(at);
        Ok(l)
    };
    let mut build = || -> Result<(), String> {
        if here == 0 {
            let at = fresh();
            out.push(step(-LOW, at)?);
        }
        for (k, &i) in list.iter().enumerate() {
            // (No way leads there: as it is.)
            let Some(a) = states[k] else {
                out.push(i);
                continue;
            };
            let b = after(&i, a);
            let mut n = i;
            if a.sp != Some(here) {
                out.push(n);
                if b.sp == Some(here) && matches!(i.flow_control(), FlowControl::Next | FlowControl::Call | FlowControl::IndirectCall) {
                    let at = fresh();
                    out.push(step(-LOW, at)?);
                }
                continue;
            }
            let inside = |t: u64| index.contains_key(&t);
            let up = match i.flow_control() {
                FlowControl::Return | FlowControl::IndirectBranch | FlowControl::Call | FlowControl::IndirectCall => true,
                FlowControl::UnconditionalBranch => !inside(i.near_branch_target()),
                FlowControl::ConditionalBranch if !inside(i.near_branch_target()) => {
                    // Out of it only on a condition: round that by the other one.
                    let next = list.get(k + 1).map(|x| x.ip()).ok_or("it ends with a jump on a condition")?;
                    let to = i.near_branch_target();
                    n.negate_condition_code();
                    n.set_near_branch64(next);
                    out.push(n);
                    let at = fresh();
                    out.push(step(LOW, at)?);
                    let mut j = Instruction::with_branch(Code::Jmp_rel32_64, to).map_err(|e| e.to_string())?;
                    j.set_ip(fresh());
                    out.push(j);
                    continue;
                }
                _ => b.sp != Some(here),
            };
            if up {
                out.push(step(LOW, i.ip())?);
                n.set_ip(fresh());
                out.push(n);
                if b.sp == Some(here) && matches!(i.flow_control(), FlowControl::Call | FlowControl::IndirectCall) {
                    let at = fresh();
                    out.push(step(-LOW, at)?);
                }
                continue;
            }
            // What it names by the stack pointer lies so much further from it; what takes the pointer itself takes it as it was.
            if (0..n.op_count()).any(|k| n.op_kind(k) == OpKind::Memory) && n.memory_base() == Register::RSP {
                n.set_memory_displacement64((n.memory_displacement64() as i64 + LOW) as u64);
                n.set_memory_displ_size(if (-128..128).contains(&(n.memory_displacement64() as i64)) { 1 } else { 8 });
            }
            if (0..n.op_count()).any(|k| n.op_kind(k) == OpKind::Register && is_sp(n.op_register(k))) {
                if n.mnemonic() == Mnemonic::Mov && n.op_register(1) == Register::RSP && n.op_kind(0) == OpKind::Register {
                    let mut l = Instruction::with2(Code::Lea_r64_m, n.op_register(0), MemoryOperand::with_base_displ(Register::RSP, LOW)).map_err(|e| e.to_string())?;
                    l.set_ip(n.ip());
                    n = l;
                } else {
                    return Err("it reckons with its stack pointer".into());
                }
            }
            out.push(n);
        }
        Ok(())
    };
    if let Err(e) = build() {
        return Some(Err(e));
    }
    let block = InstructionBlock::new(&out, at);
    Some(BlockEncoder::encode(64, block, BlockEncoderOptions::NONE).map(|r| r.code_buffer).map_err(|e| format!("it can't be put elsewhere: {e}")))
}

/// Puts all such functions of a module elsewhere (`ranges`: its functions, from the module's start; `not`: places the port changes itself, whose functions stay). Said
/// in the log: how many there were, how many stay as they are and why.
pub fn move_all(p: &mut crate::patch::Patcher, ranges: &[(u64, u64)], not: &[u64], name: &str) {
    let t = std::time::Instant::now();
    let (mut moved, mut bytes, mut left): (usize, usize, HashMap<String, Vec<u64>>) = (0, 0, HashMap::new());
    let end = p.image.len() as u64;
    for &(s, e) in ranges {
        if e > end || e < s + 5 {
            continue;
        }
        let at = p.next_trampoline();
        let code = &p.image[s as usize..e as usize];
        let new = match lowered(code, p.base + s, at) {
            None => continue,
            Some(Ok(_)) if not.iter().any(|&x| x >= s && x < e) => {
                left.entry("the port changes it itself".into()).or_default().push(s);
                continue;
            }
            Some(Ok(n)) => n,
            Some(Err(why)) => {
                left.entry(why).or_default().push(s);
                continue;
            }
        };
        bytes += new.len();
        let (Some(_), Ok(rel)) = (p.emit_trampoline(&new), i32::try_from(at as i64 - (p.base + s + 5) as i64)) else {
            left.entry("no room near the module".into()).or_default().push(s);
            continue;
        };
        p.image[s as usize] = 0xE9;
        p.image[s as usize + 1..s as usize + 5].copy_from_slice(&rel.to_le_bytes());
        moved += 1;
    }
    let n: usize = left.values().map(|l| l.len()).sum();
    let why: Vec<String> = left.iter().map(|(w, l)| format!("{} because {w} (the first at {name}+{:#x})", l.len(), l[0])).collect();
    crate::info!("{name}: {moved} functions keep values below their stack and have it lowered now ({} KiB, {} ms); {n} stay as they are{}{}", bytes >> 10, t.elapsed().as_millis(), if n > 0 { ": " } else { "" }, why.join("; "));
}

#[cfg(test)]
mod tests {
    use super::*;
    use iced_x86::code_asm::*;
    use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE};

    /// Runs `code` made for System V's rules (rdi, rsi, rdx, rcx) at a place of its own.
    fn run(code: &[u8], at: *mut u8, a: [u64; 4]) -> u64 {
        // SAFETY: memory made for it, code of these tests.
        unsafe {
            std::ptr::copy_nonoverlapping(code.as_ptr(), at, code.len());
            std::mem::transmute::<*mut u8, extern "sysv64" fn(u64, u64, u64, u64) -> u64>(at)(a[0], a[1], a[2], a[3])
        }
    }
    fn room() -> *mut u8 {
        // SAFETY: a plain allocation.
        unsafe { VirtualAlloc(std::ptr::null(), 0x1_0000, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE) as *mut u8 }
    }
    fn both(a: &mut CodeAssembler, with: [u64; 4], want: u64) -> Vec<u8> {
        let at = room();
        let code = a.assemble(0x1000).unwrap();
        let new = lowered(&code, 0x1000, at as u64 + 0x8000).expect("something kept below the stack").expect("moved");
        // SAFETY: room for both.
        assert_eq!(run(&code, at, with), want, "as it was");
        assert_eq!(run(&new, unsafe { at.add(0x8000) }, with), want, "lowered");
        unsafe { VirtualFree(at as _, 0, MEM_RELEASE) };
        new
    }

    /// No frame, values kept by the stack pointer, a loop, a way out on a condition.
    #[test]
    fn without_a_frame() {
        let v: Vec<u64> = (1..=9).collect();
        let mut a = CodeAssembler::new(64).unwrap();
        let (mut again, mut done) = (a.create_label(), a.create_label());
        a.mov(qword_ptr(rsp - 0x10), rsi).unwrap();
        a.mov(qword_ptr(rsp - 0x18), 0i32).unwrap();
        a.set_label(&mut again).unwrap();
        a.mov(rax, qword_ptr(rdi)).unwrap();
        a.add(qword_ptr(rsp - 0x18), rax).unwrap();
        a.add(rdi, 8).unwrap();
        a.dec(qword_ptr(rsp - 0x10)).unwrap();
        a.jne(again).unwrap();
        a.set_label(&mut done).unwrap();
        a.mov(rax, qword_ptr(rsp - 0x18)).unwrap();
        a.ret().unwrap();
        both(&mut a, [v.as_ptr() as u64, 9, 0, 0], 45);
    }

    /// A frame and saved registers, values kept by the frame's pointer below them; two ways out.
    #[test]
    fn with_a_frame() {
        let v: Vec<u64> = (1..=9).collect();
        let mut a = CodeAssembler::new(64).unwrap();
        let mut other = a.create_label();
        a.push(rbp).unwrap();
        a.mov(rbp, rsp).unwrap();
        a.push(rbx).unwrap();
        a.push(r14).unwrap();
        a.mov(qword_ptr(rbp - 0x28), rsi).unwrap();
        a.mov(rbx, qword_ptr(rdi + 8)).unwrap();
        a.mov(r14, qword_ptr(rdi + 16)).unwrap();
        a.test(rdx, rdx).unwrap();
        a.jne(other).unwrap();
        a.lea(rax, qword_ptr(rbx + r14)).unwrap();
        a.add(rax, qword_ptr(rbp - 0x28)).unwrap();
        a.pop(r14).unwrap();
        a.pop(rbx).unwrap();
        a.pop(rbp).unwrap();
        a.ret().unwrap();
        a.set_label(&mut other).unwrap();
        a.mov(rax, qword_ptr(rbp - 0x28)).unwrap();
        a.pop(r14).unwrap();
        a.pop(rbx).unwrap();
        a.pop(rbp).unwrap();
        a.ret().unwrap();
        both(&mut a, [v.as_ptr() as u64, 100, 0, 0], 105);
        both(&mut a, [v.as_ptr() as u64, 100, 1, 0], 100);
    }

    /// The frame's pointer is taken right behind the last push: it stays what it was.
    #[test]
    fn with_a_frame_alone() {
        let v: Vec<u64> = (1..=9).collect();
        let mut a = CodeAssembler::new(64).unwrap();
        a.push(rbp).unwrap();
        a.mov(rbp, rsp).unwrap();
        a.mov(qword_ptr(rbp - 8), rsi).unwrap();
        a.mov(rax, qword_ptr(rdi)).unwrap();
        a.add(rax, qword_ptr(rbp - 8)).unwrap();
        a.pop(rbp).unwrap();
        a.ret().unwrap();
        both(&mut a, [v.as_ptr() as u64, 41, 0, 0], 42);
    }

    /// A jump by a table goes on in the function where it was, with its stack as it was.
    #[test]
    fn by_a_table() {
        let v: Vec<u64> = (1..=9).collect();
        let at = room();
        let mut a = CodeAssembler::new(64).unwrap();
        a.mov(qword_ptr(rsp - 0x10), rsi).unwrap();
        a.mov(rax, qword_ptr(rdi)).unwrap();
        a.jmp(rdx).unwrap();
        a.add(rax, qword_ptr(rsp - 0x10)).unwrap();
        a.ret().unwrap();
        let code = a.assemble(0x1000).unwrap();
        let new = lowered(&code, 0x1000, at as u64 + 0x8000).unwrap().unwrap();
        let behind = code.windows(2).position(|w| w == [0xFF, 0xE2]).unwrap() as u64 + 2;
        let with = [v.as_ptr() as u64, 41, at as u64 + behind, 0];
        // SAFETY: room for both.
        unsafe {
            assert_eq!(run(&code, at, with), 42);
            assert_eq!(run(&new, at.add(0x8000), with), 42);
            VirtualFree(at as _, 0, MEM_RELEASE);
        }
    }

    /// Nothing is kept there, or nothing goes through a pointer: as it is.
    #[test]
    fn others_stay() {
        let mut a = CodeAssembler::new(64).unwrap();
        a.push(rbp).unwrap();
        a.mov(rbp, rsp).unwrap();
        a.sub(rsp, 0x20).unwrap();
        a.mov(qword_ptr(rbp - 8), rsi).unwrap();
        a.mov(rax, qword_ptr(rdi)).unwrap();
        a.add(rsp, 0x20).unwrap();
        a.pop(rbp).unwrap();
        a.ret().unwrap();
        assert!(lowered(&a.assemble(0x1000).unwrap(), 0x1000, 0x9000).is_none());
        let mut a = CodeAssembler::new(64).unwrap();
        a.mov(qword_ptr(rsp - 8), rdi).unwrap();
        a.mov(rax, qword_ptr(rsp - 8)).unwrap();
        a.ret().unwrap();
        assert!(lowered(&a.assemble(0x1000).unwrap(), 0x1000, 0x9000).is_none());
    }

    /// What it is for: a fault in the middle, and what is kept is still there.
    #[test]
    fn a_fault_leaves_it_alone() {
        let v = vec![7u64; 1];
        let mut a = CodeAssembler::new(64).unwrap();
        a.mov(qword_ptr(rsp - 0x10), rsi).unwrap();
        a.mov(qword_ptr(rsp - 0x80), rsi).unwrap();
        a.mov(rax, qword_ptr(rdi)).unwrap();
        a.ud2().unwrap(); // (stands for the fault: the handler below steps over it)
        a.add(rax, qword_ptr(rsp - 0x10)).unwrap();
        a.add(rax, qword_ptr(rsp - 0x80)).unwrap();
        a.ret().unwrap();
        let code = a.assemble(0x1000).unwrap();
        // (`ud2` ends a way as far as the analysis goes: put in after.)
        let at = room();
        let mut b = CodeAssembler::new(64).unwrap();
        b.mov(qword_ptr(rsp - 0x10), rsi).unwrap();
        b.mov(qword_ptr(rsp - 0x80), rsi).unwrap();
        b.mov(rax, qword_ptr(rdi)).unwrap();
        b.nop_1(word_ptr(rax)).unwrap();
        b.add(rax, qword_ptr(rsp - 0x10)).unwrap();
        b.add(rax, qword_ptr(rsp - 0x80)).unwrap();
        b.ret().unwrap();
        let plain = b.assemble(0x1000).unwrap();
        let new = lowered(&plain, 0x1000, at as u64 + 0x8000).unwrap().unwrap();
        let nop: Vec<u8> = { let mut n = CodeAssembler::new(64).unwrap(); n.nop_1(word_ptr(rax)).unwrap(); n.assemble(0).unwrap() };
        let faulty = |c: &[u8]| {
            let k = c.windows(nop.len()).position(|w| w == &nop[..]).expect("the place for the fault");
            let mut c = c.to_vec();
            c[k..k + nop.len()].fill(0x90);
            c[k..k + 2].copy_from_slice(&[0x0F, 0x0B]);
            c
        };
        assert!(code.windows(2).any(|w| w == [0x0F, 0x0B]));
        unsafe extern "system" fn over(p: *mut windows_sys::Win32::System::Diagnostics::Debug::EXCEPTION_POINTERS) -> i32 {
            // SAFETY: what the system hands over.
            unsafe {
                let c = &mut *(*p).ContextRecord;
                if (*(*p).ExceptionRecord).ExceptionCode as u32 == 0xC000_001D && std::ptr::read_unaligned(c.Rip as *const u16) == 0x0B0F {
                    c.Rip += 2;
                    return -1;
                }
            }
            0
        }
        // SAFETY: as in `exception`'s tests.
        unsafe {
            let h = windows_sys::Win32::System::Diagnostics::Debug::AddVectoredExceptionHandler(1, Some(over));
            let r = run(&faulty(&new), at.add(0x8000), [v.as_ptr() as u64, 100, 0, 0]);
            windows_sys::Win32::System::Diagnostics::Debug::RemoveVectoredExceptionHandler(h);
            VirtualFree(at as _, 0, MEM_RELEASE);
            assert_eq!(r, 207);
        }
    }
}
