//! The engine's commands as it recorded them (`agc::tape`, the new half's direct path) for the
//! current renderer's front end: applied to its register state as the command reader applies
//! packets, and, with `DS_TAPE=check`, compared with the reader's decode packet by packet.
//!
//! `DS_TAPE=1`: the pre-walk takes each submission's kept commands (`shadow::pre_walk_list`) and
//! no command buffer is read back. What still comes from the title's memory is what the console's
//! command processor reads there itself: the pairs of its indirect register writes and the values
//! it fills into reserved register ranges (both copied at the submission), indirect arguments,
//! labels and conditions (read when the work runs, as before).

use agc::tape::{Entry, List, Op, Snapshot, Space as TSpace};
use native::pm4::{self, Command, DrawState, GroupSrc, Packet, Regs, Space, Words, VGT_INDEX_TYPE};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

fn space(s: TSpace) -> Space {
    match s {
        TSpace::Sh => Space::Sh,
        TSpace::Context => Space::Context,
        TSpace::Uconfig => Space::Uconfig,
        TSpace::Config => Space::Config,
    }
}

/// A kept command applied as `pm4::apply` applies its packet: registers into `regs`, draw state
/// into `ds`, and the command it asks of the executor.
pub fn apply(e: &Entry, l: &List, regs: &mut Regs, ds: &mut DrawState) -> Option<Command> {
    let w = l.words(e);
    match e.op {
        Op::Set { space: s, reg, index, .. } => {
            let sp = space(s);
            for (k, &v) in w.iter().enumerate() {
                regs.set_reg(sp, reg + k as u32, v);
            }
            match sp {
                Space::Sh if reg <= 0x209 && reg + w.len() as u32 > 0x207 => {
                    // (Where the group size came from, for the walk's diagnoses: the packet's
                    // first words as `pm4::apply` keeps them.)
                    let mut words = [0u32; 6];
                    words[0] = reg;
                    let k = w.len().min(5);
                    words[1..1 + k].copy_from_slice(&w[..k]);
                    regs.group_src = GroupSrc { op: if index { pm4::op::SET_SH_REG_INDEX } else { pm4::op::SET_SH_REG }, at: 0, table: 0, n: w.len() as u32 + 1, words, pairs: [(0, 0); 3] };
                }
                Space::Uconfig if (reg..reg + w.len() as u32).contains(&VGT_INDEX_TYPE) => ds.index_type = regs.get(Space::Uconfig, VGT_INDEX_TYPE),
                _ => {}
            }
            None
        }
        Op::Pairs { space: s, addr, n, .. } => {
            let sp = space(s);
            let mut group: Option<GroupSrc> = None;
            for p in w.chunks_exact(2).take(n as usize) {
                let r = p[0] & 0xFFFF;
                regs.set_reg(sp, r, p[1]);
                if sp == Space::Uconfig && r == VGT_INDEX_TYPE {
                    ds.index_type = p[1];
                }
                if sp == Space::Sh && (0x207..=0x209).contains(&r) {
                    let g = group.get_or_insert_with(|| GroupSrc { op: pm4::op::LOAD_SH_REG_INDEX, at: 0, table: addr, n, words: [addr as u32, (addr >> 32) as u32, n, 0, 0, 0], pairs: [(0, 0); 3] });
                    g.pairs[(r - 0x207) as usize] = (p[0], p[1]);
                }
            }
            if let Some(g) = group {
                regs.group_src = g;
            }
            None
        }
        Op::ClearState => Some(Command::ClearState),
        Op::IndexBase(a) => {
            ds.index_base = a;
            None
        }
        Op::IndexSize(n) => {
            ds.index_size = n;
            None
        }
        Op::Instances(n) => {
            ds.instances = n;
            None
        }
        Op::Base { index, addr } => {
            if let Some(b) = ds.bases.get_mut((index & 0xF) as usize) {
                *b = addr;
            }
            None
        }
        Op::Dispatch { groups, initiator } => Some(Command::Dispatch { groups, initiator }),
        Op::DispatchIndirect { addr, offset, initiator } => Some(Command::DispatchIndirect { addr: addr.unwrap_or(ds.bases[2].wrapping_add(offset as u64)), initiator }),
        Op::Draw { kind, count, offset, initiator, index } => {
            if let Some((base, size)) = index {
                ds.index_base = base;
                ds.index_size = size;
            }
            Some(Command::Draw { kind, count, offset, initiator })
        }
        // (The count and stride fields as `pm4::apply` takes them from the payload.)
        Op::DrawIndirect { kind, .. } => match kind {
            pm4::op::DRAW_INDIRECT_MULTI | pm4::op::DRAW_INDEX_INDIRECT_MULTI => Some(Command::DrawIndirect { kind, offset: w.first().copied().unwrap_or(0), count: w.get(3).copied().unwrap_or(1), stride: w.get(6).copied().unwrap_or(0), payload: Words::new(w) }),
            _ => Some(Command::DrawIndirect { kind, offset: w.first().copied().unwrap_or(0), count: 1, stride: 0, payload: Words::new(w) }),
        },
        Op::Call { addr, dwords, chain } => Some(Command::Call { addr, dwords, chain }),
        Op::Effect { op, .. } => Some(Command::Effect { op, payload: Words::new(w) }),
        Op::Private { op, .. } => Some(Command::Private { op, args: Words::new(w) }),
        Op::Nop => None,
    }
}

/// `DS_TAPE=check`'s counts: packets compared, the same, different, without a kept command,
/// kept commands of another length; ranges the snapshot lacked; dwords the kept commands left
/// uncovered in the ranges compared.
pub static CHECK: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
/// Differences by opcode (the reader's packet's).
static DIFF_OPS: [AtomicU64; 256] = [const { AtomicU64::new(0) }; 256];
/// `DS_TAPE=1`'s counts: commands applied, lists walked, ranges the snapshot lacked (then read
/// from the buffer, said in the status), submissions.
pub static DRIVE: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// What a packet does to the state the walk keeps, to compare a packet and a kept command.
#[derive(Debug, PartialEq)]
struct Done {
    regs: Vec<(u8, u32, u32)>,
    ds: DrawState,
    cmd: Option<Command>,
}

fn sp_id(s: Space) -> u8 {
    match s {
        Space::Sh => 0,
        Space::Context => 1,
        Space::Uconfig => 2,
        Space::Config => 3,
    }
}

/// The reader's packet `p` (at `at`), as `pm4::apply` would apply it on `ds`.
fn packet_done(p: &Packet, ds: &DrawState, read: &mut dyn FnMut(u64, &mut [u32]) -> bool) -> Done {
    let w = p.payload;
    let mut d = Done { regs: Vec::new(), ds: *ds, cmd: None };
    let set_space = match p.op {
        pm4::op::SET_SH_REG | pm4::op::SET_SH_REG_INDEX => Some(Space::Sh),
        pm4::op::SET_CONTEXT_REG | pm4::op::SET_CONTEXT_REG_INDEX => Some(Space::Context),
        pm4::op::SET_UCONFIG_REG | pm4::op::SET_UCONFIG_REG_INDEX => Some(Space::Uconfig),
        pm4::op::SET_CONFIG_REG => Some(Space::Config),
        _ => None,
    };
    if let Some(s) = set_space {
        let base = w.first().copied().unwrap_or(0) & 0xFFFF;
        for (k, &v) in w.iter().skip(1).enumerate() {
            d.regs.push((sp_id(s), base + k as u32, v));
            if s == Space::Uconfig && base + k as u32 == VGT_INDEX_TYPE {
                d.ds.index_type = v;
            }
        }
        return d;
    }
    match p.op {
        pm4::op::LOAD_SH_REG_INDEX | pm4::op::LOAD_CONTEXT_REG_INDEX | pm4::op::LOAD_UCONFIG_REG if w.len() >= 3 => {
            let s = match p.op {
                pm4::op::LOAD_SH_REG_INDEX => Space::Sh,
                pm4::op::LOAD_CONTEXT_REG_INDEX => Space::Context,
                _ => Space::Uconfig,
            };
            let a = w[0] as u64 | ((w[1] as u64 & 0xFFFF) << 32);
            let mut pairs = vec![0u32; 2 * w[2] as usize];
            if !pairs.is_empty() && !read(a, &mut pairs) {
                pairs.clear();
            }
            for q in pairs.chunks_exact(2) {
                d.regs.push((sp_id(s), q[0] & 0xFFFF, q[1]));
                if s == Space::Uconfig && q[0] & 0xFFFF == VGT_INDEX_TYPE {
                    d.ds.index_type = q[1];
                }
            }
        }
        _ => {
            // (Draw state and commands: applied to a scratch register file, which the remaining
            // packet kinds don't read.)
            thread_local! {
                static SCRATCH: std::cell::RefCell<Regs> = std::cell::RefCell::new(Regs::default());
            }
            SCRATCH.with(|r| {
                d.cmd = pm4::apply(p, &mut r.borrow_mut(), &mut d.ds, read).unwrap_or(None);
            });
        }
    }
    d
}

/// The kept command `e`, as `apply` would apply it on `ds`.
fn entry_done(e: &Entry, l: &List, ds: &DrawState) -> Done {
    let w = l.words(e);
    let mut d = Done { regs: Vec::new(), ds: *ds, cmd: None };
    match e.op {
        Op::Set { space: s, reg, .. } => {
            let s = space(s);
            for (k, &v) in w.iter().enumerate() {
                d.regs.push((sp_id(s), reg + k as u32, v));
                if s == Space::Uconfig && reg + k as u32 == VGT_INDEX_TYPE {
                    d.ds.index_type = v;
                }
            }
        }
        Op::Pairs { space: s, n, .. } => {
            let s = space(s);
            for q in w.chunks_exact(2).take(n as usize) {
                d.regs.push((sp_id(s), q[0] & 0xFFFF, q[1]));
                if s == Space::Uconfig && q[0] & 0xFFFF == VGT_INDEX_TYPE {
                    d.ds.index_type = q[1];
                }
            }
        }
        _ => {
            thread_local! {
                static SCRATCH: std::cell::RefCell<Regs> = std::cell::RefCell::new(Regs::default());
            }
            SCRATCH.with(|r| {
                d.cmd = apply(e, l, &mut r.borrow_mut(), &mut d.ds);
            });
        }
    }
    d
}

/// `DS_TAPE=check`: the reader's packet `p`, at `at` in the range `l` holds, against the kept
/// command there.
pub fn compare(p: &Packet, at: u64, l: &List, ds: &DrawState, read: &mut dyn FnMut(u64, &mut [u32]) -> bool) {
    CHECK[0].fetch_add(1, Relaxed);
    let k = l.entries.partition_point(|e| e.at < at);
    let Some(e) = l.entries.get(k).filter(|e| e.at == at) else {
        CHECK[3].fetch_add(1, Relaxed);
        note(p, at, "no kept command there", String::new());
        return;
    };
    let dwords = 1 + p.payload.len() as u32;
    if e.dwords != dwords {
        CHECK[4].fetch_add(1, Relaxed);
        note(p, at, "a kept command of another length", format!("{} dwords kept, {dwords} in the buffer: {:?}", e.dwords, e.op));
        return;
    }
    let (a, b) = (packet_done(p, ds, read), entry_done(e, l, ds));
    if a == b {
        CHECK[1].fetch_add(1, Relaxed);
    } else {
        CHECK[2].fetch_add(1, Relaxed);
        note(p, at, "different", format!("the buffer's {a:?}; kept {b:?} ({:?})", e.op));
    }
}

fn note(p: &Packet, at: u64, what: &str, more: String) {
    DIFF_OPS[(p.op & 0xFF) as usize].fetch_add(1, Relaxed);
    static N: AtomicU64 = AtomicU64::new(0);
    if N.fetch_add(1, Relaxed) < 40 {
        crate::warn!("half: tape check: packet op {:#x} at {at:#x} ({} payload dwords): {what}{}{more}", p.op, p.payload.len(), if more.is_empty() { "" } else { ": " });
    }
}

/// `DS_TAPE=check`: a range the snapshot lacked (`what`: why the walk wanted it).
pub fn missing(addr: u64, dwords: u32, what: &str) {
    CHECK[5].fetch_add(1, Relaxed);
    static N: AtomicU64 = AtomicU64::new(0);
    if N.fetch_add(1, Relaxed) < 20 {
        crate::warn!("half: tape: the submission's copy lacks the range {addr:#x} ({dwords} dwords) the walk {what}");
    }
}

/// The snapshot's ranges' uncovered dwords, counted once a submission (`DS_TAPE=check`).
pub fn gaps(s: &Snapshot) {
    let g: u64 = s.lists.iter().map(|l| l.gaps as u64).sum();
    CHECK[6].fetch_add(g, Relaxed);
    if !s.unread.is_empty() {
        static N: AtomicU64 = AtomicU64::new(0);
        if N.fetch_add(1, Relaxed) < 10 {
            crate::warn!("half: tape: values the submission's commands keep in the title's memory could not be read: {:x?}", &s.unread[..s.unread.len().min(8)]);
        }
    }
}

/// For the status report.
pub fn status() -> String {
    let c = |i: usize| CHECK[i].load(Relaxed);
    let d = |i: usize| DRIVE[i].load(Relaxed);
    let mut s = String::new();
    if c(0) > 0 || c(5) > 0 {
        let mut ops: Vec<(usize, u64)> = (0..256).map(|o| (o, DIFF_OPS[o].load(Relaxed))).filter(|x| x.1 > 0).collect();
        ops.sort_by_key(|x| std::cmp::Reverse(x.1));
        let ops: Vec<String> = ops.iter().take(12).map(|(o, n)| format!("{o:02x}:{n}")).collect();
        s += &format!(
            "    half: tape check: {} packets compared, {} the same, {} different, {} without a kept command, {} of another length; {} ranges the copy lacked; {} dwords no kept command covered; differences by opcode {}\n",
            c(0),
            c(1),
            c(2),
            c(3),
            c(4),
            c(5),
            c(6),
            if ops.is_empty() { "none".into() } else { ops.join(" ") }
        );
    }
    if d(3) > 0 {
        s += &format!("    half: tape: {} submissions drawn from the kept commands, {} lists, {} commands applied, {} ranges the copy lacked (read from the buffer instead), {} dwords no kept command covered\n", d(3), d(1), d(0), d(2), c(6));
    }
    s
}
