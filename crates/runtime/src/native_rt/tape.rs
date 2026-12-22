//! The engine's commands as it recorded them (`agc::tape`, the new half's direct path) for the
//! current renderer's front end: applied to its register state as the command reader applies
//! packets, and, with `DS_TAPE=check`, compared with the reader's decode packet by packet.
//!
//! `DS_TAPE=1`: the pre-walk takes each submission's kept commands (`shadow::pre_walk_list`) and
//! no command buffer is read back. What still comes from the title's memory is what the console's
//! command processor reads there itself: the pairs of its indirect register writes and the values
//! it fills into reserved register ranges (both copied at the submission), indirect arguments,
//! labels and conditions (read when the work runs, as before).

use agc::tape::{Entry, Op, Snapshot, Space as TSpace};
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

/// The words of a command of a submission taken without the values the title keeps in its own memory
/// (`agc::tape::commands`; `w` what it holds itself): those read there now. The memory a submission names
/// stands until the card is through with it, for this as for the records made of it.
pub fn values<'a>(e: &Entry, w: &'a [u32]) -> &'a [u32] {
    let Some((a, n)) = e.op.titles(e.at) else { return w };
    if n == 0 {
        return &[];
    }
    if a & 3 == 0 && super::shadow::guest_mapped(a, 4 * n as u64) {
        // SAFETY: readable memory of the game's, its words its own to change.
        return unsafe { std::slice::from_raw_parts(a as *const u32, n as usize) };
    }
    static N: AtomicU64 = AtomicU64::new(0);
    if N.fetch_add(1, Relaxed) < 10 {
        crate::warn!("half: tape: {n} words a submission's command keeps in the title's memory at {a:#x} could not be read");
    }
    w
}

/// With `DS_HALF_ALONE_SCAN=check`: the title's values as its submission found them (`w`) and as the scan of it
/// does: how many commands had some, and of how many they were others.
pub static VALUES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

pub fn values_check(e: &Entry, w: &[u32]) {
    let Some((a, n)) = e.op.titles(e.at) else { return };
    VALUES[0].fetch_add(1, Relaxed);
    let now = values(e, &[]);
    if now != w && VALUES[1].fetch_add(1, Relaxed) < 20 {
        let first = now.iter().zip(w).position(|(x, y)| x != y);
        crate::warn!("half: tape: the {n} words at {a:#x} of a command at {:#x} ({:?}) were others when it was submitted, from word {first:?} on", e.at, e.op);
    }
}

/// A kept command (`w`: its words) applied as `pm4::apply` applies its packet: registers into `regs`, draw
/// state into `ds`, and the command it asks of the executor.
pub fn apply(e: &Entry, w: &[u32], regs: &mut Regs, ds: &mut DrawState) -> Option<Command> {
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
        Op::Dispatch { groups, initiator, .. } => Some(Command::Dispatch { groups, initiator }),
        Op::DispatchIndirect { own, offset, addr, initiator } => Some(Command::DispatchIndirect { addr: if own { addr } else { ds.bases[2].wrapping_add(offset as u64) }, initiator }),
        Op::Draw { kind, count, offset, initiator, .. } => {
            if let [lo, hi, size] = *w {
                ds.index_base = lo as u64 | (hi as u64) << 32;
                ds.index_size = size;
            }
            Some(Command::Draw { kind: kind as u32, count, offset, initiator })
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
fn entry_done(e: &Entry, w: &[u32], ds: &DrawState) -> Done {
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
                d.cmd = apply(e, w, &mut r.borrow_mut(), &mut d.ds);
            });
        }
    }
    d
}

/// `DS_TAPE=check`: the reader's packet `p`, at `at` in the range whose kept commands are `l` (each with its
/// words), against the one there.
pub fn compare(p: &Packet, at: u64, l: &[(&Entry, &[u32])], ds: &DrawState, read: &mut dyn FnMut(u64, &mut [u32]) -> bool) {
    CHECK[0].fetch_add(1, Relaxed);
    let k = l.partition_point(|x| x.0.at < at);
    let Some(&(e, w)) = l.get(k).filter(|x| x.0.at == at) else {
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
    let (a, b) = (packet_done(p, ds, read), entry_done(e, w, ds));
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
    s + &inherit_status()
}

/// `DS_TAPE_INHERIT=1` (diagnosis, step 1's question for building commands where the engine records
/// them): which registers a draw or dispatch reads that its own command buffer had not set since
/// it began (state left by the buffers before it), counted on the records' pre-walk of the kept
/// commands. A buffer that sets all it reads can be made into the card's commands as soon as it is
/// recorded; one that leans on another needs that one first.
pub fn inherit_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_TAPE_INHERIT").ok().as_deref() == Some("1"))
}

#[derive(Default)]
struct Inherit {
    /// Per queue, the registers set since its range began: SH, context, uconfig (bit per register).
    written: std::collections::HashMap<u32, [Vec<u64>; 3]>,
    /// Draws and dispatches; those that read an unset register; ranges; ranges with such a read.
    counts: [u64; 4],
    range_had: bool,
    /// The registers read unset, by (space, register): how many draws or dispatches.
    regs: std::collections::HashMap<(u8, u32), u64>,
    /// The same, for the ranges' first draw or dispatch only.
    first: std::collections::HashMap<(u8, u32), u64>,
    first_seen: bool,
}

thread_local! {
    static INHERIT: std::cell::RefCell<Inherit> = std::cell::RefCell::new(Inherit::default());
}

static INHERIT_LINE: parking_lot::Mutex<String> = parking_lot::Mutex::new(String::new());

fn space_index(s: Space) -> usize {
    match s {
        Space::Sh => 0,
        Space::Context => 1,
        Space::Uconfig | Space::Config => 2,
    }
}

fn bits() -> [Vec<u64>; 3] {
    [vec![0; 0x400 / 64], vec![0; 0x400 / 64], vec![0; 0x1000 / 64]]
}

/// A range of the submission begins on `queue`: nothing of it set yet.
pub fn inherit_range(queue: u32) {
    INHERIT.with(|i| {
        let mut i = i.borrow_mut();
        let i = &mut *i;
        i.counts[2] += 1;
        if i.range_had {
            i.counts[3] += 1;
        }
        i.range_had = false;
        i.first_seen = false;
        let w = i.written.entry(queue).or_insert_with(bits);
        for v in w.iter_mut() {
            v.iter_mut().for_each(|x| *x = 0);
        }
    });
}

/// The kept command `e` (`words`: its own) sets these registers on `queue`.
pub fn inherit_wrote(queue: u32, e: &Entry, words: &[u32]) {
    INHERIT.with(|i| {
        let mut i = i.borrow_mut();
        let w = i.written.entry(queue).or_insert_with(bits);
        let mut mark = |s: Space, r: u32| {
            let v = &mut w[space_index(s)];
            if let Some(x) = v.get_mut((r / 64) as usize) {
                *x |= 1 << (r % 64);
            }
        };
        match e.op {
            Op::Set { space: s, reg, .. } => {
                for k in 0..words.len() as u32 {
                    mark(space(s), reg + k);
                }
            }
            Op::Pairs { space: s, n, .. } => {
                for p in words.chunks_exact(2).take(n as usize) {
                    mark(space(s), p[0] & 0xFFFF);
                }
            }
            // (A clear sets every context register; a context put back from its stack too.)
            Op::ClearState => w[1].iter_mut().for_each(|x| *x = !0),
            Op::Private { op: 12, .. } if matches!(words.first(), Some(0 | 2 | 3)) => w[1].iter_mut().for_each(|x| *x = !0),
            _ => {}
        }
    });
}

/// A draw or dispatch on `queue` read these registers (`pm4::take_reads`).
pub fn inherit_reads(queue: u32, reads: &[(Space, u32)]) {
    INHERIT.with(|i| {
        let mut i = i.borrow_mut();
        let i = &mut *i;
        let w = i.written.entry(queue).or_insert_with(bits);
        let mut unset: Vec<(u8, u32)> = reads
            .iter()
            .filter(|&&(s, r)| w[space_index(s)].get((r / 64) as usize).is_some_and(|x| x & (1 << (r % 64)) == 0))
            .map(|&(s, r)| (space_index(s) as u8, r))
            .collect();
        unset.sort_unstable();
        unset.dedup();
        i.counts[0] += 1;
        if !unset.is_empty() {
            i.counts[1] += 1;
            i.range_had = true;
        }
        for &k in &unset {
            *i.regs.entry(k).or_insert(0) += 1;
            if !i.first_seen {
                *i.first.entry(k).or_insert(0) += 1;
            }
        }
        i.first_seen = true;
        if i.counts[0] % 200_000 == 0 {
            let top = |m: &std::collections::HashMap<(u8, u32), u64>| {
                let mut v: Vec<_> = m.iter().map(|(&(s, r), &n)| (n, s, r)).collect();
                v.sort_unstable_by(|a, b| b.cmp(a));
                v.iter().take(24).map(|(n, s, r)| format!("{}{r:#x}:{n}", ["sh", "cx", "uc"][*s as usize])).collect::<Vec<_>>().join(" ")
            };
            *INHERIT_LINE.lock() = format!(
                "    half: tape inherit: {} draws and dispatches, {} of them read registers their buffer had not set; {} ranges, {} with such a read; read unset most: {}; at a range's first draw or dispatch: {}\n",
                i.counts[0],
                i.counts[1],
                i.counts[2],
                i.counts[3],
                top(&i.regs),
                top(&i.first)
            );
        }
    });
}

pub fn inherit_status() -> String {
    INHERIT_LINE.lock().clone()
}
