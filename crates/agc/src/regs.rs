//! The registers the engine's commands set (`tape::Op::Set`, `Op::Pairs`), as the renderer reads
//! them: the command processor's spaces, each by dword index from its base (SH from 0x2C00, context
//! from 0xA000, uconfig from 0xC000; config registers share the uconfig file, as nothing here reads
//! them).

use crate::tape::{Op, Space};

pub struct Regs {
    pub sh: Box<[u32; 0x400]>,
    pub ctx: Box<[u32; 0x400]>,
    pub uconfig: Box<[u32; 0x1000]>,
    /// A number for what the context registers hold: the same whenever they hold the same again, so that what was worked out from them is known again too. (A count of their changes until
    /// 2026-12-25: a pass that goes back and forth between two states, as the engine's decals do, had each worked out anew at every draw.)
    pub content: u64,
}

/// What a context register's value adds to `content`: nothing where it is 0.
#[inline]
fn part(r: usize, v: u32) -> u64 {
    if v == 0 {
        return 0;
    }
    let x = (v as u64 | (r as u64 + 1) << 32).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let x = (x ^ x >> 30).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^ x >> 31
}

impl Default for Regs {
    fn default() -> Regs {
        Regs { sh: Box::new([0; 0x400]), ctx: Box::new([0; 0x400]), uconfig: Box::new([0; 0x1000]), content: 0 }
    }
}

impl Clone for Regs {
    fn clone(&self) -> Regs {
        Regs { sh: self.sh.clone(), ctx: self.ctx.clone(), uconfig: self.uconfig.clone(), content: self.content }
    }
}

impl Regs {
    /// Registers that hold this.
    pub fn of(sh: Box<[u32; 0x400]>, ctx: Box<[u32; 0x400]>, uconfig: Box<[u32; 0x1000]>) -> Regs {
        let mut r = Regs { sh, uconfig, ..Regs::default() };
        r.put_context(ctx);
        r
    }

    fn file(&mut self, s: Space) -> &mut [u32] {
        match s {
            Space::Sh => &mut self.sh[..],
            Space::Context => &mut self.ctx[..],
            Space::Uconfig | Space::Config => &mut self.uconfig[..],
        }
    }

    /// Registers from `reg` on set to `words` (those past the file's end are not kept).
    #[inline]
    pub fn set(&mut self, s: Space, reg: u32, words: &[u32]) {
        let f = self.file(s);
        let at = (reg as usize).min(f.len());
        let n = words.len().min(f.len() - at);
        let (to, from) = (&mut f[at..at + n], &words[..n]);
        // (Most are set to what they hold.)
        if s == Space::Context {
            if to == from {
                return;
            }
            let mut c = 0;
            for (k, (a, &b)) in to.iter_mut().zip(from).enumerate() {
                if *a != b {
                    c ^= part(at + k, *a) ^ part(at + k, b);
                    *a = b;
                }
            }
            self.content ^= c;
        } else if let ([a], [b]) = (&mut *to, from) {
            *a = *b;
        } else {
            to.copy_from_slice(from);
        }
    }

    /// {register, value} pairs (the register's index in the low half of the first word).
    pub fn pairs(&mut self, s: Space, w: &[u32]) {
        let context = s == Space::Context;
        let f = self.file(s);
        let mut c = 0;
        for p in w.chunks_exact(2) {
            let at = (p[0] & 0xFFFF) as usize;
            if let Some(r) = f.get_mut(at) && *r != p[1] {
                if context {
                    c ^= part(at, *r) ^ part(at, p[1]);
                }
                *r = p[1];
            }
        }
        self.content ^= c;
    }

    /// Registers a list of them sets, with its words (`Op::Pairs`, `Op::Regs`, `Op::Bound`). False: it is another command, or one cut short.
    #[inline]
    pub fn listed(&mut self, op: Op, w: &[u32]) -> bool {
        match op {
            Op::Pairs { space, n, .. } => self.pairs(space, &w[..(2 * n as usize).min(w.len())]),
            Op::Regs { space, .. } => self.pairs(space, w),
            Op::Bound(_) => {
                let Some((_, [cx, uc, sh])) = crate::tape::bound(w) else { return false };
                self.pairs(Space::Context, cx);
                self.pairs(Space::Uconfig, uc);
                self.pairs(Space::Sh, sh);
            }
            _ => return false,
        }
        true
    }

    /// All context registers as they were kept.
    pub fn put_context(&mut self, c: Box<[u32; 0x400]>) {
        self.content = c.iter().enumerate().fold(0, |h, (k, &v)| h ^ part(k, v));
        self.ctx = c;
    }

    pub fn get(&self, s: Space, reg: u32) -> u32 {
        let f: &[u32] = match s {
            Space::Sh => &self.sh[..],
            Space::Context => &self.ctx[..],
            Space::Uconfig | Space::Config => &self.uconfig[..],
        };
        f.get(reg as usize).copied().unwrap_or(0)
    }

    /// The context registers back to their cleared values (`Op::ClearState`).
    pub fn clear_state(&mut self, defaults: &[(u32, u32)]) {
        self.content = 0;
        self.ctx.fill(0);
        for &(r, v) in defaults {
            self.set(Space::Context, r, &[v]);
        }
    }

    /// The compute program the next dispatch runs, as its registers name it.
    #[inline]
    pub fn compute(&self) -> ComputeRegs {
        let s = &self.sh;
        let lo = s[sh::COMPUTE_PGM_LO as usize] as u64;
        let hi = s[sh::COMPUTE_PGM_HI as usize] as u64;
        let user = s[sh::COMPUTE_USER_DATA_0 as usize..sh::COMPUTE_USER_DATA_0 as usize + 16].try_into().unwrap();
        ComputeRegs {
            address: lo << 8 | (hi & 0xFF) << 40,
            rsrc2: s[sh::COMPUTE_PGM_RSRC2 as usize],
            // (NUM_THREAD_FULL has 16 bits. Ten were read until 2026-12-22: a group of 1,024 threads came out as one of none, and
            // the particles' lists were sorted and emptied in part.)
            threads: [0, 1, 2].map(|k| s[sh::COMPUTE_NUM_THREAD_X as usize + k] & 0xFFFF),
            user,
        }
    }
}

/// A compute dispatch's program and its registers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ComputeRegs {
    /// The program's address (COMPUTE_PGM_LO bits 39-8, COMPUTE_PGM_HI bits 47-40).
    pub address: u64,
    /// User SGPR count (bits 1-5), the thread group's enables.
    pub rsrc2: u32,
    /// Threads in a group, per dimension.
    pub threads: [u32; 3],
    pub user: [u32; 16],
}

impl ComputeRegs {
    /// User SGPRs the program receives (COMPUTE_PGM_RSRC2.USER_SGPR, at most 16).
    pub fn user_sgprs(&self) -> u16 {
        ((self.rsrc2 >> 1) & 0x1F).min(16) as u16
    }
}

/// SH registers, by dword index from 0x2C00.
pub mod sh {
    pub const COMPUTE_NUM_THREAD_X: u32 = 0x207;
    pub const COMPUTE_PGM_LO: u32 = 0x20C;
    pub const COMPUTE_PGM_HI: u32 = 0x20D;
    pub const COMPUTE_PGM_RSRC2: u32 = 0x213;
    pub const COMPUTE_USER_DATA_0: u32 = 0x240;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_dispatch_reads_its_program_and_user_data() {
        let mut r = Regs::default();
        r.set(Space::Sh, sh::COMPUTE_PGM_LO, &[0x0800_0000, 0x10]);
        r.set(Space::Sh, sh::COMPUTE_NUM_THREAD_X, &[64, 1, 1]);
        r.set(Space::Sh, sh::COMPUTE_PGM_RSRC2, &[4 << 1]);
        r.pairs(Space::Sh, &[sh::COMPUTE_USER_DATA_0, 7, sh::COMPUTE_USER_DATA_0 + 3, 9]);
        let c = r.compute();
        assert_eq!(c.address, 0x10_0800_0000_00);
        assert_eq!(c.threads, [64, 1, 1]);
        assert_eq!(c.user_sgprs(), 4);
        assert_eq!(&c.user[..4], &[7, 0, 0, 9]);
        r.set(Space::Sh, sh::COMPUTE_NUM_THREAD_X, &[1024 | 0x0400_0000, 1, 1]);
        assert_eq!(r.compute().threads, [1024, 1, 1]);
    }

    #[test]
    fn only_another_value_changes_the_context() {
        let mut r = Regs::default();
        r.set(Space::Context, 5, &[1, 2]);
        let n = r.content;
        r.set(Space::Context, 5, &[1, 2]);
        r.set(Space::Sh, 5, &[7]);
        r.pairs(Space::Context, &[6, 2, 0x3FF, 0]);
        // (Past the file's end nothing is kept.)
        r.set(Space::Context, 0x3FF, &[0, 9]);
        r.set(Space::Context, 0x7FF, &[3]);
        assert_eq!(r.content, n);
        r.pairs(Space::Context, &[6, 3]);
        let m = r.content;
        assert_eq!((m != n, r.get(Space::Context, 6)), (true, 3));
        r.set(Space::Context, 0x3FF, &[4, 9]);
        assert_eq!((r.content != m && r.content != n, r.get(Space::Context, 0x3FF)), (true, 4));
        // (Back to what it held: the same number again, whichever way it came there.)
        r.pairs(Space::Context, &[0x3FF, 0]);
        assert_eq!(r.content, m);
        r.set(Space::Context, 5, &[1, 2]);
        assert_eq!(r.content, n);
        // (Two registers with their values the other way round are something else.)
        let of = |l: &[u32]| {
            let mut r = Regs::default();
            r.pairs(Space::Context, l);
            r.content
        };
        assert!(of(&[1, 5, 2, 7]) != of(&[1, 7, 2, 5]) && of(&[1, 5, 2, 7]) == of(&[2, 7, 1, 5]));
        r.clear_state(&[(1, 1)]);
        assert_eq!(r.content, of(&[1, 1]));
        assert_eq!(Regs::of(r.sh.clone(), r.ctx.clone(), r.uconfig.clone()).content, r.content);
    }
}
