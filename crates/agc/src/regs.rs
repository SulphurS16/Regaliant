//! The registers the engine's commands set (`tape::Op::Set`, `Op::Pairs`), as the renderer reads
//! them: the command processor's spaces, each by dword index from its base (SH from 0x2C00, context
//! from 0xA000, uconfig from 0xC000; config registers share the uconfig file, as nothing here reads
//! them).

use crate::tape::Space;

pub struct Regs {
    pub sh: Box<[u32; 0x400]>,
    pub ctx: Box<[u32; 0x400]>,
    pub uconfig: Box<[u32; 0x1000]>,
}

impl Default for Regs {
    fn default() -> Regs {
        Regs { sh: Box::new([0; 0x400]), ctx: Box::new([0; 0x400]), uconfig: Box::new([0; 0x1000]) }
    }
}

impl Clone for Regs {
    fn clone(&self) -> Regs {
        Regs { sh: self.sh.clone(), ctx: self.ctx.clone(), uconfig: self.uconfig.clone() }
    }
}

impl Regs {
    fn file(&mut self, s: Space) -> &mut [u32] {
        match s {
            Space::Sh => &mut self.sh[..],
            Space::Context => &mut self.ctx[..],
            Space::Uconfig | Space::Config => &mut self.uconfig[..],
        }
    }

    /// Registers from `reg` on set to `words` (those past the file's end are not kept).
    pub fn set(&mut self, s: Space, reg: u32, words: &[u32]) {
        let f = self.file(s);
        for (k, &v) in words.iter().enumerate() {
            if let Some(r) = f.get_mut(reg as usize + k) {
                *r = v;
            }
        }
    }

    /// {register, value} pairs (the register's index in the low half of the first word).
    pub fn pairs(&mut self, s: Space, w: &[u32]) {
        let f = self.file(s);
        for p in w.chunks_exact(2) {
            if let Some(r) = f.get_mut((p[0] & 0xFFFF) as usize) {
                *r = p[1];
            }
        }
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
        self.ctx.fill(0);
        for &(r, v) in defaults {
            if let Some(x) = self.ctx.get_mut(r as usize) {
                *x = v;
            }
        }
    }

    /// The compute program the next dispatch runs, as its registers name it.
    pub fn compute(&self) -> ComputeRegs {
        let s = &self.sh;
        let lo = s[sh::COMPUTE_PGM_LO as usize] as u64;
        let hi = s[sh::COMPUTE_PGM_HI as usize] as u64;
        let mut user = [0u32; 16];
        user.copy_from_slice(&s[sh::COMPUTE_USER_DATA_0 as usize..sh::COMPUTE_USER_DATA_0 as usize + 16]);
        ComputeRegs {
            address: lo << 8 | (hi & 0xFF) << 40,
            rsrc1: s[sh::COMPUTE_PGM_RSRC1 as usize],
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
    pub rsrc1: u32,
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
    pub const COMPUTE_PGM_RSRC1: u32 = 0x212;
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
}
