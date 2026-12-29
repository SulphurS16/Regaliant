//! The sound engine's work on threads of its own.
//!
//! The game makes its sound in pieces of 256 samples, 5.3 ms each. For each its sound engine puts lists of small tasks into a queue (`NCATaskQueue::QueueJob` 0x8c3c60: voices decoded, filtered, put into the
//! field around the player, the reverbs, the mix), and one job of the job system goes through the lists as long as there are any (`ProcessJobArray` 0x8ce740), which is always. For a list of five tasks and more it
//! puts a second job into the job system to share it (0x8cee50), and when it is through it waits until that one is **over**, whether it ever had anything to do or not. The console has a processor thread for each of the
//! game's thirteen job workers, so somebody takes such a job up at once. On a PC with eight threads it stands in line behind the picture's jobs, the sound's own job gives its worker away while it waits and stands
//! in line again to go on, and Windows gives its thread no more time than any of the picture's. In 3-1's prison and in the Phalanx' fight that left the sound short for minutes: a tester's log says 13 of 79 minutes
//! silent, a thousandth of a second here and there, heard as crackling (2026-12-28; the same with this program kept to eight threads of a Ryzen 9 5900X: 2,719 gaps in 165 s).
//!
//! What orders the next piece is a clock: `ncaPumpThread` (0x1ddbc00) wakes every few milliseconds, sees how much room there is and queues the first list of so many pieces, each piece queueing the next one's. It is the
//! one thread to which the game gives the console's highest priority (256, all others have 700). In line with everybody else it woke 20 to 40 ms late, and so did the job that `QueueJob` asks for when nobody is at the
//! queue (2026-12-29: 3-1 on 8 threads with eight other busy programs, 56 gaps in 98 s, the sound's thread waiting to be called before every one of them). So that thread goes first too (`thread::first`), and a list
//! that comes to an idle queue calls ours at once (`queue`).
//!
//! So the lists are gone through by a thread of ours that goes before all of the picture's (`line`), another one helps with them (`Crew`), and nobody waits for one that hasn't begun. None of the tasks asks anything
//! of the job system or of the thread it is on (read through, 73 functions). Two at once is what the engine is made for: a task that mixes takes a workspace from a list that holds two (0x1de41f0; a third finds none
//! and writes to address 0). What the console's sound chip did beside them, the reverb, is beside them here too (`hle::libs::acm`).

use crate::own::rd;
use parking_lot::{Condvar, Mutex};
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU32, AtomicU64, Ordering::*};

crate::own::own! {
    sound_lists(also): 0x8ce740, fn(u64), lists;
    sound_queue(also): 0x8c3c60, fn(u64, u32, u64, u32, f32), queue;
}

/// The functions for each kind of task.
const KINDS: u64 = 0x278_A020;
/// The queue: whether somebody goes through it (a byte), its lock, the lists to come and those in hand (each: where they begin, where they end, room, whose memory it is).
const LOCK: u64 = 0x8;
const COME: u64 = 0x18;
const HAND: u64 = 0x40;
/// A list: how many tasks, where they lie. A task: its kind.
const LIST: u64 = 0x18;
const TASKS: u64 = 0x10;
const TASK: u64 = 0x18;
const KIND: u64 = 0x10;

/// How many threads go through the lists: two, no more (`DS_SOUND_THREADS=1`: one alone; `0`: the game's own jobs, to compare).
fn threads() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("DS_SOUND_THREADS").ok().and_then(|v| v.trim().parse::<usize>().ok()).map_or(2, |n| n.min(2)))
}
pub fn wanted() -> bool {
    threads() > 0
}

/// One queue's thread.
struct Line {
    queue: u64,
    called: Mutex<bool>,
    calls: Condvar,
}
static LINES: Mutex<Vec<&'static Line>> = Mutex::new(Vec::new());

/// Lists gone through, those shared, tasks, tasks done by the helper, nanoseconds in lists, nanoseconds waited for the helper at a list's end.
static STATS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

pub fn status() -> String {
    let n = |i: usize| STATS[i].load(Relaxed);
    if n(0) == 0 {
        return String::new();
    }
    format!("    sound: {} lists of tasks ({} shared), {} tasks ({} by the helper), {:.0} us a list, {} ms waited for it\n", n(0), n(1), n(2), n(3), n(4) as f64 / 1e3 / n(0) as f64, n(5) / 1_000_000)
}

/// In place of the job that goes through a queue: its thread is called, and the job is over.
extern "sysv64" fn lists(queue: u64) {
    if wanted()
        && let Some(l) = line_of(queue)
    {
        *l.called.lock() = true;
        l.calls.notify_one();
        return;
    }
    if let Some(f) = own::sound_lists() {
        f(queue);
    }
}

/// In place of `QueueJob`: a list goes into the queue as the game puts it there, and where nobody was at the queue our thread is called.
extern "sysv64" fn queue(q: u64, count: u32, tasks: u64, what: u32, weight: f32) {
    if wanted()
        && let Some(l) = line_of(q)
    {
        // SAFETY: the game's own queue.
        let put = unsafe { put(q, count, tasks, what, weight) };
        if put == Put::Idle {
            *l.called.lock() = true;
            l.calls.notify_one();
        }
        if put != Put::Full {
            return;
        }
    }
    if let Some(f) = own::sound_queue() {
        f(q, count, tasks, what, weight);
    }
}

#[derive(PartialEq, Debug)]
enum Put {
    /// Somebody is at the queue and comes to it.
    Busy,
    /// Nobody was: it is in hand now, for whoever is called.
    Idle,
    /// Not put: the game makes room and puts it itself (its job calls us then).
    Full,
}

/// One more list into a queue, its words changed under its lock as the game's own `QueueJob` changes them.
unsafe fn put(q: u64, count: u32, tasks: u64, what: u32, weight: f32) -> Put {
    // SAFETY: the caller's queue.
    unsafe {
        hold(q);
        let end = rd::<u64>(q + COME + 8);
        let r = if end >= rd::<u64>(q + COME + 0x10) {
            Put::Full
        } else {
            std::ptr::write_volatile(end as *mut [u32; 2], [count, what]);
            std::ptr::write_volatile((end + 8) as *mut f32, weight);
            std::ptr::write_volatile((end + TASKS) as *mut u64, tasks);
            std::ptr::write_volatile((q + COME + 8) as *mut u64, end + LIST);
            if rd::<u8>(q) != 0 {
                Put::Busy
            } else {
                let (hand, come) = (words(q + HAND), words(q + COME));
                put_words(q + HAND, come);
                put_words(q + COME, hand);
                std::ptr::write_volatile(q as *mut u8, 1);
                Put::Idle
            }
        };
        cell(q + LOCK).store(0, Release);
        r
    }
}

fn line_of(queue: u64) -> Option<&'static Line> {
    let mut g = LINES.lock();
    if let Some(l) = g.iter().find(|l| l.queue == queue) {
        return Some(l);
    }
    // (The game has one. More than a few would be something else than what was read.)
    if g.len() >= 4 {
        return None;
    }
    let l: &'static Line = Box::leak(Box::new(Line { queue, called: Mutex::new(false), calls: Condvar::new() }));
    let name = if g.is_empty() { "sound".to_string() } else { format!("sound {}", g.len() + 1) };
    if let Err(e) = begin(&name, move || {
        loop {
            {
                let mut c = l.called.lock();
                while !*c {
                    l.calls.wait(&mut c);
                }
                *c = false;
            }
            // SAFETY: the game's own queue, which nobody else goes through (its first byte says so until this is done).
            unsafe { go_through(l.queue) };
        }
    }) {
        crate::warn!("sound: no thread of its own ({e}): the game's jobs go on with it");
        return None;
    }
    crew();
    crate::info!("sound: the engine's lists at {queue:#x} go through {} thread(s) of their own", threads());
    g.push(l);
    Some(l)
}

/// A thread that runs the game's code and goes before all others of the program: little work each time, but late work is heard.
pub fn begin(name: &str, f: impl FnOnce() + Send + 'static) -> std::io::Result<()> {
    let t = crate::thread::new_thread(name, 0, 0, 1 << 20, 0);
    crate::thread::spawn_host(
        name,
        2 << 20,
        Box::new(move || {
            crate::thread::enter(t);
            urgent();
            f();
        }),
    )
}

/// The calling thread goes first, and counts numbers too small to be heard as none: a sound that dies away is full of them, and each costs the processor a hundred times as long as any other.
pub fn urgent() {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_TIME_CRITICAL};
    // SAFETY: this thread's own settings.
    unsafe {
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_TIME_CRITICAL);
        let mut v = 0u32;
        std::arch::asm!("stmxcsr [{}]", in(reg) &mut v, options(nostack));
        v |= 0x8040;
        std::arch::asm!("ldmxcsr [{}]", in(reg) &v, options(nostack));
    }
}

fn cell(a: u64) -> &'static AtomicI64 {
    // SAFETY: a word of the game's queue, which stays for as long as the game runs.
    unsafe { &*(a as *const AtomicI64) }
}

/// A queue's lock, taken as the game takes it.
fn hold(q: u64) {
    let lock = cell(q + LOCK);
    let mut tries = 0u32;
    while lock.compare_exchange(0, -1, Acquire, Relaxed).is_err() {
        // (Whoever holds it may be waiting for a processor.)
        tries += 1;
        if tries % 256 == 0 { crate::thread::short_sleep(std::time::Duration::from_micros(50)) } else { std::hint::spin_loop() }
    }
}
unsafe fn words(a: u64) -> [u64; 5] {
    // SAFETY: five words of a queue, which stays for as long as the game runs.
    std::array::from_fn(|i| unsafe { rd::<u64>(a + 8 * i as u64) })
}
unsafe fn put_words(a: u64, w: [u64; 5]) {
    // SAFETY: as above.
    w.iter().enumerate().for_each(|(i, w)| unsafe { std::ptr::write_volatile((a + 8 * i as u64) as *mut u64, *w) });
}

/// All lists of a queue, those that come meanwhile too. (As the game's own job, 0x8ce740.)
unsafe fn go_through(q: u64) {
    unsafe {
        loop {
            let (mut at, end) = (rd::<u64>(q + HAND), rd::<u64>(q + HAND + 8));
            while at < end {
                go(rd::<u64>(at + TASKS), rd::<u32>(at));
                at += LIST;
            }
            hold(q);
            let (mut hand, come) = (words(q + HAND), words(q + COME));
            hand[1] = hand[0];
            let more = come[0] != come[1];
            if more {
                put_words(q + HAND, come);
                put_words(q + COME, hand);
            } else {
                put_words(q + HAND, hand);
                std::ptr::write_volatile(q as *mut u8, 0);
            }
            cell(q + LOCK).store(0, Release);
            if !more {
                return;
            }
        }
    }
}

unsafe fn one(task: u64) {
    // SAFETY: a task of the game's, by the function it has for its kind.
    unsafe {
        let f = rd::<u64>(crate::own::base() + KINDS + 8 * rd::<u32>(task + KIND) as u64);
        std::mem::transmute::<u64, extern "sysv64" fn(u64)>(f)(task);
    }
    crate::hle::rest_wide();
}

/// One list after another, each shared.
#[derive(Default)]
struct Crew {
    /// The list in hand: which one (its upper half), the next task of it to do (`SHUT`: none any more).
    next: AtomicU64,
    tasks: AtomicU64,
    count: AtomicU32,
    done: AtomicU32,
    /// Which list the helper was called to last.
    call: Mutex<u32>,
    calls: Condvar,
    /// Whoever called them waits for the last tasks.
    waits: AtomicBool,
    over: Mutex<()>,
    overs: Condvar,
    /// One at a time (the game has one queue).
    taken: Mutex<()>,
}
const SHUT: u64 = 0xFFFF_FFFF;

fn crew() -> &'static Crew {
    static CREW: std::sync::OnceLock<&'static Crew> = std::sync::OnceLock::new();
    CREW.get_or_init(|| {
        let c: &'static Crew = Box::leak(Box::new(Crew { next: AtomicU64::new(SHUT), ..Crew::default() }));
        if threads() > 1 {
            let r = begin("sound helper", move || {
                let mut last = 0;
                loop {
                    {
                        let mut g = c.call.lock();
                        while *g == last {
                            c.calls.wait(&mut g);
                        }
                        last = *g;
                    }
                    c.help();
                }
            });
            if let Err(e) = r {
                crate::warn!("sound: no helper ({e})");
            }
        }
        c
    })
}

impl Crew {
    /// The next task of the list in hand, if any is left.
    fn take(&self) -> Option<u64> {
        let mut n = self.next.load(Acquire);
        loop {
            // (Both are the list's as long as its number is still there when a task is taken: they change only while it is shut.)
            let (tasks, count) = (self.tasks.load(Relaxed), self.count.load(Relaxed));
            let i = n & SHUT;
            if i == SHUT || i as u32 >= count {
                return None;
            }
            match self.next.compare_exchange_weak(n, n + 1, AcqRel, Acquire) {
                Ok(_) => return Some(tasks + TASK * i),
                Err(now) => n = now,
            }
        }
    }
    fn did(&self) {
        if self.done.fetch_add(1, SeqCst) + 1 == self.count.load(Relaxed) && self.waits.load(SeqCst) {
            let _g = self.over.lock();
            self.overs.notify_one();
        }
    }
    fn help(&self) {
        while let Some(t) = self.take() {
            STATS[3].fetch_add(1, Relaxed);
            // SAFETY: a task of the list in hand, taken by nobody else.
            unsafe { one(t) };
            self.did();
        }
    }
    /// A list, with the helper. Back when all of it is done.
    unsafe fn share(&self, tasks: u64, count: u32) {
        let _one = self.taken.lock();
        self.tasks.store(tasks, Relaxed);
        self.count.store(count, Relaxed);
        self.done.store(0, Relaxed);
        let number = (self.next.load(Relaxed) >> 32).wrapping_add(1) & 0xFFFF_FFFF;
        self.next.store(number << 32, Release);
        {
            let mut g = self.call.lock();
            *g = g.wrapping_add(1);
        }
        self.calls.notify_one();
        while let Some(t) = self.take() {
            // SAFETY: as in `help`.
            unsafe { one(t) };
            self.did();
        }
        self.next.store(number << 32 | SHUT, Release);
        // (Only for tasks somebody has begun.)
        let all = || self.done.load(SeqCst) >= count;
        let t = std::time::Instant::now();
        for _ in 0..2000 {
            if all() {
                break;
            }
            std::hint::spin_loop();
        }
        if !all() {
            self.waits.store(true, SeqCst);
            let mut g = self.over.lock();
            while !all() {
                self.overs.wait_for(&mut g, std::time::Duration::from_millis(2));
            }
            drop(g);
            self.waits.store(false, SeqCst);
        }
        STATS[5].fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
    }
}

unsafe fn go(tasks: u64, count: u32) {
    let t = std::time::Instant::now();
    // (The game shares lists of five and more.)
    if count >= 3 && threads() > 1 {
        STATS[1].fetch_add(1, Relaxed);
        // SAFETY: a list of the game's.
        unsafe { crew().share(tasks, count) };
    } else {
        for i in 0..count as u64 {
            // SAFETY: as above.
            unsafe { one(tasks + TASK * i) };
        }
    }
    STATS[0].fetch_add(1, Relaxed);
    STATS[2].fetch_add(count as u64, Relaxed);
    STATS[4].fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A queue as the game has it: a list that comes to an idle one is in hand at once and the queue somebody's, the next one waits its turn, and one without room is left to the game with nothing changed.
    #[test]
    fn a_list_goes_into_the_queue_as_the_game_puts_it() {
        let (come, hand) = ([0u64; 6], [0u64; 6]);
        let (c, h) = (come.as_ptr() as u64, hand.as_ptr() as u64);
        let mut q = [0u64; 13];
        (q[3], q[4], q[5], q[6], q[7]) = (c, c, c + 2 * LIST, 11, 12);
        (q[8], q[9], q[10], q[11], q[12]) = (h, h, h + LIST, 21, 22);
        let at = q.as_mut_ptr() as u64;
        // SAFETY: a queue of this test's own, laid out as the game's.
        unsafe {
            assert_eq!(put(at, 5, 0x1234, 7, 1.5), Put::Idle);
            assert_eq!(words(at + HAND), [c, c + LIST, c + 2 * LIST, 11, 12]);
            assert_eq!(words(at + COME), [h, h, h + LIST, 21, 22]);
            assert_eq!((rd::<u8>(at), rd::<u64>(at + LOCK)), (1, 0));
            assert_eq!((rd::<u32>(c), rd::<u32>(c + 4), rd::<f32>(c + 8), rd::<u64>(c + TASKS)), (5, 7, 1.5, 0x1234));
            assert_eq!(put(at, 6, 0x5678, 8, 2.5), Put::Busy);
            assert_eq!((words(at + HAND)[1], words(at + COME)[1]), (c + LIST, h + LIST));
            assert_eq!((rd::<u32>(h), rd::<u32>(h + 4), rd::<f32>(h + 8), rd::<u64>(h + TASKS)), (6, 8, 2.5, 0x5678));
            let before = (words(at + HAND), words(at + COME));
            assert_eq!(put(at, 9, 1, 1, 1.0), Put::Full);
            assert_eq!((before, rd::<u64>(at + LOCK)), ((words(at + HAND), words(at + COME)), 0));
        }
    }

    /// Lists of all lengths, one after another as quickly as it goes, with helpers that come early, late or never: every task once, and none left when the list is said to be done.
    #[test]
    fn every_task_of_a_list_is_done_once() {
        static DID: [AtomicU32; 64] = [const { AtomicU32::new(0) }; 64];
        static ON: AtomicBool = AtomicBool::new(true);
        let c: &'static Crew = Box::leak(Box::new(Crew { next: AtomicU64::new(SHUT), ..Crew::default() }));
        // (A task here is only its place: `TASK` bytes each from 0 on.)
        let work = |t: u64| {
            DID[(t / TASK) as usize].fetch_add(1, Relaxed);
            for _ in 0..(t % 7) * 20 {
                std::hint::spin_loop();
            }
        };
        let helpers: Vec<_> = (0..3)
            .map(|_| {
                std::thread::spawn(move || {
                    while ON.load(Relaxed) {
                        while let Some(t) = c.take() {
                            work(t);
                            c.did();
                        }
                        std::hint::spin_loop();
                    }
                })
            })
            .collect();
        for round in 0..20_000u32 {
            let count = 1 + round % 40;
            DID.iter().for_each(|d| d.store(0, Relaxed));
            c.tasks.store(0, Relaxed);
            c.count.store(count, Relaxed);
            c.done.store(0, Relaxed);
            let number = (c.next.load(Relaxed) >> 32).wrapping_add(1) & 0xFFFF_FFFF;
            c.next.store(number << 32, Release);
            while let Some(t) = c.take() {
                work(t);
                c.did();
            }
            c.next.store(number << 32 | SHUT, Release);
            while c.done.load(Acquire) < count {
                std::hint::spin_loop();
            }
            assert!(DID.iter().enumerate().all(|(i, d)| d.load(Relaxed) == ((i as u32) < count) as u32), "round {round}");
        }
        ON.store(false, Relaxed);
        helpers.into_iter().for_each(|h| h.join().unwrap());
    }
}
