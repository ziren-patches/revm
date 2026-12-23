//! Random frames weighted to the opcodes the in-line loop runs and to the edges at which an
//! arm must leave to the table: stack depths 0, 1, 1023 and 1024, jumps to a `JUMPDEST`, into
//! push data, to another opcode and past the end, code that ends inside a `PUSH` or a fused
//! pattern, memory offsets that are unaligned, expand the memory or exceed a word, shifts and
//! sign extensions at and past their bounds, and `PUSH4` values around the field modulus.

use crate::{Case, Spec};

/// SplitMix64.
pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    pub fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }

    pub fn chance(&mut self, num: u64, den: u64) -> bool {
        self.below(den) < num
    }

    pub fn pick<T: Copy>(&mut self, items: &[T]) -> T {
        items[self.below(items.len() as u64) as usize]
    }
}

fn be(limbs: [u64; 4]) -> [u8; 32] {
    let mut out = [0u8; 32];
    for i in 0..4 {
        out[32 - 8 * (i + 1)..32 - 8 * i].copy_from_slice(&limbs[i].to_be_bytes());
    }
    out
}

fn small(v: u64) -> [u8; 32] {
    be([v, 0, 0, 0])
}

fn power(bit: u64) -> [u64; 4] {
    let mut l = [0u64; 4];
    l[(bit / 64) as usize] = 1 << (bit % 64);
    l
}

fn sub_one(mut l: [u64; 4]) -> [u64; 4] {
    for limb in l.iter_mut() {
        let (v, borrow) = limb.overflowing_sub(1);
        *limb = v;
        if !borrow {
            break;
        }
    }
    l
}

fn add_small(mut l: [u64; 4], v: u64) -> [u64; 4] {
    let mut carry = v;
    for limb in l.iter_mut() {
        let (s, c) = limb.overflowing_add(carry);
        *limb = s;
        carry = c as u64;
    }
    l
}

/// Values that sit on the bounds the arms test: memory offsets, shift amounts, byte
/// indices, the field modulus, a word, two words.
const EDGES: [u64; 40] = [
    0,
    1,
    2,
    3,
    4,
    5,
    7,
    8,
    15,
    16,
    29,
    30,
    31,
    32,
    33,
    63,
    64,
    65,
    95,
    96,
    128,
    248,
    255,
    256,
    257,
    1023,
    1024,
    4095,
    4096,
    0xffff,
    0x1_0000,
    0x10_0000,
    0x7eff_ffff,
    0x7f00_0000,
    0x7f00_0001,
    0x8000_0000,
    0xffff_ffe0,
    0xffff_ffff,
    0x1_0000_0000,
    0xffff_ffff_ffff_ffff,
];

/// A word near an edge of one of the operations.
pub fn word(rng: &mut Rng) -> [u8; 32] {
    let random = [rng.next(), rng.next(), rng.next(), rng.next()];
    match rng.below(16) {
        0 | 1 | 2 => small(rng.pick(&EDGES)),
        3 | 4 => small(rng.below(300)),
        5 => be(power(rng.below(256))),
        6 => be(sub_one(power(rng.below(256)))),
        7 => be(add_small(power(rng.below(256)), 1)),
        8 => be(add_small(power(32 + rng.below(224)), rng.pick(&EDGES) & 0xffff_ffff)),
        9 => be([u64::MAX; 4]),
        10 => be(add_small(sub_one(power(255)), rng.below(3))),
        11 => {
            let mut l = [u64::MAX; 4];
            l[0] = u64::MAX - rng.below(300);
            be(l)
        }
        12 => {
            let bits = rng.below(257);
            let mut l = random;
            for i in 0..4 {
                let lo = 64 * i as u64;
                if bits <= lo {
                    l[i] = 0;
                } else if bits < lo + 64 {
                    l[i] &= (1u64 << (bits - lo)) - 1;
                }
            }
            be(l)
        }
        13 => small(rng.next() & 0xffff_ffff),
        _ => be(random),
    }
}

const SPECS: [Spec; 20] = [
    Spec::Osaka,
    Spec::Osaka,
    Spec::Osaka,
    Spec::Osaka,
    Spec::Osaka,
    Spec::Osaka,
    Spec::Osaka,
    Spec::Osaka,
    Spec::Prague,
    Spec::Prague,
    Spec::Prague,
    Spec::Prague,
    Spec::Cancun,
    Spec::Cancun,
    Spec::Cancun,
    Spec::Shanghai,
    Spec::Shanghai,
    Spec::Shanghai,
    Spec::Paris,
    Spec::London,
];

/// The opcodes with an arm in the loop, the fused ones and `JUMPDEST` apart.
const ARMS: [u8; 62] = [
    0x50, 0x5f, 0x01, 0x03, 0x16, 0x17, 0x18, 0x12, 0x13, 0x1b, 0x1c, 0x1d, 0x19, 0x0b, 0x02, 0x10,
    0x11, 0x14, 0x15, 0x51, 0x52, 0x80, 0x81, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8a,
    0x8b, 0x8c, 0x8d, 0x8e, 0x8f, 0x90, 0x91, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a,
    0x9b, 0x9c, 0x9d, 0x9e, 0x9f, 0x56, 0x57, 0x5b, 0x35, 0x36, 0x34, 0x33, 0x3d, 0x5a,
];

/// Opcodes that need no host and leave through the table.
const TABLE: [u8; 40] = [
    0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x1a, 0x1e, 0x20, 0x30, 0x32, 0x33, 0x34, 0x35, 0x36,
    0x37, 0x38, 0x39, 0x3a, 0x3d, 0x3e, 0x41, 0x42, 0x43, 0x44, 0x45, 0x46, 0x48, 0x4a, 0x53, 0x58,
    0x59, 0x5a, 0x5e, 0x5c, 0x5d, 0xa0, 0xa1, 0x49,
];

const COMPARE: [u8; 6] = [0x10, 0x11, 0x14, 0x15, 0x12, 0x13];

struct Builder<'a> {
    rng: &'a mut Rng,
    code: Vec<u8>,
    /// The positions of the immediates that take a jump target, and their widths.
    targets: Vec<(usize, usize)>,
}

impl Builder<'_> {
    fn push_bytes(&mut self, bytes: &[u8]) {
        assert!((1..=32).contains(&bytes.len()));
        self.code.push(0x5f + bytes.len() as u8);
        self.code.extend_from_slice(bytes);
    }

    /// A push of `value` by the shortest `PUSH`, or by a random longer one.
    fn push_word(&mut self, value: [u8; 32]) {
        let lead = value.iter().take_while(|b| **b == 0).count().min(31);
        let width = 32 - lead;
        let width = if self.rng.chance(1, 4) { width + self.rng.below(33 - width as u64) as usize } else { width };
        if width == 1 && value[31] == 0 && self.rng.chance(1, 2) {
            self.code.push(0x5f);
        } else {
            self.push_bytes(&value[32 - width..]);
        }
    }

    fn push_small(&mut self, v: u64) {
        self.push_word(small(v));
    }

    /// A push of a jump target by `PUSH<width>`, filled in once the code is laid out.
    fn push_target(&mut self, width: usize) {
        self.code.push(0x5f + width as u8);
        self.targets.push((self.code.len(), width));
        self.code.extend(core::iter::repeat(0).take(width));
    }

    fn offset(&mut self) -> [u8; 32] {
        match self.rng.below(10) {
            0..=3 => small(32 * self.rng.below(8)),
            4 | 5 => small(self.rng.below(260)),
            6 => small(self.rng.pick(&EDGES)),
            7 => small(self.rng.below(1 << 14)),
            8 => small((1 << 16) + self.rng.below(1 << 18)),
            _ => word(self.rng),
        }
    }

    fn atom(&mut self) {
        match self.rng.below(100) {
            0..=27 => {
                let op = self.rng.pick(&ARMS);
                self.code.push(op);
            }
            28..=35 => {
                let v = if self.rng.chance(1, 2) { self.rng.below(256) } else { self.rng.pick(&EDGES) & 0xff };
                self.code.extend_from_slice(&[0x60, v as u8]);
            }
            36..=38 => self.code.push(0x5f),
            39..=42 => {
                let width = 2 + self.rng.below(3) as usize;
                let v = if self.rng.chance(1, 2) { self.rng.pick(&EDGES) } else { self.rng.next() };
                let bytes = (v as u32).to_be_bytes();
                self.push_bytes(&bytes[4 - width..]);
            }
            43..=47 => {
                let w = word(self.rng);
                self.push_word(w);
            }
            48..=55 => {
                let op = self.rng.pick(&COMPARE);
                self.code.push(op);
                self.push_target(2);
                self.code.push(0x57);
            }
            56..=60 => {
                self.push_target(2);
                self.code.push(0x56);
            }
            61..=64 => {
                self.push_target(2);
                self.code.push(0x57);
            }
            65..=67 => {
                let width = self.rng.pick(&[1usize, 3, 4, 5, 32]);
                self.push_target(width);
                if self.rng.chance(1, 3) {
                    self.code.push(0x80);
                }
                let op = self.rng.pick(&[0x56u8, 0x56, 0x57]);
                self.code.push(op);
            }
            68..=73 => {
                if self.rng.chance(2, 3) {
                    let w = word(self.rng);
                    self.push_word(w);
                }
                let o = self.offset();
                self.push_word(o);
                let op = self.rng.pick(&[0x52u8, 0x52, 0x52, 0x53]);
                self.code.push(op);
            }
            74..=76 => {
                let o = self.offset();
                self.push_word(o);
                self.code.push(0x51);
            }
            77 => {
                let o = if self.rng.chance(4, 5) { small(self.rng.below(110)) } else { self.offset() };
                self.push_word(o);
                self.code.push(0x35);
            }
            78..=80 => {
                if self.rng.chance(3, 4) {
                    let k = self.rng.below(40);
                    self.push_small(k);
                } else {
                    let w = word(self.rng);
                    self.push_word(w);
                }
                self.code.push(0x0b);
            }
            81..=83 => {
                if self.rng.chance(3, 4) {
                    let k = self.rng.below(300);
                    self.push_small(k);
                } else {
                    let w = word(self.rng);
                    self.push_word(w);
                }
                let op = self.rng.pick(&[0x1bu8, 0x1c, 0x1d]);
                self.code.push(op);
            }
            84..=86 => {
                for _ in 0..self.rng.below(3) {
                    let w = word(self.rng);
                    self.push_word(w);
                }
                let op = self.rng.pick(&[0x04u8, 0x06, 0x04, 0x06, 0x05, 0x07, 0x08, 0x09, 0x0a, 0x02]);
                self.code.push(op);
            }
            87..=89 => self.code.push(0x5b),
            90..=94 => {
                let op = self.rng.pick(&TABLE);
                if matches!(op, 0x20 | 0x37 | 0x39 | 0x3e | 0x5e | 0xa0 | 0xa1) {
                    for _ in 0..3 {
                        let o = if self.rng.chance(5, 6) { small(self.rng.below(200)) } else { self.offset() };
                        self.push_word(o);
                    }
                }
                self.code.push(op);
            }
            95 | 96 => {
                let (o, n) = (self.rng.below(100), self.rng.below(100));
                self.push_small(n);
                self.push_small(o);
                let op = self.rng.pick(&[0xf3u8, 0xfd, 0x00]);
                self.code.push(op);
            }
            _ => {
                let op = self.rng.next() as u8;
                self.code.push(op);
            }
        }
    }
}

/// The offsets of the `JUMPDEST`s and of the `0x5b` bytes inside push data.
fn destinations(code: &[u8]) -> (Vec<usize>, Vec<usize>) {
    let (mut valid, mut data) = (Vec::new(), Vec::new());
    let mut i = 0;
    while i < code.len() {
        let op = code[i];
        if op == 0x5b {
            valid.push(i);
        }
        if (0x60..=0x7f).contains(&op) {
            let n = (op - 0x5f) as usize;
            for j in i + 1..(i + 1 + n).min(code.len()) {
                if code[j] == 0x5b {
                    data.push(j);
                }
            }
            i += n;
        }
        i += 1;
    }
    (valid, data)
}

/// A frame with an ample gas limit; the caller sweeps the limit.
pub fn case(rng: &mut Rng) -> Case {
    let spec = rng.pick(&SPECS);
    let atoms = match rng.below(8) {
        0 => rng.below(4),
        1..=4 => 1 + rng.below(24),
        _ => 8 + rng.below(120),
    };
    let mut b = Builder { rng, code: Vec::new(), targets: Vec::new() };
    for _ in 0..atoms {
        b.atom();
    }
    let Builder { rng, mut code, targets } = b;
    for (at, width) in targets {
        let (valid, data) = destinations(&code);
        let len = code.len() as u64;
        let target = match rng.below(20) {
            0..=11 if !valid.is_empty() => {
                let forward: Vec<usize> = valid.iter().copied().filter(|v| *v > at).collect();
                if !forward.is_empty() && rng.chance(3, 4) {
                    rng.pick(&forward) as u64
                } else {
                    rng.pick(&valid) as u64
                }
            }
            12 if !data.is_empty() => rng.pick(&data) as u64,
            13 | 14 => rng.below(len + 1),
            15 => len.saturating_sub(1) + rng.below(3),
            16 => len + rng.below(40),
            17 => rng.pick(&[0u64, 0xffff, 0x7fff, 0x1_0000, 0xffff_ffff, 0x1_0000_0000]),
            18 if !valid.is_empty() => rng.pick(&valid) as u64 + rng.pick(&[1u64 << 16, 1 << 32, 1 << 31]),
            _ => rng.below(len + 1),
        };
        let mut bytes = [0u8; 32];
        bytes[24..].copy_from_slice(&target.to_be_bytes());
        if width == 32 && rng.chance(1, 8) {
            bytes[rng.below(24) as usize] = 1;
        }
        code[at..at + width].copy_from_slice(&bytes[32 - width..]);
    }
    if rng.chance(3, 20) && !code.is_empty() {
        let keep = rng.below(code.len() as u64) as usize;
        code.truncate(keep);
    } else if rng.chance(1, 10) {
        let cut = (1 + rng.below(3) as usize).min(code.len());
        code.truncate(code.len() - cut);
    }

    let depth = match rng.below(20) {
        0 | 1 => 0,
        2..=4 => 1 + rng.below(3),
        5..=12 => 4 + rng.below(17),
        13..=15 => 1020 + rng.below(5),
        16 => 1000 + rng.below(25),
        _ => rng.below(1025),
    } as usize;
    let (valid, _) = destinations(&code);
    let stack = (0..depth)
        .map(|_| {
            if !valid.is_empty() && rng.chance(1, 6) {
                small(rng.pick(&valid) as u64)
            } else {
                word(rng)
            }
        })
        .collect();
    let calldata: Vec<u8> =
        (0..rng.pick(&[0u64, 0, 4, 31, 32, 33, 36, 68, 100])).map(|_| rng.next() as u8).collect();
    let shared_input = match rng.below(4) {
        0 => Some(calldata.len().next_multiple_of(32) - calldata.len()),
        1 => Some(rng.below(9) as usize),
        _ => None,
    };
    let mut caller = [0u8; 20];
    caller.copy_from_slice(&word(rng)[12..]);
    let call_value = word(rng);
    let return_data = (0..rng.pick(&[0u64, 0, 1, 32, 70])).map(|_| rng.next() as u8).collect();
    let gas_limit = rng.pick(&[20_000u64, 60_000, 60_000, 200_000, 200_000, 1_000_000]);
    let is_static = rng.chance(1, 10);
    Case { code, stack, calldata, shared_input, caller, call_value, return_data, gas_limit, spec, is_static }
}

/// The gas limits to rerun a case at, `used` being the gas it took with an ample limit:
/// every limit up to `used + 1` when that is small, else random ones and the three around
/// `used`; and limits at and above `2^32`, where the loops charge gas differently. The
/// large limits go only to a case that cannot spend them: one without jumps, or one that
/// stopped by itself (`light`) and does not read the gas.
pub fn gas_limits(rng: &mut Rng, case: &Case, used: u64, light: bool) -> Vec<u64> {
    let mut limits = Vec::new();
    let top = used.saturating_add(1);
    if top <= 700 && rng.chance(1, 3) {
        limits.extend(0..=top);
    } else {
        for _ in 0..10 {
            limits.push(rng.below(top + 1));
        }
        limits.extend([used.saturating_sub(1), used, top]);
        limits.extend(0..=rng.below(40));
    }
    let reads_gas = case.code.contains(&0x5a);
    let jumps = case.code.contains(&0x56) || case.code.contains(&0x57);
    if rng.chance(1, 4) && ((light && !reads_gas) || !jumps) {
        let low = 1u64 << 32;
        limits.extend([low - 1, low, low + rng.below(top + 1), low + used, low + top, 1 << 33]);
        if light && !reads_gas {
            limits.extend([u64::MAX, u64::MAX - rng.below(top + 1), 1 << 63, i64::MAX as u64]);
        }
    }
    limits
}
