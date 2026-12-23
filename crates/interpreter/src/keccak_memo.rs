//! A memo of the keccak-256 digests of 64-byte inputs (feature `keccak-memo`).
//!
//! A contract finds the slot of a mapping entry by hashing 64 bytes, the key and the slot of
//! the mapping, and a block reads the same entries again and again: most of these hashes
//! repeat an earlier one. On the zkVM each hash is a call of the keccak precompile, whose
//! rows cost far more to prove than the instructions of a table lookup, so `KECCAK256` asks
//! the memo first.
//!
//! The memo is a direct-mapped table: an input has one entry it can be in, and an input that
//! maps to an occupied entry replaces what is there. A lookup therefore costs the same
//! whatever the inputs are, and a block made of colliding inputs loses only the saving. An
//! entry holds the whole input next to the digest and a hit compares all of it, so the memo
//! returns a digest only for the input that digest was computed from.
//!
//! Only inputs of 64 bytes at an address that is a multiple of 4 are looked up; every other
//! input is hashed directly.
//!
//! The table is heap memory that nothing has written, taken on the first lookup from the
//! zkVM's `sys_alloc_aligned`, which moves the end of the heap and writes nothing. The zkVM
//! proves that a word outside the input region holds zero until it is written, so the table
//! starts empty without being cleared, and the proof initializes and finalizes only the
//! words a block touches: the entries it used. A static table would be part of the program
//! image, and the proof handles every word of the image on every block (two rows a word,
//! one of them in the memory shards at the end), read or not. `sys_alloc_aligned` is the
//! heap of the zkVM's default allocator. The zkVM does not have the function with its
//! `embedded` allocator, whose heap is the same memory, so a guest with that allocator and
//! this feature does not link.

use primitives::{B256, U256};

/// The length in bytes of the inputs the memo keeps.
pub const INPUT_LEN: usize = 64;
const INPUT_WORDS: usize = INPUT_LEN / 4;

/// One input and its digest as the stack word `KECCAK256` pushes, in 32-bit limbs, least
/// significant first. `used == 0` marks an entry that holds nothing.
#[derive(Clone, Copy)]
#[repr(C)]
struct Entry {
    used: u32,
    input: [u32; INPUT_WORDS],
    word: [u32; 8],
}

/// A direct-mapped memo of `N` entries, `N` a power of two, in a table it does not own.
pub struct KeccakMemo<const N: usize> {
    entries: *mut Entry,
}

/// The digest as the 256-bit number of its big-endian bytes.
#[inline]
fn word_of(digest: B256) -> U256 {
    digest.into()
}

impl<const N: usize> KeccakMemo<N> {
    /// The size of the table in bytes.
    pub const BYTES: usize = N * core::mem::size_of::<Entry>();

    /// A memo in the table at `table`. A table whose bytes are all zero is an empty memo.
    ///
    /// # Safety
    ///
    /// `table` is a multiple of 4 and points at [`Self::BYTES`] bytes that were all zero
    /// when the first memo was made in them, that only memos of this `N` have written
    /// since, and that nothing else reads or writes while this memo is in use.
    pub const unsafe fn over(table: *mut u8) -> Self {
        assert!(N.is_power_of_two());
        Self {
            entries: table.cast(),
        }
    }

    /// Whether [`Self::word`] looks `input` up.
    #[inline]
    pub fn takes(input: &[u8]) -> bool {
        input.len() == INPUT_LEN && (input.as_ptr() as usize) % 4 == 0
    }

    /// The entry of an input, from four of its words: the last word of each half (the low
    /// bytes of a mapping key and of a slot number) and the first word of each half.
    #[inline]
    fn index(input: &[u32; INPUT_WORDS]) -> usize {
        const MIX: u32 = 0x9E37_79B1;
        let mut h = input[7];
        h = h.wrapping_mul(MIX) ^ input[15];
        h = h.wrapping_mul(MIX) ^ input[8];
        h = h.wrapping_mul(MIX) ^ input[0];
        (h.wrapping_mul(MIX) >> 16) as usize & (N - 1)
    }

    /// `hash(input)` as a stack word: the one the memo holds for exactly these bytes, or
    /// else computed with `hash`, which the memo then holds in place of the entry's earlier
    /// input. An input the memo does not take ([`Self::takes`]) is hashed directly.
    #[inline]
    pub fn word(&mut self, input: &[u8], hash: impl FnOnce(&[u8]) -> B256) -> U256 {
        if !Self::takes(input) {
            return word_of(hash(input));
        }
        let words = unsafe { &*input.as_ptr().cast::<[u32; INPUT_WORDS]>() };
        let entry = unsafe { &mut *self.entries.add(Self::index(words)) };
        if entry.used != 0 && entry.input == *words {
            return unsafe { core::mem::transmute::<[u32; 8], U256>(entry.word) };
        }
        let word = word_of(hash(input));
        entry.used = 1;
        entry.input = *words;
        entry.word = unsafe { core::mem::transmute::<U256, [u32; 8]>(word) };
        word
    }
}

/// Entries of the memo of the `KECCAK256` instruction.
#[cfg(target_os = "zkvm")]
const ENTRIES: usize = 8192;

#[cfg(target_os = "zkvm")]
extern "C" {
    /// The zkVM's heap: moves the end of the heap up by `bytes` and returns the old end,
    /// aligned to `align`. It writes nothing.
    fn sys_alloc_aligned(bytes: usize, align: usize) -> *mut u8;
}

/// The table of the memo of the `KECCAK256` instruction; null until the first lookup.
#[cfg(target_os = "zkvm")]
static mut TABLE: *mut u8 = core::ptr::null_mut();

/// `keccak256(input)` as a stack word, through the memo of the `KECCAK256` instruction.
///
/// The memo has one table. A zkVM guest has a single thread and the hash function does
/// not come back here, so the table has one user at a time.
#[cfg(target_os = "zkvm")]
#[inline]
pub fn keccak256_word(input: &[u8]) -> U256 {
    if !KeccakMemo::<ENTRIES>::takes(input) {
        return word_of(primitives::keccak256(input));
    }
    let mut memo = unsafe {
        if TABLE.is_null() {
            TABLE = sys_alloc_aligned(KeccakMemo::<ENTRIES>::BYTES, 4);
        }
        KeccakMemo::<ENTRIES>::over(TABLE)
    };
    memo.word(input, |bytes| primitives::keccak256(bytes))
}

/// `keccak256(input)` as a stack word. Off the zkVM a hash is cheap and a process may run
/// interpreters on several threads, so there is no shared memo.
#[cfg(not(target_os = "zkvm"))]
#[inline]
pub fn keccak256_word(input: &[u8]) -> U256 {
    word_of(primitives::keccak256(input))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::vec::Vec;

    /// A buffer at a 4-aligned address with `bytes` at `offset`.
    fn place(bytes: &[u8], offset: usize) -> Vec<u32> {
        let mut buffer = std::vec![0u32; (offset + bytes.len()).div_ceil(4) + 1];
        let base = buffer.as_mut_ptr().cast::<u8>();
        unsafe { core::ptr::copy_nonoverlapping(bytes.as_ptr(), base.add(offset), bytes.len()) };
        buffer
    }

    fn at(buffer: &[u32], offset: usize, len: usize) -> &[u8] {
        unsafe { core::slice::from_raw_parts(buffer.as_ptr().cast::<u8>().add(offset), len) }
    }

    fn reference(bytes: &[u8]) -> U256 {
        U256::from_be_bytes(primitives::keccak256(bytes).0)
    }

    /// A stream of inputs drawn from a small pool, so that they repeat and replace each
    /// other in a memo of 16 entries: every word the memo returns is the keccak-256 of the
    /// input, hashed or not, and the inputs it does not take are hashed every time. Half of
    /// the 64-byte inputs share the four words the entry is chosen from, so they meet in one
    /// entry.
    #[test]
    fn words_are_those_of_a_direct_hash_under_repeats_and_replacements() {
        let mut state = 0x1234_5678_9abc_def1u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut pool: Vec<Vec<u8>> = (0..60)
            .map(|i| {
                let len = [64, 64, 64, 64, 32, 20, 68, 60, 0, 63][i % 10];
                (0..len).map(|_| next() as u8).collect()
            })
            .collect();
        for i in (0..60).filter(|i| i % 10 < 2) {
            for at in [0, 28, 32, 60] {
                pool[i][at..at + 4].copy_from_slice(&[7, 7, 7, 7]);
            }
        }
        let mut table = std::vec![0u32; KeccakMemo::<16>::BYTES / 4];
        let mut memo = unsafe { KeccakMemo::<16>::over(table.as_mut_ptr().cast()) };
        let (mut hashed, mut hits) = (0u32, 0u32);
        for _ in 0..20_000 {
            let bytes = &pool[next() as usize % pool.len()];
            let offset = [0, 0, 0, 4, 8, 1, 2, 3][next() as usize % 8];
            let buffer = place(bytes, offset);
            let input = at(&buffer, offset, bytes.len());
            let mut called = false;
            let word = memo.word(input, |b| {
                called = true;
                primitives::keccak256(b)
            });
            assert_eq!(word, reference(bytes), "input of {} bytes", bytes.len());
            if !KeccakMemo::<16>::takes(input) {
                assert!(called, "an input the memo does not take is hashed");
            }
            hashed += called as u32;
            hits += !called as u32;
        }
        assert!(hits > 1000 && hashed > 1000, "{hits} hits, {hashed} hashed");
    }

    /// An input that differs from the one the memo holds in one bit, at every bit, is hashed:
    /// a hit compares the whole input.
    #[test]
    fn an_input_that_differs_in_one_bit_is_hashed() {
        let base: Vec<u8> = (0..INPUT_LEN).map(|i| (i * 37 + 11) as u8).collect();
        for bit in 0..8 * INPUT_LEN {
            let mut table = std::vec![0u32; KeccakMemo::<1>::BYTES / 4];
            let mut memo = unsafe { KeccakMemo::<1>::over(table.as_mut_ptr().cast()) };
            let buffer = place(&base, 0);
            assert_eq!(
                memo.word(at(&buffer, 0, INPUT_LEN), |b| primitives::keccak256(b)),
                reference(&base)
            );
            let mut other = base.clone();
            other[bit / 8] ^= 1 << (bit % 8);
            let buffer = place(&other, 0);
            let mut called = false;
            let word = memo.word(at(&buffer, 0, INPUT_LEN), |b| {
                called = true;
                primitives::keccak256(b)
            });
            assert!(called, "bit {bit}");
            assert_eq!(word, reference(&other));
        }
    }
}
