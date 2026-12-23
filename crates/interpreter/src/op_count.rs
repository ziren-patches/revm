//! A count of the opcodes the interpreter loops run (feature `op-count`), for tests.
//!
//! A test of results cannot see a loop that does more work than the gas pays for and
//! then halts as it should. With this count a test compares the opcodes that the in-line
//! loop ([`crate::Interpreter::run_fast`]) and the plain loop run for the same
//! transaction, and holds them against the gas the transaction uses.
//!
//! The count is one number for the process: a test that reads it runs nothing else at
//! the same time.

use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};

static EXECUTED: AtomicU64 = AtomicU64::new(0);
static PLAIN_ONLY: AtomicBool = AtomicBool::new(false);

/// Counts `n` opcodes. The loops call it for every opcode they dispatch on, also one that
/// halts. Opcodes that an instruction runs together with its own (a `PUSH2` with the jump
/// after it, a comparison with the `PUSH2` and `JUMPI` after it) are not counted: both
/// loops form these groups, and a group is less work than its opcodes one by one.
#[inline]
pub fn add(n: u64) {
    EXECUTED.fetch_add(n, Ordering::Relaxed);
}

/// The opcodes counted since the last call; the count starts again at zero.
pub fn take() -> u64 {
    EXECUTED.swap(0, Ordering::Relaxed)
}

/// With `true`, [`crate::Interpreter::run_mainnet`] runs every frame in the plain loop.
pub fn set_plain_only(plain_only: bool) {
    PLAIN_ONLY.store(plain_only, Ordering::Relaxed);
}

/// Whether [`set_plain_only`] is on.
#[inline]
pub fn plain_only() -> bool {
    PLAIN_ONLY.load(Ordering::Relaxed)
}
