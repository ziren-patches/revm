//! 256-bit word operations as single zkVM calls (feature `u256-sys`).
//!
//! A word is 32 bytes at a 4-aligned address, eight little-endian 32-bit limbs, limb 0 least
//! significant: revm's `U256` on a little-endian target. On the zkVM the calls are proved by its
//! 256-bit word chips. Pointers are multiples of 4 in 0x1_0000..=0x7EFF_FFE0, and the two words
//! of a two-pointer call do not overlap.
//!
//! On every other target the same calls are computed in software ([`soft`]), limb by limb as
//! the zkVM executor computes them, so the code that makes the calls is compiled and tested on
//! a host. The software calls panic on an argument the chips reject, except for the address
//! range, which a host cannot reproduce.
#![allow(missing_docs)]

#[cfg(target_endian = "big")]
compile_error!("the feature `u256-sys` reads a word as little-endian limbs");

#[cfg(not(target_os = "zkvm"))]
pub mod soft;

#[cfg(target_os = "zkvm")]
use core::arch::asm;

/// Both call arguments must be below the KoalaBear modulus; `SET` takes only values below it.
pub const ARG_BOUND: u32 = 0x7F00_0001;

pub const COPY: u32 = 0x01_01_00_40;
pub const SWAP: u32 = 0x01_01_00_41;
pub const SET: u32 = 0x01_01_00_42;
pub const REVCOPY: u32 = 0x01_01_00_43;
pub const ADD: u32 = 0x01_01_00_44;
pub const SUB: u32 = 0x01_01_00_45;
pub const AND: u32 = 0x01_01_00_46;
pub const OR: u32 = 0x01_01_00_47;
pub const XOR: u32 = 0x01_01_00_48;
pub const NOT: u32 = 0x01_01_00_49;
pub const LT: u32 = 0x01_01_00_4A;
pub const GT: u32 = 0x01_01_00_4B;
pub const SLT: u32 = 0x01_01_00_4C;
pub const SGT: u32 = 0x01_01_00_4D;
pub const EQ: u32 = 0x01_01_00_4E;
pub const ISZERO: u32 = 0x01_01_00_4F;
pub const SHL: u32 = 0x01_01_00_50;
pub const SHR: u32 = 0x01_01_00_51;
pub const SAR: u32 = 0x01_01_00_52;

/// `x <- x * y mod m` on the words at `x` and `y`, the modulus `m` being the word after `y`;
/// a zero modulus stands for `2^256`. `x` does not overlap the two words at `y`.
pub const MUL_MOD: u32 = 0x01_01_00_1D;

/// `*x = op(*y, *x)`, or the one-operand and copy forms the code names (`y` null for those).
///
/// # Safety
///
/// `x` and `y` must point at the 32 bytes the operation reads and writes.
#[cfg(target_os = "zkvm")]
#[inline(always)]
pub unsafe fn call(code: u32, x: *mut u8, y: *const u8) {
    asm!("syscall", inlateout("$2") code => _, in("$4") x, in("$5") y);
}

/// `*x = op(*y, *x)`, or the one-operand and copy forms the code names (`y` null for those).
///
/// # Safety
///
/// `x` and `y` must point at the 32 bytes the operation reads and writes.
#[cfg(not(target_os = "zkvm"))]
#[inline]
pub unsafe fn call(code: u32, x: *mut u8, y: *const u8) {
    soft::call(code, x, y);
}

/// A comparison: writes the 0/1 result over `*x` and returns it.
///
/// # Safety
///
/// `x` and `y` must point at 32 bytes each, `x` writable.
#[inline(always)]
pub unsafe fn compare(code: u32, x: *mut u8, y: *const u8) -> bool {
    call(code, x, y);
    x.cast::<u32>().read() != 0
}

/// `*x = value`, zero extended; `value` must be below [`ARG_BOUND`].
///
/// # Safety
///
/// `x` must point at 32 writable bytes.
#[cfg(target_os = "zkvm")]
#[inline(always)]
pub unsafe fn set(x: *mut u8, value: u32) {
    asm!("syscall", inlateout("$2") SET => _, in("$4") x, in("$5") value);
}

/// `*x = value`, zero extended; `value` must be below [`ARG_BOUND`].
///
/// # Safety
///
/// `x` must point at 32 writable bytes.
#[cfg(not(target_os = "zkvm"))]
#[inline]
pub unsafe fn set(x: *mut u8, value: u32) {
    soft::set(x, value);
}
