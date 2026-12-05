//! 256-bit word operations as single zkVM calls (feature `u256-sys`).
//!
//! A word is 32 bytes at a 4-aligned address, eight little-endian 32-bit limbs, limb 0 least
//! significant: revm's `U256` on MIPS32. The calls are proved by the 256-bit word chips of the
//! zkVM. Pointers are multiples of 4 in 0x1_0000..=0x7EFF_FFE0, and the two words of a
//! two-pointer call do not overlap.
#![allow(missing_docs)]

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

/// `*x = op(*y, *x)`, or the one-operand and copy forms the code names (`y` null for those).
///
/// # Safety
///
/// `x` and `y` must point at the 32 bytes the operation reads and writes.
#[inline(always)]
pub unsafe fn call(code: u32, x: *mut u8, y: *const u8) {
    asm!("syscall", inlateout("$2") code => _, in("$4") x, in("$5") y);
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
#[inline(always)]
pub unsafe fn set(x: *mut u8, value: u32) {
    asm!("syscall", inlateout("$2") SET => _, in("$4") x, in("$5") value);
}
