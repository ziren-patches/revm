//! The interpreter loop of the feature `fast-loop`.
//!
//! [`Interpreter::run_fast`] keeps the instruction pointer, the low word of the remaining gas
//! and the stack length in locals, and runs the opcodes that make up most of a mainnet block
//! in line: each is a few instructions around one 256-bit word call ([`crate::u256_sys`]).
//!
//! An arm handles only the case in which its instruction succeeds and leaves the locals in
//! the state the instruction of the mainnet table ([`instruction_table`]) would leave the
//! interpreter in. In every other case (a stack error, not enough gas, a memory expansion
//! of an instruction other than `MSTORE`, an operand the word call does not take) the arm
//! changes nothing and the opcode goes through the mainnet table exactly as
//! [`Interpreter::step`] runs it, after the locals are written back; so does every opcode
//! without an arm. The arm of `MSTORE` pays for a memory expansion itself, with the
//! function the table's instruction calls, and halts as that instruction does when the gas
//! does not cover it.
//!
//! What the arms rely on:
//!
//! - The table is the mainnet one. The loop takes no table: it reads [`instruction_table`]
//!   itself, and [`STATIC_GAS`] fails to compile when a static gas an arm charges differs
//!   from the table's.
//! - The fork is Shanghai or later (the caller checks), so `PUSH0` is live and no arm's
//!   opcode is gated by a later fork.
//! - The remaining gas is below `2^32` (the caller checks) and only falls while the loop
//!   runs, so its low word is all of it.
//! - The analysis of legacy bytecode has padded the bytecode with zero bytes that cover
//!   the immediate of its last instruction and one `STOP` after it, as
//!   [`Interpreter::step`] relies on. An arm reads the immediate of its own push; a
//!   comparison reads the next opcode and, only when that is a `PUSH2`, the opcode after
//!   that push's immediate; `PUSH2` reads the opcode after its immediate. All of these are
//!   inside the padding.
//! - The stack buffer holds [`STACK_LIMIT`] words, so the slot above a stack of fewer words
//!   is writable.
//! - A jump destination comes from the bitmap of the bytecode's analysis, the one
//!   `is_valid_legacy_jump` reads; a taken jump charges the `JUMPDEST` it lands on and
//!   continues after it, as the table's jumps do.
//! - The memory holds `32 * words_num` bytes, `words_num` being the size the memory gas
//!   has paid for, which `resize_memory` keeps.
//!
//! The loop is the same source on the zkVM and on a host; only the word calls differ.

use crate::{
    instruction_context::InstructionContext,
    instructions::{instruction_table, InstructionTable},
    interpreter::{num_words, resize_memory, Interpreter, STACK_LIMIT},
    interpreter_types::{
        InputsTr, InterpreterTypes, Jumps, LoopControl, MemoryTr, ReturnData, StackTr,
    },
    u256_sys as sys, CallInput, Host, InstructionResult,
};
use bytecode::opcode as op;
use core::ptr::null;
use primitives::U256;

/// The opcodes with an arm, as the word-sized values the loop dispatches on.
mod code {
    macro_rules! codes {
        ($($name:ident),*) => {
            $(pub const $name: usize = bytecode::opcode::$name as usize;)*
        };
    }
    codes!(
        POP,
        JUMPDEST,
        PUSH0,
        PUSH1,
        PUSH2,
        PUSH3,
        PUSH4,
        PUSH5,
        PUSH6,
        PUSH7,
        PUSH8,
        PUSH9,
        PUSH10,
        PUSH11,
        PUSH12,
        PUSH13,
        PUSH14,
        PUSH15,
        PUSH16,
        PUSH17,
        PUSH18,
        PUSH19,
        PUSH20,
        PUSH21,
        PUSH22,
        PUSH23,
        PUSH24,
        PUSH25,
        PUSH26,
        PUSH27,
        PUSH28,
        PUSH29,
        PUSH30,
        PUSH31,
        PUSH32,
        CALLER,
        CALLVALUE,
        CALLDATASIZE,
        RETURNDATASIZE,
        GAS,
        DUP1,
        DUP2,
        DUP3,
        DUP4,
        DUP5,
        DUP6,
        DUP7,
        DUP8,
        DUP9,
        DUP10,
        DUP11,
        DUP12,
        DUP13,
        DUP14,
        DUP15,
        DUP16,
        SWAP1,
        SWAP2,
        SWAP3,
        SWAP4,
        SWAP5,
        SWAP6,
        SWAP7,
        SWAP8,
        SWAP9,
        SWAP10,
        SWAP11,
        SWAP12,
        SWAP13,
        SWAP14,
        SWAP15,
        SWAP16,
        ADD,
        SUB,
        AND,
        OR,
        XOR,
        SLT,
        SGT,
        SHL,
        SHR,
        SAR,
        NOT,
        SIGNEXTEND,
        MUL,
        LT,
        GT,
        EQ,
        ISZERO,
        JUMP,
        MLOAD,
        MSTORE,
        MSTORE8,
        CALLDATALOAD
    );
}

/// The static gas of `opcode` in the mainnet table.
const fn table_gas(opcode: u8) -> u32 {
    instruction_table::<crate::interpreter::EthInterpreter, crate::host::DummyHost>()
        [opcode as usize]
        .static_gas_word()
}

const BASE: u32 = 2;
const VERYLOW: u32 = 3;
const LOW: u32 = 5;
const MID: u32 = 8;
const HIGH: u32 = 10;
const JUMPDEST: u32 = 1;
/// `PUSH2`, `JUMP` and the `JUMPDEST` jumped to.
const PUSH2_JUMP: u32 = VERYLOW + MID + JUMPDEST;
/// `JUMP` and the `JUMPDEST` jumped to.
const JUMP_DEST: u32 = MID + JUMPDEST;
/// `PUSH2` and `JUMPI`.
const PUSH2_JUMPI: u32 = VERYLOW + HIGH;
/// A comparison, `PUSH2` and `JUMPI`.
const CMP_PUSH2_JUMPI: u32 = VERYLOW + PUSH2_JUMPI;

/// The static gas the arms charge is the mainnet table's, for every opcode with an arm
/// and for the `JUMPI` of the fused branches: the crate compiles only when it is.
const STATIC_GAS: () = {
    let mut opcode = op::PUSH1;
    while opcode <= op::PUSH32 {
        assert!(table_gas(opcode) == VERYLOW);
        opcode += 1;
    }
    let mut opcode = op::DUP1;
    while opcode <= op::SWAP16 {
        assert!(table_gas(opcode) == VERYLOW);
        opcode += 1;
    }
    let verylow = [
        op::ADD,
        op::SUB,
        op::AND,
        op::OR,
        op::XOR,
        op::NOT,
        op::LT,
        op::GT,
        op::SLT,
        op::SGT,
        op::EQ,
        op::ISZERO,
        op::SHL,
        op::SHR,
        op::SAR,
        op::MLOAD,
        op::MSTORE,
        op::MSTORE8,
        op::CALLDATALOAD,
    ];
    let mut i = 0;
    while i < verylow.len() {
        assert!(table_gas(verylow[i]) == VERYLOW);
        i += 1;
    }
    let base = [
        op::POP,
        op::PUSH0,
        op::CALLER,
        op::CALLVALUE,
        op::CALLDATASIZE,
        op::RETURNDATASIZE,
        op::GAS,
    ];
    let mut i = 0;
    while i < base.len() {
        assert!(table_gas(base[i]) == BASE);
        i += 1;
    }
    assert!(table_gas(op::MUL) == LOW);
    assert!(table_gas(op::SIGNEXTEND) == LOW);
    assert!(table_gas(op::JUMP) == MID);
    assert!(table_gas(op::JUMPI) == HIGH);
    assert!(table_gas(op::JUMPDEST) == JUMPDEST);
};

/// Whether the word is below `2^32`.
///
/// # Safety
///
/// `w` must point at a word.
#[inline(always)]
unsafe fn fits_word(w: *const U256) -> bool {
    let l = w.cast::<u32>();
    (*l.add(1) | *l.add(2) | *l.add(3) | *l.add(4) | *l.add(5) | *l.add(6) | *l.add(7)) == 0
}

/// Sets the word to `value`.
///
/// # Safety
///
/// `w` must point at a writable word.
#[inline(always)]
unsafe fn set_word(w: *mut U256, value: u32) {
    if value < sys::ARG_BOUND {
        sys::set(w.cast(), value);
    } else {
        sys::set(w.cast(), 0);
        w.cast::<u32>().write(value);
    }
}

/// Sets the word to the big-endian number in the `N` bytes at `bytes`, `N <= 32`.
///
/// The word `CALLDATALOAD` reads at `offset` when fewer than 32 bytes of the input are left
/// there: the bytes that are, then zeros.
///
/// # Safety
///
/// `input` must point at `len` readable bytes.
#[cold]
unsafe fn word_past_end(input: *const u8, len: usize, offset: usize) -> U256 {
    let mut word = [0u8; 32];
    if offset < len {
        core::ptr::copy_nonoverlapping(input.add(offset), word.as_mut_ptr(), len - offset);
    }
    U256::from_be_bytes(word)
}

/// # Safety
///
/// `w` must point at a writable word and `bytes` at `N` readable bytes.
#[inline(always)]
unsafe fn set_word_be<const N: usize>(w: *mut U256, bytes: *const u8) {
    let limbs = w.cast::<u32>();
    let mut i = 0;
    while 4 * (i + 1) <= N {
        let limb = bytes.add(N - 4 * (i + 1)).cast::<u32>().read_unaligned();
        limbs.add(i).write(u32::from_be(limb));
        i += 1;
    }
    if N % 4 != 0 {
        let mut limb = 0;
        let mut j = 0;
        while j < N % 4 {
            limb = (limb << 8) | *bytes.add(j) as u32;
            j += 1;
        }
        limbs.add(i).write(limb);
        i += 1;
    }
    while i < 8 {
        limbs.add(i).write(0);
        i += 1;
    }
}

impl<IW: InterpreterTypes> Interpreter<IW> {
    /// Runs the frame until it stops, with the instructions of the mainnet table.
    ///
    /// The caller has checked that the remaining gas is below `2^32` and that the fork is
    /// Shanghai or later.
    ///
    /// In the loop `ip` points after the opcode being run, `gas` is the remaining gas, `p`
    /// the first stack word and `len` the stack length; the interpreter's own copies are
    /// stale until an arm leaves through the table or halts. `valid!(t)` is
    /// `is_valid_legacy_jump(t)`. `branch_to!(imm)` is the taken branch of a fused `PUSH2`
    /// `JUMPI` whose immediate is at `imm`, the gas of the pair already charged: it halts as
    /// `JUMPI` does on a destination that is not a `JUMPDEST`, and else charges the
    /// `JUMPDEST` and continues after it. `compare!` runs a comparison of `n` words whose
    /// result goes to the lowest of them; when `PUSH2` and `JUMPI` follow and the push has
    /// room, the three run as one and the branch reads the result from the call. `MUL`
    /// zeroes the free word above the top, which the call reads as the modulus `2^256`.
    /// `SIGNEXTEND` of byte `b < 31` overwrites the popped word with the shift `248 - 8 b`
    /// and shifts `x` left and then right arithmetically by it. One arm per opcode keeps
    /// the dispatch single: an arm shared by several opcodes would dispatch again.
    /// The opcode is dispatched as a word and the arms name every byte value, the ones
    /// without an arm of their own in one list: the dispatch is then one table lookup
    /// without a range test, and the default arm cannot be reached (a debug build asserts
    /// it, and the differential test runs every byte value).
    /// `push!(n)` is `PUSHn` for an immediate longer than a machine word.
    /// `push_value!` pushes a value of the frame after charging the base gas; for `GAS`
    /// the value is the remaining gas after that charge. `MSTORE` past the paid memory does
    /// what the table's `MSTORE` does after its static gas, in the same order: it takes the
    /// two words off the stack, pays for the expansion with [`resize_memory`] (halting as
    /// the table's instruction does when the gas does not cover it) and stores the word.
    /// `MLOAD` and `MSTORE` inside the paid memory take the word call when the word is
    /// word-aligned and four unaligned word accesses when it is not. `MSTORE8` writes inside
    /// the paid memory only; `CALLDATALOAD` reads the bytes the input holds from its offset,
    /// then zeros, for an offset below `2^32`.
    ///
    /// # Safety
    ///
    /// Sound under the conditions of the module documentation: every read through `ip` is
    /// within the padded bytecode, every stack access is below the limit and at or below
    /// the depth the arm has checked, and a memory word is taken only inside the paid size.
    #[inline(never)]
    pub(crate) fn run_fast<H: Host>(&mut self, host: &mut H) {
        let () = STATIC_GAS;
        if !self.bytecode.is_not_end() {
            return;
        }
        let table: &InstructionTable<IW, H> = const { &instruction_table::<IW, H>() };
        let (bits, bits_len) = self.bytecode.jump_bits();
        let code = self.bytecode.code_ptr();
        let mut p: *mut U256 = self.stack.as_mut_ptr();
        let mut ip = self.bytecode.ip();
        let mut gas = self.gas.low_word();
        let mut len = self.stack.len();

        macro_rules! valid {
            ($t:expr) => {
                $t < bits_len && (*bits.add($t >> 3) >> ($t & 7)) & 1 != 0
            };
        }
        macro_rules! write_back {
            () => {{
                self.gas.set_low_word(gas);
                self.bytecode.set_ip(ip);
                self.stack.set_len(len);
            }};
        }
        macro_rules! branch_to {
            ($imm:expr) => {{
                let target = ((*$imm as usize) << 8) | *$imm.add(1) as usize;
                if !(valid!(target)) {
                    write_back!();
                    self.halt(InstructionResult::InvalidJump);
                    return;
                }
                if gas < JUMPDEST {
                    write_back!();
                    self.halt_oog();
                    return;
                }
                gas -= JUMPDEST;
                ip = code.add(target + 1);
            }};
        }
        macro_rules! push {
            ($l:lifetime, $n:literal) => {{
                if gas < VERYLOW || len >= STACK_LIMIT {
                    break $l;
                }
                gas -= VERYLOW;
                set_word_be::<$n>(p.add(len), ip);
                ip = ip.add($n);
                len += 1;
            }};
        }
        macro_rules! push_value {
            ($l:lifetime, $word:ident, $write:expr) => {{
                if gas < BASE || len >= STACK_LIMIT {
                    break $l;
                }
                gas -= BASE;
                let $word = p.add(len);
                $write;
                len += 1;
            }};
        }
        macro_rules! dup {
            ($l:lifetime, $n:expr) => {{
                if gas < VERYLOW || len < $n || len >= STACK_LIMIT {
                    break $l;
                }
                gas -= VERYLOW;
                let top = p.add(len);
                sys::call(sys::COPY, top.cast(), top.sub($n).cast());
                len += 1;
            }};
        }
        macro_rules! swap {
            ($l:lifetime, $n:expr) => {{
                if gas < VERYLOW || len <= $n {
                    break $l;
                }
                gas -= VERYLOW;
                let top = p.add(len - 1);
                sys::call(sys::SWAP, top.cast(), top.sub($n).cast());
            }};
        }
        macro_rules! binop {
            ($l:lifetime, $call:expr) => {{
                if gas < VERYLOW || len < 2 {
                    break $l;
                }
                gas -= VERYLOW;
                len -= 1;
                sys::call($call, p.add(len - 1).cast(), p.add(len).cast());
            }};
        }
        macro_rules! compare {
            ($l:lifetime, $call:expr, $operands:expr) => {{
                if gas < VERYLOW || len < $operands {
                    break $l;
                }
                let x = p.add(len - $operands);
                let y: *const U256 = if $operands == 1 {
                    null()
                } else {
                    p.add(len - 1)
                };
                if *ip == op::PUSH2 && *ip.add(3) == op::JUMPI && len - $operands < STACK_LIMIT - 1
                {
                    if gas < CMP_PUSH2_JUMPI {
                        break $l;
                    }
                    gas -= CMP_PUSH2_JUMPI;
                    len -= $operands;
                    if sys::compare($call, x.cast(), y.cast()) {
                        branch_to!(ip.add(1));
                    } else {
                        ip = ip.add(4);
                    }
                } else {
                    gas -= VERYLOW;
                    len -= $operands - 1;
                    sys::call($call, x.cast(), y.cast());
                }
            }};
        }

        'run: loop {
            unsafe {
                #[cfg(feature = "op-count")]
                crate::op_count::add(1);
                let opcode = *ip as usize;
                ip = ip.add(1);
                'table: {
                    match opcode {
                        code::POP => {
                            if gas < BASE || len < 1 {
                                break 'table;
                            }
                            gas -= BASE;
                            len -= 1;
                        }
                        code::JUMPDEST => {
                            if gas < JUMPDEST {
                                break 'table;
                            }
                            gas -= JUMPDEST;
                        }
                        code::PUSH0 => {
                            if gas < BASE || len >= STACK_LIMIT {
                                break 'table;
                            }
                            gas -= BASE;
                            sys::set(p.add(len).cast(), 0);
                            len += 1;
                        }
                        code::PUSH1 => {
                            if gas < VERYLOW || len >= STACK_LIMIT {
                                break 'table;
                            }
                            gas -= VERYLOW;
                            sys::set(p.add(len).cast(), *ip as u32);
                            ip = ip.add(1);
                            len += 1;
                        }
                        code::PUSH2 => {
                            if gas < VERYLOW || len >= STACK_LIMIT {
                                break 'table;
                            }
                            let target = ((*ip as usize) << 8) | *ip.add(1) as usize;
                            let next = *ip.add(2);
                            if next == op::JUMP {
                                if gas < PUSH2_JUMP || !(valid!(target)) {
                                    break 'table;
                                }
                                gas -= PUSH2_JUMP;
                                ip = code.add(target + 1);
                            } else if next == op::JUMPI && len >= 1 {
                                if gas < PUSH2_JUMPI {
                                    break 'table;
                                }
                                gas -= PUSH2_JUMPI;
                                len -= 1;
                                if sys::compare(sys::ISZERO, p.add(len).cast(), null()) {
                                    ip = ip.add(3);
                                } else {
                                    branch_to!(ip);
                                }
                            } else {
                                gas -= VERYLOW;
                                sys::set(p.add(len).cast(), target as u32);
                                ip = ip.add(2);
                                len += 1;
                            }
                        }
                        code::PUSH3 => {
                            if gas < VERYLOW || len >= STACK_LIMIT {
                                break 'table;
                            }
                            let value = ((*ip as u32) << 16)
                                | ((*ip.add(1) as u32) << 8)
                                | *ip.add(2) as u32;
                            gas -= VERYLOW;
                            sys::set(p.add(len).cast(), value);
                            ip = ip.add(3);
                            len += 1;
                        }
                        code::PUSH4 => {
                            if gas < VERYLOW || len >= STACK_LIMIT {
                                break 'table;
                            }
                            let value = ((*ip as u32) << 24)
                                | ((*ip.add(1) as u32) << 16)
                                | ((*ip.add(2) as u32) << 8)
                                | *ip.add(3) as u32;
                            gas -= VERYLOW;
                            set_word(p.add(len), value);
                            ip = ip.add(4);
                            len += 1;
                        }
                        code::PUSH5 => push!('table, 5),
                        code::PUSH6 => push!('table, 6),
                        code::PUSH7 => push!('table, 7),
                        code::PUSH8 => push!('table, 8),
                        code::PUSH9 => push!('table, 9),
                        code::PUSH10 => push!('table, 10),
                        code::PUSH11 => push!('table, 11),
                        code::PUSH12 => push!('table, 12),
                        code::PUSH13 => push!('table, 13),
                        code::PUSH14 => push!('table, 14),
                        code::PUSH15 => push!('table, 15),
                        code::PUSH16 => push!('table, 16),
                        code::PUSH17 => push!('table, 17),
                        code::PUSH18 => push!('table, 18),
                        code::PUSH19 => push!('table, 19),
                        code::PUSH20 => push!('table, 20),
                        code::PUSH21 => push!('table, 21),
                        code::PUSH22 => push!('table, 22),
                        code::PUSH23 => push!('table, 23),
                        code::PUSH24 => push!('table, 24),
                        code::PUSH25 => push!('table, 25),
                        code::PUSH26 => push!('table, 26),
                        code::PUSH27 => push!('table, 27),
                        code::PUSH28 => push!('table, 28),
                        code::PUSH29 => push!('table, 29),
                        code::PUSH30 => push!('table, 30),
                        code::PUSH31 => push!('table, 31),
                        code::PUSH32 => push!('table, 32),
                        code::CALLER => push_value!('table, word, {
                            let caller = self.input.caller_address();
                            set_word_be::<20>(word, caller.as_ptr())
                        }),
                        code::CALLVALUE => {
                            push_value!('table, word, word.write(self.input.call_value()))
                        }
                        code::CALLDATASIZE => {
                            let Ok(size) = u32::try_from(self.input.input().len()) else {
                                break 'table;
                            };
                            push_value!('table, word, set_word(word, size))
                        }
                        code::RETURNDATASIZE => {
                            let Ok(size) = u32::try_from(self.return_data.buffer().len()) else {
                                break 'table;
                            };
                            push_value!('table, word, set_word(word, size))
                        }
                        code::GAS => push_value!('table, word, set_word(word, gas)),
                        code::DUP1 => dup!('table, 1),
                        code::DUP2 => dup!('table, 2),
                        code::DUP3 => dup!('table, 3),
                        code::DUP4 => dup!('table, 4),
                        code::DUP5 => dup!('table, 5),
                        code::DUP6 => dup!('table, 6),
                        code::DUP7 => dup!('table, 7),
                        code::DUP8 => dup!('table, 8),
                        code::DUP9 => dup!('table, 9),
                        code::DUP10 => dup!('table, 10),
                        code::DUP11 => dup!('table, 11),
                        code::DUP12 => dup!('table, 12),
                        code::DUP13 => dup!('table, 13),
                        code::DUP14 => dup!('table, 14),
                        code::DUP15 => dup!('table, 15),
                        code::DUP16 => dup!('table, 16),
                        code::SWAP1 => swap!('table, 1),
                        code::SWAP2 => swap!('table, 2),
                        code::SWAP3 => swap!('table, 3),
                        code::SWAP4 => swap!('table, 4),
                        code::SWAP5 => swap!('table, 5),
                        code::SWAP6 => swap!('table, 6),
                        code::SWAP7 => swap!('table, 7),
                        code::SWAP8 => swap!('table, 8),
                        code::SWAP9 => swap!('table, 9),
                        code::SWAP10 => swap!('table, 10),
                        code::SWAP11 => swap!('table, 11),
                        code::SWAP12 => swap!('table, 12),
                        code::SWAP13 => swap!('table, 13),
                        code::SWAP14 => swap!('table, 14),
                        code::SWAP15 => swap!('table, 15),
                        code::SWAP16 => swap!('table, 16),
                        code::ADD => binop!('table, sys::ADD),
                        code::SUB => binop!('table, sys::SUB),
                        code::AND => binop!('table, sys::AND),
                        code::OR => binop!('table, sys::OR),
                        code::XOR => binop!('table, sys::XOR),
                        code::SLT => binop!('table, sys::SLT),
                        code::SGT => binop!('table, sys::SGT),
                        code::SHL => binop!('table, sys::SHL),
                        code::SHR => binop!('table, sys::SHR),
                        code::SAR => binop!('table, sys::SAR),
                        code::NOT => {
                            if gas < VERYLOW || len < 1 {
                                break 'table;
                            }
                            gas -= VERYLOW;
                            sys::call(sys::NOT, p.add(len - 1).cast(), null());
                        }
                        code::SIGNEXTEND => {
                            if gas < LOW || len < 2 {
                                break 'table;
                            }
                            let ext = p.add(len - 1);
                            if !fits_word(ext) || *ext.cast::<u32>() >= 31 {
                                break 'table;
                            }
                            gas -= LOW;
                            len -= 1;
                            *ext.cast::<u32>() = 248 - 8 * *ext.cast::<u32>();
                            let x = p.add(len - 1);
                            sys::call(sys::SHL, x.cast(), ext.cast());
                            sys::call(sys::SAR, x.cast(), ext.cast());
                        }
                        code::MUL => {
                            if gas < LOW || len < 2 || len >= STACK_LIMIT {
                                break 'table;
                            }
                            gas -= LOW;
                            p.add(len).write(U256::ZERO);
                            len -= 1;
                            sys::call(sys::MUL_MOD, p.add(len - 1).cast(), p.add(len).cast());
                        }
                        code::LT => compare!('table, sys::LT, 2),
                        code::GT => compare!('table, sys::GT, 2),
                        code::EQ => compare!('table, sys::EQ, 2),
                        code::ISZERO => compare!('table, sys::ISZERO, 1),
                        code::JUMP => {
                            if gas < JUMP_DEST || len < 1 {
                                break 'table;
                            }
                            let word = p.add(len - 1);
                            let target = *word.cast::<u32>() as usize;
                            if !fits_word(word) || !(valid!(target)) {
                                break 'table;
                            }
                            gas -= JUMP_DEST;
                            len -= 1;
                            ip = code.add(target + 1);
                        }
                        code::MLOAD => {
                            if gas < VERYLOW || len < 1 {
                                break 'table;
                            }
                            let top = p.add(len - 1);
                            let offset = *top.cast::<u32>() as usize;
                            if !fits_word(top)
                                || num_words(offset.saturating_add(32))
                                    > self.gas.memory().words_num
                            {
                                break 'table;
                            }
                            let word = self.memory.word_ptr(offset);
                            gas -= VERYLOW;
                            if word as usize % 4 == 0 {
                                sys::call(sys::REVCOPY, top.cast(), word);
                            } else {
                                *top = self.memory.get_u256(offset);
                            }
                        }
                        code::MSTORE => {
                            if gas < VERYLOW || len < 2 {
                                break 'table;
                            }
                            let top = p.add(len - 1);
                            let offset = *top.cast::<u32>() as usize;
                            if !fits_word(top) {
                                break 'table;
                            }
                            if num_words(offset.saturating_add(32)) > self.gas.memory().words_num {
                                if cfg!(feature = "memory_limit") {
                                    break 'table;
                                }
                                gas -= VERYLOW;
                                len -= 2;
                                write_back!();
                                if !resize_memory(&mut self.gas, &mut self.memory, offset, 32) {
                                    self.halt_memory_oog();
                                    return;
                                }
                                gas = self.gas.low_word();
                                let word = self.memory.word_ptr(offset);
                                if word as usize % 4 == 0 {
                                    sys::call(sys::REVCOPY, word, p.add(len).cast());
                                } else {
                                    self.memory.set_u256(offset, *p.add(len));
                                }
                                continue 'run;
                            }
                            let word = self.memory.word_ptr(offset);
                            gas -= VERYLOW;
                            len -= 2;
                            if word as usize % 4 == 0 {
                                sys::call(sys::REVCOPY, word, p.add(len).cast());
                            } else {
                                self.memory.set_u256(offset, *p.add(len));
                            }
                        }
                        code::MSTORE8 => {
                            if gas < VERYLOW || len < 2 {
                                break 'table;
                            }
                            let top = p.add(len - 1);
                            let offset = *top.cast::<u32>() as usize;
                            if !fits_word(top) || offset >= 32 * self.gas.memory().words_num {
                                break 'table;
                            }
                            gas -= VERYLOW;
                            len -= 2;
                            self.memory.set(offset, &[*p.add(len).cast::<u8>()]);
                        }
                        code::CALLDATALOAD => {
                            if gas < VERYLOW || len < 1 {
                                break 'table;
                            }
                            let top = p.add(len - 1);
                            let offset = *top.cast::<u32>() as usize;
                            if !fits_word(top) {
                                break 'table;
                            }
                            gas -= VERYLOW;
                            let (input, input_len) = match self.input.input() {
                                CallInput::Bytes(bytes) => (bytes.as_ptr(), bytes.len()),
                                CallInput::SharedBuffer(range) => {
                                    let bytes = self.memory.global_slice(range.clone());
                                    (bytes.as_ptr(), bytes.len())
                                }
                            };
                            if offset.saturating_add(32) <= input_len {
                                set_word_be::<32>(top, input.add(offset));
                            } else {
                                *top = word_past_end(input, input_len, offset);
                            }
                        }
                        0x00 | 0x04 | 0x05 | 0x06 | 0x07 | 0x08 | 0x09 | 0x0a | 0x0c | 0x0d
                        | 0x0e | 0x0f | 0x1a | 0x1e | 0x1f | 0x20 | 0x21 | 0x22 | 0x23 | 0x24
                        | 0x25 | 0x26 | 0x27 | 0x28 | 0x29 | 0x2a | 0x2b | 0x2c | 0x2d | 0x2e
                        | 0x2f | 0x30 | 0x31 | 0x32 | 0x37 | 0x38 | 0x39 | 0x3a | 0x3b | 0x3c
                        | 0x3e | 0x3f | 0x40 | 0x41 | 0x42 | 0x43 | 0x44 | 0x45 | 0x46 | 0x47
                        | 0x48 | 0x49 | 0x4a | 0x4b | 0x4c | 0x4d | 0x4e | 0x4f | 0x54 | 0x55
                        | 0x57 | 0x58 | 0x59 | 0x5c | 0x5d | 0x5e | 0xa0 | 0xa1 | 0xa2 | 0xa3
                        | 0xa4 | 0xa5 | 0xa6 | 0xa7 | 0xa8 | 0xa9 | 0xaa | 0xab | 0xac | 0xad
                        | 0xae | 0xaf | 0xb0 | 0xb1 | 0xb2 | 0xb3 | 0xb4 | 0xb5 | 0xb6 | 0xb7
                        | 0xb8 | 0xb9 | 0xba | 0xbb | 0xbc | 0xbd | 0xbe | 0xbf | 0xc0 | 0xc1
                        | 0xc2 | 0xc3 | 0xc4 | 0xc5 | 0xc6 | 0xc7 | 0xc8 | 0xc9 | 0xca | 0xcb
                        | 0xcc | 0xcd | 0xce | 0xcf | 0xd0 | 0xd1 | 0xd2 | 0xd3 | 0xd4 | 0xd5
                        | 0xd6 | 0xd7 | 0xd8 | 0xd9 | 0xda | 0xdb | 0xdc | 0xdd | 0xde | 0xdf
                        | 0xe0 | 0xe1 | 0xe2 | 0xe3 | 0xe4 | 0xe5 | 0xe6 | 0xe7 | 0xe8 | 0xe9
                        | 0xea | 0xeb | 0xec | 0xed | 0xee | 0xef | 0xf0 | 0xf1 | 0xf2 | 0xf3
                        | 0xf4 | 0xf5 | 0xf6 | 0xf7 | 0xf8 | 0xf9 | 0xfa | 0xfb | 0xfc | 0xfd
                        | 0xfe | 0xff => break 'table,
                        _ => {
                            debug_assert!(false, "opcode {opcode:#x} is in no arm");
                            core::hint::unreachable_unchecked()
                        }
                    }
                    continue 'run;
                }

                let instruction = table.get_unchecked(opcode);
                let cost = instruction.static_gas_word();
                let oog = gas < cost;
                gas = gas.wrapping_sub(cost);
                write_back!();
                if oog {
                    return self.halt_oog();
                }
                instruction.execute(InstructionContext {
                    interpreter: self,
                    host,
                });
                if !self.bytecode.is_not_end() {
                    return;
                }
                p = self.stack.as_mut_ptr();
                ip = self.bytecode.ip();
                gas = self.gas.low_word();
                len = self.stack.len();
            }
        }
    }
}
