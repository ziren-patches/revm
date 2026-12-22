//! The interpreter loop for the zkVM guest (feature `u256-sys`).
//!
//! [`Interpreter::run_fast`] keeps the instruction pointer, the low word of
//! the remaining gas and the stack length in locals, and runs the opcodes
//! that make up most of a mainnet block in line: each is a few instructions
//! around one 256-bit word call.  An arm here handles only the case in which
//! the instruction succeeds; every other case (a stack error, not enough gas,
//! a memory expansion, an operand the word call does not take) and every
//! other opcode goes through the instruction table exactly as
//! [`Interpreter::step`] does, after the locals are written back.
//!
//! The static gas of the arms repeats the instruction table's constants.
//! The loop is compiled for the zkVM only, so no host test runs it: it is
//! checked by executing blocks in the zkVM against their known state roots.

use crate::{
    instruction_context::InstructionContext,
    interpreter::{num_words, Interpreter, STACK_LIMIT},
    interpreter_types::{InterpreterTypes, Jumps, LoopControl, MemoryTr, StackTr},
    u256_sys as sys, Host, InstructionResult, InstructionTable,
};
use bytecode::opcode as op;
use core::ptr::null;
use primitives::U256;

/// `x <- x * y mod m`, the modulus being the word after `y`; zero stands for `2^256`.
const UINT256_MUL: u32 = 0x01_01_00_1D;

// The opcodes the loop runs in line, as the word-sized values it dispatches on.
const POP: usize = op::POP as usize;
const JUMPDEST: usize = op::JUMPDEST as usize;
const PUSH0: usize = op::PUSH0 as usize;
const PUSH1: usize = op::PUSH1 as usize;
const PUSH2: usize = op::PUSH2 as usize;
const PUSH3: usize = op::PUSH3 as usize;
const PUSH4: usize = op::PUSH4 as usize;
const ADD: usize = op::ADD as usize;
const SUB: usize = op::SUB as usize;
const AND: usize = op::AND as usize;
const OR: usize = op::OR as usize;
const XOR: usize = op::XOR as usize;
const SLT: usize = op::SLT as usize;
const SGT: usize = op::SGT as usize;
const SHL: usize = op::SHL as usize;
const SHR: usize = op::SHR as usize;
const SAR: usize = op::SAR as usize;
const NOT: usize = op::NOT as usize;
const SIGNEXTEND: usize = op::SIGNEXTEND as usize;
const MUL: usize = op::MUL as usize;
const LT: usize = op::LT as usize;
const GT: usize = op::GT as usize;
const EQ: usize = op::EQ as usize;
const ISZERO: usize = op::ISZERO as usize;
const JUMP: usize = op::JUMP as usize;
const MLOAD: usize = op::MLOAD as usize;
const MSTORE: usize = op::MSTORE as usize;
const DUP1: usize = op::DUP1 as usize;
const DUP2: usize = op::DUP2 as usize;
const DUP3: usize = op::DUP3 as usize;
const DUP4: usize = op::DUP4 as usize;
const DUP5: usize = op::DUP5 as usize;
const DUP6: usize = op::DUP6 as usize;
const DUP7: usize = op::DUP7 as usize;
const DUP8: usize = op::DUP8 as usize;
const DUP9: usize = op::DUP9 as usize;
const DUP10: usize = op::DUP10 as usize;
const DUP11: usize = op::DUP11 as usize;
const DUP12: usize = op::DUP12 as usize;
const DUP13: usize = op::DUP13 as usize;
const DUP14: usize = op::DUP14 as usize;
const DUP15: usize = op::DUP15 as usize;
const DUP16: usize = op::DUP16 as usize;
const SWAP1: usize = op::SWAP1 as usize;
const SWAP2: usize = op::SWAP2 as usize;
const SWAP3: usize = op::SWAP3 as usize;
const SWAP4: usize = op::SWAP4 as usize;
const SWAP5: usize = op::SWAP5 as usize;
const SWAP6: usize = op::SWAP6 as usize;
const SWAP7: usize = op::SWAP7 as usize;
const SWAP8: usize = op::SWAP8 as usize;
const SWAP9: usize = op::SWAP9 as usize;
const SWAP10: usize = op::SWAP10 as usize;
const SWAP11: usize = op::SWAP11 as usize;
const SWAP12: usize = op::SWAP12 as usize;
const SWAP13: usize = op::SWAP13 as usize;
const SWAP14: usize = op::SWAP14 as usize;
const SWAP15: usize = op::SWAP15 as usize;
const SWAP16: usize = op::SWAP16 as usize;

/// Whether the word is below `2^32`.
#[inline(always)]
unsafe fn fits_word(w: *const U256) -> bool {
    let l = w.cast::<u32>();
    (*l.add(1) | *l.add(2) | *l.add(3) | *l.add(4) | *l.add(5) | *l.add(6) | *l.add(7)) == 0
}

impl<IW: InterpreterTypes> Interpreter<IW> {
    /// Runs until the frame stops.  The caller has checked that the remaining
    /// gas fits a word and that the fork is Shanghai or later.
    #[inline(never)]
    pub(crate) fn run_fast<H: Host + ?Sized>(
        &mut self,
        table: &InstructionTable<IW, H>,
        host: &mut H,
    ) {
        if !self.bytecode.is_not_end() {
            return;
        }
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
        macro_rules! halt {
            ($result:expr) => {{
                self.gas.set_low_word(gas);
                self.bytecode.set_ip(ip);
                self.stack.set_len(len);
                self.halt($result);
                return;
            }};
        }
        // The taken branch of a fused PUSH2 JUMPI whose immediate is at `$imm`:
        // the destination must be a JUMPDEST, whose gas is charged here.
        macro_rules! branch_to {
            ($imm:expr) => {{
                let target = ((*$imm as usize) << 8) | *$imm.add(1) as usize;
                if !(valid!(target)) {
                    halt!(InstructionResult::InvalidJump);
                }
                if gas < 1 {
                    gas = gas.wrapping_sub(1);
                    halt!(InstructionResult::OutOfGas);
                }
                gas -= 1;
                ip = code.add(target + 1);
            }};
        }

        // One arm per opcode, each with its own word call: an arm shared by
        // several opcodes would dispatch a second time on the opcode.
        macro_rules! dup {
            ($l:lifetime, $n:expr) => {{
                if gas < 3 || len < $n || len >= STACK_LIMIT {
                    break $l;
                }
                gas -= 3;
                let top = p.add(len);
                sys::call(sys::COPY, top.cast(), top.sub($n).cast());
                len += 1;
            }};
        }
        macro_rules! swap {
            ($l:lifetime, $n:expr) => {{
                if gas < 3 || len <= $n {
                    break $l;
                }
                gas -= 3;
                let top = p.add(len - 1);
                sys::call(sys::SWAP, top.cast(), top.sub($n).cast());
            }};
        }
        macro_rules! binop {
            ($l:lifetime, $call:expr) => {{
                if gas < 3 || len < 2 {
                    break $l;
                }
                gas -= 3;
                len -= 1;
                sys::call($call, p.add(len - 1).cast(), p.add(len).cast());
            }};
        }
        // A comparison of `$operands` words, its result in the lowest of
        // them; a PUSH2 JUMPI that follows is run with it and reads the
        // result from the call.
        macro_rules! compare {
            ($l:lifetime, $call:expr, $operands:expr) => {{
                if gas < 3 || len < $operands {
                    break $l;
                }
                let x = p.add(len - $operands);
                let y: *const U256 = if $operands == 1 { null() } else { p.add(len - 1) };
                // The result slot is `x`; a PUSH2 needs room above it.
                if *ip == op::PUSH2 && *ip.add(3) == op::JUMPI && len - $operands < STACK_LIMIT - 1 {
                    // The comparison (3), PUSH2 (3) and JUMPI (10).
                    if gas < 16 {
                        break $l;
                    }
                    gas -= 16;
                    len -= $operands;
                    if sys::compare($call, x.cast(), y.cast()) {
                        branch_to!(ip.add(1));
                    } else {
                        ip = ip.add(4);
                    }
                } else {
                    gas -= 3;
                    len -= $operands - 1;
                    sys::call($call, x.cast(), y.cast());
                }
            }};
        }

        'run: loop {
            // SAFETY: the bytecode is padded past its end, the stack buffer
            // holds `STACK_LIMIT` words, and each arm checks the stack depth
            // it reads and writes.
            unsafe {
                // A word-sized opcode: a byte-sized one is sign extended for
                // the range tests of the dispatch, a costly instruction to prove.
                let opcode = *ip as usize;
                ip = ip.add(1);
                'table: {
                    match opcode {
                        POP => {
                            if gas < 2 || len < 1 {
                                break 'table;
                            }
                            gas -= 2;
                            len -= 1;
                        }
                        JUMPDEST => {
                            if gas < 1 {
                                break 'table;
                            }
                            gas -= 1;
                        }
                        PUSH0 => {
                            if gas < 2 || len >= STACK_LIMIT {
                                break 'table;
                            }
                            gas -= 2;
                            sys::set(p.add(len).cast(), 0);
                            len += 1;
                        }
                        PUSH1 => {
                            if gas < 3 || len >= STACK_LIMIT {
                                break 'table;
                            }
                            gas -= 3;
                            sys::set(p.add(len).cast(), *ip as u32);
                            ip = ip.add(1);
                            len += 1;
                        }
                        PUSH2 => {
                            if gas < 3 || len >= STACK_LIMIT {
                                break 'table;
                            }
                            let target = ((*ip as usize) << 8) | *ip.add(1) as usize;
                            let next = *ip.add(2);
                            if next == op::JUMP {
                                // PUSH2 (3), JUMP (8) and the JUMPDEST (1).
                                if gas < 12 || !(valid!(target)) {
                                    break 'table;
                                }
                                gas -= 12;
                                ip = code.add(target + 1);
                            } else if next == op::JUMPI && len >= 1 {
                                // PUSH2 (3) and JUMPI (10).
                                if gas < 13 {
                                    break 'table;
                                }
                                gas -= 13;
                                len -= 1;
                                if sys::compare(sys::ISZERO, p.add(len).cast(), null()) {
                                    ip = ip.add(3);
                                } else {
                                    branch_to!(ip);
                                }
                            } else {
                                gas -= 3;
                                sys::set(p.add(len).cast(), target as u32);
                                ip = ip.add(2);
                                len += 1;
                            }
                        }
                        PUSH3 => {
                            if gas < 3 || len >= STACK_LIMIT {
                                break 'table;
                            }
                            let value =
                                ((*ip as u32) << 16) | ((*ip.add(1) as u32) << 8) | *ip.add(2) as u32;
                            gas -= 3;
                            sys::set(p.add(len).cast(), value);
                            ip = ip.add(3);
                            len += 1;
                        }
                        PUSH4 => {
                            if gas < 3 || len >= STACK_LIMIT {
                                break 'table;
                            }
                            let value = ((*ip as u32) << 24)
                                | ((*ip.add(1) as u32) << 16)
                                | ((*ip.add(2) as u32) << 8)
                                | *ip.add(3) as u32;
                            if value >= sys::ARG_BOUND {
                                break 'table;
                            }
                            gas -= 3;
                            sys::set(p.add(len).cast(), value);
                            ip = ip.add(4);
                            len += 1;
                        }
                        DUP1 => dup!('table, 1),
                        DUP2 => dup!('table, 2),
                        DUP3 => dup!('table, 3),
                        DUP4 => dup!('table, 4),
                        DUP5 => dup!('table, 5),
                        DUP6 => dup!('table, 6),
                        DUP7 => dup!('table, 7),
                        DUP8 => dup!('table, 8),
                        DUP9 => dup!('table, 9),
                        DUP10 => dup!('table, 10),
                        DUP11 => dup!('table, 11),
                        DUP12 => dup!('table, 12),
                        DUP13 => dup!('table, 13),
                        DUP14 => dup!('table, 14),
                        DUP15 => dup!('table, 15),
                        DUP16 => dup!('table, 16),
                        SWAP1 => swap!('table, 1),
                        SWAP2 => swap!('table, 2),
                        SWAP3 => swap!('table, 3),
                        SWAP4 => swap!('table, 4),
                        SWAP5 => swap!('table, 5),
                        SWAP6 => swap!('table, 6),
                        SWAP7 => swap!('table, 7),
                        SWAP8 => swap!('table, 8),
                        SWAP9 => swap!('table, 9),
                        SWAP10 => swap!('table, 10),
                        SWAP11 => swap!('table, 11),
                        SWAP12 => swap!('table, 12),
                        SWAP13 => swap!('table, 13),
                        SWAP14 => swap!('table, 14),
                        SWAP15 => swap!('table, 15),
                        SWAP16 => swap!('table, 16),
                        ADD => binop!('table, sys::ADD),
                        SUB => binop!('table, sys::SUB),
                        AND => binop!('table, sys::AND),
                        OR => binop!('table, sys::OR),
                        XOR => binop!('table, sys::XOR),
                        SLT => binop!('table, sys::SLT),
                        SGT => binop!('table, sys::SGT),
                        SHL => binop!('table, sys::SHL),
                        SHR => binop!('table, sys::SHR),
                        SAR => binop!('table, sys::SAR),
                        NOT => {
                            if gas < 3 || len < 1 {
                                break 'table;
                            }
                            gas -= 3;
                            sys::call(sys::NOT, p.add(len - 1).cast(), null());
                        }
                        SIGNEXTEND => {
                            if gas < 5 || len < 2 {
                                break 'table;
                            }
                            let ext = p.add(len - 1);
                            if !fits_word(ext) || *ext.cast::<u32>() >= 31 {
                                break 'table;
                            }
                            gas -= 5;
                            len -= 1;
                            // The popped word becomes the shift that puts the
                            // sign bit, `8 ext + 7`, at the top of `x`.
                            *ext.cast::<u32>() = 248 - 8 * *ext.cast::<u32>();
                            let x = p.add(len - 1);
                            sys::call(sys::SHL, x.cast(), ext.cast());
                            sys::call(sys::SAR, x.cast(), ext.cast());
                        }
                        MUL => {
                            // The word above the top is free: zeroed, it is the
                            // modulus `2^256` the call reads after `y`.
                            if gas < 5 || len < 2 || len >= STACK_LIMIT {
                                break 'table;
                            }
                            gas -= 5;
                            p.add(len).write(U256::ZERO);
                            len -= 1;
                            sys::call(UINT256_MUL, p.add(len - 1).cast(), p.add(len).cast());
                        }
                        LT => compare!('table, sys::LT, 2),
                        GT => compare!('table, sys::GT, 2),
                        EQ => compare!('table, sys::EQ, 2),
                        ISZERO => compare!('table, sys::ISZERO, 1),
                        JUMP => {
                            // JUMP (8) and the JUMPDEST (1).
                            if gas < 9 || len < 1 {
                                break 'table;
                            }
                            let word = p.add(len - 1);
                            let target = *word.cast::<u32>() as usize;
                            if !fits_word(word) || !(valid!(target)) {
                                break 'table;
                            }
                            gas -= 9;
                            len -= 1;
                            ip = code.add(target + 1);
                        }
                        MLOAD => {
                            if gas < 3 || len < 1 {
                                break 'table;
                            }
                            let top = p.add(len - 1);
                            let offset = *top.cast::<u32>() as usize;
                            if !fits_word(top)
                                || num_words(offset.saturating_add(32)) > self.gas.memory().words_num
                            {
                                break 'table;
                            }
                            let word = self.memory.word_ptr(offset);
                            if word as usize % 4 != 0 {
                                break 'table;
                            }
                            gas -= 3;
                            sys::call(sys::REVCOPY, top.cast(), word);
                        }
                        MSTORE => {
                            if gas < 3 || len < 2 {
                                break 'table;
                            }
                            let top = p.add(len - 1);
                            let offset = *top.cast::<u32>() as usize;
                            if !fits_word(top)
                                || num_words(offset.saturating_add(32)) > self.gas.memory().words_num
                            {
                                break 'table;
                            }
                            let word = self.memory.word_ptr(offset);
                            if word as usize % 4 != 0 {
                                break 'table;
                            }
                            gas -= 3;
                            len -= 2;
                            sys::call(sys::REVCOPY, word, p.add(len).cast());
                        }
                        // Every other opcode, by value: with all 256 values named the
                        // dispatch is one table lookup without a range test.
                          0x00 | 0x04 | 0x05 | 0x06 | 0x07 | 0x08 | 0x09 | 0x0a | 0x0c
                        | 0x0d | 0x0e | 0x0f | 0x1a | 0x1e | 0x1f | 0x20 | 0x21 | 0x22 | 0x23
                        | 0x24 | 0x25 | 0x26 | 0x27 | 0x28 | 0x29 | 0x2a | 0x2b | 0x2c | 0x2d
                        | 0x2e | 0x2f | 0x30 | 0x31 | 0x32 | 0x33 | 0x34 | 0x35 | 0x36 | 0x37
                        | 0x38 | 0x39 | 0x3a | 0x3b | 0x3c | 0x3d | 0x3e | 0x3f | 0x40 | 0x41
                        | 0x42 | 0x43 | 0x44 | 0x45 | 0x46 | 0x47 | 0x48 | 0x49 | 0x4a | 0x4b
                        | 0x4c | 0x4d | 0x4e | 0x4f | 0x53 | 0x54 | 0x55 | 0x57 | 0x58 | 0x59
                        | 0x5a | 0x5c | 0x5d | 0x5e | 0x64 | 0x65 | 0x66 | 0x67 | 0x68 | 0x69
                        | 0x6a | 0x6b | 0x6c | 0x6d | 0x6e | 0x6f | 0x70 | 0x71 | 0x72 | 0x73
                        | 0x74 | 0x75 | 0x76 | 0x77 | 0x78 | 0x79 | 0x7a | 0x7b | 0x7c | 0x7d
                        | 0x7e | 0x7f | 0xa0 | 0xa1 | 0xa2 | 0xa3 | 0xa4 | 0xa5 | 0xa6 | 0xa7
                        | 0xa8 | 0xa9 | 0xaa | 0xab | 0xac | 0xad | 0xae | 0xaf | 0xb0 | 0xb1
                        | 0xb2 | 0xb3 | 0xb4 | 0xb5 | 0xb6 | 0xb7 | 0xb8 | 0xb9 | 0xba | 0xbb
                        | 0xbc | 0xbd | 0xbe | 0xbf | 0xc0 | 0xc1 | 0xc2 | 0xc3 | 0xc4 | 0xc5
                        | 0xc6 | 0xc7 | 0xc8 | 0xc9 | 0xca | 0xcb | 0xcc | 0xcd | 0xce | 0xcf
                        | 0xd0 | 0xd1 | 0xd2 | 0xd3 | 0xd4 | 0xd5 | 0xd6 | 0xd7 | 0xd8 | 0xd9
                        | 0xda | 0xdb | 0xdc | 0xdd | 0xde | 0xdf | 0xe0 | 0xe1 | 0xe2 | 0xe3
                        | 0xe4 | 0xe5 | 0xe6 | 0xe7 | 0xe8 | 0xe9 | 0xea | 0xeb | 0xec | 0xed
                        | 0xee | 0xef | 0xf0 | 0xf1 | 0xf2 | 0xf3 | 0xf4 | 0xf5 | 0xf6 | 0xf7
                        | 0xf8 | 0xf9 | 0xfa | 0xfb | 0xfc | 0xfd | 0xfe | 0xff => break 'table,
                        // SAFETY: the opcode is a byte, and the arms name every byte.
                        _ => core::hint::unreachable_unchecked(),
                    }
                    continue 'run;
                }

                // The instruction table, as `Interpreter::step` runs it.
                let instruction = table.get_unchecked(opcode);
                let cost = instruction.static_gas_word();
                let oog = gas < cost;
                self.gas.set_low_word(gas.wrapping_sub(cost));
                self.bytecode.set_ip(ip);
                self.stack.set_len(len);
                if oog {
                    return self.halt_oog();
                }
                instruction.execute(InstructionContext { interpreter: self, host });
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
