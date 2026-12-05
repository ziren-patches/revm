use crate::{
    gas,
    interpreter_types::{InterpreterTypes, MemoryTr, RuntimeFlag, StackTr},
};
use core::cmp::max;
use primitives::U256;

use crate::InstructionContext;

/// Implements the MLOAD instruction.
///
/// Loads a 32-byte word from memory.
pub fn mload<WIRE: InterpreterTypes, H: ?Sized>(context: InstructionContext<'_, H, WIRE>) {
    //gas!(context.interpreter, gas::VERYLOW);
    #[cfg(all(target_os = "zkvm", feature = "u256-sys"))]
    {
        let len = context.interpreter.stack.len();
        if len < 1 {
            context.interpreter.halt_underflow();
            return;
        }
        // SAFETY: the top word is live and the memory holds 32 bytes at `offset` once resized.
        unsafe {
            let top = context.interpreter.stack.as_mut_ptr().add(len - 1);
            let offset = as_usize_or_fail!(context.interpreter, *top);
            resize_memory!(context.interpreter, offset, 32);
            let word = context.interpreter.memory.word_ptr(offset);
            if word as usize % 4 == 0 {
                crate::u256_sys::call(crate::u256_sys::REVCOPY, top.cast(), word);
            } else {
                *top = context.interpreter.memory.get_u256(offset);
            }
        }
        return;
    }
    #[cfg(not(all(target_os = "zkvm", feature = "u256-sys")))]
    {
        popn_top!([], top, context.interpreter);
        let offset = as_usize_or_fail!(context.interpreter, top);
        resize_memory!(context.interpreter, offset, 32);
        *top = context.interpreter.memory.get_u256(offset);
    }
}

/// Implements the MSTORE instruction.
///
/// Stores a 32-byte word to memory.
pub fn mstore<WIRE: InterpreterTypes, H: ?Sized>(context: InstructionContext<'_, H, WIRE>) {
    //gas!(context.interpreter, gas::VERYLOW);
    #[cfg(all(target_os = "zkvm", feature = "u256-sys"))]
    {
        let len = context.interpreter.stack.len();
        if len < 2 {
            context.interpreter.halt_underflow();
            return;
        }
        // SAFETY: both words are live and the memory holds 32 bytes at `offset` once resized.
        unsafe {
            let p = context.interpreter.stack.as_mut_ptr();
            let offset = as_usize_or_fail!(context.interpreter, *p.add(len - 1));
            context.interpreter.stack.set_len(len - 2);
            resize_memory!(context.interpreter, offset, 32);
            let word = context.interpreter.memory.word_ptr(offset);
            if word as usize % 4 == 0 {
                crate::u256_sys::call(crate::u256_sys::REVCOPY, word, p.add(len - 2).cast());
            } else {
                let value = *p.add(len - 2);
                context.interpreter.memory.set_u256(offset, value);
            }
        }
        return;
    }
    #[cfg(not(all(target_os = "zkvm", feature = "u256-sys")))]
    {
        popn!([offset, value], context.interpreter);
        let offset = as_usize_or_fail!(context.interpreter, offset);
        resize_memory!(context.interpreter, offset, 32);
        context.interpreter.memory.set_u256(offset, value);
    }
}

/// Implements the MSTORE8 instruction.
///
/// Stores a single byte to memory.
pub fn mstore8<WIRE: InterpreterTypes, H: ?Sized>(context: InstructionContext<'_, H, WIRE>) {
    //gas!(context.interpreter, gas::VERYLOW);
    popn!([offset, value], context.interpreter);
    let offset = as_usize_or_fail!(context.interpreter, offset);
    resize_memory!(context.interpreter, offset, 1);
    context.interpreter.memory.set(offset, &[value.byte(0)]);
}

/// Implements the MSIZE instruction.
///
/// Gets the size of active memory in bytes.
pub fn msize<WIRE: InterpreterTypes, H: ?Sized>(context: InstructionContext<'_, H, WIRE>) {
    //gas!(context.interpreter, gas::BASE);
    push!(
        context.interpreter,
        U256::from(context.interpreter.memory.size())
    );
}

/// Implements the MCOPY instruction.
///
/// EIP-5656: Memory copying instruction that copies memory from one location to another.
pub fn mcopy<WIRE: InterpreterTypes, H: ?Sized>(context: InstructionContext<'_, H, WIRE>) {
    check!(context.interpreter, CANCUN);
    popn!([dst, src, len], context.interpreter);

    // Into usize or fail
    let len = as_usize_or_fail!(context.interpreter, len);
    // Deduce gas
    gas_or_fail!(context.interpreter, gas::copy_cost_verylow(len));
    if len == 0 {
        return;
    }

    let dst = as_usize_or_fail!(context.interpreter, dst);
    let src = as_usize_or_fail!(context.interpreter, src);
    // Resize memory
    resize_memory!(context.interpreter, max(dst, src), len);
    // Copy memory in place
    context.interpreter.memory.copy(dst, src, len);
}
