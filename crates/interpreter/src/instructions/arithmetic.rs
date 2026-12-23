use super::i256::{i256_div, i256_mod};
use crate::{
    gas,
    interpreter_types::{InterpreterTypes, RuntimeFlag, StackTr},
    InstructionContext,
};
use primitives::U256;

/// `a / b` and `a % b` for the operand shapes that need no 256-bit division,
/// `None` for the rest.  `b` is not zero.
///
/// On the reth guest a 256-bit division is about 400 cycles (a hinted
/// quotient and two multiplications that check it), and seven of eight
/// `DIV`/`MOD` operand pairs of mainnet blocks have one of these shapes:
/// both below 2^64 (30%), `b` a power of two (35%), `a < b` (12%).
#[inline]
fn div_rem_short(a: &U256, b: &U256, want_rem: bool) -> Option<U256> {
    let (x, y) = (a.as_limbs(), b.as_limbs());
    if y[1] | y[2] | y[3] == 0 {
        if x[1] | x[2] | x[3] == 0 {
            let (x, y) = (x[0], y[0]);
            let r = if (x | y) >> 32 == 0 {
                let (x, y) = (x as u32, y as u32);
                (if want_rem { x % y } else { x / y }) as u64
            } else if want_rem {
                x % y
            } else {
                x / y
            };
            return Some(U256::from_limbs([r, 0, 0, 0]));
        }
    } else if a < b {
        return Some(if want_rem { *a } else { U256::ZERO });
    }
    let top = if y[3] != 0 {
        3
    } else if y[2] != 0 {
        2
    } else if y[1] != 0 {
        1
    } else {
        0
    };
    let limb = y[top];
    if limb & (limb - 1) != 0 || y[..top].iter().any(|l| *l != 0) {
        return None;
    }
    let mut out = [0u64; 4];
    if want_rem {
        out[..top].copy_from_slice(&x[..top]);
        out[top] = x[top] & (limb - 1);
    } else {
        let s = limb.trailing_zeros();
        for i in top..4 {
            let hi = if i + 1 < 4 && s != 0 {
                x[i + 1] << (64 - s)
            } else {
                0
            };
            out[i - top] = (x[i] >> s) | hi;
        }
    }
    Some(U256::from_limbs(out))
}

/// Implements the ADD instruction - adds two values from stack.
pub fn add<WIRE: InterpreterTypes, H: ?Sized>(context: InstructionContext<'_, H, WIRE>) {
    #[cfg(feature = "u256-sys")]
    {
        binop_sys!(context.interpreter, crate::u256_sys::ADD);
        return;
    }
    #[cfg(not(feature = "u256-sys"))]
    {
        //gas!(context.interpreter, gas::VERYLOW);
        popn_top!([op1], op2, context.interpreter);
        *op2 = op1.wrapping_add(*op2);
    }
}

/// Implements the MUL instruction - multiplies two values from stack.
pub fn mul<WIRE: InterpreterTypes, H: ?Sized>(context: InstructionContext<'_, H, WIRE>) {
    //gas!(context.interpreter, gas::LOW);
    popn_top!([op1], op2, context.interpreter);
    *op2 = op1.wrapping_mul(*op2);
}

/// Implements the SUB instruction - subtracts two values from stack.
pub fn sub<WIRE: InterpreterTypes, H: ?Sized>(context: InstructionContext<'_, H, WIRE>) {
    #[cfg(feature = "u256-sys")]
    {
        binop_sys!(context.interpreter, crate::u256_sys::SUB);
        return;
    }
    #[cfg(not(feature = "u256-sys"))]
    {
        //gas!(context.interpreter, gas::VERYLOW);
        popn_top!([op1], op2, context.interpreter);
        *op2 = op1.wrapping_sub(*op2);
    }
}

/// Implements the DIV instruction - divides two values from stack.
pub fn div<WIRE: InterpreterTypes, H: ?Sized>(context: InstructionContext<'_, H, WIRE>) {
    //gas!(context.interpreter, gas::LOW);
    popn_top!([op1], op2, context.interpreter);
    if !op2.is_zero() {
        *op2 = match div_rem_short(&op1, op2, false) {
            Some(q) => q,
            None => op1.wrapping_div(*op2),
        };
    }
}

/// Implements the SDIV instruction.
///
/// Performs signed division of two values from stack.
pub fn sdiv<WIRE: InterpreterTypes, H: ?Sized>(context: InstructionContext<'_, H, WIRE>) {
    //gas!(context.interpreter, gas::LOW);
    popn_top!([op1], op2, context.interpreter);
    *op2 = i256_div(op1, *op2);
}

/// Implements the MOD instruction.
///
/// Pops two values from stack and pushes the remainder of their division.
pub fn rem<WIRE: InterpreterTypes, H: ?Sized>(context: InstructionContext<'_, H, WIRE>) {
    //gas!(context.interpreter, gas::LOW);
    popn_top!([op1], op2, context.interpreter);
    if !op2.is_zero() {
        *op2 = match div_rem_short(&op1, op2, true) {
            Some(r) => r,
            None => op1.wrapping_rem(*op2),
        };
    }
}

/// Implements the SMOD instruction.
///
/// Performs signed modulo of two values from stack.
pub fn smod<WIRE: InterpreterTypes, H: ?Sized>(context: InstructionContext<'_, H, WIRE>) {
    //gas!(context.interpreter, gas::LOW);
    popn_top!([op1], op2, context.interpreter);
    *op2 = i256_mod(op1, *op2)
}

/// Implements the ADDMOD instruction.
///
/// Pops three values from stack and pushes (a + b) % n.
pub fn addmod<WIRE: InterpreterTypes, H: ?Sized>(context: InstructionContext<'_, H, WIRE>) {
    //gas!(context.interpreter, gas::MID);
    popn_top!([op1, op2], op3, context.interpreter);
    *op3 = op1.add_mod(op2, *op3)
}

/// Implements the MULMOD instruction.
///
/// Pops three values from stack and pushes (a * b) % n.
pub fn mulmod<WIRE: InterpreterTypes, H: ?Sized>(context: InstructionContext<'_, H, WIRE>) {
    //gas!(context.interpreter, gas::MID);
    popn_top!([op1, op2], op3, context.interpreter);
    *op3 = op1.mul_mod(op2, *op3)
}

/// Implements the EXP instruction - exponentiates two values from stack.
pub fn exp<WIRE: InterpreterTypes, H: ?Sized>(context: InstructionContext<'_, H, WIRE>) {
    let spec_id = context.interpreter.runtime_flag.spec_id();
    popn_top!([op1], op2, context.interpreter);
    gas_or_fail!(context.interpreter, gas::exp_cost(spec_id, *op2));
    *op2 = op1.pow(*op2);
}

/// Implements the `SIGNEXTEND` opcode as defined in the Ethereum Yellow Paper.
///
/// In the yellow paper `SIGNEXTEND` is defined to take two inputs, we will call them
/// `x` and `y`, and produce one output.
///
/// The first `t` bits of the output (numbering from the left, starting from 0) are
/// equal to the `t`-th bit of `y`, where `t` is equal to `256 - 8(x + 1)`.
///
/// The remaining bits of the output are equal to the corresponding bits of `y`.
///
/// **Note**: If `x >= 32` then the output is equal to `y` since `t <= 0`.
///
/// To efficiently implement this algorithm in the case `x < 32` we do the following.
///
/// Let `b` be equal to the `t`-th bit of `y` and let `s = 255 - t = 8x + 7`
/// (this is effectively the same index as `t`, but numbering the bits from the
/// right instead of the left).
///
/// We can create a bit mask which is all zeros up to and including the `t`-th bit,
/// and all ones afterwards by computing the quantity `2^s - 1`.
///
/// We can use this mask to compute the output depending on the value of `b`.
///
/// If `b == 1` then the yellow paper says the output should be all ones up to
/// and including the `t`-th bit, followed by the remaining bits of `y`; this is equal to
/// `y | !mask` where `|` is the bitwise `OR` and `!` is bitwise negation.
///
/// Similarly, if `b == 0` then the yellow paper says the output should start with all zeros,
/// then end with bits from `b`; this is equal to `y & mask` where `&` is bitwise `AND`.
pub fn signextend<WIRE: InterpreterTypes, H: ?Sized>(context: InstructionContext<'_, H, WIRE>) {
    //gas!(context.interpreter, gas::LOW);
    popn_top!([ext], x, context.interpreter);
    // For 31 we also don't need to do anything.
    if ext < U256::from(31) {
        let ext = ext.as_limbs()[0];
        let bit_index = (8 * ext + 7) as usize;
        let bit = x.bit(bit_index);
        let mask = (U256::from(1) << bit_index) - U256::from(1);
        *x = if bit { *x | !mask } else { *x & mask };
    }
}

#[cfg(test)]
mod div_rem_short_tests {
    use super::*;

    fn next(state: &mut u64) -> u64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state
    }

    /// A value of one of the shapes the short paths tell apart: a random
    /// width, or a power of two, or a power of two less or plus one.
    fn operand(state: &mut u64) -> U256 {
        let bits = (next(state) % 257) as usize;
        let random = U256::from_limbs([next(state), next(state), next(state), next(state)]);
        let value = if bits == 0 {
            U256::ZERO
        } else {
            random >> (256 - bits)
        };
        let power = U256::ONE << ((next(state) % 256) as usize);
        match next(state) % 6 {
            0 => power,
            1 => power - U256::ONE,
            2 => power.wrapping_add(U256::ONE),
            _ => value,
        }
    }

    #[test]
    fn short_paths_match_the_division() {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let (mut taken, mut left) = (0u32, 0u32);
        for _ in 0..200_000 {
            let (a, b) = (operand(&mut state), operand(&mut state));
            if b.is_zero() {
                continue;
            }
            for want_rem in [false, true] {
                let expected = if want_rem {
                    a.wrapping_rem(b)
                } else {
                    a.wrapping_div(b)
                };
                match div_rem_short(&a, &b, want_rem) {
                    Some(got) => {
                        assert_eq!(got, expected, "{a} {b} {want_rem}");
                        taken += 1;
                    }
                    None => left += 1,
                }
            }
        }
        assert!(taken > 50_000 && left > 50_000, "{taken} {left}");
    }
}
