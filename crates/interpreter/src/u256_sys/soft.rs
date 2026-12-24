//! The 256-bit word calls in software, for every target but the zkVM.
//!
//! [`result`] is the zkVM executor's definition of the word operations, limb by limb, and
//! [`call`] and [`set`] apply the argument checks of the word chips that do not depend on
//! the address space: alignment, two slots apart, and an argument below the field modulus.

use super::*;

/// A word as eight little-endian 32-bit limbs.
pub type Limbs = [u32; 8];

/// Whether the code names a call that reads the word at `y`.
pub const fn reads_y(code: u32) -> bool {
    !matches!(code, SET | NOT | ISZERO)
}

/// `op(y, x)`, the word a call of `code` writes to `x`, for the codes [`COPY`]..=[`SAR`]
/// but [`SET`]. The call of [`SWAP`] also writes the previous `x` to `y`.
///
/// # Panics
///
/// Panics on any other code.
pub fn result(code: u32, x: &Limbs, y: &Limbs) -> Limbs {
    let flag = |b: bool| {
        let mut r = [0u32; 8];
        r[0] = u32::from(b);
        r
    };
    match code {
        COPY | SWAP => *y,
        REVCOPY => core::array::from_fn(|i| y[7 - i].swap_bytes()),
        ADD => add(y, x),
        SUB => sub(y, x),
        AND => core::array::from_fn(|i| y[i] & x[i]),
        OR => core::array::from_fn(|i| y[i] | x[i]),
        XOR => core::array::from_fn(|i| y[i] ^ x[i]),
        NOT => core::array::from_fn(|i| !x[i]),
        LT => flag(lt(y, x)),
        GT => flag(lt(x, y)),
        SLT => flag(slt(y, x)),
        SGT => flag(slt(x, y)),
        EQ => flag(x == y),
        ISZERO => flag(x.iter().all(|w| *w == 0)),
        SHL => shift(x, y, false, false),
        SHR => shift(x, y, true, false),
        SAR => shift(x, y, true, true),
        _ => panic!("not a 256-bit word call: {code:#x}"),
    }
}

/// `x` shifted by `y` bits, left, or right with a zero or sign fill; a shift of 256 or more
/// leaves only the fill.
fn shift(x: &Limbs, y: &Limbs, right: bool, signed: bool) -> Limbs {
    let fill = if signed && x[7] >> 31 == 1 {
        u32::MAX
    } else {
        0
    };
    if y[1..].iter().any(|w| *w != 0) || y[0] >= 256 {
        return [fill; 8];
    }
    let (words, bits) = ((y[0] / 32) as isize, y[0] % 32);
    let get = |i: isize| {
        if (0..8).contains(&i) {
            x[i as usize]
        } else if i < 0 {
            0
        } else {
            fill
        }
    };
    core::array::from_fn(|i| {
        let i = i as isize;
        let (near, far) = if right {
            (get(i + words), get(i + words + 1))
        } else {
            (get(i - words), get(i - words - 1))
        };
        match (bits, right) {
            (0, _) => near,
            (b, true) => (near >> b) | (far << (32 - b)),
            (b, false) => (near << b) | (far >> (32 - b)),
        }
    })
}

fn add(a: &Limbs, b: &Limbs) -> Limbs {
    let mut r = [0u32; 8];
    let mut carry = 0u64;
    for i in 0..8 {
        let s = u64::from(a[i]) + u64::from(b[i]) + carry;
        r[i] = s as u32;
        carry = s >> 32;
    }
    r
}

fn sub(a: &Limbs, b: &Limbs) -> Limbs {
    let mut r = [0u32; 8];
    let mut borrow = 0i64;
    for i in 0..8 {
        let d = i64::from(a[i]) - i64::from(b[i]) - borrow;
        r[i] = d as u32;
        borrow = i64::from(d < 0);
    }
    r
}

fn lt(a: &Limbs, b: &Limbs) -> bool {
    for i in (0..8).rev() {
        if a[i] != b[i] {
            return a[i] < b[i];
        }
    }
    false
}

fn slt(a: &Limbs, b: &Limbs) -> bool {
    let (na, nb) = (a[7] >> 31 == 1, b[7] >> 31 == 1);
    if na == nb {
        lt(a, b)
    } else {
        na
    }
}

/// `x * y mod 2^256`.
fn mul(x: &Limbs, y: &Limbs) -> Limbs {
    let mut r = [0u32; 8];
    for i in 0..8 {
        let mut carry = 0u64;
        for j in 0..8 - i {
            let t = u64::from(x[i]) * u64::from(y[j]) + u64::from(r[i + j]) + carry;
            r[i + j] = t as u32;
            carry = t >> 32;
        }
    }
    r
}

/// Panics unless `[a, a + a_len)` and `[b, b + b_len)` are apart.
fn assert_apart(a: usize, a_len: usize, b: usize, b_len: usize) {
    assert!(
        a + a_len <= b || b + b_len <= a,
        "word slots overlap: {a:#x} {b:#x}"
    );
}

/// Panics unless `p` is a slot address the chips take, up to the address range.
fn assert_slot(p: usize) {
    assert!(p != 0 && p % 4 == 0, "word slot not aligned: {p:#x}");
}

/// The call of `code` on the words at `x` and `y`.
///
/// # Safety
///
/// `x` must point at 32 writable bytes, and `y`, for a code that reads it, at 32 bytes, or at
/// 64 for [`MUL_MOD`]; [`SWAP`] also writes `y`.
///
/// # Panics
///
/// Panics on an argument the chips reject (the address range apart), on a code that is not a
/// word call, and on [`MUL_MOD`] with a modulus other than zero.
pub unsafe fn call(code: u32, x: *mut u8, y: *const u8) {
    assert_slot(x as usize);
    let xp = x.cast::<Limbs>();
    if code == MUL_MOD {
        assert_slot(y as usize);
        assert_apart(x as usize, 32, y as usize, 64);
        let yp = y.cast::<Limbs>();
        assert!(yp.add(1).read() == [0u32; 8], "modulus other than 2^256");
        xp.write(mul(&xp.read(), &yp.read()));
        return;
    }
    if !reads_y(code) {
        assert!(
            code == NOT || code == ISZERO,
            "not a one-word call: {code:#x}"
        );
        xp.write(result(code, &xp.read(), &[0u32; 8]));
        return;
    }
    assert_slot(y as usize);
    assert_apart(x as usize, 32, y as usize, 32);
    let yp = y.cast::<Limbs>();
    let (xv, yv) = (xp.read(), yp.read());
    xp.write(result(code, &xv, &yv));
    if code == SWAP {
        yp.cast_mut().write(xv);
    }
}

/// `*x = value`, zero extended.
///
/// # Safety
///
/// `x` must point at 32 writable bytes.
///
/// # Panics
///
/// Panics on an argument the chip rejects (the address range apart).
pub unsafe fn set(x: *mut u8, value: u32) {
    assert_slot(x as usize);
    assert!(
        value < ARG_BOUND,
        "SET value not below the field modulus: {value:#x}"
    );
    let mut r = [0u32; 8];
    r[0] = value;
    x.cast::<Limbs>().write(r);
}

#[cfg(test)]
mod tests {
    use super::*;
    use primitives::{I256, U256};

    fn next(state: &mut u64) -> u64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state
    }

    /// A word near one of the edges the operations tell apart: a random width, a power of
    /// two and its neighbours, a small value, a small negative value.
    fn word(state: &mut u64) -> U256 {
        let random = U256::from_limbs([next(state), next(state), next(state), next(state)]);
        let power = U256::ONE << ((next(state) % 256) as usize);
        match next(state) % 9 {
            0 => power,
            1 => power - U256::ONE,
            2 => power.wrapping_add(U256::ONE),
            3 => U256::from(next(state) % 600),
            4 => U256::ZERO.wrapping_sub(U256::from(next(state) % 600)),
            5 => random >> ((next(state) % 257) as usize).min(255),
            6 => U256::MAX,
            _ => random,
        }
    }

    fn limbs(w: U256) -> Limbs {
        let b: [u8; 32] = w.to_le_bytes();
        core::array::from_fn(|i| u32::from_le_bytes(b[4 * i..4 * i + 4].try_into().unwrap()))
    }

    fn signed(w: U256) -> I256 {
        I256::from_raw(w)
    }

    /// `op(y, x)` in the arithmetic of `U256`, with the EVM's meaning of each operation.
    fn expected(code: u32, x: U256, y: U256) -> U256 {
        let flag = |b: bool| U256::from(b as u8);
        let amount = if y < U256::from(256) {
            Some(y.as_limbs()[0] as usize)
        } else {
            None
        };
        match code {
            COPY | SWAP => y,
            REVCOPY => U256::from_be_bytes(y.to_le_bytes::<32>()),
            ADD => y.wrapping_add(x),
            SUB => y.wrapping_sub(x),
            AND => y & x,
            OR => y | x,
            XOR => y ^ x,
            NOT => !x,
            LT => flag(y < x),
            GT => flag(y > x),
            SLT => flag(signed(y) < signed(x)),
            SGT => flag(signed(y) > signed(x)),
            EQ => flag(y == x),
            ISZERO => flag(x.is_zero()),
            SHL => amount.map_or(U256::ZERO, |s| x << s),
            SHR => amount.map_or(U256::ZERO, |s| x >> s),
            SAR => match amount {
                Some(s) => x.arithmetic_shr(s),
                None if x.bit(255) => U256::MAX,
                None => U256::ZERO,
            },
            _ => unreachable!(),
        }
    }

    #[test]
    fn calls_match_the_word_arithmetic() {
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let codes = [
            COPY, SWAP, REVCOPY, ADD, SUB, AND, OR, XOR, NOT, LT, GT, SLT, SGT, EQ, ISZERO, SHL,
            SHR, SAR,
        ];
        for round in 0..300_000 {
            let x = word(&mut state);
            let y = match round % 5 {
                0 => x,
                1 => U256::from(next(&mut state) % 300),
                _ => word(&mut state),
            };
            for code in codes {
                let mut slots = [x, y];
                let p = slots.as_mut_ptr();
                let second = if reads_y(code) {
                    unsafe { p.add(1).cast::<u8>() }
                } else {
                    core::ptr::null()
                };
                unsafe { call(code, p.cast(), second) };
                assert_eq!(slots[0], expected(code, x, y), "{code:#x} {x} {y}");
                assert_eq!(
                    slots[1],
                    if code == SWAP { x } else { y },
                    "{code:#x} {x} {y}"
                );
                assert_eq!(limbs(slots[0]), result(code, &limbs(x), &limbs(y)));
            }
            let mut slots = [x, y, U256::ZERO];
            let p = slots.as_mut_ptr();
            unsafe { call(MUL_MOD, p.cast(), p.add(1).cast()) };
            assert_eq!(slots, [x.wrapping_mul(y), y, U256::ZERO], "{x} {y}");
            let value = (next(&mut state) as u32) % ARG_BOUND;
            unsafe { set(p.cast(), value) };
            assert_eq!(slots[0], U256::from(value));
        }
    }

    #[test]
    #[should_panic(expected = "overlap")]
    fn a_call_on_one_slot_twice_is_refused() {
        let mut slot = U256::ONE;
        let p = (&raw mut slot).cast::<u8>();
        unsafe { call(ADD, p, p) };
    }

    #[test]
    #[should_panic(expected = "field modulus")]
    fn a_set_of_the_field_modulus_is_refused() {
        let mut slot = U256::ONE;
        unsafe { set((&raw mut slot).cast(), ARG_BOUND) };
    }
}
