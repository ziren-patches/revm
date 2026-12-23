//! The opcodes the in-line loop runs for its gas, against the plain loop.
//!
//! A test of results does not see a loop that runs opcodes the gas does not pay for and
//! then halts as it should: the outcome is the same however many such opcodes there are.
//! This test counts opcodes (feature `op-count` of the interpreter) for whole transactions
//! made to give the most work for the gas: a contract that calls, in a loop and with
//! little gas, a long run of cheap opcodes without a jump (as contract code, as init
//! code, after a memory expansion, as the transaction's own frame), and loops that leave
//! the in-line loop at every other opcode, grow the memory a word at a time, or hash.
//!
//! For every transaction it asserts that the two loops give the same result, that they
//! run the same number of opcodes, and that this is at most one opcode for a unit of gas
//! used (the rate of a run of `JUMPDEST`, the cheapest opcode). The count is of the opcodes
//! a loop dispatches on: a group that an instruction runs as one counts once.
//!
//! Run with `cargo test --release --features work --test work -- --nocapture`.

use fork_interpreter::op_count;
use fork_revm::{
    context::{Context, TxEnv},
    database::{CacheDB, EmptyDB},
    primitives::{hardfork::SpecId, Address, Bytes, TxKind, U256},
    state::{AccountInfo, Bytecode},
    ExecuteEvm, MainBuilder, MainContext,
};

const STATICCALL: u8 = 0xfa;
const CALL: u8 = 0xf1;
const CREATE: u8 = 0xf0;
const CODECOPY: u8 = 0x39;
const JUMPDEST: u8 = 0x5b;
const JUMP: u8 = 0x56;
const POP: u8 = 0x50;
const PUSH0: u8 = 0x5f;
const PUSH20: u8 = 0x73;
const CALLER: u8 = 0x33;
const MSTORE8: u8 = 0x53;

/// The longest code of a contract.
const MAX_CODE: usize = 24576;

fn address(i: usize) -> Address {
    let mut a = [0u8; 20];
    a[0] = 0xcc;
    a[19] = i as u8 + 1;
    Address::from(a)
}

fn push(code: &mut Vec<u8>, value: u64) {
    if value == 0 {
        code.push(PUSH0);
        return;
    }
    let bytes = value.to_be_bytes();
    let first = bytes.iter().position(|b| *b != 0).unwrap();
    code.push(0x5f + (8 - first) as u8);
    code.extend(&bytes[first..]);
}

/// `CALLER`, then `unit` repeated up to `len` bytes: no jump, the stack never empty.
fn straight(unit: &[u8], len: usize) -> Vec<u8> {
    let mut code = vec![CALLER];
    while code.len() + unit.len() <= len {
        code.extend(unit);
    }
    code
}

/// A loop that calls contract `callee` with `gas` and no input until its own gas is gone.
fn call_loop(opcode: u8, callee: usize, gas: u64) -> Vec<u8> {
    let mut code = vec![JUMPDEST, PUSH0, PUSH0, PUSH0, PUSH0];
    if opcode == CALL {
        code.push(PUSH0);
    }
    code.push(PUSH20);
    code.extend(address(callee).as_slice());
    push(&mut code, gas);
    code.extend([opcode, POP, PUSH0, JUMP]);
    code
}

/// Copies the `init` code that follows it to memory and creates a contract from it.
fn factory(init: &[u8]) -> Vec<u8> {
    let mut code = vec![];
    let at = 14;
    assert!(init.len() >= 256 && init.len() < 65536);
    push(&mut code, init.len() as u64);
    push(&mut code, at);
    code.extend([PUSH0, CODECOPY]);
    push(&mut code, init.len() as u64);
    code.extend([PUSH0, PUSH0, CREATE, 0x00]);
    assert_eq!(code.len(), at as usize);
    code.extend(init);
    code
}

/// Grows the memory for about `gas`, then runs `unit` to the end of `len` bytes.
fn expand_then_straight(unit: &[u8], len: usize, gas: u64) -> Vec<u8> {
    let mut words = 1u64;
    while 3 * (words + 1) + (words + 1) * (words + 1) / 512 <= gas {
        words += 1;
    }
    let mut code = vec![CALLER, CALLER];
    push(&mut code, words * 32 - 1);
    code.push(MSTORE8);
    while code.len() + unit.len() <= len {
        code.extend(unit);
    }
    code
}

struct Run {
    opcodes: u64,
    gas_used: u64,
    result: String,
}

/// One transaction of `gas` to the first of `codes`, in the plain loop only or not.
fn run(codes: &[Vec<u8>], gas: u64, plain_only: bool) -> Run {
    let mut db = CacheDB::new(EmptyDB::default());
    let from = Address::from([0xaa; 20]);
    let rich = AccountInfo {
        balance: U256::from(10u64).pow(U256::from(20)),
        ..Default::default()
    };
    db.insert_account_info(from, rich);
    for (i, code) in codes.iter().enumerate() {
        let code = Bytecode::new_raw(Bytes::from(code.clone()));
        let info = AccountInfo {
            balance: U256::ZERO,
            nonce: 1,
            code_hash: code.hash_slow(),
            code: Some(code),
        };
        db.insert_account_info(address(i), info);
    }
    let context = Context::mainnet()
        .with_db(db)
        .modify_cfg_chained(|c| {
            c.spec = SpecId::OSAKA;
            c.tx_gas_limit_cap = Some(u64::MAX);
        })
        .modify_block_chained(|b| b.gas_limit = u64::MAX);
    let mut evm = context.build_mainnet();
    let tx = TxEnv::builder()
        .caller(from)
        .kind(TxKind::Call(address(0)))
        .gas_limit(gas)
        .gas_price(0)
        .build()
        .unwrap();
    op_count::set_plain_only(plain_only);
    op_count::take();
    let outcome = evm.transact(tx).expect("a valid transaction");
    let opcodes = op_count::take();
    op_count::set_plain_only(false);
    Run {
        opcodes,
        gas_used: outcome.result.gas_used(),
        result: format!("{:?}", outcome.result),
    }
}

struct Totals {
    shapes: u32,
    most_per_gas: f64,
}

fn measure(totals: &mut Totals, name: &str, codes: &[Vec<u8>], gas: u64) {
    let plain = run(codes, gas, true);
    let fast = run(codes, gas, false);
    assert_eq!(fast.result, plain.result, "{name}: the loops disagree");
    let used = fast.gas_used;
    let per_gas = fast.opcodes as f64 / used as f64;
    println!(
        "{name:62} gas {used:8} opcodes {:8} = {per_gas:.3} per gas",
        fast.opcodes
    );
    assert_eq!(
        fast.opcodes, plain.opcodes,
        "{name}: the loops run different numbers of opcodes"
    );
    assert!(
        fast.opcodes <= used,
        "{name}: {} opcodes for {used} gas",
        fast.opcodes
    );
    totals.shapes += 1;
    totals.most_per_gas = totals.most_per_gas.max(per_gas);
}

/// `prefix`, then a loop of `body` repeated `repeat` times that runs until the gas is gone.
fn looped(prefix: &[u8], body: &[u8], repeat: usize) -> Vec<u8> {
    let mut code = prefix.to_vec();
    let dest = code.len() as u64;
    code.push(JUMPDEST);
    for _ in 0..repeat {
        code.extend(body);
    }
    push(&mut code, dest);
    code.push(JUMP);
    code
}

#[test]
fn the_loops_run_the_same_opcodes_and_at_most_one_for_a_unit_of_gas() {
    let mut totals = Totals {
        shapes: 0,
        most_per_gas: 0.0,
    };
    let gas = 1_000_000;
    let units: [(&str, &[u8]); 6] = [
        ("NOT", &[0x19]),
        ("DUP1 MUL", &[0x80, 0x02]),
        ("DUP1 POP", &[0x80, 0x50]),
        ("CALLER POP", &[0x33, 0x50]),
        (
            "DUP1 ISZERO PUSH2 JUMPI",
            &[0x80, 0x15, 0x61, 0xff, 0xff, 0x57],
        ),
        ("JUMPDEST", &[0x5b]),
    ];
    for (unit_name, unit) in units {
        for len in [64, 600, 4096, MAX_CODE] {
            let callee = straight(unit, len);
            let len = callee.len() as u64;
            for call_gas in [
                0,
                1,
                len / 2,
                len - 1,
                len,
                len + 1,
                2 * len,
                4 * len,
                16 * len,
            ] {
                let name = format!("{unit_name} x {len} bytes, STATICCALL with {call_gas} gas");
                let codes = [call_loop(STATICCALL, 1, call_gas), callee.clone()];
                measure(&mut totals, &name, &codes, gas);
            }
            for extra in [len - 1, len] {
                let name =
                    format!("{unit_name} x {len} bytes, transaction with {extra} gas over 21000");
                measure(&mut totals, &name, &[callee.clone()], 21000 + extra);
            }
        }
        let run_gas = 4 * MAX_CODE as u64;
        let callee = expand_then_straight(unit, MAX_CODE, run_gas - 40);
        let name = format!("memory expansion, then {unit_name}, CALL with {run_gas} gas");
        measure(
            &mut totals,
            &name,
            &[call_loop(CALL, 1, run_gas), callee],
            gas,
        );

        let init = straight(unit, MAX_CODE);
        for call_gas in (0..12).map(|i| 62_000 + 500 * i).chain([90_000, 140_000]) {
            let name = format!(
                "init code {unit_name} x {MAX_CODE} bytes, factory called with {call_gas} gas"
            );
            let codes = [call_loop(CALL, 1, call_gas), factory(&init)];
            measure(&mut totals, &name, &codes, gas);
        }
    }
    let loops: [(&str, Vec<u8>); 10] = [
        (
            "loop of PC POP: a table opcode, then one in line",
            looped(&[], &[0x58, POP], 100),
        ),
        ("loop of MSIZE POP", looped(&[], &[0x59, POP], 100)),
        (
            "loop of CALLER POP: both in line",
            looped(&[], &[CALLER, POP], 100),
        ),
        (
            "loop of PC CALLER POP POP",
            looped(&[], &[0x58, CALLER, POP, POP], 50),
        ),
        ("loop of JUMPDEST", looped(&[], &[JUMPDEST], 200)),
        (
            "MSTORE one word further each time",
            looped(&[PUSH0], &[0x80, 0x80, 0x52, 0x60, 32, 0x01], 1),
        ),
        (
            "MSTORE one word further each time, offsets 1 mod 32",
            looped(&[0x60, 1], &[0x80, 0x80, 0x52, 0x60, 32, 0x01], 1),
        ),
        (
            "KECCAK256 of 64 bytes, inputs that share a memo entry",
            looped(
                &[PUSH0],
                &[
                    0x80, 0x60, 8, 0x52, 0x60, 64, PUSH0, 0x20, POP, 0x60, 1, 0x01,
                ],
                1,
            ),
        ),
        (
            "KECCAK256 of 64 bytes, an input for every memo entry",
            looped(
                &[PUSH0],
                &[0x80, PUSH0, 0x52, 0x60, 64, PUSH0, 0x20, POP, 0x60, 1, 0x01],
                1,
            ),
        ),
        (
            "MLOAD and MSTORE in paid memory",
            looped(&[PUSH0], &[0x80, 0x51, POP, 0x80, 0x80, 0x52], 20),
        ),
    ];
    for (name, code) in loops {
        measure(&mut totals, name, &[code], gas);
    }
    let fresh = [
        call_loop(STATICCALL, 1, 50_000),
        vec![CALLER, PUSH0, 0x52, 0x00],
    ];
    measure(
        &mut totals,
        "MSTORE expansion in a new frame each time",
        &fresh,
        gas,
    );
    let empty = [call_loop(STATICCALL, 1, 50_000), vec![0x00]];
    measure(&mut totals, "STATICCALL to a STOP", &empty, gas);
    println!(
        "{} shapes; most opcodes per gas {:.3}",
        totals.shapes, totals.most_per_gas
    );
    assert!(
        totals.most_per_gas > 0.9,
        "no shape comes near one opcode per gas"
    );
}
