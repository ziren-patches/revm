//! Differential test of the fork's interpreter loops against the released `revm-interpreter`.
//!
//! One [`Case`] is a frame: bytecode, an initial stack, call data, a gas limit and a fork.
//! Four engines run it with the dummy host and must leave the same [`Outcome`]:
//!
//! - [`stock`]: the released crate's `run_plain`;
//! - [`fork_fast`]: the fork's `run_mainnet`, the in-line loop of the feature `fast-loop`;
//! - [`fork_plain`]: the fork's `run_plain` with the mainnet table;
//! - [`fork_step`]: the fork's `step` until the frame stops.
//!
//! The fork is built with the 256-bit word calls in software, which panic on an argument
//! the zkVM's word chips reject; a panic of an engine is a failure of the case.

pub mod gen;

/// The fork a case runs under.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Spec {
    London,
    Paris,
    Shanghai,
    Cancun,
    Prague,
    Osaka,
}

/// One frame to run.
#[derive(Clone, Debug)]
pub struct Case {
    pub code: Vec<u8>,
    /// The initial stack, bottom first, big-endian words.
    pub stack: Vec<[u8; 32]>,
    pub calldata: Vec<u8>,
    /// `Some(pad)`: the call data is in the caller's part of the shared memory, followed
    /// by `pad` bytes, as for a call from a contract. `None`: the frame owns the bytes.
    pub shared_input: Option<usize>,
    pub caller: [u8; 20],
    pub call_value: [u8; 32],
    /// The return data of an earlier call of the frame.
    pub return_data: Vec<u8>,
    pub gas_limit: u64,
    pub spec: Spec,
    pub is_static: bool,
}

/// What a frame leaves when it stops in a way that keeps its effects.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Kept {
    pub gas_remaining: u64,
    pub gas_refunded: i64,
    pub memory_words: usize,
    pub memory_cost: u64,
    pub output: Vec<u8>,
    pub stack: Vec<[u8; 32]>,
    pub memory: Vec<u8>,
    pub pc: usize,
    pub return_data: Vec<u8>,
}

/// The result of a frame: the instruction result or the frame it asks for, the gas left
/// in the action, and, unless the frame halted on an error, everything else it leaves.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Outcome {
    pub result: String,
    pub action_gas_remaining: u64,
    pub kept: Option<Kept>,
}

impl core::fmt::Display for Case {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        writeln!(f, "spec {:?} static {} gas_limit {}", self.spec, self.is_static, self.gas_limit)?;
        writeln!(f, "code {}", hex(&self.code))?;
        writeln!(f, "calldata {}", hex(&self.calldata))?;
        writeln!(f, "stack ({} words, bottom first):", self.stack.len())?;
        for w in &self.stack {
            writeln!(f, "  {}", hex(w))?;
        }
        Ok(())
    }
}

pub fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// The interpreter of a case, before its first instruction.
macro_rules! frame {
    ($case:ident, $spec:ident, $bytecode:ident, $p:ident) => {{
        let mut memory = SharedMemory::new();
        let input = match $case.shared_input {
            Some(pad) => {
                memory.resize($case.calldata.len() + pad);
                memory.set(0, &$case.calldata);
                memory = memory.new_child_context();
                CallInput::SharedBuffer(0..$case.calldata.len())
            }
            None => CallInput::Bytes(Bytes::copy_from_slice(&$case.calldata)),
        };
        let input = InputsImpl {
            input,
            caller_address: $p::Address::new($case.caller),
            call_value: $p::U256::from_be_bytes($case.call_value),
            ..Default::default()
        };
        let mut interp = Interpreter::<EthInterpreter>::new(
            memory,
            ExtBytecode::new($bytecode),
            input,
            $case.is_static,
            $spec,
            $case.gas_limit,
        );
        interp.return_data.set_buffer(Bytes::copy_from_slice(&$case.return_data));
        for w in &$case.stack {
            assert!(interp.stack.push($p::U256::from_be_bytes(*w)));
        }
        interp
    }};
}

macro_rules! engine {
    ($(#[$doc:meta])* $name:ident, $i:ident, $b:ident, $p:ident, |$interp:ident, $table:ident, $host:ident| $run:expr) => {
        $(#[$doc])*
        pub fn $name(case: &Case) -> Outcome {
            #[allow(unused_imports)]
            use $i::{
                host::DummyHost,
                instruction_table,
                interpreter::{EthInterpreter, ExtBytecode},
                interpreter_types::{Jumps, LoopControl, ReturnData},
                CallInput, InputsImpl, Interpreter, InterpreterAction, SharedMemory,
            };
            use $p::{hardfork::SpecId, Bytes};
            let spec = match case.spec {
                Spec::London => SpecId::LONDON,
                Spec::Paris => SpecId::MERGE,
                Spec::Shanghai => SpecId::SHANGHAI,
                Spec::Cancun => SpecId::CANCUN,
                Spec::Prague => SpecId::PRAGUE,
                Spec::Osaka => SpecId::OSAKA,
            };
            let bytecode = $b::Bytecode::new_legacy(Bytes::copy_from_slice(&case.code));
            let mut $interp = frame!(case, spec, bytecode, $p);
            let $table = instruction_table::<EthInterpreter, DummyHost>();
            let mut host = DummyHost;
            let $host = &mut host;
            let action: InterpreterAction = $run;
            let (result, gas, output, keeps) = match &action {
                InterpreterAction::Return(r) => (
                    format!("{:?}", r.result),
                    r.gas,
                    r.output.to_vec(),
                    r.result.is_ok() || r.result.is_revert(),
                ),
                InterpreterAction::NewFrame(frame) => {
                    (format!("NewFrame {frame:?}"), $interp.gas, Vec::new(), true)
                }
            };
            let kept = keeps.then(|| Kept {
                gas_remaining: $interp.gas.remaining(),
                gas_refunded: $interp.gas.refunded(),
                memory_words: $interp.gas.memory().words_num,
                memory_cost: $interp.gas.memory().expansion_cost,
                output,
                stack: $interp.stack.data().iter().map(|w| w.to_be_bytes::<32>()).collect(),
                memory: $interp.memory.context_memory().to_vec(),
                pc: $interp.bytecode.pc(),
                return_data: $interp.return_data.buffer().to_vec(),
            });
            Outcome { result, action_gas_remaining: gas.remaining(), kept }
        }
    };
}

#[cfg(feature = "stock")]
engine!(
    /// The released crate's loop.
    stock, stock_interpreter, stock_bytecode, stock_primitives,
    |interp, table, host| interp.run_plain(&table, host)
);
engine!(
    /// The fork's in-line loop.
    fork_fast, fork_interpreter, fork_bytecode, fork_primitives,
    |interp, table, host| {
        let _ = &table;
        interp.run_mainnet(host)
    }
);
engine!(
    /// The fork's table loop.
    fork_plain, fork_interpreter, fork_bytecode, fork_primitives,
    |interp, table, host| interp.run_plain(&table, host)
);
engine!(
    /// The fork's single steps.
    fork_step, fork_interpreter, fork_bytecode, fork_primitives,
    |interp, table, host| {
        while interp.bytecode.is_not_end() {
            interp.step(&table, host);
        }
        interp.take_next_action()
    }
);

#[cfg(feature = "stock")]
/// The opcodes the released crate executes for the case, counted into `histogram`, and
/// the number of them; stops after `max_steps`.
pub fn stock_trace(case: &Case, histogram: &mut [u64; 256], max_steps: u64) -> u64 {
    use stock_interpreter::{
        host::DummyHost,
        instruction_table,
        interpreter::{EthInterpreter, ExtBytecode},
        interpreter_types::{Jumps, LoopControl, ReturnData},
        CallInput, InputsImpl, Interpreter, SharedMemory,
    };
    use stock_primitives::{hardfork::SpecId, Bytes};
    let spec = match case.spec {
        Spec::London => SpecId::LONDON,
        Spec::Paris => SpecId::MERGE,
        Spec::Shanghai => SpecId::SHANGHAI,
        Spec::Cancun => SpecId::CANCUN,
        Spec::Prague => SpecId::PRAGUE,
        Spec::Osaka => SpecId::OSAKA,
    };
    let bytecode = stock_bytecode::Bytecode::new_legacy(Bytes::copy_from_slice(&case.code));
    let mut interp = frame!(case, spec, bytecode, stock_primitives);
    let table = instruction_table::<EthInterpreter, DummyHost>();
    let mut steps = 0;
    while interp.bytecode.is_not_end() && steps < max_steps {
        histogram[interp.bytecode.opcode() as usize] += 1;
        interp.step(&table, &mut DummyHost);
        steps += 1;
    }
    steps
}

/// The reference engine: the released crate's loop.
#[cfg(feature = "stock")]
pub const REFERENCE: fn(&Case) -> Outcome = stock;
/// The reference engine: the fork's single steps.
#[cfg(not(feature = "stock"))]
pub const REFERENCE: fn(&Case) -> Outcome = fork_step;

/// The engines that must agree with [`REFERENCE`].
pub const FORK_ENGINES: [(&str, fn(&Case) -> Outcome); 3] =
    [("fork_fast", fork_fast), ("fork_plain", fork_plain), ("fork_step", fork_step)];

/// Whether every engine leaves what [`REFERENCE`] leaves, without catching a panic.
pub fn agree(case: &Case) -> bool {
    let reference = REFERENCE(case);
    FORK_ENGINES.iter().all(|(_, engine)| engine(case) == reference)
}

/// A disagreement: the engine, and what it and the released crate left (`Err` is a panic).
#[derive(Debug)]
pub struct Divergence {
    pub engine: &'static str,
    pub stock: Result<Outcome, String>,
    pub fork: Result<Outcome, String>,
}

fn guarded(engine: fn(&Case) -> Outcome, case: &Case) -> Result<Outcome, String> {
    std::panic::catch_unwind(|| engine(case)).map_err(|e| {
        e.downcast_ref::<String>()
            .cloned()
            .or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()))
            .unwrap_or_else(|| "panic".into())
    })
}

/// Runs the case in every engine; the first disagreement with the released crate, if any.
/// A panic the released crate has too (an opcode the dummy host cannot serve) is not one.
/// Returns the released crate's outcome otherwise.
pub fn check(case: &Case) -> Result<Outcome, Divergence> {
    let reference = guarded(REFERENCE, case);
    for (name, engine) in FORK_ENGINES {
        let got = guarded(engine, case);
        if got != reference {
            return Err(Divergence { engine: name, stock: reference, fork: got });
        }
    }
    Ok(reference.unwrap_or_else(|panic| Outcome {
        result: format!("panic in every engine: {panic}"),
        action_gas_remaining: 0,
        kept: None,
    }))
}

/// A smaller case that still disagrees: bytes cut from the end of the code, words dropped
/// from the bottom of the stack, call data dropped, gas lowered, while a disagreement stays.
pub fn shrink(case: &Case) -> Case {
    let mut best = case.clone();
    let fails = |c: &Case| check(c).is_err();
    loop {
        let mut changed = false;
        while !best.code.is_empty() {
            let mut t = best.clone();
            t.code.pop();
            if fails(&t) {
                best = t;
                changed = true;
            } else {
                break;
            }
        }
        let mut i = 0;
        while i < best.code.len() {
            let mut t = best.clone();
            if t.code[i] != 0x5b {
                t.code[i] = 0x5b;
                if fails(&t) {
                    best = t;
                    changed = true;
                }
            }
            i += 1;
        }
        while !best.stack.is_empty() {
            let mut t = best.clone();
            t.stack.remove(0);
            if fails(&t) {
                best = t;
                changed = true;
            } else {
                break;
            }
        }
        if !best.calldata.is_empty() {
            let mut t = best.clone();
            t.calldata.clear();
            if fails(&t) {
                best = t;
                changed = true;
            }
        }
        if best.shared_input.is_some() || !best.return_data.is_empty() {
            let mut t = best.clone();
            t.shared_input = None;
            t.return_data.clear();
            if fails(&t) {
                best = t;
                changed = true;
            }
        }
        for lower in [best.gas_limit / 2, best.gas_limit.saturating_sub(1)] {
            if lower < best.gas_limit {
                let mut t = best.clone();
                t.gas_limit = lower;
                if fails(&t) {
                    best = t;
                    changed = true;
                }
            }
        }
        if !changed {
            return best;
        }
    }
}
