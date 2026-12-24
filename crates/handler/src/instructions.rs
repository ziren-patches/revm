use auto_impl::auto_impl;
use interpreter::{
    instructions::{instruction_table, InstructionTable},
    Host, Instruction, InterpreterTypes,
};
use std::boxed::Box;

/// Stores instructions for EVM.
#[auto_impl(&, Arc, Rc)]
pub trait InstructionProvider {
    /// Context type.
    type Context;
    /// Interpreter types.
    type InterpreterTypes: InterpreterTypes;

    /// Returns the instruction table that is used by EvmTr to execute instructions.
    fn instruction_table(&self) -> &InstructionTable<Self::InterpreterTypes, Self::Context>;

    /// Whether the table is the mainnet one, [`instruction_table`], entry for entry. A frame
    /// of such a provider runs in `Interpreter::run_mainnet`, which reads the mainnet table
    /// and not the provider's.
    fn is_mainnet(&self) -> bool {
        false
    }
}

/// Ethereum instruction contains list of mainnet instructions that is used for Interpreter execution.
#[derive(Debug)]
pub struct EthInstructions<WIRE: InterpreterTypes, HOST: ?Sized> {
    /// Table containing instruction implementations indexed by opcode.
    ///
    /// Change it through [`Self::insert_instruction`]: a write to the field of a provider
    /// made by [`Self::new_mainnet`] is not seen by [`InstructionProvider::is_mainnet`].
    pub instruction_table: Box<InstructionTable<WIRE, HOST>>,
    /// Whether the table is the one [`Self::new_mainnet`] made, with no instruction inserted.
    mainnet: bool,
}

impl<WIRE, HOST: Host + ?Sized> Clone for EthInstructions<WIRE, HOST>
where
    WIRE: InterpreterTypes,
{
    fn clone(&self) -> Self {
        Self {
            instruction_table: self.instruction_table.clone(),
            mainnet: self.mainnet,
        }
    }
}

impl<WIRE, HOST> EthInstructions<WIRE, HOST>
where
    WIRE: InterpreterTypes,
    HOST: Host,
{
    /// Returns `EthInstructions` with mainnet spec.
    pub fn new_mainnet() -> Self {
        Self {
            instruction_table: Box::new(instruction_table::<WIRE, HOST>()),
            mainnet: true,
        }
    }

    /// Returns a new instance of `EthInstructions` with custom instruction table.
    #[inline]
    pub fn new(base_table: InstructionTable<WIRE, HOST>) -> Self {
        Self {
            instruction_table: Box::new(base_table),
            mainnet: false,
        }
    }

    /// Inserts a new instruction into the instruction table.
    #[inline]
    pub fn insert_instruction(&mut self, opcode: u8, instruction: Instruction<WIRE, HOST>) {
        self.instruction_table[opcode as usize] = instruction;
        self.mainnet = false;
    }
}

impl<IT, CTX> InstructionProvider for EthInstructions<IT, CTX>
where
    IT: InterpreterTypes,
    CTX: Host,
{
    type InterpreterTypes = IT;
    type Context = CTX;

    fn instruction_table(&self) -> &InstructionTable<Self::InterpreterTypes, Self::Context> {
        &self.instruction_table
    }

    fn is_mainnet(&self) -> bool {
        self.mainnet
    }
}

impl<WIRE, HOST> Default for EthInstructions<WIRE, HOST>
where
    WIRE: InterpreterTypes,
    HOST: Host,
{
    fn default() -> Self {
        Self::new_mainnet()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{EthPrecompiles, ExecuteEvm, MainContext};
    use bytecode::{
        opcode::{ADD, PUSH0, PUSH1, SSTORE},
        Bytecode,
    };
    use context::{Context, Evm, TxEnv};
    use database::{BenchmarkDB, BENCH_TARGET};
    use interpreter::{
        interpreter::EthInterpreter, interpreter_types::StackTr, InstructionContext,
    };
    use primitives::{StorageKey, TxKind, U256};

    /// A provider with an inserted instruction runs it, also for an opcode that
    /// `Interpreter::run_mainnet` has in line: the frame leaves the mainnet loop.
    #[test]
    fn inserted_instruction_runs_in_place_of_the_mainnet_one() {
        let code = Bytecode::new_legacy([PUSH1, 2, PUSH1, 3, ADD, PUSH0, SSTORE].into());
        let run = |instructions| {
            let ctx = Context::mainnet().with_db(BenchmarkDB::new_bytecode(code.clone()));
            let mut evm = Evm::new(ctx, instructions, EthPrecompiles::default());
            let tx = TxEnv::builder()
                .kind(TxKind::Call(BENCH_TARGET))
                .build()
                .unwrap();
            let state = evm.transact(tx).unwrap().state;
            state[&BENCH_TARGET].storage[&StorageKey::ZERO].present_value
        };
        assert_eq!(run(EthInstructions::new_mainnet()), U256::from(5));

        let mut product = EthInstructions::new_mainnet();
        product.insert_instruction(
            ADD,
            Instruction::new(
                |ctx: InstructionContext<'_, _, EthInterpreter>| {
                    let [a, b] = StackTr::popn::<2>(&mut ctx.interpreter.stack).unwrap();
                    assert!(StackTr::push(&mut ctx.interpreter.stack, a * b));
                },
                3,
            ),
        );
        assert_eq!(run(product), U256::from(6));
    }
}
