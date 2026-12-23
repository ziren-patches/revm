//! `revm-difftest SEED CASES THREADS`: runs `CASES` random frames per thread, each at an ample
//! gas limit and then at the limits of [`gen::gas_limits`], in every engine. Prints the
//! counts, and for a disagreement the shrunk case and both outcomes; exits non-zero on any.

use revm_difftest::{check, gen, shrink, stock_trace, Case, Divergence};
use std::{
    collections::BTreeMap,
    sync::atomic::{AtomicBool, Ordering},
};

#[derive(Default)]
struct Stats {
    cases: u64,
    runs: u64,
    results: BTreeMap<String, u64>,
    histogram: Vec<u64>,
    traced_steps: u64,
    failures: Vec<String>,
}

fn kind(result: &str) -> String {
    if result.starts_with("panic") {
        return result.to_string();
    }
    result.split([' ', '(', '{']).next().unwrap_or("").to_string()
}

fn report(case: &Case, d: &Divergence) -> String {
    let small = shrink(case);
    let again = check(&small).err();
    format!(
        "DIVERGENCE {}\n--- case\n{case}--- shrunk\n{small}--- stock\n{:?}\n--- {}\n{:?}\n--- shrunk outcomes\n{:?}\n",
        d.engine, d.stock, d.engine, d.fork, again
    )
}

fn worker(seed: u64, cases: u64, stop: &AtomicBool) -> Stats {
    let mut rng = gen::Rng(seed);
    let mut stats = Stats { histogram: vec![0; 256], ..Default::default() };
    for n in 0..cases {
        if stop.load(Ordering::Relaxed) {
            break;
        }
        let mut case = gen::case(&mut rng);
        stats.cases += 1;
        let ample = case.gas_limit;
        let first = match check(&case) {
            Ok(o) => o,
            Err(d) => {
                stats.failures.push(report(&case, &d));
                stop.store(true, Ordering::Relaxed);
                break;
            }
        };
        stats.runs += 1;
        *stats.results.entry(kind(&first.result)).or_default() += 1;
        if n % 16 == 0 {
            let mut h = [0u64; 256];
            let case_for_trace = case.clone();
            let traced = std::panic::catch_unwind(move || {
                let steps = stock_trace(&case_for_trace, &mut h, 100_000);
                (steps, h)
            });
            if let Ok((steps, h)) = traced {
                stats.traced_steps += steps;
                for i in 0..256 {
                    stats.histogram[i] += h[i];
                }
            }
        }
        let (used, light) = match &first.kept {
            Some(k) => (ample - k.gas_remaining, k.memory.len() <= 1 << 16 && ample - k.gas_remaining < 100_000),
            None => (ample - first.action_gas_remaining.min(ample), false),
        };
        for limit in gen::gas_limits(&mut rng, &case, used, light) {
            case.gas_limit = limit;
            match check(&case) {
                Ok(o) => {
                    stats.runs += 1;
                    *stats.results.entry(kind(&o.result)).or_default() += 1;
                }
                Err(d) => {
                    stats.failures.push(report(&case, &d));
                    stop.store(true, Ordering::Relaxed);
                    return stats;
                }
            }
        }
    }
    stats
}

fn main() {
    let args: Vec<u64> = std::env::args().skip(1).map(|a| a.parse().expect("a number")).collect();
    let (seed, cases, threads) = (args[0], args[1], args[2]);
    std::panic::set_hook(Box::new(|_| {}));
    let stop = AtomicBool::new(false);
    let all: Vec<Stats> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..threads)
            .map(|t| {
                let stop = &stop;
                s.spawn(move || worker(seed.wrapping_mul(0x1000).wrapping_add(t), cases, stop))
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut total = Stats { histogram: vec![0; 256], ..Default::default() };
    for s in all {
        total.cases += s.cases;
        total.runs += s.runs;
        total.traced_steps += s.traced_steps;
        for (k, v) in s.results {
            *total.results.entry(k).or_default() += v;
        }
        for i in 0..256 {
            total.histogram[i] += s.histogram[i];
        }
        total.failures.extend(s.failures);
    }
    println!(
        "seed {seed} pointer_width {} cases {} runs {} (each in 4 engines) divergences {}",
        usize::BITS,
        total.cases,
        total.runs,
        total.failures.len()
    );
    println!("results: {:?}", total.results);
    println!("traced steps {} (one case in 16, ample gas); executed opcodes:", total.traced_steps);
    let line: Vec<String> = (0..256)
        .filter(|i| total.histogram[*i] != 0)
        .map(|i| format!("{i:02x}:{}", total.histogram[i]))
        .collect();
    println!("{}", line.join(" "));
    for f in &total.failures {
        println!("{f}");
    }
    if !total.failures.is_empty() {
        std::process::exit(1);
    }
}
