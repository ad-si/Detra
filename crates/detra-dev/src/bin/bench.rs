//! Speed of prompt processing and of generation.
//!
//! `bench <model.dllm> [prompt tokens] [generated tokens] [rounds]` feeds a prompt of
//! synthetic tokens and then generates greedily, and prints the fastest round of both
//! (other work on the machine only ever slows a round down). Only the time is
//! measured; the output is not checked. `DETRA_GPU=0` runs it on the CPU alone,
//! `DETRA_THREADS` sets the number of threads.

use detra::engine::Session;
use detra::gpu::Gpu;
use detra::model::Model;
use std::io::BufReader;
use std::sync::Arc;
use std::time::{Duration, Instant};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(path) = args.first() else {
        eprintln!("usage: bench <model.dllm> [prompt tokens] [generated tokens] [rounds]");
        std::process::exit(2);
    };
    let number = |i: usize, default: usize| args.get(i).map_or(default, |a| a.parse().expect("a number"));
    let (prompt_len, gen_len, rounds) = (number(1, 512), number(2, 64), number(3, 5));
    let start = Instant::now();
    let file = std::fs::File::open(path).expect("model file");
    let mut model = Model::read(BufReader::new(file)).expect("model");
    let read = start.elapsed();
    let threads = std::env::var("DETRA_THREADS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get()));
    let gpu = std::env::var("DETRA_GPU").map_or(true, |v| v != "0");
    // As `detra` does.
    let start = Instant::now();
    if !gpu || !Gpu::usable(&model) {
        model.pack_compact();
    }
    let pack = start.elapsed();
    let model = Arc::new(model);
    // Tokens spread over the vocabulary; any fixed sequence will do.
    let prompt: Vec<u32> = (0..prompt_len as u64).map(|i| (i * 7919 % model.vocab_size as u64) as u32).collect();
    let (mut feeds, mut steps): (Vec<Duration>, Vec<Duration>) = (Vec::new(), Vec::new());
    let mut fastest = Duration::MAX;
    for _ in 0..rounds {
        let mut session = Session::new(Arc::clone(&model), threads, gpu);
        let start = Instant::now();
        for block in prompt.chunks(session.prompt_block()) {
            session.feed(block, true).expect("feed");
        }
        feeds.push(start.elapsed());
        let start = Instant::now();
        for _ in 0..gen_len {
            let next = argmax(session.logits());
            let one = Instant::now();
            session.step(next, true).expect("step");
            fastest = fastest.min(one.elapsed());
        }
        steps.push(start.elapsed());
    }
    let (feed, step) = (feeds.into_iter().min().unwrap_or_default(), steps.into_iter().min().unwrap_or_default());
    let per = |d: Duration, n: usize| d.as_micros() as u64 * 1000 / n.max(1) as u64;
    println!("load: {} ms, packing for the CPU: {} ms", read.as_millis(), pack.as_millis());
    println!(
        "prompt {prompt_len} tokens: {} ms ({} tok/s); generation: {} us/token ({} tok/s), fastest token {} us",
        feed.as_millis(),
        prompt_len as u128 * 1_000_000 / feed.as_micros().max(1),
        per(step, gen_len) / 1000,
        gen_len as u128 * 1_000_000 / step.as_micros().max(1),
        fastest.as_micros(),
    );
}

fn argmax(logits: &[i32]) -> u32 {
    let mut best = 0;
    for (i, &v) in logits.iter().enumerate() {
        if v > logits[best] {
            best = i;
        }
    }
    best as u32
}
