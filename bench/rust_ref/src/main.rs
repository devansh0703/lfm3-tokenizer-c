// Pure-Rust benchmark of the reference tokenizer core (no Python involved).
//
// Usage: rust_ref <tokenizer.json> <corpus.txt> [reps]
// Prints: bytes, tokens, best/median seconds over reps timed runs.
use std::time::Instant;

use tokenizers::Tokenizer;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let model_path = &args[1];
    let corpus_path = &args[2];
    let reps: usize = args.get(3).map(|s| s.parse().unwrap()).unwrap_or(9);

    let mut tok = Tokenizer::from_file(model_path).expect("load tokenizer");
    let text = std::fs::read_to_string(corpus_path).expect("read corpus");

    let mut times = Vec::with_capacity(reps);
    let mut n_tokens = 0;
    for r in 0..=reps {
        let t0 = Instant::now();
        let enc = tok.encode(text.as_str(), false).expect("encode");
        let dt = t0.elapsed().as_secs_f64();
        n_tokens = enc.get_ids().len();
        if r > 0 {
            times.push(dt);
        }
    }
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let median = times[times.len() / 2];
    let best = times[0];
    println!(
        "bytes={} tokens={} reps={} best={:.6}s median={:.6}s",
        text.len(),
        n_tokens,
        reps,
        best,
        median
    );
    println!(
        "median: {:.1} MB/s  {:.0} tokens/s  {:.1} ns/token",
        text.len() as f64 / median / 1e6,
        n_tokens as f64 / median,
        median / n_tokens as f64 * 1e9
    );
    println!(
        "best:   {:.1} MB/s  {:.0} tokens/s  {:.1} ns/token",
        text.len() as f64 / best / 1e6,
        n_tokens as f64 / best,
        best / n_tokens as f64 * 1e9
    );
}
