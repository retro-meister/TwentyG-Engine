//! Recheck fixtures from `sweep landings` and time batches of active 20G positions.

#[path = "../../../src/policy/compact20g.rs"]
pub mod compact20g;
#[path = "../../../src/shape_masks.rs"]
mod shape_masks;

use std::error::Error;
use std::hint::black_box;
use std::time::Instant;

use compact20g::{INPUT_WORDS, OUTPUT_WORDS, search};

type Query = [u32; INPUT_WORDS];
type Answer = [u32; OUTPUT_WORDS];

#[cfg(feature = "gpu")]
mod gpu {
    use super::{Answer, Query, check, search};
    use cuda_core::{CudaContext, DeviceBuffer, LaunchConfig1D};
    use cuda_device::{DisjointSlice, cuda_module, kernel, launch_contract, thread};
    use std::error::Error;
    use std::time::Instant;

    const THREADS: u32 = 128;

    #[cuda_module]
    mod kernels {
        use super::*;

        #[launch_contract(domain = 1, block = (128, 1, 1))]
        #[kernel]
        pub fn landings(queries: &[Query], mut answers: DisjointSlice<Answer>) {
            let index = thread::index_1d();
            if let (Some(query), Some(answer)) = (queries.get(index.get()), answers.get_mut(index))
            {
                search(query, answer);
            }
        }
    }

    pub(super) fn run(
        queries: &[Query],
        expected: &[Answer],
        repeats: usize,
    ) -> Result<(), Box<dyn Error>> {
        let context = CudaContext::new(0)?;
        // One bounded frontier and two bitsets per thread, plus call frames.
        context.set_stack_size(16 * 1024)?;
        let stream = context.default_stream();
        // The module and its embedded kernels are built together by cargo oxide.
        let module = unsafe { kernels::load(&context)? };
        let blocks = u32::try_from(queries.len())?.div_ceil(THREADS);
        let launch = module.prepare_landings(LaunchConfig1D::new(blocks, THREADS, 0))?;

        let start = Instant::now();
        let input = DeviceBuffer::from_host(&stream, queries)?;
        let mut output = DeviceBuffer::<Answer>::zeroed(&stream, queries.len())?;
        module.landings(&stream, &launch, &input, &mut output)?;
        let actual = output.to_host_vec(&stream)?;
        let batch_seconds = start.elapsed().as_secs_f64();
        check(expected, &actual)?;

        let start = Instant::now();
        for _ in 0..repeats {
            module.landings(&stream, &launch, &input, &mut output)?;
        }
        stream.synchronize()?;
        let resident_seconds = start.elapsed().as_secs_f64();
        check(expected, &output.to_host_vec(&stream)?)?;
        println!("GPU check passed for all {} positions", queries.len());
        println!(
            "GPU upload, search and download: {:.0} positions/s",
            queries.len() as f64 / batch_seconds
        );
        println!(
            "GPU resident batches: {:.0} positions/s",
            (queries.len() * repeats) as f64 / resident_seconds
        );
        Ok(())
    }
}

fn check(expected: &[Answer], actual: &[Answer]) -> Result<(), Box<dyn Error>> {
    if expected.len() != actual.len() {
        return Err("different fixture and result lengths".into());
    }
    for (index, (expected, actual)) in expected.iter().zip(actual).enumerate() {
        let count = expected[0] as usize;
        if count >= OUTPUT_WORDS || expected[..=count] != actual[..=count] {
            return Err(format!(
                "position {index}: expected {} landings, got {} or different cells/frame costs",
                expected[0], actual[0]
            )
            .into());
        }
    }
    Ok(())
}

fn fixture(path: &str) -> Result<(Vec<Query>, Vec<Answer>), Box<dyn Error>> {
    let bytes = std::fs::read(path)?;
    let record_size = (INPUT_WORDS + OUTPUT_WORDS) * size_of::<u32>();
    if bytes.is_empty() || !bytes.len().is_multiple_of(record_size) {
        return Err("fixture must contain complete records from sweep landings".into());
    }
    Ok(bytes
        .chunks_exact(record_size)
        .map(|record| {
            let mut words = record
                .chunks_exact(4)
                .map(|bytes| u32::from_le_bytes(bytes.try_into().unwrap()));
            let query = std::array::from_fn(|_| words.next().unwrap());
            let answer = std::array::from_fn(|_| words.next().unwrap());
            (query, answer)
        })
        .unzip())
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let (path, repeats) = match args.as_slice() {
        [path] => (path, 20),
        [path, repeats] => (path, repeats.parse::<usize>()?),
        _ => return Err("Usage: twentyg-cuda-benchmark <fixtures.bin> [repeats]".into()),
    };
    if repeats == 0 {
        return Err("repeats must be positive".into());
    }
    let (queries, expected) = fixture(path)?;
    let mut output = vec![[0; OUTPUT_WORDS]; queries.len()];
    let start = Instant::now();
    for _ in 0..repeats {
        for (query, result) in queries.iter().zip(&mut output) {
            search(black_box(query), black_box(result));
        }
    }
    let elapsed = start.elapsed().as_secs_f64();
    check(&expected, &output)?;
    println!("CPU check passed for all {} positions", queries.len());
    println!(
        "CPU one thread: {:.0} positions/s",
        (queries.len() * repeats) as f64 / elapsed
    );

    let workers = std::thread::available_parallelism()?
        .get()
        .min(queries.len());
    let stride = queries.len().div_ceil(workers);
    let start = Instant::now();
    std::thread::scope(|scope| {
        for (queries, output) in queries.chunks(stride).zip(output.chunks_mut(stride)) {
            scope.spawn(move || {
                for _ in 0..repeats {
                    for (query, result) in queries.iter().zip(output.iter_mut()) {
                        search(black_box(query), black_box(result));
                    }
                }
            });
        }
    });
    let elapsed = start.elapsed().as_secs_f64();
    check(&expected, &output)?;
    println!(
        "CPU {} workers: {:.0} positions/s",
        queries.len().div_ceil(stride),
        (queries.len() * repeats) as f64 / elapsed
    );

    #[cfg(feature = "gpu")]
    gpu::run(&queries, &expected, repeats)?;
    Ok(())
}
