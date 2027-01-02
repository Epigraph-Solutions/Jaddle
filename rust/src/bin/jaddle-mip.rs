//! `jaddle-mip model.mps`: the native MIP search on a file.
//!
//!     cargo build --release --no-default-features --features cli

use std::fs::File;
use std::io::{BufWriter, Write};
use std::process::ExitCode;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{RecvTimeoutError, channel};
use std::time::Duration;

use jaddle_native::mps::{self, Mps};
use jaddle_native::solver::search::{Event, Options, solve};

const USAGE: &str = "usage: jaddle-mip [options] model.mps

  --threads N         threads (default: up to 8)
  --time SECONDS      time limit
  --nodes N           node limit
  --gap G             relative gap to stop at (default 1e-4)
  --cutoff VALUE      look only for points better than VALUE
  --solution FILE     write the best point: a name and a value a line
  --no-presolve, --no-cuts, --no-heuristics
  --quiet             only the last lines";

static INTERRUPTED: AtomicBool = AtomicBool::new(false);

/// Ctrl-C ends the search with what it has; a second one ends the program.
#[cfg(unix)]
fn catch_interrupts() {
    extern "C" {
        fn signal(number: i32, handler: usize) -> usize;
    }
    extern "C" fn note(number: i32) {
        INTERRUPTED.store(true, Ordering::Relaxed);
        unsafe { signal(number, 0) }; // as it was
    }
    unsafe { signal(2, note as extern "C" fn(i32) as usize) };
}

#[cfg(not(unix))]
fn catch_interrupts() {}

struct Asked {
    file: String,
    solution: Option<String>,
    cutoff: Option<f64>,
    options: Options,
}

fn read_arguments(mut words: impl Iterator<Item = String>) -> Result<Asked, String> {
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
    let mut options = Options { threads: cores.min(8), verbose: true, ..Options::default() };
    let (mut file, mut solution, mut cutoff) = (None, None, None);
    while let Some(word) = words.next() {
        let mut value = || words.next().ok_or_else(|| format!("{word} needs a value"));
        let parsed = |text: String| {
            text.parse::<f64>().ok().filter(|v| !v.is_nan()).ok_or_else(|| format!("{text:?} is not a number"))
        };
        let count = |text: String| text.parse::<usize>().map_err(|_| format!("{text:?} is not a count"));
        match word.as_str() {
            "--threads" => options.threads = count(value()?)?.max(1),
            "--time" => options.seconds = parsed(value()?)?.max(0.0),
            "--nodes" => options.max_nodes = count(value()?)?,
            "--gap" => options.rel_gap = parsed(value()?)?.max(0.0),
            "--cutoff" => cutoff = Some(parsed(value()?)?),
            "--solution" => solution = Some(value()?),
            "--no-presolve" => options.presolve = 0,
            "--no-cuts" => options.cuts = false,
            "--no-heuristics" => options.heuristics = false,
            "--quiet" => options.verbose = false,
            _ if word.starts_with('-') => return Err(format!("there is no option {word}")),
            _ if file.is_some() => return Err("one model at a time".into()),
            _ => file = Some(word),
        }
    }
    Ok(Asked { file: file.ok_or("no model given")?, solution, cutoff, options })
}

fn write_solution(path: &str, columns: &[String], objective: f64, x: &[f64]) -> std::io::Result<()> {
    let mut out = BufWriter::new(File::create(path)?);
    writeln!(out, "=obj= {objective}")?;
    for (name, value) in columns.iter().zip(x) {
        writeln!(out, "{name} {value}")?;
    }
    out.flush()
}

fn run(asked: Asked) -> Result<(), String> {
    let file = File::open(&asked.file).map_err(|e| format!("{}: {e}", asked.file))?;
    let Mps { arrays, columns, sign, .. } = mps::read(file).map_err(|e| format!("{}: {e}", asked.file))?;
    let mut options = asked.options;
    options.cutoff = asked.cutoff.map(|v| sign * v);
    let stop = Arc::new(AtomicBool::new(false));
    catch_interrupts();
    let (sender, events) = channel();
    let out = std::thread::scope(|scope| {
        let (stop, options) = (&stop, &options);
        let search = scope.spawn(move || solve(arrays, options, stop, Some(&sender)));
        loop {
            match events.recv_timeout(Duration::from_millis(50)) {
                Ok(Event::Line(line)) => println!("{line}"),
                Ok(Event::Incumbent { .. }) | Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => break,
            }
            if INTERRUPTED.load(Ordering::Relaxed) {
                stop.store(true, Ordering::Relaxed);
            }
        }
        search.join()
    });
    let out = out.map_err(|_| "the search panicked")??;
    if sign < 0.0 && options.verbose {
        println!("The log is of the negative, minimised.");
    }
    println!("Status:    {}", out.status);
    if let Some(x) = &out.x {
        println!("Objective: {}", sign * out.objective);
        if let Some(path) = &asked.solution {
            write_solution(path, &columns, sign * out.objective, x).map_err(|e| format!("{path}: {e}"))?;
        }
    }
    if out.bound.is_finite() {
        println!("Bound:     {}", sign * out.bound);
    }
    println!("Nodes:     {}", out.nodes);
    println!("Seconds:   {:.2}", out.seconds);
    Ok(())
}

fn main() -> ExitCode {
    let words: Vec<String> = std::env::args().skip(1).collect();
    if words.iter().any(|w| w == "--help" || w == "-h") {
        println!("{USAGE}");
        return ExitCode::SUCCESS;
    }
    match read_arguments(words.into_iter()) {
        Err(error) => {
            eprintln!("jaddle-mip: {error}\n\n{USAGE}");
            ExitCode::from(2)
        }
        Ok(asked) => match run(asked) {
            Err(error) => {
                eprintln!("jaddle-mip: {error}");
                ExitCode::FAILURE
            }
            Ok(()) => ExitCode::SUCCESS,
        },
    }
}
