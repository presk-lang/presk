//! `presk export --target c` (plan 0.9.0 step 3, D79), through the binary.
//!
//! - The options: `--entry` required, `--plan` read as `presk run` reads
//!   it and exclusive with `--realize`, the PyTorch export's options refused
//!   with this target and this target's with PyTorch, nothing written.
//!   (`--plan` and `--threads` were refused with `E8002` until step 5.)
//! - The refusals of an entry, each with its code: unbound dimensions
//!   (`E8003`), an initializer (`E8004`), a key in the result (`E8006`),
//!   integer weights in the result or under a reshape (`E8007`, every
//!   integer weight until step 7), a scalar in the result (`E8008`), and
//!   with `--serve` a model whose parameters do not fix the context's length
//!   (`E8009`). `sample` was refused (`E8005`) until step 6.
//! - Statements C1 and C2 (§3.8): every entry of `examples/tests/plan/entries.txt`
//!   (`next_token`, which samples, since step 6), in `f64`, `f32` and
//!   `bf16`, and in binary16 and `e8m15` since plan 0.18.2 step 3, exported,
//!   built by its own
//!   `Makefile` and run by its own `conformance/check.sh` as a subprocess,
//!   its outputs compared with the native backend's bit for bit (C1). Each
//!   program is exported twice, with the structured host (step 4) and with
//!   the straight-line one (`--straight-line`, step 3), whose outputs must
//!   be the same file byte for byte. Each
//!   entry whose first argument is a module's parameters runs twice: on the
//!   parameters `presk run` synthesizes, and with every parameter an
//!   initializer sets to zero drawn instead (`--weights`), since on the
//!   synthesized ones MiniGPT's and the course GPT's head is zero and so
//!   are their logits. C2 is reported: the elements outside the conformance
//!   band of the exact reference, the C program's and the native backend's,
//!   which C1 makes the same.
//! - Every program is built with GCC with OpenMP and without it (statement
//!   C3's part on GCC, `-Wall -Wextra`, no warning) and run both ways; a
//!   program with a launch divided among threads also on one thread
//!   (`OMP_NUM_THREADS=1`): the same bits each time (step 5). With a C
//!   compiler that links no OpenMP program, as Apple's clang, every program
//!   is built as by `make OPENMP=` alone (D212).
//! - Threads through the binary (step 5): MiniGPT's forward pass under a
//!   plan stating splits at three depths (`examples/tests/export_c/minigpt-splits.json`),
//!   and at a size where the native backend divides kernels by its own rule
//!   (`--threads 4`).
//! - Statement C5 (step 6): `presk export --serve` of `serve_minigpt.psk`,
//!   its `generate` against `presk serve --backend native`, greedy and
//!   sampled at several temperatures and seeds, in the three types, through
//!   both hosts: the same `--json` document, byte for byte. The check is
//!   itself checked by three mutations of `generate.c`, each of which
//!   changes the tokens: each token given the key of the token before (plan
//!   0.10.0 step 7b), every token given the first one's, the window one
//!   token behind.
//! - Integer weights (step 7, D84): C1 on `examples/tests/quant/odd.psk` in `int8`
//!   and `int4`, `absmax` and `pow2`, in the three types; on MiniGPT's
//!   forward pass and `next_token` with the head, the embeddings and every
//!   matrix quantized, its gradient and an optimizer step, on synthesized
//!   parameters and with their zeros drawn;
//!   at `D = 9`, `H = 3` in `int4`, where a layer's attention matrices are
//!   odd and the host copies their slices to `f64`; with the biases and the
//!   norms' parameters quantized (an `add` that loads integers, a fusion
//!   group that reads their values); under a plan stating splits; C5 with
//!   `--serve`. The check is checked by three mutations of the program, each
//!   of which changes the outputs: a scale one channel off, the two nibbles
//!   of a byte swapped, the scale kept in `f64` when quantizing.
//! - In `#[ignore]`d tests (`make c-conformance`):
//!   - C5 and C1 on the tiny MiniGPT's trained checkpoint,
//!     `out/ckpt/final.psk.d` (`make train-examples`), in the three types;
//!   - the course GPT at its constants (V = 92, D = 384, H = 6, L = 6): with
//!     its zeros drawn at B = 1, T = 8, and with the course's trained
//!     checkpoint at the dimensions it was trained at, B = 1, T = 256, where
//!     the exact reference would take hours (`--no-exact`); and at B = 16,
//!     T = 256, statement C4's size, under the plan `presk plan` gives with
//!     the frozen profile, which divides most launches among ten threads,
//!     and under the default layout, where the native backend divides the
//!     largest by its own rule;
//!   - every entry of the test set under the plan `presk plan` gives with the
//!     frozen profile (`RA4_FROZEN`, else
//!     `~/presk-data/ra4-model-0.8.0/profile.json`, else the explain tests'
//!     copy), in the three types, MiniGPT's also under the mixed
//!     realization, and on integer weights;
//!   - integer weights on trained checkpoints (step 7): the tiny MiniGPT's
//!     forward pass, `next_token` and C5, and the course GPT at `T = 256`, in
//!     `int8`;
//!   - with `PRESK_C3=1`, the rest of statement C3 on every program: Clang
//!     and the x86-64 cross-compiler, both `zig cc` of `.venv-zig` (`make
//!     zig`), without a warning. On aarch64, Clang's program is linked and
//!     run, and gives the native bits; the x86-64 program is linked (musl,
//!     static), and since plan 0.18.2 step 3 run under qemu (`make qemu`)
//!     and gives the native bits, a NaN that an invalid operation generates
//!     excepted, whose sign x86-64 sets ([`nan_signs`], counted in the log);
//!     until then it was not run, no x86-64
//!     machine or emulator being at hand. `zig` ships no OpenMP runtime, so
//!     with `-fopenmp` both compile each file of the program without linking
//!     it, against GCC's `omp.h`. And since step 3 (FC2), GCC 16.2 (`.gcc`)
//!     and clang 23 (`make llvm`) build every program without OpenMP, and
//!     it gives the native bits.
//! - binary16 and `e8m15` (plan 0.18.2 step 3, D217): every program above
//!   in the five types, the course GPT's loss and gradient too.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::{Condvar, Mutex, OnceLock, PoisonError};
use std::time::Instant;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().unwrap()
}

fn scratch(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("presk-export-c-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    d
}

/// Whether the C compiler the `Makefile`s build with (`$CC`, else `cc`)
/// links and runs an OpenMP program. Apple's clang has no `-fopenmp`, and a
/// clang without libomp compiles one and does not link it. Without OpenMP
/// every program is built as by `make OPENMP=`, each divided launch one call
/// over its whole loop, the same bits, and none is run on a team (D212).
fn links_openmp() -> bool {
    static LINKS: OnceLock<bool> = OnceLock::new();
    *LINKS.get_or_init(|| {
        let cc = std::env::var("CC").unwrap_or_else(|_| "cc".into());
        let dir = scratch("openmp");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("omp.c"), "#include <omp.h>\n#include <stdio.h>\nint main(void) {\n    int n = 0;\n#pragma omp parallel\n    {\n#pragma omp atomic\n        n++;\n    }\n    printf(\"%d\\n\", n > 0 && omp_get_max_threads() > 0);\n    return 0;\n}\n").unwrap();
        let built = Command::new(&cc).current_dir(&dir).args([presk_export_c::OPENMP, "-o", "omp", "omp.c"]).output().is_ok_and(|o| o.status.success());
        let ran = built && Command::new(dir.join("omp")).output().is_ok_and(|o| o.status.success() && o.stdout == b"1\n");
        let _ = std::fs::remove_dir_all(&dir);
        if !ran {
            eprintln!("`{cc} {}` links no OpenMP program: every program built without OpenMP, none run on a team", presk_export_c::OPENMP);
        }
        ran
    })
}

/// `make`'s arguments that build without OpenMP where the compiler links
/// none ([`links_openmp`]).
fn openmp_args() -> &'static [&'static str] {
    if links_openmp() { &[] } else { &["OPENMP="] }
}

/// The program's own `conformance/check.sh` in `dir`, without the exact
/// reference's comparison. Where the compiler links no OpenMP, the program
/// is built first by `make OPENMP=`, which the script's `make` then finds
/// up to date.
fn check_sh(dir: &Path) -> Output {
    if !links_openmp() {
        let make = Command::new("make").args(["-s", "-C"]).arg(dir).args(openmp_args()).arg("model").output().unwrap();
        if !make.status.success() || String::from_utf8_lossy(&make.stderr).contains("warning") {
            return make;
        }
    }
    Command::new("sh").arg(dir.join("conformance/check.sh")).env("PRESK", "/nonexistent").output().unwrap()
}

fn presk(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_presk")).current_dir(root()).args(args).env("NO_COLOR", "1").output().expect("running presk")
}

fn stderr(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).into_owned()
}

// ----- options -------------------------------------------------------------

#[test]
fn the_options_of_the_c_target_are_checked_before_anything_is_written() {
    let out = scratch("options");
    let o = out.to_str().unwrap();
    let cases: &[(&[&str], &str)] = &[
        (&["export", "examples/spec/mlp/mlp.psk", "--target", "c", "-o", o], "--entry is required"),
        (&["export", "examples/spec/mlp/mlp.psk", "--target", "c", "--entry", "mse", "--plan", "@absent.json", "-o", o], "presk: absent.json: No such file"),
        (&["export", "examples/spec/mlp/mlp.psk", "--target", "c", "--entry", "mse", "--plan", "@absent.json", "--realize", "f32", "-o", o], "cannot be used with"),
        (&["export", "examples/spec/mlp/mlp.psk", "--target", "c", "--entry", "mse", "--mode", "graph", "-o", o], "`--mode graph` is a mode of the PyTorch export"),
        (&["export", "examples/spec/mlp/mlp.psk", "--target", "c", "--entry", "mse", "--conformance-entry", "mse", "-o", o], "`--conformance-entry` is an option of the PyTorch export"),
        (&["export", "examples/spec/mlp/mlp.psk", "--target", "c", "--entry", "mse", "--train", "-o", o], "`--train` is an option of the PyTorch export"),
        (&["export", "examples/spec/mlp/mlp.psk", "--target", "pytorch", "--entry", "mse", "-o", o], "`--entry` is an option of --target c"),
        (&["export", "examples/spec/mlp/mlp.psk", "--target", "pytorch", "--realize", "f32", "-o", o], "`--realize` is an option of --target c"),
        (&["export", "examples/spec/mlp/mlp.psk", "--target", "pytorch", "--straight-line", "-o", o], "`--straight-line` is an option of --target c"),
        (&["export", SERVE, "--target", "c", "--serve", "--const", "V=64", "--const", "D=16", "--const", "H=2", "--const", "L=2", "--dim", "B=2", "--dim", "T=8", "-o", o], "presk serve generates one sequence"),
    ];
    for (args, expected) in cases {
        let r = presk(args);
        let err = stderr(&r);
        assert_eq!(r.status.code(), Some(2), "{args:?}: {err}");
        assert!(err.contains(expected), "{args:?}: {err}");
        assert!(!out.exists(), "{args:?}: {} was written", out.display());
    }
}

#[test]
fn a_program_with_errors_reports_them_and_writes_nothing() {
    let out = scratch("bad");
    let r = presk(&["export", "examples/tests/diag/shape_rank.psk", "--target", "c", "--entry", "f", "-o", out.to_str().unwrap()]);
    let err = stderr(&r);
    assert_eq!(r.status.code(), Some(1), "{err}");
    assert!(err.contains("[E2003]"), "{err}");
    assert!(!out.exists(), "{} was written", out.display());
}

// ----- refusals ----------------------------------------------------------------

#[test]
fn an_entry_the_c_program_cannot_run_is_refused_with_its_code() {
    let q8 = scratch("q8.json");
    std::fs::write(&q8, r#"{"default":"f32","order":{"kind":"sequential"},"quant":{"w":{"bits":8,"over":0}}}"#).unwrap();
    let q8 = format!("@{}", q8.display());
    let quant = "examples/tests/diag/export_c_quant.psk";
    let cases: Vec<(Vec<&str>, &str)> = vec![
        (vec!["examples/spec/mlp/mlp.psk", "--entry", "mse", "--dim", "D=4"], "[E8003] Error: `mse` is exported at bound dimensions only: unbound dimension B"),
        (vec!["examples/spec/mlp/mlp.psk", "--entry", "Linear{4,4}.init"], "[E8004] Error: the entry calls the initializer `xavier_uniform`"),
        (vec!["examples/tests/diag/export_c_key.psk", "--entry", "halves"], "[E8006] Error: a key reaches the entry's result"),
        (vec![quant, "--entry", "L.same", "--realize", &q8], "[E8007] Error: the entry's result holds integer weights"),
        (vec![quant, "--entry", "L.flat", "--realize", &q8], "[E8007] Error: `merge r, c` reshapes integer weights"),
        (vec!["examples/tests/diag/export_c_scalar.psk", "--entry", "next"], "[E8008] Error: the entry's result holds a nat"),
        // Without `--dim T` (0.17.0 step 7: with it the context is padded,
        // `a_context_the_parameters_do_not_fix_is_padded`).
        (vec!["examples/tests/export_c/serve_untied.psk", "--serve"], "[E8009] Error: `next` is served over the whole context"),
    ];
    for (args, expected) in cases {
        let out = scratch("refused");
        let mut all = vec!["export", "--target", "c", "-o", out.to_str().unwrap()];
        all.extend(args.iter().copied());
        let r = presk(&all);
        let err = stderr(&r);
        assert_eq!(r.status.code(), Some(1), "{args:?}: {err}");
        assert!(err.contains(expected), "{args:?}: {err}");
        assert!(!out.exists(), "{args:?}: {} was written", out.display());
    }
}

// ----- C1 and C2 -------------------------------------------------------------------

/// The conformance band of `presk-kernel/tests/conformance.rs` (`tol`):
/// `|x − x̂| ≤ ε·(|x| + a)` per element, for a uniform realization with
/// additions in order; a mixed one is given `bf16`'s, its narrowest type's.
fn band(realize: &str) -> (f64, f64) {
    match realize {
        "f64" => (2f64.powi(-40), 2f64.powi(-50)),
        "f32" => (2f64.powi(-15), 2f64.powi(-20)),
        _ => (2f64.powi(-4), 2f64.powi(-5)),
    }
}

/// The reals of a `.psk.d` file of a closed type, in order.
fn reals(path: &Path) -> Vec<f64> {
    fn flat(v: &presk_data::Value, out: &mut Vec<f64>) {
        match v {
            presk_data::Value::Real(d) => out.extend(d),
            presk_data::Value::Idx(d) => out.extend(d.iter().map(|x| *x as f64)),
            presk_data::Value::Tuple(vs) => vs.iter().for_each(|x| flat(x, out)),
            presk_data::Value::Record(fs) => fs.iter().for_each(|(_, x)| flat(x, out)),
        }
    }
    let mut r = presk_data::Reader::open(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let mut out = Vec::new();
    for v in r.read_all().unwrap() {
        flat(&v, &mut out);
    }
    out
}

/// A copy of a checkpoint with every value that is exactly zero replaced by
/// a small value drawn from a fixed sequence: a model's biases, shifts and
/// zero-initialized head, so that no output is zero by construction.
fn draw_zeros(from: &Path, to: &Path) {
    let bytes = std::fs::read(from).unwrap();
    let ty_len = u32::from_le_bytes(bytes[6..10].try_into().unwrap()) as usize;
    let data = 10 + ty_len + 8;
    let mut out = bytes[..data].to_vec();
    let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
    for chunk in bytes[data..].chunks_exact(8) {
        let x = f64::from_le_bytes(chunk.try_into().unwrap());
        let y = if x == 0.0 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state >> 11) as f64 / (1u64 << 53) as f64 - 0.5) * 0.2
        } else {
            x
        };
        out.extend_from_slice(&y.to_le_bytes());
    }
    std::fs::write(to, out).unwrap();
}

/// One exported program checked: C1 by its own script, C2 counted.
#[derive(Debug)]
struct Checked {
    what: String,
    /// C1, every way the program was built and run.
    c1: bool,
    /// The straight-line host's program: C1 too, and the same output file.
    flat: bool,
    /// The straight-line host with its buffers placed by their lives (plan
    /// 0.15.0 step 1, D148): C1 too, and the same output file; and `presk
    /// memory` on the same entry: the export's arena, a peak no larger than
    /// it and no smaller than the placed buffers allow (M1). `Err` says
    /// what does not hold.
    memory: Result<(), String>,
    /// Whether a launch is divided among threads.
    divided: bool,
    elements: usize,
    nonzero: usize,
    /// Elements outside the band: the C program's, the native backend's.
    outside: Option<(usize, usize)>,
    /// The largest `|x − x̂| / (|x| + a)` over the C program's outputs, in
    /// units of the band's `ε`.
    worst: f64,
    secs: f64,
    /// The overflow guard's message where it stopped the native run the
    /// export records, and the kernel interpreter's run in the same words
    /// (plan 0.18.2 step 4, D218): no program, C1 vacuous.
    guarded: Option<String>,
}

/// How an entry is exported: `--realize R` or `--plan @P`, and the type
/// whose band C2 uses (a plan's realization's).
#[derive(Clone, Debug)]
struct Under {
    flags: Vec<String>,
    band: String,
}

fn realized(r: &str) -> Under {
    Under { flags: vec!["--realize".into(), r.into()], band: r.into() }
}

fn planned(plan: &Path, band: &str) -> Under {
    Under { flags: vec!["--plan".into(), format!("@{}", plan.display())], band: band.into() }
}

/// Runs the program built in `dir` as its `check.sh` runs it, into
/// `conformance/<name>.psk.d`, on `threads` threads when given, and compares
/// its outputs with the native backend's.
fn rerun(dir: &Path, name: &str, program: &str, threads: Option<usize>) -> Result<(), String> {
    let check = std::fs::read_to_string(dir.join("conformance/check.sh")).unwrap();
    let line = check.lines().find(|l| l.starts_with("./model ")).expect("check.sh runs ./model");
    let line = format!("{program}{}", &line["./model".len()..]).replace("conformance/out.psk.d", &format!("conformance/{name}.psk.d"));
    let mut cmd = Command::new("sh");
    cmd.arg("-c").arg(&line).current_dir(dir);
    if let Some(n) = threads {
        cmd.env("OMP_NUM_THREADS", n.to_string());
    }
    let run = cmd.output().unwrap();
    if !run.status.success() {
        return Err(format!("{line}: {}", String::from_utf8_lossy(&run.stderr)));
    }
    let (ours, native) = (dir.join(format!("conformance/{name}.psk.d")), dir.join("conformance/native.psk.d"));
    if std::fs::read(&ours).ok() == std::fs::read(&native).ok() {
        return Ok(());
    }
    match (name == "x86_64").then(|| nan_signs(&ours, &native)).flatten() {
        Some(n) => {
            println!("C3 on x86-64, {}: the native backend's bits but {n} NaNs of the other sign", dir.display());
            Ok(())
        }
        None => Err(format!("{line}: other bits than the native backend's")),
    }
}

/// x86-64's arithmetic gives the NaN an invalid operation generates (∞ − ∞,
/// 0 · ∞) its sign bit set, where aarch64's leaves it clear: IEEE 754 does
/// not specify that sign (§6.3), and a program carries the NaN on, stored
/// in binary16 with its sign. So under qemu a NaN may be the native
/// backend's of the other sign (D217): how many are, when every other byte
/// of the two files is the same and each real either the same bits or a
/// NaN whose sign alone differs; `None` otherwise.
fn nan_signs(ours: &Path, native: &Path) -> Option<usize> {
    let (a, b) = (std::fs::read(ours).ok()?, std::fs::read(native).ok()?);
    if a.len() != b.len() || a.iter().zip(&b).any(|(x, y)| x ^ y != 0 && x ^ y != 0x80) {
        return None;
    }
    let (a, b) = (reals(ours), reals(native));
    if a.len() != b.len() {
        return None;
    }
    let mut n = 0;
    for (x, y) in a.iter().zip(&b) {
        if x.to_bits() == y.to_bits() {
            continue;
        }
        if !(x.is_nan() && x.to_bits() ^ y.to_bits() == 1 << 63) {
            return None;
        }
        n += 1;
    }
    Some(n)
}

/// Whether the program's `Makefile` builds it with OpenMP: whether a launch
/// is divided among threads.
fn divided(dir: &Path) -> bool {
    let make = std::fs::read_to_string(dir.join("Makefile")).unwrap();
    make.lines().any(|l| l.starts_with("OPENMP = -"))
}

/// The program of `dir`, built and run as `check.sh` did, run the other
/// ways (step 5): on one thread when it divides a launch; built the other
/// way by its `Makefile`, without OpenMP or with it, without a warning, and
/// run; and with `PRESK_C3=1`, statement C3's other compilers ([`c3`]).
/// Where the compiler links no OpenMP, the program was built without it,
/// and there is no other way to build it. The ways it was run, or the first
/// that fails.
fn other_ways(dir: &Path) -> Result<Vec<&'static str>, String> {
    let mut ways = Vec::new();
    if links_openmp() {
        let omp = divided(dir);
        if omp {
            rerun(dir, "one-thread", "./model", Some(1))?;
            ways.push("one thread");
        }
        let other = if omp { "OPENMP=".to_string() } else { format!("OPENMP={}", presk_export_c::OPENMP) };
        let make = Command::new("make").args(["-s", "-B", "-C"]).arg(dir).arg(&other).arg("model").output().unwrap();
        let err = String::from_utf8_lossy(&make.stderr);
        if !make.status.success() || err.contains("warning") {
            return Err(format!("make {other}: {err}"));
        }
        rerun(dir, "other-build", "./model", None)?;
        ways.push(if omp { "without OpenMP" } else { "with OpenMP" });
    }
    if std::env::var("PRESK_C3").is_ok_and(|v| v == "1") {
        c3(dir)?;
        ways.push("Clang and x86-64");
        ways.extend(other_compilers(dir)?);
    }
    Ok(ways)
}

/// The compilers of the workspace beside the system's (plan 0.18.2 step 3,
/// FC2): GCC 16.2 (`.gcc`, `experiments/gcc/setup.sh`) and clang 23 (`make
/// llvm`), each where it is installed, building the program without
/// OpenMP, which neither installation ships, with the export's flags and
/// no warning, and running it as `check.sh` does: the native bits.
fn other_compilers(dir: &Path) -> Result<Vec<&'static str>, String> {
    let mut ways = Vec::new();
    let flags: Vec<&str> = presk_export_c::CFLAGS.iter().chain(presk_export_c::WARNINGS).copied().collect();
    for (tag, cc) in [("GCC 16.2", root().join(".gcc/bin/gcc")), ("clang 23", root().join(".llvm/bin/clang"))] {
        if !cc.exists() {
            continue;
        }
        let program = format!("model-{}", tag.replace([' ', '.'], ""));
        let o = Command::new(&cc).args(&flags).args(["-o", &program, "main.c", "model.c", "presk_rt.c", "presk_libm.c", "-lm"]).current_dir(dir).output().unwrap();
        let err = String::from_utf8_lossy(&o.stderr);
        if !o.status.success() || err.contains("warning") {
            return Err(format!("{tag}: {err}"));
        }
        rerun(dir, &program, &format!("./{program}"), None)?;
        ways.push(tag);
    }
    Ok(ways)
}

/// qemu's x86-64 emulator (`make qemu`), which runs statement C3's x86-64
/// program where it is installed (plan 0.18.2 step 3).
fn qemu() -> Option<PathBuf> {
    Some(root().join(".qemu/bin/qemu-x86_64-static")).filter(|q| q.exists())
}

/// `zig cc`, the Clang and the x86-64 cross-compiler of statement C3: zig
/// from PyPI in `.venv-zig` (`make zig`).
fn zig() -> Command {
    let python = root().join(".venv-zig/bin/python");
    assert!(python.exists(), "{} is absent: `make zig` installs zig (PRESK_C3=1 asks for statement C3's compilers)", python.display());
    let mut c = Command::new(python);
    c.args(["-m", "ziglang", "cc"]);
    c
}

/// A directory holding GCC's `omp.h` alone, which `zig cc -fopenmp` reads
/// as a system header: zig ships no OpenMP.
fn omp_include() -> &'static Path {
    static DIR: OnceLock<PathBuf> = OnceLock::new();
    DIR.get_or_init(|| {
        let found = Command::new("gcc").arg("-print-file-name=include").output().unwrap();
        let header = PathBuf::from(String::from_utf8_lossy(&found.stdout).trim()).join("omp.h");
        assert!(header.is_absolute() && header.exists(), "GCC's omp.h not found: {}", header.display());
        let dir = std::env::temp_dir().join(format!("presk-export-c-{}-omp", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::copy(&header, dir.join("omp.h")).unwrap();
        dir
    })
}

/// zig's cache is shared by every `zig cc`, and runs that each compile
/// several C files deadlock on its locks when many run at once (zig 0.16.0:
/// two processes, each holding one object's lock and waiting for the
/// other's). So each run compiles one file, the objects are linked by a run
/// of their own, and the first program's runs are made alone, which fills
/// the cache with what every link needs (compiler_rt, the C libraries).
static ZIG_WARM: Mutex<bool> = Mutex::new(false);

/// Statement C3 on Clang and x86-64 (`zig cc`), `-Wall -Wextra -std=c11`
/// and the program's own flags, no warning: on aarch64 linked, run and
/// compared bit for bit; for x86_64-linux-musl linked, and run under qemu
/// and compared where `make qemu` installed it (plan 0.18.2 step 3); with
/// `-fopenmp`, the files that print OpenMP regions compiled, not linked.
fn c3(dir: &Path) -> Result<(), String> {
    let mut warm = ZIG_WARM.lock().unwrap();
    if *warm {
        drop(warm);
        return c3_runs(dir);
    }
    let r = c3_runs(dir);
    *warm = r.is_ok();
    r
}

fn c3_runs(dir: &Path) -> Result<(), String> {
    let flags: Vec<String> = presk_export_c::CFLAGS.iter().chain(presk_export_c::WARNINGS).map(|f| f.to_string()).collect();
    // A program exported with --serve has its driver too (step 6).
    let serve = dir.join("generate.c").exists();
    let files: &[&str] = if serve { &["main.c", "model.c", "presk_rt.c", "presk_libm.c", "generate.c"] } else { &["main.c", "model.c", "presk_rt.c", "presk_libm.c"] };
    let omp = omp_include();
    let zig_cc = |what: String, args: Vec<String>| -> Result<(), String> {
        let o = zig().args(&args).current_dir(dir).output().unwrap();
        let err = String::from_utf8_lossy(&o.stderr);
        if !o.status.success() || err.contains("warning") {
            return Err(format!("zig cc, {what}: {err}"));
        }
        Ok(())
    };
    for (target, tag) in [(None, "clang"), (Some("x86_64-linux-musl"), "x86_64")] {
        let t: Vec<String> = target.map(|t| vec!["-target".to_string(), t.to_string()]).unwrap_or_default();
        let mut objects = Vec::new();
        for f in files {
            let object = format!("{}-{tag}.o", f.trim_end_matches(".c"));
            zig_cc(format!("{tag}, {f}"), [t.clone(), flags.clone(), vec!["-c".into(), "-o".into(), object.clone(), f.to_string()]].concat())?;
            objects.push(object);
        }
        let (model, generate): (Vec<String>, Vec<String>) = (objects.iter().filter(|o| !o.starts_with("generate")).cloned().collect(), objects.iter().filter(|o| !o.starts_with("main")).cloned().collect());
        zig_cc(format!("{tag}, linked"), [t.clone(), vec!["-o".into(), format!("model-{tag}")], model, vec!["-lm".into()]].concat())?;
        if serve {
            zig_cc(format!("{tag}, generate linked"), [t.clone(), vec!["-o".into(), format!("generate-{tag}")], generate, vec!["-lm".into()]].concat())?;
        }
        for f in files.iter().filter(|f| ["main.c", "model.c", "generate.c"].contains(f)) {
            let openmp = vec![presk_export_c::OPENMP.into(), "-isystem".into(), omp.display().to_string(), "-c".into(), "-o".into(), "/dev/null".into(), f.to_string()];
            zig_cc(format!("{tag}, {f} with OpenMP"), [t.clone(), flags.clone(), openmp].concat())?;
        }
    }
    rerun(dir, "clang", "./model-clang", None)?;
    match qemu() {
        Some(q) => rerun(dir, "x86_64", &format!("{} ./model-x86_64", q.display()), None),
        None => Ok(()),
    }
}

/// Exports a program into `out` and runs its own script: build, run, `cmp`
/// with the native outputs; then the other ways ([`other_ways`]). Whether C1
/// holds every way.
fn export_one(what: &str, file: &str, entry: &str, args: &[String], under: &Under, extra: &[&str], out: &Path) -> (bool, String) {
    let (c1, log, _) = export_line(what, file, entry, args, under, extra, out);
    (c1, log)
}

/// [`export_one`], and what `presk export` printed.
fn export_line(what: &str, file: &str, entry: &str, args: &[String], under: &Under, extra: &[&str], out: &Path) -> (bool, String, String) {
    export_try(what, file, entry, args, under, extra, out).unwrap_or_else(|e| panic!("{what}: presk export failed:\n{e}"))
}

/// [`export_line`], or the overflow guard's error line where it stopped
/// the native run the export records (`E7007`, D218).
fn export_try(what: &str, file: &str, entry: &str, args: &[String], under: &Under, extra: &[&str], out: &Path) -> Result<(bool, String, String), String> {
    let mut all: Vec<String> = ["export", file, "--target", "c", "--entry", entry].iter().map(|s| s.to_string()).collect();
    all.extend(under.flags.iter().cloned());
    all.push("-o".into());
    all.push(out.display().to_string());
    all.extend(args.iter().cloned());
    all.extend(extra.iter().map(|s| s.to_string()));
    // `make llvm-conformance` (plan 0.17.0 step 3, NB0): the program is
    // recorded from and checked against the LLVM backend's run, so that C1
    // holding here and under `make c-conformance` makes the two backends'
    // bits the same on every program.
    if std::env::var_os("PRESK_C1_LLVM").is_some() {
        all.push("--llvm".into());
    }
    let refs: Vec<&str> = all.iter().map(|s| s.as_str()).collect();
    let r = presk(&refs);
    if !r.status.success() {
        let e = stderr(&r);
        match e.lines().find(|l| l.starts_with("[E7007] Error:")) {
            Some(line) => return Err(line.to_string()),
            None => panic!("{what}: presk export failed:\n{e}"),
        }
    }
    let printed = stderr(&r);
    let check = check_sh(&out);
    let c1 = check.status.success() && String::from_utf8_lossy(&check.stdout).contains("C1 holds");
    // Built with -Wall -Wextra by its Makefile: no warning (C3, GCC's part).
    let built = String::from_utf8_lossy(&check.stderr);
    assert!(!built.contains("warning"), "{what}: the build warns:\n{built}");
    let log = format!("{}{}", String::from_utf8_lossy(&check.stdout), built);
    if !c1 {
        return Ok((false, log, printed));
    }
    match other_ways(out) {
        Ok(_) => Ok((true, log, printed)),
        Err(e) => Ok((false, format!("{log}{e}\n"), printed)),
    }
}

/// The row of a program the overflow guard stops (D218): its native run
/// failed with `guard`, so the export refused it, and the kernel
/// interpreter's run fails with the same line.
fn guarded_row(what: &str, file: &str, entry: &str, args: &[String], under: &Under, extra: &[&str], guard: &str) -> Checked {
    let mut all: Vec<String> = ["run", file, "--entry", entry, "--backend", "kernel"].iter().map(|s| s.to_string()).collect();
    all.extend(under.flags.iter().cloned());
    all.extend(args.iter().cloned());
    if let Some(i) = extra.iter().position(|a| *a == "--weights") {
        all.extend(["--weights".to_string(), extra[i + 1].to_string()]);
    }
    let refs: Vec<&str> = all.iter().map(|s| s.as_str()).collect();
    let r = presk(&refs);
    let e = stderr(&r);
    assert!(!r.status.success() && e.lines().any(|l| l == guard), "{what}: the native run failed with\n{guard}\nand the kernel interpreter's with\n{e}");
    Checked { what: what.to_string(), c1: true, flat: true, memory: Ok(()), divided: false, elements: 0, nonzero: 0, outside: None, worst: 0.0, secs: 0.0, guarded: Some(guard.to_string()) }
}

/// The first number after `key` in `text`.
fn number_after(text: &str, key: &str) -> Option<usize> {
    let rest = &text[text.find(key)? + key.len()..];
    rest.trim_start().split(|c: char| !c.is_ascii_digit()).next()?.parse().ok()
}

/// M1 (plan 0.15.0 step 1, D148): the straight-line host placed by the
/// lifetimes computes the native bits, and `presk memory` on the entry
/// prints the arena `presk export` printed (`exported`), a peak no larger
/// than the arena beside the inputs, and placed buffers no smaller than the
/// peak.
fn memory_holds(what: &str, file: &str, entry: &str, args: &[String], under: &Under, extra: &[&str], out: &Path, exported: &str) -> Result<(), String> {
    let placed_dir = out.with_extension("placed");
    let placed: Vec<&str> = extra.iter().copied().chain(["--straight-line", "--placed"]).collect();
    let (c1, log, printed) = export_line(&format!("{what}, placed"), file, entry, args, under, &placed, &placed_dir);
    let same = |f: &str| std::fs::read(out.join(f)).ok() == std::fs::read(placed_dir.join(f)).ok();
    if !(c1 && same("conformance/out.psk.d")) {
        return Err(format!("the placed host computes other bits:\n{log}"));
    }
    let mut all: Vec<String> = ["memory", file, "--entry", entry].iter().map(|s| s.to_string()).collect();
    all.extend(under.flags.iter().cloned());
    all.extend(args.iter().cloned());
    let refs: Vec<&str> = all.iter().map(|s| s.as_str()).collect();
    let m = presk(&refs);
    let text = String::from_utf8_lossy(&m.stdout).to_string();
    if !m.status.success() {
        return Err(format!("presk memory failed:\n{}", stderr(&m)));
    }
    // `presk memory`'s lines, by their first word: `  C arena     N bytes, M beside the inputs …`.
    let line = |key: &str| text.lines().find(|l| l.trim_start().starts_with(key)).map(|l| l.trim_start()[key.len()..].split(|c: char| !c.is_ascii_digit()).filter(|w| !w.is_empty()).filter_map(|w| w.parse::<usize>().ok()).collect::<Vec<_>>()).unwrap_or_default();
    let (arena, peak, placed) = (line("C arena"), line("peak"), line("placed"));
    let (Some(&total), Some(&beside), Some(&peak), Some(&bytes)) = (arena.first(), arena.get(1), peak.first(), placed.first()) else { return Err(format!("presk memory printed:\n{text}")) };
    if Some(total) != number_after(exported, "an arena of") {
        return Err(format!("presk memory's arena {total}, presk export's: {exported}"));
    }
    if peak > beside {
        return Err(format!("a peak of {peak} above the arena's {beside} beside the inputs"));
    }
    if bytes < peak {
        return Err(format!("the buffers placed in {bytes} bytes, under the peak of {peak}"));
    }
    let _ = printed;
    Ok(())
}

fn export_and_check(what: &str, file: &str, entry: &str, args: &[String], under: &Under, extra: &[&str], out: &Path) -> Checked {
    let t0 = Instant::now();
    let (c1, log, exported) = match export_try(what, file, entry, args, under, extra, out) {
        Ok(x) => x,
        Err(guard) => return guarded_row(what, file, entry, args, under, extra, &guard),
    };
    // The straight-line host, the structured one's oracle: the same bytes.
    let flat_dir = out.with_extension("flat");
    let straight: Vec<&str> = extra.iter().copied().chain(std::iter::once("--straight-line")).collect();
    let (flat_c1, flat_log) = export_one(&format!("{what}, straight-line"), file, entry, args, under, &straight, &flat_dir);
    let same = |f: &str| std::fs::read(out.join(f)).ok() == std::fs::read(flat_dir.join(f)).ok();
    let flat = flat_c1 && same("conformance/out.psk.d") && same("conformance/native.psk.d");
    if !flat {
        eprintln!("{what}: the straight-line host's program differs:\n{flat_log}");
    }
    let conf = out.join("conformance");
    let native = reals(&conf.join("native.psk.d"));
    let memory = memory_holds(what, file, entry, args, under, extra, out, &exported);
    if let Err(e) = &memory {
        eprintln!("{what}: M1 fails: {e}");
    }
    let mut checked = Checked { what: what.to_string(), c1, flat, memory, divided: divided(out), elements: native.len(), nonzero: native.iter().filter(|x| **x != 0.0).count(), outside: None, worst: 0.0, secs: 0.0, guarded: None };
    if !c1 {
        eprintln!("{what}: C1 fails:\n{log}");
    } else if conf.join("exact.psk.d").exists() {
        let (c, exact) = (reals(&conf.join("out.psk.d")), reals(&conf.join("exact.psk.d")));
        let (eps, a) = band(&under.band);
        // A NaN is outside.
        let inside = |g: f64, x: f64| (g - x).abs() <= eps * (x.abs() + a);
        let out_of = |got: &[f64]| got.iter().zip(&exact).filter(|(g, x)| !inside(**g, **x)).count();
        checked.outside = Some((out_of(&c), out_of(&native)));
        checked.worst = c.iter().zip(&exact).map(|(g, x)| (g - x).abs() / (x.abs() + a)).fold(0.0, f64::max) / eps;
    }
    checked.secs = t0.elapsed().as_secs_f64();
    checked
}

struct Case {
    file: String,
    entry: String,
    args: Vec<String>,
}

fn test_set() -> Vec<Case> {
    let text = std::fs::read_to_string(root().join("examples/tests/plan/entries.txt")).unwrap();
    text.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let mut p = l.splitn(3, '|');
            let (file, entry, args) = (p.next().unwrap(), p.next().unwrap(), p.next().unwrap_or(""));
            Case { file: file.into(), entry: entry.into(), args: args.split_whitespace().map(String::from).collect() }
        })
        .collect()
}

/// The jobs [`parallel`] runs at once in this test binary: one per core.
/// Each test runs its jobs on every core and the tests run side by side,
/// so without the bound cores² builds and runs would be under way at once,
/// each holding two pipes here: on a Mac of 12 cores, past the 256 open
/// files macOS allows a process by default (D213).
static RUNNING: (Mutex<usize>, Condvar) = (Mutex::new(0), Condvar::new());

/// A core's turn, given back when dropped, by a job that panics too.
struct Turn;

impl Turn {
    fn take() -> Turn {
        let cores = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
        let mut running = RUNNING.0.lock().unwrap_or_else(PoisonError::into_inner);
        while *running >= cores {
            running = RUNNING.1.wait(running).unwrap_or_else(PoisonError::into_inner);
        }
        *running += 1;
        Turn
    }
}

impl Drop for Turn {
    fn drop(&mut self) {
        *RUNNING.0.lock().unwrap_or_else(PoisonError::into_inner) -= 1;
        RUNNING.1.notify_one();
    }
}

/// Runs `jobs` on every core, returns their results in order. A job waits
/// for its [`Turn`]: one per core in the whole binary.
fn parallel<T: Send>(jobs: Vec<Box<dyn FnOnce() -> T + Send + '_>>) -> Vec<T> {
    let n = jobs.len();
    let queue = Mutex::new(jobs.into_iter().enumerate().collect::<Vec<_>>());
    let results = Mutex::new((0..n).map(|_| None).collect::<Vec<Option<T>>>());
    let workers = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(n.max(1));
    std::thread::scope(|s| {
        for _ in 0..workers {
            s.spawn(|| {
                loop {
                    let Some((i, job)) = queue.lock().unwrap().pop() else { break };
                    let turn = Turn::take();
                    let r = job();
                    drop(turn);
                    results.lock().unwrap()[i] = Some(r);
                }
            });
        }
    });
    results.into_inner().unwrap().into_iter().map(|r| r.unwrap()).collect()
}

fn report(rows: &[Checked]) {
    eprintln!("{:<52} {:>4} {:>5} {:>4} {:>7} {:>7} {:>7} {:>12} {:>9} {:>6}", "entry", "C1", "flat", "M1", "threads", "reals", "≠ 0", "outside C/N", "worst/ε", "s");
    for r in rows {
        let outside = r.outside.map(|(c, n)| format!("{c}/{n}")).unwrap_or_else(|| "—".into());
        if let Some(g) = &r.guarded {
            eprintln!("{:<52} the overflow guard stops it on the native backend and the kernel interpreter: {g}", r.what);
            continue;
        }
        eprintln!("{:<52} {:>4} {:>5} {:>4} {:>7} {:>7} {:>7} {:>12} {:>9.3} {:>6.1}", r.what, if r.c1 { "ok" } else { "FAIL" }, if r.flat { "same" } else { "DIFF" }, if r.memory.is_ok() { "ok" } else { "FAIL" }, if r.divided { "split" } else { "one" }, r.elements, r.nonzero, outside, r.worst, r.secs);
    }
}

fn assert_c1_c2(rows: &[Checked]) {
    for r in rows {
        assert!(r.c1, "{}: C1 fails", r.what);
        assert!(r.flat, "{}: the straight-line host's outputs are not the structured host's", r.what);
        if let Err(e) = &r.memory {
            panic!("{}: M1 fails: {e}", r.what);
        }
        // C2: outside the band only where the native backend is.
        if let Some((c, n)) = r.outside {
            assert!(c <= n, "{}: {c} elements outside the band, the native backend's {n}", r.what);
        }
    }
}

/// A realization of MiniGPT's programs with seven sites of other types
/// than its default `f32`: `f64` and `bf16` buffers meet at kernels'
/// edges, where the host converts them.
const MIXED: &str = "@examples/tests/plan/mixed-realization.json";

/// Two more of MiniGPT's (plan 0.18.2 step 3): its sites and some of its
/// parameters in binary16 and `e8m15` beside `f32`, `bf16` and `f64`, the
/// default `f32` or binary16, so that buffers of codes meet buffers of the
/// other types at kernels' edges and in wider kernels' loads.
const MIXED_CODES: [&str; 2] = ["@examples/tests/plan/mixed-codes-realization.json", "@examples/tests/plan/mixed-f16-realization.json"];

/// The label of a realization in a test's report.
fn label(realize: &str) -> &str {
    match realize {
        MIXED => "mixed",
        r if r == MIXED_CODES[0] => "mixed-codes",
        r if r == MIXED_CODES[1] => "mixed-f16",
        r => r,
    }
}

/// The uniform realizations every program is exported under: the three
/// native types, and binary16 and `e8m15`, stored as their codes and
/// computed in `float` (plan 0.18.2 step 3, D217).
const TYPES: [&str; 5] = ["f64", "f32", "bf16", "f16", "e8m15"];

/// C1 and C2 on the test set: every entry, five types, on the synthesized
/// parameters and with their zeros drawn; MiniGPT's five entries also under
/// a mixed realization, and under two in binary16 and `e8m15`.
#[test]
fn every_entry_of_the_test_set_computes_the_native_backends_bits() {
    let t0 = Instant::now();
    let base = scratch("matrix");
    let mut jobs: Vec<Box<dyn FnOnce() -> Vec<Checked> + Send>> = Vec::new();
    for case in test_set() {
        let minigpt = case.file.contains("minigpt");
        for realize in TYPES.into_iter().chain([MIXED]).chain(MIXED_CODES) {
            if realize.starts_with('@') && !minigpt {
                continue;
            }
            let label = label(realize);
            let dir = base.join(format!("{}-{}-{label}", Path::new(&case.file).file_stem().unwrap().to_string_lossy(), case.entry.replace(|c: char| !c.is_ascii_alphanumeric(), "_")));
            let case = Case { file: case.file.clone(), entry: case.entry.clone(), args: case.args.clone() };
            jobs.push(Box::new(move || both_weights(&format!("{} {label}", case.entry), &case, &realized(realize), &[], &dir)));
        }
    }
    let rows: Vec<Checked> = parallel(jobs).into_iter().flatten().collect();
    report(&rows);
    eprintln!("{} programs in {:.1} s", rows.len(), t0.elapsed().as_secs_f64());
    assert_c1_c2(&rows);
    // With its zeros drawn, no entry's outputs are all zero.
    for r in rows.iter().filter(|r| r.what.contains("drawn") && r.guarded.is_none()) {
        assert!(r.nonzero > 0, "{}: every output is zero", r.what);
    }
    let _ = std::fs::remove_dir_all(&base);
}

/// A program exported on the parameters `presk run` synthesizes and, when
/// the entry's first argument is a module's parameters, with their zeros
/// drawn (`--weights`).
fn both_weights(what: &str, case: &Case, under: &Under, extra: &[&str], dir: &Path) -> Vec<Checked> {
    let mut rows = vec![export_and_check(what, &case.file, &case.entry, &case.args, under, extra, dir)];
    let weights = dir.join("conformance/weights.psk.d");
    if weights.exists() {
        let drawn = dir.with_extension("drawn.psk.d");
        draw_zeros(&weights, &drawn);
        let d = dir.with_extension("drawn");
        let extra: Vec<&str> = extra.iter().copied().chain(["--weights", drawn.to_str().unwrap()]).collect();
        rows.push(export_and_check(&format!("{what}, zeros drawn"), &case.file, &case.entry, &case.args, under, &extra, &d));
    }
    rows
}

/// Threads through the binary (step 5): MiniGPT's forward pass under a plan
/// stating splits at depths 0, 1 and 2 among two and four workers
/// (`--threads 4`, so that four is the machine's worker count, condition 5),
/// and at `D = 64`, `B = 4`, `T = 32`, where the native backend divides the
/// launches whose work reaches its threshold among `--threads 4` workers by
/// its own rule. Each exported and checked as the test set is: C1 every way
/// (on every thread, on one, without OpenMP), C2 where the exact reference
/// is affordable.
#[test]
fn launches_divided_among_threads_compute_the_native_backends_bits() {
    let t0 = Instant::now();
    let base = scratch("threads");
    let minigpt = |dims: &[&str]| Case {
        file: "examples/spec/minigpt/minigpt.psk".into(),
        entry: "MiniGPT.apply".into(),
        args: ["--const", "V=64", "--const", "H=2", "--const", "L=2"].iter().chain(dims).map(|s| s.to_string()).collect(),
    };
    let plan = root().join("examples/tests/export_c/minigpt-splits.json");
    let jobs: Vec<Box<dyn FnOnce() -> Vec<Checked> + Send>> = vec![
        {
            let (base, plan) = (base.clone(), plan.clone());
            Box::new(move || both_weights("MiniGPT.apply f32, splits stated", &minigpt(&["--const", "D=16", "--dim", "B=2", "--dim", "T=8"]), &planned(&plan, "f32"), &["--threads", "4"], &base.join("stated")))
        },
        {
            let base = base.clone();
            Box::new(move || both_weights("MiniGPT.apply f64, D=64 B=4 T=32, the default's", &minigpt(&["--const", "D=64", "--dim", "B=4", "--dim", "T=32"]), &realized("f64"), &["--threads", "4", "--no-exact"], &base.join("default")))
        },
    ];
    let rows: Vec<Checked> = parallel(jobs).into_iter().flatten().collect();
    report(&rows);
    eprintln!("{} programs in {:.1} s", rows.len(), t0.elapsed().as_secs_f64());
    assert_c1_c2(&rows);
    for r in &rows {
        assert!(r.divided, "{}: no launch is divided among threads", r.what);
    }
    let _ = std::fs::remove_dir_all(&base);
}

/// The epilogue (plan 0.10.0 step 7): C1 and C2 under plans stating that a
/// product adds the operand of the `add` that alone reads it, in each of its
/// forms: the row-wise form's last sweep, lanes reading the bias in vectors,
/// `bf16`'s sum stored and read back, a spill whose last block of `K` adds,
/// the blocks of `K` outermost, an operand constant along `J`, a packed NT
/// product, and a split. The kernels hold the epilogue (`dot+add`, `ein[…]+add`).
#[test]
fn a_product_and_its_epilogue_compute_the_native_backends_bits() {
    let t0 = Instant::now();
    let base = scratch("epilogue");
    std::fs::create_dir_all(&base).unwrap();
    let minigpt = ["--const", "V=64", "--const", "D=16", "--const", "H=2", "--const", "L=2", "--dim", "B=2", "--dim", "T=8"];
    // (what, file, entry, args, realization, the product's layout, extra flags)
    type Case7<'a> = (&'a str, &'a str, &'a str, Vec<&'a str>, &'a str, &'a str, Vec<&'a str>);
    let cases: Vec<Case7> = vec![
        ("mse_grad f64, row-wise", "examples/spec/mlp/mlp.psk", "mse_grad", vec!["--dim", "D=4", "--dim", "B=2"], "f64", r#""Linear.apply/%3": { "form": "row-wise", "epilogue": true }"#, vec![]),
        ("loss_grad f32, lanes", "examples/tests/plan/minigpt_grad.psk", "loss_grad", minigpt.to_vec(), "f32", r#""Linear.apply/%3": { "tile": [2, 16], "lanes": 4, "epilogue": true }"#, vec![]),
        ("MiniGPT.apply bf16, the sum stored and read back", "examples/spec/minigpt/minigpt.psk", "MiniGPT.apply", minigpt.to_vec(), "bf16", r#""Linear.apply/%3": { "tile": [2, 8], "lanes": 1, "epilogue": true }"#, vec![]),
        ("linear f32, a spill", "examples/tests/plan/epilogue.psk", "linear", vec![], "f32", r#""linear/%3": { "tile": [4, 16], "kblock": 32, "order": "IKJ", "lanes": 4, "epilogue": true }"#, vec![]),
        ("bias_first f64, the blocks of K outermost", "examples/tests/plan/epilogue.psk", "bias_first", vec![], "f64", r#""bias_first/%3": { "tile": [2, 8], "kblock": 32, "order": "KJI", "lanes": 2, "epilogue": true }"#, vec![]),
        ("rows f32, an operand constant along J", "examples/tests/plan/epilogue.psk", "rows", vec![], "f32", r#""rows/%3": { "tile": [1, 16], "lanes": 4, "epilogue": true }"#, vec![]),
        ("scores bf16, packed", "examples/tests/plan/epilogue.psk", "scores", vec![], "bf16", r#""scores/%3": { "tile": [2, 16], "pack": true, "lanes": 1, "epilogue": true }"#, vec![]),
        ("values f32, split", "examples/tests/plan/epilogue.psk", "values", vec![], "f32", r#""values/%3": { "tile": [4, 8], "lanes": 4, "split": { "depth": 1, "workers": 4 }, "epilogue": true }"#, vec!["--threads", "4"]),
    ];
    let mut jobs: Vec<Box<dyn FnOnce() -> Vec<Checked> + Send>> = Vec::new();
    for (n, (what, file, entry, args, realize, layout, extra)) in cases.into_iter().enumerate() {
        let dir = base.join(format!("case{n}"));
        let plan = base.join(format!("case{n}.plan.json"));
        std::fs::write(&plan, format!("{{ \"realization\": \"{realize}\", \"layout\": {{ {layout} }} }}")).unwrap();
        jobs.push(Box::new(move || {
            let case = Case { file: file.into(), entry: entry.into(), args: args.iter().map(|s| s.to_string()).collect() };
            let rows = both_weights(what, &case, &planned(&plan, realize), &extra, &dir);
            let kernels = std::fs::read_to_string(dir.join("kernels.c")).unwrap();
            assert!(kernels.contains("+add ("), "{what}: no kernel holds an epilogue");
            rows
        }));
    }
    let rows: Vec<Checked> = parallel(jobs).into_iter().flatten().collect();
    report(&rows);
    eprintln!("{} programs in {:.1} s", rows.len(), t0.elapsed().as_secs_f64());
    assert_c1_c2(&rows);
    assert!(rows.iter().any(|r| r.divided), "no launch is divided among threads");
    let _ = std::fs::remove_dir_all(&base);
}

/// The frozen model's profile, which `presk plan` plans with (0.8.0, D71).
fn frozen_profile() -> PathBuf {
    // On the measurement machine its profile; elsewhere the explain tests'
    // copy, the same model without its calibration samples, as CI names it
    // (D212).
    let p = std::env::var("RA4_FROZEN").map(PathBuf::from).unwrap_or_else(|_| {
        let measured = PathBuf::from(std::env::var("HOME").unwrap()).join("presk-data/ra4-model-0.8.0/profile.json");
        if measured.exists() { measured } else { root().join("crates/presk-explain/tests/data/x925-frozen.json") }
    });
    assert!(p.exists(), "{}: the frozen profile is absent (RA4_FROZEN names another)", p.display());
    p
}

/// `presk plan` for an entry under a realization, with the frozen profile,
/// written to `out`. In `bf16` it refuses (D82): the frozen model is
/// calibrated in `f32` and `f64` alone. So the `bf16` plan is the `f32` one
/// in `bf16`, each nest's lanes one and its softmax passes the default, which
/// `bf16` refuses (conditions 4 and 7): the same tiles, orders, k-blocks,
/// packs and splits. Since 0.10.0 step 4b a gradient keeps its fusion groups
/// in `bf16` and not in `f32` (D94), so the `f32` plan may lay out a nest the
/// `bf16` program computes inside a group, a residual `LayerNorm.apply.fwd`
/// shares in `f32`: that layout goes, as each refusal (`E7002`) names it.
fn plan_of(file: &str, entry: &str, args: &[String], realize: &str, out: &Path) {
    let narrow = ["bf16", "f16", "e8m15"].contains(&realize);
    let planned = if narrow { "f32" } else { realize };
    let mut all: Vec<String> = ["plan", file, "--entry", entry, "--realize", planned, "--profile"].iter().map(|s| s.to_string()).collect();
    all.push(frozen_profile().display().to_string());
    all.push("--out".into());
    all.push(out.display().to_string());
    all.extend(args.iter().cloned());
    let refs: Vec<&str> = all.iter().map(|s| s.as_str()).collect();
    let r = presk(&refs);
    assert!(r.status.success(), "presk plan {entry} ({planned}): {}", stderr(&r));
    let mut json: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(out).unwrap()).unwrap();
    let layouts = json["layout"].as_object().map_or(0, |l| l.len());
    assert!(layouts > 0, "presk plan {entry} ({planned}) states no layout");
    if narrow {
        json["realization"]["default"] = realize.into();
        for l in json["layout"].as_object_mut().unwrap().values_mut() {
            let l = l.as_object_mut().unwrap();
            if l.contains_key("lanes") {
                l.insert("lanes".into(), 1.into());
            }
            l.remove("passes");
        }
        std::fs::write(out, serde_json::to_string_pretty(&json).unwrap()).unwrap();
        let spec = format!("@{}", out.display());
        loop {
            let mut all: Vec<&str> = vec!["dump", "--stage", "kernel", file, "--entry", entry, "--plan", &spec];
            all.extend(args.iter().map(|s| s.as_str()));
            let r = presk(&all);
            if r.status.success() {
                break;
            }
            let e = stderr(&r);
            let nest = e.split("the plan's layout of `").nth(1).and_then(|t| t.split('`').next()).unwrap_or_else(|| panic!("presk dump {entry} ({realize}): {e}"));
            assert!(e.contains("inside the fusion group") && json["layout"].as_object_mut().unwrap().remove(nest).is_some(), "presk dump {entry} ({realize}): {e}");
            std::fs::write(out, serde_json::to_string_pretty(&json).unwrap()).unwrap();
        }
    }
}

/// The kernels of an entry's derivatives of `dot`, as `presk dump --stage
/// kernel` prints them under `how` (`--realize R` or `--plan @P`), and
/// whether the entry has a kernel of `dot` at all (a gradient whose
/// contractions are all `ein`s, as `window_grad.psk`'s, D222, has none).
fn derivative_kernels(case: &Case, how: &[&str]) -> (Vec<String>, bool) {
    let mut all: Vec<&str> = vec!["dump", "--stage", "kernel", &case.file, "--entry", &case.entry];
    all.extend(case.args.iter().map(|s| s.as_str()));
    all.extend(how);
    let r = presk(&all);
    assert!(r.status.success(), "presk dump {}: {}", case.entry, stderr(&r));
    let text = String::from_utf8_lossy(&r.stdout).into_owned();
    let mut kernels: Vec<String> = Vec::new();
    for line in text.lines() {
        if line.starts_with("kernel ") {
            kernels.push(String::new());
        }
        if let Some(k) = kernels.last_mut() {
            k.push_str(line);
            k.push('\n');
        }
    }
    let dot = kernels.iter().any(|k| k.starts_with("kernel dot"));
    kernels.retain(|k| k.starts_with("kernel dot_vjp"));
    (kernels, dot)
}

/// C1 and C2 under the plan `presk plan` gives with the frozen profile, on
/// every entry of the test set, in the three types (`bf16`
/// under the `f32` plan made one, [`plan_of`]), and
/// MiniGPT's under the mixed realization; on the synthesized parameters and
/// with their zeros drawn, through both hosts. At these sizes the plans
/// state tiles, lanes and packs, and no split. Each plan runs as `presk
/// plan` wrote it: until D82 the MLP's was refused by `presk run` itself.
/// Since 0.10.0 step 1 the plans of the two gradients, `mse_grad` and
/// `loss_grad`, state layouts of the derivatives of `dot`, and at least one
/// of their kernels is not its default: C1 under a plan that tiles them.
/// A gradient with no kernel of `dot` (`window_grad.psk`'s, whose
/// contractions are `ein`s, D222) has none of its derivatives to lay out.
/// `make c-conformance`.
#[test]
#[ignore]
fn every_entry_under_its_plan_computes_the_native_backends_bits() {
    let t0 = Instant::now();
    let base = scratch("planned");
    std::fs::create_dir_all(&base).unwrap();
    let mut jobs: Vec<Box<dyn FnOnce() -> Vec<Checked> + Send>> = Vec::new();
    for case in test_set() {
        let minigpt = case.file.contains("minigpt");
        for realize in TYPES.into_iter().chain([MIXED]) {
            if realize == MIXED && !minigpt {
                continue;
            }
            let label = if realize == MIXED { "mixed" } else { realize };
            let dir = base.join(format!("{}-{}-{label}", Path::new(&case.file).file_stem().unwrap().to_string_lossy(), case.entry.replace(|c: char| !c.is_ascii_alphanumeric(), "_")));
            let case = Case { file: case.file.clone(), entry: case.entry.clone(), args: case.args.clone() };
            jobs.push(Box::new(move || {
                let plan = dir.with_extension("plan.json");
                plan_of(&case.file, &case.entry, &case.args, realize, &plan);
                if case.entry.ends_with("_grad") && realize != MIXED {
                    let ((bare, dot), (tiled, _)) = (derivative_kernels(&case, &["--realize", realize]), derivative_kernels(&case, &["--plan", &format!("@{}", plan.display())]));
                    if dot {
                        assert!(!bare.is_empty() && bare.len() == tiled.len(), "{} {label}: {} derivative kernels bare, {} planned", case.entry, bare.len(), tiled.len());
                        let moved = bare.iter().zip(&tiled).filter(|(a, b)| a != b).count();
                        assert!(moved > 0, "{} {label}: the plan leaves every derivative of `dot` at its default", case.entry);
                        eprintln!("{} {label}: the plan lays out {moved} of {} derivative kernels", case.entry, bare.len());
                    } else {
                        assert!(tiled.is_empty(), "{} {label}: no kernel of `dot`, {} derivatives of it planned", case.entry, tiled.len());
                        eprintln!("{} {label}: no kernel of `dot`, none of its derivatives to lay out", case.entry);
                    }
                }
                let band = if realize == MIXED { "bf16" } else { realize };
                both_weights(&format!("{} {label}, planned", case.entry), &case, &planned(&plan, band), &[], &dir)
            }));
        }
    }
    let rows: Vec<Checked> = parallel(jobs).into_iter().flatten().collect();
    report(&rows);
    eprintln!("{} programs in {:.1} s", rows.len(), t0.elapsed().as_secs_f64());
    assert_c1_c2(&rows);
    let _ = std::fs::remove_dir_all(&base);
}

/// C1 on the course GPT at its constants: with its zeros drawn at B = 1,
/// T = 8, with C2; and with the course's trained checkpoint at the dimensions
/// it was trained at, T = 256, without the exact reference (hours at that
/// size). `make c-conformance`.
#[test]
#[ignore]
fn the_course_gpt_computes_the_native_backends_bits() {
    let t0 = Instant::now();
    let base = scratch("course");
    let file = "examples/corpus/nlp/05_gpt.psk";
    let ckpt = root().join("out/course_probe_f32/final.psk.d");
    let small: Vec<String> = ["--dim", "B=1", "--dim", "T=8"].iter().map(|s| s.to_string()).collect();
    let full: Vec<String> = ["--dim", "B=1", "--dim", "T=256"].iter().map(|s| s.to_string()).collect();
    let wide: Vec<String> = ["--dim", "B=16", "--dim", "T=256"].iter().map(|s| s.to_string()).collect();
    std::fs::create_dir_all(&base).unwrap();
    let mut jobs: Vec<Box<dyn FnOnce() -> Vec<Checked> + Send>> = Vec::new();
    for realize in TYPES {
        let (base, small, full, ckpt) = (base.clone(), small.clone(), full.clone(), ckpt.clone());
        jobs.push(Box::new(move || {
            let dir = base.join(format!("gpt-{realize}"));
            let mut rows = vec![export_and_check(&format!("GPT.apply {realize}, B=1 T=8"), file, "GPT.apply", &small, &realized(realize), &[], &dir)];
            let drawn = dir.with_extension("drawn.psk.d");
            draw_zeros(&dir.join("conformance/weights.psk.d"), &drawn);
            rows.push(export_and_check(&format!("GPT.apply {realize}, B=1 T=8, zeros drawn"), file, "GPT.apply", &small, &realized(realize), &["--weights", drawn.to_str().unwrap()], &dir.with_extension("drawn")));
            if ckpt.exists() {
                rows.push(export_and_check(&format!("GPT.apply {realize}, B=1 T=256, trained"), file, "GPT.apply", &full, &realized(realize), &["--weights", ckpt.to_str().unwrap(), "--no-exact"], &dir.with_extension("trained")));
            } else {
                eprintln!("{}: absent, the trained run is skipped (make corpus-gpt writes a checkpoint)", ckpt.display());
            }
            rows
        }));
    }
    // Statement C4's size, B = 16, T = 256, with the trained checkpoint:
    // under the plan `presk plan` gives, which divides most launches among
    // ten workers (the frozen profile's cores); and in `f32` under the
    // default layout, where the native backend divides the kernels above its
    // threshold of work among every core.
    assert!(ckpt.exists(), "{}: absent (make corpus-gpt writes a checkpoint)", ckpt.display());
    for realize in TYPES {
        let (base, wide, ckpt) = (base.clone(), wide.clone(), ckpt.clone());
        jobs.push(Box::new(move || {
            let dir = base.join(format!("gpt16-{realize}"));
            let plan = dir.with_extension("plan.json");
            plan_of(file, "GPT.apply", &wide, realize, &plan);
            vec![export_and_check(&format!("GPT.apply {realize}, B=16 T=256, trained, planned"), file, "GPT.apply", &wide, &planned(&plan, realize), &["--weights", ckpt.to_str().unwrap(), "--no-exact"], &dir)]
        }));
    }
    {
        let (base, wide, ckpt) = (base.clone(), wide.clone(), ckpt.clone());
        jobs.push(Box::new(move || vec![export_and_check("GPT.apply f32, B=16 T=256, trained, the default's", file, "GPT.apply", &wide, &realized("f32"), &["--weights", ckpt.to_str().unwrap(), "--no-exact"], &base.join("gpt16-default"))]));
    }
    // The course GPT's loss and gradient at its constants (plan 0.18.2
    // step 3, FC2's C half) in binary16 and `e8m15`, at B = 1, T = 8, their
    // zeros drawn, without the exact reference.
    for realize in ["f16", "e8m15"] {
        for entry in ["loss", "loss_grad"] {
            let (base, small) = (base.clone(), small.clone());
            jobs.push(Box::new(move || {
                let grad = "examples/experiments/gpt_grad.psk";
                let args: Vec<String> = ["--const", "V=92", "--const", "D=384", "--const", "H=6", "--const", "L=6"].iter().map(|s| s.to_string()).chain(small).collect();
                let dir = base.join(format!("gpt-{entry}-{realize}"));
                let mut rows = vec![export_and_check(&format!("GPT {entry} {realize}, B=1 T=8"), grad, entry, &args, &realized(realize), &["--no-exact"], &dir)];
                let drawn = dir.with_extension("drawn.psk.d");
                draw_zeros(&dir.join("conformance/weights.psk.d"), &drawn);
                rows.push(export_and_check(&format!("GPT {entry} {realize}, B=1 T=8, zeros drawn"), grad, entry, &args, &realized(realize), &["--weights", drawn.to_str().unwrap(), "--no-exact"], &dir.with_extension("drawn")));
                rows
            }));
        }
    }
    let rows: Vec<Checked> = parallel(jobs).into_iter().flatten().collect();
    report(&rows);
    eprintln!("{} programs in {:.1} s", rows.len(), t0.elapsed().as_secs_f64());
    assert_c1_c2(&rows);
    for r in rows.iter().filter(|r| r.what.contains("B=16")) {
        assert!(r.divided, "{}: no launch is divided among threads", r.what);
    }
    let _ = std::fs::remove_dir_all(&base);
}

// ----- C5: generation (step 6) ---------------------------------------------------------

/// The generation example, its tiny constants, and a prompt longer than the
/// window `T = 8`, so that a window one token behind still lies in it.
const SERVE: &str = "examples/spec/minigpt/serve_minigpt.psk";
const TINY: [&str; 8] = ["--const", "V=64", "--const", "D=16", "--const", "H=2", "--const", "L=2"];
const PROMPT: &str = "5 1 4 1 5 9 2 6 5 3 5 8";

/// Temperatures (0 greedy) and seeds, and the tokens each generates.
const SETTINGS: [(&str, u64); 5] = [("0", 0), ("0.8", 0), ("0.8", 7), ("0.3", 1), ("1.5", 2)];
const TOKENS: &str = "16";

/// `presk export --target c --serve` of the example into `out`, at `T = 8`,
/// built by its `Makefile` (`model` and `generate`) without a warning.
fn export_serve(realize: &str, weights: Option<&Path>, extra: &[&str], out: &Path) {
    let mut all: Vec<String> = ["export", SERVE, "--target", "c", "--serve", "--dim", "T=8", "--realize", realize, "-o"].iter().map(|s| s.to_string()).collect();
    all.push(out.display().to_string());
    all.extend(TINY.iter().map(|s| s.to_string()));
    if let Some(w) = weights {
        all.push("--weights".into());
        all.push(w.display().to_string());
    }
    all.extend(extra.iter().map(|s| s.to_string()));
    let refs: Vec<&str> = all.iter().map(|s| s.as_str()).collect();
    let r = presk(&refs);
    assert!(r.status.success(), "presk export --serve ({realize}): {}", stderr(&r));
    build_generate(out);
    if std::env::var("PRESK_C3").is_ok_and(|v| v == "1") {
        c3(out).unwrap_or_else(|e| panic!("{}: {e}", out.display()));
    }
}

fn build_generate(dir: &Path) {
    let make = Command::new("make").args(["-s", "-B", "-C"]).arg(dir).args(openmp_args()).output().unwrap();
    let err = String::from_utf8_lossy(&make.stderr);
    assert!(make.status.success() && !err.contains("warning"), "make in {}: {err}", dir.display());
}

/// `presk serve --backend native --json`, as a document, without its times.
fn serve_json(realize: &str, weights: &Path, temperature: &str, seed: u64) -> String {
    let seed = seed.to_string();
    let w = weights.display().to_string();
    let mut all: Vec<&str> = vec!["serve", SERVE];
    all.extend(TINY);
    all.extend(["--weights", &w, "--prompt", PROMPT, "--tokens", TOKENS, "--temperature", temperature, "--seed", &seed, "--backend", "native", "--realize", realize, "--dim", "T=8", "--json"]);
    let r = presk(&all);
    assert!(r.status.success(), "presk serve: {}", stderr(&r));
    untimed(&String::from_utf8(r.stdout).unwrap())
}

/// The exported program's `generate --json`, as a document.
fn generate_json(dir: &Path, weights: &Path, temperature: &str, seed: u64) -> String {
    run_generate(&dir.join("generate"), weights, temperature, seed)
}

fn run_generate(program: &Path, weights: &Path, temperature: &str, seed: u64) -> String {
    let r = Command::new(program).current_dir(root()).args(["--weights", &weights.display().to_string(), "--prompt", PROMPT, "--tokens", TOKENS, "--temperature", temperature, "--seed", &seed.to_string(), "--json"]).output().unwrap();
    assert!(r.status.success(), "{}: {}", program.display(), String::from_utf8_lossy(&r.stderr));
    String::from_utf8(r.stdout).unwrap()
}

/// `presk serve --json`'s document without its times and counts of
/// compiling (plan 0.17.2 step 4, D200), which `generate.c` does not print.
fn untimed(json: &str) -> String {
    let mut v: serde_json::Value = serde_json::from_str(json).unwrap_or_else(|e| panic!("{e}: {json}"));
    for k in ["compile_s", "compute_s", "compilations", "compiled_kernels"] {
        assert!(v.as_object_mut().unwrap().remove(k).is_some(), "no `{k}` in {json}");
    }
    serde_json::to_string_pretty(&v).unwrap() + "\n"
}

/// The tokens of a `--json` document.
fn generated(json: &str) -> Vec<u64> {
    let v: serde_json::Value = serde_json::from_str(json).unwrap_or_else(|e| panic!("{e}: {json}"));
    v["generated"].as_array().unwrap().iter().map(|t| t.as_u64().unwrap()).collect()
}

/// C5 on one program: every setting, `generate`'s document `presk serve`'s
/// byte for byte. The documents, in the order of [`SETTINGS`].
fn c5(what: &str, dir: &Path, realize: &str, weights: &Path) -> Vec<String> {
    let mut docs = Vec::new();
    let clang = dir.join("generate-clang").exists();
    for (t, seed) in SETTINGS {
        let (n, c) = (serve_json(realize, weights, t, seed), generate_json(dir, weights, t, seed));
        assert_eq!(c, n, "{what}, temperature {t}, seed {seed}: generate's tokens are not presk serve's");
        if clang {
            assert_eq!(run_generate(&dir.join("generate-clang"), weights, t, seed), n, "{what}, temperature {t}, seed {seed}: Clang's generate");
        }
        docs.push(c);
    }
    eprintln!("C5 holds: {what}, {} settings, e.g. greedy {:?}", SETTINGS.len(), generated(&docs[0]));
    docs
}

/// Weights with their zeros drawn, from the synthesized ones a first export
/// writes: the example's head is `init = zeros`, and on synthesized
/// parameters its logits are zero, every token a uniform draw.
fn drawn_weights(base: &Path) -> PathBuf {
    let first = base.join("synthesized");
    export_serve("f64", None, &[], &first);
    let drawn = base.join("drawn.psk.d");
    draw_zeros(&first.join("conformance/weights.psk.d"), &drawn);
    drawn
}

/// Statement C5 in `make test`, on the example's parameters with their zeros
/// drawn: in `f64`, `f32`, `bf16`, binary16 and `e8m15`, structured and
/// straight-line, greedy and sampled, every program's `generate` gives
/// `presk serve`'s document.
/// And each of three mutations of the loop changes the tokens.
#[test]
fn generate_gives_presk_serves_tokens() {
    let t0 = Instant::now();
    let base = scratch("serve");
    std::fs::create_dir_all(&base).unwrap();
    let drawn = drawn_weights(&base);
    let jobs: Vec<Box<dyn FnOnce() -> Vec<String> + Send>> = TYPES
        .into_iter()
        .flat_map(|r| [(r, false), (r, true)])
        .map(|(realize, flat)| {
            let (base, drawn) = (base.clone(), drawn.clone());
            Box::new(move || {
                let dir = base.join(format!("{realize}{}", if flat { "-flat" } else { "" }));
                let extra: &[&str] = if flat { &["--straight-line"] } else { &[] };
                export_serve(realize, Some(&drawn), extra, &dir);
                // C1 on one call too, the conformance script's.
                let check = check_sh(&dir);
                assert!(String::from_utf8_lossy(&check.stdout).contains("C1 holds"), "{realize}: {}", String::from_utf8_lossy(&check.stderr));
                c5(&format!("{realize}{}, zeros drawn", if flat { ", straight-line" } else { "" }), &dir, realize, &drawn)
            }) as Box<dyn FnOnce() -> Vec<String> + Send>
        })
        .collect();
    let docs = parallel(jobs);
    // The settings generate different tokens: the check sees the
    // temperature and the seed.
    let f64_docs = &docs[0];
    let tokens: Vec<Vec<u64>> = f64_docs.iter().map(|d| generated(d)).collect();
    for i in 0..tokens.len() {
        for j in 0..i {
            assert_ne!(tokens[i], tokens[j], "settings {:?} and {:?} generate the same tokens", SETTINGS[i], SETTINGS[j]);
        }
    }
    // Mutations of generate.c, on the f64 program: each changes the tokens
    // of the settings it concerns, and a draw leaves the greedy tokens.
    let mutations: [(&str, &str, &str, bool); 3] = [
        ("each token given the key of the token before", "presk_key_child(&serve_key, step + 1, ", "presk_key_child(&serve_key, step, ", false),
        ("every token given the first one's key", "presk_key_child(&serve_key, step + 1, ", "presk_key_child(&serve_key, 1, ", false),
        ("the window one token behind", "toks[len - WINDOW + i]", "toks[len - WINDOW - 1 + i]", true),
    ];
    for (k, (what, from, to, greedy_too)) in mutations.iter().enumerate() {
        let dir = base.join(format!("mutation-{k}"));
        let src = base.join("f64");
        let copied = Command::new("cp").arg("-r").arg(&src).arg(&dir).status().unwrap();
        assert!(copied.success());
        let path = dir.join("generate.c");
        let text = std::fs::read_to_string(&path).unwrap();
        assert_eq!(text.matches(from).count(), 1, "{what}: `{from}` is not once in generate.c");
        std::fs::write(&path, text.replace(from, to)).unwrap();
        build_generate(&dir);
        for (i, (t, seed)) in SETTINGS.iter().enumerate() {
            let got = generated(&generate_json(&dir, &drawn, t, *seed));
            let greedy = *t == "0";
            if greedy && !greedy_too {
                assert_eq!(got, tokens[i], "{what}: the greedy tokens moved");
            } else {
                assert_ne!(got, tokens[i], "{what}: temperature {t}, seed {seed}, the tokens did not move");
            }
        }
        eprintln!("mutation caught: {what}");
    }
    eprintln!("C5: {} programs, {} documents, 3 mutations in {:.1} s", docs.len(), docs.iter().map(|d| d.len()).sum::<usize>(), t0.elapsed().as_secs_f64());
    let _ = std::fs::remove_dir_all(&base);
}

/// Statement C5 on the tiny MiniGPT's trained checkpoint (`make
/// train-examples`), in the three types, through both hosts; and C1 on
/// `next_token` with it, at the test set's `B = 2`, `T = 8`. The trained
/// logits are nearly flat (about 10⁻⁴), so the tokens hardly depend on the
/// temperature, but the draws are the keys'. `make c-conformance`.
#[test]
#[ignore]
fn the_trained_minigpt_generates_presk_serves_tokens() {
    let t0 = Instant::now();
    let ckpt = root().join("out/ckpt/final.psk.d");
    assert!(ckpt.exists(), "{}: absent (make train-examples writes it)", ckpt.display());
    let base = scratch("serve-trained");
    std::fs::create_dir_all(&base).unwrap();
    let mut jobs: Vec<Box<dyn FnOnce() -> Vec<Checked> + Send>> = Vec::new();
    for realize in TYPES {
        for flat in [false, true] {
            let (base, ckpt) = (base.clone(), ckpt.clone());
            jobs.push(Box::new(move || {
                let dir = base.join(format!("{realize}{}", if flat { "-flat" } else { "" }));
                let extra: &[&str] = if flat { &["--straight-line"] } else { &[] };
                export_serve(realize, Some(&ckpt), extra, &dir);
                c5(&format!("{realize}{}, trained", if flat { ", straight-line" } else { "" }), &dir, realize, &ckpt);
                Vec::new()
            }));
        }
        let (base, ckpt) = (base.clone(), ckpt.clone());
        jobs.push(Box::new(move || {
            let args: Vec<String> = TINY.iter().chain(&["--dim", "B=2", "--dim", "T=8"]).map(|s| s.to_string()).collect();
            vec![export_and_check(&format!("next_token {realize}, trained"), SERVE, "next_token", &args, &realized(realize), &["--weights", ckpt.to_str().unwrap()], &base.join(format!("next-token-{realize}")))]
        }));
    }
    let rows: Vec<Checked> = parallel(jobs).into_iter().flatten().collect();
    report(&rows);
    assert_c1_c2(&rows);
    eprintln!("C5 and C1 on the trained checkpoint in {:.1} s", t0.elapsed().as_secs_f64());
    let _ = std::fs::remove_dir_all(&base);
}

// ----- integer weights (step 7) ---------------------------------------------------------

/// MiniGPT's constants of the test set.
const MINI: [&str; 12] = ["--const", "V=64", "--const", "D=16", "--const", "H=2", "--const", "L=2", "--dim", "B=2", "--dim", "T=8"];

/// The parameters of MiniGPT (and of `serve_minigpt.psk`) a realization
/// quantizes as integer weights: the head, the embeddings, and every
/// matrix of the blocks, each over the axis it is contracted over (the
/// embeddings over their rows, the one a one-hot contraction reduces).
const MINI_MATRICES: [(&str, i64); 9] = [("head", 0), ("emb.tok", 0), ("emb.pos", 0), ("blocks.attn.wq.w", -2), ("blocks.attn.wk.w", -2), ("blocks.attn.wv.w", -2), ("blocks.attn.wo.w", -2), ("blocks.mlp.l1.w", -2), ("blocks.mlp.l2.w", -2)];

/// Its biases and its norms' parameters: a bias's `add` loads integers, a
/// norm's fusion group reads their values.
const MINI_BIASES: [(&str, i64); 11] = [("blocks.attn.wq.b", -1), ("blocks.attn.wk.b", -1), ("blocks.attn.wv.b", -1), ("blocks.attn.wo.b", -1), ("blocks.mlp.l1.b", -1), ("blocks.mlp.l2.b", -1), ("blocks.ln1.γ", -1), ("blocks.ln1.β", -1), ("blocks.ln2.γ", -1), ("blocks.ln2.β", -1), ("lnf.γ", -1)];

/// The same of `examples/tests/plan/minigpt_grad.psk`, whose model names its
/// embeddings `tok` and `pos`.
const GRAD_MATRICES: [(&str, i64); 9] = [("head", 0), ("tok", 0), ("pos", 0), ("blocks.attn.wq.w", -2), ("blocks.attn.wk.w", -2), ("blocks.attn.wv.w", -2), ("blocks.attn.wo.w", -2), ("blocks.mlp.l1.w", -2), ("blocks.mlp.l2.w", -2)];

/// The course GPT's matrices, embeddings and head.
const GPT_MATRICES: [(&str, i64); 9] = [("tok", 0), ("pos", 0), ("head", 0), ("blocks.attn.wq.w", -2), ("blocks.attn.wk.w", -2), ("blocks.attn.wv.w", -2), ("blocks.attn.wo.w", -2), ("blocks.ff.up.w", -2), ("blocks.ff.down.w", -2)];

/// A realization of `default` quantizing `params` to `bits` with `scheme`,
/// written as `file` in `dir`: `--realize @…`.
fn quantizing(dir: &Path, file: &str, default: &str, bits: u8, scheme: &str, params: &[(&str, i64)]) -> String {
    let quant: serde_json::Map<String, serde_json::Value> = params.iter().map(|(p, over)| (p.to_string(), serde_json::json!({ "bits": bits, "over": over, "scheme": scheme }))).collect();
    let r = serde_json::json!({ "default": default, "order": { "kind": "sequential" }, "quant": quant });
    std::fs::create_dir_all(dir).unwrap();
    let path = dir.join(file);
    std::fs::write(&path, serde_json::to_string_pretty(&r).unwrap()).unwrap();
    format!("@{}", path.display())
}

/// Whether an exported program reads integer weights: a leaf of `presk_q8`
/// or `presk_q4` in its `_in` struct.
fn quantized_leaves(dir: &Path) -> usize {
    let h = std::fs::read_to_string(dir.join("model.h")).unwrap();
    h.lines().filter(|l| l.trim_start().starts_with("presk_q8 ") || l.trim_start().starts_with("presk_q4 ")).count()
}

/// C1 and C2 on integer weights (step 7): `odd.psk` in both widths and both
/// schemes; MiniGPT's forward pass and `next_token` with its matrices
/// quantized; its gradient (`loss_grad`, whose scan and backward fold slice
/// the integers) and an optimizer step (`adamw.step`, whose fusion groups
/// read their values); at `D = 9`, `H = 3`, where the host copies a layer's
/// odd `int4` matrices to `f64`; with its biases and norms quantized; under
/// a plan stating splits; in the three types, on synthesized parameters and
/// with their zeros drawn, through both hosts.
#[test]
fn integer_weights_compute_the_native_backends_bits() {
    let t0 = Instant::now();
    let base = scratch("quant");
    let r = base.join("realizations");
    let mut jobs: Vec<Box<dyn FnOnce() -> Vec<Checked> + Send>> = Vec::new();
    let mini = |extra: &[&str]| -> Vec<String> { MINI.iter().chain(extra).map(|s| s.to_string()).collect() };
    // odd.psk: rows of 13, so every other int4 row starts mid-byte.
    for (bits, scheme) in [(8u8, "absmax"), (8, "pow2"), (4, "absmax"), (4, "pow2")] {
        for d in ["f64", "f32", "bf16"] {
            let realize = quantizing(&r, &format!("odd-{bits}-{scheme}-{d}.json"), d, bits, scheme, &[("w", 0)]);
            let dir = base.join(format!("odd-{bits}-{scheme}-{d}"));
            let what = format!("L.apply int{bits}/{scheme} {d}");
            jobs.push(Box::new(move || vec![export_and_check(&what, "examples/tests/quant/odd.psk", "L.apply", &["--dim".into(), "B=3".into()], &realized(&realize), &[], &dir)]));
        }
    }
    // MiniGPT: its forward pass and a sampled step, both widths.
    for (bits, scheme) in [(8u8, "absmax"), (4, "pow2")] {
        for d in ["f64", "f32", "bf16"] {
            let realize = quantizing(&r, &format!("mini-{bits}-{d}.json"), d, bits, scheme, &MINI_MATRICES);
            let (dir, args) = (base.join(format!("mini-{bits}-{d}")), mini(&[]));
            let case = Case { file: "examples/spec/minigpt/minigpt.psk".into(), entry: "MiniGPT.apply".into(), args };
            let what = format!("MiniGPT.apply int{bits}/{scheme} {d}");
            let under = realized(&realize);
            jobs.push(Box::new(move || both_weights(&what, &case, &Under { band: d.into(), ..under }, &[], &dir)));
        }
    }
    for (bits, scheme, d) in [(8u8, "absmax", "f32"), (4, "pow2", "bf16")] {
        let realize = quantizing(&r, &format!("next-{bits}-{d}.json"), d, bits, scheme, &MINI_MATRICES);
        let case = Case { file: SERVE.into(), entry: "next_token".into(), args: mini(&[]) };
        let (dir, what, under) = (base.join(format!("next-{bits}-{d}")), format!("next_token int{bits}/{scheme} {d}"), realized(&realize));
        jobs.push(Box::new(move || both_weights(&what, &case, &Under { band: d.into(), ..under }, &[], &dir)));
    }
    // A gradient and an optimizer step on integer weights.
    for (file, entry, params) in [("examples/tests/plan/minigpt_grad.psk", "loss_grad", &GRAD_MATRICES), ("examples/spec/minigpt/train_minigpt.psk", "adamw.step", &MINI_MATRICES)] {
        let realize = quantizing(&r, &format!("{entry}-8-f32.json"), "f32", 8, "absmax", params);
        let case = Case { file: file.into(), entry: entry.into(), args: mini(&[]) };
        let (dir, what, under) = (base.join(entry.replace('.', "_")), format!("{entry} int8/absmax f32"), realized(&realize));
        jobs.push(Box::new(move || both_weights(&what, &case, &Under { band: "f32".into(), ..under }, &[], &dir)));
    }
    // D = 9, H = 3: attention's matrices are 81 per layer, odd, so their
    // int4 slices are copies in f64; the MLP's, 324, stay integers.
    for d in ["f32", "bf16"] {
        let realize = quantizing(&r, &format!("odd-layers-{d}.json"), d, 4, "absmax", &MINI_MATRICES);
        let args: Vec<String> = ["--const", "V=64", "--const", "D=9", "--const", "H=3", "--const", "L=2", "--dim", "B=2", "--dim", "T=8"].iter().map(|s| s.to_string()).collect();
        let case = Case { file: "examples/spec/minigpt/minigpt.psk".into(), entry: "MiniGPT.apply".into(), args };
        let (dir, what, under) = (base.join(format!("odd-layers-{d}")), format!("MiniGPT.apply D=9 H=3 int4 {d}"), realized(&realize));
        jobs.push(Box::new(move || both_weights(&what, &case, &Under { band: d.into(), ..under }, &[], &dir)));
    }
    // The biases and the norms' parameters.
    for d in ["f32", "bf16"] {
        let realize = quantizing(&r, &format!("biases-{d}.json"), d, 8, "absmax", &MINI_BIASES);
        let case = Case { file: "examples/spec/minigpt/minigpt.psk".into(), entry: "MiniGPT.apply".into(), args: mini(&[]) };
        let (dir, what, under) = (base.join(format!("biases-{d}")), format!("MiniGPT.apply biases and norms int8 {d}"), realized(&realize));
        jobs.push(Box::new(move || both_weights(&what, &case, &Under { band: d.into(), ..under }, &[], &dir)));
    }
    // Under a plan stating splits at three depths, its realization
    // quantizing the matrices.
    {
        let mut plan: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(root().join("examples/tests/export_c/minigpt-splits.json")).unwrap()).unwrap();
        let q = quantizing(&r, "splits-quant.json", "f32", 8, "absmax", &MINI_MATRICES);
        let quant: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(q.trim_start_matches('@')).unwrap()).unwrap();
        plan["realization"]["quant"] = quant["quant"].clone();
        let path = r.join("splits-plan.json");
        std::fs::write(&path, serde_json::to_string_pretty(&plan).unwrap()).unwrap();
        let case = Case { file: "examples/spec/minigpt/minigpt.psk".into(), entry: "MiniGPT.apply".into(), args: mini(&[]) };
        let dir = base.join("splits");
        jobs.push(Box::new(move || both_weights("MiniGPT.apply int8 f32, splits stated", &case, &planned(&path, "f32"), &["--threads", "4"], &dir)));
    }
    let rows: Vec<Checked> = parallel(jobs).into_iter().flatten().collect();
    report(&rows);
    eprintln!("{} programs in {:.1} s", rows.len(), t0.elapsed().as_secs_f64());
    assert_c1_c2(&rows);
    for r in rows.iter().filter(|r| r.what.contains("drawn") || r.what.starts_with("L.apply")) {
        assert!(r.nonzero > 0, "{}: every output is zero", r.what);
    }
    // Each program reads integers; the odd layers' copies are in its host.
    for dir in std::fs::read_dir(&base).unwrap().flatten().map(|e| e.path()).filter(|p| p.join("model.h").exists()) {
        assert!(quantized_leaves(&dir) > 0, "{}: no leaf of integer weights", dir.display());
    }
    let model = std::fs::read_to_string(base.join("odd-layers-f32/model.c")).unwrap();
    assert!(model.contains("presk_dequantize(") && model.contains("PRESK_F64"), "D = 9: no slice copied to f64");
    assert!(base.join("splits").join("Makefile").exists() && divided(&base.join("splits")), "the plan divides no launch");
    let _ = std::fs::remove_dir_all(&base);
}

/// A copy of MiniGPT's checkpoint whose head (its first leaf, `ℝ[16, 64]`,
/// quantized over its rows) has in each column one weight exactly
/// `3.5·s`, `s` the column's scale in `int8` `absmax`, `f32(m/127)`: a tie
/// of `w / s`, which presk-rt rounds to even, and which `w / (m/127)`, the
/// scale not rounded to `f32`, moves off the half to one side or the other.
fn tie_head(from: &Path, to: &Path) {
    let bytes = std::fs::read(from).unwrap();
    let ty_len = u32::from_le_bytes(bytes[6..10].try_into().unwrap()) as usize;
    let data = 10 + ty_len + 8;
    let (rows, cols) = (16, 64);
    let mut w: Vec<f64> = bytes[data..data + 8 * rows * cols].chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect();
    for c in 0..cols {
        let m = (0..rows).map(|r| w[r * cols + c].abs()).fold(0.0, f64::max);
        let s = (m / 127.0) as f32 as f64;
        let r = (0..rows).find(|r| w[r * cols + c].abs() < m).unwrap();
        w[r * cols + c] = 3.5 * s;
    }
    let mut out = bytes.clone();
    for (i, x) in w.iter().enumerate() {
        out[data + 8 * i..data + 8 * (i + 1)].copy_from_slice(&x.to_le_bytes());
    }
    std::fs::write(to, out).unwrap();
}

/// The check checked (step 7): three mutations of an exported program on
/// integer weights, each of which must change its outputs, which C1
/// compares. On MiniGPT's forward pass with its zeros drawn, in `f32`:
/// - a scale one channel off (after quantizing, the head's first channel
///   takes its neighbour's scale), in `int8`;
/// - the two nibbles of a byte swapped (`presk_int4` reads the other), in
///   `int4`;
/// - the scale kept in `f64` when quantizing (`w / (m/qmax)` rounded, where
///   presk-rt divides by the scale rounded to `f32`), in `int8` `absmax`.
///   Drawn weights reach a tie of `w / s` too rarely for it to move an
///   integer, so the head is given one in each column ([`tie_head`]).
#[test]
fn a_program_on_integer_weights_that_departs_from_presk_rt_fails_c1() {
    let base = scratch("quant-mutations");
    let r = base.join("realizations");
    // (what, bits, file, text, what it becomes): each once in the file.
    let mutations: [(&'static str, u8, &'static str, &'static str, &'static str); 3] = [
        ("a scale one channel off", 8, "main.c", "        in.theta_head = (presk_q8){q, s};\n", "        s[0] = s[1];\n        in.theta_head = (presk_q8){q, s};\n"),
        ("the two nibbles of a byte swapped", 4, "presk_rt.h", "unsigned n = e % 2 ? b >> 4 : b & 0x0fu;", "unsigned n = e % 2 ? b & 0x0fu : b >> 4;"),
        ("the scale kept in f64 when quantizing", 8, "presk_rt.c", "const double sc = s[c];", "const double sc = m == 0.0 || scheme == PRESK_POW2 ? s[c] : m / qmax;"),
    ];
    let jobs: Vec<Box<dyn FnOnce() -> &'static str + Send>> = mutations
        .into_iter()
        .map(|(what, bits, file, from, to)| {
            let realize = quantizing(&r, &format!("int{bits}.json"), "f32", bits, "absmax", &MINI_MATRICES);
            let dir = base.join(format!("int{bits}-{}", what.replace(' ', "-")));
            Box::new(move || {
                // The program on the parameters' zeros drawn (or tied, for
                // the scale's rounding), checked as it is exported.
                let args: Vec<String> = MINI.iter().map(|s| s.to_string()).collect();
                let file_psk = "examples/spec/minigpt/minigpt.psk";
                let (ok, log) = export_one(what, file_psk, "MiniGPT.apply", &args, &realized(&realize), &[], &dir);
                assert!(ok, "{what}: {log}");
                let weights = dir.with_extension("weights.psk.d");
                draw_zeros(&dir.join("conformance/weights.psk.d"), &weights);
                if file == "presk_rt.c" {
                    tie_head(&weights.clone(), &weights);
                }
                let d = dir.with_extension("mutated");
                let (ok, log) = export_one(what, file_psk, "MiniGPT.apply", &args, &realized(&realize), &["--weights", weights.to_str().unwrap()], &d);
                assert!(ok, "{what}: C1 fails before the mutation: {log}");
                let path = d.join(file);
                let text = std::fs::read_to_string(&path).unwrap();
                assert_eq!(text.matches(from).count(), 1, "{what}: `{from}` is not once in {file}");
                std::fs::write(&path, text.replace(from, to)).unwrap();
                // The program rebuilt from the mutated source: written within
                // the second of the build, the source is not newer than
                // `model` to a make that compares whole seconds, and on the
                // Mac the three mutations went unseen (D213).
                std::fs::remove_file(d.join("model")).unwrap();
                let check = check_sh(&d);
                let err = String::from_utf8_lossy(&check.stderr);
                assert!(!check.status.success() && err.contains("C1 fails"), "{what}: the outputs did not change:\n{}{err}", String::from_utf8_lossy(&check.stdout));
                what
            }) as Box<dyn FnOnce() -> &'static str + Send>
        })
        .collect();
    for what in parallel(jobs) {
        eprintln!("mutation caught: {what}");
    }
    let _ = std::fs::remove_dir_all(&base);
}

/// Statement C5 on integer weights (step 7): `presk export --serve` under a
/// realization quantizing the matrices, `generate` quantizing them as it
/// reads them, as `presk serve` does; greedy and sampled, with the zeros
/// drawn, both hosts in `int8` `f32`, the structured one in `int4` `bf16`.
#[test]
fn generate_on_integer_weights_gives_presk_serves_tokens() {
    let t0 = Instant::now();
    let base = scratch("serve-quant");
    std::fs::create_dir_all(&base).unwrap();
    let drawn = drawn_weights(&base);
    let r = base.join("realizations");
    let jobs: Vec<Box<dyn FnOnce() -> Vec<String> + Send>> = [(8u8, "absmax", "f32", false), (8, "absmax", "f32", true), (4, "pow2", "bf16", false)]
        .into_iter()
        .map(|(bits, scheme, d, flat)| {
            let (base, drawn) = (base.clone(), drawn.clone());
            let realize = quantizing(&r, &format!("int{bits}-{d}.json"), d, bits, scheme, &MINI_MATRICES);
            Box::new(move || {
                let dir = base.join(format!("int{bits}-{d}{}", if flat { "-flat" } else { "" }));
                let extra: &[&str] = if flat { &["--straight-line"] } else { &[] };
                export_serve(&realize, Some(&drawn), extra, &dir);
                assert!(quantized_leaves(&dir) == MINI_MATRICES.len(), "{}: not every matrix is integers", dir.display());
                c5(&format!("int{bits}/{scheme} {d}{}, zeros drawn", if flat { ", straight-line" } else { "" }), &dir, &realize, &drawn)
            }) as Box<dyn FnOnce() -> Vec<String> + Send>
        })
        .collect();
    let docs = parallel(jobs);
    eprintln!("C5 on integer weights: {} programs, {} documents in {:.1} s", docs.len(), docs.iter().map(|d| d.len()).sum::<usize>(), t0.elapsed().as_secs_f64());
    let _ = std::fs::remove_dir_all(&base);
}

/// Integer weights on trained checkpoints (step 7), `make c-conformance`:
/// the tiny MiniGPT's (`make train-examples`) in `int8` and `int4`, its
/// forward pass, `next_token` and C5; the course GPT's at the dimensions it
/// was trained at, `T = 256`, in `int8`, without the exact reference; and
/// MiniGPT's forward pass under the plan `presk plan` gives for its
/// quantized realization with the frozen profile.
#[test]
#[ignore]
fn trained_models_on_integer_weights_compute_the_native_backends_bits() {
    let t0 = Instant::now();
    let tiny = root().join("out/ckpt/final.psk.d");
    let course = root().join("out/course_probe_f32/final.psk.d");
    assert!(tiny.exists(), "{}: absent (make train-examples writes it)", tiny.display());
    assert!(course.exists(), "{}: absent (make corpus-gpt writes it)", course.display());
    let base = scratch("quant-trained");
    let r = base.join("realizations");
    let mut jobs: Vec<Box<dyn FnOnce() -> Vec<Checked> + Send>> = Vec::new();
    let mini: Vec<String> = MINI.iter().map(|s| s.to_string()).collect();
    for (bits, scheme, d) in [(8u8, "absmax", "f64"), (8, "absmax", "f32"), (4, "pow2", "f32"), (8, "absmax", "bf16")] {
        let realize = quantizing(&r, &format!("mini-{bits}-{d}.json"), d, bits, scheme, &MINI_MATRICES);
        for (file, entry) in [("examples/spec/minigpt/minigpt.psk", "MiniGPT.apply"), (SERVE, "next_token")] {
            let (base, tiny, mini, realize) = (base.clone(), tiny.clone(), mini.clone(), realize.clone());
            jobs.push(Box::new(move || {
                let dir = base.join(format!("{}-{bits}-{d}", entry.replace('.', "_")));
                vec![export_and_check(&format!("{entry} int{bits}/{scheme} {d}, trained"), file, entry, &mini, &Under { band: d.into(), ..realized(&realize) }, &["--weights", tiny.to_str().unwrap()], &dir)]
            }));
        }
        let (base, tiny, realize) = (base.clone(), tiny.clone(), realize.clone());
        jobs.push(Box::new(move || {
            let dir = base.join(format!("serve-{bits}-{d}"));
            export_serve(&realize, Some(&tiny), &[], &dir);
            c5(&format!("int{bits}/{scheme} {d}, trained"), &dir, &realize, &tiny);
            Vec::new()
        }));
    }
    for d in ["f32", "bf16"] {
        let realize = quantizing(&r, &format!("gpt-8-{d}.json"), d, 8, "absmax", &GPT_MATRICES);
        let (base, course) = (base.clone(), course.clone());
        jobs.push(Box::new(move || {
            let full: Vec<String> = ["--dim", "B=1", "--dim", "T=256"].iter().map(|s| s.to_string()).collect();
            vec![export_and_check(&format!("GPT.apply int8 {d}, B=1 T=256, trained"), "examples/corpus/nlp/05_gpt.psk", "GPT.apply", &full, &Under { band: d.into(), ..realized(&realize) }, &["--weights", course.to_str().unwrap(), "--no-exact"], &base.join(format!("gpt-8-{d}")))]
        }));
    }
    for d in ["f64", "f32"] {
        let realize = quantizing(&r, &format!("mini-plan-{d}.json"), d, 8, "absmax", &MINI_MATRICES);
        let (base, tiny, mini) = (base.clone(), tiny.clone(), mini.clone());
        jobs.push(Box::new(move || {
            let dir = base.join(format!("planned-{d}"));
            let plan = dir.with_extension("plan.json");
            plan_of("examples/spec/minigpt/minigpt.psk", "MiniGPT.apply", &mini, &realize, &plan);
            let json: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&plan).unwrap()).unwrap();
            assert!(json["realization"]["quant"].as_object().is_some_and(|q| q.len() == MINI_MATRICES.len()), "presk plan dropped the quant map");
            vec![export_and_check(&format!("MiniGPT.apply int8 {d}, trained, planned"), "examples/spec/minigpt/minigpt.psk", "MiniGPT.apply", &mini, &planned(&plan, d), &["--weights", tiny.to_str().unwrap()], &dir)]
        }));
    }
    let rows: Vec<Checked> = parallel(jobs).into_iter().flatten().collect();
    report(&rows);
    eprintln!("{} programs on integer weights, trained, in {:.1} s", rows.len(), t0.elapsed().as_secs_f64());
    assert_c1_c2(&rows);
    let _ = std::fs::remove_dir_all(&base);
}

/// The parameter paths of an entry, as `presk quantize --list` prints them.
fn param_paths(file: &str, entry: &str, args: &[String]) -> Vec<String> {
    let mut all: Vec<&str> = vec!["quantize", file, "--entry", entry, "--list"];
    all.extend(args.iter().map(|s| s.as_str()));
    let r = presk(&all);
    assert!(r.status.success(), "presk quantize --list: {}", stderr(&r));
    String::from_utf8(r.stdout).unwrap().lines().filter(|l| l.starts_with("  ")).filter_map(|l| l.split_whitespace().next().map(String::from)).collect()
}

/// A realization of `default` storing `params` in `own` at rest (plan
/// 0.12.0, D121), written as `file` in `dir`: `--realize @…`.
fn typing(dir: &Path, file: &str, default: &str, own: &str, params: &[String]) -> String {
    let typed: serde_json::Map<String, serde_json::Value> = params.iter().map(|p| (p.clone(), serde_json::json!(own))).collect();
    let r = serde_json::json!({ "default": default, "order": { "kind": "sequential" }, "params": typed });
    std::fs::create_dir_all(dir).unwrap();
    let path = dir.join(file);
    std::fs::write(&path, serde_json::to_string_pretty(&r).unwrap()).unwrap();
    format!("@{}", path.display())
}

/// C1 and C2 under parameters stored in their own types (plan 0.12.0 steps
/// 2 and 3, statement V2): every entry of the test set that takes a
/// parameter tree, every parameter in `f32` under an `f64` default and in
/// `bf16` under an `f32` one, the weights stored so in the program's arena
/// and widened by the kernels' loads; MiniGPT with its matrices in `bf16`
/// and its biases quantized to `int8` under `f32`, both maps at once; on
/// synthesized parameters and with their zeros drawn.
#[test]
fn typed_parameters_compute_the_native_backends_bits() {
    let t0 = Instant::now();
    let base = scratch("typed");
    let r = base.join("realizations");
    let mut jobs: Vec<Box<dyn FnOnce() -> Vec<Checked> + Send>> = Vec::new();
    for case in test_set() {
        let paths = param_paths(&case.file, &case.entry, &case.args);
        if paths.is_empty() {
            continue;
        }
        // The file's stem too: two programs of the set have an entry `loss`.
        let stem = Path::new(&case.file).file_stem().unwrap().to_string_lossy().to_string();
        let name = format!("{stem}-{}", case.entry).replace(|c: char| !c.is_ascii_alphanumeric() && c != '-', "_");
        for (default, own) in [("f64", "f32"), ("f32", "bf16")] {
            let realize = typing(&r, &format!("{name}-{default}-{own}.json"), default, own, &paths);
            let dir = base.join(format!("{name}-{default}-{own}"));
            let case = Case { file: case.file.clone(), entry: case.entry.clone(), args: case.args.clone() };
            jobs.push(Box::new(move || both_weights(&format!("{} params {own} under {default}", case.entry), &case, &Under { band: default.into(), ..realized(&realize) }, &[], &dir)));
        }
    }
    // Both maps at once: matrices typed, biases quantized.
    let mixed = {
        let matrices: Vec<String> = MINI_MATRICES.iter().map(|(p, _)| p.to_string()).collect();
        let typed: serde_json::Map<String, serde_json::Value> = matrices.iter().map(|p| (p.clone(), serde_json::json!("bf16"))).collect();
        let quant: serde_json::Map<String, serde_json::Value> = MINI_BIASES[..6].iter().map(|(p, over)| (p.to_string(), serde_json::json!({ "bits": 8, "over": over }))).collect();
        let path = r.join("mini-both.json");
        std::fs::create_dir_all(&r).unwrap();
        std::fs::write(&path, serde_json::to_string_pretty(&serde_json::json!({ "default": "f32", "order": { "kind": "sequential" }, "params": typed, "quant": quant })).unwrap()).unwrap();
        format!("@{}", path.display())
    };
    let mini: Vec<String> = MINI.iter().map(|s| s.to_string()).collect();
    for (file, entry) in [("examples/spec/minigpt/minigpt.psk", "MiniGPT.apply"), (SERVE, "next_token")] {
        let (base, mini, realize) = (base.clone(), mini.clone(), mixed.clone());
        let case = Case { file: file.into(), entry: entry.into(), args: mini };
        jobs.push(Box::new(move || both_weights(&format!("{entry} params bf16 and int8 biases under f32"), &case, &Under { band: "f32".into(), ..realized(&realize) }, &[], &base.join(format!("{}-both", entry.replace('.', "_"))))));
    }
    let rows: Vec<Checked> = parallel(jobs).into_iter().flatten().collect();
    report(&rows);
    eprintln!("{} programs on typed parameters in {:.1} s", rows.len(), t0.elapsed().as_secs_f64());
    assert!(rows.len() >= 40, "{}", rows.len());
    assert_c1_c2(&rows);
    let _ = std::fs::remove_dir_all(&base);
}

/// C5 under parameters stored in their own types: MiniGPT's `generate`,
/// its every parameter in `bf16` under `f32` and in `f32` under `f64`,
/// gives `presk serve`'s tokens, greedy and sampled, with the zeros drawn,
/// through both hosts.
#[test]
fn generate_on_typed_parameters_gives_presk_serves_tokens() {
    let t0 = Instant::now();
    let base = scratch("serve-typed");
    std::fs::create_dir_all(&base).unwrap();
    let drawn = drawn_weights(&base);
    let mut args: Vec<String> = TINY.iter().map(|s| s.to_string()).collect();
    args.extend(["--dim", "B=1", "--dim", "T=8"].iter().map(|s| s.to_string()));
    let paths = param_paths(SERVE, "next_token", &args);
    let r = base.join("realizations");
    let jobs: Vec<Box<dyn FnOnce() -> Vec<String> + Send>> = [("f32", "bf16", false), ("f32", "bf16", true), ("f64", "f32", false)]
        .into_iter()
        .map(|(d, own, flat)| {
            let (base, drawn) = (base.clone(), drawn.clone());
            let realize = typing(&r, &format!("{own}-{d}.json"), d, own, &paths);
            Box::new(move || {
                let dir = base.join(format!("{own}-{d}{}", if flat { "-flat" } else { "" }));
                let extra: &[&str] = if flat { &["--straight-line"] } else { &[] };
                export_serve(&realize, Some(&drawn), extra, &dir);
                c5(&format!("params {own} under {d}{}, zeros drawn", if flat { ", straight-line" } else { "" }), &dir, &realize, &drawn)
            }) as Box<dyn FnOnce() -> Vec<String> + Send>
        })
        .collect();
    let docs = parallel(jobs);
    eprintln!("C5 on typed parameters: {} programs, {} documents in {:.1} s", docs.len(), docs.iter().map(|d| d.len()).sum::<usize>(), t0.elapsed().as_secs_f64());
    let _ = std::fs::remove_dir_all(&base);
}

/// A model whose parameters do not fix the context's length (plan 0.17.0
/// step 7, D180): `examples/coverage/llama3.psk`, RoPE and no position table, at
/// small constants. Without `--dim T` the export is refused (`E8009`); with
/// it the program is exported at that length, the context padded after its
/// last token, and `generate.c` gives presk serve's tokens over the whole,
/// growing context, greedy and sampled, `--json` included, in `f32` and in
/// `bf16`. Generation stops when the positions are full.
#[test]
fn a_context_the_parameters_do_not_fix_is_padded() {
    let base = scratch("padded");
    std::fs::create_dir_all(&base).unwrap();
    let consts = ["--const", "V=50", "--const", "D=32", "--const", "H=4", "--const", "G=2", "--const", "FF=64", "--const", "L=2"];
    let refused = presk(&[&["export", "examples/coverage/llama3.psk", "--target", "c", "--serve", "--no-exact", "-o", base.join("refused").to_str().unwrap()][..], &consts[..]].concat());
    assert!(!refused.status.success() && stderr(&refused).contains("E8009") && stderr(&refused).contains("--dim T=N"), "{}", stderr(&refused));
    let prompt = "1 7 3 49 0 12";
    for realize in ["f32", "bf16"] {
        let dir = base.join(realize);
        let o = presk(&[&["export", "examples/coverage/llama3.psk", "--target", "c", "--serve", "--dim", "T=10", "--realize", realize, "-o", dir.to_str().unwrap()][..], &consts[..]].concat());
        assert!(o.status.success(), "{realize}: {}", stderr(&o));
        let check = check_sh(&dir);
        assert!(String::from_utf8_lossy(&check.stdout).contains("C1 holds"), "{realize}: {}", String::from_utf8_lossy(&check.stderr));
        let built = Command::new("make").args(["-s", "-C", dir.to_str().unwrap()]).args(openmp_args()).arg("generate").output().unwrap();
        assert!(built.status.success(), "{realize}: {}", String::from_utf8_lossy(&built.stderr));
        let weights = dir.join("conformance/weights.psk.d");
        for (temperature, tokens) in [("0", "4"), ("0.8", "4"), ("0", "9")] {
            let c = Command::new(dir.join("generate")).args(["--weights", weights.to_str().unwrap(), "--prompt", prompt, "--tokens", tokens, "--temperature", temperature, "--seed", "3", "--json"]).output().unwrap();
            assert!(c.status.success(), "{realize}: {}", String::from_utf8_lossy(&c.stderr));
            let c = String::from_utf8_lossy(&c.stdout).into_owned();
            let ours = generated(&c);
            if tokens == "9" {
                // Six tokens and ten positions: the last token is read at
                // position 10, so five are generated.
                assert_eq!(ours.len(), 5, "{realize}: the positions full, generation stops: {c}");
                continue;
            }
            let s = presk(&[&["serve", "examples/coverage/llama3.psk", "--weights", weights.to_str().unwrap(), "--prompt", prompt, "--tokens", tokens, "--temperature", temperature, "--seed", "3", "--backend", "native", "--realize", realize, "--json"][..], &consts[..]].concat());
            assert!(s.status.success(), "{realize}: {}", stderr(&s));
            assert_eq!(c, untimed(&String::from_utf8_lossy(&s.stdout)), "{realize} at temperature {temperature}: generate.c is not presk serve");
            assert!(c.contains("\"window\": null"), "{c}");
        }
    }
}
