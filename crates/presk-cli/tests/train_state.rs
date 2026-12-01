//! A training run with states and `optimizer sgd`, through the binary (plan
//! 0.19.0 step 3, D224):
//!
//! - `bn_sgd.psk` trained three steps on the kernel interpreter, natively
//!   and on the LLVM backend writes the same checkpoint and the same
//!   optimizer's state (`--optimizer-state`) byte for byte, its running
//!   statistics moved;
//! - `--weights` starts from a checkpoint: two steps from the first's
//!   result are the same bits as three from the start but for the shuffle;
//!   here, one step from the start's weights and the same data, the same;
//! - `--data FILE` binds the run's dimensions from FILE, whose samples
//!   need not have the program's own file's (the user's addition): a
//!   program whose `stream` names no file trains on two files of other
//!   lengths `T`;
//! - `W0005`: a realization storing AdamW's `eps = 1e-8` in `f16` is
//!   warned of, the constant's site named.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().unwrap()
}

fn scratch(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("presk-train-state-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn presk(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_presk")).current_dir(root()).args(args).env("NO_COLOR", "1").output().expect("running presk")
}

fn ok(o: Output, what: &str) -> String {
    let err = String::from_utf8_lossy(&o.stderr).into_owned();
    assert!(o.status.success(), "{what}: {err}");
    err
}

#[test]
fn every_backend_trains_the_states_to_the_same_bits() {
    let d = scratch("backends");
    let mut files: Vec<(Vec<u8>, Vec<u8>)> = Vec::new();
    for b in ["kernel", "native", "llvm"] {
        let ck = d.join(b);
        ok(presk(&["train", "examples/tests/train/bn_sgd.psk", "--steps", "3", "--backend", b, "--ckpt", ck.to_str().unwrap(), "--optimizer-state"]), b);
        files.push((std::fs::read(ck.join("final.psk.d")).unwrap(), std::fs::read(ck.join("final.opt.psk.d")).unwrap()));
    }
    assert!(files.windows(2).all(|w| w[0] == w[1]), "the backends' checkpoints or optimizer's states differ");
    // From the checkpoint: one step on the same file.
    let start = d.join("native").join("final.psk.d");
    let (a, b) = (d.join("again-a"), d.join("again-b"));
    for c in [&a, &b] {
        ok(presk(&["train", "examples/tests/train/bn_sgd.psk", "--steps", "1", "--backend", "native", "--weights", start.to_str().unwrap(), "--ckpt", c.to_str().unwrap()]), "--weights");
    }
    let (fa, fb) = (std::fs::read(a.join("final.psk.d")).unwrap(), std::fs::read(b.join("final.psk.d")).unwrap());
    assert_eq!(fa, fb, "a run from a checkpoint is a function of it");
    assert_ne!(fa, std::fs::read(&start).unwrap(), "the step moved the weights");
}

#[test]
fn data_binds_the_run_s_dimensions() {
    let d = scratch("data");
    let prog = d.join("seq.psk");
    std::fs::write(
        &prog,
        "dim B\ndim T\nmodule Scale {\n  param s : ℝ[] init = ones\n  fn apply(x : ℝ[batch: B, seq: T]) -> ℝ[batch: B, seq: T] = x * s\n}\nfn loss(θ : params Scale, batch : (ℝ[batch: B, seq: T], ℝ[batch: B, seq: T])) -> ℝ[] =\n  let (x, y) = batch\n  mean((Scale.apply(θ, x) - y)^2)\noptimizer sgd {\n  lr : f64 = 0.1\n}\ntraining run {\n  model     = Scale\n  objective = loss\n  optimizer = sgd\n  data      = stream \"absent.psk.d\" |> batch(B = 2)\n}\n",
    )
    .unwrap();
    for t in [3usize, 5] {
        let txt = d.join(format!("t{t}.txt"));
        let rows: Vec<String> = (0..4).map(|i| (0..2 * t).map(|j| format!("{}", (i * 7 + j) % 5)).collect::<Vec<_>>().join(" ")).collect();
        std::fs::write(&txt, rows.join("\n") + "\n").unwrap();
        let data = d.join(format!("t{t}.psk.d"));
        ok(presk(&["data", "pack", "--type", &format!("(ℝ[{t}], ℝ[{t}])"), txt.to_str().unwrap(), "-o", data.to_str().unwrap()]), "pack");
        let ck = d.join(format!("ck{t}"));
        let o = presk(&["train", prog.to_str().unwrap(), "--data", data.to_str().unwrap(), "--steps", "2", "--ckpt", ck.to_str().unwrap()]);
        let out = String::from_utf8_lossy(&o.stdout).into_owned();
        ok(o, &format!("T = {t}"));
        assert!(out.contains("2 steps of Scale"), "{out}");
    }
    // Without `--data` the run has no file to bind `T` from.
    let o = presk(&["train", prog.to_str().unwrap(), "--steps", "1", "--ckpt", d.join("none").to_str().unwrap()]);
    assert!(!o.status.success());
}

#[test]
fn a_constant_a_realization_rounds_away_is_warned_of() {
    let d = scratch("w0005");
    let err = ok(presk(&["train", "examples/tutorial/07_train.psk", "--steps", "1", "--backend", "native", "--realize", "f16", "--ckpt", d.to_str().unwrap()]), "f16");
    assert!(err.contains("[W0005] Warning: the constant 1e-8 of `adamw.step/%"), "{err}");
    assert!(err.contains("is stored in `f16`, which rounds it to zero"), "{err}");
    let err = ok(presk(&["train", "examples/tutorial/07_train.psk", "--steps", "1", "--backend", "native", "--realize", "f32", "--ckpt", d.to_str().unwrap()]), "f32");
    assert!(!err.contains("W0005"), "{err}");
}
