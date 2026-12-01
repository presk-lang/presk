//! An envelope calibrated on a data file with the batch's dimension given
//! (`--dim B=4` beside `--samples 4`, plan 0.19.0 step 7, D228): the count
//! of one sample's elements (D157) runs the entry on the first sample alone,
//! and `--narrow heldout` on the samples after the envelope's, each binding
//! the batch's dimension to its own slice. Compiler 0.19.0's step 7 found
//! both refusing (`E7001`, "batch axis of length 4, 1 samples"), the first
//! after the whole calibration had run.

use std::path::{Path, PathBuf};
use std::process::Command;

const PROGRAM: &str = "examples/tests/precision/batch.psk";

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().unwrap()
}

fn presk(args: &[&str]) -> (Option<i32>, String, String) {
    let o = Command::new(env!("CARGO_BIN_EXE_presk")).current_dir(root()).args(args).env("NO_COLOR", "1").output().expect("running presk");
    (o.status.code(), String::from_utf8_lossy(&o.stdout).into_owned(), String::from_utf8_lossy(&o.stderr).into_owned())
}

fn tmp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("presk-calibrate-batch-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d.join(name)
}

/// Six samples of `ℝ[m: 3]`.
fn data() -> PathBuf {
    let text = tmp("samples.txt");
    std::fs::write(&text, "1 2 3\n4 5 6\n7 8 9\n10 11 12\n1 1 1\n2 2 2\n").unwrap();
    let file = tmp("samples.psk.d");
    let (code, _, err) = presk(&["data", "pack", "--type", "ℝ[m: 3]", "-o", file.to_str().unwrap(), text.to_str().unwrap()]);
    assert_eq!(code, Some(0), "{err}");
    file
}

fn calibrate(data: &Path, out: &Path, extra: &[&str]) -> serde_json::Value {
    let mut args = vec!["calibrate", "--precision", PROGRAM, "--entry", "f", "--data", data.to_str().unwrap(), "--samples", "4", "--out", out.to_str().unwrap()];
    args.extend_from_slice(extra);
    let (code, _, err) = presk(&args);
    assert_eq!(code, Some(0), "{err}");
    serde_json::from_str(&std::fs::read_to_string(out).unwrap()).unwrap()
}

#[test]
fn one_sample_s_count_binds_the_batch_to_one() {
    let d = data();
    let given = calibrate(&d, &tmp("given.json"), &["--dim", "B=4"]);
    let bound = calibrate(&d, &tmp("bound.json"), &[]);
    assert_eq!(given["dims"], serde_json::json!([["B", 4]]));
    assert!(given["per_sample"].as_object().is_some_and(|m| !m.is_empty()), "{given}");
    assert_eq!(given["per_sample"], bound["per_sample"]);
}

#[test]
fn the_held_out_samples_bind_the_batch_to_their_count() {
    let d = data();
    let env = tmp("heldout.json");
    calibrate(&d, &env, &["--dim", "B=4"]);
    let out = tmp("solved.json");
    let (code, _, err) = presk(&["solve", PROGRAM, "--precision", env.to_str().unwrap(), "--budget-abs", "1e-3", "--menu", "f64,f32", "--narrow", "heldout", "--heldout", "2", "--out", out.to_str().unwrap()]);
    assert_eq!(code, Some(0), "{err}");
    assert!(out.exists());
}
