//! `presk calibrate --precision --result FILE.json` (plan 0.19.0 step 7,
//! D228): the entry's exact result from the run the envelope is measured
//! on, written as `presk run --backend interp --json --result-only --digits
//! 17` prints it at the same bits, so that a model which takes hours a run
//! on the reference interpreter is not run twice for its envelope and its
//! exact reference. The file is that command's output byte for byte, on a
//! module entry and on one with parameters drawn from the seed; the
//! envelope is the one written without it; a training step is refused.

use std::path::{Path, PathBuf};
use std::process::Command;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().unwrap()
}

fn presk(args: &[&str]) -> (Option<i32>, String, String) {
    let o = Command::new(env!("CARGO_BIN_EXE_presk")).current_dir(root()).args(args).env("NO_COLOR", "1").output().expect("running presk");
    (o.status.code(), String::from_utf8_lossy(&o.stdout).into_owned(), String::from_utf8_lossy(&o.stderr).into_owned())
}

fn tmp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("presk-calibrate-result-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d.join(name)
}

#[test]
fn the_result_is_presk_run_s_exact_output() {
    let cases: [(&str, &str, &[&str]); 2] = [
        ("examples/spec/layernorm/layernorm.psk", "LayerNorm{8}.apply", &["--dim", "batch=3"]),
        ("examples/spec/minigpt/minigpt.psk", "MiniGPT.apply", &["--const", "V=64", "--const", "D=16", "--const", "H=2", "--const", "L=2", "--dim", "B=2", "--dim", "T=8"]),
    ];
    for (k, (file, entry, extra)) in cases.into_iter().enumerate() {
        let (result, with, without) = (tmp(&format!("result{k}.json")), tmp(&format!("env{k}.json")), tmp(&format!("plain{k}.json")));
        let (result_s, with_s, without_s) = (result.to_str().unwrap(), with.to_str().unwrap(), without.to_str().unwrap());
        let mut cal = vec!["calibrate", "--precision", file, "--entry", entry, "--bits", "128"];
        cal.extend(extra);
        let mut both = cal.clone();
        both.extend(["--result", result_s, "--out", with_s]);
        let (code, out, err) = presk(&both);
        assert_eq!(code, Some(0), "{entry}: {err}");
        assert!(out.contains("wrote the exact result to"), "{entry}: {out}");
        let mut plain = cal.clone();
        plain.extend(["--out", without_s]);
        let (code, _, err) = presk(&plain);
        assert_eq!(code, Some(0), "{entry}: {err}");
        let mut run = vec!["run", file, "--entry", entry, "--backend", "interp", "--bits", "128", "--json", "--result-only", "--digits", "17"];
        run.extend(extra);
        let (code, printed, err) = presk(&run);
        assert_eq!(code, Some(0), "{entry}: {err}");
        assert_eq!(std::fs::read_to_string(&result).unwrap(), printed, "{entry}: the result is presk run's");
        // The day it was measured on aside, which a run across midnight moves.
        let envelope = |p: &Path| {
            let mut j: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap();
            j.as_object_mut().unwrap().remove("measured");
            j
        };
        assert_eq!(envelope(&with), envelope(&without), "{entry}: the envelope is the same with --result");
    }
}

#[test]
fn a_training_step_has_no_entry_s_result() {
    let result = tmp("step.json");
    let (code, _, err) = presk(&["calibrate", "--step", "examples/tutorial/07_train.psk", "--weights", "none.psk.d", "--result", result.to_str().unwrap()]);
    assert_eq!(code, Some(2), "{err}");
    assert!(err.contains("--result writes an entry's exact result"), "{err}");
    assert!(!result.exists());
}
