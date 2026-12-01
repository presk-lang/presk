//! `presk run --out FILE.psk.d` (plan 0.19.0 step 6, D227): the result
//! written as one sample of its type instead of printed, for a result too
//! large to print, as Llama 3.1 8B's logits over a prompt. On
//! `examples/coverage/llama31.psk` at small constants, natively: the
//! logits' file holds the numbers `--json` prints at 17 digits, which name
//! each `f64` exactly, under the result's type with its axes' names; the
//! greedy decisions' file holds the indices; the reference interpreter,
//! whose values are exact reals, is refused.

use std::path::{Path, PathBuf};
use std::process::Command;

const PROGRAM: &str = "examples/coverage/llama31.psk";
const SMALL: [&str; 12] = ["--const", "V=50", "--const", "D=16", "--const", "H=4", "--const", "G=2", "--const", "FF=32", "--const", "L=2"];

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().unwrap()
}

fn presk(args: &[&str]) -> (bool, String, String) {
    let o = Command::new(env!("CARGO_BIN_EXE_presk")).current_dir(root()).args(args).env("NO_COLOR", "1").output().expect("running presk");
    (o.status.success(), String::from_utf8_lossy(&o.stdout).into_owned(), String::from_utf8_lossy(&o.stderr).into_owned())
}

fn numbers(v: &serde_json::Value, out: &mut Vec<f64>) {
    match v {
        serde_json::Value::Array(xs) => xs.iter().for_each(|x| numbers(x, out)),
        // A real is printed as a decimal string, an index as a number.
        x => out.push(x.as_f64().or_else(|| x.as_str().and_then(|s| s.parse().ok())).unwrap()),
    }
}

fn run(entry: &str, extra: &[&str]) -> (bool, String, String) {
    let mut args = vec!["run", PROGRAM, "--entry", entry, "--dim", "B=1", "--dim", "T=6", "--backend", "native", "--realize", "f64"];
    args.extend(SMALL);
    args.extend(extra);
    presk(&args)
}

#[test]
fn a_result_written_to_a_data_file() {
    let dir = std::env::temp_dir().join(format!("presk-run-out-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for (entry, ty) in [("logits", "ℝ[batch: 1, seq: 6, vocab: 50]"), ("greedy", "idx[50][batch: 1, seq: 6]")] {
        let path = dir.join(format!("{entry}.psk.d"));
        let (ok, stdout, stderr) = run(entry, &["--out", path.to_str().unwrap()]);
        assert!(ok, "{entry}: {stderr}");
        assert!(stdout.is_empty(), "{entry}: nothing printed, {stdout}");
        assert!(stderr.contains(&format!("(1 sample of type {ty})")), "{entry}: {stderr}");
        let (ok, printed, stderr) = run(entry, &["--json", "--result-only", "--digits", "17"]);
        assert!(ok, "{entry}: {stderr}");
        let mut want = Vec::new();
        numbers(&serde_json::from_str::<serde_json::Value>(&printed).unwrap()["result"]["data"], &mut want);
        let mut r = presk_data::Reader::open(&path).unwrap();
        assert_eq!(r.header().sample_ty, ty);
        assert_eq!(r.len(), 1);
        let got: Vec<f64> = match r.get(0).unwrap() {
            presk_data::Value::Real(x) => x,
            presk_data::Value::Idx(x) => x.iter().map(|i| *i as f64).collect(),
            _ => panic!("{entry}: a tensor"),
        };
        assert_eq!(got.len(), want.len(), "{entry}");
        assert!(got.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()), "{entry}: the printed numbers, bit for bit");
    }
    let path = dir.join("interp.psk.d");
    let mut args = vec!["run", PROGRAM, "--entry", "logits", "--dim", "B=1", "--dim", "T=6", "--out", path.to_str().unwrap()];
    args.extend(SMALL);
    let (ok, _, stderr) = presk(&args);
    assert!(!ok && stderr.contains("--out writes the executor's numbers"), "{stderr}");
    let _ = std::fs::remove_dir_all(&dir);
}
