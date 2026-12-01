//! A parameter's floating-point storage type (plan 0.12.0, D119, D120; the
//! reference's chapter 4, W18): the record's member `params`, keyed by path
//! like `quant`, and its conditions.

use presk_rt::{Axis, AxisRef, Buf, Dtype, Quant, QuantScheme, Realization, Tensor, Value};

fn leaf(n: usize) -> Value {
    Value::Real(Tensor { axes: vec![Axis { name: None, len: n }, Axis { name: None, len: 3 }], data: Buf::F64((0..n * 3).map(|i| i as f64 / 7.0).collect()) })
}

fn tree() -> Value {
    Value::Record(vec![("tok".into(), leaf(4)), ("blocks".into(), Value::Record(vec![("up".into(), Value::Record(vec![("w".into(), leaf(5))]))])), ("head".into(), leaf(2))])
}

#[test]
fn a_typed_realization_survives_its_file_form() {
    let mut r = Realization::uniform(Dtype::F64);
    r.params.insert("blocks.up.w".into(), Dtype::BF16);
    r.params.insert("head".into(), Dtype::F32);
    let text = r.to_json();
    assert!(text.contains("\"params\": {") && text.contains("\"blocks.up.w\": \"bf16\""), "{text}");
    let back: Realization = serde_json::from_str(&text).unwrap();
    assert_eq!(back, r);
    assert!(!r.is_uniform());
    assert_eq!(r.label(), "f64+sequential+2params");
    // A record without the member, every record before 0.12.0, has none, and
    // one that has none writes none.
    let older: Realization = serde_json::from_str(r#"{"default":"f64","order":{"kind":"sequential"}}"#).unwrap();
    assert!(older.params.is_empty() && older.is_uniform());
    assert!(!Realization::uniform(Dtype::F32).to_json().contains("params"));
}

#[test]
fn typed_parameters_meet_the_records_conditions() {
    let mut r = Realization::uniform(Dtype::F64);
    r.params.insert("blocks.up.w".into(), Dtype::BF16);
    r.params.insert("tok".into(), Dtype::F32);
    assert!(r.check_params(None).is_ok());
    assert!(r.check_params(Some(&tree())).is_ok());

    // `f64` is the default's to state: a parameter's own type is narrower.
    let mut wide = r.clone();
    wide.params.insert("head".into(), Dtype::F64);
    let e = wide.check_params(None).unwrap_err();
    assert_eq!(e.code, "E7001");
    assert!(e.message.contains("`head`") && e.message.contains("narrower than `f64`"), "{}", e.message);
    // Any narrower float since plan 0.18.0 step 5 (D208), which the native
    // backends refuse (E7005).
    let mut half = r.clone();
    half.params.insert("head".into(), Dtype::of_name("f16").unwrap());
    assert!(half.check_params(None).is_ok());
    let e = half.check_native("the native backend").unwrap_err();
    assert!(e.code == "E7005" && e.message.contains("the parameter `head` in f16"), "{}", e.message);
    // The native backend stores it since plan 0.18.2 step 2 (D216).
    assert!(half.check_executor("the native backend", true).is_ok());

    // Typed or quantised, not both.
    let mut both = r.clone();
    both.quant.insert("tok".into(), Quant { bits: 8, over: AxisRef::Pos(-2), scheme: QuantScheme::Absmax });
    let e = both.check_params(None).unwrap_err();
    assert_eq!(e.code, "E7001");
    assert!(e.message.contains("`tok`") && e.message.contains("not both"), "{}", e.message);

    // A misspelt path fails loudly and names the paths there are.
    let mut typo = r.clone();
    typo.params.insert("blocks.up.W".into(), Dtype::F32);
    assert!(typo.check_params(None).is_ok(), "the paths are checked where the parameters are known");
    let e = typo.check_params(Some(&tree())).unwrap_err();
    assert_eq!(e.code, "E7001");
    assert!(e.message.contains("blocks.up.W") && e.message.contains("tok, blocks.up.w, head"), "{}", e.message);
    let mut args = vec![tree()];
    assert_eq!(typo.store_params(&mut args).unwrap_err().message, e.message);
}

/// A checkpoint's `bf16` and `f32` leaves read in their own type when the
/// realization stores those parameters in it (plan 0.19.0 step 6, D227):
/// the same numbers as `load_params` reads, in the buffers the realization
/// stores them in, so that storing them copies nothing; every other leaf in
/// `f64`, as before.
#[test]
fn a_checkpoint_is_read_in_the_types_it_is_stored_in() {
    use presk_data::{Enc, write_encoded};
    // Numbers of bf16, so that every leaf may be written in it.
    let leaf = |n: usize| Value::Real(Tensor { axes: vec![Axis { name: None, len: n }, Axis { name: None, len: 3 }], data: Buf::F64((0..n * 3).map(|i| i as f64 / 8.0 - 1.0).collect()) });
    let tree = Value::Record(vec![("tok".into(), leaf(4)), ("blocks".into(), Value::Record(vec![("up".into(), Value::Record(vec![("w".into(), leaf(5))]))])), ("head".into(), leaf(2))]);
    let (layout, data) = presk_rt::params_to_data(&tree).unwrap();
    let path = std::env::temp_dir().join(format!("presk-stored-params-{}.psk.d", std::process::id()));
    write_encoded(&path, "params M", &layout, &[Enc::Bf16, Enc::Bf16, Enc::F32], std::slice::from_ref(&data)).unwrap();
    let wide = presk_rt::load_params(&path, &tree).unwrap();
    assert_eq!(wide, tree, "every leaf in f64, the file's numbers");
    let mut stored = std::collections::BTreeMap::new();
    stored.insert("blocks.up.w".to_string(), Dtype::BF16);
    stored.insert("head".to_string(), Dtype::F32);
    stored.insert("tok".to_string(), Dtype::F32); // not the file's bf16: widened
    let typed = presk_rt::load_params_stored(&path, &tree, &stored).unwrap();
    let _ = std::fs::remove_file(&path);
    let Value::Record(fs) = &typed else { panic!("a record") };
    let kinds: Vec<String> = presk_rt::quant::param_paths(&typed).iter().map(|p| {
        let mut v = &typed;
        for part in p.split('.') {
            v = v.field(part).unwrap();
        }
        let Value::Real(t) = v else { panic!("a leaf") };
        format!("{p}: {}", t.data.dtype())
    }).collect();
    assert_eq!(kinds, ["tok: f64", "blocks.up.w: bf16", "head: f32"], "{fs:?}");
    assert_eq!(typed.realize(Dtype::F64), tree, "the same numbers");
    // Stored by the realization as they are: the buffer shared, not converted.
    let mut r = Realization::uniform(Dtype::F64);
    r.params = stored.into_iter().filter(|(p, _)| p != "tok").collect();
    let at_rest = r.stored_params(&typed).unwrap();
    let up = |v: &Value| match v.field("blocks").and_then(|b| b.field("up")).and_then(|u| u.field("w")) {
        Some(Value::Real(t)) => t.data.clone(),
        _ => panic!("blocks.up.w"),
    };
    let (Buf::Bf16(a), Buf::Bf16(b)) = (up(&typed), up(&at_rest)) else { panic!("bf16 buffers") };
    assert_eq!(a.block().0, b.block().0, "one allocation");
}

/// For an executor that runs no kernel, each typed parameter is zeros of its
/// type, of its shape, made without reading the value given (plan 0.19.0
/// step 6, D227): what `store_params` gives such an executor but its
/// numbers, which nothing reads; the other parameters as they are.
#[test]
fn typed_parameters_stored_as_zeros_for_a_capture() {
    let mut r = Realization::uniform(Dtype::F64);
    r.params.insert("blocks.up.w".into(), Dtype::BF16);
    r.params.insert("head".into(), Dtype::F32);
    let mut stored = vec![tree()];
    r.store_params(&mut stored).unwrap();
    let mut zeros = vec![tree()];
    r.store_params_as_zeros(&mut zeros).unwrap();
    let kinds = |v: &Value| presk_rt::quant::param_paths(v).iter().map(|p| {
        let mut x = v;
        for part in p.split('.') {
            x = x.field(part).unwrap();
        }
        let Value::Real(t) = x else { panic!("a leaf") };
        (p.clone(), t.axes.clone(), t.data.dtype().to_string(), t.data.len())
    }).collect::<Vec<_>>();
    assert_eq!(kinds(&zeros[0]), kinds(&stored[0]), "the types and shapes store_params gives");
    let leaf = |v: &Value, p: &str| {
        let mut x = v;
        for part in p.split('.') {
            x = x.field(part).unwrap();
        }
        let Value::Real(t) = x else { panic!("a leaf") };
        t.data.to_f64().to_vec()
    };
    assert!(leaf(&zeros[0], "blocks.up.w").iter().chain(&leaf(&zeros[0], "head")).all(|x| *x == 0.0), "typed: zeros");
    assert_eq!(leaf(&zeros[0], "tok"), leaf(&tree(), "tok"), "untyped: as given");
    // A misspelt path is refused, as store_params refuses it.
    let mut bad = Realization::uniform(Dtype::F64);
    bad.params.insert("blocks.up.v".into(), Dtype::BF16);
    assert_eq!(bad.store_params_as_zeros(&mut vec![tree()]).unwrap_err().code, "E7001");
}
