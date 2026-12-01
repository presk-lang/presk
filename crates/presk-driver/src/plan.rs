//! The realization and the plan a command runs under.

use presk_rt::{Plan, Realization};
use presk_syntax::{Diagnostic, SourceMap};

use crate::{Report, Result, Stop};

/// `--realize f64|f32|bf16|@FILE`. The three names are uniform realizations,
/// what the flag has always meant; `@FILE` reads the object a solver writes
/// (D34). Parsing is deferred to `presk_rt::Realization::parse` so that one
/// spelling serves the CLI, the solver and the conformance report. The
/// error is the message the command prints after `presk: `.
pub fn parse_realize(spec: &str) -> std::result::Result<Realization, String> {
    Realization::parse(spec)
}

/// `--plan @FILE`, or the plan `--realize` means: its realization and the
/// default layout.
pub fn parse_plan(plan: Option<&str>, realize: &str) -> std::result::Result<Plan, String> {
    match plan {
        None => parse_realize(realize).map(Plan::from_realization),
        Some(spec) => Plan::parse(spec),
    }
}

/// Checks a plan's nests against the program it runs on (`E7002`), after
/// every transformation of the program: a nest is named in the program as it
/// is executed.
pub fn check_plan(plan: &Plan, core: &presk_core::Program, sm: &SourceMap, report: &mut dyn Report) -> Result<()> {
    presk_kernel::plan::check_plan(plan, core).map_err(|e| {
        report.diagnostics(&[Diagnostic::error(e.code, e.message)], sm);
        Stop(1)
    })?;
    let warnings: Vec<Diagnostic> = rounded_constants(&plan.realization, core).into_iter().map(|c| c.warning()).collect();
    report.diagnostics(&warnings, sm);
    Ok(())
}

/// A nonzero constant of the program that the realization holds in a format
/// that rounds it to zero or past its largest finite number (plan 0.19.0
/// step 3, the user's addition, D224): the solver's range rule on a
/// constant (D208, `presk_precision::formats::holds_constant`) applied to a
/// realization it did not write, as `--realize f16` gives AdamW's `eps =
/// 1e-8`. A constant is held in its storage type when it is a stored value,
/// and in its nest's arithmetic when a fusion group computes it, as the
/// executors read it since D220.
#[derive(Clone, Debug, PartialEq)]
pub struct RoundedConstant {
    pub site: String,
    /// As the program writes it.
    pub text: String,
    pub value: f64,
    pub format: presk_format::Format,
    /// The nest's root when a group computes it.
    pub nest: Option<String>,
    pub to_zero: bool,
}

impl RoundedConstant {
    pub fn warning(&self) -> Diagnostic {
        let held = match &self.nest {
            Some(root) => format!("computed in `{}` by the nest `{root}`", self.format),
            None => format!("stored in `{}`", self.format),
        };
        let to = if self.to_zero { "zero" } else { "an infinity" };
        Diagnostic::warning("W0005", format!("the constant {} of `{}` is {held}, which rounds it to {to}", self.text, self.site))
            .note("the realization computes what it states: a constant it does not hold is the value it rounds to (the solver refuses such a format, D208)")
            .help("store the site in a type that holds it, or write the constant in one")
    }
}

/// Every [`RoundedConstant`] of `core` under `realize`.
pub fn rounded_constants(realize: &Realization, core: &presk_core::Program) -> Vec<RoundedConstant> {
    use presk_core::ir::{Lit, Rhs};
    let mut out = Vec::new();
    for f in &core.funcs {
        let lits: std::collections::HashMap<presk_core::VarId, String> = f
            .body
            .lets
            .iter()
            .filter_map(|l| match &l.rhs {
                Rhs::Lit(Lit::Float(t)) => Some((l.var, t.clone())),
                Rhs::Lit(Lit::Nat(n)) => Some((l.var, n.to_string())),
                _ => None,
            })
            .collect();
        let groups = presk_core::fusion::plan(f);
        let root_of: std::collections::HashMap<presk_core::VarId, presk_core::VarId> = groups.groups.iter().flat_map(|(r, g)| g.members.iter().map(move |m| (*m, *r))).collect();
        for l in &f.body.lets {
            // `real 1e-8`: the constant as a real, the site a value is.
            let Rhs::Prim { op: presk_core::PrimOp::Real, args } = &l.rhs else { continue };
            let Some(text) = args.first().and_then(|a| lits.get(a)) else { continue };
            let Ok(value) = text.parse::<f64>() else { continue };
            let site = format!("{}/%{}", f.name, l.var.0);
            let nest = root_of.get(&l.var).filter(|_| groups.interior.contains(&l.var)).map(|r| format!("{}/%{}", f.name, r.0));
            let format = match &nest {
                Some(root) => realize.arith_at(root),
                None => presk_format::Format::Float(realize.dtype_at(&site).format()),
            };
            if !presk_precision::formats::holds_constant(format, value) {
                let (y, _) = format.round_noted(value, presk_format::Tie::Even);
                out.push(RoundedConstant { site, text: text.clone(), value, format, nest, to_zero: y == 0.0 });
            }
        }
    }
    out
}
