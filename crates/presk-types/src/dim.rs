//! Dimension expressions: linear forms over ℚ in symbolic dimensions and
//! floors.
//!
//! Every dimension that is not a literal is a [`DimVar`]: a `dim`
//! declaration, a module or function type parameter, or an implicit
//! dimension. Constants (`const`) are evaluated at elaboration and never
//! appear as variables. Rational coefficients arise from division by a
//! literal (`D / H` with `H` a known constant), which is legal only under a
//! divisibility obligation checked by the solver.
//!
//! A **floor** `⌊e / k⌋`, `k` a positive constant, is the length of a
//! strided window's axis (plan 0.19.0 §3.1, question 88, decided floor
//! division; D222). It is an atom of the linear form: a term the form
//! carries with a coefficient, computed as soon as `e` is a constant
//! (substitution folds it), and kept in a canonical form otherwise — `e`'s
//! coefficients integers in `0..k`, the multiples of `k` taken out, so that
//! `⌊(2·D + 3) / 2⌋` is `D + 1`. The decision procedure reads an atom as a
//! fresh variable `q` with its two defining facts, `k·q ≤ e ≤ k·q + k − 1`
//! ([`crate::presburger`]).

use std::collections::BTreeMap;
use std::fmt;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};

/// A symbolic dimension. Names and origins live in the elaborated program.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct DimVar(pub u32);

impl fmt::Debug for DimVar {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "d{}", self.0)
    }
}

pub type Rational = BigRational;

pub fn rat(n: i64) -> Rational {
    Rational::from_integer(BigInt::from(n))
}

/// `Σ cᵢ·vᵢ + Σ c′ⱼ·⌊eⱼ / kⱼ⌋ + c₀`, coefficients in ℚ, variables and
/// floors ordered; zero coefficients are never stored.
#[derive(Clone, PartialEq, Eq, Hash, Default, PartialOrd, Ord)]
pub struct DimExpr {
    pub coeffs: BTreeMap<DimVar, Rational>,
    /// The floors, each in its canonical form ([`DimExpr::floor_div`]).
    pub floors: BTreeMap<Floor, Rational>,
    pub constant: Rational,
}

/// `⌊num / den⌋`: `den ≥ 2`, `num` not a constant, its coefficients and its
/// constant integers in `0..den` (the canonical form
/// [`DimExpr::floor_div`] builds).
#[derive(Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
pub struct Floor {
    pub num: DimExpr,
    pub den: u64,
}

impl DimExpr {
    pub fn constant(c: impl Into<Rational>) -> Self {
        DimExpr { constant: c.into(), ..DimExpr::default() }
    }

    pub fn nat(n: u64) -> Self {
        Self::constant(Rational::from_integer(BigInt::from(n)))
    }

    pub fn var(v: DimVar) -> Self {
        let mut coeffs = BTreeMap::new();
        coeffs.insert(v, Rational::one());
        DimExpr { coeffs, ..DimExpr::default() }
    }

    pub fn is_const(&self) -> bool {
        self.coeffs.is_empty() && self.floors.is_empty()
    }

    pub fn as_const(&self) -> Option<&Rational> {
        if self.is_const() { Some(&self.constant) } else { None }
    }

    /// The value as a natural number, when the expression is a constant
    /// non-negative integer.
    pub fn as_nat(&self) -> Option<u64> {
        let c = self.as_const()?;
        if c.is_integer() && !c.is_negative() { c.to_integer().to_u64() } else { None }
    }

    pub fn is_zero(&self) -> bool {
        self.is_const() && self.constant.is_zero()
    }

    /// Every variable the expression mentions, those inside its floors
    /// too, in order, once each.
    pub fn vars(&self) -> std::vec::IntoIter<DimVar> {
        let mut out: Vec<DimVar> = self.coeffs.keys().copied().collect();
        for f in self.floors.keys() {
            out.extend(f.num.vars());
        }
        out.sort();
        out.dedup();
        out.into_iter()
    }

    /// The coefficient of `v` in the linear part (not inside a floor).
    pub fn coeff(&self, v: DimVar) -> Rational {
        self.coeffs.get(&v).cloned().unwrap_or_else(Rational::zero)
    }

    fn normalize(mut self) -> Self {
        self.coeffs.retain(|_, c| !c.is_zero());
        self.floors.retain(|_, c| !c.is_zero());
        self
    }

    pub fn add(&self, other: &DimExpr) -> DimExpr {
        let mut out = self.clone();
        for (v, c) in &other.coeffs {
            *out.coeffs.entry(*v).or_insert_with(Rational::zero) += c;
        }
        for (f, c) in &other.floors {
            *out.floors.entry(f.clone()).or_insert_with(Rational::zero) += c;
        }
        out.constant += &other.constant;
        out.normalize()
    }

    pub fn neg(&self) -> DimExpr {
        DimExpr { coeffs: self.coeffs.iter().map(|(v, c)| (*v, -c)).collect(), floors: self.floors.iter().map(|(f, c)| (f.clone(), -c)).collect(), constant: -&self.constant }
    }

    pub fn sub(&self, other: &DimExpr) -> DimExpr {
        self.add(&other.neg())
    }

    pub fn scale(&self, k: &Rational) -> DimExpr {
        if k.is_zero() {
            return DimExpr::default();
        }
        DimExpr { coeffs: self.coeffs.iter().map(|(v, c)| (*v, c * k)).collect(), floors: self.floors.iter().map(|(f, c)| (f.clone(), c * k)).collect(), constant: &self.constant * k }
    }

    /// Product, defined only when at least one side is constant.
    pub fn mul(&self, other: &DimExpr) -> Option<DimExpr> {
        if let Some(k) = other.as_const() {
            Some(self.scale(k))
        } else {
            self.as_const().map(|k| other.scale(k))
        }
    }

    /// Division by a non-zero constant (the divisibility obligation is the
    /// caller's business).
    pub fn div(&self, other: &DimExpr) -> Option<DimExpr> {
        let k = other.as_const()?;
        if k.is_zero() { None } else { Some(self.scale(&k.recip())) }
    }

    /// `⌊self / k⌋` for a positive constant `k` (D222), the variables and
    /// floors being naturals: the constant's floor when `self` is a
    /// constant, otherwise the multiples of `k` taken out and the rest a
    /// floor in canonical form. `self` is first made integral, `⌊e / k⌋ =
    /// ⌊m·e / (m·k)⌋`.
    pub fn floor_div(&self, k: u64) -> DimExpr {
        assert!(k > 0, "a floor by zero");
        let (m, e) = self.integral();
        let den = m * BigInt::from(k);
        let q = |c: &Rational| Rational::from_integer(num_integer::Integer::div_floor(&c.to_integer(), &den));
        let r = |c: &Rational| Rational::from_integer(num_integer::Integer::mod_floor(&c.to_integer(), &den));
        let mut out = DimExpr::constant(q(&e.constant));
        let mut rest = DimExpr::constant(r(&e.constant));
        for (v, c) in &e.coeffs {
            out.coeffs.insert(*v, q(c));
            rest.coeffs.insert(*v, r(c));
        }
        for (f, c) in &e.floors {
            out.floors.insert(f.clone(), q(c));
            rest.floors.insert(f.clone(), r(c));
        }
        let (mut out, rest) = (out.normalize(), rest.normalize());
        // A constant rest lies in `0..den`, so its floor is zero.
        if !rest.is_const() {
            let den = den.to_u64().expect("a floor's divisor fits in 64 bits");
            if den == 1 {
                return out.add(&rest);
            }
            out.floors.insert(Floor { num: rest, den }, Rational::one());
        }
        out
    }

    /// Replace variables by expressions; a floor whose numerator becomes a
    /// constant is computed.
    pub fn subst(&self, map: &BTreeMap<DimVar, DimExpr>) -> DimExpr {
        let mut out = DimExpr::constant(self.constant.clone());
        for (v, c) in &self.coeffs {
            match map.get(v) {
                Some(e) => out = out.add(&e.scale(c)),
                None => out = out.add(&DimExpr::var(*v).scale(c)),
            }
        }
        for (f, c) in &self.floors {
            out = out.add(&f.num.subst(map).floor_div(f.den).scale(c));
        }
        out.normalize()
    }

    /// Evaluate under a total assignment of the variables.
    pub fn eval(&self, assignment: &BTreeMap<DimVar, Rational>) -> Option<Rational> {
        let mut acc = self.constant.clone();
        for (v, c) in &self.coeffs {
            acc += c * assignment.get(v)?;
        }
        for (f, c) in &self.floors {
            let n = f.num.eval(assignment)?;
            acc += c * (n / Rational::from_integer(BigInt::from(f.den))).floor();
        }
        Some(acc)
    }

    /// Multiply by the least positive integer making every coefficient an
    /// integer; returns the multiplier and the integral form.
    pub fn integral(&self) -> (BigInt, DimExpr) {
        let mut m = BigInt::one();
        for c in self.coeffs.values().chain(self.floors.values()).chain(std::iter::once(&self.constant)) {
            m = num_integer::lcm(m, c.denom().clone());
        }
        let k = Rational::from_integer(m.clone());
        (m, self.scale(&k))
    }

    /// Render in source terms using `name` for the variables, e.g. `4*D + 2`;
    /// a floor as `⌊(H + 1)/2⌋`.
    pub fn display(&self, name: &dyn Fn(DimVar) -> String) -> String {
        let mut parts: Vec<String> = Vec::new();
        let terms = self.coeffs.iter().map(|(v, c)| (name(*v), c)).chain(self.floors.iter().map(|(f, c)| {
            let n = f.num.display(name);
            let n = if f.num.coeffs.len() + f.num.floors.len() > 1 || !f.num.constant.is_zero() || f.num.coeffs.values().chain(f.num.floors.values()).any(|c| !c.is_one()) { format!("({n})") } else { n };
            (format!("⌊{n}/{}⌋", f.den), c)
        }));
        for (n, c) in terms {
            let term = if c.is_one() {
                n
            } else if (-c).is_one() {
                format!("-{n}")
            } else if c.is_integer() {
                format!("{}*{n}", c.numer())
            } else if c.numer().is_one() {
                format!("{n}/{}", c.denom())
            } else {
                format!("{}*{n}/{}", c.numer(), c.denom())
            };
            parts.push(term);
        }
        if !self.constant.is_zero() || parts.is_empty() {
            parts.push(if self.constant.is_integer() { self.constant.numer().to_string() } else { self.constant.to_string() });
        }
        let mut s = String::new();
        for (i, p) in parts.iter().enumerate() {
            if i == 0 {
                s.push_str(p);
            } else if let Some(rest) = p.strip_prefix('-') {
                s.push_str(" - ");
                s.push_str(rest);
            } else {
                s.push_str(" + ");
                s.push_str(p);
            }
        }
        s
    }
}

impl fmt::Debug for DimExpr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.display(&|v| format!("{v:?}")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn v(i: u32) -> DimExpr {
        DimExpr::var(DimVar(i))
    }

    #[test]
    fn normal_forms() {
        // 4*D/2 ≡ 2*D
        let d = v(0);
        let four_d = d.scale(&rat(4));
        let half = four_d.div(&DimExpr::nat(2)).unwrap();
        assert_eq!(half, d.scale(&rat(2)));
        // D - D ≡ 0
        assert!(d.sub(&d).is_zero());
        // (D/12)*12 ≡ D
        let hd = d.div(&DimExpr::nat(12)).unwrap();
        assert_eq!(hd.mul(&DimExpr::nat(12)).unwrap(), d);
        assert!(d.mul(&v(1)).is_none());
    }

    #[test]
    fn display_in_source_terms() {
        let name = |v: DimVar| ["D", "H"][v.0 as usize].to_string();
        let e = v(0).scale(&rat(4)).add(&DimExpr::nat(2)).sub(&v(1));
        assert_eq!(e.display(&name), "4*D - H + 2");
        assert_eq!(v(0).div(&DimExpr::nat(12)).unwrap().display(&name), "D/12");
        assert_eq!(DimExpr::nat(0).display(&name), "0");
    }

    /// A strided window's length (D222): its floor computed when the
    /// numerator is a constant, kept in canonical form otherwise, and
    /// folded once a substitution makes it a constant.
    #[test]
    fn floors() {
        let name = |v: DimVar| ["H", "W"][v.0 as usize].to_string();
        assert_eq!(DimExpr::nat(55).floor_div(2), DimExpr::nat(27));
        assert_eq!(DimExpr::constant(rat(-1)).floor_div(2), DimExpr::constant(rat(-1)));
        // ⌊(2·H + 3)/2⌋ = H + 1: the multiples of the divisor come out.
        assert_eq!(v(0).scale(&rat(2)).add(&DimExpr::nat(3)).floor_div(2), v(0).add(&DimExpr::nat(1)));
        // ⌊(H − 1)/2⌋ = ⌊(H + 1)/2⌋ − 1, the canonical numerator in 0..2.
        let h1 = v(0).sub(&DimExpr::nat(1)).floor_div(2);
        assert_eq!(h1.display(&name), "⌊(H + 1)/2⌋ - 1");
        assert_eq!(h1, v(0).add(&DimExpr::nat(1)).floor_div(2).sub(&DimExpr::nat(1)));
        assert!(!h1.is_const());
        assert_eq!(h1.vars().collect::<Vec<_>>(), vec![DimVar(0)]);
        assert_eq!(v(0).floor_div(1), v(0));
        // A rational numerator is made integral first: ⌊(H/3)/2⌋ = ⌊H/6⌋.
        assert_eq!(v(0).div(&DimExpr::nat(3)).unwrap().floor_div(2), v(0).floor_div(6));
        for h in 0..20i64 {
            let mut a = BTreeMap::new();
            a.insert(DimVar(0), rat(h));
            assert_eq!(h1.eval(&a), Some(rat((h - 1).div_euclid(2))), "H = {h}");
            let mut m = BTreeMap::new();
            m.insert(DimVar(0), DimExpr::nat(h as u64));
            assert_eq!(h1.subst(&m), DimExpr::constant(rat((h - 1).div_euclid(2))), "H = {h}");
        }
        // A floor of a floor: ResNet's stem then its pool.
        let stem = v(0).add(&DimExpr::constant(rat(6 - 7))).floor_div(2).add(&DimExpr::nat(1));
        let pool = stem.add(&DimExpr::constant(rat(1 - 3))).floor_div(2).add(&DimExpr::nat(1));
        let mut m = BTreeMap::new();
        m.insert(DimVar(0), DimExpr::nat(224));
        assert_eq!(stem.subst(&m), DimExpr::nat(112));
        assert_eq!(pool.subst(&m), DimExpr::nat(56));
    }

    #[test]
    fn subst_and_eval() {
        let mut map = BTreeMap::new();
        map.insert(DimVar(0), DimExpr::nat(768));
        let e = v(0).scale(&rat(4)).add(&v(1));
        assert_eq!(e.subst(&map), v(1).add(&DimExpr::nat(3072)));
        let mut a = BTreeMap::new();
        a.insert(DimVar(0), rat(3));
        a.insert(DimVar(1), rat(5));
        assert_eq!(e.eval(&a), Some(rat(17)));
    }
}
