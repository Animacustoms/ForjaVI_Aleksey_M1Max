//! A minimum, maximum or median as the host's own operation where only
//! float arithmetic reads it ([`Mac::fast_minmax`],
//! `emit::Options::fast_minmax`, `VICTORY_FAST_MINMAX=1`). From the
//! macbox-gdk fork (a7b3583, `lower/int_consumers.rs`, where it is part of
//! its fast math); here a switch of its own that needs [`Mac::host_daz`]
//! and not [`Mac::fast_math`], in a file of its own so that `lower.rs`
//! stays under the asset policy's file size limit.
//!
//! The exact forms ([`Lower::max_min`], [`Lower::med3`]) give the console's
//! bits: denormals read as zeros, -0 below +0, a median of a NaN the least
//! of the others. On a host that reads denormals as zeros that is still
//! about nine instructions for a minimum or maximum (the host's operation,
//! the sign of a tie, one flush), twice that for one of three, some forty
//! for a median. A reader that computes with the value as a float cannot
//! see most of it:
//!
//! * a denormal result (the host's minimum and maximum give an operand's
//!   own bits) is read as the zero the console's flush would have made, by
//!   the host's arithmetic and compares themselves (`host_daz`, measured on
//!   an M1 Max, `docs/macos.md`) and by the lowering's own tests on the
//!   bits (a legacy multiply's zero test, a conversion's flush);
//! * a NaN operand gives the other operand, as in the exact form.
//!
//! So where every instruction that takes the result as an operand is one
//! of [`float_op`] (float arithmetic, minimums and maximums, float
//! compares, conversions to integers), the result is the host's operation
//! alone ([`Lower::max_min_for`]): one instruction, two for one of three,
//! four for a median, none for a value with itself.
//!
//! What a float reader can still see, and why the switch is not exact:
//!
//! * the sign of a zero result: of +0 and -0 (or denormals of both signs)
//!   the host gives one of its operands, the console +0 for a maximum and
//!   -0 for a minimum. Sums and products of the wrong zero are zeros of the
//!   wrong sign; a reciprocal is the other infinity;
//! * a median with a NaN among its operands: one of the other two, not
//!   always the lesser.
//!
//! Nothing else reads such a result's bits. A phi that takes it, or an
//! instruction that takes it as anything but a float operand (a store, a
//! bit operation, a move, an export), keeps the exact form: the result is
//! then not made the host's way at all. An instruction that overwrites the
//! register reads the old value too (`ir`: lanes EXEC leaves out keep it);
//! that read does not count, and where such an instruction does keep the
//! old bits (under a lane guard, or a write of part of the dword), it asks
//! for them through [`Lower::get`], which makes the exact form's there
//! ([`Lower::exact_bits`]): the operands dominate the result, which
//! dominates its readers. So bits that reach memory, a mask or an output
//! are the console's, as without the switch.
//!
//! Left exact as well: a result under a lane guard, with an output
//! multiplier, with SDWA or DPP, and one whose operands the host's compiler
//! may all know (`Module::maybe_constant`: it folds constants as IEEE
//! numbers, denormals included).

use super::*;

/// What the exact form of a result made the host's way is made of
/// ([`Lower::exact_bits`]).
#[derive(Clone, Copy)]
pub(super) struct Bare {
    /// `v_max_f32`, `v_min_f32`, `v_max3_f32`, `v_min3_f32` or `v_med3_f32`.
    name: &'static str,
    /// The operands (the third is unused by the first two).
    at: [V; 3],
    /// The instruction's output modifier `clamp`.
    clamp: bool,
}

/// How an instruction reads a register's value.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Read {
    /// As a float operand of one of [`float_op`].
    Float,
    /// Only as what the register held before the instruction wrote it.
    Kept,
    /// Any other way: its bits may matter.
    Bits,
}

/// Who reads each value of a program: the values phis take, and the
/// instructions reading each value, with the register it is read from.
#[derive(Default)]
pub(super) struct Readers {
    phis: Set<Value>,
    sites: Map<Value, Vec<(usize, usize, Reg)>>,
}

impl Readers {
    fn build(p: &Program) -> Self {
        let mut r = Readers::default();
        for (b, block) in p.blocks.iter().enumerate() {
            for phi in &block.phis {
                r.phis.extend(phi.args.iter().copied());
            }
            for (i, inst) in block.insts.iter().enumerate() {
                for &(reg, v) in &inst.reads {
                    r.sites.entry(v).or_default().push((b, i, reg));
                }
            }
        }
        r
    }

    /// Whether `val` is read as a float operand by some instruction, and
    /// its bits by none (the module notes).
    fn float_only(&self, p: &Program, val: Value) -> bool {
        if self.phis.contains(&val) {
            return false;
        }
        let Some(sites) = self.sites.get(&val) else {
            return false;
        };
        let mut float = false;
        for &(b, i, reg) in sites {
            match read_kind(&p.blocks[b].insts[i], reg) {
                Read::Float => float = true,
                Read::Kept => {}
                Read::Bits => return false,
            }
        }
        float
    }
}

/// Whether a VALU instruction of this name reads its f32 operands as
/// numbers alone, through [`Lower::fsrc`] (or as its accumulator's float):
/// float arithmetic, minimums and maximums, the unary functions, float
/// compares (not the class test, which names denormals and signed zeros)
/// and conversions to integers. The legacy multiplies are among them: their
/// zero test counts a denormal as a zero, whatever its sign.
pub(crate) fn float_op(name: &str) -> bool {
    if let Some(rest) = name.strip_prefix("v_cmp_").or(name.strip_prefix("v_cmpx_")) {
        return matches!(rest.rsplit_once('_'), Some((op, "f32")) if op != "class");
    }
    matches!(
        name,
        "v_add_f32"
            | "v_sub_f32"
            | "v_subrev_f32"
            | "v_mul_f32"
            | "v_mul_legacy_f32"
            | "v_fma_f32"
            | "v_fmaak_f32"
            | "v_fmamk_f32"
            | "v_fmac_f32"
            | "v_mac_f32"
            | "v_mac_legacy_f32"
            | "v_mad_f32"
            | "v_madak_f32"
            | "v_madmk_f32"
            | "v_mad_legacy_f32"
            | "v_max_f32"
            | "v_min_f32"
            | "v_max3_f32"
            | "v_min3_f32"
            | "v_med3_f32"
            | "v_rcp_f32"
            | "v_rcp_iflag_f32"
            | "v_rsq_f32"
            | "v_sqrt_f32"
            | "v_log_f32"
            | "v_exp_f32"
            | "v_sin_f32"
            | "v_cos_f32"
            | "v_floor_f32"
            | "v_ceil_f32"
            | "v_trunc_f32"
            | "v_rndne_f32"
            | "v_fract_f32"
            | "v_cvt_i32_f32"
            | "v_cvt_u32_f32"
            | "v_cvt_flr_i32_f32"
            | "v_cvt_rpi_i32_f32"
    )
}

/// VALU instructions whose destination is an operand too: the multiply-adds
/// that add to it.
fn accumulates(name: &str) -> bool {
    matches!(name, "v_fmac_f32" | "v_mac_f32" | "v_mac_legacy_f32")
}

/// Whether `o` names VGPR dword `reg`.
fn covers(o: &Operand, reg: Reg) -> bool {
    match (*o, reg) {
        (Operand::Vector { reg: first, dwords }, Reg::V(r)) => {
            (u16::from(first)..u16::from(first) + u16::from(dwords)).contains(&u16::from(r))
        }
        _ => false,
    }
}

/// How `inst` reads `reg`, a register it reads ([`Read`]). Anything not
/// known to be a float operand or the old value of a register the
/// instruction writes counts as a read of the bits; calling a read of the
/// bits `Kept` by mistake would cost instructions, not exactness
/// ([`Lower::exact_bits`] answers every read of the bits).
pub(crate) fn read_kind(inst: &Inst, reg: Reg) -> Read {
    let name = inst.name();
    // Whether the register is read only because the instruction writes it.
    let kept = |operand: bool| {
        let writes = inst.write(reg).is_some();
        let both = ["atomic", "store", "cmpswap", "swap", "movrel"].iter().any(|k| name.contains(k));
        if !operand && writes && !both { Read::Kept } else { Read::Bits }
    };
    match &inst.fields {
        Fields::Valu(v) => {
            let dst = v.dst.as_ref().is_some_and(|o| covers(o, reg));
            let operand = v.src.iter().any(|o| covers(o, reg)) || dst && accumulates(name);
            if !operand {
                return kept(false);
            }
            if float_op(name) && v.sdwa.is_none() && v.dpp.is_none() {
                Read::Float
            } else {
                Read::Bits
            }
        }
        Fields::Image { addr, .. } => kept(addr.iter().any(|o| covers(o, reg))),
        Fields::Buffer { addr, soffset, .. } => kept(covers(addr, reg) || covers(soffset, reg)),
        Fields::Flat { addr, saddr, .. } => {
            kept(addr.iter().chain(saddr).any(|o| covers(o, reg)))
        }
        Fields::Ds { addr, data, .. } => kept(addr.iter().chain(data).any(|o| covers(o, reg))),
        _ => Read::Bits,
    }
}

impl Lower<'_> {
    /// `v_max_f32`, `v_min_f32`, `v_max3_f32`, `v_min3_f32` or `v_med3_f32`
    /// of the float operands `at`, as `inst` writes it under `guard`: the
    /// host's own operation where only float arithmetic reads the result
    /// ([`Mac::fast_minmax`], the module notes), else the exact form, as
    /// without the switch.
    pub(super) fn max_min_for(&mut self, inst: &Inst, guard: Option<V>, at: &[V]) -> V {
        let name = inst.name();
        let at = [at[0], at[1], at.get(2).copied().unwrap_or(at[0])];
        let Some(val) = self.host_own(inst, guard, &at) else {
            return self.exact_max_min(name, at);
        };
        let [a, b, third] = at;
        // The same operand twice (`v_max_f32 x, x clamp`, the title's
        // saturate) is one value, with or without [`Mac::fast_math`].
        let b = if self.one_source(inst) { a } else { b };
        // The host's maximum or minimum; a value with itself is the value.
        let mm = |l: &mut Self, max: bool, x: V, y: V| {
            if x == y { x } else { l.binary(if max { 35 } else { 36 }, x, y) }
        };
        let r = match name {
            "v_max_f32" => mm(self, true, a, b),
            "v_min_f32" => mm(self, false, a, b),
            "v_max3_f32" => {
                let t = mm(self, true, a, b);
                mm(self, true, t, third)
            }
            "v_min3_f32" => {
                let t = mm(self, false, a, b);
                mm(self, false, t, third)
            }
            _ => {
                let lo = mm(self, false, a, b);
                let hi = mm(self, true, a, b);
                let t = mm(self, false, hi, third);
                mm(self, true, lo, t)
            }
        };
        let clamp = matches!(&inst.fields, Fields::Valu(v) if v.clamp);
        self.known.bare.insert(val, Bare { name, at, clamp });
        r
    }

    /// The median of three. With a NaN among them the hardware gives the
    /// minimum of the three instead (the host's minimum skips NaNs, so that
    /// is the smallest number among them). (Here, beside its one caller,
    /// for `lower.rs`'s size.)
    pub(super) fn med3(&mut self, a: V, b: V, third: V) -> V {
        let c = self.cur;
        let (a, b, third) = (self.ftz(a), self.ftz(b), self.ftz(third));
        let lo = self.max_min_flushed(false, a, b);
        let hi = self.max_min_flushed(true, a, b);
        let t = self.max_min_flushed(false, hi, third);
        let median = self.max_min_flushed(true, lo, t);
        let least = self.max_min_flushed(false, lo, third);
        let ab = self.s.m.cmp(c, pred::UNO, a, b);
        let nan3 = self.s.m.cmp(c, pred::UNO, third, third);
        let nan = self.s.m.bin(c, Bin::Or, ab, nan3);
        let r = self.s.m.select(c, nan, least, median);
        self.note_flushed(r);
        r
    }

    /// The exact form: [`Lower::max_min`] once or twice, or [`Lower::med3`].
    fn exact_max_min(&mut self, name: &str, [a, b, third]: [V; 3]) -> V {
        match name {
            "v_max_f32" => self.max_min(true, a, b),
            "v_min_f32" => self.max_min(false, a, b),
            "v_max3_f32" => {
                let t = self.max_min(true, a, b);
                self.max_min(true, t, third)
            }
            "v_min3_f32" => {
                let t = self.max_min(false, a, b);
                self.max_min(false, t, third)
            }
            _ => self.med3(a, b, third),
        }
    }

    /// The value `inst` writes, where it may be the host's own minimum,
    /// maximum or median (the module notes): with [`Mac::fast_minmax`] on a
    /// host that reads denormals as zeros ([`Mac::host_daz`]), a whole
    /// dword written in every lane, operands the host's compiler does not
    /// all know, and no reader of its bits.
    fn host_own(&mut self, inst: &Inst, guard: Option<V>, at: &[V; 3]) -> Option<Value> {
        let mac = &self.x.mac;
        if !(mac.fast_minmax && mac.host_daz) || guard.is_some() || self.src0.is_some() {
            return None;
        }
        let Fields::Valu(v) = &inst.fields else {
            return None;
        };
        if v.omod != 0 || v.sdwa.is_some() || v.dpp.is_some() || inst.writes.len() != 1 {
            return None;
        }
        let Some(Operand::Vector { reg, .. }) = v.dst else {
            return None;
        };
        let val = inst.write(Reg::V(reg))?;
        if at.iter().all(|&x| self.s.m.maybe_constant(x)) {
            return None;
        }
        let p = self.x.p;
        let readers = self.known.readers.get_or_insert_with(|| Readers::build(p));
        readers.float_only(p, val).then_some(val)
    }

    /// The exact form's bits of a value made the host's way
    /// ([`Lower::max_min_for`]), made in the block that asks (once a
    /// block); `None` for any other value. For [`Lower::get`]: a float
    /// reader takes the float ([`Lower::fsrc`]) and never comes here.
    pub(super) fn exact_bits(&mut self, v: Value) -> Option<V> {
        if self.known.bare.is_empty() {
            return None;
        }
        let bare = *self.known.bare.get(&v)?;
        let key = (v, self.cur);
        if let Some(&x) = self.known.exact_at.get(&key) {
            return Some(x);
        }
        let r = self.exact_max_min(bare.name, bare.at);
        let r = if bare.clamp { self.saturate_known(r) } else { r };
        let x = self.as_int(r);
        self.known.exact_at.insert(key, x);
        Some(x)
    }
}
