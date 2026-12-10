//! Exact shortcuts in the float lowering ([`Mac::fast_math`],
//! `emit::Options::fast_math`, `VICTORY_FAST_MATH=1`). After notmytempo's
//! `FAST_MATH` (ryriiiigh, `fork/victory-shader-speed.patch`: `max_min` and
//! `legacy_mul`), adapted to this line's float mode.
//!
//! The console runs with IEEE mode off and reads 32-bit denormals as zeros.
//! The host does neither, so [`Lower::max_min`] flushes both operands and
//! orders -0 below +0 (a compare and a select on the bits), and
//! [`Lower::legacy_mul`] tests both operands' exponent bits for a zero
//! (`0 × anything = +0`). Where an operand is known, part of that cannot
//! change the result, and is left out:
//!
//! * the same value twice ([`Lower::same_sources`]: both sources the same
//!   operand with the same modifiers, the title's `v_max_f32 x, x clamp`
//!   saturate): a minimum or maximum then sees two zeros of one sign, so
//!   the fix-up for zeros of opposite signs gives what the host's
//!   operation gives; a legacy square is the plain square, which is +0
//!   wherever the operand's exponent bits are 0 (the square of a zero, or
//!   of a denormal, at most 2^-252, rounds to +0 in any denormal mode);
//! * a minimum or maximum with a constant whose exponent bits are not all 0
//!   (a normal number, an infinity, a NaN): no zero after the flush, so the
//!   fix-up never applies. Where that constant beats every denormal (a
//!   maximum with a positive one, a minimum with a negative one), the other
//!   operand's flush is left out too: a denormal and the zero it flushes to
//!   both give the constant, and so does a NaN;
//! * a legacy multiply with a constant whose exponent bits are 0: +0;
//! * a legacy multiply of a positive normal constant and a value converted
//!   from an integer ([`Known::from_int`]: +0, or finite and at least 1 in
//!   size, never -0): the plain product is +0 exactly where the integer is
//!   0, and the legacy test says the same.
//!
//! Constants are known as the lowering makes float operands of literals and
//! inline constants: an integer constant cast to a float
//! ([`Lower::as_float`]). Nothing else is assumed of the host: its
//! minimum, maximum and product are used as before, on the same operands
//! wherever the result could differ.
//!
//! notmytempo's form compares with a float compare and so treats a
//! denormal constant as no zero; here a constant's exponent bits decide, as
//! the lowering's own tests do.
//!
//! # Values known flushed
//!
//! Mac ([`Mac::fast_flush`], `emit::Options::fast_flush`,
//! `VICTORY_FAST_FLUSH=1`; this line's, in the same spirit). The flush
//! ([`Lower::ftz`]: five instructions on the bits) is the identity on a
//! value that is no denormal, and some values the lowering makes cannot
//! be one ([`Known::flushed`]):
//!
//! * what the flush itself gives;
//! * a minimum or maximum ([`Lower::max_min`], with or without the
//!   shortcuts above) and a median ([`Lower::med3`]): the host's operation
//!   gives one of its operands, which are flushed, or a NaN, or the
//!   fix-up's zero; where a shortcut keeps an operand unflushed, the
//!   constant beats it and a denormal gives the constant;
//! * a result after the output modifier, which flushes ([`Lower::write_f`]),
//!   and a clamp to [0, 1] of a flushed value (it gives the value, 0 or 1);
//! * a value converted from an integer ([`Known::from_int`]);
//! * a constant: its flush is worked out here, as a constant.
//!
//! So `v_max3_f32` flushes its first result no more, nor does a minimum of
//! a maximum (`min(max(x, 0), 1)` written as two instructions) or a
//! median of a clamp.
//!
//! # A host that reads denormals as zeros
//!
//! Mac ([`Mac::host_daz`], `emit::Options::host_daz`, `VICTORY_HOST_DAZ=1`;
//! from the macbox-gdk fork, 97e8ef7, where it is part of its `fast_flush`).
//! Not exact on every host, so a switch of its own: it rests on what Apple
//! GPUs do with 32-bit denormals, measured on an M1 Max (`docs/macos.md`):
//!
//! * a float compare reads a denormal operand as a zero of its sign, so
//!   `x == 0.0` holds for zeros and denormals alike and the flush
//!   ([`Lower::ftz`]) is that compare and a select, not a test of the
//!   exponent bits;
//! * the host's minimum and maximum order their operands the same way and
//!   give an operand's own bits (a number where the other is a NaN), so
//!   [`Lower::max_min`] takes the operands as they are, fixes the sign
//!   where the host finds them equal (two zeros, or denormals it reads as
//!   zeros) and flushes the result once, instead of flushing both operands;
//! * add, subtract, multiply and multiply-add never give a denormal, so
//!   their results are noted as flushed ([`Known::flushed`]) and not flushed
//!   again by what reads them.
//!
//! None of that is assumed of a value the host's compiler may know
//! (`Module::maybe_constant`): it folds constants as IEEE numbers, and
//! `x * 1.0` to `x`. With [`Mac::fast_math`], a maximum with +0 (a minimum
//! with -0) is one compare with the smallest normal and a select. Off (the
//! default), every translation is the one without the switch.

use super::*;

/// 32-bit float exponent bits.
const EXP: u32 = 0x7F80_0000;

/// What the lowering knows of float values it made ([`Mac::fast_math`]).
#[derive(Default)]
pub(super) struct Known {
    /// Float casts of integer constants, by their bits.
    pub consts: Map<V, u32>,
    /// Values converted from integers (`v_cvt_f32_*`): +0, or finite and at
    /// least 1 in size.
    pub from_int: Set<V>,
    /// Values that are no denormal ([`Mac::fast_flush`]; the module notes).
    pub flushed: Set<V>,
    /// Minimums, maximums and medians made as the host's own
    /// ([`Mac::fast_minmax`], [`super::float_readers`]): what the exact
    /// form is made of, by the value written.
    pub bare: Map<Value, super::float_readers::Bare>,
    /// And the exact forms' bits made so far, by value and DXIL block.
    pub exact_at: Map<(Value, usize), V>,
    /// Who reads each value of the program, made on first use.
    pub readers: Option<super::float_readers::Readers>,
}

impl Lower<'_> {
    /// Notes that `f`, a float cast of `x`, is a constant where `x` is one.
    pub(super) fn note_float_const(&mut self, x: V, f: V) {
        if let Some(k) = self.s.m.int_value(x) {
            self.known.consts.insert(f, k as u32);
        }
    }

    /// Notes that `f` is a value converted from an integer (`v_cvt_f32_*`).
    pub(super) fn note_from_int(&mut self, f: V) {
        self.known.from_int.insert(f);
    }

    /// Whether values that are no denormal are noted: with
    /// [`Mac::fast_flush`], or with [`Mac::host_daz`], which rests on the
    /// same notes (the module notes, "A host that reads denormals as zeros").
    fn notes_flushed(&self) -> bool {
        self.x.mac.fast_flush || self.x.mac.host_daz
    }

    /// Notes that `f` is no denormal (the module notes, "Values known
    /// flushed"), with [`Mac::fast_flush`] or [`Mac::host_daz`].
    pub(super) fn note_flushed(&mut self, f: V) {
        if self.notes_flushed() {
            self.known.flushed.insert(f);
        }
    }

    /// [`Lower::ftz`] of a value known: itself, or a constant's flush as a
    /// constant; `None` otherwise, or without [`Mac::fast_flush`] and
    /// [`Mac::host_daz`].
    pub(super) fn ftz_known(&mut self, f: V) -> Option<V> {
        if !self.notes_flushed() {
            return None;
        }
        if self.known.flushed.contains(&f) || self.known.from_int.contains(&f) {
            return Some(f);
        }
        let k = *self.known.consts.get(&f)?;
        if k & EXP != 0 {
            self.known.flushed.insert(f);
            return Some(f);
        }
        let zero = self.s.m.i32(k & 0x8000_0000);
        let r = self.as_float(zero);
        self.known.flushed.insert(r);
        Some(r)
    }

    /// The output modifier `clamp` (DXIL `saturate`) of `f`: no denormal
    /// where `f` is none ([`Mac::fast_flush`]).
    pub(super) fn saturate_known(&mut self, f: V) -> V {
        let r = self.unary(7, f);
        if self.known.flushed.contains(&f) || self.known.from_int.contains(&f) {
            self.note_flushed(r);
        }
        r
    }

    /// The bits of a float constant operand, with [`Mac::fast_math`].
    fn known_bits(&self, v: V) -> Option<u32> {
        self.x
            .mac
            .fast_math
            .then(|| self.known.consts.get(&v).copied())
            .flatten()
    }

    /// Whether sources 0 and 1 of `inst` are one value: the same operand,
    /// the same modifiers, no DPP or SDWA, with [`Mac::fast_math`].
    pub(super) fn same_sources(&self, inst: &Inst) -> bool {
        self.x.mac.fast_math && self.one_source(inst)
    }

    /// [`Lower::same_sources`], whatever [`Mac::fast_math`] says.
    pub(super) fn one_source(&self, inst: &Inst) -> bool {
        let Fields::Valu(v) = &inst.fields else {
            return false;
        };
        let bit = |m: u8, k: u8| m >> k & 1;
        self.src0.is_none()
            && v.dpp.is_none()
            && v.sdwa.is_none()
            && v.src.len() >= 2
            && v.src[0] == v.src[1]
            && bit(v.abs, 0) == bit(v.abs, 1)
            && bit(v.neg, 0) == bit(v.neg, 1)
    }

    /// [`Lower::max_min`] where an operand makes part of it unnecessary (the
    /// module notes); `None`: as before.
    pub(super) fn max_min_known(&mut self, max: bool, a: V, b: V) -> Option<V> {
        if !self.x.mac.fast_math {
            return None;
        }
        let op = if max { 35 } else { 36 };
        if a == b {
            let f = self.ftz(a);
            return Some(self.binary(op, f, f));
        }
        // A constant that beats every denormal: positive for a maximum,
        // negative for a minimum (infinities included, NaNs not).
        let beats = |k: u32| {
            let size = k & 0x7FFF_FFFF;
            (0x0080_0000..=EXP).contains(&size) && (k >> 31 == 0) == max
        };
        // The operands keep their order (a NaN's payload is the host's choice).
        for constant_second in [true, false] {
            let (constant, other) = if constant_second { (b, a) } else { (a, b) };
            // Mac (`Mac::host_daz`, from macbox-gdk 97e8ef7): a maximum with
            // +0 (a minimum with -0) is the other operand where that is a
            // number past the zero's denormals, else the zero. One compare
            // and a select; the same on a host that reads denormals as
            // zeros and on one that does not (a denormal is below the
            // smallest normal either way, and a NaN fails the compare).
            if self.x.mac.host_daz && self.known_bits(constant) == Some(if max { 0 } else { 0x8000_0000 }) {
                let c = self.cur;
                let edge = self.s.m.f32(if max { 0x0080_0000 } else { 0x8080_0000 });
                let past = self.s.m.cmp(c, if max { pred::OGE } else { pred::OLE }, other, edge);
                return Some(self.s.m.select(c, past, other, constant));
            }
            let Some(k) = self.known_bits(constant).filter(|k| k & EXP != 0) else {
                continue;
            };
            let other = if beats(k) { other } else { self.ftz(other) };
            let (x, y) = if constant_second { (other, constant) } else { (constant, other) };
            return Some(self.binary(op, x, y));
        }
        None
    }

    /// [`Lower::legacy_mul`] where an operand decides it (the module notes);
    /// `None`: as before.
    pub(super) fn legacy_mul_known(&mut self, a: V, b: V) -> Option<V> {
        if !self.x.mac.fast_math {
            return None;
        }
        let zero_exp = |l: &Self, v: V| l.known_bits(v).is_some_and(|k| k & EXP == 0);
        if zero_exp(self, a) || zero_exp(self, b) {
            return Some(self.s.m.f32(0));
        }
        let positive_normal = |l: &Self, v: V| l.known_bits(v).is_some_and(|k| (0x0080_0000..EXP).contains(&k));
        let int = |l: &Self, v: V| l.known.from_int.contains(&v);
        if a == b || positive_normal(self, a) && int(self, b) || positive_normal(self, b) && int(self, a) {
            return Some(self.s.m.bin(self.cur, Bin::Mul, a, b));
        }
        None
    }
}
