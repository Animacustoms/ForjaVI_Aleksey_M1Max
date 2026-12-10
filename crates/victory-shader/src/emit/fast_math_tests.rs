//! The float shortcuts (`lower::fast_math`, `Options::fast_math`, after
//! notmytempo's `FAST_MATH`). A model of the lowering's minimum, maximum
//! and legacy multiply, with the host's choices left open, gives the same
//! bits with and without each shortcut over edge values; the translation
//! tests show where the shortcuts act and that elsewhere the translation is
//! the one without the switch, byte for byte.

use super::lower::{self, Mac};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{gfx10, io, ir, resource, structure};

// ---- the model ----

const EXP: u32 = 0x7F80_0000;
const SIGN: u32 = 0x8000_0000;
const MAGNITUDE: u32 = 0x7FFF_FFFF;

/// What the host may do where the lowering leaves it a choice: which of two
/// zeros (or two NaNs) its minimum or maximum gives, and whether it reads
/// denormals as zeros and flushes denormal results.
#[derive(Clone, Copy, Debug)]
struct Host {
    first_of_equal: bool,
    ftz: bool,
}

const HOSTS: [Host; 4] = [
    Host { first_of_equal: true, ftz: false },
    Host { first_of_equal: false, ftz: false },
    Host { first_of_equal: true, ftz: true },
    Host { first_of_equal: false, ftz: true },
];

fn is_nan(x: u32) -> bool {
    x & MAGNITUDE > EXP
}

fn ftz(x: u32) -> u32 {
    if x & EXP == 0 { x & SIGN } else { x }
}

impl Host {
    fn input(self, x: u32) -> f32 {
        f32::from_bits(if self.ftz { ftz(x) } else { x })
    }

    /// DXIL's FMax / FMin: the number where one operand is a NaN, the
    /// larger (smaller); of equal ones (two zeros) either.
    fn max_min(self, max: bool, a: u32, b: u32) -> u32 {
        let (x, y) = (self.input(a), self.input(b));
        let (a, b) = (x.to_bits(), y.to_bits());
        match (is_nan(a), is_nan(b)) {
            (true, true) => {
                if self.first_of_equal { a } else { b }
            }
            (true, false) => b,
            (false, true) => a,
            _ if x == y => {
                if self.first_of_equal { a } else { b }
            }
            _ => {
                if (x > y) == max { a } else { b }
            }
        }
    }

    fn mul(self, a: u32, b: u32) -> u32 {
        let r = (self.input(a) * self.input(b)).to_bits();
        if self.ftz { ftz(r) } else { r }
    }
}

/// `Lower::max_min` as it is without the switch.
fn max_min(h: Host, max: bool, a: u32, b: u32) -> u32 {
    let (a, b) = (ftz(a), ftz(b));
    let r = h.max_min(max, a, b);
    if (a | b) & MAGNITUDE == 0 {
        if max { a & b } else { a | b }
    } else {
        r
    }
}

/// `Lower::legacy_mul` as it is without the switch.
fn legacy_mul(h: Host, a: u32, b: u32) -> u32 {
    if a & EXP == 0 || b & EXP == 0 { 0 } else { h.mul(a, b) }
}

/// `Lower::max_min_known` where it applies (`constant`: which operand is a
/// known constant, 0 or 1), the way it writes the result.
fn max_min_known(h: Host, max: bool, a: u32, b: u32, constant: Option<usize>) -> Option<u32> {
    if constant.is_none() {
        return (a == b).then(|| {
            let f = ftz(a);
            h.max_min(max, f, f)
        });
    }
    let k = if constant == Some(1) { b } else { a };
    if k & EXP == 0 {
        return None;
    }
    let size = k & MAGNITUDE;
    let beats = (0x0080_0000..=EXP).contains(&size) && (k >> 31 == 0) == max;
    let other = if constant == Some(1) { a } else { b };
    let other = if beats { other } else { ftz(other) };
    Some(if constant == Some(1) { h.max_min(max, other, k) } else { h.max_min(max, k, other) })
}

/// `Lower::legacy_mul_known` where it applies: `constant` as above, `int`
/// whether the other operand is a value converted from an integer.
fn legacy_mul_known(h: Host, a: u32, b: u32, constant: Option<usize>, int: bool) -> Option<u32> {
    let k = constant.map(|c| if c == 1 { b } else { a });
    if k.is_some_and(|k| k & EXP == 0) {
        return Some(0);
    }
    let positive_normal = k.is_some_and(|k| (0x0080_0000..EXP).contains(&k));
    (a == b && constant.is_none() || positive_normal && int).then(|| h.mul(a, b))
}

/// Floats at the edges of the console's float mode: zeros, denormals,
/// the smallest normals, ordinary numbers, the largest, infinities, NaNs.
fn edges() -> Vec<u32> {
    let mut v = vec![
        0x0000_0000, 0x0000_0001, 0x0000_1234, 0x007F_FFFF, 0x0080_0000, 0x0080_0001,
        0x3F00_0000, 0x3F80_0000, 0x4000_0000, 0x3DCC_CCCD, 0x4B80_0000, 0x7F7F_FFFF,
        0x7F80_0000, 0x7FC0_0000, 0x7F80_0001, 0x7FFF_FFFF, 0x1F80_0000, 0x5F80_0000,
    ];
    let negative: Vec<u32> = v.iter().map(|x| x | SIGN).collect();
    v.extend(negative);
    v
}

/// What `v_cvt_f32_u32` / `v_cvt_f32_i32` give.
fn from_ints() -> Vec<u32> {
    let mut v: Vec<u32> = [0u32, 1, 2, 3, 255, 65_535, 65_536, 16_777_217, 0x7FFF_FFFF, u32::MAX]
        .iter()
        .map(|&n| (n as f32).to_bits())
        .collect();
    v.extend([0i32, -1, -2, -255, i32::MIN].iter().map(|&n| (n as f32).to_bits()));
    v
}

#[test]
fn a_minimum_or_maximum_with_a_known_operand_gives_the_same_bits() {
    let mut cases = 0;
    for h in HOSTS {
        for max in [false, true] {
            for &a in &edges() {
                if let Some(r) = max_min_known(h, max, a, a, None) {
                    assert_eq!(r, max_min(h, max, a, a), "{h:?} max={max} {a:#x} twice");
                    cases += 1;
                }
                for &b in &edges() {
                    for constant in [0, 1] {
                        if let Some(r) = max_min_known(h, max, a, b, Some(constant)) {
                            let want = max_min(h, max, a, b);
                            assert_eq!(r, want, "{h:?} max={max} {a:#x} {b:#x} constant {constant}");
                            cases += 1;
                        }
                    }
                }
            }
        }
    }
    assert!(cases > 4000, "{cases}");
}

#[test]
fn a_legacy_multiply_with_a_known_operand_gives_the_same_bits() {
    let mut cases = 0;
    let mut operands = edges();
    operands.extend(from_ints());
    for h in HOSTS {
        for &a in &operands {
            if let Some(r) = legacy_mul_known(h, a, a, None, false) {
                assert_eq!(r, legacy_mul(h, a, a), "{h:?} {a:#x} squared");
                cases += 1;
            }
            for &b in &operands {
                for constant in [0, 1] {
                    let int = from_ints().contains(if constant == 1 { &a } else { &b });
                    if let Some(r) = legacy_mul_known(h, a, b, Some(constant), int) {
                        let want = legacy_mul(h, a, b);
                        assert_eq!(r, want, "{h:?} {a:#x} * {b:#x} constant {constant} int {int}");
                        cases += 1;
                    }
                }
            }
        }
    }
    assert!(cases > 1000, "{cases}");
}

/// The model's shortcuts are not all of them: the constant cases do not
/// hold for operands the module notes leave out (so the rules are needed).
#[test]
fn the_rules_left_out_would_change_results() {
    let h = HOSTS[0];
    // A maximum with a negative constant still flushes the other operand.
    let (denormal, minus_one) = (0x0000_0001, 0xBF80_0000);
    assert_ne!(h.max_min(true, denormal, minus_one), max_min(h, true, denormal, minus_one));
    // A legacy multiply by a negative constant of a converted 0 is -0.
    assert_ne!(h.mul(minus_one, 0), legacy_mul(h, minus_one, 0));
    // An infinity times a converted 0 is a NaN, legacy +0.
    assert_ne!(h.mul(0x7F80_0000, 0), legacy_mul(h, 0x7F80_0000, 0));
    // A zero and the other zero: the fix-up decides.
    let host_first = Host { first_of_equal: true, ftz: false };
    assert_ne!(host_first.max_min(true, SIGN, 0), max_min(host_first, true, SIGN, 0));
}

// ---- translations ----

const S_ENDPGM: u32 = 0xBF81_0000;

/// VOP2 `op v<dst>, <src0>, v<src1>`.
const fn vop2(op: u32, dst: u32, src0: u32, src1: u32) -> u32 {
    op << 25 | dst << 17 | src1 << 9 | src0
}

const V_MUL_LEGACY_F32: u32 = 0x07;
const V_MIN_F32: u32 = 0x0F;
const V_MAX_F32: u32 = 0x10;
/// Source operands: VGPR n, the inline floats.
const fn vg(n: u32) -> u32 {
    256 + n
}
const ZERO: u32 = 128;
const HALF: u32 = 240;
const ONE: u32 = 242;
const MINUS_ONE: u32 = 243;
/// `v_cvt_f32_u32 v2, v1`.
const CVT_V2_V1: u32 = 0x7E04_0D01;
/// `v_max_f32 v0, v1, v1 clamp` (VOP3).
const MAX_V1_V1_CLAMP: [u32; 2] = [0xD510_8000, 0x101 | 0x101 << 9];

/// A one-thread compute program that copies four root constants (s0..s3)
/// into v1..v4, runs `body`, and stores v0 to a raw buffer, lowered with
/// `mac`.
fn lowered(body: &[u32], mac: Mac) -> lower::Lowered {
    let mut words = vec![0xBE85_0380, 0xF408_0202, 0xFA00_0000];
    words.extend((0..4u32).map(|i| 0x7E00_0200 | (i + 1) << 17 | i));
    words.extend_from_slice(body);
    words.extend_from_slice(&[0xE070_0000, 0x8002_0000, S_ENDPGM]);
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let root = |root, user_data, slot, sgprs| RootParam {
        root,
        table_offset_dwords: 0,
        sgprs,
        base_register: 0,
        user_data,
        slot,
    };
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 256,
        layout: vec![root(RootType::Constants, 0, 0, 4), root(RootType::Table, 4, 1, 1)],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 4,
            slot: 1,
        }],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 1 << 15 | 5 << 1,
            threads: [1, 1, 1],
        }),
        code,
    };
    let p = ir::build(&native.code, false, 256).unwrap();
    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let io = io::raise(&p, &native).unwrap();
    lower::lower(&lower::Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: vec![],
        outputs: vec![],
        prims: vec![],
        mesh_stride: 0,
        view_marks: false,
        atomic_locks: false,
        atomic_lock_rounds: false,
        atomic_umax: false,
        bias_as_gradients: false,
        narrow_waves: false,
        halves_local: Default::default(),
        mac,
        host_wave32: false,
    })
    .expect("lowers")
}

fn fast() -> Mac {
    Mac { fast_math: true, ..Mac::default() }
}

/// (instructions without the switch, with it, whether the DXIL differs).
fn compare(body: &[u32]) -> (usize, usize, bool) {
    let (off, on) = (lowered(body, Mac::default()), lowered(body, fast()));
    (off.shape.instructions, on.shape.instructions, off.dxil != on.dxil)
}

#[test]
fn the_test_programs_are_what_their_comments_say() {
    let text = |words: &[u32]| {
        let code: Vec<u8> = words.iter().chain(&[S_ENDPGM]).flat_map(|w| w.to_le_bytes()).collect();
        let insts = gfx10::decode(&code).expect("decodes");
        let n = insts.len() - 1;
        insts[..n].iter().map(|i| i.text(true)).collect::<Vec<_>>().join("\n")
    };
    assert_eq!(text(&[vop2(V_MUL_LEGACY_F32, 0, vg(1), 1)]), "v_mul_legacy_f32 v0, v1, v1");
    assert_eq!(text(&[vop2(V_MAX_F32, 0, ONE, 1)]), "v_max_f32 v0, 1.0, v1");
    assert_eq!(text(&[vop2(V_MIN_F32, 0, MINUS_ONE, 1)]), "v_min_f32 v0, -1.0, v1");
    assert_eq!(text(&[vop2(V_MUL_LEGACY_F32, 0, ZERO, 1)]), "v_mul_legacy_f32 v0, 0, v1");
    assert_eq!(text(&[CVT_V2_V1]), "v_cvt_f32_u32 v2, v1");
    assert_eq!(text(&[vop2(V_MUL_LEGACY_F32, 0, HALF, 2)]), "v_mul_legacy_f32 v0, 0.5, v2");
    assert_eq!(text(&MAX_V1_V1_CLAMP), "v_max_f32 v0, v1, v1 clamp");
}

#[test]
fn known_operands_take_fewer_instructions() {
    for (what, body) in [
        ("legacy square", vec![vop2(V_MUL_LEGACY_F32, 0, vg(1), 1)]),
        ("legacy by 0", vec![vop2(V_MUL_LEGACY_F32, 0, ZERO, 1)]),
        ("0.5 by a converted u32", vec![CVT_V2_V1, vop2(V_MUL_LEGACY_F32, 0, HALF, 2)]),
        ("max with 1.0", vec![vop2(V_MAX_F32, 0, ONE, 1)]),
        ("min with -1.0", vec![vop2(V_MIN_F32, 0, MINUS_ONE, 1)]),
        ("min with 1.0", vec![vop2(V_MIN_F32, 0, ONE, 1)]),
        ("saturate", MAX_V1_V1_CLAMP.to_vec()),
    ] {
        let (off, on, differs) = compare(&body);
        assert!(differs && on < off, "{what}: {off} -> {on}");
    }
    // A maximum with a positive constant also leaves the other operand's
    // flush out; a minimum with one keeps it.
    let (_, max_one, _) = compare(&[vop2(V_MAX_F32, 0, ONE, 1)]);
    let (_, min_one, _) = compare(&[vop2(V_MIN_F32, 0, ONE, 1)]);
    assert!(max_one < min_one, "{max_one} {min_one}");
}

#[test]
fn unknown_operands_translate_as_without_the_switch() {
    for (what, body) in [
        ("legacy", vec![vop2(V_MUL_LEGACY_F32, 0, vg(2), 1)]),
        ("max", vec![vop2(V_MAX_F32, 0, vg(2), 1)]),
        ("min", vec![vop2(V_MIN_F32, 0, vg(2), 1)]),
        // A negative constant times a converted integer: -0 for 0.
        ("-1.0 by a converted u32", vec![CVT_V2_V1, vop2(V_MUL_LEGACY_F32, 0, MINUS_ONE, 2)]),
        // A positive constant times what is not converted from an integer.
        ("0.5 by v1", vec![vop2(V_MUL_LEGACY_F32, 0, HALF, 1)]),
    ] {
        let (off, on, differs) = compare(&body);
        assert!(!differs && off == on, "{what}: {off} -> {on}");
    }
}

// ---- values known flushed (`Mac::fast_flush`) ----

fn denormal(x: u32) -> bool {
    x & EXP == 0 && x & MAGNITUDE != 0
}

/// What the module notes take as no denormal is none: the flush's result
/// (and the flush of it is itself), a minimum or maximum with or without the
/// shortcuts, a converted integer.
#[test]
fn values_taken_as_flushed_are_no_denormals() {
    for &x in &edges() {
        assert!(!denormal(ftz(x)) && ftz(ftz(x)) == ftz(x), "{x:#x}");
    }
    for &x in &from_ints() {
        assert!(!denormal(x), "{x:#x}");
    }
    for h in HOSTS {
        for max in [false, true] {
            for &a in &edges() {
                for &b in &edges() {
                    let r = max_min(h, max, a, b);
                    assert!(!denormal(r), "{h:?} max={max} {a:#x} {b:#x}: {r:#x}");
                    for constant in [None, Some(0), Some(1)] {
                        if let Some(r) = max_min_known(h, max, a, b, constant) {
                            assert!(!denormal(r), "{h:?} max={max} {a:#x} {b:#x} {constant:?}: {r:#x}");
                        }
                    }
                }
            }
        }
    }
}

const V_MAX3_V1_V2_V3: [u32; 2] = [0xD554_0000, 0x101 | 0x102 << 9 | 0x103 << 18];

fn flush() -> Mac {
    Mac { fast_flush: true, ..Mac::default() }
}

#[test]
fn the_flush_test_programs_are_what_their_comments_say() {
    let text = |words: &[u32]| {
        let code: Vec<u8> = words.iter().chain(&[S_ENDPGM]).flat_map(|w| w.to_le_bytes()).collect();
        let insts = gfx10::decode(&code).expect("decodes");
        let n = insts.len() - 1;
        insts[..n].iter().map(|i| i.text(true)).collect::<Vec<_>>().join("\n")
    };
    assert_eq!(text(&V_MAX3_V1_V2_V3), "v_max3_f32 v0, v1, v2, v3");
    assert_eq!(
        text(&[vop2(V_MAX_F32, 0, ZERO, 1), vop2(V_MIN_F32, 0, ONE, 0)]),
        "v_max_f32 v0, 0, v1\nv_min_f32 v0, 1.0, v0"
    );
}

#[test]
fn values_known_flushed_are_not_flushed_again() {
    let both = Mac { fast_math: true, ..flush() };
    for (what, body) in [
        ("max3", V_MAX3_V1_V2_V3.to_vec()),
        ("min of a max", vec![vop2(V_MAX_F32, 0, ZERO, 1), vop2(V_MIN_F32, 0, ONE, 0)]),
        ("max of a converted u32", vec![CVT_V2_V1, vop2(V_MAX_F32, 0, vg(1), 2)]),
    ] {
        let off = lowered(&body, Mac::default());
        let on = lowered(&body, flush());
        assert!(on.shape.instructions < off.shape.instructions, "{what}: {} -> {}", off.shape.instructions, on.shape.instructions);
        let fast = lowered(&body, fast());
        let all = lowered(&body, both);
        assert!(all.shape.instructions <= fast.shape.instructions.min(on.shape.instructions), "{what}");
    }
    // Nothing known: the translation without the switch.
    let body = [vop2(V_MAX_F32, 0, vg(2), 1)];
    assert_eq!(lowered(&body, flush()).dxil, lowered(&body, Mac::default()).dxil);
}

// ---- a host that reads denormals as zeros (`Mac::host_daz`) ----

/// `Lower::max_min_flushed` with `Mac::host_daz`: of operands the host
/// finds equal, their bits and-ed (max) or or-ed (min); else the host's
/// result, an operand's own bits (Apple GPUs return them unflushed).
fn max_min_tied(h: Host, max: bool, a: u32, b: u32) -> u32 {
    let (x, y) = (h.input(a), h.input(b));
    match (is_nan(a), is_nan(b)) {
        (true, _) => b,
        (false, true) => a,
        _ if x == y => {
            if max { a & b } else { a | b }
        }
        _ => {
            if (x > y) == max { a } else { b }
        }
    }
}

/// `Lower::max_min_known` of a maximum with +0 or a minimum with -0 with
/// `Mac::host_daz` (`constant`: which operand the zero is): the other where
/// it is past the zero's denormals, else the zero.
fn max_min_zero(max: bool, a: u32, b: u32, constant: usize) -> Option<u32> {
    let (k, other) = if constant == 1 { (b, a) } else { (a, b) };
    (k == if max { 0 } else { SIGN }).then(|| {
        let o = f32::from_bits(other);
        let past = if max { o >= f32::MIN_POSITIVE } else { o <= -f32::MIN_POSITIVE };
        if past { other } else { k }
    })
}

/// The sign fix-up by a float compare gives what the one on the bits gives
/// where no operand is a denormal (flushed operands), on any host.
#[test]
fn a_minimum_or_maximum_without_denormals_gives_the_same_bits() {
    let operands: Vec<u32> = edges().into_iter().filter(|x| x & EXP != 0 || x & MAGNITUDE == 0).collect();
    for h in HOSTS {
        for max in [false, true] {
            for &a in &operands {
                for &b in &operands {
                    let (got, want) = (max_min_tied(h, max, a, b), max_min(h, max, a, b));
                    assert!(got == want || is_nan(got) && is_nan(want), "{h:?} max={max} {a:#x} {b:#x}");
                }
            }
        }
    }
}

/// On a host that reads denormals as zeros, the minimum or maximum of the
/// operands as they are, flushed once, is that of the flushed operands.
#[test]
fn a_minimum_or_maximum_on_a_host_reading_denormals_as_zeros_gives_the_same_bits() {
    let mut cases = 0;
    for h in HOSTS.into_iter().filter(|h| h.ftz) {
        for max in [false, true] {
            for &a in &edges() {
                for &b in &edges() {
                    let (got, want) = (ftz_by_compare(h, max_min_tied(h, max, a, b)), max_min(h, max, a, b));
                    assert!(got == want || is_nan(got) && is_nan(want), "{h:?} max={max} {a:#x} {b:#x}");
                    cases += 1;
                }
            }
        }
    }
    assert!(cases > 4000, "{cases}");
}

/// `Lower::ftz` with `Mac::host_daz`: a zero of its sign where the host
/// finds the value equal to zero.
fn ftz_by_compare(h: Host, x: u32) -> u32 {
    if h.input(x) == 0.0 { x & SIGN } else { x }
}

/// The flush by a compare is the flush on the bits on a host that reads
/// denormals as zeros. A host that keeps them keeps them there: why the
/// switch is one, and never on by itself.
#[test]
fn the_flush_by_a_compare_needs_a_host_reading_denormals_as_zeros() {
    for h in HOSTS.into_iter().filter(|h| h.ftz) {
        for &x in &edges() {
            assert_eq!(ftz_by_compare(h, x), ftz(x), "{h:?} {x:#x}");
        }
    }
    let keeps = Host { first_of_equal: true, ftz: false };
    assert_ne!(ftz_by_compare(keeps, 0x0000_0001), ftz(0x0000_0001));
    // And only such a host's product of two normals is never a denormal.
    let (small, half) = (0x0080_0000, 0x3F00_0000);
    assert!(denormal(keeps.mul(small, half)));
    for h in HOSTS.into_iter().filter(|h| h.ftz) {
        assert!(!denormal(h.mul(small, half)), "{h:?}");
    }
}

#[test]
fn a_maximum_with_zero_is_the_other_past_the_denormals() {
    let mut cases = 0;
    for h in HOSTS {
        for max in [false, true] {
            for &a in &edges() {
                for &b in &edges() {
                    for constant in [0, 1] {
                        if let Some(got) = max_min_zero(max, a, b, constant) {
                            let want = max_min(h, max, a, b);
                            assert_eq!(got, want, "{h:?} max={max} {a:#x} {b:#x} constant {constant}");
                            assert!(!denormal(got));
                            cases += 1;
                        }
                    }
                }
            }
        }
    }
    assert!(cases > 500, "{cases}");
}

fn daz() -> Mac {
    Mac { host_daz: true, ..Mac::default() }
}

#[test]
fn a_host_reading_denormals_as_zeros_takes_fewer_instructions() {
    for (what, body) in [
        ("max", vec![vop2(V_MAX_F32, 0, vg(2), 1)]),
        ("min", vec![vop2(V_MIN_F32, 0, vg(2), 1)]),
        ("max3", V_MAX3_V1_V2_V3.to_vec()),
        ("min of a max", vec![vop2(V_MAX_F32, 0, ZERO, 1), vop2(V_MIN_F32, 0, ONE, 0)]),
    ] {
        let (off, on) = (lowered(&body, Mac::default()), lowered(&body, daz()));
        assert!(on.shape.instructions < off.shape.instructions, "{what}: {} -> {}", off.shape.instructions, on.shape.instructions);
        // No more than the notes of flushed values alone save.
        let noted = lowered(&body, flush());
        assert!(on.shape.instructions <= noted.shape.instructions, "{what}: {} -> {}", noted.shape.instructions, on.shape.instructions);
    }
    // With the shortcuts, a maximum with 0 is a compare and a select.
    let body = [vop2(V_MAX_F32, 0, ZERO, 1)];
    let (shortcuts, both) = (lowered(&body, fast()), lowered(&body, Mac { fast_math: true, ..daz() }));
    assert!(both.shape.instructions < shortcuts.shape.instructions, "{} -> {}", shortcuts.shape.instructions, both.shape.instructions);
}

/// Off, the switch changes nothing: the older switches' translations are
/// the ones they were (each of them with and without the others).
#[test]
fn without_the_host_switch_translations_are_as_before() {
    let body = [vop2(V_MAX_F32, 0, vg(2), 1)];
    assert_eq!(lowered(&body, flush()).dxil, lowered(&body, Mac::default()).dxil);
    assert_ne!(lowered(&body, daz()).dxil, lowered(&body, Mac::default()).dxil);
}

// ---- a minimum, maximum or median as the host's own (`Mac::fast_minmax`) ----

const V_ADD_F32: u32 = 0x03;
/// `v_mov_b32 v<dst>, v<src>`.
const fn mov(dst: u32, src: u32) -> u32 {
    0x7E00_0200 | dst << 17 | vg(src)
}
/// VOP3 `op v5, v1, v2, v3` (`clamp`: the output modifier).
const fn vop3_v5(op: u32, clamp: bool) -> [u32; 2] {
    [0xD400_0005 | op << 16 | (clamp as u32) << 15, 0x101 | 0x102 << 9 | 0x103 << 18]
}
const V_MIN3_F32: u32 = 0x151;
const V_MAX3_F32: u32 = 0x154;
const V_MED3_F32: u32 = 0x157;
const V_FMA_F32: u32 = 0x14B;
/// `v_max_f32 v5, v1, v1 clamp` (VOP3): the title's saturate.
const SATURATE_V5: [u32; 2] = [0xD510_8005, 0x101 | 0x101 << 9];
/// `v_add_f32 v0, v5, v4`: a float reader of v5 whose result is stored.
const ADD_V0_V5_V4: u32 = vop2(V_ADD_F32, 0, vg(5), 4);
/// `v_cmpx_lt_f32 v1, v2` (VOPC): EXEC narrowed in the middle of a block.
const CMPX_LT_V1_V2: u32 = 0x7C00_0000 | 0x11 << 17 | 2 << 9 | vg(1);

/// The switch on a host that reads denormals as zeros, which it needs.
fn own() -> Mac {
    Mac { fast_minmax: true, ..daz() }
}

/// Programs whose minimum, maximum or median (into v5) only a float add
/// reads, and the least instructions the switch must save in each.
fn float_read() -> Vec<(&'static str, Vec<u32>, usize)> {
    let then_add = |words: &[u32]| words.iter().copied().chain([ADD_V0_V5_V4]).collect::<Vec<u32>>();
    vec![
        ("max", then_add(&[vop2(V_MAX_F32, 5, vg(1), 2)]), 6),
        ("min", then_add(&[vop2(V_MIN_F32, 5, vg(1), 2)]), 6),
        ("max3", then_add(&vop3_v5(V_MAX3_F32, false)), 12),
        ("min3", then_add(&vop3_v5(V_MIN3_F32, false)), 12),
        ("med3", then_add(&vop3_v5(V_MED3_F32, false)), 20),
        ("saturate", then_add(&SATURATE_V5), 4),
    ]
}

#[test]
fn the_minimum_and_maximum_test_programs_are_what_their_comments_say() {
    let text = |words: &[u32]| {
        let code: Vec<u8> = words.iter().chain(&[S_ENDPGM]).flat_map(|w| w.to_le_bytes()).collect();
        let insts = gfx10::decode(&code).expect("decodes");
        let n = insts.len() - 1;
        insts[..n].iter().map(|i| i.text(true)).collect::<Vec<_>>().join("\n")
    };
    assert_eq!(text(&[vop2(V_MAX_F32, 5, vg(1), 2)]), "v_max_f32 v5, v1, v2");
    assert_eq!(text(&[ADD_V0_V5_V4]), "v_add_f32 v0, v5, v4");
    assert_eq!(text(&[mov(6, 5)]), "v_mov_b32 v6, v5");
    assert_eq!(text(&vop3_v5(V_MAX3_F32, false)), "v_max3_f32 v5, v1, v2, v3");
    assert_eq!(text(&vop3_v5(V_MIN3_F32, false)), "v_min3_f32 v5, v1, v2, v3");
    assert_eq!(text(&vop3_v5(V_MED3_F32, false)), "v_med3_f32 v5, v1, v2, v3");
    assert_eq!(text(&vop3_v5(V_FMA_F32, false)), "v_fma_f32 v5, v1, v2, v3");
    assert_eq!(text(&SATURATE_V5), "v_max_f32 v5, v1, v1 clamp");
    assert_eq!(text(&[CMPX_LT_V1_V2]), "v_cmpx_lt_f32 exec, v1, v2");
}

/// Off, every translation is the one it was, byte for byte: by itself the
/// switch changes nothing either (it rests on `host_daz`), nor with the
/// shortcuts of `fast_math` alone.
#[test]
fn without_a_host_reading_denormals_as_zeros_the_minimum_and_maximum_switch_changes_nothing() {
    for (what, body, _) in float_read() {
        let alone = Mac { fast_minmax: true, ..Mac::default() };
        assert_eq!(lowered(&body, alone).dxil, lowered(&body, Mac::default()).dxil, "{what}");
        let with_shortcuts = Mac { fast_minmax: true, ..fast() };
        assert_eq!(lowered(&body, with_shortcuts).dxil, lowered(&body, fast()).dxil, "{what}");
    }
}

/// On, a result only float arithmetic reads is the host's operation alone,
/// with or without `fast_math`.
#[test]
fn a_minimum_maximum_or_median_only_floats_read_takes_fewer_instructions() {
    for (what, body, least) in float_read() {
        let (off, on) = (lowered(&body, daz()).shape.instructions, lowered(&body, own()).shape.instructions);
        assert!(on + least <= off, "{what}: {off} -> {on}");
        let shortcuts = Mac { fast_math: true, ..daz() };
        let (off, on) = (
            lowered(&body, shortcuts).shape.instructions,
            lowered(&body, Mac { fast_minmax: true, ..shortcuts }).shape.instructions,
        );
        assert!(on < off, "{what} with the shortcuts: {off} -> {on}");
    }
    // The operation itself is all that is left: a median is four of them,
    // a maximum of three two, a maximum one, a value with itself none.
    // Counted against programs that read the same registers: a maximum is
    // as long as a sum, one of three one instruction more than a
    // multiply-add, a median three more, a saturate the clamp alone.
    let count = |words: &[u32]| {
        let body: Vec<u32> = words.iter().copied().chain([ADD_V0_V5_V4]).collect();
        lowered(&body, own()).shape.instructions
    };
    assert_eq!(count(&[vop2(V_MAX_F32, 5, vg(1), 2)]), count(&[vop2(V_ADD_F32, 5, vg(1), 2)]));
    assert_eq!(count(&[vop2(V_MIN_F32, 5, vg(1), 2)]), count(&[vop2(V_ADD_F32, 5, vg(1), 2)]));
    let fma = count(&vop3_v5(V_FMA_F32, false));
    assert_eq!(count(&vop3_v5(V_MAX3_F32, false)), fma + 1);
    assert_eq!(count(&vop3_v5(V_MIN3_F32, false)), fma + 1);
    assert_eq!(count(&vop3_v5(V_MED3_F32, false)), fma + 3);
    assert_eq!(count(&SATURATE_V5), count(&[mov(5, 1)]) + 1);
}

/// A result whose bits something reads keeps the exact form: stored as it
/// is, or moved as well as added.
#[test]
fn a_minimum_or_maximum_whose_bits_are_read_translates_as_without_the_switch() {
    for (what, body) in [
        ("stored", vec![vop2(V_MAX_F32, 0, vg(1), 2)]),
        ("max3 stored", V_MAX3_V1_V2_V3.to_vec()),
        ("added and moved", vec![vop2(V_MAX_F32, 5, vg(1), 2), ADD_V0_V5_V4, mov(0, 5)]),
        ("moved, then added", vec![vop2(V_MIN_F32, 5, vg(1), 2), mov(6, 5), ADD_V0_V5_V4]),
    ] {
        assert_eq!(lowered(&body, own()).dxil, lowered(&body, daz()).dxil, "{what}");
    }
}

/// An instruction that overwrites the register under a narrowed EXEC keeps
/// the old value in the lanes left out: it gets the exact form's bits, made
/// where it reads them, next to the host's operation the add reads.
#[test]
fn a_lane_that_keeps_a_minimum_or_maximum_under_exec_gets_the_exact_bits() {
    // v5 = max(v1, v2); v0 = v5 + v4; EXEC narrowed; v5 = v3 (the lanes left
    // out keep the maximum); v0 = v5.
    let body = [vop2(V_MAX_F32, 5, vg(1), 2), ADD_V0_V5_V4, CMPX_LT_V1_V2, mov(5, 3), mov(0, 5)];
    let (off, on) = (lowered(&body, daz()), lowered(&body, own()));
    // The exact form is still there, and the host's maximum for the add.
    assert_eq!(on.shape.instructions, off.shape.instructions + 1);
    // Without the narrowing nothing keeps it (v0 = v0 + v5 after the
    // move): the host's maximum alone.
    let body = [vop2(V_MAX_F32, 5, vg(1), 2), ADD_V0_V5_V4, mov(5, 3), vop2(V_ADD_F32, 0, vg(0), 5)];
    let (off, on) = (lowered(&body, daz()), lowered(&body, own()));
    assert!(on.shape.instructions + 6 <= off.shape.instructions, "{} -> {}", off.shape.instructions, on.shape.instructions);
}

/// How instructions read a register: as a float operand, as what it held
/// before they wrote it, or by its bits.
#[test]
fn readers_are_told_apart_by_how_they_take_the_value() {
    use crate::ir::Reg;
    use lower::{FloatRead as Read, float_op, read_kind};
    let words = [
        vop2(V_MAX_F32, 5, vg(1), 2),
        ADD_V0_V5_V4,
        mov(6, 5),
        vop2(V_ADD_F32, 5, vg(1), 2),
        vop2(V_MUL_LEGACY_F32, 5, vg(5), 5),
        S_ENDPGM,
    ];
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let p = ir::build(&code, false, 256).expect("builds");
    let insts = &p.blocks[0].insts;
    let names: Vec<&str> = insts.iter().map(|i| i.name()).collect();
    assert_eq!(names[..5], ["v_max_f32", "v_add_f32", "v_mov_b32", "v_add_f32", "v_mul_legacy_f32"]);
    // The add takes v5 as a float and v0 only as what it overwrites.
    assert_eq!(read_kind(&insts[1], Reg::V(5)), Read::Float);
    assert_eq!(read_kind(&insts[1], Reg::V(0)), Read::Kept);
    // A move takes the bits.
    assert_eq!(read_kind(&insts[2], Reg::V(5)), Read::Bits);
    // An add into v5 from other registers only overwrites it.
    assert_eq!(read_kind(&insts[3], Reg::V(5)), Read::Kept);
    // A legacy multiply of v5 with itself into v5 reads it as a float.
    assert_eq!(read_kind(&insts[4], Reg::V(5)), Read::Float);
    for name in ["v_add_f32", "v_fmac_f32", "v_mul_legacy_f32", "v_med3_f32", "v_cmp_lt_f32", "v_cmpx_nge_f32", "v_cvt_i32_f32", "v_rcp_f32"] {
        assert!(float_op(name), "{name}");
    }
    for name in ["v_mov_b32", "v_cndmask_b32", "v_cmp_class_f32", "v_cmp_lt_f16", "v_cmp_lt_i32", "v_cvt_f16_f32", "v_and_b32", "v_fma_mix_f32"] {
        assert!(!float_op(name), "{name}");
    }
}
