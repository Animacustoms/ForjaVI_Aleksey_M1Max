//! A whole list's native copy as ring records (#35, step 3): what the PE
//! side would push in place of the D3D12 list once memory coherence is
//! settled (step 2). The game encodes and counts (`VICTORY_METAL_NATIVE_EXEC`);
//! `examples/native_list.rs` runs the records under Wine.

use crate::{Binding, BufferCopy, IndirectCall, Record, ValueWrite};

/// `kIRDescriptorHeapBindPoint`, `kIRSamplerHeapBindPoint`,
/// `kIRArgumentBufferBindPoint` (metal_irconverter_runtime.h).
pub const HEAP_INDEX: u32 = 0;
pub const SAMPLER_INDEX: u32 = 1;
pub const TOP_LEVEL_INDEX: u32 = 2;

/// One recorded command of a list, as the encoder takes it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ListOp {
    /// A dispatch of native pipeline `pipeline` (converted by Metal Shader
    /// Converter; its threadgroup size is the reflection's), with its
    /// top-level argument buffer at GPU address `args`.
    Dispatch { pipeline: u32, groups: [u32; 3], args: u64 },
    /// An indirect dispatch of one record at title address `record`: the
    /// run of them up to the next barrier is clamped by one kernel
    /// (`Cmd::ClampIndirectRun`, #32) at the run's start, into `Env::scratch`.
    DispatchIndirect { pipeline: u32, record: u64, args: u64 },
    /// A title buffer copy or move, in the list's order (`Cmd::CopyBuffers`,
    /// #28; consecutive ones go in one record).
    Copy(BufferCopy),
    /// A UAV barrier.
    Barrier,
}

/// Why a list was not encoded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refused {
    /// An indirect record in no buffer `title` knows.
    Record = 0,
    /// An argument buffer in no buffer `locate` knows.
    Unlocated = 1,
    /// A list with no dispatch, copy or value write.
    Empty = 2,
    /// More indirect dispatches than the scratch room holds (or none).
    Scratch = 3,
}

/// Where clamped indirect records go: buffer, offset, bytes (12 a call,
/// 16-byte aligned).
#[derive(Clone, Copy, Debug)]
pub struct Scratch {
    pub buffer: u32,
    pub offset: u64,
    pub len: u64,
}

/// What the encoder binds around a list.
#[derive(Clone, Copy, Debug, Default)]
pub struct Env {
    pub heaps: Heaps,
    pub scratch: Option<Scratch>,
    /// Dispatches are held to this many groups in x (VIctory's clamp).
    pub widest: u32,
}

/// `kind` of a dispatch record for the clamp.
const DISPATCH: u32 = 2;
const CLAMPED: u64 = 16;

/// The descriptor heaps' native buffers, bound for shaders that index them
/// directly (top-level tables reach them through GPU addresses anyway).
#[derive(Clone, Copy, Debug, Default)]
pub struct Heaps {
    pub resources: Option<(u32, u64)>,
    pub samplers: Option<(u32, u64)>,
}

/// The records of `ops`, in order, then the list's bottom-of-pipe value
/// `writes` (`Cmd::WriteValues`, #26) after a barrier. `args` maps an argument buffer's GPU
/// address, `title` an indirect record's title address, to a buffer id and
/// offset. Barriers at the start, at the end and doubled are dropped (a
/// commit orders the work around the list); each run of indirect dispatches
/// between barriers is clamped at the run's start.
pub fn records(
    ops: &[ListOp],
    writes: &[ValueWrite],
    env: Env,
    args: impl Fn(u64) -> Option<(u32, u64)>,
    title: impl Fn(u64) -> Option<(u32, u64)>,
) -> Result<Vec<Record>, Refused> {
    let mut out = Vec::with_capacity(ops.len() + 4);
    let mut used = 0u64;
    let mut dispatched = false;
    for segment in ops.split(|op| *op == ListOp::Barrier) {
        if segment.is_empty() {
            continue;
        }
        let mut calls = Vec::new();
        let mut dests = Vec::new();
        for op in segment {
            if let ListOp::DispatchIndirect { record, .. } = *op {
                let (buffer, offset) = title(record).ok_or(Refused::Record)?;
                let s = env.scratch.ok_or(Refused::Scratch)?;
                if used + CLAMPED > s.len {
                    return Err(Refused::Scratch);
                }
                let dest = Binding { buffer: s.buffer, index: 0, offset: s.offset + used };
                used += CLAMPED;
                calls.push(IndirectCall { kind: DISPATCH, args: Binding { buffer, index: 0, offset }, dest });
                dests.push(dest);
            }
        }
        if dispatched {
            out.push(Record::barrier());
        }
        if !calls.is_empty() {
            out.push(Record::clamp_indirect_run(env.widest, &calls));
        }
        let mut dests = dests.into_iter();
        let mut copies = Vec::new();
        for op in segment {
            let (pipeline, at) = match *op {
                ListOp::Dispatch { pipeline, args: a, .. } | ListOp::DispatchIndirect { pipeline, args: a, .. } => (pipeline, a),
                ListOp::Copy(c) => {
                    copies.push(c);
                    dispatched = true;
                    continue;
                }
                ListOp::Barrier => continue,
            };
            if !copies.is_empty() {
                out.push(Record::copy_buffers(&copies));
                copies.clear();
            }
            let (buffer, offset) = args(at).ok_or(Refused::Unlocated)?;
            let mut binds = Vec::with_capacity(3);
            for (index, h) in [(HEAP_INDEX, env.heaps.resources), (SAMPLER_INDEX, env.heaps.samplers)] {
                if let Some((buffer, offset)) = h {
                    binds.push(Binding { buffer, index, offset });
                }
            }
            binds.push(Binding { buffer, index: TOP_LEVEL_INDEX, offset });
            out.push(match *op {
                ListOp::Dispatch { groups, .. } => Record::dispatch(pipeline, groups, [0; 3], &binds, 0, &[]),
                _ => {
                    let d = dests.next().expect("one clamped copy per indirect dispatch");
                    Record::dispatch_indirect(pipeline, [0; 3], d, &binds, 0, &[])
                }
            });
            dispatched = true;
        }
        if !copies.is_empty() {
            out.push(Record::copy_buffers(&copies));
        }
    }
    if !writes.is_empty() {
        if dispatched {
            out.push(Record::barrier());
        }
        out.push(Record::write_values(writes));
        dispatched = true;
    }
    if !dispatched {
        return Err(Refused::Empty);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Cmd, decode};

    const BASE: u64 = 0x1_0000_0000;

    fn locate(gpu: u64) -> Option<(u32, u64)> {
        (BASE..BASE + 0x1000).contains(&gpu).then(|| (7, gpu - BASE))
    }

    fn dispatch(args: u64) -> ListOp {
        ListOp::Dispatch { pipeline: 3, groups: [2, 1, 1], args }
    }

    fn env() -> Env {
        Env {
            heaps: Heaps { resources: Some((9, 0)), samplers: None },
            scratch: Some(Scratch { buffer: 5, offset: 256, len: 32 }),
            widest: 1 << 20,
        }
    }

    fn title(addr: u64) -> Option<(u32, u64)> {
        (0x5000..0x6000).contains(&addr).then(|| (8, addr - 0x5000))
    }

    fn decoded(r: &[Record]) -> Vec<Vec<u8>> {
        r.iter().map(Record::encoded).collect()
    }

    #[test]
    fn dispatches_bind_the_top_level_buffer_and_keep_inner_barriers() {
        let ops = [ListOp::Barrier, dispatch(BASE + 64), ListOp::Barrier, ListOp::Barrier, dispatch(BASE + 128), ListOp::Barrier];
        let r = records(&ops, &[], env(), locate, title).unwrap();
        let bytes = decoded(&r);
        let cmds: Vec<_> = bytes.iter().map(|b| decode(b).unwrap().0.unwrap()).collect();
        assert_eq!(cmds.len(), 3);
        match &cmds[0] {
            Cmd::Dispatch { pipeline: 3, groups: [2, 1, 1], threads: [0, 0, 0], buffers, .. } => {
                let b: Vec<_> = buffers.iter().collect();
                assert_eq!(
                    b,
                    [
                        Binding { buffer: 9, index: HEAP_INDEX, offset: 0 },
                        Binding { buffer: 7, index: TOP_LEVEL_INDEX, offset: 64 },
                    ]
                );
            }
            c => panic!("{c:?}"),
        }
        assert_eq!(cmds[1], Cmd::Barrier);
        assert!(matches!(&cmds[2], Cmd::Dispatch { .. }));
    }

    #[test]
    fn indirect_runs_are_clamped_at_their_start() {
        let ind = |record| ListOp::DispatchIndirect { pipeline: 4, record, args: BASE + 32 };
        let ops = [dispatch(BASE), ind(0x5010), ind(0x5020), ListOp::Barrier, ind(0x5100)];
        let mut e = env();
        e.scratch = Some(Scratch { buffer: 5, offset: 256, len: 48 });
        let r = records(&ops, &[], e, locate, title).unwrap();
        let bytes = decoded(&r);
        let cmds: Vec<_> = bytes.iter().map(|b| decode(b).unwrap().0.unwrap()).collect();
        let kinds: Vec<_> = cmds
            .iter()
            .map(|c| match c {
                Cmd::ClampIndirectRun { calls, .. } => format!("clamp{}", calls.len()),
                Cmd::Dispatch { .. } => "d".into(),
                Cmd::DispatchIndirect { .. } => "i".into(),
                Cmd::Barrier => "b".into(),
                c => format!("{c:?}"),
            })
            .collect();
        assert_eq!(kinds, ["clamp2", "d", "i", "i", "b", "clamp1", "i"]);
        let Cmd::ClampIndirectRun { widest, calls } = &cmds[0] else { unreachable!() };
        assert_eq!(*widest, 1 << 20);
        let c: Vec<_> = calls.iter().collect();
        assert_eq!((c[0].kind, c[0].args.buffer, c[0].args.offset, c[0].dest.offset), (2, 8, 0x10, 256));
        assert_eq!((c[1].args.offset, c[1].dest.offset), (0x20, 272));
        let Cmd::DispatchIndirect { indirect, threads: [0, 0, 0], .. } = &cmds[3] else { panic!() };
        assert_eq!((indirect.buffer, indirect.offset), (5, 272));
        let Cmd::DispatchIndirect { indirect, .. } = &cmds[6] else { panic!() };
        assert_eq!(indirect.offset, 288);
    }

    #[test]
    fn copies_keep_their_place_and_writes_come_last() {
        let copy = |len| ListOp::Copy(BufferCopy { src: 1, dst: 2, src_offset: 0, dst_offset: 64, len, overlapping: false });
        let w = ValueWrite { buffer: 2, bytes: 4, offset: 8, value: 9 };
        let ops = [copy(4), copy(8), dispatch(BASE), copy(12), ListOp::Barrier, copy(16)];
        let r = records(&ops, &[w], env(), locate, title).unwrap();
        let bytes = decoded(&r);
        let kinds: Vec<_> = bytes
            .iter()
            .map(|b| match decode(b).unwrap().0.unwrap() {
                Cmd::CopyBuffers { copies } => format!("c{}", copies.len()),
                Cmd::Dispatch { .. } => "d".into(),
                Cmd::Barrier => "b".into(),
                Cmd::WriteValues { writes } => format!("w{}", writes.len()),
                c => format!("{c:?}"),
            })
            .collect();
        assert_eq!(kinds, ["c2", "d", "c1", "b", "c1", "b", "w1"]);
        // Copies or writes alone make a list.
        assert_eq!(records(&[copy(4)], &[], env(), locate, title).unwrap().len(), 1);
        assert_eq!(records(&[ListOp::Barrier], &[w], env(), locate, title).unwrap().len(), 1);
    }

    #[test]
    fn unlocated_overfull_and_empty_lists_are_refused() {
        let ind = |record| ListOp::DispatchIndirect { pipeline: 4, record, args: BASE };
        assert_eq!(records(&[ind(0x10)], &[], env(), locate, title).err(), Some(Refused::Record));
        assert_eq!(records(&[ind(0x5000), ind(0x5000), ind(0x5000)], &[], env(), locate, title).err(), Some(Refused::Scratch));
        assert_eq!(records(&[dispatch(0x10)], &[], env(), locate, title).err(), Some(Refused::Unlocated));
        assert_eq!(records(&[ListOp::Barrier], &[], env(), locate, title).err(), Some(Refused::Empty));
    }
}
