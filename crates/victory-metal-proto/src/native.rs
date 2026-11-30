//! A whole list's native copy as ring records (#35, step 3): what the PE
//! side would push in place of the D3D12 list once memory coherence is
//! settled (step 2). The game encodes and counts (`VICTORY_METAL_NATIVE_EXEC`);
//! `examples/native_list.rs` runs the records under Wine.

use crate::{Binding, Record};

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
    /// An indirect dispatch (not encoded yet: it needs the clamp, #32).
    DispatchIndirect,
    /// A UAV barrier.
    Barrier,
}

/// Why a list was not encoded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refused {
    /// An indirect dispatch.
    Indirect = 0,
    /// An argument buffer in no buffer `locate` knows.
    Unlocated = 1,
    /// A list with no dispatch.
    Empty = 2,
}

/// The descriptor heaps' native buffers, bound for shaders that index them
/// directly (top-level tables reach them through GPU addresses anyway).
#[derive(Clone, Copy, Debug, Default)]
pub struct Heaps {
    pub resources: Option<(u32, u64)>,
    pub samplers: Option<(u32, u64)>,
}

/// The records of `ops`, in order; `locate` maps a GPU address to its
/// buffer id and offset. Barriers at the start, at the end and doubled are
/// dropped (a commit orders the work around the list).
pub fn records(
    ops: &[ListOp],
    heaps: Heaps,
    locate: impl Fn(u64) -> Option<(u32, u64)>,
) -> Result<Vec<Record>, Refused> {
    let mut out = Vec::with_capacity(ops.len());
    let mut barrier = false;
    for op in ops {
        match *op {
            ListOp::Dispatch { pipeline, groups, args } => {
                let (buffer, offset) = locate(args).ok_or(Refused::Unlocated)?;
                if barrier {
                    out.push(Record::barrier());
                    barrier = false;
                }
                let mut binds = Vec::with_capacity(3);
                for (index, at) in [(HEAP_INDEX, heaps.resources), (SAMPLER_INDEX, heaps.samplers)] {
                    if let Some((buffer, offset)) = at {
                        binds.push(Binding { buffer, index, offset });
                    }
                }
                binds.push(Binding { buffer, index: TOP_LEVEL_INDEX, offset });
                out.push(Record::dispatch(pipeline, groups, [0; 3], &binds, 0, &[]));
            }
            ListOp::DispatchIndirect => return Err(Refused::Indirect),
            ListOp::Barrier => barrier = !out.is_empty(),
        }
    }
    if out.is_empty() {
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

    #[test]
    fn dispatches_bind_the_top_level_buffer_and_keep_inner_barriers() {
        let ops = [ListOp::Barrier, dispatch(BASE + 64), ListOp::Barrier, ListOp::Barrier, dispatch(BASE + 128), ListOp::Barrier];
        let heaps = Heaps { resources: Some((9, 0)), samplers: None };
        let r = records(&ops, heaps, locate).unwrap();
        assert_eq!(r.len(), 3);
        let cmds: Vec<_> = r.iter().map(|r| r.encoded()).collect();
        let cmds: Vec<_> = cmds.iter().map(|b| decode(b).unwrap().0.unwrap()).collect();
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
    fn indirect_unlocated_and_empty_lists_are_refused() {
        assert_eq!(records(&[dispatch(BASE), ListOp::DispatchIndirect], Heaps::default(), locate).err(), Some(Refused::Indirect));
        assert_eq!(records(&[dispatch(0x10)], Heaps::default(), locate).err(), Some(Refused::Unlocated));
        assert_eq!(records(&[ListOp::Barrier], Heaps::default(), locate).err(), Some(Refused::Empty));
    }
}
