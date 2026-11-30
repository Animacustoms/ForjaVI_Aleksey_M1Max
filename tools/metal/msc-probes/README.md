# MSC probes (typed buffers, per-stage b0, static samplers)

BINDING_SYNC.md §4 probes 2 and 6. Results are in BINDING_SYNC.md §8.

HLSL in `hlsl/` is compiled with D3DMetal's dxcompiler (through the `dxc-d3dmetal` helper), converted with the `libmetalirconverter.dylib` D3DMetal ships (no separate Metal Shader Converter install), and run on the GPU.

```bash
WINE=<crossover wine> VICTORY_HELPER_DXC=<dxc-d3dmetal> tools/metal/msc-probes/run.sh [typed] [stages]
SHOW_REFLECTION=1 ...      # prints the static-sampler shader's reflection JSON
DUMP=1 ... typed           # prints the first words the typed reads returned
```

Knobs used to rule out other encodings of the typed-buffer misalignment: `FIELD_SHIFT`, `FIELD_BYTES`, `NO_VIEW_ID`, `NO_TYPED_BIT`, `VA_BASE`, `MSC_COMPAT`.
