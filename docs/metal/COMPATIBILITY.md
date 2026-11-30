# Compatibility

## Environment (checked 28 Nov 2026)
- Mac mini M5 Pro, 16-core GPU, Metal 4 ("Metal Support: Metal 4"), macOS 27.2.1.
- Xcode 27.2 (27B52), license accepted; Metal toolchain installed (`xcrun metal`: Apple metal 32023.922, `air64-apple-darwin27.2.0`).
- Metal Shader Converter: not installed (needs an Apple ID download).
- CrossOver 26.3 Wine, built from source here (`~/VIctory-macOS/target/wine-cx`), unsigned (so `DYLD_INSERT_LIBRARIES` can load a dylib). Rosetta 2 runs the x86_64 process.

## Known D3DMetal behaviour the current backend works around
`OpenExistingHeapFromAddress*` refused; `WriteBufferImmediate` writes nothing; timestamps read 0; R32G32B32 views read as R32G32 (`widened.rs`); fence events can go missing (#50; 0.1–0.2 a frame now); null tile mappings ignored.

## Known Metal Shader Converter limits (from Native-Victory)
`WaveSize(64)` refused; divergent cross-lane code refused; mesh output limit 32 KiB; crashes on some world pipelines on macOS 15.

## Rosetta limits that stay without Wine
Masked and cross-page stores that fault cannot be resumed (`masked.rs` patching stays); `clzero`, `clwb` and SSE4a are emulated by exception (`crash.rs`).
