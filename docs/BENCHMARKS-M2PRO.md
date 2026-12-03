# Benchmarks en un M2 Pro

**Máquina:** MacBook Pro, Apple M2 Pro (12 núcleos de CPU, 19 de GPU), 32 GB, macOS 27.2.1.
**Común a todas:** Metal nativo, perfil Series S, salida 1280x720 salvo donde se indica, caché de shaders caliente.
**Fechas:** del 1 al 2 de diciembre de 2026.

## Cómo se mide

- De cada partida se toman las líneas `metal frame summary` (una cada 5 s) **ya en el mundo**: las que tienen `gpu_ms >= 40`, para dejar fuera menús y pantallas de carga.
- **fps**: la media de esas ventanas. **mín**: la peor ventana de 5 s.
- **<8 / <5**: porcentaje de ventanas con fps medio por debajo de 8 y de 5.
- **n**: cuántas ventanas de 5 s entran (n=100 son unos 8 minutos de juego).

**Ojo:** cada partida se jugó en una zona distinta (celda, café, ciudad, campo). La ciudad cuesta 1–2 fps más que los interiores, así que solo es justo comparar filas de la misma zona. Las filas con n bajo son orientativas.

## Perfiles

| Perfil | n | fps | mín | ms/cuadro | GPU ms | <8 | <5 | Notas |
|---|---|---|---|---|---|---|---|---|
| **Recomendado** (con espera dormida) | 164 | **8,5** | 5,3 | 122 | 109 | 34% | **0%** | Partida larga por ciudad y café; ninguna ventana bajo 5 fps |
| Recomendado (antes de la espera dormida) | 18 | 9,3 | 6,0 | 113 | 93 | 33% | 0% | Zona ligera |
| Alto, 1664x936 | 54 | 7,8 | 5,1 | 135 | 114 | 57% | 0% | |
| Ultra calidad, 1080p | 42 | 6,0 | 3,4 | 179 | 134 | 90% | 29% | Mejor imagen, demasiado lento |
| Ultra fps (todo al mínimo) | 14 | 9,9 | 7,0 | 106 | 75 | 21% | 0% | La GPU baja a 75 ms pero los fps no suben: el límite está en el procesador |
| Balanceado, primeros días | 103 | 4,1 | 1,5 | 314 | 143 | 92% | 70% | Antes de los arreglos de esperas; se deja como referencia |

## Pruebas de mejoras (misma escena, A/B)

| Prueba | n | fps | mín | <5 | Resultado |
|---|---|---|---|---|---|
| Base | 60 | 8,8 | 3,1 | 12% | Referencia |
| + esperas AMD como código normal (`VICTORY_PATCH_AMD=wait`) | 86 | **9,9** | 5,0 | **0%** | **Adoptado:** +1 fps y quita los bajones a menos de 5 |
| + texturas un nivel más nítidas (`MIP_DROP=1`) | 27 | 9,5 | 6,6 | 0% | Adoptado en Ultra calidad |
| + efecto de ~10 ms en paralelo (`CONCURRENT_PIPES`) | 8 | 8,4 | 5,2 | 0% | Adoptado en Recomendado (pocas muestras) |
| + espera dormida (`MWAITX_WAKE=1`) | 164 | 8,5 | 5,3 | 0% | Adoptado: igual o algo mejor en la misma zona |
| 1080p en lugar de 720p | 123 | 7,6 | 3,2 | 6% | −1,2 fps |
| Núcleos rápidos (`VICTORY_METAL_QOS=1`) | 114 | 9,6 | 6,2 | 0% | Sin efecto real: macOS lo deniega (EPERM) |
| Todo el cálculo en paralelo (`SERIAL_COMPUTE=0`) | 108 | 7,1 | 2,2 | 26% | **Descartado:** peor |
| Shaders "rápidos" (`FAST_MATH` / `SHADER_CLEAN`) | 9 | 7,9 | 6,3 | 0% | **Descartado:** fallos de memoria de GPU y pantalla negra |
| Reparto de texturas (`UPLOAD_BUDGET_MB=24` + `NMT_PAGES=1`) | 33 | 7,6 | 3,0 | 3% | **Descartado:** texturas corruptas y carga más lenta |
| Residencia asíncrona (`ASYNC_RESIDENCY`) | — | — | — | — | **Descartado:** el juego se cierra |

## Qué limita hoy

1. **GPU:** ~95–110 ms por cuadro en la ciudad a 720p.
2. **Procesador / esperas:** un piso de ~100–106 ms por cuadro aunque la GPU vaya más rápida (lo demuestra Ultra fps).
3. **Tirones:** cuadros sueltos de 250–500 ms. Coinciden en parte con subidas de texturas (17–33 ms), pero limitarlas no los quitó. Es el siguiente objetivo, empezando por `VICTORY_METAL_TIMELINE=1` para ver qué pasa en cada cuadro lento.
4. **Partidas largas:** tras ~45 minutos puede aparecer un fallo de memoria de GPU (`PageFault`) que deja la imagen rota hasta reiniciar. La memoria de GPU llega a ~15 GB.

## Otros ports probados en esta máquina

| Port | Resultado |
|---|---|
| BareMetalVI (f45c0066, sin Wine) | Se tradujo a arm64 (4,6 GB, ~40 min). No llegó al mundo: se detuvo por la lista de edificios llena (su issue #28) mientras compilaba shaders, y dos intentos más se cerraron cargando |
| 3r1 Graphics V5 | No se puede instalar: el código base que descarga ya no está disponible |
