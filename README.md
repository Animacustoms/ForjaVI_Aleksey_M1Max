# ForjaVI

ForjaVI es una versión de ApplePickerVI preparada para jugar en Macs con Apple Silicon. Corre la versión Xbox Series del título como programa de Windows bajo Wine (Rosetta 2) y dibuja con un **backend Metal nativo** que habla directo con la GPU, sin D3DMetal.

**Solo código fuente.** Aquí no hay ningún archivo del juego: hace falta tu propia copia.

## Qué aporta ForjaVI

- **Perfiles listos para jugar**, de más rápido a más bonito: Baja, Balanceado, Medio, Alto, Ultra calidad y Ultra fps, más un **Recomendado** (el mejor equilibrio medido en un M2 Pro).
- **Teclado y ratón al estilo PC**, con controles que cambian solos al conducir (ver abajo).
- **Arreglos de Metal para M1/M2:** flags Apple10 y exposición, que quitaban el mundo 3D negro y los textos rotos.
- **Medición de fluidez:** cada 5 s el registro da fps, el cuadro más lento y cuántos cuadros cayeron por debajo de 5 y de 8 fps.
- **Espera dormida** (`VICTORY_MWAITX_WAKE=1`): el juego duerme mientras espera a la GPU en lugar de gastar procesador.

## Rendimiento medido

MacBook Pro **M2 Pro, 32 GB**, macOS 27.2, perfil Series S, 1280x720, Metal nativo:

| Perfil | fps | Comentario |
|---|---|---|
| Recomendado | ~8,5–9,3 | Filtrado 16x, sin desenfoque. El mejor equilibrio. |
| Balanceado | ~9–10 | Imagen algo peor, mismos fps. |
| Ultra calidad | ~6 | La mejor imagen. |

Todas las pruebas y el método: [docs/BENCHMARKS-M2PRO.md](docs/BENCHMARKS-M2PRO.md). Con estos fps aún hay **tirones a 3–5 fps** al cargar texturas y zonas nuevas; es el siguiente objetivo.

## Requisitos

- Mac con Apple Silicon y **32 GB** (con 16 GB se queda sin memoria de GPU).
- Xcode Command Line Tools, rustup, Homebrew y MinGW-w64.
- Tu copia del título.

## Compilar y jugar

Guía completa paso a paso: [docs/USO.md](docs/USO.md). En resumen:

```bash
./setup.sh                                   # dependencias y Wine
export PATH="/opt/homebrew/opt/rustup/bin:$PATH"
nice -n 10 cargo build --release -j4 -p victory --target x86_64-pc-windows-gnullvm
sh tools/macos/metal-bridge.sh target/metal-sharp tools/macos/gnullvm-cc.sh   # puente Metal
tools/macos/forjavi-play.sh recomendado '<ruta Wine del ejecutable>'
```

`play-main-mac.sh` pone los valores medidos por defecto. Cualquier `VICTORY_*` que definas antes manda sobre ellos. Todos los interruptores están en [docs/](docs/).

## Controles

| Tecla | Acción |
|---|---|
| WASD | moverse |
| ratón | cámara |
| clic izquierdo / derecho | disparar / apuntar |
| Shift | correr |
| Espacio | saltar |
| Ctrl | agacharse |
| R | cuerpo a cuerpo |
| E / F | interactuar, subir y bajar |
| Q | cubrirse |
| Tab | rueda de armas |
| C o clic central | mirar atrás |
| flechas | teléfono / cruceta |
| M | mapa |
| Esc o P | pausa |

**Conducción automática (experimental):** cuando el juego hace vibrar los gatillos (motor y frenos de un vehículo) los controles cambian solos (W acelera, S frena, A/D giran, Shift o Espacio freno de mano, F claxon) y vuelven 2,5 s después. Si no lo detecta, `V` cambia a mano; `VICTORY_AUTO_DRIVE=0` lo desactiva.

## Créditos y licencia

ForjaVI se basa en **ApplePickerVI** (antes Halfwave) y en **VIctory**, con el trabajo de halfwave50, Marvis, Pragyaan Gaur, maxdp66 y el resto de autores que aparecen en el historial de git. Los cambios de ForjaVI se añaden encima, conservando ese historial.

Licencia **GPL-3.0-or-later** (ver [LICENSE](LICENSE)). El README original de ApplePickerVI está en [docs/README-ApplePickerVI.md](docs/README-ApplePickerVI.md).
