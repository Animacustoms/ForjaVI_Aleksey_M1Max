# Cómo usar ForjaVI, paso a paso

Probado en un MacBook Pro **M2 Pro, 32 GB**, macOS 27.2. Todo se hace en la Terminal, desde la carpeta de ForjaVI.

## 1. Lo que necesitas

| Qué | Cómo conseguirlo |
|---|---|
| Mac con Apple Silicon y **32 GB** | Con 16 GB se queda sin memoria de GPU en el mundo |
| ~80 GB libres | Wine, la compilación y la caché de shaders |
| Xcode Command Line Tools | `xcode-select --install` |
| Homebrew | https://brew.sh |
| rustup | `brew install rustup` (no el paquete `rust`) |
| Game Porting Toolkit de Apple | Gratis con tu Apple ID en developer.apple.com → Downloads. Deja el `.dmg` en Descargas; de ahí sale D3DMetal y el convertidor de shaders |
| Tu copia del título | Por ejemplo en `~/Games/<juego>/`. No se copia ni se modifica |

## 2. Preparar todo (una vez, ~1 hora)

```bash
cd ~/Desktop/ForjaVI
./setup.sh
```

Instala lo que falte con Homebrew, compila Wine desde el código de CrossOver, añade D3DMetal desde el Game Porting Toolkit y compila el programa. Si se corta, vuelve a ejecutarlo: salta los pasos ya hechos.

## 3. Compilar ForjaVI y el puente Metal

```bash
export PATH="/opt/homebrew/opt/rustup/bin:$PATH"
nice -n 10 cargo build --release -j4 -p victory --target x86_64-pc-windows-gnullvm
sh tools/macos/metal-bridge.sh target/metal-sharp tools/macos/gnullvm-cc.sh
```

`-j4` y `nice` dejan el Mac usable mientras compila. Repite este paso cada vez que cambies código.

## 4. Jugar

```bash
tools/macos/forjavi-play.sh recomendado 'Z:\Users\<tu usuario>\Games\<juego>\<ejecutable>.exe'
```

La ruta es la del ejecutable vista desde Wine: `Z:` más tu ruta de Mac con `\`.

| Perfil | Para qué |
|---|---|
| `recomendado` | El mejor equilibrio entre fluidez e imagen. **Empieza por este** |
| `balanceado` | Lo mismo sin el paralelo ni la espera dormida |
| `baja` | Mitad de resolución interna y menos detalle a lo lejos |
| `ultra-calidad` | 1080p y texturas más nítidas; más lento |

**La primera vez** tarda varios minutos en negro o muy lenta mientras traduce shaders. Las siguientes ya usa la caché.

Para cerrar el juego desde la Terminal:

```bash
WINEPREFIX="$PWD/target/wineprefix-play" target/wine-cx/bin/wineserver -k
```

## 5. Ver cómo va

El registro queda en `runs/<perfil>.log`. Cada 5 segundos escribe una línea `metal frame summary` con:

| Campo | Qué significa |
|---|---|
| `fps` | fps medios de esos 5 s |
| `frame_ms` / `gpu_ms` | tiempo por cuadro total / de GPU |
| `upload_ms` | tiempo subiendo texturas en ese cuadro |
| `worst_ms` | el cuadro más lento (los tirones) |
| `under5` / `under8` | cuántos cuadros bajaron de 5 / 8 fps |

Para ver las últimas:

```bash
grep "metal frame summary" runs/recomendado.log | tail -5
```

## 6. Si algo va mal

| Síntoma | Qué hacer |
|---|---|
| Mundo negro o letras rotas | El perfil ya pone `VICTORY_METAL_MSC_APPLE10_FLAGS=1` y `VICTORY_EXPOSURE_REALTIME=0`; si usas otro lanzador, añádelos |
| Siluetas negras o bloques de colores tras mucho rato | La GPU tuvo un fallo de memoria (pasa tras ~45 min). Cierra y vuelve a abrir; la partida guardada no se pierde |
| Texturas con ruido de colores | No uses `VICTORY_METAL_UPLOAD_BUDGET_MB` ni `VICTORY_NMT_PAGES` |
| Pantalla negra al empezar | Normal la primera vez (shaders). Espera unos minutos |

Los resultados medidos están en [BENCHMARKS-M2PRO.md](BENCHMARKS-M2PRO.md).
