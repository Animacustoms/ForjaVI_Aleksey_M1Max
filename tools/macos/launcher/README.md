# ForjaVI Launcher (macOS)

Нативное приложение (SwiftUI, macOS 14+, Apple Silicon) поверх `tools/macos/forjavi-play.sh`. Скрипты оно не меняет: собирает переменные окружения и вызывает `tools/macos/forjavi-play.sh <профиль> '<Windows-путь exe>'` из корня репозитория. Так же запускаются забеги из терминала.

## Сборка

```sh
tools/macos/launcher/build.sh
open tools/macos/launcher/build/ForjaLauncher.app
```

Что нужно: Xcode или Command Line Tools (Swift 5.9+). Сторонних зависимостей нет. `build.sh` делает `swift build -c release --arch arm64`, собирает `build/ForjaLauncher.app` (Info.plist и копия `flags.json`) и подписывает его ad-hoc (`codesign -s -`), без аккаунта разработчика. `build/` и `.build/` в git не попадают.

Корень репозитория приложение находит само: поднимается от `.app` до папки с `tools/macos/forjavi-play.sh`. Каталог флагов читается из `tools/macos/launcher/flags.json` в репозитории, поэтому правка JSON не требует пересборки: достаточно перезапустить приложение. Копия внутри `.app` используется, только если файл в репозитории не найден.

Скриншоты без записи экрана (окна рисуются вне экрана, игра не запускается):

```sh
tools/macos/launcher/build/ForjaLauncher.app/Contents/MacOS/ForjaLauncher --snapshot <папка> [--snapshot-exe <путь к exe>]
```

## Что в окне

- **Сведения о Mac.** Всё берётся из системы:
  - модель: IORegistry `IODeviceTree:/product` → `product-name`;
  - чип: `machdep.cpu.brand_string`;
  - ядра CPU: `hw.perflevel0/1.physicalcpu`;
  - ядра GPU: `AGXAccelerator` → `gpu-core-count`;
  - память: `hw.memsize`;
  - версия macOS;
  - Metal: `MTLCreateSystemDefaultDevice().name` и `recommendedMaxWorkingSetSize`.
- **Профиль консоли.**
  - Series S — так запускает `forjavi-play.sh`.
  - Series X неактивна. victory.exe её поддерживает (`--console series-x`), но скрипт всегда передаёт `--console series-s`.
  - Профиль `forjavi-play.sh`: recomendado / balanceado / baja / ultra-calidad.
- **Графика.**
  - `VICTORY_OUTPUT` и `VICTORY_UI_SIZE`: только режимы игры (1280x720, 1664x936, 1920x1080, 2560x1440, 3840x2160).
  - `VICTORY_RENDER_SIZE`: размеры той же формы, что выход, 0,5–2,0 от него, не больше 3840x2160. Экспериментально, в забегах не измерялся.
  - `VICTORY_METAL_TEX_MIP_DROP`: 0–3, число отбрасываемых самых детальных мипов у больших текстур.
- **Пути.**
  - exe игры — обязательно.
  - `VICTORY_DATA_DIR` — сохранения, `<title id>/saves`.
  - `VICTORY_CACHE_DIR` — шейдеры и пайплайны.
  - Пустое поле — флаг не передаётся, работают пути по умолчанию: `%LOCALAPPDATA%\victory\{data,cache}` в `target/wineprefix-play`.
  - Пути macOS переводятся в пути Wine: внутри `drive_c` префикса — `C:\…`, остальное — `Z:\…`.
- **Пресет флагов** и окно **Extra flags.**
  - Каталог `flags.json`: категории, статусы, группы, зависимости, правила конфликтов, пресеты.
  - У каждого флага ⓘ: что делает / что даёт / что не даёт / риски / источник.
  - Флаги «мёртв на Metal» и «пустой» по умолчанию скрыты.
- **Запуск.**
  - Проверки перед запуском: репозиторий, Wine (`target/wine-cx/bin/wine`), libmetalirconverter, `victory_metal.dll`/`.so`, `victory.exe`, exe игры, папки. Если что-то не найдено, кнопка «Играть» неактивна и показана причина.
  - Живые `victory.exe`/`wineserver` — только предупреждение: скрипт сам ждёт их до 180 с.
  - «Остановить»: `wineserver -k` для префикса, затем завершение скрипта.
  - «Открыть папку логов»: `runs/` или `FORJA_LOG_DIR`.
  - «Скопировать команду»: та же env-команда для терминала (запускать из корня репозитория).

## Как флаг попадает в запуск

- Флаг без значения в лаунчере не передаётся. Тогда работает значение скрипта (в окне серым: «скрипт: …») или самой программы.
- Если выключить флаг, который ставит скрипт, передаётся `=0` (или `''` у списков вроде `CONCURRENT_PIPES`): `d()` в скриптах считает пустое значение заданным.
- `CPU_TIMES`/`GPU_TIMES` включаются любым значением, поэтому «выкл.» значит «не передавать».
- Группы с главным флагом (`MESH_PULL`, `STREAM_FAST`, синхронизация кучи) переключаются целиком.
- Части `STREAM_FAST` наследуют его значение, если не заданы сами.

## Настройки

Хранятся в `~/Library/Application Support/ForjaLauncher/settings.json`. Переменные `VICTORY_*` и `FORJA_*` из окружения, в котором запущено приложение, игре не передаются: передаётся только то, что показано в команде.

## Статус

Этап 1: каркас. Каталог и пресеты предварительные до конца серии A/B. Этап 2: дозаполнить каталог и пресеты по итогам серии и перенести готовые конфигурации в профили.
