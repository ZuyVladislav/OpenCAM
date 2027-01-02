# OpenCAM

**Open-Source Turning, Milling, Mill-Turn (C-Axis), 5-Axis RTCP & Multi-Channel CNC CAM Platform**

[![CI](https://github.com/ZuyVladislav/OpenCAM/actions/workflows/ci.yml/badge.svg)](https://github.com/ZuyVladislav/OpenCAM/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/ZuyVladislav/OpenCAM)](https://github.com/ZuyVladislav/OpenCAM/releases)
[![Status](https://img.shields.io/badge/Beta_RC-v0.9.8-blue.svg)](PRODUCTION_MATRIX.md)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![Rust](https://img.shields.io/badge/Rust-opencam--sim-DEA584.svg)](crates/opencam-sim/Cargo.toml)
[![MCP](https://img.shields.io/badge/MCP-stdio%20%26%20HTTP-10b981.svg)](opencam/mcp/server.py)

**OpenCAM** is a modular open-source CNC CAM & Robotics platform (**Apache-2.0** source; third-party runtime dependencies under `LGPL-2.1` / `BSD` / `MIT` — see [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)) combining **OpenCASCADE** (built-in parametric 2D/3D CAD, **STEP Doctor B-Rep Healing & Technological Hole Caps**, **ESKD 2D DXF/SVG Projections**, and B-Rep AFR), **OpenCAMLib**, **Clipper2**, a native **Rust + WebAssembly 3D Dexel / 5X Tri-Dexel / Volumetric SDF IPW / Full Machine Collision Tree BVH engine (`opencam-sim`)**, a **Unified Machine-Verifiable NC Release Gate (`PASS` / `FAIL` / `NOT_VERIFIED` / `UNSUPPORTED` / `INCOMPLETE`)**, **5-Axis Auto-Tilt & A/B/C Rewind/Retract**, **3D Surface Cutter Radius Compensation (`G41.2`/`G42.2`/`CUT3DF`/`LN`)**, **4-Axis Wire EDM XYUV 3D Cut & Slug Drop Simulation**, **WAAM/DED Thermal Interpass Control & 5X Support-Free Overhang Tilt**, **Turning `G71 Type II` / `CYCLE95` Concave Pockets & Strict Boring Bar Clearance**, **Manual 3D Toolpath Segment Trimming**, **Interactive G-Code ↔ 3D Live Debugger (CIMCO Edit / VERICUT Light)**, **ISO-1832 Insert & 3D Holder Catalog**, **10 Built-in End-to-End Tutorial Projects**, **G-Code-Driven 9-Controller Kinematic Simulator + Fanuc Macro B**, **HSM Adaptive Clearing & Multistage 3D IPW Rest Machining**, **Cutting Physics (Kienzle / Deflection / Altintas SLD)**, **5-System CNC Probing (`G54–G59`)**, **2D True-Shape Nesting**, **Swiss-Type Multi-Channel Turning**, **Industrial 6–8X Robotics CAM**, a **910-Machine Parametric Digital Twin Catalog**, **9 Clean-Room CNC Postprocessors**, an **Independent ISO-6983/RS-274D Parser & 3D Backplotter**, a **Three.js 3D Studio UI v6** (with interactive B-Rep face/edge/tangent-chain/loop selection & multi-STEP 3D fixture assembly with X/Y/Z gizmo), and **100% REST ↔ MCP parity (`133/133` routes, `134` MCP tools)**.

---

## At a Glance (`v0.9.8` Pre-1.0 Beta / Release Candidate — Final Emitted G-Code Verification, Rust BatchDropCutter/HSM & Benchmarks)

> **For GitHub / Hacker News / Reddit readers:** OpenCAM is an end-to-end **Apache-2.0** alternative for turning, C-axis mill-turn, 2.5D/3D/3+2/5-axis milling, Swiss-type lathes, wire EDM, laser/plasma, gear skiving, and 6–8-axis industrial robotics — featuring an interactive **G-Code ↔ 3D Live Debugger** (`POST /api/cimco/live-edit`), **3D surface cutter radius compensation (`G41.2`/`G42.2`/`CUT3DF`/`LN`)**, **4-axis Wire EDM XYUV 3D ruled-surface cut & slug drop simulation**, **WAAM/DED analytical thermal interpass control (`G04 P..`/`WAIT SEC`) & 5X overhang tilt**, interactive 3D shop-floor editing (B-Rep face/chain picking, multi-STEP fixture gizmo, entry-point drag, clamp keep-out auto-avoidance, `G54→G55` 3D IPW transfer), **ISO-1832** insert + 3D holder (`BT40`/`HSK-A63`/`VDI40`/`CAPTO C6`) collision verification in Rust, **10 built-in end-to-end tutorial projects**, native Rust/WASM 5X Tri-Dexel material removal, STEP Doctor + 2D DXF/SVG drafting, and 100% programmatic control via CLI, REST API, and Model Context Protocol (MCP).

| Metric / Capability | Verified `v0.9.8` Result |
|---|---|
| **10,000-STEP × 9-Controller Mega-Benchmark** | **`9,987 / 9,987`** valid STEP models **`100.00% PASS`** (**`89,883 / 89,883`** NC programs verified by independent ISO-6983 parser + shopfloor audit, **`0`** collisions, **`0`** gouges `> 0.01 mm`) |
| **Industrial CAM Oracle Verification** | **`54 / 54`** multi-tool parts + **`15 / 15`** `v0.9.4–v0.9.5` novelties (5X splittered impellers, 2–3CH Swiss-Type with real turning inserts, custom 6–8X DH KUKA/ABB + `E1+E2`, `G41.2`/`G42.2`, 4X Wire EDM, 5X WAAM) **`100% Calc+Sim OK`**, **`0` gouges / `0` collisions**; **`15 / 15`** 1-to-1 parts **`2.6–8.4×`** faster cycle time |
| **OpenCASCADE B-Rep AFR Parity (988 Industrial STEP)** | **`99.19%`** mean accuracy across all 5/5 feature classes (`Holes 99.60%`, `Chamfers 99.09%`, `Fillets 99.09%`, `Pockets 99.09%`, `Bosses 99.09%`) |
| **Look-Ahead / S-Curve Cycle-Time Accuracy (146 STEP)** | **`0.10%`** median error (`146/146 <= 0.5%`, max `0.26%`) |
| **Regression Suite (`hard988` + `web1000` × 9 Posts)** | **`17,811 / 17,811`** NC programs **`100.00% PASS`** (`988/988` + `991/991`, `0` collisions, `0` gouges, exact triangulated XY BBox) |
| **Interactive G-Code ↔ 3D Live Debugger & 3D Comp (`G41.2`/`G42.2`)** | Bidirectional `line_no` ↔ 3D segment Raycaster picking, manual live editing (`POST /api/cimco/live-edit`) with instant ISO-6983/TriDexel/delta recalc (`36/36 PASS`), plus `G41.2`/`G42.2`/`CUT3DF`/`LN` 3D normal-offset simulation |
| **4X Wire EDM 3D Cut/Slug & WAAM Thermal / 5X Overhang** | Exact 4-axis XYUV ruled cut surface, workpiece/slug split meshes, glue-tab retention vs free drop, U/V & taper checks; analytical `Q=eta*U*I/v` interpass cooling dwells (`G04 P..`/`WAIT SEC`) & support-free 5X overhang tilt |
| **ISO-1832 Tooling & 3D Holders (`BT40/HSK/VDI/CAPTO`)** | Parametric YAML catalog (`CNMG/WNMG/DCMT/VNMG/APMT/SPMT/CCMT` + `BT40/HSK-A63/VDI40/CAPTO C6`), GOST auto-selection via Kienzle physics, Rust `MachineCollisionTree` binding, `.tools.json`/`.csv` I/O |
| **10 End-to-End Tutorial Projects & 910 Machine Twins** | **`10 / 10`** runnable E2E projects (Turning, C-Axis, 3+2, 5X RTCP, Swiss-Type, Wire EDM, Robotics, CAD→CAM, Adaptive+Rest, Nesting) + **`910`** CNC machine digital twins across `106` brands |
| **Full Programmatic & Automation Parity** | **`100%` REST ↔ MCP parity** (`133 / 133` REST `/api/*` endpoints mapped to `134` MCP tools over `stdio` & Streamable HTTP) |
| **Licensing & Packaging** | **`Apache-2.0`** source (external runtime deps: `cadquery-ocp` `Apache-2.0`, `OCCT` `LGPL-2.1 + OCCT Exception`, `OpenCAMLib` `LGPL-2.1`, `BSD-3-Clause` NumPy/SciPy/OpenBLAS, `MIT`, plus wheel `libgfortran`/`libgcc` GCC runtime under `GPL-3.0-or-later WITH GCC-exception-3.1` and optional PyInstaller bootloader exception — see [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)); Windows NSIS installer (`.exe`), portable bundle, Linux `.deb` / `AppImage`, and Python/Rust wheels (`frontend/` + `data/tooling/*.yaml` bundled in `opencam` wheel, `LICENSE`/`NOTICE` in `opencam_sim` wheel, `0` local path leaks) |

### Обзор на русском языке (`v0.9.8` Pre-1.0 Beta / Release Candidate — Финальная верификация G-code и Rust BatchDropCutter/HSM)

**OpenCAM Studio `v0.9.8` (Pre-1.0 Beta / Release Candidate)** — открытая модульная CAM/CAD/Robotics-платформа (**`Apache-2.0`** для исходного кода OpenCAM; сторонние зависимости: `cadquery-ocp` `Apache-2.0`, `OCCT` `LGPL-2.1 + OCCT Exception`, `OpenCAMLib` `LGPL-2.1`, `BSD-3-Clause` NumPy/SciPy/OpenBLAS и `libgfortran`/`libgcc` GCC runtime под `GPL-3.0-or-later WITH GCC-exception-3.1` — см. [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)) для токарной, токарно-фрезерной (`C`/`Y`/`B`), 2.5D/3D/3+2/5-осевой фрезерной обработки, автоматов продольного точения (`Swiss-Type`), электроэрозии (`4X Wire EDM`), лазерной/плазменной резки, зубофрезерования (`Gear Skiving ГОСТ 13755`) и 6–8-осевой промышленной робототехники:
- **Финальная верификация сгенерированного G-code и интеграция Rust BatchDropCutter/HSM (`v0.9.8`):** перед выдачей `release_gate=PASS` в `postprocess`, `preview` и `download` (REST/MCP/CLI) выполняется независимый аудит **итогового текста УП** после постпроцессора (запрет координатных/многострочных инъекций в `code_replacements`/`coolant`/`header`/`footer`, сверка геометрии потока УП и прямая проверка 3D-симулятором `TriangleBvh`/заготовка/оснастка); подключён нативный многопоточный **Rust `BatchDropCutter` + `2D HSM engagement`** (`_ball_env_z` точность `< 0.001 мм` даже на узких бобышках `R=0.20–0.40 мм`); вращательный 5X SLERP AABB + промежуточная сферическая проверка в `TriangleBvh`; непрерывный аналитический swept-контроль `G00` по рёбрам/углам и тонким проходам `0.020 мм` в `TriDexelStock`/`VoxelIpwStock` независимо от разрешения сетки (`18/36/80`); полный SHA-256 digest (включая все циклы и сырые байты вершин/граней детали и оснастки) + иммутабельная глубокая копия `get_simulation_payload`; обязательный `NOT_VERIFIED` без нативного Rust-движка; аналитическая проверка токарных зарезов (радиальные, дробление `0.1 мм`, канавки); полнодиаметральная проверка циклов сверления/метчика `G81–G85` против детали и прижимов; адаптивная аппроксимация дуг `G02/G03` с хордовой погрешностью `<= 0.002 мм`; блокировка неразрешимого 5X `rewind/retract` над прижимом; гейт в `opencam process` CLI до записи `.nc` на диск; строгий `parse_strict_bool` на готовых Pydantic-моделях; контроль одиночного режущего кадра и первого аварийного кадра `frames[0]` в `CIMCO Light`; безусловная FK-проверка во всех 5 робопостах; безопасный внешний отвод `G40` в `Wire EDM`; синхронизация `G93`/`G94`/`G84` в Rust `verify_gcode_fast` и Python `verifier.py`; упаковка `frontend/` внутрь Python wheel `opencam` (`GET / -> HTTP 200`) и `LICENSE`/`NOTICE` в Rust wheel `opencam_sim` (`0` локальных путей).
- **Единый неизменяемый гейт безопасности и ядро без слепых зон (`v0.9.7`):** все результаты верификации привязаны к криптографическому SHA-256 отпечатку траектории, инструментов, заготовки и оснастки (любое изменение, обрезка `trim` или отсутствие/устаревание симуляции переводит статус в `NOT_VERIFIED`, ни один компонент не может переписать `FAIL`/`UNSUPPORTED`/`INCOMPLETE`/`NOT_VERIFIED` на `PASS`, строгий парсинг булевого `allow_draft` в REST/MCP); убрано глобальное подавление зарезов по имени операции; аналитический `TriangleBvh::check_mill_segments_gouge` с масштабно-нормированным пересечением полностью закрывает слепые зоны крупных треугольников и вертикальных граней; аналитическая CSG-проверка рёбер и углов в `TriDexelStock` и `VoxelIpwStock` (`0` пропусков на всех разрешениях `18/36/80`); непрерывный swept-контроль оснастки по дугам `G02/G03` и меж-операционным переходам; 8-ступенчатый конверт конусной фрезы на импеллерах (включая нижние 22% режущей части, `0` проникновений на матрице `D4..D8 × 5..7` лопаток); прямой `insert_5axis_rewind_retract_moves` с защитой от столкновений над прижимами; плотный контроль бобышек на дугах `G02/G03` HSM и в `_ball_env_z`; синхронизация оборотов `S` и подачи `F` при нарезании резьбы (`G84`/`G74`/`G77`/`CYCLE84`/`CYCL DEF 207`) с проверкой конечной УП в `verifier.py`; физическое подтверждение отрезки `Swiss-Type`; корректный полюс `5X AC` при явном `B=0`; неотключаемая блокировка расточной оправки (`release_gate=FAIL`); строгая SHA-256 сверка поз и траектории во всех 5 робо-постах; многопроходная симуляция `G71` и точная подача `G76` по шагу; точное определение тонкого дна глухих отверстий до `0.01 мм` (`analyzer.py`/`step_doctor.py`); безопасные перемычки `Wire EDM` с обрезкой/автозаправкой проволоки без диагональных резов через деталь; реальная геометрическая проверка перекрытия валиков `WAAM`; чистые бинарники `opencam_sim.wasm`, `opencam-desktop.exe` и wheel-ы `v0.9.7` (`0` локальных путей).
- **Железная безопасность ЧПУ и единый гейт допуска УП (`v0.9.6`):** введён единый машинно-проверяемый гейт допуска УП (`PASS` / `FAIL` / `NOT_VERIFIED` / `UNSUPPORTED` / `INCOMPLETE`), блокирующий промышленный экспорт `HTTP 422` при ошибках ISO/невозможных дугах, `RAPID_IN_STOCK`, столкновениях и зарезах (`allow_draft=True` только для чернового просмотра); реальная проверка всех 4 капсул `1.0*R` и подсчёт зарезов к сетке на импеллерах и портах (`0` вершин внутри сферы); непрерывная (swept `<= 0.5*R`) проверка столкновений между соседними кадрами и после `rewind/retract` 5X; полнообъёмная проверка поперечника фрезы + хвостовик + державка при `G00` в `TriDexelStock` и `VoxelIpwStock` (`0.1–3.0 мм` бокового врезания гарантированно ловятся); аналитическая точность `_ball_env_z` (`4.4e-16 мм` на `Z=X`); сохранение безопасного отвода и персистентность обрезки `trim_toolpath_segments`; исправлен `Haas/ISO G84` (`G94` `pitch*RPM` vs `G95` `pitch`, `X/Y`, `G43 H..`), принудительный сброс `G93 -> G94` перед всеми циклами на 8 ISO-постах, защита `5X` от искажения оси вне зоны сингулярности, барьер завершения отрезки `Swiss-Type` перед `COUPOF`/отводом `CH2`, точный логарифм `SO(3)` в зоне `J5` без 180° флипа, вывод `E1`/`E2` позиционера и строгий запрет недостижимой траектории во всех 5 робо-постах, жёсткая блокировка расточного резца (`D12` в `D10`), а также чистая пересборка `opencam_sim.wasm` и `opencam-desktop.exe` без локальных путей (`0` строк).
- **Интерактивный G-код ↔ 3D отладчик, 3D-компенсация `G41.2`/`G42.2`, 3D-симуляция `Wire EDM` и тепловой контроль `WAAM/DED` (`v0.9.5`):** двусторонняя синхронизация строка G-кода (`line_no`) ↔ 3D-сегмент (`Raycaster` + автоскролл + полная телеметрия `X/Y/Z/A/B/C/F/S/T/G-моды`) и ручное живое редактирование УП прямо в панели отладчика (`POST /api/cimco/live-edit`, XSS-безопасный DOM через `textContent`) с мгновенным пересчётом бэкплота, ISO-6983, времени цикла и коллизий `TriDexelStock`; 3D-компенсация радиуса фрезы по нормали поверхности `(I,J,K)` для Fanuc/Haas (`G41.2`/`G42.2 D..`), Sinumerik (`CUT3DF A4/B4/C4`) и Heidenhain (`LN NX/NY/NZ`) с геометрическим смещением `±R_comp` в симуляторе и отменой `G40`; реальная 3D-симуляция 4-осевой проволочной эрозии `Wire EDM XYUV` с линейчатой поверхностью реза, 3D-разрезкой заготовки, расчётом объёма/центра масс вырезки `slug`, удержанием перемычками (`glue_tabs`) vs свободным выпадением (`slug_detached`) и контролем лимитов `U/V`; аналитическая тепловая модель `WAAM/DED` (`Q = eta*U*I/v`, излучение/конвекция/теплопроводность) с автовставкой пауз остывания `G04 P..`/`WAIT SEC` при превышении `max_interpass_temp_C` и 5X-наклоном нависаний для бесопорной печати (`15/15` новинок `v0.9.4–v0.9.5` подтверждены на промышленном оракуле `0` зарезов/коллизий, REST↔MCP `133/133`, `134` инструмента).
- **Тяжёлые спецотрасли и интерактивный 3D-UX (`v0.9.4`):** 5-осевые турбинные импеллеры/блиски с разделением на основные и укороченные сплиттерные лопатки (`main_blades`/`splitter_blades`), расщеплённые каналы черновой выборки, боковины/ступица/корень лопатки с проверкой конусной фрезы/державки в Rust `TriangleBvh` + `TriDexelStock` и `auto_tilt_and_rewind_5axis`; 2–3-канальная синхронная симуляция `Swiss-Type` с перехватом в противошпиндель (`M203`/`COUPON`, перенос 3D IPW `LatheDexelStock` `CH1→CH2`), физикой прогиба направляющей втулки и детектором дедлоков/коллизий синхрометок (`WAITM`/`!1L10`/`M210`); пользовательские 6–8X неортогональные DH-роботы + 2-осевой позиционер `E1+E2` с демпфированным обходом сингулярности `|J5|` и Rust `TriangleBvh`; интерактивный выбор граней/рёбер (`Shift+Click`), автосборка касательных цепочек (`select_tangent_chain`) и замкнутых петель (`select_loop`), а также 3D-сборка оснастки из нескольких STEP с гизмо `X/Y/Z`, привязками к столу/заготовке/грани B-Rep и компиляцией защитного слоя в Rust `MachineCollisionTree`.
- **5X автонаклон/перемотка осей, `G71 Type II`/`CYCLE95`, заглушки отверстий и ручная обрезка (`v0.9.3`):** автоматический 5-осевой наклон с проверкой через `MachineCollisionTree` и `TriDexelStock` + безопасный отвод/перемотка `A/B/C` (`rewind & retract`), немонотонные вогнутые токарные карманы (`G71 Type II` Fanuc/Haas, `CYCLE95` Sinumerik), контроль зазора и `L/D` хвостовика расточного резца (`boring_bar_clearance`), технологические заглушки отверстий в `STEP Doctor`/3D-фрезеровке (`hole_cap`) и ручная обрезка участков траектории (`trim_toolpath_segments`) с безопасными мостиками в REST, MCP и RU UI v6; усилен безопасный отвод `3+2 G68.2` (`z_safe_local + 24 мм`, раздельный `G00 Z_safe → G00 X Y`), что подтвердило **`54/54` (`0` зарезов/`0` коллизий)** при проверке в промышленном CAM-оракуле (`G43.4`).
- **Режим CIMCO Edit / VERICUT Light (`v0.9.0`):** импорт и 3D-бэкплот любых сторонних `.nc/.tap/.mpf/.h` для всех 9 стоек ЧПУ (Fanuc, Sinumerik, Heidenhain, Балт-Систем, Haas, Mazak, Okuma и др.), двусторонняя связка клик по строке ↔ 3D-сегмент, Step Forward/Back, live-телеметрия (`X/Y/Z/A/B/C`, `F`, `S`, `T`, мощность кВт по Kienzle, переменные `Macro B #100..`) и **G-code Diff** (дельта времени, длин, мощности и 3D-отклонений).
- **Каталог пластин ISO-1832 и 3D-державок (`v0.9.0`):** параметрический YAML-каталог пластин (`CNMG`, `WNMG`, `DCMT`, `VNMG`, `APMT`, `SPMT`, `CCMT`, резьбовые/канавочные) и многоступенчатых 3D-державок (`BT40`, `HSK-A63`, `VDI40`, `CAPTO C6`), привязанных напрямую к **Rust `MachineCollisionTree`**, автоподбор под ГОСТ-материалы с физикой Kienzle и экспорт/импорт `.tools.json`/`.csv`.
- **Галерея 10 сквозных проектов-туториалов (`v0.9.0`):** 10 готовых запускаемых в 1 клик кейсов от STEP/CAD до проверенной УП (токарка, C-ось, 3+2, 5X импеллер RTCP, Swiss-Type 3 канала, 4X Wire EDM, робот KUKA KR 60-3, CAD→CAM + DXF/SVG, HSM Adaptive + 3D IPW Доработка `D20→D10→D4`, 2D True-Shape Раскрой).
- **Ядро CAD, симуляция и масштаб:** встроенный 2D/3D CAD (OpenCASCADE), **STEP Doctor**, **3-видовые чертежи ЕСКД DXF/SVG**, B-Rep **AFR `99.19%`**, 5X Rust/WASM **`TriDexelStock` (`±0.005 мм`)**, физика **Kienzle/Altintas SLD**, **щупы ЧПУ 5 систем**, **`910`** цифровых двойников станков, **`9 987 / 9 987 (100.00%)`** валидных STEP × 9 стоек = **`89 883`** УП (`0` коллизий/зарезов) и **`100%` паритет REST ↔ MCP (`133/133` ручек, `134` инструмента)**.

---

## OpenCAM Studio UI v6 (`v0.9.8`)

Studio opens in a clean light CAD theme (`v0.9.8`, `346+` stable DOM contracts, `100%` RU/EN support) with zero neon or web clutter. Switch themes without losing the camera, active operation, or playback frame.

### 1. Built-in Parametric 2D/3D CAD Modeler (OpenCASCADE -> 1-Click CAM)
Sketch constrained 2D profiles, edit parametric dimensions (`W`, `L`, `H`, `PCD`, fillets/chamfers), toggle 3D features (`Extrude`, `Cut`, `Revolve`, `Hole`, `Pattern`, `Boolean`), export **STEP / IGES / STL**, or send directly to AFR & CAM in one click.
![Parametric 2D/3D OpenCASCADE CAD modeler with B-Rep preview, 2D SVG sketch, parameters and feature tree](docs/images/studio_cad_modeler_v0816.png)

### 2. Industrial Robotics CAM (6–8 Axes, Reachability Map & 5 Robot Posts)
Full analytical 6R DH inverse kinematics + external linear track `E1` & rotary positioner `E2`, automatic singularity avoidance, 3D reachability cloud, Rust `TriangleBvh` collision checking, `J1..J8` joint plots, and validated posts for **KUKA KRL**, **ABB RAPID**, **Fanuc LS**, **Yaskawa INFORM**, and **URScript**.
![KUKA KR 60-3 industrial robot on linear track E1 with rotary table E2, 3D reachability map, J1-J6 joint plots and KRL program](docs/images/studio_robotics_cam_v0816.png)

### 3. Swiss-Type Multi-Channel Gantt & Special Shop Strategies
Synchronize 2–3 channels (`$1/$2/$3`) with guide bushing rechucking and authentic sync barriers (`!L`, `M200`, `WAITM`) for Citizen/Star/Tsugami/Sinumerik, alongside 5-axis **Impeller/Blade**, **Port Machining**, **4-Axis Wire EDM XYUV**, **5-Axis Laser/Plasma**, and **GOST 13755 Gear Skiving** with Rust BVH collision checks.
![Swiss-Type 3-channel Citizen Cincom L20-XII synchronization Gantt alongside 5-axis Impeller Rust BVH strategy](docs/images/studio_swiss_special_v0816.png)

### 4. Cutting Physics (Kienzle / Altintas SLD Chatter / Constant-Load Feed)
Compute Kienzle cutting forces (`kc1.1/mc`), spindle torque/power, cantilever tool deflection (`F*L^3 / 3EI`), analytical **Altintas-Budak Stability Lobe Diagrams (SLD)** with vibration-free `sweet_spot_rpm`, and iMachining/VoluMill constant-load feed optimization across 18 GOST/ISO materials (`45`, `40Х`, `12Х18Н10Т`, `30ХГСА`, `Д16Т`, `АМг6`, `ВТ6`, `СЧ20`, `БрАЖ9-4`, `ЛС59-1`).
![Kienzle cutting physics, Altintas SLD chatter diagram with sweet-spot RPM, and constant-load feed optimization chart](docs/images/studio_physics_sld_v0816.png)

### 5. CNC Touch Probing (`G54–G59`) & 2D True-Shape Nesting (NFP / Clipper2)
Generate safety-verified (`M05` locked) touch-probe cycles for **Renishaw**, **Sinumerik**, **Heidenhain**, **Blum**, and **Balt-System** (`G31`), and run polygonal 2D True-Shape Nesting with multi-angle interlocking, zero-overlap verification, utilization (KIM %), micro-tabs, and ISO-6983 verified laser/plasma/milling batch NC.
![Renishaw G55 touch-probe verification alongside 2D True-Shape NFP/Clipper2 L-bracket interlocking sheet with micro-tabs and KIM %](docs/images/studio_probing_nesting_v0816.png)

### 6. Core Mill-Turn, 5-Axis IPW, Mold Tooling, Dark Theme & GOST Setup Sheet
| Mill-Turn PBR & B-Rep Face Picking | 5-Axis Deviation Map (`±0.01 mm`) & Post Builder |
|---|---|
| ![Steel fitting in a three-jaw chuck with active operation and G54 datum](docs/images/studio_turnmill_pbr.png) | ![Indexed prism, deviation map and active Sinumerik block alongside editable controller profile](docs/images/studio_5axis_ipw_deviation.png) |

| Mold Finishing, Live IPW & BT40 Tooling | Dark CAD Workspace & GOST Setup Sheet |
|---|---|
| ![3D mold with T06 tool assembly, cutting parameters and tool table export](docs/images/studio_3d_mold_tooling.png) | ![Graphite workspace with machined mold, fixture, paths and playback controls](docs/images/studio_dark_cad_theme.png) |

![Monochrome GOST ESKD/ESTD setup sheet with chuck sketch, work offsets, cutting data and tool list](docs/images/studio_gost_setup_sheet.png)

To reproduce core Studio views, set `OPENCAM_TEST_CHROME` to an installed Chrome executable and run `python -m pytest -s tests/test_studio_chrome.py` with dev dependencies installed.

---

## Current Pre-Release Scope (`v0.9.8`)

See [PRODUCTION_MATRIX.md](PRODUCTION_MATRIX.md) for the complete verification matrix.

- **Core Verified Scope (Verified by 30-Part Industrial Safety Gate with Independent NC Backplotter, 0 Collisions):**
  - **Turning:** facing, roughing (`G71`/explicit), finishing (analytical B-Rep profiles with real `G02`/`G03` fillet arcs, balanced TNRC `G41`/`G42`/`G40`, `no_plunge`), ID boring & internal micro-chamfer passes, grooving, parting, threading (`G32`/`G76`), peck drilling & rigid tapping (`G81`–`G84` / `CYCLE83`–`CYCLE84`).
  - **C-Axis Mill-Turn:** polar interpolation (`G112`/`G12.1`/`G137`/`TRANSMIT`), radial C-index cross-drilling, planar & curved cylindrical/conical 3D STEP & stroke engraving (`MILL_CURVED_ENGRAVE` 4-axis C-wrap & 5-axis RTCP).
  - **2.5D/3D Milling + HSM, Multi-Part Nesting & Feedrate Optimization:** Clipper2 contours/pockets, constant-engagement HSM adaptive clearing (`MILL_HSM_ADAPTIVE`) with helical ramp entry, geometric Rest Machining (`MILL_REST_MACHINING`), Adaptive Plunge Roughing (`MILL_PLUNGE_ROUGH`), Trochoidal Slot Milling (`MILL_TROCHOIDAL_SLOT`, `G02`/`G03` constant engagement), 3D Pencil / Corner Rest Finishing (`MILL_3D_PENCIL`), OpenCAMLib 3D DropCutter/Waterline, Geodesic / Constant-Scallop 3D surface finishing (`MILL_3D_CONSTANT_SCALLOP`), XY `G02`/`G03` arc fitting (`R` & `I/J`), **Intelligent Feedrate Optimization** (`opencam/cam/feed_optimizer.py` — pre-corner deceleration, concave-only tight-arc edge-feed compensation under `G41`/`G42`, air-cut acceleration & lead-in/lead-out modulation), **Multi-Part Nesting & Multi-WCS Fixture Plate** (`opencam/cam/nesting.py` — `grid`/`compact_2d` mixed-rotation packing, non-centered-safe `single_wcs` & `multi_wcs` `G54..G59` / `G54.1 P1..P24` with **Tool-Change Consolidation** & `z_safe` retracts, `POST /api/projects/{id}/nest`), controller smoothing (`G187` / `G05.1` / `G05 P2` / `G131`/`G130` / `CYCLE832` / `M120`/`CYCL DEF 32`), safe retracts (`G53`/`G28`/`SUPA`/`M91`), and 8 clean-room postprocessors (**HAAS**, **Fanuc**, **Sinumerik 840D sl**, **Heidenhain TNC 640**, **Mazak SmoothX/Integrex**, **Okuma OSP-P300**, **Brother Speedio**, **Syntec 22TA/22MA**) with 17 `PostProcessorConfig` presets and declarative YAML/JSON post definitions.
  - **Auto 3+2 Multi-Face Indexing, Dynamic 5-Axis Trunnion, Autonomous B-Axis & Workholding:** automatic multi-face 3+2 indexing (`MILL_3PLUS2_INDEXED` from AFR `tilted_planes`/`tilted_holes` with inter-plane `world_z_safe` retracts, `G68.2`/`G53.1`/`CYCLE800`/`PLANE SPATIAL` & tilted canned drilling `G83`/`CYCLE83`/`CYCL DEF 200`), dynamic 5-axis trunnion (`AC_TABLE`/`BC_TABLE`) collision & machine-world envelope checks (`TRUNNION_HEAD_COLLISION`, `MACHINE_TRAVEL_EXCEEDED`) with live 3D cradle/platter animation and **Machine-World 5-Axis Preview Mode (`#chkMachineWorld`)** in Studio (real-time part/stock/vise/toolpath rotation around `trunnion_pivot_z` with vertical spindle), B-Rep AFR for angled holes & flats driving automatic `MILLTURN_BAXIS_FEATURE` + `VoxelIpwStock` volumetric IPW, Multi-Setup Part Flip & Workholding Optimizer (`workholding_plan` datum area scoring, thread clamping exclusion & Setup Sheet report), Setup 1 -> Setup 2 IPW carry-over (Dexel + WASM + Voxel SDF), Rust `TriangleBvh::check_capsules_batch` holder/fixture collision detection, Gouge/In-Tolerance/Rest deviation colormap, and 20-part parametric STEP corpus benchmark.
  - **Technology Database, AFR-Adaptive Templates, Economics & Modular Studio:** 18 GOST/DIN/AISI materials (`Steel 45`, `40X`, `30XGSA`, `12X18H10T`, `316L`, `D16T`, `V95/7075-T6`, `LS59-1`, `VT6`, `Inconel 718`, etc.), Kienzle cutting force & spindle power overload control, **AFR-Adaptive Process Templates** (`opencam/models/templates.py`, `templates.json`, Save/Apply/Delete with explicit Studio `Adapt to Part Geometry` toggle and automatic Kienzle & `PartAnalysis` geometry adaptation `adapt_geometry=True`), **Extended Taylor Tool-Life (`Vc * T^n * f^a * ap^b = C`) & Part/Batch Manufacturing Cost Estimator** (`GET /api/projects/{id}/economics`, interactive Studio `Sim` widget with `USD`/`EUR`/`RUB` currency & `en`/`ru` Setup Sheet section), persistent user tool/holder/machine/template libraries, STEP AP242 PMI/GD&T reader (`PartAnalysis.pmi` driving planner tolerances, Ra surface finish & threads), B-Rep face & edge picking, Undo/Redo history (`Ctrl+Z`/`Ctrl+Y`), SVG Tool+Holder & Multi-Part Nesting previews, Setup/WCS (`G54`–`G59`), single-operation recalculation with sibling CLData caching, localized printable B&W Setup Sheet (`lang=en|ru`, `paper=a4_portrait|a4_landscape`, PMI, Workholding & Economics sections, HTML/PDF & JSON), bidirectional `G-code line <-> 3D tool + WASM stock` sync player (with `WAITM`-accurate dual-turret time sync & live 5-axis trunnion + Machine-World preview), full CLI & MCP parity, and standalone Windows sidecar release (`OpenCAM-Studio-win64.zip`).
- **Experimental / Preview (`[EXP]` in UI):**
  - **Simultaneous 5-Axis RTCP / Swarf:** kinematic IK + `TRAORI`/`G43.4`/`G234`/`G169`/`FUNCTION TCPM` + volumetric IPW + automatic 5-axis collision-free tool-axis tilt optimization (`optimize_5axis_tool_axes`: Rust `TriangleBvh` obstacle avoidance, rotary-axis limit compliance & spherical smoothing).
  - **Multi-Channel (2-Turret + Sub-Spindle):** `WAITM`/`M200+N` and `COUPON`/`G114.1`/`M199` per-channel G-code splitting, time-synchronized Dual-Turret Gantt cycle scheduler (`GET /api/projects/{id}/multichannel/{setup_id}/gantt`), dynamic 3D `TURRET_TO_TURRET_COLLISION` interference detection, and offline Studio Gantt timeline.

> **Shop-Floor Safety Notice:** Always verify generated G-code in a controller-certified simulator (SinuTrain, Fanuc NCGuide, HAAS NGC, CIMCO) and execute a dry run / single-block check before cutting metal on any physical CNC machine.

---

## Architecture

```mermaid
flowchart TD
    CAD["Built-in Parametric 2D/3D CAD & Importers<br/>OpenCASCADE STEP/IGES · STL/OBJ · DXF · .stcp Inspector"] --> AFR
    AFR["B-Rep Automatic Feature Recognition (AFR: 99.19%)<br/>Holes · Chamfers · Fillets · Pockets · Bosses · Threads · Tilted Planes"] --> CAM
    CAM["Multi-Process CAM, Physics & Robotics Engine<br/>Turning · Mill-Turn · 2.5D/3D/5X · Swiss-Type · EDM · Laser · Gear · Robotics 6–8X · Kienzle/SLD · Probing · True-Shape Nesting"] --> POST["9 CNC Posts + 5 Robot Posts + Declarative YAML SDK<br/>Balt-System · HAAS · Fanuc · Sinumerik · Heidenhain · Mazak · Okuma · Brother · Syntec · KRL · RAPID · LS · INFORM · URScript"]
    CAM --> SIM["Rust Native + WASM Engine (crates/opencam-sim)<br/>Dexel & Volumetric SDF IPW · Full Machine Collision Tree BVH · ISO-6983 Verifier & 3D Backplotter"]
    POST --> SVC["Unified OpenCAMService Layer (.ocam.json · 910 Machine Digital Twins)"]
    SIM --> SVC
    SVC --> CLI["CLI & Batch Pipeline<br/>opencam demo | process | backplot | nest | batch"]
    SVC --> WEB["FastAPI + Three.js 3D Studio UI v6<br/>Interactive WebGL & Tauri Desktop (.exe / .deb / AppImage)"]
    SVC --> MCP["Built-in MCP Server (opencam-mcp)<br/>100% REST<->MCP Parity: 129/129 Routes, 130 Tools (stdio & HTTP)"]
```

---

## Visual Simulation Previews

Generated directly by OpenCAM's Rust `opencam-sim` 3D Dexel engine and headless engineering snapshot renderer:

### Mill-Turn Reference Fitting (M27×1.5, Hex S32, D5 Through-Bore, D18 + 70° Cone, C-Axis Engraving)

| Setup 1: Facing, OD Rough/Finish, Groove, M27×1.5 Thread, Peck Drilling | Setup 2: Tail Turning, Groove, C-Axis Polar Hex S32 & Face Engraving |
|---|---|
| ![Fitting Setup 1 Simulation](docs/images/sim_fitting_setup1.png) | ![Fitting Setup 2 Simulation](docs/images/sim_fitting_setup2.png) |

### 3-Axis Milling Benchmark (Clipper2 2.5D Contour/Pocket + OpenCAMLib 3D DropCutter + Rust Z-Dexel)

![3-Axis Pocket Plate Simulation](docs/images/sim_3axis_pocket_plate.png)

---

## Core Capabilities

### 1. CAD Geometry & Automatic Feature Recognition (AFR)
- **STEP AP203 / AP214 / AP242** B-Rep import/export, triangulation, and optional **AP242 PMI/GD&T** annotation extraction (dimensional tolerances, ISO fits, Ra/Rz surface finish, thread callouts, datums) via **Open CASCADE Technology (`cadquery-ocp`)** & STEP Part 21 parser.
- **STL / OBJ / PLY** mesh loading via **Trimesh** and **DXF** 2D contour/engraving stitching via **ezdxf**.
- **B-Rep AFR**: detects rotational axes, outer/inner turning profiles, shoulders, chamfers/cones, relief grooves, ISO metric thread candidates (`M6`–`M48`), hexagonal wrench flats (with split-face normal deduplication), and axial/bolt-circle holes.
- **Built-in Parametric STEP Benchmark Generators**: `fitting` (M27×1.5 S32 hydraulic fitting), `shaft` (multi-step shaft), `flange` (6-bolt flange), `pocket_plate` (2.5D/3D milling plate with pocket, island, and 4 corner holes).

### 2. Multi-Process CAM Engine
| Domain | Operations & Cycles | Underlying OSS Engine |
|---|---|---|
| **Turning** | Facing, OD Roughing (explicit & `G71`), OD Finishing (`G01`/`G02`/`G03`, TNRC `G41`/`G42`/`G40`, `no_plunge` insert guard), ID Boring, Multi-plunge Grooving, Parting Cutoff, Threading (`G32` & `G76`), Deep Peck Drilling (`G83`/`CYCLE83`), Rigid Tapping (`G84`/`CYCLE84`) | OpenCASCADE B-Rep + Shapely + Clean-Room Turning Core |
| **Mill-Turn (C-Axis)** | Polar interpolation (`G112`/`G113`, `G12.1`/`G13.1`, `TRANSMIT`/`TRAFOOF`) hex/polygon milling from round bar, radial live-tool cross-drilling with C-indexing & spindle brake (`M14/M15`, `M68/M69`, `SPOS`), single-stroke Latin/Cyrillic face engraving | Clipper2 (`pyclipr`) + Built-in Stroke Font |
| **2.5D & 3D Milling** | Outside/Inside 2.5D Contours, Concentric Pocket Clearing (safe vertical retract), 3D Surface Raster Finishing (`PathDropCutter`), 3D Z-Level `Waterline` | Clipper2 (`pyclipr`) + **OpenCAMLib (`ocl`)** |
| **5-Axis (3+2 & RTCP)** | Inverse kinematics (`AC_TABLE`, `BC_TABLE`, `B_HEAD_TURNMILL`) with pole singularity guard & continuous angle unwrapping; 3+2 tilted working planes (`G68.2`/`G53.1`, `CYCLE800`); simultaneous 5-axis RTCP/TRAORI surface finishing (lead/tilt) & Swarf flank milling (`G43.4`, `G234`, `TRAORI`) | OpenCAM 5-Axis Kinematics & Tool-Axis Kernel |
| **Multi-Channel & Sub-Spindle** | Balanced 2-turret pinch turning (CH1 Upper + CH2 Lower) & synchronous main-to-sub-spindle workpiece transfer (`W`-axis, `COUPON`/`COUPOF`, `G114.1`, `M199`, `WAITM`/`M200+N`) with per-channel G-code splitting | OpenCAM Multi-Channel Synchronizer |
| **Auto-CAM & B-Rep Picking** | Orientation-invariant conversion of B-Rep AFR results into multi-setup `.ocam.json` projects + interactive 3D clicking of individual OpenCASCADE B-Rep faces for one-click operation creation | OpenCASCADE B-Rep Face Map + Auto-Process Engine |

### 3. Native Rust 3D Simulation, WASM Live Cutting & Collision Detection (`crates/opencam-sim`)
- **`LatheDexelStock` & `MillDexelStock`**: Polar-radial 3D Dexel (`n_z × n_theta`) and 3-axis Z-Dexel heightmap simulation exporting watertight 3D triangle meshes.
- **WebAssembly Real-Time Cutting (`frontend/wasm/opencam_sim.wasm`, ~114 KiB)**: Compiled directly from Rust (`wasm32-unknown-unknown`) for zero-dependency frame-by-frame progressive 3D material removal inside Three.js at interactive frame rates.
- **Industrial Collision & Gouge Detection**: `RAPID_IN_STOCK` (`G00` crash), `CHUCK_COLLISION`, `HOLDER_COLLISION` (3D holder vs chuck jaws), and `PART_GOUGE` (Dexel vs target CAD tolerance audit).
- **Shop-Floor Independent NC-to-3D Backplotter v2 (`opencam/simulation/backplotter.py`, `POST /api/gcode/backplot`)**: Parses raw NC text across all 8 dialects (`haas`, `fanuc`, `sinumerik`, `heidenhain`, `mazak`, `okuma`, `brother`, `syntec`), supports ISO `M98 P.. L..`/`Oxxxx..M99`, HAAS `M97`, Heidenhain `CALL LBL n REP m`/`LBL n..LBL 0` (with recursion-depth & expanded-block guards), `G70 P.. Q..` finish contour replay, `G52`/`G92` local coordinate shifts, and automatic tool diameter/nose-radius parsing from shop-floor comments, validates `R`/`CR=` & `I/J/K` arcs (`chord <= 2*R + 1e-3`), builds accurate 3D Rust Dexel removal meshes, cross-checks backplotted geometry against source CLData (`compare_backplot_to_toolpath`), and supports direct `.nc`/`.mpf`/`.eia`/`.min`/`.h` upload in Studio UI.
- **Fast Rust G-Code Verifier**: Streaming parser checking syntax, tape delimiters, `M30`, modal polar balance (`G112`/`G113`, `G12.1`/`G13.1`, `TRANSMIT`/`TRAFOOF`), coolant balance (`M08`/`M09`), and axis limits.

### 4. Clean-Room CNC Postprocessors
- **`baltsystem`**: Balt-System NC-210 / NC-310 (`.nc` — turning & 3/5-axis milling, `G96/G97`, `G71`, `G76`, compact `G83` R-plane, 3+2 tilted working planes `G68.2`/`G53.1`/`G69`, `G41`–`G43`).
- **`haas`**: HAAS SL-30 / ST / VF / UMC-750 (`.nc` — `G96/G97`, `G50`, `G32/G76`, `G71`, `G83/G84`, `M154/M155`, `M133/M135`, `G112/G113`, 5-axis `G234`/`G68.2`/`G53.1`, multi-channel `M199`/`M200+N`).
- **`fanuc`**: Fanuc 0i-TF / 0i-MF / 30i-B (`.nc` — 2-block `G71`, 2-block `G76`, micron `G83 Q`, `M29`/`G84`, `G12.1/G13.1`, 5-axis `G43.4`/`G68.2`/`G53.1`, multi-channel `G114.1`/`M200+N`).
- **`sinumerik`**: Siemens Sinumerik 840D sl (`.mpf` — `DIAMON`, `LIMS=`, `G33`/`CYCLE97`, `CYCLE83`/`CYCLE84`, `SETMS(2)`, `TRANSMIT`/`TRAFOOF`, 5-axis `TRAORI`/`ORIWKS`/`CYCLE800`, multi-channel `COUPON`/`COUPOF`/`WAITM`).
- **`heidenhain`**: Heidenhain TNC 640 / iTNC 530 Klartext (`.h` — `BEGIN/END PGM`, `BLK FORM`, `TOOL CALL`, `M91`, `CR`/`CC+C`, `CYCL DEF 200`/`207`/`32`, `M120`, `PLANE SPATIAL`, `FUNCTION TCPM`).
- **`mazak`**: Mazak SmoothX / INTEGREX (`.eia` — `G71`/`G76`, `G12.1`/`G13.1`, `M200`/`M202`, `M203`/`M205`, `G05 P2`/`P0`, `G43.4`/`G68.2`/`G53.1`).
- **`okuma`**: Okuma OSP-P300L / OSP-P300M / MULTUS (`.min` — 6-digit `T`, `G85`/`G81` LAP roughing, `G71` threading, `G33`, `G137`/`G136` polar, `M110`/`M109`, `SB=` live spindle, `G169`/`G49` RTCP, `G131`/`G130` Super-NURBS, `G15 H..`/`G56 H..`, `M02`).
- **`brother`**: Brother Speedio CNC-C00/D00 (`.nc` — high-speed `G100 T.. M06`, synchronous rigid tapping `G77`/`G78` + `G80`, `G81`/`G83` + `G80`, `G05.1` smoothing, `G53` safe retracts, `G68.2`/`G53.1` & `G43.4`).
- **`syntec`**: Syntec 22TA / 22MA (`.nc` — Fanuc/ISO-compatible turn-mill & mill, `G05.1 Q1`/`Q0`, 2-block `G71`/`G76`, `G83`/`G84` + `G80`, `G12.1`/`G13.1` polar, separate `G53`/`G28` safe retracts).
- **Declarative YAML/JSON Post SDK**: shop-customizable machine definitions (`DeclarativePostDefinition`) layering presets, header/footer blocks, and token replacements over any of the 8 built-in dialects.

### 5. Open Project Format & Interoperability
- Open, versioned **`.ocam.json`** project schema validated with Pydantic v2.
- Clean-room read-only **`.stcp` inspector & migrator** (`opencam/compat/stcp_inspector.py`) to inspect container metadata and migrate operations to `.ocam.json`.

---

## Quick Start

### Installation (Python 3.10–3.12 + Rust Native Simulation Engine)

```bash
git clone https://github.com/ZuyVladislav/OpenCAM.git
cd OpenCAM

python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate

pip install --upgrade pip maturin
pip install -e ".[full,dev]"

# Build & install the native Rust PyO3 simulation extension (recommended for 50x faster 3D Dexel)
maturin build --release --features python --manifest-path crates/opencam-sim/Cargo.toml --out dist-wheels
pip install --force-reinstall dist-wheels/*.whl
```

> **Note:** OpenCAM runs even without compiling Rust (falling back gracefully to NumPy), while building `crates/opencam-sim` enables full polar-radial C-axis 3D Dexel simulation and sub-millisecond verification.

---

## Usage

### 1. CLI (`opencam`)

```bash
# Run full reference Mill-Turn M27x1.5 S32 demo (STEP -> AFR -> 2 Setups -> Rust Sim -> G-code -> PNG)
opencam demo --machine haas_sl30 --post haas --out out/demo

# Inspect any STEP/STL/DXF part (AFR JSON) or .stcp container metadata
opencam inspect path/to/part.step

# Auto-CAM process an arbitrary STEP/STL model for Fanuc, HAAS, or Sinumerik
opencam process path/to/part.step --machine fanuc_0itf_turnmill --post fanuc --g71 --g76 --out out/fanuc

# Batch-generate 25 parametric variants with verified G-code, collision checks, PNGs & Markdown report
opencam batch --count 25 --out out/batch25

# Independently 3D-backplot & verify any CNC program (.nc/.mpf/.eia/.min/.h) across all 8 dialects
opencam backplot path/to/program.nc --dialect auto

# Generate a printable shop-floor Setup Sheet (HTML or JSON) with Taylor Economics
opencam setup-sheet path/to/part.step --out out/setup_sheet.html --lang ru --currency RUB

# Multi-part fixture-plate nesting (single_wcs or multi_wcs) with tool-change consolidation
opencam nest path/to/part.step --count 4 --mode multi_wcs --out out/nest

# Launch the interactive Three.js 3D Web CAM Studio (+ REST API + Streamable HTTP MCP)
opencam serve --host 127.0.0.1 --port 8760
```

### 2. Interactive 3D Web Studio & Native Desktop Launcher

Start the backend (`opencam serve --port 8760`) and open **`http://127.0.0.1:8760`** in any modern browser:
- Interactive **Three.js WebGL** viewport with CAD overlay, **live frame-by-frame Rust WebAssembly (`opencam_sim.wasm`) material removal**, 3-jaw chuck, color-coded toolpaths, animated tool, and live 5-axis CNC DRO (`X / Y-C / Z / A-B / Tool / RPM / Feed`).
- **Interactive 3D B-Rep Face Picking**: click any individual OpenCASCADE B-Rep face (cylinder, bore, plane, cone, torus, freeform) directly on the 3D CAD part to highlight it in gold, inspect analytical dimensions/normals, and create a parameterized CAM operation in one click (`POST /api/projects/{id}/operations/from-face`).
- **Interactive Operation & Tool Library Editor**: click any operation in the technology tree to toggle/edit parameters (`ap`, allowances, TNRC `G42`, `G71`/`G76`, engraving text, tool assignment) or modify tool dimensions/speeds & recalculate live.
- **Project Persistence**: one-click **Save `.ocam.json`** and **Open `.ocam.json`**, plus live postprocessor switching (`HAAS` / `Fanuc` / `Sinumerik`) with `.nc`/`.mpf` download.
- **Native Rust Desktop Launcher (`desktop/src-tauri/`)**: compiles to a lightweight native binary (`cargo build --manifest-path desktop/src-tauri/Cargo.toml --release`) with built-in offline Rust G-code verification (`opencam-desktop --verify part.nc haas`) and Tauri 2 configuration.

### 3. Model Context Protocol (MCP) Server (`opencam-mcp`)

OpenCAM ships with a built-in **Model Context Protocol (MCP)** server (`JSON-RPC 2.0`, protocol version `2025-03-26`) exposing the unified `OpenCAMService` layer over both **stdio** and **Streamable HTTP**.

#### Start via `stdio`
```bash
opencam-mcp --transport stdio
```

Example MCP client configuration (`mcp.json`):
```json
{
  "mcpServers": {
    "opencam": {
      "command": "opencam-mcp",
      "args": ["--transport", "stdio"]
    }
  }
}
```

#### Start via Streamable HTTP
```bash
# Standalone MCP HTTP server:
opencam-mcp --transport http --host 127.0.0.1 --port 8761
# Endpoint: POST http://127.0.0.1:8761/mcp  |  Health: GET http://127.0.0.1:8761/mcp/health

# Also mounted automatically inside OpenCAM Studio (`opencam serve --port 8760`) at:
# POST http://127.0.0.1:8760/mcp
```

#### Key MCP Tools (`130` Tools — `100%` Parity with All `129/129` REST `/api/*` Endpoints)
| Tool | Description |
|---|---|
| `cam_cad_build` / `cam_cad_export` / `cam_cad_to_cam` / `cam_step_doctor` / `cam_cad_projections_2d` | Build parametric 2D/3D OpenCASCADE CAD models, heal broken STEP B-Rep (`ShapeFix`/Sewing/Wireframe), export ESKD 3-view SVG/DXF drawings, or push 1-click into CAM |
| `cam_simulate_gcode` / `cam_expand_macro_b` | Run direct 9-controller NC kinematic simulation (`G41/G42`, RTCP, `CYCLE800`, `PLANE SPATIAL`, `360°` arcs) with Fanuc Macro B (`#1..#531`, `#[expr]`, `WHILE/IF/G65`) & Rust 5X `TriDexelStock` (`±0.005 mm`) |
| `cam_adaptive_clearing` / `cam_ipw_rest_machining` | Generate constant-engagement HSM Adaptive Clearing (`<= 45–60°` + Kienzle/deflection) and multistage `D20→D10→D4` 3D IPW Rest Machining |
| `cam_import_step` / `cam_generate_reference_part` | Import STEP/STL/DXF geometry or generate benchmark STEP parts with `99.19%` B-Rep AFR analysis |
| `cam_plan_operations` / `cam_generate_toolpath` | Create `.ocam.json` multi-setup plans and compute CLData toolpaths (turning, mill-turn, 2.5D/3D/3+2/5X) |
| `cam_physics_analyze` / `cam_physics_optimize_load` | Compute Kienzle cutting forces/power, cantilever deflection `F*L^3/3EI`, Altintas SLD chatter lobes & constant-load feed |
| `cam_probing_systems` / `cam_probing_generate` | Generate & verify 5-controller CNC touch-probe `G54–G59` alignment programs (Renishaw, Sinumerik, Heidenhain, Blum, Balt-System) |
| `cam_true_shape_nesting` / `cam_nest_project` | Run 2D True-Shape NFP/Clipper2 polygonal nesting (KIM %, micro-tabs, laser/milling NC) or multi-WCS fixture plate nesting |
| `cam_swiss_plan_and_post` | Plan & synchronize 2–3-channel Swiss-Type lathes (`!L`, `M200`, `WAITM`, guide bushing rechuck) |
| `cam_generate_impeller_5axis` / `cam_generate_port_5axis` | Generate Rust-BVH collision-checked 5-axis impeller/blade and curved internal port toolpaths |
| `cam_generate_wire_edm_4axis` / `cam_generate_laser_plasma_5axis` / `cam_generate_gear_skiving` | Generate 4-axis XYUV Wire EDM, 5-axis normal Laser/Plasma, and GOST 13755 Gear Skiving NC |
| `cam_robotics_plan_and_post` / `cam_robotics_reachability` | Solve 6–8X industrial robot IK (E1/E2), reachability maps, Rust BVH collisions & 5 robot postprocessors (KRL/RAPID/LS/INFORM/URScript) |
| `cam_machine_catalog_search` / `cam_machine_builder_import_step` | Search/activate 910 parametric machine digital twins or import custom STEP machine assemblies |
| `cam_simulate` / `cam_postprocess` / `cam_verify_iso_gcode` / `cam_backplot_gcode` | Run Rust 3D IPW + Machine Collision Tree simulation, postprocess 9 CNC dialects, and verify via ISO-6983 & 3D backplotter |
| `cam_estimate_economics` / `cam_generate_setup_sheet` / `cam_batch_variants` | Compute Extended Taylor economics, printable GOST/EN setup sheets, and parametric batch runs |

---

## Development & Testing

```bash
# Python linter & full test suite
ruff check opencam tests
pytest -v

# Rust crate unit tests & Clippy lints
cargo test --manifest-path crates/opencam-sim/Cargo.toml
cargo clippy --manifest-path crates/opencam-sim/Cargo.toml --all-targets -- -D warnings
```

---

## Documentation & Contributing

- **[ARCHITECTURE.md](ARCHITECTURE.md)** — layer map, data flow, Rust PyO3/WASM boundaries, and license separation.
- **[ROADMAP.md](ROADMAP.md)** — Production 1.0 vs Experimental matrix, milestones (`v1.1`–`v2.0`), and modular Good First Issues / Help Wanted tasks.
- **[CONTRIBUTING.md](CONTRIBUTING.md)** — Python + Rust + WASM setup, verification commands, clean-room rules, and PR checklist.
- **[PRODUCTION_MATRIX.md](PRODUCTION_MATRIX.md)** — detailed Safety Gate capability matrix.

Issues and pull requests are welcome! Use the templates under `.github/ISSUE_TEMPLATE/` for bugs, feature requests, and clean-room postprocessor proposals.

---

## License & Open-Source Attribution

OpenCAM is licensed under the **Apache License 2.0** — see [LICENSE](LICENSE), [NOTICE](NOTICE), and [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) for full details and third-party open-source attributions (Open CASCADE Technology `LGPL-2.1 + OCCT Exception`, OpenCAMLib `LGPL-2.1`, Clipper2/pyclipr, Trimesh, Shapely, ezdxf, NumPy/SciPy & OpenBLAS `BSD-3-Clause`, `libgfortran` / GCC runtime `GPL-3.0-or-later WITH GCC-exception-3.1`, FastAPI, Three.js).
