# Third-Party Open-Source Licenses & Attribution

**OpenCAM** original source code (Python, Rust `opencam-sim`, WebGL Studio UI, clean-room postprocessors, and packaging scripts) is licensed under **Apache-2.0**.
Third-party geometry, numerical, and packaging dependencies are consumed as external packages (`pip` / `npm` / `cargo`) under their respective open-source licenses:

| Library / Project | Role in OpenCAM | License | Upstream |
|---|---|---|---|
| **`cadquery-ocp` (OCP Python bindings)** | Python binding layer exposing Open CASCADE Technology to Python | Apache-2.0 | https://github.com/CadQuery/OCP |
| **Open CASCADE Technology (OCCT)** *(native C++ kernel loaded via `cadquery-ocp`)* | B-Rep CAD kernel, STEP AP203/AP214 import/export, analytical surface recognition, triangulation | LGPL-2.1 + OCCT Exception | https://github.com/Open-Cascade-SAS/OCCT |
| **OpenCAMLib (`opencamlib`)** | 3D surface milling (`PathDropCutter`, `Waterline`) | LGPL-2.1 | https://github.com/aewallin/opencamlib |
| **Clipper2 (`pyclipr`)** | 2D polygon offsetting, pocket clearing, contour compensation | Boost Software License 1.0 / MIT | https://github.com/drlukeparry/pyclipr |
| **Trimesh** | STL/OBJ/PLY mesh I/O, mesh validation, collision bounding helpers | MIT | https://github.com/mikedh/trimesh |
| **Shapely** | 2D computational geometry, turning profile analysis, boolean clipping | BSD-3-Clause | https://github.com/shapely/shapely |
| **ezdxf** | DXF 2D contour and engraving vector import/export | MIT | https://github.com/mozman/ezdxf |
| **NumPy / SciPy** | Numerical kinematics, splines, profile sampling, voxel grids | BSD-3-Clause | https://numpy.org |
| **OpenBLAS** *(bundled inside NumPy/SciPy binary wheels)* | BLAS / LAPACK linear algebra kernels | BSD-3-Clause | https://github.com/OpenMathLib/OpenBLAS |
| **`libgfortran` / GCC Runtime** (`libgcc` / `libgcc_s`, *bundled inside NumPy/SciPy binary wheels*) | Fortran & GCC runtime support libraries required by compiled SciPy/OpenBLAS wheels | GPL-3.0-or-later WITH GCC-exception-3.1 | https://gcc.gnu.org |
| **Rayon / Serde / PyO3** *(Rust `opencam-sim` crate dependencies)* | Multi-threaded 3D Drop-Cutter parallelism, JSON serialization, Python FFI | Apache-2.0 / MIT | https://github.com/rayon-rs/rayon |
| **PyInstaller** *(optional standalone desktop bundle only)* | Packaging standalone `opencam-server` sidecar executable | GPL-2.0-or-later WITH Bootloader-exception | https://github.com/pyinstaller/pyinstaller |
| **Matplotlib / Pillow** | Headless PNG snapshot rendering for batch CAM reports | PSF / HPND | https://matplotlib.org |
| **FastAPI / Uvicorn / Pydantic / PyYAML** | REST API, MCP JSON-RPC host, schema validation (`.ocam.json`), YAML catalogs | MIT | https://fastapi.tiangolo.com |
| **Three.js** | Interactive WebGL 3D machine/stock/toolpath simulator | MIT | https://threejs.org |

## Clean-Room Postprocessors & Compatibility Modules

- All 9 CNC postprocessors (`baltsystem`, `haas`, `fanuc`, `sinumerik`, `heidenhain`, `mazak`, `okuma`, `brother`, `syntec`), 5 industrial robot postprocessors (`krl`, `rapid`, `fanuc_ls`, `inform`, `urscript`), and parametric machine/robot kinematic definitions are implemented cleanly from public controller programming manuals (ISO 6983 / RS-274D, Balt-System NC-210/310, Fanuc 0i/31i, HAAS NGC, Siemens Sinumerik 840D sl / ONE, Heidenhain TNC 640, Mazak SmoothX, Okuma OSP-P300, Brother Speedio, Syntec, KUKA KSS, ABB RAPID, Fanuc Karel/LS, Yaskawa INFORM, Universal Robots URScript).
- The `.stcp` metadata inspector (`opencam/compat/stcp_inspector.py`) is an independent read-only container reader for interoperability and migration to the open `.ocam.json` format; it contains no proprietary libraries or vendor binaries.
