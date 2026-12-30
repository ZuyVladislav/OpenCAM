# Third-Party Open-Source Licenses & Attribution

OpenCAM builds on top of battle-tested open-source geometry, CAM, and visualization engines.
All third-party libraries are consumed via standard package dependencies (`pip` / `npm` / ES modules) without vendoring proprietary or GPL-incompatible source code.

| Library / Project | Role in OpenCAM | License | Upstream |
|---|---|---|---|
| **Open CASCADE Technology (OCP / `cadquery-ocp`)** | B-Rep CAD kernel, STEP AP203/AP214 import/export, analytical surface recognition, triangulation | LGPL-2.1 + OCCT Exception | https://github.com/CadQuery/OCP |
| **OpenCAMLib (`opencamlib`)** | 3D surface milling (`PathDropCutter`, `Waterline`) | LGPL-2.1 | https://github.com/aewallin/opencamlib |
| **Clipper2 (`pyclipr`)** | 2D polygon offsetting, pocket clearing, contour compensation | Boost Software License 1.0 / MIT | https://github.com/drlukeparry/pyclipr |
| **Trimesh** | STL/OBJ/PLY mesh I/O, mesh validation, collision bounding helpers | MIT | https://github.com/mikedh/trimesh |
| **Shapely** | 2D computational geometry, turning profile analysis, boolean clipping | BSD-3-Clause | https://github.com/shapely/shapely |
| **ezdxf** | DXF 2D contour and engraving vector import/export | MIT | https://github.com/mozman/ezdxf |
| **NumPy / SciPy** | Numerical kinematics, splines, profile sampling, voxel grids | BSD-3-Clause | https://numpy.org |
| **Matplotlib / Pillow** | Headless PNG snapshot rendering for batch CAM reports | PSF / HPND | https://matplotlib.org |
| **FastAPI / Uvicorn / Pydantic / PyYAML** | REST API, MCP JSON-RPC host, schema validation (`.ocam.json`), YAML catalogs | MIT | https://fastapi.tiangolo.com |
| **Three.js** | Interactive WebGL 3D machine/stock/toolpath simulator | MIT | https://threejs.org |

## Clean-Room Postprocessors & Compatibility Modules

- All 9 CNC postprocessors (`baltsystem`, `haas`, `fanuc`, `sinumerik`, `heidenhain`, `mazak`, `okuma`, `brother`, `syntec`), 5 industrial robot postprocessors (`krl`, `rapid`, `fanuc_ls`, `inform`, `urscript`), and parametric machine/robot kinematic definitions are implemented cleanly from public controller programming manuals (ISO 6983 / RS-274D, Balt-System NC-210/310, Fanuc 0i/31i, HAAS NGC, Siemens Sinumerik 840D sl / ONE, Heidenhain TNC 640, Mazak SmoothX, Okuma OSP-P300, Brother Speedio, Syntec, KUKA KSS, ABB RAPID, Fanuc Karel/LS, Yaskawa INFORM, Universal Robots URScript).
- The `.stcp` metadata inspector (`opencam/compat/stcp_inspector.py`) is an independent read-only container reader for interoperability and migration to the open `.ocam.json` format; it contains no proprietary libraries or vendor binaries.
