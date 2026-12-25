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
| **FastAPI / Uvicorn / Pydantic** | REST API, schema validation (`.ocam.json`), web UI host | MIT | https://fastapi.tiangolo.com |
| **Three.js** | Interactive WebGL 3D machine/stock/toolpath simulator | MIT | https://threejs.org |

## Clean-Room Postprocessors & Compatibility Modules

- All CNC postprocessors (`fanuc`, `haas`, `sinumerik`) and machine kinematic definitions (`haas_sl30`, `fanuc_0itf_turnmill`, `sinumerik_840d_turnmill`, `haas_vf2_mill`) are implemented cleanly from public CNC controller programming manuals (ISO 6983 / RS-274D, Fanuc 0i-TF, HAAS Lathe/Mill NGC, Siemens Sinumerik 840D sl).
- The `.stcp` metadata inspector (`opencam/compat/stcp_inspector.py`) is an independent read-only container reader for interoperability and migration to the open `.ocam.json` format; it contains no proprietary libraries or vendor binaries.
