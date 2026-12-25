# OpenCAM

**Open-Source Turning, Milling & Mill-Turn (C-Axis) CNC CAM Platform**

[![CI](https://github.com/ZuyVladislav/OpenCAM/actions/workflows/ci.yml/badge.svg)](https://github.com/ZuyVladislav/OpenCAM/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)

OpenCAM is a modular open-source CAM system built on proven open-source computational geometry engines:
- **Open CASCADE Technology (`OCP`)** — STEP AP203/AP214 B-Rep import/export & Automatic Feature Recognition (AFR)
- **OpenCAMLib (`ocl`)** — 3D surface milling (`PathDropCutter`, `Waterline`)
- **Clipper2 (`pyclipr`)** — 2D polygon offsetting & pocket clearing
- **Trimesh & ezdxf** — STL/OBJ/PLY and DXF 2D contour I/O
- **Three.js + FastAPI** — Interactive 3D Web CAM Studio with material removal simulation & collision detection
- **Clean-Room Postprocessors** — HAAS SL-30/VF, Fanuc 0i-TF/MF, Siemens Sinumerik 840D sl

See [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) and [NOTICE](NOTICE) for full open-source attribution.
