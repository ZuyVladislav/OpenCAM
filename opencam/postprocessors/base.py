"""Base modular CNC postprocessor interface and formatting utilities."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional

from opencam.models.cldata import SetupToolpath
from opencam.models.machines import MachineProfile

_TRANSLIT = {
    "А": "A", "Б": "B", "В": "V", "Г": "G", "Д": "D", "Е": "E", "Ё": "E", "Ж": "ZH",
    "З": "Z", "И": "I", "Й": "J", "К": "K", "Л": "L", "М": "M", "Н": "N", "О": "O",
    "П": "P", "Р": "R", "С": "S", "Т": "T", "У": "U", "Ф": "F", "Х": "X", "Ц": "CZ",
    "Ч": "CH", "Ш": "SH", "Щ": "SHH", "Ъ": "", "Ы": "Y", "Ь": "", "Э": "E", "Ю": "YU",
    "Я": "YA", "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "e",
    "ж": "zh", "з": "z", "и": "i", "й": "j", "к": "k", "л": "l", "м": "m", "н": "n",
    "о": "o", "п": "p", "р": "r", "с": "s", "т": "t", "у": "u", "ф": "f", "х": "x",
    "ц": "cz", "ч": "ch", "ш": "sh", "щ": "shh", "ъ": "", "ы": "y", "ь": "", "э": "e",
    "ю": "yu", "я": "ya", "Ø": "D", "ø": "d", "°": "deg", "—": "-", "–": "-",
}


def sanitize_comment(text: str) -> str:
    """Transliterate Cyrillic and strip unsafe parentheses for CNC controllers."""
    out = []
    for ch in text:
        if ch in ("(", ")"):
            continue
        if ch in _TRANSLIT:
            out.append(_TRANSLIT[ch])
        elif 32 <= ord(ch) <= 126:
            out.append(ch)
        else:
            out.append(" ")
    return "".join(out).strip()


def fmt_num(value: float, decimals: int = 3) -> str:
    """Format CNC coordinate with trailing decimal point (e.g. 27.0 -> '27.', 1.500 -> '1.5')."""
    if abs(value) < 5e-5:
        value = 0.0
    s = f"{value:.{decimals}f}".rstrip("0")
    if not s.endswith("."):
        return s
    return s


@dataclass
class PostContext:
    """Modal state tracker for clean, non-redundant CNC G-code generation."""

    machine: MachineProfile
    wcs_code: str = "G54"
    modal_g: Optional[str] = None
    modal_x: Optional[float] = None
    modal_y: Optional[float] = None
    modal_z: Optional[float] = None
    modal_a: Optional[float] = None
    modal_b: Optional[float] = None
    modal_c: Optional[float] = None
    modal_w: Optional[float] = None
    modal_f: Optional[float] = None
    coolant_on: bool = False
    spindle_on: bool = False
    live_spindle_on: bool = False
    c_axis_engaged: bool = False
    polar_active: bool = False
    rtcp_active: bool = False
    tilted_plane_active: bool = False
    wcs_emitted: bool = False
    lines: list[str] = field(default_factory=list)

    def reset_motion_modals(self) -> None:
        self.modal_g = None
        self.modal_x = None
        self.modal_y = None
        self.modal_z = None
        self.modal_a = None
        self.modal_b = None
        self.modal_c = None
        self.modal_w = None
        self.modal_f = None


class PostProcessor(ABC):
    """Abstract base class for clean-room CNC postprocessors."""

    key: str = "base"
    display_name: str = "Base Postprocessor"
    file_extension: str = ".nc"

    @abstractmethod
    def post_process(self, setup_tp: SetupToolpath, machine: MachineProfile, wcs_code: str = "G54") -> str:
        """Convert SetupToolpath CLData IR into controller-ready NC G-code."""


_REGISTRY: dict[str, type[PostProcessor]] = {}


def register_postprocessor(cls: type[PostProcessor]) -> type[PostProcessor]:
    _REGISTRY[cls.key] = cls
    return cls


def get_postprocessor(key: str) -> PostProcessor:
    k = key.lower().strip()
    if k not in _REGISTRY:
        raise KeyError(f"Unknown postprocessor '{key}'. Available: {sorted(_REGISTRY)}")
    return _REGISTRY[k]()


def list_postprocessors() -> list[dict[str, str]]:
    return [
        {"key": cls.key, "name": cls.display_name, "extension": cls.file_extension}
        for cls in _REGISTRY.values()
    ]
