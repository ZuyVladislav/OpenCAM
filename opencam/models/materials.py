"""Engineering workpiece material database (GOST / ISO 513) with Kienzle specific cutting force parameters."""

from __future__ import annotations

from pydantic import BaseModel, Field


class MaterialSpec(BaseModel):
    """Engineering material entry for cutting speed/feed calculation and spindle power verification."""

    key: str
    name: str
    gost_grade: str
    iso_group: str  # P (Steel) | M (Stainless) | K (Cast Iron) | N (Non-Ferrous) | S (Superalloy/Ti)
    hardness_hb: int = Field(gt=0)
    density_kg_m3: float = Field(gt=0.0)
    kc1_1_mpa: float = Field(gt=100.0, description="Kienzle specific cutting force kc1.1 (N/mm^2) at h=1mm")
    mc_exponent: float = Field(default=0.25, gt=0.05, lt=0.6, description="Kienzle chip-thickness exponent mc")
    vc_factor: float = Field(default=1.0, gt=0.05, description="Cutting speed multiplier relative to Steel 45")
    feed_factor: float = Field(default=1.0, gt=0.1, description="Feed multiplier relative to Steel 45")
    recommended_coolant: str = "flood"
    notes: str = ""


_BUILTIN_MATERIALS: dict[str, MaterialSpec] = {
    "steel_45": MaterialSpec(
        key="steel_45",
        name="Steel 45 (Medium Carbon / C45)",
        gost_grade="Сталь 45 (ГОСТ 1050)",
        iso_group="P",
        hardness_hb=195,
        density_kg_m3=7850.0,
        kc1_1_mpa=1950.0,
        mc_exponent=0.25,
        vc_factor=1.0,
        feed_factor=1.0,
        recommended_coolant="flood",
        notes="Baseline structural carbon steel for shafts, fittings, flanges.",
    ),
    "steel_40x": MaterialSpec(
        key="steel_40x",
        name="Alloy Steel 40X (41Cr4)",
        gost_grade="40Х (ГОСТ 4543)",
        iso_group="P",
        hardness_hb=235,
        density_kg_m3=7850.0,
        kc1_1_mpa=2150.0,
        mc_exponent=0.25,
        vc_factor=0.88,
        feed_factor=0.92,
        recommended_coolant="flood",
        notes="Chromium alloy steel for high-strength shafts and gears.",
    ),
    "stainless_12x18h10t": MaterialSpec(
        key="stainless_12x18h10t",
        name="Stainless 12X18H10T (AISI 321)",
        gost_grade="12Х18Н10Т (ГОСТ 5632)",
        iso_group="M",
        hardness_hb=180,
        density_kg_m3=7920.0,
        kc1_1_mpa=2350.0,
        mc_exponent=0.23,
        vc_factor=0.62,
        feed_factor=0.82,
        recommended_coolant="flood",
        notes="Austenitic stainless steel; work-hardening sensitive, maintain sharp edge & steady chip load.",
    ),
    "stainless_304": MaterialSpec(
        key="stainless_304",
        name="Stainless AISI 304 (08X18H10)",
        gost_grade="08Х18Н10 / AISI 304",
        iso_group="M",
        hardness_hb=175,
        density_kg_m3=7900.0,
        kc1_1_mpa=2250.0,
        mc_exponent=0.23,
        vc_factor=0.65,
        feed_factor=0.85,
        recommended_coolant="flood",
        notes="General-purpose austenitic stainless steel.",
    ),
    "aluminum_d16t": MaterialSpec(
        key="aluminum_d16t",
        name="Aluminum D16T (2024-T4)",
        gost_grade="Д16Т (ГОСТ 4784)",
        iso_group="N",
        hardness_hb=120,
        density_kg_m3=2780.0,
        kc1_1_mpa=820.0,
        mc_exponent=0.24,
        vc_factor=2.35,
        feed_factor=1.2,
        recommended_coolant="flood",
        notes="Aerospace duralumin; high cutting speeds, polished flutes recommended.",
    ),
    "aluminum_6061": MaterialSpec(
        key="aluminum_6061",
        name="Aluminum 6061-T6 (AD33)",
        gost_grade="АД33 / 6061-T6",
        iso_group="N",
        hardness_hb=95,
        density_kg_m3=2700.0,
        kc1_1_mpa=760.0,
        mc_exponent=0.24,
        vc_factor=2.5,
        feed_factor=1.25,
        recommended_coolant="flood",
        notes="Easy-machining structural aluminum alloy.",
    ),
    "brass_ls59": MaterialSpec(
        key="brass_ls59",
        name="Free-Machining Brass LS59-1 (CuZn39Pb3)",
        gost_grade="ЛС59-1 (ГОСТ 15527)",
        iso_group="N",
        hardness_hb=115,
        density_kg_m3=8450.0,
        kc1_1_mpa=720.0,
        mc_exponent=0.22,
        vc_factor=1.85,
        feed_factor=1.15,
        recommended_coolant="mist",
        notes="Short-chipping leaded brass ideal for hydraulic fittings and valves.",
    ),
    "bronze_braj9": MaterialSpec(
        key="bronze_braj9",
        name="Aluminum Bronze BrAJ9-4 (CuAl9Fe4)",
        gost_grade="БрАЖ9-4 (ГОСТ 18175)",
        iso_group="N",
        hardness_hb=145,
        density_kg_m3=7500.0,
        kc1_1_mpa=1050.0,
        mc_exponent=0.23,
        vc_factor=1.35,
        feed_factor=1.0,
        recommended_coolant="flood",
        notes="Wear-resistant bearing bronze for bushings and sleeves.",
    ),
    "cast_iron_sch20": MaterialSpec(
        key="cast_iron_sch20",
        name="Grey Cast Iron SCh20 (EN-GJL-200)",
        gost_grade="СЧ20 (ГОСТ 1412)",
        iso_group="K",
        hardness_hb=200,
        density_kg_m3=7200.0,
        kc1_1_mpa=1250.0,
        mc_exponent=0.26,
        vc_factor=1.1,
        feed_factor=1.1,
        recommended_coolant="off",
        notes="Short-chipping grey cast iron; often machined dry or with mist.",
    ),
    "titanium_vt6": MaterialSpec(
        key="titanium_vt6",
        name="Titanium VT6 (Ti-6Al-4V)",
        gost_grade="ВТ6 (ГОСТ 19807) / Ti-6Al-4V",
        iso_group="S",
        hardness_hb=330,
        density_kg_m3=4430.0,
        kc1_1_mpa=1650.0,
        mc_exponent=0.24,
        vc_factor=0.35,
        feed_factor=0.75,
        recommended_coolant="flood",
        notes="Low thermal conductivity; keep cutting speed low and flood coolant high.",
    ),
}

_MATERIAL_ALIASES: dict[str, str] = {
    "titanium_ti6al4v": "titanium_vt6",
    "ti6al4v": "titanium_vt6",
    "d16t": "aluminum_d16t",
    "40x": "steel_40x",
    "12x18h10t": "stainless_12x18h10t",
    "brass": "brass_ls59",
    "cast_iron": "cast_iron_sch20",
}


def get_material(key: str) -> MaterialSpec:
    k = key.lower().strip()
    k = _MATERIAL_ALIASES.get(k, k)
    if k in _BUILTIN_MATERIALS:
        return _BUILTIN_MATERIALS[k].model_copy(deep=True)
    return _BUILTIN_MATERIALS["steel_45"].model_copy(deep=True)


def list_materials() -> list[MaterialSpec]:
    return [m.model_copy(deep=True) for m in _BUILTIN_MATERIALS.values()]
