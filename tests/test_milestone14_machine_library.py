"""Milestone 14 verification tests: 12-machine industrial library (YAML + STEP enclosure + dynamics)."""

from __future__ import annotations

from pathlib import Path

from opencam.models.machine_library import (
    export_machine_enclosure_step,
    export_machine_library_yaml,
    get_industrial_machine_library,
)


def test_industrial_machine_library_12_models_and_exports(tmp_path: Path) -> None:
    lib = get_industrial_machine_library()
    assert len(lib) >= 12
    expected = {
        "lathe_16a20f3_baltsystem",
        "baltsystem_nc310_3axis",
        "haas_st20_lathe",
        "haas_sl30_turnmill",
        "haas_vf2_3axis",
        "haas_umc750_5axis",
        "dmg_ctx_beta_800",
        "dmg_dmc_635_v",
        "dmg_dmu_50_5axis",
        "swiss_dual_ch_waitm",
        "okuma_mu5000v_5axis",
        "mazak_integrex_i200",
    }
    assert expected.issubset(set(lib.keys()))

    for key, defn in lib.items():
        assert defn.motion_dynamics is not None, f"{key} missing motion_dynamics"
        assert defn.motion_dynamics["tool_change_sec"] > 0.0
        assert len(defn.nodes) >= 3
        assert len(defn.collision_pairs) >= 1

    # Verify Swiss 2-channel config
    swiss = lib["swiss_dual_ch_waitm"]
    assert swiss.channels == 2 and swiss.has_sub_spindle is True

    # Export YAML files
    yaml_files = export_machine_library_yaml(tmp_path / "machines_yaml")
    assert len(yaml_files) == len(lib)
    assert all(fp.exists() and fp.stat().st_size > 100 for fp in yaml_files)

    # Export real STEP enclosure solid for 16A20F3 / Balt-System and DMU 50
    for key in ("lathe_16a20f3_baltsystem", "dmg_dmu_50_5axis"):
        step_fp = export_machine_enclosure_step(key, tmp_path / f"{key}.step")
        assert step_fp.exists() and step_fp.stat().st_size > 500
