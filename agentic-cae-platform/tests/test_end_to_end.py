#!/usr/bin/env python3
"""End-to-end verification suite for the Phase 1 Unified CAE Platform.

Verifies:
  1. Parametric Plate CAD -> Gmsh shell_quad (S4) -> CalculiX Modal FEA -> Post-processing plot
  2. Parametric Box CAD -> Gmsh 3D tet (C3D4) -> CalculiX Static FEA (named boundaries) -> Post-processing
  3. Parametric Cylinder CAD -> Gmsh 3D MSH 2.2 -> OpenFOAM gmshToFoam -> checkMesh -> potentialFoam -> Post-processing
  4. Unified FastAPI Gateway (sync + async polling) & Unified MCP Server (stdio handshake + tool calls)
"""

from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path

PLATFORM_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PLATFORM_ROOT))

from fastapi.testclient import TestClient
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

import cae_api_server
from cae_core import cad_engine, cfd_engine, fatigue_engine, fea_engine, job_store, mesh_engine, morph_engine, post_engine


def test_1_plate_modal_and_morph_fea() -> None:
    print("\n=== Test 1: CAD (plate) -> Gmsh (S4) -> CalculiX Modal -> PyGeM FFD + Taper Morph -> Re-solve ===")
    cad = cad_engine.create_parametric_cad(
        shape="plate",
        params={"lx": 10.0, "ly": 5.0, "thickness": 0.05},
        job_name="test_plate_modal",
    )
    job_id = cad["job_id"]
    mesh = mesh_engine.generate_mesh(job_id, mesh_size=0.5, mesh_type="shell_quad", target_solver="calculix", shell_element="S4")
    assert mesh["num_elements"] == 200 and "X_MIN" in mesh["boundary_node_counts"] and "Y_MAX" in mesh["boundary_node_counts"]

    fea_base = fea_engine.run_fea_on_job(
        job_id,
        analysis_type="modal",
        youngs_modulus=2.0e11,
        poissons_ratio=0.3,
        density=8000.0,
        fixed_boundaries=["X_MIN"],
        extra_boundary_lines=["NALL, 1, 2", "NALL, 6, 6", "Y_MAX, 4, 4"],
        num_modes=4,
    )
    assert fea_base["status"] == "completed", fea_base
    f1_base = fea_base["modes"][0]["freq_hz"]
    print(f"  Baseline job={job_id}, modes={[round(m['freq_hz'], 4) for m in fea_base['modes']]}")
    assert 0.40 < f1_base < 0.44

    # Morph: taper free tip width by 30% toward symmetry plane Y_MAX + apply PyGeM FFD camber
    morphed = morph_engine.morph_job_mesh(
        job_id,
        operations=[
            {"type": "taper", "axis": "x", "scale_y": [1.0, 0.7], "anchor": "max"},
            {
                "type": "ffd",
                "n_control_points": [3, 2, 2],
                "control_point_displacements": [
                    {"index": [1, 0, 0], "dz": 0.08},
                    {"index": [1, 1, 0], "dz": 0.08},
                    {"index": [1, 0, 1], "dz": 0.08},
                    {"index": [1, 1, 1], "dz": 0.08},
                ],
            },
        ],
        clone_to_new_job=True,
        new_job_name="test_plate_taper_ffd",
    )
    m_id = morphed["job_id"]
    assert (job_store.resolve_job_dir(m_id) / morphed["comparison_plot"]).is_file()
    fea_morph = fea_engine.run_fea_on_job(
        m_id,
        analysis_type="modal",
        youngs_modulus=2.0e11,
        poissons_ratio=0.3,
        density=8000.0,
        fixed_boundaries=["X_MIN"],
        extra_boundary_lines=["Y_MAX, 4, 4"],
        num_modes=4,
    )
    assert fea_morph["status"] == "completed", fea_morph
    f1_morph = fea_morph["modes"][0]["freq_hz"]
    print(f"  Morphed  job={m_id}, max_disp={morphed['max_displacement_m']} m, f1={f1_base:.4f} -> {f1_morph:.4f} Hz")
    assert f1_morph > f1_base, "Expected tapered + cambered cantilever to have higher fundamental frequency!"

    post = post_engine.generate_job_summary_plot(m_id)
    assert (job_store.resolve_job_dir(m_id) / post["summary_plot"]).is_file()


def test_2_box_static_fea_and_fatigue_workflow() -> None:
    print("\n=== Test 2: CAD (box) -> Gmsh (3D C3D10) -> CalculiX Static FEA -> pyLife Fatigue (CA + Rainflow) ===")
    cad = cad_engine.create_parametric_cad(
        shape="box",
        params={"lx": 1.0, "ly": 0.1, "lz": 0.1},
        job_name="test_box_fatigue",
    )
    job_id = cad["job_id"]
    # Use quadratic C3D10 tets for accurate notch/root bending stress recovery
    mesh = mesh_engine.generate_mesh(job_id, mesh_size=0.06, mesh_type="tet2", target_solver="calculix")
    assert mesh["num_elements"] > 40 and mesh["element_type"] == "C3D10"

    # Apply tip load Fz = -40 kN -> nominal root bending stress ~ 240 MPa
    fea = fea_engine.run_fea_on_job(
        job_id,
        analysis_type="static",
        youngs_modulus=2.0e11,
        poissons_ratio=0.3,
        fixed_boundaries=["X_MIN"],
        cload={"boundary": "X_MAX", "dof": 3, "total_force": -40000.0},
    )
    assert fea["status"] == "completed", fea
    manifest = job_store.load_manifest(job_id)
    print(f"  FEA job={job_id}, C3D10 elems={mesh['num_elements']}, max_vm={manifest['kpis']['max_von_mises_pa']/1e6:.2f} MPa")

    # 2a. Constant-amplitude pulsating load (R = 0.0, FKM Goodman, Haibach)
    fat_ca = fatigue_engine.run_fatigue_on_job(
        job_id,
        sd_mpa=200.0,
        nd_cycles=1.0e6,
        k_1=5.0,
        uts_mpa=600.0,
        fkm_m=0.3,
        equistress_method="signed_mises",
        meanstress_method="fkm_goodman",
        miner_rule="haibach",
        load_ratio_r=0.0,
        design_life_cycles=1.0e6,
    )
    print(
        f"  Fatigue (CA R=0): verdict={fat_ca['verdict']}, hotspot_node={fat_ca['hotspot']['node_id']}, "
        f"amp={fat_ca['hotspot']['eq_stress_amp_mpa']:.1f} MPa, life={fat_ca['hotspot']['min_life']:.2e} cyc, "
        f"SF={fat_ca['hotspot']['min_safety_factor']}"
    )
    assert fat_ca["hotspot"]["eq_stress_amp_mpa"] > 50.0
    assert (job_store.resolve_job_dir(job_id) / fat_ca["summary_plot"]).is_file()

    # 2b. Variable-amplitude duty cycle via pyLife Rainflow + Palmgren-Miner
    fat_rf = fatigue_engine.run_fatigue_on_job(
        job_id,
        sd_mpa=200.0,
        nd_cycles=1.0e6,
        k_1=5.0,
        equistress_method="signed_mises",
        meanstress_method="fkm_goodman",
        miner_rule="haibach",
        load_history=[0.0, 1.0, -0.5, 0.8, -0.9, 0.4, -0.2, 0.0],
        design_life_cycles=1.0e5,
    )
    print(
        f"  Fatigue (Rainflow): cycles={len(fat_rf['rainflow_cycles'])}, verdict={fat_rf['verdict']}, "
        f"min_blocks={fat_rf['hotspot']['min_life']:.2e}, max_damage/block={fat_rf['hotspot']['max_damage']:.3e}"
    )
    assert len(fat_rf["rainflow_cycles"]) >= 2 and fat_rf["hotspot"]["max_damage"] > 0.0


def test_3_cylinder_cad_morph_to_openfoam_cfd() -> None:
    print("\n=== Test 3: CAD (cylinder) -> Gmsh (MSH 2.2) -> Bulge + PyGeM RBF Morph -> OpenFOAM gmshToFoam -> potentialFoam ===")
    cad = cad_engine.create_parametric_cad(
        shape="cylinder",
        params={"radius": 0.05, "length": 0.3},
        job_name="test_pipe_cfd",
    )
    job_id = cad["job_id"]
    mesh = mesh_engine.generate_mesh(job_id, mesh_size=0.025, mesh_type="tet", target_solver="openfoam")
    assert mesh["num_elements"] > 100 and set(mesh["boundary_node_counts"].keys()) == {"INLET", "OUTLET", "WALL"}

    # Morph straight pipe into a 35% center-bulged diffuser + subtle PyGeM RBF shift while keeping INLET/OUTLET pinned
    morphed = morph_engine.morph_job_mesh(
        job_id,
        operations=[
            {"type": "bulge", "axis": "z", "center": 0.5, "sigma": 0.22, "factor": 0.35, "pin_ends": True},
            {
                "type": "rbf",
                "original_control_points": [
                    [0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.3],
                    [0.05, 0.0, 0.15],
                    [-0.05, 0.0, 0.15],
                    [0.0, 0.05, 0.15],
                    [0.0, -0.05, 0.15],
                ],
                "deformed_control_points": [
                    [0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.3],
                    [0.05, 0.004, 0.15],
                    [-0.05, 0.004, 0.15],
                    [0.0, 0.054, 0.15],
                    [0.0, -0.046, 0.15],
                ],
                "radius": 0.15,
            },
        ],
        clone_to_new_job=True,
        new_job_name="test_diffuser_cfd",
    )
    m_id = morphed["job_id"]
    print(f"  Morphed pipe->diffuser job={m_id}, max_disp={morphed['max_displacement_m']} m, bbox_after={morphed['bbox_after']}")

    of_files = {
        "0/U": """FoamFile { version 2.0; format ascii; class volVectorField; object U; }
dimensions [0 1 -1 0 0 0 0];
internalField uniform (0 0 1);
boundaryField {
    INLET  { type fixedValue; value uniform (0 0 1); }
    OUTLET { type zeroGradient; }
    WALL   { type slip; }
}
""",
        "0/p": """FoamFile { version 2.0; format ascii; class volScalarField; object p; }
dimensions [0 2 -2 0 0 0 0];
internalField uniform 0;
boundaryField {
    INLET  { type zeroGradient; }
    OUTLET { type fixedValue; value uniform 0; }
    WALL   { type zeroGradient; }
}
""",
        "system/controlDict": """FoamFile { version 2.0; format ascii; class dictionary; object controlDict; }
application potentialFoam;
startFrom startTime;
startTime 0;
stopAt endTime;
endTime 1;
deltaT 1;
writeControl timeStep;
writeInterval 1;
writeFormat ascii;
writePrecision 6;
writeCompression off;
timeFormat general;
timePrecision 6;
runTimeModifiable true;
""",
        "system/fvSchemes": """FoamFile { version 2.0; format ascii; class dictionary; object fvSchemes; }
ddtSchemes { default steadyState; }
gradSchemes { default Gauss linear; }
divSchemes { default none; }
laplacianSchemes { default Gauss linear corrected; }
interpolationSchemes { default linear; }
snGradSchemes { default corrected; }
""",
        "system/fvSolution": """FoamFile { version 2.0; format ascii; class dictionary; object fvSolution; }
solvers {
    Phi { solver GAMG; smoother GaussSeidel; tolerance 1e-06; relTol 0.01; }
    p   { solver GAMG; smoother GaussSeidel; tolerance 1e-06; relTol 0.01; }
}
potentialFlow { nNonOrthogonalCorrectors 2; }
""",
    }
    cfd = cfd_engine.run_cfd_case(
        files=of_files,
        solver="potentialFoam",
        job_id=m_id,
        use_job_gmsh_mesh=True,
    )
    print(f"  OpenFOAM diffuser status={cfd['status']}, checkMesh={cfd['checkmesh']}")
    assert cfd["status"] == "completed", cfd
    assert cfd["checkmesh"]["mesh_ok"] is True
    assert cfd["checkmesh"]["cells"] > 100
    post = post_engine.generate_job_summary_plot(m_id)
    assert (job_store.resolve_job_dir(m_id) / post["summary_plot"]).is_file()


def test_4_api_and_mcp() -> None:
    print("\n=== Test 4: Unified FastAPI Gateway (CAD->Mesh->Morph->FEA->Fatigue) & MCP Stdio Server ===")
    client = TestClient(cae_api_server.app)
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["morph"]["pygem_installed"] is True and r.json()["fatigue"]["pylife_installed"] is True, r.text
    print("  API /health OK | PyGeM:", r.json()["morph"]["pygem_installed"], "| pyLife:", r.json()["fatigue"]["pylife_version"])

    # Test CAD -> Mesh -> Morph (twist 15 deg) -> Static FEA -> Fatigue via REST API
    cad = client.post("/cad", json={"shape": "box", "params": {"lx": 0.5, "ly": 0.1, "lz": 0.1}, "job_name": "api_box_fat"}).json()
    jid = cad["job_id"]
    m = client.post(f"/jobs/{jid}/mesh", json={"mesh_size": 0.05, "mesh_type": "tet", "target_solver": "calculix"})
    assert m.status_code == 200, m.text
    mr = client.post(
        f"/jobs/{jid}/morph",
        json={"operations": [{"type": "twist", "axis": "x", "angle_deg": 15.0}], "clone_to_new_job": True},
    )
    assert mr.status_code == 200, mr.text
    morphed_jid = mr.json()["job_id"]
    sub = client.post(
        f"/jobs/{morphed_jid}/fea",
        json={
            "analysis_type": "static",
            "fixed_boundaries": ["X_MIN"],
            "cload": {"boundary": "X_MAX", "dof": 3, "total_force": -50000.0},
            "run_async": True,
        },
    )
    assert sub.status_code == 200 and sub.json()["status"] == "queued"
    for _ in range(40):
        st = client.get(f"/jobs/{morphed_jid}").json()
        if st["status"] in ("completed", "failed", "timeout"):
            break
        time.sleep(0.25)
    assert st["status"] == "completed", st
    fr = client.post(f"/jobs/{morphed_jid}/fatigue", json={"sd_mpa": 200.0, "load_ratio_r": -1.0, "miner_rule": "haibach"})
    assert fr.status_code == 200, fr.text
    print(f"  API morphed FEA -> pyLife Fatigue OK: verdict={fr.json()['verdict']}, SF={fr.json()['hotspot']['min_safety_factor']}")

    # Test MCP stdio protocol
    async def run_mcp_test() -> None:
        params = StdioServerParameters(
            command="python3",
            args=[str(PLATFORM_ROOT / "cae_mcp_server.py"), "--transport", "stdio"],
            cwd=str(PLATFORM_ROOT),
        )
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                tools = await session.list_tools()
                names = [t.name for t in tools.tools]
                print(f"  MCP tools ({len(names)}): {names}")
                assert len(names) == 14 and "morph_geometry" in names and "run_fatigue" in names
                info = json.loads((await session.call_tool("get_platform_info", {})).content[0].text)
                assert info["morph"]["pygem_installed"] is True and info["fatigue"]["pylife_installed"] is True
                print("  MCP get_platform_info (with PyGeM + pyLife) OK!")

    asyncio.run(run_mcp_test())


if __name__ == "__main__":
    test_1_plate_modal_and_morph_fea()
    test_2_box_static_fea_and_fatigue_workflow()
    test_3_cylinder_cad_morph_to_openfoam_cfd()
    test_4_api_and_mcp()
    print("\nALL PHASE 1 + PYGEM MORPHING + PYLIFE FATIGUE END-TO-END TESTS PASSED!")
