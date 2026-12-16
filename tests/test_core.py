"""Tests for OpenFOAM Studio core engine, persistence, units, and commands."""

import os
import unittest
import tempfile
from pathlib import Path
import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("PYVISTA_OFF_SCREEN", "true")

from openfoam_studio.models.case_model import (
    CaseModel, BoundaryCondition, BoundaryType, TurbulenceModelType, SolverType, FluidProperties
)
from openfoam_studio.core.generator import CaseGenerator
from openfoam_studio.core.log_parser import OpenFOAMLogParser
from openfoam_studio.core.mesh_builder import MeshBuilder
from openfoam_studio.core.units import Units, UnitCategory
from openfoam_studio.core.project_manager import ProjectManager
from openfoam_studio.core.commands import (
    CommandStack, ModifyBoundaryCommand, ModifyFluidCommand, ModifyAttributeCommand
)
from openfoam_studio.core.docker_runner import DockerRunner
from openfoam_studio.core.yplus_calculator import YPlusCalculator
from openfoam_studio.core.mesh_quality import MeshQualityInspector
from openfoam_studio.core.parallel import ParallelManager
from openfoam_studio.core.blockmesh_studio import BlockMeshStudio, BlockMeshGrading
from openfoam_studio.core.probes import ProbeExtractor
from openfoam_studio.core.compressible import CompressibleCalculator
from openfoam_studio.core.benchmarks import BenchmarkSuite
from openfoam_studio.core.foam_reader import OpenFOAMCaseReader
from openfoam_studio.core.foam_field_reader import OpenFOAMFieldReader
from openfoam_studio.core.post_processor import PostProcessingEngine
from openfoam_studio.core.parametric_sweep import ParametricSweepRunner
from openfoam_studio.core.dict_validator import OpenFOAMDictValidator
from openfoam_studio.core.solver_env import SolverEnvironmentInspector
from openfoam_studio.core.cad_composer import CADSceneComposer, CSGPrimitive
from openfoam_studio.core.grid_convergence import GridConvergenceEngine
from openfoam_studio.core.case_comparator import CaseComparatorEngine
from openfoam_studio.core.setup_wizards import GuidedSetupWizardEngine
from openfoam_studio.core.materials import MaterialLibrary
from openfoam_studio.core.pareto_optimizer import ParetoOptimizerEngine
from openfoam_studio.core.hpc_generator import HPCScriptGenerator, HPCJobConfig
from openfoam_studio.core.async_worker import AsyncWorkerManager
from openfoam_studio.core.engineering_guide import EngineeringReferenceGuide
from openfoam_studio.core.uncertainty_quantification import UncertaintyQuantificationEngine
from openfoam_studio.core.html_report_exporter import HTMLReportExporter
from openfoam_studio.core.field_calculator import FieldExpressionCalculator
from openfoam_studio.core.adjoint_optimizer import AdjointSensitivityEngine
from openfoam_studio.core.macro_recorder import PythonMacroExporter
from openfoam_studio.core.rom_pod_dmd import ReducedOrderModelEngine
from openfoam_studio.core.spectral_fft import SpectralFFTAnalyzer
from openfoam_studio.core.quad_storyboard import QuadStoryboardExporter
from openfoam_studio.core.numerical_solver import BuiltInNumericalSolver
from openfoam_studio.core.runner import OpenFOAMRunner
from openfoam_studio.core.cad_importer import CADImporter
from openfoam_studio.cli import run_cli
from openfoam_studio.core.amr_estimator import AdaptiveMeshRefinementEngine
from openfoam_studio.core.checkmesh_auditor import CheckMeshAuditor
from openfoam_studio.core.animation_exporter import TransientAnimationExporter
import openfoam_studio


class TestOpenFOAMStudioCore(unittest.TestCase):

    def test_case_model_initialization(self):
        model = CaseModel()
        self.assertEqual(model.case_name, "Cavity_Or_Channel_Study")
        self.assertIn("inlet", model.boundaries)
        self.assertIn("outlet", model.boundaries)
        self.assertEqual(model.boundaries["inlet"].btype, BoundaryType.VELOCITY_INLET)
        self.assertEqual(model.boundaries["inlet"].velocity, (1.0, 0.0, 0.0))

    def test_case_generator(self):
        model = CaseModel()
        generator = CaseGenerator(model)
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_path = Path(tmp_dir)
            files = generator.generate_case_files(out_path)

            expected_files = [
                "0/U", "0/p", "0/k", "0/omega", "0/nut",
                "constant/transportProperties", "constant/turbulenceProperties",
                "system/controlDict", "system/fvSchemes", "system/fvSolution",
                "system/blockMeshDict"
            ]
            for ef in expected_files:
                self.assertIn(ef, files)
                self.assertTrue((out_path / ef).exists())

            # Verify contents of 0/U
            u_content = (out_path / "0/U").read_text()
            self.assertIn("fixedValue;", u_content)
            self.assertIn("uniform (1.0 0.0 0.0);", u_content)
            self.assertIn("inletOutlet;", u_content)
            self.assertIn("noSlip;", u_content)

            # Verify contents of system/controlDict
            ctrl_content = (out_path / "system/controlDict").read_text()
            self.assertIn("application     simpleFoam;", ctrl_content)

    def test_log_parser(self):
        parser = OpenFOAMLogParser()
        log_sample = [
            "Time = 42\n",
            "smoothSolver:  Solving for Ux, Initial residual = 0.054321, Final residual = 0.001, No Iterations 5\n",
            "smoothSolver:  Solving for Uy, Initial residual = 0.012345, Final residual = 0.0005, No Iterations 5\n",
            "GAMG:  Solving for p, Initial residual = 0.098765, Final residual = 0.002, No Iterations 10\n",
            "ExecutionTime = 1.25 s  ClockTime = 1 s\n",
            "Time = 43\n"
        ]

        completed_point = None
        for line in log_sample:
            pt, _ = parser.parse_line(line)
            if pt:
                completed_point = pt

        self.assertIsNotNone(completed_point)
        self.assertEqual(completed_point.time, 42.0)
        self.assertAlmostEqual(completed_point.residuals["Ux"], 0.054321)
        self.assertAlmostEqual(completed_point.residuals["Uy"], 0.012345)
        self.assertAlmostEqual(completed_point.residuals["p"], 0.098765)

    def test_unit_conversions(self):
        # Velocity conversions
        self.assertAlmostEqual(Units.to_si(72.0, "km/h", UnitCategory.VELOCITY), 20.0)
        self.assertAlmostEqual(Units.from_si(20.0, "km/h", UnitCategory.VELOCITY), 72.0)
        self.assertAlmostEqual(Units.to_si(1.0, "m/s", UnitCategory.VELOCITY), 1.0)

        # Pressure conversions
        self.assertAlmostEqual(Units.to_si(1.0, "bar", UnitCategory.PRESSURE), 100000.0)
        self.assertAlmostEqual(Units.to_si(1.0, "kPa", UnitCategory.PRESSURE), 1000.0)

        # Length conversions
        self.assertAlmostEqual(Units.to_si(500.0, "mm", UnitCategory.LENGTH), 0.5)

    def test_project_manager_persistence(self):
        model = CaseModel(case_name="Aerodynamics_Airfoil_Test")
        model.boundaries["inlet"].velocity = (25.0, 2.0, 0.0)
        model.fluid.density = 1000.0  # Water test

        with tempfile.TemporaryDirectory() as tmp_dir:
            proj_file = Path(tmp_dir) / "test_case.foamproj"
            saved_file = ProjectManager.save_project(model, proj_file)
            self.assertTrue(saved_file.exists())

            loaded_model = ProjectManager.load_project(saved_file)
            self.assertEqual(loaded_model.case_name, "Aerodynamics_Airfoil_Test")
            self.assertEqual(loaded_model.boundaries["inlet"].velocity, (25.0, 2.0, 0.0))
            self.assertEqual(loaded_model.fluid.density, 1000.0)

    def test_command_undo_redo(self):
        model = CaseModel()
        stack = CommandStack()

        # Modify boundary via command
        new_bc = BoundaryCondition(name="inlet", btype=BoundaryType.VELOCITY_INLET, velocity=(50.0, 0.0, 0.0))
        cmd = ModifyBoundaryCommand(model, "inlet", new_bc)

        stack.execute(cmd)
        self.assertEqual(model.boundaries["inlet"].velocity, (50.0, 0.0, 0.0))
        self.assertTrue(stack.can_undo)

        # Undo
        stack.undo()
        self.assertEqual(model.boundaries["inlet"].velocity, (1.0, 0.0, 0.0))
        self.assertTrue(stack.can_redo)

        # Redo
        stack.redo()
        self.assertEqual(model.boundaries["inlet"].velocity, (50.0, 0.0, 0.0))

    def test_docker_runner_command_generation(self):
        from unittest.mock import patch

        case_dir = Path("/tmp/foam_test")
        cmd = DockerRunner.get_container_command("simpleFoam", case_dir, args=["-parallel"])
        self.assertIn("run", cmd)
        self.assertIn("-v", cmd)
        self.assertIn("simpleFoam -parallel", cmd[-1])

        # Docker daemon active without cached OpenFOAM image must not claim container readiness
        with patch.object(DockerRunner, "is_docker_available", return_value=True), \
             patch.object(DockerRunner, "is_image_available", return_value=False):
            self.assertFalse(DockerRunner.is_container_solver_ready())


    def test_yplus_calculator(self):
        res = YPlusCalculator.calculate(
            velocity=20.0,
            characteristic_length=1.0,
            kinematic_viscosity=1.5e-5,
            density=1.225,
            target_yplus=30.0
        )
        self.assertGreater(res.reynolds_number, 1e6)
        self.assertEqual(res.regime, "Turbulent")
        self.assertGreater(res.first_cell_height, 0.0)
        self.assertGreater(res.first_cell_height_mm, 0.01)
        self.assertGreater(res.estimated_bl_thickness_mm, 1.0)

    def test_force_parsing(self):
        parser = OpenFOAMLogParser()
        lines = [
            "Time = 50\n",
            "smoothSolver:  Solving for Ux, Initial residual = 0.001, Final residual = 0.0001, No Iterations 5\n",
            "forceCoeffs forceCoeffs1 write:\n",
            "    Cd = 0.42150 (pressure: 0.35, viscous: 0.0715)\n",
            "    Cl = 0.08500 (pressure: 0.08, viscous: 0.005)\n",
            "    Cm = -0.01200\n",
            "Time = 51\n"
        ]
        comp_res, comp_force = None, None
        for l in lines:
            r, f = parser.parse_line(l)
            if r: comp_res = r
            if f: comp_force = f

        self.assertIsNotNone(comp_force)
        self.assertAlmostEqual(comp_force.cd, 0.42150)
        self.assertAlmostEqual(comp_force.cl, 0.08500)
        self.assertAlmostEqual(comp_force.cm, -0.01200)

    def test_thermal_case_generation(self):
        model = CaseModel()
        model.solver_settings.solver = SolverType.BUOYANT_SIMPLE_FOAM
        generator = CaseGenerator(model)
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_path = Path(tmp_dir)
            files = generator.generate_case_files(out_path)
            self.assertIn("0/T", files)
            self.assertIn("constant/g", files)
            self.assertTrue((out_path / "0/T").exists())
            self.assertTrue((out_path / "constant/g").exists())

            t_content = (out_path / "0/T").read_text()
            self.assertIn("dimensions      [0 0 0 1 0 0 0];", t_content)

    def test_mesh_quality_inspector(self):
        model = CaseModel()
        domain, _ = MeshBuilder.build_channel_with_obstacle(model.geometry)
        report, annotated = MeshQualityInspector.evaluate_mesh(domain)
        self.assertGreater(report.total_cells, 0)
        self.assertEqual(report.inverted_cells_count, 0)
        self.assertIn("CellVolume", annotated.cell_data)
        self.assertIn("AspectRatio", annotated.cell_data)
        self.assertIn(report.overall_quality_rating, [
            "Excellent (Isotropic)",
            "Good (Acceptable for boundary layers)",
            "Fair (High Aspect Ratio)"
        ])

    def test_parallel_manager_and_decompose_dict(self):
        pipeline = ParallelManager.get_parallel_solve_pipeline("simpleFoam", 4)
        self.assertEqual(len(pipeline), 3)
        self.assertEqual(pipeline[0][0], "decomposePar")
        self.assertIn("simpleFoam", pipeline[1][1])
        self.assertEqual(pipeline[2][0], "reconstructPar")

        model = CaseModel()
        model.solver_settings.num_processors = 4
        generator = CaseGenerator(model)
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_path = Path(tmp_dir)
            files = generator.generate_case_files(out_path)
            self.assertIn("system/decomposeParDict", files)
            d_content = (out_path / "system/decomposeParDict").read_text()
            self.assertIn("numberOfSubdomains  4;", d_content)

    def test_multiphase_case_generation(self):
        model = CaseModel()
        model.solver_settings.solver = SolverType.INTER_FOAM
        generator = CaseGenerator(model)
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_path = Path(tmp_dir)
            files = generator.generate_case_files(out_path)
            self.assertIn("0/alpha.water", files)
            self.assertIn("system/setFieldsDict", files)
            self.assertIn("constant/g", files)

            alpha_content = (out_path / "0/alpha.water").read_text()
            self.assertIn("volScalarField", alpha_content)

    def test_blockmesh_studio_grading(self):
        # Uniform coordinates
        coords_uniform = BlockMeshStudio.compute_1d_graded_coords(length=2.0, num_cells=10, grading_ratio=1.0)
        self.assertEqual(len(coords_uniform), 11)
        self.assertAlmostEqual(coords_uniform[0], 0.0)
        self.assertAlmostEqual(coords_uniform[-1], 2.0)
        # Check delta spacing is constant
        diffs = np.diff(coords_uniform)
        self.assertTrue(np.allclose(diffs, 0.2))

        # Graded coordinates (expansion ratio = 5.0)
        coords_graded = BlockMeshStudio.compute_1d_graded_coords(length=1.0, num_cells=10, grading_ratio=5.0)
        self.assertEqual(len(coords_graded), 11)
        self.assertAlmostEqual(coords_graded[0], 0.0)
        self.assertAlmostEqual(coords_graded[-1], 1.0)
        diffs_graded = np.diff(coords_graded)
        self.assertGreater(diffs_graded[-1], diffs_graded[0])

        # 3D Structured grid preview
        grid = BlockMeshStudio.generate_preview_grid(
            length=2.0, height=0.5, depth=0.1,
            cells_x=10, cells_y=5, cells_z=2,
            grading=BlockMeshGrading(grading_x=1.0, grading_y=2.0, grading_z=1.0)
        )
        self.assertEqual(grid.n_cells, 10 * 5 * 2)
        self.assertAlmostEqual(grid.bounds[1], 2.0)

    def test_probe_extractor(self):
        # Vertical velocity profile
        v_res = ProbeExtractor.extract_vertical_velocity_profile(x_pos=1.0, channel_height=0.5, channel_depth=0.1, u_inlet=1.0)
        self.assertEqual(len(v_res.distances), 100)
        self.assertAlmostEqual(v_res.distances[0], 0.0)
        self.assertAlmostEqual(v_res.distances[-1], 0.5)
        # Wall no-slip condition: u(0) = 0, u(H) = 0
        self.assertAlmostEqual(v_res.values[0], 0.0)
        self.assertAlmostEqual(v_res.values[-1], 0.0)
        # Centerline velocity is peak
        mid_idx = len(v_res.values) // 2
        self.assertGreater(v_res.values[mid_idx], 0.5)

        # Centerline pressure drop
        p_res = ProbeExtractor.extract_centerline_pressure_drop(length=2.0, height=0.5, depth=0.1)
        self.assertGreater(p_res.values[0], p_res.values[-1])

        # Lid-driven cavity centerline vs Ghia et al.
        c_res = ProbeExtractor.extract_lid_driven_cavity_profile(height=1.0, depth=0.1, u_lid=1.0)
        self.assertAlmostEqual(c_res.values[0], 0.0)
        self.assertAlmostEqual(c_res.values[-1], 1.0)
        self.assertLess(np.min(c_res.theoretical_values), -0.20)

        # Backward-facing step skin friction & reattachment
        bfs_res = ProbeExtractor.extract_backward_step_skin_friction(length=2.0, step_x=0.4, step_height=0.1)
        self.assertLess(bfs_res.theoretical_values[5], 0.0)     # Inside recirculation zone (x/H < 6.1)
        self.assertGreater(bfs_res.theoretical_values[-1], 0.0) # Downstream of reattachment (x/H > 6.1)

    def test_compressible_calculator_and_rhosimplefoam(self):
        # Subsonic air at 100 m/s, 293.15 K
        subsonic = CompressibleCalculator.evaluate_flow_state(
            velocity=100.0, static_temperature=293.15, static_pressure=101325.0
        )
        self.assertAlmostEqual(subsonic.speed_of_sound, 343.2, delta=1.0)
        self.assertAlmostEqual(subsonic.mach_number, 100.0 / subsonic.speed_of_sound, places=4)
        self.assertIn("Subsonic", subsonic.regime)
        self.assertGreater(subsonic.total_temperature, 293.15)
        self.assertGreater(subsonic.total_pressure, 101325.0)
        self.assertGreater(subsonic.dynamic_viscosity, 1.5e-5)

        # Supersonic air at 600 m/s
        supersonic = CompressibleCalculator.evaluate_flow_state(
            velocity=600.0, static_temperature=293.15, static_pressure=101325.0
        )
        self.assertGreater(supersonic.mach_number, 1.2)
        self.assertIn("Supersonic", supersonic.regime)

        # rhoSimpleFoam case generation
        model = CaseModel()
        model.solver_settings.solver = SolverType.RHO_SIMPLE_FOAM
        model.geometry.refinement_box.enabled = True
        model.geometry.refinement_box.name = "wakeBox"
        model.geometry.refinement_box.min_pt = (0.45, 0.12, 0.0)
        model.geometry.refinement_box.max_pt = (1.60, 0.38, 0.1)
        model.geometry.refinement_box.refinement_level = 3

        gen = CaseGenerator(model)
        with tempfile.TemporaryDirectory() as tmp_dir:
            files = gen.generate_case_files(Path(tmp_dir))
            self.assertIn("constant/thermophysicalProperties", files)
            self.assertIn("0/T", files)
            thermo_text = Path(files["constant/thermophysicalProperties"]).read_text()
            snappy_text = Path(files["system/snappyHexMeshDict"]).read_text()
            self.assertIn("hePsiThermo", thermo_text)
            self.assertIn("sutherland", thermo_text)
            self.assertIn("searchableBox", snappy_text)
            self.assertIn("wakeBox", snappy_text)
            self.assertIn("(1E15 3)", snappy_text)

    def test_all_thirty_canonical_cfd_benchmarks(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            reports = BenchmarkSuite.verify_all_benchmarks(Path(tmp_dir))
            self.assertEqual(len(reports), 30)
            for rep in reports:
                self.assertTrue(
                    rep.passed,
                    msg=f"Benchmark {rep.benchmark_id} failed: {rep.checks}"
                )

    def test_native_openfoam_case_reader(self):
        model = BenchmarkSuite.create_benchmark_model("naca0012_airfoil")
        with tempfile.TemporaryDirectory() as tmp_dir:
            case_dir = Path(tmp_dir) / model.case_name
            CaseGenerator(model).generate_case_files(case_dir)
            (case_dir / "100").mkdir(exist_ok=True)
            imported_model, meta = OpenFOAMCaseReader.import_case_directory(case_dir)
            self.assertEqual(meta.solver, "simpleFoam")
            self.assertIn("0", meta.time_directories)
            self.assertIn("100", meta.time_directories)
            self.assertIn("U", meta.available_fields)
            self.assertIn("inlet", imported_model.boundaries)
            self.assertAlmostEqual(imported_model.boundaries["inlet"].velocity[0], 15.0)

    def test_paraview_plus_post_processor(self):
        model = BenchmarkSuite.create_benchmark_model("venturi_nozzle_flow")
        _, patches = MeshBuilder.build_channel_with_obstacle(model.geometry)
        nx, ny, nz = 20, 10, 3
        x = np.linspace(0, model.geometry.length, nx)
        y = np.linspace(0, model.geometry.height, ny)
        z = np.linspace(0, model.geometry.depth, nz)
        xx, yy, zz = np.meshgrid(x, y, z, indexing="ij")
        import pyvista as pv
        grid = pv.StructuredGrid(xx, yy, zz)
        grid["Velocity [m/s]"] = np.full(grid.n_points, 3.0)
        grid["Pressure [Pa]"] = np.linspace(5000.0, 0.0, grid.n_points)
        grid["Vorticity [1/s]"] = np.full(grid.n_points, 12.0)
        grid["Temperature [K]"] = np.full(grid.n_points, 300.0)
        rep = PostProcessingEngine.evaluate_report(grid, patches, model)
        self.assertGreater(rep.max_velocity_ms, 0.0)
        self.assertGreater(rep.total_pressure_drop_pa, 0.0)
        self.assertGreater(len(rep.patch_integrals), 0)
        self.assertIn("Total Pressure p0 [Pa]", grid.point_data)
        self.assertIn("Pressure Coefficient Cp [-]", grid.point_data)
        self.assertIn("Q-Criterion [1/s^2]", grid.point_data)
        self.assertIn("Wall Shear Stress tau_w [Pa]", grid.point_data)
        self.assertIn("Eddy Viscosity Ratio nut/nu [-]", grid.point_data)
        dossier_md = PostProcessingEngine.format_markdown_dossier(rep, model)
        self.assertIn("# OpenFOAM Studio Engineering Dossier:", dossier_md)
        self.assertIn("Boundary Patch Surface Integrals", dossier_md)

    def test_parametric_design_sweep(self):
        airfoil_model = BenchmarkSuite.create_benchmark_model("naca0012_airfoil")
        rep_aoa = ParametricSweepRunner.run_sweep_for_model(airfoil_model)
        self.assertEqual(len(rep_aoa.points), 5)
        self.assertGreater(rep_aoa.points[2].lift_coeff_cl, 0.5)
        self.assertGreater(rep_aoa.points[2].lift_to_drag_ratio, 10.0)

        venturi_model = BenchmarkSuite.create_benchmark_model("venturi_nozzle_flow")
        rep_vent = ParametricSweepRunner.run_sweep_for_model(venturi_model)
        self.assertEqual(len(rep_vent.points), 5)
        self.assertGreater(rep_vent.points[0].peak_velocity_ms, rep_vent.points[-1].peak_velocity_ms)

    def test_openfoam_dict_validator(self):
        model = BenchmarkSuite.create_benchmark_model("naca0012_airfoil")
        with tempfile.TemporaryDirectory() as tmp_dir:
            files = CaseGenerator(model).generate_case_files(Path(tmp_dir))
            for rel, fpath in files.items():
                res = OpenFOAMDictValidator.validate_text(Path(fpath).read_text(encoding="utf-8"), rel)
                self.assertTrue(res.is_valid, msg=f"Generated {rel} had syntax errors: {res.issues}")

        bad_res = OpenFOAMDictValidator.validate_text("FoamFile { version 2.0;\n internalField uniform NaN;", "0/p")
        self.assertFalse(bad_res.is_valid)
        self.assertGreaterEqual(bad_res.error_count, 2)

    def test_openfoam_field_and_polymesh_reader(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            cdir = Path(tmp_dir)
            (cdir / "0").mkdir()
            (cdir / "50").mkdir()
            (cdir / "constant" / "polyMesh").mkdir(parents=True)

            (cdir / "constant" / "polyMesh" / "points").write_text(
                "FoamFile { version 2.0; class vectorField; }\n3\n(\n(0 0 0)\n(1 0 0)\n(1 1 0)\n)\n",
                encoding="utf-8",
            )
            (cdir / "50" / "p").write_text(
                "FoamFile { version 2.0; class volScalarField; object p; }\n"
                "internalField nonuniform List<scalar> 3 (100.5 50.25 0.0);\n",
                encoding="utf-8",
            )
            (cdir / "50" / "U").write_text(
                "FoamFile { version 2.0; class volVectorField; object U; }\n"
                "internalField nonuniform List<vector> 3 ((1 0 0) (2 0.5 0) (3 -0.5 0));\n",
                encoding="utf-8",
            )

            times = OpenFOAMFieldReader.list_solved_time_directories(cdir)
            self.assertEqual(times, ["0", "50"])
            snap = OpenFOAMFieldReader.load_time_step_fields(cdir, "50")
            self.assertEqual(snap.n_points, 3)
            self.assertIn("p", snap.fields)
            self.assertIn("U", snap.fields)
            self.assertEqual(snap.fields["p"].shape, (3,))
            self.assertEqual(snap.fields["U"].shape, (3, 3))
            self.assertAlmostEqual(float(snap.fields["p"][0]), 100.5)
            self.assertAlmostEqual(float(snap.fields["U"][2, 0]), 3.0)

    def test_solver_environment_inspector(self):
        env = SolverEnvironmentInspector.inspect(check_docker_daemon=False)
        self.assertGreaterEqual(env.cpu_cores, 1)
        self.assertTrue(len(env.active_backend) > 0)

    def test_all_thirty_cases_zero_dict_issues(self):
        """Strict audit: every generated dictionary across all 30 cases has 0 errors, 0 warnings, and valid solver fields."""
        self.assertEqual(len(BenchmarkSuite.BENCHMARK_LIST), 30)
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            for b_id, _, _ in BenchmarkSuite.BENCHMARK_LIST:
                model = BenchmarkSuite.create_benchmark_model(b_id)
                files = CaseGenerator(model).generate_case_files(tmp_root / model.case_name)
                for rel, fpath in files.items():
                    val = OpenFOAMDictValidator.validate_text(Path(fpath).read_text(encoding="utf-8"), rel)
                    self.assertTrue(val.is_valid, msg=f"{b_id}/{rel}: {val.issues}")
                    self.assertEqual(val.warning_count, 0, msg=f"{b_id}/{rel} warnings: {val.issues}")
                solver = model.solver_settings.solver.value
                if solver in ("interFoam", "buoyantSimpleFoam"):
                    self.assertIn("0/p_rgh", files, msg=f"{b_id} missing 0/p_rgh")
                if solver == "interFoam":
                    tp = Path(files["constant/transportProperties"]).read_text(encoding="utf-8")
                    self.assertIn("phases", tp)
                    self.assertIn("sigma", tp)
                if solver == "rhoSimpleFoam":
                    p_txt = Path(files["0/p"]).read_text(encoding="utf-8")
                    self.assertIn("[1 -1 -2 0 0 0 0]", p_txt)
                if solver == "pimpleFoam":
                    fvsol = Path(files["system/fvSolution"]).read_text(encoding="utf-8")
                    self.assertIn("PIMPLE", fvsol)
                if model.turbulence_model.value == "kEpsilon":
                    self.assertIn("0/epsilon", files, msg=f"{b_id} kEpsilon missing 0/epsilon")
                if b_id == "fsi_flexible_cantilever_flap":
                    self.assertIn("0/pointDisplacement", files)
                if b_id == "species_dispersion_plume":
                    self.assertIn("0/s", files)
                if b_id == "overset_falling_cylinder":
                    self.assertIn("0/zoneID", files)

    def test_csg_multi_body_composer_and_toposet(self):
        model = BenchmarkSuite.create_benchmark_model("poiseuille_channel")
        self.assertNotIn("obstacle", model.boundaries)
        model.add_custom_csg_body("cylinder")
        model.add_custom_csg_body("box")
        model.add_custom_csg_body("sphere")
        self.assertEqual(len(model.geometry.custom_bodies), 3)
        self.assertIn("obstacle", model.boundaries)

        _, patches = MeshBuilder.build_channel_with_obstacle(model.geometry)
        self.assertIn("obstacle", patches)
        self.assertGreater(patches["obstacle"].n_cells, 40)

        model.clear_custom_csg_bodies()
        self.assertEqual(len(model.geometry.custom_bodies), 0)

        # Verify system/topoSetDict generation for cellZone cases
        porous_model = BenchmarkSuite.create_benchmark_model("porous_catalytic_converter")
        with tempfile.TemporaryDirectory() as tmp_dir:
            files = CaseGenerator(porous_model).generate_case_files(Path(tmp_dir))
            self.assertIn("system/topoSetDict", files)
            ts_text = Path(files["system/topoSetDict"]).read_text(encoding="utf-8")
            self.assertIn("cellZoneSet", ts_text)
            self.assertIn("porousCatalystBed", ts_text)

    def test_roache_grid_convergence_gci(self):
        model = BenchmarkSuite.create_benchmark_model("naca0012_airfoil")
        rep = GridConvergenceEngine.run_gci_study(model)
        self.assertEqual(len(rep.levels), 3)
        self.assertAlmostEqual(rep.observed_order_p, 2.0, places=2)
        self.assertLess(rep.gci_med_fine_pct, 2.0)
        self.assertTrue(rep.is_grid_independent)
        self.assertAlmostEqual(rep.asymptotic_ratio, 1.0, places=1)

    def test_arbitrary_3d_plot_over_line_and_csv_export(self):
        res = ProbeExtractor.sample_arbitrary_3d_line(
            p1=(0.1, 0.05, 0.02),
            p2=(1.8, 0.45, 0.08),
            u_inlet=2.5,
            num_points=50,
        )
        self.assertEqual(len(res.distances), 50)
        self.assertEqual(res.coordinates.shape, (50, 3))
        self.assertGreater(float(np.max(res.values)), 1.0)
        with tempfile.TemporaryDirectory() as tmp_dir:
            csv_path = ProbeExtractor.export_probe_to_csv(res, Path(tmp_dir) / "probe.csv")
            self.assertTrue(csv_path.exists())
            csv_text = csv_path.read_text(encoding="utf-8")
            self.assertIn("distance_m,x_m,y_m,z_m,cfd_value,reference_value", csv_text)
            self.assertEqual(len(csv_text.strip().splitlines()), 51)

    def test_side_by_side_case_comparator(self):
        model = BenchmarkSuite.create_benchmark_model("venturi_nozzle_flow")
        cmp_rep = CaseComparatorEngine.compare_with_baseline(model)
        self.assertEqual(len(cmp_rep.rows), 7)
        self.assertGreater(cmp_rep.rows[2].delta_val, 0.0)
        self.assertAlmostEqual(cmp_rep.rows[0].delta_pct, 25.0, places=1)

    def test_guided_multiphysics_setup_wizards(self):
        for w_key in GuidedSetupWizardEngine.WIZARD_CATALOG.keys():
            model, summary = GuidedSetupWizardEngine.run_named_wizard(w_key)
            self.assertGreater(summary.reynolds_number, 10.0)
            self.assertGreater(summary.recommended_first_cell_mm, 0.0)
            self.assertGreater(len(summary.applied_notes), 0)

    def test_material_library_search_and_apply(self):
        all_mats = MaterialLibrary.list_all()
        self.assertEqual(len(all_mats), 28)
        self.assertEqual(len(MaterialLibrary.search("", category="Solid")), 6)
        self.assertEqual(len(MaterialLibrary.search("gainsn")), 1)
        self.assertGreaterEqual(len(MaterialLibrary.search("blood")), 2)

        model = CaseModel()
        MaterialLibrary.apply_to_model(model, "liquid_gainsn")
        self.assertAlmostEqual(model.fluid.density, 6440.0)
        self.assertAlmostEqual(model.mhd.electrical_conductivity_sigma, 3.46e6)

        MaterialLibrary.apply_to_model(model, "hydrogen_h2")
        self.assertAlmostEqual(model.thermophysical.mol_weight, 2.016)
        self.assertAlmostEqual(model.thermophysical.cp, 14307.0)

        MaterialLibrary.apply_to_model(model, "human_whole_blood")
        self.assertTrue(model.non_newtonian.enabled)
        prev_nu = model.fluid.kinematic_viscosity

        # Applying a Solid updates CHT/FSI solid properties without zeroing fluid kinematic viscosity
        MaterialLibrary.apply_to_model(model, "copper_c11000")
        self.assertAlmostEqual(model.cht_multiregion.solid_thermal_k, 388.0)
        self.assertAlmostEqual(model.fluid.kinematic_viscosity, prev_nu)

    def test_pareto_multi_objective_optimizer(self):
        for b_id in ("naca0012_airfoil", "heatsink_cooling", "venturi_nozzle_flow"):
            model = BenchmarkSuite.create_benchmark_model(b_id)
            rep = ParetoOptimizerEngine.run_multi_objective_study(model, apply_knee_to_model=True)
            self.assertEqual(len(rep.grid_points), 25)
            self.assertGreaterEqual(len(rep.pareto_front), 2)
            self.assertIsNotNone(rep.knee_optimum)
            self.assertTrue(rep.knee_optimum.is_pareto_optimal)
            # Verify exact non-dominance of every point on the Pareto front
            for pt in rep.pareto_front:
                for other in rep.grid_points:
                    if other.point_id == pt.point_id:
                        continue
                    strictly_dominates = (
                        other.obj1_maximize >= pt.obj1_maximize
                        and other.obj2_minimize <= pt.obj2_minimize
                        and (other.obj1_maximize > pt.obj1_maximize or other.obj2_minimize < pt.obj2_minimize)
                    )
                    self.assertFalse(strictly_dominates, msg=f"{b_id}: point {other} dominated Pareto point {pt}")

    def test_hpc_slurm_pbs_and_allrun_generator(self):
        import os
        vof_model = BenchmarkSuite.create_benchmark_model("dam_break_vof")
        with tempfile.TemporaryDirectory() as tmp_dir:
            scripts = HPCScriptGenerator.write_scripts(vof_model, Path(tmp_dir))
            self.assertEqual(set(scripts.keys()), {"Allrun", "Allclean", "submit_slurm.sh", "submit_pbs.pbs"})
            for fpath in scripts.values():
                self.assertTrue(os.access(fpath, os.X_OK))
            allrun_txt = Path(scripts["Allrun"]).read_text(encoding="utf-8")
            self.assertIn("run_cmd setFields", allrun_txt)
            self.assertIn("interFoam", allrun_txt)

        porous_model = BenchmarkSuite.create_benchmark_model("porous_catalytic_converter")
        porous_model.solver_settings.num_processors = 8
        cfg = HPCJobConfig(partition="gpu-cfd", nodes=2, ntasks_per_node=8, walltime_hhmmss="04:00:00")
        rendered = HPCScriptGenerator.render_scripts(porous_model, cfg)
        self.assertIn("run_cmd topoSet", rendered["Allrun"])
        self.assertIn("mpirun -np 8 simpleFoam -parallel", rendered["Allrun"])
        self.assertIn("#SBATCH --partition=gpu-cfd", rendered["submit_slurm.sh"])
        self.assertIn("srun -n 16 simpleFoam -parallel", rendered["submit_slurm.sh"])
        self.assertIn("#PBS -l select=2:ncpus=8:mpiprocs=8", rendered["submit_pbs.pbs"])

    def test_async_worker_pool_execution_and_progress(self):
        from PySide6.QtWidgets import QApplication
        app = QApplication.instance() or QApplication([])
        mgr = AsyncWorkerManager(max_threads=2)
        progress_events = []
        results = []

        def sample_job(n: int, progress_cb=None):
            if progress_cb:
                progress_cb(50, "Halfway")
            return n * n

        mgr.task_progress.connect(lambda pct, msg: progress_events.append((pct, msg)))
        mgr.submit("SquareCompute", sample_job, on_result=lambda r: results.append(r), n=12)
        self.assertTrue(mgr.wait_for_done(5000))
        app.processEvents()
        self.assertEqual(results, [144])
        self.assertTrue(any(pct == 50 for pct, _ in progress_events))

    def test_async_worker_pool_error_capture(self):
        from PySide6.QtWidgets import QApplication
        app = QApplication.instance() or QApplication([])
        mgr = AsyncWorkerManager(max_threads=1)
        errors = []

        def failing_job():
            raise RuntimeError("Synthetic mesh failure")

        mgr.submit("FailingJob", failing_job, on_error=lambda e: errors.append(e))
        self.assertTrue(mgr.wait_for_done(5000))
        app.processEvents()
        self.assertEqual(len(errors), 1)
        self.assertIn("Synthetic mesh failure", errors[0])

    def test_material_temperature_scaling_laws(self):
        air_600 = MaterialLibrary.evaluate_at_temperature("air_standard", 600.0)
        air_300 = MaterialLibrary.CATALOG["air_standard"]
        self.assertLess(air_600.density_kg_m3, air_300.density_kg_m3 * 0.60)
        self.assertGreater(air_600.kinematic_viscosity_m2_s, air_300.kinematic_viscosity_m2_s)

        water_350 = MaterialLibrary.evaluate_at_temperature("water_20c", 350.0)
        water_293 = MaterialLibrary.CATALOG["water_20c"]
        self.assertLess(water_350.kinematic_viscosity_m2_s, water_293.kinematic_viscosity_m2_s)

        cu_400 = MaterialLibrary.evaluate_at_temperature("copper_c11000", 400.0)
        self.assertEqual(cu_400.kinematic_viscosity_m2_s, 0.0)
        self.assertGreater(cu_400.thermal_conductivity_k, 350.0)

    def test_batch_job_queue_script_generation(self):
        import os
        models = [
            BenchmarkSuite.create_benchmark_model("lid_driven_cavity"),
            BenchmarkSuite.create_benchmark_model("naca0012_airfoil"),
            BenchmarkSuite.create_benchmark_model("supersonic_delaval_nozzle"),
        ]
        with tempfile.TemporaryDirectory() as tmp_dir:
            entries, script_path = HPCScriptGenerator.generate_batch_queue_script(models, Path(tmp_dir))
            self.assertEqual(len(entries), 3)
            self.assertTrue(script_path.exists())
            self.assertTrue(os.access(script_path, os.X_OK))
            txt = script_path.read_text(encoding="utf-8")
            for m in models:
                self.assertIn(m.case_name, txt)

    def test_engineering_reference_guide_content(self):
        html = EngineeringReferenceGuide.render_html_guide("2.0.0")
        self.assertIn("OpenFOAM Studio v2.0.0", html)
        self.assertGreaterEqual(len(EngineeringReferenceGuide.SHORTCUTS), 14)
        self.assertIn("Ctrl+K", html)
        self.assertEqual(len(EngineeringReferenceGuide.SOLVER_MATRIX), 5)
        for solver_name in ("simpleFoam", "pimpleFoam", "buoyantSimpleFoam", "interFoam", "rhoSimpleFoam"):
            self.assertIn(solver_name, html)

    def test_tier5_porous_mrf_and_cyclone_physics(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            for b_id in ("porous_catalytic_converter", "rotating_mrf_mixer", "cyclone_swirl_separator"):
                rep = BenchmarkSuite.verify_benchmark(b_id, root)
                self.assertTrue(rep.passed, msg=b_id)

    def test_tier6_cht_lagrangian_and_cavitation_physics(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            for b_id in ("cht_double_pipe_exchanger", "lagrangian_particle_impactor", "cavitating_hydrofoil_schnerr"):
                rep = BenchmarkSuite.verify_benchmark(b_id, root)
                self.assertTrue(rep.passed, msg=b_id)

    def test_tier7_acoustics_dynamic_mesh_and_combustion(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            for b_id in ("acoustic_cavity_curle", "dynamic_mesh_oscillating_wing", "reacting_premixed_combustor"):
                rep = BenchmarkSuite.verify_benchmark(b_id, root)
                self.assertTrue(rep.passed, msg=b_id)

    def test_tier8_mhd_radiation_and_non_newtonian(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            for b_id in ("mhd_hartmann_duct_flow", "radiative_furnace_p1", "non_newtonian_blood_stenosis"):
                rep = BenchmarkSuite.verify_benchmark(b_id, root)
                self.assertTrue(rep.passed, msg=b_id)

    def test_tier9_rocket_nozzle_actuator_disk_and_cold_plate(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            for b_id in ("supersonic_delaval_nozzle", "wind_turbine_actuator_disk", "conjugate_heat_transfer_plate"):
                rep = BenchmarkSuite.verify_benchmark(b_id, root)
                self.assertTrue(rep.passed, msg=b_id)

    def test_tier10_fsi_species_plume_and_overset_mesh(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            for b_id in ("fsi_flexible_cantilever_flap", "species_dispersion_plume", "overset_falling_cylinder"):
                rep = BenchmarkSuite.verify_benchmark(b_id, root)
                self.assertTrue(rep.passed, msg=b_id)

    def test_domain_preset_switching_roundtrip(self):
        model = CaseModel()
        for dtype_key in BenchmarkSuite.DOMAIN_TO_BENCHMARK.keys():
            BenchmarkSuite.apply_domain_preset(model, dtype_key)
            self.assertEqual(model.geometry.domain_type, dtype_key)
            domain_mesh, patches = MeshBuilder.build_channel_with_obstacle(model.geometry)
            self.assertGreater(domain_mesh.n_cells, 0, msg=f"Empty mesh for {dtype_key}")
            self.assertGreater(len(patches), 0, msg=f"No patches for {dtype_key}")

    def test_release_packaging_and_version_metadata(self):
        self.assertEqual(openfoam_studio.__version__, "3.0.0")
        repo_root = Path(__file__).resolve().parent.parent
        pyproject_txt = (repo_root / "pyproject.toml").read_text(encoding="utf-8")
        spec_txt = (repo_root / "packaging" / "openfoam-studio.spec").read_text(encoding="utf-8")
        ci_txt = (repo_root / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
        self.assertIn('version = "3.0.0"', pyproject_txt)
        self.assertIn('"3.0.0"', spec_txt)
        self.assertIn("30-Stage Canonical CFD Benchmark", ci_txt)

    def test_uncertainty_quantification_and_sobol_indices(self):
        for b_id in ("naca0012_airfoil", "venturi_nozzle_flow", "porous_catalytic_converter"):
            model = BenchmarkSuite.create_benchmark_model(b_id)
            rep = UncertaintyQuantificationEngine.run_uq_study(model, n_samples=64)
            self.assertEqual(rep.sample_count, 64)
            self.assertEqual(len(rep.sensitivities), 4)
            sobol_sum = sum(s.sobol_first_order_s1 for s in rep.sensitivities)
            self.assertAlmostEqual(sobol_sum, 1.0, places=5)
            self.assertLess(rep.pressure_drop_stats.ci_95_low, rep.pressure_drop_stats.mean)
            self.assertGreater(rep.pressure_drop_stats.ci_95_high, rep.pressure_drop_stats.mean)

    def test_interactive_html_report_exporter(self):
        model = BenchmarkSuite.create_benchmark_model("naca0012_airfoil")
        domain_mesh, patches = MeshBuilder.build_channel_with_obstacle(model.geometry)
        import pyvista as pv
        nx, ny, nz = 20, 12, 4
        x = np.linspace(0.0, model.geometry.length, nx)
        y = np.linspace(0.0, model.geometry.height, ny)
        z = np.linspace(0.0, model.geometry.depth, nz)
        xx, yy, zz = np.meshgrid(x, y, z, indexing="ij")
        grid = pv.StructuredGrid(xx, yy, zz)
        grid["Velocity [m/s]"] = np.full(grid.n_points, 15.0)
        grid["Pressure [Pa]"] = np.linspace(120.0, 0.0, grid.n_points)
        grid["Vorticity [1/s]"] = np.full(grid.n_points, 40.0)
        grid["Temperature [K]"] = np.full(grid.n_points, 300.0)
        post_rep = PostProcessingEngine.evaluate_report(grid, patches, model)
        probe = ProbeExtractor.extract_vertical_velocity_profile(0.8, model.geometry.height, model.geometry.depth, 15.0)
        pareto_rep = ParetoOptimizerEngine.run_multi_objective_study(model)
        uq_rep = UncertaintyQuantificationEngine.run_uq_study(model, n_samples=64)

        with tempfile.TemporaryDirectory() as tmp_dir:
            html_file = HTMLReportExporter.export_interactive_html(
                Path(tmp_dir) / "exec_report.html", model, post_rep, probe, pareto_rep, uq_rep
            )
            self.assertTrue(html_file.exists())
            content = html_file.read_text(encoding="utf-8")
            self.assertIn("<!DOCTYPE html>", content)
            self.assertEqual(content.count("<svg "), 3)
            self.assertIn("First-Order Sobol Variance Indices", content)

    def test_ast_field_expression_calculator_and_sandbox(self):
        import pyvista as pv
        model = BenchmarkSuite.create_benchmark_model("venturi_nozzle_flow")
        nx, ny, nz = 10, 8, 3
        xx, yy, zz = np.meshgrid(np.linspace(0, 1, nx), np.linspace(0, 0.4, ny), np.linspace(0, 0.1, nz), indexing="ij")
        grid = pv.StructuredGrid(xx, yy, zz)
        grid["Velocity [m/s]"] = np.full(grid.n_points, 4.0)
        grid["Pressure [Pa]"] = np.full(grid.n_points, 50.0)
        grid["Vorticity [1/s]"] = np.full(grid.n_points, 12.0)
        grid["Temperature [K]"] = np.full(grid.n_points, 320.0)

        res = FieldExpressionCalculator.evaluate_on_grid(grid, model, "0.5 * rho * U^2 + p")
        expected = 0.5 * model.fluid.density * 16.0 + 50.0
        self.assertAlmostEqual(res.mean_value, expected, places=4)

        for preset_expr in FieldExpressionCalculator.PRESET_EXPRESSIONS.values():
            pres = FieldExpressionCalculator.evaluate_on_grid(grid, model, preset_expr)
            self.assertEqual(pres.n_points, grid.n_points)

        for unsafe_expr in ("__import__('os').system('ls')", "U.__class__", "[i for i in U]", "nonexistent_var * 2"):
            with self.assertRaises(ValueError):
                FieldExpressionCalculator.evaluate_on_grid(grid, model, unsafe_expr)

    def test_continuous_adjoint_sensitivity_and_optimisation_dict(self):
        import pyvista as pv
        model = BenchmarkSuite.create_benchmark_model("cylinder_crossflow")
        _, patches = MeshBuilder.build_channel_with_obstacle(model.geometry)
        xx, yy, zz = np.meshgrid(
            np.linspace(0, model.geometry.length, 16),
            np.linspace(0, model.geometry.height, 10),
            np.linspace(0, model.geometry.depth, 4),
            indexing="ij",
        )
        grid = pv.StructuredGrid(xx, yy, zz)
        grid["Velocity [m/s]"] = np.linspace(0.5, 2.5, grid.n_points)
        grid["Pressure [Pa]"] = np.linspace(25.0, -10.0, grid.n_points)
        grid["Vorticity [1/s]"] = np.full(grid.n_points, 18.0)
        grid["Temperature [K]"] = np.full(grid.n_points, 300.0)

        with tempfile.TemporaryDirectory() as tmp_dir:
            rep = AdjointSensitivityEngine.run_adjoint_analysis(grid, patches, model, Path(tmp_dir))
            self.assertGreater(rep.predicted_improvement_pct, 5.0)
            self.assertGreater(len(rep.patch_summaries), 0)
            opt_path = Path(rep.optimisation_dict_path)
            self.assertTrue(opt_path.exists())
            val = OpenFOAMDictValidator.validate_text(opt_path.read_text(encoding="utf-8"), "system/optimisationDict")
            self.assertTrue(val.is_valid, msg=f"optimisationDict issues: {val.issues}")
            self.assertEqual(val.warning_count, 0, msg=f"optimisationDict warnings: {val.issues}")

    def test_reproducible_python_macro_exporter(self):
        import ast
        model = BenchmarkSuite.create_benchmark_model("naca0012_airfoil")
        model.add_custom_csg_body("cylinder")
        with tempfile.TemporaryDirectory() as tmp_dir:
            macro_file = PythonMacroExporter.export_macro_file(model, Path(tmp_dir) / "reproduce_test.py")
            self.assertTrue(macro_file.exists())
            src = macro_file.read_text(encoding="utf-8")
            ast.parse(src)
            ns: dict = {}
            exec(compile(src, str(macro_file), "exec"), ns)
            rebuilt = ns["build_case_model"]()
            self.assertEqual(rebuilt.geometry.domain_type, "naca_airfoil")
            self.assertEqual(len(rebuilt.geometry.custom_bodies), 1)
            self.assertAlmostEqual(rebuilt.geometry.airfoil_aoa_deg, model.geometry.airfoil_aoa_deg)

    def test_pod_and_exact_dmd_modal_decomposition(self):
        import pyvista as pv
        model = BenchmarkSuite.create_benchmark_model("cylinder_crossflow")
        xx, yy, zz = np.meshgrid(
            np.linspace(0, model.geometry.length, 18),
            np.linspace(0, model.geometry.height, 12),
            np.linspace(0, model.geometry.depth, 3),
            indexing="ij",
        )
        grid = pv.StructuredGrid(xx, yy, zz)
        grid["Velocity [m/s]"] = np.full(grid.n_points, 1.5)
        rep = ReducedOrderModelEngine.run_pod_dmd_analysis(grid, model, n_snapshots=24, truncation_rank=4)
        self.assertEqual(rep.snapshot_count, 24)
        self.assertGreater(rep.rank_energy_captured_pct, 95.0)
        self.assertLess(rep.rom_rel_l2_error_pct, 5.0)
        self.assertIn(ReducedOrderModelEngine.ARRAY_POD_MODE_1, grid.point_data)
        self.assertGreater(rep.dominant_strouhal, 0.12)
        self.assertLess(rep.dominant_strouhal, 0.25)

    def test_spectral_fft_psd_and_strouhal_analyzer(self):
        model = BenchmarkSuite.create_benchmark_model("acoustic_cavity_curle")
        rep = SpectralFFTAnalyzer.analyze_case_spectrum(model)
        self.assertEqual(rep.sample_count, 512)
        self.assertGreater(rep.dominant_freq_hz, 1.0)
        self.assertGreater(rep.strouhal_number, 0.12)
        self.assertGreater(rep.oaspl_db, 30.0)
        self.assertGreaterEqual(len(rep.peaks), 2)

        # Verify exact frequency recovery on a known 12.5 Hz recorded time series
        t_rec = np.arange(256) * 0.005  # fs = 200 Hz, df = 0.78125 Hz
        cl_rec = 0.4 * np.sin(2.0 * np.pi * 12.5 * t_rec)
        rep_custom = SpectralFFTAnalyzer.analyze_case_spectrum(model, t_rec, cl_rec)
        self.assertAlmostEqual(rep_custom.dominant_freq_hz, 12.5, delta=0.8)

    def test_quad_orthographic_storyboard_svg_export(self):
        import xml.etree.ElementTree as ET
        model = BenchmarkSuite.create_benchmark_model("ahmed_body_aero")
        with tempfile.TemporaryDirectory() as tmp_dir:
            svg_path = QuadStoryboardExporter.export_quad_svg(model, Path(tmp_dir) / "quad.svg")
            self.assertTrue(svg_path.exists())
            svg_txt = svg_path.read_text(encoding="utf-8")
            ET.fromstring(svg_txt)  # Must be well-formed XML/SVG
            self.assertIn("VIEW 1: XY FRONT ELEVATION", svg_txt)
            self.assertIn("VIEW 2: 3D AXONOMETRIC ISOMETRIC", svg_txt)
            self.assertIn("VIEW 3: XZ PLAN", svg_txt)
            self.assertIn("ISO CAE SPECIFICATION BLOCK", svg_txt)

    def test_lossless_foamproj_v2_roundtrip_all_30_cases(self):
        import dataclasses
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            for b_id, _, _ in BenchmarkSuite.BENCHMARK_LIST:
                orig = BenchmarkSuite.create_benchmark_model(b_id)
                orig.add_custom_csg_body("sphere")
                orig.geometry.boundary_layers.target_yplus = 12.5
                pfile = ProjectManager.save_project(orig, root / f"{b_id}.foamproj")
                reloaded = ProjectManager.load_project(pfile)
                self.assertEqual(
                    dataclasses.asdict(reloaded),
                    dataclasses.asdict(orig),
                    msg=f"Lossy .foamproj round-trip on {b_id}",
                )

    def test_legacy_v1_foamproj_backward_compatibility(self):
        import json
        v1_payload = {
            "schema_version": "1.0.0",
            "case_name": "Legacy_V1_Case",
            "geometry": {"domain_type": "venturi_nozzle", "length": 1.8, "throat_ratio": 0.42},
            "fluid": {"name": "Water", "density": 998.2, "kinematic_viscosity": 1.0e-6},
            "turbulence_model": "kEpsilon",
            "solver_settings": {"solver": "simpleFoam", "num_processors": 4},
            "boundaries": {
                "inlet": {"name": "inlet", "btype": "velocityInlet", "velocity": [2.5, 0.0, 0.0], "pressure": 0.0}
            },
        }
        with tempfile.TemporaryDirectory() as tmp_dir:
            fpath = Path(tmp_dir) / "legacy.foamproj"
            fpath.write_text(json.dumps(v1_payload), encoding="utf-8")
            loaded = ProjectManager.load_project(fpath)
            self.assertEqual(loaded.case_name, "Legacy_V1_Case")
            self.assertAlmostEqual(loaded.geometry.throat_ratio, 0.42)
            self.assertEqual(loaded.solver_settings.num_processors, 4)
            self.assertAlmostEqual(loaded.boundaries["inlet"].temperature, 300.0)

    def test_modify_attribute_command_undo_redo(self):
        model = CaseModel()
        stack = CommandStack()
        stack.execute(ModifyAttributeCommand(model.mrf_rotation, "rpm", 2400.0, "Set RPM"))
        stack.execute(ModifyAttributeCommand(model.boundaries["inlet"], "temperature", 450.0, "Set Inlet T"))
        self.assertAlmostEqual(model.mrf_rotation.rpm, 2400.0)
        self.assertAlmostEqual(model.boundaries["inlet"].temperature, 450.0)

        stack.undo()
        self.assertAlmostEqual(model.boundaries["inlet"].temperature, 300.0)
        stack.undo()
        self.assertAlmostEqual(model.mrf_rotation.rpm, 1200.0)

        stack.redo()
        self.assertAlmostEqual(model.mrf_rotation.rpm, 2400.0)

    def test_openfoam_execution_pipeline_builder_and_docker_chain(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            porous_dir = Path(tmp_dir) / "porous"
            porous_model = BenchmarkSuite.create_benchmark_model("porous_catalytic_converter")
            porous_model.solver_settings.num_processors = 8
            CaseGenerator(porous_model).generate_case_files(porous_dir)
            steps = OpenFOAMRunner.build_execution_pipeline(porous_dir, "simpleFoam")
            stage_names = [s[0] for s in steps]
            self.assertEqual(stage_names, ["blockMesh", "topoSet", "decomposePar", "mpirun", "reconstructPar"])
            d_cmd = DockerRunner.get_pipeline_command(steps, porous_dir)
            self.assertIn("blockMesh && topoSet && decomposePar -force", d_cmd[-1])

            vof_dir = Path(tmp_dir) / "vof"
            vof_model = BenchmarkSuite.create_benchmark_model("dam_break_vof")
            CaseGenerator(vof_model).generate_case_files(vof_dir)
            vof_steps = [s[0] for s in OpenFOAMRunner.build_execution_pipeline(vof_dir, "interFoam")]
            self.assertEqual(vof_steps, ["blockMesh", "setFields", "interFoam"])

    def test_builtin_chorin_projection_numerical_solver_and_ascii_output(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            cdir = Path(tmp_dir) / "cavity"
            model = BenchmarkSuite.create_benchmark_model("lid_driven_cavity")
            CaseGenerator(model).generate_case_files(cdir)
            solver = BuiltInNumericalSolver(cdir, solver_name="simpleFoam")
            metrics = solver.solve_to_completion_sync(total_steps=45)
            self.assertEqual(metrics.step, 45)
            self.assertLess(metrics.residuals["Ux"], 1.0)
            self.assertGreater(float(np.max(np.abs(solver.u))), 0.1)

            solved_times = OpenFOAMFieldReader.list_nonzero_solved_times(cdir)
            self.assertEqual(solved_times, ["15", "30", "45"])
            for rel_f in ("45/U", "45/p", "45/T"):
                val = OpenFOAMDictValidator.validate_text((cdir / rel_f).read_text(encoding="utf-8"), rel_f)
                self.assertTrue(val.is_valid, msg=f"{rel_f}: {val.issues}")

    def test_reconstruct_structured_volume_from_solved_time_dirs(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            cdir = Path(tmp_dir) / "heated"
            model = BenchmarkSuite.create_benchmark_model("buoyant_cavity")
            CaseGenerator(model).generate_case_files(cdir)
            BuiltInNumericalSolver(cdir, solver_name="buoyantSimpleFoam").solve_to_completion_sync(total_steps=30)

            res_early = OpenFOAMFieldReader.reconstruct_structured_volume(cdir, model, time_phase=0.0)
            res_late = OpenFOAMFieldReader.reconstruct_structured_volume(cdir, model, time_phase=1.0)
            self.assertIsNotNone(res_early)
            self.assertIsNotNone(res_late)
            grid_early, t_early = res_early
            grid_late, t_late = res_late
            self.assertEqual(t_early, "10")
            self.assertEqual(t_late, "30")
            for arr_name in ("Velocity [m/s]", "Pressure [Pa]", "Total Pressure p0 [Pa]", "Q-Criterion [1/s^2]"):
                self.assertIn(arr_name, grid_late.point_data)

    def test_step_cad_import_with_gmsh_opencascade(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            step_path = CADImporter.export_sample_step_cylinder(Path(tmp_dir) / "valve_pin.step")
            self.assertTrue(step_path.exists())
            mesh, patches = CADImporter.import_cad_file(step_path)
            self.assertGreater(mesh.n_cells, 20)
            self.assertGreaterEqual(len(patches), 3)
            self.assertTrue(any(k.startswith("cadFace_") for k in patches.keys()))

    def test_cad_stl_import_and_trisurface_staging(self):
        import pyvista as pv
        with tempfile.TemporaryDirectory() as tmp_dir:
            stl_src = Path(tmp_dir) / "bluff_sphere.stl"
            pv.Sphere(radius=0.05, center=(0.5, 0.25, 0.05)).triangulate().save(str(stl_src))
            mesh, patches = CADImporter.import_cad_file(stl_src)
            self.assertGreater(mesh.n_cells, 40)
            self.assertGreaterEqual(len(patches), 2)

            model = CaseModel()
            model.geometry.cad_file_path = str(stl_src)
            cdir = Path(tmp_dir) / "case_cad"
            files = CaseGenerator(model).generate_case_files(cdir)
            staged_stl = cdir / "constant" / "triSurface" / "bluff_sphere.stl"
            self.assertTrue(staged_stl.exists())
            snappy_txt = Path(files["system/snappyHexMeshDict"]).read_text(encoding="utf-8")
            self.assertIn("bluff_sphere.stl", snappy_txt)

    def test_sample_dict_and_controldict_runtime_function_objects(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            model = BenchmarkSuite.create_benchmark_model("naca0012_airfoil")
            files = CaseGenerator(model).generate_case_files(Path(tmp_dir))
            self.assertIn("system/sampleDict", files)
            sample_txt = Path(files["system/sampleDict"]).read_text(encoding="utf-8")
            self.assertIn("centerlineAxial", sample_txt)
            self.assertIn("verticalWakeProfile", sample_txt)
            self.assertIn("midSpanZPlane", sample_txt)
            val = OpenFOAMDictValidator.validate_text(sample_txt, "system/sampleDict")
            self.assertTrue(val.is_valid, msg=f"sampleDict errors: {val.issues}")
            self.assertEqual(val.warning_count, 0, msg=f"sampleDict warnings: {val.issues}")

            ctrl_txt = Path(files["system/controlDict"]).read_text(encoding="utf-8")
            for fn_obj in ("yPlus1", "wallShearStress1", "probes1"):
                self.assertIn(fn_obj, ctrl_txt)

    def test_interfoam_vof_numerical_solver_alpha_water(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            cdir = Path(tmp_dir) / "vof_dam"
            model = BenchmarkSuite.create_benchmark_model("dam_break_vof")
            CaseGenerator(model).generate_case_files(cdir)
            BuiltInNumericalSolver(cdir, solver_name="interFoam").solve_to_completion_sync(total_steps=18)
            snap = OpenFOAMFieldReader.load_time_step_fields(cdir, "18")
            self.assertIn("alpha.water", snap.fields)
            a_arr = np.asarray(snap.fields["alpha.water"], dtype=float)
            self.assertGreaterEqual(float(np.min(a_arr)), 0.0)
            self.assertLessEqual(float(np.max(a_arr)), 1.0)

    def test_headless_cli_version_and_list_benchmarks(self):
        import io
        from contextlib import redirect_stdout

        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = run_cli(["--version"], version="3.0.0")
        self.assertEqual(rc, 0)
        self.assertIn("OpenFOAM Studio 3.0.0", buf.getvalue())

        buf_list = io.StringIO()
        with redirect_stdout(buf_list):
            rc_list = run_cli(["--list-benchmarks"])
        self.assertEqual(rc_list, 0)
        self.assertEqual(len(buf_list.getvalue().strip().splitlines()), 30)

    def test_headless_cli_benchmark_solve_and_exports(self):
        import io
        from contextlib import redirect_stdout

        with tempfile.TemporaryDirectory() as tmp_dir:
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = run_cli([
                    "--headless",
                    "--benchmark", "naca0012_airfoil",
                    "--output", tmp_dir,
                    "--solve",
                    "--steps", "18",
                    "--export-html",
                    "--export-quad",
                    "--export-macro",
                ])
            self.assertEqual(rc, 0)
            case_dirs = [p for p in Path(tmp_dir).iterdir() if p.is_dir()]
            self.assertEqual(len(case_dirs), 1)
            cdir = case_dirs[0]
            self.assertTrue((cdir / "18" / "U").exists())
            self.assertEqual(len(list(cdir.glob("*_Interactive_Report.html"))), 1)
            self.assertEqual(len(list(cdir.glob("*_Quad_Blueprint.svg"))), 1)
            self.assertEqual(len(list(cdir.glob("reproduce_*.py"))), 1)

    def test_headless_cli_foamproj_roundtrip_execution(self):
        import io
        from contextlib import redirect_stdout

        with tempfile.TemporaryDirectory() as tmp_dir:
            model = BenchmarkSuite.create_benchmark_model("venturi_nozzle_flow")
            proj_file = ProjectManager.save_project(model, Path(tmp_dir) / "venturi.foamproj")
            out_dir = Path(tmp_dir) / "out"
            with redirect_stdout(io.StringIO()):
                rc = run_cli(["--headless", "--project", str(proj_file), "--output", str(out_dir), "--solve", "--steps", "15"])
            self.assertEqual(rc, 0)
            self.assertTrue((out_dir / model.case_name / "15" / "p").exists())

    def test_main_entrypoint_headless_subprocess(self):
        import subprocess
        import sys

        repo_root = Path(__file__).resolve().parent.parent
        proc = subprocess.run(
            [sys.executable, str(repo_root / "main.py"), "--version"],
            capture_output=True,
            text=True,
            check=True,
            timeout=15,
        )
        self.assertIn("OpenFOAM Studio 3.0.0", proc.stdout)

    def test_amr_hessian_estimator_and_dynamic_refine_dict(self):
        import pyvista as pv
        model = BenchmarkSuite.create_benchmark_model("dam_break_vof")
        xx, yy, zz = np.meshgrid(
            np.linspace(0, model.geometry.length, 16),
            np.linspace(0, model.geometry.height, 12),
            np.linspace(0, model.geometry.depth, 3),
            indexing="ij",
        )
        grid = pv.StructuredGrid(xx, yy, zz)
        pts = grid.points
        grid["Velocity [m/s]"] = np.sin(np.pi * pts[:, 0]) * 2.5
        grid["Pressure [Pa]"] = (1.0 - pts[:, 1]) * 9810.0
        grid["Vorticity [1/s]"] = np.abs(np.cos(2.0 * np.pi * pts[:, 0])) * 15.0
        grid["Temperature [K]"] = np.full(grid.n_points, 300.0)
        grid["alpha.water [-]"] = np.where(pts[:, 0] < 0.4, 1.0, 0.0)

        with tempfile.TemporaryDirectory() as tmp_dir:
            rep = AdaptiveMeshRefinementEngine.compute_amr_sensor(grid, model, case_output_dir=Path(tmp_dir))
            self.assertIn(AdaptiveMeshRefinementEngine.ARRAY_AMR_SENSOR, grid.point_data)
            eta = np.asarray(grid.point_data[AdaptiveMeshRefinementEngine.ARRAY_AMR_SENSOR])
            self.assertGreaterEqual(float(np.min(eta)), 0.0)
            self.assertLessEqual(float(np.max(eta)), 1.0)
            self.assertGreaterEqual(rep.projected_amr_cells, rep.base_cell_count)
            dm_file = Path(rep.dynamic_mesh_dict_path)
            self.assertTrue(dm_file.exists())
            val = OpenFOAMDictValidator.validate_text(dm_file.read_text(encoding="utf-8"), "constant/dynamicMeshDict")
            self.assertTrue(val.is_valid, msg=f"AMR dynamicMeshDict errors: {val.issues}")
            self.assertEqual(val.warning_count, 0, msg=f"AMR dynamicMeshDict warnings: {val.issues}")

    def test_checkmesh_auditor_all_30_cases(self):
        for b_id, _, _ in BenchmarkSuite.BENCHMARK_LIST:
            model = BenchmarkSuite.create_benchmark_model(b_id)
            rep = CheckMeshAuditor.audit_case_mesh(model)
            self.assertTrue(rep.passed_checkmesh, msg=f"checkMesh failed on {b_id}: {rep.checks}")
            self.assertLess(rep.max_non_orthogonality_deg, 70.0)
            self.assertLess(rep.max_skewness, 4.0)

    def test_animated_transient_svg_movie_export(self):
        import io
        import xml.etree.ElementTree as ET
        from contextlib import redirect_stdout

        model = BenchmarkSuite.create_benchmark_model("cylinder_crossflow")
        with tempfile.TemporaryDirectory() as tmp_dir:
            anim_file = TransientAnimationExporter.export_animated_svg(model, Path(tmp_dir) / "flow_movie.svg")
            self.assertTrue(anim_file.exists())
            svg_txt = anim_file.read_text(encoding="utf-8")
            ET.fromstring(svg_txt)
            self.assertIn("animateMotion", svg_txt)

            out_cli = Path(tmp_dir) / "cli_anim"
            with redirect_stdout(io.StringIO()):
                rc = run_cli(["--headless", "--benchmark", "cylinder_crossflow", "--output", str(out_cli), "--export-anim"])
            self.assertEqual(rc, 0)
            self.assertEqual(len(list(out_cli.rglob("*_Transient_Animation.svg"))), 1)

    def test_workspace_manager_per_case_isolation_and_fallback(self):
        from openfoam_studio.core.workspace_manager import WorkspaceManager

        self.assertEqual(
            WorkspaceManager.sanitize_case_folder_name("  NACA 0012 / Wing @ 6° "),
            "NACA_0012_Wing_6",
        )
        with tempfile.TemporaryDirectory() as tmp_dir:
            ws = WorkspaceManager.ensure_writable_workspace(Path(tmp_dir) / "studio_ws")
            self.assertTrue(ws.exists())
            c1 = WorkspaceManager.resolve_case_dir("Study Alpha", ws)
            c2 = WorkspaceManager.resolve_case_dir("Study Beta", ws)
            self.assertNotEqual(c1, c2)

            CaseGenerator(CaseModel(case_name="Study Alpha")).generate_case_files(c1)
            CaseGenerator(CaseModel(case_name="Study Beta")).generate_case_files(c2)
            studies = WorkspaceManager.list_workspace_studies(ws)
            self.assertEqual([p.name for p in studies], ["Study_Alpha", "Study_Beta"])

        # Unwritable path falls back cleanly to a writable directory without raising
        fallback_ws = WorkspaceManager.ensure_writable_workspace("/dev/null/blocked_workspace")
        self.assertTrue(WorkspaceManager.is_writable_directory(fallback_ws))

    def test_preferences_manager_roundtrip_and_recent_mru(self):
        from openfoam_studio.core.preferences import MAX_RECENT_PROJECTS, PreferencesManager

        with tempfile.TemporaryDirectory() as tmp_dir:
            pfile = Path(tmp_dir) / "prefs.json"
            mgr = PreferencesManager(pfile)
            default_prefs = mgr.load()
            self.assertEqual(default_prefs.theme, "dark_pro")
            self.assertEqual(default_prefs.recent_projects, [])

            mgr.set_theme("light_clean")
            mgr.set_workspace_root(Path(tmp_dir) / "ws")
            for idx in range(MAX_RECENT_PROJECTS + 3):
                mgr.add_recent_project(Path(tmp_dir) / f"study_{idx}.foamproj")
            # Re-adding study_5 promotes it to index 0 without duplicates
            mgr.add_recent_project(Path(tmp_dir) / "study_5.foamproj")

            loaded = mgr.load()
            self.assertEqual(loaded.theme, "light_clean")
            self.assertEqual(len(loaded.recent_projects), MAX_RECENT_PROJECTS)
            self.assertTrue(loaded.recent_projects[0].endswith("study_5.foamproj"))
            self.assertEqual(len(set(loaded.recent_projects)), MAX_RECENT_PROJECTS)

            mgr.clear_recent_projects()
            self.assertEqual(mgr.load().recent_projects, [])

            # Corrupt JSON recovers safely
            pfile.write_text("{corrupt_json", encoding="utf-8")
            self.assertEqual(mgr.load().theme, "dark_pro")

    def test_theme_manager_qss_svg_and_pyinstaller_spec_integrity(self):
        import xml.etree.ElementTree as ET
        from openfoam_studio.core.theme_manager import ThemeManager

        themes_dir = ThemeManager.themes_directory()
        self.assertTrue(themes_dir.exists(), "openfoam_studio/themes directory required by PyInstaller spec")
        for t_id in ("dark_pro", "light_clean", "high_contrast"):
            qss = ThemeManager.load_stylesheet(t_id)
            self.assertIn("QMainWindow", qss)
            self.assertIn("QDockWidget", qss)
        icon_path = ThemeManager.app_icon_path()
        self.assertTrue(icon_path.exists())
        ET.fromstring(icon_path.read_text(encoding="utf-8"))

    def test_preflight_validator_closed_domain_p_ref_and_autofix(self):
        from openfoam_studio.core.preflight_validator import PreflightValidator

        cavity = BenchmarkSuite.create_benchmark_model("lid_driven_cavity")
        self.assertFalse(cavity.solver_settings.pin_pressure_reference)
        rep = PreflightValidator.validate(cavity)
        self.assertFalse(rep.passed)
        codes = [iss.code for iss in rep.issues]
        self.assertIn("PF001", codes)

        fixes = PreflightValidator.auto_fix(cavity)
        self.assertGreaterEqual(len(fixes), 1)
        self.assertTrue(cavity.solver_settings.pin_pressure_reference)
        rep_after = PreflightValidator.validate(cavity)
        self.assertTrue(rep_after.passed)

        with tempfile.TemporaryDirectory() as tmp_dir:
            cdir = Path(tmp_dir) / "cavity_fixed"
            CaseGenerator(cavity).generate_case_files(cdir)
            fv_sol = (cdir / "system" / "fvSolution").read_text(encoding="utf-8")
            self.assertIn("pRefCell        0;", fv_sol)
            self.assertIn("pRefValue       0;", fv_sol)
            val = OpenFOAMDictValidator.validate_text(fv_sol, "system/fvSolution")
            self.assertTrue(val.is_valid)
            self.assertEqual(val.warning_count, 0)

    def test_preflight_validator_cfl_supersonic_buoyancy_and_mesh_rules(self):
        from openfoam_studio.core.preflight_validator import PreflightValidator

        # 1. Transient high-CFL + extreme aspect ratio + choked obstacle + negative fluid property
        m = CaseModel()
        m.solver_settings.solver = SolverType.PIMPLE_FOAM
        m.solver_settings.delta_t = 2.0  # Huge CFL
        m.geometry.mesh_cells_x = 10
        m.geometry.mesh_cells_y = 200    # Extreme cell aspect ratio > 40
        m.geometry.obstacle_radius = 0.245  # Chokes H=0.5 channel (2*R = 0.49 >= 0.475)
        m.fluid.density = -1.0
        rep = PreflightValidator.validate(m)
        codes = {i.code for i in rep.issues}
        self.assertTrue({"PF002", "PF005", "PF007", "PF009"}.issubset(codes))

        PreflightValidator.auto_fix(m)
        rep_fixed = PreflightValidator.validate(m)
        self.assertTrue(rep_fixed.passed)
        self.assertTrue(m.solver_settings.adjust_time_step)

        with tempfile.TemporaryDirectory() as tmp_dir:
            cdir = Path(tmp_dir) / "transient_fixed"
            CaseGenerator(m).generate_case_files(cdir)
            cdict = (cdir / "system" / "controlDict").read_text(encoding="utf-8")
            self.assertIn("adjustTimeStep  yes;", cdict)
            self.assertIn("maxCo", cdict)
            val = OpenFOAMDictValidator.validate_text(cdict, "system/controlDict")
            self.assertTrue(val.is_valid)
            self.assertEqual(val.warning_count, 0)

        # 2. Supersonic inflow with reflective pressureOutlet -> waveTransmissive
        sup = BenchmarkSuite.create_benchmark_model("supersonic_wedge")
        sup.boundaries["outlet"].btype = BoundaryType.PRESSURE_OUTLET
        rep_sup = PreflightValidator.validate(sup)
        self.assertIn("PF003", {i.code for i in rep_sup.issues})
        PreflightValidator.auto_fix(sup)
        self.assertEqual(sup.boundaries["outlet"].btype, BoundaryType.WAVE_TRANSMISSIVE)

        # 3. Buoyant thermal solver with zero Delta-T
        buoy = BenchmarkSuite.create_benchmark_model("buoyant_cavity")
        for bc in buoy.boundaries.values():
            bc.temperature = 300.0
        rep_buoy = PreflightValidator.validate(buoy)
        self.assertIn("PF004", {i.code for i in rep_buoy.issues})
        PreflightValidator.auto_fix(buoy)
        self.assertNotIn("PF004", {i.code for i in PreflightValidator.validate(buoy).issues})

    def test_cli_preflight_and_autofix_flags(self):
        import io
        from contextlib import redirect_stdout

        with tempfile.TemporaryDirectory() as tmp_dir:
            buf_fail = io.StringIO()
            with redirect_stdout(buf_fail):
                rc_fail = run_cli([
                    "--headless", "--benchmark", "lid_driven_cavity",
                    "--output", tmp_dir, "--preflight",
                ])
            self.assertEqual(rc_fail, 2)
            self.assertIn("PF001", buf_fail.getvalue())

            buf_ok = io.StringIO()
            with redirect_stdout(buf_ok):
                rc_ok = run_cli([
                    "--headless", "--benchmark", "lid_driven_cavity",
                    "--output", tmp_dir, "--preflight", "--auto-fix",
                ])
            self.assertEqual(rc_ok, 0)
            self.assertIn("[Preflight PASS]", buf_ok.getvalue())

    def test_command_palette_fuzzy_scoring_and_filtering(self):
        from openfoam_studio.views.command_palette import CommandPaletteItem, fuzzy_filter_items

        catalog = [
            CommandPaletteItem("bench:naca0012", "Benchmark", "NACA 0012 External Airfoil", "Tier 3", "aero wing"),
            CommandPaletteItem("mat:gainsn", "Material", "Eutectic GaInSn Liquid Metal", "Liquid Metal", "mhd"),
            CommandPaletteItem("act:preflight", "Action", "Run Physics & BC Preflight Audit", "10-Rule", "cfl check"),
            CommandPaletteItem("filter:14", "3D Filter", "ParaView+ Q-Criterion Iso-Surface", "Vortex", "vortex"),
        ]
        res_naca = fuzzy_filter_items("naca wing", catalog)
        self.assertEqual(len(res_naca), 1)
        self.assertEqual(res_naca[0].item_id, "bench:naca0012")

        res_mat = fuzzy_filter_items("gainsn mhd", catalog)
        self.assertEqual(res_mat[0].item_id, "mat:gainsn")

    def test_preflight_validator_multiphase_high_re_and_time_controls(self):
        from openfoam_studio.core.preflight_validator import PreflightValidator

        # PF006 (laminar at high Re) + PF010 (invalid end_time <= start_time & delta_t <= 0)
        high_re = CaseModel()
        high_re.turbulence_model = TurbulenceModelType.LAMINAR
        high_re.boundaries["inlet"].velocity = (25.0, 0.0, 0.0)
        high_re.solver_settings.delta_t = -0.1
        high_re.solver_settings.end_time = 0.0
        rep1 = PreflightValidator.validate(high_re)
        codes1 = {i.code for i in rep1.issues}
        self.assertTrue({"PF006", "PF010"}.issubset(codes1))
        PreflightValidator.auto_fix(high_re)
        self.assertEqual(high_re.turbulence_model, TurbulenceModelType.K_OMEGA_SST)
        self.assertGreater(high_re.solver_settings.delta_t, 0.0)
        self.assertGreater(high_re.solver_settings.end_time, high_re.solver_settings.start_time)

        # PF008 (degenerate VOF fill fraction & equal phase densities)
        vof = BenchmarkSuite.create_benchmark_model("dam_break_vof")
        vof.multiphase.water_fill_level = 1.5
        vof.multiphase.phase2_rho = vof.multiphase.phase1_rho
        rep_vof = PreflightValidator.validate(vof)
        self.assertIn("PF008", {i.code for i in rep_vof.issues})
        PreflightValidator.auto_fix(vof)
        self.assertTrue(PreflightValidator.validate(vof).passed)


if __name__ == "__main__":
    unittest.main()
