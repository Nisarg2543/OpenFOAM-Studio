"""Smoke tests for OpenFOAM Studio GUI widgets."""

import os
import tempfile
import unittest
from pathlib import Path

# Ensure off-screen rendering for automated test environment
os.environ["QT_QPA_PLATFORM"] = "offscreen"
os.environ["PYVISTA_OFF_SCREEN"] = "true"

from PySide6.QtWidgets import QApplication
from openfoam_studio.models.case_model import CaseModel
from openfoam_studio.views.model_tree import ModelTreeWidget
from openfoam_studio.views.property_panel import PropertyPanel
from openfoam_studio.views.residual_plot import ResidualPlotWidget
from openfoam_studio.views.force_plot import ForcePlotWidget
from openfoam_studio.views.probe_plot import ProbePlotWidget
from openfoam_studio.views.snappy_refinement_dialog import SnappyRefinementDialog
from openfoam_studio.views.main_window import MainWindow
from openfoam_studio.core.log_parser import ResidualPoint, ForcePoint


class TestGUIWidgets(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_widgets_instantiation(self):
        model = CaseModel()

        # Model Tree
        tree = ModelTreeWidget()
        tree.populate_from_model(model)
        self.assertIn("inlet", tree.boundary_items)

        # Property Panel
        panel = PropertyPanel()
        panel.set_model(model)
        panel.show_node_properties("boundary", "inlet")
        panel.show_node_properties("fluid", "properties")
        panel.show_node_properties("turbulence", "model")
        panel.show_node_properties("geometry", "domain")
        panel.show_node_properties("solver", "settings")

        # Residual Plot
        plot = ResidualPlotWidget()
        plot.add_residual_point(ResidualPoint(time=1.0, residuals={"Ux": 0.5, "p": 0.2}))
        plot.add_residual_point(ResidualPoint(time=2.0, residuals={"Ux": 0.1, "p": 0.05}))
        self.assertIn("Ux", plot.curves)
        self.assertIn("p", plot.curves)
        plot.clear()

        # Force Plot
        fplot = ForcePlotWidget()
        fplot.add_force_point(ForcePoint(time=1.0, cd=0.45, cl=0.12))
        fplot.add_force_point(ForcePoint(time=2.0, cd=0.42, cl=0.10))
        self.assertEqual(len(fplot.time_history), 2)
        fplot.clear()

        # Probe Plot
        pplot = ProbePlotWidget()
        pplot.set_domain_params(length=2.0, height=0.5, depth=0.1, u_inlet=1.5)
        pplot.probe_type_combo.setCurrentIndex(0)
        pplot.update_plot()
        self.assertGreater(len(pplot.curve_cfd.xData), 0)
        pplot.probe_type_combo.setCurrentIndex(1)
        pplot.update_plot()
        self.assertGreater(len(pplot.curve_cfd.xData), 0)
        pplot.probe_type_combo.setCurrentIndex(2)
        pplot.update_plot()
        self.assertGreater(len(pplot.curve_cfd.xData), 0)
        pplot.probe_type_combo.setCurrentIndex(3)
        pplot.update_plot()
        self.assertGreater(len(pplot.curve_cfd.xData), 0)

        # SnappyHexMesh Wake Refinement Box Dialog
        s_dlg = SnappyRefinementDialog(model)
        s_dlg.spin_level.setValue(3)
        s_dlg.spin_xmax.setValue(1.75)
        s_dlg._on_accept()
        self.assertEqual(model.geometry.refinement_box.refinement_level, 3)
        self.assertAlmostEqual(model.geometry.refinement_box.max_pt[0], 1.75)

        # MainWindow & Docked Monitor/Diagnostics + All 7 Benchmark Presets
        win = MainWindow()
        self.assertFalse(win.bottom_dock.isFloating())
        self.assertFalse(win.tree_dock.isFloating())
        self.assertFalse(win.prop_dock.isFloating())

        win.action_mesh_quality_diagnostics()
        self.assertEqual(win.bottom_tabs.currentIndex(), 4)
        self.assertIn("Finite Volume Mesh Quality Diagnostics", win.diagnostics_view.toPlainText())

        win.action_open_yplus_calculator()
        self.assertIn("Required First Cell Height", win.diagnostics_view.toPlainText())

        win.action_open_compressible_calculator()
        self.assertIn("Mach Number", win.diagnostics_view.toPlainText())

        for b_id in [
            "lid_driven_cavity",
            "poiseuille_channel",
            "cylinder_crossflow",
            "backward_facing_step",
            "buoyant_cavity",
            "dam_break_vof",
            "supersonic_wedge",
            "naca0012_airfoil",
            "ahmed_body_aero",
            "venturi_nozzle_flow",
            "t_junction_mixing",
            "heatsink_cooling",
            "porous_catalytic_converter",
            "rotating_mrf_mixer",
            "cyclone_swirl_separator",
            "cht_double_pipe_exchanger",
            "lagrangian_particle_impactor",
            "cavitating_hydrofoil_schnerr",
            "acoustic_cavity_curle",
            "dynamic_mesh_oscillating_wing",
            "reacting_premixed_combustor",
            "mhd_hartmann_duct_flow",
            "radiative_furnace_p1",
            "non_newtonian_blood_stenosis",
            "supersonic_delaval_nozzle",
            "wind_turbine_actuator_disk",
            "conjugate_heat_transfer_plate",
            "fsi_flexible_cantilever_flap",
            "species_dispersion_plume",
            "overset_falling_cylinder",
        ]:
            win.action_load_and_verify_benchmark(b_id)
            self.assertIn("VERIFIED (100% Passed)", win.diagnostics_view.toPlainText())

        # Test ParaView & ParaView+ 3D Post-Processing filters (Slice, Clip Volume, Iso-Surface, Vector Glyphs, Vorticity, Q-Criterion, p0, Cp, Threshold, Warp, Helicity Ribbons, Wall Shear, Eddy Viscosity Ratio)
        for mode_idx in [2, 3, 4, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21]:
            win.viewport.mode_combo.setCurrentIndex(mode_idx)
        win.viewport.axis_combo.setCurrentIndex(1)  # X-Plane
        win.viewport.slice_slider.setValue(65)
        win.viewport.cmap_combo.setCurrentIndex(2)  # viridis
        win.viewport.chk_edges.setChecked(True)
        win.viewport.mode_combo.setCurrentIndex(0)

        # Test ParaView+ Surface & Volume Integrals in docked panel
        win.action_paraview_surface_integrals()
        self.assertIn("ParaView+ Surface Patch Integrals", win.diagnostics_view.toPlainText())

        # Test Parametric Design Sweep (DoE) in docked panel
        win.action_run_parametric_sweep()
        self.assertIn("5-Point Parametric Design Table", win.diagnostics_view.toPlainText())

        # Test Engineering Dossier Report generation in docked panel
        win.action_generate_engineering_dossier()
        self.assertIn("Engineering Dossier Generated & Saved", win.diagnostics_view.toPlainText())

        # Test toolbar Study Case combo switching updates geometry & viewport
        win.case_combo.setCurrentIndex(0)  # lid_driven_cavity
        self.assertEqual(win.case_model.geometry.domain_type, "square_cavity")
        self.assertAlmostEqual(win.case_model.geometry.length, 1.0)
        self.assertAlmostEqual(win.case_model.geometry.height, 1.0)
        win.case_combo.setCurrentIndex(7)  # naca0012_airfoil
        self.assertEqual(win.case_model.geometry.domain_type, "naca_airfoil")
        self.assertAlmostEqual(win.case_model.geometry.length, 2.2)
        self.assertIn("obstacle", win.viewport.patch_meshes)

        # Test ParaView+ Transient Time-Series Animation scrubbing
        win.viewport.mode_combo.setCurrentIndex(2)
        win.viewport.time_slider.setValue(40)
        self.assertAlmostEqual(win.viewport.time_phase, 0.40)
        self.assertEqual(win.viewport.time_label.text(), "t* = 0.40")

        # Test Phase 6: Docked Dictionaries IDE & Solver Preflight
        win.action_generate_case()
        self.assertGreater(win.dict_editor.file_list.count(), 5)
        self.assertTrue(win.dict_editor.validate_current_buffer())
        win.action_solver_env_preflight()
        self.assertIn("Solver Environment & Execution Backend Preflight", win.diagnostics_view.toPlainText())

        # Test Phase 7: Roache GCI Grid Convergence, 3D Patch Picking & Multi-Body CSG Composer
        win.action_run_grid_convergence_study()
        self.assertIn("Roache (1994) 3-Grid Convergence Index", win.diagnostics_view.toPlainText())
        win.viewport.pick_patch_combo.setCurrentIndex(1)
        self.assertEqual(win.property_panel.active_category, "boundary")
        win.property_panel._add_csg_body("box")
        self.assertEqual(len(win.case_model.geometry.custom_bodies), 1)
        win.property_panel._clear_csg_bodies()
        self.assertEqual(len(win.case_model.geometry.custom_bodies), 0)

        # Test Phase 8: Composable Multi-Filter Overlays, 3D Plot Over Line CSV Export & Case Comparator
        win.viewport.mode_combo.setCurrentIndex(22)  # Composite Multi-Filter
        win.viewport.mode_combo.setCurrentIndex(2)
        win.viewport.chk_overlay_streamlines.setChecked(True)
        win.viewport.chk_overlay_vectors.setChecked(True)
        win.viewport.chk_overlay_vortices.setChecked(True)
        win.viewport.chk_overlay_streamlines.setChecked(False)
        win.viewport.chk_overlay_vectors.setChecked(False)
        win.viewport.chk_overlay_vortices.setChecked(False)

        win.probe_plot.probe_type_combo.setCurrentIndex(4)  # 3D Plot Over Line
        with tempfile.TemporaryDirectory() as tmp_dir:
            csv_file = win.probe_plot.export_current_csv(Path(tmp_dir) / "gui_probe.csv")
            self.assertTrue(csv_file.exists())

        win.action_compare_cases()
        self.assertIn("ParaView+ Side-by-Side Case & Design Variant Comparator", win.diagnostics_view.toPlainText())

        # Test Phase 9: Guided Multiphysics Setup Wizards
        win.action_auto_tune_wizard()
        self.assertIn("Applied Best-Practice Adjustments", win.diagnostics_view.toPlainText())
        win.action_run_guided_wizard("external_wind_tunnel")
        self.assertIn("External Aerodynamics Wind Tunnel Wizard", win.diagnostics_view.toPlainText())

        # Test Phase 10: 2D Pareto Optimizer, 28-Medium Material Library & HPC Scripts
        win.action_run_pareto_optimizer(False)
        self.assertIn("Non-Dominated Pareto Frontier", win.diagnostics_view.toPlainText())
        win.action_run_pareto_optimizer(True)
        self.assertIn("Applied Utopia Knee Design", win.diagnostics_view.toPlainText())

        win.action_browse_material_library()
        self.assertIn("28 Validated Media", win.diagnostics_view.toPlainText())
        win.property_panel.mat_search_edit.setText("GaInSn")
        self.assertEqual(win.property_panel.material_combo.count(), 1)
        win.property_panel._apply_selected_material()
        self.assertAlmostEqual(win.case_model.fluid.density, 6440.0)

        win.action_export_hpc_scripts()
        self.assertIn("submit_slurm.sh", win.diagnostics_view.toPlainText())
        items = [win.dict_editor.file_list.item(i).text() for i in range(win.dict_editor.file_list.count())]
        self.assertIn("Allrun", items)
        self.assertIn("submit_slurm.sh", items)
        allrun_row = items.index("Allrun")
        win.dict_editor.file_list.setCurrentRow(allrun_row)
        self.assertTrue(win.dict_editor.validate_current_buffer())

        # Cleanly destroy top-level Qt/VTK widgets while QApplication and VTK are still active
        for w in (tree, panel, plot, fplot, pplot, s_dlg, win):
            w.close()
            w.deleteLater()
        del tree, panel, plot, fplot, pplot, s_dlg, win
        self.app.sendPostedEvents()
        self.app.processEvents()

    def test_engineering_guide_and_workspace_reset(self):
        win = MainWindow()
        win.action_show_engineering_guide()
        plain = win.diagnostics_view.toPlainText()
        self.assertIn("OpenFOAM Studio v3.0.0", plain)
        self.assertIn("Ctrl+Shift+P", plain)
        win.action_reset_workspace_layout()
        self.assertFalse(win.tree_dock.isFloating())
        self.assertFalse(win.prop_dock.isFloating())
        self.assertFalse(win.bottom_dock.isFloating())
        win.close()
        win.deleteLater()
        del win
        self.app.sendPostedEvents()
        self.app.processEvents()

    def test_async_background_worker_in_mainwindow(self):
        win = MainWindow()
        observed = []

        def quick_job(progress_cb=None):
            if progress_cb:
                progress_cb(60, "Computing...")
            return 42

        win.worker_manager.submit(
            "QuickMeshCalc",
            quick_job,
            on_result=lambda val: observed.append(val),
        )
        self.assertTrue(win.worker_manager.wait_for_done(5000))
        self.app.processEvents()
        self.assertEqual(observed, [42])
        self.assertTrue(win.task_progress.isHidden())
        win.close()
        win.deleteLater()
        del win
        self.app.sendPostedEvents()
        self.app.processEvents()

    def test_phase12_uq_html_and_oilflow_gui(self):
        win = MainWindow()
        win.viewport.mode_combo.setCurrentIndex(23)  # Surface Oil-Flow & Skin-Friction Streaklines
        win.action_run_uq_sensitivity()
        self.assertIn("Ranked First-Order Variance-Based Sobol Indices", win.diagnostics_view.toPlainText())
        with tempfile.TemporaryDirectory() as tmp_dir:
            win.case_output_dir = Path(tmp_dir)
            win.action_export_html_report()
            self.assertIn("Interactive HTML5 + Vector SVG Executive Report Exported", win.diagnostics_view.toPlainText())
            exported = list(Path(tmp_dir).glob("*_Interactive_Report.html"))
            self.assertEqual(len(exported), 1)
        win.close()
        win.deleteLater()
        del win
        self.app.sendPostedEvents()
        self.app.processEvents()

    def test_phase13_custom_expr_adjoint_and_macro_gui(self):
        win = MainWindow()
        with tempfile.TemporaryDirectory() as tmp_dir:
            win.case_output_dir = Path(tmp_dir)
            win.viewport.expr_edit.setText("0.5 * rho * U^2")
            win.action_evaluate_custom_expression()
            self.assertEqual(win.viewport.mode_combo.currentIndex(), 24)
            self.assertIn("AST-Sandboxed Custom Field Expression Calculator", win.diagnostics_view.toPlainText())

            win.action_run_adjoint_sensitivity()
            self.assertEqual(win.viewport.mode_combo.currentIndex(), 25)
            self.assertIn("Continuous Adjoint Shape", win.diagnostics_view.toPlainText())
            items = [win.dict_editor.file_list.item(i).text() for i in range(win.dict_editor.file_list.count())]
            self.assertIn("system/optimisationDict", items)
            win.dict_editor.file_list.setCurrentRow(items.index("system/optimisationDict"))
            self.assertTrue(win.dict_editor.validate_current_buffer())

            win.action_export_python_macro()
            self.assertIn("Reproducible Python CAE Automation Macro Exported", win.diagnostics_view.toPlainText())
            macros = list(Path(tmp_dir).glob("reproduce_*.py"))
            self.assertEqual(len(macros), 1)
        win.close()
        win.deleteLater()
        del win
        self.app.sendPostedEvents()
        self.app.processEvents()

    def test_phase14_pod_dmd_fft_and_quad_gui(self):
        win = MainWindow()
        with tempfile.TemporaryDirectory() as tmp_dir:
            win.case_output_dir = Path(tmp_dir)
            win.action_run_pod_dmd_rom()
            self.assertEqual(win.viewport.mode_combo.currentIndex(), 26)
            self.assertIn("Snapshot POD & Exact DMD Modal Analysis", win.diagnostics_view.toPlainText())

            win.action_run_spectral_fft()
            self.assertIn("Hanning-FFT Spectral Analyzer", win.diagnostics_view.toPlainText())

            win.action_export_quad_storyboard()
            self.assertIn("4-View Orthographic & Isometric Engineering Quad-Sheet Exported", win.diagnostics_view.toPlainText())
            svgs = list(Path(tmp_dir).glob("*_Quad_Blueprint.svg"))
            self.assertEqual(len(svgs), 1)
        win.close()
        win.deleteLater()
        del win
        self.app.sendPostedEvents()
        self.app.processEvents()

    def test_phase15_docked_mesh_multiphysics_results_and_undo_gui(self):
        win = MainWindow()
        # Docked Mesh & Snappy controls (zero floating popups)
        win.action_open_blockmesh_studio()
        self.assertEqual(win.property_panel.active_category, "mesh")
        self.assertEqual(win.viewport.mode_combo.currentIndex(), 1)
        win.action_open_snappy_refinement()
        self.assertEqual(win.property_panel.active_category, "mesh")

        # Docked Multiphysics Sub-Model Inspector across modules
        for mp_key in ("porous_media", "mhd", "cavitation", "fsi"):
            win.property_panel.show_node_properties("multiphysics", mp_key)
            self.assertEqual(win.property_panel.active_key, mp_key)

        # Fixed Model Builder Results tree navigation
        win._on_tree_selected("results", "q_criterion")
        self.assertEqual(win.viewport.mode_combo.currentIndex(), 14)
        win._on_tree_selected("results", "pod_mode")
        self.assertEqual(win.viewport.mode_combo.currentIndex(), 26)

        # Universal Undo / Redo via PropertyPanel
        orig_len = win.case_model.geometry.length
        win.property_panel._update_geom("length", 4.25)
        self.assertAlmostEqual(win.case_model.geometry.length, 4.25)
        self.assertTrue(win.act_undo.isEnabled())
        win.action_undo()
        self.assertAlmostEqual(win.case_model.geometry.length, orig_len)
        self.assertTrue(win.act_redo.isEnabled())
        win.action_redo()
        self.assertAlmostEqual(win.case_model.geometry.length, 4.25)

        win.close()
        win.deleteLater()
        del win
        self.app.sendPostedEvents()
        self.app.processEvents()

    def test_phase16_solver_to_viewport_real_field_bridge_gui(self):
        from openfoam_studio.core.generator import CaseGenerator
        from openfoam_studio.core.numerical_solver import BuiltInNumericalSolver

        win = MainWindow()
        with tempfile.TemporaryDirectory() as tmp_dir:
            cdir = Path(tmp_dir) / "live_case"
            CaseGenerator(win.case_model).generate_case_files(cdir)
            BuiltInNumericalSolver(cdir, solver_name="simpleFoam").solve_to_completion_sync(total_steps=30)

            win.viewport.set_solved_case_directory(cdir)
            self.assertIn("Solved Fields (t=30)", win.viewport.source_badge.text())
            for m_idx in (2, 3, 4, 14, 22, 24):
                win.viewport.mode_combo.setCurrentIndex(m_idx)

            # Scrubbing Time Series slider selects earlier solved OpenFOAM directory (t=10)
            win.viewport.time_slider.setValue(0)
            self.assertIn("Solved Fields (t=10)", win.viewport.source_badge.text())

        win.close()
        win.deleteLater()
        del win
        self.app.sendPostedEvents()
        self.app.processEvents()

    def test_phase17_step_cad_import_and_trisurface_gui(self):
        from openfoam_studio.core.cad_importer import CADImporter

        win = MainWindow()
        with tempfile.TemporaryDirectory() as tmp_dir:
            win.case_output_dir = Path(tmp_dir) / "cad_out"
            step_path = CADImporter.export_sample_step_cylinder(Path(tmp_dir) / "rotor_hub.step")
            win.action_import_cad(step_path)
            self.assertIn("Imported 3D CAD Geometry (.STEP)", win.diagnostics_view.toPlainText())
            staged_stl = win.case_output_dir / "constant" / "triSurface" / "rotor_hub.stl"
            self.assertTrue(staged_stl.exists())

        win.close()
        win.deleteLater()
        del win
        self.app.sendPostedEvents()
        self.app.processEvents()

    def test_phase19_checkmesh_amr_and_anim_gui(self):
        win = MainWindow()
        with tempfile.TemporaryDirectory() as tmp_dir:
            win.case_output_dir = Path(tmp_dir)
            win.action_run_checkmesh_audit()
            self.assertIn("Finite-Volume Orthogonality & Skewness Checks", win.diagnostics_view.toPlainText())

            win.action_run_amr_estimator()
            self.assertEqual(win.viewport.mode_combo.currentIndex(), 27)
            self.assertIn("Adaptive Mesh Refinement (AMR)", win.diagnostics_view.toPlainText())
            items = [win.dict_editor.file_list.item(i).text() for i in range(win.dict_editor.file_list.count())]
            self.assertIn("constant/dynamicMeshDict", items)
            win.dict_editor.file_list.setCurrentRow(items.index("constant/dynamicMeshDict"))
            self.assertTrue(win.dict_editor.validate_current_buffer())

            win.action_export_transient_animation()
            self.assertIn("Animated Transient Flow & Vortex-Shedding Movie Exported", win.diagnostics_view.toPlainText())
            self.assertEqual(len(list(Path(tmp_dir).glob("*_Transient_Animation.svg"))), 1)

        win.close()
        win.deleteLater()
        del win
        self.app.sendPostedEvents()
        self.app.processEvents()

    def test_phase20_workspace_themes_dirty_state_and_recent_projects_gui(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            prefs_file = Path(tmp_dir) / "gui_prefs.json"
            ws_dir = Path(tmp_dir) / "my_cfd_workspace"
            win = MainWindow(preferences_path=prefs_file)

            win.action_set_workspace_directory(ws_dir)
            self.assertEqual(win.workspace_root, ws_dir.resolve())
            first_case_dir = win.case_output_dir
            self.assertEqual(first_case_dir.parent, ws_dir.resolve())

            # Switching studies isolates case_output_dir per study inside workspace_root
            win.action_load_and_verify_benchmark("naca0012_airfoil")
            naca_dir = win.case_output_dir
            self.assertNotEqual(first_case_dir, naca_dir)
            self.assertEqual(naca_dir.parent, ws_dir.resolve())
            self.assertFalse(win._is_dirty)
            self.assertNotIn("*", win.windowTitle())

            # Modifying model marks dirty (*) and saving clears dirty (*) + populates Open Recent
            win.property_panel._update_geom("airfoil_aoa_deg", 8.5)
            self.assertTrue(win._is_dirty)
            self.assertTrue(win.windowTitle().endswith("*"))

            proj_path = Path(tmp_dir) / "naca_study.foamproj"
            win.action_save_project(proj_path)
            self.assertFalse(win._is_dirty)
            self.assertFalse(win.windowTitle().endswith("*"))
            self.assertEqual(len(win.preferences.recent_projects), 1)

            # Switch away and reload from saved project path
            win.action_new_case()
            win.action_open_project(proj_path)
            self.assertAlmostEqual(win.case_model.geometry.airfoil_aoa_deg, 8.5)

            # Verify all 3 QSS themes apply and persist cleanly
            for theme_id in ("light_clean", "high_contrast", "dark_pro"):
                win.apply_theme(theme_id, persist=True)
                self.assertEqual(win.prefs_manager.load().theme, theme_id)

            win.close()
            win.deleteLater()
            del win
            self.app.sendPostedEvents()
            self.app.processEvents()

    def test_phase21_ctrl_k_command_palette_and_physics_preflight_gui(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            win = MainWindow(preferences_path=Path(tmp_dir) / "prefs21.json")
            win.action_set_workspace_directory(Path(tmp_dir) / "ws21")

            # Docked Ctrl+K command palette indexes >100 commands with zero floating windows
            win.action_focus_command_palette()
            self.assertGreater(len(win.command_palette._items), 100)
            self.assertFalse(win.tree_dock.isFloating())
            self.assertFalse(win.prop_dock.isFloating())
            self.assertFalse(win.bottom_dock.isFloating())

            # Execute a material switch via fuzzy search
            win.command_palette.search_input.setText("GaInSn")
            self.assertTrue(win.command_palette.execute_current_selection())
            self.assertAlmostEqual(win.case_model.fluid.density, 6440.0)

            # Execute a benchmark load via fuzzy search ("Lid-Driven Cavity")
            win.command_palette.search_input.setText("Lid-Driven Cavity")
            self.assertTrue(win.command_palette.execute_current_selection())
            self.assertEqual(win.case_model.geometry.domain_type, "square_cavity")

            # Run 10-rule Physics Preflight -> detects PF001 on closed cavity, then Auto-Fix resolves it
            rep_before = win.action_run_physics_preflight()
            self.assertFalse(rep_before.passed)
            self.assertIn("PF001", win.diagnostics_view.toPlainText())

            fixes = win.action_autofix_physics_preflight()
            self.assertGreaterEqual(len(fixes), 1)
            self.assertTrue(win.case_model.solver_settings.pin_pressure_reference)
            rep_after = win.action_run_physics_preflight()
            self.assertTrue(rep_after.passed)

            win.close()
            win.deleteLater()
            del win
            self.app.sendPostedEvents()
            self.app.processEvents()


if __name__ == "__main__":
    unittest.main()
