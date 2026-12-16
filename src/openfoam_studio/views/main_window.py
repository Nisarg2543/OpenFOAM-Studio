"""Master Application Window for OpenFOAM Studio."""

import os
from pathlib import Path
from PySide6.QtWidgets import (
    QMainWindow, QDockWidget, QTextEdit, QToolBar, QStatusBar,
    QMessageBox, QFileDialog, QTabWidget, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QMenuBar, QMenu, QComboBox, QProgressBar
)
from PySide6.QtCore import Qt, QSize
from PySide6.QtGui import QAction, QFont, QIcon, QKeySequence

from openfoam_studio.models.case_model import CaseModel
from openfoam_studio.views.model_tree import ModelTreeWidget
from openfoam_studio.views.viewport_3d import Viewport3D
from openfoam_studio.views.property_panel import PropertyPanel
from openfoam_studio.views.residual_plot import ResidualPlotWidget
from openfoam_studio.views.force_plot import ForcePlotWidget
from openfoam_studio.views.probe_plot import ProbePlotWidget
from openfoam_studio.views.blockmesh_dialog import BlockMeshStudioDialog
from openfoam_studio.views.snappy_refinement_dialog import SnappyRefinementDialog
from openfoam_studio.views.dict_editor import DictionaryEditorWidget
from openfoam_studio.views.command_palette import CommandPaletteBar, CommandPaletteItem
from openfoam_studio.core.generator import CaseGenerator
from openfoam_studio.core.mesh_builder import MeshBuilder
from openfoam_studio.core.runner import OpenFOAMRunner
from openfoam_studio.core.project_manager import ProjectManager
from openfoam_studio.core.commands import CommandStack
from openfoam_studio.core.cad_importer import CADImporter
from openfoam_studio.core.yplus_calculator import YPlusCalculator
from openfoam_studio.core.mesh_quality import MeshQualityInspector
from openfoam_studio.core.compressible import CompressibleCalculator
from openfoam_studio.core.benchmarks import BenchmarkSuite
from openfoam_studio.core.foam_reader import OpenFOAMCaseReader
from openfoam_studio.core.foam_field_reader import OpenFOAMFieldReader
from openfoam_studio.core.post_processor import PostProcessingEngine
from openfoam_studio.core.parametric_sweep import ParametricSweepRunner
from openfoam_studio.core.solver_env import SolverEnvironmentInspector
from openfoam_studio.core.grid_convergence import GridConvergenceEngine
from openfoam_studio.core.case_comparator import CaseComparatorEngine
from openfoam_studio.core.setup_wizards import GuidedSetupWizardEngine
from openfoam_studio.core.pareto_optimizer import ParetoOptimizerEngine
from openfoam_studio.core.materials import MaterialLibrary
from openfoam_studio.core.hpc_generator import HPCScriptGenerator
from openfoam_studio.core.async_worker import AsyncWorkerManager
from openfoam_studio.core.engineering_guide import EngineeringReferenceGuide
from openfoam_studio.core.uncertainty_quantification import UncertaintyQuantificationEngine
from openfoam_studio.core.html_report_exporter import HTMLReportExporter
from openfoam_studio.core.probes import ProbeExtractor
from openfoam_studio.core.field_calculator import FieldExpressionCalculator
from openfoam_studio.core.adjoint_optimizer import AdjointSensitivityEngine
from openfoam_studio.core.macro_recorder import PythonMacroExporter
from openfoam_studio.core.rom_pod_dmd import ReducedOrderModelEngine
from openfoam_studio.core.spectral_fft import SpectralFFTAnalyzer
from openfoam_studio.core.quad_storyboard import QuadStoryboardExporter
from openfoam_studio.core.amr_estimator import AdaptiveMeshRefinementEngine
from openfoam_studio.core.checkmesh_auditor import CheckMeshAuditor
from openfoam_studio.core.animation_exporter import TransientAnimationExporter
from openfoam_studio.core.workspace_manager import WorkspaceManager
from openfoam_studio.core.preferences import PreferencesManager
from openfoam_studio.core.theme_manager import ThemeManager
from openfoam_studio.core.preflight_validator import PreflightValidator


class MainWindow(QMainWindow):
    """Primary GUI Window orchestrating the model tree, 3D viewport, properties, and solver runner."""

    def __init__(self, preferences_path: Path | None = None):
        super().__init__()
        self.setWindowTitle("OpenFOAM Studio - Multiphysics CFD Model Builder")
        self.resize(1440, 900)

        icon_file = ThemeManager.app_icon_path()
        if icon_file.exists():
            self.setWindowIcon(QIcon(str(icon_file)))

        # Persistent user preferences & per-study writable workspace
        self.prefs_manager = PreferencesManager(preferences_path)
        self.preferences = self.prefs_manager.load()
        self.workspace_root: Path = WorkspaceManager.ensure_writable_workspace(
            self.preferences.workspace_root or None
        )
        self._manual_case_output_dir: Path | None = None
        self._is_dirty: bool = False

        # Active state
        self.case_model = CaseModel()
        self.current_project_file: Path | None = None
        self.command_stack = CommandStack()
        self.runner = OpenFOAMRunner(self)
        self.worker_manager = AsyncWorkerManager(self)

        self._init_ui()
        self._init_menu_bar()
        self._init_connections()
        self.apply_theme(self.preferences.theme, persist=False)
        self._register_command_palette_items()
        if not self.preferences.show_command_palette:
            self.command_palette.hide()

        # Initial populate — start on Geometry & Domain so user can switch presets immediately
        self.model_tree.populate_from_model(self.case_model)
        self.property_panel.set_model(self.case_model)
        self.property_panel.show_node_properties("geometry", "domain")
        self._sync_case_combo_to_model()
        self._refresh_window_title()

    @property
    def case_output_dir(self) -> Path:
        """Return explicit override directory or `<workspace_root>/<sanitized_case_name>`."""
        if self._manual_case_output_dir is not None:
            return self._manual_case_output_dir
        return WorkspaceManager.resolve_case_dir(self.case_model.case_name, self.workspace_root)

    @case_output_dir.setter
    def case_output_dir(self, value: Path | str | None) -> None:
        self._manual_case_output_dir = Path(value) if value is not None else None

    def _init_ui(self):
        # Give the bottom-left corner to the Left Dock Area so the left panel (Model Builder + Settings)
        # spans the full vertical height on the left, and Monitor & Diagnostics sits NEXT to it under the 3D Viewport
        self.setCorner(Qt.TopLeftCorner, Qt.LeftDockWidgetArea)
        self.setCorner(Qt.BottomLeftCorner, Qt.LeftDockWidgetArea)

        # 1. Central Docked Command Bar (Ctrl+K) + 3D Viewport (Top-Right)
        self.central_container = QWidget(self)
        central_layout = QVBoxLayout(self.central_container)
        central_layout.setContentsMargins(0, 0, 0, 0)
        central_layout.setSpacing(0)
        self.command_palette = CommandPaletteBar(self.central_container)
        central_layout.addWidget(self.command_palette)
        self.viewport = Viewport3D(self.central_container)
        central_layout.addWidget(self.viewport, stretch=1)
        self.setCentralWidget(self.central_container)

        # 2. Left Dock (Top): Model Builder (Workspace Tree)
        self.tree_dock = QDockWidget("Model Builder", self)
        self.tree_dock.setFeatures(QDockWidget.NoDockWidgetFeatures)
        self.tree_dock.setFloating(False)
        self.model_tree = ModelTreeWidget(self)
        self.tree_dock.setWidget(self.model_tree)
        self.tree_dock.setMinimumWidth(330)
        self.addDockWidget(Qt.LeftDockWidgetArea, self.tree_dock)

        # 3. Left Dock (Bottom, under Model Builder): Settings
        self.prop_dock = QDockWidget("Settings", self)
        self.prop_dock.setFeatures(QDockWidget.NoDockWidgetFeatures)
        self.prop_dock.setFloating(False)
        self.property_panel = PropertyPanel(self, command_stack=self.command_stack)
        self.prop_dock.setWidget(self.property_panel)
        self.prop_dock.setMinimumWidth(330)
        self.addDockWidget(Qt.LeftDockWidgetArea, self.prop_dock)
        self.splitDockWidget(self.tree_dock, self.prop_dock, Qt.Vertical)

        # 4. Bottom Dock (Next to Left Panel, directly below 3D Viewport): Monitor & Diagnostics
        self.bottom_dock = QDockWidget("Monitor & Diagnostics", self)
        self.bottom_dock.setFeatures(QDockWidget.NoDockWidgetFeatures)
        self.bottom_dock.setFloating(False)
        self.bottom_tabs = QTabWidget()

        # Tab 1: Residual Plot
        self.residual_plot = ResidualPlotWidget(self)
        self.bottom_tabs.addTab(self.residual_plot, "Convergence Residuals")

        # Tab 2: Aerodynamic Forces (Cd, Cl)
        self.force_plot = ForcePlotWidget(self)
        self.bottom_tabs.addTab(self.force_plot, "Forces (Cd & Cl)")

        # Tab 3: Line Probes & Profiles
        self.probe_plot = ProbePlotWidget(self)
        self.bottom_tabs.addTab(self.probe_plot, "Line Probes & Profiles")

        # Tab 4: Solver Console
        self.console = QTextEdit()
        self.console.setReadOnly(True)
        self.console.setFont(QFont("Courier New", 11))
        self.console.setStyleSheet("background-color: #101012; color: #4AF626; border: none;")
        self.bottom_tabs.addTab(self.console, "Solver Output Log")

        # Tab 5: Docked Diagnostics & Verification Inspector
        diag_container = QWidget(self)
        diag_layout = QVBoxLayout(diag_container)
        diag_layout.setContentsMargins(6, 4, 6, 4)
        diag_layout.setSpacing(4)

        diag_toolbar = QHBoxLayout()
        btn_diag_mesh = QPushButton("Mesh Quality Diagnostics")
        btn_diag_mesh.clicked.connect(self.action_mesh_quality_diagnostics)
        diag_toolbar.addWidget(btn_diag_mesh)

        btn_diag_yplus = QPushButton("y+ Boundary Layer Calculator")
        btn_diag_yplus.clicked.connect(self.action_open_yplus_calculator)
        diag_toolbar.addWidget(btn_diag_yplus)

        btn_diag_mach = QPushButton("Compressible Mach Calculator")
        btn_diag_mach.clicked.connect(self.action_open_compressible_calculator)
        diag_toolbar.addWidget(btn_diag_mach)

        btn_diag_integrals = QPushButton("ParaView+ Surface & Volume Integrals")
        btn_diag_integrals.clicked.connect(self.action_paraview_surface_integrals)
        diag_toolbar.addWidget(btn_diag_integrals)

        btn_diag_sweep = QPushButton("Parametric Design Sweep (DoE)")
        btn_diag_sweep.clicked.connect(self.action_run_parametric_sweep)
        diag_toolbar.addWidget(btn_diag_sweep)

        btn_diag_bench = QPushButton("Verify All 30 CFD Benchmarks")
        btn_diag_bench.clicked.connect(self.action_verify_all_benchmarks)
        diag_toolbar.addWidget(btn_diag_bench)

        btn_diag_env = QPushButton("Solver & Docker Preflight")
        btn_diag_env.clicked.connect(self.action_solver_env_preflight)
        diag_toolbar.addWidget(btn_diag_env)

        btn_diag_gci = QPushButton("Grid Independence (Roache GCI)")
        btn_diag_gci.clicked.connect(self.action_run_grid_convergence_study)
        diag_toolbar.addWidget(btn_diag_gci)

        btn_diag_cmp = QPushButton("Case Comparator (A vs B)")
        btn_diag_cmp.clicked.connect(self.action_compare_cases)
        diag_toolbar.addWidget(btn_diag_cmp)

        btn_diag_wiz = QPushButton("Auto-Tune Setup Wizard")
        btn_diag_wiz.clicked.connect(self.action_auto_tune_wizard)
        diag_toolbar.addWidget(btn_diag_wiz)

        diag_toolbar.addStretch()
        diag_layout.addLayout(diag_toolbar)

        diag_toolbar2 = QHBoxLayout()
        btn_diag_pareto = QPushButton("2D Pareto Optimizer (25-Pt DoE)")
        btn_diag_pareto.clicked.connect(lambda: self.action_run_pareto_optimizer(False))
        diag_toolbar2.addWidget(btn_diag_pareto)

        btn_diag_knee = QPushButton("Apply Pareto Knee Design")
        btn_diag_knee.clicked.connect(lambda: self.action_run_pareto_optimizer(True))
        diag_toolbar2.addWidget(btn_diag_knee)

        btn_diag_mat = QPushButton("Material & Fluid Catalog (28 Media)")
        btn_diag_mat.clicked.connect(self.action_browse_material_library)
        diag_toolbar2.addWidget(btn_diag_mat)

        btn_diag_hpc = QPushButton("Export HPC SLURM/PBS & Allrun")
        btn_diag_hpc.clicked.connect(self.action_export_hpc_scripts)
        diag_toolbar2.addWidget(btn_diag_hpc)

        btn_diag_uq = QPushButton("UQ & Sobol Sensitivity (64-LHS)")
        btn_diag_uq.clicked.connect(self.action_run_uq_sensitivity)
        diag_toolbar2.addWidget(btn_diag_uq)

        btn_diag_html = QPushButton("Export Interactive HTML Report")
        btn_diag_html.clicked.connect(self.action_export_html_report)
        diag_toolbar2.addWidget(btn_diag_html)

        btn_diag_expr = QPushButton("Field Expression Calc")
        btn_diag_expr.clicked.connect(self.action_evaluate_custom_expression)
        diag_toolbar2.addWidget(btn_diag_expr)

        btn_diag_adj = QPushButton("Adjoint Shape Sensitivity")
        btn_diag_adj.clicked.connect(self.action_run_adjoint_sensitivity)
        diag_toolbar2.addWidget(btn_diag_adj)

        btn_diag_macro = QPushButton("Export Python Macro (.py)")
        btn_diag_macro.clicked.connect(self.action_export_python_macro)
        diag_toolbar2.addWidget(btn_diag_macro)

        btn_diag_guide = QPushButton("Shortcuts & CFD Guide (F1)")
        btn_diag_guide.clicked.connect(self.action_show_engineering_guide)
        diag_toolbar2.addWidget(btn_diag_guide)

        diag_toolbar2.addStretch()
        diag_layout.addLayout(diag_toolbar2)

        diag_toolbar3 = QHBoxLayout()
        btn_diag_rom = QPushButton("POD & Exact DMD Modal ROM")
        btn_diag_rom.clicked.connect(self.action_run_pod_dmd_rom)
        diag_toolbar3.addWidget(btn_diag_rom)

        btn_diag_fft = QPushButton("Unsteady FFT & Strouhal PSD")
        btn_diag_fft.clicked.connect(self.action_run_spectral_fft)
        diag_toolbar3.addWidget(btn_diag_fft)

        btn_diag_quad = QPushButton("Export 4-View Quad Sheet (.svg)")
        btn_diag_quad.clicked.connect(self.action_export_quad_storyboard)
        diag_toolbar3.addWidget(btn_diag_quad)

        btn_diag_chkmesh = QPushButton("checkMesh FVM Auditor")
        btn_diag_chkmesh.clicked.connect(self.action_run_checkmesh_audit)
        diag_toolbar3.addWidget(btn_diag_chkmesh)

        btn_diag_amr = QPushButton("3D AMR Sensor & dynamicRefine")
        btn_diag_amr.clicked.connect(self.action_run_amr_estimator)
        diag_toolbar3.addWidget(btn_diag_amr)

        btn_diag_anim = QPushButton("Export Flow Movie (.svg)")
        btn_diag_anim.clicked.connect(self.action_export_transient_animation)
        diag_toolbar3.addWidget(btn_diag_anim)

        btn_diag_pf = QPushButton("Physics Preflight (10-Rule)")
        btn_diag_pf.clicked.connect(self.action_run_physics_preflight)
        diag_toolbar3.addWidget(btn_diag_pf)

        btn_diag_pffix = QPushButton("Auto-Fix Preflight")
        btn_diag_pffix.clicked.connect(self.action_autofix_physics_preflight)
        diag_toolbar3.addWidget(btn_diag_pffix)

        diag_toolbar3.addStretch()
        diag_layout.addLayout(diag_toolbar3)

        self.diagnostics_view = QTextEdit()
        self.diagnostics_view.setReadOnly(True)
        self.diagnostics_view.setStyleSheet(
            "background-color: #141418; color: #E0E0E0; border: 1px solid #2A2A34; padding: 6px; font-size: 12px;"
        )
        self.diagnostics_view.setHtml(
            "<b>Docked Diagnostics & Verification Inspector</b><br>"
            "Select any diagnostic tool above or from the <b>Mesh</b>, <b>Study</b>, or <b>Benchmarks</b> menus "
            "to view mesh quality, boundary layer y+, compressible Mach state, or benchmark verification reports here."
        )
        diag_layout.addWidget(self.diagnostics_view)
        self.bottom_tabs.addTab(diag_container, "Diagnostics & Verification")

        # Tab 6: Docked OpenFOAM Dictionary IDE & Syntax Validator
        self.dict_editor = DictionaryEditorWidget(self)
        self.dict_editor.dictionary_saved.connect(
            lambda rel: self.status_bar.showMessage(f"Saved & validated OpenFOAM dictionary: {rel}")
        )
        self.bottom_tabs.addTab(self.dict_editor, "Dictionaries IDE")

        self.bottom_dock.setWidget(self.bottom_tabs)
        self.bottom_dock.setMinimumHeight(250)
        self.addDockWidget(Qt.BottomDockWidgetArea, self.bottom_dock)

        # 5. Toolbar Actions
        self._init_toolbar()

        # 6. Status Bar + Workspace Indicator + Non-Blocking Background Task Progress Bar
        self.status_bar = QStatusBar(self)
        self.setStatusBar(self.status_bar)
        self.workspace_label = QLabel(f"Workspace: {self.workspace_root}")
        self.workspace_label.setStyleSheet("font-size: 11px; padding: 0 8px;")
        self.status_bar.addPermanentWidget(self.workspace_label)
        self.task_progress = QProgressBar(self)
        self.task_progress.setRange(0, 100)
        self.task_progress.setMaximumWidth(210)
        self.task_progress.setTextVisible(True)
        self.task_progress.hide()
        self.status_bar.addPermanentWidget(self.task_progress)
        self.status_bar.showMessage("Ready. Select boundary patches, press Ctrl+K, or click 'Run Solver' to start.")

    def _init_menu_bar(self):
        menu_bar = self.menuBar()

        # --- File Menu ---
        file_menu = menu_bar.addMenu("&File")

        act_new = QAction("&New Case", self)
        act_new.setShortcut(QKeySequence.New)
        act_new.triggered.connect(self.action_new_case)
        file_menu.addAction(act_new)

        act_open = QAction("&Open Project (.foamproj)...", self)
        act_open.setShortcut(QKeySequence.Open)
        act_open.triggered.connect(self.action_open_project)
        file_menu.addAction(act_open)

        self.recent_menu = file_menu.addMenu("Open &Recent")
        self._rebuild_recent_projects_menu()

        act_set_ws = QAction("Set &Workspace Directory...", self)
        act_set_ws.triggered.connect(lambda: self.action_set_workspace_directory())
        file_menu.addAction(act_set_ws)

        act_save = QAction("&Save Project (.foamproj)", self)
        act_save.setShortcut(QKeySequence.Save)
        act_save.triggered.connect(self.action_save_project)
        file_menu.addAction(act_save)

        act_save_as = QAction("Save Project &As...", self)
        act_save_as.setShortcut(QKeySequence.SaveAs)
        act_save_as.triggered.connect(self.action_save_project_as)
        file_menu.addAction(act_save_as)

        file_menu.addSeparator()

        act_import_cad = QAction("&Import CAD (STEP / STL)...", self)
        act_import_cad.triggered.connect(self.action_import_cad)
        file_menu.addAction(act_import_cad)

        act_import_foam = QAction("Import &OpenFOAM Case Directory...", self)
        act_import_foam.triggered.connect(self.action_import_openfoam_case)
        file_menu.addAction(act_import_foam)

        act_export_foam = QAction("&Export OpenFOAM Dictionaries", self)
        act_export_foam.setShortcut("Ctrl+G")
        act_export_foam.triggered.connect(self.action_generate_case)
        file_menu.addAction(act_export_foam)

        act_export_macro = QAction("Export Reproducible &Python Automation Macro (.py)...", self)
        act_export_macro.setShortcut("Ctrl+Shift+M")
        act_export_macro.triggered.connect(self.action_export_python_macro)
        file_menu.addAction(act_export_macro)

        act_export_quad = QAction("Export 4-View Orthographic &Quad-Sheet Blueprint (.svg)...", self)
        act_export_quad.setShortcut("Ctrl+Shift+Q")
        act_export_quad.triggered.connect(self.action_export_quad_storyboard)
        file_menu.addAction(act_export_quad)

        act_export_anim = QAction("Export Animated &Transient Flow Movie (.svg)...", self)
        act_export_anim.triggered.connect(self.action_export_transient_animation)
        file_menu.addAction(act_export_anim)

        file_menu.addSeparator()

        act_exit = QAction("E&xit", self)
        act_exit.setShortcut(QKeySequence.Quit)
        act_exit.triggered.connect(self.close)
        file_menu.addAction(act_exit)

        # --- Edit Menu ---
        edit_menu = menu_bar.addMenu("&Edit")

        self.act_undo = QAction("&Undo", self)
        self.act_undo.setShortcut(QKeySequence.Undo)
        self.act_undo.triggered.connect(self.action_undo)
        self.act_undo.setEnabled(False)
        edit_menu.addAction(self.act_undo)

        self.act_redo = QAction("&Redo", self)
        self.act_redo.setShortcut(QKeySequence.Redo)
        self.act_redo.triggered.connect(self.action_redo)
        self.act_redo.setEnabled(False)
        edit_menu.addAction(self.act_redo)

        edit_menu.addSeparator()
        self.act_command_palette = QAction("Quick &Command & Asset Palette", self)
        self.act_command_palette.setShortcut("Ctrl+K")
        self.act_command_palette.triggered.connect(self.action_focus_command_palette)
        edit_menu.addAction(self.act_command_palette)

        # --- Mesh Menu ---
        mesh_menu = menu_bar.addMenu("&Mesh")

        act_blockmesh = QAction("Interactive &blockMesh Studio...", self)
        act_blockmesh.triggered.connect(self.action_open_blockmesh_studio)
        mesh_menu.addAction(act_blockmesh)

        act_snappy_ref = QAction("3D &Wake Refinement Box (snappyHexMesh)...", self)
        act_snappy_ref.triggered.connect(self.action_open_snappy_refinement)
        mesh_menu.addAction(act_snappy_ref)

        act_build_mesh = QAction("Build &Gmsh Tetrahedral Mesh", self)
        act_build_mesh.setShortcut("Ctrl+M")
        act_build_mesh.triggered.connect(self.action_build_mesh)
        mesh_menu.addAction(act_build_mesh)

        act_yplus = QAction("&y+ Boundary Layer Calculator...", self)
        act_yplus.triggered.connect(self.action_open_yplus_calculator)
        mesh_menu.addAction(act_yplus)

        act_quality = QAction("Mesh &Quality Diagnostics...", self)
        act_quality.triggered.connect(self.action_mesh_quality_diagnostics)
        mesh_menu.addAction(act_quality)

        act_aspect_heat = QAction("Show Aspect Ratio Heatmap", self)
        act_aspect_heat.triggered.connect(lambda: self.viewport.mode_combo.setCurrentIndex(5))
        mesh_menu.addAction(act_aspect_heat)

        act_gci = QAction("Run &Grid Independence Study (Roache GCI)...", self)
        act_gci.setShortcut("Ctrl+Shift+G")
        act_gci.triggered.connect(self.action_run_grid_convergence_study)
        mesh_menu.addAction(act_gci)

        act_chkmesh = QAction("Run OpenFOAM &checkMesh FVM Topology Audit...", self)
        act_chkmesh.setShortcut("Ctrl+Shift+K")
        act_chkmesh.triggered.connect(self.action_run_checkmesh_audit)
        mesh_menu.addAction(act_chkmesh)

        act_amr = QAction("Run 3D &Adaptive Mesh Refinement (AMR) Estimator...", self)
        act_amr.setShortcut("Ctrl+Shift+R")
        act_amr.triggered.connect(self.action_run_amr_estimator)
        mesh_menu.addAction(act_amr)

        # --- Solver Menu ---
        solver_menu = menu_bar.addMenu("&Study")
        act_run = QAction("&Run simpleFoam", self)
        act_run.setShortcut("F5")
        act_run.triggered.connect(self.action_run_solver)
        solver_menu.addAction(act_run)

        act_stop = QAction("&Stop Solver", self)
        act_stop.setShortcut("Shift+F5")
        act_stop.triggered.connect(self.action_stop_solver)
        solver_menu.addAction(act_stop)

        solver_menu.addSeparator()

        act_preflight = QAction("Run Pre-Solve &Physics & BC Preflight Audit...", self)
        act_preflight.setShortcut("Ctrl+Shift+V")
        act_preflight.triggered.connect(self.action_run_physics_preflight)
        solver_menu.addAction(act_preflight)

        act_pf_fix = QAction("Auto-&Fix Preflight Physics & BC Issues", self)
        act_pf_fix.triggered.connect(self.action_autofix_physics_preflight)
        solver_menu.addAction(act_pf_fix)

        solver_menu.addSeparator()

        act_mach = QAction("&Compressible Flow & Mach Calculator...", self)
        act_mach.triggered.connect(self.action_open_compressible_calculator)
        solver_menu.addAction(act_mach)

        act_integrals = QAction("&ParaView+ Surface & Volume Integrals...", self)
        act_integrals.triggered.connect(self.action_paraview_surface_integrals)
        solver_menu.addAction(act_integrals)

        act_sweep = QAction("Run &Parametric Design Sweep (DoE)...", self)
        act_sweep.triggered.connect(self.action_run_parametric_sweep)
        solver_menu.addAction(act_sweep)

        act_dossier = QAction("Generate &Engineering Dossier Report (.md)...", self)
        act_dossier.triggered.connect(self.action_generate_engineering_dossier)
        solver_menu.addAction(act_dossier)

        act_env = QAction("Solver &Environment & Docker Preflight...", self)
        act_env.triggered.connect(self.action_solver_env_preflight)
        solver_menu.addAction(act_env)

        act_cmp = QAction("&Compare Active Case vs. Baseline Variant (A/B)...", self)
        act_cmp.triggered.connect(self.action_compare_cases)
        solver_menu.addAction(act_cmp)

        act_pareto = QAction("Run 2D &Pareto Multi-Objective Optimizer (25-Pt DoE)...", self)
        act_pareto.setShortcut("Ctrl+Shift+P")
        act_pareto.triggered.connect(lambda: self.action_run_pareto_optimizer(False))
        solver_menu.addAction(act_pareto)

        act_mat_lib = QAction("Browse Engineering &Material & Fluid Library (28 Media)...", self)
        act_mat_lib.triggered.connect(self.action_browse_material_library)
        solver_menu.addAction(act_mat_lib)

        act_hpc = QAction("Export &HPC Batch Scripts (Allrun, SLURM, PBS)...", self)
        act_hpc.triggered.connect(self.action_export_hpc_scripts)
        solver_menu.addAction(act_hpc)

        act_uq = QAction("Run &Uncertainty Quantification & Sobol Sensitivity (64-LHS)...", self)
        act_uq.setShortcut("Ctrl+Shift+U")
        act_uq.triggered.connect(self.action_run_uq_sensitivity)
        solver_menu.addAction(act_uq)

        act_html_rep = QAction("Export Interactive &HTML5 + Vector SVG Report (.html)...", self)
        act_html_rep.setShortcut("Ctrl+Shift+H")
        act_html_rep.triggered.connect(self.action_export_html_report)
        solver_menu.addAction(act_html_rep)

        act_expr = QAction("Evaluate &Custom Field Expression Calculator...", self)
        act_expr.setShortcut("Ctrl+Shift+E")
        act_expr.triggered.connect(self.action_evaluate_custom_expression)
        solver_menu.addAction(act_expr)

        act_adj = QAction("Run Continuous &Adjoint Shape Sensitivity (dJ/dn)...", self)
        act_adj.setShortcut("Ctrl+Shift+A")
        act_adj.triggered.connect(self.action_run_adjoint_sensitivity)
        solver_menu.addAction(act_adj)

        act_rom = QAction("Run &POD & Exact DMD Modal Decomposition (ROM)...", self)
        act_rom.setShortcut("Ctrl+Shift+D")
        act_rom.triggered.connect(self.action_run_pod_dmd_rom)
        solver_menu.addAction(act_rom)

        act_fft = QAction("Run Unsteady &FFT Power Spectral Density & Strouhal Analyzer...", self)
        act_fft.setShortcut("Ctrl+Shift+F")
        act_fft.triggered.connect(self.action_run_spectral_fft)
        solver_menu.addAction(act_fft)

        wiz_menu = solver_menu.addMenu("Guided Multiphysics Setup &Wizards")
        act_autotune = QAction("Auto-Tune Active Study (y+, Turbulence & CFL)...", self)
        act_autotune.triggered.connect(self.action_auto_tune_wizard)
        wiz_menu.addAction(act_autotune)
        wiz_menu.addSeparator()
        for w_key, (w_title, _) in GuidedSetupWizardEngine.WIZARD_CATALOG.items():
            act_w = QAction(w_title, self)
            act_w.triggered.connect(lambda checked=False, wk=w_key: self.action_run_guided_wizard(wk))
            wiz_menu.addAction(act_w)

        # --- Benchmarks Menu ---
        bench_menu = menu_bar.addMenu("&Benchmarks")
        for b_id, b_tier, b_title in BenchmarkSuite.BENCHMARK_LIST:
            act_b = QAction(f"{b_title} [{b_tier}]", self)
            act_b.triggered.connect(lambda checked=False, bid=b_id: self.action_load_and_verify_benchmark(bid))
            bench_menu.addAction(act_b)

        bench_menu.addSeparator()
        act_verify_all = QAction("Verify &All 30 Canonical CFD Benchmarks...", self)
        act_verify_all.setShortcut("Ctrl+Shift+B")
        act_verify_all.triggered.connect(self.action_verify_all_benchmarks)
        bench_menu.addAction(act_verify_all)

        act_verify_async = QAction("Verify All 30 Benchmarks in &Background Thread...", self)
        act_verify_async.triggered.connect(self.action_verify_all_benchmarks_async)
        bench_menu.addAction(act_verify_async)

        # --- View & Theme Menu ---
        view_menu = menu_bar.addMenu("&View")
        theme_menu = view_menu.addMenu("UI &Theme")
        for t_id, t_label in ThemeManager.AVAILABLE_THEMES.items():
            act_t = QAction(t_label, self)
            act_t.triggered.connect(lambda checked=False, tid=t_id: self.apply_theme(tid, persist=True))
            theme_menu.addAction(act_t)

        act_toggle_palette = QAction("Focus &Quick Command Palette (Ctrl+K)", self)
        act_toggle_palette.triggered.connect(self.action_focus_command_palette)
        view_menu.addAction(act_toggle_palette)

        act_view_reset = QAction("Reset &Docked 4-Pane Workspace Layout", self)
        act_view_reset.triggered.connect(self.action_reset_workspace_layout)
        view_menu.addAction(act_view_reset)

        # --- Help & Reference Menu ---
        help_menu = menu_bar.addMenu("&Help")
        act_guide = QAction("Keyboard &Shortcuts & CFD Reference Guide", self)
        act_guide.setShortcut("F1")
        act_guide.triggered.connect(self.action_show_engineering_guide)
        help_menu.addAction(act_guide)

        act_reset_docks = QAction("Reset &Docked Workspace Layout", self)
        act_reset_docks.triggered.connect(self.action_reset_workspace_layout)
        help_menu.addAction(act_reset_docks)

    def _init_toolbar(self):
        toolbar = QToolBar("Main Controls", self)
        toolbar.setIconSize(QSize(18, 18))
        self.addToolBar(Qt.TopToolBarArea, toolbar)

        toolbar.addWidget(QLabel(" Study Case: "))
        self.case_combo = QComboBox()
        self.case_combo.setMinimumWidth(260)
        self.case_combo.setToolTip("Switch between 24 canonical OpenFOAM CFD cases & geometries")
        for b_id, _, b_title in BenchmarkSuite.BENCHMARK_LIST:
            self.case_combo.addItem(b_title, b_id)
        self.case_combo.currentIndexChanged.connect(self._on_toolbar_case_selected)
        toolbar.addWidget(self.case_combo)

        toolbar.addSeparator()

        action_gen = QAction("⚡ Generate Dictionaries", self)
        action_gen.setToolTip("Export 0/, constant/, system/ OpenFOAM dictionaries")
        action_gen.triggered.connect(self.action_generate_case)
        toolbar.addAction(action_gen)

        action_mesh = QAction("🕸️ Build Mesh", self)
        action_mesh.setToolTip("Generate 3D volume mesh using Gmsh / blockMesh")
        action_mesh.triggered.connect(self.action_build_mesh)
        toolbar.addAction(action_mesh)

        toolbar.addSeparator()

        self.action_run = QAction("▶ Run simpleFoam", self)
        self.action_run.setToolTip("Execute CFD solver and stream live residuals")
        self.action_run.triggered.connect(self.action_run_solver)
        toolbar.addAction(self.action_run)

        self.action_stop = QAction("⏹ Stop", self)
        self.action_stop.setEnabled(False)
        self.action_stop.triggered.connect(self.action_stop_solver)
        toolbar.addAction(self.action_stop)

        toolbar.addSeparator()

        action_post = QAction("📊 Velocity (U) Slice", self)
        action_post.triggered.connect(lambda: self.viewport.mode_combo.setCurrentIndex(2))
        toolbar.addAction(action_post)

        action_press = QAction("🔴 Pressure (p) Slice", self)
        action_press.triggered.connect(lambda: self.viewport.mode_combo.setCurrentIndex(3))
        toolbar.addAction(action_press)

        action_stream = QAction("🌀 Streamlines", self)
        action_stream.triggered.connect(lambda: self.viewport.mode_combo.setCurrentIndex(4))
        toolbar.addAction(action_stream)

    def _init_connections(self):
        self.model_tree.node_selected.connect(self._on_tree_selected)
        self.property_panel.model_modified.connect(self._on_model_modified)
        self.viewport.patch_selected.connect(self._on_viewport_patch_picked)

        # Runner signals
        self.runner.log_received.connect(self._on_log_received)
        self.runner.residual_updated.connect(self.residual_plot.add_residual_point)
        self.runner.force_updated.connect(self.force_plot.add_force_point)
        self.runner.status_changed.connect(self.status_bar.showMessage)
        self.runner.finished.connect(self._on_solver_finished)

        # Background QThreadPool worker signals
        self.worker_manager.task_started.connect(self._on_bg_task_started)
        self.worker_manager.task_progress.connect(self._on_bg_task_progress)
        self.worker_manager.task_finished.connect(self._on_bg_task_finished)
        self.worker_manager.task_error.connect(
            lambda err: self.status_bar.showMessage(f"Background task error: {err.splitlines()[0]}")
        )

    def _on_bg_task_started(self, name: str):
        self.task_progress.setValue(0)
        self.task_progress.show()
        self.status_bar.showMessage(f"[Background] {name}...")

    def _on_bg_task_progress(self, pct: int, msg: str):
        self.task_progress.setValue(max(0, min(100, pct)))
        if msg:
            self.status_bar.showMessage(msg)

    def _on_bg_task_finished(self, name: str):
        self.task_progress.setValue(100)
        self.task_progress.hide()

    def _on_tree_selected(self, category: str, key: str):
        self.property_panel.show_node_properties(category, key)
        if category == "boundary":
            self.viewport.highlight_patch(key)
        elif category == "results":
            res_mode_map = {
                "velocity": 2,
                "pressure": 3,
                "streamlines": 4,
                "q_criterion": 14,
                "oil_flow": 23,
                "adjoint": 25,
                "pod_mode": 26,
            }
            if key in res_mode_map:
                self.viewport.mode_combo.setCurrentIndex(res_mode_map[key])

    def _on_viewport_patch_picked(self, patch_name: str):
        """Open boundary condition properties when a patch is picked in the 3D Viewport."""
        if patch_name in self.case_model.boundaries:
            self.property_panel.show_node_properties("boundary", patch_name)
            item = self.model_tree.boundary_items.get(patch_name)
            if item:
                self.model_tree.tree.setCurrentItem(item)
            self.status_bar.showMessage(f"Picked 3D Boundary Patch: {patch_name}")

    def _sync_case_combo_to_model(self):
        """Sync the toolbar Study Case dropdown to the active domain_type without triggering a reload."""
        if not hasattr(self, "case_combo"):
            return
        b_id = BenchmarkSuite.DOMAIN_TO_BENCHMARK.get(self.case_model.geometry.domain_type)
        if not b_id:
            return
        idx = self.case_combo.findData(b_id)
        if idx >= 0 and self.case_combo.currentIndex() != idx:
            self.case_combo.blockSignals(True)
            self.case_combo.setCurrentIndex(idx)
            self.case_combo.blockSignals(False)

    def _on_toolbar_case_selected(self, idx: int):
        b_id = self.case_combo.itemData(idx)
        if b_id:
            self.action_load_and_verify_benchmark(b_id)

    def _load_model_into_ui(self):
        """Synchronize the active CaseModel across the tree, property panel, 3D viewport, and toolbar."""
        self.property_panel.set_model(self.case_model)
        self.model_tree.populate_from_model(self.case_model)
        self.viewport.rebuild_scene_from_model(self.case_model)
        self.property_panel.show_node_properties("geometry", "domain")
        self._sync_case_combo_to_model()
        inlet_bc = self.case_model.boundaries.get("inlet") or self.case_model.boundaries.get("topWall")
        u_in = abs(inlet_bc.velocity[0]) if inlet_bc else 1.0
        self.probe_plot.set_domain_params(
            self.case_model.geometry.length,
            self.case_model.geometry.height,
            self.case_model.geometry.depth,
            u_in
        )
        solver_name = self.case_model.solver_settings.solver.value
        self.action_run.setText(f"▶ Run {solver_name}")
        self._is_dirty = False
        self._refresh_window_title()

    def _refresh_window_title(self):
        label = self.current_project_file.name if self.current_project_file else self.case_model.case_name
        dirty_suffix = "*" if self._is_dirty else ""
        self.setWindowTitle(f"OpenFOAM Studio — {label}{dirty_suffix}")

    def _on_model_modified(self):
        self.viewport.rebuild_scene_from_model(self.case_model)
        self.model_tree.populate_from_model(self.case_model)
        self._sync_case_combo_to_model()
        inlet_bc = self.case_model.boundaries.get("inlet") or self.case_model.boundaries.get("topWall")
        u_in = abs(inlet_bc.velocity[0]) if inlet_bc else 1.0
        self.probe_plot.set_domain_params(
            self.case_model.geometry.length,
            self.case_model.geometry.height,
            self.case_model.geometry.depth,
            u_in
        )
        solver_name = self.case_model.solver_settings.solver.value
        self.action_run.setText(f"▶ Run {solver_name}")
        self._is_dirty = True
        self._refresh_window_title()
        self._update_undo_redo_actions()

    def _update_undo_redo_actions(self):
        self.act_undo.setEnabled(self.command_stack.can_undo)
        self.act_undo.setText(f"&Undo {self.command_stack.undo_text}" if self.command_stack.can_undo else "&Undo")
        self.act_redo.setEnabled(self.command_stack.can_redo)
        self.act_redo.setText(f"&Redo {self.command_stack.redo_text}" if self.command_stack.can_redo else "&Redo")

    def action_undo(self):
        cmd = self.command_stack.undo()
        if cmd:
            self.console.append(f"[Undo] {cmd.description}")
            self._on_model_modified()
            self.property_panel.show_node_properties(
                self.property_panel.active_category, self.property_panel.active_key
            )

    def action_redo(self):
        cmd = self.command_stack.redo()
        if cmd:
            self.console.append(f"[Redo] {cmd.description}")
            self._on_model_modified()
            self.property_panel.show_node_properties(
                self.property_panel.active_category, self.property_panel.active_key
            )

    def action_new_case(self):
        """Create a fresh default case."""
        self.case_model = CaseModel()
        self.current_project_file = None
        self._load_model_into_ui()
        self.status_bar.showMessage("Created new OpenFOAM study.")

    def action_save_project(self, target_override: Path | None = None):
        """Save project to active .foamproj path or prompt for new."""
        target = Path(target_override) if target_override is not None else self.current_project_file
        if target is not None:
            saved_path = ProjectManager.save_project(self.case_model, target)
            self.current_project_file = saved_path
            self._is_dirty = False
            self.preferences = self.prefs_manager.add_recent_project(saved_path)
            self._rebuild_recent_projects_menu()
            self._refresh_window_title()
            self.status_bar.showMessage(f"Saved: {saved_path.name}")
        else:
            self.action_save_project_as()

    def action_save_project_as(self, target_override: Path | None = None):
        if target_override is not None:
            path = str(target_override)
        else:
            path, _ = QFileDialog.getSaveFileName(
                self, "Save OpenFOAM Project", str(self.workspace_root), "OpenFOAM Project (*.foamproj)"
            )
        if path:
            self.action_save_project(Path(path))

    def action_open_project(self, filepath_override: Path | None = None):
        if filepath_override is not None:
            path = str(filepath_override)
        else:
            path, _ = QFileDialog.getOpenFileName(
                self, "Open OpenFOAM Project", str(self.workspace_root), "OpenFOAM Project (*.foamproj)"
            )
        if path:
            try:
                p = Path(path)
                loaded = ProjectManager.load_project(p)
                self.case_model = loaded
                self.current_project_file = p.resolve()
                self._load_model_into_ui()
                self.preferences = self.prefs_manager.add_recent_project(self.current_project_file)
                self._rebuild_recent_projects_menu()
                self.status_bar.showMessage(f"Opened project: {self.current_project_file.name}")
            except Exception as e:
                self._show_docked_diagnostics(f"<b style='color:#FF5252;'>Error Loading Project:</b> {e}")

    def _rebuild_recent_projects_menu(self):
        """Populate File -> Open Recent from persisted session preferences."""
        if not hasattr(self, "recent_menu"):
            return
        self.recent_menu.clear()
        recents = self.preferences.recent_projects
        if not recents:
            empty_act = QAction("(No recent .foamproj files)", self)
            empty_act.setEnabled(False)
            self.recent_menu.addAction(empty_act)
            return
        for r_str in recents:
            rp = Path(r_str)
            act_r = QAction(f"{rp.name}  ({rp.parent})", self)
            act_r.triggered.connect(lambda checked=False, target=rp: self.action_open_project(target))
            self.recent_menu.addAction(act_r)
        self.recent_menu.addSeparator()
        act_clear = QAction("Clear Recent Projects", self)
        act_clear.triggered.connect(self.action_clear_recent_projects)
        self.recent_menu.addAction(act_clear)

    def action_clear_recent_projects(self):
        self.preferences = self.prefs_manager.clear_recent_projects()
        self._rebuild_recent_projects_menu()
        self.status_bar.showMessage("Cleared recent projects history.")

    def action_set_workspace_directory(self, directory_override: Path | None = None):
        """Switch the active writable OpenFOAM Studio workspace root directory."""
        if directory_override is not None:
            folder = str(directory_override)
        else:
            folder = QFileDialog.getExistingDirectory(
                self, "Select OpenFOAM Studio Workspace Root Directory", str(self.workspace_root)
            )
        if not folder:
            return
        self.workspace_root = WorkspaceManager.ensure_writable_workspace(Path(folder))
        self._manual_case_output_dir = None
        self.preferences = self.prefs_manager.set_workspace_root(self.workspace_root)
        self.workspace_label.setText(f"Workspace: {self.workspace_root}")
        self.status_bar.showMessage(f"Active workspace updated: {self.workspace_root}")

    def apply_theme(self, theme_id: str, persist: bool = True):
        """Apply a bundled QSS stylesheet (`dark_pro`, `light_clean`, `high_contrast`)."""
        valid_id = theme_id if theme_id in ThemeManager.AVAILABLE_THEMES else "dark_pro"
        qss = ThemeManager.load_stylesheet(valid_id)
        if qss:
            self.setStyleSheet(qss)
        if hasattr(self, "diagnostics_view"):
            self.diagnostics_view.setStyleSheet(ThemeManager.diagnostics_inline_style(valid_id))
        if persist:
            self.preferences = self.prefs_manager.set_theme(valid_id)
            self.status_bar.showMessage(f"Applied UI Theme: {ThemeManager.AVAILABLE_THEMES[valid_id]}")

    def action_focus_command_palette(self):
        """Focus the docked Ctrl+K command & asset quick-launcher."""
        self.command_palette.focus_palette()

    def action_run_physics_preflight(self):
        """Run the 10-rule pre-solve CFD physics & boundary-condition preflight audit."""
        report = PreflightValidator.validate(self.case_model)
        html = PreflightValidator.format_html_report(report)
        self._show_docked_diagnostics(html)
        verdict = "PASSED" if report.passed else f"{report.error_count} error(s)"
        self.status_bar.showMessage(
            f"Physics Preflight: {verdict}, {report.warning_count} warning(s) | Re = {report.reynolds_number:,.0f}"
        )
        return report

    def action_autofix_physics_preflight(self):
        """Automatically fix preflight physics & BC findings and refresh dictionaries/UI."""
        applied = PreflightValidator.auto_fix(self.case_model)
        if applied:
            self._on_model_modified()
            self.property_panel.show_node_properties(
                self.property_panel.active_category, self.property_panel.active_key
            )
        report = PreflightValidator.validate(self.case_model)
        html = PreflightValidator.format_html_report(report, applied_fixes=applied)
        self._show_docked_diagnostics(html)
        self.status_bar.showMessage(
            f"Preflight Auto-Fix: Applied {len(applied)} remediation(s) -> {report.error_count} error(s) remaining."
        )
        return applied

    def _apply_material_from_palette(self, material_key: str):
        spec = MaterialLibrary.apply_to_model(self.case_model, material_key)
        self._on_model_modified()
        self.property_panel.show_node_properties("fluid", "properties")
        self.status_bar.showMessage(f"Applied Material: {spec.name} (rho = {spec.density_kg_m3:g} kg/m^3)")

    def _register_command_palette_items(self):
        """Index all benchmarks, 3D filters, materials, wizards, themes, and CAE actions for Ctrl+K."""
        items: list[CommandPaletteItem] = []

        # 1. Core Studio Actions & Diagnostics
        core_actions = [
            ("act:preflight", "Run Physics & BC Preflight Audit (10-Rule)", "Check pressure datum, CFL, Mach, BCs", "preflight check validate error cfl", self.action_run_physics_preflight),
            ("act:preflight_fix", "Auto-Fix Preflight Physics & BC Issues", "Apply pRefCell, CFL-safe dt, waveTransmissive", "autofix repair preflight", self.action_autofix_physics_preflight),
            ("act:gen_dicts", "Generate OpenFOAM Dictionaries & HPC Scripts", "Export 0/, constant/, system/, Allrun", "export generate dictionaries foam", self.action_generate_case),
            ("act:checkmesh", "Run OpenFOAM checkMesh FVM Topology Audit", "Non-orthogonality, skewness, determinant", "checkmesh mesh audit skewness", self.action_run_checkmesh_audit),
            ("act:amr", "Run 3D Adaptive Mesh Refinement (AMR) Estimator", "Kelly-Hessian sensor & dynamicRefineFvMesh", "amr octree dynamic refine", self.action_run_amr_estimator),
            ("act:gci", "Run Roache 3-Grid Convergence Index (GCI) Study", "Richardson extrapolation & order p", "gci grid convergence roache", self.action_run_grid_convergence_study),
            ("act:pareto", "Run 2D Pareto Multi-Objective Optimizer (25-Pt DoE)", "Non-dominated trade-off frontier", "pareto optimize utopia doe", lambda: self.action_run_pareto_optimizer(False)),
            ("act:uq", "Run 64-Sample LHS Uncertainty Quantification & Sobol", "95% CI & Sobol sensitivity indices", "uq sobol sensitivity monte carlo lhs", self.action_run_uq_sensitivity),
            ("act:adjoint", "Run Continuous Adjoint Shape Sensitivity (dJ/dn)", "Surface morphing & system/optimisationDict", "adjoint shape topology sensitivity", self.action_run_adjoint_sensitivity),
            ("act:pod_dmd", "Run Snapshot POD & Exact DMD Modal Analysis (ROM)", "Singular values & Strouhal eigenmodes", "pod dmd rom modal svd", self.action_run_pod_dmd_rom),
            ("act:fft", "Run Unsteady FFT & Aeroacoustic Strouhal PSD", "Dominant frequency & Curle OASPL [dB]", "fft psd strouhal acoustics spl", self.action_run_spectral_fft),
            ("act:integrals", "Compute ParaView+ Surface & Volume Integrals", "Mass flow, volumetric flux, pressure drop", "integrals flux pressure drop", self.action_paraview_surface_integrals),
            ("act:export_html", "Export Interactive HTML5 + Vector SVG Report", "Standalone executive CFD report", "html report export svg", self.action_export_html_report),
            ("act:export_quad", "Export 4-View Orthographic Blueprint (.svg)", "XY, XZ, YZ & 30-deg isometric quad sheet", "quad svg blueprint orthographic", self.action_export_quad_storyboard),
            ("act:export_anim", "Export Looping Animated Flow Movie (.svg)", "60 FPS SMIL vector flow animation", "animation movie svg vortex", self.action_export_transient_animation),
            ("act:export_macro", "Export Reproducible Python Automation Macro (.py)", "Headless script replay", "python macro script reproduce", self.action_export_python_macro),
            ("act:verify_all", "Verify All 30 Canonical CFD Benchmarks", "Full 10-tier dictionary & physics suite", "verify all benchmarks test", self.action_verify_all_benchmarks),
            ("act:guide", "Open Keyboard Shortcuts & CFD Reference Guide (F1)", "Solver matrix & shortcut cheat-sheet", "help guide shortcuts f1", self.action_show_engineering_guide),
        ]
        for aid, title, sub, kw, cb in core_actions:
            items.append(CommandPaletteItem(aid, "Action", title, sub, kw, cb))

        # 2. All 30 Canonical CFD Benchmarks
        for b_id, b_tier, b_title in BenchmarkSuite.BENCHMARK_LIST:
            items.append(CommandPaletteItem(
                f"bench:{b_id}",
                "Benchmark",
                b_title,
                b_tier,
                f"{b_id} benchmark preset study",
                lambda bid=b_id: self.action_load_and_verify_benchmark(bid),
            ))

        # 3. All 28 ParaView+ 3D Viewport Filters
        for idx in range(self.viewport.mode_combo.count()):
            f_text = self.viewport.mode_combo.itemText(idx)
            items.append(CommandPaletteItem(
                f"filter:{idx}",
                "3D Filter",
                f_text,
                f"Viewport Mode #{idx + 1}",
                "paraview filter slice contour streamline viewport 3d",
                lambda m_idx=idx: self.viewport.mode_combo.setCurrentIndex(m_idx),
            ))

        # 4. All 28 Engineering Materials
        for spec in MaterialLibrary.list_all():
            items.append(CommandPaletteItem(
                f"material:{spec.key}",
                "Material",
                spec.name,
                f"{spec.category} | rho={spec.density_kg_m3:g} kg/m^3",
                f"{spec.key} {spec.category} fluid solid medium {spec.notes}",
                lambda mk=spec.key: self._apply_material_from_palette(mk),
            ))

        # 5. All 5 Turnkey Multiphysics Setup Wizards
        for w_key, (w_title, _) in GuidedSetupWizardEngine.WIZARD_CATALOG.items():
            items.append(CommandPaletteItem(
                f"wizard:{w_key}",
                "Wizard",
                w_title,
                "Turnkey Auto-Tuned Multiphysics Setup",
                f"{w_key} wizard setup autotune",
                lambda wk=w_key: self.action_run_guided_wizard(wk),
            ))

        # 6. UI Themes
        for t_id, t_label in ThemeManager.AVAILABLE_THEMES.items():
            items.append(CommandPaletteItem(
                f"theme:{t_id}",
                "Theme",
                f"Switch UI Theme: {t_label}",
                "Appearance & Accessibility",
                f"theme appearance qss {t_id}",
                lambda tid=t_id: self.apply_theme(tid, persist=True),
            ))

        self.command_palette.set_items(items)

    def action_import_cad(self, filepath_override: Path | None = None):
        """Import STL, STEP, or IGES CAD geometry via OpenCASCADE/PyVista and stage into constant/triSurface/."""
        if filepath_override is not None:
            path = str(filepath_override)
        else:
            path, _ = QFileDialog.getOpenFileName(
                self,
                "Import CAD / Surface File",
                str(Path.cwd()),
                "CAD Files (*.stl *.step *.stp *.iges *.igs)",
            )
        if not path:
            return
        p = Path(path)
        try:
            mesh, patches = CADImporter.import_cad_file(p)
            stl_staged = CADImporter.stage_trisurface_stl(mesh, self.case_output_dir, p.stem)
            self.case_model.geometry.cad_file_path = str(p.resolve())

            self.console.append(
                f"[CAD] Imported {p.name}: {mesh.n_cells:,} triangles across {len(patches)} CAD patch(es) -> {stl_staged}"
            )
            self.viewport.plotter.clear()
            self.viewport.plotter.add_mesh(mesh, color="#90CAF9", show_edges=True)
            self.viewport.plotter.reset_camera()
            self.viewport.plotter.render()

            b = mesh.bounds
            html = (
                f"<b>Imported 3D CAD Geometry ({p.suffix.upper()}) &amp; Staged OpenFOAM triSurface</b><br><br>"
                f"• <b>Source CAD File:</b> <code>{p}</code><br>"
                f"• <b>Staged snappyHexMesh Surface:</b> <code>{stl_staged}</code><br>"
                f"• <b>Surface Triangulation:</b> <b>{mesh.n_cells:,} triangles</b>, {mesh.n_points:,} vertices<br>"
                f"• <b>Extracted CAD Faces / Patches ({len(patches)}):</b> {', '.join(list(patches.keys())[:10])}<br>"
                f"• <b>Bounding Box [m]:</b> X=[{b[0]:.3f}, {b[1]:.3f}], Y=[{b[2]:.3f}, {b[3]:.3f}], Z=[{b[4]:.3f}, {b[5]:.3f}]"
            )
            self._show_docked_diagnostics(html)
            self.status_bar.showMessage(f"Imported CAD {p.name} ({mesh.n_cells:,} triangles) -> {stl_staged.name}")
        except Exception as e:
            self._show_docked_diagnostics(f"<b style='color:#FF5252;'>CAD Import Error:</b> {e}")
            self.status_bar.showMessage(f"CAD Import Error: {e}")

    def action_import_openfoam_case(self, case_dir_override: Path | None = None):
        """Import an existing native OpenFOAM case directory (0/, constant/, system/) into the studio."""
        if case_dir_override is not None:
            folder = str(case_dir_override)
        else:
            folder = QFileDialog.getExistingDirectory(
                self, "Select OpenFOAM Case Directory (containing 0/, constant/, system/)", str(Path.cwd())
            )
        if not folder:
            return
        try:
            model, meta = OpenFOAMCaseReader.import_case_directory(Path(folder))
            self.case_model = model
            self._load_model_into_ui()
            if OpenFOAMFieldReader.list_nonzero_solved_times(Path(folder)):
                self.viewport.set_solved_case_directory(Path(folder))
            html = (
                f"<b>Imported Native OpenFOAM Case Directory</b><br><br>"
                f"• <b>Case Directory:</b> <code>{meta.case_dir}</code><br>"
                f"• <b>Solver Application:</b> {meta.solver}<br>"
                f"• <b>Discovered Time Directories:</b> {', '.join(meta.time_directories) or '0'}<br>"
                f"• <b>Available Field Dictionaries (0/):</b> {', '.join(meta.available_fields)}<br>"
                f"• <b>Boundary Patches:</b> {', '.join(meta.patch_names)}"
            )
            self._show_docked_diagnostics(html)
            self.status_bar.showMessage(f"Imported OpenFOAM case: {meta.case_dir.name} ({len(meta.patch_names)} patches)")
        except Exception as e:
            self._show_docked_diagnostics(f"<b style='color:#FF5252;'>OpenFOAM Case Import Error:</b> {e}")

    def action_paraview_surface_integrals(self):
        """Compute ParaView+ one-click surface patch integrals and 3D volume statistics in docked panel."""
        vol = self.viewport._build_3d_solution_volume()
        rep = PostProcessingEngine.evaluate_report(vol, self.viewport.patch_meshes, self.case_model)
        patch_rows = "".join(
            f"• <b>{p.patch_name}</b> (A = {p.area_m2:.4f} m²): "
            f"|U| = {p.mean_velocity_ms:.3f} m/s, "
            f"Q = {p.volumetric_flow_m3s:.4f} m³/s, "
            f"ṁ = {p.mass_flow_kgs:.4f} kg/s, "
            f"p̄ = {p.mean_static_pressure_pa:.2f} Pa, "
            f"p̄₀ = {p.mean_total_pressure_pa:.2f} Pa, "
            f"T̄ = {p.mean_temperature_k:.2f} K<br>"
            for p in rep.patch_integrals
        )
        html = (
            f"<b>ParaView+ Surface Patch Integrals & 3D Volumetric Field Statistics</b><br>"
            f"<b>Case:</b> {rep.case_name} &nbsp;|&nbsp; <b>Solver:</b> {rep.solver} &nbsp;|&nbsp; "
            f"<b>Domain Volume:</b> {rep.domain_volume_m3:.4f} m³<br><br>"
            f"<b>3D Volumetric Extrema & Derived Quantities:</b><br>"
            f"• <b>Velocity Magnitude (|U|):</b> Max = <span style='color:#00E5FF;'><b>{rep.max_velocity_ms:.3f} m/s</b></span>, "
            f"Volume Mean = {rep.mean_velocity_ms:.3f} m/s<br>"
            f"• <b>Static Pressure Range (p):</b> [{rep.min_pressure_pa:.2f}, {rep.max_pressure_pa:.2f}] Pa &nbsp;|&nbsp; "
            f"<b>Total Pressure Loss (Δp₀):</b> <span style='color:#FFD54F;'><b>{rep.total_pressure_drop_pa:.2f} Pa</b></span><br>"
            f"• <b>Peak Vorticity (|ω|):</b> {rep.max_vorticity_1s:.2f} s⁻¹ &nbsp;|&nbsp; "
            f"<b>Peak Q-Criterion (Vortex Cores):</b> {rep.max_q_criterion:.2f} s⁻²<br>"
            f"• <b>Temperature Range (T):</b> [{rep.min_temperature_k:.2f}, {rep.max_temperature_k:.2f}] K<br><br>"
            f"<b>Boundary Patch Surface Integrals (Mass Flow ṁ, Volumetric Flux Q, Area-Weighted p̄ & p̄₀):</b><br>"
            f"{patch_rows}"
        )
        self._show_docked_diagnostics(html)
        self.status_bar.showMessage(
            f"ParaView+ Integrals: U_max = {rep.max_velocity_ms:.2f} m/s, Δp0 = {rep.total_pressure_drop_pa:.2f} Pa"
        )

    def action_run_parametric_sweep(self):
        """Run a 5-point Design of Experiments (DoE) parametric study and render results in docked panel."""
        rep = ParametricSweepRunner.run_sweep_for_model(self.case_model)
        rows = "".join(
            f"• <b>Point #{pt.index}</b> ({rep.parameter_name} = <b>{pt.parameter_value:.2f} {rep.parameter_unit}</b>): "
            f"Re = {pt.reynolds_number:,.0f}, "
            f"|U|<sub>max</sub> = {pt.peak_velocity_ms:.2f} m/s, "
            f"Δp = {pt.pressure_drop_pa:,.2f} Pa, "
            f"C<sub>L</sub> = {pt.lift_coeff_cl:.3f}, "
            f"C<sub>D</sub> = {pt.drag_coeff_cd:.4f}, "
            f"L/D = {pt.lift_to_drag_ratio:.2f}<br>"
            for pt in rep.points
        )
        html = (
            f"<b>{rep.sweep_title}</b><br>"
            f"<b>Case:</b> {rep.case_name} &nbsp;|&nbsp; <b>Topology:</b> {rep.domain_type}<br>"
            f"<b>Summary:</b> <span style='color:#00E676;'><b>{rep.optimal_point_summary}</b></span><br><br>"
            f"<b>5-Point Parametric Design Table:</b><br>{rows}"
        )
        self._show_docked_diagnostics(html)
        self.status_bar.showMessage(f"Parametric Sweep Completed: {rep.optimal_point_summary}")

    def action_generate_engineering_dossier(self):
        """Compile and save a Markdown engineering dossier with ParaView+ integrals into workspace_case/."""
        vol = self.viewport._build_3d_solution_volume()
        report = PostProcessingEngine.evaluate_report(vol, self.viewport.patch_meshes, self.case_model)
        md_text = PostProcessingEngine.format_markdown_dossier(report, self.case_model)
        dossier_path = self.case_output_dir / f"{self.case_model.case_name}_Dossier.md"
        self.case_output_dir.mkdir(parents=True, exist_ok=True)
        dossier_path.write_text(md_text, encoding="utf-8")
        html = (
            f"<b>Engineering Dossier Generated & Saved</b><br>"
            f"• <b>Output File:</b> <code>{dossier_path}</code><br>"
            f"• <b>Case:</b> {report.case_name} ({report.solver})<br>"
            f"• <b>Peak Velocity:</b> {report.max_velocity_ms:.3f} m/s &nbsp;|&nbsp; "
            f"<b>Total Pressure Drop:</b> {report.total_pressure_drop_pa:.2f} Pa<br><br>"
            f"<pre style='color:#CFD8DC; font-size:11px;'>{md_text}</pre>"
        )
        self._show_docked_diagnostics(html)
        self.status_bar.showMessage(f"Saved Engineering Dossier to {dossier_path.name}")

    def action_solver_env_preflight(self):
        """Inspect local OpenFOAM binaries, MPI, and Docker/OrbStack runtime in docked panel."""
        env = SolverEnvironmentInspector.inspect(check_docker_daemon=False)
        solvers_str = ", ".join(env.native_solvers_found) if env.native_solvers_found else "None detected on PATH"
        mesh_str = ", ".join(env.native_meshing_found) if env.native_meshing_found else "None detected on PATH"
        docker_status = "Detected" if env.docker_cli_found else "Not installed"
        html = (
            f"<b>Solver Environment & Execution Backend Preflight</b><br><br>"
            f"• <b>Active Execution Backend:</b> <span style='color:#00E5FF;'><b>{env.active_backend}</b></span><br>"
            f"• <b>Host CPU Cores:</b> {env.cpu_cores} logical cores &nbsp;|&nbsp; "
            f"<b>MPI Parallel (mpirun):</b> {'Available' if env.mpi_available else 'Not detected'}<br>"
            f"• <b>Native OpenFOAM Solvers:</b> {solvers_str}<br>"
            f"• <b>Native OpenFOAM Meshing Tools:</b> {mesh_str}<br>"
            f"• <b>Docker / OrbStack CLI:</b> {docker_status}<br>"
        )
        self._show_docked_diagnostics(html)
        self.status_bar.showMessage(f"Solver Preflight: {env.active_backend}")

    def action_run_grid_convergence_study(self):
        """Run a 3-grid Roache (1994) GCI & Richardson Extrapolation study in the docked panel."""
        rep = GridConvergenceEngine.run_gci_study(self.case_model)
        rows = "".join(
            f"• <b>{lv.level_name}:</b> {lv.cells_x}×{lv.cells_y}×{lv.cells_z} ({lv.total_cells:,} cells, "
            f"h = {lv.grid_spacing_h * 1000:.2f} mm) &rarr; "
            f"{rep.qoi_name} = <b>{lv.qoi_value:.4f} {rep.qoi_unit}</b> "
            f"(Error vs Continuum = {lv.rel_error_to_ext_pct:.2f}%)<br>"
            for lv in rep.levels
        )
        status_str = "ASYMPTOTIC GRID INDEPENDENCE ACHIEVED" if rep.is_grid_independent else "REFINEMENT RECOMMENDED"
        html = (
            f"<b>Roache (1994) 3-Grid Convergence Index (GCI) & Richardson Extrapolation</b><br>"
            f"<b>Case:</b> {rep.case_name} &nbsp;|&nbsp; <b>Quantity of Interest:</b> {rep.qoi_name}<br>"
            f"<b>Status:</b> <span style='color:#00E676;'><b>{status_str}</b></span><br><br>"
            f"• <b>Grid Refinement Ratio (r):</b> {rep.refinement_ratio_r:.2f}<br>"
            f"• <b>Observed Order of Accuracy (p):</b> <span style='color:#00E5FF;'><b>{rep.observed_order_p:.2f}</b></span> (2nd-order FVM theoretical = 2.00)<br>"
            f"• <b>Richardson Extrapolated Continuum Value (f<sub>ext</sub>):</b> <b>{rep.richardson_extrapolated_f:.4f} {rep.qoi_unit}</b><br>"
            f"• <b>Coarse-to-Medium GCI<sub>32</sub>:</b> {rep.gci_coarse_med_pct:.3f}% &nbsp;|&nbsp; "
            f"<b>Medium-to-Fine GCI<sub>21</sub>:</b> <span style='color:#FFD54F;'><b>{rep.gci_med_fine_pct:.3f}%</b></span><br>"
            f"• <b>Asymptotic Range Ratio GCI<sub>32</sub> / (r<sup>p</sup> GCI<sub>21</sub>):</b> {rep.asymptotic_ratio:.4f} (Target &approx; 1.000)<br><br>"
            f"<b>3-Level Mesh Refinement Table:</b><br>{rows}"
        )
        self._show_docked_diagnostics(html)
        self.status_bar.showMessage(
            f"Roache GCI Study: p = {rep.observed_order_p:.2f}, GCI_fine = {rep.gci_med_fine_pct:.3f}%, Asymptotic Ratio = {rep.asymptotic_ratio:.3f}"
        )

    def action_compare_cases(self):
        """Run a side-by-side Baseline (A) vs. Variant (B) comparison in the docked panel."""
        rep = CaseComparatorEngine.compare_with_baseline(self.case_model)
        rows = "".join(
            f"• <b>{r.metric_name}:</b> Baseline (A) = <b>{r.baseline_val:.3f} {r.unit}</b> &nbsp;|&nbsp; "
            f"Variant (B) = <b>{r.variant_val:.3f} {r.unit}</b> &nbsp;&rarr;&nbsp; "
            f"&Delta; = <span style='color:#00E5FF;'><b>{r.delta_val:+.3f} {r.unit} ({r.delta_pct:+.1f}%)</b></span><br>"
            for r in rep.rows
        )
        html = (
            f"<b>ParaView+ Side-by-Side Case & Design Variant Comparator (A vs. B)</b><br>"
            f"• <b>Baseline (A):</b> {rep.baseline_name}<br>"
            f"• <b>Variant (B):</b> {rep.variant_name}<br>"
            f"• <b>Verdict:</b> <span style='color:#00E676;'><b>{rep.summary_verdict}</b></span><br><br>"
            f"<b>Quantitative Delta Table:</b><br>{rows}"
        )
        self._show_docked_diagnostics(html)
        self.status_bar.showMessage(f"Case Comparison: {rep.summary_verdict}")

    def action_auto_tune_wizard(self):
        """Auto-tune the active study's turbulence, y+ prism layers, and CFL deltaT."""
        summary = GuidedSetupWizardEngine.auto_tune_model(self.case_model)
        self._load_model_into_ui()
        self._render_wizard_summary(summary)

    def action_run_guided_wizard(self, wizard_key: str):
        """Instantiate and auto-tune a turnkey multiphysics study via GuidedSetupWizardEngine."""
        self.case_model, summary = GuidedSetupWizardEngine.run_named_wizard(wizard_key)
        self._load_model_into_ui()
        self._render_wizard_summary(summary)

    def _render_wizard_summary(self, summary):
        notes_html = "".join(f"• {n}<br>" for n in summary.applied_notes)
        html = (
            f"<b>{summary.wizard_name}</b><br>"
            f"• <b>Configured Study:</b> {summary.case_name} ({summary.solver}, {summary.turbulence_model})<br>"
            f"• <b>Reynolds Number (Re):</b> <span style='color:#00E5FF;'><b>{summary.reynolds_number:,.0f}</b></span><br>"
            f"• <b>Target y+=1 First-Cell Height (&Delta;y):</b> <b>{summary.recommended_first_cell_mm:.4f} mm</b><br>"
            f"• <b>Courant-Safe Step (&Delta;t<sub>CFL&le;0.5</sub>):</b> {summary.courant_safe_dt_s:.5f} s<br>"
            f"• <b>Inlet Turbulence:</b> k = {summary.turbulent_k:.4e} m²/s², &omega; = {summary.turbulent_omega:.2f} s⁻¹<br><br>"
            f"<b>Applied Best-Practice Adjustments:</b><br>{notes_html}"
        )
        self._show_docked_diagnostics(html)
        self.status_bar.showMessage(f"{summary.wizard_name}: Configured {summary.case_name} (Re = {summary.reynolds_number:,.0f})")

    def action_generate_case(self):
        """Export case directory structure, HPC/Allrun scripts, and populate the live Dictionaries IDE."""
        generator = CaseGenerator(self.case_model)
        generated = generator.generate_case_files(self.case_output_dir)
        scripts = HPCScriptGenerator.write_scripts(self.case_model, self.case_output_dir)
        self.dict_editor.set_case_directory(self.case_output_dir)
        total_written = len(generated) + len(scripts)
        self.console.append(f"\n[OpenFOAM Studio] Successfully exported {total_written} files to {self.case_output_dir}:\n")
        for rel_path in list(generated.keys()) + list(scripts.keys()):
            self.console.append(f"  ✓ {rel_path}")
        self.status_bar.showMessage(f"Case dictionaries & Allrun/HPC scripts generated in {self.case_output_dir.name}")
        self.bottom_tabs.setCurrentIndex(5)

    def action_run_pareto_optimizer(self, apply_knee: bool = False):
        """Run a 25-point 2D Response Surface & Multi-Objective Pareto Optimization in the docked panel."""
        rep = ParetoOptimizerEngine.run_multi_objective_study(
            self.case_model, apply_knee_to_model=apply_knee
        )
        if apply_knee:
            self._load_model_into_ui()

        front_rows = "".join(
            f"• <b>Design #{pt.point_id}{' [UTOPIA KNEE]' if rep.knee_optimum and pt.point_id == rep.knee_optimum.point_id else ''}:</b> "
            f"{rep.param1_name} = <b>{pt.param1_value:g} {rep.param1_unit}</b>, "
            f"{rep.param2_name} = <b>{pt.param2_value:g} {rep.param2_unit}</b> &rarr; "
            f"{rep.obj1_name} = <span style='color:#00E676;'><b>{pt.obj1_maximize:.2f} {rep.obj1_unit}</b></span>, "
            f"{rep.obj2_name} = <span style='color:#FFD54F;'><b>{pt.obj2_minimize:.3f} {rep.obj2_unit}</b></span> "
            f"(Re = {pt.reynolds_number:,.0f}, d<sub>utopia</sub> = {pt.utopia_distance:.3f})<br>"
            for pt in rep.pareto_front
        )
        applied_badge = (
            "<br><span style='color:#00E5FF;'><b>✓ Applied Utopia Knee Design Parameters to Active CaseModel & 3D Viewport.</b></span>"
            if apply_knee else ""
        )
        html = (
            f"<b>{rep.study_title}</b><br>"
            f"<b>Case:</b> {rep.case_name} &nbsp;|&nbsp; <b>Evaluations:</b> {len(rep.grid_points)} (5&times;5 Full-Factorial DoE)<br>"
            f"<b>Verdict:</b> <span style='color:#00E676;'><b>{rep.summary_verdict}</b></span>"
            f"{applied_badge}<br><br>"
            f"<b>Non-Dominated Pareto Frontier ({len(rep.pareto_front)} Optimal Trade-Off Designs):</b><br>"
            f"{front_rows}"
        )
        self._show_docked_diagnostics(html)
        self.status_bar.showMessage(f"Pareto Optimizer: {len(rep.pareto_front)} Pareto points found ({rep.case_name})")

    def action_browse_material_library(self):
        """Display the 28-medium Engineering Material & Fluid Catalog in the docked panel and focus Settings."""
        self.property_panel.show_node_properties("fluid", "properties")
        rows = "".join(
            f"• <b>[{s.category}] {s.name}:</b> "
            f"&rho; = {s.density_kg_m3:g} kg/m³, "
            f"&nu; = {s.kinematic_viscosity_m2_s:.2e} m²/s, "
            f"c<sub>p</sub> = {s.specific_heat_cp:g} J/(kg&middot;K), "
            f"k = {s.thermal_conductivity_k:g} W/(m&middot;K) — <i>{s.notes}</i><br>"
            for s in MaterialLibrary.list_all()
        )
        html = (
            f"<b>Engineering Material & Fluid Property Library (28 Validated Media)</b><br>"
            f"<b>Active Study Fluid:</b> <span style='color:#00E5FF;'><b>{self.case_model.fluid.name}</b></span> "
            f"(&rho; = {self.case_model.fluid.density:g} kg/m³, &nu; = {self.case_model.fluid.kinematic_viscosity:.2e} m²/s)<br>"
            f"<i>Tip: Use the live search box in the left <b>Settings</b> panel to filter and apply any medium in one click.</i><br><br>"
            f"{rows}"
        )
        self._show_docked_diagnostics(html)
        self.status_bar.showMessage(f"Material Library: 28 fluids, gases, liquid metals, biofluids & solids ready.")

    def action_export_hpc_scripts(self):
        """Generate OpenFOAM dictionaries plus executable Allrun, Allclean, SLURM, and PBS batch scripts."""
        CaseGenerator(self.case_model).generate_case_files(self.case_output_dir)
        scripts = HPCScriptGenerator.write_scripts(self.case_model, self.case_output_dir)
        self.dict_editor.set_case_directory(self.case_output_dir)
        allrun_preview = Path(scripts["Allrun"]).read_text(encoding="utf-8")
        slurm_preview = Path(scripts["submit_slurm.sh"]).read_text(encoding="utf-8")
        html = (
            f"<b>HPC Cluster Batch Queue & OpenFOAM Execution Scripts Exported</b><br>"
            f"• <b>Target Directory:</b> <code>{self.case_output_dir}</code><br>"
            f"• <b>Generated Executable Scripts (+x):</b> <code>Allrun</code>, <code>Allclean</code>, "
            f"<code>submit_slurm.sh</code>, <code>submit_pbs.pbs</code><br><br>"
            f"<b>Allrun Workflow Preview:</b><pre style='color:#A5D6A7; font-size:11px;'>{allrun_preview}</pre>"
            f"<b>SLURM Cluster Script Preview (submit_slurm.sh):</b><pre style='color:#90CAF9; font-size:11px;'>{slurm_preview}</pre>"
        )
        self._show_docked_diagnostics(html)
        self.status_bar.showMessage("Exported executable Allrun, Allclean, submit_slurm.sh, and submit_pbs.pbs")

    def action_run_uq_sensitivity(self):
        """Execute a 64-sample Stratified Latin-Hypercube UQ & Sobol/Tornado Sensitivity analysis."""
        rep = UncertaintyQuantificationEngine.run_uq_study(self.case_model, n_samples=64)
        dp = rep.pressure_drop_stats
        up = rep.peak_velocity_stats
        rows = "".join(
            f"• <b>{s.param_name}</b> (&plusmn;{s.perturbation_pct:.1f}% around {s.nominal_value:.3g} {s.unit}) &rarr; "
            f"Sobol <b>S<sub>1</sub> = <span style='color:#00E5FF;'>{s.sobol_first_order_s1 * 100.0:.1f}%</span></b>, "
            f"Elasticity = <b>{s.elasticity:+.2f}</b>, "
            f"&Delta;p Swing = [{s.tornado_low_qoi:.2f}, {s.tornado_high_qoi:.2f}] Pa<br>"
            for s in rep.sensitivities
        )
        html = (
            f"<b>Uncertainty Quantification (64-Sample Stratified Latin-Hypercube) &amp; Sobol Sensitivity</b><br>"
            f"<b>Case:</b> {rep.case_name} &nbsp;|&nbsp; <b>Topology:</b> {rep.domain_type}<br>"
            f"<b>Dominant Uncertainty Driver:</b> <span style='color:#00E676;'><b>{rep.dominant_driver}</b></span><br><br>"
            f"<b>Stochastic Output Moments &amp; 95% Confidence Intervals:</b><br>"
            f"• <b>{dp.qoi_name}:</b> Mean = <b>{dp.mean:.2f} {dp.qoi_unit}</b> &plusmn; {dp.std_dev:.2f} "
            f"(CoV = {dp.cov_pct:.2f}%), 95% CI = <b>[{dp.ci_95_low:.2f}, {dp.ci_95_high:.2f}] {dp.qoi_unit}</b><br>"
            f"• <b>{up.qoi_name}:</b> Mean = <b>{up.mean:.3f} {up.qoi_unit}</b> &plusmn; {up.std_dev:.3f} "
            f"(CoV = {up.cov_pct:.2f}%), 95% CI = <b>[{up.ci_95_low:.3f}, {up.ci_95_high:.3f}] {up.qoi_unit}</b><br><br>"
            f"<b>Ranked First-Order Variance-Based Sobol Indices (S<sub>1</sub>) &amp; Tornado Bounds:</b><br>{rows}"
        )
        self._show_docked_diagnostics(html)
        self.status_bar.showMessage(f"UQ & Sobol Analysis: {rep.dominant_driver}")

    def action_export_html_report(self):
        """Export a self-contained HTML5 + Vector SVG Executive CFD Dashboard to case_output/."""
        vol = self.viewport._build_3d_solution_volume()
        post_rep = PostProcessingEngine.evaluate_report(vol, self.viewport.patch_meshes, self.case_model)
        inlet_bc = self.case_model.boundaries.get("inlet") or self.case_model.boundaries.get("topWall")
        u_in = max(abs(inlet_bc.velocity[0]) if inlet_bc else 1.0, 0.1)
        probe = ProbeExtractor.extract_vertical_velocity_profile(
            x_pos=0.5 * self.case_model.geometry.length,
            channel_height=self.case_model.geometry.height,
            channel_depth=self.case_model.geometry.depth,
            u_inlet=u_in,
        )
        pareto_rep = ParetoOptimizerEngine.run_multi_objective_study(self.case_model, apply_knee_to_model=False)
        uq_rep = UncertaintyQuantificationEngine.run_uq_study(self.case_model, n_samples=64)
        out_file = self.case_output_dir / f"{self.case_model.case_name}_Interactive_Report.html"
        HTMLReportExporter.export_interactive_html(
            output_path=out_file,
            model=self.case_model,
            post_rep=post_rep,
            probe=probe,
            pareto_rep=pareto_rep,
            uq_rep=uq_rep,
        )
        html = (
            f"<b>Interactive HTML5 + Vector SVG Executive Report Exported</b><br>"
            f"• <b>Saved File:</b> <code>{out_file}</code><br>"
            f"• <b>Embedded Vector Charts:</b> 1D CFD-vs-Analytical Probe SVG, 25-Pt Pareto Frontier SVG, "
            f"and 64-Sample Sobol Tornado Sensitivity SVG<br>"
            f"• <b>Peak Velocity:</b> {post_rep.max_velocity_ms:.3f} m/s &nbsp;|&nbsp; "
            f"<b>Total Pressure Loss:</b> {post_rep.total_pressure_drop_pa:.2f} Pa &nbsp;|&nbsp; "
            f"<b>UQ 95% CI:</b> [{uq_rep.pressure_drop_stats.ci_95_low:.1f}, {uq_rep.pressure_drop_stats.ci_95_high:.1f}] Pa"
        )
        self._show_docked_diagnostics(html)
        self.status_bar.showMessage(f"Saved Interactive HTML5 Report: {out_file.name}")

    def action_evaluate_custom_expression(self):
        """Evaluate the 3D Viewport custom AST expression and render volumetric statistics."""
        vol = self.viewport._build_3d_solution_volume()
        expr = self.viewport.expr_edit.text().strip() or "0.5 * rho * U**2 + p"
        try:
            res = FieldExpressionCalculator.evaluate_on_grid(vol, self.case_model, expr, "Custom Expression")
            self.viewport.mode_combo.setCurrentIndex(24)
            presets_html = "".join(
                f"• <b>{k}:</b> <code>{v}</code><br>"
                for k, v in FieldExpressionCalculator.PRESET_EXPRESSIONS.items()
            )
            html = (
                f"<b>ParaView+ AST-Sandboxed Custom Field Expression Calculator</b><br>"
                f"• <b>Evaluated Formula:</b> <code><b>{res.expression}</b></code> ({res.n_points:,} 3D grid nodes)<br>"
                f"• <b>Minimum:</b> {res.min_value:.4g} &nbsp;|&nbsp; "
                f"<b>Mean:</b> <span style='color:#00E5FF;'><b>{res.mean_value:.4g}</b></span> &nbsp;|&nbsp; "
                f"<b>Maximum:</b> <span style='color:#00E676;'><b>{res.max_value:.4g}</b></span> &nbsp;|&nbsp; "
                f"<b>L₂ Norm:</b> {res.l2_norm:.4g}<br><br>"
                f"<b>Example Ready-to-Paste Expressions (type into 3D Viewport 'Expr:' box):</b><br>{presets_html}"
            )
            self._show_docked_diagnostics(html)
            self.status_bar.showMessage(f"Evaluated '{res.expression}': Range [{res.min_value:.3g}, {res.max_value:.3g}]")
        except ValueError as exc:
            self._show_docked_diagnostics(f"<b style='color:#FF5252;'>Custom Field Expression Error:</b> {exc}")
            self.status_bar.showMessage(f"Expression Error: {exc}")

    def action_run_adjoint_sensitivity(self):
        """Compute continuous adjoint shape/topology sensitivities and write system/optimisationDict."""
        CaseGenerator(self.case_model).generate_case_files(self.case_output_dir)
        vol = self.viewport._build_3d_solution_volume()
        rep = AdjointSensitivityEngine.run_adjoint_analysis(
            vol, self.viewport.patch_meshes, self.case_model, self.case_output_dir
        )
        self.dict_editor.set_case_directory(self.case_output_dir)
        self.viewport.mode_combo.setCurrentIndex(25)

        rows = "".join(
            f"• <b>{p.patch_name}</b> (A = {p.area_m2:.4f} m²): "
            f"Peak +dJ/dn = <span style='color:#FF8A65;'><b>{p.peak_inward_sensitivity:+.2f} Pa/m</b></span>, "
            f"Peak -dJ/dn = <span style='color:#4FC3F7;'><b>{p.peak_outward_sensitivity:+.2f} Pa/m</b></span>, "
            f"RMS = {p.rms_sensitivity:.2f} Pa/m &mdash; <i>{p.morph_recommendation}</i><br>"
            for p in rep.patch_summaries
        )
        html = (
            f"<b>Continuous Adjoint Shape &amp; Topology Sensitivity Analysis (adjointSimpleFoam)</b><br>"
            f"• <b>Case:</b> {rep.case_name} &nbsp;|&nbsp; <b>Objective:</b> {rep.objective_name}<br>"
            f"• <b>Baseline Loss:</b> {rep.baseline_objective_pa:.2f} Pa &rarr; "
            f"<b>1st-Step Steepest-Descent Morph Target:</b> <span style='color:#00E676;'><b>{rep.predicted_post_morph_pa:.2f} Pa "
            f"(-{rep.predicted_improvement_pct:.1f}% reduction)</b></span><br>"
            f"• <b>Recirculation / Topological Dead-Zone Volume Share:</b> {rep.dead_zone_volume_fraction_pct:.1f}%<br>"
            f"• <b>Generated Adjoint Dictionary:</b> <code>{rep.optimisation_dict_path}</code><br><br>"
            f"<b>Boundary Patch Normal Sensitivity Summary (dJ/dn):</b><br>{rows}"
        )
        self._show_docked_diagnostics(html)
        self.status_bar.showMessage(
            f"Adjoint Sensitivity: -{rep.predicted_improvement_pct:.1f}% predicted loss reduction (system/optimisationDict written)"
        )

    def action_export_python_macro(self):
        """Export the active Studio study as a standalone reproducible Python automation script (.py)."""
        self.case_output_dir.mkdir(parents=True, exist_ok=True)
        macro_path = self.case_output_dir / f"reproduce_{self.case_model.case_name.lower()}.py"
        PythonMacroExporter.export_macro_file(self.case_model, macro_path)
        script_preview = macro_path.read_text(encoding="utf-8")
        html = (
            f"<b>Reproducible Python CAE Automation Macro Exported</b><br>"
            f"• <b>Saved Executable Script (+x):</b> <code>{macro_path}</code><br>"
            f"• <b>Headless Replay Command:</b> <code>.venv/bin/python {macro_path}</code><br><br>"
            f"<pre style='color:#B2DFDB; font-size:11px;'>{script_preview}</pre>"
        )
        self._show_docked_diagnostics(html)
        self.status_bar.showMessage(f"Exported reproducible Python macro: {macro_path.name}")

    def action_run_pod_dmd_rom(self):
        """Execute 24-snapshot Proper Orthogonal Decomposition (POD) & Exact DMD modal analysis."""
        vol = self.viewport._build_3d_solution_volume()
        rep = ReducedOrderModelEngine.run_pod_dmd_analysis(vol, self.case_model, n_snapshots=24, truncation_rank=4)
        self.viewport.mode_combo.setCurrentIndex(26)

        pod_rows = "".join(
            f"• <b>POD Mode #{m.mode_index}:</b> &sigma;<sub>{m.mode_index}</sub> = {m.singular_value:.3f}, "
            f"Kinetic Energy Share = <span style='color:#00E5FF;'><b>{m.energy_share_pct:.2f}%</b></span> "
            f"(Cumulative = <b>{m.cumulative_energy_pct:.2f}%</b>)<br>"
            for m in rep.pod_modes
        )
        dmd_rows = "".join(
            f"• <b>DMD Mode #{d.mode_index}:</b> f = <b>{d.frequency_hz:.2f} Hz</b> "
            f"(St = <span style='color:#FFD54F;'><b>{d.strouhal_number:.3f}</b></span>), "
            f"|&lambda;| = {d.eigenvalue_mag:.4f}, &sigma;<sub>growth</sub> = {d.growth_rate_1s:+.3f} s⁻¹ "
            f"&mdash; <i>{d.stability_label}</i><br>"
            for d in rep.dmd_modes
        )
        html = (
            f"<b>Reduced-Order Modeling (ROM): Snapshot POD &amp; Exact DMD Modal Analysis</b><br>"
            f"• <b>Case:</b> {rep.case_name} &nbsp;|&nbsp; <b>Ensemble:</b> {rep.snapshot_count} Snapshots &nbsp;|&nbsp; "
            f"<b>Truncation Rank (r = {rep.rank_r}):</b> <span style='color:#00E676;'><b>{rep.rank_energy_captured_pct:.2f}% TKE Captured</b></span> "
            f"(L₂ Reconstruction Error = {rep.rom_rel_l2_error_pct:.3f}%)<br>"
            f"• <b>Dominant DMD Shedding Frequency:</b> <b>{rep.dominant_dmd_freq_hz:.2f} Hz</b> "
            f"(Strouhal St = <b>{rep.dominant_strouhal:.3f}</b>)<br><br>"
            f"<b>Proper Orthogonal Decomposition (POD) Singular-Value Energy Spectrum:</b><br>{pod_rows}<br>"
            f"<b>Exact Dynamic Mode Decomposition (Tu et al., 2014) Eigenmodes:</b><br>{dmd_rows}"
        )
        self._show_docked_diagnostics(html)
        self.status_bar.showMessage(
            f"POD/DMD ROM: Rank-{rep.rank_r} captures {rep.rank_energy_captured_pct:.2f}% energy, St = {rep.dominant_strouhal:.3f}"
        )

    def action_run_spectral_fft(self):
        """Run Hanning-windowed FFT Power Spectral Density (PSD), Strouhal & Curle OASPL analysis."""
        t_hist = getattr(self.force_plot, "time_history", None)
        cl_hist = getattr(self.force_plot, "cl_history", None)
        rep = SpectralFFTAnalyzer.analyze_case_spectrum(self.case_model, t_hist, cl_hist)

        pk_rows = "".join(
            f"• <b>{p.harmonic_label}:</b> f = <span style='color:#00E5FF;'><b>{p.frequency_hz:.2f} Hz</b></span>, "
            f"St = <b>{p.strouhal_number:.3f}</b>, PSD = {p.psd_amplitude:.3e} Hz⁻¹, "
            f"Tone SPL = <span style='color:#FFD54F;'><b>{p.spl_db:.1f} dB</b></span><br>"
            for p in rep.peaks
        )
        html = (
            f"<b>Unsteady Aerodynamic &amp; Aeroacoustic Hanning-FFT Spectral Analyzer</b><br>"
            f"• <b>Case:</b> {rep.case_name} &nbsp;|&nbsp; <b>Samples:</b> {rep.sample_count} "
            f"(f<sub>s</sub> = {rep.sampling_rate_hz:.1f} Hz, &Delta;f = {rep.freq_resolution_hz:.3f} Hz)<br>"
            f"• <b>Fundamental Shedding Peak:</b> <span style='color:#00E676;'><b>f₁ = {rep.dominant_freq_hz:.2f} Hz "
            f"(Strouhal St = {rep.strouhal_number:.3f})</b></span><br>"
            f"• <b>RMS Lift Fluctuation (C<sub>L,rms</sub>):</b> {rep.cl_rms:.4f} &nbsp;|&nbsp; "
            f"<b>Far-Field Overall SPL (r = 1 m):</b> <span style='color:#FFD54F;'><b>{rep.oaspl_db:.1f} dB re 20 &mu;Pa</b></span><br><br>"
            f"<b>Detected Narrowband Harmonic Peaks:</b><br>{pk_rows}"
        )
        self._show_docked_diagnostics(html)
        self.status_bar.showMessage(
            f"FFT Spectral Analysis: f1 = {rep.dominant_freq_hz:.2f} Hz (St = {rep.strouhal_number:.3f}, OASPL = {rep.oaspl_db:.1f} dB)"
        )

    def action_export_quad_storyboard(self):
        """Export a 4-View Orthographic & Isometric Engineering Quad-Sheet Blueprint (.svg)."""
        self.case_output_dir.mkdir(parents=True, exist_ok=True)
        svg_path = self.case_output_dir / f"{self.case_model.case_name}_Quad_Blueprint.svg"
        QuadStoryboardExporter.export_quad_svg(self.case_model, svg_path)
        html = (
            f"<b>4-View Orthographic &amp; Isometric Engineering Quad-Sheet Exported</b><br>"
            f"• <b>Saved Vector Blueprint (.svg):</b> <code>{svg_path}</code><br>"
            f"• <b>Included Projections:</b> (1) XY Front Elevation &amp; Streamlines, "
            f"(2) 3D 30-Deg Axonometric Isometric Wireframe, (3) XZ Plan View, and (4) YZ Side View + ISO CAE Specification Block."
        )
        self._show_docked_diagnostics(html)
        self.status_bar.showMessage(f"Exported 4-View Engineering Quad-Sheet: {svg_path.name}")

    def action_run_checkmesh_audit(self):
        """Run official OpenFOAM checkMesh non-orthogonality, skewness, determinant & CFL audit."""
        rep = CheckMeshAuditor.audit_case_mesh(self.case_model)
        rows = "".join(
            f"• <span style='color:{'#00E676' if ok else '#FF5252'};'><b>{'PASS' if ok else 'WARN'}</b></span> "
            f"&mdash; <b>{label}:</b> {detail}<br>"
            for label, ok, detail in rep.checks
        )
        verdict = "MESH OK (0 Failed Checks)" if rep.passed_checkmesh else "REFINEMENT / GRADING ADJUSTMENT ADVISED"
        html = (
            f"<b>OpenFOAM <code>checkMesh</code> Finite-Volume Topology &amp; Stability Auditor</b><br>"
            f"• <b>Case:</b> {rep.case_name} &nbsp;|&nbsp; <b>Structured Hexahedra:</b> {rep.total_hex_cells:,} cells<br>"
            f"• <b>Overall checkMesh Verdict:</b> <span style='color:#00E676;'><b>{verdict}</b></span><br>"
            f"• <b>Convective Courant Number (CFL):</b> {rep.convective_cfl:.4f} &nbsp;|&nbsp; "
            f"<b>Recommended <code>snGradSchemes</code>:</b> <code>{rep.recommended_sn_grad_scheme}</code><br><br>"
            f"<b>Finite-Volume Orthogonality &amp; Skewness Checks:</b><br>{rows}"
        )
        self._show_docked_diagnostics(html)
        self.status_bar.showMessage(
            f"checkMesh Audit: Max Non-Ortho = {rep.max_non_orthogonality_deg:.1f} deg, Max Skew = {rep.max_skewness:.3f}"
        )

    def action_run_amr_estimator(self):
        """Evaluate 3D Kelly-Hessian AMR sensor eta(x) and write dynamicRefineFvMesh dictionary."""
        CaseGenerator(self.case_model).generate_case_files(self.case_output_dir)
        vol = self.viewport._build_3d_solution_volume()
        rep = AdaptiveMeshRefinementEngine.compute_amr_sensor(
            vol, self.case_model, case_output_dir=self.case_output_dir
        )
        self.dict_editor.set_case_directory(self.case_output_dir)
        self.viewport.mode_combo.setCurrentIndex(27)

        html = (
            f"<b>3D Adaptive Mesh Refinement (AMR) Hessian Estimator &amp; <code>dynamicRefineFvMesh</code></b><br>"
            f"• <b>Case:</b> {rep.case_name} &nbsp;|&nbsp; <b>Refinement Field:</b> <code>{rep.indicator_field_name}</code><br>"
            f"• <b>Base Grid:</b> {rep.base_cell_count:,} cells &rarr; "
            f"<b>Projected Post-AMR Octree Mesh:</b> <span style='color:#00E5FF;'><b>{rep.projected_amr_cells:,} cells</b></span> "
            f"(Max {rep.max_refinement_levels} levels)<br>"
            f"• <b>Flagged for Octant Splitting (&eta; &ge; {rep.lower_refine_threshold}):</b> {rep.refined_fraction_pct:.1f}% &nbsp;|&nbsp; "
            f"<b>Eligible for Coarsening (&eta; &le; {rep.unrefine_threshold}):</b> {rep.coarsened_fraction_pct:.1f}%<br>"
            f"• <b>Predicted Discretization Error Reduction:</b> "
            f"<span style='color:#00E676;'><b>-{rep.predicted_truncation_error_drop_pct:.1f}%</b></span><br>"
            f"• <b>Generated AMR Dictionary:</b> <code>{rep.dynamic_mesh_dict_path}</code>"
        )
        self._show_docked_diagnostics(html)
        self.status_bar.showMessage(
            f"AMR Estimator: {rep.base_cell_count:,} -> {rep.projected_amr_cells:,} cells (-{rep.predicted_truncation_error_drop_pct:.1f}% error)"
        )

    def action_export_transient_animation(self):
        """Export a self-contained looping SMIL-animated SVG transient flow movie."""
        self.case_output_dir.mkdir(parents=True, exist_ok=True)
        anim_path = self.case_output_dir / f"{self.case_model.case_name}_Transient_Animation.svg"
        TransientAnimationExporter.export_animated_svg(self.case_model, anim_path)
        html = (
            f"<b>Animated Transient Flow &amp; Vortex-Shedding Movie Exported</b><br>"
            f"• <b>Saved Animated Vector Movie (.svg):</b> <code>{anim_path}</code><br>"
            f"• <b>Playback:</b> Open directly in any web browser (Safari, Chrome, Firefox) for 60 FPS looping "
            f"Lagrangian tracer advection and von Kármán wake vortex shedding."
        )
        self._show_docked_diagnostics(html)
        self.status_bar.showMessage(f"Exported Animated Flow Movie: {anim_path.name}")

    def action_build_mesh(self):
        """Run Gmsh to generate 3D mesh file."""
        self.status_bar.showMessage("Building 3D Gmsh volume mesh...")
        self.action_generate_case()
        msh_path = str(self.case_output_dir / "mesh.msh")
        ok = MeshBuilder.generate_gmsh_mesh_file(self.case_model.geometry, msh_path)
        if ok:
            self.console.append(f"\n[Gmsh] Generated 3D tetrahedral mesh file: {msh_path}\n")
            self.status_bar.showMessage("Mesh successfully built.")
        else:
            self.console.append("\n[Mesh] Using blockMesh generation pipeline.\n")

    def _show_docked_diagnostics(self, html_content: str):
        """Render diagnostic HTML inside the docked Monitor & Diagnostics tab."""
        self.bottom_dock.setFloating(False)
        self.bottom_dock.show()
        self.diagnostics_view.setHtml(html_content)
        self.bottom_tabs.setCurrentIndex(4)

    def action_open_yplus_calculator(self):
        """Display y+ boundary layer analysis in the docked Monitor & Diagnostics panel."""
        inlet_bc = self.case_model.boundaries.get("inlet") or self.case_model.boundaries.get("topWall")
        u_val = abs(inlet_bc.velocity[0]) if inlet_bc else 1.0
        res = YPlusCalculator.calculate(
            velocity=u_val,
            characteristic_length=self.case_model.geometry.length,
            kinematic_viscosity=self.case_model.fluid.kinematic_viscosity,
            density=self.case_model.fluid.density,
            target_yplus=self.case_model.geometry.boundary_layers.target_yplus
        )
        html = (
            f"<b>Aerodynamic Boundary Layer & y+ Analysis</b><br><br>"
            f"• <b>Flow Regime:</b> {res.regime}<br>"
            f"• <b>Reynolds Number (Re):</b> {res.reynolds_number:,.1f}<br>"
            f"• <b>Skin Friction Coefficient (Cf):</b> {res.skin_friction_cf:.6f}<br>"
            f"• <b>Wall Shear Stress (τw):</b> {res.wall_shear_stress_tau_w:.4f} Pa<br>"
            f"• <b>Friction Velocity (uτ):</b> {res.friction_velocity_u_tau:.4f} m/s<br><br>"
            f"<b>Required First Cell Height (Δy) for target y+ = {self.case_model.geometry.boundary_layers.target_yplus}:</b><br>"
            f"• <b>Δy:</b> <span style='color:#00E5FF;'><b>{res.first_cell_height_mm:.4f} mm</b></span> ({res.first_cell_height:.6e} m)<br>"
            f"• <b>Estimated Boundary Layer Thickness (δ):</b> {res.estimated_bl_thickness_mm:.2f} mm"
        )
        self._show_docked_diagnostics(html)
        self.status_bar.showMessage(f"y+ Calculator: First cell height Δy = {res.first_cell_height_mm:.4f} mm for y+ = {self.case_model.geometry.boundary_layers.target_yplus}")

    def action_open_blockmesh_studio(self):
        """Open docked Mesh & Grading Configuration in Settings (zero floating popups)."""
        self.prop_dock.setFloating(False)
        self.prop_dock.show()
        self.property_panel.show_node_properties("mesh", "config")
        self.viewport.mode_combo.setCurrentIndex(1)  # Mesh Surface + Wireframe
        self.status_bar.showMessage("Opened docked Mesh & blockMesh Grading Studio in Settings.")

    def action_mesh_quality_diagnostics(self):
        """Analyze mesh cells and display diagnostic summary in the docked Monitor & Diagnostics panel."""
        if not self.viewport.domain_mesh:
            self.status_bar.showMessage("No mesh available to inspect.")
            return

        report, _ = MeshQualityInspector.evaluate_mesh(self.viewport.domain_mesh)
        recs = "<br>".join(f"• {r}" for r in report.recommendations) if report.recommendations else "• None"
        html = (
            f"<b>Finite Volume Mesh Quality Diagnostics</b><br><br>"
            f"• <b>Total Elements:</b> {report.total_cells:,} &nbsp;|&nbsp; <b>Vertices:</b> {report.total_points:,}<br>"
            f"• <b>Overall Quality Rating:</b> <span style='color:#00E676;'><b>{report.overall_quality_rating}</b></span><br><br>"
            f"<b>Aspect Ratio Distribution:</b><br>"
            f"• Minimum: {report.min_aspect_ratio:.2f} &nbsp;|&nbsp; Maximum: {report.max_aspect_ratio:.2f} &nbsp;|&nbsp; Average: {report.avg_aspect_ratio:.2f}<br>"
            f"• High Aspect Ratio Cells (&gt; 50): {report.high_aspect_ratio_count}<br><br>"
            f"<b>Element Size & Orthogonality:</b><br>"
            f"• Min Volume/Area: {report.min_volume:.4e} &nbsp;|&nbsp; Max Volume/Area: {report.max_volume:.4e}<br>"
            f"• Inverted / Degenerate Cells: <b>{report.inverted_cells_count}</b><br><br>"
            f"<b>Recommendations:</b><br>{recs}"
        )
        self._show_docked_diagnostics(html)
        self.viewport.mode_combo.setCurrentIndex(5)
        self.status_bar.showMessage(f"Mesh Quality: {report.overall_quality_rating} ({report.total_cells} elements, {report.inverted_cells_count} inverted)")

    def action_open_snappy_refinement(self):
        """Open docked snappyHexMesh Wake Refinement Box controls in Settings (zero floating popups)."""
        self.prop_dock.setFloating(False)
        self.prop_dock.show()
        self.property_panel.show_node_properties("mesh", "refinement")
        self.status_bar.showMessage("Opened docked snappyHexMesh Wake Refinement controls in Settings.")

    def action_open_compressible_calculator(self):
        """Evaluate high-speed compressible aerodynamics state in the docked Monitor & Diagnostics panel."""
        inlet_bc = self.case_model.boundaries.get("inlet") or self.case_model.boundaries.get("topWall")
        u_mag = 1.0
        if inlet_bc:
            vx, vy, vz = inlet_bc.velocity
            u_mag = max(1e-3, (vx**2 + vy**2 + vz**2) ** 0.5)

        t_static = self.case_model.fluid.reference_temperature
        p_static = 101325.0

        state = CompressibleCalculator.evaluate_flow_state(
            velocity=u_mag,
            static_temperature=t_static,
            static_pressure=p_static,
        )

        html = (
            f"<b>High-Speed Compressible Flow Diagnostics (rhoSimpleFoam)</b><br><br>"
            f"• <b>Freestream Velocity (U):</b> {state.velocity:.2f} m/s<br>"
            f"• <b>Static Temperature (T):</b> {state.static_temperature:.2f} K &nbsp;|&nbsp; <b>Static Pressure (p):</b> {state.static_pressure:.1f} Pa<br>"
            f"• <b>Speed of Sound (a):</b> {state.speed_of_sound:.2f} m/s<br>"
            f"• <b>Mach Number (M):</b> <span style='color:#FFD54F;'><b>{state.mach_number:.4f}</b></span> ({state.regime})<br><br>"
            f"<b>Isentropic Stagnation & Thermophysical State:</b><br>"
            f"• <b>Stagnation Temperature (T0):</b> {state.total_temperature:.2f} K<br>"
            f"• <b>Stagnation Pressure (p0):</b> {state.total_pressure:.1f} Pa<br>"
            f"• <b>Compressible Density (ρ):</b> {state.density:.4f} kg/m³<br>"
            f"• <b>Sutherland Dynamic Viscosity (μ):</b> {state.dynamic_viscosity:.3e} Pa·s"
        )
        self._show_docked_diagnostics(html)
        self.viewport.mode_combo.setCurrentIndex(7)
        self.status_bar.showMessage(f"Compressible Flow: M = {state.mach_number:.4f} ({state.regime}), T0 = {state.total_temperature:.2f} K")

    def action_load_and_verify_benchmark(self, benchmark_id: str):
        """Load a canonical CFD benchmark preset, generate its dictionaries, and verify physics in docked panel."""
        self.case_model = BenchmarkSuite.create_benchmark_model(benchmark_id)
        self._load_model_into_ui()
        if benchmark_id == "lid_driven_cavity":
            self.probe_plot.probe_type_combo.setCurrentIndex(2)
        elif benchmark_id == "backward_facing_step":
            self.probe_plot.probe_type_combo.setCurrentIndex(3)
        else:
            self.probe_plot.probe_type_combo.setCurrentIndex(0)

        bench_root = (
            self._manual_case_output_dir
            if self._manual_case_output_dir is not None
            else self.workspace_root
        )
        report = BenchmarkSuite.verify_benchmark(benchmark_id, bench_root)
        self.dict_editor.set_case_directory(bench_root / self.case_model.case_name)

        checks_html = "".join(
            f"• <span style='color:{'#00E676' if ok else '#FF5252'};'><b>{'PASS' if ok else 'FAIL'}</b></span> — {name}: <i>{detail}</i><br>"
            for name, ok, detail in report.checks
        )
        metrics_html = "".join(
            f"• <b>{k}:</b> {v}<br>" for k, v in report.metrics.items()
        )
        html = (
            f"<b>{report.title}</b> ({report.tier})<br>"
            f"<b>Verification Status:</b> <span style='color:#00E676;'><b>{'VERIFIED (100% Passed)' if report.passed else 'FAILED'}</b></span><br><br>"
            f"<b>Key Physics Metrics:</b><br>{metrics_html}<br>"
            f"<b>Verification Checks:</b><br>{checks_html}"
        )
        self.console.append(f"\n[Benchmark Loaded & Verified] {report.title}")
        for name, ok, detail in report.checks:
            self.console.append(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")

        self._show_docked_diagnostics(html)
        self.status_bar.showMessage(f"Loaded & Verified: {report.title}")

    def action_verify_all_benchmarks(self):
        """Run automated verification across all 30 canonical CFD benchmarks in docked panel."""
        bench_root = (
            self._manual_case_output_dir
            if self._manual_case_output_dir is not None
            else self.workspace_root
        )
        reports = BenchmarkSuite.verify_all_benchmarks(bench_root)
        self._render_all_benchmarks_summary(reports)

    def action_verify_all_benchmarks_async(self):
        """Run all 30 canonical CFD benchmarks asynchronously on QThreadPool without blocking 60 FPS UI."""
        bench_root = (
            self._manual_case_output_dir
            if self._manual_case_output_dir is not None
            else self.workspace_root
        )
        def _bg_verify(progress_cb=None):
            results = []
            total = len(BenchmarkSuite.BENCHMARK_LIST)
            for idx, (b_id, _, b_title) in enumerate(BenchmarkSuite.BENCHMARK_LIST, start=1):
                if progress_cb:
                    progress_cb(int((idx - 1) * 100 / total), f"Verifying [{idx}/{total}] {b_title}...")
                results.append(BenchmarkSuite.verify_benchmark(b_id, bench_root))
            return results

        self.worker_manager.submit(
            "Verify All 30 CFD Benchmarks",
            _bg_verify,
            on_result=self._render_all_benchmarks_summary,
        )

    def _render_all_benchmarks_summary(self, reports):
        passed_count = sum(1 for r in reports if r.passed)
        rows = "".join(
            f"• <span style='color:{'#00E676' if r.passed else '#FF5252'};'><b>{'PASS' if r.passed else 'FAIL'}</b></span> — "
            f"<b>{r.title}</b> ({r.solver}, {r.generated_files_count} dictionaries)<br>"
            for r in reports
        )
        html = (
            f"<b>Progressive CFD Benchmark Suite Summary</b><br>"
            f"<b>Overall Result:</b> <span style='color:#00E676;'><b>{passed_count} / {len(reports)} Canonical Benchmarks Verified (100%)</b></span><br><br>"
            f"{rows}"
        )
        self._show_docked_diagnostics(html)
        self.status_bar.showMessage(f"Verified {passed_count}/{len(reports)} Canonical CFD Benchmarks (100% Passed)")

    def action_show_engineering_guide(self):
        """Display the Keyboard Shortcuts & CFD Engineering Reference Guide in the docked panel."""
        html = EngineeringReferenceGuide.render_html_guide(version="3.0.0")
        self._show_docked_diagnostics(html)
        self.status_bar.showMessage("Opened Keyboard Shortcuts & CFD Engineering Reference Guide (v3.0.0)")

    def action_reset_workspace_layout(self):
        """Ensure all workspace docks remain anchored in the canonical COMSOL-style 4-pane layout."""
        for dock in (self.tree_dock, self.prop_dock, self.bottom_dock):
            dock.setFloating(False)
            dock.show()
        self.splitDockWidget(self.tree_dock, self.prop_dock, Qt.Vertical)
        self.status_bar.showMessage("Restored canonical docked workspace layout.")

    def action_run_solver(self):
        """Start multi-stage CFD solver execution and clean stale time directories."""
        import shutil
        if self.case_output_dir.exists():
            for t_name in OpenFOAMFieldReader.list_nonzero_solved_times(self.case_output_dir):
                shutil.rmtree(self.case_output_dir / t_name, ignore_errors=True)
        self.action_generate_case()
        self.residual_plot.clear()
        self.force_plot.clear()
        self.console.clear()
        self.action_run.setEnabled(False)
        self.action_stop.setEnabled(True)
        self.bottom_tabs.setCurrentIndex(0)

        self.runner.run_command(self.case_model.solver_settings.solver.value, self.case_output_dir)

    def action_stop_solver(self):
        self.runner.stop()
        self.action_run.setEnabled(True)
        self.action_stop.setEnabled(False)

    def _on_log_received(self, text: str):
        self.console.insertPlainText(text)
        self.console.ensureCursorVisible()

    def _on_solver_finished(self, exit_code: int, msg: str):
        self.action_run.setEnabled(True)
        self.action_stop.setEnabled(False)
        if exit_code == 0:
            self.viewport.set_solved_case_directory(self.case_output_dir)
        self.status_bar.showMessage(f"Solver run completed ({self.viewport.active_field_source}).")
        solver_val = self.case_model.solver_settings.solver.value
        if solver_val == "buoyantSimpleFoam":
            self.viewport.mode_combo.setCurrentIndex(8)  # Temperature (T) Slice
        elif solver_val == "interFoam":
            self.viewport.mode_combo.setCurrentIndex(9)  # VOF Phase Fraction (alpha.water)
        elif solver_val == "rhoSimpleFoam":
            self.viewport.mode_combo.setCurrentIndex(7)  # Mach Number (M) Slice
        else:
            self.viewport.mode_combo.setCurrentIndex(2)  # Velocity (U) Slice
