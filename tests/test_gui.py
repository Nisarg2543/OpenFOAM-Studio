"""Smoke tests for OpenFOAM Studio GUI widgets."""

import os
import unittest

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


if __name__ == "__main__":
    unittest.main()
