"""AST-Sandboxed ParaView+ Custom Field Expression Calculator for OpenFOAM Studio.

Evaluates user-supplied algebraic CFD field formulas (e.g., `0.5*rho*U**2 + p`,
`(p - 101325) / (0.5*rho*U_inf**2)`, `sqrt(U**2 + 2*Q*0.01)`, `T - 300`) directly
over 3D PyVista volumetric grids using a strict Python `ast` node whitelist —
never invoking raw `eval()`.
"""

import ast
import math
from dataclasses import dataclass
from typing import Dict
import numpy as np
import pyvista as pv

from openfoam_studio.models.case_model import CaseModel
from openfoam_studio.core.post_processor import PostProcessingEngine


@dataclass
class CustomFieldEvaluation:
    """Summary statistics produced by evaluating a custom mathematical expression on a 3D grid."""
    expression: str
    array_name: str
    min_value: float
    mean_value: float
    max_value: float
    l2_norm: float
    n_points: int


class FieldExpressionCalculator:
    """Safe vectorized AST expression evaluator over 3D CFD solution fields."""

    PRESET_EXPRESSIONS: Dict[str, str] = {
        "Dynamic Pressure q [Pa]": "0.5 * rho * U**2",
        "Bernoulli Head H [m]": "(p / (rho * 9.81)) + (U**2 / (2 * 9.81))",
        "Thermal Superheat dT [K]": "T - 300.0",
        "Normalized Enstrophy": "0.5 * Vorticity**2 / (U_inf**2 + 1e-6)",
        "Skin Friction Coefficient Cf": "tau_w / (0.5 * rho * U_inf**2 + 1e-6)",
    }

    _ALLOWED_FUNCS = {
        "sqrt": lambda a: np.sqrt(np.maximum(a, 0.0)),
        "abs": np.abs,
        "sin": np.sin,
        "cos": np.cos,
        "tan": np.tan,
        "exp": lambda a: np.exp(np.clip(a, -60.0, 60.0)),
        "log": lambda a: np.log(np.maximum(a, 1e-12)),
        "log10": lambda a: np.log10(np.maximum(a, 1e-12)),
        "minimum": np.minimum,
        "maximum": np.maximum,
        "clip": np.clip,
    }

    @classmethod
    def build_symbol_context(cls, grid: pv.DataSet, model: CaseModel) -> Dict[str, np.ndarray | float]:
        """Construct the dictionary of vectorized 3D field arrays and fluid constants."""
        PostProcessingEngine.enrich_volume_with_derived_fields(grid, model)
        pts = np.asarray(grid.points)
        n = grid.n_points
        inlet_bc = model.boundaries.get("inlet") or model.boundaries.get("topWall")
        u_inf = max(abs(inlet_bc.velocity[0]) if inlet_bc else 1.0, 0.1)

        def _arr(name: str, fallback: float = 0.0) -> np.ndarray:
            if name in grid.point_data:
                return np.asarray(grid.point_data[name], dtype=float)
            return np.full(n, fallback, dtype=float)

        vel_vec = np.asarray(grid.point_data["VelocityVec"], dtype=float) if "VelocityVec" in grid.point_data else np.zeros((n, 3))

        return {
            "x": pts[:, 0],
            "y": pts[:, 1],
            "z": pts[:, 2],
            "U": _arr("Velocity [m/s]"),
            "Ux": vel_vec[:, 0],
            "Uy": vel_vec[:, 1],
            "Uz": vel_vec[:, 2],
            "p": _arr("Pressure [Pa]"),
            "p0": _arr("Total Pressure p0 [Pa]"),
            "Cp": _arr("Pressure Coefficient Cp [-]"),
            "T": _arr("Temperature [K]", model.fluid.reference_temperature),
            "Mach": _arr("Mach Number [-]"),
            "Vorticity": _arr("Vorticity [1/s]"),
            "Q": _arr("Q-Criterion [1/s^2]"),
            "tau_w": _arr("Wall Shear Stress tau_w [Pa]"),
            "nut_ratio": _arr("Eddy Viscosity Ratio nut/nu [-]"),
            "alpha": _arr("alpha.water [-]"),
            "rho": float(model.fluid.density),
            "nu": float(model.fluid.kinematic_viscosity),
            "U_inf": float(u_inf),
            "pi": math.pi,
            "e": math.e,
        }

    @classmethod
    def _eval_ast_node(cls, node: ast.AST, ctx: Dict[str, np.ndarray | float]) -> np.ndarray | float:
        if isinstance(node, ast.Expression):
            return cls._eval_ast_node(node.body, ctx)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
                return float(node.value)
            raise ValueError(f"Unsupported literal constant: {node.value!r}")
        if isinstance(node, ast.Name):
            if node.id in ctx:
                return ctx[node.id]
            raise ValueError(
                f"Unknown symbol '{node.id}'. Allowed fields: U, Ux, Uy, Uz, p, p0, Cp, T, Mach, "
                f"Vorticity, Q, tau_w, nut_ratio, alpha, x, y, z, rho, nu, U_inf."
            )
        if isinstance(node, ast.UnaryOp):
            operand = cls._eval_ast_node(node.operand, ctx)
            if isinstance(node.op, ast.UAdd):
                return +operand
            if isinstance(node.op, ast.USub):
                return -operand
            raise ValueError(f"Unsupported unary operator: {type(node.op).__name__}")
        if isinstance(node, ast.BinOp):
            left = cls._eval_ast_node(node.left, ctx)
            right = cls._eval_ast_node(node.right, ctx)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                denom = np.where(np.abs(right) < 1e-15, 1e-15, right)
                return left / denom
            if isinstance(node.op, ast.Pow):
                return np.power(np.abs(left) if np.any(np.asarray(right) % 1 != 0) else left, np.clip(right, -8.0, 8.0))
            raise ValueError(f"Unsupported binary operator: {type(node.op).__name__}")
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in cls._ALLOWED_FUNCS:
                fn_name = getattr(node.func, "id", "<expr>")
                raise ValueError(f"Disallowed function '{fn_name}'. Allowed: {', '.join(cls._ALLOWED_FUNCS)}")
            if node.keywords:
                raise ValueError("Keyword arguments are not permitted in field expressions.")
            args = [cls._eval_ast_node(a, ctx) for a in node.args]
            return cls._ALLOWED_FUNCS[node.func.id](*args)
        raise ValueError(f"Disallowed syntax element: {type(node).__name__}")

    @classmethod
    def evaluate_on_grid(
        cls,
        grid: pv.DataSet,
        model: CaseModel,
        expression: str,
        output_array_name: str = "Custom Expression",
    ) -> CustomFieldEvaluation:
        """Safely evaluate `expression` over `grid` and store the resulting point array."""
        cleaned = expression.strip().replace("^", "**")
        if not cleaned:
            raise ValueError("Expression cannot be empty.")
        if len(cleaned) > 256:
            raise ValueError("Expression exceeds maximum length of 256 characters.")

        try:
            tree = ast.parse(cleaned, mode="eval")
        except SyntaxError as exc:
            raise ValueError(f"Invalid mathematical expression syntax: {exc.msg}") from exc

        ctx = cls.build_symbol_context(grid, model)
        raw = cls._eval_ast_node(tree, ctx)
        arr = np.broadcast_to(np.asarray(raw, dtype=float), (grid.n_points,)).copy()
        arr = np.nan_to_num(arr, nan=0.0, posinf=1e12, neginf=-1e12)
        grid.point_data[output_array_name] = arr

        return CustomFieldEvaluation(
            expression=cleaned,
            array_name=output_array_name,
            min_value=float(np.min(arr)),
            mean_value=float(np.mean(arr)),
            max_value=float(np.max(arr)),
            l2_norm=float(np.sqrt(np.mean(arr ** 2))),
            n_points=int(grid.n_points),
        )
