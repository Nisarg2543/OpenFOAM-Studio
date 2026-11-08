"""OpenFOAM log parser for real-time residual extraction and convergence monitoring."""

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass
class ResidualPoint:
    time: float
    residuals: Dict[str, float] = field(default_factory=dict)


@dataclass
class ForcePoint:
    time: float
    cd: float = 0.0  # Drag coefficient
    cl: float = 0.0  # Lift coefficient
    cm: float = 0.0  # Moment / Pitch coefficient


class OpenFOAMLogParser:
    """Parses OpenFOAM solver log output in real-time."""

    # Regex patterns for standard OpenFOAM solvers (simpleFoam, pimpleFoam, buoyantSimpleFoam)
    TIME_PATTERN = re.compile(r"^\s*Time\s*=\s*([0-9\.\-eE\+]+)")
    SOLVING_PATTERN = re.compile(
        r"Solving for (Ux|Uy|Uz|p|p_rgh|k|omega|epsilon|nuTilda|T|h|e|alpha\.water),\s*Initial residual\s*=\s*([0-9\.\-eE\+]+)"
    )
    CONVERGED_PATTERN = re.compile(r"convergence criteria met", re.IGNORECASE)
    EXEC_TIME_PATTERN = re.compile(r"ExecutionTime\s*=\s*([0-9\.]+) s")

    # Force and moment coefficients regex patterns
    CD_PATTERN = re.compile(r"\bCd\s*=\s*([0-9\.\-eE\+]+)")
    CL_PATTERN = re.compile(r"\bCl\s*=\s*([0-9\.\-eE\+]+)")
    CM_PATTERN = re.compile(r"\bCm\s*=\s*([0-9\.\-eE\+]+)")

    def __init__(self):
        self.current_time: float = 0.0
        self.history: List[ResidualPoint] = []
        self.force_history: List[ForcePoint] = []
        self.current_point: Optional[ResidualPoint] = None
        self.current_force: Optional[ForcePoint] = None
        self.is_converged: bool = False

    def parse_line(self, line: str) -> Tuple[Optional[ResidualPoint], Optional[ForcePoint]]:
        """Process a single stdout line. Returns completed (ResidualPoint, ForcePoint) if available."""
        line_clean = line.strip()
        completed_res = None
        completed_force = None

        # Check for Time = X
        time_match = self.TIME_PATTERN.match(line_clean)
        if time_match:
            try:
                new_time = float(time_match.group(1))
                if self.current_point and self.current_point.residuals:
                    self.history.append(self.current_point)
                    completed_res = self.current_point

                if self.current_force and (self.current_force.cd != 0.0 or self.current_force.cl != 0.0):
                    self.force_history.append(self.current_force)
                    completed_force = self.current_force

                self.current_time = new_time
                self.current_point = ResidualPoint(time=new_time)
                self.current_force = ForcePoint(time=new_time)
            except ValueError:
                pass

        # Check for Solving for <field>, Initial residual = <val>
        solve_match = self.SOLVING_PATTERN.search(line_clean)
        if solve_match:
            field_name = solve_match.group(1)
            try:
                res_val = float(solve_match.group(2))
                if self.current_point is None:
                    self.current_point = ResidualPoint(time=self.current_time)
                self.current_point.residuals[field_name] = res_val
            except ValueError:
                pass

        # Check for Force coefficients
        cd_match = self.CD_PATTERN.search(line_clean)
        cl_match = self.CL_PATTERN.search(line_clean)
        cm_match = self.CM_PATTERN.search(line_clean)

        if cd_match or cl_match or cm_match:
            if self.current_force is None:
                self.current_force = ForcePoint(time=self.current_time)
            if cd_match:
                self.current_force.cd = float(cd_match.group(1))
            if cl_match:
                self.current_force.cl = float(cl_match.group(1))
            if cm_match:
                self.current_force.cm = float(cm_match.group(1))

        if self.CONVERGED_PATTERN.search(line_clean):
            self.is_converged = True

        return completed_res, completed_force
