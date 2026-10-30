"""OpenFOAM log parser for real-time residual extraction and convergence monitoring."""

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class ResidualPoint:
    time: float
    residuals: Dict[str, float] = field(default_factory=dict)


class OpenFOAMLogParser:
    """Parses OpenFOAM solver log output in real-time."""

    # Regex patterns for standard OpenFOAM solvers (simpleFoam, pimpleFoam, icoFoam)
    TIME_PATTERN = re.compile(r"^\s*Time\s*=\s*([0-9\.\-eE\+]+)")
    SOLVING_PATTERN = re.compile(
        r"Solving for (Ux|Uy|Uz|p|k|omega|epsilon|nuTilda),\s*Initial residual\s*=\s*([0-9\.\-eE\+]+)"
    )
    CONVERGED_PATTERN = re.compile(r"convergence criteria met", re.IGNORECASE)
    EXEC_TIME_PATTERN = re.compile(r"ExecutionTime\s*=\s*([0-9\.]+) s")

    def __init__(self):
        self.current_time: float = 0.0
        self.history: List[ResidualPoint] = []
        self.current_point: Optional[ResidualPoint] = None
        self.is_converged: bool = False

    def parse_line(self, line: str) -> Optional[ResidualPoint]:
        """Process a single stdout line. Returns ResidualPoint when a time step completes."""
        line_clean = line.strip()

        # Check for Time = X
        time_match = self.TIME_PATTERN.match(line_clean)
        if time_match:
            try:
                new_time = float(time_match.group(1))
                completed = self.current_point
                self.current_time = new_time
                self.current_point = ResidualPoint(time=new_time)
                if completed and completed.residuals:
                    self.history.append(completed)
                    return completed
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

        if self.CONVERGED_PATTERN.search(line_clean):
            self.is_converged = True

        return None
