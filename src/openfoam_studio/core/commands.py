"""Command Pattern & Undo/Redo Stack for OpenFOAM Studio."""

from abc import ABC, abstractmethod
from typing import List, Optional, Any
from copy import deepcopy
from openfoam_studio.models.case_model import CaseModel, BoundaryCondition, FluidProperties


class Command(ABC):
    """Abstract base class for all reversible user actions."""

    @abstractmethod
    def execute(self) -> None:
        """Apply the command modification."""
        pass

    @abstractmethod
    def undo(self) -> None:
        """Revert the modification."""
        pass

    @property
    @abstractmethod
    def description(self) -> str:
        """Human-readable action description."""
        pass


class CommandStack:
    """Manages the undo and redo history."""

    def __init__(self, max_history: int = 50):
        self.max_history = max_history
        self._undo_stack: List[Command] = []
        self._redo_stack: List[Command] = []

    def execute(self, cmd: Command) -> None:
        """Execute a new command and push it onto the undo stack."""
        cmd.execute()
        self._undo_stack.append(cmd)
        self._redo_stack.clear()
        if len(self._undo_stack) > self.max_history:
            self._undo_stack.pop(0)

    def undo(self) -> Optional[Command]:
        """Undo the most recent command."""
        if not self.can_undo:
            return None
        cmd = self._undo_stack.pop()
        cmd.undo()
        self._redo_stack.append(cmd)
        return cmd

    def redo(self) -> Optional[Command]:
        """Redo the most recently undone command."""
        if not self.can_redo:
            return None
        cmd = self._redo_stack.pop()
        cmd.execute()
        self._undo_stack.append(cmd)
        return cmd

    @property
    def can_undo(self) -> bool:
        return len(self._undo_stack) > 0

    @property
    def can_redo(self) -> bool:
        return len(self._redo_stack) > 0

    @property
    def undo_text(self) -> str:
        return self._undo_stack[-1].description if self.can_undo else ""

    @property
    def redo_text(self) -> str:
        return self._redo_stack[-1].description if self.can_redo else ""


class ModifyBoundaryCommand(Command):
    """Command to modify a boundary condition."""

    def __init__(self, model: CaseModel, patch_name: str, new_bc: BoundaryCondition):
        self.model = model
        self.patch_name = patch_name
        self.old_bc = deepcopy(model.boundaries.get(patch_name))
        self.new_bc = deepcopy(new_bc)

    def execute(self) -> None:
        self.model.boundaries[self.patch_name] = deepcopy(self.new_bc)

    def undo(self) -> None:
        if self.old_bc:
            self.model.boundaries[self.patch_name] = deepcopy(self.old_bc)
        else:
            self.model.boundaries.pop(self.patch_name, None)

    @property
    def description(self) -> str:
        return f"Edit Boundary '{self.patch_name}'"


class ModifyFluidCommand(Command):
    """Command to modify fluid properties."""

    def __init__(self, model: CaseModel, new_fluid: FluidProperties):
        self.model = model
        self.old_fluid = deepcopy(model.fluid)
        self.new_fluid = deepcopy(new_fluid)

    def execute(self) -> None:
        self.model.fluid = deepcopy(self.new_fluid)

    def undo(self) -> None:
        self.model.fluid = deepcopy(self.old_fluid)

    @property
    def description(self) -> str:
        return "Edit Fluid Properties"


class ModifyAttributeCommand(Command):
    """Generic reversible command for editing any attribute on a CaseModel sub-object."""

    def __init__(self, target_obj: Any, attr_name: str, new_value: Any, label: str = ""):
        self.target_obj = target_obj
        self.attr_name = attr_name
        self.old_value = deepcopy(getattr(target_obj, attr_name))
        self.new_value = deepcopy(new_value)
        self._label = label or f"Set {attr_name}"

    def execute(self) -> None:
        setattr(self.target_obj, self.attr_name, deepcopy(self.new_value))

    def undo(self) -> None:
        setattr(self.target_obj, self.attr_name, deepcopy(self.old_value))

    @property
    def description(self) -> str:
        return self._label
