"""OpenFOAM Dictionary Syntax Validator.

Validates OpenFOAM ASCII dictionary syntax (FoamFile header, balanced braces,
parentheses, brackets, dimension sets, and statement termination) before solver execution.
"""

from dataclasses import dataclass, field
from typing import List
import re


@dataclass
class ValidationIssue:
    """Single syntax error or warning in an OpenFOAM dictionary."""
    line: int
    severity: str  # "ERROR" or "WARNING"
    message: str


@dataclass
class DictValidationResult:
    """Summary of OpenFOAM dictionary validation."""
    filename: str
    is_valid: bool
    issues: List[ValidationIssue] = field(default_factory=list)

    @property
    def error_count(self) -> int:
        return sum(1 for i in self.issues if i.severity == "ERROR")

    @property
    def warning_count(self) -> int:
        return sum(1 for i in self.issues if i.severity == "WARNING")


class OpenFOAMDictValidator:
    """Static syntax checker for OpenFOAM 0/, constant/, and system/ dictionaries."""

    @classmethod
    def validate_text(cls, content: str, filename: str = "dictionary") -> DictValidationResult:
        """Validate OpenFOAM dictionary text and return structured issues."""
        issues: List[ValidationIssue] = []

        if not content.strip():
            issues.append(ValidationIssue(1, "ERROR", "Dictionary file is empty."))
            return DictValidationResult(filename=filename, is_valid=False, issues=issues)

        if "FoamFile" not in content:
            issues.append(ValidationIssue(1, "WARNING", "Missing standard FoamFile header block."))

        # Strip C-style /* ... */ block comments while preserving line count
        def _replace_block_comment(match: re.Match) -> str:
            return "\n" * match.group(0).count("\n")

        cleaned = re.sub(r"/\*.*?\*/", _replace_block_comment, content, flags=re.DOTALL)

        stack: List[tuple[str, int]] = []
        pairs = {"}": "{", ")": "(", "]": "["}
        openers = set(pairs.values())

        lines = cleaned.splitlines()
        for line_no, raw_line in enumerate(lines, start=1):
            # Strip single-line // comments
            code = raw_line.split("//", 1)[0]
            in_str = False
            for ch in code:
                if ch == '"':
                    in_str = not in_str
                    continue
                if in_str:
                    continue
                if ch in openers:
                    stack.append((ch, line_no))
                elif ch in pairs:
                    if not stack or stack[-1][0] != pairs[ch]:
                        issues.append(
                            ValidationIssue(line_no, "ERROR", f"Unmatched closing '{ch}'.")
                        )
                    else:
                        stack.pop()

            stripped = code.strip()
            if not stripped:
                continue

            # Detect NaN or inf numerical literals
            if re.search(r"\b(nan|NaN|inf|-inf)\b", stripped):
                issues.append(
                    ValidationIssue(line_no, "ERROR", "Non-finite numerical value (NaN/inf) detected.")
                )

            # Check simple single-line scalar/keyword assignments missing trailing semicolon
            # (skip items inside parenthesized OpenFOAM lists like setFieldsDict fieldValues)
            in_paren_list = any(op == "(" for op, _ in stack)
            if (
                not in_paren_list
                and not stripped.startswith("#")
                and not stripped.endswith((";", "{", "}", "(", ")", ","))
                and len(stripped.split()) >= 2
                and not any(ch in stripped for ch in ("{", "}", "(", ")"))
            ):
                # Peek next non-empty code line: if it starts with '{' or '(', this is a sub-dict/list header
                next_non_empty = ""
                for nxt in lines[line_no:]:
                    nxt_c = nxt.split("//", 1)[0].strip()
                    if nxt_c:
                        next_non_empty = nxt_c
                        break
                if not next_non_empty.startswith(("{", "(")):
                    issues.append(
                        ValidationIssue(
                            line_no,
                            "WARNING",
                            f"Statement '{stripped[:40]}' may be missing a trailing semicolon ';'.",
                        )
                    )

        for opener, open_line in stack:
            issues.append(
                ValidationIssue(open_line, "ERROR", f"Unclosed '{opener}' opened on line {open_line}.")
            )

        is_valid = all(i.severity != "ERROR" for i in issues)
        return DictValidationResult(filename=filename, is_valid=is_valid, issues=issues)
