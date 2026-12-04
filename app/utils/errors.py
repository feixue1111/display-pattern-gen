"""Readable, actionable error types.

Every failure surfaced to the user carries a *suggestion* telling them what
to do about it.  Nothing in the UI ever shows a bare traceback.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ValidationIssue:
    """A single problem found while validating user input or a project file."""

    field: str
    message: str
    suggestion: str = ""
    severity: str = "error"  # "error" | "warning"

    def __str__(self) -> str:
        text = f"{self.field}: {self.message}"
        if self.suggestion:
            text += f"  →  {self.suggestion}"
        return text


class AppError(Exception):
    """Base class for all errors this application raises deliberately."""

    suggestion: str = ""

    def __init__(self, message: str, suggestion: str = "") -> None:
        super().__init__(message)
        self.message = message
        if suggestion:
            self.suggestion = suggestion

    def user_text(self) -> str:
        if self.suggestion:
            return f"{self.message}\n\n建议操作：{self.suggestion}"
        return self.message


class ConfigError(AppError):
    """The project configuration is invalid."""


class PatternError(AppError):
    """A pattern generator could not produce an image."""


class ArrangementError(AppError):
    """The sub-pixel arrangement description is invalid."""


class ExportError(AppError):
    """Writing an output file failed."""


class ResourceLimitError(AppError):
    """The requested image would exceed the memory guard rail."""

    suggestion = "降低分辨率、减少超采样倍率，或改为关闭子像素渲染。"


class PipelineCancelled(AppError):
    """The user cancelled a long-running operation."""

    def __init__(self) -> None:
        super().__init__("操作已取消。")


@dataclass
class ValidationReport:
    """Aggregated validation results."""

    issues: list[ValidationIssue] = field(default_factory=list)

    @property
    def errors(self) -> list[ValidationIssue]:
        return [i for i in self.issues if i.severity == "error"]

    @property
    def warnings(self) -> list[ValidationIssue]:
        return [i for i in self.issues if i.severity == "warning"]

    @property
    def ok(self) -> bool:
        return not self.errors

    def add(self, issue: ValidationIssue) -> None:
        self.issues.append(issue)

    def error(self, field_name: str, message: str, suggestion: str = "") -> None:
        self.add(ValidationIssue(field_name, message, suggestion, "error"))

    def warn(self, field_name: str, message: str, suggestion: str = "") -> None:
        self.add(ValidationIssue(field_name, message, suggestion, "warning"))

    def to_text(self) -> str:
        if not self.issues:
            return "无问题。"
        return "\n".join(str(i) for i in self.issues)
