"""CheckResult and DoctorReport."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from torchmine import _console

Status = Literal["ok", "warn", "fail"]


@dataclass
class CheckResult:
    name: str
    status: Status
    message: str
    fix: str | None = None
    data: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.status != "fail"

    def print(self, verbose: bool = True) -> CheckResult:
        _console.status_line(self.status, self.name, self.message, self.fix, verbose=verbose)
        return self

    def to_dict(self) -> dict:
        from torchmine.utils.run_dir import to_jsonable

        return to_jsonable(asdict(self))


@dataclass
class DoctorReport:
    results: list[CheckResult] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return all(r.status != "fail" for r in self.results)

    @property
    def verdict(self) -> str:
        if any(r.status == "fail" for r in self.results):
            return "fail"
        if any(r.status == "warn" for r in self.results):
            return "warn"
        return "ok"

    def __getitem__(self, name: str) -> CheckResult:
        for r in self.results:
            if r.name == name:
                return r
        raise KeyError(name)

    def to_dict(self) -> dict:
        return {"verdict": self.verdict, "results": [r.to_dict() for r in self.results]}

    def __repr__(self) -> str:
        rows = [
            {
                "": _console.ICONS[r.status],
                "check": r.name,
                "message": r.message,
                "fix": r.fix or "",
            }
            for r in self.results
        ]
        verdict = {
            "ok": "All checks passed.",
            "warn": "Passed with warnings.",
            "fail": "Some checks failed.",
        }[self.verdict]
        return _console.table(rows, title="Doctor report") + f"\n\n{verdict}"
