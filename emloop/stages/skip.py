"""Placeholder stage: does nothing and reports ``skipped``."""
from __future__ import annotations

from emloop.core.interfaces import StageContext, StageResult


class SkipStage:
    requires: frozenset = frozenset()
    provides: frozenset = frozenset()

    def __init__(self, name: str = "skip", reason: str = "placeholder"):
        self.name, self.reason = name, reason

    def run(self, ctx: StageContext) -> StageResult:
        return StageResult("skipped", ctx.belief, note=self.reason)


STAGE_CLASS = SkipStage
