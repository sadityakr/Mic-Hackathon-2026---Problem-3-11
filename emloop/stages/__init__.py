"""Stage registry: pipeline.yaml names a stage by module (``stage: reset`` -> ``emloop.stages.reset``).

A stage module exposes ``STAGE_CLASS`` (a class with ``name``, ``requires``, ``provides``, ``run(ctx)``). Workstreams
add a module and list it in ``emloop/configs/pipeline.yaml``; nothing here needs editing. A module that is missing
or fails to import resolves to ``SkipStage`` with the reason, so a pipeline always builds."""
from __future__ import annotations

import importlib

from .skip import SkipStage


def resolve(module: str, name: str):
    """-> (stage instance, None) or (SkipStage, reason)."""
    if module in (None, "", "skip"):
        return SkipStage(name, "placeholder"), None
    try:
        mod = importlib.import_module("emloop.stages.%s" % module)
        cls = getattr(mod, "STAGE_CLASS")
        st = cls()
        st.name = name
        return st, None
    except Exception as ex:                                   # unknown / broken stage: never break the pipeline
        reason = "stage module %r unavailable: %r" % (module, ex)
        return SkipStage(name, reason), reason
