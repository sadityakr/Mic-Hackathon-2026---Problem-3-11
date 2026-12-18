"""Import lint for emloop (ADR 0009 section 1, rule 3): vendor and ground-truth imports stay where they belong."""
from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PKG = ROOT / "emloop"
TRUTH_STRINGS = ("twin.mtruth", "twin.metrics", "twin.camlog")
CAMERA_CALLS = {"acquire_camera_image", "acquire_camera_image_advanced"}


def _is_vendor(name: str) -> bool:
    top = name.split(".")[0]
    return top.startswith("autoscript") or top == "tem_twin3"


def _matches(name: str, prefixes) -> bool:
    return any(name == p or name.startswith(p + ".") for p in prefixes)


def module_name(path: Path, root: Path = ROOT) -> str:
    parts = list(path.relative_to(root).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def imports_of(tree: ast.AST, modname: str, is_pkg: bool = False, toplevel_only: bool = False):
    """Yield (absolute imported name, lineno). Relative imports resolve against ``modname``."""
    nodes = tree.body if toplevel_only else ast.walk(tree)
    it = _walk_toplevel(tree) if toplevel_only else nodes
    for n in it:
        if isinstance(n, ast.Import):
            for a in n.names:
                yield a.name, n.lineno
        elif isinstance(n, ast.ImportFrom):
            base = n.module or ""
            if n.level:
                pkg = modname.split(".")
                if not is_pkg:
                    pkg = pkg[:-1]
                pkg = pkg[:len(pkg) - (n.level - 1)] if n.level > 1 else pkg
                base = ".".join(pkg + ([n.module] if n.module else []))
            yield base, n.lineno
            for a in n.names:                                    # `from emloop import instrument` imports a submodule
                yield (base + "." + a.name) if base else a.name, n.lineno


def _walk_toplevel(tree: ast.AST):
    """Nodes executed at import time: skip function bodies (class bodies and if/try blocks are kept)."""
    todo = list(getattr(tree, "body", []))
    while todo:
        n = todo.pop()
        yield n
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            continue
        todo.extend(ast.iter_child_nodes(n))


def string_literals(tree: ast.AST):
    for n in ast.walk(tree):
        if isinstance(n, ast.Constant) and isinstance(n.value, str):
            yield n.value, n.lineno


# private attributes of instrument adapters (the vendor client and adapter internals); reaching them from outside
# emloop/instrument bypasses the guard, the cache and the trace
PRIVATE_ADAPTER_ATTRS = {"_m", "_client", "_microscope", "_guard", "_cache", "_written", "_mags", "_cls", "_aperture",
                         "_read_vendor", "_write_vendor", "_authorize", "_frame", "_screen"}


def private_adapter_access(tree: ast.AST):
    """Attribute access ``x._m`` etc. on anything but ``self`` (a class may use its own private names)."""
    for n in ast.walk(tree):
        if isinstance(n, ast.Attribute) and n.attr in PRIVATE_ADAPTER_ATTRS:
            if isinstance(n.value, ast.Name) and n.value.id in ("self", "cls"):
                continue
            yield n.attr, n.lineno
        elif isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in ("getattr", "setattr", "hasattr"):
            if len(n.args) >= 2 and isinstance(n.args[1], ast.Constant) and n.args[1].value in PRIVATE_ADAPTER_ATTRS:
                yield n.args[1].value, n.lineno


def camera_calls(tree: ast.AST):
    for n in ast.walk(tree):
        if isinstance(n, ast.Attribute) and n.attr in CAMERA_CALLS:
            yield n.attr, n.lineno


# --------------------------------------------------------------------------------------------- checkers
def check_vendor_scope(tree, modname, area, is_pkg=False):
    if area == "instrument":
        return []
    return [(m, ln, "vendor module") for m, ln in imports_of(tree, modname, is_pkg) if _is_vendor(m)]


def check_truth(tree, modname, is_pkg=False):
    out = [(m, ln, "ground-truth import") for m, ln in imports_of(tree, modname, is_pkg)
           if _matches(m, ("bench311", "mlm3"))]
    out += [(s[:40], ln, "truth string") for s, ln in string_literals(tree) if any(t in s for t in TRUTH_STRINGS)]
    return out


def check_forbidden(tree, modname, forbidden, is_pkg=False, vendor=True):
    return [(m, ln, "forbidden import") for m, ln in imports_of(tree, modname, is_pkg)
            if _matches(m, forbidden) or (vendor and _is_vendor(m))]


def check_private_access(tree, area):
    return [] if area == "instrument" else [(a, ln, "private adapter attribute outside instrument")
                                            for a, ln in private_adapter_access(tree)]


def check_camera_calls(tree, area):
    return [] if area == "instrument" else [(a, ln, "camera call outside instrument") for a, ln in camera_calls(tree)]


EYES_FORBID = ("emloop.instrument", "emloop.configs", "emloop.supervisor", "emloop.stages", "emloop.solvers",
               "emloop.core.config")
SOLVER_FORBID = ("scipy.ndimage", "skimage", "cv2", "PIL", "emloop.eyes", "emloop.instrument")
CORE_FORBID = ("emloop.instrument", "emloop.stages", "emloop.supervisor", "emloop.eyes", "emloop.solvers")


def _files():
    out = []
    for p in sorted(PKG.rglob("*.py")):
        rel = p.relative_to(PKG).parts
        area = rel[0] if len(rel) > 1 else ""
        out.append((p, area, ast.parse(p.read_text(), filename=str(p))))
    return out


def _run(checker) -> list[str]:
    bad = []
    for p, area, tree in _files():
        for what, ln, why in checker(p, area, tree):
            bad.append("%s:%d  %s (%s)" % (p.relative_to(ROOT), ln, what, why))
    return bad


def _assert_clean(bad, rule):
    assert not bad, "contract violation, %s:\n  %s" % (rule, "\n  ".join(bad))


def _mn(p):
    return module_name(p), p.name == "__init__.py"


# --------------------------------------------------------------------------------------------- tests
def test_a_vendor_only_in_instrument():
    _assert_clean(_run(lambda p, a, t: check_vendor_scope(t, *_mn(p)[:1], a, _mn(p)[1])),
                  "vendor modules may be imported only in emloop/instrument/")


def test_b_no_ground_truth():
    _assert_clean(_run(lambda p, a, t: check_truth(t, _mn(p)[0], _mn(p)[1])),
                  "no bench311/mlm3 import and no twin.mtruth/metrics/camlog string anywhere in emloop/")


def test_c_eyes_isolated():
    _assert_clean(_run(lambda p, a, t: check_forbidden(t, _mn(p)[0], EYES_FORBID, _mn(p)[1]) if a == "eyes" else []),
                  "eyes must not import %s or vendor modules" % ", ".join(EYES_FORBID))


def test_d_solvers_no_image_processing():
    _assert_clean(_run(lambda p, a, t: check_forbidden(t, _mn(p)[0], SOLVER_FORBID, _mn(p)[1], vendor=False)
                       if a == "solvers" else []),
                  "solvers must not import %s" % ", ".join(SOLVER_FORBID))


def test_e_core_isolated():
    _assert_clean(_run(lambda p, a, t: check_forbidden(t, _mn(p)[0], CORE_FORBID, _mn(p)[1]) if a == "core" else []),
                  "core must not import %s or vendor modules" % ", ".join(CORE_FORBID))


def test_f_camera_calls_only_in_instrument():
    _assert_clean(_run(lambda p, a, t: check_camera_calls(t, a)), "acquire_camera_image* only in emloop/instrument/")


def test_g_no_private_adapter_access():
    bad = _run(lambda p, a, t: check_private_access(t, a))
    sol = ROOT / "solution.py"
    if sol.is_file():
        bad += ["solution.py:%d  %s (private adapter attribute)" % (ln, a)
                for a, ln in private_adapter_access(ast.parse(sol.read_text()))]
    _assert_clean(bad, "no access to private adapter attributes (%s) outside emloop/instrument/; add an adapter "
                       "control instead" % ", ".join(sorted(PRIVATE_ADAPTER_ATTRS)))


def test_solution_py_clean():
    sol = ROOT / "solution.py"
    if not sol.is_file():
        import pytest
        pytest.skip("solution.py not present yet")
    tree = ast.parse(sol.read_text())
    bad = ["solution.py:%d  %s (vendor import at module level)" % (ln, m)
           for m, ln in imports_of(tree, "solution", toplevel_only=True) if _is_vendor(m)]
    bad += ["solution.py:%d  %s (truth string)" % (ln, s[:40]) for s, ln in string_literals(tree)
            if any(t in s for t in TRUTH_STRINGS)]
    _assert_clean(bad, "solution.py: no module-level vendor import, no twin.* truth strings")


# --------------------------------------------------------------------------------------------- self-test
def test_checkers_detect_violations():
    src = ("import autoscript_tem_microscope_client\nfrom bench311 import trace\nfrom . import instrument\n"
           "from ..instrument import camera\nimport scipy.ndimage\nx = 'twin.mtruth'\n"
           "def f(m):\n    m.acquire_camera_image()\n")
    t = ast.parse(src)
    assert check_vendor_scope(t, "emloop.eyes.x", "eyes")
    assert not check_vendor_scope(t, "emloop.instrument.x", "instrument")
    kinds = {w for _, _, w in check_truth(t, "emloop.eyes.x")}
    assert kinds == {"ground-truth import", "truth string"}
    assert check_forbidden(t, "emloop.eyes.x", EYES_FORBID)            # relative `from . import instrument`
    assert any("emloop.instrument" in m for m, _, _ in check_forbidden(t, "emloop.core.x", CORE_FORBID))
    assert check_forbidden(t, "emloop.solvers.x", SOLVER_FORBID, vendor=False)
    assert check_camera_calls(t, "stages") and not check_camera_calls(t, "instrument")
    t3 = ast.parse("def f(inst):\n    a = inst._m.optics\n    b = getattr(inst, '_client')\n"
                   "class A:\n    def g(self):\n        return self._m\n")
    assert sorted(a for a, _, _ in check_private_access(t3, "stages")) == ["_client", "_m"]
    assert not check_private_access(t3, "instrument")
    # nested function import is invisible at module level but visible to the full walk
    t2 = ast.parse("def f():\n    import autoscript_x\n")
    assert not [m for m, _ in imports_of(t2, "solution", toplevel_only=True) if _is_vendor(m)]
    assert [m for m, _ in imports_of(t2, "solution") if _is_vendor(m)]


def test_config_has_no_stored_measured_on_spot():
    """measured_on_spot is for values measured during a run; stored experiment values are calibrated/source_read."""
    from emloop.core.config import load_config
    cfg = load_config(ROOT / "emloop/configs/instruments/edmore_talos_300kv.yaml")
    bad = ["%s->%s" % (r.control, r.quantity) for r in cfg.responses if r.status == "measured_on_spot"]
    assert not bad, bad
    xy = cfg.response("stage_xy", "image_shift_detector")
    assert xy.status == "source_read" and "TRUTH" in xy.provenance


def test_orientation_has_no_builtin_phase_list():
    from emloop.stages import orientation
    from emloop.supervisor import load_pipeline
    assert orientation.DEFAULTS["phase_library"] is None
    s6 = next(s for s in load_pipeline()["stages"] if s.get("name") == "S6_orientation")
    lib = list(s6["params"]["phase_library"])
    assert lib and set(lib) >= {"MgO", "Au", "Ag", "ZnO", "Fe2O3_hematite", "FeO", "graphite", "hBN"}
