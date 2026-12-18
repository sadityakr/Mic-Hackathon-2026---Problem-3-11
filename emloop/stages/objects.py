"""Object classes: which eye finds and follows the selected object (one small registry).

A stage never asks "which specimen is this"; it asks the registry for the class of the object it works on:

- ``compact``    small particles with a dark core (particle eye; the behaviour before object classes existed). With
                 ``facets: true`` the facet eye (closed straight-edged outlines) confirms its candidates: confirmed
                 crystals are ranked first and are centred on their outline, not on a blob that may be a corner;
- ``elongated``  needles, wires, tubes, fibres (ridge eye): the object is its MIDPOINT, with an axis and a length;
- ``plate``      flat faceted plates (plate eye): the object is the centroid of its outline.

A class is a small policy object: ``candidates`` (eye -> a list of dicts with the keys of the particle eye's table,
so that ranking, the identity eye and the trace need no special cases), ``rank`` (survey order), and ``refine`` /
``locate`` (position of the tracked object in a later frame; ``None`` = use the compact defaults of S3). Add a
class with ``register``; nothing else in the stages needs editing.

Where the class comes from. The survey (S2) decides it: with priors on, the specimen prior names it
(``object_class``, labelled prior knowledge in ``configs/specimens``; none named = compact); with priors off the survey tries the classes
of ``object_classes.order`` on the same frame and takes the one whose best candidate is the most confident. S2 then
writes the belief note ``object`` (class, eye parameters, centring settings, shape of the selected object); every
later stage reads only that note, so there is no specimen name anywhere below S2.

Settings (pipeline.yaml, ``object_classes`` in S2's params; each block optional)::

    object_classes:
      order: [compact, plate, elongated]
      margin: 0.1                      # a later class must be this much more confident than an earlier one
      compact: {facets: true, facet_supports: [lacey], facets_when_unknown: true}   # facet confirmation: with
                                                # priors on only on these supports; priors off: facets_when_unknown
      elongated:
        eye:    {width_range_nm: [0, 80], length_range_nm: [200, 3000]}     # physical ranges for the eye
        survey: {max_relocate: 6}                                          # overrides of S2's own parameters
        centre: {ladder: [[mag, defocus offset nm, window nm, tol nm], ...], size_px: 1024, exposure_factor: 1}
"""
from __future__ import annotations

import os

import numpy as np

from emloop.eyes import facets as _fa
from emloop.eyes import particles as _pe
from emloop.eyes import plates as _pl
from emloop.eyes import ridges as _ri

from . import imaging as im

NOTE = "object"                        # belief note written by S2
DEFAULT = "compact"
REGISTRY: dict = {}
_RIDGE_EYE, _PLATE_EYE, _FACET_EYE = _ri.RidgeEye(), _pl.PlateEye(), _fa.FacetEye()
_FACET_CACHE: dict = {}                # frame id -> "facet_list" feature of the last frame looked at


def register(cls):
    REGISTRY[cls.name] = cls
    return cls


def _as_particle(x, y, size, conf, iso, on_support, z, var, **extra):
    """A candidate in the particle eye's vocabulary (missing columns get neutral values)."""
    d = dict.fromkeys(_pe.COLUMNS, 0.0)
    d.update(x_nm=float(x), y_nm=float(y), size_nm=float(size), elongation=1.0, isolation_nm=float(iso),
             contrast_z=float(z), confidence=float(conf), length_nm=float(size), width_nm=float(size), kind=0.0,
             on_support=float(on_support), n_merged=1.0, neighbour_nm=float(iso), pos_var_nm2=float(var))
    d.update(extra)
    return d


@register
class ObjectClass:
    """Compact particles: the particle eye, S2's own ranking, S3's own refine / locate."""
    name = "compact"
    patch_comparable = True            # may the identity eye compare a patch around the object between frames?

    def __init__(self, settings=None, shape=None):
        self.settings = dict(settings or {})
        self.eye_params = dict(self.settings.get("eye") or {})
        self.shape = dict(shape or {})                            # the selected object (empty during the survey)

    def candidates(self, ctx, frame, follow=False):
        """(candidates, frame valid). ``follow``: keep only candidates that can be the selected object."""
        return self.blob_candidates(ctx, frame, follow)

    def blob_candidates(self, ctx, frame, follow=True):
        """Particle-eye candidates, confirmed by the facet eye when the class settings say ``facets``. During the
        survey a confirmed crystal's isolation is its distance to the next closed outline; while following, the
        particle eye's own isolation is kept (the identity eye counts rivals with it)."""
        cands, valid = im.particles(ctx, frame, im.prior_size_range(ctx))
        if not self.settings.get("facets") or not cands:
            return cands, valid
        f = _FACET_CACHE.get(frame.id)
        if f is None:
            lam = float(getattr(frame.sampling, "wavelength_nm", 0.0) or getattr(ctx.instrument.config, "wavelength_nm", 0.0)
                        or 0.0)
            hints = {"size_range_nm": self.eye_params.get("size_range_nm") or im.prior_size_range(ctx)}
            fr = _fa.fringe_width_nm(lam, im.defocus_nm(ctx))     # from the defocus the stage set
            if fr >= frame.sampling.pixel:                        # near focus: the eye assumes what it resolves
                hints["fringe_nm"] = fr
            f = _FACET_EYE.observe([frame.view()], hints=hints)[0]
            ctx.tracer.feature(f)
            _FACET_CACHE.clear()
            _FACET_CACHE[frame.id] = f
        return _fa.confirm_candidates(cands, f, isolation_from_facets=not follow), valid

    def rank(self, cands, field_nm, p):
        from .survey import rank
        if self.settings.get("facets"):                            # confirmed crystals first, across S2's tiers
            return _fa.faceted_first(cands, lambda cs: rank(cs, field_nm, p))
        return rank(cands, field_nm, p)

    def prefer(self, near, guess_nm):
        """The candidate S3's locator takes among those near the expected place: a confirmed faceted crystal
        before any other, then the nearest weighted by confidence."""
        g = np.asarray(guess_nm, float)
        return min(near, key=lambda c: (not c.get("faceted", False),
                                        np.hypot(c["x_nm"] - g[0], c["y_nm"] - g[1]) / (0.5 + c["confidence"])))

    @staticmethod
    def outline_centre(c, n_near=1):
        """(offset, sigma, valid, quality) of a confirmed faceted candidate: the centre of its outline."""
        return (np.array([c["x_nm"], c["y_nm"]]), float(np.sqrt(max(c.get("pos_var_nm2", 0.0), 0.0))), True,
                {"contrast": float(c["contrast_z"]), "n_candidates": int(n_near), "cand_conf": float(c["confidence"]),
                 "cand_size": float(c["size_nm"]), "faceted": True, "facet_confidence": float(c["facet_confidence"])})

    def describe(self, cand) -> dict:
        """What is remembered about the selected object (belief note ``object.shape``)."""
        return {"size_nm": float(cand["size_nm"])}

    def refine(self, ctx, frame, xy_nm, size_nm, cands):
        """Position of the confirmed object: the outline centre when it is a confirmed faceted crystal, else None
        (S3's contrast-energy centroid)."""
        g = np.asarray(xy_nm, float)
        fac = [c for c in cands if c.get("faceted") and np.hypot(c["x_nm"] - g[0], c["y_nm"] - g[1])
               <= max(0.5 * c["size_nm"], 2.0 * frame.sampling.pixel)]
        if not fac:
            return None
        off, sig, _, q = self.outline_centre(min(fac, key=lambda c: np.hypot(c["x_nm"] - g[0], c["y_nm"] - g[1])))
        return off, max(sig, 0.5 * frame.sampling.pixel), q

    def locate(self, ctx, frame, guess_nm, search_nm):
        return None


class _ShapeClass(ObjectClass):
    """Shared policy of the classes whose eye reports the object's own centre (midpoint / centroid).
    ``centroid_fallback``: when the class eye sees nothing near the expected place, may S3's compact locator and
    contrast-energy centroid be used instead (yes for an object that fits in a small window, no for a long one)."""
    centroid_fallback = False

    def blob_candidates(self, ctx, frame, follow=True):
        return im.particles(ctx, frame, im.prior_size_range(ctx))

    def prefer(self, near, guess_nm):
        g = np.asarray(guess_nm, float)
        return min(near, key=lambda c: np.hypot(c["x_nm"] - g[0], c["y_nm"] - g[1]) / (0.5 + c["confidence"]))

    def rank(self, cands, field_nm, p):
        """Confident objects that lie wholly inside the frame with a known centre, the central and isolated first.
        Same result keys as S2's ``rank`` (score, iso_eff_nm, isolation_met, tier, on_support_tier)."""
        R = float(p.get("isolation_radius_nm", 550.0))
        far = max(float(p.get("max_dist_frac_far", p["max_dist_frac"])), p["max_dist_frac"])
        smax = float(self.settings.get("max_centre_sigma_nm", 25.0))
        out = []
        for c in cands:
            if c["confidence"] < p["c_min"] or c.get("clipped", 0) > 0.5 or np.sqrt(c["pos_var_nm2"]) > smax:
                continue
            d = float(np.hypot(c["x_nm"], c["y_nm"]))
            edge = 0.5 * field_nm - max(abs(c["x_nm"]), abs(c["y_nm"]))
            if edge < (0.5 - far) * field_nm:
                continue
            is_far = d > p["max_dist_frac"] * field_nm
            central = 1.0 - 0.5 * min(d / (p["max_dist_frac"] * field_nm), 1.5)
            iso = min(float(c["isolation_nm"]), edge)
            sup = c.get("on_support", 0) > 0.5
            score = c["confidence"] * central * min(1.0, max(iso, 0.0) / p["iso_min_nm"]) * (0.5 if sup else 1.0)
            out.append(dict(c, score=score, iso_eff_nm=iso, isolation_met=iso >= R, on_support_tier=bool(sup),
                            tier="support" if sup else ("far" if is_far else "central")))
        return sorted(out, key=lambda c: -c["score"])

    def _nearest(self, cands, xy_nm, reach_nm, c_min=0.3):
        g = np.asarray(xy_nm, float)
        near = [c for c in cands if c["confidence"] >= c_min and np.hypot(c["x_nm"] - g[0], c["y_nm"] - g[1]) <= reach_nm]
        return min(near, key=lambda c: np.hypot(c["x_nm"] - g[0], c["y_nm"] - g[1]), default=None), len(near)

    def refine(self, ctx, frame, xy_nm, size_nm, cands):
        c, n = self._nearest(cands, xy_nm, max(0.5 * self.cross_size(size_nm), 4.0 * frame.sampling.pixel), 0.0)
        if c is None and self.centroid_fallback:
            return None                                           # S3's contrast-energy centroid around ``xy_nm``
        if c is None:
            return np.asarray(xy_nm, float), max(self.cross_size(size_nm) / 4.0, frame.sampling.pixel), {"contrast": 0.0}
        return np.array([c["x_nm"], c["y_nm"]]), float(np.sqrt(c["pos_var_nm2"])), {"contrast": float(c["contrast_z"]),
                                                                                    "cand_conf": float(c["confidence"])}

    def locate(self, ctx, frame, guess_nm, search_nm):
        cands, _ = self.candidates(ctx, frame, follow=True)
        c, n = self._nearest(cands, guess_nm, search_nm)
        if c is None and self.centroid_fallback:
            return None                                           # S3's compact locator
        if c is None:
            return np.array([np.nan, np.nan]), np.inf, False, {"contrast": 0.0, "n_candidates": 0}
        return (np.array([c["x_nm"], c["y_nm"]]), float(np.sqrt(c["pos_var_nm2"])), bool(c["confidence"] >= 0.5),
                {"contrast": float(c["contrast_z"]), "n_candidates": n, "cand_conf": float(c["confidence"]),
                 "cand_size": float(c["size_nm"])})

    def cross_size(self, size_nm):
        return float(size_nm)


@register
class Elongated(_ShapeClass):
    """Needles, wires, tubes: ridge eye. ``size_nm`` of a candidate is its LENGTH; the position is the midpoint.
    A patch around the midpoint of a uniform rod matches anywhere along the rod, so the identity eye compares shape
    parameters and position only (``patch_comparable`` False); candidates that cannot be the selected object (other
    axis, other length, an end outside the frame) are left out before it."""
    name = "elongated"
    patch_comparable = False

    def candidates(self, ctx, frame, follow=False):
        px, n = frame.sampling.pixel, min(frame.pixels.shape)
        L0 = self.shape.get("length_nm")
        if follow and L0 and px * n < 1.15 * L0:                   # the object cannot lie inside this frame: no midpoint
            ctx.tracer.note("ridge eye not asked: the field (%.0f nm) is smaller than the object (%.0f nm)" % (px * n, L0))
            return [], False
        f = _RIDGE_EYE.observe([frame.view()], hints=self.eye_params)[0]
        ctx.tracer.feature(f)
        out = []
        for r in np.asarray(f.value, float).reshape(-1, len(_ri.COLUMNS)):
            c = dict(zip(_ri.COLUMNS, r))
            if follow and (c["clipped"] > 0.5 or (L0 and not 0.75 <= c["length_nm"] / L0 <= 1.33) or (
                    "angle_rad" in self.shape and abs(_ri._wrap(c["angle_rad"] - self.shape["angle_rad"])) > np.radians(8.0))):
                continue
            var = max(c["sigma_along_nm"], c["sigma_across_nm"]) ** 2
            out.append(_as_particle(c["x_nm"], c["y_nm"], c["length_nm"], c["confidence"], c["isolation_nm"],
                                    c["on_support"], c["contrast_z"], var, elongation=c["length_nm"] / max(c["width_nm"], 1e-6),
                                    angle_rad=c["angle_rad"], width_nm=c["width_nm"], clipped=c["clipped"],
                                    sigma_along_nm=c["sigma_along_nm"], sigma_across_nm=c["sigma_across_nm"],
                                    resolved=c["resolved"]))
        return out, bool(f.valid)

    def describe(self, cand):
        return {"size_nm": float(cand["size_nm"]), "length_nm": float(cand["length_nm"]), "width_nm": float(cand["width_nm"]),
                "angle_rad": float(cand["angle_rad"])}

    def cross_size(self, size_nm):
        return float(self.shape.get("width_nm", 20.0))


@register
class Plate(_ShapeClass):
    """Flat faceted plates: plate eye; the position is the centroid of the outline. The outline is a distinctive
    patch, so the identity eye compares it as for compact particles."""
    name = "plate"
    centroid_fallback = True

    def candidates(self, ctx, frame, follow=False):
        f = _PLATE_EYE.observe([frame.view()], hints=self.eye_params)[0]
        ctx.tracer.feature(f)
        out = []
        for r in np.asarray(f.value, float).reshape(-1, len(_pl.COLUMNS)):
            c = dict(zip(_pl.COLUMNS, r))
            out.append(_as_particle(c["x_nm"], c["y_nm"], c["size_nm"], c["confidence"], c["isolation_nm"],
                                    c["on_support"], c["contrast_z"], c["sigma_xy_nm"] ** 2, angle_rad=c["angle_rad"],
                                    clipped=c["clipped"], n_vertices=c["n_vertices"]))
        return out, bool(f.valid)


# ---------------------------------------------------------------------------------------------- used by the stages
def _settings(p, name):
    return dict(((p.get("object_classes") or {}).get(name)) or {})


def _resolve(s, pr):
    """Class settings with the switches that depend on the specimen prior decided once (S2), so that later stages
    read plain values: ``facets`` holds where the specimen prior declares a support film listed in ``facet_supports``
    (one that makes blob-like texture), and with priors off as ``facets_when_unknown`` says."""
    if s.get("facets"):
        if pr:                                                    # known specimen: only on a declared texture-making support
            on = pr.get("support") in (s.get("facet_supports") or [])
        else:                                                     # priors off: the support is unknown
            on = bool(s.get("facets_when_unknown", True))
        s = dict(s, facets=on)
    env = os.environ.get("EMLOOP_FACETS", "").strip().lower()     # A/B switch of the benchmark, like EMLOOP_PRIORS
    if env in ("on", "off") and "facets" in s:
        s = dict(s, facets=env == "on")
    return s


def survey_classes(ctx, p) -> list:
    """The classes S2 tries. Priors on and the specimen prior names a class: that one, with the prior's own
    ``eye`` / ``survey`` / ``centre`` blocks laid over the pipeline's. Otherwise the configured order."""
    pr = ctx.priors if isinstance(ctx.priors, dict) else None
    name = pr.get("object_class", DEFAULT) if pr else None        # a known specimen that names no class is compact
    if name in REGISTRY:
        s = _resolve(_settings(p, name), pr)
        for k in ("eye", "survey", "centre"):
            if isinstance(pr.get(k), dict):
                s[k] = dict(s.get(k) or {}, **pr[k])
        return [REGISTRY[name](s)]
    order = (p.get("object_classes") or {}).get("order") or [DEFAULT]
    return [REGISTRY[n](_resolve(_settings(p, n), pr)) for n in order if n in REGISTRY] or [ObjectClass()]


def survey_params(p, classes) -> dict:
    """S2's parameters with the survey overrides of the class, when exactly one class is tried."""
    return dict(p, **(classes[0].settings.get("survey") or {})) if len(classes) == 1 else p


def detect(ctx, frame, classes, p):
    """(class, all its candidates, ranked, frame valid): each class's eye on the same frame; the class whose best
    ranked candidate is the most confident wins (the configured order breaks ties, see ``margin``)."""
    field = frame.sampling.pixel * frame.pixels.shape[0]
    best = None
    # confidences of different eyes are not on one scale (a round particle is also a small convex "plate"): a class
    # later in the order must beat an earlier one by this margin
    margin = float((p.get("object_classes") or {}).get("margin", 0.1))
    for oc in classes:
        cands, valid = oc.candidates(ctx, frame)
        ranked = oc.rank(cands, field, p)
        top = ranked[0]["confidence"] if ranked else -1.0
        top_non_sup = bool(ranked and ranked[0].get("tier") != "support")
        if len(classes) > 1:
            ctx.tracer.note("S2 object class tried", object_class=oc.name, n_detected=len(cands), n_ranked=len(ranked),
                            best_confidence=float(top), top_non_support=top_non_sup)
        # ADR 0014 E4 (PRIORS=off support arbitration): a free (non-support) ranked candidate beats a support-tier one
        if best is None:
            best = (top_non_sup, top, oc, cands, ranked, valid)
        elif p.get("priors_off_support_guard", True) and top_non_sup and not best[0]:
            best = (top_non_sup, top, oc, cands, ranked, valid)
        elif top_non_sup == best[0] and top > best[1] + margin:
            best = (top_non_sup, top, oc, cands, ranked, valid)
    return best[2:]


def select(ctx, oc, cand) -> None:
    """Record the class and shape of the selected object for every later stage."""
    ctx.belief.notes[NOTE] = {"class": oc.name, "settings": oc.settings, "shape": oc.describe(cand)}


def selected(ctx) -> ObjectClass:
    """The class of the object selected by the survey (compact when none was recorded)."""
    n = ctx.belief.notes.get(NOTE) or {}
    return REGISTRY.get(n.get("class"), ObjectClass)(n.get("settings"), n.get("shape"))


def centre_setting(ctx, key, default):
    """A centring setting of the selected object's class (``ladder``, ``size_px``, ``exposure_factor``), else
    ``default`` (the stage's own parameter)."""
    n = ctx.belief.notes.get(NOTE) or {}
    v = ((n.get("settings") or {}).get("centre") or {}).get(key)
    return default if v is None else v
