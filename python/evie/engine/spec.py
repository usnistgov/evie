"""RunSpec — the validated, immutable description of a pipeline run.

Wraps the existing ``evie.validation`` functions (no new validators) and the
existing ``seg_kw`` dict convention so ``.evierc`` profiles and session JSON
round-trip unchanged.  ``SegParams`` remains the typed object the runner
constructs from ``seg_kw`` — exactly as the CLI workflow does today.
"""

import hashlib
import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

from evie.validation import (
    MAX_SWEEP_VALUES, N_RE_MAX, R_MAX, SHUFF_MAX,
    allowing_external_sources,
    validate_input_dir, validate_seg_params, validate_pipeline_params,
)

#: ((row_start, row_end), (col_start, col_end)) crop in the source image's own
#: pixel frame -- 0-based, end-exclusive, exactly as grey_seg slices it.  (The
#: MATLAB img_params.sub_reg is laid out differently: [x1 y1; x2 y2].)
SubReg = Tuple[Tuple[int, int], Tuple[int, int]]

_WORKFLOWS = ("g2image", "mmdg2image")


@dataclass(frozen=True)
class RunSpec:
    """Immutable run description.  Build via :meth:`create` (validates)."""
    workflow: str
    img_dir: str
    seg_kw: Dict[str, Any]
    r: int
    n_re: int
    cut: bool = False
    stype: str = "periodic"
    preview: bool = False              # emit a preview_decision request first
    preview_count: int = 3
    #: Per-image sub-regions (decided 2026-07-04): image name -> SubReg in
    #: that image's own pixel frame.  Global seg_kw['sub_reg'] stays the
    #: default.  Consumed by import_and_segment per-image dispatch (later
    #: slice); carried in the spec now so sessions round-trip.
    crops: Optional[Dict[str, SubReg]] = None
    seed: Optional[int] = None
    #: Print Karcher-mean convergence history to stdout (CLI parity: the
    #: workflow keeps these prints ON because convergence is not guaranteed).
    karcher_verbose: bool = False
    # -- mmdg2image only ----------------------------------------------------
    r_vals: Optional[Tuple[int, ...]] = None
    nre_vals: Optional[Tuple[int, ...]] = None
    alpha: float = 0.05
    shuff: int = 200
    test: str = "both"
    #: Per-subdirectory segmentation params (v2.1.0 distinct-methods mode).
    seg_kw_per_label: Optional[Dict[str, Dict[str, Any]]] = None
    #: Gaussian smoothing scales for the optional scale-sweep stage:
    #: each scale re-segments and re-runs the MMD grid, mirroring the
    #: workflow's ``_run_scale_sweep``.  None = no sweep.
    scales: Optional[Tuple[float, ...]] = None
    #: The two ensembles to compare, named by group label.
    #: Both or neither.  When unset the runner uses the only two groups that
    #: exist and REFUSES to guess if there are more — it never truncates.
    group_a: Optional[str] = None
    group_b: Optional[str] = None
    #: The launcher's allow-external choice.  It travels with the spec because
    #: the spec is what reaches a run's thread or child process, and that is
    #: where a saved set's sources are opened.  Launch policy, not part of what
    #: the run computes: left out of :meth:`digest`.  It is set by the launcher
    #: only -- ``from_mapping`` never reads it from a request or a config file,
    #: so neither can grant it to itself.
    allow_external: bool = False

    @classmethod
    def create(
        cls,
        workflow: str,
        img_dir: str,
        seg_kw: Optional[Mapping[str, Any]] = None,
        *,
        r: int = 40,
        n_re: int = 500,
        cut: bool = False,
        stype: str = "periodic",
        preview: bool = False,
        preview_count: int = 3,
        crops: Optional[Dict[str, SubReg]] = None,
        seed: Optional[int] = None,
        karcher_verbose: bool = False,
        r_vals=None,
        nre_vals=None,
        alpha: float = 0.05,
        shuff: int = 200,
        test: str = "both",
        seg_kw_per_label: Optional[Mapping[str, Mapping[str, Any]]] = None,
        scales=None,
        group_a: Optional[str] = None,
        group_b: Optional[str] = None,
        allow_external: bool = False,
    ) -> "RunSpec":
        """Validate all inputs through the existing validators and freeze."""
        if workflow not in _WORKFLOWS:
            raise ValueError(
                f"unknown workflow {workflow!r}; expected one of {_WORKFLOWS}"
            )
        img_dir = validate_input_dir(str(img_dir), allow_external=allow_external)

        from evie.workflows import default_seg_kw
        merged = default_seg_kw()
        merged.update(dict(seg_kw or {}))
        merged = validate_seg_params(merged)

        r, n_re, cut = validate_pipeline_params(int(r), int(n_re), bool(cut))
        if stype not in ("periodic", "natural", "clamped"):
            raise ValueError(f"invalid stype {stype!r}")
        if preview_count < 1:
            raise ValueError("preview_count must be >= 1")

        # mmd grid / per-label params
        if workflow == "mmdg2image":
            if not r_vals or not nre_vals:
                raise ValueError("mmdg2image requires r_vals and nre_vals")
            # Lengths first, before anything is converted: a request can send
            # a list, not only the text form the parser already caps.
            for key, vals in (("r_vals", r_vals), ("nre_vals", nre_vals)):
                if len(vals) > MAX_SWEEP_VALUES:
                    raise ValueError(f"{key} may hold at most {MAX_SWEEP_VALUES} "
                                     f"values; this one has {len(vals)}")
            r_vals = tuple(int(v) for v in r_vals)
            nre_vals = tuple(int(v) for v in nre_vals)
            if any(v < 1 for v in r_vals + nre_vals):
                raise ValueError("r_vals/nre_vals entries must be >= 1")
            # The upper limits of a one-ensemble run's r and n_re: without
            # them a request or a config could ask for a run that exhausts
            # the machine.
            if any(v > R_MAX for v in r_vals):
                raise ValueError(f"r_vals entries must be <= {R_MAX}")
            if any(v > N_RE_MAX for v in nre_vals):
                raise ValueError(f"nre_vals entries must be <= {N_RE_MAX}")
            if test not in ("gr", "spd", "both"):
                raise ValueError(f"invalid test {test!r}")
            if not (0 < float(alpha) < 1):
                raise ValueError("alpha must be in (0, 1)")
            if not 1 <= int(shuff) <= SHUFF_MAX:
                raise ValueError(f"shuff must be in [1, {SHUFF_MAX}]")
            if scales:
                if len(scales) > MAX_SWEEP_VALUES:
                    raise ValueError(f"scales may hold at most {MAX_SWEEP_VALUES} "
                                     f"values; this one has {len(scales)}")
                scales = tuple(float(s) for s in scales)
                if len(scales) < 2:
                    raise ValueError("scales needs >= 2 values for a sweep")
                if any(s < 0 for s in scales):
                    raise ValueError("scales entries must be >= 0")
            else:
                scales = None
            with allowing_external_sources(allow_external):
                group_a, group_b = cls._validate_groups(img_dir, group_a,
                                                        group_b)
        else:
            r_vals = nre_vals = None
            scales = None
            group_a = group_b = None
        per_label = None
        if seg_kw_per_label:
            per_label = {str(k): dict(validate_seg_params(dict(v)))
                         for k, v in seg_kw_per_label.items()}

        return cls(
            workflow=workflow, img_dir=img_dir, seg_kw=dict(merged),
            r=r, n_re=n_re, cut=cut, stype=stype,
            preview=preview, preview_count=int(preview_count),
            crops=dict(crops) if crops else None, seed=seed,
            karcher_verbose=bool(karcher_verbose),
            r_vals=r_vals, nre_vals=nre_vals,
            alpha=float(alpha), shuff=int(shuff), test=str(test),
            seg_kw_per_label=per_label, scales=scales,
            group_a=group_a, group_b=group_b,
            allow_external=bool(allow_external),
        )

    @classmethod
    def from_mapping(cls, d: Mapping[str, Any], *,
                     allow_external: bool = False) -> "RunSpec":
        """Build from a plain mapping: a dashboard request body or a headless
        config.  The one translation from loosely typed input to a RunSpec, so
        a run started from the dashboard, a config exported from it, and that
        config run headless cannot interpret the same field differently.

        Grids (``r_vals``/``nre_vals``) and ``scales`` accept a list or the
        TUI's string forms -- a comma list or ``start:step:stop``.  Raises
        ``ValueError`` (or ``KeyError`` for a missing ``img_dir``).
        """
        from evie.prompts import _parse_sweep_values

        def _values(key, as_int):
            val = d.get(key)
            if not isinstance(val, str):
                return val
            if not val.strip():
                return None
            try:
                return _parse_sweep_values(val, as_int=as_int)
            except ValueError as exc:
                raise ValueError(f"invalid {key}: {exc}") from exc

        return cls.create(
            d.get("workflow", "g2image"),
            d["img_dir"],
            d.get("seg_kw") or {},
            r=int(d.get("r", 40)),
            n_re=int(d.get("n_re", 500)),
            cut=bool(d.get("cut", False)),
            r_vals=_values("r_vals", True),
            nre_vals=_values("nre_vals", True),
            alpha=float(d.get("alpha", 0.05)),
            shuff=int(d.get("shuff", 200)),
            test=d.get("test", "both"),
            seg_kw_per_label=d.get("seg_kw_per_label"),
            scales=_values("scales", False),
            group_a=d.get("group_a") or None,
            group_b=d.get("group_b") or None,
            seed=d.get("seed"),
            allow_external=allow_external,
        )

    @staticmethod
    def _validate_groups(img_dir: str, group_a, group_b):
        """Check the requested ensembles against the groups that really exist.

        Membership in the discovered set is the validator — an allow-list taken
        from the filesystem, not a pattern match on user input.  That keeps a
        label from ever reaching a path join (``seg_kw_per_label`` builds
        ``img_dir / label``) unless the directory genuinely produced it.
        """
        if group_a is None and group_b is None:
            return None, None
        if group_a is None or group_b is None:
            raise ValueError(
                "group_a and group_b must be given together (or neither)")
        group_a, group_b = str(group_a), str(group_b)
        if group_a == group_b:
            raise ValueError(
                f"group_a and group_b must differ (both were {group_a!r})")
        from evie.img_seg import discover_groups
        available = discover_groups(img_dir)
        missing = [g for g in (group_a, group_b) if g not in available]
        if missing:
            raise ValueError(
                f"unknown ensemble group(s) {missing}; "
                f"{Path(img_dir).name!r} offers {available}")
        return group_a, group_b

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def digest(self) -> str:
        """Stable content digest (used in RunStarted and session records)."""
        content = self.to_dict()
        content.pop("allow_external", None)   # launch policy, not run content
        blob = json.dumps(content, sort_keys=True, default=str)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]

    def with_seg_kw(self, seg_kw: Mapping[str, Any]) -> "RunSpec":
        """Return a copy with replaced (re-validated) segmentation params."""
        return RunSpec.create(
            self.workflow, self.img_dir, seg_kw,
            r=self.r, n_re=self.n_re, cut=self.cut, stype=self.stype,
            preview=self.preview, preview_count=self.preview_count,
            crops=self.crops, seed=self.seed,
            karcher_verbose=self.karcher_verbose,
            r_vals=self.r_vals, nre_vals=self.nre_vals, alpha=self.alpha,
            shuff=self.shuff, test=self.test,
            seg_kw_per_label=self.seg_kw_per_label, scales=self.scales,
            group_a=self.group_a, group_b=self.group_b,
            allow_external=self.allow_external,
        )
