"""ResultStore — the sample-indexed read model backing dashboard tiles.

Populated stage-by-stage as the runner sinks results, so partial state after
a cancel is directly useful ("views collect as stages finish").  Sample
identity is first-class: every per-shape quantity is keyed by the global
sample index, and the image <-> sample mapping is explicit.

Serving rule: identity-bearing scatters go to the client as data; full boundary
arrays never leave the server — only the displayed image's (decimated)
polylines do.
"""

import numpy as np
from typing import Any, Dict, List, Optional, Sequence


def _decimate(poly: np.ndarray, max_pts: int) -> np.ndarray:
    """Uniformly subsample a polyline to at most *max_pts* points."""
    n = poly.shape[0]
    if n <= max_pts:
        return poly
    idx = np.linspace(0, n - 1, max_pts).round().astype(int)
    return poly[idx]


#: Categorical identity hues, mirrored from ``gui/static/tokens.css``
#: (``--clust-1..8``, dark steps).  Source of truth is the CSS; this copy exists
#: because the PNG is rendered server-side.  Validated CVD-safe, ordered to
#: maximize adjacent-pair CVD ΔE.
_LABEL_HUES = (
    (0x39, 0x87, 0xe5), (0x19, 0x9e, 0x70), (0xc9, 0x85, 0x00), (0x00, 0x83, 0x00),
    (0x90, 0x85, 0xe9), (0xe6, 0x67, 0x67), (0xd5, 0x51, 0x81), (0xd9, 0x59, 0x26),
)


def _label_map_png(labels: np.ndarray, max_px: int = 1400) -> bytes:
    """PNG-encode an integer label map with categorical colors.

    Grain IDs are arbitrary labels, so the coloring must not imply an order.
    Eight hues cannot uniquely identify hundreds of grains, and they are not
    asked to: the job is to make *adjacent* grains distinguishable so boundaries
    read.  Assignment is greedy over the label's own neighbors — a cheap graph
    coloring on the adjacency we can read straight off the raster — which
    guarantees touching grains differ whenever the local degree allows.

    Label ``0`` (unassigned / non-indexed) renders as transparent-looking dark,
    deliberately distinct from every grain hue.
    """
    from io import BytesIO
    from PIL import Image

    lab = np.asarray(labels)
    if lab.ndim != 2:
        raise ValueError(f"label map must be 2-D; got shape {lab.shape}")
    lab = lab.astype(np.int64, copy=False)

    # Adjacency from horizontal/vertical neighbor disagreements.
    adj: Dict[int, set] = {}
    for a, b in ((lab[:, :-1].ravel(), lab[:, 1:].ravel()),
                 (lab[:-1, :].ravel(), lab[1:, :].ravel())):
        diff = (a != b) & (a > 0) & (b > 0)
        for x, y in zip(a[diff].tolist(), b[diff].tolist()):
            adj.setdefault(x, set()).add(y)
            adj.setdefault(y, set()).add(x)

    # Greedy coloring, largest-degree first so the hardest grains pick early.
    order = sorted(adj, key=lambda k: -len(adj[k]))
    colour_of: Dict[int, int] = {}
    for node in order:
        taken = {colour_of[n] for n in adj[node] if n in colour_of}
        colour_of[node] = next(
            (c for c in range(len(_LABEL_HUES)) if c not in taken),
            len(colour_of) % len(_LABEL_HUES),   # saturated: fall back to cycling
        )

    hi = int(lab.max()) if lab.size else 0
    lut = np.zeros((hi + 1, 3), dtype=np.uint8)
    lut[0] = (0x2a, 0x2a, 0x2a)              # unassigned
    for label in range(1, hi + 1):
        idx = colour_of.get(label, (label - 1) % len(_LABEL_HUES))
        lut[label] = _LABEL_HUES[idx]

    rgb = lut[np.clip(lab, 0, hi)]
    im = Image.fromarray(rgb, mode="RGB")
    if max(im.size) > max_px:
        scale = max_px / max(im.size)
        # NEAREST, never a smoothing filter: interpolating between label colors
        # would fabricate hues that correspond to no grain.
        im = im.resize((max(1, round(im.width * scale)),
                        max(1, round(im.height * scale))), Image.NEAREST)
    buf = BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def _jsonable(a: np.ndarray):
    """Nested lists with NaN/Inf mapped to None.

    The mmd grids legitimately carry NaN (skipped cells); Python's json
    module would emit bare ``NaN`` tokens the browser's ``JSON.parse``
    rejects, so missing values go out as strict-JSON ``null``.
    """
    a = np.asarray(a, dtype=float)
    out = a.astype(object)
    out[~np.isfinite(a)] = None
    return out.tolist()


#: Store keys a witness is computed from: sinking any of them drops the
#: per-r witness cache.
_WITNESS_INPUTS = frozenset({"SST", "SST1", "SST2", "wit1", "wit2", "rslt",
                             "r_vals", "nre_vals", "test", "sig", "stnd",
                             "lbl"})


def seg_scale(seg_kw: Optional[Dict[str, Any]],
              seg_kw_per_label: Optional[Dict[str, Dict[str, Any]]] = None):
    """The segmentation scale a run's boundaries were extracted at.

    A float; or ``{label: scale}`` when per-label segmentation gave the two
    ensembles different scales; or ``None`` when no scale was recorded.  The
    witness label names it because a scale sweep's landscape can show another
    scale than the one the witness was computed at.
    """
    base = (seg_kw or {}).get("scale")
    if seg_kw_per_label:
        per = {str(k): (v or {}).get("scale", base)
               for k, v in seg_kw_per_label.items()}
        vals = {None if v is None else float(v) for v in per.values()}
        if len(vals) > 1:
            return {k: (None if v is None else float(v)) for k, v in per.items()}
        base = next(iter(vals))
    return None if base is None else float(base)


#: The features :meth:`ResultStore.clusters` can run on.  The dashboard's
#: "clusters over" selector offers exactly these (a test pins the two together).
CLUSTER_BASES = ("joint", "spd", "gr", "gr_coords", "spd_coords")


class ResultStore:
    """Accumulates stage outputs; exposes tile-ready queries.

    The runner writes via :meth:`sink`; frontends only read.
    """

    def __init__(self):
        self._d: Dict[str, Any] = {}

    # -- write side (runner) ------------------------------------------------

    def sink(self, stage_key: str, data: Dict[str, Any]) -> None:
        """Merge *data* under the store's flat namespace."""
        if _WITNESS_INPUTS.intersection(data):
            self._d.pop("_wit_cache", None)     # witnesses of the old inputs
        self._d.update(data)

    def __contains__(self, key: str) -> bool:
        return key in self._d

    def get(self, key: str, default=None):
        return self._d.get(key, default)

    # -- image side ---------------------------------------------------------

    def images(self) -> List[Dict[str, Any]]:
        """Per-source-image metadata, including the global sample-index span.

        ``sample_start``/``sample_count`` map image-local boundary order to
        global sample indices (boundaries are concatenated in image order by
        ``import_and_segment``).  When cut-locus pruning ran, the mapping is
        invalidated and ``sample_start`` is None for every image.
        """
        infos = self._d.get("img_info") or []
        pruned = bool(self._d.get("pruned", False))
        out, start = [], 0
        for k, info in enumerate(infos):
            n_b = len(info.boundaries)
            # loaded sessions carry pseudo-infos without pixel data: size comes
            # from an explicit img_shape (boundary bbox) and has_png is False
            shape = (info.img.shape if getattr(info, "img", None) is not None
                     else getattr(info, "img_shape", (1, 1)))
            out.append({
                "image_id": k,
                "name": info.name,
                "label": info.label,
                "method_used": getattr(info, "method_used", ""),
                "height": int(shape[0]),
                "width": int(shape[1]),
                "dx": float(info.dx),
                "dy": float(info.dy),
                "n_shapes": n_b,
                "sample_start": None if pruned else start,
                "has_png": getattr(info, "img", None) is not None,
            })
            start += n_b
        return out

    def image_png(self, image_id: int, max_px: int = 1400) -> bytes:
        """PNG-encode one image's preprocessed grayscale array (downscaled).

        The array is the same ``info.img`` that ``plot_segimg`` draws with
        ``imshow``; boundaries align as ``(x - dx, y - dy)`` over it.
        """
        from io import BytesIO
        from PIL import Image
        infos = self._d.get("img_info") or []
        if not (0 <= image_id < len(infos)):
            raise KeyError(f"unknown image_id {image_id}")
        if getattr(infos[image_id], "img", None) is None:
            raise KeyError(f"image {image_id} has no pixel data "
                           "(loaded session — images are not stored in .npz)")
        arr = np.asarray(infos[image_id].img)

        # An EBSD "image" is a grain-ID map: the values are arbitrary labels
        # from union-find, NOT intensities.  Rescaling them to gray would draw a
        # gradient that reads as an ordinal quantity and invents structure that
        # is not there.  Render categorically instead.
        if getattr(infos[image_id], "method_used", "") == "ebsd":
            return _label_map_png(arr, max_px=max_px)

        if arr.dtype != np.uint8:
            a = arr.astype(np.float64)
            lo, hi = float(a.min()), float(a.max())
            arr = (np.zeros_like(a, dtype=np.uint8) if hi <= lo
                   else ((a - lo) / (hi - lo) * 255).astype(np.uint8))
        im = Image.fromarray(arr, mode="L")
        if max(im.size) > max_px:
            scale = max_px / max(im.size)
            im = im.resize((max(1, round(im.width * scale)),
                            max(1, round(im.height * scale))))
        buf = BytesIO()
        im.save(buf, format="PNG")
        return buf.getvalue()

    def boundaries(self, image_id: int, max_pts: int = 256) -> Dict[int, np.ndarray]:
        """Decimated boundary polylines for one image, keyed by global index."""
        infos = self._d.get("img_info") or []
        if not (0 <= image_id < len(infos)):
            raise KeyError(f"unknown image_id {image_id}")
        meta = self.images()[image_id]
        start = meta["sample_start"]
        polys = infos[image_id].boundaries
        keys = (range(start, start + len(polys)) if start is not None
                else range(-1, -1 - len(polys), -1))   # pruned: local-only keys
        return {k: _decimate(np.asarray(p), max_pts) for k, p in zip(keys, polys)}

    # -- sample side ----------------------------------------------------------

    @property
    def n_samples(self) -> Optional[int]:
        sst = self._d.get("SST")
        return None if sst is None else sst.N

    def sample_table(self, k_coords: int = 8) -> Dict[str, Any]:
        """Tile-ready per-sample table (float32 lists, JSON-serializable).

        Ships the top-``k_coords`` Grassmannian normal coordinates; higher
        modes are paged in on demand via :meth:`coords`.
        """
        sst = self._d.get("SST")
        if sst is None:
            raise RuntimeError("sample table not available before PGA stage")
        n = sst.N
        k = min(k_coords, sst.gr_coords.shape[0]) if sst.gr_coords is not None else 0
        table: Dict[str, Any] = {
            "idx": list(range(n)),
            "label": [str(x) for x in (sst.labels if sst.labels is not None
                                       else [""] * n)],
        }
        for name in ("dGr", "dSPD", "dProd"):
            v = getattr(sst, name, None)
            table[name] = (np.asarray(v, dtype=np.float32).tolist()
                           if v is not None else None)
        table["t"] = (np.asarray(sst.gr_coords[:k, :].T, dtype=np.float32).tolist()
                      if k else None)
        table["s"] = (np.asarray(sst.spd_coords.T, dtype=np.float32).tolist()
                      if sst.spd_coords is not None else None)
        if sst.touches_border is not None:
            table["touches_border"] = np.asarray(
                sst.touches_border).astype(bool).tolist()
        # Witness: every test column at one tested (r, n_re) cell, so the GUI
        # can switch between the Grassmannian ('gr') and SPD ('spd') witness
        # for a test='both' run and name the cell the values came from.
        table.update(self.witness() or {
            "wit": None, "wit_cols": None, "wit_names": None,
            "wit_cell": None})
        table["wit_grid"] = self.witness_grid()
        return table

    # -- mmd witness ----------------------------------------------------------
    #
    # A run keeps SST coordinates for ONE n_re (SST1/SST2 from shapemmd's last
    # column that built an SST), so a witness can be recomputed at any r tested
    # at that n_re, and at no other n_re.  The default is the largest such r,
    # which is the cell shapemmd's own wit1/wit2 come from whenever the grid is
    # listed in ascending order.  Those values seed the cache, so the default
    # costs nothing extra on a live run; a reloaded session (which saves no
    # witness) computes it on first request.  The SPD witness does not depend
    # on r and is cached once.

    def _witness_inputs(self):
        """(SST1, SST2, r_vals, nre_vals, rslt) for an mmd run, else None."""
        sst1, sst2 = self._d.get("SST1"), self._d.get("SST2")
        r_vals, nre_vals = self._d.get("r_vals"), self._d.get("nre_vals")
        rslt = self._d.get("rslt")
        if any(x is None for x in (sst1, sst2, r_vals, nre_vals, rslt)):
            return None
        if sst1.gr_coords is None or sst2.gr_coords is None:
            return None
        r_vals = [int(v) for v in np.asarray(r_vals).ravel()]
        nre_vals = [int(v) for v in np.asarray(nre_vals).ravel()]
        return sst1, sst2, r_vals, nre_vals, np.asarray(rslt, dtype=float)

    def _witness_test(self) -> str:
        return str(self._d.get("test") or "both")

    def witness_grid(self) -> Optional[Dict[str, Any]]:
        """The run's (r, n_re) grid and which cells a witness can be shown at.

        ``tested[i_r][i_nre]`` marks the cells the test ran; ``n_re`` is the one
        whose coordinates the run kept, and ``r`` lists the tested r there, the
        cells the witness picker offers.  ``None`` for non-mmd runs.
        """
        inp = self._witness_inputs()
        if inp is None:
            return None
        from evie.mmd import r_tested_at, tested_cells
        sst1, _, r_vals, nre_vals, rslt = inp
        n_re = int(sst1.n_re)
        return {"r_vals": r_vals, "nre_vals": nre_vals,
                "tested": tested_cells(r_vals, nre_vals, rslt).tolist(),
                "n_re": n_re,
                "r": r_tested_at(r_vals, nre_vals, rslt, n_re)}

    def _witness_cache(self, inp) -> Dict[Any, Any]:
        """Per-(channel, r) witness cache, seeded from the run's own witness."""
        cache = self._d.get("_wit_cache")
        if cache is not None:
            return cache
        cache = self._d["_wit_cache"] = {}
        from evie.mmd import witness_cell, witness_channels
        sst1, sst2, r_vals, nre_vals, rslt = inp
        w1, w2 = self._d.get("wit1"), self._d.get("wit2")
        src = witness_cell(r_vals, nre_vals, rslt)
        if w1 is None or w2 is None or src is None or src[1] != sst1.n_re:
            return cache          # shapemmd's witness is not at these coordinates
        chans = witness_channels(self._witness_test())
        w1 = np.asarray(w1, dtype=float).reshape(sst1.N, -1)
        w2 = np.asarray(w2, dtype=float).reshape(sst2.N, -1)
        if w1.shape[1] != len(chans) or w2.shape[1] != len(chans):
            return cache
        for k, ch in enumerate(chans):
            cache[(ch, src[0] if ch == "gr" else None)] = (w1[:, k], w2[:, k])
        return cache

    def witness(self, r: Optional[int] = None) -> Optional[Dict[str, Any]]:
        """Per-sample witness at the cell ``(r, n_re)``, in combined-sample order.

        ``n_re`` is the one the run kept coordinates for; ``r`` defaults to the
        largest r tested there.  Returns ``{"wit_cols": (N, n_cols),
        "wit_names", "wit": column 0, "wit_cell": {"r", "n_re", "scale"}}`` as
        JSON-ready lists, or ``None`` when the run has no witness to show (not
        an mmd run, or no cell tested at the kept ``n_re``).

        Raises ``ValueError`` for an ``r`` that was not tested at that ``n_re``.
        """
        inp = self._witness_inputs()
        sst = self._d.get("SST")
        if inp is None or sst is None or sst.labels is None:
            return None
        from evie.mmd import channel_witness, r_tested_at, witness_channels
        sst1, sst2, r_vals, nre_vals, rslt = inp
        n_re = int(sst1.n_re)
        choices = r_tested_at(r_vals, nre_vals, rslt, n_re)
        if not choices:
            return None
        if r is None:
            r = max(choices)
        elif int(r) not in choices:
            raise ValueError(f"r = {r} was not tested at n_re = {n_re}; "
                             f"a witness can be shown at r in {choices}")
        r = int(r)

        # combined sample order: the runner's interleave of the two ensembles
        labels = np.asarray(sst.labels)
        lbl = self._d.get("lbl") or list(dict.fromkeys(labels.tolist()))[:2]
        idx1 = np.flatnonzero(labels == lbl[0])
        idx2 = np.flatnonzero(labels == lbl[1]) if len(lbl) > 1 else []
        if len(idx1) != sst1.N or len(idx2) != sst2.N:
            return None

        cache = self._witness_cache(inp)
        sig = float(self._d.get("sig", -1))
        stnd = bool(self._d.get("stnd", False))
        chans = witness_channels(self._witness_test())
        out = np.zeros((len(labels), len(chans)))
        for k, ch in enumerate(chans):
            key = (ch, r if ch == "gr" else None)
            if key not in cache:
                cache[key] = channel_witness(
                    ch, sst1.gr_coords, sst1.spd_coords,
                    sst2.gr_coords, sst2.spd_coords, r, sig=sig, stnd=stnd)
            out[idx1, k], out[idx2, k] = cache[key]
        cols = np.asarray(out, dtype=np.float32)
        return {"wit_cols": cols.tolist(),                 # (N, n_cols)
                "wit_names": chans,
                "wit": cols[:, 0].tolist(),                # back-compat: col 0
                "wit_cell": {"r": r, "n_re": n_re,
                             "scale": self._d.get("seg_scale")}}

    def clusters(self, k: int = 4, basis: str = "joint",
                 r: Optional[int] = None,
                 method: str = "average") -> np.ndarray:
        """Cluster labels, 0-based and relabeled by cluster size (0 = largest)
        for a stable display order.  Cached per (method, basis, k, r).

        ``method`` selects the algorithm from :mod:`evie.engine.clustering`
        (default ``'average'`` — the historical hardcoded behavior, so
        existing callers are unchanged).

        ``basis`` selects the feature the linkage runs on:

        - ``'spd'``   — the SPD distance dSPD (scalar);
        - ``'gr'``    — the Grassmannian distance dGr (scalar);
        - ``'joint'`` — ``[dGr, dSPD]``, each **z-standardized** so the
          larger-magnitude SPD distance does not dominate (the raw
          ``column_stack`` used before was effectively SPD-only);
        - ``'gr_coords'``  — the first ``r`` Grassmannian normal coordinates
          ``gr_coords[:r]``, tying clustering to the r-dimension slider (a
          change in r re-clusters);
        - ``'spd_coords'`` — the SPD normal coordinates ``spd_coords``.

        Any other basis raises ``ValueError`` rather than quietly clustering
        on a different feature; so does a coordinate basis whose coordinates
        the store does not hold (``RuntimeError``).
        """
        sst = self._d.get("SST")
        if sst is None or sst.dGr is None:
            raise RuntimeError("clusters not available before distances")
        n = len(sst.dGr)
        basis = str(basis).lower()
        if basis not in CLUSTER_BASES:
            raise ValueError(f"unknown clustering basis {basis!r}; "
                             f"one of {', '.join(CLUSTER_BASES)}")
        n_modes = sst.gr_coords.shape[0] if sst.gr_coords is not None else n
        r_eff = max(1, int(r) if r is not None else n_modes)
        from evie.engine.clustering import get as _get_method
        meth = _get_method(method)
        # only the gr_coords basis depends on r; keep the cache key stable
        # otherwise
        key = (f"_clusters_{meth.key}_{basis}_{int(k)}_"
               f"{r_eff if basis == 'gr_coords' else 0}")
        if key not in self._d:
            k_eff = int(max(1, min(int(k), n)))
            if n < 2 or k_eff < 2:
                lab = np.zeros(n, dtype=int)
            else:
                data = self._cluster_features(sst, basis, r_eff)
                L = np.asarray(meth.fn(data, k_eff))             # 1-based
                if meth.ordered:
                    # the method's own order is meaningful (radial shells run
                    # inner -> outer); relabeling by size would destroy it
                    self._d[key] = L.astype(int) - 1
                    return self._d[key]
                ids, counts = np.unique(L, return_counts=True)
                order = ids[np.argsort(-counts)]
                remap = {int(c): i for i, c in enumerate(order)}
                lab = np.array([remap[int(x)] for x in L], dtype=int)
            self._d[key] = lab
        return self._d[key]

    @staticmethod
    def _cluster_features(sst, basis: str, r_eff: int) -> np.ndarray:
        """Feature matrix (n_samples, n_features) for the chosen clustering
        basis.  See :meth:`clusters` for the basis vocabulary."""
        dGr = np.asarray(sst.dGr, dtype=float)
        dSPD = np.asarray(sst.dSPD, dtype=float)
        if basis == "spd":
            return dSPD[:, None]
        if basis == "gr":
            return dGr[:, None]
        if basis in ("gr_coords", "spd_coords"):
            coords = getattr(sst, basis)
            if coords is None:
                raise RuntimeError(f"no {basis} in this result to cluster on")
            if basis == "gr_coords":
                r_use = min(int(r_eff), coords.shape[0])
                return np.asarray(coords, dtype=float)[:r_use, :].T     # (N, r)
            return np.asarray(coords, dtype=float).T           # (N, d(d+1)/2)
        # 'joint' (default): z-standardize each column so neither dominates
        M = np.column_stack([dGr, dSPD])
        sd = M.std(axis=0)
        sd[sd == 0] = 1.0
        return (M - M.mean(axis=0)) / sd

    def coords(self, mode_indices: Sequence[int]) -> np.ndarray:
        """Page in specific normal-coordinate rows (axis picker beyond k)."""
        sst = self._d.get("SST")
        if sst is None or sst.gr_coords is None:
            raise RuntimeError("normal coordinates not available yet")
        return np.asarray(sst.gr_coords)[list(mode_indices), :]

    # -- spectra / curves -----------------------------------------------------

    def eig_spectrum(self) -> np.ndarray:
        """PGA singular values (sigma_i), length r.

        g2image sinks ``Sigma`` directly.  For mmd (no sunk Sigma) they are
        recovered from the combined SST as the per-mode standard deviation of
        the (mean-centered) normal coordinates, ``sigma_k = std(T[k, :], ddof=1)``
        — the Gr-PGA singular-value convention, verified identical to the g2
        Sigma to 1e-9.  This is what lets the r-dimension slider (which drags on
        the spectrum) work in mmd mode.
        """
        sigma = self._d.get("Sigma")
        if sigma is not None:
            return np.asarray(sigma)
        sst = self._d.get("SST")
        if sst is not None and sst.gr_coords is not None:
            T = np.asarray(sst.gr_coords, dtype=float)
            return (np.std(T, axis=1, ddof=1) if T.shape[1] > 1
                    else np.zeros(T.shape[0]))
        raise RuntimeError("spectrum not available before PGA stage")

    def _rmse_result(self):
        """The dimension-sweep RMSE result: sunk by the g2 runner, or computed
        read-side for mmd from the combined SST via the same ``sst_rmse`` the
        runner uses (cached).  Parity-safe — no engine numerics or saved arrays
        change.  Returns the RMSEResult or None.
        """
        rmse = self._d.get("rmse_result")
        if rmse is not None:
            return rmse
        if "_rmse_computed" in self._d:
            return self._d["_rmse_computed"]
        sst = self._d.get("SST")
        X0, U_r = self._d.get("X0"), self._d.get("U_r")
        if sst is None or X0 is None or U_r is None or sst.gr_coords is None:
            return None
        from evie.planar_curves import sst_rmse
        rmse = sst_rmse(sst, X0, U_r, sst.gr_coords)
        self._d["_rmse_computed"] = rmse
        return rmse

    def rmse_curve(self):
        """(dims, mean_rmse, max_rmse) from the dimension sweep."""
        rmse = self._rmse_result()
        if rmse is None or getattr(rmse, "err_dim", None) is None:
            raise RuntimeError("rmse curve not available before reconstruct stage")
        dims = np.arange(1, rmse.err_dim.shape[0] + 1)
        return dims, rmse.err_dim.mean(axis=1), rmse.err_dim.max(axis=1)

    def rmse_per_shape(self) -> np.ndarray:
        """Per-sample full-dimensional RMSE (sample-indexed, length N).

        This is ``rmse_result.err`` — the reconstruction error of each shape
        at the run's full dimension r, keyed by global sample index (so a
        histogram of it, and a hover on any shape, share the same identity).
        """
        rmse = self._rmse_result()
        if rmse is None or getattr(rmse, "err", None) is None:
            raise RuntimeError(
                "per-shape rmse not available before reconstruct stage")
        return np.asarray(rmse.err, dtype=float)

    # -- Karcher mean & PGA modes --------------------------------------------

    def karcher(self, max_pts: int = 400) -> Dict[str, Any]:
        """Karcher (Frechet) mean shape + its convergence trace.

        ``mean_shape`` is the standardized Grassmannian mean X0 — an
        ``(n_re, p)`` representative on Gr(p, n), decimated for transport.
        ``history`` is the per-iteration mean-tangent Frobenius norm
        ``‖V‖_F`` captured during the Karcher iteration (``return_history``
        on ``Gr_intrinsicmean``); it is absent for mmd runs, whose pooled
        mean is computed inside ``shapemmd`` rather than by the runner.
        """
        X0 = self._d.get("X0")
        if X0 is None:
            raise RuntimeError("Karcher mean not available before PGA stage")
        X0 = np.asarray(X0)
        hist = self._d.get("karcher_hist") or []
        # A thinned sample of the standardized ensemble shapes (Xstnd, same
        # Grassmannian frame as X0) so the tile can draw them faintly behind the
        # mean — the ensemble spread the mean summarizes.  Evenly spaced across
        # the ensemble, coarsely decimated (they are background context).
        ens = None
        sst = self._d.get("SST")
        Xs = getattr(sst, "Xstnd", None) if sst is not None else None
        if Xs is not None:
            Xs = np.asarray(Xs)                     # (n_re, p, N)
            n = Xs.shape[2]
            if n > 0:
                k = int(min(24, n))
                idx = np.unique(np.linspace(0, n - 1, k).round().astype(int))
                ens = [_decimate(Xs[:, :, i], 120).tolist() for i in idx]
        return {
            "mean_shape": _decimate(X0, max_pts).tolist(),
            "ensemble": ens,
            "history": [float(v) for v in hist],
            "n_samples": int(self.n_samples or 0),
            "pruned": bool(self._d.get("pruned", False)),
        }

    def mode_sweep(self, mode: int, n_steps: int = 7,
                   max_pts: int = 400) -> Dict[str, Any]:
        """Geodesic deformation of the mean along principal direction *mode*.

        Returns a family of standardized shapes: the mean X0 pushed along the
        k-th PGA direction ``U_r[:, k]`` at ``n_steps`` values of ``t`` that
        span the *observed* range of that normal coordinate,
        ``[min, max]`` of ``gr_coords[k, :]``.

        This is exact, not an invented amplitude: the single-mode tangent for
        sample i is ``gr_coords[k, i] * U_r[:, k]`` (unflattened), and because
        ``Gr_exp(t, X0, V) == Gr_exp(1, X0, t*V)`` (t scales the singular
        values inside cos/sin), evaluating at ``t = gr_coords[k, i]``
        reproduces that sample's mode-only contribution.  The sweep is therefore
        the ensemble's genuine deformation envelope for mode k.  The reshape
        (``order='F'``) matches ``sst_approx`` exactly so the geometry is the
        same the reconstruction pipeline uses.
        """
        from evie.grassmannian import Gr_exp
        sst = self._d.get("SST")
        X0, U_r = self._d.get("X0"), self._d.get("U_r")
        if sst is None or X0 is None or U_r is None or sst.gr_coords is None:
            raise RuntimeError("mode sweep not available before PGA stage")
        r = U_r.shape[1]
        k = int(np.clip(mode, 0, r - 1))
        X0 = np.asarray(X0)
        n_re, p = X0.shape
        Vk = U_r[:, k].reshape((n_re, p), order="F")   # unflatten, col-major
        Tk = np.asarray(sst.gr_coords)[k, :]
        t_lo, t_hi = float(np.min(Tk)), float(np.max(Tk))
        ts = np.linspace(t_lo, t_hi, int(max(2, n_steps)))
        curves = [_decimate(np.asarray(Gr_exp(float(t), X0, Vk)),
                            max_pts).tolist() for t in ts]
        sigma = self._d.get("Sigma")
        sig_k = (float(np.asarray(sigma)[k])
                 if sigma is not None and k < len(np.asarray(sigma)) else None)
        return {
            "mode": k, "n_modes": int(r), "sigma": sig_k,
            "t": ts.tolist(), "curves": curves,
            "mean": _decimate(X0, max_pts).tolist(),
        }

    # -- reconstruction (the r-drag endpoint) --------------------------------

    def reconstruct(self, sample_ids: Sequence[int], r: int,
                    physical: bool = True) -> Dict[int, np.ndarray]:
        """Reconstruct selected shapes at dimension *r* (tier A of the
        r-rerender policy: on-screen shapes only, any N).

        Mirrors ``sst_approx`` exactly via its per-shape kernel with a
        truncated basis.  ``physical=False`` skips the translation restore
        (useful for centered shape-card rendering).
        """
        sst = self._d.get("SST")
        X0, U_r = self._d.get("X0"), self._d.get("U_r")
        if sst is None or X0 is None or U_r is None or sst.gr_coords is None:
            raise RuntimeError("reconstruction not available before PGA stage")
        rr = int(np.clip(r, 1, U_r.shape[1]))
        from evie.planar_curves.sst_approx import _approx_single_shape
        n_re = sst.Xre.shape[0]
        out: Dict[int, np.ndarray] = {}
        for i in sample_ids:
            i = int(i)
            res = _approx_single_shape(
                sst.gr_coords[:rr, i], sst.Xstnd[:, :, i], sst.P[:, :, i],
                sst.Xre[:, :, i], sst.b[i, :], X0, U_r[:, :rr], n_re, i,
            )
            xa = res["Xapprx"]
            out[i] = xa if physical else xa - sst.b[i, :]
        return out

    # -- mmd decision landscape / scale sweep -----------------------

    def _mmd_test_labels(self, n_tests: int) -> List[str]:
        """Short per-column test labels ('gr'/'spd') for the mmd grids."""
        t = str(self._d.get("test") or ("both" if n_tests == 2 else "gr"))
        return ["gr", "spd"][:n_tests] if t == "both" else [t]

    def _sweep_arrays(self) -> Dict[str, np.ndarray]:
        sv = self._d.get("scale_vals")
        if sv is None or self._d.get("MMD_all") is None:
            raise RuntimeError("no scale sweep in this run — set scales "
                               "in the run form")
        out = {"scale_vals": np.asarray(sv, dtype=float),
               "MMD_all": np.asarray(self._d.get("MMD_all"), dtype=float),
               "rslt_all": np.asarray(self._d.get("rslt_all"), dtype=float)}
        tt = self._d.get("tThresh_all")
        out["tThresh_all"] = None if tt is None else np.asarray(tt, dtype=float)
        ns = self._d.get("Nshp")
        out["Nshp"] = None if ns is None else np.asarray(ns)
        # normalize to 4-D (scales, r, n_re, tests)
        for k in ("MMD_all", "rslt_all", "tThresh_all"):
            if out[k] is not None and out[k].ndim == 3:
                out[k] = out[k][..., None]
        return out

    def decisions(self, scale: Optional[int] = None) -> Dict[str, Any]:
        """Decision landscape over the (r, n_re) grid.

        MMD/rslt/tThresh as (n_r, n_nre, n_tests) plus the per-r ambiguity
        from :func:`evie.mmd.decision_land` (the preprint convention:
        accept/reject pooled over n_re within each r).  With *scale* — an
        index into the sweep's scale_vals — the slice comes from the
        scale-sweep arrays instead: the per-scale landscape the TUI's
        ``prompt_scale_landscape`` offers.  ``rslt=1`` = fail to reject.
        """
        if scale is None:
            MMD, rslt = self._d.get("MMD"), self._d.get("rslt")
            tThresh = self._d.get("tThresh")
            if MMD is None or rslt is None:
                raise RuntimeError(
                    "decision landscape not available (mmd run required)")
            scale_val = None
        else:
            sw = self._sweep_arrays()
            scale = int(scale)
            if not 0 <= scale < len(sw["scale_vals"]):
                raise RuntimeError(f"scale index {scale} out of range "
                                   f"(0..{len(sw['scale_vals']) - 1})")
            MMD = sw["MMD_all"][scale]
            rslt = sw["rslt_all"][scale]
            tThresh = (None if sw["tThresh_all"] is None
                       else sw["tThresh_all"][scale])
            scale_val = float(sw["scale_vals"][scale])

        r_vals = np.asarray(self._d.get("r_vals"))
        nre_vals = np.asarray(self._d.get("nre_vals"))
        MMD3 = np.atleast_3d(np.asarray(MMD, dtype=float))
        rslt3 = np.atleast_3d(np.asarray(rslt, dtype=float))
        from evie.mmd.decision_land import decision_land
        dl = decision_land(r_vals, nre_vals, MMD3, rslt3)
        out = {
            "r_vals": [int(v) for v in r_vals],
            "nre_vals": [int(v) for v in nre_vals],
            "tests": self._mmd_test_labels(MMD3.shape[2]),
            "scale": scale_val, "scale_index": scale,
            "MMD": _jsonable(MMD3), "rslt": _jsonable(rslt3),
            "ambig": _jsonable(dl.ambig),
            "pr_accept": _jsonable(dl.pr_accept),
            "pr_reject": _jsonable(dl.pr_reject),
        }
        if tThresh is not None:
            out["tThresh"] = _jsonable(np.atleast_3d(
                np.asarray(tThresh, dtype=float)))
        return out

    def sweep(self) -> Dict[str, Any]:
        """Scale-sweep summary for the dashboard tile.

        Two different ambiguity conventions appear here, deliberately:

        - **Per-(scale, r, test)** — ``decision_land`` evaluated at each scale,
          the per-``r`` convention. This feeds the heatmap.
        - **Global per-scale** — ``4*pa*pr`` with accept pooled over the whole
          ``(r, n_re)`` grid, mirroring ``plot_scale_sweep``. Pooling is what
          lets it capture disagreement *across* ``r``, which the per-``r``
          convention cannot see by construction.

        Both are correct answers to different questions; do not collapse them.
        """
        sw = self._sweep_arrays()
        r_vals = np.asarray(self._d.get("r_vals"))
        nre_vals = np.asarray(self._d.get("nre_vals"))
        rslt_all = sw["rslt_all"]
        n_s, n_r, _, n_t = rslt_all.shape

        from evie.mmd.decision_land import decision_land
        ambig = np.full((n_s, n_r, n_t), np.nan)
        glob = np.full((n_s, n_t), np.nan)
        rejects = np.zeros((n_s, n_t), dtype=int)
        totals = np.zeros((n_s, n_t), dtype=int)
        for i_s in range(n_s):
            dl = decision_land(r_vals, nre_vals,
                               sw["MMD_all"][i_s], rslt_all[i_s])
            ambig[i_s] = dl.ambig
            for t in range(n_t):
                sl = rslt_all[i_s, :, :, t]
                valid = ~np.isnan(sl)
                n_valid = int(np.sum(valid))
                rejects[i_s, t] = int(np.sum(sl[valid] == 0))
                totals[i_s, t] = n_valid
                if n_valid > 0:
                    pa = float(np.sum(sl[valid]) / n_valid)
                    pr = float(np.sum(1 - sl[valid]) / n_valid)
                    glob[i_s, t] = 4 * pa * pr

        out = {
            "scale_vals": [float(v) for v in sw["scale_vals"]],
            "r_vals": [int(v) for v in r_vals],
            "nre_vals": [int(v) for v in nre_vals],
            "tests": self._mmd_test_labels(n_t),
            "ambig": _jsonable(ambig),          # (scales, r, tests)
            "ambig_global": _jsonable(glob),    # (scales, tests)
            "rejects": rejects.tolist(), "totals": totals.tolist(),
        }
        if sw["Nshp"] is not None:
            out["Nshp"] = np.asarray(sw["Nshp"]).tolist()
        return out

    # -- summary --------------------------------------------------------------

    def summary(self) -> Dict[str, Any]:
        sst, rmse = self._d.get("SST"), self._d.get("rmse_result")
        s: Dict[str, Any] = {
            "n_shapes": self.n_samples,
            "r": self._d.get("r"),
            "n_re": self._d.get("n_re"),
        }
        if sst is not None and sst.dGr is not None:
            s.update(
                mean_dGr=float(np.mean(sst.dGr)),
                mean_dSPD=float(np.mean(sst.dSPD)),
                mean_dProd=float(np.mean(sst.dProd)),
            )
        if rmse is not None:
            s.update(mean_rmse=float(np.mean(rmse.err)),
                     max_rmse=float(np.max(rmse.err)))
        return s
