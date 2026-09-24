import json
from pathlib import Path

import numpy as np

# Five tiers (v1): low keep-Gini -> conservative (high delta); high Gini -> aggressive (low delta).
DELTA_TIERS: tuple[float, ...] = (1.00, 0.95, 0.90, 0.85, 0.80)

# Four tiers (adaptive+guard v2): no 0.80 tier.
DELTA_TIERS_V2: tuple[float, ...] = (1.00, 0.95, 0.90, 0.85)

# Three tiers (adaptive+guard v3): no 0.80 or 0.85 tier.
DELTA_TIERS_V3: tuple[float, ...] = (1.00, 0.95, 0.90)

# Five tiers (adaptive+guard v4): restore 0.80 tier (quintile bins + guard v2).
DELTA_TIERS_V4: tuple[float, ...] = DELTA_TIERS

# Six tiers (v5 safer dense): densify safe end; keep 0.85 as rare top sextile (no 0.80).
DELTA_TIERS_V5: tuple[float, ...] = (1.00, 0.99, 0.97, 0.95, 0.90, 0.85)

# Nine tiers (D9 mid-dense ladder): densify mid-range; keep 0.85 as rare top nonile.
DELTA_TIERS_D9: tuple[float, ...] = (1.00, 0.98, 0.96, 0.94, 0.92, 0.90, 0.88, 0.86, 0.85)

# Keep-entropy discrete v2: same four δ tiers as Gini v2; signal = H_norm (high H → high δ).
DELTA_TIERS_ENTROPY_V2: tuple[float, ...] = DELTA_TIERS_V2
# Quartile edges on H_norm in keep-Gini≈0.20–0.36 operating band (synthetic calib).
DEFAULT_ENTROPY_BIN_EDGES_V2: tuple[float, float, float] = (0.979, 0.983, 0.986)

# Keep-entropy discrete v5: same six safer-dense δ tiers as Gini v5; polarity inverted.
DELTA_TIERS_ENTROPY_V5: tuple[float, ...] = DELTA_TIERS_V5
# Sextile edges densified from E4 quartile band toward the near-uniform (high-H) end.
DEFAULT_ENTROPY_BIN_EDGES_V5: tuple[float, float, float, float, float] = (
    0.976,
    0.979,
    0.982,
    0.985,
    0.988,
)

# Fallback until calibrate_keep_gini_bins.py writes quintile JSON (v1/v4 shared default).
DEFAULT_GINI_BIN_EDGES: tuple[float, float, float, float] = (0.20, 0.26, 0.30, 0.34)

# v4: four quintile edges -> five delta tiers (incl. 0.80).
DEFAULT_GINI_BIN_EDGES_V4: tuple[float, float, float, float] = DEFAULT_GINI_BIN_EDGES

# v2: three edges -> four delta tiers.
DEFAULT_GINI_BIN_EDGES_V2: tuple[float, float, float] = (0.24, 0.28, 0.32)

# BR-Gλ v3.3: binary keep-Gini → λ_eff threshold (reuse G4 mid edge 0.28).
DEFAULT_BR_GINI_LAMBDA_THRESHOLD: float = 0.28
DEFAULT_BR_LAMBDA_SAFE: float = 1.0
DEFAULT_BR_LAMBDA_ATTACK: float = 0.5

# v3: two edges -> three delta tiers (tertile).
DEFAULT_GINI_BIN_EDGES_V3: tuple[float, float] = (0.26, 0.30)

# v5: five sextile edges -> six delta tiers.
DEFAULT_GINI_BIN_EDGES_V5: tuple[float, float, float, float, float] = (
    0.22,
    0.26,
    0.29,
    0.32,
    0.36,
)

# D9: eight nonile edges -> nine delta tiers (protocol fallback until JSON calib).
DEFAULT_GINI_BIN_EDGES_D9: tuple[float, ...] = (
    0.20,
    0.23,
    0.25,
    0.27,
    0.29,
    0.31,
    0.33,
    0.36,
)

DEFAULT_BINS_JSON = Path(__file__).resolve().parents[1] / "results" / "phase1" / "keep_gini_quintile_bins.json"
DEFAULT_BINS_JSON_V2 = (
    Path(__file__).resolve().parents[1] / "results" / "phase1" / "keep_gini_quartile_bins_v2.json"
)
DEFAULT_BINS_JSON_V3 = (
    Path(__file__).resolve().parents[1] / "results" / "phase1" / "keep_gini_tertile_bins_v3.json"
)
DEFAULT_BINS_JSON_V4 = (
    Path(__file__).resolve().parents[1] / "results" / "phase1" / "keep_gini_quintile_bins_v4.json"
)
DEFAULT_BINS_JSON_ENTROPY_V2 = (
    Path(__file__).resolve().parents[1] / "results" / "phase1" / "keep_entropy_quartile_bins_v2.json"
)
DEFAULT_BINS_JSON_ENTROPY_V5 = (
    Path(__file__).resolve().parents[1] / "results" / "phase1" / "keep_entropy_sextile_bins_v5.json"
)
DEFAULT_BINS_JSON_V5 = (
    Path(__file__).resolve().parents[1] / "results" / "phase1" / "keep_gini_sextile_bins_v5_safe.json"
)
DEFAULT_BINS_JSON_D9 = (
    Path(__file__).resolve().parents[1] / "results" / "phase1" / "keep_gini_nonile_bins_d9.json"
)

# Border-rho discrete v1: same four δ tiers as Gini v2; quartile edges on ρ.
DEFAULT_RHO_BIN_EDGES_V1: tuple[float, float, float] = (0.40, 0.55, 0.70)
DEFAULT_BINS_JSON_RHO_V1 = (
    Path(__file__).resolve().parents[1] / "results" / "phase1" / "border_rho_quartile_bins_v1.json"
)


def gini_to_delta(
    g: float,
    g_lo: float,
    g_hi: float,
    delta_hi: float = 0.99,
    delta_lo: float = 0.85,
) -> float:
    """Map attention monopoly (Gini) to the NDCG floor ``delta`` per sample.

    High monopoly (``g >= g_hi``) -> ``delta_lo`` (aggressive RankKV: foam space exists,
    let value re-ranking act). Low monopoly (``g <= g_lo``) -> ``delta_hi`` (conservative,
    near-H2O for safety). Linear in between, clamped to ``[delta_lo, delta_hi]]``.
    """
    if g_hi <= g_lo:
        return float(delta_hi)
    t = float(np.clip((g - g_lo) / (g_hi - g_lo), 0.0, 1.0))
    return float(delta_hi - (delta_hi - delta_lo) * t)


def gini_to_delta_discrete(
    g: float,
    bin_edges: tuple[float, float, float, float] | None = None,
) -> float:
    """Map keep-region Gini to one of five discrete ``delta`` tiers.

    ``bin_edges`` are four ascending thresholds ``(e0, e1, e2, e3)``:
    - ``g <= e0`` -> 1.00 (pure H2O keep at this layer)
    - ``e0 < g <= e1`` -> 0.95
    - ``e1 < g <= e2`` -> 0.90
    - ``e2 < g <= e3`` -> 0.85
    - ``g > e3`` -> 0.80
    """
    edges = tuple(float(x) for x in (bin_edges or DEFAULT_GINI_BIN_EDGES))
    if len(edges) != 4:
        raise ValueError(f"bin_edges must have length 4, got {len(edges)}")
    if edges != tuple(sorted(edges)):
        raise ValueError(f"bin_edges must be ascending, got {edges}")
    g = float(g)
    if g <= edges[0]:
        return DELTA_TIERS[0]
    if g <= edges[1]:
        return DELTA_TIERS[1]
    if g <= edges[2]:
        return DELTA_TIERS[2]
    if g <= edges[3]:
        return DELTA_TIERS[3]
    return DELTA_TIERS[4]


def gini_to_delta_discrete_v2(
    g: float,
    bin_edges: tuple[float, float, float] | None = None,
    delta_tiers: tuple[float, ...] | None = None,
) -> float:
    """Map keep-region Gini to one of four discrete ``delta`` tiers (v2).

    ``bin_edges`` are three ascending thresholds ``(e0, e1, e2)``.
    Default ``DELTA_TIERS_V2`` = ``(1.00, 0.95, 0.90, 0.85)``; override via
    ``delta_tiers`` / bins JSON (e.g. ``1.00, 0.97, 0.94, 0.90`` ablation).

    Canonical polarity: **high Gini → low δ** (more RankKV post-processing).
    """
    edges = tuple(float(x) for x in (bin_edges or DEFAULT_GINI_BIN_EDGES_V2))
    tiers = tuple(float(x) for x in (delta_tiers or DELTA_TIERS_V2))
    if len(edges) != 3:
        raise ValueError(f"bin_edges must have length 3, got {len(edges)}")
    if len(tiers) != 4:
        raise ValueError(f"delta_tiers must have length 4, got {len(tiers)}")
    if edges != tuple(sorted(edges)):
        raise ValueError(f"bin_edges must be ascending, got {edges}")
    g = float(g)
    if g <= edges[0]:
        return tiers[0]
    if g <= edges[1]:
        return tiers[1]
    if g <= edges[2]:
        return tiers[2]
    return tiers[3]


def gini_to_delta_discrete_v2_rev(
    g: float,
    bin_edges: tuple[float, float, float] | None = None,
    delta_tiers: tuple[float, ...] | None = None,
) -> float:
    """Ablation: **reverse** G4 polarity on the same bins/tiers.

    High keep-Gini (monopoly) → high δ (weaker post-processing);
    low Gini → low δ (stronger post-processing). Same quartile edges and
    ``DELTA_TIERS_V2`` as ``gini_to_delta_discrete_v2``.
    """
    tiers = tuple(float(x) for x in (delta_tiers or DELTA_TIERS_V2))
    if len(tiers) != 4:
        raise ValueError(f"delta_tiers must have length 4, got {len(tiers)}")
    # Reuse edge logic with reversed tier order.
    return gini_to_delta_discrete_v2(g, bin_edges=bin_edges, delta_tiers=tiers[::-1])


def gini_to_br_lambda_binary_v1(
    g: float,
    *,
    lambda_safe: float = DEFAULT_BR_LAMBDA_SAFE,
    lambda_attack: float = DEFAULT_BR_LAMBDA_ATTACK,
    threshold: float = DEFAULT_BR_GINI_LAMBDA_THRESHOLD,
) -> tuple[float, str]:
    """Map keep-Gini to Benefit–Risk risk price λ_eff (BR-Gλ v3.3).

    Frozen polarity (aligned with G4): **high keep-Gini → low λ (more aggressive)**.

    - ``g <= threshold`` → ``lambda_safe`` / regime ``safe``
    - ``g > threshold`` → ``lambda_attack`` / regime ``attack``

    Requires ``lambda_attack <= lambda_safe``. Default threshold ``0.28`` is the
    middle G4 quartile edge; do not retune on EVAL.
    """
    g = float(g)
    thr = float(threshold)
    lam_s = float(lambda_safe)
    lam_a = float(lambda_attack)
    if not (0.0 <= thr <= 1.0):
        raise ValueError(f"threshold must be in [0, 1], got {thr}")
    if not np.isfinite(lam_s) or lam_s < 0.0:
        raise ValueError(f"lambda_safe must be finite and >= 0, got {lam_s}")
    if not np.isfinite(lam_a) or lam_a < 0.0:
        raise ValueError(f"lambda_attack must be finite and >= 0, got {lam_a}")
    if lam_a > lam_s + 1e-15:
        raise ValueError(
            f"lambda_attack ({lam_a}) must be <= lambda_safe ({lam_s}) "
            "(high Gini → lower risk price)"
        )
    if g <= thr:
        return lam_s, "safe"
    return lam_a, "attack"


def _empirical_quartile_edges(history: list[float]) -> tuple[float, float, float] | None:
    """Equal-mass diagnostic edges (Q25, Q50, Q75). None until ``n >= 4``."""
    n = len(history)
    if n < 4:
        return None
    arr = np.sort(np.asarray(history, dtype=float))

    def _q(p: float) -> float:
        idx = p * (n - 1)
        lo = int(np.floor(idx))
        hi = int(np.ceil(idx))
        if lo == hi:
            return float(arr[lo])
        w = idx - lo
        return float(arr[lo] * (1.0 - w) + arr[hi] * w)

    return (_q(0.25), _q(0.5), _q(0.75))


def rank_percentile_to_delta_v2(
    p: float,
    delta_tiers: tuple[float, ...] | None = None,
) -> float:
    """Map empirical rank percentile ``p ∈ [0, 1]`` to G4 four equal-mass δ tiers.

    High relative monopoly (high ``p``) → low δ. Boundaries at 0.25 / 0.5 / 0.75.
    """
    tiers = tuple(float(x) for x in (delta_tiers or DELTA_TIERS_V2))
    if len(tiers) != 4:
        raise ValueError(f"delta_tiers must have length 4, got {len(tiers)}")
    p = float(p)
    if p <= 0.25:
        return tiers[0]
    if p <= 0.5:
        return tiers[1]
    if p <= 0.75:
        return tiers[2]
    return tiers[3]


class OnlineKeepGiniQuantileScheduler:
    """Sample-local online equal-mass keep-Gini → G4 δ schedule.

    Shared across layers within one sample. Each ``map(g)`` appends ``g`` to
    history, computes midrank percentile
    ``p = (#{{g_i ≤ g}} - 0.5) / n``, then maps to ``DELTA_TIERS_V2``.

    Cold start: ``n=1`` → ``p=0.5`` → δ=0.95 (medium intensity).
    Reset via ``reset()`` between samples if the object is reused.
    """

    def __init__(self, delta_tiers: tuple[float, ...] | None = None):
        tiers = tuple(float(x) for x in (delta_tiers or DELTA_TIERS_V2))
        if len(tiers) != 4:
            raise ValueError(f"delta_tiers must have length 4, got {len(tiers)}")
        self.delta_tiers = tiers
        self.history: list[float] = []
        self.last_p: float | None = None
        self.last_edges: tuple[float, float, float] | None = None
        self.last_delta: float | None = None

    def reset(self) -> None:
        self.history.clear()
        self.last_p = None
        self.last_edges = None
        self.last_delta = None

    def map(self, g: float) -> float:
        g = float(g)
        self.history.append(g)
        n = len(self.history)
        # Midrank percentile among observations including current.
        n_le = sum(1 for x in self.history if x <= g)
        p = (n_le - 0.5) / float(n)
        delta = rank_percentile_to_delta_v2(p, self.delta_tiers)
        self.last_p = float(p)
        self.last_edges = _empirical_quartile_edges(self.history)
        self.last_delta = float(delta)
        return float(delta)

    def diagnostics(self) -> dict[str, float | int | None | tuple[float, float, float]]:
        return {
            "online_n": len(self.history),
            "online_p": self.last_p,
            "online_edges": self.last_edges,
            "delta_layer": self.last_delta,
        }


# Cross-sample hysteresis scheduler (ablation; production default remains G4).
ONLINE_BAND_WINDOW_SAMPLES = 8
ONLINE_BAND_WINDOW_LARGE = 32
ONLINE_BAND_MIN_SAMPLES = 4
ONLINE_BAND_Q25_EPS = 0.01
ONLINE_BAND_COMMIT_TAU = 0.02
ONLINE_BAND_STEP = 0.04
ONLINE_BAND_DELTA_MODES = frozenset(
    {
        "adaptive_keep_gini_online_band_v1",
        "adaptive_keep_gini_online_quartile_v2",
    }
)


def _band_edges_from_q25(q25: float, step: float = ONLINE_BAND_STEP) -> tuple[float, float, float]:
    """Sleep threshold = rounded Q25; two equal-width steps of ``step``."""
    e0 = float(np.round(float(q25), 2))
    e0 = float(np.clip(e0, 0.0, 1.0 - 2.0 * step - 1e-6))
    e1 = e0 + float(step)
    e2 = e0 + 2.0 * float(step)
    return (e0, e1, e2)


class OnlineKeepGiniBandScheduler:
    """Cross-sample keep-Gini scheduler with hysteresis.

    Shadow distribution is learned continuously (sliding window of prefill
    base keep-Gini). Policy edges are piecewise-constant: cold start δ=1;
    first commit when the shadow is stable; later commits only if the
    shadow cut differs from the live policy by at least ``commit_tau``.

    ``mode='band'``: e0=round(Q25,2), e1=e0+0.04, e2=e0+0.08.
    ``mode='quartile'``: empirical (Q25, Q50, Q75).
    """

    def __init__(
        self,
        *,
        mode: str = "band",
        window_samples: int = ONLINE_BAND_WINDOW_SAMPLES,
        min_samples: int = ONLINE_BAND_MIN_SAMPLES,
        q25_eps: float = ONLINE_BAND_Q25_EPS,
        commit_tau: float = ONLINE_BAND_COMMIT_TAU,
        band_step: float = ONLINE_BAND_STEP,
        delta_tiers: tuple[float, ...] | None = None,
    ):
        if mode not in {"band", "quartile"}:
            raise ValueError(f"mode must be 'band' or 'quartile', got {mode}")
        if window_samples < 1:
            raise ValueError("window_samples must be >= 1")
        if min_samples < 1:
            raise ValueError("min_samples must be >= 1")
        self.mode = str(mode)
        self.window_samples = int(window_samples)
        self.min_samples = int(min_samples)
        self.q25_eps = float(q25_eps)
        self.commit_tau = float(commit_tau)
        self.band_step = float(band_step)
        self.delta_tiers = tuple(float(x) for x in (delta_tiers or DELTA_TIERS_V2))
        self._window: list[list[float]] = []
        self._buf: list[float] = []
        self._observing_prefill = False
        self.policy_edges: tuple[float, float, float] | None = None
        self.shadow_edges: tuple[float, float, float] | None = None
        self.shadow_q25: float | None = None
        self.stable: bool = False
        self.n_commits: int = 0
        self.last_delta: float | None = None

    def begin_sample(self) -> None:
        self._buf = []
        self._observing_prefill = True

    def map(self, g: float) -> float:
        g = float(g)
        if self._observing_prefill:
            self._buf.append(g)
        if self.policy_edges is None:
            self.last_delta = float(self.delta_tiers[0])
            return self.last_delta
        delta = gini_to_delta_discrete_v2(g, self.policy_edges, self.delta_tiers)
        self.last_delta = float(delta)
        return float(delta)

    def end_prefill(self) -> None:
        """Stop recording Gini (decode uses policy but does not train)."""
        self._observing_prefill = False

    def end_sample(self) -> dict[str, float | int | None | tuple[float, float, float] | bool]:
        self._observing_prefill = False
        if self._buf:
            self._window.append(list(self._buf))
            self._buf = []
        while len(self._window) > self.window_samples:
            self._window.pop(0)
        prev_q25 = self.shadow_q25
        self._recompute_shadow()
        n_samp = len(self._window)
        q25_ok = (
            self.shadow_q25 is not None
            and prev_q25 is not None
            and abs(float(self.shadow_q25) - float(prev_q25)) < self.q25_eps
        )
        self.stable = n_samp >= self.min_samples and q25_ok
        if self.stable and self.shadow_edges is not None:
            if self.policy_edges is None:
                self.policy_edges = self.shadow_edges
                self.n_commits += 1
            elif self._edge_delta(self.shadow_edges, self.policy_edges) >= self.commit_tau:
                self.policy_edges = self.shadow_edges
                self.n_commits += 1
        return self.diagnostics()

    def _recompute_shadow(self) -> None:
        flat: list[float] = [x for sample in self._window for x in sample]
        if len(flat) < 4:
            self.shadow_edges = None
            self.shadow_q25 = None
            return
        qs = _empirical_quartile_edges(flat)
        if qs is None:
            self.shadow_edges = None
            self.shadow_q25 = None
            return
        self.shadow_q25 = float(qs[0])
        if self.mode == "band":
            self.shadow_edges = _band_edges_from_q25(self.shadow_q25, self.band_step)
        else:
            self.shadow_edges = qs

    def _edge_delta(
        self,
        a: tuple[float, float, float],
        b: tuple[float, float, float],
    ) -> float:
        if self.mode == "band":
            return abs(float(a[0]) - float(b[0]))
        return max(abs(float(x) - float(y)) for x, y in zip(a, b))

    def diagnostics(self) -> dict[str, float | int | None | tuple[float, float, float] | bool]:
        return {
            "online_n": sum(len(s) for s in self._window) + len(self._buf),
            "online_n_samples": len(self._window),
            "online_n_commits": self.n_commits,
            "online_stable": self.stable,
            "online_edges": self.policy_edges,
            "online_edges_policy": self.policy_edges,
            "online_edges_shadow": self.shadow_edges,
            "online_q25": self.shadow_q25,
            "delta_layer": self.last_delta,
        }


def entropy_to_delta_discrete_v2(
    h_norm: float,
    bin_edges: tuple[float, float, float] | None = None,
    delta_tiers: tuple[float, ...] | None = None,
) -> float:
    """Map keep-region normalized Shannon entropy to four δ tiers (v2 ladder).

    Polarity is **opposite** Gini: high ``H_norm`` (near-uniform) → high δ
    (less post-processing); low ``H_norm`` (peaked) → low δ (more RankKV swap).

    ``bin_edges`` ascending ``(e0, e1, e2)`` on ``H_norm ∈ [0, 1]``.
    Default tiers ``(1.00, 0.95, 0.90, 0.85)`` same as Gini v2.
    """
    edges = tuple(float(x) for x in (bin_edges or DEFAULT_ENTROPY_BIN_EDGES_V2))
    tiers = tuple(float(x) for x in (delta_tiers or DELTA_TIERS_ENTROPY_V2))
    if len(edges) != 3:
        raise ValueError(f"bin_edges must have length 3, got {len(edges)}")
    if len(tiers) != 4:
        raise ValueError(f"delta_tiers must have length 4, got {len(tiers)}")
    if edges != tuple(sorted(edges)):
        raise ValueError(f"bin_edges must be ascending, got {edges}")
    h = float(h_norm)
    # High entropy → tiers[0] (1.00); low entropy → tiers[3] (0.85)
    if h > edges[2]:
        return tiers[0]
    if h > edges[1]:
        return tiers[1]
    if h > edges[0]:
        return tiers[2]
    return tiers[3]


def entropy_to_delta_discrete_v5(
    h_norm: float,
    bin_edges: tuple[float, float, float, float, float] | None = None,
    delta_tiers: tuple[float, ...] | None = None,
) -> float:
    """Map keep-region ``H_norm`` to six safer-dense δ tiers (mirrors Gini v5).

    Polarity opposite Gini: high ``H_norm`` → high δ. ``bin_edges`` are five
    ascending sextile thresholds on ``H_norm``. Default tiers match
    ``DELTA_TIERS_V5`` = ``(1.00, 0.99, 0.97, 0.95, 0.90, 0.85)``.
    """
    edges = tuple(float(x) for x in (bin_edges or DEFAULT_ENTROPY_BIN_EDGES_V5))
    tiers = tuple(float(x) for x in (delta_tiers or DELTA_TIERS_ENTROPY_V5))
    if len(edges) != 5:
        raise ValueError(f"bin_edges must have length 5, got {len(edges)}")
    if len(tiers) != 6:
        raise ValueError(f"delta_tiers must have length 6, got {len(tiers)}")
    if edges != tuple(sorted(edges)):
        raise ValueError(f"bin_edges must be ascending, got {edges}")
    h = float(h_norm)
    if h > edges[4]:
        return tiers[0]
    if h > edges[3]:
        return tiers[1]
    if h > edges[2]:
        return tiers[2]
    if h > edges[1]:
        return tiers[3]
    if h > edges[0]:
        return tiers[4]
    return tiers[5]


def rho_to_delta_discrete_v1(
    rho: float,
    bin_edges: tuple[float, float, float] | None = None,
    delta_tiers: tuple[float, ...] | None = None,
) -> float:
    """Map border-rho to one of four discrete ``delta`` tiers (mirrors Gini v2).

    High ρ (border foam / near-tie along the keep–evict cut) → low δ (more aggressive).
    Low ρ → high δ (conservative, near-H2O).
    """
    return gini_to_delta_discrete_v2(
        rho,
        bin_edges=bin_edges or DEFAULT_RHO_BIN_EDGES_V1,
        delta_tiers=delta_tiers or DELTA_TIERS_V2,
    )


def load_rho_bins_config(
    path: Path | str | None = None,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Return ``(bin_edges, delta_tiers)`` for border-rho discrete v1."""
    p = Path(path) if path is not None else DEFAULT_BINS_JSON_RHO_V1
    if not p.is_file():
        return DEFAULT_RHO_BIN_EDGES_V1, DELTA_TIERS_V2
    data = json.loads(p.read_text(encoding="utf-8"))
    edges = data.get("bin_edges") or data.get("rho_bin_edges")
    tiers = data.get("delta_tiers")
    if not edges or len(edges) != 3:
        edges = DEFAULT_RHO_BIN_EDGES_V1
    else:
        edges = tuple(float(x) for x in edges)
    if not tiers or len(tiers) != 4:
        tiers = DELTA_TIERS_V2
    else:
        tiers = tuple(float(x) for x in tiers)
    return edges, tiers


def gini_to_delta_discrete_v3(
    g: float,
    bin_edges: tuple[float, float] | None = None,
    delta_tiers: tuple[float, ...] | None = None,
) -> float:
    """Map keep-region Gini to one of three discrete ``delta`` tiers (v3).

    ``bin_edges`` are two ascending thresholds ``(e0, e1)``:
    - ``g <= e0`` -> 1.00
    - ``e0 < g <= e1`` -> 0.95
    - ``g > e1`` -> 0.90
    """
    edges = tuple(float(x) for x in (bin_edges or DEFAULT_GINI_BIN_EDGES_V3))
    tiers = tuple(float(x) for x in (delta_tiers or DELTA_TIERS_V3))
    if len(edges) != 2:
        raise ValueError(f"bin_edges must have length 2, got {len(edges)}")
    if len(tiers) != 3:
        raise ValueError(f"delta_tiers must have length 3, got {len(tiers)}")
    if edges != tuple(sorted(edges)):
        raise ValueError(f"bin_edges must be ascending, got {edges}")
    g = float(g)
    if g <= edges[0]:
        return tiers[0]
    if g <= edges[1]:
        return tiers[1]
    return tiers[2]


def gini_to_delta_discrete_v4(
    g: float,
    bin_edges: tuple[float, float, float, float] | None = None,
    delta_tiers: tuple[float, ...] | None = None,
) -> float:
    """Map keep-region Gini to five discrete ``delta`` tiers (v4, incl. 0.80)."""
    edges = tuple(float(x) for x in (bin_edges or DEFAULT_GINI_BIN_EDGES_V4))
    tiers = tuple(float(x) for x in (delta_tiers or DELTA_TIERS_V4))
    if len(edges) != 4:
        raise ValueError(f"bin_edges must have length 4, got {len(edges)}")
    if len(tiers) != 5:
        raise ValueError(f"delta_tiers must have length 5, got {len(tiers)}")
    if edges != tuple(sorted(edges)):
        raise ValueError(f"bin_edges must be ascending, got {edges}")
    g = float(g)
    if g <= edges[0]:
        return tiers[0]
    if g <= edges[1]:
        return tiers[1]
    if g <= edges[2]:
        return tiers[2]
    if g <= edges[3]:
        return tiers[3]
    return tiers[4]


def gini_to_delta_discrete_v5(
    g: float,
    bin_edges: tuple[float, float, float, float, float] | None = None,
    delta_tiers: tuple[float, ...] | None = None,
) -> float:
    """Map keep-Gini to six safer-dense ``delta`` tiers (v5).

    ``bin_edges`` are five ascending sextile thresholds.
    Default ``DELTA_TIERS_V5`` = ``(1.00, 0.99, 0.97, 0.95, 0.90, 0.85)`` —
    densify the safe end; keep ``0.85`` only for the top sextile (rare aggressive).
    """
    edges = tuple(float(x) for x in (bin_edges or DEFAULT_GINI_BIN_EDGES_V5))
    tiers = tuple(float(x) for x in (delta_tiers or DELTA_TIERS_V5))
    if len(edges) != 5:
        raise ValueError(f"bin_edges must have length 5, got {len(edges)}")
    if len(tiers) != 6:
        raise ValueError(f"delta_tiers must have length 6, got {len(tiers)}")
    if edges != tuple(sorted(edges)):
        raise ValueError(f"bin_edges must be ascending, got {edges}")
    g = float(g)
    if g <= edges[0]:
        return tiers[0]
    if g <= edges[1]:
        return tiers[1]
    if g <= edges[2]:
        return tiers[2]
    if g <= edges[3]:
        return tiers[3]
    if g <= edges[4]:
        return tiers[4]
    return tiers[5]


def gini_to_delta_discrete_d9(
    g: float,
    bin_edges: tuple[float, ...] | None = None,
    delta_tiers: tuple[float, ...] | None = None,
) -> float:
    """Map keep-Gini to nine mid-dense ``delta`` tiers (D9).

    ``bin_edges`` are eight ascending nonile thresholds.
    Default ``DELTA_TIERS_D9`` =
    ``(1.00, 0.98, 0.96, 0.94, 0.92, 0.90, 0.88, 0.86, 0.85)``.
    High Gini → low δ (more aggressive), same polarity as G4/G6.
    """
    edges = tuple(float(x) for x in (bin_edges or DEFAULT_GINI_BIN_EDGES_D9))
    tiers = tuple(float(x) for x in (delta_tiers or DELTA_TIERS_D9))
    if len(edges) != 8:
        raise ValueError(f"bin_edges must have length 8, got {len(edges)}")
    if len(tiers) != 9:
        raise ValueError(f"delta_tiers must have length 9, got {len(tiers)}")
    if edges != tuple(sorted(edges)):
        raise ValueError(f"bin_edges must be ascending, got {edges}")
    g = float(g)
    for i, edge in enumerate(edges):
        if g <= edge:
            return tiers[i]
    return tiers[8]


def load_gini_bin_edges(
    path: Path | str | None = None,
    version: int | str = 1,
) -> tuple[float, ...]:
    """Load bin edges from JSON; fall back to version-specific defaults."""
    if version in (9, "d9", "D9"):
        p = Path(path) if path is not None else DEFAULT_BINS_JSON_D9
        default = DEFAULT_GINI_BIN_EDGES_D9
        expected_len = 8
    elif version == 5:
        p = Path(path) if path is not None else DEFAULT_BINS_JSON_V5
        default = DEFAULT_GINI_BIN_EDGES_V5
        expected_len = 5
    elif version == 4:
        p = Path(path) if path is not None else DEFAULT_BINS_JSON_V4
        default = DEFAULT_GINI_BIN_EDGES_V4
        expected_len = 4
    elif version == 3:
        p = Path(path) if path is not None else DEFAULT_BINS_JSON_V3
        default = DEFAULT_GINI_BIN_EDGES_V3
        expected_len = 2
    elif version == 2:
        p = Path(path) if path is not None else DEFAULT_BINS_JSON_V2
        default = DEFAULT_GINI_BIN_EDGES_V2
        expected_len = 3
    else:
        p = Path(path) if path is not None else DEFAULT_BINS_JSON
        default = DEFAULT_GINI_BIN_EDGES
        expected_len = 4
    if not p.is_file():
        return default
    data = json.loads(p.read_text(encoding="utf-8"))
    edges = data.get("bin_edges") or data.get("gini_bin_edges")
    if not edges or len(edges) != expected_len:
        return default
    return tuple(float(x) for x in edges)


def load_delta_tiers(
    path: Path | str | None = None,
    version: int | str = 1,
) -> tuple[float, ...]:
    """Load delta tiers from JSON; fall back to version-specific defaults."""
    if version in (9, "d9", "D9"):
        p = Path(path) if path is not None else DEFAULT_BINS_JSON_D9
        default = DELTA_TIERS_D9
        expected_len = 9
    elif version == 5:
        p = Path(path) if path is not None else DEFAULT_BINS_JSON_V5
        default = DELTA_TIERS_V5
        expected_len = 6
    elif version == 4:
        p = Path(path) if path is not None else DEFAULT_BINS_JSON_V4
        default = DELTA_TIERS_V4
        expected_len = 5
    elif version == 3:
        p = Path(path) if path is not None else DEFAULT_BINS_JSON_V3
        default = DELTA_TIERS_V3
        expected_len = 3
    elif version == 2:
        p = Path(path) if path is not None else DEFAULT_BINS_JSON_V2
        default = DELTA_TIERS_V2
        expected_len = 4
    else:
        p = Path(path) if path is not None else DEFAULT_BINS_JSON
        default = DELTA_TIERS
        expected_len = 5
    if not p.is_file():
        return default
    data = json.loads(p.read_text(encoding="utf-8"))
    tiers = data.get("delta_tiers")
    if not tiers or len(tiers) != expected_len:
        return default
    return tuple(float(x) for x in tiers)


def load_gini_bins_config(
    path: Path | str | None = None,
    version: int | str = 1,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Return ``(bin_edges, delta_tiers)`` for the given adaptive-guard version."""
    if version in (9, "d9", "D9"):
        p = Path(path) if path is not None else DEFAULT_BINS_JSON_D9
    elif version == 5:
        p = Path(path) if path is not None else DEFAULT_BINS_JSON_V5
    elif version == 4:
        p = Path(path) if path is not None else DEFAULT_BINS_JSON_V4
    elif version == 3:
        p = Path(path) if path is not None else DEFAULT_BINS_JSON_V3
    elif version == 2:
        p = Path(path) if path is not None else DEFAULT_BINS_JSON_V2
    else:
        p = Path(path) if path is not None else DEFAULT_BINS_JSON
    return load_gini_bin_edges(p, version=version), load_delta_tiers(p, version=version)


def load_entropy_bins_config(
    path: Path | str | None = None,
    version: int = 2,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Load keep-entropy bin edges + δ tiers (high H → high δ).

    ``version=2``: three quartile edges → four tiers.
    ``version=5``: five sextile edges → six safer-dense tiers (mirror Gini v5).
    """
    if version == 5:
        p = Path(path) if path is not None else DEFAULT_BINS_JSON_ENTROPY_V5
        default_edges: tuple[float, ...] = DEFAULT_ENTROPY_BIN_EDGES_V5
        default_tiers = DELTA_TIERS_ENTROPY_V5
        expected_edges, expected_tiers = 5, 6
    else:
        p = Path(path) if path is not None else DEFAULT_BINS_JSON_ENTROPY_V2
        default_edges = DEFAULT_ENTROPY_BIN_EDGES_V2
        default_tiers = DELTA_TIERS_ENTROPY_V2
        expected_edges, expected_tiers = 3, 4
    if not p.is_file():
        return default_edges, default_tiers
    data = json.loads(p.read_text(encoding="utf-8"))
    edges = data.get("bin_edges") or data.get("entropy_bin_edges")
    tiers = data.get("delta_tiers")
    if not edges or len(edges) != expected_edges:
        out_edges = default_edges
    else:
        out_edges = tuple(float(x) for x in edges)
    if not tiers or len(tiers) != expected_tiers:
        out_tiers: tuple[float, ...] = default_tiers
    else:
        out_tiers = tuple(float(x) for x in tiers)
    return out_edges, out_tiers
