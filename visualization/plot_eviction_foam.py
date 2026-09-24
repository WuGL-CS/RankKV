"""Eviction foam figure: zones, dual fate strip, a/v correlation, four-fate scatter."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, PowerNorm
from matplotlib.lines import Line2D
import numpy as np

from eval.eviction_viz import figure_filename

# Prefer CJK-capable fonts so Chinese titles/legends render correctly.
_CJK_FILES = (
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
)
_CJK_CANDIDATES = (
    "Noto Sans CJK SC",
    "Noto Sans CJK JP",
    "Noto Serif CJK SC",
    "Source Han Sans SC",
    "WenQuanYi Micro Hei",
    "WenQuanYi Zen Hei",
    "SimHei",
    "Microsoft YaHei",
    "PingFang SC",
)
for _fp in _CJK_FILES:
    if Path(_fp).is_file():
        try:
            font_manager.fontManager.addfont(_fp)
        except Exception:
            pass
_available = {f.name for f in font_manager.fontManager.ttflist}
_cjk_font = next((name for name in _CJK_CANDIDATES if name in _available), None)
if _cjk_font is None and Path(_CJK_FILES[0]).is_file():
    try:
        _cjk_font = font_manager.FontProperties(fname=_CJK_FILES[0]).get_name()
    except Exception:
        _cjk_font = None
if _cjk_font is not None:
    plt.rcParams["font.sans-serif"] = [_cjk_font, "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["font.family"] = "sans-serif"

# Unified palette
ZONE_SINK = "#4c9be8"
ZONE_LOCAL = "#55a868"
ZONE_MIDDLE_KEEP = "#e8dcc8"
FATE_H2O_KEEP = "#6b7c93"      # 原有保留
FATE_SWAP_OUT = "#9b59b6"      # 后处理淘汰
FATE_SWAP_IN = "#d4a853"       # 后处理救活
FATE_H2O_EVICT = "#c44e52"     # 原有驱逐
GREED_LINE = "#b91c1c"  # 醒目红虚线，单独拎出时必须看得见

# Soft, distinguishable strips (not heavy saturated blue/teal)
CMAP_A = LinearSegmentedColormap.from_list(
    "rk_a_soft",
    ["#f8fafc", "#dbeafe", "#93c5fd", "#60a5fa"],  # 浅灰 → 天蓝
)
CMAP_V = LinearSegmentedColormap.from_list(
    "rk_v_soft",
    ["#faf5ff", "#e9d5ff", "#c4b5fd", "#a78bfa"],  # 浅紫（与蓝区分、不沉重）
)

MAX_ZONE_BARS = 4096
MAX_MIDDLE_STRIP = 2048
MAX_SCATTER = 6000

FATE_COLORS = {
    "h2o_keep": FATE_H2O_KEEP,
    "swap_out": FATE_SWAP_OUT,
    "swap_in": FATE_SWAP_IN,
    "h2o_evict": FATE_H2O_EVICT,
}


def _subsample_idx(n: int, cap: int) -> np.ndarray:
    if n <= cap:
        return np.arange(n, dtype=int)
    return np.linspace(0, n - 1, cap, dtype=int)


def _norm01(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    lo, hi = float(x.min()), float(x.max())
    if hi - lo < 1e-12:
        return np.zeros_like(x)
    return (x - lo) / (hi - lo)


def _norm01_robust(x: np.ndarray, p_lo: float = 2.0, p_hi: float = 98.0) -> np.ndarray:
    """Percentile clip for *display* contrast only; values still from real data."""
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return x
    lo, hi = np.percentile(x, [p_lo, p_hi])
    if hi - lo < 1e-12:
        return _norm01(x)
    return np.clip((x - lo) / (hi - lo), 0.0, 1.0)


def _spearman(x: np.ndarray, y: np.ndarray) -> float | None:
    if len(x) < 3:
        return None
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(np.sqrt((rx * rx).sum() * (ry * ry).sum()))
    if denom < 1e-12:
        return None
    return float((rx * ry).sum() / denom)


def _classify_middle_fates(
    n_mid: int,
    s_star: set[int],
    chosen: set[int],
) -> dict[str, list[int]]:
    h2o_keep: list[int] = []
    swap_out: list[int] = []
    swap_in: list[int] = []
    h2o_evict: list[int] = []
    for j in range(n_mid):
        in_star = j in s_star
        in_rk = j in chosen
        if in_star and in_rk:
            h2o_keep.append(j)
        elif in_star and not in_rk:
            swap_out.append(j)
        elif not in_star and in_rk:
            swap_in.append(j)
        else:
            h2o_evict.append(j)
    return {
        "h2o_keep": h2o_keep,
        "swap_out": swap_out,
        "swap_in": swap_in,
        "h2o_evict": h2o_evict,
    }


def _layer_arrays(layer: dict[str, Any]) -> dict[str, Any]:
    a_full = np.asarray(layer["a_full"], dtype=float)
    v_full = np.asarray(layer["v_full"], dtype=float)
    keep = np.asarray(layer["keep_mask"], dtype=bool)
    middle = [int(i) for i in layer["middle_indices"]]
    s_star = set(int(x) for x in layer.get("s_star_local") or [])
    chosen = set(int(x) for x in layer.get("chosen_local") or [])

    a_mid = a_full[middle] if middle else np.array([], dtype=float)
    v_mid = v_full[middle] if middle else np.array([], dtype=float)
    fates = _classify_middle_fates(len(middle), s_star, chosen)
    order = np.argsort(-a_mid) if len(a_mid) else np.array([], dtype=int)

    greed_a: float | None = None
    if s_star and len(a_mid):
        greed_a = float(min(a_mid[j] for j in s_star))

    return {
        "a_full": a_full,
        "v_full": v_full,
        "keep": keep,
        "middle": middle,
        "a_mid": a_mid,
        "v_mid": v_mid,
        "order": order,
        "s_star": s_star,
        "chosen": chosen,
        "fates": fates,
        "greed_a": greed_a,
        "sink_size": int(layer["sink_size"]),
        "local_size": int(layer["local_size"]),
        "seq_len": int(layer["seq_len"]),
    }


def _scatter_scale(a_mid: np.ndarray, v_mid: np.ndarray):
    """log1p(a) + middle min-max; plain middle min-max for v. Real data only."""
    eps = 1e-12
    if len(a_mid) == 0:
        z = lambda x: np.zeros_like(np.asarray(x, dtype=float))  # noqa: E731
        return z, z

    a_log = np.log1p(np.maximum(a_mid, 0.0))
    a_lo, a_hi = float(a_log.min()), float(a_log.max())
    v_lo, v_hi = float(v_mid.min()), float(v_mid.max())

    def norm_a(x):
        xl = np.log1p(np.maximum(np.asarray(x, dtype=float), 0.0))
        if a_hi - a_lo < eps:
            return np.zeros_like(xl)
        return (xl - a_lo) / (a_hi - a_lo)

    def norm_v(x):
        xv = np.asarray(x, dtype=float)
        if v_hi - v_lo < eps:
            return np.zeros_like(xv)
        return (xv - v_lo) / (v_hi - v_lo)

    return norm_a, norm_v


def plot_eviction_foam_layer(
    layer: dict[str, Any],
    *,
    sample_id: str,
    layer_idx: int,
    save_path: Path | str,
    alpha_l0: float = 0.7,
    dpi: int = 130,
) -> Path:
    """[A] zones · [B] dual fate · [B1]/[B2] a/v · [C] square four-fate scatter."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    stats = layer.get("stats") or {}
    delta_layer = float(stats.get("delta_layer", stats.get("delta", 0.9)))
    ndcg_final = float(stats.get("ndcg_final", stats.get("set_ndcg", 1.0)))
    mu_star = float(stats.get("mu_star", 0.0))
    swap_count = int(stats.get("swap_count", 0))
    keep_gini = float(stats.get("keep_gini", 0.0))

    data = _layer_arrays(layer)
    t = data["seq_len"]
    sink_size = data["sink_size"]
    local_size = data["local_size"]
    keep = data["keep"]
    n_mid = len(data["a_mid"])
    fates = data["fates"]

    # Fixed readable canvas — avoid ultra-wide figures that squash [C] / crop in lightbox
    fig_w, fig_h = 12.0, 17.0
    fig = plt.figure(figsize=(fig_w, fig_h))
    # Rows 0–3: strips; row 4: square scatter centered
    gs = fig.add_gridspec(
        5,
        3,
        height_ratios=[0.55, 1.35, 0.75, 0.75, 5.2],
        width_ratios=[0.18, 0.64, 0.18],
        hspace=0.55,
        wspace=0.05,
        left=0.07,
        right=0.98,
        top=0.94,
        bottom=0.04,
    )
    ax0 = fig.add_subplot(gs[0, :])
    ax_b = fig.add_subplot(gs[1, :])
    ax_a = fig.add_subplot(gs[2, :])
    ax_v = fig.add_subplot(gs[3, :])
    ax2 = fig.add_subplot(gs[4, 1])  # centered column → naturally nearer to square

    v_label = (
        f"v = {alpha_l0:.1f}·surf + {1 - alpha_l0:.1f}·vnorm"
        if layer_idx == 0
        else "v = vnorm"
    )
    fig.suptitle(
        f"{sample_id} · L{layer_idx:02d} · δ_floor={delta_layer:.2f} · NDCG={ndcg_final:.3f} · "
        f"μ*={mu_star:.3g} · swap={swap_count} · keep_gini={keep_gini:.3f}",
        fontsize=11,
        y=0.985,
    )

    # ── [A] zones ────────────────────────────────────────────────────────
    colors = []
    for i in range(t):
        if i < sink_size:
            colors.append(ZONE_SINK)
        elif i >= t - local_size:
            colors.append(ZONE_LOCAL)
        elif not keep[i]:
            colors.append(FATE_H2O_EVICT)
        else:
            colors.append(ZONE_MIDDLE_KEEP)
    zone_idx = _subsample_idx(t, MAX_ZONE_BARS)
    ax0.bar(
        np.arange(len(zone_idx)),
        np.ones(len(zone_idx)),
        color=[colors[i] for i in zone_idx],
        width=1.0,
        linewidth=0,
    )
    ax0.set_xlim(-0.5, len(zone_idx) - 0.5)
    ax0.set_yticks([])
    ax0.set_xlabel("token 位置（sink | middle | local）")
    ax0.set_title("[A] 全时序区位：sink(蓝) | middle 最终保留(米)/最终驱逐(红) | local(绿)")

    # Shared a↓ order
    order = data["order"]
    n_disp = 1
    order_d = np.array([], dtype=int)
    greed_x: float | None = None
    rho_txt = ""
    if n_mid > 0:
        disp_idx = _subsample_idx(len(order), MAX_MIDDLE_STRIP)
        order_d = order[disp_idx]
        n_disp = len(order_d)
        if data["s_star"]:
            star_ranks = [int(np.where(order == j)[0][0]) for j in data["s_star"]]
            cut_rank = max(star_ranks)
            greed_x = (cut_rank + 0.5) * (n_disp / max(len(order), 1))
        rho = _spearman(data["a_mid"], data["v_mid"])
        if rho is not None:
            rho_txt = f"Spearman(a,v)={rho:.3f}"

    power_a = PowerNorm(gamma=0.85, vmin=0.0, vmax=1.0)  # mild; avoid crushing to dark

    # ── [B] dual strip + 实际驱逐竖线（条码）+ 命运标记 ─────────────────
    # 不要 Attention greed 粉斜线区；要的是「最终被扔掉的 token」逐条竖线。
    if n_mid > 0:
        a_sorted = data["a_mid"][order_d]
        v_sorted = data["v_mid"][order_d]
        a_disp = _norm01_robust(a_sorted)
        v_disp = _norm01_robust(v_sorted)
        ax_b.imshow(
            a_disp[np.newaxis, :],
            aspect="auto",
            cmap=CMAP_A,
            norm=power_a,
            extent=(0, n_disp, 1, 2),
            interpolation="nearest",
            zorder=1,
        )
        ax_b.imshow(
            v_disp[np.newaxis, :],
            aspect="auto",
            cmap=CMAP_V,
            extent=(0, n_disp, 0, 1),
            interpolation="nearest",
            vmin=0,
            vmax=1,
            zorder=1,
        )

        pos_map = {int(j): int(pi) for pi, j in enumerate(order_d)}
        # 最终驱逐 = H2O∩RankKV 都扔 ∪ 后处理淘汰（swap_out）
        finally_evicted = set(fates["h2o_evict"]) | set(fates["swap_out"])
        evict_xs = np.asarray(
            [pos_map[j] + 0.5 for j in finally_evicted if j in pos_map],
            dtype=float,
        )
        if len(evict_xs) > 0:
            # 贯穿 a/v 双轨的红色驱逐线（条码）；线宽随密度略收，避免糊成一片
            lw = 0.55 if len(evict_xs) < 400 else (0.35 if len(evict_xs) < 900 else 0.22)
            ax_b.vlines(
                evict_xs,
                0.0,
                2.0,
                colors=FATE_H2O_EVICT,
                linewidths=lw,
                alpha=0.90,
                zorder=5,
            )

        for j in fates["h2o_keep"]:
            if j in pos_map:
                ax_b.plot(pos_map[j] + 0.5, 2.18, marker=".", color=FATE_H2O_KEEP, markersize=2.5, alpha=0.7, zorder=8)
        for j in fates["swap_out"]:
            if j in pos_map:
                ax_b.plot(pos_map[j] + 0.5, 2.32, marker="x", color=FATE_SWAP_OUT, markersize=5, markeredgewidth=1.2, zorder=8)
        for j in fates["swap_in"]:
            if j in pos_map:
                ax_b.plot(pos_map[j] + 0.5, 2.45, marker="*", color=FATE_SWAP_IN, markersize=7, zorder=8)

    ax_b.set_xlim(0, n_disp)
    ax_b.set_ylim(0, 2.55)
    ax_b.set_yticks([0.5, 1.5])
    ax_b.set_yticklabels(["v", "a"])
    ax_b.set_xticks([])
    ax_b.set_title(
        f"[B] 命运+实际驱逐线（按 a↓）：红竖线=最终被驱逐的 token · "
        f"紫×=后处理淘汰 · 金★=后处理救活 · {v_label}"
    )

    # ── [B1]/[B2] clean color strips ONLY（色域分布，无驱逐线）────────
    if n_mid > 0:
        a_sorted = data["a_mid"][order_d]
        v_sorted = data["v_mid"][order_d]
        ax_a.imshow(
            _norm01_robust(a_sorted)[np.newaxis, :],
            aspect="auto",
            cmap=CMAP_A,
            norm=power_a,
            extent=(0, n_disp, 0, 1),
            interpolation="nearest",
            zorder=1,
        )
        ax_v.imshow(
            _norm01_robust(v_sorted)[np.newaxis, :],
            aspect="auto",
            cmap=CMAP_V,
            extent=(0, n_disp, 0, 1),
            interpolation="nearest",
            vmin=0,
            vmax=1,
            zorder=1,
        )

    for ax, label in ((ax_a, "a"), (ax_v, "v")):
        ax.set_xlim(0, n_disp)
        ax.set_ylim(0, 1)
        ax.set_yticks([0.5])
        ax.set_yticklabels([label])
        ax.set_xticks([])

    ax_a.set_title(
        "[B1] 色域对照 · 仅 a（浅蓝深=高；无驱逐线）"
        + (f" · {rho_txt}" if rho_txt else "")
    )
    ax_v.set_title(
        "[B2] 色域对照 · 仅 v（浅紫深=高；与 B1 同序）— 专看 a–v 颜色是否同向"
    )
    ax_v.set_xlabel("middle 区 token（按 attention a 从高→低）")

    # ── [C] four-fate scatter — square aspect, no protected tokens ───────
    norm_a, norm_v = _scatter_scale(data["a_mid"], data["v_mid"])
    a_full = data["a_full"]
    v_full = data["v_full"]
    middle = data["middle"]

    def _scatter_group(
        global_indices: list[int],
        fate_key: str,
        *,
        size: float = 22,
        alpha: float = 0.75,
        z: int = 2,
        marker: str = "o",
    ) -> None:
        if not global_indices:
            return
        idx = np.asarray(global_indices, dtype=int)
        if len(idx) > MAX_SCATTER:
            idx = idx[_subsample_idx(len(idx), MAX_SCATTER)]
        xs = np.asarray(norm_a(a_full[idx]), dtype=float)
        ys = np.asarray(norm_v(v_full[idx]), dtype=float)
        ax2.scatter(
            xs,
            ys,
            c=FATE_COLORS[fate_key],
            s=size,
            alpha=alpha,
            edgecolors="none",
            marker=marker,
            zorder=z,
        )

    _scatter_group([middle[j] for j in fates["h2o_evict"]], "h2o_evict", size=12, alpha=0.40, z=1)
    _scatter_group([middle[j] for j in fates["h2o_keep"]], "h2o_keep", size=16, alpha=0.60, z=2)
    _scatter_group([middle[j] for j in fates["swap_out"]], "swap_out", size=40, alpha=0.9, z=3, marker="X")
    _scatter_group([middle[j] for j in fates["swap_in"]], "swap_in", size=46, alpha=0.95, z=4, marker="*")

    if data["greed_a"] is not None:
        greed_a_n = float(norm_a(data["greed_a"]))
        ax2.axvline(greed_a_n, color=GREED_LINE, linestyle="--", linewidth=2.0, alpha=0.95, zorder=6)
        ax2.axvspan(greed_a_n, 1.08, facecolor="#fecaca", alpha=0.18, zorder=0)
        ax2.text(
            min(max(greed_a_n + 0.02, 0.02), 0.68),
            0.98,
            "← Attention greed 驱逐线\n（H2O top-B 最低 a）",
            transform=ax2.get_xaxis_transform(),
            va="top",
            fontsize=8,
            color=GREED_LINE,
        )

    n_si, n_so = len(fates["swap_in"]), len(fates["swap_out"])
    n_hk, n_he = len(fates["h2o_keep"]), len(fates["h2o_evict"])
    ax2.text(
        0.02,
        0.98,
        f"高 a 低 v → 泡沫区\n救活 {n_si} · 淘汰 {n_so} · 原保留 {n_hk} · 原驱逐 {n_he}",
        transform=ax2.transAxes,
        va="top",
        fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8, edgecolor="none"),
    )
    ax2.set_xlabel("归一化 log(1+a)（middle 区真实标定）")
    ax2.set_ylabel("归一化 v（middle 区真实标定）")
    ax2.set_title("[C] 命运散点（仅 middle 四态）· 虚线=Attention greed 驱逐线")
    ax2.set_xlim(-0.05, 1.05)
    ax2.set_ylim(-0.05, 1.05)
    ax2.set_aspect("equal", adjustable="box")
    ax2.set_box_aspect(1)

    legend_handles = [
        mpatches.Patch(color=FATE_H2O_KEEP, label=f"原有保留（H2O∩RankKV）n={n_hk}"),
        mpatches.Patch(color=FATE_SWAP_OUT, label=f"后处理淘汰（H2O\\RankKV）n={n_so}"),
        mpatches.Patch(color=FATE_SWAP_IN, label=f"后处理救活（RankKV\\H2O）n={n_si}"),
        mpatches.Patch(color=FATE_H2O_EVICT, label=f"原有驱逐（两边都扔）n={n_he}"),
        Line2D([0], [0], color=GREED_LINE, linestyle="--", linewidth=2.0, label="Attention greed 驱逐线"),
    ]
    ax2.legend(handles=legend_handles, loc="lower right", fontsize=8, framealpha=0.92)

    fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return save_path


def plot_sample_figures(
    snapshot: dict[str, Any],
    *,
    picked_layers: list[dict[str, Any]],
    figures_dir: Path | str,
) -> list[Path]:
    sample_id = str(snapshot.get("sample_id", ""))
    layers = {int(k): v for k, v in (snapshot.get("layers") or {}).items()}
    out_paths: list[Path] = []
    fig_root = Path(figures_dir) / sample_id
    for pick in picked_layers:
        li = int(pick["layer_idx"])
        layer = layers.get(li)
        if layer is None:
            continue
        fname = figure_filename(float(pick["delta_layer"]), li)
        path = plot_eviction_foam_layer(
            layer,
            sample_id=sample_id,
            layer_idx=li,
            save_path=fig_root / fname,
        )
        out_paths.append(path)
    return out_paths
