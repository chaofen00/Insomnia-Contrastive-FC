#!/usr/bin/env python
"""Decompose frozen cross-atlas thalamic effects into hierarchy and network terms."""

from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path
from study_paths import private_root as _private_root, SCRIPTS as _SCRIPTS

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


ROOT = _private_root()
THAL = ROOT / "derivatives" / "thalamocortical_gating_aal3_morel"
HIER = ROOT / "derivatives" / "hierarchical_circuit_extension"
OUT = ROOT / "derivatives" / "contrastive_fc_internal_extensions" / "thalamic_conditional_decomposition"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 20260813
N_PERM = 10000
BRAIN = "brain_score_schaefer200_default_gsr_low_motion_cpc10"
COVS = ["age", "female", "Education_years", "mean_fd"]
NETWORKS = ["Vis", "SomMot", "DorsAttn", "SalVentAttn", "Limbic", "Cont", "Default"]

mpl.rcParams.update({"font.family": "Arial", "font.size": 8, "axes.titlesize": 9,
                     "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "axes.linewidth": 0.7, "svg.fonttype": "none", "pdf.fonttype": 42})
COLORS = {"network": "#355C7D", "gcc": "#D97732", "grey": "#8A929A", "light": "#EEF1F4"}


def require(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def zsafe(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, float)
    sd = np.std(x, ddof=1)
    if not np.isfinite(sd) or sd <= 0:
        raise ValueError("Constant/non-finite variable")
    return (x - np.mean(x)) / sd


def design(*columns: np.ndarray) -> np.ndarray:
    return np.column_stack([np.ones(len(columns[0]))] + [np.asarray(x, float) for x in columns])


def residual(y: np.ndarray, c: np.ndarray) -> np.ndarray:
    return y - c @ np.linalg.lstsq(c, y, rcond=None)[0]


def r2(y: np.ndarray, x: np.ndarray) -> float:
    fit = x @ np.linalg.lstsq(x, y, rcond=None)[0]
    return float(1 - np.sum((y - fit) ** 2) / np.sum((y - y.mean()) ** 2))


def partial_r(y: np.ndarray, x: np.ndarray, controls: np.ndarray) -> float:
    yr = residual(y, controls)
    xr = residual(x, controls)
    return float(np.corrcoef(yr, xr)[0, 1])


def bh_fdr(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float)
    order = np.argsort(p)
    ranked = p[order]
    q = np.minimum.accumulate((ranked * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
    out = np.empty_like(q)
    out[order] = np.clip(q, 0, 1)
    return out


def family_features(atlas: str, data: pd.DataFrame, qc: pd.DataFrame) -> pd.DataFrame:
    out = data[["subject_id"]].copy()
    mapping = qc.loc[(qc.atlas.eq(atlas)) & (qc.included.astype(str).str.lower().eq("true")), ["nucleus", "family"]]
    for family, subset in mapping.groupby("family"):
        nuclei = subset.nucleus.tolist()
        for network in NETWORKS:
            cols = [f"TCFC_{n}__{network}" for n in nuclei if f"TCFC_{n}__{network}" in data]
            if cols:
                out[f"FAMILY_{family}__{network}"] = data[cols].mean(axis=1)
    return out


def freedman_lane(y: np.ndarray, predictor: np.ndarray, controls: np.ndarray,
                  permutations: np.ndarray) -> tuple[float, np.ndarray, float, float]:
    """Return observed partial r, null partial r, incremental R2, analytic p."""
    yr = residual(y, controls)
    xr = residual(predictor, controls)
    obs = float(np.corrcoef(yr, xr)[0, 1])
    dof = len(y) - controls.shape[1] - 1
    tval = obs * np.sqrt(dof / max(1e-12, 1 - obs * obs))
    analytic = float(2 * stats.t.sf(abs(tval), dof))
    reduced_fit = y - yr
    ystar = reduced_fit[:, None] + yr[permutations.T]
    beta = np.linalg.lstsq(controls, ystar, rcond=None)[0]
    ystar_r = ystar - controls @ beta
    xr_c = xr - xr.mean()
    ystar_r -= ystar_r.mean(axis=0, keepdims=True)
    null = (xr_c @ ystar_r) / np.sqrt(np.dot(xr_c, xr_c) * np.sum(ystar_r * ystar_r, axis=0))
    full = np.column_stack([controls, predictor])
    delta = r2(y, full) - r2(y, controls)
    return obs, np.asarray(null), float(delta), analytic


def save_figure(fig: plt.Figure, stem: str) -> None:
    for ext in ("png", "svg", "pdf", "tiff"):
        fig.savefig(OUT / f"{stem}.{ext}", dpi=600 if ext in ("png", "tiff") else None,
                    bbox_inches="tight", facecolor="white")


def main() -> None:
    started = time.time()
    convergence = pd.read_csv(require(THAL / "cross_atlas_family_convergence.csv"))
    frozen = convergence.loc[convergence.combined_q < 0.05, ["family", "network", "partial_r_aal3", "partial_r_morel", "combined_q"]].copy()
    if len(frozen) != 9:
        raise ValueError(f"Expected 9 frozen cross-atlas features, got {len(frozen)}")
    qc = pd.read_csv(require(THAL / "bilateral_nucleus_qc.csv"))
    gcc = pd.read_csv(require(HIER / "subject_thalamic_gradient_coupling.csv"))
    rng = np.random.default_rng(SEED)
    permutations = np.vstack([rng.permutation(90) for _ in range(N_PERM)])

    all_rows = []
    null_network = []
    null_gcc = []
    reconstructed = []
    for atlas in ("aal3", "morel"):
        raw = pd.read_csv(require(THAL / "connectivity" / f"{atlas}_subject_network_fc.csv"))
        family = family_features(atlas, raw, qc)
        clinical = pd.read_csv(require(THAL / f"{atlas}_analysis_dataset_low_motion.csv"))
        base = clinical[["subject_id", BRAIN] + COVS].merge(family, on="subject_id", how="inner")
        gcc_col = f"gcc_{atlas}"
        gcc_wide = gcc[["subject_id", "family", gcc_col]].drop_duplicates()
        for _, target in frozen.iterrows():
            fam, net = target.family, target.network
            frame = base.merge(gcc_wide.loc[gcc_wide.family.eq(fam), ["subject_id", gcc_col]], on="subject_id", how="inner")
            network_col = f"FAMILY_{fam}__{net}"
            other_cols = [f"FAMILY_{fam}__{n}" for n in NETWORKS if n != net and f"FAMILY_{fam}__{n}" in frame]
            if network_col not in frame or len(other_cols) != 6:
                raise KeyError(f"Missing family network columns for {atlas} {fam} {net}")
            frame = frame.dropna(subset=[BRAIN, gcc_col, network_col] + COVS + other_cols).sort_values("subject_id")
            if len(frame) != 90:
                raise ValueError(f"Expected n=90 for {atlas} {fam}-{net}, got {len(frame)}")
            y = zsafe(frame[BRAIN].to_numpy())
            cov = np.column_stack([zsafe(frame[c].to_numpy()) if c != "female" else frame[c].to_numpy(float) for c in COVS])
            net_x = zsafe(frame[network_col].to_numpy())
            global_other = zsafe(frame[other_cols].mean(axis=1).to_numpy())
            gcc_x = zsafe(frame[gcc_col].to_numpy())

            simple_controls = design(*[cov[:, i] for i in range(cov.shape[1])])
            simple = partial_r(y, net_x, simple_controls)
            expected = float(target[f"partial_r_{atlas}"])
            reconstructed.append({"atlas": atlas, "family": fam, "network": net,
                                  "expected_partial_r": expected, "reconstructed_partial_r": simple,
                                  "absolute_error": abs(simple - expected)})

            hierarchy_controls = design(*[cov[:, i] for i in range(cov.shape[1])], gcc_x, global_other)
            net_r, net_null, net_delta, net_p_analytic = freedman_lane(y, net_x, hierarchy_controls, permutations)
            network_controls = design(*[cov[:, i] for i in range(cov.shape[1])], global_other, net_x)
            gcc_r, gcc_null_values, gcc_delta, gcc_p_analytic = freedman_lane(y, gcc_x, network_controls, permutations)
            null_network.append(np.abs(net_null))
            null_gcc.append(np.abs(gcc_null_values))
            all_rows.append({
                "atlas": atlas, "family": fam, "network": net, "n": len(frame),
                "original_partial_r": simple,
                "network_partial_r_given_gcc_and_global_other": net_r,
                "network_incremental_r2": net_delta,
                "network_analytic_p": net_p_analytic,
                "network_permutation_p": (1 + np.sum(np.abs(net_null) >= abs(net_r))) / (N_PERM + 1),
                "gcc_partial_r_given_network_and_global_other": gcc_r,
                "gcc_incremental_r2": gcc_delta,
                "gcc_analytic_p": gcc_p_analytic,
                "gcc_permutation_p": (1 + np.sum(np.abs(gcc_null_values) >= abs(gcc_r))) / (N_PERM + 1),
                "network_to_gcc_abs_effect_ratio": abs(net_r) / max(abs(gcc_r), 1e-12),
            })

    results = pd.DataFrame(all_rows)
    null_network_arr = np.vstack(null_network)
    null_gcc_arr = np.vstack(null_gcc)
    max_network = null_network_arr.max(axis=0)
    max_gcc = null_gcc_arr.max(axis=0)
    results["network_joint_maxT_p"] = [(1 + np.sum(max_network >= abs(r))) / (N_PERM + 1)
                                        for r in results.network_partial_r_given_gcc_and_global_other]
    results["gcc_joint_maxT_p"] = [(1 + np.sum(max_gcc >= abs(r))) / (N_PERM + 1)
                                    for r in results.gcc_partial_r_given_network_and_global_other]
    results["network_q_within_atlas"] = np.nan
    results["gcc_q_within_atlas"] = np.nan
    for atlas in ("aal3", "morel"):
        idx = results.index[results.atlas.eq(atlas)]
        results.loc[idx, "network_q_within_atlas"] = bh_fdr(results.loc[idx, "network_permutation_p"].to_numpy())
        results.loc[idx, "gcc_q_within_atlas"] = bh_fdr(results.loc[idx, "gcc_permutation_p"].to_numpy())

    results.to_csv(OUT / "thalamic_hierarchy_network_conditional_results.csv", index=False, encoding="utf-8-sig")
    rec = pd.DataFrame(reconstructed)
    rec.to_csv(OUT / "reconstruction_qc.csv", index=False, encoding="utf-8-sig")
    np.savez_compressed(OUT / "conditional_permutation_nulls.npz", network_abs_partial_r=null_network_arr,
                        gcc_abs_partial_r=null_gcc_arr)

    paired = results.pivot(index=["family", "network"], columns="atlas")
    convergence_rows = []
    for fam, net in frozen[["family", "network"]].itertuples(index=False):
        sub = results.loc[results.family.eq(fam) & results.network.eq(net)].set_index("atlas")
        convergence_rows.append({
            "family": fam, "network": net,
            "network_same_direction": bool(np.sign(sub.loc["aal3", "network_partial_r_given_gcc_and_global_other"]) == np.sign(sub.loc["morel", "network_partial_r_given_gcc_and_global_other"])),
            "gcc_same_direction": bool(np.sign(sub.loc["aal3", "gcc_partial_r_given_network_and_global_other"]) == np.sign(sub.loc["morel", "gcc_partial_r_given_network_and_global_other"])),
            "network_fdr_both": bool((sub.network_q_within_atlas < 0.05).all()),
            "gcc_fdr_both": bool((sub.gcc_q_within_atlas < 0.05).all()),
            "network_maxT_any": bool((sub.network_joint_maxT_p < 0.05).any()),
            "gcc_maxT_any": bool((sub.gcc_joint_maxT_p < 0.05).any()),
        })
    conv = pd.DataFrame(convergence_rows)
    conv.to_csv(OUT / "cross_atlas_conditional_convergence.csv", index=False, encoding="utf-8-sig")

    decision = {
        "frozen_feature_count": 9,
        "network_fdr_surviving_aal3": int(((results.atlas == "aal3") & (results.network_q_within_atlas < 0.05)).sum()),
        "network_fdr_surviving_morel": int(((results.atlas == "morel") & (results.network_q_within_atlas < 0.05)).sum()),
        "network_joint_maxT_surviving": int((results.network_joint_maxT_p < 0.05).sum()),
        "gcc_fdr_surviving_aal3": int(((results.atlas == "aal3") & (results.gcc_q_within_atlas < 0.05)).sum()),
        "gcc_fdr_surviving_morel": int(((results.atlas == "morel") & (results.gcc_q_within_atlas < 0.05)).sum()),
        "gcc_joint_maxT_surviving": int((results.gcc_joint_maxT_p < 0.05).sum()),
        "max_reconstruction_error": float(rec.absolute_error.max()),
    }
    decision["network_specific_component_retained"] = bool(decision["network_joint_maxT_surviving"] > 0)
    decision["hierarchy_component_retained"] = bool(decision["gcc_joint_maxT_surviving"] > 0)
    (OUT / "THALAMIC_DECOMPOSITION_DECISION.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")

    fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.5), facecolor="white")
    for ax, atlas in zip(axes[0], ("aal3", "morel")):
        sub = results.loc[results.atlas.eq(atlas)].copy()
        sub["label"] = sub.family.str.replace("_", " ") + " - " + sub.network
        sub = sub.sort_values("original_partial_r")
        y = np.arange(len(sub))
        ax.plot(sub.original_partial_r, y, "o", color=COLORS["grey"], label="Original")
        ax.plot(sub.network_partial_r_given_gcc_and_global_other, y, "o", color=COLORS["network"], label="Network | GCC + global")
        for yi, a, b in zip(y, sub.original_partial_r, sub.network_partial_r_given_gcc_and_global_other):
            ax.plot([a, b], [yi, yi], color="#CBD0D5", lw=0.8, zorder=0)
        ax.axvline(0, color="#60666C", lw=0.7)
        ax.set_yticks(y, sub.label)
        ax.set_xlabel("Partial r with primary brain score")
        ax.set_title(atlas.upper())
        ax.legend(frameon=False, fontsize=7, loc="lower right")
        ax.spines[["top", "right"]].set_visible(False)
    ax = axes[1, 0]
    plot = results.copy()
    plot["label"] = plot.family.str.replace("_", " ") + " - " + plot.network + " (" + plot.atlas.str.upper() + ")"
    plot = plot.sort_values("network_incremental_r2")
    y = np.arange(len(plot))
    ax.barh(y - 0.18, plot.network_incremental_r2, height=0.34, color=COLORS["network"], label="Network incremental R2")
    ax.barh(y + 0.18, plot.gcc_incremental_r2, height=0.34, color=COLORS["gcc"], label="GCC incremental R2")
    ax.set_yticks(y, plot.label, fontsize=6)
    ax.set_xlabel("Incremental R2")
    ax.legend(frameon=False, fontsize=7)
    ax.spines[["top", "right"]].set_visible(False)
    ax = axes[1, 1]
    summary = results.groupby("atlas").agg(network=("network_partial_r_given_gcc_and_global_other", lambda x: np.median(np.abs(x))),
                                             gcc=("gcc_partial_r_given_network_and_global_other", lambda x: np.median(np.abs(x)))).reset_index()
    x = np.arange(len(summary))
    ax.bar(x - 0.18, summary.network, width=0.36, color=COLORS["network"], label="Network | GCC")
    ax.bar(x + 0.18, summary.gcc, width=0.36, color=COLORS["gcc"], label="GCC | network")
    ax.set_xticks(x, summary.atlas.str.upper())
    ax.set_ylabel("Median absolute partial r")
    ax.set_title("Conditional contribution summary")
    ax.legend(frameon=False, fontsize=7)
    ax.spines[["top", "right"]].set_visible(False)
    for label, ax in zip("abcd", axes.flat):
        ax.text(-0.12, 1.05, label, transform=ax.transAxes, fontsize=11, fontweight="bold", va="top")
    fig.tight_layout()
    save_figure(fig, "figure_thalamic_hierarchy_network_decomposition")
    plt.close(fig)

    report = f"""# 丘脑层级耦合与网络特异连接条件分解\n\n""" \
             f"分析冻结于既有跨模板合并 FDR 的 9 个 family-network 结果，主样本 n=90，置换 {N_PERM} 次。\n\n" \
             f"控制 GCC 与同一家族其余六个网络平均 FC 后，网络项在 AAL3 有 {decision['network_fdr_surviving_aal3']} 条、Morel 有 {decision['network_fdr_surviving_morel']} 条通过各模板 FDR，联合 maxT 有 {decision['network_joint_maxT_surviving']} 条。\n\n" \
             f"控制具体网络与其余网络平均 FC 后，GCC 项在 AAL3 有 {decision['gcc_fdr_surviving_aal3']} 条、Morel 有 {decision['gcc_fdr_surviving_morel']} 条通过各模板 FDR，联合 maxT 有 {decision['gcc_joint_maxT_surviving']} 条。\n\n" \
             f"因此，网络特异成分={'保留' if decision['network_specific_component_retained'] else '未保留'}；层级耦合成分={'保留' if decision['hierarchy_component_retained'] else '未保留'}。\n"
    (OUT / "THALAMIC_HIERARCHY_NETWORK_DECOMPOSITION_SUMMARY_CN.md").write_text(report, encoding="utf-8")
    qa = {"status": "PASS" if decision["max_reconstruction_error"] < 5e-6 else "FAIL",
          "n_results": len(results), "n_permutations": N_PERM,
          "all_finite": bool(np.isfinite(results.select_dtypes(include=[np.number])).all().all()),
          "runtime_seconds": time.time() - started, "python": sys.version, "platform": platform.platform()}
    (OUT / "analysis_qc.json").write_text(json.dumps(qa, indent=2), encoding="utf-8")
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
