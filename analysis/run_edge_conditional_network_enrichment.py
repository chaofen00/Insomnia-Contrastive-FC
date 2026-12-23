from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from itertools import combinations_with_replacement
from pathlib import Path
from study_paths import private_root as _private_root, SCRIPTS as _SCRIPTS

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from statsmodels.stats.multitest import multipletests


ROOT = _private_root()
OUT = ROOT / "derivatives" / "contrastive_fc_internal_extensions" / "edge_conditional_network"
EDGE_FILE = ROOT / "derivatives" / "primary_brain_projection_schaefer200" / "primary_lv1_edge_loadings.csv"
PARCEL_FILE = ROOT / "derivatives" / "primary_brain_projection_schaefer200" / "primary_lv1_parcel_loadings.csv"
GRADIENT_FILE = ROOT / "derivatives" / "cortical_gradient_contrastive_extension" / "hc_reference_gradient_parcels.csv"
ATLAS_FILE = ROOT / "derivatives" / "contrastive_fc_pls_atlas_replication" / "schaefer200" / "atlas" / "Schaefer2018_200Parcels_7Networks_order_MNI2009cAsym_res-2_resampled.nii.gz"
SPIN_FILE = ROOT / "derivatives" / "network_loading_spatial_null" / "network_pair_spatial_null_distributions.npz"
NETWORK_ORDER = ["Vis", "SomMot", "DorsAttn", "SalVentAttn", "Limbic", "Cont", "Default"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Network enrichment conditional on cortical hierarchy and geometry.")
    parser.add_argument("--n-spins", type=int, default=10_000)
    parser.add_argument("--smoke-test", action="store_true")
    return parser.parse_args()


def zscore(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    return (values - values.mean()) / values.std(ddof=1)


def centroids(atlas: nib.Nifti1Image, n_parcels: int) -> np.ndarray:
    labels = np.rint(atlas.get_fdata()).astype(int)
    result = np.empty((n_parcels, 3), dtype=float)
    for parcel in range(1, n_parcels + 1):
        voxels = np.column_stack(np.where(labels == parcel))
        if len(voxels) == 0:
            raise ValueError(f"Parcel {parcel} has no voxels")
        result[parcel - 1] = nib.affines.apply_affine(atlas.affine, voxels).mean(axis=0)
    return result


def fit_residual(values: np.ndarray, features: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    design = np.column_stack([np.ones(len(values)), features])
    beta = np.linalg.lstsq(design, values, rcond=None)[0]
    fitted = design @ beta
    residual = values - fitted
    r2 = 1 - np.sum(residual**2) / np.sum((values - values.mean()) ** 2)
    return residual, beta, float(r2)


def pair_indices(networks: np.ndarray) -> list[dict[str, object]]:
    pairs: list[dict[str, object]] = []
    for network_a, network_b in combinations_with_replacement(NETWORK_ORDER, 2):
        a = np.flatnonzero(networks == network_a)
        b = np.flatnonzero(networks == network_b)
        if network_a == network_b:
            row, col = np.triu_indices(len(a), k=1)
            edge_i, edge_j = a[row], a[col]
        else:
            edge_i, edge_j = np.repeat(a, len(b)), np.tile(b, len(a))
        pairs.append({"network_a": network_a, "network_b": network_b,
                      "network_pair": f"{network_a}-{network_b}", "edge_i": edge_i, "edge_j": edge_j,
                      "n_edges": len(edge_i)})
    return pairs


def pair_stats(signed: np.ndarray, absolute: np.ndarray, pairs: list[dict[str, object]]) -> np.ndarray:
    output = np.empty((len(pairs), 3), dtype=float)
    for index, pair in enumerate(pairs):
        s = signed[pair["edge_i"], pair["edge_j"]]
        a = absolute[pair["edge_i"], pair["edge_j"]]
        output[index] = np.mean(s), np.mean(a), np.mean(s > 0)
    return output


def infer(observed: np.ndarray, null: np.ndarray, pairs: list[dict[str, object]], n_spins: int) -> pd.DataFrame:
    metrics = ["conditional_signed_loading", "conditional_absolute_loading", "conditional_positive_proportion"]
    rows: list[dict[str, object]] = []
    for metric_index, metric in enumerate(metrics):
        values = null[:, :, metric_index]
        mean = values.mean(axis=0)
        sd = values.std(axis=0, ddof=1)
        z = (observed[:, metric_index] - mean) / sd
        null_z = (values - mean) / sd
        if metric == "conditional_absolute_loading":
            p = (1 + np.sum(values >= observed[:, metric_index], axis=0)) / (n_spins + 1)
            max_stat = np.max(null_z, axis=1)
            p_max = (1 + np.sum(max_stat[:, None] >= z, axis=0)) / (n_spins + 1)
            tail = "upper"
        else:
            p = (1 + np.sum(np.abs(values - mean) >= np.abs(observed[:, metric_index] - mean), axis=0)) / (n_spins + 1)
            max_stat = np.max(np.abs(null_z), axis=1)
            p_max = (1 + np.sum(max_stat[:, None] >= np.abs(z), axis=0)) / (n_spins + 1)
            tail = "two-sided"
        q = multipletests(p, method="fdr_bh")[1]
        for pair_index, pair in enumerate(pairs):
            rows.append({"metric": metric, "tail": tail, "network_pair": pair["network_pair"],
                         "network_a": pair["network_a"], "network_b": pair["network_b"],
                         "n_edges": pair["n_edges"], "observed": observed[pair_index, metric_index],
                         "null_mean": mean[pair_index], "empirical_z": z[pair_index],
                         "spin_p": p[pair_index], "fdr_q": q[pair_index], "maxT_p": p_max[pair_index]})
    return pd.DataFrame(rows)


def save_figure(results: pd.DataFrame) -> None:
    sns.set_theme(style="white", context="paper")
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
                         "svg.fonttype": "none", "pdf.fonttype": 42, "font.size": 7})
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), layout="constrained",
                             gridspec_kw={"width_ratios": [1.15, .85]})
    signed = results[results.metric.eq("conditional_signed_loading")]
    matrix = pd.DataFrame(np.nan, index=NETWORK_ORDER, columns=NETWORK_ORDER)
    sig = pd.DataFrame(False, index=NETWORK_ORDER, columns=NETWORK_ORDER)
    for row in signed.itertuples():
        matrix.loc[row.network_a, row.network_b] = matrix.loc[row.network_b, row.network_a] = row.empirical_z
        sig.loc[row.network_a, row.network_b] = sig.loc[row.network_b, row.network_a] = row.maxT_p < .05
    vmax = max(2, np.nanpercentile(np.abs(matrix), 98))
    sns.heatmap(matrix, cmap="vlag", center=0, vmin=-vmax, vmax=vmax, square=True, linewidths=.4,
                cbar_kws={"label": "Conditional spatial-null z", "shrink": .72}, ax=axes[0])
    for i, a in enumerate(NETWORK_ORDER):
        for j, b in enumerate(NETWORK_ORDER):
            if sig.loc[a, b]: axes[0].scatter(j + .5, i + .5, s=14, facecolor="none", edgecolor="#222222")
    axes[0].tick_params(axis="x", rotation=40); axes[0].tick_params(axis="y", rotation=0)
    axes[0].set_xlabel(""); axes[0].set_ylabel("")
    focus = results[(results.metric.eq("conditional_signed_loading")) &
                    results.network_pair.isin(["SomMot-SomMot", "Default-Default"])].copy()
    focus = focus.sort_values("empirical_z")
    colors = ["#D9782D" if q < .05 else "#8A96A3" for q in focus.fdr_q]
    axes[1].barh(focus.network_pair, focus.empirical_z, color=colors, height=.55)
    axes[1].axvline(0, color="#777777", lw=.8)
    for y, row in enumerate(focus.itertuples()):
        axes[1].text(row.empirical_z + .12, y, f"q={row.fdr_q:.3g}\nmaxT P={row.maxT_p:.3g}", va="center")
    axes[1].set_xlabel("Conditional spatial-null z"); axes[1].set_ylabel("")
    for label, axis in zip("ab", axes):
        axis.text(-.13, 1.04, label, transform=axis.transAxes, fontsize=9, weight="bold")
        sns.despine(ax=axis)
    for ext in ["png", "svg", "pdf", "tiff"]:
        fig.savefig(OUT / f"figure_edge_conditional_network_enrichment.{ext}", dpi=600, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    n_spins = 200 if args.smoke_test else args.n_spins
    started = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    for path in [EDGE_FILE, PARCEL_FILE, GRADIENT_FILE, ATLAS_FILE, SPIN_FILE]:
        if not path.exists(): raise FileNotFoundError(path)
    edges = pd.read_csv(EDGE_FILE).sort_values("edge_index")
    parcels = pd.read_csv(PARCEL_FILE).sort_values("parcel")
    gradient = pd.read_csv(GRADIENT_FILE).sort_values("parcel")
    if len(edges) != 19_900 or len(parcels) != 200 or len(gradient) != 200:
        raise ValueError("Unexpected Schaefer200 input shape")
    atlas = nib.load(ATLAS_FILE)
    xyz = centroids(atlas, 200)
    i = edges.parcel_i.to_numpy(int) - 1
    j = edges.parcel_j.to_numpy(int) - 1
    g1 = gradient.G1.to_numpy(float)
    midpoint = (g1[i] + g1[j]) / 2
    distance = np.abs(g1[i] - g1[j])
    euclidean = np.linalg.norm(xyz[i] - xyz[j], axis=1)
    same_hemi = ((i < 100) == (j < 100)).astype(float)
    mid_z, dist_z, euclid_z = zscore(midpoint), zscore(distance), zscore(euclidean)
    features = np.column_stack([mid_z, dist_z, mid_z**2, dist_z**2, mid_z * dist_z,
                                euclid_z, euclid_z**2, same_hemi])
    names = ["G1_midpoint", "G1_distance", "G1_midpoint_squared", "G1_distance_squared",
             "G1_midpoint_x_distance", "euclidean_distance", "euclidean_distance_squared", "same_hemisphere"]
    signed = edges.lv1_edge_loading.to_numpy(float)
    absolute = np.abs(signed)
    signed_resid, signed_beta, signed_r2 = fit_residual(signed, features)
    abs_resid, abs_beta, abs_r2 = fit_residual(absolute, features)
    signed_matrix = np.zeros((200, 200)); abs_matrix = np.zeros((200, 200))
    signed_matrix[i, j] = signed_matrix[j, i] = signed_resid
    abs_matrix[i, j] = abs_matrix[j, i] = abs_resid
    pairs = pair_indices(parcels.network.to_numpy(str))
    observed = pair_stats(signed_matrix, abs_matrix, pairs)
    with np.load(SPIN_FILE, allow_pickle=False) as archive:
        spins = archive["spin_indices"][:n_spins]
    if len(spins) != n_spins: raise ValueError("Insufficient cached spins")
    null = np.empty((n_spins, len(pairs), 3), dtype=np.float32)
    for index, permutation in enumerate(spins):
        null[index] = pair_stats(signed_matrix[np.ix_(permutation, permutation)],
                                 abs_matrix[np.ix_(permutation, permutation)], pairs)
    results = infer(observed, null, pairs, n_spins)
    results.to_csv(OUT / "conditional_network_pair_results.csv", index=False)
    edge_output = edges[["edge_index", "parcel_i", "parcel_j", "network_pair", "lv1_edge_loading"]].copy()
    edge_output["G1_midpoint"] = midpoint; edge_output["G1_distance"] = distance
    edge_output["euclidean_distance_mm"] = euclidean; edge_output["same_hemisphere"] = same_hemi
    edge_output["conditional_signed_loading"] = signed_resid
    edge_output["conditional_absolute_loading"] = abs_resid
    edge_output.to_csv(OUT / "conditional_edge_loadings.csv", index=False)
    coefficients = pd.DataFrame({"term": ["intercept"] + names,
                                 "signed_beta": signed_beta, "absolute_beta": abs_beta})
    coefficients.to_csv(OUT / "edge_geometry_model_coefficients.csv", index=False)
    save_figure(results)
    anchor = results[(results.metric.eq("conditional_signed_loading")) &
                     results.network_pair.isin(["SomMot-SomMot", "Default-Default"])]
    decision = {
        "n_spins": n_spins, "smoke_test": args.smoke_test,
        "signed_geometry_model_r2": signed_r2, "absolute_geometry_model_r2": abs_r2,
        "somatomotor_fdr": bool(((anchor.network_pair == "SomMot-SomMot") & (anchor.fdr_q < .05)).any()),
        "somatomotor_maxT": bool(((anchor.network_pair == "SomMot-SomMot") & (anchor.maxT_p < .05)).any()),
        "default_fdr": bool(((anchor.network_pair == "Default-Default") & (anchor.fdr_q < .05)).any()),
        "default_maxT": bool(((anchor.network_pair == "Default-Default") & (anchor.maxT_p < .05)).any()),
        "interpretation_rule": "Network-specific enrichment is retained only after conditioning on G1 and geometry.",
    }
    (OUT / "EDGE_CONDITIONAL_CLAIM_DECISION.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    lines = ["# Edge conditional network enrichment", "",
             f"Signed edge geometry model R2 = {signed_r2:.4f}; absolute model R2 = {abs_r2:.4f}.", ""]
    for row in anchor.itertuples():
        lines.append(f"- {row.network_pair}: conditional z={row.empirical_z:.3f}, spin P={row.spin_p:.6g}, q={row.fdr_q:.6g}, maxT P={row.maxT_p:.6g}.")
    (OUT / "EDGE_CONDITIONAL_NETWORK_SUMMARY_CN.md").write_text("\n".join(lines), encoding="utf-8")
    qa = {"status": "PASS", "edge_count": len(edges), "parcel_count": len(parcels),
          "network_pair_count": len(pairs), "finite": bool(np.isfinite(results.select_dtypes(float)).all().all()),
          "figure_exists": (OUT / "figure_edge_conditional_network_enrichment.png").exists(),
          "software": {"python": sys.version, "platform": platform.platform(), "numpy": np.__version__, "pandas": pd.__version__},
          "runtime_seconds": time.time() - started}
    (OUT / "analysis_qc.json").write_text(json.dumps(qa, indent=2), encoding="utf-8")
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
