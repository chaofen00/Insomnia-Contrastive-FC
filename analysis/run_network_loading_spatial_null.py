from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import datetime
from itertools import combinations_with_replacement
from pathlib import Path
from study_paths import private_root as _private_root, SCRIPTS as _SCRIPTS

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from brainspace.datasets import load_conte69, load_parcellation
from brainspace.null_models import SpinPermutations
from scipy import stats
from statsmodels.stats.multitest import multipletests


ROOT = _private_root()
EDGE_FILE = ROOT / "derivatives" / "primary_brain_projection_schaefer200" / "primary_lv1_edge_loadings.csv"
PARCEL_FILE = ROOT / "derivatives" / "primary_brain_projection_schaefer200" / "primary_lv1_parcel_loadings.csv"
OUT_DIR = ROOT / "derivatives" / "network_loading_spatial_null"

NETWORK_ORDER = ["Vis", "SomMot", "DorsAttn", "SalVentAttn", "Limbic", "Cont", "Default"]
SEED = 20260813


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Spatial-spin null test for Schaefer200 network-pair loadings.")
    parser.add_argument("--n-spins", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=SEED)
    return parser.parse_args()


def require_inputs() -> None:
    missing = [str(path) for path in (EDGE_FILE, PARCEL_FILE) if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing required input(s):\n" + "\n".join(missing))


def parcel_centroids() -> tuple[np.ndarray, np.ndarray]:
    sphere_lh, sphere_rh = load_conte69(as_sphere=True, with_normals=False, join=False)
    labels_lh, labels_rh = load_parcellation("schaefer", scale=200, join=False)

    def centroids(points: np.ndarray, labels: np.ndarray, parcel_ids: np.ndarray) -> np.ndarray:
        result = []
        for parcel_id in parcel_ids:
            vertices = points[labels == parcel_id]
            if vertices.size == 0:
                raise ValueError(f"No surface vertices found for parcel {parcel_id}.")
            center = np.mean(vertices, axis=0)
            result.append(center / np.linalg.norm(center))
        return np.asarray(result, dtype=float)

    return (
        centroids(np.asarray(sphere_lh.Points), np.asarray(labels_lh), np.arange(1, 101)),
        centroids(np.asarray(sphere_rh.Points), np.asarray(labels_rh), np.arange(101, 201)),
    )


def load_edge_matrix() -> tuple[np.ndarray, pd.DataFrame]:
    edges = pd.read_csv(EDGE_FILE)
    parcels = pd.read_csv(PARCEL_FILE).sort_values("parcel").reset_index(drop=True)
    if len(edges) != 19_900:
        raise ValueError(f"Expected 19,900 edges, found {len(edges):,}.")
    if len(parcels) != 200 or parcels["parcel"].tolist() != list(range(1, 201)):
        raise ValueError("Parcel metadata must contain parcels 1 through 200 exactly once.")
    unknown = sorted(set(parcels["network"]) - set(NETWORK_ORDER))
    if unknown:
        raise ValueError(f"Unexpected network labels: {unknown}")

    matrix = np.zeros((200, 200), dtype=float)
    i = edges["parcel_i"].to_numpy(dtype=int) - 1
    j = edges["parcel_j"].to_numpy(dtype=int) - 1
    values = edges["lv1_edge_loading"].to_numpy(dtype=float)
    matrix[i, j] = values
    matrix[j, i] = values
    if not np.allclose(matrix, matrix.T):
        raise AssertionError("Edge-loading matrix is not symmetric.")
    return matrix, parcels


def make_pair_indices(networks: np.ndarray) -> list[dict[str, object]]:
    pairs: list[dict[str, object]] = []
    for network_a, network_b in combinations_with_replacement(NETWORK_ORDER, 2):
        idx_a = np.flatnonzero(networks == network_a)
        idx_b = np.flatnonzero(networks == network_b)
        if network_a == network_b:
            row, col = np.triu_indices(len(idx_a), k=1)
            edge_i, edge_j = idx_a[row], idx_a[col]
        else:
            edge_i = np.repeat(idx_a, len(idx_b))
            edge_j = np.tile(idx_b, len(idx_a))
        pairs.append(
            {
                "network_a": network_a,
                "network_b": network_b,
                "network_pair": f"{network_a}-{network_b}",
                "edge_i": edge_i,
                "edge_j": edge_j,
                "n_edges": len(edge_i),
            }
        )
    return pairs


def pair_statistics(matrix: np.ndarray, pairs: list[dict[str, object]]) -> np.ndarray:
    result = np.empty((len(pairs), 3), dtype=float)
    for pair_index, pair in enumerate(pairs):
        values = matrix[pair["edge_i"], pair["edge_j"]]
        result[pair_index] = (np.mean(values), np.mean(np.abs(values)), np.mean(values > 0))
    return result


def generate_spin_indices(n_spins: int, seed: int) -> np.ndarray:
    points_lh, points_rh = parcel_centroids()
    spinner = SpinPermutations(unique=True, n_rep=n_spins, random_state=seed)
    spinner.fit(points_lh, points_rh=points_rh)
    randomized_lh, randomized_rh = spinner.randomize(np.arange(100), np.arange(100, 200))
    indices = np.hstack([randomized_lh, randomized_rh]).astype(int)
    if indices.shape != (n_spins, 200):
        raise AssertionError(f"Unexpected spin-index shape: {indices.shape}")
    expected_lh = set(range(100))
    expected_rh = set(range(100, 200))
    for row in indices:
        if set(row[:100]) != expected_lh or set(row[100:]) != expected_rh:
            raise AssertionError("A spin is not a hemisphere-preserving parcel permutation.")
    return indices


def empirical_results(
    observed: np.ndarray, null: np.ndarray, pairs: list[dict[str, object]], n_spins: int
) -> pd.DataFrame:
    metric_names = ["mean_signed_loading", "mean_absolute_loading", "positive_edge_proportion"]
    rows: list[dict[str, object]] = []
    for metric_index, metric in enumerate(metric_names):
        null_metric = null[:, :, metric_index]
        null_mean = null_metric.mean(axis=0)
        null_sd = null_metric.std(axis=0, ddof=1)
        null_sd = np.where(null_sd > 0, null_sd, np.nan)
        observed_z = (observed[:, metric_index] - null_mean) / null_sd
        null_z = (null_metric - null_mean) / null_sd

        if metric == "mean_absolute_loading":
            p_raw = (1 + np.sum(null_metric >= observed[:, metric_index], axis=0)) / (n_spins + 1)
            max_stat = np.nanmax(null_z, axis=1)
            p_max_t = (1 + np.sum(max_stat[:, None] >= observed_z[None, :], axis=0)) / (n_spins + 1)
            tail = "upper"
        else:
            observed_distance = np.abs(observed[:, metric_index] - null_mean)
            null_distance = np.abs(null_metric - null_mean)
            p_raw = (1 + np.sum(null_distance >= observed_distance, axis=0)) / (n_spins + 1)
            max_stat = np.nanmax(np.abs(null_z), axis=1)
            p_max_t = (1 + np.sum(max_stat[:, None] >= np.abs(observed_z)[None, :], axis=0)) / (n_spins + 1)
            tail = "two-sided"

        q_fdr = multipletests(p_raw, method="fdr_bh")[1]
        for pair_index, pair in enumerate(pairs):
            rows.append(
                {
                    "metric": metric,
                    "tail": tail,
                    "network_a": pair["network_a"],
                    "network_b": pair["network_b"],
                    "network_pair": pair["network_pair"],
                    "n_edges": pair["n_edges"],
                    "observed": observed[pair_index, metric_index],
                    "null_mean": null_mean[pair_index],
                    "null_sd": null_sd[pair_index],
                    "empirical_z": observed_z[pair_index],
                    "permutation_p": p_raw[pair_index],
                    "fdr_q": q_fdr[pair_index],
                    "max_t_p": p_max_t[pair_index],
                }
            )
    return pd.DataFrame(rows)


def plot_results(results: pd.DataFrame, out_dir: Path) -> None:
    sns.set_theme(style="white", context="paper")
    plt.rcParams.update({"font.family": "Arial", "pdf.fonttype": 42, "svg.fonttype": "none"})

    signed = results[results["metric"] == "mean_signed_loading"].copy()
    matrix = pd.DataFrame(np.nan, index=NETWORK_ORDER, columns=NETWORK_ORDER)
    sig = pd.DataFrame(False, index=NETWORK_ORDER, columns=NETWORK_ORDER)
    for row in signed.itertuples():
        matrix.loc[row.network_a, row.network_b] = row.empirical_z
        matrix.loc[row.network_b, row.network_a] = row.empirical_z
        is_sig = row.fdr_q < 0.05
        sig.loc[row.network_a, row.network_b] = is_sig
        sig.loc[row.network_b, row.network_a] = is_sig

    fig, ax = plt.subplots(figsize=(5.4, 4.5))
    vmax = max(2.0, np.nanpercentile(np.abs(matrix.to_numpy()), 98))
    sns.heatmap(matrix, cmap="vlag", center=0, vmin=-vmax, vmax=vmax, square=True, linewidths=0.6,
                linecolor="white", cbar_kws={"label": "Spatial-null empirical z", "shrink": 0.78}, ax=ax)
    for i, network_a in enumerate(NETWORK_ORDER):
        for j, network_b in enumerate(NETWORK_ORDER):
            if sig.loc[network_a, network_b]:
                ax.scatter(j + 0.5, i + 0.5, s=15, facecolor="none", edgecolor="#222222", linewidth=0.8)
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.tick_params(axis="x", rotation=45)
    ax.tick_params(axis="y", rotation=0)
    fig.tight_layout()
    for extension in ("png", "svg", "pdf", "tiff"):
        fig.savefig(out_dir / f"figure1_network_signed_spatial_null.{extension}", dpi=600, bbox_inches="tight")
    plt.close(fig)

    focus = results[
        results["network_pair"].isin(["SomMot-SomMot", "Default-Default"])
        & results["metric"].isin(["mean_signed_loading", "mean_absolute_loading"])
    ].copy()
    focus["label"] = focus["network_pair"] + " | " + focus["metric"].map(
        {"mean_signed_loading": "signed", "mean_absolute_loading": "absolute"}
    )
    focus = focus.sort_values("empirical_z")
    colors = ["#3B6FB6" if value < 0 else "#D9782D" for value in focus["empirical_z"]]
    fig, ax = plt.subplots(figsize=(5.8, 2.8))
    ax.axvline(0, color="#777777", linewidth=0.8)
    ax.barh(focus["label"], focus["empirical_z"], color=colors, alpha=0.88)
    for y, row in enumerate(focus.itertuples()):
        ax.text(row.empirical_z + (0.08 if row.empirical_z >= 0 else -0.08), y,
                f"q={row.fdr_q:.3g}; maxT P={row.max_t_p:.3g}", va="center",
                ha="left" if row.empirical_z >= 0 else "right", fontsize=7.5)
    ax.set_xlabel("Spatial-null empirical z")
    ax.set_ylabel("")
    sns.despine(ax=ax)
    fig.tight_layout()
    for extension in ("png", "svg", "pdf", "tiff"):
        fig.savefig(out_dir / f"figure2_anchor_network_spatial_null.{extension}", dpi=600, bbox_inches="tight")
    plt.close(fig)


def write_summary(results: pd.DataFrame, out_dir: Path, n_spins: int) -> dict[str, object]:
    anchors = results[results["network_pair"].isin(["SomMot-SomMot", "Default-Default"])].copy()
    signed_sig = results[(results["metric"] == "mean_signed_loading") & (results["fdr_q"] < 0.05)]
    abs_sig = results[(results["metric"] == "mean_absolute_loading") & (results["fdr_q"] < 0.05)]
    decision = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "n_spins": n_spins,
        "signed_fdr_significant_network_pairs": signed_sig["network_pair"].tolist(),
        "absolute_fdr_significant_network_pairs": abs_sig["network_pair"].tolist(),
        "somatomotor_signed_fdr": bool(
            ((anchors["network_pair"] == "SomMot-SomMot") & (anchors["metric"] == "mean_signed_loading") & (anchors["fdr_q"] < 0.05)).any()
        ),
        "default_signed_fdr": bool(
            ((anchors["network_pair"] == "Default-Default") & (anchors["metric"] == "mean_signed_loading") & (anchors["fdr_q"] < 0.05)).any()
        ),
        "claim_rule": "Upgrade network localization only for network pairs surviving spatial-null FDR; maxT is reported as family-wise sensitivity.",
    }
    (out_dir / "SPATIAL_NULL_CLAIM_DECISION.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")

    lines = [
        "# Schaefer200 network loading spatial-null analysis",
        "",
        f"本分析对主 Schaefer200 SDS-related LV1 edge loading 进行了 {n_spins:,} 次半球配对 spherical spin。",
        "每次旋转均保留皮层空间自相关与左右半球结构，并重新计算 28 个 Yeo7 network-pair 的 signed loading、absolute loading 和正向边比例。",
        "因此，本分析检验的是网络定位是否超过空间平滑和网络拓扑本身能够产生的结果。",
        "",
        "## FDR 显著结果",
        "",
        f"- Signed loading: {', '.join(signed_sig['network_pair']) if len(signed_sig) else 'none'}",
        f"- Absolute loading: {', '.join(abs_sig['network_pair']) if len(abs_sig) else 'none'}",
        "",
        "## 预设网络锚点",
        "",
    ]
    for row in anchors.sort_values(["network_pair", "metric"]).itertuples():
        lines.append(
            f"- {row.network_pair}, {row.metric}: observed={row.observed:.6f}, z={row.empirical_z:.3f}, "
            f"Pspin={row.permutation_p:.6g}, q={row.fdr_q:.6g}, maxT P={row.max_t_p:.6g}."
        )
    lines.extend(
        [
            "",
            "## 写作边界",
            "",
            "通过 spatial-null FDR 的网络对可以写成空间约束后的网络富集。仅 bootstrap 稳定但未通过 spatial null 的结果仍可作为描述性 loading 定位，不写成显著富集。",
        ]
    )
    (out_dir / "NETWORK_LOADING_SPATIAL_NULL_SUMMARY_CN.md").write_text("\n".join(lines), encoding="utf-8")
    return decision


def main() -> None:
    args = parse_args()
    if args.n_spins < 100:
        raise ValueError("Use at least 100 spins; 10,000 is the prespecified formal analysis.")
    require_inputs()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    matrix, parcels = load_edge_matrix()
    pairs = make_pair_indices(parcels["network"].to_numpy())
    observed = pair_statistics(matrix, pairs)
    spin_indices = generate_spin_indices(args.n_spins, args.seed)

    null = np.empty((args.n_spins, len(pairs), 3), dtype=np.float32)
    for spin_index, indices in enumerate(spin_indices):
        null[spin_index] = pair_statistics(matrix[np.ix_(indices, indices)], pairs)
        if (spin_index + 1) % 1000 == 0:
            print(f"Completed {spin_index + 1:,}/{args.n_spins:,} spins", flush=True)

    results = empirical_results(observed, null.astype(float), pairs, args.n_spins)
    results.to_csv(OUT_DIR / "network_pair_spatial_null_results.csv", index=False)
    np.savez_compressed(
        OUT_DIR / "network_pair_spatial_null_distributions.npz",
        null=null,
        observed=observed,
        spin_indices=spin_indices,
        network_pairs=np.asarray([pair["network_pair"] for pair in pairs]),
        metrics=np.asarray(["mean_signed_loading", "mean_absolute_loading", "positive_edge_proportion"]),
    )
    plot_results(results, OUT_DIR)
    decision = write_summary(results, OUT_DIR, args.n_spins)

    config = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "edge_file": str(EDGE_FILE),
        "parcel_file": str(PARCEL_FILE),
        "n_spins": args.n_spins,
        "seed": args.seed,
        "network_order": NETWORK_ORDER,
        "software": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
    }
    (OUT_DIR / "run_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    qa = {
        "status": "PASS",
        "checks": {
            "edge_count_19900": len(pd.read_csv(EDGE_FILE)) == 19_900,
            "parcel_count_200": len(parcels) == 200,
            "network_pair_count_28": len(pairs) == 28,
            "spin_count_requested": null.shape[0] == args.n_spins,
            "spin_permutations_valid": spin_indices.shape == (args.n_spins, 200),
            "finite_results": bool(np.isfinite(results[["observed", "null_mean", "null_sd", "empirical_z", "permutation_p", "fdr_q", "max_t_p"]]).all().all()),
            "figures_created": all((OUT_DIR / f"figure{i}_{name}.png").exists() for i, name in [(1, "network_signed_spatial_null"), (2, "anchor_network_spatial_null")]),
        },
        "claim_decision": decision,
    }
    qa["status"] = "PASS" if all(qa["checks"].values()) else "FAIL"
    (OUT_DIR / "analysis_qc.json").write_text(json.dumps(qa, indent=2), encoding="utf-8")
    print(json.dumps(decision, indent=2), flush=True)


if __name__ == "__main__":
    main()
