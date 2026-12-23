from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path
from study_paths import private_root as _private_root, SCRIPTS as _SCRIPTS

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize, TwoSlopeNorm


ROOT = _private_root()
BASE = ROOT / "derivatives" / "contrastive_fc_pls_atlas_replication" / "schaefer200" / "default_gsr"
LOW_MOTION = BASE / "low_motion"
AFFECT = LOW_MOTION / "affect_cpc10"
ATLAS_DIR = ROOT / "derivatives" / "contrastive_fc_pls_atlas_replication" / "schaefer200" / "atlas"
FC_EDGE_DIR = BASE / "fc_edges"

CPC_EDGE_LOADINGS = LOW_MOTION / "cpc_edge_loadings.npy"
PLS_BRAIN_WEIGHTS = AFFECT / "pls_brain_weights.csv"
PLS_PHENOTYPE_WEIGHTS = AFFECT / "pls_phenotype_weights.csv"
EDGE_METADATA = FC_EDGE_DIR / "schaefer200_edge_metadata.csv"
ATLAS_NIFTI = ATLAS_DIR / "Schaefer2018_200Parcels_7Networks_order_MNI2009cAsym_res-2_resampled.nii.gz"
ATLAS_LABELS = ATLAS_DIR / "schaefer200_7network_labels.csv"

OUT_DIR = ROOT / "derivatives" / "primary_brain_projection_schaefer200"
FIG_DIR = OUT_DIR / "figures"
SURF_DIR = OUT_DIR / "surface_figures"

N_CPCS = 10
RANDOM_STATE = 20260603


def log(message: str) -> None:
    print(message, flush=True)


def ensure_dependencies() -> None:
    missing = [pkg for pkg in ["nibabel", "nilearn"] if importlib.util.find_spec(pkg) is None]
    if not missing:
        return
    raise ImportError("Install missing packages before running: "+str(missing))


def load_nifti_libraries():
    ensure_dependencies()
    import nibabel as nib
    from nilearn import plotting

    return nib, plotting


def load_surface_libraries():
    ensure_dependencies()
    from nilearn import datasets, plotting, surface

    return datasets, plotting, surface


def read_pls_weights(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    first = df.columns[0]
    df = df.rename(columns={first: "component"})
    return df


def validate_inputs() -> None:
    required = [
        CPC_EDGE_LOADINGS,
        PLS_BRAIN_WEIGHTS,
        PLS_PHENOTYPE_WEIGHTS,
        EDGE_METADATA,
        ATLAS_NIFTI,
        ATLAS_LABELS,
    ]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing required inputs:\n" + "\n".join(missing))


def synthesize_edge_loadings() -> tuple[pd.DataFrame, np.ndarray, int, float]:
    cpc = np.load(CPC_EDGE_LOADINGS)
    if cpc.shape != (19900, 100):
        raise ValueError(f"Expected cpc_edge_loadings shape (19900, 100), got {cpc.shape}")

    edge_meta = pd.read_csv(EDGE_METADATA)
    if edge_meta.shape[0] != 19900:
        raise ValueError(f"Expected 19,900 edge metadata rows, got {edge_meta.shape[0]}")

    brain_weights = read_pls_weights(PLS_BRAIN_WEIGHTS).set_index("component")
    expected = [f"cPC{i}" for i in range(1, N_CPCS + 1)]
    missing = [c for c in expected if c not in brain_weights.index]
    if missing:
        raise ValueError(f"Missing PLS brain weights for: {missing}")
    lv1_weights = brain_weights.loc[expected, "LV1"].to_numpy(float)

    phenotype = read_pls_weights(PLS_PHENOTYPE_WEIGHTS).set_index("component")
    if "SDS" not in phenotype.index:
        raise ValueError("SDS row not found in pls_phenotype_weights.csv")
    sds_weight = float(phenotype.loc["SDS", "LV1"])
    sign_flip = -1 if sds_weight < 0 else 1

    edge_lv1 = sign_flip * (cpc[:, :N_CPCS] @ lv1_weights)
    out = edge_meta.copy()
    out["lv1_edge_loading"] = edge_lv1
    out["lv1_edge_abs_loading"] = np.abs(edge_lv1)
    out["rank_abs"] = out["lv1_edge_abs_loading"].rank(ascending=False, method="first").astype(int)
    out["direction"] = np.where(out["lv1_edge_loading"] >= 0, "higher_SDS_direction", "lower_SDS_direction")
    out = out.sort_values("rank_abs")
    return out, edge_lv1, sign_flip, sds_weight


def infer_hemisphere(label: str) -> str:
    if "_LH_" in label:
        return "LH"
    if "_RH_" in label:
        return "RH"
    return "unknown"


def parcel_loadings(edge_table: pd.DataFrame) -> pd.DataFrame:
    labels = pd.read_csv(ATLAS_LABELS)
    required_cols = {"parcel", "label", "network", "network_id"}
    if not required_cols.issubset(labels.columns):
        raise ValueError(f"Atlas labels must contain {required_cols}, got {labels.columns.tolist()}")
    if labels.shape[0] != 200:
        raise ValueError(f"Expected 200 atlas label rows, got {labels.shape[0]}")

    rows = []
    for parcel in range(1, 201):
        mask = edge_table["parcel_i"].eq(parcel) | edge_table["parcel_j"].eq(parcel)
        vals = edge_table.loc[mask, "lv1_edge_loading"].to_numpy(float)
        if vals.size != 199:
            raise ValueError(f"Parcel {parcel} should appear in 199 edges, got {vals.size}")
        label_row = labels.loc[labels["parcel"].eq(parcel)].iloc[0]
        rows.append(
            {
                "parcel": parcel,
                "label": label_row["label"],
                "network": label_row["network"],
                "network_id": int(label_row["network_id"]),
                "hemisphere": infer_hemisphere(str(label_row["label"])),
                "n_edges": int(vals.size),
                "parcel_signed_loading": float(vals.mean()),
                "parcel_abs_loading": float(np.abs(vals).mean()),
                "parcel_signed_sum": float(vals.sum()),
                "parcel_abs_sum": float(np.abs(vals).sum()),
                "prop_positive_edges": float(np.mean(vals > 0)),
            }
        )
    out = pd.DataFrame(rows)
    out["rank_abs"] = out["parcel_abs_loading"].rank(ascending=False, method="first").astype(int)
    out["rank_positive"] = out["parcel_signed_loading"].rank(ascending=False, method="first").astype(int)
    out["rank_negative"] = out["parcel_signed_loading"].rank(ascending=True, method="first").astype(int)
    return out.sort_values("rank_abs")


def network_summary(parcel_table: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for network, sub in parcel_table.groupby("network", sort=False):
        rows.append(
            {
                "network": network,
                "n_parcels": int(sub.shape[0]),
                "mean_signed_loading": float(sub["parcel_signed_loading"].mean()),
                "median_signed_loading": float(sub["parcel_signed_loading"].median()),
                "mean_abs_loading": float(sub["parcel_abs_loading"].mean()),
                "sum_abs_loading": float(sub["parcel_abs_loading"].sum()),
                "prop_positive_parcels": float(np.mean(sub["parcel_signed_loading"] > 0)),
            }
        )
    out = pd.DataFrame(rows)
    out["rank_by_mean_abs"] = out["mean_abs_loading"].rank(ascending=False, method="first").astype(int)
    return out.sort_values("rank_by_mean_abs")


def write_loading_nifti(parcel_table: pd.DataFrame, column: str, out_path: Path):
    nib, _ = load_nifti_libraries()
    atlas = nib.load(str(ATLAS_NIFTI))
    atlas_data = np.asanyarray(atlas.dataobj)
    rounded = np.rint(atlas_data).astype(np.int16)
    labels = set(np.unique(rounded).tolist())
    expected = set(range(1, 201))
    missing = sorted(expected.difference(labels))
    if missing:
        raise ValueError(f"Atlas is missing parcel labels: {missing[:10]}{'...' if len(missing) > 10 else ''}")

    value_map = dict(zip(parcel_table["parcel"].astype(int), parcel_table[column].astype(float)))
    data = np.zeros(rounded.shape, dtype=np.float32)
    for parcel, value in value_map.items():
        data[rounded == parcel] = np.float32(value)
    img = nib.Nifti1Image(data, atlas.affine, atlas.header)
    img.set_data_dtype(np.float32)
    nib.save(img, str(out_path))
    return out_path


def robust_vmax(values: np.ndarray, symmetric: bool) -> float:
    finite = values[np.isfinite(values)]
    finite = finite[finite != 0]
    if finite.size == 0:
        return 1.0
    if symmetric:
        vmax = float(np.percentile(np.abs(finite), 98))
    else:
        vmax = float(np.percentile(finite, 98))
    return max(vmax, 1e-8)


def save_nilearn_display(display, png_path: Path, svg_path: Path) -> None:
    display.savefig(str(png_path), dpi=250)
    display.savefig(str(svg_path))
    display.close()


def plot_stat_maps(signed_img: Path, abs_img: Path, parcel_table: pd.DataFrame) -> None:
    _, plotting = load_nifti_libraries()
    signed_vmax = robust_vmax(parcel_table["parcel_signed_loading"].to_numpy(float), symmetric=True)
    abs_vmax = robust_vmax(parcel_table["parcel_abs_loading"].to_numpy(float), symmetric=False)

    display = plotting.plot_stat_map(
        str(signed_img),
        display_mode="ortho",
        title="",
        cmap="RdBu_r",
        symmetric_cbar=True,
        vmax=signed_vmax,
        threshold=1e-12,
        colorbar=True,
        annotate=True,
        black_bg=False,
    )
    save_nilearn_display(
        display,
        FIG_DIR / "figure1_signed_loading_stat_map.png",
        FIG_DIR / "figure1_signed_loading_stat_map.svg",
    )

    display = plotting.plot_glass_brain(
        str(signed_img),
        display_mode="lyrz",
        title="",
        cmap="RdBu_r",
        symmetric_cbar=True,
        vmax=signed_vmax,
        threshold=1e-12,
        colorbar=True,
        plot_abs=False,
        black_bg=False,
    )
    save_nilearn_display(
        display,
        FIG_DIR / "figure2_signed_loading_glass_brain.png",
        FIG_DIR / "figure2_signed_loading_glass_brain.svg",
    )

    display = plotting.plot_stat_map(
        str(abs_img),
        display_mode="ortho",
        title="",
        cmap="magma",
        vmax=abs_vmax,
        threshold=1e-12,
        colorbar=True,
        annotate=True,
        black_bg=False,
    )
    save_nilearn_display(
        display,
        FIG_DIR / "figure3_abs_loading_stat_map.png",
        FIG_DIR / "figure3_abs_loading_stat_map.svg",
    )


def short_label(label: str) -> str:
    text = str(label).replace("7Networks_", "")
    text = text.replace("_", " ")
    return text


def plot_top_parcels(parcel_table: pd.DataFrame) -> None:
    top_pos = parcel_table.sort_values("parcel_signed_loading", ascending=False).head(12).copy()
    top_neg = parcel_table.sort_values("parcel_signed_loading", ascending=True).head(12).copy()
    plot_df = pd.concat([top_neg, top_pos], ignore_index=True)
    plot_df = plot_df.sort_values("parcel_signed_loading")
    labels = [f"{row.network} | {short_label(row.label)}" for row in plot_df.itertuples()]
    colors = np.where(plot_df["parcel_signed_loading"].to_numpy(float) >= 0, "#b2182b", "#2166ac")

    fig, ax = plt.subplots(figsize=(8.8, 8.4), dpi=170)
    ax.barh(np.arange(plot_df.shape[0]), plot_df["parcel_signed_loading"], color=colors)
    ax.axvline(0, color="#333333", linewidth=0.8)
    ax.set_yticks(np.arange(plot_df.shape[0]))
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlabel("Mean signed LV1 edge loading per parcel")
    ax.set_title("Top positive and negative parcels")
    ax.grid(axis="x", color="#dddddd", linewidth=0.6)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "figure4_top_positive_negative_parcels.png", bbox_inches="tight")
    fig.savefig(FIG_DIR / "figure4_top_positive_negative_parcels.svg", bbox_inches="tight")
    plt.close(fig)


def plot_network_summary(network_table: pd.DataFrame) -> None:
    order = network_table.sort_values("mean_signed_loading")["network"].tolist()
    signed = network_table.set_index("network").loc[order, "mean_signed_loading"]
    absval = network_table.set_index("network").loc[order, "mean_abs_loading"]
    colors = np.where(signed.to_numpy(float) >= 0, "#b2182b", "#2166ac")

    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.2), dpi=170)
    axes[0].barh(order, signed, color=colors)
    axes[0].axvline(0, color="#333333", linewidth=0.8)
    axes[0].set_title("Mean signed loading")
    axes[0].set_xlabel("Signed loading")
    axes[0].grid(axis="x", color="#dddddd", linewidth=0.6)

    abs_order = network_table.sort_values("mean_abs_loading")["network"].tolist()
    axes[1].barh(abs_order, network_table.set_index("network").loc[abs_order, "mean_abs_loading"], color="#7b3294")
    axes[1].set_title("Mean absolute contribution")
    axes[1].set_xlabel("Absolute loading")
    axes[1].grid(axis="x", color="#dddddd", linewidth=0.6)
    fig.suptitle("Yeo 7 network projected parcel loadings", y=1.02)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "figure5_network_projected_loading_summary.png", bbox_inches="tight")
    fig.savefig(FIG_DIR / "figure5_network_projected_loading_summary.svg", bbox_inches="tight")
    plt.close(fig)


def fetch_fsaverage5():
    datasets, _, _ = load_surface_libraries()
    try:
        return datasets.fetch_surf_fsaverage(mesh="fsaverage5")
    except Exception as exc:
        raise RuntimeError(
            "Could not fetch/load fsaverage5 surfaces. Surface figures were not generated."
        ) from exc


def project_to_surface(signed_img: Path, abs_img: Path) -> dict[str, np.ndarray | object]:
    fs = fetch_fsaverage5()
    _, _, surface = load_surface_libraries()
    projected = {"fsaverage": fs}
    for hemi, mesh_key in [("lh", "pial_left"), ("rh", "pial_right")]:
        signed = surface.vol_to_surf(str(signed_img), fs[mesh_key], interpolation="nearest_most_frequent")
        absval = surface.vol_to_surf(str(abs_img), fs[mesh_key], interpolation="nearest_most_frequent")
        signed = np.nan_to_num(np.asarray(signed, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
        absval = np.nan_to_num(np.asarray(absval, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
        projected[f"{hemi}_signed"] = signed
        projected[f"{hemi}_abs"] = absval
        pd.DataFrame({"vertex": np.arange(signed.size), "signed_loading": signed}).to_csv(
            OUT_DIR / f"surface_{hemi}_signed_loading.csv", index=False, encoding="utf-8-sig"
        )
        pd.DataFrame({"vertex": np.arange(absval.size), "abs_loading": absval}).to_csv(
            OUT_DIR / f"surface_{hemi}_abs_loading.csv", index=False, encoding="utf-8-sig"
        )
    return projected


def surface_vmax(values: list[np.ndarray], symmetric: bool) -> float:
    merged = np.concatenate([np.ravel(v) for v in values])
    merged = merged[np.isfinite(merged)]
    if symmetric:
        merged = np.abs(merged)
    merged = merged[merged != 0]
    if merged.size == 0:
        return 1.0
    return max(float(np.percentile(merged, 98)), 1e-8)


def add_clean_surface_panel(
    fig: plt.Figure,
    ax: plt.Axes,
    fs,
    data: np.ndarray,
    hemi: str,
    view: str,
    cmap: str,
    vmin: float,
    vmax: float,
    symmetric: bool,
    label: str,
) -> None:
    _, plotting, _ = load_surface_libraries()
    mesh = fs["infl_left"] if hemi == "left" else fs["infl_right"]
    bg = fs["sulc_left"] if hemi == "left" else fs["sulc_right"]
    plotting.plot_surf_stat_map(
        mesh,
        stat_map=data,
        bg_map=bg,
        hemi=hemi,
        view=view,
        axes=ax,
        figure=fig,
        cmap=cmap,
        colorbar=False,
        vmin=vmin,
        vmax=vmax,
        symmetric_cbar=symmetric,
        threshold=1e-12,
        bg_on_data=True,
        title=None,
    )
    ax.text2D(0.04, 0.92, label, transform=ax.transAxes, fontsize=8, fontweight="bold")


def save_multi_format(fig: plt.Figure, stem: str) -> None:
    for ext in ["png", "svg", "pdf"]:
        dpi = 320 if ext == "png" else None
        fig.savefig(SURF_DIR / f"{stem}.{ext}", dpi=dpi, bbox_inches="tight", facecolor="white")


def plot_surface_4view(projected: dict[str, np.ndarray | object], kind: str) -> None:
    fs = projected["fsaverage"]
    if kind == "signed":
        lh = projected["lh_signed"]
        rh = projected["rh_signed"]
        vmax = surface_vmax([lh, rh], symmetric=True)
        vmin = -vmax
        cmap = "RdBu_r"
        norm = TwoSlopeNorm(vmin=vmin, vcenter=0.0, vmax=vmax)
        cbar_label = "Signed parcel loading"
        stem = "surface_figure1_signed_loading_4view"
        symmetric = True
    elif kind == "abs":
        lh = projected["lh_abs"]
        rh = projected["rh_abs"]
        vmax = surface_vmax([lh, rh], symmetric=False)
        vmin = 0.0
        cmap = "magma"
        norm = Normalize(vmin=vmin, vmax=vmax)
        cbar_label = "Absolute contribution"
        stem = "surface_figure2_abs_contribution_4view"
        symmetric = False
    else:
        raise ValueError(f"Unknown surface plot kind: {kind}")

    fig = plt.figure(figsize=(9.2, 5.2), dpi=180, facecolor="white")
    specs = [
        ("left", "lateral", lh, "LH lateral"),
        ("left", "medial", lh, "LH medial"),
        ("right", "lateral", rh, "RH lateral"),
        ("right", "medial", rh, "RH medial"),
    ]
    axes = []
    for i, (hemi, view, data, label) in enumerate(specs, start=1):
        ax = fig.add_subplot(2, 2, i, projection="3d")
        add_clean_surface_panel(fig, ax, fs, data, hemi, view, cmap, vmin, vmax, symmetric, label)
        axes.append(ax)
    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axes, shrink=0.68, fraction=0.025, pad=0.01)
    cbar.set_label(cbar_label, fontsize=8)
    cbar.ax.tick_params(labelsize=7)
    fig.subplots_adjust(left=0.01, right=0.90, top=0.98, bottom=0.02, wspace=0.02, hspace=0.00)
    save_multi_format(fig, stem)
    plt.close(fig)


def plot_surface_lateral_only(projected: dict[str, np.ndarray | object], kind: str) -> None:
    fs = projected["fsaverage"]
    if kind == "signed":
        lh = projected["lh_signed"]
        rh = projected["rh_signed"]
        vmax = surface_vmax([lh, rh], symmetric=True)
        vmin = -vmax
        cmap = "RdBu_r"
        norm = TwoSlopeNorm(vmin=vmin, vcenter=0.0, vmax=vmax)
        cbar_label = "Signed parcel loading"
        stem = "surface_figure3_signed_loading_lateral_only"
        symmetric = True
    elif kind == "abs":
        lh = projected["lh_abs"]
        rh = projected["rh_abs"]
        vmax = surface_vmax([lh, rh], symmetric=False)
        vmin = 0.0
        cmap = "magma"
        norm = Normalize(vmin=vmin, vmax=vmax)
        cbar_label = "Absolute contribution"
        stem = "surface_figure4_abs_contribution_lateral_only"
        symmetric = False
    else:
        raise ValueError(f"Unknown surface plot kind: {kind}")

    fig = plt.figure(figsize=(8.8, 3.1), dpi=180, facecolor="white")
    axes = []
    for i, (hemi, data, label) in enumerate([("left", lh, "LH lateral"), ("right", rh, "RH lateral")], start=1):
        ax = fig.add_subplot(1, 2, i, projection="3d")
        add_clean_surface_panel(fig, ax, fs, data, hemi, "lateral", cmap, vmin, vmax, symmetric, label)
        axes.append(ax)
    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axes, shrink=0.72, fraction=0.03, pad=0.01)
    cbar.set_label(cbar_label, fontsize=8)
    cbar.ax.tick_params(labelsize=7)
    fig.subplots_adjust(left=0.01, right=0.90, top=0.98, bottom=0.02, wspace=0.00)
    save_multi_format(fig, stem)
    plt.close(fig)


def plot_surface_top_parcel_composite(projected: dict[str, np.ndarray | object], parcel_table: pd.DataFrame) -> None:
    fs = projected["fsaverage"]
    lh = projected["lh_signed"]
    rh = projected["rh_signed"]
    vmax = surface_vmax([lh, rh], symmetric=True)
    vmin = -vmax
    cmap = "RdBu_r"
    norm = TwoSlopeNorm(vmin=vmin, vcenter=0.0, vmax=vmax)

    fig = plt.figure(figsize=(10.5, 8.0), dpi=180, facecolor="white")
    gs = fig.add_gridspec(2, 4, height_ratios=[1.0, 1.15], hspace=0.10, wspace=0.02)
    axes = []
    specs = [
        ("left", "lateral", lh, "LH lateral"),
        ("left", "medial", lh, "LH medial"),
        ("right", "lateral", rh, "RH lateral"),
        ("right", "medial", rh, "RH medial"),
    ]
    for i, (hemi, view, data, label) in enumerate(specs):
        ax = fig.add_subplot(gs[0, i], projection="3d")
        add_clean_surface_panel(fig, ax, fs, data, hemi, view, cmap, vmin, vmax, True, label)
        axes.append(ax)

    top_pos = parcel_table.sort_values("parcel_signed_loading", ascending=False).head(10).copy()
    top_neg = parcel_table.sort_values("parcel_signed_loading", ascending=True).head(10).copy()
    plot_df = pd.concat([top_neg, top_pos], ignore_index=True).sort_values("parcel_signed_loading")
    labels = [f"{row.network} | {short_label(row.label)}" for row in plot_df.itertuples()]
    colors = np.where(plot_df["parcel_signed_loading"].to_numpy(float) >= 0, "#b2182b", "#2166ac")
    ax_bar = fig.add_subplot(gs[1, :])
    ax_bar.barh(np.arange(plot_df.shape[0]), plot_df["parcel_signed_loading"], color=colors)
    ax_bar.axvline(0, color="#333333", linewidth=0.8)
    ax_bar.set_yticks(np.arange(plot_df.shape[0]))
    ax_bar.set_yticklabels(labels, fontsize=7)
    ax_bar.set_xlabel("Mean signed LV1 edge loading per parcel", fontsize=8)
    ax_bar.set_title("Top positive and negative parcels", fontsize=9)
    ax_bar.grid(axis="x", color="#dddddd", linewidth=0.6)
    ax_bar.tick_params(axis="x", labelsize=7)

    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axes, shrink=0.62, fraction=0.025, pad=0.01)
    cbar.set_label("Signed parcel loading", fontsize=8)
    cbar.ax.tick_params(labelsize=7)
    fig.subplots_adjust(left=0.16, right=0.91, top=0.98, bottom=0.07)
    save_multi_format(fig, "surface_figure5_surface_and_top_parcels_composite")
    plt.close(fig)


def surface_qc(projected: dict[str, np.ndarray | object]) -> pd.DataFrame:
    rows = []
    for hemi in ["lh", "rh"]:
        for kind, key in [("signed", f"{hemi}_signed"), ("absolute", f"{hemi}_abs")]:
            values = np.asarray(projected[key], dtype=float)
            rows.append(
                {
                    "surface": f"{hemi}_{kind}",
                    "n_vertices": int(values.size),
                    "n_finite": int(np.isfinite(values).sum()),
                    "min": float(np.nanmin(values)),
                    "max": float(np.nanmax(values)),
                    "mean": float(np.nanmean(values)),
                    "std": float(np.nanstd(values)),
                    "nonzero_vertices": int(np.sum(np.abs(values) > 1e-12)),
                }
            )
    return pd.DataFrame(rows)


def plot_surface_figures(signed_img: Path, abs_img: Path, parcel_table: pd.DataFrame) -> pd.DataFrame:
    SURF_DIR.mkdir(parents=True, exist_ok=True)
    projected = project_to_surface(signed_img, abs_img)
    plot_surface_4view(projected, "signed")
    plot_surface_4view(projected, "abs")
    plot_surface_lateral_only(projected, "signed")
    plot_surface_lateral_only(projected, "abs")
    plot_surface_top_parcel_composite(projected, parcel_table)
    qc = surface_qc(projected)
    qc.to_csv(OUT_DIR / "surface_projection_numeric_qc.csv", index=False, encoding="utf-8-sig")
    return qc


def image_qc() -> pd.DataFrame:
    rows = []
    for figure_dir in [FIG_DIR, SURF_DIR]:
        if not figure_dir.exists():
            continue
        for png in sorted(figure_dir.glob("*.png")):
            img = mpimg.imread(png)
            rows.append(
                {
                    "figure_set": figure_dir.name,
                    "figure": png.name,
                    "height": int(img.shape[0]),
                    "width": int(img.shape[1]),
                    "mean_pixel": float(np.mean(img)),
                    "std_pixel": float(np.std(img)),
                    "nonblank": bool(np.std(img) > 1e-4),
                }
            )
    return pd.DataFrame(rows)


def write_summary(
    edge_table: pd.DataFrame,
    parcel_table: pd.DataFrame,
    network_table: pd.DataFrame,
    sign_flip: int,
    sds_weight: float,
    qc: pd.DataFrame,
    surface_numeric_qc: pd.DataFrame | None = None,
) -> None:
    top_pos = parcel_table.sort_values("parcel_signed_loading", ascending=False).head(8)
    top_neg = parcel_table.sort_values("parcel_signed_loading", ascending=True).head(8)
    top_abs = parcel_table.sort_values("parcel_abs_loading", ascending=False).head(8)
    net = network_table.sort_values("rank_by_mean_abs")

    text = f"""# Schaefer200 主模型脑区投影图总结

日期：2026-06-03

## 分析对象

本次投影图聚焦主线模型：Schaefer200 + default/GSR + low-motion + cPC10 的 SDS-related contrastive FC brain dimension。

## 计算方法

- 输入 cPC edge loading 矩阵：{CPC_EDGE_LOADINGS}
- 输入 PLS brain weights：{PLS_BRAIN_WEIGHTS}
- 合成公式：`edge_lv1 = cpc_edge_loadings[:, 0:10] @ pls_brain_weights["LV1"]`
- SDS 在 LV1 上的 phenotype weight = {sds_weight:.6g}
- sign alignment = {sign_flip}；正值表示更高 SDS-related brain score 方向。
- 每个 parcel 的 signed loading 为该 parcel 参与的 199 条边的 signed loading 平均值。
- 每个 parcel 的 absolute loading 为该 parcel 参与的 199 条边的 absolute loading 平均值。

## 输出文件

- `primary_lv1_signed_parcel_loading.nii.gz`
- `primary_lv1_abs_parcel_loading.nii.gz`
- `primary_lv1_edge_loadings.csv`
- `primary_lv1_parcel_loadings.csv`
- `primary_lv1_network_projected_loadings.csv`
- `figures/figure1_signed_loading_stat_map.png`
- `figures/figure2_signed_loading_glass_brain.png`
- `figures/figure3_abs_loading_stat_map.png`
- `figures/figure4_top_positive_negative_parcels.png`
- `figures/figure5_network_projected_loading_summary.png`

## Top positive parcels

{top_pos[["parcel", "label", "network", "parcel_signed_loading", "parcel_abs_loading"]].to_markdown(index=False)}

## Top negative parcels

{top_neg[["parcel", "label", "network", "parcel_signed_loading", "parcel_abs_loading"]].to_markdown(index=False)}

## Top absolute-contribution parcels

{top_abs[["parcel", "label", "network", "parcel_signed_loading", "parcel_abs_loading"]].to_markdown(index=False)}

## Yeo 7 network projected loadings

{net[["network", "n_parcels", "mean_signed_loading", "mean_abs_loading", "prop_positive_parcels", "rank_by_mean_abs"]].to_markdown(index=False)}

## 图像 QC

{qc.to_markdown(index=False)}

## 解释规则

- signed loading 正值：该 parcel 相关连接更偏向较高 SDS-related brain score 方向。
- signed loading 负值：该 parcel 相关连接更偏向较低 SDS-related brain score 方向。
- absolute loading：不解释方向，只表示该脑区在主连接维度中的贡献强度。
- 这张脑图是 edge-level contrastive FC/PLS loading 的 parcel-level 汇总投影，不是单体素统计检验图。
"""
    if surface_numeric_qc is not None:
        text += f"""

## 皮层表面图

已将主模型 parcel-level loading NIfTI 投影到 fsaverage5 inflated cortical surface，并输出论文优先使用的四视角皮层表面图。旧的 MNI 切片图保留为备用，主文建议优先使用：

- `surface_figures/surface_figure1_signed_loading_4view.png`
- `surface_figures/surface_figure2_abs_contribution_4view.png`
- `surface_figures/surface_figure3_signed_loading_lateral_only.png`
- `surface_figures/surface_figure4_abs_contribution_lateral_only.png`
- `surface_figures/surface_figure5_surface_and_top_parcels_composite.png`

表面投影说明：

- surface 图是 Schaefer200 parcel loading 的 cortical surface projection，不是 voxel-wise statistical map。
- signed loading 仍按 SDS 方向对齐：红色表示更高 SDS-related brain score 方向，蓝色表示更低 SDS-related brain score 方向。
- absolute contribution 只表示贡献强度，不解释正负方向。

## Surface numeric QC

{surface_numeric_qc.to_markdown(index=False)}
"""
    (OUT_DIR / "PRIMARY_BRAIN_PROJECTION_SUMMARY_CN.md").write_text(text, encoding="utf-8")


def main() -> None:
    validate_inputs()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    log("Loading and synthesizing LV1 edge loadings")
    edge_table, _, sign_flip, sds_weight = synthesize_edge_loadings()
    edge_table.to_csv(OUT_DIR / "primary_lv1_edge_loadings.csv", index=False, encoding="utf-8-sig")

    log("Projecting edge loadings to Schaefer200 parcels")
    parcels = parcel_loadings(edge_table)
    networks = network_summary(parcels)
    parcels.to_csv(OUT_DIR / "primary_lv1_parcel_loadings.csv", index=False, encoding="utf-8-sig")
    networks.to_csv(OUT_DIR / "primary_lv1_network_projected_loadings.csv", index=False, encoding="utf-8-sig")

    log("Writing NIfTI maps")
    signed_img = write_loading_nifti(parcels, "parcel_signed_loading", OUT_DIR / "primary_lv1_signed_parcel_loading.nii.gz")
    abs_img = write_loading_nifti(parcels, "parcel_abs_loading", OUT_DIR / "primary_lv1_abs_parcel_loading.nii.gz")

    log("Rendering brain projection figures")
    plot_stat_maps(signed_img, abs_img, parcels)
    plot_top_parcels(parcels)
    plot_network_summary(networks)
    log("Rendering fsaverage cortical surface figures")
    surface_numeric = plot_surface_figures(signed_img, abs_img, parcels)

    log("Running image QC and writing summary")
    qc = image_qc()
    qc.to_csv(OUT_DIR / "primary_brain_projection_image_qc.csv", index=False, encoding="utf-8-sig")
    write_summary(edge_table, parcels, networks, sign_flip, sds_weight, qc, surface_numeric)
    if not bool(qc["nonblank"].all()):
        raise RuntimeError("At least one generated PNG appears blank; inspect primary_brain_projection_image_qc.csv")
    log(f"Done. Outputs written to {OUT_DIR}")


if __name__ == "__main__":
    main()
