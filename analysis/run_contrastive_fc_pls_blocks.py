from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from study_paths import private_root as _private_root, SCRIPTS as _SCRIPTS

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_contrastive_fc_pls as cfp


BLOCKS = {
    "sleep": [
        "PSQI",
        "ISI",
        "sleep-onset latency",
        "sleep efficiency",
        "total sleep time",
    ],
    "affect": [
        "SAS",
        "SDS",
        "HAMA",
    ],
    "cognition": [
        "Trail Making Test A",
        "Trail Making Test B",
        "RAVLT",
        "RAVLT.1",
        "Digit Symbol Test (DST)",
        "Digit Span Test",
        "Moca_total_score",
    ],
}


@dataclass(frozen=True)
class BlockRun:
    strategy: str
    analysis: str
    block: str
    n_cpcs: int


def log(message: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}", flush=True)


def cpc_score_path(root: Path, strategy: str, analysis: str) -> Path:
    return root / "derivatives" / "contrastive_fc_pls" / strategy / analysis / "contrastive_pca_scores.csv"


def output_dir(root: Path, strategy: str, analysis: str, block: str, n_cpcs: int) -> Path:
    return (
        root
        / "derivatives"
        / "contrastive_fc_pls_blocks"
        / strategy
        / analysis
        / f"{block}_cpc{n_cpcs:02d}"
    )


def prepare_block_data(
    root: Path,
    strategy: str,
    analysis: str,
    block: str,
    n_cpcs: int,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, list[str], list[str]]:
    score_file = cpc_score_path(root, strategy, analysis)
    if not score_file.exists():
        raise FileNotFoundError(score_file)
    table_path = cfp.strategy_table(root, strategy)
    table = pd.read_csv(table_path)
    scores = pd.read_csv(score_file)
    merged = table.merge(scores, on=["group", "subject_id"], how="inner", suffixes=("", "_cpc"))
    merged = merged.loc[merged["group"] == "INSOMNIA"].copy()
    if analysis == "low_motion":
        merged = merged.loc[pd.to_numeric(merged["mean_fd"], errors="coerce") <= 0.30].copy()

    cpc_cols = [f"cPC{i + 1}" for i in range(n_cpcs)]
    phenotype_cols = [col for col in BLOCKS[block] if col in merged.columns]
    needed = cpc_cols + phenotype_cols + ["age", "female", "Education_years", "mean_fd"]
    for col in needed:
        merged[col] = pd.to_numeric(merged[col], errors="coerce")
    merged = merged.dropna(subset=needed).reset_index(drop=True)
    cov, _ = cfp.covariate_matrix(merged, ["age", "female", "Education_years", "mean_fd"])
    X = merged[cpc_cols].to_numpy(dtype=float)
    Y = merged[phenotype_cols].to_numpy(dtype=float)
    X_resid = cfp.residualize_matrix(X, cov)
    Y_resid = cfp.residualize_matrix(Y, cov)
    X_z, _, _, _ = cfp.standardize_train_apply(X_resid)
    Y_z, _, _, _ = cfp.standardize_train_apply(Y_resid)
    return merged, X_z, Y_z, cpc_cols, phenotype_cols


def run_block(
    root: Path,
    run: BlockRun,
    n_perm: int,
    n_boot: int,
    n_splits: int,
    n_pls_components: int,
) -> pd.DataFrame:
    out = output_dir(root, run.strategy, run.analysis, run.block, run.n_cpcs)
    out.mkdir(parents=True, exist_ok=True)
    patient_df, X, Y, x_names, y_names = prepare_block_data(
        root=root,
        strategy=run.strategy,
        analysis=run.analysis,
        block=run.block,
        n_cpcs=run.n_cpcs,
    )
    n_components = min(n_pls_components, X.shape[1], Y.shape[1], X.shape[0] - 1)
    log(
        f"{run.strategy}/{run.analysis}/{run.block}/cPC{run.n_cpcs}: "
        f"n={X.shape[0]}, brain={X.shape[1]}, phenotypes={Y.shape[1]}, LV={n_components}"
    )
    patient_df.to_csv(out / "pls_patient_table.csv", index=False)
    pd.DataFrame(X, columns=x_names).to_csv(out / "pls_brain_cpc_residualized_z.csv", index=False)
    pd.DataFrame(Y, columns=y_names).to_csv(out / "pls_phenotype_residualized_z.csv", index=False)

    model, x_scores, y_scores, corrs = cfp.fit_pls(X, Y, n_components=n_components)
    score_out = patient_df[["group", "subject_id", "age", "female", "Education_years", "mean_fd"]].copy()
    for comp in range(n_components):
        score_out[f"LV{comp + 1}_brain_score"] = x_scores[:, comp]
        score_out[f"LV{comp + 1}_phenotype_score"] = y_scores[:, comp]
    score_out.to_csv(out / "pls_latent_scores.csv", index=False)

    observed = pd.DataFrame(
        {
            "strategy": run.strategy,
            "analysis": run.analysis,
            "block": run.block,
            "n_cpcs": run.n_cpcs,
            "component": [f"LV{i + 1}" for i in range(n_components)],
            "brain_phenotype_correlation": corrs,
            "n": X.shape[0],
            "n_phenotypes": Y.shape[1],
        }
    )
    observed.to_csv(out / "pls_observed_correlations.csv", index=False)
    pd.DataFrame(model.x_weights_[:, :n_components], index=x_names, columns=[f"LV{i + 1}" for i in range(n_components)]).to_csv(
        out / "pls_brain_weights.csv"
    )
    pd.DataFrame(model.y_weights_[:, :n_components], index=y_names, columns=[f"LV{i + 1}" for i in range(n_components)]).to_csv(
        out / "pls_phenotype_weights.csv"
    )

    perm = cfp.permutation_test(X, Y, corrs, n_components=n_components, n_perm=n_perm, random_state=20260507 + run.n_cpcs)
    perm.insert(0, "n_cpcs", run.n_cpcs)
    perm.insert(0, "block", run.block)
    perm.insert(0, "analysis", run.analysis)
    perm.insert(0, "strategy", run.strategy)
    perm.to_csv(out / "pls_permutation_test.csv", index=False)

    boot_loadings, boot_corrs = cfp.bootstrap_pls(
        X,
        Y,
        x_names,
        y_names,
        model,
        n_components=n_components,
        n_boot=n_boot,
        random_state=20260508 + run.n_cpcs,
    )
    for df in [boot_loadings, boot_corrs]:
        df.insert(0, "n_cpcs", run.n_cpcs)
        df.insert(0, "block", run.block)
        df.insert(0, "analysis", run.analysis)
        df.insert(0, "strategy", run.strategy)
    boot_loadings.to_csv(out / "pls_bootstrap_weights.csv", index=False)
    boot_corrs.to_csv(out / "pls_bootstrap_correlations.csv", index=False)

    split = cfp.split_half_validation(X, Y, n_components=n_components, n_splits=n_splits, random_state=20260509 + run.n_cpcs)
    if not split.empty:
        split.insert(0, "n_cpcs", run.n_cpcs)
        split.insert(0, "block", run.block)
        split.insert(0, "analysis", run.analysis)
        split.insert(0, "strategy", run.strategy)
    split.to_csv(out / "pls_split_half_validation.csv", index=False)
    if not split.empty:
        split.groupby(["strategy", "analysis", "block", "n_cpcs", "component"]).agg(
            {
                "x_weight_correlation_between_halves": ["mean", "std", "median"],
                "y_weight_correlation_between_halves": ["mean", "std", "median"],
                "half_a_train_correlation": ["mean", "std"],
                "half_b_train_correlation": ["mean", "std"],
            }
        ).to_csv(out / "pls_split_half_summary.csv")

    summary = observed.merge(
        perm[
            [
                "strategy",
                "analysis",
                "block",
                "n_cpcs",
                "component",
                "p_permutation_uncorrected",
                "p_permutation_max_fwer",
            ]
        ],
        on=["strategy", "analysis", "block", "n_cpcs", "component"],
        how="left",
    )
    if not boot_corrs.empty:
        summary = summary.merge(
            boot_corrs[
                [
                    "strategy",
                    "analysis",
                    "block",
                    "n_cpcs",
                    "component",
                    "bootstrap_mean_correlation",
                    "bootstrap_sd_correlation",
                    "ci025",
                    "ci975",
                ]
            ],
            on=["strategy", "analysis", "block", "n_cpcs", "component"],
            how="left",
        )
    summary.to_csv(out / "block_summary.csv", index=False)
    return summary


def _collect_outputs(base: Path) -> tuple[list[pd.DataFrame], list[pd.DataFrame], list[pd.DataFrame]]:
    summaries = []
    weights = []
    splits = []
    for path in base.glob("*/*_cpc*/block_summary.csv"):
        summaries.append(pd.read_csv(path))
    for path in base.glob("*/*_cpc*/pls_bootstrap_weights.csv"):
        weights.append(pd.read_csv(path))
    for path in base.glob("*/*_cpc*/pls_split_half_validation.csv"):
        df = pd.read_csv(path)
        if not df.empty:
            splits.append(df)
    return summaries, weights, splits


def _write_collected_outputs(
    out_base: Path,
    summaries: list[pd.DataFrame],
    weights: list[pd.DataFrame],
    splits: list[pd.DataFrame],
    suffix: str,
) -> None:
    stem = f"_{suffix}" if suffix else ""
    if summaries:
        pd.concat(summaries, ignore_index=True).to_csv(out_base / f"all_block_pls_summary{stem}.csv", index=False)
    if weights:
        pd.concat(weights, ignore_index=True).to_csv(out_base / f"all_block_bootstrap_weights{stem}.csv", index=False)
    if splits:
        split_all = pd.concat(splits, ignore_index=True)
        split_all.to_csv(out_base / f"all_block_split_half_validation{stem}.csv", index=False)
        split_all.groupby(["strategy", "analysis", "block", "n_cpcs", "component"]).agg(
            {
                "x_weight_correlation_between_halves": ["mean", "std", "median"],
                "y_weight_correlation_between_halves": ["mean", "std", "median"],
                "half_a_train_correlation": ["mean", "std"],
                "half_b_train_correlation": ["mean", "std"],
            }
        ).to_csv(out_base / f"all_block_split_half_summary{stem}.csv")


def compile_outputs(root: Path, strategy: str) -> None:
    out_base = root / "derivatives" / "contrastive_fc_pls_blocks"
    strategy_base = out_base / strategy
    summaries, weights, splits = _collect_outputs(strategy_base)
    _write_collected_outputs(out_base, summaries, weights, splits, strategy)

    all_summaries = []
    all_weights = []
    all_splits = []
    for path in out_base.glob("*"):
        if path.is_dir():
            s, w, sp = _collect_outputs(path)
            all_summaries.extend(s)
            all_weights.extend(w)
            all_splits.extend(sp)
    _write_collected_outputs(out_base, all_summaries, all_weights, all_splits, "")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Block-specific contrastive FC + PLS analyses.")
    parser.add_argument("--root", type=Path, default=_private_root())
    parser.add_argument("--strategy", choices=["no_gsr", "default_gsr", "acompcor50"], default="no_gsr")
    parser.add_argument("--analysis-sets", nargs="+", choices=["main", "low_motion"], default=["main", "low_motion"])
    parser.add_argument("--blocks", nargs="+", choices=sorted(BLOCKS), default=["sleep", "affect", "cognition"])
    parser.add_argument("--n-cpcs", nargs="+", type=int, default=[5, 10])
    parser.add_argument("--n-pls-components", type=int, default=2)
    parser.add_argument("--n-perm", type=int, default=5000)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--n-splits", type=int, default=500)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = args.root.resolve()
    log(f"Root: {root}")
    runs = [
        BlockRun(args.strategy, analysis, block, n_cpcs)
        for analysis in args.analysis_sets
        for block in args.blocks
        for n_cpcs in args.n_cpcs
    ]
    all_summaries = []
    for run in runs:
        all_summaries.append(
            run_block(
                root=root,
                run=run,
                n_perm=args.n_perm,
                n_boot=args.n_boot,
                n_splits=args.n_splits,
                n_pls_components=args.n_pls_components,
            )
        )
    compile_outputs(root, args.strategy)
    log("All block-specific analyses complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
