# Analysis source guide

## Public figures

Use the companion group-level data archive. Extract it beside the repository, not inside it:

```text
workspace/
  Data/
    DATA_INDEX.csv
    panels/
    statistics/
    tables/
    extended/
  Insomnia-Contrastive-FC/
    README.md
    render.py
    verify.py
```

Use a clean Python 3.12 environment. Run these commands in the repository root:

```bash
python -m pip install -r requirements.txt
python verify.py
python render.py --panel F4c --out preview --dpi 120
python render.py --out rendered --dpi 300
```

Both entry points locate the sibling `Data/` folder relative to the scripts. To use a different location, pass `--data "/absolute/path/to/Data"` to both commands. The input directory must contain `DATA_INDEX.csv`. Keep the output directory separate from the inputs. For a standalone panel, run a script such as `python figures/F4/F4c.py`. Individual panel scripts also accept absolute paths via the `INSOMNIA_DATA` and `INSOMNIA_OUTPUT` environment variables.

The verifier checks data checksums, table structure and selected aggregate results. It does not refit models. The public renderer produces 35 data panels, six schematics and nine complete figures (F2, F4, F5, S1 to S6) in PNG, PDF, SVG and TIFF. F3b requires the fsaverage5 mesh in Nilearn; use `--skip-surface` if it is unavailable. F1b and F3h are not reconstructed from group statistics.

See [FIGURE_INDEX.csv](FIGURE_INDEX.csv) for the panel-to-script mapping. The public data archive includes its own dictionary, field definitions and result index. In S5a the combined effect is a mean Fisher z, whereas F4c shows a back-transformed correlation.

## Two execution paths

The public entry points are `verify.py` and `render.py`. The programs in `analysis/` are the study analysis source for inspection and authorized use. They are not a single pipeline that can be fitted to the public summaries. They read and write intermediate participant data and require a protected, separate working copy. Use a dedicated environment and storage. Do not point their output at either public package. Never distribute their working directories.

The release replaces workstation-specific paths and removes document assembly, individual case notes and unrelated branches where separable. Multi-purpose study modules may contain additional diagnostics; the result indexes in the companion data release define the reported subset. The script names below are relative to analysis/ and omit .py.

## Private prerequisites

Set `INSOMNIA_STUDY` to an absolute path to an authorized private workspace. The directory must exist. It is separate from both archives. The original data contract consists of:

- HC/ and INSOMNIA/ containing preprocessed resting-state BOLD images in MNI152NLin2009cAsym space, sidecars and confounds (240 volumes). MRI acquisition and upstream preprocessing are not redistributed.
- Insomnia.xlsx for the original clinical workbook and clinical/table1.xlsx for the later clinical table extract. Column and sheet mappings are in run_normative_fc, build_table1_low_motion_samples and the audit modules. Group and subject keys must agree across sources. Do not substitute one workbook for another.
- atlases/ for the Schaefer 400 reference files named in run_normative_fc; Schaefer100/200, canonical gradients, surface resources and subcortical references are obtained by the corresponding modules or supplied from authorized caches. Atlas and template acquisition may need network access. No third-party atlas archive is included.
- derivatives/ for the frozen intermediate analysis tree. The modules expect matching filenames, columns, model settings and preprocessing variants. Several checks require cached intermediate results; having only new BOLD files does not satisfy them.

The public requirements file is for verification and rendering, not a lockfile for all historical analysis environments. Additional research dependencies include openpyxl, statsmodels, pyarrow, joblib, threadpoolctl, BrainSpace and its dependencies, ANTsPyX and TemplateFlow. See analysis_environments.csv for observed versions by stage. The thalamic registration environment used Python 3.11, antspyx 0.6.3 and templateflow 25.1.2. Use separate environments where needed. Exact seed and resampling settings are in the scripts. The restricted pipeline has not been refitted during packaging.

## Where each result comes from

1. **FC and primary score.** run_normative_fc provides the required data extraction, QC and metadata merge only. run_nuisance_sensitivity constructs nuisance variants. run_contrastive_fc_pls, run_contrastive_fc_pls_blocks and run_atlas_affect_replication create cPCA/PLS inputs including atlas-specific FC matrices. run_cv_affect_validation generates repeated out-of-fold scores. Use Schaefer200, default_gsr, low_motion, 10 cPCs, 100 pooled PCs, 20 repeats and five folds for the primary specification. Keep the alternate specifications for the sensitivity modules.
2. **Clinical and revision tables.** build_table1_low_motion_samples computes group comparisons. Published sleep efficiency is 100 times the fraction, including its SD. audit_psychoradiology_r1_flow_g1 supplies participant flow, motion comparisons and direct G1–SDS results. audit_psychoradiology_r2_sex compares means and dispersion; no post-hoc deletion is applied to the primary sample. audit_psychoradiology_r1_fold_education prepares matched 57-control models. calc_response_table2_fixed_score provides the fixed-score test after those fits.
3. **Fig. 1, S1, S2 and Supplementary Table 2.** run_contrastive_fc_estimator_sensitivity computes fixed-score tests and estimator comparisons. run_deep_autoencoder_validation supplies the alternative models. run_contrastive_fc_final_hardening provides shared feature caches. run_contrastive_fc_final_extension supplies outcome-specific models and scan length (stages specificity and scan_length). compile_contrastive_fc_measurement_reliability summarizes windows. calc_psychoradiology_tableS2_fixed_score prepares Table 2a and the intermediate comparator used by recompute_tableS2b_original_pls. Use only the latter for the final alpha series. The comparator is not the reported inference.
4. **Fig. 2.** run_contrastive_fc_symptom_variance_partition, run_contrastive_fc_symptom_representation_extension and run_symptom_domain_double_dissociation supply simultaneous effects, unique contributions, dominance and planned contrasts.
5. **Fig. 3 and S3.** run_primary_model_supplement and run_primary_model_additional_robustness supply network summaries and conditional bootstrap. plot_primary_brain_projection_schaefer200 produces parcel maps. run_cortical_gradient_contrastive_extension builds G1 (default sparsity 0.90; use 0.80 and a separate output folder for sensitivity). audit_psychoradiology_r1_g1_icc_ci estimates split-half intervals. run_network_loading_spatial_null and run_edge_conditional_network_enrichment implement the spatial tests.
6. **Fig. 4, S4–S6 and Supplementary Table 1.** run_connectome_manifold_schaefer200 supplies the legacy M1/M3 columns required by the atlas join. run_thalamocortical_gating_aal3_morel prepares bilateral masks and tests. run_thalamocortical_optimization_extension supplies no-GSR, prediction and reliability checks. run_hierarchical_circuit_extension computes GCC and map tests. run_thalamic_hierarchy_network_decomposition tests reciprocal adjustment.
7. **Fig. 5 and conditional hierarchy analyses.** run_temporal_disjoint_hierarchy_validation produces cross-half results. run_contrastive_fc_uncertainty_extension and run_contrastive_fc_scale_stability_extension supply full-pipeline and canonical-reference checks. run_cross_system_hierarchy_integration supplies direct and conditional associations. update_main_figure_effect_intervals computes fixed-output intervals for F1c, F1d, F4c and F5b. This is a dependency guide, not an instruction to execute every optional stage.

## Restricted scatter panels

An authorized analyst with the frozen ensemble scores and full-window cortical metrics can run `analysis/scatter_inputs.py`. It checks the join and the two residual correlations. Set `INSOMNIA_SCATTERS` to the resulting protected derivatives/restricted_scatter_inputs directory, and `INSOMNIA_OUTPUT` to a private output directory. Run F1b.py and F3h.py individually. The public renderer always skips these panels, even if the private environment variable is set. Any output created from restricted inputs requires its own disclosure review.
