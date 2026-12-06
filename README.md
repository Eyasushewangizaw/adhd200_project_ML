# adhd200_project_ML

**When does an ADHD model fail at a new site?** One research question tested on two datasets:

* **ADHD-200, phenotypic data only:** 947 labelled children from 9 research sites. Inputs are age, sex, handedness, IQ, medication status and site.
* **National Survey of Children's Health (NSCH) 2023–2025:** 103,353 children aged 6–17 from 51 state-level areas.

The models predict a site's research diagnosis (ADHD-200) or a parent's report of a provider diagnosis (NSCH). They are evaluation research, not diagnostic or screening tools.

Abenezer Ghiday & Eyasu Shiferaw · CIS 631 Machine Learning · Minnesota State University, Mankato

## Notebooks

| Notebook | What it contains |
|---|---|
| `phenotypic_baseline.ipynb` | ADHD-200 phenotypic study. **Part I:** the original 776-subject baseline. **Part II:** the professor's feedback (947 subjects, site audit, confound-only models, corrected LOSO reporting, rerun without Pittsburgh and WashU, 10 seeds, permutation and gap tests, failure analysis of KKI and Peking_2, label shift). |
| `ADHD_Cross_State_Generalization_Improved.ipynb` | NSCH study. **Parts I–II:** feature sets, thresholds, 14 algorithms, Optuna tuning, fairness. **Part III:** the professor's feedback (early-signal headline, label-adjacent flags, 10 seeds, gap and permutation tests, calibration, label shift, state audit, state-ID test, prior-study and leakage comparison, failure analysis, threats to validity). |
| `ADHD_Cross_State_Generalization_Research.ipynb` | First NSCH notebook (Presentation 5 results). |
| `ADHD200_Pipeline .ipynb` | Earlier ADHD-200 connectivity (MRI) pipeline, kept for reference; not part of the current phenotypic-only scope. |

## Data

All data is in the repository. The NSCH survey files are stored as one zip file, `data/NSCH_2023_2025_topical_Stata.zip` (17 MB).

| Folder | Source |
|---|---|
| `data/ADHD200_training_pheno/`, `data/ADHD200_testing_pheno/` | ADHD-200 phenotypic files per site (training and test release) |
| `data/NITRC-multi-file-downloads/adhd200_preprocessed_phenotypics.tsv` | ADHD-200 preprocessed-release phenotypics; provides the test-release diagnoses (Brown's 26 are "pending" and excluded) |
| `data/NSCH_2023_2025_topical_Stata.zip` → unzips to `data/NSCH 2023–2025/nsch_2023e_topical.dta`, `nsch_2024e_topical.dta`, `nsch_2025e_topical.dta` | U.S. Census Bureau NSCH topical public-use files (https://www.census.gov/programs-surveys/nsch/data/datasets.html) |
| `reference/nsch_topical_labels.json` | NSCH variable descriptions and answer codes |

## Reproduce the main results

1. Unzip the NSCH data inside `data/` (`cd data && unzip NSCH_2023_2025_topical_Stata.zip`). Use the repository root as the working directory.
2. Create an environment with the versions below (Anaconda, Python 3.14).
3. Run `phenotypic_baseline.ipynb` top to bottom. This takes about 25 minutes on 18 cores and writes `output/adhd200_phenotypic_partII/`.
4. Run `ADHD_Cross_State_Generalization_Improved.ipynb`:
   * **Part III only:** run Sections 1–3 (setup), then Part III. This takes about 1 hour and writes `output/nsch_partIII/`.
   * **Full run:** Parts I–II took about 20.5 hours (Section 22 is about 11 hours), and Part III adds about 1 hour.
5. Random seed: 42 everywhere. The repeated runs use seeds 0–9.

**Library versions used for this run:** Python 3.14.6 · scikit-learn 1.9.0 · XGBoost 3.4.1 · LightGBM 4.7.0 · CatBoost 1.2.10 · imbalanced-learn 0.14.2 · Optuna 5.0.0, plus numpy, pandas, statsmodels and SHAP. Exact versions are written to `output/nsch_partIII/environment_versions.json` and `output/adhd200_phenotypic_partII/environment_versions.json`.

## Settings, fold assignments and feature lists

| File | Contents |
|---|---|
| `output/nsch_improved/experiment_settings.json` | Locked NSCH feature sets (R, E1, D, N), exclusions, never-inputs, tuned settings, the 11 untouched states |
| `output/nsch_partIII/variables_roles_recodes.csv` | Every NSCH variable: description, tier, role (E1 / label-adjacent / excluded / audit-only), recode, % missing |
| `output/nsch_partIII/state_fold_assignment.csv` | Each state's LOSO fold, GroupKFold fold and grouped fold for seeds 0–9 |
| `output/nsch_partIII/child_split_assignment.csv.gz` | Random-split assignment of every child (by household ID) |
| `output/adhd200_phenotypic_partII/subjects_947.csv` | Every ADHD-200 subject with site, release, label and recoded inputs |
| `output/adhd200_phenotypic_partII/site_table.csv`, `subtype_coding.csv`, `missingness_by_site.csv` | Site list, subtype collapse and missing data by site |

## Where every table and figure comes from

| Result | File |
|---|---|
| ADHD-200 mixed vs LOSO, all feature sets, 10 seeds | `output/adhd200_phenotypic_partII/all_results_by_seed.csv`, `summary_mixed_vs_loso.csv` |
| ADHD-200 corrected LOSO reporting, per-site metrics | `loso_corrected_reporting.csv`, `loso_per_site_phenotypeB_LR.csv` |
| ADHD-200 permutation test, gap test | `permutation_test_loso_auc.csv`, `gap_test_mixed_vs_loso.csv` |
| ADHD-200 site audit, confound checks | `site_audit.csv`, `site_audit_permutation.csv`, `confound_checks.csv` |
| ADHD-200 failure analysis, label shift | `failure_analysis_sites.csv`, `label_shift_correction.csv`, `em_site_rate_estimates.csv` |
| NSCH every model × protocol | `output/nsch_partIII/results_all_models_protocols.csv`, `models_by_validation_strategy.csv` |
| NSCH 10 seeds, gap test, permutation tests | `repeated_seeds_mixed_vs_grouped.csv`, `gap_test_mixed_vs_loso.csv`, `permutation_test_loso_auc.csv` |
| NSCH calibration, label shift, covariate shift | `calibration_summary.csv`, `calibration_by_state_loso.csv`, `label_shift_correlations.csv`, `shift_drivers.csv`, `label_shift_correction.csv` |
| NSCH state audit, state-ID test | `state_audit.csv`, `state_audit_permutation.csv`, `state_id_test.csv`, `demographic_confound_checks.csv` |
| NSCH prior-study and leakage comparison | `prior_study_feature_pools.csv`, `prior_study_m_style_protocol.csv` |
| NSCH failure analysis, fairness, weights | `failure_analysis.csv`, `state_profile_E1.csv`, `fairness_E1_N_loso.csv`, `weighted_vs_unweighted.csv` |
| Figures | `output/adhd200_phenotypic_partII/figures/`, `output/nsch_partIII/figures/` |

## Reports

`reports/` holds the research proposal (`ADHD_Generalization_Research_Proposal.docx`), the progress presentation (`ADHD_Generalization_Progress_Presentation.pptx`) and the feedback implementation summary (`Feedback_Implementation_Summary.docx`).
