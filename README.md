# Does an ADHD Model Work at a New Site?

Abenezer Ghiday and Eyasu Shiferaw
CIS 631 Machine Learning, Minnesota State University, Mankato

Repository: https://github.com/Eyasushewangizaw/adhd200_project_ML (branch `abenezer_main`)

## Overview

Most ADHD prediction models are tested on data from the same hospitals or regions they were trained on. That can make a model look better than it is, because it may be learning *where* the data came from instead of anything about ADHD. In this project we test models on sites they have never seen and compare that to the usual mixed-site test.

We use two datasets that sit at opposite ends:

- **ADHD-200**, where each hospital recruited its own children and collected data its own way, so the site is tied to both the inputs and the label.
- **NSCH 2023–2025**, a national survey that asks the same questions in every U.S. state, so there is no "site" difference in how the data were collected.

The models are research models only. They are not meant for diagnosing or screening children.

### Research questions

1. How much worse does a model do at a new hospital or state than on a mixed-site test?
2. When it does worse, why? Is it the people at that site or the way the site collected its data?
3. Can the inputs tell which hospital or state a child came from?
4. Is the model picking up ADHD, or just age, sex and site differences?

## Datasets

Everything is in `data_set/`.

| Dataset | Location | Description | Source |
|---|---|---|---|
| ADHD-200 resting-state fMRI | `data_set/ADHD200_CC200_TCs_filtfix/` | Preprocessed brain-region time series (CC200 atlas, 200 regions) for the 776 training subjects from 9 sites | [ADHD-200 Consortium](http://fcon_1000.projects.nitrc.org/indi/adhd200/), Athena preprocessing by the [Neuro Bureau](https://www.nitrc.org/plugins/mwiki/index.php/neurobureau:AthenaPipeline) |
| ADHD-200 phenotypic | `data_set/ADHD200_training_pheno/`, `data_set/ADHD200_testing_pheno/` | Age, sex, handedness, IQ, medication status and diagnosis for each site (training and test release) | ADHD-200 Consortium |
| ADHD-200 phenotypic (combined) | `data_set/NITRC-multi-file-downloads/adhd200_preprocessed_phenotypics.tsv` | Gives the diagnoses for the test release, which brings the phenotypic sample to 947 children | NITRC |
| NSCH 2023–2025 | `data_set/NSCH_2023_2025.zip` | Topical survey files (`.dta`) and the Census codebooks (`.do`) for 2023, 2024 and 2025 | [U.S. Census Bureau](https://www.census.gov/programs-surveys/nsch/data/datasets.html) |
| NSCH labels | `data_set/nsch_topical_labels.json` | Variable descriptions and answer codes taken from the Census codebooks | U.S. Census Bureau |

The NSCH files are kept zipped. The notebooks unzip them into `data_set/NSCH_2023_2025/` the first time they run, or you can unzip them yourself.

## Code

All notebooks are in `code/`.

| Notebook | Dataset | What it does |
|---|---|---|
| `ADHD200_Pipeline .ipynb` | ADHD-200 fMRI | Builds connectivity features from the brain time series and compares mixed-site and leave-one-site-out results |
| `phenotypic_baseline.ipynb` | ADHD-200 phenotypic | Part I is the 776-subject baseline. Part II covers 947 subjects, the site-prediction audit, confound-only models, corrected leave-one-site-out reporting, repeated seeds, permutation tests and the failure analysis for KKI and Peking_2 |
| `ADHD_Cross_State_Generalization_Improved.ipynb` | NSCH | Main NSCH notebook. Parts I–II cover feature sets, thresholds, model comparison and tuning. Part III covers the early-signal model, calibration, label shift, the state audit and the comparison with earlier NSCH studies |
| `ADHD_Cross_State_Generalization_Better_Features.ipynb` | NSCH | Tests whether better features, rather than more tuning, help in unseen states. It reads results from the Improved notebook, so run that one first |
| `ADHD_Cross_State_Generalization_Research.ipynb` | NSCH | First NSCH notebook (six models, four split methods, SHAP) |
| `ADHD_Cross_State_Generalization_Research 1 (3).ipynb` | NSCH | Shorter, earlier version of the first NSCH notebook (from Eyasu's branch) |
| `ADHD_Cross_State_Generalization_Research_full_analysis.ipynb` | NSCH | Earlier full analysis written for the 2024–2025 files |

Results, figures and saved models are written to `output/` when a notebook runs. That folder is not tracked in Git.

## Methodology

**Evaluation.** Every model is tested two ways:

- **Mixed-site test:** stratified 5-fold cross-validation with all sites shuffled together (repeated over 10 seeds for ADHD-200).
- **New-site test:** leave one hospital or state out, train on the rest, test on the one left out, and repeat for every site.

The gap between the two shows how much a model depends on knowing the site. For NSCH we also use grouped k-fold by state, 11 states held out from the start, and a time test (train on 2023–2024, test on 2025).

**ADHD-200 fMRI.** For each subject we correlate the time series of every pair of brain regions, drop region pairs that are missing for every subject, then fill the rest with the mean, standardize, reduce to 100 PCA components and fit logistic regression.

**ADHD-200 phenotypic.** Inputs are age, sex, handedness, full-scale IQ, medication status and site, in several feature sets. Any ADHD subtype counts as ADHD. Models are logistic regression and random forest, with all preprocessing done inside each fold. We also check whether the inputs can predict the site, run confound-only models, use permutation tests, and report bootstrap confidence intervals.

**NSCH.** The sample is 103,353 children aged 6–17 in 51 states (the 50 states and DC). The label is a parent's report that a doctor said the child has ADHD. We keep early-signal inputs separate from answers that can follow a diagnosis (label-adjacent), and never use treatment or medication items. We compare logistic regression, linear SVM, random forest, gradient boosting and other models. The decision threshold is chosen on training states only, and we also check calibration, label shift between states and fairness across groups.

Seed 42 is used throughout.

## Running the project

1. Clone the repository and switch to the branch:
   ```
   git clone https://github.com/Eyasushewangizaw/adhd200_project_ML.git
   cd adhd200_project_ML
   git checkout abenezer_main
   ```
2. Set up Python 3.14 (we used Anaconda) with these packages: numpy, pandas, scipy, scikit-learn, statsmodels, matplotlib, seaborn, joblib, shap, xgboost, lightgbm, catboost, imbalanced-learn and optuna. Our runs used pandas 3.0.3, scikit-learn 1.9.0 and XGBoost 3.4.1.
3. Open a notebook in `code/` and run it top to bottom. Each notebook first moves to the repository root, so it can be started from `code/` or from the root. The NSCH data are unzipped automatically on the first run.

Run times on our machine (18 cores):

- `ADHD200_Pipeline .ipynb`: a few minutes.
- `phenotypic_baseline.ipynb`: about 20 minutes.
- `ADHD_Cross_State_Generalization_Improved.ipynb`: about 1 hour for the setup sections plus Part III. A full run including Parts I–II took about 20 hours.
