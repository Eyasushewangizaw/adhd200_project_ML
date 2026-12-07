# Does an ADHD Model Generalize to Unseen Sites?

Abenezer Ghiday and Eyasu Shiferaw

Minnesota State University, Mankato

CIS 631 – Machine Learning

## About the Project

This is our course project. We study whether a machine learning model that predicts ADHD still works when it is tested on a hospital or U.S. state it has never seen.

Most ADHD prediction studies mix data from all sites when they split it into training and test sets. A model can then score well by learning which site a child came from instead of learning anything about ADHD. We compare that usual setup with a stricter test on unseen sites.

We used two datasets in this project:

1. **ADHD-200 brain MRI data.** Resting-state brain scans from 9 research hospitals, plus each child's basic information (age, sex, handedness, IQ).
2. **NSCH 2023–2025.** A national parent survey that asks the same questions in all 50 U.S. states and Washington, D.C.

**Why we moved from MRI data to NSCH.** We started with the ADHD-200 brain MRI data. Our MRI model reached ROC-AUC 0.632 on a mixed-site test but only 0.516 at a hospital it had not seen, which is close to chance. On the mixed-site test its accuracy (0.622) was also below the 0.635 a model gets by always predicting "no ADHD". A model using only the children's basic information did better than the MRI model at new hospitals. ADHD-200 is also small (947 labelled children from 9 sites), and each hospital collected its data in its own way.

We therefore added NSCH, a much larger dataset (103,353 children) with 51 places to test on and the same questionnaire everywhere. The two datasets let us compare a setting where sites collect data differently (ADHD-200) with one where they do not (NSCH). ADHD-200 stays in the project for that comparison.

These are research models only. They are not tools for diagnosing or screening children.

## Research Questions

**Main question:** Does an ADHD prediction model trained on some hospitals or states still work on a hospital or state it has never seen?

**Supporting questions:**

1. How does model performance change from a mixed-site test to an unseen-site test?
2. When performance drops, is it because of the children at that site or the way the site collected its data?
3. Can the input data tell which hospital or state a child came from?
4. Is the model detecting ADHD, or only differences in age, sex and site?

## Datasets

All data are in the `data_set/` folder. The NSCH survey files are stored as a ZIP file (`NSCH_2023_2025.zip`), which must be extracted before running the notebooks (see How to Run).

| Dataset | What it contains | Files | Source |
|---|---|---|---|
| ADHD-200 brain MRI (resting-state fMRI) | Brain-region time series (CC200 atlas, 200 regions) for the training subjects from 9 sites, preprocessed with the Athena pipeline | `ADHD200_CC200_TCs_filtfix/` | [ADHD-200 Consortium](https://fcon_1000.projects.nitrc.org/indi/adhd200/); [Neuro Bureau Athena preprocessing](https://www.nitrc.org/plugins/mwiki/index.php/neurobureau:AthenaPipeline) |
| ADHD-200 phenotypic data | Age, sex, handedness, IQ, medication status and diagnosis for each site (training and test releases) | `ADHD200_training_pheno/`, `ADHD200_testing_pheno/` | [ADHD-200 Consortium](https://fcon_1000.projects.nitrc.org/indi/adhd200/) |
| ADHD-200 combined phenotypic file | Diagnoses for the test release, which brings the sample to 947 labelled children | `NITRC-multi-file-downloads/adhd200_preprocessed_phenotypics.tsv` | [Neuro Bureau on NITRC](https://www.nitrc.org/projects/neurobureau) |
| NSCH 2023–2025 | Topical survey files (`.dta`) and the official codebooks (`.do`) for 2023, 2024 and 2025 | `NSCH_2023_2025.zip` | [U.S. Census Bureau, NSCH datasets](https://www.census.gov/programs-surveys/nsch/data/datasets.html) |
| NSCH variable labels | Variable descriptions and answer codes taken from the official codebooks | `nsch_topical_labels.json` | [U.S. Census Bureau, NSCH datasets](https://www.census.gov/programs-surveys/nsch/data/datasets.html) |

**ADHD-200 label:** the research diagnosis made at each site. All ADHD subtypes are counted as ADHD.

**NSCH label:** a parent's answer to whether a doctor or other health care provider ever said the child has ADHD. The NSCH sample is 103,353 children aged 6–17 from the 50 U.S. states and Washington, D.C. About 16.9% have ADHD reported.

## Methodology

**Two kinds of testing.** We test every model in two ways:

- **Mixed-site testing:** all children are shuffled together and split into 5 parts (5-fold cross-validation). Every hospital or state appears in both training and testing, so the model may benefit from what it learned about each site.
- **Unseen-site testing:** we leave one hospital or state out, train on all the others, and test on the one left out. We repeat this for every site. This shows how the model would do at a new place.

If a model does much better on the mixed-site test than on the unseen-site test, it is likely relying on site differences.

**ADHD-200 brain MRI.** For each child we compute the correlation between every pair of brain regions. We drop region pairs that are missing for every child, fill the remaining missing values with the mean, standardize the features, reduce them to 100 components with PCA, and train logistic regression.

**ADHD-200 phenotypic data.** We use age, sex, handedness, full-scale IQ, medication status and site in several feature sets, with logistic regression and random forest. We repeat the mixed-site test with 10 random seeds, check whether the inputs can predict the site, train models on age, sex and site only, use permutation tests, and report bootstrap confidence intervals. The notebook also includes an analysis of model performance at the two weakest sites, KKI and Peking_2.

**Site audits and confound checks.** To see whether the inputs give away where a child came from, we also train models whose label is the hospital (ADHD-200) or the state (NSCH) instead of ADHD. These use stratified 5-fold cross-validation, balanced accuracy, Cohen's kappa and permutation tests. We also train confound-only models (age, sex and site) and check whether adding the site helps only on sites the model has already seen.

**NSCH.** We compare logistic regression, linear SVM, random forest, gradient boosting and other models. Inputs are split into early-signal features and features related to an existing diagnosis (answers a parent may give because the child already has a diagnosis). Treatment and medication questions are never used. Besides mixed-state and unseen-state testing, we also hold out 11 states from the start and test on a later year (train on 2023–2024, test on 2025). The decision threshold is chosen using training states only. We also check calibration, differences in ADHD rates between states, and fairness across groups.

All preprocessing is fitted inside the training folds only, and the random seed is 42 throughout.

## Results

All numbers below come from the notebook outputs and use the unseen-site test unless noted.

**ADHD-200 (ROC-AUC)**

| Model | Mixed-site test | Unseen-site test |
|---|---|---|
| Brain MRI connectivity, logistic regression (768 children) | 0.632 | 0.516 |
| Phenotypic data: age, sex, handedness, IQ, logistic regression (947 children) | 0.721 | 0.704 |
| Same phenotypic data plus the site | 0.805 | 0.693 |
| Site only | 0.698 | 0.518 |
| Confound-only model: age, sex and site | 0.773 | 0.628 |

Adding the site improves the mixed-site score but not the unseen-site score. Without the site, the phenotypic model loses only 0.020 (95% CI 0.010 to 0.029); with age, sex and site it loses 0.147 (95% CI 0.119 to 0.176). Mixed-site values are means over 10 seeds. The MRI model was run once and was not tuned.

**Can the inputs tell where a child came from?**

| Dataset | Label | Balanced accuracy | Chance level |
|---|---|---|---|
| ADHD-200 (age, sex, handedness, IQ) | Hospital (9 classes) | 0.314 | 0.111 |
| NSCH (early-signal features) | State (51 classes) | 0.048 | 0.020 |

In ADHD-200 the child's basic information identifies the hospital about as well as it identifies ADHD. In NSCH the survey answers barely identify the state. The hospital audit uses the phenotypic data only; the same audit on brain connectivity features has not been done yet.

**NSCH (unseen states)**

| Stage | Model | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| Original | Linear SVM, 27 features | 0.459 | 0.738 | 0.566 | 0.860 | 0.591 |
| Improved | Gradient boosting, feature set D, tuned threshold | 0.601 | 0.664 | 0.631 | 0.886 | 0.665 |
| Improved | Gradient boosting, feature set N* | 0.641 | 0.704 | 0.671 | 0.907 | 0.715 |
| Latest (main result) | Gradient boosting, early-signal features only | 0.454 | 0.566 | 0.504 | 0.806 | 0.505 |

\* Set N includes features related to an existing diagnosis (`memorycond`, `hcability`), so part of its gain likely comes from parents reporting symptoms of a diagnosis the child already has.

The latest model uses early-signal features only. Its scores are lower, but it gives a fairer picture of how well ADHD can be predicted before a diagnosis. For reference, a model that always predicts "no ADHD" has a PR-AUC of 0.169. For every NSCH model, the difference between the mixed-state and unseen-state tests was less than 0.003 ROC-AUC.

**Why some states do worse.** The five weakest states for the final model (Nevada, Oklahoma, California, Washington and Hawaii) have less reported ADHD (13.4% against 17.8% in the other states). Across all 51 states, precision rises with the state's ADHD rate (Spearman ρ = 0.70), while ranking quality does not. This points to label shift. A label-free correction did not fix it.

**Comparison with a published NSCH model.** We rebuilt the model of Namasse et al. (2025) on NSCH 2024 (44,606 children aged 3–17, target: currently has ADHD). With the ADHD follow-up questions as inputs, every model scores close to 100%, because those questions are only asked when the child already has a diagnosis. Without these six ADHD items, the best model (XGBoost) reaches ROC-AUC 0.920, and it still works on unseen states (0.932), grouped state folds (0.930), unseen regions (0.928) and the next survey year (0.931). See `code/NSCH_Replication_and_Better_Features_Check.ipynb`.

**Comparison with the designs of earlier NSCH studies.** Part III of the final notebook re-ran our own protocol with the kinds of inputs and class balancing used in earlier studies. Balancing the classes before the train/test split raised ROC-AUC from 0.899 to 0.979 for the same random forest. Under the unseen-state test, adding treatment and service items to set N raised ROC-AUC from 0.907 to 0.938, and adding the ADHD follow-up questions raised it to 1.000. Our own models never use these items, which is one reason our scores are lower than published ones.

## Selected Final Model

Our final model is **gradient boosting (`HistGradientBoostingClassifier`) on the NSCH early-signal features (E1)**, with the decision threshold chosen on the training states only. It is in `code/Final_NSCH_2023_2025_ADHD_Cross_State_Generalization.ipynb` (see the "Selected Final Model" section at the top of the notebook).

| Unseen states (leave-one-state-out) | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|
| Final model: gradient boosting, early-signal features (E1) | 0.454 | 0.566 | 0.504 | 0.806 | 0.505 |
| For comparison: always predict "no ADHD" | – | – | – | 0.500 | 0.169 |
| For comparison: demographics only | – | – | – | 0.589 | 0.204 |

**Why we picked it**

- **It fits our research question.** We want to know how well ADHD can be predicted from information that is available before a diagnosis. The early-signal set leaves out current behavior, school and other-diagnosis questions, as well as treatment, medication, race, ethnicity, insurance and the state.
- **Higher-scoring models partly recognize children who are already diagnosed.** Feature set N reached F1 0.671 and ROC-AUC 0.907, but it uses answers a parent may give because the child already has ADHD (`memorycond`, `hcability`). We report it only for comparison.
- **It works in states it has never seen.** Results on mixed and unseen states differ by less than 0.003 ROC-AUC, and the model is clearly better than chance and than a demographics-only model.
- **A simpler model was enough.** Trying 14 algorithms, Optuna tuning and ensembles added almost nothing.

**Limitations.** Some early-signal items (early developmental diagnoses, parent stress) may partly follow ADHD-like behavior. Precision is low, especially in states where reported ADHD is less common, and the label is a parent report rather than a clinical diagnosis. The model is for research only and must not be used to screen or diagnose children.

## Answers to the Research Questions

| Question | Short answer | Status |
|---|---|---|
| Main: does a model work on a hospital or state it has never seen? | It depends on whether the inputs encode the site. The brain MRI model and models that use the hospital did not transfer; models based on child characteristics or a standard survey did | Partly answered |
| 1. Mixed-site vs unseen-site performance | Large drop for the brain MRI model (0.632 to 0.516) and for models that use the hospital (0.11–0.15); small drop with basic child information (0.020); no drop in NSCH (< 0.003 ROC-AUC) | Answered |
| 2. The children or the data collection? | Weak sites and states are best explained by a different ADHD rate (label shift) and, for Peking_2, an almost all-boy sample. A label-free correction did not help. Scanner and head-motion differences could not be tested | Partly answered |
| 3. Can the inputs tell the hospital or state? | Yes for ADHD-200 hospitals (about as well as they identify ADHD), barely for NSCH states. Not yet tested with brain connectivity features | Partly answered |
| 4. ADHD, or age, sex and site? | In ADHD-200, age is mostly a hospital variable and the hospital helps only on hospitals already seen, while IQ and sex carry signal within hospitals. In NSCH, age and sex are weak and the state adds nothing. The highest NSCH scores come from answers that may follow a diagnosis. No result shows that a model detects ADHD itself rather than a recorded diagnosis | Partly answered |

**Still to do:** a site audit on brain connectivity features; a stronger MRI connectivity model (for example tangent-space connectivity with nested tuning and at least 10 seeds), with a permutation test of its unseen-site score; head-motion checks; connectivity and phenotypic models on the same 768 children; and, after that, ComBat harmonization fitted on the training hospitals only. For NSCH, calibrating to each state's published ADHD rate and testing on the 2026 survey.

## Repository Structure

GitHub repository: https://github.com/Eyasushewangizaw/adhd200_project_ML

```
README.md
code/
    Final_NSCH_2023_2025_ADHD_Cross_State_Generalization.ipynb
    ADHD200_MRI_Connectivity_Pipeline.ipynb
    ADHD200_Phenotypic_Baseline.ipynb
    NSCH_2024_2025_ADHD_Full_Analysis.ipynb
    NSCH_2023_2025_ADHD_Research.ipynb
    NSCH_2023_2025_ADHD_Better_Features.ipynb
    NSCH_Replication_and_Better_Features_Check.ipynb
data_set/
    ADHD200_CC200_TCs_filtfix/
    ADHD200_training_pheno/
    ADHD200_testing_pheno/
    NITRC-multi-file-downloads/
    NSCH_2023_2025.zip
    nsch_topical_labels.json
```

**Notebooks**

`Final_NSCH_2023_2025_ADHD_Cross_State_Generalization.ipynb` is our final notebook and has the main results. The other notebooks are from earlier stages of the project, when we were working with different datasets (ADHD-200 brain MRI, ADHD-200 phenotypic data, and the NSCH 2024–2025 files before the 2023 file was added). We kept them because they show how the project developed and why we changed direction. Each file name includes the dataset it uses.

| Order | Notebook | Dataset | Contents |
|---|---|---|---|
| Final | `Final_NSCH_2023_2025_ADHD_Cross_State_Generalization.ipynb` | NSCH 2023–2025 | Parts I–II: feature sets, threshold tuning and model comparison. Part III: early-signal model, calibration, state differences and comparison with earlier NSCH studies |
| 1 | `ADHD200_MRI_Connectivity_Pipeline.ipynb` | ADHD-200 brain MRI | Connectivity features; mixed-site vs unseen-site testing |
| 2 | `ADHD200_Phenotypic_Baseline.ipynb` | ADHD-200 phenotypic | Part I: 776-child baseline. Part II: 947 children, site checks, repeated seeds, permutation tests, analysis of model performance |
| 3 | `NSCH_2024_2025_ADHD_Full_Analysis.ipynb` | NSCH 2024–2025 | First, longer NSCH analysis. It was written for the 2024–2025 files only and does not run unchanged on the three-year data, because the 2023 survey does not include the `moves` question |
| 4 | `NSCH_2023_2025_ADHD_Research.ipynb` | NSCH 2023–2025 | First NSCH baseline: six models, four split methods, SHAP |
| 5 | `NSCH_2023_2025_ADHD_Better_Features.ipynb` | NSCH 2023–2025 | Tests whether better features help more than extra tuning. It reads results from the final notebook, so run that one first |
| 6 | `NSCH_Replication_and_Better_Features_Check.ipynb` | NSCH 2023–2025 | Part A: rebuilds our replication of a published NSCH model (Namasse et al., 2025) and tests it on unseen states and the next year. Part B: re-runs the Better Features notebook unchanged and saves its result files. The re-run matches the results reported in our paper to within 0.005 on every metric. The whole notebook takes about 45 minutes |

## How to Run

1. Clone the repository and switch to our branch:
   ```
   git clone https://github.com/Eyasushewangizaw/adhd200_project_ML.git
   cd adhd200_project_ML
   git checkout abenezer_main
   ```
2. Install Python 3.14 (we used Anaconda) and these packages:
   ```
   pip install numpy pandas scipy scikit-learn statsmodels matplotlib seaborn joblib shap xgboost lightgbm catboost imbalanced-learn optuna jupyter
   ```
3. Extract the ZIP dataset files before running the notebooks. Unzip `data_set/NSCH_2023_2025.zip` inside `data_set/`, so that the survey files end up in `data_set/NSCH_2023_2025/`:
   ```
   cd data_set
   unzip NSCH_2023_2025.zip
   cd ..
   ```
4. Start Jupyter, open a notebook in `code/` and run all cells from top to bottom.
   - Each notebook first moves to the repository root, so it can be started from `code/` or from the root.
   - Results, figures and saved models are written to an `output/` folder, which is not tracked in Git.
