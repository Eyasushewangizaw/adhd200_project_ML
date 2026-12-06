# Research summary – ADHD prediction across U.S. states (NSCH)

**Research question.** Can a model trained on phenotypic survey data from some U.S. states predict parent-reported ADHD in children from states it has never seen?

**Data.** NSCH Topical files for 2024, 2025 (96,514 records; the 2023 upload was a Screener file and was excluded). Cohort: 69,995 children aged 6–17 with a Yes/No answer to `k2q31a`, 17.4% with ADHD reported, from all 51 state-level areas.

**Methods.** Harmonized and validated the survey years; survey-weighted descriptive analysis; outlier review (no removal); leakage control (diagnosis, treatment and treatment-need items excluded); two feature sets (A conservative, B expanded); seven models (dummy, logistic regression, decision tree, random forest, linear and RBF SVM, gradient boosting) tuned by PR-AUC with training-only cross-validation; thresholds chosen on training-data validation predictions; three evaluation strategies – a random 80/20 split, 11 locked unseen states, and leave-one-state-out over 51 states; cluster-bootstrap confidence intervals; SHAP and permutation importance.

**Selected model.** Gradient Boosting with feature set B, chosen by the pre-declared validation metric (macro state-level F1 = 0.630 on development states).

**Did it generalize?** Random-split F1 0.642 (ROC-AUC 0.888) versus leave-one-state-out F1 0.629 (ROC-AUC 0.882); equal-weight state F1 0.631 (range 0.542–0.705). Gap in F1 0.013; the 95% interval of the gap includes zero, so no reliable drop was detected.

**Key findings.**
* Most important predictors (SHAP): k2q34a (Behavior Problems), k7q84_r (Works to Finish Tasks Started), k2q33a (Anxiety), k2q30a (Learning Disability), grades (Grades Received in School).
* Performance varies more between states than between the stronger models; states with higher ADHD prevalence tend to have higher F1, partly because F1 depends on the base rate.
* Feature set A (demographic/family only) is much weaker than set B; most of the signal comes from co-occurring conditions, behaviour and school items, which may follow the diagnosis.

**Limitations.** Parent-reported labels; cross-sectional data (predictors may be consequences of ADHD); unweighted model training; locked-model LOSO (settings tuned on development states); only 2 survey year(s); state is a coarse geographic unit; associations are not causal.

**Next steps.** Add the correct 2023 Topical file; test calibration-based recalibration per state; study fairness across demographic groups; use survey-design-aware variance for model metrics; consider nested LOSO tuning for the final model.


## Part II – improved feature sets (17 vs 27 features, race/ethnicity/insurance excluded from training)

* **Selected model:** Gradient Boosting with the 27-feature expanded, chosen by validation macro state-level F1 on development states.
* **Unseen states (LOSO):** F1 0.588, recall 0.649, balanced accuracy 0.766, ROC-AUC 0.861; state F1 SD 0.031 (worst 0.505).
* **Random split vs LOSO:** F1 0.592 vs 0.588; gap 0.004 (95% CI -0.014 to 0.022).
* **17-feature baseline:** best LOSO macro state F1 0.380 (Gradient Boosting) vs 0.590 with 27 features.
* **Top SHAP features:** k7q84_r, k2q33a, k2q30a, sc_sex, grades.
* Race and ethnicity are used only for fairness evaluation; insurance only in a sensitivity test.
