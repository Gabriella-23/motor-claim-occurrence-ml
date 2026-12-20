# Predicting Claim Occurrence in a Single-Brand Motor Portfolio

An actuarial modeling and machine learning project comparing a classical actuarial baseline (Logistic Regression GLM) with tree-based and ensemble models to predict annual motor insurance claim occurrence (`ClaimNb >= 1`).

## Business Context & Research Question

In motor insurance pricing, accurately estimating claim probability is essential to separate high-risk from low-risk drivers. Actuaries typically rely on GLMs for their interpretability and regulatory stability, while machine learning models can capture non-linear effects and complex interactions (e.g., young driver × high bonus-malus).

**Research Question:** On a single-brand portfolio, do tree-based models rank risky drivers better than a classical actuarial GLM, and is the gain substantial enough to matter for pricing?

## Dataset (`freMTPL2freq` — Brand B2)

* **Source:** French motor third-party liability insurance portfolio (`freMTPL2`, ~2011–2013), filtered on anonymized brand **B2** for portfolio homogeneity and brand-specific pricing relevance.
* **Size:** **159,861** policies (subset of 678,013 total contracts), with **8,128** claims (**5.08%** positive class — heavily imbalanced).
* **Features:** `DrivAge`, `BonusMalus`, `VehPower`, `VehAge`, `VehGas`, `Area`, `Density`, `Region`, and `Exposure` (observed policy duration in years).
* **Data Quality & Preprocessing:**
  * No missing values and no duplicate policies.
  * `Exposure` capped at 1 year (370 policies > 1 year); outliers capped (`VehAge ≤ 20`, `DrivAge ≤ 90`, `BonusMalus ≤ 150`).
  * `Area` removed (redundant with `Density`, Spearman correlation = **0.98**); `Density` log-transformed (`log(Density)`).
  * Rare regions (< 1% of policies) grouped; one-hot encoding, scaling, and outlier capping (`Capper` at the 99.9th percentile) fitted strictly inside the cross-validation pipeline.

## Key Methodological Insight: Annualized Risk Scoring

When ranking drivers using raw predicted probabilities, the risk decile curve was U-shaped because the model sorted policies by **observation duration (`Exposure`)** rather than intrinsic driver risk. By predicting each contract *as if observed for a full year* (`Exposure = 1` at prediction time), the decile curve becomes strictly monotonic and separates the riskiest decile from the safest decile by a factor of **4.1x** (GLM) to **5.7x** (Gradient Boosting).
## Key Visualizations

### Exploratory Data Analysis (Claim Frequency by Risk Factor)
![EDA - Claim frequency by risk factor](figures/pkg_fig_eda.png)

### Risk Ranking by Decile (Annualized Exposure)
![Risk ranking by decile](figures/pkg_fig_decile.png)
## Validation Strategy (Anti-Leakage)

* **Hold-out Test Set:** **20%** (**31,973** policies) strictly isolated until final evaluation (Week 4).
* **Training Set:** **80%** (**127,888** policies) evaluated via stratified 5-fold cross-validation.
* **Hyperparameter Tuning:** randomized search (3-fold CV) on a 40,000-policy subsample, then all models compared on the exact same 5 folds.
* **Primary Metric:** **PR-AUC** (baseline random = **0.051**), chosen over accuracy (a majority-class model reaches **94.9%** accuracy with 0% recall). Secondary metrics: **ROC-AUC** and the **Decile Risk Ratio** (top 10% / bottom 10%).

## Model Comparison (5-Fold Cross-Validation)

| Model | PR-AUC | ROC-AUC | Decile Ratio (D10/D1) |
| :--- | :---: | :---: | :---: |
| GLM (baseline) | 0.104 | 0.652 | 4.1 |
| GLM with splines | 0.110 | 0.662 | 5.0 |
| Decision Tree (tuned) | 0.104 | 0.645 | 4.6 |
| Random Forest (tuned) | 0.114 | 0.668 | 5.4 |
| **Gradient Boosting (tuned)** | **0.121** | **0.675** | **5.7** |
| Gradient Boosting + Undersampling | 0.115 | 0.670 | 5.0 |
| Gradient Boosting + SMOTE | 0.103 | 0.662 | 4.1 |
| Neural Network (MLP) | 0.101 | 0.657 | 4.7 |
| Ensemble — Stacking | 0.122 | 0.676 | 5.7 |

### Key Takeaways & Final Test Results

* **Selected Model:** **`HistGradientBoostingClassifier`**. It improves PR-AUC by **+0.017** (~2 standard deviations) over the baseline GLM. Stacking (+0.001) was discarded in favor of a simpler model.
* **Imbalance Handling:** Class weights (~19x penalty on missed claims) outperformed resampling. SMOTE performed worst because interpolation creates unrealistic synthetic contracts across one-hot encoded categorical variables.
* **Negative Result (Neural Network):** Following Noll, Salzmann & Wüthrich (2020), the MLP failed to beat the GLM on our dataset (4× smaller than the paper's portfolio).
* **Final Test Evaluation (31,973 unseen policies):**
  * **Gradient Boosting:** PR-AUC **0.133** (95% CI `[0.120, 0.149]`), ROC-AUC **0.688**
  * **Baseline GLM:** PR-AUC **0.111**, ROC-AUC **0.656**
  * **Statistical Significance:** Nadeau-Bengio corrected t-test confirms *p* < 0.0001.
* **Error Analysis:** The model detects **94%** of claims for drivers with malus > 100 and **71%** for drivers under 25, but only **7%** on short-term policies (< 3 months). To capture 50% of all claims, 35,693 policies must be flagged (~9% precision), reflecting the high inherent randomness of motor accidents.

## Repository Structure

* `notebooks/02_data_preparation_baseline.ipynb`: EDA, preprocessing, and baseline GLM.
* `notebooks/03_modelisation_comparaison.ipynb`: AutoML v0.2, feature selection (MI, L1, RFE), model benchmarking, and error analysis.
* `notebooks/04_evaluation_finale_validation.ipynb`: leakage-free `Capper` pipeline, statistical testing, learning curve, and final test evaluation.

## Note on Data

Raw insurance data (`freMTPL2freq.csv`) is not included in this repository due to file size and confidentiality constraints.
