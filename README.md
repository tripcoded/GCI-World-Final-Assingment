# Customer Churn Risk Modeling and Business Impact Analysis

![Python](https://img.shields.io/badge/Python-3-scikit?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange)
![Notebook](https://img.shields.io/badge/Google%20Colab-Ready-F9AB00?logo=googlecolab&logoColor=white)

**A reproducible data-science project for predicting telecom customer churn, comparing interpretable and non-linear models, and estimating the financial impact of targeted retention.**

## Project at a Glance

| Item | Details |
|---|---|
| Problem | Identify customers at elevated churn risk and support an evidence-based retention strategy |
| Dataset | 100,000 customer records from `Client.csv` and `Record.csv` |
| Target | `churn` — customer leaves 31–60 days after the observation date |
| Development data | 80,000 customers |
| Hold-out test data | 20,000 customers |
| Final model | `HistGradientBoostingClassifier` |
| Validation | 5-fold stratified cross-validation plus one final hold-out evaluation |
| Primary metric | ROC-AUC, supported by PR-AUC, Brier score, log loss, calibration, and lift |

## Executive Summary

The notebook:

1. Audits and merges telecom customer and usage records.
2. Handles missing values and categorical features inside training-fold-safe pipelines.
3. Compares logistic regression with a gradient-boosted decision-tree model.
4. Selects the model using development data only.
5. Evaluates it once on a 20% hold-out test set.
6. Rescales the findings for a realistic 1% market churn rate.
7. Converts model results into scenario-based retention recommendations.

The final gradient-boosting model produced:

- **Hold-out ROC-AUC:** `0.6917`
- **Hold-out PR-AUC:** `0.6792`
- **Hold-out Brier score:** `0.2218`
- **Hold-out log loss:** `0.6333`
- **ROC-AUC 95% bootstrap interval:** `0.6849–0.6988`

For an illustrative population of one million customers at a 1% real-world churn rate, prioritizing the **top 12%** by predicted risk could reach approximately **18.8% of leavers** on the hold-out test set. At the same cutoff, the estimated annual net value is approximately:

| Scenario | Annual net value |
|---|---:|
| Conservative | approximately **-USD 550k** |
| Base | approximately **+USD 143k** |
| Optimistic | approximately **+USD 1.27M** |

These figures are assumptions-based, not guaranteed forecasts. The notebook's recommendation is to run a randomized pilot with a control group before scaling a retention offer.

## Key Findings

- The gradient-boosting model outperformed logistic regression on every development and hold-out metric.
- The test ROC-AUC (`0.6917`) was close to the development out-of-fold ROC-AUC (`0.6898`), with no obvious overfitting.
- The strongest practical risk signals were:
  - customer tenure;
  - equipment age;
  - changes in recent usage;
  - revenue and monthly billing patterns.
- Tenure showed elevated churn around approximately 12–14 months.
- Churn increased noticeably when equipment age passed roughly 300 days.
- The model is a **moderate prioritizer**, not a precise individual-level predictor.
- The project does not claim that a retention offer caused or would prevent churn. Causal effectiveness must be measured through experimentation.

## Business Interpretation

The project evaluates a ranked retention campaign rather than a universal intervention:

1. Rank customers by model-predicted risk.
2. Choose a campaign cutoff based on development data.
3. Estimate the number of leavers reached and stayers contacted.
4. Compare benefit assumptions against the cost per contact.
5. Recommend a pilot where the real save rate can be measured.

In the base scenario:

- Retention offer save rate: **10%**
- Extra customer months retained: **12**
- Cost per contact: **USD 0.50**
- Contribution margin: **30%**
- Estimated model cutoff: **top 12%**
- Estimated break-even save rate on hold-out data: approximately **7.0%**

The test-based Base result remained positive in the reported bootstrap interval, but sensitivity analysis showed that the economic case changes sharply with offer cost and save rate. This makes a controlled experiment more valuable than immediately deploying at scale.

## Research and Professional Relevance

This project demonstrates capabilities valued in advanced data-science research and industry:

- **Applied quantitative research:** converts an operational problem into a measurable machine-learning question.
- **Scientific rigor:** uses cross-validation, hold-out testing, calibration, bootstrap uncertainty, and error analysis.
- **Responsible AI practice:** separates prediction from causation and documents assumptions and limitations transparently.
- **Decision-oriented analysis:** translates model output into cost, revenue, risk, and campaign scenarios.
- **Explainability:** identifies and interprets the model's strongest signals while avoiding unsupported causal claims.
- **Communication:** presents technical findings clearly for both technical and non-technical stakeholders.
- **Ethical awareness:** excludes a sensitive attribute from the model and avoids using demographic fields as targeting rules.
- **Reproducibility:** provides fixed splits, stated random seeds, validation procedures, and a complete execution workflow.

The notebook emphasizes the full analytical process rather than only a final model score. It records model comparisons, methodological decisions, weak alternatives, limitations, sensitivity analysis, and a plan for controlled validation—qualities associated with strong research and evidence-based professional work.

## Methodology

### 1. Data Audit

- Confirmed source files and folder structure.
- Inspected dimensions, column types, duplicates, and missing values.
- Checked customer identifiers and merge validity.
- Examined unusual and negative values before modeling.

### 2. Merge and Split

The customer-level `Client.csv` and usage-level `Record.csv` tables were merged on `Customer_ID`.

- Development: 80,000 customers
- Hold-out test: 20,000 customers
- Stratified split with a fixed random state
- No overlap between development and hold-out customer IDs

A time-based split was not possible because the dataset contains no observation date.

### 3. Leakage-Controlled Validation

All preprocessing and cross-validation were designed to avoid target leakage:

- numeric median imputation;
- categorical missing-value handling and one-hot encoding;
- quantile transformation where used;
- preprocessing fitted inside each training fold;
- hold-out test data withheld until final evaluation.

### 4. Models

**Logistic regression**

- Baseline model;
- 106 engineered/model input features;
- 86 numeric and 20 categorical features after feature preparation;
- fitted through a leakage-safe pipeline.

**HistGradientBoostingClassifier**

- Selected model;
- handles nonlinear relationships;
- modest fixed settings and early stopping;
- not test-tuned.

### 5. Evaluation

The final analysis includes:

- ROC-AUC and PR-AUC;
- Brier score and log loss;
- calibration by predicted-risk decile;
- lift and percentage of leavers reached;
- permutation-based feature insight;
- bootstrap confidence interval for test ROC-AUC;
- sensitivity analysis for market and business assumptions.

## Repository Structure

```text
GCI-World-Final-Assingment/
├── GCI_Final_Assignment_Working.ipynb
└── README.md
```

The source data is not included in this repository. The notebook expects a local `telecom` folder containing `Client.csv` and `Record.csv`.

## Data Requirements

Place the files in Google Drive:

```text
MyDrive/
└── FinalAssingment/
    └── telecom/
        ├── Client.csv
        └── Record.csv
```

The notebook mounts Google Drive and changes to:

```text
/content/drive/MyDrive/FinalAssingment
```

If your Drive folder differs, update the Colab `%cd` command in the setup section.

## Run in Google Colab

1. Upload `GCI_Final_Assignment_Working.ipynb` to Google Colab.
2. Upload or place `telecom/Client.csv` and `telecom/Record.csv` in Google Drive.
3. Run the setup cells.
4. Mount your Drive and authorize access.
5. Confirm that the paths in the notebook match your Drive location.
6. Run all cells from the beginning.

The notebook includes a section for changing the working directory. It should not be run from a partially uploaded or incomplete Drive folder.

## Local Setup

For a local Jupyter environment:

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

pip install jupyter pandas numpy scikit-learn matplotlib
jupyter notebook
```

The main dependencies used are:

- Python
- pandas
- NumPy
- scikit-learn
- Matplotlib
- Google Colab Drive utilities for the Colab workflow

Set `data_dir = Path("telecom")` to a location containing the two CSV files.

## Important Assumptions and Limitations

The following results are not data-confirmed facts:

- The supplied balanced sample is assumed to approximate a 1% real-world churn rate.
- `rev_Mean` is assumed to represent average monthly revenue.
- The US market is assumed based on US metro `area` labels.
- Contribution margin is assumed to be 30%.
- Offer save rate, retained months, and contact cost are scenario assumptions.
- One million customers is an illustrative portfolio size.
- Carrier churn figures and the historical acquisition/retention cost reference do not establish current offer economics.

Additional limitations:

- No observation date prevents a true time-based validation split.
- Only logistic regression and gradient boosting were compared.
- The gradient-boosting configuration was fixed in advance rather than extensively tuned.
- Missing-value flags and permutation importance show model behavior, not causal relationships.
- Bootstrap intervals reflect sampling uncertainty, not uncertainty in the business assumptions.
- The hold-out test was used for final evaluation and read again for the disclosed impact check.
- `ethnic` was excluded from modeling. Marital and household variables were not used as demographic targeting rules.
- The model predicts risk; it does not measure the causal effect of an offer.

## Responsible Use

This project should not be used to discriminate against customers or override human judgment. A production deployment would require:

- a fairness review;
- monitoring for dataset and population drift;
- a randomized retention pilot;
- transparent and opt-out-friendly communications;
- regular recalibration;
- governance for sensitive attributes and model decisions;
- human review of high-impact campaign rules.

## Future Improvements

Potential next steps for a stronger research or production portfolio:

- Hyperparameter and probability-calibration tuning with nested cross-validation.
- Comparison with regularized models, random forests, and modern boosting libraries.
- Survival analysis and time-to-event modeling.
- A true temporal split if observation dates become available.
- Shapley or partial-dependence analysis for explainability.
- Causal inference or randomized treatment-effect estimation.
- Online evaluation and drift monitoring.
- A retention offer A/B experiment with pre-defined success criteria.
- A cost-sensitive threshold selected against measured business outcomes.
- Extension to country-specific telecom populations and localized market assumptions.

## Skills Demonstrated

This repository showcases:

- Exploratory data analysis
- Data auditing and merge validation
- Feature engineering
- Missing-data strategy
- Leakage-safe machine-learning pipelines
- Logistic regression
- Gradient boosting
- Cross-validation
- Hold-out testing
- Calibration and lift analysis
- Statistical uncertainty estimation
- Business impact modeling
- Sensitivity analysis
- Ethical model documentation
- Reproducible Google Colab workflows

## License and Source Note

No license is included yet. Add an appropriate `LICENSE` file before treating the repository as open source.

The notebook reports external market context and cites historical acquisition-versus-retention research. Its core results and recommendations are tied to the supplied telecom dataset and the assumptions stated throughout the notebook.

---

**Notebook:** [GCI_Final_Assignment_Working.ipynb](./GCI_Final_Assignment_Working.ipynb)
