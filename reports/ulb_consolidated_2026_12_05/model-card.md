# ULB treatment study model cards

The 31 registered research configurations in [summary.json](summary.json) were fitted on the same chronological ULB/Worldline development assignments. Names encode model family, fit treatment, input configuration and seed. The Logistic Regression, Decision Tree, Random Forest, XGBoost and CatBoost families each have the five [prespecified treatments](../../docs/research/ulb-treatment-protocol.md). Logistic Regression and CatBoost include separate amount-only feature ablations. The Logistic Regression SMOTE arm includes two repeated sampler seeds.

| Component | Contract |
| --- | --- |
| Intended use | Controlled local academic comparison of fixed-capacity ranking, score calibration and decision thresholds on the verified release. |
| Inputs | The `full` feature set uses `V1` through `V28` and `Amount` in that order. `amount` uses only `Amount`. `engineered_amount` uses amount, log1p amount and empirical percentile computed against frozen fit amounts. The data source provides `Time` for ordering and batch windows. |
| Output | Fraud-class score from each estimator and a distinct probability calibrated on the chronological calibration cohort. Compare positive class `1`. Model configurations and policy thresholds are stored in immutable per-arm checkpoints. |
| Fitted state | Each arm stores the estimator, the training-only scaler, any training amount reference, the fit calibration parameters, and validation-selected thresholds. Inference comparisons use the exact release or byte-identical mirror. |
| Thresholds | Common `0.50` on raw and calibrated scores. Separate calibrated thresholds maximize validation F1 and constrain validation false-positive rates. An explicitly null threshold is a no-alert policy. |
| Ranking | Raw score descending with elapsed time ascending and physical source row ascending for ties. The amount baseline ranks observed amount, and random allocation uses a stated hypergeometric model. |
| Evaluation | The last 42,439 eligible transactions include 52 fraud labels and six review-capable hours. The role was exposed by prior research on the release and is descriptive in this study. |
| Model boundaries | Input meanings and source PCA fitting chronology are undisclosed. Models do not accept raw card records, identify customers or match issuer policies. Any review outcome remains a simulated research queue. |
| Access | Fitted artifacts and row-level predictions remain in authorized local storage subject to the [source terms](data-card.md#source-and-rights). The older ULB and original project artifacts retain separate treatment and version identities. |

The frozen SHA-256 is `d483c8db19a6345c4f5f3b91cf418e50d2fc0f7d6b01413d3dea388a915bb0df`. It binds exact score files, cohort manifests, code and package versions through the verified checkpoints. The evaluator accepts only a provided freeze pin and does not deserialize the estimators. A controlled reviewer with authorized access to the project-created artifacts can use [the artifact verification program](../../scripts/verify_ulb_treatment_artifacts.py) to verify frozen file digests and replay selected scores in a fresh runtime. Supply the trusted expected hash through an independent reviewed channel. This reproduction path accepts project-created files only, with each exact byte stream verified before Joblib deserialization.
