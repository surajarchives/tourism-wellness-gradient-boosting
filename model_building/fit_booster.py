import json
import os
from pathlib import Path
import joblib
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (average_precision_score, roc_auc_score, accuracy_score,
                             precision_score, recall_score, f1_score, brier_score_loss,
                             classification_report)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from model_building.partition import MODEL_COLUMNS, NOMINAL, LABEL

def optimization():
    train_records = pd.read_csv("splits/training.csv")
    validation_records = pd.read_csv("splits/holdout.csv")
    x, y = train_records.drop(columns=LABEL), train_records[LABEL]
    holdout_x, holdout_y = validation_records.drop(columns=LABEL), validation_records[LABEL]
    quantitative = x.columns.difference(NOMINAL).tolist()
    design_matrix = make_column_transformer(
        (make_pipeline(SimpleImputer(strategy="constant", fill_value="Unknown"),
                       OneHotEncoder(handle_unknown="ignore", sparse_output=False)), NOMINAL),
        (SimpleImputer(strategy="median"), quantitative),
        sparse_threshold=0
    )
    estimator = make_pipeline(design_matrix, GradientBoostingClassifier(random_state=42))
    space = {
        "gradientboostingclassifier__n_estimators": [60, 100, 150],
        "gradientboostingclassifier__learning_rate": [.03, .08, .15],
        "gradientboostingclassifier__max_depth": [2, 3, 4],
        "gradientboostingclassifier__min_samples_leaf": [5, 15]
    }
    optimization_run = RandomizedSearchCV(
        estimator, space, n_iter=10, random_state=42, scoring="average_precision",
        cv=StratifiedKFold(4, shuffle=True, random_state=42), n_jobs=1, error_score="raise"
    )
    optimization_run.fit(x, y)
    evaluation = pd.DataFrame(optimization_run.cv_results_).sort_values("rank_test_score")
    trial_records = []
    for _, row in evaluation.iterrows():
        trial_records.append({**row["params"], "cv_ap": row.mean_test_score,
                              "cv_sd": row.std_test_score, "rank": int(row.rank_test_score)})
    ledger = pd.DataFrame(trial_records)
    Path("experiments").mkdir(exist_ok=True)
    ledger.to_csv("experiments/trials.csv", index=False)
    selected = optimization_run.best_estimator_
    score = selected.predict_proba(holdout_x)[:, 1]
    call = (score >= .5).astype(int)
    summary = dict(average_precision=average_precision_score(holdout_y, score),
                   roc_auc=roc_auc_score(holdout_y, score),
                   accuracy=accuracy_score(holdout_y, call),
                   precision=precision_score(holdout_y, call, zero_division=0),
                   recall=recall_score(holdout_y, call, zero_division=0),
                   f1=f1_score(holdout_y, call, zero_division=0),
                   brier=brier_score_loss(holdout_y, score),
                   cv_average_precision=optimization_run.best_score_)
    Path("deployment").mkdir(exist_ok=True)
    joblib.dump(selected, "deployment/model.joblib", compress=3)
    details = {"model": "Gradient boosting", "features": MODEL_COLUMNS,
               "parameters": optimization_run.best_params_, "metrics": summary, "threshold": .5}
    Path("deployment/model_metadata.json").write_text(json.dumps(details, indent=2))
    pd.DataFrame({"actual": holdout_y, "probability": score, "prediction": call}).to_csv(
        "experiments/holdout.csv", index=False)
    if os.environ.get("ENABLE_MLFLOW") == "1":
        import mlflow
        mlflow.set_tracking_uri("sqlite:///experiments/tracking.db")
        mlflow.set_experiment("boosted-wellness")
        for record in trial_records:
            with mlflow.start_run(run_name=f"candidate-{record['rank']}"):
                mlflow.log_params({k: v for k, v in record.items() if k.startswith("gradient")})
                mlflow.log_metrics({"cv_ap": record["cv_ap"], "cv_sd": record["cv_sd"]})
        with mlflow.start_run(run_name="holdout-evaluation"):
            mlflow.log_params(optimization_run.best_params_)
            mlflow.log_metrics(summary)
            mlflow.log_artifact("experiments/trials.csv")
    print(ledger.to_string(index=False))
    print("\nHoldout classification report")
    print(classification_report(holdout_y, call, digits=3, zero_division=0))
    print(pd.Series(summary).round(4).to_string())

if __name__ == "__main__":
    optimization()
