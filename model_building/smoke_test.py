import json
from pathlib import Path
import joblib
import pandas as pd
import numpy as np

def verify_scoring():
    metadata = json.loads(Path("deployment/model_metadata.json").read_text())
    example = pd.read_csv("splits/holdout.csv").loc[:, metadata["features"]].head(3)
    model = joblib.load("deployment/model.joblib")
    scores = model.predict_proba(example)[:, 1]
    assert len(scores) == 3 and np.isfinite(scores).all() and ((scores >= 0) & (scores <= 1)).all()
    # Verify that an unseen nominal level does not break inference.
    unseen = example.iloc[[0]].copy()
    unseen["Occupation"] = "Other occupation"
    other = model.predict_proba(unseen)[0, 1]
    assert np.isfinite(other) and 0 <= other <= 1
    compile(Path("deployment/app.py").read_text(), "app.py", "exec")
    print("Model reload, three-row scoring, unseen category and app syntax: PASS")
    print(pd.DataFrame({"Purchase score": scores.round(4)}).to_string(index=False))

if __name__ == "__main__":
    verify_scoring()
