from pathlib import Path
import json, joblib, pandas as pd
ROOT=Path(__file__).resolve().parents[1]
class FareEstimator:
    def __init__(self):
        self.model=joblib.load(ROOT/"models"/"best_fare_model.joblib")
        p=ROOT/"models"/"conformal_parameters.json"
        self.q=json.loads(p.read_text()).get("q_hat") if p.exists() else None
    def predict(self,features):
        row=pd.DataFrame([features]) if isinstance(features,dict) else features
        y=float(self.model.predict(row)[0])
        result={"fare_estimate":y}
        if self.q is not None: result.update({"lower_90":y-self.q,"upper_90":y+self.q})
        return result
