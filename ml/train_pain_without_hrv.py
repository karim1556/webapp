"""Train and evaluate the alternate Pain Score estimator for missing HRV."""
import argparse
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import LeaveOneGroupOut

from ml.train_patient_forest import FEATURES, FOREST_OPTIONS, training_rows

FEATURES_WITHOUT_HRV = tuple(field for field in FEATURES if field != "hrv_rmssd")
OUTPUT = Path(__file__).resolve().parent / "models" / "patient_pain_without_hrv.joblib"


def train(folder):
    data = pd.DataFrame.from_records(
        training_rows(folder), columns=("patient", *FEATURES, "band", "score"),
    )
    features = data[list(FEATURES_WITHOUT_HRV)]
    target = data["score"]
    held_out = {}
    for train_rows, test_rows in LeaveOneGroupOut().split(features, groups=data["patient"]):
        model = RandomForestRegressor(**FOREST_OPTIONS).fit(features.iloc[train_rows], target.iloc[train_rows])
        patient = data.iloc[test_rows[0]]["patient"]
        held_out[patient] = float(mean_absolute_error(target.iloc[test_rows], model.predict(features.iloc[test_rows])))
        print(f"{patient}: MAE {held_out[patient]:.2f} points", flush=True)
    model = RandomForestRegressor(**FOREST_OPTIONS).fit(features, target)
    joblib.dump({"regressor": model, "features": FEATURES_WITHOUT_HRV, "holdout_mae": held_out,
                 "sklearn_version": sklearn.__version__}, OUTPUT, compress=3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    train(parser.parse_args().folder)
