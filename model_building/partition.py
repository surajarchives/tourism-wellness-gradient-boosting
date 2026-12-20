import pandas as pd
from pathlib import Path
from sklearn.model_selection import StratifiedShuffleSplit
from model_building.check_data import inspect_registration

MODEL_COLUMNS = ['Age', 'CityTier', 'Occupation', 'NumberOfPersonVisiting', 'PreferredPropertyStar', 'MaritalStatus', 'NumberOfTrips', 'Passport', 'OwnCar', 'NumberOfChildrenVisiting', 'Designation', 'MonthlyIncome']
LABEL = "ProdTaken"
NOMINAL = ['Occupation', 'MaritalStatus', 'Designation']

def create_partitions():
    table = inspect_registration().drop_duplicates().copy()
    table = table.assign(Gender=table.Gender.str.replace("Fe Male", "Female", regex=False))
    # Drop identifiers and anything only available after outreach.
    cohort = table[MODEL_COLUMNS + [LABEL]].copy()
    for name in NOMINAL:
        cohort[name] = cohort[name].str.strip()
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=.2, random_state=42)
    calibration_indices, holdout_indices = next(splitter.split(cohort, cohort[LABEL]))
    output_folder = Path("splits")
    output_folder.mkdir(exist_ok=True)
    for file, indices in [("training", calibration_indices), ("holdout", holdout_indices)]:
        partition = cohort.iloc[indices]
        partition.to_csv(output_folder / (file + ".csv"), index=False)
        print(f"{file.title()}: {partition.shape[0]} rows; purchase rate {partition[LABEL].mean():.2%}")
    print("Columns for scoring:", MODEL_COLUMNS)

if __name__ == "__main__":
    create_partitions()
