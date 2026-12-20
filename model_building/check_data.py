from collections import Counter
import csv
from pathlib import Path
import pandas as pd

SCHEMA = ['CustomerID', 'ProdTaken', 'Age', 'TypeofContact', 'CityTier', 'DurationOfPitch', 'Occupation', 'Gender', 'NumberOfPersonVisiting', 'NumberOfFollowups', 'ProductPitched', 'PreferredPropertyStar', 'MaritalStatus', 'NumberOfTrips', 'Passport', 'PitchSatisfactionScore', 'OwnCar', 'NumberOfChildrenVisiting', 'Designation', 'MonthlyIncome']

def inspect_registration():
    dataset = Path("data/tourism.csv")
    with dataset.open(newline="") as source:
        reader = csv.DictReader(source)
        header = set(reader.fieldnames or [])
        if not set(SCHEMA) <= header or header - set(SCHEMA) - {"Unnamed: 0", ""}:
            raise ValueError("Unexpected customer dataset schema")
        identifiers, products = set(), Counter()
        for row in reader:
            if not row["CustomerID"] or row["CustomerID"] in identifiers:
                raise ValueError("Invalid customer key")
            identifiers.add(row["CustomerID"])
            products[row["ProdTaken"]] += 1
    if set(products) != {"0", "1"}:
        raise ValueError("Expected both purchase outcomes")
    frame = pd.read_csv(dataset)
    print(pd.DataFrame({"Records": [len(identifiers)], "Data variables": [len(SCHEMA)],
                        "Missing cells": [frame.isna().sum().sum()],
                        "Repeated rows": [frame.duplicated().sum()]}).to_string(index=False))
    print("Purchase counts:", dict(sorted(products.items())))
    return frame

if __name__ == "__main__":
    inspect_registration()
