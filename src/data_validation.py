from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
df=pd.read_csv(ROOT/"dataset"/"Cleaned_dataset.csv")
required={"Date_of_journey","Airline","Class","Source","Departure","Total_stops","Arrival","Destination","Duration_in_hours","Days_left","Fare"}
missing=required-set(df.columns)
if missing: raise SystemExit(f"Missing required columns: {sorted(missing)}")
print("Dataset OK:",df.shape,"rows x",df.shape[1],"columns")
print("Duplicate rows:",df.duplicated().sum())
print("Missing values:",int(df.isna().sum().sum()))
