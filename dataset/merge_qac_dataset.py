import pandas as pd
import os



# paths
non_qac_path = "dataset/non_QAC.csv"
qac_path = "dataset/QAC.xlsx"
out_path = "dataset/qac_combined/raw/qac_data.csv"
os.makedirs(os.path.dirname(out_path),exist_ok=True) # even if the folder exists, its executes properly.

# load files
df_non = pd.read_csv(non_qac_path)[["QAC_label","smiles",]]
df_qac = pd.read_excel(qac_path, engine="openpyxl")[["QAC_label","smiles"]]

# rename label column consistently
df_non.rename(columns={"QAC_label": "label"}, inplace=True)
df_qac.rename(columns={"QAC_label": "label"}, inplace=True)

# combine
df = pd.concat([df_non, df_qac], ignore_index=True)

# shuffle randomly
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

# save
df.to_csv(out_path, index=False)
print(f"Saved combined dataset: {out_path}, total rows = {len(df)}")
print(df.head())
