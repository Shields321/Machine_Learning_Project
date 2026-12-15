# amoiunt of flows per category on the whole dataset
import glob
import os
import time

import pandas as pd

DATA_FOLDER = os.path.join("..", "Optimized IDS Project", "data") 


def label_to_family(label):
    # Group the 15 labels into 7 categories
    label = str(label).lower()

    if label == "label":
        return None
    if "benign" in label:
        return "Benign"
    if "ddos" in label:
        return "DDoS"
    if "dos" in label:
        return "DoS"
    if "web" in label or "xss" in label or "sql" in label:
        return "Web Attack"
    if "ftp" in label or "ssh" in label:
        return "Brute Force"
    if "infil" in label:
        return "Infiltration"
    if "bot" in label:
        return "Bot"
    return None


start = time.time()
print("Counting the flows in each category")

counts = {}                                         # used to keep track of the amount of flows per category
files = sorted(glob.glob(os.path.join(DATA_FOLDER, "*.csv")))
if len(files) == 0:
    raise FileNotFoundError("No CSV files found in the '" + DATA_FOLDER + "' folder")
for path in files:
    for chunk in pd.read_csv(path, usecols=["Label"], chunksize=500_000):     # using the label column for the read
        for label, count in chunk["Label"].value_counts().items():
            family = label_to_family(label)
            if family is not None:                  
                counts[family] = counts.get(family, 0) + count
    print(f"Finished reading {os.path.basename(path)}")

table = pd.DataFrame.from_dict(counts, orient="index", columns=["Flows"])
table = table.sort_values("Flows", ascending=False)                         # show the biggest first
table.loc["All"] = table["Flows"].sum()                                     # total of all the categories
table["Share (%)"] = (100 * table["Flows"] / table.loc["All", "Flows"]).round(2)

print()
print("Whole dataset: flows in each category")
print(table.to_string())

minutes = (time.time() - start) / 60
print()
print(f"Done in {round(minutes, 1)} minutes")
