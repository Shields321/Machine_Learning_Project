#specialist code
import os

# Use 14 cores
os.environ["LOKY_MAX_CPU_COUNT"] = "14"     # Random Forest
os.environ["OMP_NUM_THREADS"] = "14"        # XGBoost
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import glob
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

import models

# some part of code is reused to make the specialized models from ProjectCode.py
GOAL = 95
ID_COLUMNS = ["Flow ID", "Src IP", "Src Port", "Dst IP", "Timestamp"]
INFO_COLUMNS = ["Label", "Family", "Day"]

DATA_FOLDER = os.path.join("..", "Optimized IDS Project", "data")
SEED = 42 # used for random number generation, so the results are reproducible

# the amount of data to use for each category
SHARE = {"Benign": 0.1, "Bot": 0.20, "Brute Force": 0.20, "DDoS": 0.20, "DoS": 0.20,
         "Infiltration": 1.00, "Web Attack": 1.00}
# the maximum number of flows to use for each category the amount of data used is the SHARE X MAX_FLOWS, e.g. 0.1 X 500_000 = 50_000 flows for Benign
MAX_FLOWS = {"Benign": 500_000, "Bot": 30_000, "Brute Force": 30_000, "DDoS": 30_000, "DoS": 30_000,
             "Infiltration": 200_000, "Web Attack": 1_000}

DATA_SIZE = 1 # amount of data: 1 = normal, 2 = double

for family in SHARE:
    SHARE[family] = min(1.0, SHARE[family] * DATA_SIZE) # make sure that the share size doesnt go over 100%
    MAX_FLOWS[family] = int(MAX_FLOWS[family] * DATA_SIZE) # get the amount of data to use for each category based on the data size

FOLDS = 5 # K in K-fold cross-validation

FINAL_SETTINGS = {}

def label_to_family(label):
   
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
def load_dataset():
    #used to load the dataset
    rng = np.random.default_rng(SEED)
    kept = []
    files = sorted(glob.glob(os.path.join(DATA_FOLDER, "*.csv")))
    if len(files) == 0:
        raise FileNotFoundError("No CSV files found in the '" + DATA_FOLDER + "' folder")
    for path in files:
        file_name = os.path.basename(path)
        day = os.path.splitext(file_name)[0]
        for chunk in pd.read_csv(path, chunksize=500_000, low_memory=False):
            to_remove = []
            for col in ID_COLUMNS:
                if col in chunk.columns:
                    to_remove.append(col)
            chunk = chunk.drop(columns=to_remove)
            chunk["Family"] = chunk["Label"].apply(label_to_family)
            chunk = chunk[chunk["Family"].notna()]

            r = rng.random(len(chunk))
            row_share = chunk["Family"].map(SHARE).to_numpy(dtype=float)
            keep = r < row_share

            sample = chunk[keep].copy()
            sample["Day"] = day
            kept.append(sample)
    df = pd.concat(kept, ignore_index=True)
    capped = []
    for family in sorted(df["Family"].unique()):
        group = df[df["Family"] == family]
        n = min(MAX_FLOWS[family], len(group))
        capped.append(group.sample(n=n, random_state=SEED))
    return pd.concat(capped, ignore_index=True)
def clean_data(df):
   
    features = []
    for col in df.columns:
        if col not in INFO_COLUMNS:
            features.append(col)
    counts = {}
    counts["Rows after sampling"] = len(df)
    for col in features:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df[col] = df[col].astype("float32")
    df[features] = df[features].replace([np.inf, -np.inf], np.nan)
    before = len(df)
    df = df.dropna(subset=features)
    counts["Removed: missing or infinite values"] = before - len(df)
    before = len(df)
    df = df.drop_duplicates(subset=features + ["Family"])
    counts["Removed: duplicate rows"] = before - len(df)
    constant = []
    for col in features:
        if df[col].nunique() <= 1:
            constant.append(col)
    df = df.drop(columns=constant)
    counts["Removed: constant columns"] = len(constant)

    counts["Rows after cleaning"] = len(df)
    counts["Features after cleaning"] = len(features) - len(constant)

    return df, counts


start = time.time()
print("start test: the Infiltration specialist")

df = load_dataset()
df, cleaning_counts = clean_data(df)

features = []
for col in df.columns:
    if col not in INFO_COLUMNS:
        features.append(col)
print(f"Finished loading and cleaning: {len(df)} flows, {len(features)} features")

encoder = LabelEncoder()
y_all = encoder.fit_transform(df["Family"])
families = list(encoder.classes_) 
benign = families.index("Benign")
infiltration = families.index("Infiltration")

X_rest, X_test, y_rest, y_test = train_test_split(
    df[features], y_all, test_size=0.20, stratify=y_all, random_state=SEED)
X_train, X_val, y_train, y_val = train_test_split(
    X_rest, y_rest, test_size=0.25, stratify=y_rest, random_state=SEED)
print(f"Finished the split: {len(X_train)} training, {len(X_val)} validation and {len(X_test)} test flows")


#setting of each model
if len(FINAL_SETTINGS) == 0:
    pipeline = models.build_pipeline(LogisticRegression(), use_pca=False)    # the model will change
    
    grid = [
        {"model": [LogisticRegression(max_iter=3000)],
         "model__C": [0.001, 0.01, 0.1, 1, 10]},
        {"model": [RandomForestClassifier(n_estimators=100, n_jobs=1, random_state=SEED)],
         "model__min_samples_leaf": [100, 50, 20, 10, 5, 2, 1],
         "model__max_features": [0.3]},
        {"model": [XGBClassifier(n_estimators=400, learning_rate=0.1, tree_method="hist", n_jobs=1, random_state=SEED)],
         "model__max_depth": [2, 3, 4, 6, 8, 10, 12]},
    ]
    search = GridSearchCV(
        pipeline, grid,
        scoring="balanced_accuracy",     
        cv=StratifiedKFold(FOLDS, shuffle=True, random_state=SEED),
        n_jobs=-1,                        
        refit=False                      
    )
    weights = compute_sample_weight("balanced", y_train) # class weights
    print(f"Grid search on all {len(X_train)} training flows ...")
    search.fit(X_train, y_train, model__sample_weight=weights)

    # Best settings of each model
    names = {"LogisticRegression": "Logistic Regression",
             "RandomForestClassifier": "Random Forest",
             "XGBClassifier": "XGBoost"}
    results = search.cv_results_
    best_score = {}                                         
    for i in range(len(results["params"])):
        params = results["params"][i]                       
        name = names[type(params["model"]).__name__]        
        score = results["mean_test_score"][i]
        if name not in best_score or score > best_score[name]:
            best_score[name] = score
            settings = {}
            for key in params:
                if key != "model":
                    settings[key.replace("model__", "")] = params[key]     
            FINAL_SETTINGS[name] = settings
    print("Finished the grid search.")

print("Settings used:")
for name in FINAL_SETTINGS:
    print(f"  {name}: {FINAL_SETTINGS[name]}")


# Each model with its two specialists
pair = (y_train == benign) | (y_train == infiltration)          # the normal and Infiltration training flows
y_pair = (y_train[pair] == infiltration).astype(int)             # 1 is Infiltration and 0 is normal

recall = {}         

for name in FINAL_SETTINGS:
    # The main model from ProjectCode.py
    model = models.make_model(name, FINAL_SETTINGS[name])
    pipeline = models.build_pipeline(model, use_pca=False)
    models.train(name, pipeline, X_train, y_train)
    prediction = pipeline.predict(X_test)                       
    to_check = (prediction == benign) | (prediction == infiltration)    
    main_scores = models.recall_per_family(y_test, prediction, families)

    # this is the Infiltration specialist that is trained only on normal and Infiltration flows and is using class weights
    specialist = models.make_model(name, FINAL_SETTINGS[name])
    specialist_pipeline = models.build_pipeline(specialist, use_pca=False)
    models.train(name, specialist_pipeline, X_train[pair], y_pair)
    second = specialist_pipeline.predict(X_test[to_check])          # 1 is Infiltration, and 0 is normal
    with_specialist = prediction.copy()
    with_specialist[to_check] = np.where(second == 1, infiltration, benign)
    infiltration_scores = models.recall_per_family(y_test, with_specialist, families)

    # This is the Benign specialist that is trained on normal and Infiltration flows and the class weights is off
    specialist = models.make_model(name, FINAL_SETTINGS[name])
    if name != "XGBoost":
        specialist.set_params(class_weight=None)        
    specialist_pipeline = models.build_pipeline(specialist, use_pca=False)
    specialist_pipeline.fit(X_train[pair], y_pair)    
    second = specialist_pipeline.predict(X_test[to_check])
    with_specialist = prediction.copy()
    with_specialist[to_check] = np.where(second == 1, infiltration, benign)
    benign_scores = models.recall_per_family(y_test, with_specialist, families)

    # Each specialist is showing the result for the category
    recall[name] = {
        "Main model": {"Benign": main_scores["Benign"], "Infiltration": main_scores["Infiltration"]},
        "Infiltration specialist": {"Infiltration": infiltration_scores["Infiltration"]},
        "Benign specialist": {"Benign": benign_scores["Benign"]},
    }
    print(f"Finished {name} and its two specialists")


#Show the results of the specialist 
for name in recall:
    print()
    print(f"{name}: recall on the test data (%)")
    print(pd.DataFrame(recall[name]).round(1).to_string(na_rep="-"))

infiltration_final = {}
benign_final = {}
for name in recall:
    infiltration_final[name] = {"Main model": recall[name]["Main model"]["Infiltration"],
                                "Infiltration specialist": recall[name]["Infiltration specialist"]["Infiltration"]}
    benign_final[name] = {"Main model": recall[name]["Main model"]["Benign"],
                          "Benign specialist": recall[name]["Benign specialist"]["Benign"]}

print()
print("Infiltration recall on the test data (%):")
print(pd.DataFrame.from_dict(infiltration_final, orient="index").round(1).to_string())
print()
print("Benign recall on the test data (%):")
print(pd.DataFrame.from_dict(benign_final, orient="index").round(1).to_string())

minutes = (time.time() - start) / 60
print()
print(f"Done in {round(minutes, 1)} minutes")
