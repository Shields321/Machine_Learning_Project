#save the model with the 7 category prediction
import os


os.environ["LOKY_MAX_CPU_COUNT"] = "14"     
os.environ["OMP_NUM_THREADS"] = "14"        
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import glob
import time
import joblib       
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

import models

# The same data settings as ProjectCode.py and this is to save the model-----
ID_COLUMNS = ["Flow ID", "Src Port", "Dst IP", "Timestamp"]
INFO_COLUMNS = ["Label", "Family", "Day", "Src IP"]

DATA_FOLDER = os.path.join("..", "Optimized IDS Project", "data")
SEED = 42

SHARE = {"Benign": 0.1, "Bot": 0.20, "Brute Force": 0.20, "DDoS": 0.20, "DoS": 0.20,
         "Infiltration": 1.00, "Web Attack": 1.00}

MAX_FLOWS = {"Benign": 500_000, "Bot": 30_000, "Brute Force": 30_000, "DDoS": 30_000, "DoS": 30_000,
             "Infiltration": 200_000, "Web Attack": 1_000}

DATA_SIZE = 1                

for family in SHARE:
    SHARE[family] = min(1.0, SHARE[family] * DATA_SIZE)     
    MAX_FLOWS[family] = int(MAX_FLOWS[family] * DATA_SIZE)

FOLDS = 5                     

# best model was random forest.
MODEL_NAME = "Random Forest"


GRID = {
    "Logistic Regression": {"model": [LogisticRegression(max_iter=3000)],
                            "model__C": [0.001, 0.01, 0.1, 1, 10]},
    "Random Forest": {"model": [RandomForestClassifier(n_estimators=100, n_jobs=1, random_state=SEED)],
                      "model__min_samples_leaf": [100, 50, 20, 10, 5, 2, 1],
                      "model__max_features": [0.3]},
    "XGBoost": {"model": [XGBClassifier(n_estimators=400, learning_rate=0.1, tree_method="hist", n_jobs=1,
                                        random_state=SEED)],
                "model__max_depth": [2, 3, 4, 6, 8, 10, 12]},
}


RESULTS_FOLDER = "results"
MODEL_FILE = os.path.join(RESULTS_FOLDER, "trained_model.joblib")
TEST_CSV = os.path.join(RESULTS_FOLDER, "test_flows.csv")
TEST_CSV_BENIGN = 100        
TEST_CSV_PER_ATTACK = 10      
TEST_CSV_DAY = "all"          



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
    # Read the csv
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
    for col in features:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df[col] = df[col].astype("float32")
    df[features] = df[features].replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=features)
    df = df.drop_duplicates(subset=features + ["Family"])
    constant = []
    for col in features:
        if df[col].nunique() <= 1:
            constant.append(col)
    df = df.drop(columns=constant)
    return df


def save_test_csv(test_rows, features, path):
    # This is a small test CSV being made to showcase the model
    # has the the source IP, the day, the features and the real label
    if TEST_CSV_DAY != "all":
        test_rows = test_rows[test_rows["Day"] == TEST_CSV_DAY]  # the flows for that day

    parts = []
    for family in sorted(test_rows["Family"].unique()):
        group = test_rows[test_rows["Family"] == family]       # the test flows to do for the category
        if family == "Benign":
            n = min(TEST_CSV_BENIGN, len(group))
        else:
            n = min(TEST_CSV_PER_ATTACK, len(group))
        parts.append(group.sample(n=n, random_state=SEED))
    sample = pd.concat(parts)
    sample = sample.sample(frac=1, random_state=SEED)          # shuffle the attacks

    if "Src IP" not in sample.columns:                         # if no source IP say not recorded. 
        sample["Src IP"] = "not recorded"
    sample["Src IP"] = sample["Src IP"].fillna("not recorded")  # fill blanks with not recorded.

    columns = ["Src IP", "Day"] + features + ["Label"]          # the source IP, day, every feature, and the real label
    sample[columns].to_csv(path, index=False)
    return len(sample)


start = time.time()
print(f"Making the {MODEL_NAME} model (the same steps as ProjectCode.py)")

df = load_dataset()
df = clean_data(df)
features = []
for col in df.columns:
    if col not in INFO_COLUMNS:
        features.append(col)
print(f"Finished loading and cleaning: {len(df)} flows, {len(features)} features")


encoder = LabelEncoder()
y_all = encoder.fit_transform(df["Family"])
families = list(encoder.classes_)                
X_rest, X_test, y_rest, y_test = train_test_split(
    df[features], y_all, test_size=0.20, stratify=y_all, random_state=SEED)
X_train, X_val, y_train, y_val = train_test_split(
    X_rest, y_rest, test_size=0.25, stratify=y_rest, random_state=SEED)      
print(f"Data split finished: {len(X_train)} training, {len(X_val)} validation and {len(X_test)} test flows")

# 3. Grid search: the best setting of the model
pipeline = models.build_pipeline(LogisticRegression(), use_pca=False)    
search = GridSearchCV(
    pipeline, GRID[MODEL_NAME],
    scoring="balanced_accuracy",     
    cv=StratifiedKFold(FOLDS, shuffle=True, random_state=SEED),
    n_jobs=-1,                      
    refit=False                      
)
weights = compute_sample_weight("balanced", y_train)    
print(f"Grid search for {MODEL_NAME} being done on all {len(X_train)} training flows ...")
search.fit(X_train, y_train, model__sample_weight=weights)

settings = {}
for key in search.best_params_:
    if key != "model":
        settings[key.replace("model__", "")] = search.best_params_[key]     
print(f"Best setting: {settings}   (average recall {100 * search.best_score_:.2f}%)")

# this is to train the final model and save it 
model = models.make_model(MODEL_NAME, settings)
pipeline = models.build_pipeline(model, use_pca=False)
models.train(MODEL_NAME, pipeline, X_train, y_train)

os.makedirs(RESULTS_FOLDER, exist_ok=True)
saved = {"model": pipeline, "features": features, "families": families,
         "name": MODEL_NAME, "settings": settings}
joblib.dump(saved, MODEL_FILE, compress=3)               # compress 3 is to make a smaller file
print(f"Saved the trained model in {MODEL_FILE}")

# Test csv save
test_rows = df.loc[X_test.index]                         # this is the test flows with the Src IP, Day, Label and Family
n_rows = save_test_csv(test_rows, features, TEST_CSV)
print(f"Saved {n_rows} test flows in {TEST_CSV}")

minutes = (time.time() - start) / 60
print(f"finished in {round(minutes, 1)} minutes")
