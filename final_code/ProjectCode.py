#main testing file
import os

# This is used to set number of cores and threads to use
os.environ["LOKY_MAX_CPU_COUNT"] = "14"     
os.environ["OMP_NUM_THREADS"] = "14"        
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

GOAL = 95 #95 % recall goal
ID_COLUMNS = ["Flow ID", "Src IP", "Src Port", "Dst IP", "Timestamp"] #this is to be dropped
INFO_COLUMNS = ["Label", "Family", "Day"]

DATA_FOLDER = os.path.join("..", "Optimized IDS Project", "data")
SEED = 42

SHARE = {"Benign": 0.1, "Bot": 0.20, "Brute Force": 0.20, "DDoS": 0.20, "DoS": 0.20,
         "Infiltration": 1.00, "Web Attack": 1.00}

MAX_FLOWS = {"Benign": 500_000, "Bot": 30_000, "Brute Force": 30_000, "DDoS": 30_000, "DoS": 30_000,
             "Infiltration": 200_000, "Web Attack": 1_000}

DATA_SIZE = 1                 # amount of data: 1 is normal amount to keep, 2 is double

for family in SHARE:
    SHARE[family] = min(1.0, SHARE[family] * DATA_SIZE)     # stop the share from being above 100%
    MAX_FLOWS[family] = int(MAX_FLOWS[family] * DATA_SIZE)

FOLDS = 5                  # K in for the K fold cross-validation used in grid search
RUN_ABLATION = True         # Test one setting at a time
RUN_AUDIT = True            # bias and fairness audit
MIN_GROUP = 100             # the smallest group that counts for the fairness audit.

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
def clean_data(df): #cleaning the data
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
def port_to_service(port):
    # Destination port with the service name to test in the fairness audit
    names = {21: "FTP", 22: "SSH", 53: "DNS", 80: "HTTP", 443: "HTTPS", 8080: "HTTP (8080)",
             3389: "Remote Desktop", 139: "File sharing", 445: "File sharing"}
    port = int(port)
    if port in names:
        return names[port]
    if port < 1024:
        return "Other (<1024)"
    return "High ports (1024+)"
def drop_features(features, words):
    # for the ablation study to drop a feature
    kept = []
    for col in features:
        remove = False
        for word in words:
            if word in col:
                remove = True
        if not remove:
            kept.append(col)
    return kept


#Code below is for running the models
# Best settings of each model and is filled with grid search.
FINAL_SETTINGS = {}

start = time.time()
print("start model testing")

# Load and clean the data
df = load_dataset()
df, cleaning_counts = clean_data(df)

# Features used is every column except the INFO_COLUMNS
features = []
for col in df.columns:
    if col not in INFO_COLUMNS:
        features.append(col)

print(f"Finished loading and cleaning: {len(df)} flows, {len(features)} features")
print("Data cleaning:")
print(pd.Series(cleaning_counts).to_string())       # showing the cleaning steps


# split the data to 60% training, 20% test, and 20% validation. 
# encode the category names to 0 to 6.
encoder = LabelEncoder()
y_all = encoder.fit_transform(df["Family"])
families = list(encoder.classes_)                # the 7 category names
benign = families.index("Benign")                # the number of the Benign category which is used for the audit

# making the split
X_rest, X_test, y_rest, y_test = train_test_split(
    df[features], y_all, test_size=0.20, stratify=y_all, random_state=SEED)
X_train, X_val, y_train, y_val = train_test_split(
    X_rest, y_rest, test_size=0.25, stratify=y_rest, random_state=SEED)      # 25% of the 80% reduced data is 20%

print(f"Data split finished: {len(X_train)} training, {len(X_val)} validation and {len(X_test)} test flows")


# this part is to do the grid search for finding the best parameters.
pipeline = models.build_pipeline(LogisticRegression(), use_pca=False)    # the logistic regression is a place holder

# Settings to try for each model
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
    scoring="balanced_accuracy",     # the average recall of the 7 categories
    cv=StratifiedKFold(FOLDS, shuffle=True, random_state=SEED),
    n_jobs=-1,                        # 14 cores to use
    refit=False                       # final model is trained later
)

# This is for the class weights where rare or smaller categories count more
weights = compute_sample_weight("balanced", y_train)
print(f"Grid search being done on all {len(X_train)} training flows ...")
search.fit(X_train, y_train, model__sample_weight=weights)

# Best settings of each model
names = {"LogisticRegression": "Logistic Regression",
         "RandomForestClassifier": "Random Forest",
         "XGBClassifier": "XGBoost"}
results = search.cv_results_
best_score = {}                                         # the model name and best score 
for i in range(len(results["params"])):
    params = results["params"][i]                       # the settings being tried
    name = names[type(params["model"]).__name__]        # which model to use
    score = results["mean_test_score"][i]
    if name not in best_score or score > best_score[name]:
        best_score[name] = score
        settings = {}
        for key in params:
            if key != "model":
                settings[key.replace("model__", "")] = params[key]     # "model__C" meeans to test setting "C"
        FINAL_SETTINGS[name] = settings

print("Grid Search Finished. Best settings:")
for name in FINAL_SETTINGS:
    print(f"  {name}: {FINAL_SETTINGS[name]}   (average recall {100 * best_score[name]:.2f}%)")


# Train and test the three models, with and without PCA
recall = {}         # store the recall for the test data
train_recall = {}   # store the recall for the test data
loss = {}           # test loss per category
train_loss = {}     # train loss per category
precision = {}      # precesion stored
final_probabilities = {}    # for the audit to get the probabilities

for name in FINAL_SETTINGS: #train the models with the final settings
    recall[name] = {}
    train_recall[name] = {}
    loss[name] = {}
    train_loss[name] = {}
    for use_pca in [True, False]:
        if use_pca:
            version = "PCA"
        else:
            version = "no PCA"

        # Train with class weights
        model = models.make_model(name, FINAL_SETTINGS[name])
        pipeline = models.build_pipeline(model, use_pca=use_pca)
        models.train(name, pipeline, X_train, y_train)

        # Training recall and loss for how well it does based on the models it learned from
        train_probabilities = pipeline.predict_proba(X_train)
        train_prediction = train_probabilities.argmax(axis=1)      # the category with the highest probability
        train_recall[name][version] = models.recall_per_family(y_train, train_prediction, families)
        train_loss[name][version] = models.loss_per_family(y_train, train_probabilities, families)

        # getting the test loss
        test_probabilities = pipeline.predict_proba(X_test)
        prediction = test_probabilities.argmax(axis=1)
        recall[name][version] = models.recall_per_family(y_test, prediction, families)
        loss[name][version] = models.loss_per_family(y_test, test_probabilities, families)
        
        if not use_pca:
            precision[name] = models.precision_per_family(y_test, prediction, families)
            final_probabilities[name] = test_probabilities

        print(f"Finished {name} with {version}: "
              f"training average recall {models.average(train_recall[name][version]):.1f}%, "
              f"test average recall {models.average(recall[name][version]):.1f}%, "
              f"training average loss {models.average(train_loss[name][version]):.3f}, "
              f"test average loss {models.average(loss[name][version]):.3f}")


#Show the results
#showing each model with PCA and no PCA
for name in recall:
    reached = {}                                     # The categories that reached the goal
    averages = {}                                    # the average of the 7 categories
    for version in recall[name]:
        averages[version] = models.average(recall[name][version])
        reached[version] = 0
        for family in families:
            if recall[name][version][family] >= GOAL:
                reached[version] = reached[version] + 1

    table = pd.DataFrame(recall[name]).round(1)     # one row per category and there is one column per version
    table.loc["Average recall"] = pd.Series(averages).round(1)     # the average of the 7 recalls
    table = table.astype(object)                    # so the last row can show whole numbers
    table.loc[f"Categories at {GOAL}%"] = pd.Series(reached)

    print()
    print(f"{name}: recall per category on the test data (%)")
    print(table.to_string())

# Final version with no PCA
final = {}
for name in recall:
    final[name] = recall[name]["no PCA"]

print()
print("Final tune version (no PCA), recall per category using test data (%):")
print(pd.DataFrame(final).round(1).to_string())

final_train = {}
for name in train_recall:
    final_train[name] = train_recall[name]["no PCA"]

print()
print("Final tune version (no PCA), recall per category using training data (%):")
print(pd.DataFrame(final_train).round(1).to_string())

print()
print("Final tune version (no PCA), precision per category using test data (%):")
print(pd.DataFrame(precision).round(1).to_string())

# The loss per category with the training and test side by side
for name in train_loss:
    table = pd.DataFrame({"Training": train_loss[name]["no PCA"], "Test": loss[name]["no PCA"]})
    table["Gap"] = table["Test"] - table["Training"]
    table.loc["Average"] = table.mean()             # average of the 7 categories (each counts the same)

    print()
    print(f"{name} (no PCA): loss per category")
    print("Gap = test loss - training loss")
    print((table.round(3) + 0.0).to_string())      # + 0.0 shows -0.000 as 0.000

# This is to show the training vs test average recall and loss of every model and version
rows = {}
for name in recall:
    for version in recall[name]:
        training = models.average(train_recall[name][version])
        test = models.average(recall[name][version])
        training_loss = models.average(train_loss[name][version])
        test_loss = models.average(loss[name][version])
        rows[f"{name}, {version}"] = {"Training avg. recall": training, "Test avg. recall": test, "Avg. recall gap": training - test,
                                      "Training loss": training_loss, "Test loss": test_loss,
                                      "Loss gap": test_loss - training_loss}

table = pd.DataFrame.from_dict(rows, orient="index")
print()
print("Training vs test (average of the 7 categories; average recall in %, lower loss is better):")
print("a big gap means there is signs of overfitting")
print(table.round({"Training avg. recall": 1, "Test avg. recall": 1, "Avg. recall gap": 1,
                   "Training loss": 3, "Test loss": 3, "Loss gap": 3}).to_string())

#This is for the Ablation study that is taking away one part of the final design at a time using the validation data
best_name = None
for name in final:
    if best_name is None or models.average(final[name]) > models.average(final[best_name]):
        best_name = name
print()
print(f"Best model: {best_name}")

FINAL_DESIGN = {"pca": False, "log": True, "class weights": True, "tuned settings": True, "drop": []}
ABLATIONS = {                                   # the settings that are changed
    "Final design": {},
    "No log transform": {"log": False},
    "No class weights": {"class weights": False},
    "No tuned settings": {"tuned settings": False},
    "No port number": {"drop": ["Dst Port"]},
    "No flag features": {"drop": ["Flag"]},
}

if RUN_ABLATION:
    ablation = {}                               # the scores it will get
    for version in ABLATIONS:
        setup = dict(FINAL_DESIGN)              # the copy of the final design
        setup.update(ABLATIONS[version])        # change one part of the model at a time
        columns = drop_features(features, setup["drop"])

        if setup["tuned settings"]:
            model = models.make_model(best_name, FINAL_SETTINGS[best_name])
        else:
            model = models.make_model(best_name, {})
        if not setup["class weights"] and best_name != "XGBoost":
            model.set_params(class_weight=None)
        pipeline = models.build_pipeline(model, use_pca=setup["pca"], use_log=setup["log"])
        if setup["class weights"]:
            models.train(best_name, pipeline, X_train[columns], y_train)
        else:
            pipeline.fit(X_train[columns], y_train)     # no weights for any model

        scores = models.recall_per_family(y_val, pipeline.predict(X_val[columns]), families)
        reached = 0
        for family in families:
            if scores[family] >= GOAL:
                reached = reached + 1
        row = {"Features": len(columns)}
        for family in families:
            row[family] = scores[family]                # recall of every category
        row["Avg. recall"] = models.average(scores)
        row[f"At {GOAL}%"] = reached
        ablation[version] = row
        print(f"Finished ablation: {version}")

    table = pd.DataFrame.from_dict(ablation, orient="index")
    change = table["Avg. recall"] - table.loc["Final design", "Avg. recall"]   # to compare with the final design
    table["Change"] = change.round(1) + 0.0                                   
    print()
    print(f"Ablation study ({best_name}, recall % per category on the validation data):")
    print(table.round(1).to_string())


# This is the bias and fairness audit for the best model treat every group the same
if RUN_AUDIT:
    probabilities = final_probabilities[best_name]
    prediction = probabilities.argmax(axis=1)           # the category that has the highest probability
    flagged = prediction != benign                      # True is called an attack that is flagged
    is_attack = y_test != benign                        # True is really an attack
    is_normal = y_test == benign                        # True is the normal flow
    attack_chance = 1 - probabilities[:, benign]        # the model's chance that a flow is an attack

    # the groups for the test flow
    groups = {}
    groups["Attack type"] = np.array(families)[y_test]
    services = []
    for port in X_test["Dst Port"]:
        services.append(port_to_service(port))
    groups["Service"] = np.array(services)
    protocols = []
    for number in X_test["Protocol"]:
        if number == 6:
            protocols.append("TCP")
        elif number == 17:
            protocols.append("UDP")
        else:
            protocols.append("Other")
    groups["Protocol"] = np.array(protocols)
    groups["Day"] = df.loc[X_test.index, "Day"].to_numpy()

    # Flagged % is the demographic parity, False alarm % and Caught % is the equalized odds.
    audit_columns = ["Normal flows", "Attack flows", "Attack %", "Flagged %", "Predicted %", "False alarm %", "Caught %"]
    for grouping in groups:
        group_of_flow = groups[grouping]
        rows = {}
        for group in sorted(set(group_of_flow)):
            in_group = group_of_flow == group
            normal = in_group & is_normal               # normal flows in the group
            attack = in_group & is_attack               # attack flows in the group
            row = {"Normal flows": normal.sum(), "Attack flows": attack.sum()}
            row["Attack %"] = 100 * attack.sum() / in_group.sum()
            row["Flagged %"] = 100 * flagged[in_group].mean()
            row["Predicted %"] = 100 * attack_chance[in_group].mean()
            if normal.sum() > 0:
                row["False alarm %"] = 100 * flagged[normal].mean()
            if attack.sum() > 0:
                row["Caught %"] = 100 * flagged[attack].mean()
            rows[group] = row
        table = pd.DataFrame.from_dict(rows, orient="index", columns=audit_columns)

        print()
        print(f"Fairness by {grouping.lower()} ({best_name}, test data):")
        print(table.round(1).to_string(na_rep="-"))

        # to show the biggest gaps in the false alarm and caught
        false_alarms = table[table["Normal flows"] >= MIN_GROUP]["False alarm %"]
        caught = table[table["Attack flows"] >= MIN_GROUP]["Caught %"]
        if len(false_alarms) > 1:
            print(f"False alarm gap: {false_alarms.max() - false_alarms.min():.1f} points "
                  f"(highest: {false_alarms.idxmax()}, lowest: {false_alarms.idxmin()})")
        if len(caught) > 1:
            print(f"Caught gap: {caught.max() - caught.min():.1f} points "
                  f"(highest: {caught.idxmax()}, lowest: {caught.idxmin()})")

minutes = (time.time() - start) / 60
print()
print(f"finished in {round(minutes, 1)} minutes")
