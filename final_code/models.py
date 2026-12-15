#models
import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, precision_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

SEED = 42      # This is the same seed used in every run.


# this part is building the model
def signed_log(X):
    # the log(1 + x) makes the big values smaller, the np.sign keeps the sign of the value
    return np.sign(X) * np.log1p(np.abs(X))


def make_model(name, settings):
    # Setting up the three models
    if name == "Logistic Regression":
        model = LogisticRegression(max_iter=3000, class_weight="balanced")
    elif name == "Random Forest":
        model = RandomForestClassifier(n_estimators=100, class_weight="balanced",
                                       n_jobs=-1, random_state=SEED)
    else:
        model = XGBClassifier(n_estimators=400, learning_rate=0.1, tree_method="hist",
                              n_jobs=-1, random_state=SEED)
    model.set_params(**settings)       #the settings from the ProjectCode file
    return model


def build_pipeline(model, use_pca, use_log=True):
    # Steps in the pipeline
    steps = []
    if use_log:                                                # make large values smaller.
        steps.append(("log", FunctionTransformer(signed_log)))
    steps.append(("scaler", StandardScaler()))                 # Normalize the data
    if use_pca:                                                # turn on or off PCA
        steps.append(("pca", PCA(n_components=0.95, random_state=SEED)))
    steps.append(("model", model))                             # this is the model
    return Pipeline(steps)


def train(name, pipeline, X, y):
    # Train each of the models
    if name == "XGBoost": #this is to put weights for the class on XGBoost
        weights = compute_sample_weight("balanced", y)
        pipeline.fit(X, y, model__sample_weight=weights)       # adding the weight
    else:
        pipeline.fit(X, y) #this is just running the logistic regression and random forest
    return pipeline


# Metrics for the model. 
def recall_per_family(y_true, y_pred, families):
    # Calculate the recall for each category. 
    scores = recall_score(y_true, y_pred, labels=range(len(families)), average=None)   # each category has a score.
    result = {}
    for i in range(len(families)):
        result[families[i]] = 100 * scores[i]
    return result


def precision_per_family(y_true, y_pred, families):
    # Precision for each category
    scores = precision_score(y_true, y_pred, labels=range(len(families)), average=None, zero_division=0)
    result = {}
    for i in range(len(families)):
        result[families[i]] = 100 * scores[i]
    return result


def loss_per_family(y_true, probabilities, families):
    # Log loss or called cross-entropy for the model loss performance. 
    result = {}
    for i in range(len(families)):
        this_family = y_true == i                    # The true flows for each category
        chances = probabilities[this_family].astype(np.float64) #setting the number type.
        chances = chances / chances.sum(axis=1, keepdims=True)      # each row adds up to exactly 1 again
        result[families[i]] = log_loss(y_true[this_family], chances,
                                       labels=range(len(families)))     #loss for each category
    return result


def average(result):
    # Average of the 7 categories
    return np.mean(list(result.values()))
