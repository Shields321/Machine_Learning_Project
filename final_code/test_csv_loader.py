#testing model on sample csv
import os
import sys
import joblib # loads the saved model (it comes with scikit-learn)
import numpy as np
import pandas as pd

# The files save_model.py makes
MODEL_FILE = os.path.join("results", "trained_model.joblib") # the directory of the model
TEST_CSV = os.path.join("results", "test_flows.csv") # the directory of the testing CSV file that is used
MAX_PRINT = 200 # most lines to print this is only the max amount that will be printed, to avoid flooding the screen with too many lines


def read_flows_to_check(path, features):    
    flows = pd.read_csv(path, low_memory=False) # read the CSV files into a pandas DataFrame
    #remove features that are not in the CSV file, and raise an error if any are missing
    missing = []
    for col in features:
        if col not in flows.columns:
            missing.append(col)
    if len(missing) > 0:
        raise ValueError("The CSV is missing these feature columns: " + ", ".join(missing))

    if "Day" not in flows.columns: # The original CSV file does not have a Day column, but some data files do. If it is missing, we add this column with the "not recorded" value.
        flows["Day"] = "not recorded"
    if "Src IP" not in flows.columns: # the same process as above is done on Src IP, which is used in the output to show where the flow came from. If it is missing, we add this column with the "not recorded" value.
        flows["Src IP"] = "not recorded"
    flows["Src IP"] = flows["Src IP"].fillna("not recorded") # if there are N/A values for "Src IP" in the CSV file we remove them and replace it with "not recorded"

    
    for col in features:
        flows[col] = pd.to_numeric(flows[col], errors="coerce") # convert the features to numbers, and if there are any errors (like a string in a numeric column) we replace it with NaN
        flows[col] = flows[col].astype("float32") # the converted features are converted to float32 values to match what the model was trained on.
    flows[features] = flows[features].replace([np.inf, -np.inf], np.nan) # if there are values that are infinite or negative infinite, we replace them with NaN
    return flows.dropna(subset=features) # remove any rows that have NaN values in the features.


# command that can be used to test a CSV file: python test_csv_loader.py my_flows.csv
check_csv = TEST_CSV
if len(sys.argv) > 1: # the operator has the option to provide a test csv file. if no file is loaded use the default test_flows.csv file.
    check_csv = sys.argv[1]

if not os.path.exists(MODEL_FILE): # confirm if the model actually exists
    print("There is no saved model yet. Run save_model.py first: python save_model.py")
    sys.exit()
if not os.path.exists(check_csv): # make sure that the CSV file exists.
    print(f"There is no file called {check_csv}")
    sys.exit()

saved = joblib.load(MODEL_FILE) # load the trained model
flows = read_flows_to_check(check_csv, saved["features"]) # perform data cleaning on the CSV file.
shown = flows.head(MAX_PRINT) # the flows to print

probabilities = saved["model"].predict_proba(shown[saved["features"]]) # the model creates probabilities for each category.
numbers = probabilities.argmax(axis=1) # the category with the highest probability wins


print(f"Checked {check_csv} with the saved {saved['name']} model")
for k in range(len(shown)):
    flow = shown.iloc[k]
    predicted = saved["families"][numbers[k]]             
    line = f"  from {flow['Src IP']:<15} day {flow['Day']:<12} -> {predicted:<13}"
    if "Label" in shown.columns:
        line = line + f"(real label: {flow['Label']})"
    print(line)
# print out the results
if len(flows) > MAX_PRINT:
    print(f"  (only the first {MAX_PRINT} of {len(flows)} flows are shown)")
