import numpy as np
import os
from linear_classifier import ( 
    standardize,
    load_csv_data,
    inspect_data,
    attach_predictions
)   

INPUT_Path = "input_data.csv"  # Path to your input CSV file

#Load Data and run EDA
INPUT_X, INPUT_feature_names = load_csv_data(INPUT_Path)
#data_summary(INPUT_Path) #Uncomment this to run data summary

#Load Artifacts
art_path = os.path.join(os.path.dirname(__file__), "pocket_artifacts.npz")

if os.path.exists(art_path):
    art = np.load(art_path, allow_pickle=True)
    w = art["best_w"]
    mean = art["best_mean"]
    std = art["best_std"]
    trained_feature_names = list(art["feature_names"])
else :
    raise FileNotFoundError("Artifact file not found. Please run training script first.")   
    exit(1) 

inspect_data(trained_feature_names, INPUT_feature_names)

INPUT_X = standardize(INPUT_X, mean, std)
INPUT_X = np.c_[np.ones((INPUT_X.shape[0], 1)), INPUT_X]

predictions = np.sign(INPUT_X @ w)
OUTPUT = attach_predictions(INPUT_X, INPUT_feature_names, predictions)

#Uncomment below to print OUTPUT
#print(OUTPUT)

OUTPUT.to_csv("predicted_output.csv", index=False)
print("\n📁 Results saved as predicted_output.csv")
print("✅ Prediction complete.")





