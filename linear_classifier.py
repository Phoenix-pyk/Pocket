import numpy as np

#EDA analysis 
def eda_summary(X, y, features_names):
    import pandas as pd

    # create DataFrame with features and target
    df = pd.DataFrame(X, columns=features_names)
    df["target"] = y

    print("Shape:", df.shape)
    print("\nData Types:\n", df.dtypes)
    print("\nSummary Statistics:\n", df.describe(include='all'))

def data_summary(csv_path):
    import pandas as pd
    df = pd.read_csv(csv_path)
    print("Shape:", df.shape)
    print("\nData Types:\n", df.dtypes)
    print("Summary Statistics:\n", df.describe(include='all'))

def inspect_data(trained_features_names, INPUT_feature_names):
    missing = set(trained_features_names) - set(INPUT_feature_names)
    extra = set(INPUT_feature_names) - set(trained_features_names)
    if missing or extra:
        print("Warning: Feature mismatch detected.")
        if missing:
            print("Missing features in input data:", missing)
        if extra:
            print("Extra features in input data:", extra)
        exit(1)
    else:
        print("Feature names match successfully.")





#Data Transformation 
def standardize(X, mean=None, std=None, return_params=False):
    import numpy as np
    if mean is None or std is None:
        mean = np.mean(X, axis=0)
        std  = np.std(X, axis=0)
    std = np.where(std == 0, 1, std)
    Xs = (X - mean) / std

    if return_params:
        return Xs, mean, std
    return Xs

def target_mapping(y):
    import numpy as np
    return np.where(y == 0, -1, 1)

def attach_predictions(INPUT_X, INPUT_feature_names, predictions):
    import pandas as pd
    output_df = pd.DataFrame(INPUT_X, columns=INPUT_feature_names)
    output_df["Prediction"] = predictions
    return output_df



    


# Pocket Algorithm Implementation
def pocket(X, y, *, max_epochs=1000, max_updates=20000):
    # Add bias term
    Xb = np.c_[np.ones((X.shape[0], 1)), X]
    
    # Compute Ein
    def ein(Xb, y, w):
        pred = np.sign(Xb @ w)
        pred[pred == 0] = 1
        return np.mean(pred != y)
    
    # Initialize w using linear regression (pseudo-inverse)
    w = np.linalg.pinv(Xb) @ y
    best_w = w.copy()
    best_err = ein(Xb, y, w)

    updates_done = 0
    n = len(y)

    # Pocket loop
    for _ in range(max_epochs):
        updated = False
        for i in range(n):
            pred_i = np.sign(Xb[i] @ w)
            if pred_i == 0:
                pred_i = 1
            if pred_i != y[i]:
                w_candidate = w + y[i] * Xb[i]
                err = ein(Xb, y, w_candidate)
                if err < best_err:
                    best_err = err
                    best_w = w_candidate.copy()
                w = w_candidate
                updates_done += 1
                updated = True
                if updates_done >= max_updates:
                    return best_w, best_err, updates_done
        if not updated:
            break

    return best_w, best_err, updates_done


#Out of Sample Prediction
def eout(X, y, w):
    Xb = np.c_[np.ones((X.shape[0], 1)), X]  # add bias
    pred = np.sign(Xb @ w)
    pred[pred == 0] = 1
    return np.mean(pred != y)


#Loading Datasets
def load_sample_data():
    from sklearn.datasets import load_breast_cancer
    D = load_breast_cancer()
    X = D.data
    y = D.target
    total = len(y)
    feature_names = D.feature_names
    return X, y, feature_names, total

def load_csv_training_data(csv_path):
    import pandas as pd
    D = pd.read_csv(csv_path)     
    X = D.drop(columns=["target"]).values
    y = D["target"].values
    feature_names = D.drop(columns=["target"]).columns
    total = len(y)
    return X, y, feature_names, total

def load_csv_data(csv_path):
    import pandas as pd
    df = pd.read_csv(csv_path)     
    X = df.values
    feature_names = df.columns
    return X, feature_names