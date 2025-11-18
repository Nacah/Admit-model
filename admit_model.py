# libraries
import kagglehub
import pandas as pd
import os
import joblib
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler


def main():
   # Loading dataset
    path = kagglehub.dataset_download("safaruzzamanshovo/graduate-admission-dataset")
    files = os.listdir(path)
    print("Dataset:", files)

    csv_files = [f for f in files if f.endswith(".csv")]
    file_path = os.path.join(path, csv_files[0])

    df = pd.read_csv(file_path)
    print(df.head())
    df.columns = df.columns.str.lower().str.replace(' ', '_')
    df = df.rename(columns={"lor_": "lor"})
    # 3. EDA ANALYSIS


# 3.1 Checking NaN values
    print("\nMissing Values")
    print(df.isnull().sum()) # There is no any NaN values

# 3.2 Descriptive Statistics
    print("\nDescriptive Statistics ")
    print(df.describe())

# 3.3 Histograms
    plt.figure(figsize=(12, 8))
    df.hist(bins=25, figsize=(12, 8))
    plt.tight_layout()
    plt.show()

# 3.4 Correlation Matrix
# Research (0.76) — the decisive factor; having research experience significantly increases the admission chance.
# university_rating, lor, gpa, sop also have good correlation
# GRE score and TOEFL score have the worst correlation on Chance of Admit parameter
    plt.figure(figsize=(10, 7))
    sns.heatmap(df.corr(), annot=True, cmap="Blues")
    plt.title("Correlation Matrix")
    plt.show()
    # 4. FEATURES / TARGET
# Our target is predicting the chance of admit by 7 parameters
    X = df[["gre_score", "toefl_score", "university_rating",
          "sop", "lor", "gpa", "research"]]

    y = df["chance_of_admit"]
    # 5. TRAIN-TEST SPLIT

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    # 6. SCALING (VERY IMPORTANT)

# Scaling is necessary for algorithms that are sensitive to the scale of features.
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

# 7. CROSS-VALIDATION ON TRAINING SET

    model = LinearRegression()
    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=kf, scoring='neg_mean_squared_error')
    cv_mse = -cv_scores
    cv_rmse = np.sqrt(cv_mse)

    print("\n===== CROSS-VALIDATION METRICS ON TRAINING SET =====")
    for i, (mse_fold, rmse_fold) in enumerate(zip(cv_mse, cv_rmse), 1):
     print(f"Fold {i}: MSE={mse_fold:.4f}, RMSE={rmse_fold:.4f}")
    print(f"Mean MSE: {cv_mse.mean():.4f}")
    print(f"Mean RMSE: {cv_rmse.mean():.4f}")
    
    # 8. TRAIN FINAL MODEL ON FULL TRAINING SET
    model.fit(X_train_scaled, y_train)

    # 8.1 SAVE MODEL
    joblib.dump(model, "model.pkl")
    print("Model saved successfully as model.pkl")

    # 8.2 SAVING SCALER
    joblib.dump(scaler, "scaler.pkl")
    print("Scaler saved successfully as scaler.pkl")

# 9. PREDICT

    y_pred = model.predict(X_test_scaled)

# Clip predictions: The linear model can produce predictions less than 0 or greater than 1 → clip the predictions.
    y_pred = np.clip(y_pred, 0, 1)

# 10. METRICS ON TEST SET

    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)

    print("\n===== METRICS ON TEST SET =====")
    print("MSE :", mse)
    print("RMSE:", rmse)
    print("R²  :", r2)

# 11. PLOT: Real vs Predicted

    plt.scatter(y_test, y_pred)
    plt.xlabel("Actual Chance of Admit")
    plt.ylabel("Predicted Chance of Admit")
    plt.title("Actual vs Predicted")
    plt.show()
if __name__ == "__main__":
    main()