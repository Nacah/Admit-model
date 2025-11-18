# app.py (FLASK)
from flask import Flask, request, jsonify
import joblib
import numpy as np

# ============================
# 1. Initialization of app
# ============================
app = Flask(__name__)

# ============================
# 2. Downloading model and scaler
# ============================
model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")  # если ты использовал StandardScaler

# ============================
# 3. Mini pipeline for prediction
# ============================
@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Took JSON format data
        data = request.get_json()
        # waiting for parameters: [GRE, TOEFL, University Rating, SOP, LOR, CGPA, Research]
        X_new = np.array([data["features"]])

        # Scaling
        X_new_scaled = scaler.transform(X_new)

        # Prediction
        y_pred = model.predict(X_new_scaled)
        y_pred = np.clip(y_pred, 0, 1)  # Ограничиваем <0 и >1

        return jsonify({"predicted_chance_of_admit": float(y_pred[0])})

    except Exception as e:
        return jsonify({"error": str(e)})

# ============================
# 4. Turning on the server
# ============================
if __name__ == "__main__":
    app.run(debug=True)
