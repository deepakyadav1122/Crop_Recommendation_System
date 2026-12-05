
from flask import Flask, render_template, request
import pickle
import numpy as np
from pathlib import Path

app = Flask(__name__)

MODEL_PATH = Path("Crop_recommentation.pkl")

model = None
if MODEL_PATH.exists():
    with open(MODEL_PATH, "rb") as file:
        model = pickle.load(file)
        model = model["model"]

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None
    error = None

    if request.method == "POST":
        try:
            values = [
                float(request.form["N"]),
                float(request.form["P"]),
                float(request.form["K"]),
                float(request.form["temperature"]),
                float(request.form["humidity"]),
                float(request.form["ph"]),
                float(request.form["rainfall"])
            ]

            if model:
                # model = model["model"]
                prediction = model.predict([values])[0]
            else:
                prediction = "Model file not found. Please add Crop_recommentation.pkl"

        except Exception as e:
            error = str(e)

    return render_template("index.html", prediction=prediction, error=error)

if __name__ == "__main__":
   
    app.run(debug=True)
