
from flask import Flask, render_template, request
import pandas as pd
import joblib
from pathlib import Path

app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent
model = joblib.load(BASE_DIR / "crop_model.pkl")

crop_info = {
    "rice": "Rice grows well in warm conditions with sufficient rainfall and water availability.",
    "maize": "Maize is suitable for warm climates and well-drained soil.",
    "chickpea": "Chickpea is a legume crop commonly grown in relatively dry conditions.",
    "kidneybeans": "Kidney beans grow well in suitable temperatures and fertile soil.",
    "pigeonpeas": "Pigeon peas are drought-tolerant legumes.",
    "mothbeans": "Moth beans are suitable for dry and semi-arid regions.",
    "mungbean": "Mung beans are short-duration pulse crops.",
    "blackgram": "Black gram is a pulse crop grown in warm climates.",
    "lentil": "Lentils are cool-season pulse crops.",
    "pomegranate": "Pomegranate is a fruit crop suited to relatively dry climates.",
    "banana": "Banana grows well in warm, humid conditions.",
    "mango": "Mango is a tropical fruit crop.",
    "grapes": "Grapes grow well in suitable temperatures and well-drained soil.",
    "watermelon": "Watermelon is a warm-season fruit crop.",
    "muskmelon": "Muskmelon grows well in warm weather.",
    "apple": "Apple is generally grown in cooler climatic regions.",
    "orange": "Orange is a citrus fruit crop.",
    "papaya": "Papaya grows well in warm tropical conditions.",
    "coconut": "Coconut is a tropical crop.",
    "cotton": "Cotton is a commercial crop grown in warm conditions.",
    "jute": "Jute is a fibre crop requiring warm and humid conditions.",
    "coffee": "Coffee is a plantation crop grown in suitable tropical and subtropical regions."
}

history = []


@app.route("/")
def home():
    return render_template("index.html", history=history)


@app.route("/predict", methods=["POST"])
def predict():
    try:
        fields = [
            "nitrogen", "phosphorus", "potassium",
            "temperature", "humidity", "ph", "rainfall"
        ]

        values = [float(request.form[field]) for field in fields]

        if not all(pd.notna(v) for v in values):
            raise ValueError

        input_data = pd.DataFrame([values], columns=[
            "N", "P", "K", "temperature",
            "humidity", "ph", "rainfall"
        ])

        prediction = model.predict(input_data)[0]
        probabilities = model.predict_proba(input_data)[0]
        confidence = round(max(probabilities) * 100, 2)

        result = prediction.title()
        description = crop_info.get(
            prediction,
            "This crop matches the supplied soil and climate measurements."
        )

        history.insert(0, result)

        return render_template(
            "index.html",
            prediction=result,
            confidence=confidence,
            description=description,
            history=history[:5]
        )

    except (ValueError, KeyError):
        return render_template(
            "index.html",
            error="Please enter valid numerical values.",
            history=history[:5]
        )


if __name__ == "__main__":
    app.run(debug=True)
