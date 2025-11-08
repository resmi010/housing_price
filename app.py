from flask import Flask, request, jsonify, render_template
import pickle
import numpy as np

# Load the trained model
with open("linear_regression_model.pkl", "rb") as f:
    model = pickle.load(f)

app = Flask(__name__)

# Home route
@app.route('/')
def home():
    return render_template('index.html')  # Optional HTML form for user input

# Prediction route
@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Example: expecting input from form or JSON
        data = request.get_json() if request.is_json else request.form

        # Convert input data to numpy array (modify according to your model)
        features = [float(x) for x in data.values()]
        input_data = np.array([features])

        # Make prediction
        prediction = model.predict(input_data)

        # Return prediction result
        return jsonify({'prediction': str(prediction[0])})

    except Exception as e:
        return jsonify({'error': str(e)})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
