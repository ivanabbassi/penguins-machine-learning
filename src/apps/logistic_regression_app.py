from flask import Flask, request, jsonify
from services.logistic_regression_service import predict_single

app = Flask("logistic_regression")


@app.route("/predict", methods=["POST"])
def predict():
    penguin = request.get_json()
    especie = predict_single(penguin)

    result = {"species": especie}
        
    return jsonify(result)


if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=8000)