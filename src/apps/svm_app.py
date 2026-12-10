from flask import Flask, request, jsonify
from services.svm_service import predict_single

app = Flask("svm")

@app.route("/predict", methods=["POST"])
def predict():
    penguin = request.get_json()
    especie = predict_single(penguin)

    result = {"species": especie}
    
    return jsonify(result)


if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=8001)