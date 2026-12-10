import requests

# Datos de reales del dataset del conjunto de pruebas del 20%.
# Adelie
penguin_1 = {
  "island": "Biscoe",
  "bill_length_mm": 41.6,
  "bill_depth_mm": 18.0,
  "flipper_length_mm": 192.0,
  "body_mass_g": 3950.0,
  "sex": "Male"
}

# Chinstrap
penguin_2 = {
  "island": "Dream",
  "bill_length_mm": 49.7,
  "bill_depth_mm": 18.6,
  "flipper_length_mm": 195.0,
  "body_mass_g": 3600.0,
  "sex": "Male"
}
print("Datos pingüino 1:\n", penguin_1, "\nDatos pingüino 2:\n", penguin_2)

puertos = [8000, 8001, 8002, 8003]

for puerto in puertos:
    if puerto == 8000:
        modelo = "Regresión logística"
    elif puerto == 8001:
        modelo = "SVM"
    elif puerto == 8002:
        modelo = "Árbol de decisión"
    else:
        modelo = "KNN"

        
    url = f"http://localhost:{puerto}/predict"
    
    response = requests.post(url, json=penguin_1)
    print(f"\nModelo: {modelo} \nPuerto: {puerto} - pingüino 1:\n", response.json())
    print()

    response = requests.post(url, json=penguin_2)
    print(f"Puerto: {puerto} - pingüino 2:\n", response.json())