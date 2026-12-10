import pickle
import numpy as np

# Cargar el vectorizador (datos categoricos), escalador (datos númericos) y el modelo entrenado
with open("../models/logistic_regression.pck", "rb") as f:
    vectorizador, escalador, modelo = pickle.load(f)
    
def predict_single(penguin):
    # Transformamos las variables categóricas
    datos_categoricos = vectorizador.transform([{"island": penguin["island"], "sex": penguin["sex"]}])
        
    datos_numericos =  escalador.transform([[
        penguin["bill_length_mm"],
        penguin["bill_depth_mm"],
        penguin["flipper_length_mm"],
        penguin["body_mass_g"],
    ]])
    
    # Unimos las variables numéricas y categóricas
    datos = np.hstack((datos_numericos, datos_categoricos))

    # Obtenemos el id de la especie
    prediccion = modelo.predict(datos)[0]

    # Convertimos el número obtenido en el nombre de la especie
    especies = {
        0: "Adelie",
        1: "Chinstrap",
        2: "Gentoo"
    }

    return especies[prediccion]