import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction import DictVectorizer
from sklearn.preprocessing import StandardScaler
import numpy as np

# Asignamos un número a cada especie
especies = { "Adelie": 0, "Chinstrap": 1, "Gentoo": 2 }

# Carga el dataset y elimina las filas que contienen valores nulos
def cargar_datos():
    df = sns.load_dataset("penguins")
    
    df = df.dropna()
    
    return df


# Separa las características de la especie y divide los datos en entrenamiento y prueba
def dividir_datos(df):
    x = df.drop("species", axis=1)
    y = df["species"]

    # Dividimos los datos en entrenamiento (80%) y prueba (20%)
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=1)

    return x_train, x_test, y_train, y_test


# Transforma las variables categóricas y numéricas para que puedan ser utilizadas por los modelos
def transformar_datos(x_train, x_test):
    # Variables categóricas
    columnas_categoricas = ["island", "sex"]

    # Obtenemos los datos de las columnas categóricas
    x_train_categoricas = x_train[columnas_categoricas]
    x_test_categoricas = x_test[columnas_categoricas]

    # Convertimos en diccionarios
    x_train_categoricas = x_train_categoricas.to_dict(orient="records")
    x_test_categoricas = x_test_categoricas.to_dict(orient="records")

    # Creamos el vectorizador para aplicar One-Hot Encoding a las variables categóricas
    vectorizador = DictVectorizer(sparse=False)

    # Aprende las categorías del entrenamiento y las transforma en variables binarias
    x_train_categoricas = vectorizador.fit_transform(x_train_categoricas)

    # Transforma los datos de prueba utilizando las categorías aprendidas durante el entrenamiento
    x_test_categoricas = vectorizador.transform(x_test_categoricas)

    # Variables numéricas
    columnas_numericas = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]

    # Obtenemos los datos de las columnas numéricas
    x_train_numericas = x_train[columnas_numericas]
    x_test_numericas = x_test[columnas_numericas]

    # Creamos el escalador para estandarizar las variables numéricas
    escalador = StandardScaler()

    # Calculamos media y desviación del entrenamiento y después estandarizamos sus valores
    x_train_numericas = escalador.fit_transform(x_train_numericas)

    # Aplicamos al conjunto de prueba los parámetros aprendidos con los datos de entrenamiento
    x_test_numericas = escalador.transform(x_test_numericas)

    # Juntamos las variables numéricas y categóricas
    x_train = np.hstack((x_train_numericas, x_train_categoricas))
    x_test = np.hstack((x_test_numericas, x_test_categoricas))

    return x_train, x_test, vectorizador, escalador


# Convierte las especies de texto a valores numéricos
def convertir_especies(y_train, y_test):
    y_train = y_train.map(especies)
    y_test = y_test.map(especies)

    return y_train, y_test


# Función principal que prepara todos los datos.
def preparar_datos():
    df = cargar_datos()

    x_train, x_test, y_train, y_test = dividir_datos(df)

    x_train, x_test, vectorizador, escalador = transformar_datos(x_train, x_test)
    
    y_train, y_test = convertir_especies(y_train, y_test)

    return (x_train, x_test, y_train, y_test, vectorizador, escalador)
