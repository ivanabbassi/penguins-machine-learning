import pickle
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from data.penguins import preparar_datos

# Preparamos los datos (ya divididos, escalados y con one-hot)
x_train, x_test, y_train, y_test, vectorizador, escalador = preparar_datos()

# Regresión logística 
# Añadimos un máximo de iteraciones (1000) para el ajuste de los pesos
logistic_regression = LogisticRegression(max_iter=1000)
logistic_regression.fit(x_train, y_train)
print("Regresión logística:", logistic_regression.score(x_test, y_test))
with open("models/logistic_regression.pck", "wb") as f:
    pickle.dump((vectorizador, escalador, logistic_regression), f)

# SVM
# Frontera no lineal (rbf), penalización default (1), random_state=1 para reproducir el mismo resultado
svm = SVC(kernel="rbf", C=1.0, random_state=1)
svm.fit(x_train, y_train)
print("SVM:", svm.score(x_test, y_test))
with open("models/svm.pck", "wb") as f:
    pickle.dump((vectorizador, escalador, svm), f)

# Árbol de decisión
# Criterio (impureza de Gini), máximo 4 niveles de profunidad para evitar sobreajustes, random_state=1 repetir el mismo resultado
decision_tree = DecisionTreeClassifier(criterion="gini", max_depth=4, random_state=1)
decision_tree.fit(x_train, y_train)
print("Árbol de decisión:", decision_tree.score(x_test, y_test))
with open("models/decision_tree.pck", "wb") as f:
    pickle.dump((vectorizador, escalador, decision_tree), f)

# KNN
# n_neighbors=3 mira los 3 datos vecinos más parecidos
knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(x_train, y_train)
print("KNN:", knn.score(x_test, y_test))
with open("models/knn.pck", "wb") as f:
    pickle.dump((vectorizador, escalador, knn), f)