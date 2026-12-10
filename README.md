# Clasificador de pingüinos de Palmer

Proyecto del módulo de Programación de IA. La idea es predecir la **especie de un pingüino**
(Adelie, Chinstrap o Gentoo) a partir de sus medidas, usando el dataset de los pingüinos del
archipiélago de Palmer (el que viene con Seaborn: `sns.load_dataset("penguins")`).

Se entrenan 4 modelos y cada uno se publica como un servicio web con Flask:

| Modelo | Puerto |
|---|---|
| Regresión logística | 8000 |
| SVM (máquinas de soporte vectorial) | 8001 |
| Árbol de decisión | 8002 |
| KNN (k vecinos más próximos) | 8003 |

Luego hay un cliente que manda dos pingüinos a cada servicio y enseña lo que responde cada modelo.

---

## Cómo está organizado el proyecto

```
penguins/
├── data/
│   └── penguins.py          # carga el dataset, quita nulos, divide 80/20 y lo prepara
├── models/                  # los modelos entrenados (.pck)
├── src/
│   ├── train.py             # entrena los 4 modelos y guarda los .pck
│   ├── services/            # la lógica de predicción de cada modelo
│   ├── apps/                # los servicios Flask (uno por modelo)
│   └── client/
│       └── client.py        # cliente que hace las peticiones
├── environment.yml          # entorno de Conda
└── README.md
```

La idea de separarlo así es que cada carpeta hace una sola cosa: `data` prepara los datos,
`models` guarda lo entrenado, `services` sabe predecir y `apps` solo se encarga de recibir
la petición web y devolver la respuesta.

---

## Pasos para reproducir el trabajo

Hace falta tener **Conda** instalado. Los comandos están pensados para ejecutarse desde una
terminal en la carpeta `penguins/` (la raíz del proyecto).

### 1. Crear el entorno

```
conda env create -f environment.yml
conda activate penguins
```

> El `environment.yml` se exportó en Windows, así que es en Windows donde mejor funciona.
> La línea `prefix:` del final es de mi ordenador, se puede ignorar.

### 2. Entrenar los modelos

Desde la **raíz** del proyecto (`penguins/`):

```
python -m src.train
```

Esto hace lo siguiente:

1. Descarga el dataset con Seaborn (la primera vez hace falta internet).
2. Elimina las filas con valores nulos.
3. Lo divide en 80 % para entrenar y 20 % para probar.
4. Entrena los 4 modelos y escribe en pantalla la precisión de cada uno con los datos de prueba.
5. Guarda cada modelo en la carpeta `models/` (`logistic_regression.pck`, `svm.pck`,
   `decision_tree.pck` y `knn.pck`).

Los `.pck` ya están subidos al repositorio, así que **este paso es opcional**: solo hay que
repetirlo si se quiere volver a entrenar. Dentro de cada `.pck` va guardado el modelo junto con el
`DictVectorizer` y el `StandardScaler` que se ajustaron con los datos de entrenamiento, porque
los servicios los necesitan para preparar los pingüinos nuevos igual que en el entrenamiento.

### 3. Arrancar los 4 servicios

Cada servicio necesita **su propia terminal** (con el entorno `penguins` activado). En cada una:

```
cd src
python -m apps.logistic_regression_app
```

y lo mismo, cada uno en una terminal distinta, con:

```
python -m apps.svm_app
python -m apps.decision_tree_app
python -m apps.knn_app
```

Se tienen que quedar los 4 abiertos y funcionando. Cada uno dice `Running on http://127.0.0.1:XXXX`
con su puerto (8000, 8001, 8002 y 8003).

### 4. Ejecutar el cliente

En una quinta terminal (entorno activado) y con los 4 servicios en marcha:

```
cd src
python -m client.client
```

El cliente enseña los datos de los dos pingüinos y, para cada modelo, la especie que ha devuelto.

---

## ¿Por qué se ejecuta con `python -m ...`?

Los archivos importan código de otras carpetas (por ejemplo `train.py` usa `data/penguins.py` y las
apps usan `services/`). Si se ejecuta con `python carpeta/archivo.py`, Python solo busca en la carpeta
del propio archivo y da el error `ModuleNotFoundError`. Con `python -m` busca desde la carpeta
en la que estás, y ahí sí encuentra todo.

Por eso importa **desde qué carpeta** se ejecuta cada cosa:

| Qué | Desde dónde | Comando |
|---|---|---|
| Entrenar | raíz (`penguins/`) | `python -m src.train` |
| Servicios | `src/` | `python -m apps.nombre_app` |
| Cliente | `src/` | `python -m client.client` |

---

## Qué se hace con los datos

- Se eliminan las filas con valores nulos.
- La especie (lo que queremos predecir) se pasa a números: Adelie = 0, Chinstrap = 1, Gentoo = 2.
- Las variables de texto (`island` y `sex`) se convierten con one-hot usando `DictVectorizer`.
- Las variables numéricas (`bill_length_mm`, `bill_depth_mm`, `flipper_length_mm`, `body_mass_g`)
  se estandarizan con `StandardScaler` (media 0 y desviación 1). La media y la desviación se calculan
  **solo con los datos de entrenamiento** y se aplican también a los de prueba.

## Los 4 modelos

- **Regresión logística**: `max_iter=1000` para dejarle suficientes iteraciones para ajustar los pesos.
- **SVM**: `kernel="rbf"` (frontera que puede ser curva), `random_state=1`.
- **Árbol de decisión**: criterio Gini, `max_depth=4` máximo 4 niveles de profunidad para evitar sobreajustes y `random_state=1`.
- **KNN**: `n_neighbors=3` mira los 3 datos vecinos más parecidos y gana la especie que más se repite.
