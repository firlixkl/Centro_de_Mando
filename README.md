# Centro de mando ML

Aplicación local para subir datos, entrenar modelos de scikit-learn, ver sus
métricas y probarlos. Todo open source y gratuito, sin servicios externos.

## Arrancar

Requisitos: Python 3.10+ y Node.js 20+.

```bash
python3 run.py          # la 1.ª vez crea el entorno y lo instala todo; luego arranca
```

- Interfaz: http://localhost:5173
- API (documentación interactiva): http://localhost:8000/docs
- `python3 run.py test` ejecuta las pruebas automáticas.
- `python3 run.py setup` solo instala dependencias.

En `examples/opiniones_clientes.csv` hay un dataset de ejemplo con columnas
numéricas, categóricas y de texto libre.

## Cómo encajan las piezas

```
 Navegador (React + Mantine)          frontend/src
   │  fetch /api/...                   ├─ api.ts          todas las llamadas al backend
   ▼                                   ├─ i18n.tsx        textos ES/EN
 Vite (dev) ──proxy──► FastAPI         ├─ pages/          Datos · Entrenar · Modelos
                        │              └─ components/     formularios y métricas reutilizables
                        ▼
                  backend/api/main.py  capa HTTP fina, sin lógica de ML
                        │
                        ▼
                  backend/core/        el núcleo, usable sin la web
                   ├─ workspace.py     carpeta data/: SQLite + modelos .joblib
                   ├─ datasets.py      importar CSV, paginar, editar filas, perfilar columnas
                   ├─ preprocessing.py números / categorías / texto libre (TF-IDF)
                   ├─ models/          catálogo de algoritmos (registro)
                   ├─ curves.py        entrenar paso a paso para la curva de aprendizaje
                   ├─ training.py      entrenar, métricas, guardar, predecir, nombres de clases
                   ├─ jobs.py          entrenamientos en segundo plano (progreso, cancelar)
                   └─ presets.py       configuraciones guardadas
```

1. **Datos.** Al subir un CSV se importa por bloques de 50 000 filas a una
   tabla SQLite propia. La vista solo pide la página visible, y editar una
   fila es un `UPDATE`, así que el tamaño del dataset no pesa en la interfaz.
2. **Perfil.** Para entrenar, el backend mira una muestra y propone el tipo de
   cada columna (numérica, categórica o texto libre) y el tipo de problema. Tú
   puedes cambiarlo.
3. **Entrenamiento.** Se monta un `Pipeline` de scikit-learn: preprocesado +
   modelo. Se separa una parte para evaluar, se calculan métricas y se guarda
   el pipeline entero en `data/models/`. El registro va a SQLite.
4. **Probar.** Se carga el pipeline guardado y se le pasan los valores que
   escribes; aplica el mismo preprocesado que al entrenar.

## Modo avanzado y curva de aprendizaje

En Entrenar, el interruptor **Modo avanzado** (apagado por defecto) muestra:

- **Parámetros internos de cada modelo** (`advanced_params` en el registro).
- **Datos y preprocesado**, comunes a todos: semilla, estratificar, máximo de
  filas, escalado, agrupar categorías raras y opciones del texto (vocabulario,
  n-gramas, apariciones mínimas).
- **Presets**: guardan algoritmo, tarea, parámetros, opciones avanzadas y %
  de evaluación (no el dataset ni las columnas). Guardar con un nombre que ya
  existe lo sobrescribe.
- **Curva de aprendizaje en vivo.** El entrenamiento corre en segundo plano
  (`/api/jobs`) y la interfaz pregunta cómo va cada 0,4 s.

La curva es siempre real, pero mide cosas distintas según el modelo, porque
los modelos clásicos de scikit-learn no tienen épocas:

| Modelo | Eje X | Tamaño de lote / épocas |
|---|---|---|
| Logística y lineal en modo `sgd` | épocas | sí: lote, épocas, tasa, paciencia |
| Logística y lineal en modo `classic` | filas usadas (10 %…100 %) | no aplican |
| Random forest | número de árboles | no; «árboles por paso» y «fracción de filas por árbol» |
| Árbol de decisión | filas usadas | no |

## Limpiar datos

En Datos, el botón **Limpiar datos** (`core/cleaning.py`) muestra los problemas
del dataset y deja elegir qué arreglar: espacios sobrantes, filas vacías,
duplicados exactos, contradicciones (mismas entradas con distinta etiqueta:
quitarlas todas o quedarse con la mayoritaria) y, por columna, convertir a
número o texto, rellenar vacíos (valor fijo, media, mediana, más frecuente),
quitar las filas con vacíos o quitar la columna. Siempre hay vista previa, y
por defecto se guarda como dataset nuevo sin tocar el original.

## Aprendizaje del modelo

Tras entrenar, el paso 4 de Entrenar (y el panel del mismo nombre en Modelos)
explica el modelo con datos reales (`core/insights.py`):

- **Diagnóstico:** avisos en lenguaje claro: clases desequilibradas, filas con
  las mismas entradas y distinta etiqueta, columnas vacías, constantes o con
  pinta de identificador, posible fuga de datos (una columna que sola acierta
  casi todo), sobreajuste y si el modelo supera a uno que siempre responde lo
  mismo.
- **Lo que ha visto:** filas usadas, reparto de clases y texto.
- **Cómo ha aprendido:** comparación con el modelo «tonto» y la curva.
- **En qué se fija:** importancia de cada columna y qué palabras, categorías o
  números empujan hacia cada clase.
- **Dónde se equivoca:** acierto por clase y los ejemplos que falla con más
  seguridad (útil para encontrar etiquetas mal puestas).

## Nombres de las clases

En Modelos → «Nombres de las clases» puedes decir que `1` = «ataque» y
`0` = «normal». Se usan en la predicción, en las probabilidades y en la matriz
de confusión. Solo existe en modelos de **clasificación**: un modelo de
regresión devuelve un número continuo (p. ej. 0,68), no una clase.

## Comparar modelos

La sección **Comparar** pone varios modelos lado a lado: métricas con el mejor
valor marcado, avisos de si la comparación es justa (mismo dataset, objetivo
y filas de evaluación), una prueba común con la misma entrada y sus curvas.
Para que dos modelos se evalúen con las mismas filas, usa el mismo dataset,
el mismo % de evaluación y la misma semilla.

## Añadir un modelo nuevo

En `backend/core/models/builtin.py`, copia una clase y cámbiala:

```python
@register
class KNNSpec(ModelSpec):
    key = "knn"
    label = {"es": "K vecinos", "en": "K nearest neighbors"}
    description = {"es": "...", "en": "..."}
    tasks = ("classification", "regression")
    params = [Param("n_neighbors", "int", 5, min=1, max=500,
                    label={"es": "Vecinos", "en": "Neighbors"})]

    def build(self, task, p, adv):
        from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
        cls = KNeighborsClassifier if task == "classification" else KNeighborsRegressor
        return cls(n_neighbors=p["n_neighbors"])
```

La interfaz lo muestra sola, con su formulario de parámetros. Si además
defines `advanced_params`, aparecen en el modo avanzado (con `group` eliges el
bloque y con `show_if` cuándo se muestran); y si sobrescribes
`fit()` puedes darle una curva propia (ver `curves.py`). Sin `fit()`, usa la
curva por cantidad de datos.

## Pruebas automáticas

Son pequeños scripts en `backend/tests/` que usan el núcleo como lo haría la
app (importar un CSV, entrenar cada algoritmo, predecir, borrar) y comprueban
que el resultado es el esperado. Tardan unos 2 segundos. Sirven para que, al
añadir algo nuevo, sepas al momento si has roto lo que ya funcionaba.

## Límites conocidos (para fases siguientes)

- El entrenamiento carga el dataset en memoria: bien para cientos de miles de
  filas; para más, usa «Máximo de filas» en el modo avanzado.
- Los trabajos en segundo plano viven en memoria: si reinicias el servidor se
  pierde la lista de trabajos (los modelos ya guardados no).
- Sin validación cruzada ni búsqueda de hiperparámetros todavía.
