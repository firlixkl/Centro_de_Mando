# Centro de mando ML

Aplicación **local** para trabajar con modelos de machine learning sin escribir
código: subir datos, limpiarlos, entrenar modelos, entender cómo aprenden,
probarlos y compararlos.

Todo es **open source y gratuito**: no usa servicios externos ni APIs de pago, y
los datos no salen de tu ordenador.

> Estado: versión alfa (MVP ampliado). Probado en Linux. Debería funcionar en
> macOS y Windows, pero aún no se ha probado ahí.

---

## Índice

1. [Qué puedes hacer](#qué-puedes-hacer)
2. [Requisitos](#requisitos)
3. [Instalación y arranque](#instalación-y-arranque)
4. [Guía rápida de uso](#guía-rápida-de-uso)
5. [Funcionalidades en detalle](#funcionalidades-en-detalle)
6. [Cómo está construido](#cómo-está-construido)
7. [Estructura del proyecto](#estructura-del-proyecto)
8. [Añadir un modelo nuevo](#añadir-un-modelo-nuevo)
9. [Pruebas automáticas](#pruebas-automáticas)
10. [API](#api)
11. [Límites conocidos](#límites-conocidos)
12. [Hoja de ruta](#hoja-de-ruta)

---

## Qué puedes hacer

| Sección | Para qué sirve |
|---|---|
| **Datos** | Subir CSV/TSV, verlos por páginas, editar, añadir o borrar filas y **limpiar datos** (duplicados, contradicciones, vacíos, tipos). |
| **Entrenar** | Elegir objetivo, columnas y algoritmo, ajustar parámetros (con un **modo avanzado** opcional), entrenar en segundo plano con **curva de aprendizaje en vivo** y ver el análisis **«Aprendizaje del modelo»**. |
| **Modelos** | Lista compacta y plegable con buscador. Para cada modelo: métricas, **probarlo**, entender cómo aprendió, **poner nombre a las clases** (p. ej. 1 = ataque) y ver sus parámetros en JSON y explicados en palabras. |
| **Comparar** | Poner varios modelos lado a lado: métricas con el mejor resaltado, aviso de si la comparación es justa, prueba común y curvas. |

La interfaz está en **español e inglés**, con tema **oscuro** (por defecto) o claro.

**Algoritmos incluidos** (scikit-learn):

| Algoritmo | Clasificación | Regresión |
|---|:---:|:---:|
| Regresión logística | ✔ | |
| Regresión lineal | | ✔ |
| Árbol de decisión | ✔ | ✔ |
| Random forest | ✔ | ✔ |

**Tipos de columna admitidos:** numéricas, categóricas y **texto libre**. El
texto se convierte en números con TF-IDF, que da un peso a cada palabra y a
cada pareja de palabras.

---

## Requisitos

- **Python 3.10 o superior**. En Debian/Ubuntu necesitas también el paquete
  `python3-venv` (`sudo apt install python3-venv`).
- **Node.js 20 o superior** (incluye `npm`).

No hace falta instalar nada más a mano.

---

## Instalación y arranque

```bash
python3 run.py
```

La **primera vez**, este comando:

1. crea un entorno virtual de Python en `backend/.venv` e instala las
   dependencias de `backend/requirements.txt`;
2. instala las dependencias del frontend (`npm install` en `frontend/`);
3. arranca el backend y la interfaz y abre el navegador.

Las siguientes veces arranca directamente. Solo reinstala algo si cambian
`requirements.txt` o `package.json`.

| Dirección | Qué es |
|---|---|
| http://localhost:5173 | La interfaz |
| http://localhost:8000/docs | La API, con documentación interactiva |

Para pararlo, pulsa **Ctrl+C**.

Otros comandos:

```bash
python3 run.py setup    # solo instala dependencias
python3 run.py test     # ejecuta las pruebas automáticas
```

Variables de entorno opcionales:

| Variable | Por defecto | Para qué |
|---|---|---|
| `CDM_API_PORT` | `8000` | Puerto del backend |
| `CDM_UI_PORT` | `5173` | Puerto de la interfaz |
| `CDM_DATA_DIR` | `./data` | Carpeta donde se guardan datos y modelos |
| `CDM_NO_BROWSER` | (vacío) | Si tiene valor, no abre el navegador |

**Tus datos** viven en `data/`: la base de datos `centro.db` (SQLite) y los
modelos entrenados en `data/models/*.joblib`. Esta carpeta no se sube a git.
Para empezar de cero, bórrala. Al actualizar el proyecto se conserva, y las
bases de datos antiguas se adaptan solas.

---

## Guía rápida de uso

1. **Datos → Subir CSV.** Sirve el de ejemplo, `examples/opiniones_clientes.csv`.
   El separador (`,` `;` tabulador o `|`) se detecta solo.
2. **Datos → Limpiar datos** (opcional). Revisa los problemas, marca qué
   arreglar, mira la vista previa y aplica. Se crea un dataset nuevo.
3. **Entrenar.**
   1. Elige el dataset.
   2. Elige la columna que quieres predecir. El tipo de problema
      (clasificación o regresión) se propone solo. Revisa qué columnas usar y
      de qué tipo es cada una.
   3. Elige el algoritmo y sus parámetros. El **modo avanzado** es opcional.
   4. Pulsa **Entrenar** y mira el apartado **4. Aprendizaje del modelo**.
4. **Modelos.** Despliega un modelo para probarlo, ponerle nombre a las clases
   o ver sus parámetros.
5. **Comparar.** Elige dos o más modelos y compáralos.

> Para que una comparación sea justa, entrena los modelos con el mismo
> dataset, el mismo objetivo, el mismo % de evaluación y la misma semilla.

---

## Funcionalidades en detalle

### Datos

- La importación se hace **por bloques** de 50 000 filas, y cada dataset es
  una tabla SQLite propia. La vista solo lee la página que se muestra, así que
  un dataset grande no frena la interfaz.
- Para editar una fila, haz clic en ella. Un campo vacío equivale a un valor
  ausente.

### Limpiar datos

Arriba se ve un resumen: filas, duplicados exactos, filas vacías y filas
contradictorias. Después eliges qué hacer:

- **Filas:** quitar espacios sobrantes (las celdas que solo tienen espacios
  pasan a estar vacías), filas totalmente vacías y duplicados exactos.
- **Contradicciones:** filas con exactamente las mismas entradas pero distinta
  etiqueta. Eliges la columna de la etiqueta y, en cada grupo, si **quitar
  todas las filas** o **quedarte con la etiqueta mayoritaria**. Si hay empate,
  se quita el grupo entero. Se muestran ejemplos de cada grupo con cuántas
  veces sale cada etiqueta.
- **Por columna:**
  - convertir a número o a texto. Avisa si una columna son números con algún
    texto colado, como «n/a»;
  - qué hacer con los vacíos: dejarlos, quitar esas filas, o rellenarlos con un
    valor fijo, la media, la mediana o el valor más frecuente;
  - quitar la columna.

Los pasos se aplican siempre en este orden: quitar columnas → espacios → filas
vacías → tipos → vacíos → contradicciones → duplicados. Antes de aplicar hay
una **vista previa** (filas antes y después, qué hace cada paso y las primeras
filas del resultado). Por defecto se guarda como **dataset nuevo**. Sobrescribir
el original es opcional y no se puede deshacer.

### Entrenar

- Los **parámetros principales** de cada algoritmo se generan solos a partir
  de su descripción en el backend. Cada uno tiene un icono (i) con su
  explicación.
- El **porcentaje reservado para evaluar** (20 % por defecto) son filas que el
  modelo no ve al entrenar y que sirven para medirlo.
- Si eliges *regresión* con una columna que tiene pocos valores distintos (por
  ejemplo 0/1), aparece un aviso: probablemente quieres *clasificación*.

#### Modo avanzado

Está apagado por defecto. Se organiza en bloques:

- **Presets:** guardan algoritmo, tarea, parámetros, opciones avanzadas y %
  de evaluación, pero no el dataset ni las columnas, para poder reutilizarlos
  con otros datos. Guardar con un nombre que ya existe lo sobrescribe.
- **Entrenamiento de este modelo:** solo las opciones que aplican al
  algoritmo y modo elegidos.
- **Datos y preprocesado (todos los modelos):** semilla, estratificar la
  separación, máximo de filas, puntos de la curva, estandarizar números,
  agrupar categorías raras y opciones del texto (vocabulario máximo,
  n-gramas, apariciones mínimas de una palabra).

#### Curva de aprendizaje

El entrenamiento corre **en segundo plano**: puedes ver el progreso y
cancelarlo. La curva es siempre **real**, pero mide cosas distintas según el
modelo, porque los modelos clásicos de scikit-learn no se entrenan por épocas:

| Modelo | Eje X de la curva | ¿Hay lote y épocas? |
|---|---|---|
| Logística / lineal en modo **«Por lotes y épocas (SGD)»** | épocas | **Sí:** tamaño de lote, épocas, tasa de aprendizaje, parada temprana |
| Logística / lineal en modo **«Clásico»** | filas usadas (de menos a todas) | No aplican |
| Random forest | número de árboles | No. Hay «árboles por paso» y «fracción de filas por árbol» |
| Árbol de decisión | filas usadas | No |

En modo SGD también se dibuja la **pérdida**. Si el entrenamiento se dispara
(tasa demasiado alta), se para y avisa.

#### 4. Aprendizaje del modelo

Tras entrenar, un análisis hecho con los datos reales (`core/insights.py`)
explica qué ha pasado:

- **Diagnóstico:** conclusiones en lenguaje claro, por ejemplo:
  - clases desequilibradas;
  - filas con las mismas entradas y distinta etiqueta;
  - columnas vacías, constantes o con pinta de identificador;
  - **posible fuga de datos**: una columna que por sí sola acierta casi todo;
  - **sobreajuste**: acierta mucho más con lo que ya ha visto que con datos
    nuevos;
  - si el modelo supera o no a uno que responde siempre lo mismo;
  - pocos datos.
- **Lo que ha visto:** filas usadas y descartadas, filas con entradas
  repetidas, reparto de clases y estadísticas del texto.
- **Cómo ha aprendido:** comparación con un modelo que responde siempre lo
  mismo, acierto con lo ya visto frente a datos nuevos, y la curva.
- **En qué se fija para decidir:**
  - cuánto depende de cada columna (*permutation importance*: cuánto empeora
    si esa columna se desordena al azar);
  - qué palabras, categorías o números empujan hacia cada clase en los modelos
    lineales, o qué usan más los árboles para separar los casos.
- **Dónde se equivoca:** acierto por clase (precisión y exhaustividad) y los
  ejemplos que falla **con más seguridad**. Si al leerlos el modelo parece
  tener razón, suele ser una etiqueta mal puesta en el dataset.

### Modelos

- Una lista **plegada por defecto**, con un buscador y botones para desplegar
  o plegar todos. Cada fila muestra el nombre, el algoritmo, el tipo de
  problema, el dataset y el objetivo, el F1 macro (o el R² en regresión) y el
  botón de borrar.
- Al desplegar un modelo ves sus métricas, su matriz de confusión y cuatro
  paneles que se pueden abrir a la vez:
  - **Probar:** escribes los valores y ves la predicción y las probabilidades.
  - **Aprendizaje del modelo:** el mismo análisis que en Entrenar.
  - **Nombres de las clases:** por ejemplo `1 = ataque`, `0 = normal`. Se usan
    en predicciones, probabilidades y matriz de confusión. Solo existen en
    modelos de clasificación.
  - **Parámetros:** el JSON a la izquierda y la explicación en palabras a la
    derecha. Los valores que no son los de por defecto llevan la etiqueta
    «cambiado».

### Comparar

- Hasta 6 modelos lado a lado. El mejor valor de cada métrica lleva un trofeo.
  En MAE y RMSE, menos es mejor.
- Un aviso indica si la comparación es **justa**: mismo dataset, mismo
  objetivo y mismas filas de evaluación.
- **Probar todos a la vez:** una sola entrada y la respuesta de cada modelo.
- La curva de aprendizaje de cada modelo.

---

## Cómo está construido

| Parte | Tecnología |
|---|---|
| Núcleo de ML | Python, scikit-learn, pandas, joblib |
| API | FastAPI + Uvicorn |
| Almacenamiento | SQLite (datasets, registro de modelos y presets) + archivos `.joblib` (modelos) |
| Interfaz | React 19 + TypeScript + Vite + Mantine (componentes) + Tabler Icons |
| Gráficas | SVG propio, sin librerías |
| Lanzador | `run.py`, solo con la biblioteca estándar de Python |

```
 Navegador (React + Mantine)
   │  fetch /api/...
   ▼
 Vite (desarrollo) ──proxy /api──► FastAPI  (backend/api/main.py: capa HTTP fina)
                                      │
                                      ▼
                                 backend/core/  ← toda la lógica, usable sin la web
                                      │
                                      ▼
                         data/centro.db  +  data/models/*.joblib
```

Hay tres ideas clave:

1. **El núcleo no depende de la web.** `backend/core` se puede usar desde un
   script o un notebook, y es lo que prueban las pruebas automáticas. La API
   solo traduce HTTP a llamadas del núcleo.
2. **Los modelos se describen a sí mismos.** Cada algoritmo declara sus
   parámetros (tipo, límites, textos ES/EN, grupo, cuándo se muestran) y la
   interfaz construye los formularios a partir de eso. Añadir un modelo no
   obliga a tocar el frontend.
3. **Preprocesado y modelo viajan juntos.** Se guarda un `Pipeline` completo,
   así que al predecir se aplica exactamente la misma transformación que al
   entrenar.

Al entrenar, el proceso es este:

```
cargar datos → separar entrenamiento / evaluación → ajustar el preprocesado
(solo con entrenamiento) → entrenar paso a paso (curva) → métricas
→ análisis «Aprendizaje del modelo» → guardar .joblib + registro en SQLite
```

---

## Estructura del proyecto

```
centro-de-mando/
├── run.py                    Lanzador: instala la 1.ª vez y arranca todo
├── README.md
├── examples/
│   └── opiniones_clientes.csv  Dataset de ejemplo (números, categorías y texto)
├── data/                     Tus datos y modelos (se crea solo; no va a git)
├── backend/
│   ├── requirements.txt
│   ├── pytest.ini
│   ├── api/
│   │   └── main.py           Endpoints HTTP (FastAPI)
│   ├── core/
│   │   ├── workspace.py      Carpeta de datos, SQLite y migraciones
│   │   ├── datasets.py       Importar, paginar, editar y perfilar columnas
│   │   ├── cleaning.py       Informe de calidad y limpieza
│   │   ├── preprocessing.py  Números, categorías y texto libre (TF-IDF)
│   │   ├── models/
│   │   │   ├── registry.py   Param, ModelSpec y el registro de modelos
│   │   │   └── builtin.py    Los 4 algoritmos incluidos
│   │   ├── curves.py         Entrenamiento paso a paso (filas, épocas, árboles)
│   │   ├── training.py       Entrenar, métricas, guardar, predecir, nombres de clases
│   │   ├── insights.py       Análisis «Aprendizaje del modelo»
│   │   ├── jobs.py           Entrenamientos en segundo plano
│   │   ├── presets.py        Configuraciones guardadas
│   │   └── errors.py         Errores con código traducible
│   └── tests/                Pruebas automáticas (pytest)
└── frontend/
    ├── package.json
    ├── vite.config.ts        Proxy /api → backend
    └── src/
        ├── main.tsx          Tema (oscuro por defecto) y proveedores
        ├── App.tsx           Barra superior, menú lateral y páginas
        ├── api.ts            Todas las llamadas al backend y sus tipos
        ├── i18n.tsx          Textos en español e inglés
        ├── pages/            Datos · Entrenar · Modelos · Comparar
        └── components/       Formularios, gráficas, análisis, limpieza...
```

---

## Añadir un modelo nuevo

Añade una clase en `backend/core/models/builtin.py` (o en un archivo nuevo que
se importe desde `core/models/__init__.py`):

```python
@register
class KNNSpec(ModelSpec):
    key = "knn"
    label = {"es": "K vecinos más cercanos", "en": "K nearest neighbors"}
    description = {"es": "Decide por mayoría entre los casos más parecidos.",
                   "en": "Decides by majority among the most similar cases."}
    tasks = ("classification", "regression")
    params = [
        Param("n_neighbors", "int", 5, min=1, max=500,
              label={"es": "Vecinos", "en": "Neighbors"},
              help={"es": "Cuántos casos parecidos se consultan.",
                    "en": "How many similar cases are consulted."}),
    ]

    def build(self, task, p, adv):
        from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
        cls = KNeighborsClassifier if task == "classification" else KNeighborsRegressor
        return cls(n_neighbors=p["n_neighbors"])
```

Con eso ya aparece en la interfaz, con su formulario. Opciones extra:

- `advanced_params`: parámetros que solo se ven en el modo avanzado. Con
  `group="..."` eliges el bloque y con `show_if={"param": valor}` cuándo se
  muestran.
- `choice_labels`: texto legible para cada opción de un parámetro `choice`.
- `fit(self, ctx, params, advanced)`: sobrescríbelo para tener una curva
  propia (ver `curves.py`). Si no lo haces, se usa la curva por cantidad de
  datos.

Para que salga en el análisis «En qué se fija», basta con que el estimador
tenga `coef_` (modelos lineales) o `feature_importances_` (árboles). La
importancia por columna funciona con cualquier modelo.

---

## Pruebas automáticas

```bash
python3 run.py test
```

Son 23 pruebas con **pytest** que usan el núcleo igual que la aplicación:
importar CSV, editar filas, entrenar cada algoritmo, curvas, predicción,
nombres de clases, presets, migración de bases de datos antiguas, trabajos en
segundo plano, análisis del modelo y limpieza. Tardan unos 5 segundos.
Ejecútalas después de cada cambio: si algo que funcionaba se rompe, lo sabes
al momento.

Para comprobar los tipos del frontend:

```bash
cd frontend && npm run typecheck
```

---

## API

Documentación interactiva en http://localhost:8000/docs. Los grupos
principales:

| Ruta | Qué hace |
|---|---|
| `GET/POST /api/datasets` | Listar / subir CSV |
| `GET /api/datasets/{id}/rows` · `POST/PUT/DELETE …/rows/{rowid}` | Ver y editar filas |
| `GET /api/datasets/{id}/profile` | Tipo deducido de cada columna |
| `GET /api/datasets/{id}/quality` · `POST …/clean` | Informe de calidad y limpieza |
| `GET /api/algorithms` · `GET /api/training/options` | Algoritmos y opciones avanzadas |
| `POST /api/jobs` · `GET /api/jobs/{id}` · `POST …/cancel` | Entrenar en segundo plano |
| `POST /api/models/train` | Entrenar y esperar (útil desde scripts) |
| `GET/DELETE /api/models/{id}` · `POST …/predict` · `PUT …/labels` | Modelos |
| `GET/POST/DELETE /api/presets` | Presets |

Los errores devuelven `{"code", "message", "params"}`. La interfaz traduce el
`code`.

---

## Límites conocidos

- Para entrenar, el dataset se carga **entero en memoria**. Va bien con
  cientos de miles de filas. Para más, usa «Máximo de filas» en el modo
  avanzado.
- Los **trabajos en segundo plano** viven en memoria: si reinicias el
  servidor, se pierde la lista de trabajos, pero no los modelos ya guardados.
  Se entrena uno a la vez.
- La **evaluación** usa una sola separación entre entrenamiento y evaluación,
  sin validación cruzada. Con pocos datos, las métricas pueden variar.
- Solo hay **4 algoritmos** y el texto se representa con TF-IDF, que no
  entiende sinónimos ni contexto.
- Está pensado para uso **local y de una sola persona**: no tiene usuarios ni
  autenticación.

---

## Hoja de ruta

Propuesta, por orden de utilidad:

1. **Umbral de decisión ajustable** con curvas ROC y precisión-exhaustividad.
   Sirve para elegir entre «que no se escape ningún ataque» y «pocas falsas
   alarmas».
2. **Validación cruzada y ajuste automático de parámetros** con Optuna (libre
   y gratuito), para tener métricas más fiables y que pruebe combinaciones
   por ti.
3. **Predicción por lotes:** subir un CSV y descargarlo con una columna de
   predicciones. También **exportar e importar** modelos.
4. **Más modelos:** HistGradientBoosting, Naive Bayes (muy bueno con texto),
   SVM, KNN y una red neuronal sencilla con épocas reales.
5. **Mejor representación del texto** con *sentence-transformers*, que es
   libre y se ejecuta en local.
6. **Datasets muy grandes** con DuckDB/Parquet y entrenamiento incremental
   sin cargar todo en memoria.
7. **Historial de experimentos:** qué se cambió entre una versión de un modelo
   y la siguiente.
