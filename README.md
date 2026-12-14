# Centro de mando ML

Aplicación **local** para trabajar con modelos de machine learning sin escribir
código: subir datos, limpiarlos, entrenar modelos, entender cómo aprenden,
probarlos y compararlos.

Todo es **open source y gratuito**: no usa servicios externos ni APIs de pago, y
los datos no salen de tu ordenador.

> Estado: versión beta. Probado en Linux. Debería funcionar en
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
| **Modelos** | Lista compacta y plegable con buscador. Para cada modelo: métricas, **probarlo**, entender cómo aprendió, **ajustar el umbral de decisión**, **evaluarlo con otro dataset**, **reentrenarlo con un clic**, **poner nombre a las clases** (p. ej. 1 = ataque) y ver sus parámetros. |
| **Grupos** | Reunir los intentos de un mismo objetivo (p. ej. «detector v1»), ordenados por una métrica, con el historial de cómo vas mejorando. |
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
   3. Elige el algoritmo y sus parámetros. En **Cómo se mide** eliges la
      métrica principal, el examen fijo y la validación cruzada. Si quieres,
      apúntalo a un **grupo**. El **modo avanzado** es opcional.
   4. Pulsa **Entrenar** y mira el apartado **4. Aprendizaje del modelo**.
4. **Modelos.** Despliega un modelo para probarlo, ajustar su umbral,
   evaluarlo con otro dataset, ponerle nombre a las clases o ver sus
   parámetros. El botón ↻ lo reentrena con los mismos datos y parámetros.
5. **Grupos.** Crea un grupo con un objetivo y mira el ranking y el historial.
6. **Comparar.** Elige dos o más modelos y compáralos.

> Para que una comparación sea justa, deja marcado **Examen fijo** y usa el
> mismo dataset, objetivo y % de evaluación.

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
- **Grupo (opcional):** el modelo entrenado se añade solo a ese grupo.

#### Cómo se mide

Siempre visible en el paso 3, porque decide qué nota recibe el modelo:

- **Métrica principal.** F1 (macro) por defecto en clasificación y R² en
  regresión. También: exactitud, exactitud equilibrada, precisión y
  exhaustividad (macro), MAE y RMSE. Debajo se explica cada una en una frase.
  La principal va primero y marcada en Modelos, Grupos y Comparar.
- **Examen fijo para este dataset** (marcado por defecto). Cada fila del
  dataset cae siempre en el mismo lado (entrenamiento o examen) según su
  identificador, así que todos los modelos de ese dataset se miden con las
  mismas filas aunque cambies la semilla o el algoritmo. Si lo desmarcas, la
  separación es aleatoria como antes.
- **Validación cruzada.** Interruptor con 5 particiones por defecto (de 2 a
  20). Entrena el modelo varias veces con trozos distintos y da la media ±
  variación de cada métrica. Es más fiable, sobre todo con pocos datos, pero
  tarda unas tantas veces más. Va apagado por defecto y la app recuerda tu
  elección.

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
  problema, el dataset y el objetivo, su métrica principal y los botones de
  **reentrenar** (↻) y borrar.
- **Reentrenar** crea un modelo nuevo con los mismos datos, columnas,
  parámetros y forma de medir. Útil después de limpiar o añadir filas al
  dataset. El original se conserva.
- Al desplegar un modelo ves sus métricas, su matriz de confusión y cuatro
  paneles que se pueden abrir a la vez:
  - **Probar:** escribes los valores y ves la predicción y las probabilidades.
  - **Aprendizaje del modelo:** el mismo análisis que en Entrenar.
  - **Umbral de decisión** (solo clasificación de dos clases): eliges la
    clase a vigilar y mueves un deslizador de 0 a 1. Al instante, sin
    reentrenar, cambian la matriz de confusión, las métricas y una frase del
    tipo «detecta 192 de 194 «ataque», se escapan 2 y hay 5 falsas alarmas».
    Una gráfica muestra detectados y precisión para cada umbral. Al guardarlo,
    el umbral se usa al predecir y al evaluar. Los modelos entrenados antes de
    la beta necesitan reentrenarse para usarlo.
  - **Evaluar con otro dataset:** pasa el modelo por todas las filas de otro
    dataset que tenga las mismas columnas y compara la nota con la de su
    examen. Cada evaluación queda en su historial.
  - **Nombres de las clases:** por ejemplo `1 = ataque`, `0 = normal`. Se usan
    en predicciones, probabilidades y matriz de confusión. Solo existen en
    modelos de clasificación.
  - **Parámetros:** el JSON a la izquierda y la explicación en palabras a la
    derecha. Los valores que no son los de por defecto llevan la etiqueta
    «cambiado».

### Grupos

- Un grupo tiene **nombre**, **objetivo** (texto libre) y una **métrica para
  ordenar** (si no eliges, la principal del primer modelo).
- Los modelos se añaden solos al entrenar con el grupo elegido, o a mano
  desde la propia página. Quitar un modelo del grupo no lo borra.
- Muestra el mejor modelo, el número de entrenamientos, cuánto has mejorado
  del primero al mejor, una **gráfica de historial** (cada entrenamiento y el
  mejor hasta ese momento) y el **ranking** con la validación cruzada.
- Un botón lleva a Comparar con los 6 mejores del grupo.

### Comparar

- Hasta 6 modelos lado a lado. El mejor valor de cada métrica lleva un trofeo.
  En MAE y RMSE, menos es mejor.
- Un aviso indica si la comparación es **justa**: mismo dataset, mismo
  objetivo y mismo examen (fijo con el mismo %).
- La métrica principal va primero. Si los modelos tienen validación cruzada,
  aparece una fila con su media ± variación.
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
│   │   ├── training.py       Entrenar, guardar, predecir, umbral, evaluar, reentrenar
│   │   ├── evaluation.py     Métricas, examen fijo, validación cruzada y umbral
│   │   ├── groups.py         Grupos de modelos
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
        ├── jobs.ts           Seguir un entrenamiento en segundo plano
        ├── pages/            Datos · Entrenar · Modelos · Grupos · Comparar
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

Son 29 pruebas con **pytest** que usan el núcleo igual que la aplicación:
importar CSV, editar filas, entrenar cada algoritmo, curvas, predicción,
nombres de clases, presets, migración de bases de datos antiguas, trabajos en
segundo plano, análisis del modelo, limpieza, examen fijo, validación cruzada,
umbral, evaluar con otro dataset, reentrenar y grupos. Tardan unos 6 segundos.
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
| `GET/PUT /api/models/{id}/threshold` | Curva del umbral y guardar umbral |
| `GET/POST /api/models/{id}/evaluations` | Evaluar con otro dataset e historial |
| `POST /api/models/{id}/retrain` | Reentrenar (devuelve un trabajo) |
| `GET/POST /api/groups` · `PUT/DELETE …/{id}` · `POST …/{id}/models` · `DELETE …/{id}/models/{model_id}` | Grupos |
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
- El **examen fijo** depende del identificador de cada fila: si limpias el
  dataset creando uno nuevo, el examen del dataset nuevo es otro. Compara
  modelos del mismo dataset.
- El **umbral** solo existe en clasificación de dos clases. Las métricas de la
  cabecera siempre son con 0,5; el umbral guardado se aplica al predecir y al
  evaluar.
- La **validación cruzada** multiplica el tiempo de entrenamiento por el
  número de particiones.
- Solo hay **4 algoritmos** y el texto se representa con TF-IDF, que no
  entiende sinónimos ni contexto.
- Está pensado para uso **local y de una sola persona**: no tiene usuarios ni
  autenticación.

---

## Hoja de ruta

Propuesta, por orden de utilidad:

Hecho en la beta: umbral de decisión, validación cruzada, métrica principal,
examen fijo, grupos con historial, evaluar con otro dataset y reentrenar.

1. **Ajuste automático de parámetros** con Optuna (libre y gratuito), que
   pruebe combinaciones por ti y las guarde en un grupo.
2. **Predicción por lotes:** subir un CSV y descargarlo con una columna de
   predicciones. También **exportar e importar** modelos.
3. **Más modelos:** HistGradientBoosting, Naive Bayes (muy bueno con texto),
   SVM, KNN y una red neuronal sencilla con épocas reales.
4. **Mejor representación del texto** con *sentence-transformers*, que es
   libre y se ejecuta en local.
5. **Datasets muy grandes** con DuckDB/Parquet y entrenamiento incremental
   sin cargar todo en memoria.
6. **Diferencias entre versiones:** qué cambió (parámetros, columnas, datos)
   entre un modelo de un grupo y el siguiente.

## Proyectos y modelos de lenguaje

Centro de mando trabaja por **proyectos**: cada objetivo vive en `proyectos/<nombre>/`, aislado del resto
(su ficha `proyecto.json`, su `config/`, su banco de `pruebas/` y su `data/`, que no va a git).
El proyecto **General** es la carpeta `data/` de siempre, con todo lo creado antes.

```bash
python3 run.py nuevo "Goles Real Sociedad" --objetivo "Predecir goles a favor"   # ML clásico
python3 run.py nuevo "Agente de pentesting" --llm                                 # modelo de lenguaje
python3 run.py proyectos                                                          # lista
```

También hay un botón en la página **Proyectos**, y un selector arriba para cambiar de proyecto.
Las páginas de ML clásico (Datos, Entrenar, Modelos...) usan la base de datos del proyecto elegido
(la API la recibe en la cabecera `X-Project`).

Los proyectos de **modelo de lenguaje** usan [Ollama](https://ollama.com) (`ollama serve`) y tienen la página
**Inferencia**: conversación en directo, prompt completo, tokens por segundo, tiempo hasta el primer token,
VRAM de la gráfica y del modelo, configuración (modelo, prompt de sistema, temperatura, contexto, razonamiento)
y un **banco de preguntas** que guarda cada pasada en `data/banco/` para comparar versiones.

Código: `backend/core/projects.py` y `backend/core/llm/` (sin dependencias del ML clásico).

### Ver por dentro (opcional)

Página para abrir el modelo de lenguaje y ver qué pasa en cada capa: mapa de calor capa × token,
cómo se forma la respuesta (logit lens), neuronas con más tráfico, atención por capa y cabeza,
y un mapa 3D (PCA) de cómo agrupa el modelo las preguntas del banco. Usa PyTorch y los pesos de
Hugging Face (por defecto `Qwen/Qwen3-1.7B`), no Ollama:

```bash
python3 run.py setup-viz     # una vez: PyTorch 2.9.1 (CUDA 12.6, válido para el driver 550) y transformers
```

Al cargar el modelo, los de Ollama salen de la GPU para dejar sitio y se recargan solos al chatear.
Código: `backend/core/viz/` y `frontend/src/pages/InsidePage.tsx`.

### Conocimiento (RAG)

Cada proyecto de modelo de lenguaje tiene `conocimiento/` con documentos `.md`/`.txt`. En la pestaña
**Conocimiento (RAG)** se suben, se indexan (trozos de ~900 caracteres convertidos en vectores con
`qwen3-embedding:0.6b` de Ollama, guardados en `data/rag/`) y se prueba la búsqueda. Con «Usar RAG»
activo, cada pregunta lleva delante los fragmentos más parecidos (como notas de apoyo, con la instrucción de responder con sus palabras) y el chat enseña
cuáles ha usado; el banco de preguntas también los usa, para medir si mejora.
Código: `backend/core/llm/rag.py`.

### Plantillas de prompt de sistema

En **Inferencia → Configuración**, el desplegable «Plantilla de prompt de sistema» copia una plantilla al
prompt de sistema (luego se pulsa Guardar). Hay plantillas de serie (directo, copiloto breve para modelos
de ~1B, copiloto completo, sin inventar, conciso, solo comandos, alcance estricto para los abliterated,
profesor y con documentos para el RAG), cada una con para qué sirve y con qué modelos va mejor. Las tuyas
se guardan con «Guardar como plantilla» en `proyectos/<p>/config/prompts.json`.
Código: `backend/core/llm/prompts.py`.

### Ollama: encenderlo desde la web

Si Ollama está apagado, en **Inferencia** aparece el botón **Ollama apagado · Encender**. Hace lo mismo que
`run.py` al arrancar:

- Si Ollama está instalado como servicio del sistema (`ollama.service`, lo que crea el instalador oficial
  de Linux), lo arranca con `systemctl start ollama`. No lanza `ollama serve` a mano, porque correría con tu
  usuario y no vería los modelos, que están en `/usr/share/ollama`.
- Si no hay servicio, lanza `ollama serve` en segundo plano (registro en `data/ollama.log`).

Arrancar un servicio del sistema pide contraseña. Si tienes escritorio, sale la ventana de contraseña
(`pkexec`). Para que no la pida nunca, permite a tu usuario arrancar solo ese servicio con una regla de
polkit (cambia `TU_USUARIO`):

```bash
sudo tee /etc/polkit-1/rules.d/50-ollama.rules >/dev/null <<'RULE'
polkit.addRule(function (action, subject) {
  if (action.id == "org.freedesktop.systemd1.manage-units" &&
      action.lookup("unit") == "ollama.service" &&
      ["start", "restart"].indexOf(action.lookup("verb")) >= 0 &&
      subject.user == "TU_USUARIO") {
    return polkit.Result.YES;
  }
});
RULE
```

Si la web dice **«API sin respuesta»**, lo que está parado no es Ollama sino el propio centro de mando:
vuelve a arrancarlo con `python3 run.py`.
