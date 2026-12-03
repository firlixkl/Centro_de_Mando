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
                   └─ training.py      entrenar, métricas, guardar, predecir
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

    def build(self, task, p):
        from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
        cls = KNeighborsClassifier if task == "classification" else KNeighborsRegressor
        return cls(n_neighbors=p["n_neighbors"])
```

La interfaz lo muestra sola, con su formulario de parámetros.

## Pruebas automáticas

Son pequeños scripts en `backend/tests/` que usan el núcleo como lo haría la
app (importar un CSV, entrenar cada algoritmo, predecir, borrar) y comprueban
que el resultado es el esperado. Tardan unos 2 segundos. Sirven para que, al
añadir algo nuevo, sepas al momento si has roto lo que ya funcionaba.

## Límites conocidos (para fases siguientes)

- El entrenamiento carga el dataset en memoria y bloquea la petición hasta
  terminar: bien para cientos de miles de filas; para más haría falta
  entrenar en segundo plano o por muestreo.
- Sin validación cruzada ni búsqueda de hiperparámetros todavía.
