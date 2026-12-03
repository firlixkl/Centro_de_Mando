// Traducciones ES/EN. Para añadir un texto: una clave aquí en ambos idiomas
// y `t('clave')` en el componente. El idioma elegido se guarda en el navegador.
import { createContext, useContext, useState, type ReactNode } from 'react';
import { ApiError, type Lang, type Localized } from './api';

const es = {
  'app.title': 'Centro de mando',
  'nav.data': 'Datos',
  'nav.train': 'Entrenar',
  'nav.models': 'Modelos',
  'theme.toggle': 'Cambiar tema',

  'common.delete': 'Borrar',
  'common.cancel': 'Cancelar',
  'common.save': 'Guardar',
  'common.rows': 'filas',
  'common.columns': 'columnas',
  'common.empty': '(vacío)',
  'common.confirmDelete': '¿Seguro? Esta acción no se puede deshacer.',
  'common.error': 'Algo ha fallado',

  'data.upload': 'Subir CSV',
  'data.uploadHint': 'CSV o TSV con cabecera. El separador se detecta solo. Las columnas de texto libre también valen.',
  'data.file': 'Archivo',
  'data.name': 'Nombre (opcional)',
  'data.uploaded': 'Dataset importado',
  'data.none': 'Todavía no hay datasets. Sube un CSV para empezar.',
  'data.select': 'Dataset',
  'data.addRow': 'Añadir fila',
  'data.editRow': 'Editar fila',
  'data.deleteDataset': 'Borrar dataset',
  'data.page': 'Mostrando {from}–{to} de {total}',
  'data.saved': 'Fila guardada',
  'data.emptyHint': 'Deja un campo vacío para marcarlo como valor ausente.',

  'train.step1': '1. Datos',
  'train.step2': '2. Qué quieres predecir',
  'train.step3': '3. Modelo y parámetros',
  'train.target': 'Columna objetivo',
  'train.task': 'Tipo de problema',
  'train.classification': 'Clasificación',
  'train.regression': 'Regresión',
  'train.classificationHint': 'Predice una categoría (sí/no, spam/no spam...).',
  'train.regressionHint': 'Predice un número (precio, temperatura...).',
  'train.features': 'Columnas de entrada',
  'train.featuresHint': 'Marca las que usará el modelo y revisa su tipo.',
  'train.kind.numeric': 'Numérica',
  'train.kind.categorical': 'Categórica',
  'train.kind.text': 'Texto libre',
  'train.algorithm': 'Algoritmo',
  'train.testSize': 'Porcentaje reservado para evaluar',
  'train.modelName': 'Nombre del modelo (opcional)',
  'train.submit': 'Entrenar',
  'train.training': 'Entrenando...',
  'train.done': 'Modelo entrenado y guardado',
  'train.result': 'Resultado',
  'train.noDatasets': 'Primero sube un dataset en la sección Datos.',
  'train.unlimited': 'Sin límite',

  'train.advanced': 'Modo avanzado',
  'train.advancedHint': 'Parámetros internos del entrenamiento, curva de aprendizaje y presets.',
  'train.advModel': 'Entrenamiento de este modelo',
  'train.advGeneral': 'Datos y preprocesado (todos los modelos)',
  'train.progress': 'Progreso',
  'train.cancel': 'Cancelar',
  'train.cancelled': 'Entrenamiento cancelado',
  'train.queued': 'En cola...',
  'train.fewValuesRegression': 'Esta columna solo tiene {n} valores distintos: parece un problema de clasificación. Con regresión la predicción será un número intermedio (p. ej. 0,68) y no podrás poner nombre a las clases.',
  'train.curveLive': 'Curva de aprendizaje',

  'train.advModelHint': 'Cómo aprende el algoritmo elegido. Solo se muestran las opciones que aplican.',
  'train.advGeneralHint': 'Afecta a cualquier modelo: cómo se separan y transforman los datos.',
  'train.basicParams': 'Parámetros principales',
  'presets.hint': 'Guarda esta configuración (modelo, parámetros y opciones avanzadas) para reutilizarla con otros datos.',
  'presets.pick': 'Elige uno',
  'group.main': 'Principal',
  'group.mode': 'Modo de entrenamiento',
  'group.classic': 'Modo clásico',
  'group.sgd': 'Por lotes y épocas',
  'group.tree': 'Forma de los árboles',
  'group.curve': 'Curva de aprendizaje',
  'group.performance': 'Rendimiento',
  'group.data': 'Separación de datos',
  'group.columns': 'Columnas numéricas y categóricas',
  'group.text': 'Columnas de texto libre',

  'presets.title': 'Presets',
  'presets.load': 'Cargar preset',
  'presets.name': 'Nombre del preset',
  'presets.save': 'Guardar preset',
  'presets.saved': 'Preset guardado',
  'presets.loaded': 'Preset cargado',
  'presets.none': 'Sin presets guardados',

  'curve.train': 'Entrenamiento',
  'curve.val': 'Validación',
  'curve.loss': 'Pérdida',
  'curve.x.rows': 'Filas de entrenamiento',
  'curve.x.epochs': 'Época',
  'curve.x.trees': 'Árboles',
  'curve.hint.rows': 'Este modelo se entrena de una vez, sin épocas: la curva muestra cómo mejora al darle más datos. Si validación sigue subiendo al final, más datos ayudarían.',
  'curve.hint.epochs': 'Cada punto es una pasada completa por los datos. Si entrenamiento mejora pero validación empeora, está sobreajustando.',
  'curve.hint.trees': 'Cada punto añade más árboles al bosque. Cuando validación se aplana, más árboles ya no aportan.',
  'curve.stoppedEarly': 'Parada temprana en la época {epoch}.',

  'models.labels': 'Nombres de las clases',
  'models.labelsHint': 'Pon un nombre a cada valor que predice el modelo (p. ej. 1 = ataque, 0 = normal).',
  'models.saveLabels': 'Guardar nombres',
  'models.labelsSaved': 'Nombres guardados',
  'models.curve': 'Curva de aprendizaje',
  'models.noCurve': 'Este modelo se entrenó antes de existir la curva. Reentrénalo para verla.',
  'models.regressionNoLabels': 'Los nombres de clase solo existen en modelos de clasificación. Este es de regresión y predice un número: si tu objetivo son clases (0/1), reentrénalo como Clasificación.',

  'explain.code': 'Código (JSON)',
  'explain.plain': 'En palabras',
  'explain.summary': '{algo} de {task}: predice «{target}» a partir de {n} columnas: {cols}.',
  'explain.task.classification': 'clasificación',
  'explain.task.regression': 'regresión',
  'explain.unlimited': 'sin límite',
  'explain.yes': 'sí',
  'explain.no': 'no',
  'explain.changed': 'cambiado',
  'explain.oldModel': 'Modelo entrenado antes del modo avanzado: usó los valores por defecto.',

  'nav.compare': 'Comparar',
  'compare.pick': 'Modelos a comparar',
  'compare.pickHint': 'Elige dos o más. Para que la comparación sea justa, deberían usar el mismo dataset y objetivo.',
  'compare.empty': 'Necesitas al menos dos modelos entrenados para comparar.',
  'compare.metric': 'Métrica',
  'compare.best': 'Mejor',
  'compare.algorithm': 'Algoritmo',
  'compare.trainRows': 'Filas de entrenamiento',
  'compare.testRows': 'Filas de evaluación',
  'compare.time': 'Tiempo de entrenamiento',
  'compare.columns': 'Columnas de entrada',
  'compare.mixedTasks': 'Has mezclado modelos de clasificación y de regresión: sus métricas no se pueden comparar. Solo se muestran los datos generales.',
  'compare.differentData': 'Estos modelos no usan el mismo dataset u objetivo: compara con cuidado.',
  'compare.differentSplit': 'Se evaluaron con filas distintas (otra semilla, otro % de evaluación o máximo de filas). Las diferencias pequeñas pueden deberse a eso.',
  'compare.sameSplit': 'Mismos datos, objetivo y filas de evaluación: la comparación es justa.',
  'compare.lowerBetter': 'menos es mejor',
  'compare.tryAll': 'Probar todos a la vez',
  'compare.tryAllHint': 'Escribe una entrada y mira qué responde cada modelo.',
  'compare.curves': 'Curvas de aprendizaje',

  'metrics.accuracy': 'Exactitud',
  'metrics.f1_macro': 'F1 (macro)',
  'metrics.precision_macro': 'Precisión (macro)',
  'metrics.recall_macro': 'Exhaustividad (macro)',
  'metrics.r2': 'R²',
  'metrics.mae': 'Error absoluto medio',
  'metrics.rmse': 'RMSE',
  'metrics.confusion': 'Matriz de confusión (filas = real, columnas = predicho)',
  'metrics.split': '{train} filas de entrenamiento · {test} de evaluación · {secs} s',

  'models.none': 'Aún no hay modelos. Entrena uno en la sección Entrenar.',
  'models.test': 'Probar',
  'models.predict': 'Predecir',
  'models.prediction': 'Predicción',
  'models.dataset': 'Dataset',
  'models.target': 'Objetivo',
  'models.created': 'Creado',
  'models.params': 'Parámetros',
  'models.inputs': 'Escribe los valores de entrada',

  'errors.dataset_not_found': 'El dataset no existe.',
  'errors.model_not_found': 'El modelo no existe.',
  'errors.row_not_found': 'La fila no existe.',
  'errors.unknown_column': 'Columna desconocida.',
  'errors.invalid_csv': 'No se ha podido leer el archivo como CSV.',
  'errors.too_few_rows': 'Hay muy pocas filas con valor en la columna objetivo.',
  'errors.single_class': 'La columna objetivo necesita al menos dos clases distintas.',
  'errors.task_not_supported': 'Este algoritmo no sirve para este tipo de problema.',
  'errors.unknown_algorithm': 'Algoritmo desconocido.',
  'errors.invalid_param': 'Valor de parámetro no válido.',
  'errors.no_features': 'Elige al menos una columna de entrada.',
  'errors.target_in_features': 'El objetivo no puede ser también una entrada.',
  'errors.invalid_test_size': 'El porcentaje de evaluación debe estar entre 5 % y 50 %.',
  'errors.fit_failed': 'El entrenamiento ha fallado con estos parámetros.',
  'errors.diverged': 'El entrenamiento se ha disparado: baja la tasa de aprendizaje.',
  'errors.cancelled': 'Entrenamiento cancelado.',
  'errors.labels_need_classification': 'Solo los modelos de clasificación tienen clases.',
  'errors.unknown_class': 'Clase desconocida.',
  'errors.invalid_name': 'Falta el nombre.',
  'errors.job_not_found': 'El entrenamiento ya no existe (¿se reinició el servidor?).',
};

type Key = keyof typeof es;

const en: Record<Key, string> = {
  'app.title': 'Command center',
  'nav.data': 'Data',
  'nav.train': 'Train',
  'nav.models': 'Models',
  'theme.toggle': 'Toggle theme',

  'common.delete': 'Delete',
  'common.cancel': 'Cancel',
  'common.save': 'Save',
  'common.rows': 'rows',
  'common.columns': 'columns',
  'common.empty': '(empty)',
  'common.confirmDelete': 'Are you sure? This cannot be undone.',
  'common.error': 'Something went wrong',

  'data.upload': 'Upload CSV',
  'data.uploadHint': 'CSV or TSV with a header row. The separator is detected automatically. Free-text columns are fine.',
  'data.file': 'File',
  'data.name': 'Name (optional)',
  'data.uploaded': 'Dataset imported',
  'data.none': 'No datasets yet. Upload a CSV to get started.',
  'data.select': 'Dataset',
  'data.addRow': 'Add row',
  'data.editRow': 'Edit row',
  'data.deleteDataset': 'Delete dataset',
  'data.page': 'Showing {from}–{to} of {total}',
  'data.saved': 'Row saved',
  'data.emptyHint': 'Leave a field empty to mark it as missing.',

  'train.step1': '1. Data',
  'train.step2': '2. What to predict',
  'train.step3': '3. Model and parameters',
  'train.target': 'Target column',
  'train.task': 'Problem type',
  'train.classification': 'Classification',
  'train.regression': 'Regression',
  'train.classificationHint': 'Predicts a category (yes/no, spam/not spam...).',
  'train.regressionHint': 'Predicts a number (price, temperature...).',
  'train.features': 'Input columns',
  'train.featuresHint': 'Tick the ones the model will use and check their type.',
  'train.kind.numeric': 'Numeric',
  'train.kind.categorical': 'Categorical',
  'train.kind.text': 'Free text',
  'train.algorithm': 'Algorithm',
  'train.testSize': 'Share held out for evaluation',
  'train.modelName': 'Model name (optional)',
  'train.submit': 'Train',
  'train.training': 'Training...',
  'train.done': 'Model trained and saved',
  'train.result': 'Result',
  'train.noDatasets': 'Upload a dataset in the Data section first.',
  'train.unlimited': 'Unlimited',

  'train.advanced': 'Advanced mode',
  'train.advancedHint': 'Internal training parameters, learning curve and presets.',
  'train.advModel': 'Training of this model',
  'train.advGeneral': 'Data and preprocessing (all models)',
  'train.progress': 'Progress',
  'train.cancel': 'Cancel',
  'train.cancelled': 'Training cancelled',
  'train.queued': 'Queued...',
  'train.fewValuesRegression': 'This column only has {n} distinct values: it looks like a classification problem. With regression the prediction is an in-between number (e.g. 0.68) and you cannot name the classes.',
  'train.curveLive': 'Learning curve',

  'train.advModelHint': 'How the chosen algorithm learns. Only the options that apply are shown.',
  'train.advGeneralHint': 'Applies to any model: how data is split and transformed.',
  'train.basicParams': 'Main parameters',
  'presets.hint': 'Save this setup (model, parameters and advanced options) to reuse it with other data.',
  'presets.pick': 'Pick one',
  'group.main': 'Main',
  'group.mode': 'Training mode',
  'group.classic': 'Classic mode',
  'group.sgd': 'Mini-batches and epochs',
  'group.tree': 'Tree shape',
  'group.curve': 'Learning curve',
  'group.performance': 'Performance',
  'group.data': 'Data split',
  'group.columns': 'Numeric and categorical columns',
  'group.text': 'Free-text columns',

  'presets.title': 'Presets',
  'presets.load': 'Load preset',
  'presets.name': 'Preset name',
  'presets.save': 'Save preset',
  'presets.saved': 'Preset saved',
  'presets.loaded': 'Preset loaded',
  'presets.none': 'No saved presets',

  'curve.train': 'Training',
  'curve.val': 'Validation',
  'curve.loss': 'Loss',
  'curve.x.rows': 'Training rows',
  'curve.x.epochs': 'Epoch',
  'curve.x.trees': 'Trees',
  'curve.hint.rows': 'This model trains in one go, without epochs: the curve shows how it improves with more data. If validation is still rising at the end, more data would help.',
  'curve.hint.epochs': 'Each point is a full pass over the data. If training improves but validation gets worse, it is overfitting.',
  'curve.hint.trees': 'Each point adds more trees to the forest. Once validation flattens, more trees no longer help.',
  'curve.stoppedEarly': 'Stopped early at epoch {epoch}.',

  'models.labels': 'Class names',
  'models.labelsHint': 'Give each predicted value a name (e.g. 1 = attack, 0 = normal).',
  'models.saveLabels': 'Save names',
  'models.labelsSaved': 'Names saved',
  'models.curve': 'Learning curve',
  'models.noCurve': 'This model was trained before curves existed. Retrain it to see one.',
  'models.regressionNoLabels': 'Class names only exist for classification models. This one is regression and predicts a number: if your target is classes (0/1), retrain it as Classification.',

  'explain.code': 'Code (JSON)',
  'explain.plain': 'In plain words',
  'explain.summary': '{algo} for {task}: predicts “{target}” from {n} columns: {cols}.',
  'explain.task.classification': 'classification',
  'explain.task.regression': 'regression',
  'explain.unlimited': 'unlimited',
  'explain.yes': 'yes',
  'explain.no': 'no',
  'explain.changed': 'changed',
  'explain.oldModel': 'Trained before advanced mode existed: it used the defaults.',

  'nav.compare': 'Compare',
  'compare.pick': 'Models to compare',
  'compare.pickHint': 'Pick two or more. For a fair comparison they should share dataset and target.',
  'compare.empty': 'You need at least two trained models to compare.',
  'compare.metric': 'Metric',
  'compare.best': 'Best',
  'compare.algorithm': 'Algorithm',
  'compare.trainRows': 'Training rows',
  'compare.testRows': 'Evaluation rows',
  'compare.time': 'Training time',
  'compare.columns': 'Input columns',
  'compare.mixedTasks': 'You mixed classification and regression models: their metrics are not comparable. Only general data is shown.',
  'compare.differentData': 'These models do not use the same dataset or target: compare with care.',
  'compare.differentSplit': 'They were evaluated on different rows (another seed, evaluation share or row limit). Small differences may come from that.',
  'compare.sameSplit': 'Same data, target and evaluation rows: a fair comparison.',
  'compare.lowerBetter': 'lower is better',
  'compare.tryAll': 'Try them all at once',
  'compare.tryAllHint': 'Type one input and see what each model answers.',
  'compare.curves': 'Learning curves',

  'metrics.accuracy': 'Accuracy',
  'metrics.f1_macro': 'F1 (macro)',
  'metrics.precision_macro': 'Precision (macro)',
  'metrics.recall_macro': 'Recall (macro)',
  'metrics.r2': 'R²',
  'metrics.mae': 'Mean absolute error',
  'metrics.rmse': 'RMSE',
  'metrics.confusion': 'Confusion matrix (rows = actual, columns = predicted)',
  'metrics.split': '{train} training rows · {test} evaluation rows · {secs} s',

  'models.none': 'No models yet. Train one in the Train section.',
  'models.test': 'Test',
  'models.predict': 'Predict',
  'models.prediction': 'Prediction',
  'models.dataset': 'Dataset',
  'models.target': 'Target',
  'models.created': 'Created',
  'models.params': 'Parameters',
  'models.inputs': 'Enter the input values',

  'errors.dataset_not_found': 'The dataset does not exist.',
  'errors.model_not_found': 'The model does not exist.',
  'errors.row_not_found': 'The row does not exist.',
  'errors.unknown_column': 'Unknown column.',
  'errors.invalid_csv': 'The file could not be read as CSV.',
  'errors.too_few_rows': 'Too few rows have a value in the target column.',
  'errors.single_class': 'The target column needs at least two different classes.',
  'errors.task_not_supported': 'This algorithm does not support this problem type.',
  'errors.unknown_algorithm': 'Unknown algorithm.',
  'errors.invalid_param': 'Invalid parameter value.',
  'errors.no_features': 'Pick at least one input column.',
  'errors.target_in_features': 'The target cannot also be an input.',
  'errors.invalid_test_size': 'The evaluation share must be between 5% and 50%.',
  'errors.fit_failed': 'Training failed with these parameters.',
  'errors.diverged': 'Training blew up: lower the learning rate.',
  'errors.cancelled': 'Training cancelled.',
  'errors.labels_need_classification': 'Only classification models have classes.',
  'errors.unknown_class': 'Unknown class.',
  'errors.invalid_name': 'The name is missing.',
  'errors.job_not_found': 'The training job no longer exists (was the server restarted?).',
};

const DICTS: Record<Lang, Record<Key, string>> = { es, en };

interface I18n {
  lang: Lang;
  setLang: (l: Lang) => void;
  t: (key: Key, vars?: Record<string, string | number>) => string;
  /** Elige el idioma correcto de un texto que viene del backend ({es, en}). */
  loc: (text: Partial<Localized> | undefined) => string;
  /** Mensaje legible de un error, traducido si el backend dio un código conocido. */
  errorText: (err: unknown) => string;
}

const Ctx = createContext<I18n | null>(null);

export function I18nProvider({ children }: { children: ReactNode }) {
  const [lang, setLangState] = useState<Lang>(
    () => (localStorage.getItem('lang') as Lang) || 'es',
  );
  const setLang = (l: Lang) => {
    localStorage.setItem('lang', l);
    document.documentElement.lang = l;
    setLangState(l);
  };
  const t: I18n['t'] = (key, vars) => {
    let s = DICTS[lang][key] ?? key;
    for (const [k, v] of Object.entries(vars ?? {})) s = s.replace(`{${k}}`, String(v));
    return s;
  };
  const loc: I18n['loc'] = (text) => text?.[lang] ?? text?.en ?? text?.es ?? '';
  const errorText: I18n['errorText'] = (err) => {
    if (err instanceof ApiError) {
      const key = `errors.${err.code}` as Key;
      return key in DICTS[lang] ? `${DICTS[lang][key]} (${err.message})` : err.message;
    }
    return err instanceof Error ? err.message : String(err);
  };
  return <Ctx.Provider value={{ lang, setLang, t, loc, errorText }}>{children}</Ctx.Provider>;
}

export function useI18n(): I18n {
  const ctx = useContext(Ctx);
  if (!ctx) throw new Error('useI18n outside I18nProvider');
  return ctx;
}

export type { Key as I18nKey };
