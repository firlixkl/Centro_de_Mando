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
