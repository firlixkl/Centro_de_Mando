// Cliente de la API. Todas las llamadas al backend pasan por aquí.

export type Lang = 'es' | 'en';
export type Task = 'classification' | 'regression';
export type Kind = 'numeric' | 'categorical' | 'text';
export type Localized = Record<Lang, string>;

export interface Dataset {
  id: number;
  name: string;
  n_rows: number;
  columns: string[];
  created_at: string;
}

export interface RowsPage {
  columns: string[];
  rows: Array<Record<string, unknown> & { _rowid: number }>;
  total: number;
  offset: number;
  limit: number;
}

export interface ColumnProfile {
  name: string;
  kind: Kind;
  n_unique: number;
  missing: number;
  examples: string[];
  suggested_task: Task;
}

export interface Param {
  name: string;
  type: 'int' | 'float' | 'bool' | 'choice';
  default: unknown;
  label: Localized;
  help: Partial<Localized>;
  min: number | null;
  max: number | null;
  choices: string[] | null;
  nullable: boolean;
  group: string;
  show_if: Record<string, unknown> | null;
  choice_labels: Record<string, Localized> | null;
}

export interface Algorithm {
  key: string;
  label: Localized;
  description: Localized;
  tasks: Task[];
  params: Param[];
  advanced_params: Param[];
}

export interface CurvePoint {
  x: number;
  train_score: number;
  val_score: number;
  train_loss?: number;
  val_loss?: number;
}

export interface History {
  x_axis: 'rows' | 'epochs' | 'trees';
  metric: 'accuracy' | 'r2';
  points: CurvePoint[];
  stopped_early?: number;
}

export interface Advanced {
  general?: Record<string, unknown>;
  model?: Record<string, unknown>;
}

export interface Job {
  id: string;
  state: 'queued' | 'running' | 'done' | 'failed' | 'cancelled';
  progress: number;
  points: CurvePoint[];
  x_axis: History['x_axis'] | null;
  model_id: number | null;
  error: { code: string; message: string } | null;
  algorithm: string;
  task: Task;
}

export interface PresetConfig {
  algorithm: string;
  task: Task;
  params: Record<string, unknown>;
  advanced: Advanced;
  test_size: number;
}

export interface Preset {
  id: number;
  name: string;
  config: PresetConfig;
}

export interface Metrics {
  accuracy?: number;
  f1_macro?: number;
  precision_macro?: number;
  recall_macro?: number;
  confusion_matrix?: { labels: string[]; matrix: number[][] };
  classes?: string[];
  r2?: number;
  mae?: number;
  rmse?: number;
  train_rows: number;
  test_rows: number;
  fit_seconds: number;
  test_size?: number;
}

export interface Feature {
  column: string;
  kind: 'numeric' | 'category' | 'word';
  value: string | null;
  weight: number;
}

export interface Finding {
  level: 'ok' | 'info' | 'warn' | 'bad';
  code: string;
  params: Record<string, string | number>;
}

export interface Insights {
  error?: string;
  data: {
    rows_loaded: number;
    rows_used: number;
    rows_dropped_target: number;
    n_features: number;
    missing: Record<string, number>;
    duplicate_rows: number;
    conflicting_rows?: number;
    classes?: { class: string; count: number; share: number }[];
    target?: { mean: number; std: number; min: number; max: number };
    text: { column: string; avg_words: number; empty_share: number }[];
  };
  baseline: { score: number; cls?: string; mean?: number; mae?: number };
  fit: { train: number; val: number; metric: 'accuracy' | 'r2' };
  columns: { column: string; importance: number; std: number }[];
  drivers: {
    kind: 'linear' | 'tree';
    groups: { class: string | null; other: string | null; positive: Feature[]; negative: Feature[] }[];
  } | null;
  classes: { class: string; precision: number; recall: number; support: number }[] | null;
  errors: {
    inputs: Record<string, unknown>;
    actual: string | number;
    predicted: string | number;
    confidence?: number | null;
    error?: number;
  }[];
  findings: Finding[];
}

export interface Model {
  id: number;
  name: string;
  algorithm: string;
  task: Task;
  dataset_id: number | null;
  dataset_name: string | null;
  target: string;
  features: Record<string, Kind>;
  params: Record<string, unknown>;
  metrics: Metrics;
  created_at: string;
  advanced: Advanced;
  history: History | null;
  label_names: Record<string, string>;
  insights: Insights | null;
}

export interface Prediction {
  prediction: string | number;
  label?: string | null;
  probabilities?: Record<string, number>;
}

export interface TrainBody {
  dataset_id: number;
  target: string;
  features: Record<string, Kind>;
  task: Task;
  algorithm: string;
  params: Record<string, unknown>;
  test_size: number;
  name?: string;
  advanced?: Advanced;
}

export interface QualityColumn {
  name: string;
  kind: Kind;
  missing: number;
  empty_strings: number;
  whitespace: number;
  n_unique: number;
  numeric: boolean;
  mostly_numeric?: boolean;
  non_numeric_examples?: string[];
}

export interface Quality {
  rows: number;
  exact_duplicates: number;
  empty_rows: number;
  columns: QualityColumn[];
  target: string | null;
  conflicting_rows?: number;
  conflicting_groups?: number;
  input_duplicates?: number;
  conflict_examples?: Record<string, unknown>[];
}

export type FillAction = 'keep' | 'drop_rows' | 'value' | 'mean' | 'median' | 'mode';

export interface CleanOps {
  trim_whitespace?: boolean;
  drop_empty_rows?: boolean;
  drop_exact_duplicates?: boolean;
  conflicts?: { target: string; action: 'drop_all' | 'keep_majority' } | null;
  columns?: Record<string, { drop?: boolean; cast?: 'keep' | 'number' | 'text'; fill?: FillAction; value?: string }>;
}

export interface CleanResult {
  rows_before: number;
  rows_after: number;
  columns_after: string[];
  steps: { code: string; params: Record<string, unknown> }[];
  preview: Record<string, unknown>[];
  dataset?: Dataset;
}

/** Error con el código estable que devuelve el backend (se traduce en la UI). */
export class ApiError extends Error {
  constructor(public code: string, message: string) {
    super(message);
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`/api${path}`, init);
  if (!res.ok) {
    let code = 'http_error';
    let message = `${res.status} ${res.statusText}`;
    try {
      const body = await res.json();
      code = body.code ?? code;
      message = body.message ?? JSON.stringify(body.detail ?? body);
    } catch {
      /* respuesta sin JSON */
    }
    throw new ApiError(code, message);
  }
  return res.json() as Promise<T>;
}

const json = (method: string, body: unknown): RequestInit => ({
  method,
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify(body),
});

export const api = {
  algorithms: () => request<Algorithm[]>('/algorithms'),

  datasets: () => request<Dataset[]>('/datasets'),
  uploadDataset: (file: File, name: string) => {
    const form = new FormData();
    form.append('file', file);
    form.append('name', name);
    return request<Dataset>('/datasets', { method: 'POST', body: form });
  },
  deleteDataset: (id: number) => request(`/datasets/${id}`, { method: 'DELETE' }),
  rows: (id: number, offset: number, limit: number) =>
    request<RowsPage>(`/datasets/${id}/rows?offset=${offset}&limit=${limit}`),
  profile: (id: number) =>
    request<{ columns: ColumnProfile[]; sample_rows: number }>(`/datasets/${id}/profile`),
  quality: (id: number, target?: string | null) =>
    request<Quality>(`/datasets/${id}/quality${target ? `?target=${encodeURIComponent(target)}` : ''}`),
  clean: (id: number, ops: CleanOps, dryRun: boolean, mode: 'new' | 'replace', name?: string) =>
    request<CleanResult>(`/datasets/${id}/clean`, json('POST', { ops, dry_run: dryRun, mode, name })),
  addRow: (id: number, values: Record<string, unknown>) =>
    request<{ rowid: number }>(`/datasets/${id}/rows`, json('POST', { values })),
  updateRow: (id: number, rowid: number, values: Record<string, unknown>) =>
    request(`/datasets/${id}/rows/${rowid}`, json('PUT', { values })),
  deleteRow: (id: number, rowid: number) =>
    request(`/datasets/${id}/rows/${rowid}`, { method: 'DELETE' }),

  models: () => request<Model[]>('/models'),
  model: (id: number) => request<Model>(`/models/${id}`),
  trainingOptions: () => request<Param[]>('/training/options'),
  startJob: (body: TrainBody) => request<Job>('/jobs', json('POST', body)),
  job: (id: string) => request<Job>(`/jobs/${id}`),
  cancelJob: (id: string) => request<Job>(`/jobs/${id}/cancel`, { method: 'POST' }),
  setLabels: (id: number, names: Record<string, string>) =>
    request<Model>(`/models/${id}/labels`, json('PUT', { names })),

  presets: () => request<Preset[]>('/presets'),
  savePreset: (name: string, config: PresetConfig) =>
    request<Preset>('/presets', json('POST', { name, config })),
  deletePreset: (id: number) => request(`/presets/${id}`, { method: 'DELETE' }),
  deleteModel: (id: number) => request(`/models/${id}`, { method: 'DELETE' }),
  predict: (id: number, rows: Record<string, unknown>[]) =>
    request<{ results: Prediction[] }>(`/models/${id}/predict`, json('POST', { rows })),
};
