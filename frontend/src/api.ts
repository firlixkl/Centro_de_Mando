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
}

export interface Algorithm {
  key: string;
  label: Localized;
  description: Localized;
  tasks: Task[];
  params: Param[];
}

export interface Metrics {
  accuracy?: number;
  f1_macro?: number;
  precision_macro?: number;
  recall_macro?: number;
  confusion_matrix?: { labels: string[]; matrix: number[][] };
  r2?: number;
  mae?: number;
  rmse?: number;
  train_rows: number;
  test_rows: number;
  fit_seconds: number;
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
}

export interface Prediction {
  prediction: string | number;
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
  addRow: (id: number, values: Record<string, unknown>) =>
    request<{ rowid: number }>(`/datasets/${id}/rows`, json('POST', { values })),
  updateRow: (id: number, rowid: number, values: Record<string, unknown>) =>
    request(`/datasets/${id}/rows/${rowid}`, json('PUT', { values })),
  deleteRow: (id: number, rowid: number) =>
    request(`/datasets/${id}/rows/${rowid}`, { method: 'DELETE' }),

  models: () => request<Model[]>('/models'),
  train: (body: TrainBody) => request<Model>('/models/train', json('POST', body)),
  deleteModel: (id: number) => request(`/models/${id}`, { method: 'DELETE' }),
  predict: (id: number, rows: Record<string, unknown>[]) =>
    request<{ results: Prediction[] }>(`/models/${id}/predict`, json('POST', { rows })),
};
