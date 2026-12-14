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
  metric?: MetricKey;
  cv_folds?: number;
  fixed_test?: boolean;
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
  balanced_accuracy?: number;
  primary?: MetricKey;
  split?: 'fixed' | 'random';
  cv?: CvResult;
}

export type MetricKey =
  | 'f1_macro' | 'accuracy' | 'balanced_accuracy' | 'precision_macro' | 'recall_macro'
  | 'r2' | 'mae' | 'rmse';

export const CLASSIFICATION_METRICS: MetricKey[] = [
  'f1_macro', 'accuracy', 'balanced_accuracy', 'precision_macro', 'recall_macro',
];
export const REGRESSION_METRICS: MetricKey[] = ['r2', 'mae', 'rmse'];
export const LOWER_IS_BETTER: MetricKey[] = ['mae', 'rmse'];
export const defaultMetric = (task: Task): MetricKey => (task === 'classification' ? 'f1_macro' : 'r2');
export const isPercentMetric = (m: MetricKey) => !['r2', 'mae', 'rmse'].includes(m);

export interface CvResult {
  folds: number;
  metrics: Record<string, { mean: number; std: number; values: number[] }>;
}

export interface Threshold {
  positive: string;
  threshold: number;
}

export interface ThresholdPoint {
  t: number;
  tp: number;
  fp: number;
  fn: number;
  tn: number;
}

export interface ThresholdInfo {
  positive: string;
  negative: string;
  points: ThresholdPoint[];
  auc: number | null;
  current: Threshold | null;
}

export interface Evaluation {
  id: number;
  model_id: number;
  dataset_id: number;
  dataset_name: string;
  metrics: Metrics & { rows: number; dropped: number; threshold: number | null };
  created_at: string;
}

export interface Group {
  id: number;
  name: string;
  goal: string;
  metric: MetricKey | null;
  created_at: string;
  model_ids: number[];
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
  threshold: Threshold | null;
  request: Record<string, unknown> | null;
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
  metric?: MetricKey;
  cv_folds?: number;
  fixed_test?: boolean;
  group_id?: number | null;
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

/** Error con el código estable que devuelve el backend (se traduce en la UI).
 *  `status`, `method` y `path` dicen qué petición falló, para que el mensaje
 *  sirva para arreglarlo y no sea un simple «Not Found». */
export class ApiError extends Error {
  constructor(public code: string, message: string, public status = 0, public method = 'GET', public path = '') {
    super(message);
  }
}

/** Proyecto activo: cada petición lo envía en la cabecera X-Project, y el
 *  backend usa la base de datos y los modelos de ese proyecto. */
export const currentProject = () => localStorage.getItem('project') || 'general';

function withProject(init?: RequestInit): RequestInit {
  const headers = new Headers(init?.headers);
  headers.set('X-Project', currentProject());
  return { ...init, headers };
}

async function raiseFor(res: Response, method = 'GET'): Promise<void> {
  if (res.ok) return;
  const path = new URL(res.url, window.location.href).pathname;
  let code = '';
  let message = `${res.status} ${res.statusText}`;
  try {
    const body = await res.json();
    code = body.code ?? '';
    message = body.message ?? JSON.stringify(body.detail ?? body);
  } catch {
    /* respuesta sin JSON */
  }
  // Sin código propio, el error no viene de nuestra lógica sino del servidor:
  // ruta inexistente (otro programa en el puerto o backend antiguo) o backend caído.
  if (!code) code = res.status === 404 ? 'route_not_found' : res.status >= 500 ? 'backend_down' : 'http_error';
  throw new ApiError(code, message, res.status, method, path);
}

/** Fallo de red (el servidor ni contesta): también con la ruta. */
async function send(path: string, init?: RequestInit): Promise<Response> {
  const method = init?.method ?? 'GET';
  let res: Response;
  try {
    res = await fetch(`/api${path}`, init);
  } catch (e) {
    if ((e as Error).name === 'AbortError') throw e;
    throw new ApiError('backend_down', (e as Error).message, 0, method, `/api${path}`);
  }
  await raiseFor(res, method);
  return res;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await send(path, withProject(init));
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
  threshold: (id: number, positive?: string) =>
    request<ThresholdInfo>(`/models/${id}/threshold${positive ? `?positive=${encodeURIComponent(positive)}` : ''}`),
  setThreshold: (id: number, positive: string | null, threshold: number | null) =>
    request<Model>(`/models/${id}/threshold`, json('PUT', { positive, threshold })),
  evaluations: (id: number) => request<Evaluation[]>(`/models/${id}/evaluations`),
  evaluate: (id: number, datasetId: number) =>
    request<Evaluation>(`/models/${id}/evaluations`, json('POST', { dataset_id: datasetId })),
  retrain: (id: number) => request<Job>(`/models/${id}/retrain`, { method: 'POST' }),

  groups: () => request<Group[]>('/groups'),
  createGroup: (name: string, goal: string, metric: MetricKey | null) =>
    request<Group>('/groups', json('POST', { name, goal, metric })),
  updateGroup: (id: number, name: string, goal: string, metric: MetricKey | null) =>
    request<Group>(`/groups/${id}`, json('PUT', { name, goal, metric })),
  deleteGroup: (id: number) => request(`/groups/${id}`, { method: 'DELETE' }),
  addToGroup: (id: number, modelIds: number[]) =>
    request<Group>(`/groups/${id}/models`, json('POST', { model_ids: modelIds })),
  removeFromGroup: (id: number, modelId: number) =>
    request<Group>(`/groups/${id}/models/${modelId}`, { method: 'DELETE' }),
};

// ------------------------------------------------------------- proyectos y LLM

export type ProjectKind = 'classic' | 'llm';

export interface Project {
  slug: string;
  name: string;
  goal: string;
  kind: ProjectKind;
  general: boolean;
  created_at: string | null;
  path: string;
}

export interface GpuStatus {
  name: string;
  vram_used_mb: number | null;
  vram_total_mb: number | null;
  utilization: number | null;
  temperature: number | null;
}

export interface LoadedModel { name: string; size: number; size_vram: number; context_length: number | null }

export interface LlmStatus {
  ok: boolean;
  url: string;
  version?: string;
  error?: string;
  gpu: GpuStatus | null;
  loaded: LoadedModel[];
}

export interface LlmModel {
  name: string;
  size: number;
  parameter_size: string | null;
  quantization: string | null;
  family: string | null;
  capabilities: string[];
}

/** ¿Sirve para chatear? (los de embeddings solo convierten texto en vectores). Sin datos: se supone que sí. */
export const canChat = (m: LlmModel) => m.capabilities.length === 0 || m.capabilities.includes('completion');
/** ¿Es un modelo de embeddings (para el RAG)? */
export const canEmbed = (m: LlmModel) => m.capabilities.includes('embedding');

/** «hf.co/usuario/Modelo_GGUF:Q4_K_M» -> «Modelo_GGUF:Q4_K_M» (los de Hugging Face tienen nombres larguísimos). */
export const shortModel = (name: string) => (name.startsWith('hf.co/') ? name.split('/').slice(2).join('/') : name);

/** Plantilla de prompt de sistema (de serie o guardada en el proyecto). */
export interface SystemPrompt {
  id: string;
  name: string;
  description: string;
  best_for: string;
  text: string;
  builtin: boolean;
}

export interface LlmConfig {
  model: string;
  system: string;
  temperature: number;
  num_ctx: number;
  think: boolean;
  num_predict: number;
  repeat_penalty: number;
  rag_enabled: boolean;
  rag_top_k: number;
  rag_min_score: number;
  embed_model: string;
  rag_hybrid: boolean;
}

export interface RagFragment { doc: string; n: number; heading: string; text: string; score: number; keyword?: number }
export interface RagStatus {
  docs: { name: string; bytes: number; chunks: number; state: 'indexed' | 'stale' | 'new' }[];
  removed: string[];
  chunks: number;
  dimensions: number | null;
  embed_model: string | null;
  built_at: string | null;
  up_to_date: boolean;
}

export interface ChatMessage { role: 'user' | 'assistant'; content: string }

export interface ChatStats {
  output_tokens: number | null;
  tokens_per_second: number | null;
  prompt_tokens: number | null;
  prompt_tokens_per_second: number | null;
  load_ms: number | null;
  total_ms: number | null;
  first_token_ms: number | null;
  done_reason: string | null;
  gpu_before: GpuStatus | null;
  gpu_after: GpuStatus | null;
  loaded_models: LoadedModel[];
}

export type ChatEvent =
  | { type: 'prompt'; model: string; messages: { role: string; content: string }[]; options: Record<string, unknown>; think: boolean }
  | { type: 'thinking'; text: string }
  | { type: 'token'; text: string }
  | { type: 'stats'; stats: ChatStats }
  | { type: 'waiting'; seconds: number }
  | { type: 'rag'; fragments: RagFragment[]; ms: number }
  | { type: 'error'; code: string; message: string };

export interface BenchQuestion {
  id: string;
  question: string;
  category: string;
  expect: string[];
  command: string[];
  forbid: string[];
}
export interface BenchResult extends BenchQuestion {
  answer: string;
  score: number | null;
  missing: string[];
  parts?: { keywords?: number; command?: number };
  matched_command?: string | null;
  forbidden?: string[];
  done_reason?: string | null;
  rag?: { doc: string; n: number; score: number }[];
  tokens_per_second: number | null;
  output_tokens: number | null;
  total_ms: number | null;
}
export interface BenchRun {
  at: string;
  config: LlmConfig;
  questions: number;
  mean_score: number | null;
  mean_tokens_per_second: number | null;
  results: BenchResult[];
  by_category?: Record<string, number>;
  file?: string;
  set?: string;
}

export interface Health { ok: boolean; app?: string; version?: string }

export interface BenchStatus {
  state: 'idle' | 'running' | 'done' | 'failed' | 'cancelled';
  done?: number;
  total?: number;
  current?: string | null;
  result?: BenchRun | null;
  error?: { code: string; message: string } | null;
}

export const projectsApi = {
  health: () => request<Health>('/health'),
  list: () => request<Project[]>('/projects'),
  create: (name: string, goal: string, kind: ProjectKind) =>
    request<Project>('/projects', json('POST', { name, goal, kind })),
  status: () => request<LlmStatus>('/llm/status'),
  /** Enciende Ollama (servicio del sistema o `ollama serve`). */
  startOllama: () => request<{ started: boolean; method: string }>('/llm/start', { method: 'POST' }),
  models: () => request<LlmModel[]>('/llm/models'),
  config: (slug: string) => request<LlmConfig>(`/projects/${slug}/llm/config`),
  saveConfig: (slug: string, cfg: LlmConfig) =>
    request<LlmConfig>(`/projects/${slug}/llm/config`, json('PUT', cfg)),
  prompts: (slug: string) => request<SystemPrompt[]>(`/projects/${slug}/llm/prompts`),
  savePrompt: (slug: string, name: string, text: string, description = '') =>
    request<SystemPrompt>(`/projects/${slug}/llm/prompts`, json('POST', { name, text, description })),
  deletePrompt: (slug: string, id: string) =>
    request<{ ok: boolean }>(`/projects/${slug}/llm/prompts/${encodeURIComponent(id)}`, { method: 'DELETE' }),
  /** Cambia solo los campos enviados: así dos pestañas no se pisan con copias viejas. */
  patchConfig: (slug: string, patch: Partial<LlmConfig>) =>
    request<LlmConfig>(`/projects/${slug}/llm/config`, json('PATCH', patch)),
  bench: (slug: string, set = 'preguntas') => request<{ set: string; sets: string[]; questions: BenchQuestion[]; runs: BenchRun[] }>(
    `/projects/${slug}/llm/bench?set=${encodeURIComponent(set)}`),
  runBench: (slug: string, set = 'preguntas') =>
    request<BenchStatus>(`/projects/${slug}/llm/bench?set=${encodeURIComponent(set)}`, { method: 'POST' }),
  benchStatus: (slug: string) => request<BenchStatus>(`/projects/${slug}/llm/bench/status`),
  cancelBench: (slug: string) => request<BenchStatus>(`/projects/${slug}/llm/bench/cancel`, { method: 'POST' }),
};

/** Chat en directo: lee los eventos SSE del backend según llegan. */
export async function chatStream(
  slug: string, messages: ChatMessage[], onEvent: (ev: ChatEvent) => void, signal?: AbortSignal,
  model?: string,
): Promise<void> {
  const res = await send(`/projects/${slug}/llm/chat`, { ...json('POST', { messages, model }), signal });
  const reader = res.body!.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let cut;
    while ((cut = buffer.indexOf('\n\n')) >= 0) {
      const block = buffer.slice(0, cut);
      buffer = buffer.slice(cut + 2);
      for (const line of block.split('\n')) {
        if (line.startsWith('data: ')) onEvent(JSON.parse(line.slice(6)) as ChatEvent);
      }
    }
  }
}

// ------------------------------------------------------------ ver por dentro

export interface VizStatus {
  installed: boolean;
  reason: string | null;
  default_model: string;
  state: 'idle' | 'loading' | 'ready' | 'error';
  model: string | null;
  error?: string | null;
  load_seconds?: number | null;
  device?: string | null;
  layers?: number;
  hidden?: number;
  heads?: number;
  intermediate?: number;
  parameters?: number;
}

export interface VizToken { text: string; answer: boolean }
export interface VizNeuron {
  layer: number;
  neuron: number;
  relative: number;
  mean_abs: number;
  top_tokens: { text: string; value: number; answer: boolean }[];
}
export interface VizAnalysis {
  model: string;
  /** Fragmentos del RAG añadidos al prompt (si se pidió usar el RAG). */
  rag?: RagFragment[];
  prompt: string;
  answer: string;
  generate_ms: number;
  n_prompt: number;
  n_tokens: number;
  shown_from: number;
  tokens: VizToken[];
  layers: number;
  heads: number;
  layer_change: number[][];
  mlp_activity: number[][];
  top_neurons: VizNeuron[];
  logit_lens: { layer: number; top: { text: string; p: number }[] }[];
  head_entropy: number[][];
  attention: number[][];
  attention_layer: number;
}
export interface VizPoint { id: string; label: string; category: string; x: number; y: number; z: number }

export const vizApi = {
  status: () => request<VizStatus>('/viz/status'),
  load: (model: string) => request<VizStatus>('/viz/load', json('POST', { model })),
  unload: () => request<VizStatus>('/viz/unload', { method: 'POST' }),
  analyze: (slug: string, prompt: string, maxNewTokens: number, useSystem: boolean, useRag = false) =>
    request<VizAnalysis>(`/projects/${slug}/viz/analyze`,
      json('POST', { prompt, max_new_tokens: maxNewTokens, use_system: useSystem, use_rag: useRag })),
  attention: (layer: number, head: number | null) =>
    request<{ layer: number; head: number | null; matrix: number[][] }>(
      `/viz/attention?layer=${layer}${head == null ? '' : `&head=${head}`}`),
  projection: (slug: string, extra: string[]) =>
    request<{ layer: number; explained: number[]; points: VizPoint[] }>(
      `/projects/${slug}/viz/projection`, json('POST', { extra })),
};

export const ragApi = {
  status: (slug: string) => request<RagStatus>(`/projects/${slug}/rag`),
  upload: (slug: string, file: File) => {
    const form = new FormData();
    form.append('file', file);
    return request<{ name: string }>(`/projects/${slug}/rag/docs`, { method: 'POST', body: form });
  },
  remove: (slug: string, name: string) =>
    request(`/projects/${slug}/rag/docs/${encodeURIComponent(name)}`, { method: 'DELETE' }),
  index: (slug: string) => request<BenchStatus>(`/projects/${slug}/rag/index`, { method: 'POST' }),
  indexStatus: (slug: string) => request<BenchStatus>(`/projects/${slug}/rag/index/status`),
  search: (slug: string, query: string, k?: number) =>
    request<RagFragment[]>(`/projects/${slug}/rag/search`, json('POST', { query, k })),
};
