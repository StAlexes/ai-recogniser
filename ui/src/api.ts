/**
 * Typed client for the local AI Recogniser core.
 *
 * The UI is served by the core itself, so the default base URL is same-origin.
 * VITE_API_BASE exists for development against a separately started core.
 * The session token arrives in the URL fragment and is kept in sessionStorage
 * for the lifetime of the window.
 */

export type ThemeMode = 'system' | 'light' | 'dark';

export interface Settings {
  schema_version: number;
  theme: ThemeMode;
  notifications: boolean;
  close_to_tray: boolean;
  context_menu_enabled: boolean;
  keep_extracted_audio: boolean;
  asr_model: string;
  /** Язык для GigaAM Multilingual v2: auto | ru | ru-en | … (у остальных моделей не используется). */
  asr_language: string;
  llm_model: string;
  /** Последняя модель на каждого провайдера саммари (возвращает при переключении). */
  llm_model_by_provider?: Record<string, string>;
  cpu_threads: number;
  external_llm_base_url: string;
  external_llm_api_key: string;
  external_llm_extra_body: string;
  external_llm_timeout_s: number;
  llm_provider: string;
  llm_server_path: string;
  llm_ctx_size: number;
  llm_threads: number;
  /** Устройство вычислений llama-server: cpu | vulkan. */
  llm_device: string;
  /** Конкретный Vulkan-адаптер ("" = авто). */
  llm_gpu_device: string;
  /** Слои GGUF на GPU (0–99, 99 = все). */
  llm_gpu_layers: number;
  summarize_enabled: boolean;
  summary_prompt: string;
  /** Какой словарь терминов подсказывать саммари: all | none | set:<id>. */
  summary_glossary: string;
  vad_enabled: boolean;
  /** Модель VAD: gigaam-vad (по умолчанию) или silero. */
  vad_model: string;
  vad_max_segment_s: number;
  diarize_enabled: boolean;
  diarize_model: string;
  diarize_model_path: string;
  diarize_profile: string;
  recognize_immediately: boolean;
  max_concurrent_jobs: number;
}

export type JobStatus = 'queued' | 'running' | 'done' | 'error' | 'cancelled';

export type StageKey = 'recognition' | 'diarization' | 'summary';
export type StageStatus = 'pending' | 'running' | 'done' | 'error' | 'skipped';

export interface JobStage {
  status: StageStatus;
  phase: string;
  progress: number;
  elapsed_s: number | null;
  /** ISO-время старта этапа (null, если этап не выполняется). */
  started_at: string | null;
  /** Отчёт о применённом словаре терминов (только у этапа summary). */
  glossary?: GlossaryReport | null;
}

export type JobStages = Record<StageKey, JobStage>;

export interface JobSummary {
  id: string;
  filename: string;
  status: JobStatus;
  progress: number;
  phase: string;
  created_at: string;
  started_at: string | null;
  finished_at: string | null;
  model: string;
  duration_s: number | null;
  elapsed_s: number | null;
  /** Сумма длительностей завершённых этапов (распознавание+диаризация+саммари). */
  total_elapsed_s: number | null;
  rtf: number | null;
  segment_count: number;
  size_bytes: number;
  audio_format: string;
  error: string | null;
  paused?: boolean;
  /** Автоконвейер (диаризация/саммаризация) ещё продолжается. */
  pipeline_active?: boolean;
  stages: JobStages;
  /** Переопределение группы гиперпараметров диаризации ("" = глобальный). */
  diarize_profile?: string;
  /** Переопределение словаря терминов саммари ("" = глобальный). */
  summary_glossary?: string;
}

export interface JobSegment {
  start_s: number;
  end_s: number;
  text: string;
  speaker: string | null;
}

export interface JobDetail extends JobSummary {
  text: string;
  text_plain: string | null;
  text_speakers: string | null;
  summary_text: string | null;
  result_file: string | null;
  result_url: string | null;
  segments: JobSegment[];
  summary: Record<string, any> | null;
  /** Полный путь исходного файла вне папки задачи ("" = неизвестен). */
  original_path?: string;
}

export interface JobsResponse {
  items: JobSummary[];
  total: number;
}

/** Термин словаря: каноническое написание + варианты распознавания. */
export interface GlossaryEntry {
  id: string;
  term: string;
  variants: string[];
  note: string;
  created_at: string;
  updated_at: string;
}

/** Комплект терминов под узкую тему (список id записей). */
export interface GlossarySet {
  id: string;
  name: string;
  entry_ids: string[];
  created_at: string;
  updated_at: string;
}

/** Отчёт о словаре, применённом в саммари (метка этапа в UI). */
export interface GlossaryReport {
  source: string;
  label: string | null;
  total?: number;
  /** Сколько терминов реально ушло в промпты (худший вызов). */
  passed?: number;
  partial?: boolean;
  mode?: string;
  error?: string;
}

/** Итог импорта терминов из Excel. */
export interface GlossaryImportReport {
  added: number;
  updated: number;
  skipped: number;
  errors: Array<{ row: number; error: string }>;
}

export interface HealthResponse {
  status: string;
  version: string;
  pid: number;
  port: number;
  uptime_s: number;
  platform: string;
  python: string;
  portable: boolean;
  data_dir: string;
  ui_built: boolean;
}

export interface HealthzResponse {
  status: string;
}

export interface ModelsResponse {
  items: ModelItem[];
  installed: string[];
}

/** The core rejected the session token. */
export class AuthError extends Error {
  constructor() {
    super('Нет доступа к приложению');
    this.name = 'AuthError';
  }
}

/** A transport or protocol error returned by the core. */
export class ApiError extends Error {
  readonly status: number;

  constructor(status: number, message: string) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
  }
}

const TOKEN_STORAGE_KEY = 'airec.token';

function resolveBaseUrl(): string {
  const configured = import.meta.env.VITE_API_BASE;
  if (typeof configured !== 'string') {
    return '';
  }
  return configured.trim().replace(/\/+$/, '');
}

function takeTokenFromHash(): string | null {
  const hash = window.location.hash;
  if (hash.length < 2) {
    return null;
  }

  const params = new URLSearchParams(hash.slice(1));
  const candidate = params.get('token');
  const token = candidate?.trim() ?? '';
  if (token === '') {
    return null;
  }

  // Never leave the token in the address bar or in the WebView history.
  window.history.replaceState(
    null,
    '',
    `${window.location.pathname}${window.location.search}`,
  );
  return token;
}

function readStoredToken(): string | null {
  try {
    return window.sessionStorage.getItem(TOKEN_STORAGE_KEY);
  } catch {
    return null;
  }
}

function storeToken(token: string): void {
  try {
    window.sessionStorage.setItem(TOKEN_STORAGE_KEY, token);
  } catch {
    // Private mode or a locked-down WebView: requests still work without storage.
  }
}

const bootToken = takeTokenFromHash();
if (bootToken !== null) {
  storeToken(bootToken);
}
const token = bootToken ?? readStoredToken();

export { token };

const API_BASE = resolveBaseUrl();
const DEFAULT_TIMEOUT_MS = 15_000;

interface RequestOptions {
  method?: 'GET' | 'PUT' | 'POST' | 'DELETE';
  body?: unknown;
  timeoutMs?: number;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null;
}

async function readErrorDetail(response: Response): Promise<string | null> {
  const contentType = response.headers.get('content-type') ?? '';
  if (!contentType.includes('application/json')) {
    return null;
  }
  try {
    const payload: unknown = await response.json();
    if (isRecord(payload) && typeof payload.detail === 'string') {
      const detail = payload.detail.trim();
      return detail === '' ? null : detail;
    }
  } catch {
    // A malformed error body is not more useful than the HTTP status.
  }
  return null;
}

async function request<T>(path: string, options: RequestOptions = {}): Promise<T> {
  const timeoutMs = options.timeoutMs ?? DEFAULT_TIMEOUT_MS;
  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), timeoutMs);

  const headers = new Headers();
  headers.set('Accept', 'application/json');
  if (token !== null) {
    headers.set('Authorization', `Bearer ${token}`);
  }

  let body: string | undefined;
  if (options.body !== undefined) {
    headers.set('Content-Type', 'application/json');
    body = JSON.stringify(options.body);
  }

  let response: Response;
  try {
    response = await fetch(`${API_BASE}${path}`, {
      method: options.method ?? 'GET',
      headers,
      body,
      credentials: 'same-origin',
      cache: 'no-store',
      signal: controller.signal,
    });
  } catch {
    if (controller.signal.aborted) {
      throw new ApiError(
        0,
        `Приложение не ответило за ${Math.round(timeoutMs / 1000)} с.`,
      );
    }
    throw new ApiError(0, 'Не удалось связаться с приложением. Проверьте, что оно запущено.');
  } finally {
    window.clearTimeout(timer);
  }

  if (response.status === 401) {
    throw new AuthError();
  }

  if (!response.ok) {
    const detail = await readErrorDetail(response);
    throw new ApiError(
      response.status,
      detail ?? `Приложение вернуло ошибку (код ${response.status}).`,
    );
  }

  if (response.status === 204) {
    return undefined as T;
  }

  const text = await response.text();
  if (text === '') {
    return undefined as T;
  }

  try {
    return JSON.parse(text) as T;
  } catch {
    throw new ApiError(response.status, 'Приложение вернуло некорректный ответ.');
  }
}

/** Public liveness probe, used for the status indicator. */
export function getHealthz(): Promise<HealthzResponse> {
  return request<HealthzResponse>('/healthz', { timeoutMs: 4_000 });
}

export function getHealth(): Promise<HealthResponse> {
  return request<HealthResponse>('/api/v1/health');
}

export function getSettings(): Promise<Settings> {
  return request<Settings>('/api/v1/settings');
}

export function putSettings(settings: Settings): Promise<Settings> {
  return request<Settings>('/api/v1/settings', {
    method: 'PUT',
    body: settings,
  });
}

export function getModels(): Promise<ModelsResponse> {
  return request<ModelsResponse>('/api/v1/models');
}

export interface LlmDevice {
  /** Идентификатор для llama-server --device (например Vulkan0). */
  id: string;
  name: string;
  memory: string;
}

export function getLlmDevices(): Promise<{ devices: LlmDevice[] }> {
  return request<{ devices: LlmDevice[] }>('/api/v1/llm/devices', {
    timeoutMs: 20_000,
  });
}

export interface ExternalLlmCheck {
  ok: boolean;
  base_url?: string;
  /** id моделей с сервера (/v1/models) — при успешной проверке. */
  models?: string[];
  error?: string;
}

export function checkExternalLlm(): Promise<ExternalLlmCheck> {
  return request<ExternalLlmCheck>('/api/v1/llm/external-models', {
    timeoutMs: 30_000,
  });
}

export interface DiarizationProfileGroup {
  id: string;
  label: string;
  [key: string]: unknown;
}

export interface DiarizationProfilesResponse {
  pyannote: DiarizationProfileGroup[];
  wespeaker: DiarizationProfileGroup[];
  vad: Record<string, unknown>;
  gigaam: Record<string, unknown>;
}

/** Свежее чтение групп гиперпараметров диаризации (YAML-файл в данных). */
export function getDiarizationProfiles(): Promise<DiarizationProfilesResponse> {
  return request<DiarizationProfilesResponse>('/api/v1/diarization-profiles');
}

/** Сохранить переопределение группы диаризации на задании ("" = глобальный). */
export function setJobDiarizeProfile(
  jobId: string,
  diarizeProfile: string,
): Promise<JobDetail> {
  return request<JobDetail>(
    `/api/v1/jobs/${encodeURIComponent(jobId)}/diarize-profile`,
    { method: 'PUT', body: { diarize_profile: diarizeProfile }, timeoutMs: 15_000 },
  );
}

// --------------------------------------------------------------------------- //
// Словарь терминов саммари (локальная замена базы знаний)
// --------------------------------------------------------------------------- //

export function getGlossaryEntries(): Promise<{ items: GlossaryEntry[] }> {
  return request<{ items: GlossaryEntry[] }>('/api/v1/glossary/entries');
}

export function createGlossaryEntry(
  entry: Pick<GlossaryEntry, 'term' | 'variants' | 'note'>,
): Promise<GlossaryEntry> {
  return request<GlossaryEntry>('/api/v1/glossary/entries', {
    method: 'POST',
    body: entry,
  });
}

export function updateGlossaryEntry(
  id: string,
  entry: Pick<GlossaryEntry, 'term' | 'variants' | 'note'>,
): Promise<GlossaryEntry> {
  return request<GlossaryEntry>(
    `/api/v1/glossary/entries/${encodeURIComponent(id)}`,
    { method: 'PUT', body: entry },
  );
}

export function deleteGlossaryEntry(id: string): Promise<{ id: string }> {
  return request<{ id: string }>(
    `/api/v1/glossary/entries/${encodeURIComponent(id)}`,
    { method: 'DELETE' },
  );
}

/** Импорт терминов из Excel (.xlsx): multipart, как у загрузки задач. */
export async function importGlossaryFile(
  file: File,
): Promise<GlossaryImportReport> {
  const form = new FormData();
  form.append('file', file);
  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), 30_000);
  try {
    const response = await fetch(`${API_BASE}/api/v1/glossary/import`, {
      method: 'POST',
      headers: token !== null ? { Authorization: `Bearer ${token}` } : {},
      credentials: 'same-origin',
      body: form,
      signal: controller.signal,
    });
    if (response.status === 401) {
      throw new AuthError();
    }
    if (!response.ok) {
      const detail = await readErrorDetail(response);
      throw new ApiError(
        response.status,
        detail ?? `Импорт не удался (код ${response.status}).`,
      );
    }
    return (await response.json()) as GlossaryImportReport;
  } finally {
    window.clearTimeout(timer);
  }
}

export function getGlossarySets(): Promise<{ items: GlossarySet[] }> {
  return request<{ items: GlossarySet[] }>('/api/v1/glossary/sets');
}

export function createGlossarySet(
  set: Pick<GlossarySet, 'name' | 'entry_ids'>,
): Promise<GlossarySet> {
  return request<GlossarySet>('/api/v1/glossary/sets', {
    method: 'POST',
    body: set,
  });
}

export function updateGlossarySet(
  id: string,
  set: Pick<GlossarySet, 'name' | 'entry_ids'>,
): Promise<GlossarySet> {
  return request<GlossarySet>(`/api/v1/glossary/sets/${encodeURIComponent(id)}`, {
    method: 'PUT',
    body: set,
  });
}

export function deleteGlossarySet(id: string): Promise<{ id: string }> {
  return request<{ id: string }>(`/api/v1/glossary/sets/${encodeURIComponent(id)}`, {
    method: 'DELETE',
  });
}

/** Сохранить переопределение словаря саммари на задании ("" = глобальный). */
export function setJobSummaryGlossary(
  jobId: string,
  summaryGlossary: string,
): Promise<JobDetail> {
  return request<JobDetail>(
    `/api/v1/jobs/${encodeURIComponent(jobId)}/summary-glossary`,
    { method: 'PUT', body: { summary_glossary: summaryGlossary }, timeoutMs: 15_000 },
  );
}

export function getJobs(): Promise<JobsResponse> {
  return request<JobsResponse>('/api/v1/jobs', { timeoutMs: 10_000 });
}

export function getJob(jobId: string): Promise<JobDetail> {
  return request<JobDetail>(`/api/v1/jobs/${encodeURIComponent(jobId)}`, {
    timeoutMs: 15_000,
  });
}

export function cancelJob(jobId: string): Promise<JobDetail> {
  return request<JobDetail>(
    `/api/v1/jobs/${encodeURIComponent(jobId)}/cancel`,
    { method: 'POST', timeoutMs: 15_000 },
  );
}

export function retryJob(jobId: string): Promise<JobDetail> {
  return request<JobDetail>(
    `/api/v1/jobs/${encodeURIComponent(jobId)}/retry`,
    { method: 'POST', timeoutMs: 15_000 },
  );
}

export function startJob(jobId: string): Promise<JobDetail> {
  return request<JobDetail>(
    `/api/v1/jobs/${encodeURIComponent(jobId)}/start`,
    { method: 'POST', timeoutMs: 15_000 },
  );
}

/** Режим распознавания в реальном времени (микрофон, одна активная сессия). */
export type LiveStatus = 'idle' | 'recording' | 'paused';

export interface LiveState {
  status: LiveStatus;
  started_at: string | null;
  /** Длительность захваченного аудио (паузы не считаются). */
  elapsed_s: number | null;
  /** Время вычислений (VAD + распознавание) — для честного RTF задачи. */
  compute_seconds: number | null;
  /** Индикатор входа 0..1 (RMS с затуханием, обновляется ядром). */
  level: number;
  /** Программное усиление микрофона 0..2 (1 = 100%). */
  gain: number;
  text: string;
  segment_count: number;
  model: string | null;
  /** Фактическая модель VAD (может отличаться при автоподмене). */
  vad_model: string | null;
  error: string | null;
  /** Задача, созданная последней остановкой сессии. */
  last_job_id: string | null;
}

export function getLiveState(): Promise<LiveState> {
  return request<LiveState>('/api/v1/live/current', { timeoutMs: 10_000 });
}

export function startLive(): Promise<LiveState> {
  return request<LiveState>('/api/v1/live/start', { method: 'POST', timeoutMs: 60_000 });
}

export function pauseLive(): Promise<LiveState> {
  return request<LiveState>('/api/v1/live/pause', { method: 'POST' });
}

export function resumeLive(): Promise<LiveState> {
  return request<LiveState>('/api/v1/live/resume', { method: 'POST' });
}

export function stopLive(): Promise<LiveState & { job_id: string | null }> {
  return request<LiveState & { job_id: string | null }>('/api/v1/live/stop', {
    method: 'POST',
    // Остановка ждёт финализации: закрытие последнего отрезка VAD и его
    // распознавание (первый запуск может грузить модель).
    timeoutMs: 200_000,
  });
}

export function discardLive(): Promise<LiveState> {
  return request<LiveState>('/api/v1/live/discard', { method: 'POST' });
}

export function setLiveGain(gain: number): Promise<LiveState> {
  return request<LiveState>('/api/v1/live/gain', {
    method: 'POST',
    body: { gain },
  });
}

export type StageAction = 'start' | 'stop' | 'restart';

export function stageAction(
  jobId: string,
  stage: StageKey,
  action: StageAction,
  options?: { diarizeProfile?: string | null; summaryGlossary?: string | null },
): Promise<JobDetail> {
  const body =
    options && (options.diarizeProfile !== undefined || options.summaryGlossary !== undefined)
      ? {
          ...(options.diarizeProfile !== undefined
            ? { diarize_profile: options.diarizeProfile }
            : {}),
          ...(options.summaryGlossary !== undefined
            ? { summary_glossary: options.summaryGlossary }
            : {}),
        }
      : undefined;
  return request<JobDetail>(
    `/api/v1/jobs/${encodeURIComponent(jobId)}/stages/${stage}/${action}`,
    { method: 'POST', body, timeoutMs: 15_000 },
  );
}

// --------------------------------------------------------------------------- //
// Режим проверки спикеров (диагностика диаризации)
// --------------------------------------------------------------------------- //

/** One user correction: fragment *index* gets the right speaker label. */
export interface ReviewCorrection {
  index: number;
  correct: string;
  comment: string;
}

/** Stored report of the speaker review (diarization_review.json). */
export interface ReviewReport {
  version: number;
  created_at: string;
  updated_at: string;
  job: {
    id: string;
    filename: string;
    audio_format: string;
    duration_s: number | null;
    model: string;
    diarize_profile: string;
  };
  settings: {
    engine: string;
    diarize_model: string;
    profile_id: string;
    group: Record<string, unknown> | null;
  };
  /** Имена спикеров пользователя: метка «Спикер 3» → «Елена Михайловна». */
  speaker_names: Record<string, string>;
  original_labels: Array<{
    index: number;
    start_s: number;
    end_s: number;
    text: string;
    speaker: string;
  }>;
  corrections: Array<{
    index: number;
    start_s: number;
    end_s: number;
    text: string;
    assigned: string;
    correct: string;
    comment: string;
  }>;
  stats: {
    fragments: number;
    corrected: number;
    speaker_counts_original: Record<string, number>;
    speaker_counts_corrected: Record<string, number>;
  };
}

export function getJobReview(jobId: string): Promise<ReviewReport> {
  return request<ReviewReport>(`/api/v1/jobs/${encodeURIComponent(jobId)}/review`);
}

export function putJobReview(
  jobId: string,
  corrections: ReviewCorrection[],
  speakerNames?: Record<string, string>,
): Promise<ReviewReport> {
  return request<ReviewReport>(`/api/v1/jobs/${encodeURIComponent(jobId)}/review`, {
    method: 'PUT',
    body:
      speakerNames === undefined
        ? { corrections }
        : { corrections, speaker_names: speakerNames },
    timeoutMs: 15_000,
  });
}

/** The original file as a Blob for the review player (auth by header). */
export async function fetchJobAudio(jobId: string): Promise<Blob> {
  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), 120_000);
  try {
    const response = await fetch(
      `${API_BASE}/api/v1/jobs/${encodeURIComponent(jobId)}/audio`,
      {
        headers: token !== null ? { Authorization: `Bearer ${token}` } : {},
        credentials: 'same-origin',
        cache: 'no-store',
        signal: controller.signal,
      },
    );
    if (response.status === 401) {
      throw new AuthError();
    }
    if (!response.ok) {
      const detail = await readErrorDetail(response);
      throw new ApiError(
        response.status,
        detail ?? `Аудио недоступно (код ${response.status}).`,
      );
    }
    return await response.blob();
  } finally {
    window.clearTimeout(timer);
  }
}

export function revealJobFolder(jobId: string): Promise<{ id: string; path: string }> {
  return request<{ id: string; path: string }>(
    `/api/v1/jobs/${encodeURIComponent(jobId)}/reveal`,
    { method: 'POST', timeoutMs: 15_000 },
  );
}

/** Show the original file of a job in Explorer (desktop shell only). */
export function revealJobSource(jobId: string): Promise<{ id: string; path: string }> {
  return request<{ id: string; path: string }>(
    `/api/v1/jobs/${encodeURIComponent(jobId)}/reveal-source`,
    { method: 'POST', timeoutMs: 15_000 },
  );
}

/** Открыть папку данных приложения в Проводнике (локальное приложение). */
export function revealDataFolder(): Promise<{ path: string }> {
  return request<{ path: string }>('/api/v1/reveal-data', {
    method: 'POST',
    timeoutMs: 15_000,
  });
}

/** Queue local files by absolute path (desktop shell only, no upload). */
export interface AddPathsResponse {
  items: JobDetail[];
  errors: Array<{ path: string; error: string }>;
}

export function addJobsFromPaths(paths: string[]): Promise<AddPathsResponse> {
  return request<AddPathsResponse>('/api/v1/jobs/from-paths', {
    method: 'POST',
    body: { paths },
    timeoutMs: 30_000,
  });
}

export function saveJobResult(
  jobId: string,
  targetPath: string,
  format?: string,
): Promise<{ id: string; path: string; name: string; size_bytes: number }> {
  return request<{ id: string; path: string; name: string; size_bytes: number }>(
    `/api/v1/jobs/${encodeURIComponent(jobId)}/save`,
    {
      method: 'POST',
      body: format === undefined ? { path: targetPath } : { path: targetPath, format },
      timeoutMs: 30_000,
    },
  );
}

export function summarizeJob(jobId: string): Promise<any> {
  return request<any>(
    `/api/v1/llm/summarize/${encodeURIComponent(jobId)}`,
    { method: 'POST', timeoutMs: 300_000 },
  );
}

/** Upload one file to the local core and return the queued job. */
export async function uploadJob(
  file: File,
  diarizeProfile?: string,
  originalPath?: string,
): Promise<JobDetail> {
  const timeoutMs = 600_000;
  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), timeoutMs);
  const headers = new Headers();
  headers.set('Accept', 'application/json');
  if (token !== null) {
    headers.set('Authorization', `Bearer ${token}`);
  }
  const form = new FormData();
  form.append('file', file, file.name);
  if (diarizeProfile) {
    form.append('diarize_profile', diarizeProfile);
  }
  if (originalPath) {
    form.append('original_path', originalPath);
  }

  let response: Response;
  try {
    response = await fetch(`${API_BASE}/api/v1/jobs`, {
      method: 'POST',
      headers,
      body: form,
      credentials: 'same-origin',
      cache: 'no-store',
      signal: controller.signal,
    });
  } catch {
    if (controller.signal.aborted) {
      throw new ApiError(0, 'Передача файла заняла слишком много времени.');
    }
    throw new ApiError(0, 'Не удалось передать файл приложению.');
  } finally {
    window.clearTimeout(timer);
  }

  if (response.status === 401) {
    throw new AuthError();
  }
  if (!response.ok) {
    const detail = await readErrorDetail(response);
    throw new ApiError(
      response.status,
      detail ?? `Не удалось передать файл: приложение вернуло ошибку (код ${response.status}).`,
    );
  }
  try {
    return (await response.json()) as JobDetail;
  } catch {
    throw new ApiError(response.status, 'Приложение вернуло некорректный ответ на передачу файла.');
  }
}

export interface ModelItem {
  id: string;
  kind: string;
  title: string;
  filename?: string;
  url?: string;
  size_bytes?: number;
  size_mb?: number;
  license?: string;
  note?: string;
  purpose?: string;
  installed: boolean;
  local?: boolean;
  location?: 'data' | 'huggingface-cache' | 'runtime' | null;
  download_progress?: {
    value: number;
    phase: string;
    status?: string;
  } | null;
}

export interface ModelDownloadResponse {
  id: string;
  status: string;
  url: string;
}

export function revealModelsFolder(): Promise<{ path: string }> {
  return request<{ path: string }>('/api/v1/models/reveal', {
    method: 'POST',
    timeoutMs: 15_000,
  });
}

export function downloadModel(modelId: string): Promise<ModelDownloadResponse> {
  return request<ModelDownloadResponse>(
    `/api/v1/models/download/${encodeURIComponent(modelId)}`,
    { method: 'POST', timeoutMs: 15_000 },
  );
}
