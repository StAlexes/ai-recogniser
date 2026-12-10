import { useEffect, useRef, useState } from 'react';
import {
  Badge,
  Button,
  Dropdown,
  Input,
  MessageBar,
  MessageBarActions,
  MessageBarBody,
  Option,
  Switch,
  Textarea,
} from '@fluentui/react-components';
import {
  ArrowClockwiseRegular,
  ArrowLeftRegular,
  DismissRegular,
  EditRegular,
  FolderRegular,
  SettingsRegular,
} from '@fluentui/react-icons';
import {
  ApiError,
  AuthError,
  checkExternalLlm,
  getDiarizationProfiles,
  getHealth,
  getLlmDevices,
  getModels,
  getSettings,
  putSettings,
} from '../api';
import type {
  DiarizationProfilesResponse,
  HealthResponse,
  LlmDevice,
  ModelItem,
  Settings,
  ThemeMode,
} from '../api';
import { ErrorState, LoadingState } from '../components/PageState';
import { PageHeader } from '../components/PageHeader';

const THEME_OPTIONS: ReadonlyArray<{ value: ThemeMode; label: string }> = [
  { value: 'system', label: 'Системная' },
  { value: 'light', label: 'Светлая' },
  { value: 'dark', label: 'Тёмная' },
];

function isThemeMode(value: string | undefined): value is ThemeMode {
  return value === 'system' || value === 'light' || value === 'dark';
}

function describeError(reason: unknown): string {
  return reason instanceof ApiError
    ? reason.message
    : 'Не удалось загрузить настройки.';
}

interface SaveResult {
  intent: 'success' | 'error';
  text: string;
}

interface SettingsPageProps {
  onAuthError: () => void;
  onThemeModeChange: (mode: ThemeMode) => void;
  onManageModels: () => void;
}

export function SettingsPage({
  onAuthError,
  onThemeModeChange,
  onManageModels,
}: SettingsPageProps) {
  const [settings, setSettings] = useState<Settings | null>(null);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [asrModels, setAsrModels] = useState<ModelItem[]>([]);
  const [allModels, setAllModels] = useState<ModelItem[]>([]);
  const [diarizeProfiles, setDiarizeProfiles] = useState<DiarizationProfilesResponse | null>(
    null,
  );
  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [saveResult, setSaveResult] = useState<SaveResult | null>(null);
  const [reloadKey, setReloadKey] = useState(0);
  const [autosave, setAutosave] = useState<'idle' | 'saving' | 'saved' | 'error'>(
    'idle'
  );
  // Отдельный экран правки промпта саммаризации: черновик живёт до нажатия
  // «Сохранить»/«Отменить», настройки в это время не трогаются.  Черновик
  // дополнительно хранится в sessionStorage: сброс страницы (ошибка, потеря
  // доступа) не теряет набранный текст.
  const [promptEditorOpen, setPromptEditorOpen] = useState(false);
  const [promptDraft, setPromptDraft] = useState('');

  const openPromptEditor = (): void => {
    let stored: string | null = null;
    try {
      stored = window.sessionStorage.getItem('airec.promptDraft');
    } catch {
      stored = null;
    }
    setPromptDraft(stored ?? settings?.summary_prompt ?? '');
    setPromptEditorOpen(true);
  };

  const changePromptDraft = (value: string): void => {
    setPromptDraft(value);
    try {
      window.sessionStorage.setItem('airec.promptDraft', value);
    } catch {
      // sessionStorage недоступен — черновик живёт только в состоянии
    }
  };

  const closePromptEditor = (): void => {
    try {
      window.sessionStorage.removeItem('airec.promptDraft');
    } catch {
      // игнорируем
    }
    setPromptEditorOpen(false);
  };
  // Vulkan-адаптеры для GPU-саммари (запрашиваются при llm_device=vulkan).
  const [llmDevices, setLlmDevices] = useState<LlmDevice[]>([]);
  // Проверка доступа к внешнему LLM-серверу (кнопка «Проверить»).
  const [externalCheck, setExternalCheck] = useState<
    { status: 'idle' | 'checking' | 'ok' | 'error'; models?: string[]; error?: string }
  >({ status: 'idle' });
  const savedPayload = useRef<string | null>(null);

  useEffect(() => {
    let cancelled = false;

    const load = async (): Promise<void> => {
      setLoading(true);
      setLoadError(null);

      const [settingsResult, healthResult, modelsResult, profilesResult] =
        await Promise.allSettled([
          getSettings(),
          getHealth(),
          getModels(),
          getDiarizationProfiles(),
        ]);

      if (cancelled) {
        return;
      }

      if (settingsResult.status === 'rejected') {
        setLoading(false);
        if (settingsResult.reason instanceof AuthError) {
          onAuthError();
          return;
        }
        setLoadError(describeError(settingsResult.reason));
        return;
      }

      setSettings(settingsResult.value);
      savedPayload.current = JSON.stringify(settingsResult.value);
      setAutosave('idle');
      onThemeModeChange(settingsResult.value.theme);

      if (healthResult.status === 'fulfilled') {
        setHealth(healthResult.value);
      } else if (healthResult.reason instanceof AuthError) {
        onAuthError();
      }

      if (modelsResult.status === 'fulfilled') {
        setAsrModels(modelsResult.value.items.filter((model) => model.kind === 'asr'));
        setAllModels(modelsResult.value.items);
      } else if (modelsResult.reason instanceof AuthError) {
        onAuthError();
      }

      if (profilesResult.status === 'fulfilled') {
        setDiarizeProfiles(profilesResult.value);
      } else if (profilesResult.reason instanceof AuthError) {
        onAuthError();
      }

      setLoading(false);
    };

    void load();

    return () => {
      cancelled = true;
    };
  }, [reloadKey, onAuthError, onThemeModeChange]);

  const update = (patch: Partial<Settings>): void => {
    setSettings((current) => (current === null ? current : { ...current, ...patch }));
    setSaveResult(null);
  };

  // Список Vulkan-адаптеров нужен только при выборе GPU-устройства; запрос
  // идёт при каждом переключении на «vulkan», чтобы увидеть свежий список.
  useEffect(() => {
    if (settings?.llm_device !== 'vulkan' || settings.llm_provider !== 'llamacpp-local') {
      return;
    }
    let cancelled = false;
    getLlmDevices()
      .then((response) => {
        if (!cancelled) {
          setLlmDevices(response.devices);
        }
      })
      .catch(() => {
        if (!cancelled) {
          setLlmDevices([]);
        }
      });
    return () => {
      cancelled = true;
    };
  }, [settings?.llm_device, settings?.llm_provider]);

  const handleThemeChange = (value: string | undefined): void => {
    if (!isThemeMode(value)) {
      return;
    }
    update({ theme: value });
    onThemeModeChange(value);
  };

  // Проверка доступа к внешнему LLM-серверу: /v1/models через TailScale.
  const handleExternalCheck = (): void => {
    setExternalCheck({ status: 'checking' });
    void checkExternalLlm()
      .then((result) => {
        if (result.ok) {
          setExternalCheck({ status: 'ok', models: result.models ?? [] });
        } else {
          setExternalCheck({
            status: 'error',
            error: result.error ?? 'Сервер недоступен.',
          });
        }
      })
      .catch((reason: unknown) => {
        setExternalCheck({
          status: 'error',
          error:
            reason instanceof ApiError
              ? reason.message
              : 'Не удалось связаться с сервером.',
        });
      });
  };

  // Settings are applied immediately: debounce changes and persist them
  // automatically.  The explicit "Сохранить" button was removed on purpose.
  useEffect(() => {
    if (settings === null) {
      return;
    }
    const payload = JSON.stringify(settings);
    if (payload === savedPayload.current) {
      return;
    }

    setAutosave('saving');
    const timer = setTimeout(() => {
      void (async () => {
        try {
          await putSettings(settings);
          savedPayload.current = payload;
          setAutosave('saved');
          setSaveResult(null);
        } catch (reason: unknown) {
          if (reason instanceof AuthError) {
            onAuthError();
            return;
          }
          setAutosave('error');
          setSaveResult({
            intent: 'error',
            text:
              reason instanceof ApiError
                ? reason.message
                : 'Не удалось сохранить настройки.',
          });
        }
      })();
    }, 400);

    return () => {
      clearTimeout(timer);
    };
  }, [settings, onAuthError]);

  // Model download progress polling

  const asrOptions: Array<{ value: string; label: string }> = asrModels.map((model) => ({
    value: model.id,
    label: model.title,
  }));
  const currentAsr = settings?.asr_model ?? '';
  if (currentAsr !== '' && !asrOptions.some((option) => option.value === currentAsr)) {
    asrOptions.unshift({ value: currentAsr, label: currentAsr });
  }
  const asrLabel =
    asrOptions.find((option) => option.value === currentAsr)?.label ?? currentAsr;

  // LLM models: locally downloaded GGUF files plus models already installed
  // in the user's Ollama instance.
  const ollamaModels = allModels.filter((model) => model.kind === 'ollama');
  const localLlmModels = allModels.filter((model) => model.kind === 'llm-gguf');
  const relevantLlmModels =
    settings?.llm_provider === 'ollama' ? ollamaModels : localLlmModels;
  const llmOptions: Array<{ value: string; label: string }> = [
    { value: 'auto', label: 'Авто (по умолчанию)' },
    ...relevantLlmModels.map((model) => ({
      value: model.kind === 'ollama' ? model.title : model.filename || model.title,
      label:
        model.kind === 'ollama'
          ? `${model.title} · Ollama`
          : `${model.title}${model.installed ? '' : ' · не скачана'}`,
    })),
  ];
  const currentLlm = settings?.llm_model ?? 'auto';
  if (!llmOptions.some((option) => option.value === currentLlm)) {
    llmOptions.unshift({ value: currentLlm, label: currentLlm });
  }
  const llmLabel =
    llmOptions.find((option) => option.value === currentLlm)?.label ?? currentLlm;
  const isExternalLlm = settings?.llm_provider === 'external';
  const usesHttpLlm =
    settings?.llm_provider === 'external' || settings?.llm_provider === 'ollama';

  // Первопричина 404 в логах: провайдер ollama, а в llm_model — имя GGUF-файла
  // (T-lite/Qwen3 из каталога моделей).  Предупреждаем прямо в настройках.
  const llmModelMismatch =
    usesHttpLlm && currentLlm.toLowerCase().endsWith('.gguf');

  // Diarization models come from the manifest (kind: "diarization").  The
  // "custom" entry keeps the old local-folder workflow for advanced users.
  const diarizationModels = allModels.filter((model) => model.kind === 'diarization');
  const diarizationOptions: Array<{ value: string; label: string }> = [
    ...diarizationModels.map((model) => ({
      value: model.id,
      label: `${model.title}${model.installed ? '' : ' · не скачана'}`,
    })),
    { value: 'custom', label: 'Своя модель (локальная папка)' },
  ];
  const currentDiarization = settings?.diarize_model ?? '';
  const diarizationValue =
    currentDiarization !== '' ? currentDiarization : diarizationModels[0]?.id ?? 'custom';
  if (!diarizationOptions.some((option) => option.value === diarizationValue)) {
    diarizationOptions.unshift({ value: diarizationValue, label: diarizationValue });
  }
  const diarizationLabel =
    diarizationOptions.find((option) => option.value === diarizationValue)?.label ??
    diarizationValue;
  const selectedDiarizationModel = diarizationModels.find(
    (model) => model.id === diarizationValue,
  );
  const diarizationHint =
    diarizationValue === 'custom'
      ? 'Папка с моделью в формате ONNX: WeSpeaker (.onnx) или PyAnnote (model.onnx).'
      : diarizationValue === 'pyannote-segmentation-3.0'
        ? [
            selectedDiarizationModel?.note ?? 'End-to-end разметка спикеров, до 3 участников.',
            selectedDiarizationModel?.license,
            selectedDiarizationModel?.size_mb ? `${selectedDiarizationModel.size_mb} МБ` : null,
            selectedDiarizationModel?.installed ? 'скачана' : 'загрузится при первом запуске',
          ]
            .filter(Boolean)
            .join(' · ')
        : selectedDiarizationModel
          ? [
              selectedDiarizationModel.note,
              selectedDiarizationModel.license,
              selectedDiarizationModel.size_mb
                ? `${selectedDiarizationModel.size_mb} МБ`
                : null,
              selectedDiarizationModel.installed
                ? 'скачана'
                : 'загрузится при первом запуске',
            ]
            .filter(Boolean)
            .join(' · ')
          : 'Модель загрузится автоматически при первом запуске.';

  const themeLabel =
    THEME_OPTIONS.find((option) => option.value === settings?.theme)?.label ?? 'Системная';
  const localModelCount = allModels.filter((model) => model.local).length;
  const cachedModelCount = allModels.filter(
    (model) => !model.local && model.location === 'huggingface-cache',
  ).length;

  // Группы гиперпараметров зависят от активного движка: pyannote — своя
  // тройка (Совещание/Интервью/Конференция), у остальных — wespeaker.
  const profileEngine =
    diarizationValue === 'pyannote-segmentation-3.0' ? 'pyannote' : 'wespeaker';
  const profileGroups = diarizeProfiles?.[profileEngine] ?? [];
  const profileValue = settings?.diarize_profile ?? 'meeting';
  if (
    profileGroups.length > 0 &&
    !profileGroups.some((group) => group.id === profileValue)
  ) {
    profileGroups.unshift({ id: profileValue, label: profileValue });
  }
  const profileLabel =
    profileGroups.find((group) => group.id === profileValue)?.label ?? profileValue;

  if (promptEditorOpen && settings !== null) {
    return (
      <div className="prompt-editor">
        <PageHeader
          title="Промпт саммаризации"
          subtitle="Дополнительная инструкция для модели: что вынести в саммари, стиль,
            объём, формат ответа (разделы, списки, таблицы). Пусто — встроенная
            инструкция со стандартной структурой."
          actions={
            <Button icon={<ArrowLeftRegular />} onClick={closePromptEditor}>
              Отменить
            </Button>
          }
        />
        <section className="prompt-editor-card surface" aria-labelledby="prompt-editor-title">
          <h2 id="prompt-editor-title" className="settings-card-title">
            Текст промпта
          </h2>
          <Textarea
            className="prompt-editor-textarea"
            aria-label="Текст промпта саммаризации"
            value={promptDraft}
            placeholder="Например: составляй саммари от лица руководителя встречи, отдельно выноси риски со сроками и всех упомянутых клиентов."
            resize="vertical"
            rows={14}
            maxLength={4000}
            onChange={(_event, data) => {
              changePromptDraft(data.value);
            }}
          />
          <p className="settings-footnote">
            Пустое поле — используется встроенная инструкция. Максимум 4000 символов.
          </p>
          <div className="prompt-editor-actions">
            <Button
              appearance="primary"
              onClick={() => {
                update({ summary_prompt: promptDraft });
                closePromptEditor();
              }}
            >
              Сохранить
            </Button>
            <Button onClick={closePromptEditor}>Отменить</Button>
          </div>
        </section>
      </div>
    );
  }

  return (
    <>
      <PageHeader
        title="Настройки"
        subtitle="Изменения применяются и сохраняются сразу"
        actions={
          <span
            className={`settings-autosave settings-autosave-${autosave}`}
            role="status"
            aria-live="polite"
          >
            {autosave === 'saving'
              ? 'Сохранение…'
              : autosave === 'saved'
                ? 'Сохранено'
                : autosave === 'error'
                  ? 'Ошибка сохранения'
                  : ''}
          </span>
        }
      />

      {loading ? (
        <LoadingState label="Загружаем настройки…" />
      ) : loadError !== null || settings === null ? (
        <ErrorState
          title="Настройки недоступны"
          description={loadError ?? 'Ядро не вернуло настройки.'}
          action={
            <Button
              icon={<ArrowClockwiseRegular />}
              onClick={() => {
                setReloadKey((value) => value + 1);
              }}
            >
              Повторить
            </Button>
          }
        />
      ) : (
        <div className="settings-stack">
          {saveResult !== null ? (
            <MessageBar intent={saveResult.intent} className="settings-message">
              <MessageBarBody>{saveResult.text}</MessageBarBody>
              <MessageBarActions
                containerAction={
                  <Button
                    appearance="transparent"
                    icon={<DismissRegular />}
                    aria-label="Скрыть сообщение"
                    onClick={() => {
                      setSaveResult(null);
                    }}
                  />
                }
              />
            </MessageBar>
          ) : null}

          <section className="settings-card surface" aria-labelledby="settings-appearance">
            <h2 id="settings-appearance" className="settings-card-title">
              Внешний вид
            </h2>
            <p className="settings-card-sub">Тема применяется сразу во всём окне.</p>

            <div className="settings-rows">
              <div className="settings-row">
                <div className="settings-row-text">
                  <span className="settings-label">Тема</span>
                  <span className="settings-hint">
                    «Системная» следует настройкам Windows.
                  </span>
                </div>
                <div className="settings-control settings-control-theme">
                  <Dropdown
                    aria-label="Тема"
                    value={themeLabel}
                    selectedOptions={[settings.theme]}
                    onOptionSelect={(_event, data) => {
                      handleThemeChange(data.optionValue);
                    }}
                  >
                    {THEME_OPTIONS.map((option) => (
                      <Option key={option.value} value={option.value}>
                        {option.label}
                      </Option>
                    ))}
                  </Dropdown>
                </div>
              </div>
            </div>
          </section>

          <section className="settings-card surface" aria-labelledby="settings-behaviour">
            <h2 id="settings-behaviour" className="settings-card-title">
              Поведение
            </h2>
            <p className="settings-card-sub">Как приложение ведёт себя при закрытии и завершении задач.</p>

            <div className="settings-rows">
              <div className="settings-row">
                <div className="settings-row-text">
                  <span className="settings-label">Сворачивать в трей при закрытии</span>
                  <span className="settings-hint">Приложение продолжит работу в фоне.</span>
                </div>
                <div className="settings-control">
                  <Switch
                    aria-label="Сворачивать в трей при закрытии"
                    checked={settings.close_to_tray}
                    onChange={(_event, data) => {
                      update({ close_to_tray: data.checked });
                    }}
                  />
                </div>
              </div>

              <div className="settings-row">
                <div className="settings-row-text">
                  <span className="settings-label">Уведомления</span>
                  <span className="settings-hint">
                    Нативные уведомления Windows с кнопками «Открыть результат» и
                    «Открыть папку».
                  </span>
                </div>
                <div className="settings-control">
                  <Switch
                    aria-label="Уведомления"
                    checked={settings.notifications}
                    onChange={(_event, data) => {
                      update({ notifications: data.checked });
                    }}
                  />
                </div>
              </div>

              <div className="settings-row">
                <div className="settings-row-text">
                  <span className="settings-label">
                    Распознавать файл немедленно при добавлении
                  </span>
                  <span className="settings-hint">
                    При отключении файлы добавляются в очередь, но не начинаются
                    до нажатия «Распознать».
                  </span>
                </div>
                <div className="settings-control">
                  <Switch
                    aria-label="Распознавать файл немедленно при добавлении"
                    checked={settings.recognize_immediately}
                    onChange={(_event, data) => {
                      update({ recognize_immediately: data.checked });
                    }}
                  />
                </div>
              </div>

              <div className="settings-row">
                <div className="settings-row-text">
                  <span className="settings-label">Хранить извлечённое аудио</span>
                  <span className="settings-hint">
                    WAV-копия дорожки из mp3/mp4 остаётся в папке задачи после
                    распознавания (по умолчанию удаляется).
                  </span>
                </div>
                <div className="settings-control">
                  <Switch
                    aria-label="Хранить извлечённое аудио"
                    checked={settings.keep_extracted_audio}
                    onChange={(_event, data) => {
                      update({ keep_extracted_audio: data.checked });
                    }}
                  />
                </div>
              </div>

              <div className="settings-row">
                <div className="settings-row-text">
                  <span className="settings-label">Одновременно выполняемых задач</span>
                  <span className="settings-hint">
                    Очередь запускает задачи по порядку; это число — сколько из них
                    может работать в один момент (1 — строго по очереди).
                  </span>
                </div>
                <div className="settings-control settings-control-rag-k">
                  <Input
                    type="number"
                    min={1}
                    max={4}
                    aria-label="Одновременно выполняемых задач"
                    value={String(settings.max_concurrent_jobs)}
                    onChange={(_event, data) => {
                      const parsed = Number.parseInt(data.value, 10);
                      if (Number.isFinite(parsed)) {
                        update({ max_concurrent_jobs: Math.min(4, Math.max(1, parsed)) });
                      }
                    }}
                  />
                </div>
              </div>

              <div className="settings-row">
                <div className="settings-row-text">
                  <span className="settings-label">
                    Пункт «Распознать в AI Recogniser» в контекстном меню
                  </span>
                  <span className="settings-hint">
                    Добавляет команду для аудио и видео в контекстное меню
                    Проводника. Изменение применяется сразу, без перезапуска.
                  </span>
                </div>
                <div className="settings-control">
                  <Switch
                    aria-label="Пункт в контекстном меню Проводника"
                    checked={settings.context_menu_enabled}
                    onChange={(_event, data) => {
                      update({ context_menu_enabled: data.checked });
                    }}
                  />
                </div>
              </div>
            </div>
          </section>

          <section className="settings-card surface" aria-labelledby="settings-recognition">
            <h2 id="settings-recognition" className="settings-card-title">
              Распознавание
            </h2>
            <p className="settings-card-sub">Модель по умолчанию для новых задач.</p>

            <div className="settings-rows">
              <div className="settings-row">
                <div className="settings-row-text">
                  <span className="settings-label">Модель распознавания</span>
                  <span className="settings-hint">
                    Список берётся из локального каталога моделей.
                  </span>
                </div>
                <div className="settings-control settings-control-model">
                  <Dropdown
                    aria-label="Модель распознавания"
                    value={asrLabel}
                    selectedOptions={[settings.asr_model]}
                    onOptionSelect={(_event, data) => {
                      if (data.optionValue !== undefined) {
                        update({ asr_model: data.optionValue });
                      }
                    }}
                  >
                    {asrOptions.map((option) => (
                      <Option key={option.value} value={option.value}>
                        {option.label}
                      </Option>
                    ))}
                  </Dropdown>
                </div>
              </div>

              <div className="settings-row">
                <div className="settings-row-text">
                  <span className="settings-label">Нарезка по сегментам (VAD)</span>
                  <span className="settings-hint">
                    Длинные записи делятся по паузам речи перед распознаванием.
                    Пауза, порог речи и отступ берутся из калиброванной группы
                    параметров (diarization_profiles.yaml).
                  </span>
                </div>
                <div className="settings-control">
                  <Switch
                    aria-label="Нарезка по сегментам VAD"
                    checked={settings.vad_enabled}
                    onChange={(_event, data) => {
                      update({ vad_enabled: data.checked });
                    }}
                  />
                </div>
              </div>

              <div className="settings-row">
                <div className="settings-row-text">
                  <span className="settings-label">Максимальная длина сегмента</span>
                  <span className="settings-hint">
                    От 5 до 120 секунд. Слишком длинный сегмент не влезет в модель.
                  </span>
                </div>
                <div className="settings-control settings-control-rag-k">
                  <Input
                    type="number"
                    min={5}
                    max={120}
                    aria-label="Максимальная длина сегмента, секунды"
                    value={String(settings.vad_max_segment_s)}
                    disabled={!settings.vad_enabled}
                    onChange={(_event, data) => {
                      const parsed = Number.parseInt(data.value, 10);
                      if (Number.isFinite(parsed)) {
                        update({ vad_max_segment_s: Math.min(120, Math.max(5, parsed)) });
                      }
                    }}
                  />
                </div>
              </div>

              <div className="settings-row">
                <div className="settings-row-text">
                  <span className="settings-label">Потоки процессора</span>
                  <span className="settings-hint">
                    0 — автоматически (все ядра). Ограничение полезно, чтобы
                    распознавание не занимало весь компьютер.
                  </span>
                </div>
                <div className="settings-control settings-control-rag-k">
                  <Input
                    type="number"
                    min={0}
                    max={256}
                    aria-label="Потоки процессора для распознавания"
                    value={String(settings.cpu_threads)}
                    onChange={(_event, data) => {
                      const parsed = Number.parseInt(data.value, 10);
                      if (Number.isFinite(parsed)) {
                        update({ cpu_threads: Math.min(256, Math.max(0, parsed)) });
                      }
                    }}
                  />
                </div>
              </div>
            </div>
          </section>

          <section className="settings-card surface" aria-labelledby="settings-diarization">
            <h2 id="settings-diarization" className="settings-card-title">
              Диаризация (кто говорит)
            </h2>
            <p className="settings-card-sub">
              Определяет участников разговора по голосу и помечает каждый сегмент
              именем спикера. Модель эмбеддингов (25–115 МБ) можно выбрать ниже;
              она скачивается автоматически при первом использовании.
            </p>

            <div className="settings-rows">
              <div className="settings-row">
                <div className="settings-row-text">
                  <span className="settings-label">Разбор по участникам</span>
                  <span className="settings-hint">
                    Помечать сегменты именами спикеров (Спикер 1, Спикер 2…).
                  </span>
                </div>
                <div className="settings-control">
                  <Switch
                    aria-label="Диаризация спикеров"
                    checked={settings.diarize_enabled}
                    onChange={(_event, data) => {
                      update({ diarize_enabled: data.checked });
                    }}
                  />
                </div>
              </div>

              <div className="settings-row">
                <div className="settings-row-text">
                  <span className="settings-label">Модель диаризации</span>
                  <span className="settings-hint">{diarizationHint}</span>
                </div>
                <div className="settings-control settings-control-model">
                  <Dropdown
                    aria-label="Модель диаризации"
                    value={diarizationLabel}
                    selectedOptions={[diarizationValue]}
                    disabled={!settings.diarize_enabled}
                    onOptionSelect={(_event, data) => {
                      if (data.optionValue === undefined) {
                        return;
                      }
                      update({
                        diarize_model: data.optionValue,
                        ...(data.optionValue === 'custom'
                          ? {}
                          : { diarize_model_path: '' }),
                      });
                    }}
                  >
                    {diarizationOptions.map((option) => (
                      <Option key={option.value} value={option.value}>
                        {option.label}
                      </Option>
                    ))}
                  </Dropdown>
                </div>
              </div>

              {diarizationValue === 'custom' ? (
                <div className="settings-row">
                  <div className="settings-row-text">
                    <span className="settings-label">Папка с моделью</span>
                    <span className="settings-hint">
                      Локальная папка с одним ONNX-файлом WeSpeaker. Используется
                      вместо модели из каталога.
                    </span>
                  </div>
                  <div className="settings-control settings-control-rag">
                    <Input
                      className="settings-input-wide"
                      aria-label="Папка с моделью диаризации"
                      value={settings.diarize_model_path}
                      disabled={!settings.diarize_enabled}
                      placeholder="Например, D:\models\wespeaker"
                      onChange={(_event, data) => {
                        update({ diarize_model_path: data.value });
                      }}
                    />
                  </div>
                </div>
              ) : null}

              <div className="settings-row">
                <div className="settings-row-text">
                  <span className="settings-label">Группа параметров</span>
                  <span className="settings-hint">
                    Калибровка под тип записи: совещание, интервью или
                    конференция. Значения хранятся в файле
                    diarization_profiles.yaml в папке данных — правки
                    применяются без перезапуска.
                  </span>
                </div>
                <div className="settings-control settings-control-model">
                  <Dropdown
                    aria-label="Группа параметров диаризации"
                    value={profileLabel}
                    selectedOptions={[profileValue]}
                    disabled={!settings.diarize_enabled || profileGroups.length === 0}
                    onOptionSelect={(_event, data) => {
                      if (data.optionValue === undefined) {
                        return;
                      }
                      update({ diarize_profile: data.optionValue });
                    }}
                  >
                    {profileGroups.map((group) => (
                      <Option key={group.id} value={group.id}>
                        {group.label}
                      </Option>
                    ))}
                  </Dropdown>
                </div>
              </div>
            </div>
          </section>

          <section className="settings-card surface" aria-labelledby="settings-llm">
            <h2 id="settings-llm" className="settings-card-title">
              LLM-саммари
            </h2>
            <p className="settings-card-sub">
              Локальная LLM через llama-server (llama.cpp) или внешний OpenAI-совместимый API.
              Саммари и ответы на вопросы по транскрипту.
            </p>

            <div className="settings-rows">
              <div className="settings-row">
                <div className="settings-row-text">
                  <span className="settings-label">Провайдер LLM</span>
                  <span className="settings-hint">
                    «llamacpp-local» — локальный llama-server на этом ПК;
                    «external» — внешний API (только по явному включению).
                  </span>
                </div>
                <div className="settings-control settings-control-model">
                  <Dropdown
                    aria-label="Провайдер LLM"
                    value={settings.llm_provider}
                    selectedOptions={[settings.llm_provider]}
                    onOptionSelect={(_event, data) => {
                      if (data.optionValue !== undefined) {
                        update({ llm_provider: data.optionValue });
                      }
                    }}
                  >
                    <Option key="llamacpp-local" value="llamacpp-local">
                      llama.cpp (локально)
                    </Option>
                    <Option key="ollama" value="ollama">
                      Ollama (локально)
                    </Option>
                    <Option key="external" value="external">
                      Внешний OpenAI-совместимый API
                    </Option>
                  </Dropdown>
                </div>
              </div>

              <div className="settings-row">
                <div className="settings-row-text">
                  <span className="settings-label">Путь к llama-server</span>
                  <span className="settings-hint">
                    Необязательно. Файл llama-server.exe или папка с ним. Если пусто,
                    используется runtime, скачанный в менеджере моделей.
                  </span>
                </div>
                <div className="settings-control settings-control-rag">
                  <Input
                    className="settings-input-wide"
                    aria-label="Путь к llama-server"
                    value={settings.llm_server_path}
                    disabled={settings.llm_provider !== 'llamacpp-local'}
                    placeholder="Например, D:\llama.cpp\llama-server.exe"
                    onChange={(_event, data) => {
                      update({ llm_server_path: data.value });
                    }}
                  />
                </div>
              </div>

              <div className="settings-row">
                <div className="settings-row-text">
                  <span className="settings-label">Устройство вычислений</span>
                  <span className="settings-hint">
                    {settings.llm_device === 'vulkan'
                      ? 'Саммари считается на видеоадаптере (дискретном или интегрированном). Vulkan-среда ~37 МБ скачается при первом запуске.'
                      : 'GPU (Vulkan) ускоряет саммари в разы — подойдёт и встроенная графика. Среда скачается при первом запуске.'}
                  </span>
                </div>
                <div className="settings-control settings-control-rag">
                  <Dropdown
                    aria-label="Устройство вычислений LLM"
                    value={settings.llm_device === 'vulkan' ? 'GPU (Vulkan)' : 'CPU'}
                    selectedOptions={[settings.llm_device === 'vulkan' ? 'vulkan' : 'cpu']}
                    disabled={usesHttpLlm}
                    onOptionSelect={(_event, data) => {
                      if (data.optionValue !== undefined) {
                        update({
                          llm_device: data.optionValue,
                          // Смена устройства сбрасывает выбор адаптера.
                          llm_gpu_device: '',
                        });
                      }
                    }}
                  >
                    <Option key="cpu" value="cpu">
                      CPU
                    </Option>
                    <Option key="vulkan" value="vulkan">
                      GPU (Vulkan)
                    </Option>
                  </Dropdown>
                </div>
              </div>

              {settings.llm_device === 'vulkan' && llmDevices.length > 0 ? (
                <div className="settings-row">
                  <div className="settings-row-text">
                    <span className="settings-label">Видеоадаптер</span>
                    <span className="settings-hint">
                      Авто — llama-server сам выберет быстрейший адаптер.
                    </span>
                  </div>
                  <div className="settings-control settings-control-rag">
                    <Dropdown
                      aria-label="Видеоадаптер для LLM"
                      value={
                        settings.llm_gpu_device === ''
                          ? 'Авто'
                          : llmDevices.find((d) => d.id === settings.llm_gpu_device)?.name ??
                            settings.llm_gpu_device
                      }
                      selectedOptions={[settings.llm_gpu_device]}
                      disabled={usesHttpLlm}
                      onOptionSelect={(_event, data) => {
                        if (data.optionValue !== undefined) {
                          update({ llm_gpu_device: data.optionValue });
                        }
                      }}
                    >
                      <Option key="auto" value="">
                        Авто
                      </Option>
                      {llmDevices.map((device) => (
                        <Option key={device.id} value={device.id}>
                          {device.memory
                            ? `${device.name} · ${device.memory}`
                            : device.name}
                        </Option>
                      ))}
                    </Dropdown>
                  </div>
                </div>
              ) : null}

              {settings.llm_device === 'vulkan' ? (
                <div className="settings-row">
                  <div className="settings-row-text">
                    <span className="settings-label">Слои модели на GPU</span>
                    <span className="settings-hint">
                      99 — вся модель на видеоадаптере. Меньше — часть слоёв
                      считается на CPU (помогает при нехватке видеопамяти).
                    </span>
                  </div>
                  <div className="settings-control settings-control-rag-k">
                    <Input
                      type="number"
                      min={0}
                      max={99}
                      aria-label="Слои GGUF-модели на GPU"
                      value={String(settings.llm_gpu_layers)}
                      disabled={usesHttpLlm}
                      onChange={(_event, data) => {
                        const parsed = Number.parseInt(data.value, 10);
                        if (Number.isFinite(parsed)) {
                          update({ llm_gpu_layers: Math.min(99, Math.max(0, parsed)) });
                        }
                      }}
                    />
                  </div>
                </div>
              ) : null}

              <div className="settings-row">
                <div className="settings-row-text">
                  <span className="settings-label">Модель LLM</span>
                  <span className="settings-hint">
                    {settings.llm_provider === 'ollama'
                      ? 'Модели, уже установленные в Ollama.'
                      : 'GGUF-модель для llama-server или модель внешнего API.'}
                  </span>
                  {llmModelMismatch ? (
                    <MessageBar intent="warning" className="settings-warning">
                      <MessageBarBody>
                        В Ollama нет модели с именем GGUF-файла: «{currentLlm}» — запросы
                        вернут ошибку 404. GGUF-модели (в том числе T-lite от Т-Банка)
                        работают с провайдером «llama.cpp (локально)». Для Ollama выберите
                        модель из списка (например gemma3:4b) или установите T-lite командой
                        `ollama run t-tech/T-lite-it-2.1`.
                      </MessageBarBody>
                    </MessageBar>
                  ) : null}
                </div>
                <div className="settings-control settings-control-model">
                  {isExternalLlm ? (
                    <Input
                      className="settings-input-wide"
                      aria-label="Модель внешнего LLM"
                      value={settings.llm_model}
                      placeholder="например bonsai-2.5:27b-mtp"
                      onChange={(_event, data) => {
                        update({ llm_model: data.value });
                      }}
                    />
                  ) : (
                    <Dropdown
                      aria-label="Модель LLM"
                      value={llmLabel}
                      selectedOptions={[currentLlm]}
                      onOptionSelect={(_event, data) => {
                        if (data.optionValue !== undefined) {
                          update({ llm_model: data.optionValue });
                        }
                      }}
                    >
                      {llmOptions.map((option) => (
                        <Option key={option.value} value={option.value}>
                          {option.label}
                        </Option>
                      ))}
                    </Dropdown>
                  )}
                </div>
              </div>

              <div className="settings-row">
                <div className="settings-row-text">
                  <span className="settings-label">Проверить доступ</span>
                  <span className="settings-hint">
                    Опрашивает /v1/models внешнего сервера (например vLLM на
                    домашней машине через TailScale) и показывает его модели —
                    найденные можно выбрать как модель LLM.
                  </span>
                  {externalCheck.status === 'ok' ? (
                    <MessageBar intent="success" className="settings-warning">
                      <MessageBarBody>
                        Доступно, моделей: {externalCheck.models?.length ?? 0}
                        {(externalCheck.models?.length ?? 0) === 0
                          ? ' — сервер ответил, но списка моделей не вернул.'
                          : '.'}
                      </MessageBarBody>
                    </MessageBar>
                  ) : null}
                  {externalCheck.status === 'error' ? (
                    <MessageBar intent="error" className="settings-warning">
                      <MessageBarBody>{externalCheck.error}</MessageBarBody>
                    </MessageBar>
                  ) : null}
                </div>
                <div className="settings-control settings-control-model">
                  <Button
                    icon={<ArrowClockwiseRegular />}
                    disabled={!isExternalLlm || externalCheck.status === 'checking'}
                    onClick={handleExternalCheck}
                  >
                    {externalCheck.status === 'checking' ? 'Проверяю…' : 'Проверить'}
                  </Button>
                  {isExternalLlm && (externalCheck.models?.length ?? 0) > 0 ? (
                    <Dropdown
                      aria-label="Модели внешнего сервера"
                      value={
                        externalCheck.models?.includes(settings.llm_model)
                          ? settings.llm_model
                          : 'Выбрать из найденных'
                      }
                      selectedOptions={
                        externalCheck.models?.includes(settings.llm_model)
                          ? [settings.llm_model]
                          : []
                      }
                      onOptionSelect={(_event, data) => {
                        if (data.optionValue !== undefined) {
                          update({ llm_model: data.optionValue });
                        }
                      }}
                    >
                      {externalCheck.models?.map((modelId) => (
                        <Option key={modelId} value={modelId}>
                          {modelId}
                        </Option>
                      ))}
                    </Dropdown>
                  ) : null}
                </div>
              </div>

              <div className="settings-row">
                <div className="settings-row-text">
                  <span className="settings-label">Доп. параметры запроса (JSON)</span>
                  <span className="settings-hint">
                    Вариант модели — ключи попадают в тело запроса верхним уровнем:
                    {' {'}&quot;reasoning_effort&quot;: &quot;low&quot;{'}'} или{' {'}
                    &quot;chat_template_kwargs&quot;: {' {'}&quot;enable_thinking&quot;: false{'}'}{'}'}.
                    Пусто — без доп. параметров.
                  </span>
                </div>
                <div className="settings-control settings-control-rag">
                  <Input
                    className="settings-input-wide"
                    aria-label="Доп. параметры запроса к внешнему LLM, JSON"
                    value={settings.external_llm_extra_body}
                    disabled={!isExternalLlm}
                    placeholder='{"reasoning_effort": "low"}'
                    onChange={(_event, data) => {
                      update({ external_llm_extra_body: data.value });
                    }}
                  />
                </div>
              </div>

              <div className="settings-row">
                <div className="settings-row-text">
                  <span className="settings-label">Таймаут запроса</span>
                  <span className="settings-hint">
                    Секунды на один запрос к внешнему API (30–3600). Саммари
                    длинной записи через TailScale может генерироваться несколько
                    минут.
                  </span>
                </div>
                <div className="settings-control settings-control-rag-k">
                  <Input
                    type="number"
                    min={30}
                    max={3600}
                    aria-label="Таймаут запроса к внешнему LLM, секунды"
                    value={String(settings.external_llm_timeout_s)}
                    disabled={!isExternalLlm}
                    onChange={(_event, data) => {
                      const parsed = Number.parseInt(data.value, 10);
                      if (Number.isFinite(parsed)) {
                        update({
                          external_llm_timeout_s: Math.min(3600, Math.max(30, parsed)),
                        });
                      }
                    }}
                  />
                </div>
              </div>

              <div className="settings-row">
                <div className="settings-row-text">
                  <span className="settings-label">Составлять саммари автоматически</span>
                  <span className="settings-hint">
                    После успешного распознавания сразу запускать LLM-саммари.
                    Требуется выбранный провайдер и установленная модель.
                  </span>
                </div>
                <div className="settings-control">
                  <Switch
                    aria-label="Автоматическая саммаризация"
                    checked={settings.summarize_enabled}
                    onChange={(_event, data) => {
                      update({ summarize_enabled: data.checked });
                    }}
                  />
                </div>
              </div>

              <div className="settings-row settings-row-summary-prompt">
                <div className="settings-row-text">
                  <span className="settings-label">Промпт саммаризации</span>
                  <span className="settings-hint">
                    Дополнительная инструкция для модели: что вынести в саммари,
                    стиль, объём, формат ответа (разделы, списки, таблицы).
                    Пусто — встроенная инструкция со стандартной структурой.
                  </span>
                </div>
                <div className="settings-control settings-control-rag">
                  <Button
                    className="settings-prompt-open"
                    icon={<EditRegular />}
                    onClick={openPromptEditor}
                  >
                    {settings.summary_prompt.trim() === '' ? 'Написать промпт' : 'Изменить промпт'}
                  </Button>
                </div>
              </div>

              <div className="settings-row">
                <div className="settings-row-text">
                  <span className="settings-label">Адрес внешнего API</span>
                  <span className="settings-hint">
                    OpenAI-совместимый сервер без /v1: http://127.0.0.1:11434
                    (Ollama) или http://100.x.y.z:8000 — vLLM на домашней машине
                    через TailScale (IP вида 100.x.y.z).
                  </span>
                </div>
                <div className="settings-control settings-control-rag">
                  <Input
                    className="settings-input-wide"
                    aria-label="Адрес внешнего LLM API"
                    value={settings.external_llm_base_url}
                    disabled={!usesHttpLlm}
                    placeholder="http://127.0.0.1:11434"
                    onChange={(_event, data) => {
                      update({ external_llm_base_url: data.value });
                    }}
                  />
                </div>
              </div>

              <div className="settings-row">
                <div className="settings-row-text">
                  <span className="settings-label">Ключ API</span>
                  <span className="settings-hint">
                    Для внешнего API (если требуется авторизация).
                  </span>
                </div>
                <div className="settings-control settings-control-rag">
                  <Input
                    type="password"
                    aria-label="Ключ API LLM"
                    value={settings.external_llm_api_key}
                    disabled={!isExternalLlm}
                    placeholder="••••••••"
                    onChange={(_event, data) => {
                      update({ external_llm_api_key: data.value });
                    }}
                  />
                </div>
              </div>

              <div className="settings-row">
                <div className="settings-row-text">
                  <span className="settings-label">Размер контекста</span>
                  <span className="settings-hint">
                    Контекстное окно модели в токенах (512–131072).
                  </span>
                </div>
                <div className="settings-control settings-control-rag-k">
                  <Input
                    type="number"
                    min={512}
                    max={131072}
                    step={512}
                    aria-label="Размер контекста LLM"
                    value={String(settings.llm_ctx_size)}
                    disabled={usesHttpLlm}
                    onChange={(_event, data) => {
                      const parsed = Number.parseInt(data.value, 10);
                      if (Number.isFinite(parsed)) {
                        update({ llm_ctx_size: Math.min(131072, Math.max(512, parsed)) });
                      }
                    }}
                  />
                </div>
              </div>

              <div className="settings-row">
                <div className="settings-row-text">
                  <span className="settings-label">Потоки CPU</span>
                  <span className="settings-hint">
                    Потоки для llama-server (0 = автоматически). При устройстве
                    GPU (Vulkan) на них ложится лишь остаточная работа.
                  </span>
                </div>
                <div className="settings-control settings-control-rag-k">
                  <Input
                    type="number"
                    min={0}
                    max={256}
                    step={1}
                    aria-label="Потоки CPU для LLM"
                    value={String(settings.llm_threads)}
                    disabled={usesHttpLlm}
                    onChange={(_event, data) => {
                      const parsed = Number.parseInt(data.value, 10);
                      if (Number.isFinite(parsed)) {
                        update({ llm_threads: Math.min(256, Math.max(0, parsed)) });
                      }
                    }}
                  />
                </div>
              </div>
            </div>
          </section>

          <section className="settings-card surface" aria-labelledby="settings-rag">
            <h2 id="settings-rag" className="settings-card-title">
              База знаний
            </h2>
            <p className="settings-card-sub">
              Подключение к локальному ragkb. Интеграцию можно выключить в любой момент.
            </p>

            <div className="settings-rows">
              <div className="settings-row">
                <div className="settings-row-text">
                  <span className="settings-label">Использовать RAG</span>
                  <span className="settings-hint">
                    Поиск и ответы по документам в уже запущенном ragkb.
                  </span>
                </div>
                <div className="settings-control">
                  <Switch
                    aria-label="Использовать RAG"
                    checked={settings.rag_enabled}
                    onChange={(_event, data) => {
                      update({ rag_enabled: data.checked });
                    }}
                  />
                </div>
              </div>

              <div className="settings-row">
                <div className="settings-row-text">
                  <span className="settings-label">Адрес ragkb</span>
                  <span className="settings-hint">
                    Обычно http://127.0.0.1:8000. Сервис должен быть запущен отдельно.
                  </span>
                </div>
                <div className="settings-control settings-control-rag">
                  <Input
                    className="settings-input-wide"
                    aria-label="Адрес ragkb"
                    value={settings.rag_url}
                    disabled={!settings.rag_enabled}
                    placeholder="http://127.0.0.1:8000"
                    onChange={(_event, data) => {
                      update({ rag_url: data.value });
                    }}
                  />
                </div>
              </div>

              <div className="settings-row">
                <div className="settings-row-text">
                  <span className="settings-label">Фрагментов в ответе</span>
                  <span className="settings-hint">
                    Сколько источников запрашивать у ragkb: от 1 до 20.
                  </span>
                </div>
                <div className="settings-control settings-control-rag-k">
                  <Input
                    type="number"
                    min={1}
                    max={20}
                    aria-label="Количество фрагментов RAG"
                    value={String(settings.rag_k)}
                    disabled={!settings.rag_enabled}
                    onChange={(_event, data) => {
                      const parsed = Number.parseInt(data.value, 10);
                      if (Number.isFinite(parsed)) {
                        update({ rag_k: Math.min(20, Math.max(1, parsed)) });
                      }
                    }}
                  />
                </div>
              </div>
            </div>
          </section>

          <section className="settings-card surface" aria-labelledby="settings-data">
            <div className="settings-card-head">
              <h2 id="settings-data" className="settings-card-title">
                Данные
              </h2>
              {health?.portable === true ? (
                <Badge appearance="tint" color="informative" size="small">
                  Portable
                </Badge>
              ) : null}
            </div>
            <p className="settings-card-sub">
              Модели, кэш, логи и результаты. Путь задаётся при запуске приложения.
            </p>

            <label className="settings-label data-dir-label" htmlFor="data-dir">
              Папка данных
            </label>
            <Input
              id="data-dir"
              className="data-dir-input"
              readOnly
              value={health?.data_dir ?? 'Недоступно'}
              title={health?.data_dir}
              contentBefore={<FolderRegular />}
              aria-label="Папка данных"
            />
          </section>

          <section className="settings-card surface" aria-labelledby="settings-models">
            <div className="settings-card-head">
              <h2 id="settings-models" className="settings-card-title">
                Модели и ИИ
              </h2>
              <Badge appearance="tint" color="informative" size="small">
                {localModelCount} / {allModels.length}
              </Badge>
            </div>
            <p className="settings-card-sub">
              Установка и проверка моделей, прогресс скачивания и реальные файлы
              на диске.
            </p>

            <div className="settings-manage-models">
              <div className="settings-row-text">
                <span className="settings-label">Менеджер ИИ-моделей</span>
                <span className="settings-hint">
                  Локально установлено: {localModelCount}. В кэше Hugging Face: {cachedModelCount}.
                  Здесь же можно скачать модель в папку данных и открыть её расположение.
                </span>
              </div>
              <Button
                appearance="primary"
                icon={<SettingsRegular />}
                onClick={onManageModels}
              >
                Менеджер ИИ-моделей
              </Button>
            </div>
          </section>

          <p className="settings-footnote">
            Настройки хранятся локально и применяются сразу после изменения.
          </p>
        </div>
      )}
    </>
  );
}
