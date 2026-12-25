import { useEffect, useRef, useState } from 'react';
import {
  Badge,
  Button,
  Combobox,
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
  FolderOpenRegular,
  FolderRegular,
  SettingsRegular,
} from '@fluentui/react-icons';
import {
  ApiError,
  AuthError,
  checkExternalLlm,
  getDiarizationProfiles,
  getGlossarySets,
  getHealth,
  getLlmDevices,
  getModels,
  getSettings,
  putSettings,
  revealDataFolder,
} from '../api';
import type {
  DiarizationProfilesResponse,
  GlossarySet,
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

/** Подпись выбранного варианта словаря (для Dropdown настроек саммари). */
function summaryGlossaryLabel(value: string, sets: GlossarySet[]): string {
  if (value === 'none') {
    return 'Не использовать';
  }
  if (value.startsWith('set:')) {
    const set = sets.find((item) => `set:${item.id}` === value);
    return set !== undefined ? `Комплект «${set.name}»` : 'Комплект удалён';
  }
  return 'Весь словарь';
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
  /** Скролл-контейнер страницы (`.main-area`) — для возврата из под-видов. */
  scrollContainerRef?: React.RefObject<HTMLElement | null>;
}

export function SettingsPage({
  onAuthError,
  onThemeModeChange,
  onManageModels,
  scrollContainerRef,
}: SettingsPageProps) {
  const [settings, setSettings] = useState<Settings | null>(null);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [asrModels, setAsrModels] = useState<ModelItem[]>([]);
  const [allModels, setAllModels] = useState<ModelItem[]>([]);
  const [diarizeProfiles, setDiarizeProfiles] = useState<DiarizationProfilesResponse | null>(
    null,
  );
  const [glossarySets, setGlossarySets] = useState<GlossarySet[]>([]);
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
  // Позиция прокрутки настроек на момент открытия под-вида: пока открыт
  // редактор, короткий контент клампит scrollTop контейнера в 0, поэтому
  // позицию запоминаем при открытии и возвращаем после обратного рендера.
  const savedScrollTop = useRef<number | null>(null);

  const saveScrollTop = (): void => {
    const container = scrollContainerRef?.current;
    savedScrollTop.current = container ? container.scrollTop : null;
  };

  const openPromptEditor = (): void => {
    let stored: string | null = null;
    try {
      stored = window.sessionStorage.getItem('airec.promptDraft');
    } catch {
      stored = null;
    }
    setPromptDraft(stored ?? settings?.summary_prompt ?? '');
    saveScrollTop();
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

  // «Открыть папку» рядом с путём данных: сервер открывает Проводник
  // (локальное приложение); ошибка — в общую плашку настроек.
  const handleRevealData = async (): Promise<void> => {
    try {
      await revealDataFolder();
    } catch (reason: unknown) {
      if (reason instanceof AuthError) {
        onAuthError();
        return;
      }
      setSaveResult({
        intent: 'error',
        text:
          reason instanceof ApiError
            ? reason.message
            : 'Не удалось открыть папку данных.',
      });
    }
  };

  useEffect(() => {
    if (promptEditorOpen || savedScrollTop.current === null) {
      return;
    }
    const container = scrollContainerRef?.current;
    const top = savedScrollTop.current;
    savedScrollTop.current = null;
    if (!container) {
      return;
    }
    requestAnimationFrame(() => {
      container.scrollTop = top;
    });
  }, [promptEditorOpen, scrollContainerRef]);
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

      const [settingsResult, healthResult, modelsResult, profilesResult, setsResult] =
        await Promise.allSettled([
          getSettings(),
          getHealth(),
          getModels(),
          getDiarizationProfiles(),
          getGlossarySets(),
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

      if (setsResult.status === 'fulfilled') {
        setGlossarySets(setsResult.value.items);
      } else if (setsResult.reason instanceof AuthError) {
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

  // Модель саммари помнится на каждого провайдера: при переключении «Где
  // считать саммари» каждому возвращается его собственное последнее значение,
  // а не наследуется чужое (GGUF-файл не имеет смысла для внешнего сервера,
  // как и имя сетевой модели для встроенного движка).
  const updateLlmModel = (model: string): void => {
    if (!settings) {
      return;
    }
    update({
      llm_model: model,
      llm_model_by_provider: {
        ...(settings.llm_model_by_provider ?? {}),
        [settings.llm_provider]: model,
      },
    });
  };

  const handleProviderChange = (next: string): void => {
    if (!settings || next === settings.llm_provider) {
      return;
    }
    const memory = { ...(settings.llm_model_by_provider ?? {}) };
    memory[settings.llm_provider] = settings.llm_model;
    update({
      llm_provider: next,
      llm_model_by_provider: memory,
      llm_model: memory[next] || 'auto',
    });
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

  // Плавающая плашка сохранения: «Сохранено» прячется само, ошибка держится
  // дольше (до следующей попытки).  Настройки сохраняются без кнопки, поэтому
  // подтверждение должно быть видно из любого места прокрученной страницы.
  useEffect(() => {
    if (autosave !== 'saved' && autosave !== 'error') {
      return;
    }
    const timer = setTimeout(
      () => {
        setAutosave('idle');
      },
      autosave === 'saved' ? 2500 : 6000,
    );
    return () => {
      clearTimeout(timer);
    };
  }, [autosave]);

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
  // Язык распознавания нужен только моделям Multilingual v2: остальные
  // (v4, v3) всегда работают с русским и английским.
  const isMultilingualAsr = currentAsr.includes('multilingual-v2');
  const languageOptions: Array<{ value: string; label: string }> = [
    { value: 'auto', label: 'Определять автоматически' },
    { value: 'ru', label: 'Русский' },
    { value: 'en', label: 'Английский' },
    { value: 'ru-en', label: 'Русский + английский' },
    { value: 'kk', label: 'Казахский' },
    { value: 'ky', label: 'Киргизский' },
    { value: 'uz', label: 'Узбекский' },
    { value: 'be', label: 'Белорусский' },
    { value: 'ba', label: 'Башкирский' },
    { value: 'tt', label: 'Татарский' },
    { value: 'tk', label: 'Туркменский' },
    { value: 'az', label: 'Азербайджанский' },
    { value: 'ka', label: 'Грузинский' },
    { value: 'hy', label: 'Армянский' },
    { value: 'tg', label: 'Таджикский' },
    { value: 'ro', label: 'Румынский' },
    { value: 'de', label: 'Немецкий' },
    { value: 'fr', label: 'Французский' },
    { value: 'es', label: 'Испанский' },
    { value: 'it', label: 'Итальянский' },
    { value: 'pt', label: 'Португальский' },
    { value: 'nl', label: 'Нидерландский' },
    { value: 'pl', label: 'Польский' },
  ];
  const currentLanguage = settings?.asr_language ?? 'auto';
  if (!languageOptions.some((option) => option.value === currentLanguage)) {
    languageOptions.unshift({ value: currentLanguage, label: currentLanguage });
  }

  // VAD-модель: GigaAM VAD — новый детектор из набора GigaAM v4 (точнее
  // отделяет речь от шума); Silero — прежний вариант, остаётся запасным.
  const vadOptions: Array<{ value: string; label: string }> = [
    { value: 'gigaam-vad', label: 'GigaAM VAD (рекомендуется)' },
    { value: 'silero', label: 'Silero VAD' },
  ];
  const currentVad = settings?.vad_model ?? 'gigaam-vad';
  if (currentVad !== '' && !vadOptions.some((option) => option.value === currentVad)) {
    vadOptions.unshift({ value: currentVad, label: currentVad });
  }
  const vadLabel = vadOptions.find((option) => option.value === currentVad)?.label ?? currentVad;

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
  // Человекочитаемые метки провайдеров вместо сырых id («llamacpp-local»…).
  const PROVIDER_LABELS: Record<string, string> = {
    'llamacpp-local': 'На этом компьютере (встроенный движок)',
    ollama: 'Ollama на этом компьютере',
    external: 'Внешний сервер',
  };
  const providerLabel = PROVIDER_LABELS[settings?.llm_provider ?? ''] ?? '';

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
      ? 'Папка с файлом модели: WeSpeaker (.onnx) или PyAnnote (model.onnx).'
      : diarizationValue === 'pyannote-segmentation-3.0'
        ? [
            selectedDiarizationModel?.note ?? 'End-to-end разметка спикеров, до 3 участников.',
            selectedDiarizationModel?.license,
            selectedDiarizationModel?.size_mb ? `${selectedDiarizationModel.size_mb} МБ` : null,
            selectedDiarizationModel?.installed ? 'скачана' : 'скачается при первом запуске',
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
                : 'скачается при первом запуске',
            ]
            .filter(Boolean)
            .join(' · ')
          : 'Модель скачается автоматически при первом запуске.';

  const themeLabel =
    THEME_OPTIONS.find((option) => option.value === settings?.theme)?.label ?? 'Системная';
  const localModelCount = allModels.filter((model) => model.local).length;
  const cachedModelCount = allModels.filter(
    (model) => !model.local && model.location === 'huggingface-cache',
  ).length;

  // Пресеты диаризации зависят от активного движка: pyannote — своя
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
          title="Инструкция для саммари"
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
            Текст инструкции
          </h2>
          <Textarea
            className="prompt-editor-textarea"
            aria-label="Текст инструкции для саммари"
            value={promptDraft}
            placeholder="Например: составляйте саммари от лица руководителя встречи, отдельно выносите риски со сроками и всех упомянутых клиентов."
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
      <PageHeader title="Настройки" subtitle="Изменения применяются и сохраняются сразу" />

      {loading ? (
        <LoadingState label="Загрузка настроек…" />
      ) : loadError !== null || settings === null ? (
        <ErrorState
          title="Настройки недоступны"
          description={loadError ?? 'Приложение не вернуло настройки.'}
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
            <p className="settings-card-sub">Порядок работы с задачами, файлами и уведомлениями.</p>

            <div className="settings-rows">
              <div className="settings-row">
                <div className="settings-row-text">
                  <span className="settings-label">
                    Распознавать файл немедленно при добавлении
                  </span>
                  <span className="settings-hint">
                    Если выключить, файлы добавляются в очередь, но обработка
                    начинается только после нажатия «Распознать».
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
                  <span className="settings-label">Одновременно выполняемых задач</span>
                  <span className="settings-hint">
                    Очередь запускает задачи по порядку; это число — сколько из них
                    может работать в один момент (1 — строго по очереди).
                  </span>
                </div>
                <div className="settings-control settings-control-num">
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
                  <span className="settings-label">Хранить извлечённое аудио</span>
                  <span className="settings-hint">
                    Копия звуковой дорожки из mp3/mp4 остаётся в папке задачи
                    после распознавания (по умолчанию удаляется).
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
                  <span className="settings-label">Уведомления</span>
                  <span className="settings-hint">
                    Уведомления Windows с кнопками «Открыть результат» и «Открыть папку».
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

              {isMultilingualAsr ? (
                <div className="settings-row">
                  <div className="settings-row-text">
                    <span className="settings-label">Язык записи</span>
                    <span className="settings-hint">
                      Для GigaAM Multilingual v2: один язык, пара (например
                      «русский + английский») или автоопределение.
                    </span>
                  </div>
                  <div className="settings-control settings-control-model">
                    <Dropdown
                      aria-label="Язык записи"
                      value={
                        languageOptions.find((option) => option.value === currentLanguage)
                          ?.label ?? currentLanguage
                      }
                      selectedOptions={[settings.asr_language]}
                      onOptionSelect={(_event, data) => {
                        if (data.optionValue !== undefined) {
                          update({ asr_language: data.optionValue });
                        }
                      }}
                    >
                      {languageOptions.map((option) => (
                        <Option key={option.value} value={option.value}>
                          {option.label}
                        </Option>
                      ))}
                    </Dropdown>
                  </div>
                </div>
              ) : null}

              <div className="settings-row">
                <div className="settings-row-text">
                  <span className="settings-label">Нарезка по сегментам (VAD)</span>
                  <span className="settings-hint">
                    Длинные записи делятся по паузам речи перед распознаванием.
                    Пауза, порог речи и отступ берутся из выбранного пресета.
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

              {settings.vad_enabled ? (
                <>
                  <div className="settings-row">
                    <div className="settings-row-text">
                      <span className="settings-label">Модель VAD</span>
                      <span className="settings-hint">
                        GigaAM VAD точнее отделяет речь от шума и музыки — длинные
                        записи распознаются лучше. Если модель недоступна,
                        автоматически используется Silero.
                      </span>
                    </div>
                    <div className="settings-control settings-control-model">
                      <Dropdown
                        aria-label="Модель VAD"
                        value={vadLabel}
                        selectedOptions={[settings.vad_model]}
                        onOptionSelect={(_event, data) => {
                          if (data.optionValue !== undefined) {
                            update({ vad_model: data.optionValue });
                          }
                        }}
                      >
                        {vadOptions.map((option) => (
                          <Option key={option.value} value={option.value}>
                            {option.label}
                          </Option>
                        ))}
                      </Dropdown>
                    </div>
                  </div>

                  <div className="settings-row">
                    <div className="settings-row-text">
                      <span className="settings-label">Максимальная длина сегмента</span>
                      <span className="settings-hint">
                        От 5 до 120 секунд. Слишком длинные сегменты распознаются хуже.
                      </span>
                    </div>
                    <div className="settings-control settings-control-num">
                      <Input
                        type="number"
                        min={5}
                        max={120}
                        aria-label="Максимальная длина сегмента, секунды"
                        value={String(settings.vad_max_segment_s)}
                        onChange={(_event, data) => {
                          const parsed = Number.parseInt(data.value, 10);
                          if (Number.isFinite(parsed)) {
                            update({ vad_max_segment_s: Math.min(120, Math.max(5, parsed)) });
                          }
                        }}
                      />
                    </div>
                  </div>
                </>
              ) : null}

              <div className="settings-row">
                <div className="settings-row-text">
                  <span className="settings-label">Потоки процессора</span>
                  <span className="settings-hint">
                    0 — автоматически (все ядра). Ограничение полезно, чтобы
                    распознавание не занимало весь компьютер.
                  </span>
                </div>
                <div className="settings-control settings-control-num">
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
              Определяет по голосу, кто говорит, и помечает каждую реплику именем
              спикера. Модель (25–115 МБ) выбирается ниже и скачается автоматически
              при первом использовании.
            </p>

            <div className="settings-rows">
              <div className="settings-row">
                <div className="settings-row-text">
                  <span className="settings-label">
                    Автоматически запускать разбор по спикерам
                  </span>
                  <span className="settings-hint">
                    Помечать сегменты именами спикеров (Спикер 1, Спикер 2…). Если
                    выключено, разбор можно запустить кнопкой на странице задачи.
                  </span>
                </div>
                <div className="settings-control">
                  <Switch
                    aria-label="Автоматически запускать разбор по спикерам"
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
                  <div className="settings-control settings-control-wide">
                    <Input
                      className="settings-input-wide"
                      aria-label="Папка с моделью диаризации"
                      value={settings.diarize_model_path}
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
                  <span className="settings-label">Пресет</span>
                  <span className="settings-hint">
                    Набор настроек под тип записи: совещание, интервью или
                    конференция. Правки в файле пресетов применяются без
                    перезапуска.
                  </span>
                </div>
                <div className="settings-control settings-control-model">
                  <Dropdown
                    aria-label="Пресет диаризации"
                    value={profileLabel}
                    selectedOptions={[profileValue]}
                    disabled={profileGroups.length === 0}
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
              Саммари (краткое содержание)
            </h2>
            <p className="settings-card-sub">
              Саммари и ответы на вопросы по расшифровке. Считается на этом
              компьютере (llama.cpp или Ollama) или на внешнем сервере в сети.
            </p>

            <div className="settings-rows">
              <div className="settings-row">
                <div className="settings-row-text">
                  <span className="settings-label">Автоматически запускать суммаризацию</span>
                  <span className="settings-hint">
                    После успешного распознавания сразу готовить саммари. Нужно,
                    чтобы провайдер и модель были выбраны.
                  </span>
                </div>
                <div className="settings-control">
                  <Switch
                    aria-label="Автоматически запускать суммаризацию"
                    checked={settings.summarize_enabled}
                    onChange={(_event, data) => {
                      update({ summarize_enabled: data.checked });
                    }}
                  />
                </div>
              </div>

              <div className="settings-row">
                <div className="settings-row-text">
                  <span className="settings-label">Где считать саммари</span>
                  <span className="settings-hint">
                    Встроенный движок и Ollama работают на этом компьютере;
                    «Внешний сервер» — сервер с моделями в вашей сети.
                  </span>
                </div>
                <div className="settings-control settings-control-model">
                  <Dropdown
                    aria-label="Где считать саммари"
                    value={providerLabel}
                    selectedOptions={[settings.llm_provider]}
                    onOptionSelect={(_event, data) => {
                      if (data.optionValue !== undefined) {
                        handleProviderChange(data.optionValue);
                      }
                    }}
                  >
                    <Option key="llamacpp-local" value="llamacpp-local">
                      На этом компьютере (встроенный движок)
                    </Option>
                    <Option key="ollama" value="ollama">
                      Ollama на этом компьютере
                    </Option>
                    <Option key="external" value="external">
                      Внешний сервер
                    </Option>
                  </Dropdown>
                </div>
              </div>

              {settings.llm_provider === 'llamacpp-local' ? (
                <div className="settings-row">
                  <div className="settings-row-text">
                    <span className="settings-label">Путь к программе саммари</span>
                    <span className="settings-hint">
                      Необязательно. Файл llama-server.exe или папка с ним. Если пусто,
                      используется программа, скачанная в менеджере моделей.
                    </span>
                  </div>
                  <div className="settings-control settings-control-wide">
                    <Input
                      className="settings-input-wide"
                      aria-label="Путь к программе саммари"
                      value={settings.llm_server_path}
                      placeholder="Например, D:\llama.cpp\llama-server.exe"
                      onChange={(_event, data) => {
                        update({ llm_server_path: data.value });
                      }}
                    />
                  </div>
                </div>
              ) : null}

              {settings.llm_provider === 'llamacpp-local' ? (
                <div className="settings-row">
                  <div className="settings-row-text">
                    <span className="settings-label">Устройство вычислений</span>
                    <span className="settings-hint">
                      {settings.llm_device === 'vulkan'
                        ? 'Саммари считается на видеокарте. Модуль для видеокарты (~37 МБ) скачается при первом запуске.'
                        : 'На видеокарте саммари считается в разы быстрее — подойдёт и встроенная графика. Модуль скачается при первом запуске.'}
                    </span>
                  </div>
                  <div className="settings-control settings-control-wide">
                    <Dropdown
                      aria-label="Устройство вычислений саммари"
                      value={settings.llm_device === 'vulkan' ? 'Видеокарта' : 'Процессор'}
                      selectedOptions={[settings.llm_device === 'vulkan' ? 'vulkan' : 'cpu']}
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
                        Процессор
                      </Option>
                      <Option key="vulkan" value="vulkan">
                        Видеокарта
                      </Option>
                    </Dropdown>
                  </div>
                </div>
              ) : null}

              {settings.llm_provider === 'llamacpp-local' &&
              settings.llm_device === 'vulkan' &&
              llmDevices.length > 0 ? (
                <div className="settings-row">
                  <div className="settings-row-text">
                    <span className="settings-label">Видеоадаптер</span>
                    <span className="settings-hint">
                      Авто — программа сама выберет самый быстрый адаптер.
                    </span>
                  </div>
                  <div className="settings-control settings-control-wide">
                    <Dropdown
                      aria-label="Видеоадаптер для саммари"
                      value={
                        settings.llm_gpu_device === ''
                          ? 'Авто'
                          : llmDevices.find((d) => d.id === settings.llm_gpu_device)?.name ??
                            settings.llm_gpu_device
                      }
                      selectedOptions={[settings.llm_gpu_device]}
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

              {settings.llm_provider === 'llamacpp-local' && settings.llm_device === 'vulkan' ? (
                <div className="settings-row">
                  <div className="settings-row-text">
                    <span className="settings-label">Слои модели на видеокарте</span>
                    <span className="settings-hint">
                      99 — вся модель на видеокарте. Меньше — часть считается
                      на процессоре (помогает при нехватке видеопамяти).
                    </span>
                  </div>
                  <div className="settings-control settings-control-num">
                    <Input
                      type="number"
                      min={0}
                      max={99}
                      aria-label="Слои модели на видеокарте"
                      value={String(settings.llm_gpu_layers)}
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

              {usesHttpLlm ? (
                <div className="settings-row">
                  <div className="settings-row-text">
                    <span className="settings-label">Адрес сервера</span>
                    <span className="settings-hint">
                      Сервер с языковыми моделями в вашей сети:
                      http://127.0.0.1:11434 (Ollama на этом компьютере) или адрес
                      другого компьютера, например http://192.168.1.10:8000.
                    </span>
                  </div>
                  <div className="settings-control settings-control-wide">
                    <Input
                      className="settings-input-wide"
                      aria-label="Адрес сервера саммари"
                      value={settings.external_llm_base_url}
                      placeholder="http://127.0.0.1:11434"
                      onChange={(_event, data) => {
                        update({ external_llm_base_url: data.value });
                      }}
                    />
                  </div>
                </div>
              ) : null}

              {isExternalLlm ? (
                <div className="settings-row">
                  <div className="settings-row-text">
                    <span className="settings-label">Ключ доступа</span>
                    <span className="settings-hint">
                      Если сервер требует ключ (например, токен доступа).
                    </span>
                  </div>
                  <div className="settings-control settings-control-wide">
                    <Input
                      type="password"
                      aria-label="Ключ доступа"
                      value={settings.external_llm_api_key}
                      placeholder="••••••••"
                      onChange={(_event, data) => {
                        update({ external_llm_api_key: data.value });
                      }}
                    />
                  </div>
                </div>
              ) : null}

              {usesHttpLlm ? (
                <div className="settings-row">
                  <div className="settings-row-text">
                    <span className="settings-label">Проверить доступ</span>
                    <span className="settings-hint">
                      Запрашивает список моделей у сервера; найденные можно
                      выбрать в пункте «Модель саммари» ниже.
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
                  <div className="settings-control">
                    <Button
                      icon={<ArrowClockwiseRegular />}
                      disabled={externalCheck.status === 'checking'}
                      onClick={handleExternalCheck}
                    >
                      {externalCheck.status === 'checking' ? 'Проверка…' : 'Проверить'}
                    </Button>
                  </div>
                </div>
              ) : null}

              <div className="settings-row">
                <div className="settings-row-text">
                  <span className="settings-label">Модель саммари</span>
                  <span className="settings-hint">
                    {settings.llm_provider === 'ollama'
                      ? 'Модели, уже установленные в Ollama.'
                      : settings.llm_provider === 'external'
                        ? 'Имя модели на внешнем сервере.'
                        : 'Модель для встроенного движка.'}
                  </span>
                  {llmModelMismatch ? (
                    <MessageBar intent="warning" className="settings-warning">
                      <MessageBarBody>
                        {settings.llm_provider === 'ollama' ? (
                          <>
                            В Ollama нет модели с именем файла «{currentLlm}» — запросы
                            будут возвращать ошибку. Скачанные файлы моделей (например
                            T-lite) работают с вариантом «На этом компьютере
                            (встроенный движок)». Для Ollama выберите модель из списка
                            или установите её командой ollama run
                            t-tech/T-lite-it-2.1.
                          </>
                        ) : (
                          <>
                            «{currentLlm}» — имя локального GGUF-файла, а внешнему
                            серверу нужно имя модели. Нажмите «Проверить доступ» и
                            выберите модель из найденных.
                          </>
                        )}
                      </MessageBarBody>
                    </MessageBar>
                  ) : null}
                </div>
                <div className="settings-control settings-control-model">
                  {isExternalLlm ? (
                    // Один контрол: свободный Combobox — можно выбрать модель из
                    // найденных после «Проверить доступ» и можно вписать свою.
                    <Combobox
                      className="settings-input-wide"
                      aria-label="Модель саммари"
                      freeform
                      value={settings.llm_model}
                      selectedOptions={[settings.llm_model]}
                      placeholder="например bonsai-2.5:27b-mtp"
                      onOptionSelect={(_event, data) => {
                        const next = data.optionValue ?? data.optionText ?? '';
                        if (next) {
                          updateLlmModel(next);
                        }
                      }}
                      onChange={(event) => {
                        updateLlmModel(event.target.value);
                      }}
                    >
                      {externalCheck.status === 'ok'
                        ? (externalCheck.models ?? []).map((modelId) => (
                            <Option key={modelId} value={modelId}>
                              {modelId}
                            </Option>
                          ))
                        : null}
                    </Combobox>
                  ) : (
                    <Dropdown
                      aria-label="Модель саммари"
                      value={llmLabel}
                      selectedOptions={[currentLlm]}
                      onOptionSelect={(_event, data) => {
                        if (data.optionValue !== undefined) {
                          updateLlmModel(data.optionValue);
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

              {usesHttpLlm ? (
                <div className="settings-row">
                  <div className="settings-row-text">
                    <span className="settings-label">Ожидание ответа</span>
                    <span className="settings-hint">
                      Сколько секунд ждать ответа от сервера (30–3600).
                      Саммари длинной записи может готовиться несколько минут.
                    </span>
                  </div>
                  <div className="settings-control settings-control-num">
                    <Input
                      type="number"
                      min={30}
                      max={3600}
                      aria-label="Ожидание ответа сервера, секунды"
                      value={String(settings.external_llm_timeout_s)}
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
              ) : null}

              {usesHttpLlm ? (
                <div className="settings-row">
                  <div className="settings-row-text">
                    <span className="settings-label">Дополнительные параметры запроса (JSON)</span>
                    <span className="settings-hint">
                      Дополнительные настройки модели в формате JSON. Пусто —
                      не используются.
                    </span>
                  </div>
                  <div className="settings-control settings-control-wide">
                    <Input
                      className="settings-input-wide"
                      aria-label="Дополнительные параметры запроса, JSON"
                      value={settings.external_llm_extra_body}
                      placeholder='{"reasoning_effort": "low"}'
                      onChange={(_event, data) => {
                        update({ external_llm_extra_body: data.value });
                      }}
                    />
                  </div>
                </div>
              ) : null}

              {settings.llm_provider === 'llamacpp-local' ? (
                <div className="settings-row">
                  <div className="settings-row-text">
                    <span className="settings-label">Размер контекста</span>
                    <span className="settings-hint">
                      Объём текста, который модель видит за раз, в токенах (512–131072).
                    </span>
                  </div>
                  <div className="settings-control settings-control-num">
                    <Input
                      type="number"
                      min={512}
                      max={131072}
                      step={512}
                      aria-label="Размер контекста саммари"
                      value={String(settings.llm_ctx_size)}
                      onChange={(_event, data) => {
                        const parsed = Number.parseInt(data.value, 10);
                        if (Number.isFinite(parsed)) {
                          update({ llm_ctx_size: Math.min(131072, Math.max(512, parsed)) });
                        }
                      }}
                    />
                  </div>
                </div>
              ) : null}

              {settings.llm_provider === 'llamacpp-local' ? (
                <div className="settings-row">
                  <div className="settings-row-text">
                    <span className="settings-label">Потоки процессора</span>
                    <span className="settings-hint">
                      Сколько потоков процессора использовать (0 — автоматически).
                      При работе на видеокарте процессор почти не загружен.
                    </span>
                  </div>
                  <div className="settings-control settings-control-num">
                    <Input
                      type="number"
                      min={0}
                      max={256}
                      step={1}
                      aria-label="Потоки процессора для саммари"
                      value={String(settings.llm_threads)}
                      onChange={(_event, data) => {
                        const parsed = Number.parseInt(data.value, 10);
                        if (Number.isFinite(parsed)) {
                          update({ llm_threads: Math.min(256, Math.max(0, parsed)) });
                        }
                      }}
                    />
                  </div>
                </div>
              ) : null}

              <div className="settings-row settings-row-summary-prompt">
                <div className="settings-row-text">
                  <span className="settings-label">Инструкция для саммари</span>
                  <span className="settings-hint">
                    Дополнительная инструкция для модели: что вынести в саммари,
                    стиль, объём, формат ответа (разделы, списки, таблицы).
                    Пусто — встроенная инструкция со стандартной структурой.
                  </span>
                </div>
                <div className="settings-control settings-control-wide">
                  <Button
                    className="settings-prompt-open"
                    icon={<EditRegular />}
                    onClick={openPromptEditor}
                  >
                    {settings.summary_prompt.trim() === ''
                      ? 'Написать инструкцию'
                      : 'Изменить инструкцию'}
                  </Button>
                </div>
              </div>

              <div className="settings-row">
                <div className="settings-row-text">
                  <span className="settings-label">Словарь терминов</span>
                  <span className="settings-hint">
                    Названия и сокращения, которые подсказываются модели саммари
                    (например, CAD вместо «кад»). Комплекты под узкие темы
                    заводятся на странице словаря.
                  </span>
                </div>
                <div className="settings-control settings-control-glossary">
                  <Dropdown
                    aria-label="Словарь терминов для саммари"
                    value={summaryGlossaryLabel(settings.summary_glossary, glossarySets)}
                    selectedOptions={[settings.summary_glossary]}
                    onOptionSelect={(_event, data) => {
                      if (data.optionValue !== undefined) {
                        update({ summary_glossary: data.optionValue });
                      }
                    }}
                  >
                    <Option key="all" value="all" text="Весь словарь">
                      Весь словарь
                    </Option>
                    <Option key="none" value="none" text="Не использовать">
                      Не использовать
                    </Option>
                    {glossarySets.map((set) => (
                      <Option
                        key={`set:${set.id}`}
                        value={`set:${set.id}`}
                        text={`Комплект «${set.name}»`}
                      >
                        Комплект «{set.name}»
                      </Option>
                    ))}
                  </Dropdown>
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
                  Портативный режим
                </Badge>
              ) : null}
            </div>
            <p className="settings-card-sub">
              Модели, кэш, служебные файлы и результаты. Путь задаётся при
              запуске приложения.
            </p>

            <label className="settings-label data-dir-label" htmlFor="data-dir">
              Папка данных
            </label>
            <div className="data-dir-row">
              <Input
                id="data-dir"
                className="data-dir-input"
                readOnly
                value={health?.data_dir ?? 'Недоступно'}
                title={health?.data_dir}
                contentBefore={<FolderRegular />}
                aria-label="Папка данных"
              />
              <Button
                icon={<FolderOpenRegular />}
                disabled={health === null}
                onClick={() => {
                  void handleRevealData();
                }}
              >
                Открыть папку
              </Button>
            </div>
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
              Скачивание и проверка моделей, прогресс и файлы на диске.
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
        </div>
      )}

      {autosave === 'saved' || autosave === 'error' ? (
        <div
          className={`settings-toast settings-toast-${autosave === 'saved' ? 'saved' : 'error'}`}
          role="status"
          aria-live="polite"
        >
          {autosave === 'saved' ? 'Настройки сохранены' : 'Ошибка сохранения настроек'}
        </div>
      ) : null}
    </>
  );
}
