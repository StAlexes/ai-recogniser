import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type { ReactNode } from 'react';
import {
  Badge,
  Button,
  Dropdown,
  Input,
  MessageBar,
  MessageBarActions,
  MessageBarBody,
  Option,
  ProgressBar,
  Spinner,
} from '@fluentui/react-components';
import {
  ArrowDownloadRegular,
  ArrowRightRegular,
  CheckmarkCircleRegular,
  DismissRegular,
} from '@fluentui/react-icons';
import {
  ApiError,
  AuthError,
  checkExternalLlm,
  downloadModel,
  getModels,
  getSettings,
  putSettings,
} from '../api';
import type { ExternalLlmCheck, ModelItem, Settings } from '../api';

const WIZARD_FLAG = 'airec.wizardDone';

/** Мастер уже завершался (или был пропущен) на этом компьютере. */
export function wizardFlagDone(): boolean {
  try {
    return window.localStorage.getItem(WIZARD_FLAG) === '1';
  } catch {
    return true;
  }
}

export function markWizardDone(): void {
  try {
    window.localStorage.setItem(WIZARD_FLAG, '1');
  } catch {
    // localStorage недоступен — мастер просто покажется снова
  }
}

interface FirstRunWizardProps {
  onAuthError: () => void;
  onClose: () => void;
}

const STEP_TITLES = [
  'Добро пожаловать',
  'Модель распознавания',
  'Диаризация',
  'Саммаризация',
  'Готово',
] as const;

/** Модель уже доступна ядру (папка данных или кэш Hugging Face). */
function isUsable(model: ModelItem | undefined): boolean {
  if (model === undefined) {
    return false;
  }
  return Boolean(model.installed || model.local || model.location === 'huggingface-cache');
}

function formatSizeMb(mb: number | undefined): string {
  if (mb === undefined || !Number.isFinite(mb) || mb <= 0) {
    return '—';
  }
  if (mb >= 1024) {
    return `${(mb / 1024).toFixed(1).replace('.', ',')} ГБ`;
  }
  return `${mb < 10 ? mb.toFixed(1).replace('.', ',') : Math.round(mb)} МБ`;
}

function downloadFailed(model: ModelItem | undefined): boolean {
  const phase = model?.download_progress?.phase?.toLowerCase() ?? '';
  return model?.download_progress?.status === 'error' || phase.startsWith('ошибка');
}

export function FirstRunWizard({ onAuthError, onClose }: FirstRunWizardProps) {
  const [step, setStep] = useState(0);
  const [settings, setSettings] = useState<Settings | null>(null);
  const [models, setModels] = useState<ModelItem[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [starting, setStarting] = useState<Set<string>>(() => new Set());
  // Локальный llama.cpp: очередь «среда → модель», следующий запуск по опросу
  const llmQueue = useRef<string[]>([]);
  const [llmQueueLen, setLlmQueueLen] = useState(0);

  // Внешний сервер: черновик подключения
  const [baseUrl, setBaseUrl] = useState('');
  const [apiKey, setApiKey] = useState('');
  const [checking, setChecking] = useState(false);
  const [check, setCheck] = useState<ExternalLlmCheck | null>(null);

  const finish = useCallback((): void => {
    markWizardDone();
    onClose();
  }, [onClose]);

  useEffect(() => {
    let cancelled = false;
    getSettings()
      .then((loaded) => {
        if (!cancelled) {
          setSettings(loaded);
          setBaseUrl(loaded.external_llm_base_url);
        }
      })
      .catch((reason: unknown) => {
        if (!cancelled && reason instanceof AuthError) {
          onAuthError();
        }
      });
    return () => {
      cancelled = true;
    };
  }, [onAuthError]);

  // Опрос каталога: двигает прогресс скачиваний и очередь llama.cpp
  useEffect(() => {
    const load = async (): Promise<void> => {
      try {
        const response = await getModels();
        setModels(response.items);
        setError(null);
      } catch (reason: unknown) {
        if (reason instanceof AuthError) {
          onAuthError();
        }
      }
    };
    void load();
    const timer = window.setInterval(() => {
      void load();
    }, 2000);
    return () => {
      window.clearInterval(timer);
    };
  }, [onAuthError]);

  const byId = useMemo(() => {
    const map = new Map<string, ModelItem>();
    for (const model of models) {
      map.set(model.id, model);
    }
    return map;
  }, [models]);

  const asrModel = byId.get(settings?.asr_model ?? '');
  const diarizeModel = byId.get('pyannote-segmentation-3.0');
  const runtimeId =
    settings?.llm_device === 'vulkan' ? 'llama-server-vulkan-x64' : 'llama-server-cpu-x64';
  const ggufId =
    settings?.llm_model && settings.llm_model !== 'auto' && byId.has(settings.llm_model)
      ? settings.llm_model
      : 'qwen3-4b-q4_k_m';

  // Когда текущая позиция очереди скачана — запускаем следующую
  useEffect(() => {
    if (llmQueueLen === 0) {
      return;
    }
    const head = llmQueue.current[0];
    if (head === undefined) {
      return;
    }
    if (isUsable(byId.get(head))) {
      llmQueue.current.shift();
      const next = llmQueue.current[0];
      if (next === undefined) {
        setLlmQueueLen(0);
        void applyLocalLlmSettings();
      } else {
        void startDownload(next);
      }
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [byId, llmQueueLen]);

  const startDownload = useCallback(
    async (modelId: string): Promise<void> => {
      setError(null);
      setStarting((current) => new Set(current).add(modelId));
      try {
        await downloadModel(modelId);
      } catch (reason: unknown) {
        setStarting((current) => {
          const next = new Set(current);
          next.delete(modelId);
          return next;
        });
        if (reason instanceof AuthError) {
          onAuthError();
          return;
        }
        setError(
          reason instanceof ApiError
            ? reason.message
            : `Не удалось начать скачивание «${byId.get(modelId)?.title ?? modelId}».`,
        );
      }
    },
    [byId, onAuthError],
  );

  const applyLocalLlmSettings = useCallback(async (): Promise<void> => {
    if (settings === null) {
      return;
    }
    try {
      const updated = await putSettings({
        ...settings,
        llm_provider: 'llamacpp-local',
        llm_model: ggufId,
        summarize_enabled: true,
      });
      setSettings(updated);
    } catch (reason: unknown) {
      if (reason instanceof AuthError) {
        onAuthError();
        return;
      }
      setError(
        reason instanceof ApiError ? reason.message : 'Не удалось сохранить настройки.',
      );
    }
  }, [ggufId, onAuthError, settings]);

  const downloadLocalLlm = useCallback((): void => {
    if (settings === null) {
      return;
    }
    const queue = [runtimeId, ggufId].filter((id) => !isUsable(byId.get(id)));
    if (queue.length === 0) {
      void applyLocalLlmSettings();
      return;
    }
    llmQueue.current = queue;
    setLlmQueueLen(queue.length);
    void startDownload(queue[0] as string);
  }, [applyLocalLlmSettings, byId, ggufId, runtimeId, settings, startDownload]);

  const checkExternal = useCallback(async (): Promise<void> => {
    if (settings === null) {
      return;
    }
    setChecking(true);
    setCheck(null);
    setError(null);
    try {
      const updated = await putSettings({
        ...settings,
        llm_provider: 'external',
        external_llm_base_url: baseUrl.trim(),
        external_llm_api_key: apiKey.trim(),
      });
      setSettings(updated);
      const result = await checkExternalLlm();
      setCheck(result);
    } catch (reason: unknown) {
      if (reason instanceof AuthError) {
        onAuthError();
      } else {
        setCheck({
          ok: false,
          error:
            reason instanceof ApiError ? reason.message : 'Не удалось проверить доступ.',
        });
      }
    } finally {
      setChecking(false);
    }
  }, [apiKey, baseUrl, onAuthError, settings]);

  const pickExternalModel = useCallback(
    async (model: string): Promise<void> => {
      if (settings === null) {
        return;
      }
      try {
        const updated = await putSettings({
          ...settings,
          llm_provider: 'external',
          llm_model: model,
          summarize_enabled: true,
        });
        setSettings(updated);
        setCheck({ ok: true, models: check?.models, base_url: check?.base_url });
      } catch (reason: unknown) {
        if (reason instanceof AuthError) {
          onAuthError();
        }
      }
    },
    [check, onAuthError, settings],
  );

  const externalConfigured =
    check?.ok === true && settings?.llm_model !== undefined && settings.llm_model !== 'auto';

  const renderModelRow = (model: ModelItem | undefined): ReactNode => {
    if (model === undefined) {
      return <p className="wizard-model-missing">Модель не найдена в каталоге.</p>;
    }
    const usable = isUsable(model);
    const failed = downloadFailed(model);
    const progress = model.download_progress;
    const busy =
      !usable && (starting.has(model.id) || (progress !== null && progress !== undefined && !failed));
    return (
      <div className="wizard-model">
        <div className="wizard-model-head">
          <span className="wizard-model-title">{model.title}</span>
          <Badge appearance="tint" color={usable ? 'success' : 'subtle'} size="small">
            {usable ? 'Установлена' : 'Не установлена'}
          </Badge>
        </div>
        <p className="wizard-model-meta">
          {formatSizeMb(model.size_mb ?? (model.size_bytes ? model.size_bytes / (1024 * 1024) : undefined))}
          {model.purpose ? ` · ${model.purpose}` : ''}
        </p>
        {model.note ? <p className="wizard-model-note">{model.note}</p> : null}
        {!usable && progress !== null && progress !== undefined ? (
          <div className="wizard-progress" data-failed={failed ? 'true' : 'false'}>
            <ProgressBar value={failed ? 1 : Math.max(0, Math.min(progress.value, 1))} thickness="medium" />
            <span className="wizard-progress-text">
              {failed ? progress.phase : `${progress.phase} · ${Math.round(progress.value * 100)}%`}
            </span>
          </div>
        ) : null}
        {!usable ? (
          <Button
            appearance="primary"
            icon={busy ? <Spinner size="tiny" /> : <ArrowDownloadRegular />}
            disabled={busy || !model.url}
            onClick={() => {
              void startDownload(model.id);
            }}
          >
            {failed ? 'Повторить' : busy ? 'Скачивание…' : 'Скачать модель'}
          </Button>
        ) : (
          <div className="wizard-ok-line">
            <CheckmarkCircleRegular /> Модель готова к работе
          </div>
        )}
      </div>
    );
  };

  const canContinue = (): boolean => {
    if (step === 1) {
      // Модели нет в каталоге (нестандартный id) — ядро скачает её само с HF.
      return asrModel === undefined || isUsable(asrModel);
    }
    return true;
  };

  return (
    <section className="wizard" aria-labelledby="wizard-title">
      <div className="wizard-card surface">
        <div className="wizard-head">
          <h1 id="wizard-title" className="wizard-title">
            Первый запуск
          </h1>
          <span className="wizard-steps">
            {STEP_TITLES.map((title, index) => (
              <span
                key={title}
                className="wizard-step-dot"
                data-state={index === step ? 'current' : index < step ? 'done' : 'todo'}
              >
                {title}
              </span>
            ))}
          </span>
          <Button
            appearance="subtle"
            size="small"
            icon={<DismissRegular />}
            onClick={finish}
          >
            Пропустить всё
          </Button>
        </div>

        {error !== null ? (
          <MessageBar intent="error" className="wizard-notice">
            <MessageBarBody>{error}</MessageBarBody>
            <MessageBarActions
              containerAction={
                <Button
                  appearance="transparent"
                  icon={<DismissRegular />}
                  aria-label="Скрыть ошибку"
                  onClick={() => {
                    setError(null);
                  }}
                />
              }
            />
          </MessageBar>
        ) : null}

        {step === 0 ? (
          <div className="wizard-body">
            <p>
              AI Recogniser переводит аудио и видео в текст: распознаёт речь моделью
              GigaAM, при желании определяет, кто говорит (диаризация), и делает
              саммари локальной или внешней нейросетью.
            </p>
            <p className="wizard-hint">
              Всё работает локально на этом компьютере. Мастер поможет скачать то, что
              нужно: шаги 2–4 необязательны, пропустить можно в любой момент.
            </p>
            <div className="wizard-actions">
              <Button appearance="primary" icon={<ArrowRightRegular />} onClick={() => setStep(1)}>
                Начать настройку
              </Button>
            </div>
          </div>
        ) : null}

        {step === 1 ? (
          <div className="wizard-body">
            <p>
              Модель распознавания — главный компонент: без неё файлы не
              расшифровываются. Выбрана <strong>{settings?.asr_model ?? '…'}</strong>,
              изменить можно позже в настройках.
            </p>
            {renderModelRow(asrModel)}
            <div className="wizard-actions">
              <Button
                appearance="primary"
                disabled={!canContinue()}
                icon={<ArrowRightRegular />}
                onClick={() => setStep(2)}
              >
                Далее
              </Button>
            </div>
          </div>
        ) : null}

        {step === 2 ? (
          <div className="wizard-body">
            <p>
              Диаризация помечает реплики именами спикеров («Спикер 1», «Спикер 2»…).
              По умолчанию выключена — модель можно скачать сейчас, а включить в
              настройках, когда понадобится.
            </p>
            {renderModelRow(diarizeModel)}
            <div className="wizard-actions">
              <Button appearance="primary" icon={<ArrowRightRegular />} onClick={() => setStep(3)}>
                Далее
              </Button>
            </div>
          </div>
        ) : null}

        {step === 3 ? (
          <div className="wizard-body">
            <p>
              Саммаризация составляет краткое содержание расшифровки. Настройте сейчас
              или пропустите — включить можно в любой момент.
            </p>

            <div className="wizard-llm-options">
              <div className="wizard-llm-option">
                <h3>Пропустить</h3>
                <p>Саммари останется выключенным.</p>
              </div>
              <div className="wizard-llm-option">
                <h3>Внешний сервер</h3>
                <p>
                  Сервер с языковой моделью в вашей сети — например, Ollama на другом
                  компьютере. Адрес вида http://192.168.1.10:8000.
                </p>
                <div className="wizard-llm-fields">
                  <Input
                    aria-label="Адрес внешнего сервера"
                    placeholder="http://192.168.1.10:8000"
                    value={baseUrl}
                    onChange={(_event, data) => setBaseUrl(data.value)}
                  />
                  <Input
                    aria-label="Ключ доступа (если требуется)"
                    placeholder="Ключ доступа (если требуется)"
                    value={apiKey}
                    onChange={(_event, data) => setApiKey(data.value)}
                  />
                  <Button
                    appearance="secondary"
                    disabled={checking || baseUrl.trim() === ''}
                    icon={checking ? <Spinner size="tiny" /> : undefined}
                    onClick={() => {
                      void checkExternal();
                    }}
                  >
                    Проверить и сохранить
                  </Button>
                </div>
                {check !== null && !check.ok ? (
                  <MessageBar intent="error" className="wizard-notice">
                    <MessageBarBody>{check.error ?? 'Сервер недоступен.'}</MessageBarBody>
                  </MessageBar>
                ) : null}
                {check?.ok === true && check.models ? (
                  <div className="wizard-llm-fields">
                    <Dropdown
                      aria-label="Модель для саммари"
                      placeholder={externalConfigured ? settings?.llm_model : 'Выберите модель'}
                      value={externalConfigured ? settings?.llm_model : undefined}
                      selectedOptions={externalConfigured ? [settings?.llm_model ?? ''] : []}
                      onOptionSelect={(_event, data) => {
                        if (data.optionValue !== undefined) {
                          void pickExternalModel(data.optionValue);
                        }
                      }}
                    >
                      {check.models.map((model) => (
                        <Option key={model} value={model}>
                          {model}
                        </Option>
                      ))}
                    </Dropdown>
                    {externalConfigured ? (
                      <div className="wizard-ok-line">
                        <CheckmarkCircleRegular /> Саммари будет работать через внешний сервер
                      </div>
                    ) : null}
                  </div>
                ) : null}
              </div>
              <div className="wizard-llm-option">
                <h3>На этом компьютере (llama.cpp)</h3>
                <p>
                  Скачает программу для саммари и компактную модель (≈3 ГБ) — саммари
                  считается на этом компьютере без интернета.
                </p>
                <Button
                  appearance="secondary"
                  disabled={llmQueueLen > 0}
                  icon={llmQueueLen > 0 ? <Spinner size="tiny" /> : <ArrowDownloadRegular />}
                  onClick={downloadLocalLlm}
                >
                  {llmQueueLen > 0 ? `Скачивание (${llmQueueLen})…` : 'Скачать программу и модель'}
                </Button>
                {llmQueueLen > 0 ? renderModelRow(byId.get(llmQueue.current[0] ?? '')) : null}
                {llmQueueLen === 0 && settings?.summarize_enabled && settings.llm_provider === 'llamacpp-local' ? (
                  <div className="wizard-ok-line">
                    <CheckmarkCircleRegular /> Саммари будет работать локально
                  </div>
                ) : null}
              </div>
            </div>

            <div className="wizard-actions">
              <Button appearance="primary" icon={<ArrowRightRegular />} onClick={() => setStep(4)}>
                Далее
              </Button>
            </div>
          </div>
        ) : null}

        {step === 4 ? (
          <div className="wizard-body">
            <p>Всё готово! Добавьте первый файл — например mp3 или mp4 — в очередь.</p>
            <p className="wizard-hint">
              Небольшая программа для чтения mp3 и видео (~81 МБ) скачается автоматически
              при первой записи. Диаризацию и саммари можно включить в настройках.
            </p>
            <div className="wizard-actions">
              <Button appearance="primary" onClick={finish}>
                Перейти к очереди
              </Button>
            </div>
          </div>
        ) : null}
      </div>
    </section>
  );
}
