import { useEffect, useRef, useState } from 'react';
import type { ChangeEvent } from 'react';
import {
  Badge,
  Button,
  MessageBar,
  MessageBarActions,
  MessageBarBody,
  Spinner,
} from '@fluentui/react-components';
import {
  DismissRegular,
  FolderOpenRegular,
  HistoryRegular,
  InfoRegular,
  MusicNote2Regular,
  PlayRegular,
  ShieldCheckmarkRegular,
  SparkleRegular,
  VideoRegular,
} from '@fluentui/react-icons';
import {
  addJobsFromPaths,
  AuthError,
  cancelJob,
  getJobs,
  getSettings,
  retryJob,
  revealJobFolder,
  startJob,
  uploadJob,
} from '../api';
import type { JobSummary } from '../api';
import { Dropzone } from '../components/Dropzone';
import { InfoCard } from '../components/InfoCard';
import { PageHeader } from '../components/PageHeader';
import { LoadingState } from '../components/PageState';
import {
  addFilesViaBridge,
  hasDesktopBridge,
  openResultFolder,
  takeDroppedPaths,
  watchDroppedFiles,
} from '../desktop';
import { formatBytes, pluralFiles } from '../format';
import {
  describeError,
  extensionOf,
  formatDate,
  formatDuration,
  isActive,
  jobElapsedSeconds,
  StageProgress,
  statusColor,
  statusLabel,
} from '../jobUtils';

const ACCEPTED_EXTENSIONS = new Set([
  'mp3',
  'mp4',
  'm4a',
  'wav',
  'flac',
  'ogg',
  'opus',
  'wmv',
  'mkv',
  'mov',
  'webm',
  'avi',
]);

const VIDEO_EXTENSIONS = new Set(['mp4', 'mkv', 'mov', 'webm', 'avi', 'wmv']);

const ACCEPT_ATTRIBUTE = Array.from(ACCEPTED_EXTENSIONS)
  .map((extension) => `.${extension}`)
  .join(',');

interface SelectedFile {
  id: string;
  file: File;
  /** Полный путь исходника (native dialog / drop в десктопе), иначе "". */
  path: string;
  name: string;
  size: number;
  kind: 'audio' | 'video';
}

interface QueuePageProps {
  onAuthError: () => void;
  onOpenJob: (jobId: string) => void;
}

export function QueuePage({ onAuthError, onOpenJob }: QueuePageProps) {
  // В браузере (серверный режим) «Папка» открыла бы папку на сервере.
  const desktop = hasDesktopBridge();
  const [files, setFiles] = useState<SelectedFile[]>([]);
  const [jobs, setJobs] = useState<JobSummary[]>([]);
  const [loading, setLoading] = useState(true);
  const [pollError, setPollError] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [rejectedCount, setRejectedCount] = useState(0);
  const [recognizeImmediately, setRecognizeImmediately] = useState(true);
  const [now, setNow] = useState(() => Date.now());
  const inputRef = useRef<HTMLInputElement>(null);
  const nextId = useRef(0);
  const uploadingRef = useRef(false);

  const refreshJobs = async (initial = false): Promise<void> => {
    try {
      const response = await getJobs();
      setJobs(response.items);
      setPollError(false);
    } catch (reason: unknown) {
      if (reason instanceof AuthError) {
        onAuthError();
        return;
      }
      if (initial) {
        setPollError(true);
      }
    } finally {
      if (initial) {
        setLoading(false);
      }
    }
  };

  useEffect(() => {
    let cancelled = false;
    getSettings()
      .then((settings) => {
        if (!cancelled) {
          setRecognizeImmediately(settings.recognize_immediately);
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

  useEffect(() => {
    void refreshJobs(true);
    return undefined;
  }, []); // eslint-disable-line react-hooks/exhaustive-deps

  // В десктопе shell отдаёт полные пути файлов, брошенных в окно
  // (WebView2 скрывает их от JS).  Достаточно попросить один раз.
  useEffect(() => {
    if (hasDesktopBridge()) {
      void watchDroppedFiles();
    }
  }, []);

  const hasActive = jobs.some(
    (job) =>
      isActive(job.status) ||
      job.stages?.summary?.status === 'running' ||
      job.stages?.recognition?.status === 'running' ||
      job.stages?.diarization?.status === 'running',
  );

  useEffect(() => {
    if (!hasActive) {
      return;
    }
    setNow(Date.now());
    const timer = window.setInterval(() => {
      setNow(Date.now());
    }, 1000);
    return () => {
      window.clearInterval(timer);
    };
  }, [hasActive]);

  // Список задач обновляется всегда: пока есть активные задачи — часто,
  // в простое — реже.  Так задача, добавленная через контекстное меню
  // Explorer, появляется в открытой очереди без действий пользователя.
  useEffect(() => {
    const timer = window.setInterval(() => {
      if (!document.hidden) {
        void refreshJobs();
      }
    }, hasActive ? 1200 : 4000);
    return () => {
      window.clearInterval(timer);
    };
  }, [hasActive]); // eslint-disable-line react-hooks/exhaustive-deps

  const openPicker = (): void => {
    inputRef.current?.click();
  };

  const uploadBatch = async (
    batch: SelectedFile[],
    startAfterUpload: boolean,
  ): Promise<void> => {
    if (batch.length === 0 || uploadingRef.current) {
      return;
    }
    uploadingRef.current = true;
    setUploading(true);
    setError(null);
    setNotice(`Добавление файлов: ${batch.length}…`);
    const uploadedIds = new Set<string>();
    const jobIds: string[] = [];
    let firstError: string | null = null;

    for (const file of batch) {
      try {
        const job = await uploadJob(file.file, undefined, file.path || undefined);
        uploadedIds.add(file.id);
        jobIds.push(job.id);
      } catch (reason: unknown) {
        if (reason instanceof AuthError) {
          onAuthError();
          uploadingRef.current = false;
          setUploading(false);
          return;
        }
        if (firstError === null) {
          firstError = describeError(reason);
        }
      }
    }

    if (startAfterUpload) {
      for (const jobId of jobIds) {
        try {
          await startJob(jobId);
        } catch (reason: unknown) {
          if (reason instanceof AuthError) {
            onAuthError();
            uploadingRef.current = false;
            setUploading(false);
            return;
          }
          if (firstError === null) {
            firstError = describeError(reason);
          }
        }
      }
    }

    setFiles((current) => current.filter((file) => !uploadedIds.has(file.id)));
    uploadingRef.current = false;
    setUploading(false);
    if (firstError !== null) {
      setError(firstError);
    } else if (jobIds.length > 0) {
      setNotice(
        startAfterUpload
          ? 'Файлы добавлены. Обработка запущена.'
          : 'Файлы добавлены. Обработка начинается автоматически.',
      );
    }
    await refreshJobs();
  };

  const addFiles = (incoming: FileList): void => {
    // В десктопе shell хранит соответствие имя → полный путь для последнего
    // drop (WebView2 не отдаёт пути в JS).  В браузере пути нет.
    const droppedPaths = takeDroppedPaths();
    const pathByName = new Map(droppedPaths.map((item) => [item.name, item.path]));
    const accepted: SelectedFile[] = [];
    let rejected = 0;

    for (const file of Array.from(incoming)) {
      const extension = extensionOf(file.name);
      if (!ACCEPTED_EXTENSIONS.has(extension)) {
        rejected += 1;
        continue;
      }
      nextId.current += 1;
      accepted.push({
        id: `file-${nextId.current}`,
        file,
        path: pathByName.get(file.name) ?? '',
        name: file.name,
        size: file.size,
        kind: VIDEO_EXTENSIONS.has(extension) ? 'video' : 'audio',
      });
    }

    if (accepted.length > 0) {
      setNotice(null);
      setError(null);
      if (recognizeImmediately && !uploadingRef.current) {
        void uploadBatch(accepted, false);
      } else {
        setFiles((current) => [...current, ...accepted]);
      }
    }
    setRejectedCount(rejected);
  };

  const addPaths = async (paths: string[]): Promise<void> => {
    if (paths.length === 0) {
      return;
    }
    setError(null);
    setNotice(`Добавление файлов: ${paths.length}…`);
    try {
      const response = await addJobsFromPaths(paths);
      const items = response.items;
      const failures = response.errors;
      if (items.length > 0) {
        setNotice(
          recognizeImmediately
            ? 'Файлы добавлены. Обработка запущена.'
            : 'Файлы добавлены в очередь.',
        );
      } else {
        setNotice(null);
      }
      if (failures.length > 0) {
        setError(failures.map((item) => `${item.path}: ${item.error}`).join('; '));
      }
      await refreshJobs();
    } catch (reason: unknown) {
      if (reason instanceof AuthError) {
        onAuthError();
        return;
      }
      setError(describeError(reason));
    }
  };

  const handleBrowse = (): void => {
    // В десктопе — нативный диалог с полными путями (файл не копируется);
    // в браузере — обычный input type=file.
    if (hasDesktopBridge()) {
      void (async () => {
        const result = await addFilesViaBridge();
        if (result === null) {
          openPicker();
          return;
        }
        if (result.cancelled) {
          return;
        }
        if (!result.ok) {
          setError(result.error ?? 'Не удалось открыть диалог выбора файлов.');
          return;
        }
        void addPaths(result.paths ?? []);
      })();
      return;
    }
    openPicker();
  };

  const handleInputChange = (event: ChangeEvent<HTMLInputElement>): void => {
    const selected = event.currentTarget.files;
    if (selected !== null) {
      addFiles(selected);
    }
    event.currentTarget.value = '';
  };

  const removeFile = (id: string): void => {
    setFiles((current) => current.filter((file) => file.id !== id));
  };

  const clearFiles = (): void => {
    setFiles([]);
    setRejectedCount(0);
  };

  const handleOpenFolder = async (jobId: string): Promise<void> => {
    try {
      const bridgeResult = await openResultFolder(jobId);
      if (bridgeResult !== null) {
        if (!bridgeResult.ok) {
          setError(bridgeResult.error ?? 'Не удалось открыть папку результата.');
        }
        return;
      }
      await revealJobFolder(jobId);
    } catch (reason: unknown) {
      if (reason instanceof AuthError) {
        onAuthError();
        return;
      }
      setError(describeError(reason));
    }
  };

  const handleCancel = async (jobId: string): Promise<void> => {
    try {
      await cancelJob(jobId);
      setNotice('Задача отменена.');
    } catch (reason: unknown) {
      if (reason instanceof AuthError) {
        onAuthError();
        return;
      }
      setError(describeError(reason));
    }
    await refreshJobs();
  };

  const handleRetry = async (jobId: string): Promise<void> => {
    try {
      await retryJob(jobId);
      setNotice('Задача перезапущена.');
    } catch (reason: unknown) {
      if (reason instanceof AuthError) {
        onAuthError();
        return;
      }
      setError(describeError(reason));
    }
    await refreshJobs();
  };

  const handleStart = async (jobId: string): Promise<void> => {
    try {
      await startJob(jobId);
      setNotice('Задача запущена.');
    } catch (reason: unknown) {
      if (reason instanceof AuthError) {
        onAuthError();
        return;
      }
      setError(describeError(reason));
    }
    await refreshJobs();
  };

  const startRecognition = async (): Promise<void> => {
    if (files.length === 0 || uploading) {
      return;
    }
    const batch = files;
    await uploadBatch(batch, true);
  };

  return (
    <>
      <PageHeader
        title="Очередь"
        subtitle="Локальное распознавание аудио и видео"
        actions={
          <div className="queue-actions">
            {!recognizeImmediately || files.length > 0 ? (
              <Button
                appearance="primary"
                icon={uploading ? <Spinner size="tiny" /> : <SparkleRegular />}
                disabled={files.length === 0 || uploading}
                onClick={() => {
                  void startRecognition();
                }}
              >
                {uploading ? 'Добавление…' : 'Распознать'}
              </Button>
            ) : null}
          </div>
        }
      />

      <input
        ref={inputRef}
        className="visually-hidden"
        type="file"
        accept={ACCEPT_ATTRIBUTE}
        multiple
        tabIndex={-1}
        aria-hidden="true"
        onChange={handleInputChange}
      />

      {notice !== null ? (
        <MessageBar intent="info" className="queue-notice">
          <MessageBarBody>{notice}</MessageBarBody>
          <MessageBarActions
            containerAction={
              <Button
                appearance="transparent"
                icon={<DismissRegular />}
                aria-label="Скрыть сообщение"
                onClick={() => {
                  setNotice(null);
                }}
              />
            }
          />
        </MessageBar>
      ) : null}

      {error !== null ? (
        <MessageBar intent="error" className="queue-notice">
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

      <Dropzone onFiles={addFiles} onBrowse={handleBrowse} />

      {rejectedCount > 0 ? (
        <p className="queue-hint" role="status">
          Пропущено файлов: {rejectedCount}. Поддерживаются mp3, mp4, m4a, wav, flac, ogg,
          opus, wmv, mkv, mov, webm и avi.
        </p>
      ) : null}

      {files.length === 0 ? (
        <div className="empty-note">
          <InfoRegular aria-hidden="true" />
          <span>
            {jobs.length === 0
              ? recognizeImmediately
                ? 'Очередь пуста. Добавьте, например, mp3 или mp4 — обработка начнётся сразу. Файлы не покидают этот компьютер.'
                : 'Очередь пуста. Добавьте, например, mp3 или mp4, затем нажмите «Распознать». Файлы обрабатываются на этом компьютере.'
              : 'Добавьте следующий файл или откройте готовый результат в списке задач ниже.'}
          </span>
        </div>
      ) : (
        <section className="files-panel surface" aria-labelledby="selected-files-title">
          <div className="files-head">
            <h2 id="selected-files-title" className="files-title">
              Выбрано: {pluralFiles(files.length)}
            </h2>
            <Button appearance="subtle" size="small" onClick={clearFiles} disabled={uploading}>
              Очистить
            </Button>
          </div>
          <ul className="files-list">
            {files.map((file) => (
              <li key={file.id} className="file-row">
                <span className="file-icon" data-kind={file.kind} aria-hidden="true">
                  {file.kind === 'video' ? (
                    <VideoRegular fontSize={20} />
                  ) : (
                    <MusicNote2Regular fontSize={20} />
                  )}
                </span>
                <span className="file-name" title={file.name}>
                  {file.name}
                </span>
                <span className="file-size">{formatBytes(file.size)}</span>
                <Badge appearance="tint" color="informative" size="small">
                  {file.kind === 'video' ? 'видео' : 'аудио'}
                </Badge>
                <Button
                  appearance="transparent"
                  size="small"
                  icon={<DismissRegular />}
                  aria-label={`Убрать ${file.name}`}
                  disabled={uploading}
                  onClick={() => {
                    removeFile(file.id);
                  }}
                />
              </li>
            ))}
          </ul>
        </section>
      )}

      {pollError ? (
        <MessageBar intent="warning" className="queue-notice">
          <MessageBarBody>
            Не удалось получить список задач — убедитесь, что приложение запущено.
          </MessageBarBody>
        </MessageBar>
      ) : null}

      {loading ? (
        <LoadingState label="Загрузка очереди…" />
      ) : jobs.length > 0 ? (
        <section className="jobs-panel surface" aria-labelledby="jobs-title">
          <div className="files-head">
            <h2 id="jobs-title" className="files-title">
              Задачи
            </h2>
            <Badge appearance="tint" color="informative" size="small">
              {jobs.length}
            </Badge>
          </div>
          <ul className="jobs-list">
            {jobs.map((job) => {
              const elapsed = formatDuration(jobElapsedSeconds(job, now));
              const percent = Math.round(Math.max(0, Math.min(job.progress, 1)) * 100);
              return (
                <li key={job.id}>
                  <button
                    type="button"
                    className="job-row"
                    onClick={() => {
                      onOpenJob(job.id);
                    }}
                  >
                    <span className="job-main">
                      <span className="file-name" title={job.filename}>
                        {job.filename}
                      </span>
                      <span className="job-meta">
                        {formatDate(job.created_at)} · {job.audio_format.toUpperCase()} ·{' '}
                        {formatBytes(job.size_bytes)}
                        {job.duration_s !== null
                          ? ` · аудио ${formatDuration(job.duration_s)}`
                          : ''}
                        {job.status !== 'queued' ? ` · время выполнения: ${elapsed}` : ''}
                        {job.status !== 'queued' ? ` · ${percent}%` : ''}
                      </span>
                    </span>
                    <Badge appearance="tint" color={statusColor(job.status)} size="small">
                      {statusLabel(job.status)}
                    </Badge>
                  </button>

                  <div className="job-stages" aria-label={`Этапы задачи ${job.filename}`}>
                    <StageProgress
                      name="recognition"
                      stage={job.stages.recognition}
                      now={now}
                      showElapsed={false}
                    />
                    <StageProgress
                      name="diarization"
                      stage={job.stages.diarization}
                      now={now}
                      showElapsed={false}
                    />
                    <StageProgress
                      name="summary"
                      stage={job.stages.summary}
                      now={now}
                      showElapsed={false}
                    />
                  </div>

                  <div className="job-actions">
                    {desktop ? (
                      <Button
                        appearance="subtle"
                        size="small"
                        icon={<FolderOpenRegular />}
                        onClick={() => {
                          void handleOpenFolder(job.id);
                        }}
                      >
                        Папка
                      </Button>
                    ) : null}
                    {isActive(job.status) ? (
                      <Button
                        appearance="subtle"
                        size="small"
                        icon={<DismissRegular />}
                        onClick={() => {
                          void handleCancel(job.id);
                        }}
                      >
                        Отменить
                      </Button>
                    ) : null}
                    {job.status === 'queued' && job.paused ? (
                      <Button
                        appearance="subtle"
                        size="small"
                        icon={<PlayRegular />}
                        onClick={() => {
                          void handleStart(job.id);
                        }}
                      >
                        Запустить
                      </Button>
                    ) : null}
                    {job.status === 'error' || job.status === 'cancelled' ? (
                      <Button
                        appearance="subtle"
                        size="small"
                        icon={<HistoryRegular />}
                        onClick={() => {
                          void handleRetry(job.id);
                        }}
                      >
                        Повторить
                      </Button>
                    ) : null}
                  </div>
                </li>
              );
            })}
          </ul>
        </section>
      ) : null}


      <div className="info-grid">
        <InfoCard tone="brand" icon={<SparkleRegular fontSize={18} />} title="GigaAM v4 · 250 МБ">
          Русский и английский, пунктуация и нормализация из коробки. Длинные записи делятся
          по паузам речи, чтобы распознавание не спотыкалось.
        </InfoCard>
        <InfoCard
          tone="teal"
          icon={<InfoRegular fontSize={18} />}
          title="Поддерживаемые форматы"
        >
          mp3, mp4 и другие аудио- и видеофайлы автоматически переводятся в формат для
          распознавания — для этого один раз скачивается небольшая программа ffmpeg
          (~81 МБ).
        </InfoCard>
        <InfoCard
          tone="purple"
          icon={<ShieldCheckmarkRegular fontSize={18} />}
          title="Приватность"
        >
          Аудио не покидает компьютер. Сеть нужна только для первой загрузки модели.
        </InfoCard>
      </div>
    </>
  );
}
