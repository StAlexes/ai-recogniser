import { useCallback, useEffect, useRef, useState } from 'react';
import {
  Badge,
  Button,
  MessageBar,
  MessageBarBody,
  Spinner,
} from '@fluentui/react-components';
import {
  ArrowRightRegular,
  DismissRegular,
  MicSparkleRegular,
  PauseRegular,
  PlayRegular,
  RecordRegular,
  StopRegular,
} from '@fluentui/react-icons';
import {
  ApiError,
  AuthError,
  discardLive,
  getJob,
  getLiveState,
  pauseLive,
  resumeLive,
  setLiveGain,
  startLive,
  stopLive,
} from '../api';
import type { JobDetail, LiveState } from '../api';
import { PageHeader } from '../components/PageHeader';
import { SeekSlider } from '../components/PlayerControls';
import { formatBytes } from '../format';
import {
  StageProgress,
  statusColor,
  statusLabel,
  formatDate,
  formatDuration as formatJobDuration,
} from '../jobUtils';

interface LivePageProps {
  onAuthError: () => void;
  onOpenJob: (jobId: string) => void;
  onOpenQueue: () => void;
  /** Открытие с параметром ?live=1 (трей, ссылки): сразу начать запись. */
  autoStart?: boolean;
}

const STATUS_LABELS: Record<LiveState['status'], string> = {
  idle: 'Не запущено',
  recording: 'Идёт запись',
  paused: 'Пауза',
};

function formatTimer(seconds: number | null): string {
  if (seconds === null || seconds < 0) {
    return '00:00';
  }
  const total = Math.floor(seconds);
  const hh = Math.floor(total / 3600);
  const mm = Math.floor((total % 3600) / 60);
  const ss = total % 60;
  const two = (value: number): string => String(value).padStart(2, '0');
  return hh > 0 ? `${hh}:${two(mm)}:${two(ss)}` : `${two(mm)}:${two(ss)}`;
}

export function LivePage({ onAuthError, onOpenJob, onOpenQueue, autoStart = false }: LivePageProps) {
  const [state, setState] = useState<LiveState | null>(null);
  const [busy, setBusy] = useState<'start' | 'stop' | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);
  const [savedJobId, setSavedJobId] = useState<string | null>(null);
  const [savedJob, setSavedJob] = useState<JobDetail | null>(null);
  const [now, setNow] = useState(() => Date.now());
  const [gain, setGain] = useState(1);
  const gainDirty = useRef(false);
  const gainTimer = useRef<number | undefined>(undefined);
  const clearedJobId = useRef<string | null>(null);
  const autoStartFired = useRef(false);
  const textRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    let cancelled = false;
    let timer: number | undefined;
    const tick = (): void => {
      getLiveState()
        .then((fresh) => {
          if (cancelled) {
            return;
          }
          setState(fresh);
          if (!gainDirty.current) {
            setGain(fresh.gain);
          }
          // Карточка последней задачи живёт до следующей сессии — в том числе
          // после перезагрузки страницы: ядро помнит last_job_id до своего
          // перезапуска. Удалённую задачу (404) повторно не поднимаем.
          if (
            fresh.status === 'idle' &&
            fresh.last_job_id &&
            fresh.last_job_id !== clearedJobId.current
          ) {
            setSavedJobId((current) => current ?? fresh.last_job_id);
          }
          // Запись — 4 Гц, чтобы индикатор уровня был живым; остальное реже.
          timer = window.setTimeout(
            tick,
            fresh.status === 'recording' ? 250 : fresh.status === 'paused' ? 1000 : 4000,
          );
        })
        .catch((error) => {
          if (cancelled) {
            return;
          }
          if (error instanceof AuthError) {
            onAuthError();
            return;
          }
          timer = window.setTimeout(tick, 4000);
        });
    };
    tick();
    return () => {
      cancelled = true;
      if (timer !== undefined) {
        window.clearTimeout(timer);
      }
    };
  }, [onAuthError]);

  const handleGainChange = useCallback((value: number) => {
    setGain(value);
    gainDirty.current = true;
    if (gainTimer.current !== undefined) {
      window.clearTimeout(gainTimer.current);
    }
    gainTimer.current = window.setTimeout(() => {
      setLiveGain(value)
        .then(() => {
          gainDirty.current = false;
        })
        .catch(() => {
          // Усиление не применилось — следующий тик вернёт серверное значение.
          gainDirty.current = false;
        });
    }, 200);
  }, []);

  // Карточка последней задачи живёт до следующей сессии: поллинг нужен, пока
  // автоконвейер (диаризация/саммаризация) продолжает работать в фоне.
  useEffect(() => {
    if (savedJobId === null) {
      setSavedJob(null);
      return;
    }
    let cancelled = false;
    let timer: number | undefined;
    const load = (): void => {
      getJob(savedJobId)
        .then((job) => {
          if (cancelled) {
            return;
          }
          setSavedJob(job);
          const pipeline =
            job.pipeline_active === true ||
            job.stages.diarization.status === 'pending' ||
            job.stages.summary.status === 'pending';
          timer = window.setTimeout(load, pipeline ? 2000 : 8000);
        })
        .catch((error) => {
          if (cancelled) {
            return;
          }
          if (error instanceof AuthError) {
            onAuthError();
            return;
          }
          // Задача могла быть удалена — карточку больше не показываем
          // (и не поднимаем снова из last_job_id в поллинге).
          if (error instanceof ApiError && error.status === 404) {
            clearedJobId.current = savedJobId;
            setSavedJobId(null);
            return;
          }
          timer = window.setTimeout(load, 8000);
        });
    };
    load();
    return () => {
      cancelled = true;
      if (timer !== undefined) {
        window.clearTimeout(timer);
      }
    };
  }, [savedJobId, onAuthError]);

  // Секундный тик для живых таймеров этапов на карточке.
  useEffect(() => {
    if (savedJobId === null) {
      return;
    }
    const timer = window.setInterval(() => setNow(Date.now()), 1000);
    return () => window.clearInterval(timer);
  }, [savedJobId]);

  // Живой текст дорастает снизу — держим прокрутку на последнем слове.
  useEffect(() => {
    const node = textRef.current;
    if (node) {
      node.scrollTop = node.scrollHeight;
    }
  }, [state?.text]);

  const run = useCallback(
    async (action: () => Promise<LiveState>, kind: 'start' | 'stop' | null) => {
      setActionError(null);
      if (kind !== null) {
        setBusy(kind);
      }
      try {
        const fresh = await action();
        setState(fresh);
        if (fresh.status === 'idle') {
          // Остановка возвращает свежую задачу в job_id (last_job_id там
          // мог быть ещё предыдущей), остальные действия — только
          // last_job_id: после «Отменить» карточка остаётся с прежней задачей.
          const stoppedJobId = (fresh as { job_id?: string | null }).job_id ?? null;
          if (stoppedJobId) {
            clearedJobId.current = null;
            setSavedJobId(stoppedJobId);
          } else {
            setSavedJobId(fresh.last_job_id);
          }
        }
      } catch (error) {
        if (error instanceof AuthError) {
          onAuthError();
          return;
        }
        setActionError(
          error instanceof ApiError ? error.message : 'Не удалось выполнить действие.',
        );
      } finally {
        if (kind !== null) {
          setBusy(null);
        }
      }
    },
    [onAuthError],
  );

  const handleStop = useCallback(async () => {
    await run(stopLive, 'stop');
  }, [run]);

  // Автозапуск из трея и внешних ссылок (?live=1): ждём первое состояние —
  // если сессия уже идёт, повторный клик по пункту меню не ловит 409.
  useEffect(() => {
    if (!autoStart || autoStartFired.current || state === null) {
      return;
    }
    autoStartFired.current = true;
    const url = new URL(window.location.href);
    if (url.searchParams.has('live')) {
      url.searchParams.delete('live');
      window.history.replaceState({}, '', url);
    }
    if (state.status === 'idle') {
      setSavedJobId(null);
      void run(startLive, 'start');
    }
  }, [autoStart, state, run]);

  const status = state?.status ?? 'idle';
  const active = status !== 'idle';
  const liveError = state?.error ?? null;
  const vadSubstituted = state?.vad_model != null && state.vad_model !== 'gigaam-vad';

  return (
    <>
      <PageHeader
        title="Реальное время"
        subtitle="Запись с микрофона распознаётся на лету — по паузам речи, как длинные файлы в очереди. Остановите сессию, чтобы сохранить её задачей в очереди."
        badge={
          <Badge appearance={active ? 'filled' : 'ghost'} color={status === 'paused' ? 'warning' : 'brand'}>
            {STATUS_LABELS[status]}
          </Badge>
        }
        actions={
          <div className="live-actions">
            {status === 'idle' ? (
              <Button
                appearance="primary"
                icon={busy === 'start' ? <Spinner size="tiny" /> : <MicSparkleRegular />}
                disabled={busy !== null}
                onClick={() => {
                  setSavedJobId(null);
                  void run(startLive, 'start');
                }}
              >
                Начать запись
              </Button>
            ) : null}
            {status === 'recording' ? (
              <Button icon={<PauseRegular />} disabled={busy !== null} onClick={() => void run(pauseLive, null)}>
                Пауза
              </Button>
            ) : null}
            {status === 'paused' ? (
              <Button icon={<PlayRegular />} disabled={busy !== null} onClick={() => void run(resumeLive, null)}>
                Продолжить
              </Button>
            ) : null}
            {active ? (
              <>
                <Button
                  appearance="primary"
                  icon={busy === 'stop' ? <Spinner size="tiny" /> : <StopRegular />}
                  disabled={busy !== null}
                  onClick={() => void handleStop()}
                >
                  Остановить и сохранить
                </Button>
                <Button
                  icon={<DismissRegular />}
                  disabled={busy !== null}
                  onClick={() => void run(discardLive, null)}
                >
                  Отменить
                </Button>
              </>
            ) : null}
          </div>
        }
      />

      {actionError ? (
        <MessageBar intent="error">
          <MessageBarBody>{actionError}</MessageBarBody>
        </MessageBar>
      ) : null}
      {liveError ? (
        <MessageBar intent="warning">
          <MessageBarBody>{liveError}</MessageBarBody>
        </MessageBar>
      ) : null}
      {vadSubstituted ? (
        <MessageBar intent="info">
          <MessageBarBody>
            Модель GigaAM VAD недоступна, используется запасная ({state?.vad_model}).
          </MessageBarBody>
        </MessageBar>
      ) : null}

      <section className="live-card">
        <div className="live-meta">
          <span className={active && status === 'recording' ? 'live-dot recording' : 'live-dot'} aria-hidden="true" />
          <span className="live-timer">{formatTimer(state?.elapsed_s ?? null)}</span>
          <span className="live-count">
            {state?.segment_count ?? 0}{' '}
            {declineSegments(state?.segment_count ?? 0)}
          </span>
          {active ? <RecordRegular className="live-record-icon" /> : null}
        </div>
        <div className="live-meter-row">
          <span className="live-meter" role="meter" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round((state?.level ?? 0) * 100)} aria-label="Уровень микрофона">
            <span
              className={state && state.level > 0.95 ? 'live-meter-fill clipping' : 'live-meter-fill'}
              style={{ width: `${Math.round(Math.min(Math.max(state?.level ?? 0, 0), 1) * 100)}%` }}
            />
          </span>
          <div className="live-gain">
            <span className="live-gain-label">Громкость</span>
            <SeekSlider
              className="live-gain-slider"
              min={0}
              max={2}
              step={0.05}
              value={gain}
              onChange={handleGainChange}
              ariaLabel="Громкость микрофона"
            />
            <span className="live-gain-value">{Math.round(gain * 100)}%</span>
          </div>
        </div>
        <div className="live-text" ref={textRef}>
          {state?.text ? state.text : active ? 'Говорите — текст появится здесь…' : 'Нажмите «Начать запись», чтобы распознавать речь с микрофона в реальном времени.'}
        </div>
      </section>

      {savedJobId && savedJob ? (
        <section className="live-job-card surface" aria-label="Задача последней сессии">
          <div className="live-job-head">
            <span className="live-job-caption">Сессия сохранена в очередь</span>
            <button type="button" className="live-job-title" onClick={() => onOpenJob(savedJob.id)}>
              <span className="file-name" title={savedJob.filename}>
                {savedJob.filename}
              </span>
            </button>
            <Badge appearance="tint" color={statusColor(savedJob.status)} size="small">
              {statusLabel(savedJob.status)}
            </Badge>
          </div>
          <div className="job-meta">
            {formatDate(savedJob.created_at)} · {savedJob.audio_format.toUpperCase()} ·{' '}
            {formatBytes(savedJob.size_bytes)}
            {savedJob.duration_s !== null ? ` · аудио ${formatJobDuration(savedJob.duration_s)}` : ''}
            {savedJob.rtf !== null ? ` · скорость ${savedJob.rtf}× реального времени` : ''}
          </div>
          <div className="job-stages" aria-label={`Этапы задачи ${savedJob.filename}`}>
            <StageProgress name="recognition" stage={savedJob.stages.recognition} now={now} showElapsed={false} />
            <StageProgress name="diarization" stage={savedJob.stages.diarization} now={now} showElapsed={false} />
            <StageProgress name="summary" stage={savedJob.stages.summary} now={now} showElapsed={false} />
          </div>
          {savedJob.text ? (
            <p className="live-job-preview">{savedJob.text}</p>
          ) : null}
          <div className="live-saved-actions">
            <Button size="small" appearance="primary" icon={<ArrowRightRegular />} onClick={() => onOpenJob(savedJob.id)}>
              Открыть задачу
            </Button>
            <Button size="small" onClick={onOpenQueue}>
              Открыть очередь
            </Button>
          </div>
        </section>
      ) : null}
    </>
  );
}

function declineSegments(count: number): string {
  const mod10 = count % 10;
  const mod100 = count % 100;
  if (mod10 === 1 && mod100 !== 11) {
    return 'отрезок речи';
  }
  if (mod10 >= 2 && mod10 <= 4 && (mod100 < 12 || mod100 > 14)) {
    return 'отрезка речи';
  }
  return 'отрезков речи';
}
