import { useCallback, useEffect, useRef, useState } from 'react';
import {
  Badge,
  Button,
  MessageBar,
  MessageBarBody,
  Spinner,
} from '@fluentui/react-components';
import {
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
  getLiveState,
  pauseLive,
  resumeLive,
  startLive,
  stopLive,
} from '../api';
import type { LiveState } from '../api';
import { PageHeader } from '../components/PageHeader';

interface LivePageProps {
  onAuthError: () => void;
  onOpenJob: (jobId: string) => void;
  onOpenQueue: () => void;
}

const STATUS_LABELS: Record<LiveState['status'], string> = {
  idle: 'Не запущено',
  recording: 'Идёт запись',
  paused: 'Пауза',
};

function formatDuration(seconds: number | null): string {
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

export function LivePage({ onAuthError, onOpenJob, onOpenQueue }: LivePageProps) {
  const [state, setState] = useState<LiveState | null>(null);
  const [busy, setBusy] = useState<'start' | 'stop' | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);
  const [savedJobId, setSavedJobId] = useState<string | null>(null);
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
          // Пока сессия активна — секунда за секундой; в простое реже.
          timer = window.setTimeout(tick, fresh.status === 'idle' ? 4000 : 1000);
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
          setSavedJobId(fresh.last_job_id);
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
      {savedJobId ? (
        <MessageBar intent="success">
          <MessageBarBody>
            Сессия сохранена в очередь. Саммаризация запустится сама, если она включена в
            настройках.
          </MessageBarBody>
          <div className="live-saved-actions">
            <Button size="small" appearance="primary" onClick={() => onOpenJob(savedJobId)}>
              Открыть задачу
            </Button>
            <Button size="small" onClick={onOpenQueue}>
              Открыть очередь
            </Button>
          </div>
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
          <span className="live-timer">{formatDuration(state?.elapsed_s ?? null)}</span>
          <span className="live-count">
            {state?.segment_count ?? 0}{' '}
            {declineSegments(state?.segment_count ?? 0)}
          </span>
          {active ? <RecordRegular className="live-record-icon" /> : null}
        </div>
        <div className="live-text" ref={textRef}>
          {state?.text ? state.text : active ? 'Говорите — текст появится здесь…' : 'Нажмите «Начать запись», чтобы распознавать речь с микрофона в реальном времени.'}
        </div>
      </section>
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
