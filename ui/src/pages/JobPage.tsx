import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type { CSSProperties, ReactNode } from 'react';
import {
  Badge,
  Button,
  Dropdown,
  MessageBar,
  MessageBarActions,
  MessageBarBody,
  Option,
  ProgressBar,
  Spinner,
  Textarea,
} from '@fluentui/react-components';
import {
  ArrowClockwiseRegular,
  ArrowLeftRegular,
  ArrowNextRegular,
  ArrowPreviousRegular,
  ChevronDownRegular,
  ChevronRightRegular,
  CopyRegular,
  DismissRegular,
  DocumentArrowRightRegular,
  FolderOpenRegular,
  HistoryRegular,
  PauseRegular,
  PlayRegular,
  SaveRegular,
  StopRegular,
} from '@fluentui/react-icons';
import {
  AuthError,
  ApiError,
  cancelJob,
  fetchJobAudio,
  getDiarizationProfiles,
  getGlossarySets,
  getJob,
  getJobReview,
  getSettings,
  putJobReview,
  retryJob,
  revealJobFolder,
  revealJobSource,
  setJobDiarizeProfile,
  setJobSummaryGlossary,
  stageAction,
  startJob,
  token,
} from '../api';
import type {
  DiarizationProfilesResponse,
  GlossaryReport,
  GlossarySet,
  JobDetail,
  ReviewCorrection,
  StageAction,
  StageKey,
} from '../api';
import { PageHeader } from '../components/PageHeader';
import { Markdown } from '../components/Markdown';
import { hasDesktopBridge, openResultFolder, revealSourceFile, saveResultAs } from '../desktop';
import { summaryEmailHtml } from '../emailHtml';
import { formatBytes, formatClock } from '../format';
import {
  describeError,
  formatDate,
  formatDuration,
  isActive,
  jobElapsedSeconds,
  STAGE_LABELS,
  stageElapsedSeconds,
  stageStatusText,
  statusColor,
  statusLabel,
} from '../jobUtils';

const SUMMARY_MAX_POINTS = 8;

/** The saved results a finished job can show: one per processing stage. */
type ResultView = 'recognition' | 'diarization' | 'summary';

const RESULT_LABELS: Record<ResultView, string> = {
  recognition: 'Расшифровка',
  diarization: 'Расшифровка с диаризацией',
  summary: 'Саммари',
};

/** Псевдоспикер: реплика — не отдельный человек, а шум рядом с речью.
 * В тексте с диаризацией прицепляется к ближайшему соседнему спикеру
 * (правило совпадает с серверным export_txt). */
const NOISE_LABEL = 'Шум';

interface JobPageProps {
  jobId: string;
  onBack: () => void;
  onAuthError: () => void;
}

function summaryList(value: unknown): any[] {
  return Array.isArray(value) ? value.slice(0, SUMMARY_MAX_POINTS) : [];
}

/** Formatted summary content, rendered inside the shared result panel. */
function SummaryBody({ summary }: { summary: Record<string, any> }) {
  // Кастомный промпт возвращает свободный текст (custom: true) с разделами,
  // списками и таблицами — рендерим как Markdown: пользователь сам задаёт
  // оформление в настройках.
  if (summary.custom === true && typeof summary.tl_dr === 'string') {
    return (
      <div className="summary-body">
        <Markdown text={summary.tl_dr || 'Пустой ответ модели.'} />
      </div>
    );
  }
  const topics = summaryList(summary.topics);
  const decisions = summaryList(summary.decisions);
  const actionItems = summaryList(summary.action_items);
  const risks = summaryList(summary.risks);
  return (
    <div className="summary-body">
      <Markdown text={summary.tl_dr || 'Нет краткого содержания.'} />
      {topics.length > 0 ? (
        <>
          <div className="summary-subtitle">Темы</div>
          <ul className="summary-list">
            {topics.map((topic, index) => (
              <li key={index}>
                <Markdown text={String(topic)} inline />
              </li>
            ))}
          </ul>
        </>
      ) : null}
      {decisions.length > 0 ? (
        <>
          <div className="summary-subtitle">Решения</div>
          <ul className="summary-list">
            {decisions.map((decision, index) => (
              <li key={index}>
                <Markdown text={String(decision?.formulation ?? decision)} inline />
                {decision?.timecode ? (
                  <span className="segment-timer">[{String(decision.timecode)}]</span>
                ) : null}
              </li>
            ))}
          </ul>
        </>
      ) : null}
      {actionItems.length > 0 ? (
        <>
          <div className="summary-subtitle">Поручения</div>
          <ul className="summary-list">
            {actionItems.map((item, index) => (
              <li key={index}>
                <Markdown text={String(item?.formulation ?? item)} inline />
                {item?.owner ? (
                  <span className="summary-owner">({String(item.owner)})</span>
                ) : null}
                {item?.timecode ? (
                  <span className="segment-timer">[{String(item.timecode)}]</span>
                ) : null}
              </li>
            ))}
          </ul>
        </>
      ) : null}
      {risks.length > 0 ? (
        <>
          <div className="summary-subtitle">Риски</div>
          <ul className="summary-list">
            {risks.map((risk, index) => (
              <li key={index}>
                <Markdown text={String(risk)} inline />
              </li>
            ))}
          </ul>
        </>
      ) : null}
    </div>
  );
}

function StageControl({
  name,
  stage,
  canStart,
  busy,
  now,
  onAction,
  children,
}: {
  name: StageKey;
  stage: JobDetail['stages'][StageKey];
  canStart: boolean;
  busy: boolean;
  now: number;
  onAction: (action: StageAction) => void;
  children?: ReactNode;
}) {
  const running = stage.status === 'running';
  // Одна кнопка вместо трёх: запущено — «Стоп», завершено или упало —
  // «Перезапустить», иначе — «Запустить».
  let action: StageAction;
  let icon: ReactNode;
  let label: string;
  if (running) {
    action = 'stop';
    icon = <StopRegular />;
    label = 'Стоп';
  } else if (stage.status === 'done' || stage.status === 'error') {
    action = 'restart';
    icon = <ArrowClockwiseRegular />;
    label = 'Перезапустить';
  } else {
    action = 'start';
    icon = <PlayRegular />;
    label = 'Запустить';
  }
  const disabled = busy || (action !== 'stop' && !canStart);
  // Живой счётчик: пока этап выполняется, время растёт от started_at; для
  // завершённых показываем сохранённое elapsed_s.
  const elapsed = stageElapsedSeconds(stage, now);
  return (
    <div className="job-stage-control" data-status={stage.status}>
      <div className="job-stage-control-head">
        <span className="job-stage-control-name">{STAGE_LABELS[name]}</span>
        <span className="job-stage-control-status">{stageStatusText(stage)}</span>
      </div>
      <ProgressBar
        value={stage.progress}
        thickness="medium"
        aria-label={`${STAGE_LABELS[name]}: ${Math.round(stage.progress * 100)}%`}
      />
      <span className="job-stage-control-phase" title={stage.phase}>
        {stage.phase || 'Ожидает'}
        {elapsed !== null ? ` · ${formatDuration(elapsed)}` : ''}
      </span>
      {children}
      <div className="job-stage-control-actions">
        <Button
          size="small"
          appearance="subtle"
          icon={icon}
          disabled={disabled}
          onClick={() => onAction(action)}
        >
          {label}
        </Button>
      </div>
    </div>
  );
}

export function JobPage({ jobId, onBack, onAuthError }: JobPageProps) {
  // В браузере (серверный режим) «Папка»/«Исходный файл» открывали бы
  // папки на машине сервера — скрываем их, остальное работает и так.
  const desktop = hasDesktopBridge();
  const [job, setJob] = useState<JobDetail | null>(null);
  // Единая верхняя плашка: и сообщения, и ошибки.  Всё, что раньше показывалось
  // плашкой внизу страницы, выводится здесь.
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  // Чем можно ответить на ошибку прямо из верхней плашки: перезапустить
  // упавший этап или повторить задачу целиком.
  const [errorRetry, setErrorRetry] = useState<
    { kind: 'job' } | { kind: 'stage'; stage: StageKey } | null
  >(null);
  // Ошибка обработчика действия: показывается в верхней плашке без кнопки
  // повтора (само действие пользователь может вызвать снова вручную).
  const showError = useCallback((message: string): void => {
    setErrorRetry(null);
    setError(message);
  }, []);
  // Ошибка этапа: рядом с текстом предлагаем перезапуск этого этапа.
  const showStageError = useCallback((stage: StageKey, message: string): void => {
    setErrorRetry({ kind: 'stage', stage });
    setError(message);
  }, []);
  // Ошибка задачи целиком (например, сбой распознавания): предлагаем «Повторить».
  const showJobError = useCallback((message: string): void => {
    setErrorRetry({ kind: 'job' });
    setError(message);
  }, []);
  const [saving, setSaving] = useState(false);
  const [stageBusy, setStageBusy] = useState<StageKey | null>(null);
  const [now, setNow] = useState(() => Date.now());
  // Группы гиперпараметров из YAML-конфига и глобальные настройки; селект
  // ниже показывает локальный выбор профиля для этой задачи.
  const [profiles, setProfiles] = useState<DiarizationProfilesResponse | null>(null);
  const [globalProfile, setGlobalProfile] = useState('meeting');
  const [globalModel, setGlobalModel] = useState('pyannote-segmentation-3.0');
  const [profileDraft, setProfileDraft] = useState<string | null>(null);
  const [glossarySets, setGlossarySets] = useState<GlossarySet[]>([]);
  const [glossaryDraft, setGlossaryDraft] = useState<string | null>(null);
  // null while the newest available result is followed automatically;
  // a manual pick makes the selection sticky for this visit.
  const [view, setView] = useState<ResultView | null>(null);
  const [viewPicked, setViewPicked] = useState(false);
  // Режим проверки спикеров: пользователь слушает фрагменты и указывает
  // правильную метку; отчёт хранится отдельно от разметки задачи.
  const [reviewMode, setReviewMode] = useState(false);
  const [reviewBusy, setReviewBusy] = useState(false);
  // Локальные правки: позиция фрагмента (в списке фрагментов с текстом,
  // совпадает с original_labels отчёта) → правильный спикер.  До сохранения
  // они живут только здесь.
  const [reviewEdits, setReviewEdits] = useState<Map<number, string>>(new Map());
  const [reviewComments, setReviewComments] = useState<Map<number, string>>(
    new Map(),
  );
  // Имена спикеров (метка → «Елена Михайловна»): слой отображения поверх
  // меток; сохраняются вместе с отчётом и попадают в текст и саммари.
  const [speakerNames, setSpeakerNames] = useState<Map<string, string>>(
    new Map(),
  );
  const [audioUrl, setAudioUrl] = useState<string | null>(null);
  const audioRef = useRef<HTMLAudioElement | null>(null);
  // Панель спикеров сворачивается: по умолчанию сложена, чтобы список
  // фрагментов получал почти всё место.
  const [speakersOpen, setSpeakersOpen] = useState(false);
  // Раскладка проверки: карточки по спикерам или общий список отрывков.
  const [reviewLayout, setReviewLayout] = useState<'speakers' | 'list'>('speakers');
  // Фокус участника: под ним показывается карточка отрывков.  Для каждого
  // участника помним, на каком отрывке остановились (label → позиция).
  const [focusSpeaker, setFocusSpeaker] = useState<string | null>(null);
  const [focusPositions, setFocusPositions] = useState<Map<string, number>>(
    new Map(),
  );
  // Плейлист спикера: ▶ в панели спикеров перескакивает между его отрывками.
  // Состояние — для подсветки текущего отрывка, ref — чтобы обработчик
  // timeupdate не пересоздавался на каждый тик.
  const [playlist, setPlaylist] = useState<{ label: string; position: number } | null>(
    null,
  );
  const playlistRef = useRef<{
    label: string;
    positions: number[];
    cursor: number;
  } | null>(null);
  // Диапазон одиночного фрагмента: играем до его конца и останавливаемся.
  // Пока активен плейлист спикера, диапазон не действует — цепочкой отрывков
  // управляет плейлист.
  const playRangeRef = useRef<{ start: number; end: number } | null>(null);
  // Состояние кастомного плеера: позиция/длительность для ползунка и часов.
  const [playerCurrent, setPlayerCurrent] = useState(0);
  const [playerDuration, setPlayerDuration] = useState(0);
  const [playerPlaying, setPlayerPlaying] = useState(false);
  // Доля пройденного пути для заливки дорожки ползунка (0…100).
  const playerFillPercent =
    playerDuration > 0 ? Math.min(100, (playerCurrent / playerDuration) * 100) : 0;
  const reviewListRef = useRef<HTMLUListElement | null>(null);
  // Какие ошибки этапов уже показаны верхним уведомлением — чтобы опрос не
  // дублировал одну и ту же плашку каждые пару секунд.
  const announcedStages = useRef(new Set<string>());

  const loadJob = useCallback(
    async (silent = false): Promise<void> => {
      try {
        const fresh = await getJob(jobId);
        setJob(fresh);
        if (!silent) {
          setError(null);
        }
      } catch (reason: unknown) {
        if (reason instanceof AuthError) {
          onAuthError();
          return;
        }
        if (!silent) {
          showError(describeError(reason));
        }
      }
    },
    [jobId, onAuthError, showError],
  );

  useEffect(() => {
    setJob(null);
    setError(null);
    setErrorRetry(null);
    setNotice(null);
    setStageBusy(null);
    setView(null);
    setViewPicked(false);
    setProfileDraft(null);
    setReviewMode(false);
    setReviewEdits(new Map());
    setReviewComments(new Map());
    setSpeakerNames(new Map());
    setAudioUrl(null);
    setReviewLayout('speakers');
    setFocusSpeaker(null);
    setFocusPositions(new Map());
    playlistRef.current = null;
    announcedStages.current = new Set();
    void loadJob();
  }, [jobId]); // eslint-disable-line react-hooks/exhaustive-deps

  // Список групп и глобальные настройки грузим один раз на страницу задачи;
  // правки YAML подхватятся при следующем открытии страницы.
  useEffect(() => {
    let cancelled = false;
    const load = async (): Promise<void> => {
      const [profilesResult, settingsResult, setsResult] = await Promise.allSettled([
        getDiarizationProfiles(),
        getSettings(),
        getGlossarySets(),
      ]);
      if (cancelled) {
        return;
      }
      if (settingsResult.status === 'fulfilled') {
        setGlobalProfile(settingsResult.value.diarize_profile || 'meeting');
        setGlobalModel(settingsResult.value.diarize_model);
      }
      if (profilesResult.status === 'fulfilled') {
        setProfiles(profilesResult.value);
      }
      if (setsResult.status === 'fulfilled') {
        setGlossarySets(setsResult.value.items);
      }
    };
    void load();
    return () => {
      cancelled = true;
    };
  }, [jobId]);

  const active =
    job !== null &&
    (isActive(job.status) ||
      Object.values(job.stages ?? {}).some((stage) => stage.status === 'running'));

  useEffect(() => {
    if (!active) {
      return;
    }
    setNow(Date.now());
    const tick = window.setInterval(() => {
      setNow(Date.now());
    }, 1000);
    return () => {
      window.clearInterval(tick);
    };
  }, [active]);

  useEffect(() => {
    if (!active) {
      return;
    }
    const timer = window.setInterval(() => {
      void loadJob(true);
    }, 1200);
    return () => {
      window.clearInterval(timer);
    };
  }, [active, loadJob]);

  // Фоновые ошибки приходят только с опросом — их не ловит ни один обработчик
  // клика.  Показываем их в верхней плашке один раз на ошибку, чтобы опрос
  // каждые 1.2 с не заваливал экран одинаковыми сообщениями.
  useEffect(() => {
    if (job === null) {
      return;
    }
    // Забываем прошлые ошибки, когда состояние ушло из «ошибочного»: если
    // задача/этап упадёт снова (например, после «Повторить»), плашка вернётся.
    if (job.status !== 'error' && job.status !== 'cancelled') {
      for (const key of announcedStages.current) {
        if (key.startsWith('job:')) {
          announcedStages.current.delete(key);
        }
      }
    }
    for (const [name, stage] of Object.entries(job.stages ?? {})) {
      if (stage.status === 'error') {
        continue;
      }
      for (const key of announcedStages.current) {
        if (key.startsWith(`${name}:`)) {
          announcedStages.current.delete(key);
        }
      }
    }

    if (job.status === 'error') {
      const message = (job.error ?? 'Не удалось распознать файл.').trim();
      const key = `job:${message}`;
      if (!announcedStages.current.has(key)) {
        announcedStages.current.add(key);
        showJobError(message);
      }
      return;
    }

    if (job.status === 'cancelled') {
      if (!announcedStages.current.has('job:cancelled')) {
        announcedStages.current.add('job:cancelled');
        setNotice('Задача отменена.');
      }
      return;
    }

    for (const [name, stage] of Object.entries(job.stages ?? {})) {
      if (stage.status !== 'error') {
        continue;
      }
      const key = `${name}:${stage.phase}`;
      if (announcedStages.current.has(key)) {
        continue;
      }
      announcedStages.current.add(key);
      const label = STAGE_LABELS[name as StageKey] ?? name;
      const detail = stage.phase.trim();
      showStageError(
        name as StageKey,
        detail === '' || detail === 'Ошибка'
          ? `Этап «${label}» завершился с ошибкой.`
          : `${label}: ${detail}`,
      );
    }
  }, [job, showJobError, showStageError]);

  const recognitionText = job !== null ? (job.text_plain ?? job.text ?? '').trim() : '';
  const speakersText = (job?.text_speakers ?? '').trim();
  const summaryText = (job?.summary_text ?? '').trim();
  const hasSummary = job !== null && (job.summary !== null || summaryText !== '');

  /** Which stage results exist and which one is the newest. */
  const resultViews = useMemo((): { views: ResultView[]; latest: ResultView } | null => {
    if (job === null || job.status !== 'done') {
      return null;
    }
    const views: ResultView[] = ['recognition'];
    if (speakersText !== '') {
      views.push('diarization');
    }
    if (hasSummary) {
      views.push('summary');
    }
    return {
      views,
      latest: hasSummary ? 'summary' : speakersText !== '' ? 'diarization' : 'recognition',
    };
  }, [job, speakersText, hasSummary]);

  // Always show the newest result (саммари → диаризация → расшифровка)
  // until the user picks one explicitly.
  useEffect(() => {
    if (resultViews === null) {
      return;
    }
    if (view !== null && resultViews.views.includes(view)) {
      if (!viewPicked && view !== resultViews.latest) {
        setView(resultViews.latest);
      }
      return;
    }
    // Nothing selected yet, or the selected result disappeared (restart).
    setView(resultViews.latest);
    if (view !== null) {
      setViewPicked(false);
    }
  }, [resultViews, viewPicked, view]);

  const viewText =
    view === 'diarization'
      ? speakersText
      : view === 'summary'
        ? summaryText
        : recognitionText;
  const speakerCount = new Set(
    (job?.segments ?? []).map((segment) => segment.speaker).filter(Boolean),
  ).size;

  // Фрагменты с текстом — тот же список, что сервер кладёт в отчёт проверки
  // (original_labels), поэтому позиции исправлений совпадают.
  const reviewFragments = useMemo(() => {
    if (job === null) {
      return [];
    }
    return job.segments
      .map((segment, index) => ({ ...segment, index }))
      .filter((segment) => segment.text.trim() !== '');
  }, [job]);

  // Метки для выпадающих списков: исходные + уже введённые исправления +
  // «следующий новый» (правило совпадает с серверной валидацией).
  const reviewSpeakerOptions = useMemo(() => {
    const labels = new Set<string>();
    const numbers: number[] = [];
    labels.add(NOISE_LABEL);
    for (const fragment of reviewFragments) {
      if (fragment.speaker !== null && fragment.speaker !== '') {
        labels.add(fragment.speaker);
      }
    }
    for (const value of reviewEdits.values()) {
      labels.add(value);
    }
    for (const label of labels) {
      const match = /Спикер (\d+)/.exec(label);
      if (match !== null) {
        numbers.push(Number(match[1]));
      }
    }
    const sorted = [...labels].sort((a, b) => {
      const na = /Спикер (\d+)/.exec(a);
      const nb = /Спикер (\d+)/.exec(b);
      const va = na === null ? Number.MAX_SAFE_INTEGER : Number(na[1]);
      const vb = nb === null ? Number.MAX_SAFE_INTEGER : Number(nb[1]);
      return va - vb || a.localeCompare(b);
    });
    sorted.push(`Спикер ${Math.max(0, ...numbers) + 1}`);
    return sorted;
  }, [reviewFragments, reviewEdits]);

  // Аудио для прослушивания: Blob с токеном в заголовке → objectURL.
  // Сервер отдаёт компактный MP3 (конвертирует при необходимости), поэтому
  // плеер работает для любого исходного формата.  Грузится для готовой
  // задачи (полоса плеера над карточками этапов) и в режиме проверки.
  // При выходе из режима или смены задачи ссылка освобождается.
  const jobDone = job?.status === 'done';
  useEffect(() => {
    if ((!reviewMode && !jobDone) || jobId === '') {
      setAudioUrl(null);
      return;
    }
    playRangeRef.current = null;
    setPlayerCurrent(0);
    setPlayerDuration(0);
    setPlayerPlaying(false);
    let revoked = false;
    let objectUrl: string | null = null;
    const load = async (): Promise<void> => {
      try {
        const blob = await fetchJobAudio(jobId);
        if (revoked) {
          return;
        }
        objectUrl = URL.createObjectURL(blob);
        setAudioUrl(objectUrl);
      } catch (reason: unknown) {
        if (reason instanceof AuthError) {
          onAuthError();
          return;
        }
        // Плеер необязателен: разметка по тексту и времени работает и без него.
        setAudioUrl(null);
      }
    };
    void load();
    return () => {
      revoked = true;
      if (objectUrl !== null) {
        URL.revokeObjectURL(objectUrl);
      }
    };
  }, [reviewMode, jobDone, jobId, onAuthError]);

  // Список спикеров для панели имён: эффективные метки (с учётом правок),
  // для каждого — позиции его отрывков по времени; ▶ в панели играет все
  // отрывки спикера подряд.
  const reviewSpeakers = useMemo(() => {
    const positionsByLabel = new Map<string, number[]>();
    reviewFragments.forEach((fragment, position) => {
      const label = reviewEdits.get(position) ?? fragment.speaker ?? '';
      if (label === '') {
        return;
      }
      const positions = positionsByLabel.get(label);
      if (positions === undefined) {
        positionsByLabel.set(label, [position]);
        return;
      }
      positions.push(position);
    });
    const sorted = [...positionsByLabel.keys()].sort((a, b) => {
      const na = /Спикер (\d+)/.exec(a);
      const nb = /Спикер (\d+)/.exec(b);
      const va = na === null ? Number.MAX_SAFE_INTEGER : Number(na[1]);
      const vb = nb === null ? Number.MAX_SAFE_INTEGER : Number(nb[1]);
      return va - vb || a.localeCompare(b);
    });
    return sorted.map((label) => ({
      label,
      positions: positionsByLabel.get(label) ?? [],
    }));
  }, [reviewFragments, reviewEdits]);

  const namedSpeakerCount = useMemo(
    () => [...speakerNames.values()].filter((name) => name.trim() !== '').length,
    [speakerNames],
  );

  const enterReview = useCallback(async (): Promise<void> => {
    if (job === null) {
      return;
    }
    setError(null);
    // 404 — отчёта ещё нет: начинаем с пустых исправлений.
    try {
      const report = await getJobReview(job.id);
      setReviewEdits(
        new Map(report.corrections.map((item) => [item.index, item.correct])),
      );
      setReviewComments(
        new Map(
          report.corrections
            .filter((item) => item.comment !== '')
            .map((item) => [item.index, item.comment]),
        ),
      );
      setSpeakerNames(new Map(Object.entries(report.speaker_names ?? {})));
    } catch (reason: unknown) {
      if (reason instanceof AuthError) {
        onAuthError();
        return;
      }
      if (!(reason instanceof ApiError && reason.status === 404)) {
        showError(describeError(reason));
        return;
      }
      setReviewEdits(new Map());
      setReviewComments(new Map());
      setSpeakerNames(new Map());
    }
    setReviewMode(true);
  }, [job, onAuthError, showError]);

  const saveReview = useCallback(async (): Promise<boolean> => {
    if (job === null) {
      return false;
    }
    setReviewBusy(true);
    setError(null);
    try {
      const corrections: ReviewCorrection[] = [...reviewEdits.entries()].map(
        ([index, correct]) => ({
          index,
          correct,
          comment: reviewComments.get(index) ?? '',
        }),
      );
      const names = Object.fromEntries(
        [...speakerNames.entries()]
          .map(([label, name]) => [label, name.trim()])
          .filter(([, name]) => name !== ''),
      );
      const report = await putJobReview(job.id, corrections, names);
      // Бэкенд пересобрал текст с диаризацией (исходная разметка +
      // объединения реплик + имена) и перезапустил саммари на нём:
      // перечитываем задачу, чтобы расшифровка сразу показала новую версию.
      void loadJob(true);
      setNotice(
        `Отчёт проверки сохранён: исправлений — ${report.stats.corrected}${
          Object.keys(names).length > 0
            ? `, имён — ${Object.keys(names).length}`
            : ''
        }. Имена подставлены в расшифровку и саммари.`,
      );
      return true;
    } catch (reason: unknown) {
      if (reason instanceof AuthError) {
        onAuthError();
        return false;
      }
      showError(describeError(reason));
      return false;
    } finally {
      setReviewBusy(false);
    }
  }, [job, reviewEdits, reviewComments, speakerNames, loadJob, onAuthError, showError]);

  // «Готово» сохраняет отчёт: имена спикеров обязаны попасть в текст и
  // саммари даже без отдельного нажатия «Сохранить отчёт».  При ошибке
  // сохранения остаёмся в режиме, чтобы правки не потерялись.
  const exitReview = useCallback(async (): Promise<void> => {
    const saved = await saveReview();
    if (saved) {
      setReviewMode(false);
    }
  }, [saveReview]);

  const resetReview = (): void => {
    setReviewEdits(new Map());
    setReviewComments(new Map());
  };

  // Один человек размебился на две метки («Игорь» и «Игорь2»): все отрывки
  // источника переклеиваются на цель.  Если отрывок был целевой меткой, а
  // исправление уводило его в источник — исправление просто снимается.
  // Имя источника переезжает к цели, если у той ещё нет своего.
  const mergeSpeaker = (source: string, target: string): void => {
    if (source === target) {
      return;
    }
    setReviewEdits((prev) => {
      const next = new Map(prev);
      reviewFragments.forEach((fragment, position) => {
        const effective = next.get(position) ?? fragment.speaker ?? '';
        if (effective !== source) {
          return;
        }
        if (fragment.speaker === target && next.get(position) === source) {
          next.delete(position);
        } else {
          next.set(position, target);
        }
      });
      return next;
    });
    setSpeakerNames((prev) => {
      const name = prev.get(source)?.trim();
      if (!name) {
        return prev;
      }
      const next = new Map(prev);
      next.delete(source);
      if (!next.get(target)?.trim()) {
        next.set(target, name);
      }
      return next;
    });
  };

  // Весь блок спикера — шум: это не человек, а прилипшие к разговору
  // реплики (поддакивания, перекрёстная речь).  В тексте они уйдут к
  // соседним спикерам, поэтому имя метки теряет смысл — снимаем его.
  const markSpeakerNoise = (source: string): void => {
    if (source === NOISE_LABEL) {
      return;
    }
    setReviewEdits((prev) => {
      const next = new Map(prev);
      reviewFragments.forEach((fragment, position) => {
        const effective = next.get(position) ?? fragment.speaker ?? '';
        if (effective !== source) {
          return;
        }
        if (fragment.speaker === NOISE_LABEL && next.get(position) === source) {
          next.delete(position);
        } else {
          next.set(position, NOISE_LABEL);
        }
      });
      return next;
    });
    setSpeakerNames((prev) => {
      if (!prev.get(source)?.trim()) {
        return prev;
      }
      const next = new Map(prev);
      next.delete(source);
      return next;
    });
  };

  const stopPlaylist = useCallback((): void => {
    playlistRef.current = null;
    setPlaylist(null);
  }, []);

  const playFragment = (startS: number, endS?: number): void => {
    const audio = audioRef.current;
    if (audio === null) {
      return;
    }
    // Одиночный фрагмент снимает перескок по отрывкам спикера.
    stopPlaylist();
    // Фрагмент с концом играет до своего конца и останавливается; вызовы из
    // плейлиста спикера передают только начало — цепочкой управляет плейлист.
    playRangeRef.current = endS === undefined ? null : { start: startS, end: endS };
    // Небольшой отступ влево: услышать начало слова, а не его середину.
    audio.currentTime = Math.max(0, startS - 0.2);
    void audio.play().catch(() => undefined);
  };

  // Кнопка плеера: играет весь файл; пользовательское управление снимает
  // диапазон фрагмента.
  const togglePlayAll = (): void => {
    const audio = audioRef.current;
    if (audio === null) {
      return;
    }
    if (audio.paused) {
      playRangeRef.current = null;
      void audio.play().catch(() => undefined);
    } else {
      audio.pause();
    }
  };

  const seekPlayer = (value: number): void => {
    const audio = audioRef.current;
    if (audio === null) {
      return;
    }
    playRangeRef.current = null;
    audio.currentTime = value;
    setPlayerCurrent(value);
  };

  // Текущая плашка сфокусированного участника: запомненная позиция, а если
  // её отрывок переклеен другому — ближайший следующий по списку.
  const cardPosition = (label: string): number | undefined => {
    const item = reviewSpeakers.find((entry) => entry.label === label);
    if (item === undefined || item.positions.length === 0) {
      return undefined;
    }
    const stored = focusPositions.get(label);
    if (stored !== undefined && item.positions.includes(stored)) {
      return stored;
    }
    if (stored === undefined) {
      return item.positions[0];
    }
    return (
      item.positions.find((position) => position > stored) ??
      item.positions[item.positions.length - 1]
    );
  };

  const toggleFocus = (label: string): void => {
    if (focusSpeaker === label) {
      setFocusSpeaker(null);
      return;
    }
    setFocusSpeaker(label);
    if (!focusPositions.has(label)) {
      const first = reviewSpeakers.find((entry) => entry.label === label)?.positions[0];
      if (first !== undefined) {
        setFocusPositions((prev) => new Map(prev).set(label, first));
      }
    }
  };

  // Предыдущий/следующий отрывок сфокусированного участника.  Если его
  // плейлист играет — аудио прыгает на выбранный отрывок и продолжает.
  const stepCard = (label: string, delta: 1 | -1): void => {
    const item = reviewSpeakers.find((entry) => entry.label === label);
    const current = cardPosition(label);
    if (item === undefined || current === undefined) {
      return;
    }
    const index = item.positions.indexOf(current);
    const target =
      index === -1
        ? delta > 0
          ? item.positions[0]
          : item.positions[item.positions.length - 1]
        : item.positions[index + delta];
    if (target === undefined) {
      return;
    }
    setFocusPositions((prev) => new Map(prev).set(label, target));
    if (playlist?.label === label) {
      playFragment(reviewFragments[target]?.start_s ?? 0);
      playlistRef.current = {
        label,
        positions: item.positions,
        cursor: item.positions.indexOf(target),
      };
      setPlaylist({ label, position: target });
    }
  };

  // Плей/пауза карточки.  Пауза внутри отрывка запоминается: следующий плей
  // продолжает с места остановки, а не с начала отрывка.
  const togglePlayCard = (label: string): void => {
    const audio = audioRef.current;
    if (audio === null) {
      return;
    }
    if (playlist?.label === label) {
      audio.pause();
      return;
    }
    const position = cardPosition(label);
    const item = reviewSpeakers.find((entry) => entry.label === label);
    const fragment = position === undefined ? undefined : reviewFragments[position];
    if (position === undefined || item === undefined || fragment === undefined) {
      return;
    }
    const resume =
      audio.paused &&
      playlist === null &&
      audio.currentTime >= fragment.start_s - 0.3 &&
      audio.currentTime < fragment.end_s - 0.05;
    if (!resume) {
      playFragment(fragment.start_s);
    }
    playlistRef.current = {
      label,
      positions: item.positions,
      cursor: item.positions.indexOf(position),
    };
    setPlaylist({ label, position });
    if (resume) {
      void audio.play().catch(() => undefined);
    }
  };

  // Плеер: позиция обновляет ползунок; плейлист спикера по окончании отрывка
  // прыгает к следующему отрывку того же спикера (на конце списка — стоп);
  // одиночный фрагмент останавливается на своём конце.
  const handleAudioTimeUpdate = (): void => {
    const audio = audioRef.current;
    if (audio === null) {
      return;
    }
    setPlayerCurrent(audio.currentTime);
    const active = playlistRef.current;
    if (active === null) {
      const range = playRangeRef.current;
      if (range !== null && audio.currentTime >= range.end - 0.05) {
        // Конец фрагмента: пауза, обработчик onPause снимет диапазон.
        audio.pause();
      }
      return;
    }
    const position = active.positions[active.cursor];
    const fragment =
      position === undefined ? undefined : reviewFragments[position];
    if (position === undefined || fragment === undefined) {
      stopPlaylist();
      return;
    }
    if (audio.currentTime < fragment.end_s - 0.05) {
      return;
    }
    const cursor = active.cursor + 1;
    const nextPosition = active.positions[cursor];
    const nextFragment =
      nextPosition === undefined ? undefined : reviewFragments[nextPosition];
    if (nextPosition === undefined || nextFragment === undefined) {
      audio.pause();
      stopPlaylist();
      return;
    }
    active.cursor = cursor;
    setPlaylist({ label: active.label, position: nextPosition });
    // Карточка сфокусированного участника следует за воспроизведением.
    setFocusPositions((prev) => new Map(prev).set(active.label, nextPosition));
    audio.currentTime = Math.max(0, nextFragment.start_s - 0.2);
  };

  const handleAudioPause = (): void => {
    // Любая пауза (кнопкой плеера, концом фрагмента или концом плейлиста)
    // снимает и перескок по спикеру, и диапазон фрагмента.
    playRangeRef.current = null;
    if (playlistRef.current !== null) {
      stopPlaylist();
    }
  };

  // Текущий отрывок плейлиста подсвечивается и подтягивает список к себе.
  useEffect(() => {
    if (playlist === null) {
      return;
    }
    const item = reviewListRef.current?.querySelector(
      `[data-fragment-position="${playlist.position}"]`,
    );
    item?.scrollIntoView({ block: 'nearest' });
  }, [playlist]);

  // Выход из режима проверки снимает плейлист и сворачивает панель.
  useEffect(() => {
    if (!reviewMode) {
      playlistRef.current = null;
      setPlaylist(null);
      setSpeakersOpen(false);
    }
  }, [reviewMode]);

  const handleOpenFolder = async (): Promise<void> => {
    if (job === null) {
      return;
    }
    try {
      const bridgeResult = await openResultFolder(job.id);
      if (bridgeResult !== null) {
        if (!bridgeResult.ok) {
          showError(bridgeResult.error ?? 'Не удалось открыть папку результата.');
        }
        return;
      }
      await revealJobFolder(job.id);
    } catch (reason: unknown) {
      if (reason instanceof AuthError) {
        onAuthError();
        return;
      }
      showError(describeError(reason));
    }
  };

  const handleRevealSource = async (): Promise<void> => {
    if (job === null) {
      return;
    }
    setError(null);
    try {
      const bridgeResult = await revealSourceFile(job.id);
      if (bridgeResult !== null) {
        if (!bridgeResult.ok) {
          showError(bridgeResult.error ?? 'Не удалось открыть расположение файла.');
        }
        return;
      }
      // Browser fallback (dev mode): same endpoint through the core API.
      await revealJobSource(job.id);
    } catch (reason: unknown) {
      if (reason instanceof AuthError) {
        onAuthError();
        return;
      }
      showError(describeError(reason));
    }
  };

  const handleCopy = async (): Promise<void> => {
    if (viewText === '') {
      return;
    }
    try {
      // Саммари копируем свёрстанным: HTML берём из отрендеренного блока,
      // рядом кладём исходный текст (вставка в письмо сохраняет вид).
      const body =
        view === 'summary' ? document.querySelector('.summary-body') : null;
      if (body instanceof HTMLElement && typeof ClipboardItem === 'function') {
        await navigator.clipboard.write([
          new ClipboardItem({
            'text/html': new Blob([summaryEmailHtml(body)], { type: 'text/html' }),
            'text/plain': new Blob([viewText], { type: 'text/plain' }),
          }),
        ]);
        setNotice('Саммари скопировано с форматированием — можно вставить в письмо.');
        return;
      }
      await navigator.clipboard.writeText(viewText);
      setNotice('Текст скопирован в буфер обмена.');
    } catch {
      showError('Не удалось скопировать текст. Выделите его в поле вручную.');
    }
  };

  const handleSave = async (): Promise<void> => {
    if (job === null || job.status !== 'done' || view === null) {
      return;
    }
    const base = job.filename.replace(/\.[^.]+$/, '') || 'transcript';
    setSaving(true);
    setError(null);
    try {
      const bridgeResult = await saveResultAs(job.id, base, view);
      if (bridgeResult !== null) {
        if (bridgeResult.cancelled) {
          return;
        }
        if (!bridgeResult.ok) {
          showError(bridgeResult.error ?? 'Не удалось сохранить результат.');
          return;
        }
        setNotice(`Результат сохранён: ${bridgeResult.path ?? ''}`);
        return;
      }
      // Browser fallback: download the default format of the active view.
      const response = await fetch(
        `/api/v1/jobs/${encodeURIComponent(job.id)}/export?view=${view}`,
        {
          method: 'GET',
          credentials: 'same-origin',
          headers: {
            Accept: '*/*',
            ...(token !== null ? { Authorization: `Bearer ${token}` } : {}),
          },
          cache: 'no-store',
        },
      );
      if (!response.ok) {
        showError(`Сохранение не удалось (код ${response.status}).`);
        return;
      }
      const blob = await response.blob();
      const url = URL.createObjectURL(blob);
      const link = document.createElement('a');
      link.href = url;
      link.download = `${base}.txt`;
      link.click();
      URL.revokeObjectURL(url);
      setNotice('Результат сохранён в папку загрузок браузера.');
    } catch (reason: unknown) {
      if (reason instanceof AuthError) {
        onAuthError();
        return;
      }
      showError(describeError(reason));
    } finally {
      setSaving(false);
    }
  };

  const handleCancel = async (): Promise<void> => {
    if (job === null) {
      return;
    }
    try {
      const updated = await cancelJob(job.id);
      setJob(updated);
      setNotice('Задача отменена.');
    } catch (reason: unknown) {
      if (reason instanceof AuthError) {
        onAuthError();
        return;
      }
      showError(describeError(reason));
    }
  };

  const handleStart = async (): Promise<void> => {
    if (job === null) {
      return;
    }
    try {
      const updated = await startJob(job.id);
      setJob(updated);
      setNotice('Задача запущена.');
    } catch (reason: unknown) {
      if (reason instanceof AuthError) {
        onAuthError();
        return;
      }
      showError(describeError(reason));
    }
  };

  const handleRetry = async (): Promise<void> => {
    if (job === null) {
      return;
    }
    try {
      const updated = await retryJob(job.id);
      setJob(updated);
      setNotice('Задача перезапущена.');
    } catch (reason: unknown) {
      if (reason instanceof AuthError) {
        onAuthError();
        return;
      }
      showError(describeError(reason));
    }
  };

  const handleStageAction = async (
    stage: StageKey,
    action: StageAction,
  ): Promise<void> => {
    if (job === null || stageBusy !== null) {
      return;
    }
    setStageBusy(stage);
    setError(null);
    setErrorRetry(null);
    try {
      // Перезапуск диаризации уносит с собой выбранный на странице профиль:
      // "по настройкам" сбрасывает переопределение, группа — сохраняет его.
      // Для саммари так же передаётся выбранный словарь терминов.
      const options =
        stage === 'diarization' && action !== 'stop' && job.diarize_profile !== undefined
          ? { diarizeProfile: job.diarize_profile }
          : stage === 'summary' && action !== 'stop' && job.summary_glossary !== undefined
            ? { summaryGlossary: job.summary_glossary }
            : undefined;
      const updated = await stageAction(job.id, stage, action, options);
      setJob(updated);
      const label = STAGE_LABELS[stage];
      if (action === 'start') {
        setNotice(`Этап «${label}» запущен.`);
      } else if (action === 'stop') {
        setNotice(`Этап «${label}» остановлен.`);
      } else {
        setNotice(`Этап «${label}» перезапущен.`);
      }
    } catch (reason: unknown) {
      if (reason instanceof AuthError) {
        onAuthError();
        return;
      }
      showError(describeError(reason));
      await loadJob(true);
    } finally {
      setStageBusy(null);
    }
  };

  const recognitionDone = job?.stages?.recognition?.status === 'done';
  const canStartDiarization =
    job !== null && job.status === 'done' && recognitionDone && job.segments.length > 0;
  const canStartSummary =
    job !== null && job.status === 'done' && job.text.trim() !== '';

  const engine = globalModel === 'pyannote-segmentation-3.0' ? 'pyannote' : 'wespeaker';
  const availableProfiles = profiles?.[engine] ?? [];
  const effectiveProfile = profileDraft ?? job?.diarize_profile ?? '';
  const profileOptions: Array<{ value: string; label: string }> = [
    {
      value: '',
      label: 'Как в настройках',
    },
    ...availableProfiles.map((group) => ({ value: group.id, label: group.label })),
  ];
  const globalGroupLabel =
    availableProfiles.find((group) => group.id === globalProfile)?.label ?? globalProfile;
  const profileValue = effectiveProfile === '' ? '' : effectiveProfile;
  if (
    effectiveProfile !== '' &&
    availableProfiles.length > 0 &&
    !availableProfiles.some((group) => group.id === effectiveProfile)
  ) {
    profileOptions.push({ value: effectiveProfile, label: effectiveProfile });
  }
  const profileLabel =
    profileOptions.find((option) => option.value === profileValue)?.label ??
    globalGroupLabel;

  const handleProfileSelect = async (value: string | undefined): Promise<void> => {
    if (job === null || value === undefined) {
      return;
    }
    const previous = profileDraft ?? job.diarize_profile ?? '';
    setProfileDraft(value);
    try {
      const updated = await setJobDiarizeProfile(job.id, value);
      setJob(updated);
      setNotice(
        value === ''
          ? 'Пресет «Как в настройках»: при запуске диаризации применится пресет из настроек приложения.'
          : 'Пресет сохранён для этой задачи.',
      );
    } catch (reason: unknown) {
      setProfileDraft(previous);
      if (reason instanceof AuthError) {
        onAuthError();
        return;
      }
      showError(describeError(reason));
    }
  };

  const glossaryOptions: Array<{ value: string; label: string }> = [
    { value: '', label: 'Как в настройках' },
    { value: 'none', label: 'Не использовать' },
    { value: 'all', label: 'Весь словарь' },
    ...glossarySets.map((set) => ({
      value: `set:${set.id}`,
      label: `Комплект «${set.name}»`,
    })),
  ];
  const effectiveGlossary = glossaryDraft ?? job?.summary_glossary ?? '';
  const glossaryValue = effectiveGlossary;
  const glossaryLabel =
    glossaryOptions.find((option) => option.value === glossaryValue)?.label ??
    'Как в настройках';

  // Отчёт о словаре, применённом в саммари: источник и, после завершения,
  // сколько терминов реально ушло в промпты (при неполном словаре — отбор).
  const summaryGlossaryInfo: GlossaryReport | null | undefined =
    job?.stages?.summary?.glossary;
  const summaryGlossaryHint = ((): string | null => {
    if (!summaryGlossaryInfo) {
      return null;
    }
    if (summaryGlossaryInfo.error) {
      return `Словарь: ошибка — ${summaryGlossaryInfo.error}`;
    }
    const label = summaryGlossaryInfo.label ?? '—';
    if (
      summaryGlossaryInfo.partial === true &&
      summaryGlossaryInfo.passed !== undefined &&
      summaryGlossaryInfo.total !== undefined
    ) {
      return `Словарь: ${label} · передано ${summaryGlossaryInfo.passed} из ${summaryGlossaryInfo.total} терминов (отбор по совпадению с текстом)`;
    }
    if (summaryGlossaryInfo.total !== undefined) {
      return `Словарь: ${label} · терминов: ${summaryGlossaryInfo.total}`;
    }
    return `Словарь: ${label}`;
  })();

  const handleGlossarySelect = async (value: string | undefined): Promise<void> => {
    if (job === null || value === undefined) {
      return;
    }
    const previous = glossaryDraft ?? job.summary_glossary ?? '';
    setGlossaryDraft(value);
    try {
      const updated = await setJobSummaryGlossary(job.id, value);
      setJob(updated);
      setNotice(
        value === ''
          ? 'Словарь «Как в настройках»: при запуске саммари применится вариант из настроек приложения.'
          : 'Словарь сохранён для этой задачи.',
      );
    } catch (reason: unknown) {
      setGlossaryDraft(previous);
      if (reason instanceof AuthError) {
        onAuthError();
        return;
      }
      showError(describeError(reason));
    }
  };

  const subtitle =
    job === null
      ? 'Загрузка задачи…'
      : [
          statusLabel(job.status),
          formatDate(job.created_at),
          job.audio_format.toUpperCase(),
          formatBytes(job.size_bytes),
          job.duration_s !== null ? `аудио ${formatDuration(job.duration_s)}` : null,
          job.status !== 'queued'
            ? `время выполнения: ${formatDuration(jobElapsedSeconds(job, now))}`
            : null,
          speakerCount > 0 ? `спикеров: ${speakerCount}` : null,
          job.rtf !== null
            ? `скорость: ${job.rtf.toFixed(1).replace('.', ',')}× реального времени`
            : null,
        ]
          .filter((item): item is string => item !== null)
          .join(' · ');

  // Панель плеера — одна и та же в двух местах: полоса над карточками этапов
  // (готовая задача) и режим проверки спикеров.  Одновременно смонтирован
  // только один экземпляр: тулбар в режиме проверки скрыт, поэтому ref на
  // <audio> всегда указывает на работающий элемент.
  const playerPanel =
    audioUrl !== null ? (
      <div className="review-player">
        <button
          type="button"
          className="review-play review-play-main"
          aria-label={playerPlaying ? 'Пауза' : 'Воспроизвести запись'}
          onClick={togglePlayAll}
        >
          {playerPlaying ? <PauseRegular /> : <PlayRegular />}
        </button>
        <span className="review-clock">
          {formatClock(playerCurrent)}
          {' / '}
          {playerDuration > 0 ? formatClock(playerDuration) : '—:—'}
        </span>
        {/* Нативный range вместо Fluent Slider: полный контроль над стилем —
            тонкая дорожка с залитой пройденной частью и круглый бегунок. */}
        <input
          className="review-seek"
          type="range"
          min={0}
          max={playerDuration > 0 ? playerDuration : 1}
          step={0.1}
          value={Math.min(playerCurrent, playerDuration > 0 ? playerDuration : 1)}
          disabled={playerDuration === 0}
          onChange={(event) => {
            seekPlayer(Number(event.currentTarget.value));
          }}
          aria-label="Позиция воспроизведения"
          style={{ '--seek-fill': `${playerFillPercent}%` } as CSSProperties}
        />
        {/* Скрытый движок воспроизведения: управляется панелью выше. */}
        <audio
          ref={audioRef}
          className="review-audio"
          preload="metadata"
          src={audioUrl}
          onTimeUpdate={handleAudioTimeUpdate}
          onLoadedMetadata={() => {
            const engine = audioRef.current;
            if (engine !== null && Number.isFinite(engine.duration)) {
              setPlayerDuration(engine.duration);
            }
          }}
          onPlay={() => {
            setPlayerPlaying(true);
          }}
          onPause={handleAudioPause}
          onError={() => {
            // Формат не проигрался (запасной путь без конвертации).
            setAudioUrl(null);
          }}
        />
      </div>
    ) : null;

  return (
    <div className="job-page">
      <PageHeader
        title={job?.filename ?? 'Задача'}
        subtitle={subtitle}
        badge={
          job !== null ? (
            <Badge appearance="tint" color={statusColor(job.status)} size="medium">
              {statusLabel(job.status)}
            </Badge>
          ) : null
        }
        actions={
          // В режиме проверки «К очереди» не нужен: выход через «Готово»,
          // который сохраняет отчёт, — лишняя кнопка только мешает.
          reviewMode ? null : (
            <Button icon={<ArrowLeftRegular />} onClick={onBack}>
              К очереди
            </Button>
          )
        }
      />

      {/*
        Единая верхняя плашка: и сообщения, и ошибки.  Раньше ошибки этапов
        (например, сбой саммаризации) показывались отдельной плашкой внизу
        страницы — теперь всё выводится здесь, рядом с заголовком.
      */}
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
                  setErrorRetry(null);
                }}
              />
            }
          >
            {errorRetry?.kind === 'stage' ? (
              <Button
                appearance="subtle"
                icon={<ArrowClockwiseRegular />}
                disabled={stageBusy !== null}
                onClick={() => {
                  void handleStageAction(errorRetry.stage, 'restart');
                }}
              >
                Перезапустить
              </Button>
            ) : errorRetry?.kind === 'job' ? (
              <Button
                appearance="subtle"
                icon={<HistoryRegular />}
                onClick={() => {
                  void handleRetry();
                }}
              >
                Повторить
              </Button>
            ) : null}
          </MessageBarActions>
        </MessageBar>
      ) : notice !== null ? (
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

      {/* В режиме проверки тулбар не нужен: всё нужное — в панели проверки. */}
      {!reviewMode ? (
        <section className="job-toolbar surface" aria-label="Действия с задачей">
        <div className="job-toolbar-actions">
          {job !== null ? (
            <span className="job-profile-inline" aria-label="Пресет диаризации">
              <span className="job-profile-label">Пресет:</span>
              <Dropdown
                size="small"
                aria-label="Пресет диаризации для этой задачи"
                value={profileLabel}
                selectedOptions={[profileValue]}
                disabled={stageBusy !== null || profileOptions.length <= 1}
                onOptionSelect={(_event, data) => {
                  void handleProfileSelect(data.optionValue);
                }}
              >
                {profileOptions.map((option) => (
                  <Option key={option.value} value={option.value}>
                    {option.label}
                  </Option>
                ))}
              </Dropdown>
            </span>
          ) : null}
          {job !== null && job.status === 'done' ? (
            <span className="job-profile-inline" aria-label="Словарь терминов саммари">
              <span className="job-profile-label">Словарь:</span>
              <Dropdown
                size="small"
                aria-label="Словарь терминов для саммари на этой задаче"
                value={glossaryLabel}
                selectedOptions={[glossaryValue]}
                disabled={stageBusy !== null}
                onOptionSelect={(_event, data) => {
                  void handleGlossarySelect(data.optionValue);
                }}
              >
                {glossaryOptions.map((option) => (
                  <Option key={option.value} value={option.value}>
                    {option.label}
                  </Option>
                ))}
              </Dropdown>
            </span>
          ) : null}
          <div className="job-toolbar-buttons">
          {desktop ? (
            <Button
              size="small"
              icon={<FolderOpenRegular />}
              aria-label="Папка с результатом"
              title="Папка с результатом"
              onClick={() => {
                void handleOpenFolder();
              }}
              disabled={job === null}
            >
              <span className="job-toolbar-label">Папка</span>
            </Button>
          ) : null}
          {desktop ? (
            <Button
              size="small"
              icon={<DocumentArrowRightRegular />}
              aria-label="Исходный файл"
              title="Исходный файл"
              onClick={() => {
                void handleRevealSource();
              }}
              disabled={job === null}
            >
              <span className="job-toolbar-label">Исходный файл</span>
            </Button>
          ) : null}
          <Button
            size="small"
            icon={saving ? <Spinner size="tiny" /> : <SaveRegular />}
            aria-label="Сохранить как…"
            title="Сохранить как…"
            disabled={
              job === null ||
              job.status !== 'done' ||
              saving ||
              (job.text.trim() === '' && job.segments.length === 0)
            }
            onClick={() => {
              void handleSave();
            }}
          >
            <span className="job-toolbar-label">Сохранить как…</span>
          </Button>
          <Button
            size="small"
            icon={<CopyRegular />}
            aria-label={view === 'summary' ? 'Копировать саммари' : 'Копировать текст'}
            title={view === 'summary' ? 'Копировать саммари' : 'Копировать текст'}
            disabled={viewText === ''}
            onClick={() => {
              void handleCopy();
            }}
          >
            <span className="job-toolbar-label">Копировать</span>
          </Button>
          {job !== null && isActive(job.status) ? (
            <Button
              appearance="subtle"
              size="small"
              icon={<DismissRegular />}
              aria-label="Отменить задачу"
              title="Отменить задачу"
              onClick={() => {
                void handleCancel();
              }}
            >
              <span className="job-toolbar-label">Отменить</span>
            </Button>
          ) : null}
          {job !== null && job.status === 'queued' && job.paused ? (
            <Button
              appearance="subtle"
              size="small"
              icon={<PlayRegular />}
              aria-label="Запустить задачу"
              title="Запустить задачу"
              onClick={() => {
                void handleStart();
              }}
            >
              <span className="job-toolbar-label">Запустить</span>
            </Button>
          ) : null}
          </div>
        </div>

        {job !== null && !reviewMode ? (
          <>
            {job.status === 'done' ? (
              <div className="job-stage-player">
                {playerPanel ?? (
                  <p className="review-hint">Прослушивание недоступно.</p>
                )}
              </div>
            ) : null}
            <div className="job-stage-controls" aria-label="Управление этапами">
            <StageControl
              name="recognition"
              stage={job.stages.recognition}
              canStart={
                job.status !== 'done' && (!isActive(job.status) || job.paused === true)
              }
              busy={stageBusy !== null}
              now={now}
              onAction={(action) => {
                void handleStageAction('recognition', action);
              }}
            />
            <StageControl
              name="diarization"
              stage={job.stages.diarization}
              canStart={canStartDiarization}
              busy={stageBusy !== null}
              now={now}
              onAction={(action) => {
                void handleStageAction('diarization', action);
              }}
            />
            <StageControl
              name="summary"
              stage={job.stages.summary}
              canStart={canStartSummary}
              busy={stageBusy !== null}
              now={now}
              onAction={(action) => {
                void handleStageAction('summary', action);
              }}
            />
            </div>
          </>
        ) : null}

        {job !== null && effectiveProfile === '' ? (
          <span className="job-stage-profile-hint">
            Пресет из настроек: {globalGroupLabel}
          </span>
        ) : null}
        {summaryGlossaryHint !== null ? (
          <span className="job-stage-profile-hint">{summaryGlossaryHint}</span>
        ) : null}
        </section>
      ) : null}

      {job !== null && isActive(job.status) ? (
        <div className="transcript-progress job-live-progress" role="status" aria-live="polite">
          <ProgressBar value={job.progress} thickness="medium" />
          <span>{job.phase}</span>
        </div>
      ) : null}

      {job !== null &&
      job.status === 'done' &&
      resultViews !== null &&
      view !== null ? (
        <section
          className="transcript-panel job-transcript-panel surface"
          aria-labelledby="job-result-title"
        >
          {/* В режиме проверки шапка с кнопкой и переключателем вида — лишняя. */}
          {!reviewMode ? (
          <div className="transcript-head">
            <div>
              <h2 id="job-result-title" className="files-title">
                {RESULT_LABELS[view]}
              </h2>
              {view !== 'summary' ? (
                <p className="job-meta">
                  {job.segments.length > 0
                    ? `фрагментов: ${job.segments.length}`
                    : 'текст целиком'}
                  {view === 'diarization' && speakerCount > 0
                    ? ` · спикеров: ${speakerCount}`
                    : ''}
                </p>
              ) : null}
            </div>
            <div className="transcript-head-actions">
              {view === 'diarization' && job.segments.length > 0 ? (
                <Button
                  appearance={reviewMode ? 'primary' : 'secondary'}
                  icon={<PlayRegular />}
                  disabled={reviewBusy}
                  onClick={() => void enterReview()}
                >
                  Проверить спикеров
                </Button>
              ) : null}
              {resultViews.views.length > 1 ? (
                <Dropdown
                  aria-label="Результат разбора"
                  className="job-result-switch"
                  value={RESULT_LABELS[view]}
                  selectedOptions={[view]}
                  onOptionSelect={(_event, data) => {
                    if (data.optionValue !== undefined) {
                      setView(data.optionValue as ResultView);
                      setViewPicked(true);
                    }
                  }}
                >
                  {resultViews.views.map((key) => (
                    <Option key={key} value={key}>
                      {RESULT_LABELS[key]}
                    </Option>
                  ))}
                </Dropdown>
              ) : null}
            </div>
          </div>
          ) : null}
          {view === 'summary' && job.summary !== null ? (
            <SummaryBody summary={job.summary} />
          ) : view === 'summary' ? (
            // Задачи без структурированного JSON: summary_text — это markdown
            // (format_summary или свободный ответ модели), показываем оформленным.
            <div className="summary-body">
              <Markdown text={viewText} />
            </div>
          ) : reviewMode && view === 'diarization' ? (
            <div className="review-pane">
              {playerPanel ?? (
                <p className="review-hint">
                  Прослушивание недоступно — сверяйтесь по времени и тексту.
                </p>
              )}
              <div className="review-toolbar">
                <span className="review-count">
                  Исправлено: {reviewEdits.size} из {reviewFragments.length}
                </span>
                <div className="review-layout-switch" role="group" aria-label="Режим проверки">
                  <Button
                    size="small"
                    appearance={reviewLayout === 'speakers' ? 'primary' : 'secondary'}
                    onClick={() => setReviewLayout('speakers')}
                  >
                    По спикерам
                  </Button>
                  <Button
                    size="small"
                    appearance={reviewLayout === 'list' ? 'primary' : 'secondary'}
                    onClick={() => setReviewLayout('list')}
                  >
                    Список отрывков
                  </Button>
                </div>
                <div className="review-toolbar-buttons">
                  <Button
                    appearance="primary"
                    icon={<SaveRegular />}
                    disabled={reviewBusy}
                    onClick={() => void saveReview()}
                  >
                    Сохранить отчёт
                  </Button>
                  <Button
                    icon={<ArrowClockwiseRegular />}
                    disabled={reviewBusy || reviewEdits.size === 0}
                    onClick={resetReview}
                  >
                    Сбросить
                  </Button>
                  <Button
                    icon={<DismissRegular />}
                    disabled={reviewBusy}
                    onClick={() => void exitReview()}
                  >
                    Сохранить и выйти
                  </Button>
                </div>
              </div>
              {reviewSpeakers.length > 0 ? (
                <div
                  className={
                    reviewLayout === 'speakers'
                      ? 'review-speakers review-speakers-main'
                      : 'review-speakers'
                  }
                >
                  {reviewLayout === 'list' ? (
                    <button
                      type="button"
                      className="review-speakers-toggle"
                      aria-expanded={speakersOpen}
                      onClick={() => setSpeakersOpen((prev) => !prev)}
                    >
                      {speakersOpen ? <ChevronDownRegular /> : <ChevronRightRegular />}
                      <span className="review-speakers-title">
                        Спикеры: {reviewSpeakers.length}
                        {namedSpeakerCount > 0
                          ? ` · имён записано: ${namedSpeakerCount}`
                          : ''}
                      </span>
                      <span className="review-speakers-hint">
                        имя — в расшифровку и саммари; «объединить с…» объединяет
                        две метки одного голоса
                      </span>
                    </button>
                  ) : (
                    <div className="review-speakers-toggle">
                      <span className="review-speakers-title">
                        Спикеры: {reviewSpeakers.length}
                        {namedSpeakerCount > 0
                          ? ` · имён записано: ${namedSpeakerCount}`
                          : ''}
                      </span>
                      <span className="review-speakers-hint">
                        выберите спикера — под ним откроются его отрывки:
                        можно послушать и поправить метку или комментарий
                      </span>
                    </div>
                  )}
                  {reviewLayout === 'speakers' || speakersOpen ? (
                    <div
                      className={
                        reviewLayout === 'speakers'
                          ? 'review-speakers-list review-speakers-list-main'
                          : 'review-speakers-list'
                      }
                    >
                      {reviewSpeakers.map((item) => {
                        const focused = focusSpeaker === item.label;
                        const nowPosition = focused
                          ? cardPosition(item.label)
                          : undefined;
                        const playing = playlist?.label === item.label;
                        const nowFragment =
                          nowPosition === undefined
                            ? undefined
                            : reviewFragments[nowPosition];
                        const nowOriginal = nowFragment?.speaker ?? '';
                        const nowEffective =
                          nowPosition === undefined
                            ? ''
                            : (reviewEdits.get(nowPosition) ?? nowOriginal);
                        const nowEdited =
                          nowPosition !== undefined && reviewEdits.has(nowPosition);
                        const nowOptions =
                          nowOriginal === '' ||
                          reviewSpeakerOptions.includes(nowOriginal)
                            ? reviewSpeakerOptions
                            : [...reviewSpeakerOptions, nowOriginal];
                        const nowIndex =
                          nowPosition === undefined
                            ? -1
                            : item.positions.indexOf(nowPosition);
                        return (
                          <div key={item.label} className="review-speaker-block">
                            <div
                              className={
                                focused
                                  ? 'review-speaker-row review-speaker-focused'
                                  : 'review-speaker-row'
                              }
                            >
                              <button
                                type="button"
                                className="review-speaker-focus"
                                aria-expanded={focused}
                                title="Показать отрывки этого спикера"
                                onClick={() => toggleFocus(item.label)}
                              >
                                {focused ? (
                                  <ChevronDownRegular />
                                ) : (
                                  <ChevronRightRegular />
                                )}
                                {item.label}
                              </button>
                              {item.label !== NOISE_LABEL ? (
                                <input
                                  className="review-comment"
                                  type="text"
                                  placeholder="Имя спикера"
                                  value={speakerNames.get(item.label) ?? ''}
                                  onChange={(event) => {
                                    const value = event.target.value;
                                    setSpeakerNames((prev) => {
                                      const next = new Map(prev);
                                      if (value.trim() === '') {
                                        next.delete(item.label);
                                      } else {
                                        next.set(item.label, value);
                                      }
                                      return next;
                                    });
                                  }}
                                />
                              ) : null}
                              <select
                                className="review-merge"
                                value=""
                                aria-label={`Объединить ${item.label} с другим спикером`}
                                title="Один человек попал в две метки — выберите, с кем объединить"
                                onChange={(event) => {
                                  const target = event.target.value;
                                  if (target !== '') {
                                    mergeSpeaker(item.label, target);
                                  }
                                }}
                              >
                                <option value="">Объединить с…</option>
                                {reviewSpeakers
                                  .filter((other) => other.label !== item.label)
                                  .map((other) => {
                                    const name = speakerNames.get(other.label)?.trim();
                                    return (
                                      <option key={other.label} value={other.label}>
                                        {name ? `${name} (${other.label})` : other.label}
                                      </option>
                                    );
                                  })}
                              </select>
                              {item.label !== NOISE_LABEL ? (
                                <button
                                  type="button"
                                  className="review-noise"
                                  aria-label={`Пометить все отрывки ${item.label} как шум`}
                                  title="Это не спикер: реплики приписываются соседним спикерам в тексте"
                                  onClick={() => markSpeakerNoise(item.label)}
                                >
                                  Шум
                                </button>
                              ) : null}
                            </div>
                            {focused &&
                            nowFragment !== undefined &&
                            nowPosition !== undefined ? (
                              <div className="review-now">
                                <div className="review-now-controls">
                                  <button
                                    type="button"
                                    className="review-play"
                                    aria-label={`Предыдущий отрывок: ${item.label}`}
                                    disabled={audioUrl === null}
                                    onClick={() => stepCard(item.label, -1)}
                                  >
                                    <ArrowPreviousRegular />
                                  </button>
                                  <button
                                    type="button"
                                    className="review-play"
                                    aria-label={
                                      playing ? 'Пауза' : `Прослушать отрывки: ${item.label}`
                                    }
                                    disabled={audioUrl === null}
                                    onClick={() => togglePlayCard(item.label)}
                                  >
                                    {playing ? <PauseRegular /> : <PlayRegular />}
                                  </button>
                                  <button
                                    type="button"
                                    className="review-play"
                                    aria-label={`Следующий отрывок: ${item.label}`}
                                    disabled={audioUrl === null}
                                    onClick={() => stepCard(item.label, 1)}
                                  >
                                    <ArrowNextRegular />
                                  </button>
                                </div>
                                <div className="review-now-body">
                                  <div className="review-now-head">
                                    <span className="review-time">
                                      {formatClock(nowFragment.start_s)}–
                                      {formatClock(nowFragment.end_s)}
                                    </span>
                                    {nowIndex >= 0 ? (
                                      <span className="review-now-count">
                                        {nowIndex + 1} из {item.positions.length}
                                      </span>
                                    ) : null}
                                    <select
                                      className="review-select"
                                      value={nowEffective}
                                      aria-label="Спикер отрывка"
                                      onChange={(event) => {
                                        const value = event.target.value;
                                        setReviewEdits((prev) => {
                                          const next = new Map(prev);
                                          if (value === nowOriginal) {
                                            next.delete(nowPosition);
                                          } else {
                                            next.set(nowPosition, value);
                                          }
                                          return next;
                                        });
                                      }}
                                    >
                                      {nowOriginal === '' ? (
                                        <option value="">—</option>
                                      ) : null}
                                      {nowOptions.map((option) => {
                                        const name = speakerNames.get(option)?.trim();
                                        return (
                                          <option key={option} value={option}>
                                            {name ? `${name} (${option})` : option}
                                          </option>
                                        );
                                      })}
                                    </select>
                                  </div>
                                  <div className="review-text">{nowFragment.text}</div>
                                  {nowEdited ? (
                                    <input
                                      className="review-comment"
                                      type="text"
                                      placeholder="Комментарий (необязательно)"
                                      value={reviewComments.get(nowPosition) ?? ''}
                                      onChange={(event) => {
                                        const value = event.target.value;
                                        setReviewComments((prev) => {
                                          const next = new Map(prev);
                                          if (value === '') {
                                            next.delete(nowPosition);
                                          } else {
                                            next.set(nowPosition, value);
                                          }
                                          return next;
                                        });
                                      }}
                                    />
                                  ) : null}
                                </div>
                              </div>
                            ) : null}
                          </div>
                        );
                      })}
                    </div>
                  ) : null}
                </div>
              ) : null}
              {reviewLayout === 'list' ? (
              <ul className="review-list" ref={reviewListRef}>
                {reviewFragments.map((fragment, position) => {
                  const original = fragment.speaker ?? '';
                  const effective = reviewEdits.get(position) ?? original;
                  const edited = reviewEdits.has(position);
                  const playing = playlist?.position === position;
                  const rowOptions =
                    original === '' || reviewSpeakerOptions.includes(original)
                      ? reviewSpeakerOptions
                      : [...reviewSpeakerOptions, original];
                  return (
                    <li
                      key={position}
                      data-fragment-position={position}
                      className={
                        playing
                          ? 'review-item review-item-playing'
                          : edited
                            ? 'review-item review-item-edited'
                            : 'review-item'
                      }
                    >
                      <div className="review-item-top">
                        <button
                          type="button"
                          className="review-play"
                          aria-label={`Прослушать отрывок с ${formatClock(fragment.start_s)}`}
                          disabled={audioUrl === null}
                          onClick={() => playFragment(fragment.start_s, fragment.end_s)}
                        >
                          <PlayRegular />
                        </button>
                        <span className="review-time">
                          {formatClock(fragment.start_s)}–
                          {formatClock(fragment.end_s)}
                        </span>
                        <select
                          className="review-select"
                          value={effective}
                          aria-label="Спикер отрывка"
                          onChange={(event) => {
                            const value = event.target.value;
                            setReviewEdits((prev) => {
                              const next = new Map(prev);
                              if (value === original) {
                                next.delete(position);
                              } else {
                                next.set(position, value);
                              }
                              return next;
                            });
                          }}
                        >
                          {original === '' ? <option value="">—</option> : null}
                          {rowOptions.map((option) => {
                            const name = speakerNames.get(option)?.trim();
                            return (
                              <option key={option} value={option}>
                                {name ? `${name} (${option})` : option}
                              </option>
                            );
                          })}
                        </select>
                        {edited ? (
                          <span className="review-was">
                            Было: {original === '' ? '—' : original}
                          </span>
                        ) : null}
                      </div>
                      <div className="review-text">{fragment.text}</div>
                      {edited ? (
                        <input
                          className="review-comment"
                          type="text"
                          placeholder="Комментарий (необязательно)"
                          value={reviewComments.get(position) ?? ''}
                          onChange={(event) => {
                            const value = event.target.value;
                            setReviewComments((prev) => {
                              const next = new Map(prev);
                              if (value === '') {
                                next.delete(position);
                              } else {
                                next.set(position, value);
                              }
                              return next;
                            });
                          }}
                        />
                      ) : null}
                    </li>
                  );
                })}
              </ul>
              ) : null}
            </div>
          ) : (
            <Textarea
              className="job-transcript"
              readOnly
              resize="none"
              value={viewText === '' ? 'Речь не распознана.' : viewText}
              aria-label={RESULT_LABELS[view]}
            />
          )}
        </section>
      ) : null}
    </div>
  );
}
