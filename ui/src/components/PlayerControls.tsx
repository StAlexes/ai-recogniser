import type { CSSProperties } from 'react';
import { PauseRegular, PlayRegular } from '@fluentui/react-icons';

// Общие элементы плеера: кнопка «play/пауза» и ползунок позиции с заливкой
// пройденной части.  Один источник разметки и стилей для панели плеера на
// странице задачи, режима проверки спикеров и ползунка громкости живой записи.

export function PlayButton({
  playing,
  primary = false,
  className = '',
  ariaLabel,
  onClick,
  disabled,
}: {
  playing: boolean;
  primary?: boolean;
  className?: string;
  ariaLabel: string;
  onClick: () => void;
  disabled?: boolean;
}) {
  const cls = ['review-play'];
  if (primary) {
    cls.push('review-play-main');
  }
  if (className) {
    cls.push(className);
  }
  return (
    <button type="button" className={cls.join(' ')} aria-label={ariaLabel} onClick={onClick} disabled={disabled}>
      {playing ? <PauseRegular /> : <PlayRegular />}
    </button>
  );
}

export function SeekSlider({
  min,
  max,
  step,
  value,
  disabled,
  onChange,
  ariaLabel,
  className = '',
}: {
  min: number;
  max: number;
  step: number;
  value: number;
  disabled?: boolean;
  onChange: (value: number) => void;
  ariaLabel: string;
  className?: string;
}) {
  // Доля пройденного пути для заливки дорожки (0…100) — приходит в CSS через
  // переменную: градиент дорожки красится от неё без пересборки классов.
  const span = max - min;
  const fill = span > 0 ? Math.min(100, Math.max(0, ((value - min) / span) * 100)) : 0;
  const cls = ['seek-slider'];
  if (className) {
    cls.push(className);
  }
  return (
    <input
      type="range"
      className={cls.join(' ')}
      min={min}
      max={max}
      step={step}
      value={value}
      disabled={disabled}
      onChange={(event) => onChange(Number(event.currentTarget.value))}
      aria-label={ariaLabel}
      style={{ '--seek-fill': `${fill}%` } as CSSProperties}
    />
  );
}
