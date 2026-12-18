import { useEffect, useMemo, useRef, useState } from 'react';
import {
  Badge,
  Button,
  Checkbox,
  Input,
  MessageBar,
  MessageBarActions,
  MessageBarBody,
  Spinner,
  Textarea,
} from '@fluentui/react-components';
import {
  AddRegular,
  ArrowClockwiseRegular,
  ArrowUploadRegular,
  BookOpenRegular,
  DeleteRegular,
  DismissRegular,
  EditRegular,
  SearchRegular,
} from '@fluentui/react-icons';
import {
  ApiError,
  AuthError,
  createGlossaryEntry,
  createGlossarySet,
  deleteGlossaryEntry,
  deleteGlossarySet,
  getGlossaryEntries,
  getGlossarySets,
  importGlossaryFile,
  updateGlossaryEntry,
  updateGlossarySet,
} from '../api';
import type { GlossaryEntry, GlossaryImportReport, GlossarySet } from '../api';
import { PageHeader } from '../components/PageHeader';

interface GlossaryPageProps {
  onAuthError: () => void;
}

type Tab = 'terms' | 'sets';

interface EntryDraft {
  id: string | null;
  term: string;
  variants: string;
  note: string;
}

interface SetDraft {
  id: string | null;
  name: string;
  entryIds: string[];
}

const EMPTY_ENTRY: EntryDraft = { id: null, term: '', variants: '', note: '' };

function describeError(reason: unknown, fallback: string): string {
  if (reason instanceof ApiError) {
    return reason.message;
  }
  return fallback;
}

/** «кад, кэд» → ["кад", "кэд"] — варианты вводятся через запятую. */
function parseVariants(raw: string): string[] {
  return raw
    .split(',')
    .map((variant) => variant.trim())
    .filter((variant) => variant !== '');
}

export function GlossaryPage({ onAuthError }: GlossaryPageProps) {
  const [entries, setEntries] = useState<GlossaryEntry[]>([]);
  const [sets, setSets] = useState<GlossarySet[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [tab, setTab] = useState<Tab>('terms');
  const [filter, setFilter] = useState('');
  const [entryDraft, setEntryDraft] = useState<EntryDraft | null>(null);
  const [setDraft, setSetDraft] = useState<SetDraft | null>(null);
  const [saving, setSaving] = useState(false);
  const [importing, setImporting] = useState(false);
  const [importReport, setImportReport] = useState<GlossaryImportReport | null>(
    null,
  );
  const importInputRef = useRef<HTMLInputElement | null>(null);

  const handleAuth = (reason: unknown): boolean => {
    if (reason instanceof AuthError) {
      onAuthError();
      return true;
    }
    return false;
  };

  const load = async (): Promise<void> => {
    setLoading(true);
    setError(null);
    try {
      const [entryResponse, setResponse] = await Promise.all([
        getGlossaryEntries(),
        getGlossarySets(),
      ]);
      setEntries(entryResponse.items);
      setSets(setResponse.items);
    } catch (reason: unknown) {
      if (!handleAuth(reason)) {
        setError(describeError(reason, 'Не удалось загрузить словарь.'));
      }
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void load();
    // onAuthError стабилен в App; загрузка — один раз при открытии страницы.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const termsById = useMemo(() => {
    const map = new Map<string, GlossaryEntry>();
    for (const entry of entries) {
      map.set(entry.id, entry);
    }
    return map;
  }, [entries]);

  const filteredEntries = useMemo(() => {
    const needle = filter.trim().toLowerCase();
    if (needle === '') {
      return entries;
    }
    return entries.filter(
      (entry) =>
        entry.term.toLowerCase().includes(needle) ||
        entry.variants.some((variant) => variant.toLowerCase().includes(needle)) ||
        entry.note.toLowerCase().includes(needle),
    );
  }, [entries, filter]);

  const saveEntry = async (): Promise<void> => {
    if (entryDraft === null || saving) {
      return;
    }
    const term = entryDraft.term.trim();
    if (term === '') {
      setError('Термин не может быть пустым.');
      return;
    }
    setSaving(true);
    setError(null);
    const payload = {
      term,
      variants: parseVariants(entryDraft.variants),
      note: entryDraft.note.trim(),
    };
    try {
      if (entryDraft.id === null) {
        const created = await createGlossaryEntry(payload);
        setEntries((current) =>
          [...current, created].sort((a, b) => a.term.localeCompare(b.term, 'ru')),
        );
      } else {
        const updated = await updateGlossaryEntry(entryDraft.id, payload);
        setEntries((current) =>
          current
            .map((entry) => (entry.id === updated.id ? updated : entry))
            .sort((a, b) => a.term.localeCompare(b.term, 'ru')),
        );
      }
      setEntryDraft(null);
    } catch (reason: unknown) {
      if (!handleAuth(reason)) {
        setError(describeError(reason, 'Не удалось сохранить термин.'));
      }
    } finally {
      setSaving(false);
    }
  };

  const removeEntry = async (id: string): Promise<void> => {
    setError(null);
    try {
      await deleteGlossaryEntry(id);
      setEntries((current) => current.filter((entry) => entry.id !== id));
      setSets((current) =>
        current.map((set) => ({
          ...set,
          entry_ids: set.entry_ids.filter((entryId) => entryId !== id),
        })),
      );
    } catch (reason: unknown) {
      if (!handleAuth(reason)) {
        setError(describeError(reason, 'Не удалось удалить термин.'));
      }
    }
  };

  const handleImportFile = async (file: File): Promise<void> => {
    setImporting(true);
    setError(null);
    setImportReport(null);
    try {
      const report = await importGlossaryFile(file);
      setImportReport(report);
      const refreshed = await getGlossaryEntries();
      setEntries(refreshed.items);
    } catch (reason: unknown) {
      if (!handleAuth(reason)) {
        setError(describeError(reason, 'Не удалось импортировать файл.'));
      }
    } finally {
      setImporting(false);
    }
  };

  const saveSet = async (): Promise<void> => {
    if (setDraft === null || saving) {
      return;
    }
    const name = setDraft.name.trim();
    if (name === '') {
      setError('Название комплекта не может быть пустым.');
      return;
    }
    setSaving(true);
    setError(null);
    const payload = { name, entry_ids: setDraft.entryIds };
    try {
      if (setDraft.id === null) {
        const created = await createGlossarySet(payload);
        setSets((current) =>
          [...current, created].sort((a, b) => a.name.localeCompare(b.name, 'ru')),
        );
      } else {
        const updated = await updateGlossarySet(setDraft.id, payload);
        setSets((current) =>
          current
            .map((item) => (item.id === updated.id ? updated : item))
            .sort((a, b) => a.name.localeCompare(b.name, 'ru')),
        );
      }
      setSetDraft(null);
    } catch (reason: unknown) {
      if (!handleAuth(reason)) {
        setError(describeError(reason, 'Не удалось сохранить комплект.'));
      }
    } finally {
      setSaving(false);
    }
  };

  const removeSet = async (id: string): Promise<void> => {
    setError(null);
    try {
      await deleteGlossarySet(id);
      setSets((current) => current.filter((set) => set.id !== id));
    } catch (reason: unknown) {
      if (!handleAuth(reason)) {
        setError(describeError(reason, 'Не удалось удалить комплект.'));
      }
    }
  };

  const toggleSetMember = (entryId: string): void => {
    setSetDraft((current) => {
      if (current === null) {
        return current;
      }
      const has = current.entryIds.includes(entryId);
      return {
        ...current,
        entryIds: has
          ? current.entryIds.filter((id) => id !== entryId)
          : [...current.entryIds, entryId],
      };
    });
  };

  const busy = loading || saving;

  return (
    <>
      <PageHeader
        title="Словарь терминов"
        subtitle="Названия, продукты и сокращения, которые подсказываются модели саммари"
        badge={
          <Badge appearance="tint" color="informative">
            терминов: {entries.length}
          </Badge>
        }
        actions={
          <Button
            icon={loading ? <Spinner size="tiny" /> : <ArrowClockwiseRegular />}
            disabled={loading}
            onClick={() => {
              void load();
            }}
          >
            Обновить
          </Button>
        }
      />

      <section className="kb-hero surface" aria-labelledby="glossary-hero-title">
        <span className="kb-hero-icon" aria-hidden="true">
          <BookOpenRegular fontSize={26} />
        </span>
        <div className="kb-hero-body">
          <h2 id="glossary-hero-title" className="kb-hero-title">
            Как это работает
          </h2>
          <p className="kb-hero-text">
            Перед саммари выбранный набор терминов уходит модели вместе с расшифровкой:
            она пишет названия и сокращения так, как задано здесь (например, CAD, а не
            «кад»). Словарь — только подсказка: он не меняет саму расшифровку и не
            добавляет фактов. Выберите, какой набор передавать, в настройках саммари
            или на конкретной записи.
          </p>
        </div>
      </section>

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

      {importReport !== null ? (
        <MessageBar
          intent={importReport.errors.length > 0 ? 'warning' : 'success'}
          className="queue-notice"
        >
          <MessageBarBody>
            Импорт из Excel: добавлено {importReport.added}, обновлено{' '}
            {importReport.updated}
            {importReport.skipped > 0
              ? `, пропущено пустых строк: ${importReport.skipped}`
              : ''
            }
            {importReport.errors.length > 0 ? '.' : ''}
            {importReport.errors.length > 0 ? (
              <ul className="glossary-import-errors">
                {importReport.errors.slice(0, 5).map((item) => (
                  <li key={item.row}>
                    Строка {item.row}: {item.error}
                  </li>
                ))}
                {importReport.errors.length > 5 ? (
                  <li>и ещё {importReport.errors.length - 5}…</li>
                ) : null}
              </ul>
            ) : null}
          </MessageBarBody>
          <MessageBarActions
            containerAction={
              <Button
                appearance="transparent"
                icon={<DismissRegular />}
                aria-label="Скрыть отчёт импорта"
                onClick={() => {
                  setImportReport(null);
                }}
              />
            }
          />
        </MessageBar>
      ) : null}

      <div className="glossary-tabs" role="tablist" aria-label="Разделы словаря">
        <Button
          role="tab"
          aria-selected={tab === 'terms'}
          appearance={tab === 'terms' ? 'primary' : 'secondary'}
          onClick={() => {
            setTab('terms');
          }}
        >
          Термины ({entries.length})
        </Button>
        <Button
          role="tab"
          aria-selected={tab === 'sets'}
          appearance={tab === 'sets' ? 'primary' : 'secondary'}
          onClick={() => {
            setTab('sets');
          }}
        >
          Комплекты ({sets.length})
        </Button>
      </div>

      {tab === 'terms' ? (
        <section aria-label="Термины словаря">
          <div className="glossary-toolbar">
            <Input
              className="glossary-filter"
              value={filter}
              placeholder="Поиск по терминам и вариантам"
              aria-label="Поиск по словарю"
              contentBefore={<SearchRegular />}
              onChange={(_event, data) => {
                setFilter(data.value);
              }}
            />
            <input
              ref={importInputRef}
              type="file"
              accept=".xlsx,.xlsm"
              className="glossary-import-input"
              aria-hidden="true"
              tabIndex={-1}
              onChange={(event) => {
                const file = event.target.files?.[0];
                event.target.value = '';
                if (file !== undefined) {
                  void handleImportFile(file);
                }
              }}
            />
            <Button
              icon={<ArrowUploadRegular />}
              disabled={importing}
              title={
                'Первый лист Excel: термин | варианты (через запятую) | пояснение. ' +
                'Существующие термины обновляются.'
              }
              onClick={() => importInputRef.current?.click()}
            >
              {importing ? 'Импорт…' : 'Импорт из Excel'}
            </Button>
            <Button
              appearance="primary"
              icon={<AddRegular />}
              disabled={entryDraft !== null}
              onClick={() => {
                setEntryDraft({ ...EMPTY_ENTRY });
              }}
            >
              Добавить термин
            </Button>
          </div>

          {entryDraft !== null ? (
            <form
              className="glossary-editor surface"
              onSubmit={(event) => {
                event.preventDefault();
                void saveEntry();
              }}
            >
              <h3 className="files-title">
                {entryDraft.id === null ? 'Новый термин' : 'Правка термина'}
              </h3>
              <label className="glossary-field">
                <span>Термин (как писать в саммари)</span>
                <Input
                  value={entryDraft.term}
                  placeholder="CAD"
                  required
                  onChange={(_event, data) => {
                    setEntryDraft({ ...entryDraft, term: data.value });
                  }}
                />
              </label>
              <label className="glossary-field">
                <span>Варианты распознавания (через запятую)</span>
                <Input
                  value={entryDraft.variants}
                  placeholder="кад, кэд"
                  onChange={(_event, data) => {
                    setEntryDraft({ ...entryDraft, variants: data.value });
                  }}
                />
              </label>
              <label className="glossary-field">
                <span>Пояснение (необязательно)</span>
                <Textarea
                  value={entryDraft.note}
                  placeholder="Система автоматизированного проектирования"
                  rows={2}
                  onChange={(_event, data) => {
                    setEntryDraft({ ...entryDraft, note: data.value });
                  }}
                />
              </label>
              <div className="glossary-editor-actions">
                <Button type="submit" appearance="primary" disabled={busy}>
                  {saving ? 'Сохранение…' : 'Сохранить'}
                </Button>
                <Button
                  type="button"
                  disabled={busy}
                  onClick={() => {
                    setEntryDraft(null);
                  }}
                >
                  Отмена
                </Button>
              </div>
            </form>
          ) : null}

          {loading ? (
            <p className="empty-note">Загрузка…</p>
          ) : filteredEntries.length === 0 ? (
            <p className="empty-note">
              {filter.trim() === ''
                ? 'Словарь пуст. Добавьте первый термин — например, CAD с вариантом «кад».'
                : 'По этому фильтру ничего не найдено.'}
            </p>
          ) : (
            <div className="glossary-list">
              {filteredEntries.map((entry) => (
                <article className="glossary-item surface" key={entry.id}>
                  <div className="glossary-item-head">
                    <span className="glossary-term">{entry.term}</span>
                    <div className="glossary-item-actions">
                      <Button
                        appearance="subtle"
                        icon={<EditRegular />}
                        aria-label={`Править ${entry.term}`}
                        disabled={entryDraft !== null}
                        onClick={() => {
                          setEntryDraft({
                            id: entry.id,
                            term: entry.term,
                            variants: entry.variants.join(', '),
                            note: entry.note,
                          });
                        }}
                      />
                      <Button
                        appearance="subtle"
                        icon={<DeleteRegular />}
                        aria-label={`Удалить ${entry.term}`}
                        onClick={() => {
                          void removeEntry(entry.id);
                        }}
                      />
                    </div>
                  </div>
                  {entry.variants.length > 0 ? (
                    <p className="glossary-variants">
                      может звучать как:{' '}
                      {entry.variants.map((variant) => (
                        <Badge key={variant} appearance="tint" size="small">
                          {variant}
                        </Badge>
                      ))}
                    </p>
                  ) : null}
                  {entry.note !== '' ? (
                    <p className="glossary-note">{entry.note}</p>
                  ) : null}
                </article>
              ))}
            </div>
          )}
        </section>
      ) : (
        <section aria-label="Комплекты терминов">
          <div className="glossary-toolbar">
            <p className="glossary-toolbar-note">
              Комплект — набор терминов под узкую тему: можно скормить модели весь
              словарь или только подходящий комплект.
            </p>
            <Button
              appearance="primary"
              icon={<AddRegular />}
              disabled={setDraft !== null || entries.length === 0}
              title={entries.length === 0 ? 'Сначала добавьте термины' : undefined}
              onClick={() => {
                setSetDraft({ id: null, name: '', entryIds: [] });
              }}
            >
              Создать комплект
            </Button>
          </div>

          {setDraft !== null ? (
            <form
              className="glossary-editor surface"
              onSubmit={(event) => {
                event.preventDefault();
                void saveSet();
              }}
            >
              <h3 className="files-title">
                {setDraft.id === null ? 'Новый комплект' : 'Правка комплекта'}
              </h3>
              <label className="glossary-field">
                <span>Название</span>
                <Input
                  value={setDraft.name}
                  placeholder="Проектирование"
                  required
                  onChange={(_event, data) => {
                    setSetDraft({ ...setDraft, name: data.value });
                  }}
                />
              </label>
              <fieldset className="glossary-members">
                <legend>Термины комплекта</legend>
                {entries.length === 0 ? (
                  <p className="empty-note">В словаре пока нет терминов.</p>
                ) : (
                  entries.map((entry) => (
                    <Checkbox
                      key={entry.id}
                      label={entry.term}
                      checked={setDraft.entryIds.includes(entry.id)}
                      onChange={() => {
                        toggleSetMember(entry.id);
                      }}
                    />
                  ))
                )}
              </fieldset>
              <div className="glossary-editor-actions">
                <Button type="submit" appearance="primary" disabled={busy}>
                  {saving ? 'Сохранение…' : 'Сохранить'}
                </Button>
                <Button
                  type="button"
                  disabled={busy}
                  onClick={() => {
                    setSetDraft(null);
                  }}
                >
                  Отмена
                </Button>
              </div>
            </form>
          ) : null}

          {loading ? (
            <p className="empty-note">Загрузка…</p>
          ) : sets.length === 0 ? (
            <p className="empty-note">
              Комплектов пока нет. Создайте один — например, «Проектирование» для
              узкой темы.
            </p>
          ) : (
            <div className="glossary-list">
              {sets.map((set) => (
                <article className="glossary-item surface" key={set.id}>
                  <div className="glossary-item-head">
                    <span className="glossary-term">{set.name}</span>
                    <div className="glossary-item-actions">
                      <Button
                        appearance="subtle"
                        icon={<EditRegular />}
                        aria-label={`Править ${set.name}`}
                        disabled={setDraft !== null}
                        onClick={() => {
                          setSetDraft({
                            id: set.id,
                            name: set.name,
                            entryIds: [...set.entry_ids],
                          });
                        }}
                      />
                      <Button
                        appearance="subtle"
                        icon={<DeleteRegular />}
                        aria-label={`Удалить ${set.name}`}
                        onClick={() => {
                          void removeSet(set.id);
                        }}
                      />
                    </div>
                  </div>
                  <p className="glossary-variants">
                    терминов: {set.entry_ids.length}
                    {set.entry_ids.length > 0 ? ' · ' : ''}
                    {set.entry_ids
                      .map((entryId) => termsById.get(entryId)?.term)
                      .filter((term): term is string => term !== undefined)
                      .join(', ')}
                  </p>
                </article>
              ))}
            </div>
          )}
        </section>
      )}
    </>
  );
}
