import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';

interface MarkdownProps {
  text: string;
  /** Для строк внутри готовых списков: убирает внешние отступы блока. */
  inline?: boolean;
}

/** Markdown-рендер саммари: свободный ответ модели (кастомная инструкция)
 * приходит с разделами, списками и таблицами, а в JSON-полях модель иногда
 * добавляет выделение — показываем оформленным текстом, а не разметкой. */
export function Markdown({ text, inline }: MarkdownProps) {
  return (
    <div className={inline ? 'summary-md summary-md-inline' : 'summary-md'}>
      <ReactMarkdown remarkPlugins={[remarkGfm]}>{text}</ReactMarkdown>
    </div>
  );
}
