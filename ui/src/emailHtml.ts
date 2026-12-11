/** HTML саммари для буфера обмена: тот же DOM, что на экране, но с
 * инлайн-стилями — почтовые клиенты (Outlook, Gmail) не видят CSS приложения,
 * поэтому оформление переносится в атрибуты style. */

const EMAIL_STYLES: Record<string, string> = {
  h1: 'font-size:17px;font-weight:600;margin:14px 0 8px;',
  h2: 'font-size:15px;font-weight:600;margin:12px 0 8px;',
  h3: 'font-size:14px;font-weight:600;margin:10px 0 6px;',
  h4: 'font-size:14px;font-weight:600;margin:10px 0 6px;',
  p: 'margin:0 0 10px;',
  ul: 'margin:0 0 10px;padding-left:22px;',
  ol: 'margin:0 0 10px;padding-left:22px;',
  li: 'margin:0 0 4px;',
  table: 'border-collapse:collapse;width:100%;margin:0 0 10px;font-size:13px;',
  th: 'border:1px solid #d1d1d1;padding:5px 8px;text-align:left;background:#f5f5f5;font-weight:600;',
  td: 'border:1px solid #d1d1d1;padding:5px 8px;text-align:left;',
  code: "font-family:Consolas,'Courier New',monospace;font-size:13px;background:#f5f5f5;padding:1px 4px;border-radius:3px;",
  pre: 'background:#f5f5f5;padding:10px 12px;border-radius:6px;overflow-x:auto;margin:0 0 10px;',
  blockquote: 'margin:0 0 10px;padding:2px 12px;border-left:3px solid #d1d1d1;color:#595959;',
  a: 'color:#0f6cbd;',
};

/* Секции структурированного саммари — стили по классу, тег у них обычный div/span. */
const EMAIL_CLASS_STYLES: Record<string, string> = {
  'summary-subtitle': 'font-size:12px;font-weight:600;color:#595959;margin:12px 0 6px;letter-spacing:0.05em;',
  'summary-owner': 'font-size:12px;color:#595959;',
  'segment-timer': 'font-size:12px;color:#595959;',
};

/** Свёрстанный HTML саммари: клонирует видимый блок и переносит стили
 * почтовых клиентов в инлайны. Обёртка задаёт шрифт всему письму. */
export function summaryEmailHtml(body: HTMLElement): string {
  const clone = body.cloneNode(true) as HTMLElement;
  const walk = (source: Element, target: Element): void => {
    const tag = target.tagName.toLowerCase();
    const firstClass = (target.getAttribute('class') ?? '').split(/\s+/)[0] ?? '';
    const style =
      (EMAIL_STYLES[tag] ?? '') + (firstClass !== '' ? EMAIL_CLASS_STYLES[firstClass] ?? '' : '');
    if (style !== '' && target instanceof HTMLElement) {
      target.style.cssText = style + target.style.cssText;
    }
    const sourceChildren = source.children;
    const targetChildren = target.children;
    for (let index = 0; index < targetChildren.length; index += 1) {
      const sourceChild = sourceChildren[index];
      const targetChild = targetChildren[index];
      if (sourceChild !== undefined && targetChild !== undefined) {
        walk(sourceChild, targetChild);
      }
    }
  };
  walk(body, clone);
  return (
    '<div style="font-family:\'Segoe UI\',Arial,sans-serif;font-size:14px;'
    + 'line-height:1.6;color:#1b1b1b;">'
    + clone.innerHTML
    + '</div>'
  );
}
