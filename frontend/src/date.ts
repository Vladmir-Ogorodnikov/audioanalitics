/** Дата добавления записи: SQLite и старые версии API возвращают UTC без суффикса. */
export function formatMoscowDate(iso: string): string {
  // ISO timestamps с явно указанным смещением нельзя считать локальным UTC повторно.
  const hasTimezone = /(?:z|[+-]\d{2}:?\d{2})$/i.test(iso);
  const date = new Date(hasTimezone ? iso : `${iso}Z`);
  if (Number.isNaN(date.getTime())) return "";
  return `${new Intl.DateTimeFormat("ru-RU", {
    timeZone: "Europe/Moscow",
    day: "numeric",
    month: "short",
    hour: "2-digit",
    minute: "2-digit",
  }).format(date)} МСК`;
}
