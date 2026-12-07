import { test } from "node:test";
import assert from "node:assert/strict";
import { formatMoscowDate } from "../src/date.ts";

const normalized = (s) => s.replace(/\s/g, " ");

test("UTC timestamps display Moscow time regardless of browser timezone", () => {
  assert.match(normalized(formatMoscowDate("2026-12-07T06:03:00Z")), /7 дек\.?,? 09:03 МСК/);
  assert.equal(formatMoscowDate("2026-12-07T06:03:00"), formatMoscowDate("2026-12-07T06:03:00Z"));
  assert.equal(formatMoscowDate("2026-12-07T08:03:00+02:00"), formatMoscowDate("2026-12-07T06:03:00Z"));
  assert.match(normalized(formatMoscowDate("2026-12-06T22:30:00Z")), /7 дек\.?,? 01:30 МСК/);
  assert.equal(formatMoscowDate("not-a-date"), "");
});
