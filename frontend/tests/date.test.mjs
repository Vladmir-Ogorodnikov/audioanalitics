import { test } from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { transform } from "esbuild";

const source = await readFile(new URL("../src/date.ts", import.meta.url), "utf8");
const { code } = await transform(source, { loader: "ts", format: "esm" });
const { formatMoscowDate } = await import(`data:text/javascript;base64,${Buffer.from(code).toString("base64")}`);

const normalized = (s) => s.replace(/\s/g, " ");

test("UTC timestamps display Moscow time regardless of browser timezone", () => {
  assert.match(normalized(formatMoscowDate("2026-12-07T06:03:00Z")), /7 дек\.?,? 09:03 МСК/);
  assert.equal(formatMoscowDate("2026-12-07T06:03:00"), formatMoscowDate("2026-12-07T06:03:00Z"));
  assert.equal(formatMoscowDate("2026-12-07T08:03:00+02:00"), formatMoscowDate("2026-12-07T06:03:00Z"));
  assert.match(normalized(formatMoscowDate("2026-12-06T22:30:00Z")), /7 дек\.?,? 01:30 МСК/);
  assert.equal(formatMoscowDate("not-a-date"), "");
});
