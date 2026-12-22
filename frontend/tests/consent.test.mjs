import { test, after, afterEach } from "node:test";
import assert from "node:assert/strict";
import { mkdir, rm } from "node:fs/promises";
import { fileURLToPath, pathToFileURL } from "node:url";
import { dirname, resolve } from "node:path";
import { build } from "esbuild";
import { JSDOM } from "jsdom";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const bundleDir = resolve(root, "node_modules/.cache/consent-tests");
await mkdir(bundleDir, { recursive: true });
await build({
  entryPoints: [resolve(root, "src/components/LibraryView.tsx")],
  outfile: resolve(bundleDir, "library.mjs"),
  bundle: true,
  format: "esm",
  platform: "browser",
  external: ["react", "react-dom", "react/jsx-runtime"],
  logLevel: "silent",
});

const dom = new JSDOM("<!doctype html><html><body></body></html>", { url: "http://localhost/" });
for (const name of ["window", "document", "navigator", "HTMLElement", "HTMLDialogElement", "File", "FormData", "Event", "MouseEvent"]) {
  Object.defineProperty(globalThis, name, { configurable: true, value: dom.window[name] });
}
globalThis.IS_REACT_ACT_ENVIRONMENT = true;
// jsdom has no implementation of the native top-layer dialog API.
dom.window.HTMLDialogElement.prototype.showModal = function () { this.setAttribute("open", ""); };
const React = (await import("react")).default;
const { render, screen, cleanup, waitFor, fireEvent, within } = await import("@testing-library/react");
const userEvent = (await import("@testing-library/user-event")).default;
const { LibraryView } = await import(pathToFileURL(resolve(bundleDir, "library.mjs")).href);

afterEach(() => cleanup());
after(async () => { dom.window.close(); await rm(bundleDir, { recursive: true, force: true }); });

async function prepare() {
  const calls = [];
  globalThis.fetch = async (url, options) => {
    calls.push({ url, options });
    return { ok: true, json: async () => ({ id: 1 }) };
  };
  const user = userEvent.setup({ document: dom.window.document });
  const result = render(React.createElement(LibraryView, {
    recordings: [], searchQuery: "", onSearchChange() {}, onOpenRecording() {},
    onRefresh() {}, onNotify() {}, onError(err) { throw new Error(err); },
  }));
  const input = result.container.querySelector('input[type="file"]');
  await user.upload(input, new File(["audio"], "lecture.wav", { type: "audio/wav" }));
  return { user, calls };
}

test("empty library offers file upload without the demo action", () => {
  const calls = [];
  globalThis.fetch = (...args) => { calls.push(args); throw new Error("unexpected request"); };
  render(React.createElement(LibraryView, {
    recordings: [], searchQuery: "", onSearchChange() {}, onOpenRecording() {},
    onRefresh() {}, onNotify() {}, onError(err) { throw new Error(err); },
  }));
  assert.ok(screen.getByRole("button", { name: "Выбрать файл" }));
  assert.equal(screen.queryByRole("button", { name: "Демо-запись" }), null);
  assert.match(screen.getByText(/Записей пока нет/).textContent, /Загрузите аудиофайл/);
  assert.doesNotMatch(screen.getByText(/Записей пока нет/).textContent, /демо/i);
  assert.equal(calls.length, 0);
});

test("agreement appears before upload and acceptance starts full pipeline with options off", async () => {
  const { user, calls } = await prepare();
  await user.click(screen.getByRole("button", { name: "Параметры" }));
  assert.equal(screen.getByLabelText("Разделять по спикерам").checked, false);
  assert.equal(screen.getByLabelText("Точные таймкоды слов").checked, false);
  await user.click(screen.getByRole("button", { name: "Расшифровать" }));
  assert.ok(screen.getByRole("dialog", { name: "Согласие на создание конспекта" }));
  assert.equal(calls.length, 0);
  assert.match(screen.getByText(/Аудиофайл в DeepSeek не отправляется/).textContent, /личные данные/);
  await user.click(screen.getByRole("button", { name: "Согласен и начать" }));
  await waitFor(() => assert.equal(calls.length, 1));
  const data = calls[0].options.body;
  assert.equal(data.get("deepseek_consent"), "true");
  assert.equal(data.get("diarize"), "false");
  assert.equal(data.get("align_words"), "false");
  assert.equal(data.get("file").name, "lecture.wav");
});

test("cancel or Escape do not upload; separate local-only choice sends no consent", async () => {
  const { user, calls } = await prepare();
  await user.click(screen.getByRole("button", { name: "Расшифровать" }));
  await user.click(within(screen.getByRole("dialog")).getByRole("button", { name: "Отмена" }));
  assert.equal(calls.length, 0);
  await user.click(screen.getByRole("button", { name: "Расшифровать" }));
  fireEvent(screen.getByRole("dialog"), new Event("cancel", { bubbles: true, cancelable: true }));
  assert.equal(calls.length, 0);
  await user.click(screen.getByRole("button", { name: "Расшифровать" }));
  await user.click(screen.getByRole("button", { name: "Только расшифровка" }));
  await waitFor(() => assert.equal(calls.length, 1));
  assert.equal(calls[0].options.body.get("deepseek_consent"), "false");
});

test("user can enable both options before consenting", async () => {
  const { user, calls } = await prepare();
  await user.click(screen.getByRole("button", { name: "Параметры" }));
  await user.click(screen.getByLabelText("Разделять по спикерам"));
  await user.click(screen.getByLabelText("Точные таймкоды слов"));
  await user.click(screen.getByRole("button", { name: "Расшифровать" }));
  await user.click(screen.getByRole("button", { name: "Согласен и начать" }));
  await waitFor(() => assert.equal(calls.length, 1));
  assert.equal(calls[0].options.body.get("diarize"), "true");
  assert.equal(calls[0].options.body.get("align_words"), "true");
  assert.equal(calls[0].options.body.get("deepseek_consent"), "true");
});
