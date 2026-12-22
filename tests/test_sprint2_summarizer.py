"""Интеграционные и модульные тесты Спринта 2: Ollama (qwen2.5:3b), верификация таймкодов, NER и экспорт DOCX/MD/SRT."""
from __future__ import annotations

import io
import json
import threading
import time
import zipfile
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from fastapi.testclient import TestClient

from audioanalytic.cli import main as cli_main
from audioanalytic.config import LlmConfig, ServerSettings
from audioanalytic.models import Segment, Transcript
from audioanalytic.server.app import create_app
from audioanalytic.summarizer import (
    generate_summary_for_turns,
    ground_and_verify_thesis,
    probe_llm_service,
)


class _FakeOllamaHandler(BaseHTTPRequestHandler):
    calls: list[dict] = []

    def log_message(self, format: str, *args) -> None:  # noqa: A003
        return

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/api/tags":
            payload = {"models": [{"name": "qwen2.5:3b", "size": 1950000000}]}
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(raw)
            return
        self.send_response(404)
        self.end_headers()

    def do_POST(self) -> None:  # noqa: N802
        if self.path == "/v1/chat/completions":
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            self.__class__.calls.append(body)

            summary_obj = {
                "goal": "Изучение метода наименьших квадратов и условий теоремы Гаусса — Маркова.",
                "key_concepts": [
                    {
                        "term": "Метод наименьших квадратов",
                        "definition": "Способ оценки параметров регрессии путём минимизации суммы квадратов остатков.",
                    },
                    {
                        "term": "Гомоскедастичность",
                        "definition": "Постоянство дисперсии случайных ошибок наблюдения.",
                    },
                ],
                "theses": [
                    {
                        "timecode": "[00:00:06]",
                        "text": "При выполнении гомоскедастичности оценки метода наименьших квадратов несмещённые и эффективные.",
                    },
                    {
                        "timecode": "[00:00:14]",
                        "text": "Квантовая хромодинамика сверхпроводящих тахионов в галактических туманностях.",
                    },
                ],
                "tasks_decisions": [
                    "К следующему семинару 15 ноября решить задачи 1–4 по линейной регрессии."
                ],
                "self_check_questions": [
                    "В чём состоит условие гомоскедастичности ошибок?",
                    "К чему приводит гетероскедастичность при оценке стандартных ошибок?",
                ],
                "entities": {
                    "persons": ["К. Ф. Гаусс", "А. А. Марков"],
                    "dates": ["15 ноября"],
                    "terms": ["метод наименьших квадратов", "гомоскедастичность"],
                },
            }
            resp = {
                "id": "chatcmpl-ollama-test",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "```json\n" + json.dumps(summary_obj, ensure_ascii=False) + "\n```",
                        },
                    }
                ],
            }
            raw = json.dumps(resp, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.end_headers()
            self.wfile.write(raw)
            return
        self.send_response(404)
        self.end_headers()


def _start_fake_ollama() -> tuple[HTTPServer, str]:
    _FakeOllamaHandler.calls = []
    srv = HTTPServer(("127.0.0.1", 0), _FakeOllamaHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, f"http://127.0.0.1:{port}/v1"


def test_deepseek_summarization_grounding_and_map_reduce(monkeypatch):
    monkeypatch.setattr("audioanalytic.summarizer._validate_deepseek_destination", lambda url: None)
    srv, base_url = _start_fake_ollama()
    try:
        cfg = LlmConfig(base_url=base_url, model="deepseek-flash", api_key="test-key", max_chunk_chars=180)
        info = probe_llm_service(cfg)
        assert info["reachable"] is None
        assert info["configured"] is True
        assert info["provider"] == "deepseek"
        assert info["selected_model"] == "deepseek-flash"

        turns = [
            {
                "start_sec": 0.0,
                "end_sec": 5.5,
                "speaker": "Спикер 1",
                "text": "Сегодня мы разбираем метод наименьших квадратов и теорему Гаусса — Маркова 1933 года.",
            },
            {
                "start_sec": 6.0,
                "end_sec": 13.0,
                "speaker": "Спикер 1",
                "text": "При выполнении условия гомоскедастичности оценки метода наименьших квадратов эффективные.",
            },
            {
                "start_sec": 14.0,
                "end_sec": 21.0,
                "speaker": "Спикер 2",
                "text": "К следующему семинару 15 ноября нужно решить домашнее задание по линейной регрессии.",
            },
        ]

        # За счёт max_chunk_chars=180 проверяется сразу и Map-Reduce склейка нескольких чанков!
        summary = generate_summary_for_turns(
            turns,
            title="Эконометрика: МНК",
            cfg=cfg,
            known_terms=["метод наименьших квадратов", "гомоскедастичность"],
        )
        assert len(_FakeOllamaHandler.calls) == 3  # по одному вызову на каждый фрагмент, без финального синтеза
        assert summary.model_name == "deepseek-flash"
        assert summary.used_fallback is False
        assert "наименьших квадратов" in summary.goal.lower()
        assert len(summary.key_concepts) == 2
        assert len(summary.theses) == 2

        # Первый тезис опирается на реальную реплику -> высокая уверенность, сверка не нужна
        th_grounded = summary.theses[0]
        assert abs(th_grounded.timecode_sec - 6.0) < 0.5
        assert th_grounded.needs_review is False
        assert th_grounded.confidence >= 0.70

        # Второй тезис («тахионы в туманностях») отсутствует в лекции -> автоматически помечен needs_review=True (FR-06)
        th_hallucinated = summary.theses[1]
        assert th_hallucinated.needs_review is True
        assert th_hallucinated.confidence < 0.58

        # Проверим NER
        assert "К. Ф. Гаусс" in summary.entities["persons"]
        assert "15 ноября" in summary.entities["dates"]
    finally:
        srv.shutdown()


def test_missing_api_key_never_uses_extractive_fallback():
    import pytest
    cfg = LlmConfig(api_key="")
    with pytest.raises(RuntimeError, match="DEEPSEEK_API_KEY"):
        generate_summary_for_turns([{"text": "Текст записи"}], cfg=cfg)


def test_server_summary_api_search_and_docx_md_srt_exports(tmp_path: Path, monkeypatch):
    from audioanalytic.server.demo_audio import generate_demo_lecture_wav
    monkeypatch.setattr("audioanalytic.summarizer._validate_deepseek_destination", lambda url: None)
    srv, base_url = _start_fake_ollama()
    try:
        settings = ServerSettings(
            host="127.0.0.1",
            port=8098,
            data_dir=tmp_path,
            llm=LlmConfig(base_url=base_url, model="deepseek-flash", api_key="test-key"),
        )
        app = create_app(settings=settings, start_worker=True)
        with TestClient(app) as client:
            st = client.get("/api/v1/system/status").json()
            assert st["llm"]["reachable"] is None
            assert st["llm"]["configured"] is True
            assert st["llm"]["selected_model"] == "deepseek-flash"

            wav = generate_demo_lecture_wav(tmp_path / "sample.wav", duration_sec=36)
            with wav.open("rb") as fh:
                demo = client.post("/api/v1/recordings/upload", data={"pipeline_mode": "demo", "deepseek_consent": "true"}, files={"file": ("sample.wav", fh, "audio/wav")})
            assert demo.status_code == 200
            rec_id = demo.json()["id"]

            deadline = time.monotonic() + 25.0
            detail = None
            while time.monotonic() < deadline:
                resp = client.get(f"/api/v1/recordings/{rec_id}")
                body = resp.json()
                if body["status"] == "completed":
                    detail = body
                    break
                time.sleep(0.25)

            assert detail is not None, "Обработка демо-записи с конспектом не завершилась вовремя"
            assert detail["summary"] is not None
            assert detail["summary"]["model_name"] == "deepseek-flash"
            assert len(detail["summary"]["theses"]) == 2
            assert detail["transcript"]["meta"]["stage_timings_sec"]["summary_sec"] >= 0
            diagnostics = detail["transcript"]["meta"]["summary_diagnostics"]
            assert diagnostics["chunk_count"] == len(diagnostics["requests"])
            assert all(call["success"] for call in diagnostics["requests"])

            # Поиск находит запись даже по слову из сгенерированного конспекта (FR-08)
            found = client.get("/api/v1/recordings", params={"q": "тахионов"}).json()
            assert len(found) == 1
            assert found[0]["id"] == rec_id
            assert found[0]["matched_timecode_sec"] is not None

            # Ручное пересоздание конспекта по кнопке
            regen = client.post(f"/api/v1/recordings/{rec_id}/summarize", json={"deepseek_consent": True})
            assert regen.status_code == 200
            assert regen.json()["model_name"] == "deepseek-flash"

            # Экспорт Markdown
            md_res = client.get(f"/api/v1/recordings/{rec_id}/export?format=md")
            assert md_res.status_code == 200
            assert "## Тема записи" in md_res.text
            assert "Метод наименьших квадратов" in md_res.text
            assert "Полная расшифровка" not in md_res.text
            assert detail["transcript"]["utterances"][0]["text"] not in md_res.text

            # Экспорт субтитров SRT
            srt_res = client.get(f"/api/v1/recordings/{rec_id}/export?format=srt")
            assert srt_res.status_code == 200
            assert "-->" in srt_res.text

            # Экспорт Microsoft Word (.docx)
            docx_res = client.get(f"/api/v1/recordings/{rec_id}/export?format=docx")
            assert docx_res.status_code == 200
            with zipfile.ZipFile(io.BytesIO(docx_res.content), "r") as zf:
                names = set(zf.namelist())
                assert "word/document.xml" in names
                xml_body = zf.read("word/document.xml").decode("utf-8")
                assert "Конспект" in xml_body
                assert "Метод наименьших квадратов" in xml_body
                assert "Полная расшифровка" not in xml_body
                assert detail["transcript"]["utterances"][0]["text"] not in xml_body

            txt_res = client.get(f"/api/v1/recordings/{rec_id}/export?format=txt")
            assert detail["transcript"]["utterances"][0]["text"] in txt_res.text
            assert "КОНСПЕКТ ЗАНЯТИЯ" not in txt_res.text
    finally:
        srv.shutdown()


def test_cli_summarize_command(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    monkeypatch.setattr("audioanalytic.summarizer.call_llm_json", lambda *a, **kw: {
        "goal": "Тема", "theses": [{"text": "Градиентный спуск."}],
    })
    tr = Transcript(language="ru", segments=[Segment(0.0, 5.0, "Градиентный спуск.", "Спикер 1")])
    tr_file = tmp_path / "transcript.json"
    tr_file.write_text(json.dumps(tr.to_dict(), ensure_ascii=False), encoding="utf-8")
    assert cli_main(["summarize", str(tr_file)]) == 2
    assert not (tmp_path / "summary.md").exists()
    assert cli_main(["summarize", str(tr_file), "--agree-deepseek"]) == 0
    assert (tmp_path / "summary.md").is_file()
    assert (tmp_path / "summary.json").is_file()


def test_ground_and_verify_thesis_snaps_out_of_range_timestamp():
    turns = [
        {"start_sec": 12.0, "end_sec": 20.0, "text": "Обратное распространение ошибки вычисляет градиент функции потерь."}
    ]
    sec, conf, review = ground_and_verify_thesis(
        "Обратное распространение ошибки вычисляет градиент.",
        "[05:00:00]",
        turns,
    )
    assert sec == 12.0
    assert conf >= 0.70
    assert review is False


def test_long_summary_keeps_details_and_uses_one_call_per_chunk(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    from audioanalytic import summarizer

    calls = []
    monkeypatch.setattr(summarizer, "probe_llm_service", lambda cfg: {
        "reachable": True, "selected_model": cfg.model, "note": "ok",
    })

    def fake_llm(messages, cfg, *, model_name):
        calls.append(messages)
        n = len(calls)
        return {
            "goal": "Разбор лекции",
            "theses": [{"timecode": f"[00:00:{n:02d}]", "text": f"Подробный тезис номер {n}."}],
            "key_concepts": [], "tasks_decisions": [], "self_check_questions": [], "entities": {},
        }

    monkeypatch.setattr(summarizer, "call_llm_json", fake_llm)
    turns = [{"start_sec": i, "end_sec": i + 1, "text": f"Подробный тезис номер {i + 1}. " + "слово " * 20}
             for i in range(15)]
    result = summarizer.generate_summary_for_turns(turns, cfg=LlmConfig(max_chunk_chars=180), require_llm=True)
    assert len(calls) == 15
    assert len(result.theses) == 15
    assert result.theses[-1].text == "Подробный тезис номер 15."
    assert all("ключевые темы и основные мысли" in call[0]["content"] for call in calls)
    assert all("ключевые мысли этого фрагмента" in call[1]["content"] for call in calls)
    assert all("40–50%" not in message["content"] for call in calls for message in call)


def test_probe_only_checks_local_configuration_without_network(monkeypatch):
    from audioanalytic import summarizer
    def no_network(*args, **kwargs):
        raise AssertionError("status must not call external service")
    monkeypatch.setattr(summarizer, "_http_json", no_network)
    info = summarizer.probe_llm_service(LlmConfig(model="deepseek-flash", api_key="test-key"))
    assert info["reachable"] is None
    assert info["configured"] is True
    assert "test-key" not in str(info)


def test_long_single_turn_is_split_without_losing_words_and_with_source_timecodes():
    from audioanalytic.summarizer import _turns_to_prompt_chunks
    text = " ".join(f"слово{i}" for i in range(70))
    chunks = _turns_to_prompt_chunks([{"start_sec": 123, "speaker": "Спикер 1", "text": text}], 100)
    assert len(chunks) > 1
    assert all(len(c) <= 100 for c in chunks)
    assert all(c.startswith("[00:02:03] Спикер 1: ") for c in chunks)
    assert " ".join(c.split(": ", 1)[1] for c in chunks) == text


def test_docx_preserves_summary_paragraph_breaks():
    from audioanalytic.exporters import build_docx_bytes, build_markdown
    summary = {"goal": "Тема", "theses": [{"text": "Первый абзац.\n\nВторой абзац.", "timecode_sec": 0}]}
    kwargs = dict(title="Тест", duration_sec=10, word_count=3, utterances=[], summary=summary)
    with zipfile.ZipFile(io.BytesIO(build_docx_bytes(**kwargs))) as zf:
        xml = zf.read("word/document.xml").decode("utf-8")
    assert "Первый абзац." in xml and "Второй абзац." in xml and "<w:br/>" in xml
    assert "Первый абзац.\n\nВторой абзац." in build_markdown(**kwargs)


def test_empty_llm_output_is_not_presented_as_a_real_summary(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    from audioanalytic import summarizer
    import pytest
    monkeypatch.setattr(summarizer, "probe_llm_service", lambda cfg: {
        "reachable": True, "selected_model": cfg.model, "note": "ok",
    })
    monkeypatch.setattr(summarizer, "call_llm_json", lambda *a, **kw: {"goal": "Тема", "theses": []})
    with pytest.raises(ValueError, match="не вернула разделы"):
        summarizer.generate_summary_for_turns([{"text": "Содержательный фрагмент лекции."}], require_llm=True)


def test_summary_diagnostics_measure_calls_without_recording_text(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    from audioanalytic import summarizer
    monkeypatch.setattr(summarizer, "probe_llm_service", lambda cfg: {"reachable": True, "selected_model": cfg.model})
    monkeypatch.setattr(summarizer, "call_llm_json", lambda *a, **kw: {"theses": [{"text": "Тема"}]})
    diag = {}
    summarizer.generate_summary_for_turns([{"text": "Секретная информация"}], require_llm=True, diagnostics=diag)
    assert diag["chunk_count"] == 1
    assert diag["requests"][0]["chunk"] == 1
    assert diag["requests"][0]["duration_sec"] >= 0
    assert diag["requests"][0]["success"] is True
    assert "Секретная информация" not in str(diag)
    def fail(*a, **kw):
        raise RuntimeError("failure")
    monkeypatch.setattr(summarizer, "call_llm_json", fail)
    diag = {}
    import pytest
    with pytest.raises(RuntimeError):
        summarizer.generate_summary_for_turns([{"text": "Секрет"}], require_llm=True, diagnostics=diag)
    assert diag["requests"][0]["success"] is False


def test_summary_prompts_focus_on_key_ideas_and_preserve_important_details(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    from audioanalytic import summarizer

    calls = []

    def fake_llm(messages, cfg, *, model_name):
        calls.append(messages)
        return {"goal": "Тема", "theses": [{"text": f"Формула F = ma, число 42; объяснение {len(calls)}."}]}

    monkeypatch.setattr(summarizer, "call_llm_json", fake_llm)
    text = "Объяснение важного определения и примера. " * 8

    for max_chars, expects_multiple in [(1000, False), (100, True)]:
        calls.clear()
        summary = summarizer.generate_summary_for_turns(
            [{"start_sec": 13, "speaker": "Спикер 1", "text": text}],
            cfg=LlmConfig(max_chunk_chars=max_chars),
        )
        assert (len(calls) > 1) is expects_multiple
        assert len(summary.theses) == len(calls)  # один запрос на часть, без обрезания
        assert all("F = ma, число 42" in thesis.text for thesis in summary.theses)
        for messages in calls:
            system_prompt = messages[0]["content"].lower()
            assert "содержательный связный конспект" in system_prompt
            assert "ключевые темы и основные мысли" in system_prompt
            assert "заметно короче расшифровки" in system_prompt
            assert "не пересказывай запись почти дословно" in system_prompt
            assert "40–50%" not in system_prompt
            for key_detail in ("важные объяснения", "определения", "формулы", "числа", "существенные примеры"):
                assert key_detail in system_prompt
            assert "не добавляй таймкоды, вопросы для самопроверки" in system_prompt
            assert "[00:00:13]" not in messages[1]["content"]
            assert "40–50%" not in messages[1]["content"]
            if expects_multiple:
                assert "ключевые мысли этого фрагмента" in messages[1]["content"]
                assert "изложи их кратко" in messages[1]["content"]


def test_summary_prompt_omits_timestamp_requests_and_questions(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    from audioanalytic import summarizer
    calls = []
    monkeypatch.setattr(summarizer, "probe_llm_service", lambda cfg: {"reachable": True, "selected_model": cfg.model})
    def answer(messages, cfg, **kwargs):
        calls.append(messages)
        return {"goal": "Тема", "theses": [{"text": "Подробное изложение темы."}],
                "self_check_questions": ["Лишний вопрос?"]}
    monkeypatch.setattr(summarizer, "call_llm_json", answer)
    summary = summarizer.generate_summary_for_turns(
        [{"start_sec": 13, "end_sec": 15, "text": "Подробное изложение темы."}], require_llm=True)
    assert "[00:00:13]" not in calls[0][1]["content"]
    assert '"timecode"' not in calls[0][0]["content"]
    assert '"self_check_questions"' not in calls[0][0]["content"]
    assert summary.self_check_questions == []
    assert summary.theses[0].timecode_sec == 13  # внутренний ориентир для существующего поиска
    assert summary.theses[0].text == "Подробное изложение темы."


def test_old_summary_exports_hide_timestamps_and_self_check_questions():
    from audioanalytic.exporters import build_docx_bytes, build_markdown, build_txt
    summary = {"goal": "Обсуждение", "theses": [{"text": "Содержательный конспект.",
        "timecode_sec": 75, "timecode_formatted": "[00:01:15]"}],
        "self_check_questions": ["Старый контрольный вопрос?"]}
    args = dict(title="Запись", duration_sec=120, word_count=2,
                utterances=[{"start_sec": 75, "text": "Расшифровка"}], summary=summary)
    md, txt = build_markdown(**args), build_txt(**args)
    assert txt.startswith("AudioScribe — Расшифровка")
    with zipfile.ZipFile(io.BytesIO(build_docx_bytes(**args))) as archive:
        xml = archive.read("word/document.xml").decode("utf-8")
    for output in (md, xml, txt.split("=" * 72)[1]):
        assert "Содержательный конспект" in output
        assert "Старый контрольный вопрос" not in output
        assert "[00:01:15]" not in output
    assert "[00:01:15]" in txt  # таймкод расшифровки не удалён


def test_deepseek_destination_and_requests_are_restricted(monkeypatch):
    import pytest
    from audioanalytic import summarizer
    for url in ("http://api.deepseek.com", "https://api.deepseek.com.evil.test", "https://evil.test@api.deepseek.com",
                "https://api.deepseek.com:444", "https://api.deepseek.com/other", "https://api.deepseek.com/?x=1",
                "http://localhost:11434/v1"):
        with pytest.raises(ValueError):
            summarizer._validate_deepseek_destination(url)
    for url in ("https://api.deepseek.com", "https://api.deepseek.com/v1"):
        summarizer._validate_deepseek_destination(url)
    sent = []
    def fake_http(url, **kwargs):
        sent.append((url, kwargs))
        return {"choices": [{"finish_reason": "stop", "message": {"content": '{"theses":[{"text":"Текст"}]}'}}]}
    monkeypatch.setattr(summarizer, "_http_json", fake_http)
    cfg = LlmConfig(api_key="fake-key")
    result = summarizer.call_llm_json([{"role": "user", "content": "Тест"}], cfg)
    assert result["theses"][0]["text"] == "Текст"
    assert sent[0][0] == "https://api.deepseek.com/chat/completions"
    assert sent[0][1]["payload"]["model"] == "deepseek-flash"
    assert sent[0][1]["payload"]["thinking"] == {"type": "disabled"}
    assert sent[0][1]["payload"]["response_format"] == {"type": "json_object"}


def test_deepseek_http_error_and_truncation_are_safe(monkeypatch):
    import pytest
    import urllib.error
    from audioanalytic import summarizer
    cfg = LlmConfig(api_key="secret-not-to-log")
    def fail_http(*args, **kwargs):
        raise urllib.error.HTTPError("https://api.deepseek.com", 429, "secret-not-to-log", {}, None)
    monkeypatch.setattr(summarizer, "_http_json", fail_http)
    with pytest.raises(RuntimeError, match="HTTP 429") as err:
        summarizer.call_llm_json([{"role": "user", "content": "частная запись"}], cfg)
    assert "secret-not-to-log" not in str(err.value)
    assert "частная запись" not in str(err.value)
    monkeypatch.setattr(summarizer, "_http_json", lambda *a, **kw: {
        "choices": [{"finish_reason": "length", "message": {"content": '{"theses":[]}'}}]})
    with pytest.raises(ValueError, match="обрезан"):
        summarizer.call_llm_json([], cfg)


def test_deepseek_transport_refuses_redirects():
    import pytest
    import urllib.error
    from audioanalytic import summarizer
    targets = []
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path == "/source":
                self.send_response(307)
                self.send_header("Location", f"http://127.0.0.1:{self.server.server_port}/destination")
                self.end_headers()
            else:
                targets.append(self.path)
                self.send_response(200)
                self.end_headers()
        def log_message(self, *args):
            pass
    srv = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        with pytest.raises(urllib.error.HTTPError) as err:
            summarizer._http_json(f"http://127.0.0.1:{srv.server_port}/source", method="POST",
                                  payload={"private": "data"}, api_key="secret")
        assert err.value.code == 307
        assert targets == []
    finally:
        srv.shutdown()
        srv.server_close()


def test_deepseek_key_is_not_in_config_repr():
    assert "private-key" not in repr(LlmConfig(api_key="private-key"))
