"""Интеграционные тесты серверной части FastAPI, БД, очереди, FTS и аудита 152-ФЗ (Спринт 1)."""
from __future__ import annotations

import os
from pathlib import Path

from alembic import command
from alembic.config import Config as AlembicConfig
from fastapi.testclient import TestClient

os.environ["AUDIOANALYTIC_SKIP_DEFAULT_APP"] = "1"

from audioanalytic.config import ServerSettings
from audioanalytic.server.app import create_app
from audioanalytic.server.db_models import Recording
from audioanalytic.server.demo_audio import generate_demo_lecture_wav


def make_test_app(tmp_path: Path):
    settings = ServerSettings(
        host="127.0.0.1",
        port=8000,
        data_dir=tmp_path / "user_data",
    )
    # Обеспечиваем создание подпапок внутри папки пользователя
    for sub in ("uploads", "preprocessed", "checkpoints", "exports", "dictionaries", "logs"):
        (settings.data_dir / sub).mkdir(parents=True, exist_ok=True)
    app = create_app(settings=settings, start_worker=False)
    return app, settings


def test_alembic_migration_upgrade(tmp_path: Path, monkeypatch):
    db_file = tmp_path / "alembic_test.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_file.as_posix()}")
    monkeypatch.setenv("AUDIOANALYTIC_DATA_DIR", str(tmp_path / "data"))
    alembic_cfg = AlembicConfig("alembic.ini")
    command.upgrade(alembic_cfg, "head")
    assert db_file.is_file()


def test_end_to_end_sprint1_api_workflow(tmp_path: Path):
    app, settings = make_test_app(tmp_path)

    with TestClient(app) as client:
        # 1. Мониторинг и реестр открытых моделей (п. 4.6, 4.9, NFR-04.2)
        st = client.get("/api/v1/system/status")
        assert st.status_code == 200
        st_json = st.json()
        assert st_json["network_isolation"]["localhost_only"] is True
        assert st_json["ffmpeg"]["available"] is True

        models = client.get("/api/v1/models")
        assert models.status_code == 200
        assert len(models.json()) >= 6

        # 2. Валидация форматов FR-01
        bad = client.post(
            "/api/v1/recordings/upload",
            files={"file": ("notes.txt", b"hello", "text/plain")},
        )
        assert bad.status_code == 400

        # 3. Загрузка реального WAV и создание демо-записи с высоким приоритетом (FR-01, FR-10)
        wav_path = generate_demo_lecture_wav(tmp_path / "sample.wav", duration_sec=8.0, sr=22050)
        with wav_path.open("rb") as fh:
            up_low = client.post(
                "/api/v1/recordings/upload",
                data={"title": "Фоновый семинар", "priority": "1", "pipeline_mode": "demo"},
                files={"file": ("sample.wav", fh, "audio/wav")},
            )
        assert up_low.status_code == 200
        low_id = up_low.json()["id"]

        up_high = client.post("/api/v1/recordings/demo?priority=3&title=Срочная лекция МНК")
        assert up_high.status_code == 200
        high_id = up_high.json()["id"]

        # 4. Проверка соблюдения приоритетов очереди: первой должна обработаться задача priority=3!
        worker = app.state.worker
        assert worker.process_one() is True

        rec_high = client.get(f"/api/v1/recordings/{high_id}").json()
        rec_low = client.get(f"/api/v1/recordings/{low_id}").json()
        assert rec_high["status"] == "completed"
        assert rec_low["status"] == "queued"
        assert rec_high["sample_rate"] == 16000
        assert rec_high["channels"] == 1

        # Проверяем метки «Спикер 1» / «Спикер 2», пословные таймкоды и автоисправление терминов!
        tr = rec_high["transcript"]
        assert tr is not None
        assert "Спикер 1" in tr["speakers"]
        assert len(tr["utterances"]) >= 4
        assert len(tr["utterances"][0]["words"]) > 3
        assert len(tr["meta"].get("term_corrections", [])) >= 2

        # 5. Полнотекстовый поиск на русском языке в любом регистре (FR-08)
        search_res = client.get("/api/v1/recordings", params={"q": "РЕГУЛЯРИЗАЦИЯ"})
        assert search_res.status_code == 200
        hits = search_res.json()
        assert len(hits) == 1
        assert hits[0]["id"] == high_id
        assert hits[0]["search_snippet"] is not None
        assert hits[0]["matched_timecode_sec"] is not None

        # 6. HTTP Range стриминг аудио для перемотки плеера ±0,5 с (FR-07)
        audio_range = client.get(
            f"/api/v1/recordings/{high_id}/audio",
            headers={"Range": "bytes=0-511"},
        )
        assert audio_range.status_code == 206
        assert len(audio_range.content) == 512

        # 7. Ручное переименование спикера (FR-04) и редактирование реплики с цензурой [НБЗ] (FR-07)
        ren = client.patch(
            f"/api/v1/recordings/{high_id}/speakers",
            json={"old_name": "Спикер 1", "new_name": "Доцент Долженкова М. Л."},
        )
        assert ren.status_code == 200
        assert ren.json()["updated_utterances"] >= 1

        first_utt_id = tr["utterances"][0]["id"]
        edit_res = client.patch(
            f"/api/v1/utterances/{first_utt_id}",
            json={"text": "В худшем случае это просто пиздец, коллеги."},
        )
        assert edit_res.status_code == 200
        edited_utt = edit_res.json()
        assert edited_utt["is_edited"] is True
        assert "худшем" in edited_utt["text"]
        assert "[НБЗ]" in edited_utt["text"]

        # 8. Экспорт TXT и JSON (FR-07)
        exp = client.get(f"/api/v1/recordings/{high_id}/export?format=txt")
        assert exp.status_code == 200
        assert "Доцент Долженкова М. Л." in exp.text
        exp_json = client.get(f"/api/v1/recordings/{high_id}/export?format=json")
        assert exp_json.status_code == 200
        assert exp_json.json()["recording_id"] == high_id

        # 8b. Редактор словарей (GET / PUT /api/v1/lexicon) и раздача SPA главной страницы
        lex_get = client.get("/api/v1/lexicon")
        assert lex_get.status_code == 200
        lex_put = client.put(
            "/api/v1/lexicon",
            json={
                "terms_text": lex_get.json()["terms_text"] + "\nнейросетевой классификатор\n",
                "badwords_text": "# user roots\n",
            },
        )
        assert lex_put.status_code == 200
        assert lex_put.json()["saved"] is True

        spa_root = client.get("/")
        assert spa_root.status_code == 200
        assert "AudioScribe" in spa_root.text
        assert client.get("/openapi.json").json()["info"]["title"] == "AudioScribe"

        # 9. Стенд оценки метрик и словари (NFR-01)
        ev = client.post(
            "/api/v1/metrics/evaluate",
            json={
                "reference": "В худшем случае тригонометрия точна!",
                "hypothesis": "в худшем случае триганометрия точна",
                "apply_postprocessing_preview": True,
                "case_sensitive": False,
            },
        )
        assert ev.status_code == 200
        ev_json = ev.json()
        assert ev_json["wer"]["rate"] == 0.0
        assert ev_json["cer"]["rate"] == 0.0
        assert ev_json["terms"]["f1"] == 1.0

        # 10. Восстановление прерванных задач после сбоя (FR-09)
        with app.state.db_manager.SessionLocal() as db:
            r_low_row = db.get(Recording, low_id)
            r_low_row.status = "transcribing"
            r_low_row.checkpoint_stage = "asr_partial"
            db.commit()
        recovered = worker.recover_interrupted_tasks()
        assert recovered == 1
        assert client.get(f"/api/v1/recordings/{low_id}").json()["status"] == "queued"

        # 11. Полное удаление записи и файлов с SSD за ≤ 20 с (FR-08, CON-04)
        del_res = client.delete(f"/api/v1/recordings/{high_id}")
        assert del_res.status_code == 200
        assert del_res.json()["deleted"] is True
        assert del_res.json()["deleted_in_ms"] < 20_000
        assert client.get(f"/api/v1/recordings/{high_id}").status_code == 404

        # 12. Журнал безопасности 152-ФЗ и выгрузка CSV (NFR-04.3)
        logs = client.get("/api/v1/audit-logs").json()
        event_types = {row["event_type"] for row in logs}
        assert {"upload", "queue_start", "complete", "speaker_rename", "utterance_edit", "export", "delete"} <= event_types

        csv_exp = client.get("/api/v1/audit-logs/export?format=csv")
        assert csv_exp.status_code == 200
        assert "speaker_rename" in csv_exp.text
        json_exp = client.get("/api/v1/audit-logs/export?format=json")
        assert json_exp.status_code == 200
        assert len(json_exp.json()) >= 5

        retry_res = client.post(f"/api/v1/recordings/{low_id}/retry")
        assert retry_res.status_code == 200


def test_web_pipeline_uses_one_fast_model_and_summary_export_requires_summary(tmp_path, monkeypatch):
    from audioanalytic.server import worker as worker_module
    from audioanalytic.models import Segment, Transcript

    app, settings = make_test_app(tmp_path)
    captured = []

    def fake_transcribe(path, cfg, progress):
        captured.append(cfg)
        return Transcript(language="ru", segments=[Segment(0.0, 4.0, "Уникальная реплика лекции.", "Спикер 1")])

    monkeypatch.setattr(worker_module, "simulate_transcription", fake_transcribe)
    with TestClient(app) as client:
        wav = generate_demo_lecture_wav(tmp_path / "sample.wav", duration_sec=1.0)
        with wav.open("rb") as f:
            response = client.post("/api/v1/recordings/upload", data={
                "speed_preset": "accurate", "low_vram": "true", "pipeline_mode": "demo",
            }, files={"file": ("test.wav", f, "audio/wav")})
        assert response.status_code == 200
        rec_id = response.json()["id"]
        assert app.state.worker.process_one()
        assert client.get(f"/api/v1/recordings/{rec_id}").json()["status"] == "completed"
        assert captured[0].model == "small"
        assert captured[0].beam_size == 1
        assert client.get(f"/api/v1/recordings/{rec_id}/export?format=docx").status_code == 409
        assert client.get(f"/api/v1/recordings/{rec_id}/export?format=md").status_code == 409
        assert "Уникальная реплика" in client.get(f"/api/v1/recordings/{rec_id}/export?format=txt").text


def test_auto_summary_failure_keeps_transcript_and_reports_error(tmp_path, monkeypatch):
    from audioanalytic.server import worker as worker_module
    import importlib
    app_module = importlib.import_module("audioanalytic.server.app")
    from audioanalytic.models import Segment, Transcript

    app, settings = make_test_app(tmp_path)
    monkeypatch.setattr(worker_module, "simulate_transcription", lambda *a, **kw: Transcript(
        language="ru", segments=[Segment(0.0, 4.0, "Исходная реплика для конспекта.", "Спикер 1")]))
    def fail(*a, **kw):
        assert kw.get("require_llm") is True
        raise RuntimeError("Тестовая ошибка DeepSeek")
    monkeypatch.setattr(worker_module, "generate_summary_for_turns", fail)
    monkeypatch.setattr(app_module, "generate_summary_for_turns", fail)
    with TestClient(app) as client:
        wav = generate_demo_lecture_wav(tmp_path / "sample.wav", duration_sec=1.0)
        with wav.open("rb") as f:
            response = client.post("/api/v1/recordings/upload", data={"pipeline_mode": "demo", "deepseek_consent": "true"},
                                   files={"file": ("test.wav", f, "audio/wav")})
        rec_id = response.json()["id"]
        assert app.state.worker.process_one()
        detail = client.get(f"/api/v1/recordings/{rec_id}").json()
        assert detail["status"] == "completed"
        assert detail["summary"] is None
        assert "Тестовая ошибка DeepSeek" in detail["stage_message"]
        assert detail["transcript"]["meta"]["stage_timings_sec"]["summary_sec"] >= 0
        assert "Исходная реплика" in detail["transcript"]["utterances"][0]["text"]
        manual = client.post(f"/api/v1/recordings/{rec_id}/summarize", json={"deepseek_consent": True})
        assert manual.status_code == 502
        assert "Тестовая ошибка DeepSeek" in manual.json()["detail"]


def test_upload_alignment_setting_is_persisted_and_passed_to_worker(tmp_path, monkeypatch):
    import audioanalytic.server.worker as worker_module
    from audioanalytic.models import Segment, Transcript
    app, settings = make_test_app(tmp_path)
    seen = []
    def fake_transcribe(path, cfg, progress):
        seen.append(cfg.align_words)
        return Transcript(language="ru", segments=[Segment(0, 1, "Тестовая запись", "Спикер 1")])
    monkeypatch.setattr(worker_module, "simulate_transcription", fake_transcribe)
    with TestClient(app) as client:
        wav = generate_demo_lecture_wav(tmp_path / "sample.wav", duration_sec=1)
        with wav.open("rb") as f:
            up = client.post("/api/v1/recordings/upload", data={"pipeline_mode": "demo", "align_words": "false"},
                             files={"file": ("sample.wav", f, "audio/wav")})
        assert up.status_code == 200
        rec_id = up.json()["id"]
        assert client.get(f"/api/v1/recordings/{rec_id}").json()["align_words"] is False
        assert app.state.worker.process_one()
        assert seen == [False]


def test_existing_sqlite_database_gets_alignment_default(tmp_path, monkeypatch):
    from sqlalchemy import inspect, text
    from audioanalytic.server.database import DatabaseManager
    settings = ServerSettings(data_dir=tmp_path, database_url=f"sqlite:///{(tmp_path / 'old.db').as_posix()}")
    monkeypatch.setenv("DATABASE_URL", settings.database_url)
    cfg = AlembicConfig("alembic.ini")
    command.upgrade(cfg, "0002_speed_preset")
    db = DatabaseManager(settings)
    assert "align_words" not in {c["name"] for c in inspect(db.engine).get_columns("recordings")}
    with db.engine.begin() as conn:
        conn.execute(text("INSERT INTO recordings (title, original_filename, file_format, original_path, created_at) "
                          "VALUES ('Старая', 'old.wav', 'wav', 'old.wav', CURRENT_TIMESTAMP)"))
    db.init_db()
    assert "align_words" in {c["name"] for c in inspect(db.engine).get_columns("recordings")}
    with db.engine.begin() as conn:
        assert conn.execute(text("SELECT align_words FROM recordings")).scalar_one() == 1
    command.upgrade(cfg, "head")  # Alembic безопасно работает после автомиграции


def test_recording_dates_expose_sqlite_utc_and_preserve_aware_instants(tmp_path):
    from datetime import datetime, timedelta, timezone
    from audioanalytic.server.schemas import RecordingSummaryItem

    app, _ = make_test_app(tmp_path)
    with TestClient(app) as client:
        rec_id = client.post("/api/v1/recordings/demo").json()["id"]
        with app.state.db_manager.SessionLocal() as db:
            record = db.get(Recording, rec_id)
            # SQLite возвращает naive datetime, но приложение сохраняет время в UTC.
            record.created_at = datetime(2026, 12, 7, 6, 3)
            record.completed_at = datetime(2026, 12, 7, 8, 3)
            db.commit()
        for data in (client.get(f"/api/v1/recordings/{rec_id}").json(),
                     client.get("/api/v1/recordings").json()[0]):
            assert data["created_at"] == "2026-12-07T06:03:00Z"
            assert data["completed_at"] == "2026-12-07T08:03:00Z"
        # Offset-aware значения из PostgreSQL тоже должны указывать на тот же момент.
        parsed = RecordingSummaryItem.model_validate({**data,
            "created_at": datetime(2026, 12, 7, 8, 3, tzinfo=timezone(timedelta(hours=2)))})
        assert parsed.created_at == datetime(2026, 12, 7, 6, 3, tzinfo=timezone.utc)


def test_deepseek_consent_required_for_auto_and_manual_summary(tmp_path, monkeypatch):
    from audioanalytic.models import Segment, Transcript
    from audioanalytic.server import worker as worker_module
    from audioanalytic.summarizer import SummaryData, ThesisItemData
    import importlib
    app_module = importlib.import_module("audioanalytic.server.app")
    # При согласии полный конвейер больше не зависит от старого общего переключателя.
    monkeypatch.setenv("AUDIOANALYTIC_AUTO_SUMMARIZE", "0")
    app, settings = make_test_app(tmp_path)
    calls = []
    seen_configs = []
    def fake_transcription(path, cfg, progress):
        seen_configs.append((cfg.diarize, cfg.align_words))
        return Transcript(language="ru", segments=[Segment(0.0, 1.0, "Частный текст", "Спикер 1")])
    monkeypatch.setattr(worker_module, "simulate_transcription", fake_transcription)
    def fake_summary(turns, **kwargs):
        calls.append((turns, kwargs))
        return SummaryData(model_name="deepseek-flash", goal="Тема", theses=[
            ThesisItemData(seq_num=1, text="Конспект", timecode_sec=0, timecode_formatted="[00:00:00]")])
    monkeypatch.setattr(worker_module, "generate_summary_for_turns", fake_summary)
    monkeypatch.setattr(app_module, "generate_summary_for_turns", fake_summary)
    wav = generate_demo_lecture_wav(tmp_path / "sample.wav", duration_sec=1)
    with TestClient(app) as client:
        def upload(consent=None):
            data = {"pipeline_mode": "demo", "title": "Секретное название"}
            if consent is not None:
                data["deepseek_consent"] = consent
            with wav.open("rb") as f:
                return client.post("/api/v1/recordings/upload", data=data,
                                   files={"file": ("sample.wav", f, "audio/wav")}).json()["id"]
        rec_id = upload()
        with app.state.db_manager.SessionLocal() as db:
            record = db.get(Recording, rec_id)
            assert record.summary_consent_version is None
            assert record.summary_consent_at is None
        assert app.state.worker.process_one()
        detail = client.get(f"/api/v1/recordings/{rec_id}").json()
        assert detail["status"] == "completed" and detail["summary"] is None
        assert detail["diarize_enabled"] is False and detail["align_words"] is False
        assert seen_configs[-1] == (False, False)
        assert "без согласия" in detail["stage_message"]
        assert "Частный текст" in detail["transcript"]["utterances"][0]["text"]
        assert not calls
        for payload in ({}, {"deepseek_consent": False}):
            assert client.post(f"/api/v1/recordings/{rec_id}/summarize", json=payload).status_code == 403
        assert client.post(f"/api/v1/recordings/{rec_id}/summarize", json={"deepseek_consent": "true"}).status_code == 422
        assert not calls
        manual = client.post(f"/api/v1/recordings/{rec_id}/summarize", json={"deepseek_consent": True})
        assert manual.status_code == 200
        assert len(calls) == 1 and calls[-1][1]["title"] == ""
        original_summary = client.get(f"/api/v1/recordings/{rec_id}").json()["summary"]
        def fail_manual(*args, **kwargs):
            raise RuntimeError("DeepSeek недоступен")
        monkeypatch.setattr(app_module, "generate_summary_for_turns", fail_manual)
        assert client.post(f"/api/v1/recordings/{rec_id}/summarize", json={"deepseek_consent": True}).status_code == 502
        assert client.get(f"/api/v1/recordings/{rec_id}").json()["summary"] == original_summary
        monkeypatch.setattr(app_module, "generate_summary_for_turns", fake_summary)
        calls.clear()
        rec2 = upload("true")
        with app.state.db_manager.SessionLocal() as db:
            record = db.get(Recording, rec2)
            assert record.summary_consent_version == "deepseek-transcript-v1"
            assert record.summary_consent_at is not None
        assert app.state.worker.process_one()
        assert len(calls) == 1 and calls[-1][1]["title"] == ""
        assert seen_configs[-1] == (False, False)
        assert client.get(f"/api/v1/recordings/{rec2}").json()["summary"] is not None


def test_old_database_recordings_default_to_no_deepseek_consent(tmp_path, monkeypatch):
    from sqlalchemy import inspect, text
    from audioanalytic.server.database import DatabaseManager
    settings = ServerSettings(data_dir=tmp_path, database_url=f"sqlite:///{(tmp_path / 'old-consent.db').as_posix()}")
    monkeypatch.setenv("DATABASE_URL", settings.database_url)
    cfg = AlembicConfig("alembic.ini")
    command.upgrade(cfg, "0003_align_words")
    db = DatabaseManager(settings)
    with db.engine.begin() as conn:
        conn.execute(text("INSERT INTO recordings (title, original_filename, file_format, original_path, created_at) "
                          "VALUES ('Старая', 'old.wav', 'wav', 'old.wav', CURRENT_TIMESTAMP)"))
    db.init_db()
    assert {"summary_consent_version", "summary_consent_at"} <= {c["name"] for c in inspect(db.engine).get_columns("recordings")}
    with db.engine.begin() as conn:
        assert conn.execute(text("SELECT summary_consent_version, summary_consent_at FROM recordings")).first() == (None, None)
    command.upgrade(cfg, "head")


def test_default_disabled_alignment_is_respected_by_demo_pipeline(tmp_path):
    app, _settings = make_test_app(tmp_path)
    wav = generate_demo_lecture_wav(tmp_path / "sample.wav", duration_sec=1)
    with TestClient(app) as client:
        with wav.open("rb") as file:
            response = client.post("/api/v1/recordings/upload", data={"pipeline_mode": "demo"},
                                   files={"file": ("sample.wav", file, "audio/wav")})
        assert response.status_code == 200
        rec_id = response.json()["id"]
        assert app.state.worker.process_one()
        detail = client.get(f"/api/v1/recordings/{rec_id}").json()
        assert detail["align_words"] is False and detail["diarize_enabled"] is False
        assert detail["transcript"]["utterances"]
        assert all(not u["words"] for u in detail["transcript"]["utterances"])
