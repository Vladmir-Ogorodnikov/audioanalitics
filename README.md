# АС «АудиоАналитик ИИ» (`v0.3.0` — Спринт 1 + Спринт 2)

Локальная автоматизированная система транскрибации, диаризации и семантического анализа академических аудиозаписей по ГОСТ 34.602-2020 (шифр темы **ААИИ-2026-01**).

## Что реализовано
- **Веб-интерфейс (React 18) + REST API (FastAPI, OpenAPI 3.0)** с локальной изоляцией `127.0.0.1` (`NFR-04.2`) и хранением данных в папке пользователя ОС `~/.audioanalytic` (`NFR-04.1`).
- **Аналитический контур Спринта 2 (`FR-05`, `FR-06`):** автоматическое формирование подробного конспекта через локальную легковесную LLM в **Ollama (`qwen2.5:3b`, `127.0.0.1:11434/v1`)** (либо любой OpenAI-совместимый API), обработка длинных лекций по частям без повторного LLM-синтеза, привязка тезисов к кликабельным таймкодам с проверкой достоверности (`confidence` / `needs_review`), извлечение сущностей (`NER`) и автономный алгоритмический резерв.
- **Экспорт:** `DOCX` и `MD` содержат только конспект (нужно предварительно его создать); `TXT` и `SRT` — расшифровку, `JSON` — оба материала.
- **База данных (PostgreSQL 15+ / локальный SQLite fallback + миграции Alembic):** все 6 сущностей ТЗ (`recordings`, `transcripts`, `utterances`, `summaries`, `theses`, `audit_logs`) + реестр открытых ИИ-моделей (`model_registry`) + полнотекстовый поиск по текстам и тезисам (`FR-08`).
- **Приём аудио до 1 ГБ, быстрая предобработка и кэш моделей (`FR-01`, `FR-02`, `FR-10`):** потоковая загрузка MP3/WAV/FLAC, нормализация EBU R128 (`16 кГц, моно, −16 LUFS`), кэш моделей в памяти с автоочисткой через 5 минут простоя и единая модель распознавания `small` в веб-интерфейсе (CPU и GPU).
- **Отказоустойчивость и чекпоинты каждые 5 минут (`FR-09`):** атомарное сохранение прогресса по 5-минутным кускам и автоматическое возобновление прерванных задач при перезапуске сервиса.
- **Интерактивный плеер и правка (`FR-04`, `FR-07`):** переключатель «Расшифровка / Конспект», клик по любому слову или тезису переводит плеер на точный таймкод (±0,1 с), переименование спикеров и редактирование реплик.
- **Лингвистический контроль и метрики (`FR-03`, `NFR-01`, `NFR-02`):** регистронезависимые `WER`/`CER`, `Precision / Recall / F1` по словарю терминов, автоисправление опечаток ASR по словарю, пословная маркировка `[НБЗ]`.
- **Журнал безопасности 152-ФЗ (`NFR-04.3`):** хранение ≥ 90 дней и выгрузка в `CSV` / `JSON`.

## Быстрый запуск веб-интерфейса

### Вариант 1 — Локально из Python (Windows 10/11, без Docker)
Собранный фронтенд React 18 уже встроен в пакет (`src/audioanalytic/web/static`), поэтому достаточно одной команды:
```bat
.venv\Scripts\activate
pip install -e ".[dev,ffmpeg]"
audioanalytic serve
```
Откройте в браузере **http://127.0.0.1:8000** (OpenAPI-документация доступна на **http://127.0.0.1:8000/docs**).

### Вариант 2 — Через Docker Compose с СУБД PostgreSQL 15+
```bat
docker compose up --build -d
```
Сервис и PostgreSQL 15 поднимаются строго на `127.0.0.1:8000` и `127.0.0.1:5432` (`NFR-04.2`).

В веб-конвейере используется Whisper `small`: он быстрее крупных моделей, но на сложном аудио может распознавать менее точно. Для конспекта нужна отдельная LLM `qwen2.5:3b`; если она недоступна, резервный алгоритм выбирает фрагменты текста, а не создаёт полноценный LLM-конспект. После обновления конспекты старых записей нужно пересоздать кнопкой «Обновить конспект». CLI по-прежнему поддерживает расширенные настройки.

## Установка (Windows 10/11, NVIDIA RTX 3060)
1. **Python 3.10–3.12** (установщик с python.org; проверьте `python --version`).
2. **ffmpeg в PATH**: `winget install Gyan.FFmpeg` (после установки перезапустите терминал) либо сборка с [ffmpeg.org](https://ffmpeg.org/) + добавление папки `bin` в PATH.
3. **CUDA-версия torch ставится ДО остального**, иначе pip тянет CPU-сборку:
   ```bat
   cd C:\путь\к\проекту
   python -m venv .venv
   .venv\Scripts\activate
   :: убедитесь, что на диске проекта (обычно C:) есть ~20 ГБ свободно — см. раздел ниже
   pip install torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
   pip cache purge        :: удалить скачанный wheel (~3.5 ГБ) после успешной установки
   pip install -e .[dev]
   ```
   Если места мало или хочется ставить на другой диск — создайте venv там:
   `python -m venv D:\venvs\audioanalytic` и активируйте `D:\venvs\audioanalytic\Scripts\activate`.
4. **Диаризация** (по желанию): создайте токен на huggingface.co, примите условия модели `pyannote/speaker-diarization-community-1`, затем:
   ```bat
   set HF_TOKEN=hf_...
   ```
   (для постоянного значения — «Изменение переменных среды» в свойствах системы). Веса скачиваются один раз, дальше всё работает офлайн. Без токена используйте `--no-diarize`.

### Как получить токен Hugging Face (нужен только для диаризации)
1. Зарегистрируйтесь на https://huggingface.co (или войдите).
2. Откройте страницу модели, которую использует WhisperX для диаризации:
   **https://huggingface.co/pyannote/speaker-diarization-community-1**
   и примите её условия (кнопка **«Agree to terms»** / «Accept license» под описанием модели). Пока условия не приняты, запрос весов вернёт ошибку 401/403 даже с валидным токеном.
3. Создайте token: https://huggingface.co/settings/tokens → **«New token»** → тип **Read** (Fine-grained тоже подойдёт, главное — Read-доступ к репозиториям pyannote) → скопируйте строку вида `hf_abcd...`. Токен показывается один раз.
4. Вставьте токен в проект — три способа на выбор:
   **Способ A (рекомендуемый) — файл `.env` в папке проекта:**
   ```bat
   copy .env.example .env
   notepad .env      :: заменить hf_ваш_токен_здесь на реальный токен, сохранить
   ```
   Программа сама читает `.env` при каждом запуске. Файл игнорируется git'ом — токен не попадёт в репозиторий.
   **Способ B — переменная окружения:**
   ```bat
   set HF_TOKEN=hf_abcd...        :: временно, до закрытия окна cmd
   ```
   или постоянно: Win+R → `sysdm.cpl` → «Дополнительно» → «Переменные среды» → создать переменную `HF_TOKEN`, затем перезапустить терминал.
   (Если заданы и `.env`, и `set` — приоритет у `set`.)
   **Способ C — через CLI hf** (токен сохранится в `C:\Users\<you>\.cache\huggingface\token`, подхватится автоматически):
   ```bat
   pip install -U "huggingface_hub[cli]"
   hf auth login        :: вставить токен при запросе
   ```
5. Проверьте: `audioanalytic doctor` — строка `HF_TOKEN` должна быть `[OK ]`. Первый прогон с диаризацией скачает веса pyannote и wav2vec2 (align-модель для русского — тоже gated, если 403 — примите условия и на https://huggingface.co/facebook/wav2vec2-large-xlsr-53-russian).

Быстрая проверка валидности токена из PowerShell:
```powershell
Invoke-RestMethod -Uri "https://huggingface.co/api/whoami-v2" -Headers @{Authorization="Bearer $env:HF_TOKEN"}
```
(в cmd можно так: `curl -H "Authorization: Bearer %HF_TOKEN%" https://huggingface.co/api/whoami-v2`)

### Не хватает места на диске (`[Errno 28] No space left on device`)
CUDA-сборка torch — это wheel ~3.5 ГБ, который pip сначала качает в кэш, а потом
распаковывает в venv: итого нужно **~10–12 ГБ только на torch** и ещё несколько ГБ
на веса моделей (WhisperX скачивает их при первом прогоне). Всё это по умолчанию
пишется на диск `C:`. Что делать:

1. Освободите кэш pip (это безопасно, он только для повторных установок):
   ```bat
   pip cache purge
   :: или вручную удалите папку: %LOCALAPPDATA%\pip\Cache
   ```
2. Перенесите кэш pip на другой диск (например, D:) — задайте переменную ОДИН раз:
   ```bat
   setx PIP_CACHE_DIR "D:\pip-cache"
   ```
   затем **перезапустите терминал** (setx действует только в новых окнах) и повторите установку.
3. Перенесите кэш моделей Hugging Face (он тоже разрастается на гигабайты):
   ```bat
   setx HF_HOME "D:\hf-cache"
   ```
4. Альтернатива/дополнение — создайте venv не на C:, а на свободном диске:
   ```bat
   python -m venv D:\venvs\audioanalytic
   D:\venvs\audioanalytic\Scripts\activate
   ```
5. После успешной установки torch можно сделать `pip cache purge` — wheel больше не нужен.
6. Проверьте, где сколько места и сколько заняли кэши: `audioanalytic doctor`
   покажет строки «Диск», «Кэш pip», «Кэш huggingface» с размером в ГБ.

### Типичные проблемы Windows (обходные пути уже встроены в код)
- **`UnicodeEncodeError` при выводе кириллицы/символов** — CLI сам переключает stdout/stderr в UTF-8 (`winfix.setup_console`). Если печатаете из своего кода — запускайте с `set PYTHONUTF8=1`.
- **`UnpicklingError` при диаризации** (torch ≥ 2.6 по умолчанию блокирует веса pyannote) — CLI автоматически разрешает загрузку этих чекпойнтов (`winfix.allow_pyannote_unpickling`).
- **Ошибка загрузки align-модели со словами «codec can't decode»** — обычно кириллица в пути к кэшу HF при системной кодировке cp1251. Решения: `set PYTHONUTF8=1`; либо галочка «Бета: использовать Юникод UTF-8…» в настройках языка Windows; либо перенесите кэш в ASCII-путь: `set HF_HOME=C:\hf-cache`.
- **float16/int8_float16 не работают на CPU** (ограничение ctranslate2) — программа сама переключится на `int8` и на CPU, если CUDA не найдена. Можно задать явно: `--cpu`.
- **Скачивание весов обрывается** — для стабильности отключён `hf_transfer` (однопоточная загрузка).
- **Отсутствует ffmpeg** — CLI сообщит об этом понятной подсказкой вместо cryptic-ошибки внутри whisperx.
- **`Could not load libtorchcodec_core*.dll` / «torchcodec is not installed correctly»** — предупреждение torchaudio о сломанном декодере на Windows. Программа больше не падает: после предобработки подготовленный WAV читается напрямую (soundfile/stdlib `wave`) в обход torchcodec. Полное решение — переустановить парные версии: `pip install torch==2.8.0 torchaudio==2.8.0` и `pip install torchcodec --index-url https://download.pytorch.org/whl/cpu` (см. таблицу совместимости torchcodec), либо игнорировать — fallback отработает сам.
- **«Error applying option 'measured_input_i' to filter 'loudnorm': Option not found»** — исправлено: второй проход loudnorm теперь использует корректные имена параметров (`measured_I`, `measured_TP`, `measured_LRA`, `measured_thresh`, `offset`). Также добавлен `-vn`, чтобы прикреплённая обложка (attached pic) в MP3 из YouTube не ломала запись WAV.
- **AMD Radeon RX 6600 XT** не поддерживается WhisperX/CTranslate2 на Windows (нет CUDA) — только CPU. Это стоит отразить как ограничение в ТЗ.
- **`RuntimeError: mkl_malloc: failed to allocate memory`** при распознавании длинной записи на CPU (например, 60 мин + large-v3) — конвейер теперь автоматически режет аудио на последовательные куски по 5 минут (`--chunk-duration`, по умолчанию 300 с; 0 — обработка одним куском). ASR и выравнивание выполняются по кускам, таймкоды сегментов и слов смещаются на исходную позицию, память между кусками освобождается. Для экономии RAM также полезно задать `set OMP_NUM_THREADS=4` и `set MKL_NUM_THREADS=4`.

## Использование
```bat
audioanalytic doctor                                :: проверка окружения (ffmpeg, CUDA, whisperx, HF_TOKEN)
audioanalytic transcribe data\lecture.mp3 --out out --speakers 2
audioanalytic transcribe data\lecture.mp3 --no-diarize
audioanalytic transcribe data\lecture.mp3 --low-vram        :: GPU 8 ГБ
audioanalytic transcribe data\lecture.mp3 --model small --cpu   :: быстрая проверка без GPU
audioanalytic chunks out\lecture\transcript.json --max-chars 12000
pytest
```
Можно запускать и так: `python -m audioanalytic transcribe ...`.
Формат строки: `[00:12:03] SPEAKER_01: текст реплики`.

## Как проверить, что всё работает
1. `audioanalytic doctor` — все строки должны быть `[OK ]`. Теперь doctor проверяет и **диаризацию**: установлен ли `pyannote.audio`, валиден ли `HF_TOKEN` и приняты ли условия модели (реальный запрос к huggingface.co; при 401/403 подскажет, что делать). Строка `torchcodec` informational — при сломанном декодере программа читает WAV сама.
2. **Проверка полного цикла одной командой:**
   ```bat
   audioanalytic check data\lecture1.mp3 --cpu --speakers 1
   ```
   Прогоняет конвейер на первых 60 секундах файла (`--max-duration 120` — изменить, модель по умолчанию `small`) и печатает сводку: предобработка → ASR → выравнивание по словам → диаризация (спикеры SPEAKER_00/…) → чанки для LLM. В конце — «ПОЛНЫЙ ЦИКЛ РАБОТАЕТ ✓» или список проблем `[!!]`. Без GPU-весёлок можно проверить логику целиком офлайн: `python test_full_cycle.py data\lecture1.mp3` (whisperx подменяется заглушкой, реальные ffmpeg-проходы выполняются).
3. Логика без тяжёлых зависимостей: `pytest` (таймкоды, склейка реплик, нарезка частей, сериализация).
4. Реальный прогон: короткий (1–2 мин) фрагмент лекции в `data\`, затем
   `audioanalytic transcribe data\fragment.mp3 --no-diarize --model small`.
   Дождитесь `Сохранено в out\fragment` и откройте `out\fragment\transcript.txt` — строки вида `[00:00:12] текст`; `transcript.json` содержит сегменты и слова с таймкодами.
5. Диаризация: повторите без `--no-diarize` с заданным `HF_TOKEN` — появятся `SPEAKER_00/SPEAKER_01` (или сразу `audioanalytic check ... --speakers N`).
6. Нарезка для LLM: `audioanalytic chunks out\fragment\transcript.json` → `out\fragment\llm_chunks\chunk_001.txt…`.
