# FastEmbedOps — быстрые операции над эмбеддингами

Учебный проект по **теме № 24**. Одна библиотека, пять операций, три бэкенда:
**чистый Python → NumPy → опциональный Numba**. Основной результат — проверка
численной корректности, воспроизводимые бенчмарки и анализ производительности.
Модели не обучаются. Получение эмбеддингов отделено от вычислений и выполняется
только через OpenAI-совместимый HTTP API.

Проверено локально: **171 тест**, покрытие с ветвлениями **98,3%**, отдельный
успешный slow-тест настоящей модели, сборка и запуск Docker, чистый wheel без
Numba, Ruff/mypy/pre-commit и строгая сборка MkDocs. Сохранены измерения вплоть
до **1M × 384**. Подробный статус: [results/validation.json](results/validation.json).
Код опубликован в ветке `main`. Статус удалённых проверок:
[GitHub Actions](https://github.com/dessumt/Project2026fast-operations-on-embeddings/actions/workflows/ci.yml).
Готовые файлы для скачивания — в
[релизе v0.1.0](https://github.com/dessumt/Project2026fast-operations-on-embeddings/releases/tag/v0.1.0).
Опубликованы и проверены [Docker Hub](https://hub.docker.com/r/dessumt/fastembedops)
и [пакет TestPyPI 0.1.0](https://test.pypi.org/project/fastembedops-dessumt/0.1.0/).

Также полностью рассчитаны **100 000 настоящих эмбеддингов AG News**:
`intfloat/multilingual-e5-small`, 384 компоненты, float32. Проверены SHA256,
все строки и операции на полном корпусе. [Отчёт](results/corpus-validation.json)
и [сравнение бэкендов на 128 строках](results/corpus-evaluation.json) сохранены в Git.

| Операция | Python — эталон | NumPy | Numba |
|---|---|---|---|
| Косинусное сходство | Скалярные циклы, `math.fsum` | Блочный BLAS matvec, `einsum`, `out=` | `njit(parallel=True)`, `prange` по строкам |
| Top-k ближайших | `heapq` | `argpartition` + сортировка выбранных | Компилируемая partition + сортировка кандидатов |
| k-means | Циклы расстояний и сумм | Блочное назначение, BLAS, `add.at` | Параллельное назначение и групповые суммы |
| MMR | Жадный выбор в Python | Векторные оценки, O(N) рабочей памяти | JIT-оценки и выбор кандидата |
| Агрегация по группам | Скалярное суммирование | `np.add.at` и `bincount` | Независимые группы через `prange` |

## Быстро показать работающий проект

Готовый образ из Docker Hub, без клонирования и локальной сборки:

```bash
docker run --rm dessumt/fastembedops:0.1.0 demo --backend numba
```

Для запуска из исходников нужен [uv](https://docs.astral.sh/uv/getting-started/installation/). Python 3.13
будет установлен uv автоматически при необходимости; поддерживаются 3.11–3.13.
После клонирования и перехода в каталог репозитория:

```bash
uv run --extra numba embedops demo --backend numba
```

Одна команда показывает **все пять операций** на детерминированных синтетических
векторах. В JSON явно указано `synthetic_not_model_embeddings`: эти результаты
не выдаются за качество настоящей модели. Базовая версия без Numba:

```bash
uv run embedops demo --backend numpy
```

Docker Compose v2, одной командой:

```bash
docker compose run --build --rm app demo --backend numba
```

При первом запуске нужны интернет для зависимостей/образов и время на JIT.
После установки численные операции работают офлайн. Docker Desktop должен
использовать Linux containers.

## Архитектура

```mermaid
flowchart TD
    A[JSONL / Hugging Face dataset] --> B[EmbeddingClient]
    B -->|POST /v1/embeddings| C[Внешний сервер модели]
    C --> B
    B --> D[.npy + metadata.json]
    D --> E[CLI / Jupyter / Python API]
    E --> F[Engine: валидация и блоки]
    F --> G[Python kernels]
    F --> H[NumPy kernels / BLAS]
    F --> I[Numba kernels / prange]
    G --> J[pytest / Hypothesis / pytest-benchmark]
    H --> J
    I --> J
    J --> K[JSON, таблицы, графики, MkDocs]
```

Сетевой код независим от численного ядра. Общий `Engine` задаёт одинаковые
правила и делегирует вычисления одному из трёх бэкендов. Общий цикл Lloyd
использует разные ядра назначения и группировки; это сохраняет одинаковую
инициализацию и критерий остановки. `.npy` открывается через memmap, а блоки
ограничивают размер временных массивов. Подробнее: [решения и контракт](docs/architecture.md).

```text
src/fastembedops/     публичный API, CLI, HTTP-клиент, три бэкенда
tests/               фикстуры, параметризация, Hypothesis, respx, slow-тест
bench/               pytest-benchmark, профилирование, отчёты, regression gate
notebooks/demo.ipynb  интерактивный показ операций и результатов
examples/            небольшой набор авторских текстов
results/             исходные измерения и профили
docs/                архитектура, API, методика, анализ, план защиты
.github/workflows/   CI, benchmark regression, Docker Hub/TestPyPI
```

## Python API

```python
import numpy as np
from fastembedops import get_backend

x = np.random.default_rng(42).normal(size=(1000, 384)).astype(np.float32)
ops = get_backend("numpy", block_size=4096)
scores = ops.cosine(x, x[0])
indices, similarities = ops.topk(x, x[0], k=5)
clusters = ops.kmeans(x, clusters=8, seed=42)
diverse = ops.mmr(x, x[0], k=5, weight=0.4, candidate_count=128)
groups = ops.aggregate(x, np.arange(len(x)) % 4)
```

Выбор бэкенда — параметр `get_backend(...)`, CLI `--backend` или
`EMBEDOPS_BACKEND`. По умолчанию NumPy. Без установленной Numba выбор `numba`
даёт диагностическое событие и откат на NumPy; бенчмарки откат запрещают.

## CLI и сохранённые векторы

```bash
uv run embedops generate data/random.npy --rows 10000 --dimensions 384
uv run embedops run data/random.npy --operation cosine
uv run embedops run data/random.npy --operation topk --k 5
uv run embedops run data/random.npy --operation kmeans --k 8
uv run embedops run data/random.npy --operation mmr --k 5 --weight 0.3
uv run embedops run data/random.npy --operation aggregate --groups data/labels.npy
uv run embedops --help
```

Для `aggregate` нужен массив целочисленных групп длины N в `labels.npy`.
`--query-row` выбирает строку запроса; она остаётся среди результатов поиска.
`generate` создаёт случайные данные и **не вызывает модель**.
CLI выводит результаты в stdout, JSON-логи — в stderr. `print` для логирования
в рабочем коде не используется.

## Настоящие эмбеддинги: сначала небольшой пример, затем 100K

1. Скопируйте `.env.example` в `.env` (`Copy-Item .env.example .env` в PowerShell).
2. Запустите подходящий сервер с `/v1/embeddings`. В Compose предусмотрен
   отдельный CPU-сервис Hugging Face TEI:

   ```bash
   docker compose --profile model up -d model
   docker compose logs -f model
   ```

   Дождитесь загрузки модели и готовности сервера, затем остановите просмотр
   логов Ctrl+C. Модель продолжит работать. TEI предоставляет совместимый
   endpoint; его конфигурация описана в [документации TEI](https://huggingface.co/docs/text-embeddings-inference/quick_tour).

3. В `.env` задайте **ваши** `EMBEDDING_BASE_URL`, `EMBEDDING_MODEL`, при необходимости
   `EMBEDDING_API_KEY`. Пример для TEI на этой машине уже есть в `.env.example`.
   Для удалённого сервера меняются только переменные, Python-код остаётся тем же.

   ```bash
   uv run --env-file .env embedops embed examples/texts.jsonl data/example.npy
   uv run embedops run data/example.npy --operation topk --k 5
   uv run --extra numba python bench/evaluate.py data/example.npy --output results/real-sample.json
   ```

4. Для исследования на 100 тысячах новостей:

   ```bash
   uv run --extra data embedops fetch-data data/ag_news.jsonl --limit 100000
   uv run --env-file .env embedops embed data/ag_news.jsonl data/ag_news-e5.npy --limit 100000
   uv run --extra numba python bench/evaluate.py data/ag_news-e5.npy --rows 128
   uv run --extra numba python bench/validate_corpus.py data/ag_news-e5.npy data/ag_news.jsonl --backend numba
   ```

`.npy` хранится на диске, повторно обращаться к модели для бенчмарков не нужно.
Соседний JSON фиксирует модель, префикс, размерность, число строк и SHA256 текстов.
Перезапись существующего результата запрещена. Датасет загружается отдельно,
его тексты и крупные массивы не включаются в Git.

В подготовленной локальной копии уже есть `data/ag_news-e5.npy` (153 600 128 байт),
его метаданные и исходный `data/ag_news.jsonl`; повторный инференс не требуется.
При переносе скачайте `FastEmbedOps-corpus.zip` из релиза и распакуйте его
в корень проекта, чтобы получить каталог `data/`. Файл не входит в исходный ZIP
и не появится при обычном `git clone`.

У [multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small)
размерность 384. Карта модели предписывает префиксы `query: ` / `passage: `;
для симметричных операций в примере используется `EMBEDDING_PREFIX="query: "`.
Настоящий инференс зависит от ресурса сервера и не входит во время численных
бенчмарков. Исходный набор AG News — [fancyzhx/ag_news](https://huggingface.co/datasets/fancyzhx/ag_news).

Если `embed` запускается **в контейнере**, localhost означает этот контейнер.
Для Compose-сервиса передайте `EMBEDDING_BASE_URL=http://model:80/v1`, для API
на хосте Docker Desktop — `http://host.docker.internal:8080/v1`.

## Бенчмарки и анализ

```bash
uv run --extra numba python bench/run_suite.py --profile quick --output results/quick.json
uv run --extra numba python bench/run_suite.py --profile layout --output results/layout.json
uv run --extra numba python bench/run_suite.py --profile scale --output results/scale.json
uv run python bench/report.py results/quick.json results/layout.json results/scale.json
uv run python bench/profile_ops.py
```

Профили задают оси N от 10K до 1M, размерность, float32/float16/int8, C/F,
число потоков и размер блока. Генерация и прогрев исключены из медиан;
валидация и приведение типов включены. `int8` — формат хранения с приведением
к float32, не аппаратное INT8-ускорение.

- [Выполненные измерения с таблицами и графиками](docs/measurements.md).
- [Анализ: где оптимизация помогает и где не нужна](docs/analysis.md).
- [Методика, команды, память, line_profiler, perf и CI-порог](docs/benchmarks.md).

## Проверки качества

```bash
uv sync --extra numba
uv run pytest --cov --cov-report=term-missing --cov-report=html
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pre-commit install
uv run mkdocs build --strict
```

Порог покрытия — 70% с учётом ветвлений. HTML-отчёт: `htmlcov/index.html`.
pytest использует фикстуры, параметризацию, Hypothesis с `hypothesis.extra.numpy`
и respx для HTTP. Обычные тесты и CI не обращаются к настоящей модели.
Машинный код Numba исключён из Python coverage: его корректность проверяют
сравнения всех операций со скалярным эталоном, включая dtype, C/F и граничные случаи.

Реальная интеграция запускается только явно:

```bash
uv run --env-file .env pytest -m slow tests/test_live_api.py
```

CI: Python 3.11/3.12/3.13 × Windows/Linux, Ruff, mypy, MkDocs, сборка wheel и
Docker с запуском демо. Benchmark CI сравнивает base и PR на одном runner;
порог регрессии медианы 50%, первый запуск без baseline явно помечается.

## Jupyter Notebook

```bash
uv run --extra notebook --extra numba jupyter lab notebooks/demo.ipynb
```

Ноутбук импортирует библиотеку, показывает пять операций, загрузку `.npy` и
графики результатов. Основная логика остаётся в `src/`, поэтому те же функции
проверяются pytest и доступны через CLI и Docker.
Если полный корпус подготовлен, последняя вычислительная ячейка выполняет поиск
по всем 100K строкам и показывает тексты новостей для top-k и MMR.

## Упаковка и публикация

```bash
uv build
uv run twine check dist/*
docker build -t fastembedops:local .
docker run --rm fastembedops:local demo --backend numba
```

Wheel — `py3-none-any`; Numba необязательна, включается extra `numba`.
Docker по умолчанию содержит Numba; компактный вариант:
`docker build --build-arg INSTALL_NUMBA=false -t fastembedops:core .`.
Процесс внутри контейнера работает без root.

Версия 0.1.0 опубликована в Docker Hub и TestPyPI 30 ноября 2026 года.
TestPyPI загружен через `publish.yml` с OIDC, Docker Hub — через Docker CLI;
публичное скачивание манифеста и запуск образа проверены. Проверена также
установка пакета из TestPyPI в отдельное окружение без исходников проекта.
[Подробные шаги публикации и план защиты на 10 минут](docs/defense.md).

Проверить опубликованную библиотеку через uv (зависимости берутся из обычного
PyPI, сам пакет — из TestPyPI):

```bash
uv venv .venv-demo --python 3.13
uv pip install --python .venv-demo "numpy>=2.1,<2.4" "httpx>=0.28,<1" "typer>=0.15,<1" "threadpoolctl>=3.5,<4"
uv pip install --python .venv-demo --no-deps --index-url https://test.pypi.org/simple/ fastembedops-dessumt==0.1.0
uv run --python .venv-demo --no-project python -c "from fastembedops.cli import app; app()" demo
```

Окружение `.venv-demo` создаётся отдельно от окружения разработки. Для Numba
доустановите в него `numba>=0.61,<0.64` и добавьте `--backend numba` к демо.

В GitHub Releases доступны исходный ZIP, корпус, wheel/sdist и готовый Docker-образ
`fastembedops-0.1.0.tar`. Загрузить образ без повторной сборки:

```bash
docker load -i fastembedops-0.1.0.tar
docker run --rm fastembedops:0.1.0 demo --backend numba
```

Для следующих релизов TestPyPI доверенный издатель уже настроен. Для отправки
новых образов именно из GitHub Actions нужны `DOCKERHUB_USERNAME` и
`DOCKERHUB_TOKEN`; существующий образ уже доступен в Docker Hub.

## Ограничения

- Поддерживается CPU и Python 3.11–3.13. Cython/Rust, Array API/CuPy и
  free-threaded Python 3.14 — дополнительные расширения, в этой версии их нет.
- 1M × 384 float32 занимает около **1,54 ГБ** только под исходную матрицу.
  Бенчмарк создаёт копию при смене dtype/order; для профиля scale желательно
  иметь 8–16 ГБ свободной RAM. Обычное quick-демо значительно меньше.
- Numba компилирует новые сигнатуры; первый вызов может быть намного медленнее.
  Ускорение зависит от CPU, BLAS, порядка памяти, потоков и размера задачи.
- Сравнение `float16/int8` не является оценкой качества квантованной модели.
  k-means и MMR чувствительны к округлению на почти равных расстояниях.
- HTTP-получение 100K векторов требует доступного сервера модели и времени.
  Секреты задаются только окружением; `.env` исключён из Git.
- Встроенное демо и синтетические benchmark-данные не доказывают семантическое
  качество модели. Отчёт `evaluate.py` измеряет численное совпадение реализаций.
- На Python 3.11/3.12 под Windows путь с кириллицей может мешать editable `.pth`.
  Используйте рекомендуемый 3.13 или `uv sync --no-editable` и `uv run --no-sync`.
- Если Hugging Face на Windows сообщает `WinError 206`, задайте короткий путь
  к кэшу переменной `HF_HOME`: некоторые версии datasets/filelock создают
  длинные имена lock-файлов. Приложение не меняет системные настройки Windows.
- Linux perf counters не доступны в Windows; отсутствие таких измерений
  отмечается явно. Регрессии на общих CI-runners требуют перепроверки.

Лицензия кода — MIT. Лицензии внешних моделей и наборов данных действуют отдельно.
