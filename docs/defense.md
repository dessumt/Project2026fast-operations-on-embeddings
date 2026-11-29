# Демонстрация на 10 минут и публикация

## Подготовить до выступления

1. Убедиться, что финальный код находится в `main`, а CI зелёный.
2. Заранее отправить ссылку на [опубликованный Docker-образ](https://hub.docker.com/r/dessumt/fastembedops) и README.
3. Сохранить `.npy` настоящей модели заранее: скачивание 100K текстов и инференс
   не помещаются в короткую защиту. Иметь небольшой срез для быстрого показа.
4. Выполнить `uv run pytest --cov --cov-report=html`, открыть `htmlcov/index.html`.
5. Открыть README, `docs/measurements.md`, исходный JSON результатов и ноутбук.
6. Проверить команду запуска образа на машине демонстрации без исходного кода.

## Сценарий

| Время | Что показать в работающем приложении |
|---|---|
| 0:00–1:00 | README: задача, пять операций, схема архитектуры |
| 1:00–2:00 | `docker run --rm dessumt/fastembedops:0.1.0 demo --backend numba` |
| 2:00–3:30 | `.npy`: top-k, k-means и MMR через CLI или ноутбук |
| 3:30–5:00 | Три ядра: Python-цикл, NumPy BLAS/argpartition, Numba prange |
| 5:00–6:00 | pytest/Hypothesis, HTTP-моки и HTML-покрытие |
| 6:00–8:00 | Таблицы, графики, dtype, C/F, потоки, случаи проигрыша Numba |
| 8:00–9:00 | uv.lock, CI, wheel без обязательной Numba, Docker |
| 9:00–10:00 | Ограничения, выводы, ответы на вопросы |

Не нужно запускать полный benchmark standard или инференс 100K во время защиты.
Покажите короткий работающий запуск и воспроизводимые сохранённые результаты.

В готовом локальном корпусе уже 100 000 × 384 эмбеддингов. Для быстрого показа:

```bash
uv run --extra numba embedops run data/ag_news-e5.npy --operation topk --k 5 --backend numba
uv run --extra numba embedops run data/ag_news-e5.npy --operation mmr --k 5 --backend numba
uv run --extra numba python bench/evaluate.py data/ag_news-e5.npy --rows 128
```

Последняя вычислительная ячейка ноутбука дополняет найденные индексы текстами
новостей и сравнивает top-k с MMR. Полная проверка массива и результаты
кластеризации уже сохранены в `results/corpus-validation.json`.

## Что объяснить преподавателю

- Почему общая логика k-means отделена от трёх численных ядер?
- Почему Numba не всегда быстрее BLAS и зачем измерять прогрев?
- Почему int8 в этом проекте уменьшает хранение, но не обязательно время?
- Чем полный MMR отличается от MMR на пуле top-кандидатов?
- Почему увеличение числа потоков может замедлить небольшую задачу?
- Что измеряет покрытие, и почему машинный код Numba проверяется сравнением?
- Почему `.npy`/memmap удобнее хранения 100K векторов в JSON?

## Docker Hub

Версия 0.1.0 уже опубликована: [dessumt/fastembedops](https://hub.docker.com/r/dessumt/fastembedops).
Теги `0.1.0` и `latest` указывают на проверенный образ. Запуск для защиты:

```bash
docker run --rm dessumt/fastembedops:0.1.0 demo --backend numba
```

Если передан файл `fastembedops-0.1.0.tar`, образ можно загрузить без повторной сборки:

```bash
docker load -i fastembedops-0.1.0.tar
docker run --rm fastembedops:0.1.0 demo --backend numba
```

Модель и большой корпус не включены в образ приложения. Ниже — настройка
автоматической публикации будущих версий, если она понадобится.

В GitHub Settings → Secrets and variables → Actions задайте:

- Variable `DOCKERHUB_USERNAME` — ваш логин Docker Hub.
- Secret `DOCKERHUB_TOKEN` — access token с правом записи в ваш репозиторий.

На Docker Hub создайте публичный репозиторий `fastembedops`. Затем GitHub Actions →
`Publish Docker Hub and TestPyPI` → Run workflow на `main`, docker=true.
Workflow сначала проверяет код, собирает и запускает образ, затем отправляет
те же байты под тегами `latest` и полным SHA коммита.

Ручной вариант:

```bash
docker build -t YOUR_DOCKERHUB_USER/fastembedops:0.1.0 .
docker run --rm YOUR_DOCKERHUB_USER/fastembedops:0.1.0 demo --backend numba
docker login
docker push YOUR_DOCKERHUB_USER/fastembedops:0.1.0
```

## TestPyPI

Пакет уже опубликован: [fastembedops-dessumt 0.1.0](https://test.pypi.org/project/fastembedops-dessumt/0.1.0/).
[Публикация через GitHub Actions](https://github.com/dessumt/Project2026fast-operations-on-embeddings/actions/runs/46313847446)
прошла успешно. Установка из TestPyPI, проверка зависимостей и демо в чистом
окружении без Numba выполнены; пример установки есть в README.

Имя distribution: `fastembedops-dessumt`, импорт: `fastembedops`.
На TestPyPI уже настроен Trusted Publisher: owner `dessumt`, repository
`Project2026fast-operations-on-embeddings`, workflow `publish.yml`, environment
`testpypi`. Одноимённое GitHub environment создано. Для следующих версий запустите
workflow с testpypi=true, docker=false. Публикация использует OIDC.

Версия 0.1.0 уже загружена; повторная загрузка той же
версии запрещена самим индексом. Для следующего релиза увеличьте version в
pyproject и `__init__.py`, выполните `uv lock`.

Сборка и проверка локально:

```bash
uv build
uv run twine check dist/*
```

Не пишите, что пакет или образ опубликован, пока соответствующий workflow
не прошёл успешно и ссылка действительно не открывается.

## GitHub и последующие изменения

Код загружен в `main` репозитория
[dessumt/Project2026fast-operations-on-embeddings](https://github.com/dessumt/Project2026fast-operations-on-embeddings).
Архивы и образ доступны в [GitHub Releases](https://github.com/dessumt/Project2026fast-operations-on-embeddings/releases/tag/v0.1.0).
Большой корпус и образ хранятся вложениями релиза; Git содержит код, настройки,
документацию, тесты и компактные результаты измерений.

В локальной копии уже настроен `origin`. После новых изменений, проверок и коммита:

```bash
git push -u origin main
```

При запросе повторного входа используйте Git Credential Manager.
После отправки откройте вкладку Actions и дождитесь CI. Не используйте
force push: если в удалённом репозитории уже появились изменения, их нужно
сначала получить и согласовать. Исходный ZIP не содержит `.git`; для сохранения
подготовленной истории используйте именно локальную копию репозитория.

Срок из задания: **6 декабря 2026, 23:59**. Если часовой пояс в курсе отдельно
не оговорён, уточните его у преподавателя; лучше завершить публикацию заранее.
