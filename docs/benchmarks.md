# Воспроизводимые бенчмарки

## Быстрый запуск

```bash
uv sync --extra numba
uv run python bench/run_suite.py --profile quick --output results/quick.json
uv run python bench/report.py results/quick.json
uv run mkdocs serve
```

Измеряется публичный API целиком: валидация, преобразования dtype, подготовка
рабочих блоков. Генерация матрицы, выбор query и первичный прогрев исключены.
`warmup_seconds` хранит длительность первого вызова, которая может включать
загрузку JIT-кэша или компиляцию. Это не гарантированно «холодная компиляция»:
для неё нужен отдельный новый `NUMBA_CACHE_DIR` и новый процесс.

Медиана рассчитывается по пяти раундам с одной итерацией. Для CI — девять.
Результаты не содержат времени получения эмбеддингов от сервера: их считают
один раз, а вычислительные операции запускаются многократно.

## Профили

Точный набор экспериментов включённого отчёта воспроизводится командой
`uv run --extra numba python bench/reproduce.py`. В сохранённом standard
исследуются четыре операции без дорогого Python k-means; все три k-means
сравниваются в quick. В сохранённом scale измерены cosine и top-k. Полные
профили ниже позволяют расширить исследование; отсутствующие случаи не
подменены экстраполяцией.

| Профиль | Матрицы | Для чего |
|---|---|---|
| quick | 1K × 64 | Все пять операций и три бэкенда |
| standard | 10K × 384 | Те же операции; Python k-means может занимать минуты |
| scale | 10K, 100K, 1M × 384 | NumPy/Numba: cosine, top-k, aggregate |
| layout | 10K × 384 | float32/float16/int8, C/F, 1/2 потока |
| blocks | 10K × 384 | Блоки 256, 4096, 16384 |
| ci | 10K × 384 | NumPy: cosine, top-k, aggregate; контроль регрессий |

Все оси можно переопределить переменными окружения, например в PowerShell:

```powershell
$env:BENCH_N="10000,100000,1000000"
$env:BENCH_D="128,384"
$env:BENCH_DTYPE="float32,float16,int8"
$env:BENCH_THREADS="1,2"
$env:BENCH_BACKENDS="numpy,numba"
$env:BENCH_OPERATIONS="cosine,topk"
uv run python bench/run_suite.py --profile scale --output results/custom.json
```

Другие оси: `BENCH_ORDER=C,F`, `BENCH_BLOCK=256,4096`, `BENCH_ROUNDS=7`.
Переменные окружения имеют приоритет над профилем: очищайте их перед следующим
экспериментом. Размерность, число потоков, порядок, dtype, размер блока,
фактический бэкенд, объём входа и информация о BLAS записываются в raw JSON.

`OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS` задаются **до** импорта
NumPy. Во время отдельных случаев `threadpoolctl` дополнительно ограничивает
реально найденные пулы; `numba.set_num_threads` управляет prange отдельно.
`BENCH_THREADS` не должен превышать `NUMBA_NUM_THREADS`, установленное при запуске.

## Данные и честное сравнение

float16 создаётся округлением исходных float32. int8 — `clip(round(x*20), -127,127)`.
В вычислениях low-precision типы продвигаются в float32, чтобы избежать
переполнения int8 и из-за отсутствия float16 CPU kernels Numba. Поэтому
сравниваются хранение и стоимость приведения, а не ускорение INT8-инструкциями.

k-means: 8 кластеров, максимум 5 итераций, один seed. MMR: k=10, λ=0.5,
пул максимум 128 кандидатов; время предварительного top-k включено.
Численная эквивалентность отдельно проверяется pytest и Hypothesis.

## Профилирование и копии

```bash
uv run python bench/profile_ops.py --output results/profile.txt
```

Файл содержит line_profiler для NumPy cosine, назначения кластеров и группировки,
а также фактические `np.shares_memory` для срезов, advanced indexing, C→F и cast.
Line profiler не раскладывает внутренние BLAS-вызовы и машинный код Numba.

На Linux с установленным `perf` и разрешёнными performance counters:

```bash
uv run embedops generate data/perf.npy --rows 100000 --dimensions 384
perf stat -r 5 -e cycles,instructions,cache-references,cache-misses uv run --no-sync embedops run data/perf.npy --operation cosine
```

Этот пример включает старт Python и загрузку memmap; для анализа ядра используйте
долгий повторный цикл после прогрева. Windows-измерения в репозитории не содержат
счётчиков perf, и они не заменены выдуманными числами.

## CI и регрессии

На PR базовая ветка и текущая версия измеряются последовательно на одном runner.
Сравниваются одинаковые cases и медианы; замедление более 50% завершает job ошибкой.
Первый PR без benchmark-кода в base помечается как bootstrap. Порог широкий
из-за шума общих GitHub runners; это сигнал для проверки, а не доказательство
аппаратно независимой регрессии. Артефакты обоих запусков сохраняются.

Механизм сравнения имеет собственный тест, который проверяет как прохождение,
так и обнаружение искусственного замедления. Для строгих исследований нужен
выделенный runner, фиксированные CPU, версии BLAS, частота и энергетический режим.
