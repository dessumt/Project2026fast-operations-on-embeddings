# Выполненные измерения

Автоматический отчёт из pytest-benchmark JSON. Это синтетические матрицы, а не результаты работы модели. Медианы включают проверки входов и приведение dtype; прогрев исключён.

## quick

Источник: `results/quick.json`. Python 3.13.18; Windows; CPU: Intel(R) Core(TM) i5-10300H CPU @ 2.50GHz.

| Операция | Бэкенд | N × d | dtype / порядок | Потоки | Блок | Медиана, мс | Первый вызов, мс |
|---|---|---:|---|---:|---:|---:|---:|
| cosine | python | 1000 × 64 | float32 / C | 1 | 4096 | 15.114 | 13.516 |
| topk | python | 1000 × 64 | float32 / C | 1 | 4096 | 15.602 | 15.932 |
| kmeans | python | 1000 × 64 | float32 / C | 1 | 4096 | 1241.403 | 1186.108 |
| mmr | python | 1000 × 64 | float32 / C | 1 | 4096 | 43.446 | 51.290 |
| aggregate | python | 1000 × 64 | float32 / C | 1 | 4096 | 25.090 | 30.374 |
| cosine | numpy | 1000 × 64 | float32 / C | 1 | 4096 | 0.286 | 1.055 |
| topk | numpy | 1000 × 64 | float32 / C | 1 | 4096 | 0.465 | 0.599 |
| kmeans | numpy | 1000 × 64 | float32 / C | 1 | 4096 | 28.700 | 30.196 |
| mmr | numpy | 1000 × 64 | float32 / C | 1 | 4096 | 1.324 | 1.794 |
| aggregate | numpy | 1000 × 64 | float32 / C | 1 | 4096 | 5.421 | 5.457 |
| cosine | numba | 1000 × 64 | float32 / C | 1 | 4096 | 0.437 | 994.416 |
| topk | numba | 1000 × 64 | float32 / C | 1 | 4096 | 0.669 | 67.895 |
| kmeans | numba | 1000 × 64 | float32 / C | 1 | 4096 | 5.288 | 117.503 |
| mmr | numba | 1000 × 64 | float32 / C | 1 | 4096 | 0.553 | 42.644 |
| aggregate | numba | 1000 × 64 | float32 / C | 1 | 4096 | 0.547 | 0.776 |

![Время операций: quick](quick.png)

## standard

Источник: `results/standard.json`. Python 3.13.18; Windows; CPU: Intel(R) Core(TM) i5-10300H CPU @ 2.50GHz.

| Операция | Бэкенд | N × d | dtype / порядок | Потоки | Блок | Медиана, мс | Первый вызов, мс |
|---|---|---:|---|---:|---:|---:|---:|
| cosine | python | 10000 × 384 | float32 / C | 1 | 4096 | 786.906 | 731.723 |
| topk | python | 10000 × 384 | float32 / C | 1 | 4096 | 781.195 | 736.736 |
| mmr | python | 10000 × 384 | float32 / C | 1 | 4096 | 933.255 | 839.525 |
| aggregate | python | 10000 × 384 | float32 / C | 1 | 4096 | 1343.782 | 1396.698 |
| cosine | numpy | 10000 × 384 | float32 / C | 1 | 4096 | 42.661 | 50.602 |
| topk | numpy | 10000 × 384 | float32 / C | 1 | 4096 | 30.946 | 45.146 |
| mmr | numpy | 10000 × 384 | float32 / C | 1 | 4096 | 35.801 | 40.779 |
| aggregate | numpy | 10000 × 384 | float32 / C | 1 | 4096 | 304.694 | 311.031 |
| cosine | numba | 10000 × 384 | float32 / C | 1 | 4096 | 43.880 | 330.429 |
| topk | numba | 10000 × 384 | float32 / C | 1 | 4096 | 43.887 | 56.528 |
| mmr | numba | 10000 × 384 | float32 / C | 1 | 4096 | 40.258 | 46.701 |
| aggregate | numba | 10000 × 384 | float32 / C | 1 | 4096 | 53.887 | 83.573 |

![Время операций: standard](standard.png)

## layout

Источник: `results/layout.json`. Python 3.13.18; Windows; CPU: Intel(R) Core(TM) i5-10300H CPU @ 2.50GHz.

| Операция | Бэкенд | N × d | dtype / порядок | Потоки | Блок | Медиана, мс | Первый вызов, мс |
|---|---|---:|---|---:|---:|---:|---:|
| cosine | numpy | 10000 × 384 | float32 / C | 1 | 4096 | 41.168 | 40.254 |
| cosine | numba | 10000 × 384 | float32 / C | 1 | 4096 | 54.943 | 333.847 |
| cosine | numpy | 10000 × 384 | float32 / C | 2 | 4096 | 39.729 | 42.144 |
| cosine | numba | 10000 × 384 | float32 / C | 2 | 4096 | 25.672 | 24.102 |
| cosine | numpy | 10000 × 384 | float32 / F | 1 | 4096 | 27.616 | 34.865 |
| cosine | numba | 10000 × 384 | float32 / F | 1 | 4096 | 31.294 | 44.817 |
| cosine | numpy | 10000 × 384 | float32 / F | 2 | 4096 | 31.607 | 36.121 |
| cosine | numba | 10000 × 384 | float32 / F | 2 | 4096 | 26.384 | 24.450 |
| cosine | numpy | 10000 × 384 | float16 / C | 1 | 4096 | 40.690 | 40.690 |
| cosine | numba | 10000 × 384 | float16 / C | 1 | 4096 | 41.779 | 41.215 |
| cosine | numpy | 10000 × 384 | float16 / C | 2 | 4096 | 40.539 | 44.736 |
| cosine | numba | 10000 × 384 | float16 / C | 2 | 4096 | 40.420 | 36.934 |
| cosine | numpy | 10000 × 384 | float16 / F | 1 | 4096 | 41.731 | 41.463 |
| cosine | numba | 10000 × 384 | float16 / F | 1 | 4096 | 43.229 | 66.378 |
| cosine | numpy | 10000 × 384 | float16 / F | 2 | 4096 | 40.994 | 44.313 |
| cosine | numba | 10000 × 384 | float16 / F | 2 | 4096 | 48.331 | 38.859 |
| cosine | numpy | 10000 × 384 | int8 / C | 1 | 4096 | 33.970 | 36.023 |
| cosine | numba | 10000 × 384 | int8 / C | 1 | 4096 | 28.327 | 28.192 |
| cosine | numpy | 10000 × 384 | int8 / C | 2 | 4096 | 30.754 | 31.232 |
| cosine | numba | 10000 × 384 | int8 / C | 2 | 4096 | 32.132 | 28.621 |
| cosine | numpy | 10000 × 384 | int8 / F | 1 | 4096 | 36.197 | 36.128 |
| cosine | numba | 10000 × 384 | int8 / F | 1 | 4096 | 33.800 | 32.405 |
| cosine | numpy | 10000 × 384 | int8 / F | 2 | 4096 | 31.216 | 33.713 |
| cosine | numba | 10000 × 384 | int8 / F | 2 | 4096 | 37.536 | 28.974 |

![Время операций: layout](layout.png)

## blocks

Источник: `results/blocks.json`. Python 3.13.18; Windows; CPU: Intel(R) Core(TM) i5-10300H CPU @ 2.50GHz.

| Операция | Бэкенд | N × d | dtype / порядок | Потоки | Блок | Медиана, мс | Первый вызов, мс |
|---|---|---:|---|---:|---:|---:|---:|
| cosine | numpy | 10000 × 384 | float32 / C | 1 | 256 | 14.343 | 33.899 |
| cosine | numpy | 10000 × 384 | float32 / C | 1 | 4096 | 27.942 | 30.420 |
| cosine | numpy | 10000 × 384 | float32 / C | 1 | 16384 | 27.819 | 32.433 |
| cosine | numba | 10000 × 384 | float32 / C | 1 | 256 | 57.222 | 264.684 |
| cosine | numba | 10000 × 384 | float32 / C | 1 | 4096 | 85.804 | 66.312 |
| cosine | numba | 10000 × 384 | float32 / C | 1 | 16384 | 66.587 | 43.008 |

![Время операций: blocks](blocks.png)

## scale

Источник: `results/scale.json`. Python 3.13.18; Windows; CPU: Intel(R) Core(TM) i5-10300H CPU @ 2.50GHz.

| Операция | Бэкенд | N × d | dtype / порядок | Потоки | Блок | Медиана, мс | Первый вызов, мс |
|---|---|---:|---|---:|---:|---:|---:|
| cosine | numpy | 10000 × 384 | float32 / C | 1 | 4096 | 43.475 | 42.941 |
| topk | numpy | 10000 × 384 | float32 / C | 1 | 4096 | 27.389 | 27.240 |
| cosine | numba | 10000 × 384 | float32 / C | 1 | 4096 | 63.614 | 234.903 |
| topk | numba | 10000 × 384 | float32 / C | 1 | 4096 | 42.266 | 62.367 |
| cosine | numpy | 100000 × 384 | float32 / C | 1 | 4096 | 371.076 | 374.921 |
| topk | numpy | 100000 × 384 | float32 / C | 1 | 4096 | 442.419 | 399.666 |
| cosine | numba | 100000 × 384 | float32 / C | 1 | 4096 | 417.775 | 279.120 |
| topk | numba | 100000 × 384 | float32 / C | 1 | 4096 | 429.396 | 317.966 |
| cosine | numpy | 1000000 × 384 | float32 / C | 1 | 4096 | 3994.638 | 3810.822 |
| topk | numpy | 1000000 × 384 | float32 / C | 1 | 4096 | 3992.612 | 4390.318 |
| cosine | numba | 1000000 × 384 | float32 / C | 1 | 4096 | 3817.220 | 3621.659 |
| topk | numba | 1000000 × 384 | float32 / C | 1 | 4096 | 3448.705 | 6053.519 |

![Время операций: scale](scale.png)

