# NovaBanner

Воспроизводимый исследовательский pipeline для генерации, оценки и персонализированного выбора рекламных креативов.

## Базовый алгоритм (baseline)

Основной цикл:

1. `PromptModel(product, segment/profile)`
2. `DiffusionGenerator(..., N)`
3. `QualityFilter(candidates)`
4. `RewardModel.predict(context, creatives)`
5. `select_top_k(...)`
6. online-выбор через `BanditPolicy`
7. сбор логов и обновление `RewardModel / PromptModel / bandit`

## Добавленные feature-блоки A/B/C

Каждый блок можно включать/выключать отдельно через Hydra overrides.

- `A) Constrained optimization`:
  `ConstraintScorer` (лагранжиан + штрафы за нарушения ограничений)
- `B) Causal uplift`:
  `UpliftModel` (DR-style оценка incremental эффекта treatment относительно control)
- `C) Active learning`:
  `AcquisitionStrategy` (uncertainty + novelty бонус к селекции)

### Baseline vs features

- Baseline: все фичи выключены (`enabled=false`)
- Далее включаем по одной или комбинациями и сравниваем метрики в `report.json`

## Архитектура

Абстрактные интерфейсы находятся в [`novabanner/interfaces.py`](novabanner/interfaces.py):
- `UserProfiler`
- `PromptModel`
- `CreativeGenerator`
- `QualityFilter`
- `RewardModel`
- `BanditPolicy`
- `ClickSimulator`
- `ConstraintScorer`
- `UpliftModel`
- `AcquisitionStrategy`

Реализации находятся в [`novabanner/components/`](novabanner/components/):
- baseline: `SimpleEmbeddingProfiler`, `TemplatePromptModel`, `SimulatedDiffusionGenerator`, `HardConstraintQualityFilter`, `OnlineLogisticRewardModel`, `ThompsonSamplingPolicy`
- feature A: `LagrangianConstraintScorer`
- feature B: `DoublyRobustLinearUpliftModel`
- feature C: `UncertaintyDiversityAcquisition`

## Ограничения

Базовый генератор не создаёт изображения: он формирует синтетические признаки кандидатов, чтобы воспроизводимо проверять decision layer. Criteo replay использует реальные контексты, действия и отклики, но заменяет визуальный слой бинарными кандидатами treatment/control.

Опциональные модели и датасеты можно посмотреть через CLI:

```bash
uv run python -m novabanner.hub list-models
uv run python -m novabanner.hub list-datasets
```

## Конфигурация Hydra

Главный конфиг: [`conf/config.yaml`](conf/config.yaml)

Конфиг-группы:
- `conf/policy/*.yaml`
- `conf/reward_model/*.yaml`
- `conf/generator/*.yaml`
- `conf/quality_filter/*.yaml`
- `conf/prompt_model/*.yaml`
- `conf/profiler/*.yaml`
- `conf/simulator/*.yaml`
- `conf/constrained_scorer/*.yaml`
- `conf/uplift_model/*.yaml`
- `conf/acquisition/*.yaml`

## Установка и запуск

```bash
uv sync
uv run python -m novabanner.main
```

Основные команды:

```bash
task test
task baseline
task feature:abc
task ablation
task analysis:experiments
task analysis:metrics
task datasets:list
```

## Эксперименты (поэтапное включение фич)

### 1) baseline

```bash
python -m novabanner.main \
  features.constrained_optimization.enabled=false \
  features.causal_uplift.enabled=false \
  features.active_learning.enabled=false
```

### 2) baseline + A (constraints)

```bash
python -m novabanner.main \
  features.constrained_optimization.enabled=true \
  constrained_scorer=lagrangian
```

### 3) baseline + A + B (uplift)

```bash
python -m novabanner.main \
  features.constrained_optimization.enabled=true constrained_scorer=lagrangian \
  features.causal_uplift.enabled=true uplift_model=dr_linear
```

### 4) baseline + A + B + C (active learning)

```bash
python -m novabanner.main \
  features.constrained_optimization.enabled=true constrained_scorer=lagrangian \
  features.causal_uplift.enabled=true uplift_model=dr_linear \
  features.active_learning.enabled=true acquisition=uncertainty_diversity
```

### Автоматический ablation sweep

```bash
python -m novabanner.main --multirun \
  experiment.num_rounds=400 \
  features.constrained_optimization.enabled=true \
  features.causal_uplift.enabled=true \
  features.active_learning.enabled=true \
  constrained_scorer=noop,lagrangian \
  uplift_model=noop,dr_linear \
  acquisition=noop,uncertainty_diversity
```

`noop` в каждом модуле = baseline, второй вариант = включенная фича.

## Метрики

В `report.json` сохраняются:
- online: `ctr`, `uplift`, `mean_regret`
- offline: `logloss`, `brier`, `auc`, `ips`, `snips`, `dr`
- intervals: `ctr_wilson_interval`, bootstrap CI for `uplift`, `ips`, `snips`, `dr`
- feature-метрики: `mean_constraint_penalty`, `mean_constraint_violation`, `constraint_feasible_rate`, `mean_acquisition_bonus`

Сводные результаты и ограничения интерпретации приведены в [`docs/benchmark.md`](docs/benchmark.md). Агрегаты 30 сценариев и метрики всех 50 сохранённых запусков опубликованы в [`results/`](results/README.md).

## Открытые датасеты

Добавлен helper:

```bash
uv run python -m novabanner.datasets list
uv run python -m novabanner.datasets download open_bandit_dataset --output-dir data/raw
```

Каталог датасетов находится в [`novabanner/datasets.py`](novabanner/datasets.py).

Также добавлены рекомендации по HF-датасетам, которые закрывают пробелы текущего
прототипа:

- `criteo_click_logs` - для CTR prediction
- `amazon_berkeley_objects` - proxy product-image dataset
- `fashion_products_small` - proxy image-plus-text dataset

Для HF-датасетов без прямого архива helper выводит `load_hint`, а не пытается
скачать несуществующий zip.

Поле `toxicity_risk` — синтетический safety-признак, а не результат реальной модерации изображений.

## Полный запуск с реальными данными (Criteo replay)

1. Скачать датасет:

```bash
task real:download:criteo
```

Если в вашей сети есть TLS-проблемы с Python downloader, используйте fallback:

```bash
task real:download:criteo:curl
```

2. Запустить baseline replay:

```bash
task real:criteo:baseline
```

3. Запустить replay с A+B+C:

```bash
task real:criteo:abc
```

Используются [`conf/data/criteo_uplift_replay.yaml`](conf/data/criteo_uplift_replay.yaml) и `generator=criteo_action`.

Для причинной валидации используйте именно unbiased release `criteo_uplift_v2_1`: Criteo указали, что ранняя версия датасета содержала advertiser leakage.

В replay-режиме метрики считаются по реальным логам: для строгой оценки учитываются строки, где выбранное действие совпало с logged treatment (`replay_match_only=true`).

## Описание проекта для JMLC

LaTeX-исходник трёхстраничного описания проекта находится в [`paper/main.tex`](paper/main.tex). Инструкции по заполнению персональных полей и сборке PDF приведены в [`paper/README.md`](paper/README.md).

## Артефакты

Результаты записываются в `outputs/` и `multirun/`; оба каталога исключены из Git. Каждый запуск сохраняет `report.json` с агрегированными метриками и `events.jsonl` с событиями.
