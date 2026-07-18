# Результаты экспериментов

Каталог содержит компактные метрики 50 успешных запусков от 23 мая 2026 года. Исходные датасеты, `events.jsonl`, приватные материалы и абсолютные локальные пути сюда не включены.

## Файлы

- `aggregate.csv` — среднее, стандартное отклонение и число запусков для 30 сценариев.
- `runs.csv` — выбранные метрики каждого запуска с seed и параметрами сценария.
- `../docs/benchmark.md` — краткая интерпретация основных результатов.

## Дизайн

Основные сценарии запускались с seed 42, 123 и 2025 по 2000 раундов:

- `S0` — synthetic baseline;
- `SA`, `SB`, `SC` — по одному из блоков constrained optimization, causal uplift и active learning;
- `SAB`, `SAC`, `SBC`, `SABC` — комбинации блоков;
- `R0` и `RABC` — baseline и полная конфигурация в строгом Criteo replay.

Sensitivity-сценарии `blend_*`, `bonus_*`, `holdout_*` и `topk_*` выполнены с seed 42.

## Основные наблюдения

| Контур | Сценарий | CTR, mean ± std | LogLoss | AUC | DR |
|---|---:|---:|---:|---:|---:|
| Synthetic | S0 | 0.1312 ± 0.0220 | 0.3873 | 0.5451 | 0.1112 |
| Synthetic | SABC | 0.1277 ± 0.0206 | 0.3799 | 0.5503 | 0.1083 |
| Criteo replay | R0 | 0.0135 ± 0.0132 | 0.3212 | 0.1265 | -0.0292 |
| Criteo replay | RABC | 0.0057 ± 0.0100 | 0.3151 | 0.3333 | -0.0395 |

Одновременное включение A+B+C не дало устойчивого роста CTR. В synthetic-контуре LogLoss снизился примерно на 1.9%, а AUC вырос примерно на 1.0%, но CTR снизился примерно на 2.7% относительно baseline.

В Criteo replay средний match rate равен 3.28% для R0 и 3.07% для RABC. После строгой фильтрации остаётся в среднем 65.7 и 61.3 события на seed соответственно. AUC для R0 определён только в двух запусках, а для RABC — в одном, поэтому сравнение AUC в real-data контуре статистически ненадёжно.

## Воспроизведение

Полная матрица:

```bash
uv run python -m scripts.experiments.run_all_experiments \
  --num-rounds 2000 \
  --seeds 42 123 2025 \
  --output-dir outputs/benchmarks
```

Агрегация:

```bash
uv run python -m scripts.experiments.collect_metrics \
  --runs-index outputs/benchmarks/runs_index.csv \
  --output-dir outputs/benchmarks
```

Результаты следует интерпретировать как проверку воспроизводимости исследовательского контура. Они не доказывают продуктовый uplift без online A/B-теста и более высокой replay coverage.
