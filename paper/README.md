# Сборка описания проекта

Файл `main.tex` подготовлен как описание NovaBanner для Junior ML Contest 2026. Документ рассчитан на требование «до 3 страниц», использует XeLaTeX для русского текста и строит векторный ablation-график через `pgfplots`.

Перед сборкой замените в начале файла:

- `\ProjectAuthor` — ФИО участника;
- `\ProjectRepository` — публичную ссылку на репозиторий;
- `\ProjectContribution` — личный вклад в проект.

Сборка через latexmk:

```bash
latexmk -xelatex -interaction=nonstopmode -halt-on-error -outdir=build main.tex
```

Или два последовательных запуска XeLaTeX:

```bash
mkdir -p build
xelatex -interaction=nonstopmode -halt-on-error -output-directory=build main.tex
xelatex -interaction=nonstopmode -halt-on-error -output-directory=build main.tex
```

После сборки проверьте, что PDF занимает не более трёх страниц и в нём не осталось жёлтого блока с заполнителями.
