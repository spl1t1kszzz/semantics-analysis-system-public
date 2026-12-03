# Семантический анализ русскоязычных IT-текстов

Система извлекает термины и связи между ними и строит граф знаний по онтологии компьютерной лингвистики. Модели RoBERTa находят и классифицируют термины, а языковая модель нормализует их и проверяет связи.

## Установка

Нужны Python 3.10–3.12 и Poetry 2. Выполните команды из корня репозитория.

```bash
poetry install
poetry run python -m nltk.downloader punkt
```

Скопируйте [шаблон](.env.example) в `.env` и укажите свой ключ RouterAI в переменной `OPENAI_API_KEY`. Адрес API уже задан в шаблоне. Модель для построения графа и оценки связей задаётся в `config.multiagent.yml`.

## Построение графа

В [размеченном корпусе](tests/dataset_kristina_sentences.json) 1 065 предложений. Команда обрабатывает первые 10 в мультиагентном режиме. При первом запуске загрузятся модели RoBERTa.

```bash
poetry run python run_analysis.py --limit 10
```

Граф сохраняется в `results/kg_10sent/ont_entities.json`, а сводка о количестве узлов и связей — в `build_summary.json`. Параметр `--limit` задаёт число предложений с начала корпуса. Чтобы обработать другой JSON-файл того же формата, укажите его путь перед `--limit`.

Если граф содержит связи, добавьте `--render` для сохранения интерактивного HTML и статичного PNG. При `--render --no-png` сохраняется только HTML-визуализация.

```bash
poetry run python run_analysis.py --limit 10 --render
```

## Выгрузка в neo_graph

Укажите `NEO_GRAPH_TOKEN` в `.env` и запустите построение графа с `--push-neo-graph`. Параметр `--neo-graph-title` задаёт название графа для обоих языков интерфейса.

```bash
poetry run python run_analysis.py --limit 10 --push-neo-graph --neo-graph-title "Граф знаний КЛ"
```

Команда выводит ссылку на граф и сохраняет сведения о загрузке в `neo_graph_upload.json`. Готовый JSON можно загрузить отдельно.

```bash
poetry run python scripts/push_kg_to_neo_graph.py results/kg_10sent/ont_entities.json
```

## Оценка извлечения связей

Следующая команда оценивает извлечение связей по размеченным упоминаниям терминов. При построении графа через `run_analysis.py` конвейер извлекает упоминания из текста.

```bash
poetry run python scripts/compare_pipeline_multiagent.py tests/dataset_kristina_sentences.json --limit 500
```

В сохранённом мультиагентном прогоне `qwen/qwen3-30b-a3b-instruct-2507` на первых 500 предложениях macro F1 по связям составила 0,8639, micro F1 — 0,8553, F1 графа — 0,6965. [Метрики прогона](results/compare_semester2_multiagent_qwen_qwen3-30b-a3b-instruct-2507_500sent.json)

[Исходный репозиторий aiwannafly/semantics-analysis-system](https://github.com/aiwannafly/semantics-analysis-system)
