# Семантический анализ русскоязычных IT-текстов

Система извлекает термины и связи между ними и строит граф знаний по онтологии компьютерной лингвистики. Модели RoBERTa находят и классифицируют термины, а языковая модель проверяет связи и нормализует их участников.

## Установка

Нужны Python 3.10–3.12 и Poetry 2. Выполните команды из корня репозитория.

```bash
poetry install
poetry run python -m nltk.downloader punkt
```

Скопируйте [шаблон](.env.example) в `.env` и укажите свой ключ RouterAI в переменной `OPENAI_API_KEY`. Адрес API уже задан в шаблоне. Модель можно изменить в `config.yml` и `config.multiagent.yml`.

## Запуск

Выполните команду и вставьте свой текст в терминал. При первом запуске загрузятся модели RoBERTa. Результат сохраняется в `ont_entities.json` в корне проекта.

```bash
poetry run python run_analysis.py
```

Чтобы построить граф по первым 10 предложениям [размеченного корпуса](tests/dataset_kristina_sentences.json) в мультиагентном режиме, выполните следующую команду.

```bash
poetry run python scripts/build_kg_from_dataset.py --limit 10
```

JSON графа и файлы визуализации сохраняются в `results/kg_10sent/`.

## Оценка извлечения связей

Следующая команда оценивает извлечение связей Qwen3 на разметке корпуса.

```bash
poetry run python scripts/compare_pipeline_multiagent.py tests/dataset_kristina_sentences.json --limit 500
```

В сохранённом прогоне на первых 500 предложениях macro F1 по связям составила 0,8639, F1 графа — 0,6965. [Метрики прогона](results/compare_semester2_multiagent_qwen_qwen3-30b-a3b-instruct-2507_500sent.json)
