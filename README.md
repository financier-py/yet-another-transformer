# Transformer: The Manual Labor Edition

Здесь реализация полной архитектуры Transformer (Encoder + Decoder) с нуля. Потому что использовать готовый nn.Transformer из PyTorch - это слишком просто и слабо.

## Что почём

Реализация легендарной статьи **«Attention Is All You Need»**.

## Как запустить

Я использую `uv` (нужен Python 3.11+). Установка зависимостей:

```bash
uv sync
```

Папка `data/` не лежит в репозитории, поэтому перед запуском нужно положить датасет в `data/poems.csv` (CSV с колонкой `text`). Все пути и гиперпараметры задаются в `config.py`.

Сначала собираем и сохраняем BPE-токенизатор в `data/bpe_tokenizer.json`:

```bash
uv run python -m utils.prepare_data
```

Потом запускаем обучение:

```bash
uv run python train.py
```

Веса сохранятся в `data/best_transformer.pth` и `data/transformer.pth`.
