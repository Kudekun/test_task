# Mobile App Sub-Niche Segmentation

Проєкт для автоматичної сегментації мобільних застосунків у вузькі субніші на основі текстових полів датасету.

## Суть проєкту

Пайплайн працює за схемою:

1. очищає та нормалізує текстові поля застосунку;
2. будує спільне текстове представлення з `trackName`, `overview`, `features` і `description`;
3. перетворює текст у semantic embeddings;
4. групує застосунки через `UMAP + HDBSCAN`;
5. додатково дорозбиває занадто широкі кластери;
6. формує назви й описи фінальних субніш.

Основна мета не просто згрупувати апки за широкими темами, а наблизитись до рівня прямих конкурентів усередині кожної субніші.

## Структура

- `src/` — основний код пайплайна
- `configs/` — конфігурація запуску
- `tests/` — тести
- `data/raw/` — сирі дані

## Запуск

Встановити залежності:

```bash
pip install -r requirements.txt
```

Запустити пайплайн:

```bash
python -m src.main --input data/raw/subscription_apps.json --config configs/base.yaml
```

Fallback-режим без `sentence-transformers`:

```bash
python -m src.main --input data/raw/subscription_apps.json --config configs/base.yaml --prefer-fallback-embedder
```

## Тести

```bash
pytest -q
```
