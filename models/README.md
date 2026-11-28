# Сравнение моделей детекции бабочек

Четыре модели сравнили на 400 фотографиях команды по [проверенной разметке](../results/review/golden_set.jsonl). Лучший F1@0.5 получила Qwen3-VL-2B-Instruct с подробной инструкцией и NMS 0,5. [Лидерборд с разбивкой по группам](results/leaderboard.md) · [Метрики в JSON](results/leaderboard.json)

- [Отчёт Ивана Кононцева](reports/ivan-konontsev.md) — запуск детекторов, методика оценки и эксперименты.
- [Отчёт Рината Фаттахова](reports/rinat-fattakhov.md) — Qwen, выбор итоговой конфигурации и подготовка файла для Контеста.

## Пересчёт метрик из сохранённых предсказаний

Выполняйте команды из корня репозитория в окружении Python 3.12 или 3.13. Для пересчёта достаточно CPU. Нужные данные уже в репозитории, поэтому скачивать фотографии или веса не требуется.

```bash
python -m pip install -r models/requirements-eval.txt
python models/scripts/rebuild.py --output-dir models/data/rebuilt
```

Скрипт применяет [17 вариантов постобработки](configs/leaderboard_variants.txt) к [девяти сохранённым прогонам](predictions/main_400/raw) и пересчитывает метрики по [манифесту групп](../data/manifests/main_400.csv) и golden set. В указанной папке появятся `predictions/`, `results/leaderboard.md`, `results/leaderboard.json` и `results/per_photo/`. `models/data/` предназначена для локальных результатов.

Чтобы повторить сравнение на первичной разметке, добавьте `--ground-truth results/bbox/annotations_400.jsonl` и укажите другую папку вывода. Скрипт оценки исключит кадр `449740665` с ошибкой загрузки в первичной разметке.

## Повторный запуск моделей

Установите согласованные сборки `torch` и `torchvision` для своей платформы, затем остальные зависимости. Исходные прогоны выполнялись на NVIDIA H200 с Python 3.12.13, PyTorch 2.13.0+cu130 и Transformers 5.14.1. Настройки, версии и времена каждого прогона сохранены в файлах `*.meta.json` рядом с сырыми предсказаниями. Для Qwen на GPU используется `bf16`, поэтому другой стек вычислений может дать небольшие расхождения в координатах.

```bash
python -m pip install -r models/requirements.txt
python scripts/download_dataset.py --split main
```

Пример нового прогона Grounding DINO tiny. Для локальной копии весов добавьте `--model-path` с путём к нужному снимку модели. Для быстрой проверки одной фотографии добавьте `--limit 1` и используйте отдельный файл вывода.

```bash
python models/scripts/run_model.py --config models/configs/gdino_tiny.json --images data/images/bbox_main --out models/data/new-raw/gdino_tiny.jsonl
```

Для полного сравнения запустите ту же команду для каждого имени ниже, подставляя его в `--config` и `--out`. Ревизии весов закреплены в конфигах, а фотографии берутся из командного манифеста. На вход модели идут фото и фиксированный текст из конфига.

| Модель | Имена конфигов |
| --- | --- |
| Grounding DINO tiny | `gdino_tiny`, `gdino_tiny_moth`, `gdino_tiny_distract` |
| OWLv2 base | `owlv2_base`, `owlv2_base_distract` |
| OWLv2 large | `owlv2_large`, `owlv2_large_distract` |
| Qwen3-VL-2B-Instruct | `qwen3vl_2b`, `qwen3vl_2b_short` |

```bash
python models/scripts/rebuild.py --raw-dir models/data/new-raw --output-dir models/data/new-benchmark
```

Для перебора порога и NMS можно использовать `models/scripts/sweep.py`. Например, следующая команда воспроизводит перебор Qwen на golden set.

```bash
python models/scripts/sweep.py --raw models/predictions/main_400/raw/qwen3vl_2b.jsonl --gt results/review/golden_set.jsonl --manifest data/manifests/main_400.csv --thresholds 0 --nms none 0.3 0.5 0.7 --expand 0 0.01 0.02 0.04 --out models/data/rebuilt/qwen-sweep
```

## Подготовка файла для Контеста

Сохраните оригинальный манифест из [задачи в Контесте](https://contest.yandex.ru/contest/103082/) в `models/data/exam/dataset.jsonl`. В нём должны быть 400 строк с `photo_id` и `photo_url`. Команды ниже скачивают экзаменационные фотографии, запускают [финальную конфигурацию](configs/final.json) и проверяют состав и формат посылки по исходному манифесту.

```bash
python models/scripts/download_exam.py models/data/exam/dataset.jsonl models/data/exam/images
python models/scripts/predict.py --config models/configs/final.json --images models/data/exam/images --expected-ids models/data/exam/dataset.jsonl --out models/data/exam/submission.jsonl
```

`predict.py` сохраняет сырой и обработанный JSONL рядом с `submission.jsonl`. Готовый файл содержит `photo_id`, список рамок с координатами в долях ширины и высоты изображения, а также `error: null`. Загружает его капитан команды.
