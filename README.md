# Airbnb MLOps

Курсовой проект ML/DLOps. Задача – регрессия: предсказание `price` по признакам обьявления Inside Airbnb

Данные читаются из S3, объект `prepared/train.csv`. В таблице 5724 строки. Цель – цена за ночь. Признаки: координаты, вместимость, число ванных, спален и кроватей, минимальный срок, район, тип жилья, тип комнаты. Колонки `listing_id` и `snapshot_date` из признаков удалены

## Структура

```
01_training.ipynb    обучение и метрики на test
02_pipeline.ipynb    Pipeline, сохранение и загрузка model.pkl
train.py             то же обучение обычным скриптом
Dockerfile           образ для обучения
compose.yaml         сервис train
requirements.txt     зависимости
.env.example         имена переменных окружения
model.pkl            обученный Pipeline
```

## Настройка S3

Хранилище – Yandex Object Storage

| Переменная    | Назначение                         |
| ------------- | ---------------------------------- |
| `KEY_ID`      | ключ доступа                       |
| `ACCESS_KEY`  | секретный ключ                     |
| `S3_BUCKET`   | бакет, `mlops26-course-bucket`     |
| `S3_KEY`      | ключ объекта, `prepared/train.csv` |
| `S3_ENDPOINT` | `https://storage.yandexcloud.net`  |
| `S3_REGION`   | `ru-central1`                      |

Значения записываются в `.env` по образцу `.env.example`. Файл `.env` хранится локально. Для ноутбуков достаточно `KEY_ID` и `ACCESS_KEY`. Для `train.py` и Docker нужны все шесть переменных

Окружение:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Ветки

Каждая часть сделана в отдельной ветке от `main`. Ниже – шаги, которые в этой ветке уже выполнены

### main

- Создан репозиторий
- Добавлен `.gitignore` для окружения, кэша, секретов и временных файлов
- Подготовлен `README.md`

### feature/training

- CSV прочитан из S3 через `boto3` в `01_training.ipynb`
- Цель `price` отделена, лишние колонки удалены
- Данные разделены на train и test до обучаемых преобразований
- Пропуски заполнены, числа масштабированы, категории закодированы one-hot
- Обучена гребневая регрессия, на test посчитаны MAE, RMSE и R2
- Зависимости записаны в `requirements.txt`, имена ключей – в `.env.example`

Запуск: открыть `01_training.ipynb` и выполнить ячейки сверху вниз

### feature/pipeline

- Предобработка и модель собраны в один `sklearn.pipeline.Pipeline`
- Числовые и категориальные колонки соединены через `ColumnTransformer`
- Обученный Pipeline записан в `model.pkl`
- Pipeline загружен из файла, прогноз на test получен без повторного обучения
- Зависимости ноутбука записаны в `requirements.txt`

Запуск: открыть `02_pipeline.ipynb` и выполнить ячейки сверху вниз

### feature/docker-batch

- Обучение перенесено в `train.py`
- В `Dockerfile` установлены Python и зависимости
- В `compose.yaml` добавлен сервис `train`
- `model.pkl` записывается в volume `models` (`/app/artifacts`)
- Параметры S3 передаются через переменные окружения

Запуск:

```bash
docker compose up --build train
```

Контейнер завершается после обучения. Успешный код выхода – 0
