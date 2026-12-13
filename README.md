# Airbnb MLOps

Курсовой проект ML/DLOps. Задача – регрессия: предсказание `price` по признакам обьявления Inside Airbnb

Данные читаются из S3, объект `prepared/train.csv`. В таблице 5724 строки. Цель – цена за ночь. Признаки: координаты, вместимость, число ванных, спален и кроватей, минимальный срок, район, тип жилья, тип комнаты. Колонки `listing_id` и `snapshot_date` из признаков удалены

## Структура

```
01_training.ipynb    обучение и метрики на test
02_pipeline.ipynb    Pipeline, сохранение и загрузка model.pkl
train.py             то же обучение обычным скриптом
Dockerfile           образ для обучения
api.py               FastAPI, POST /predict
Dockerfile.api       образ для API
compose.yaml         сервисы train и api
03_mlflow.ipynb      два запуска MLflow и сравнение метрик
tests/               pytest без S3 и Docker
.github/workflows/tests.yml  CI
requirements.txt     зависимости обучения и mlflow
requirements-api.txt зависимости API
requirements-dev.txt pytest и httpx
app.py               Streamlit-разбор CSV с предсказаниями
requirements-app.txt streamlit
samples/             CSV с колонкой prediction для проверки приложения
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
pip install -r requirements.txt -r requirements-api.txt -r requirements-dev.txt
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

### feature/docker-api

- Приложение FastAPI записано в `api.py`
- `POST /predict` принимает JSON с признаками обьявления и возвращает предсказание цены
- Для API собран отдельный `Dockerfile.api`
- Сервис `api` подключен к тому же volume `models` и читает готовый Pipeline при старте
- В `compose.yaml` для `api` проброшен порт 8000 и задан `depends_on` с `condition: service_completed_successfully`

Запуск:

```bash
docker compose up --build
```

Сначала завершается обучение, затем поднимается API. Пример запроса:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"latitude":51.51412,"longitude":-0.17681,"accommodates":5,"bathrooms":1,"bedrooms":3,"beds":3,"minimum_nights":2,"neighbourhood_cleansed":"Westminster","property_type":"Entire rental unit","room_type":"Entire home/apt"}'
```

### feature/mlflow

- Обучение Pipeline из `train.py` подключено к MLflow в `03_mlflow.ipynb`
- В каждый запуск записаны гиперпараметр `alpha`, метрики test и сам Pipeline
- Выполнены два запуска с `alpha` 1.0 и 10.0
- Сравнение выведено через `mlflow.search_runs()`

Запуск: открыть `03_mlflow.ipynb` и выполнить ячейки сверху вниз. Отдельный сервер MLflow не нужен. Запуски пишутся в локальный `mlflow.db`, файл в git не коммитится

### feature/tests

- Добавлены `pytest` и каталог `tests/`
- Проверены чтение CSV и подготовка небольшой таблицы
- Проверены преобразования Pipeline и число предсказаний
- Проверены сохранение и загрузка Pipeline: прогнозы совпадают
- `POST /predict` проверен через FastAPI `TestClient`

Запуск:

```bash
pytest
```

### feature/ci

- Добавлен `.github/workflows/tests.yml`
- Workflow запускается на `push` и `pull_request`
- Ставятся Python 3.13 и зависимости, затем выполняется `pytest`
- Секреты S3, Docker и сервер MLflow для CI не используются

### feature/streamlit

- Локальное приложение записано в `app.py`
- Загружается CSV с колонкой `prediction`
- Показаны число объектов, статистики и две визуализации распределения
- Базовая и новая выборки сравниваются по распределению предсказаний
- Примеры файлов лежат в `samples/baseline.csv` и `samples/new.csv`

Запуск:

```bash
pip install -r requirements-app.txt
streamlit run app.py
```
