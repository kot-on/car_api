<<<<<<< HEAD
# Car Model Classification API
=======
# Car API
>>>>>>> 164754695bb02a6b7a1d2362d0b568d5df8ac63e

Классификация моделей автомобилей по фотографии: обученная нейросеть (PyTorch, ResNet18)
доступна по HTTP API, пользователь работает с ней через веб-приложение на Streamlit.

**Стек:** Python 3.11, PyTorch/torchvision, FastAPI, Streamlit, JWT.

```
[ Streamlit UI :8501 ] --HTTP--> [ FastAPI :8000 ] --in-process--> [ ResNet18 ]
```

Приложение **не содержит модель**: единственный способ получить предсказание —
запрос `POST /predict` к API. Модель загружается один раз при старте сервиса
(`app/main.py`, lifespan) и живёт в памяти процесса.

---

## Содержание

1. [Что умеет сервис](#1-что-умеет-сервис)
2. [Данные](#2-данные)
3. [Модель](#3-модель)
4. [Архитектура](#4-архитектура)
5. [Быстрый старт](#5-быстрый-старт)
6. [API](#6-api)
7. [Интерфейс](#7-интерфейс)
8. [Переменные окружения](#8-переменные-окружения)
9. [Тесты](#9-тесты)
10. [Структура проекта](#10-структура-проекта)
11. [Соответствие требованиям](#11-соответствие-требованиям)
12. [Ограничения и идеи развития](#12-ограничения-и-идеи-развития)

---

## 1. Что умеет сервис

* **6 классов** автомобилей: Audi R8, BMW M5, Ford Mustang, Mercedes-AMG GT, Porsche 911, Toyota Supra.
* `GET /info` — какие классы знает модель и какой вход она ожидает (без авторизации).
* `POST /predict` — предсказание по файлу изображения, отдаёт класс, уверенность и top-k.
* JWT-авторизация на `/predict`; настраиваемые лимиты размера файла и частоты запросов.
* Единый формат ошибок (400/401/413/422/429/500/503) без трассировок в ответе.
* Структурированные JSON-логи с `request_id`.
* Веб-интерфейс: вход, загрузка фото, top-k, состояния «загрузка / ошибка / пустой ввод».
* Swagger-документация: `http://127.0.0.1:8000/docs`.
* 26 автотестов на API, модель и форматы чекпоинтов.

---

## 2. Данные

**Источник:** [Car Model Images — Kaggle](https://www.kaggle.com/datasets/lightangle/car-model-image-classification)
(10 классов, 2084 изображения; изображения с Flickr под лицензиями CC BY, CC BY-SA, CC0, PDM).

В работе используется подмножество из **6 классов** — **1286 изображений**:

| Класс | Всего | train | val | test |
|---|---:|---:|---:|---:|
| Audi_R8 | 231 | 161 | 35 | 35 |
| BMW_M5 | 239 | 167 | 36 | 36 |
| Ford_Mustang | 238 | 166 | 36 | 36 |
| Mercedes_AMG_GT | 147 | 103 | 22 | 22 |
| Porsche_911 | 225 | 157 | 34 | 34 |
| Toyota_Supra | 206 | 144 | 31 | 31 |
| **Итого** | **1286** | **898** | **194** | **194** |

Разбиение стратифицированное (70/15/15), фиксированный seed — оно одинаково
в ноутбуке и в `tools/evaluate_model.py`, поэтому метрики воспроизводимы.

Структура каталога при обучении — как у `ImageFolder`:

```
train/
  Audi_R8/        *.jpg
  BMW_M5/         *.jpg
  Ford_Mustang/   *.jpg
  Mercedes_AMG_GT/*.jpg
  Porsche_911/    *.jpg
  Toyota_Supra/   *.jpg
```

Классы добавляются ещё в 4 (BMW M3, Audi RS5, Chevrolet Camaro, Nissan GT-R),
но в текущей версии модели они не используются — `class_names.json` должен строго
соответствовать порядку классов при обучении.

---

## 3. Модель

**Архитектура:** ResNet18 с весами ImageNet (`torchvision.models.resnet18`),
голова `Dropout(0.3) + Linear(512 → 6)`.

Обучение в два этапа:

1. **голова поверх замороженного backbone** (15 эпох) — transfer learning для маленького датасета;
2. **дообучение последнего блока `layer4` вместе с головой** (8 эпох, разные шаги обучения:
   backbone `3e-4`, голова `1e-3`, best-checkpoint по macro-F1 на валидации) —
   backbone адаптируется к нашим машинам.

**Предобработка** (одинаковая при обучении и в API, вынесена в `app/model.py:preprocess`):

```python
RGB → Resize((256, 256)) → ToTensor() → Normalize(
    mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
```

**Аугментации:** горизонтальное отражение, поворот ±20°, зум 0.85–1.15,
яркость/контраст/насыщенность. Обоснование каждой — в ноутбуке (раздел 3).

Ноутбук с созданием модели: [`notebooks/01_train_resnet18.ipynb`](notebooks/01_train_resnet18.ipynb).

**Метрики** (считает `tools/evaluate_model.py --size 256`, те же 194 изображения val/test):

| Модель | Выборка | Accuracy | Macro-F1 | Weighted-F1 | Инференс |
|---|---|---:|---:|---:|---:|
| v1 — только голова | val | 0.619 | 0.606 | 0.610 | ~31 мс |
| v1 — только голова | test | 0.582 | 0.568 | 0.568 | ~28 мс |
| **v2 — голова + layer4** | **val** | **0.778** | **0.782** | **0.778** | ~31 мс |
| **v2 — голова + layer4** | **test** | **0.737** | **0.737** | **0.734** | ~31 мс |

Дообучение последнего блока подняло accuracy на тесте с 0.58 до 0.74.
Основные оставшиеся ошибки — Toyota Supra ↔ Ford Mustang и Porsche 911 ↔ Audi R8;
Mercedes-AMG GT — самый маленький класс (147 изображений).

**Артефакты:**

* `resnet18-finetuned-v2.pt` — `state_dict` (44 МБ), `MODEL_VERSION = resnet18-finetuned-v2`;
* `class_names.json` — список классов в порядке обучения.

Чекпоинт лежит в корне проекта; путь к нему задаётся переменной `MODEL_PATH`.

---

## 4. Архитектура

```
┌──────────────────────┐        HTTP (JSON + multipart)
│  ui/app.py           │  ─────────────────────────────────┐
│  Streamlit :8501     │   GET /info, POST /auth/token,    │
│  (нет модели)        │   POST /predict                   │
└──────────────────────┘                                   ▼
                                        ┌────────────────────────────────────┐
                                        │  app/main.py — FastAPI :8000        │
                                        │  ├─ app/model.py  (загрузка,       │
                                        │  │   preprocess, predict_top_k)     │
                                        │  ├─ app/auth.py   (JWT)             │
                                        │  ├─ app/errors.py (единый формат)   │
                                        │  ├─ app/ratelimit.py (лимиты)       │
                                        │  └─ app/logging_setup.py (JSON-логи)│
                                        └────────────────────────────────────┘
                                                          │
                                        resnet18-finetuned-v2.pt (MODEL_PATH)
```

* Модель загружается **один раз** в lifespan приложения; на запросе — только инференс.
* UI общается с моделью **только через API** (модуль `requests`), не импортирует `app.*`.
* Ошибки API всегда в формате `{"error": {"code": ..., "message": ...}}`.

---

## 5. Быстрый старт

### 5.1. Установка

```powershell
<<<<<<< HEAD
cd car_api
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt -r requirements-ui.txt
=======
$env:API_USER = "длинная_случайная_строка"
$env:API_PASSWORD = "мой_пароль"
python -m app.main
>>>>>>> 164754695bb02a6b7a1d2362d0b568d5df8ac63e
```

> **Активировать venv не нужно.** Если PowerShell блокирует `Activate.ps1`
> («заблокировано политиками ограниченного использования программ»), это не помеха:
> все команды ниже вызывают Python venv напрямую — `.venv\Scripts\python.exe -m ...`.
> Активация нужна только для сокращённых команд вида `streamlit run ...`.

### 5.2. Настройки

В проекте уже есть локальный `.env` (в git не попадает). Если его нет:

```powershell
Copy-Item .env.example .env        # Linux/macOS: cp .env.example .env
```

В `.env` задаются `JWT_SECRET` (длинная случайная строка) и `API_PASSWORD`.
Файл читают **и API** (`app/config.py`), **и интерфейс** (`ui/app.py`), поэтому логин
и пароль автоматически подставляются в форму входа. Переменные окружения имеют
приоритет над `.env`.

> `MODEL_PATH` по умолчанию — `resnet18-finetuned-v2.pt` в корне проекта,
> `CLASS_NAMES_PATH` — `class_names.json` рядом с чекпоинтом.

### 5.3. Запуск API

```powershell
.venv\Scripts\python.exe -m app.main
# или: .venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

* Swagger: <http://127.0.0.1:8000/docs>
* Проверка: <http://127.0.0.1:8000/health>

### 5.4. Запуск интерфейса

```powershell
# в отдельном терминале, из корня проекта
.venv\Scripts\python.exe -m streamlit run ui/app.py
```

Браузер откроется сам; если нет — <http://127.0.0.1:8501>. Адрес API задаётся `API_URL`
(по умолчанию `http://127.0.0.1:8000`), логин/пароль — `API_USER` / `API_PASSWORD`
(в интерфейсе можно ввести другие — они проверяются API).

### 5.5. Если что-то не запускается

| Симптом | Причина и решение |
|---|---|
| `Activate.ps1` — «выполнение заблокировано политиками ограниченного использования программ» | Активация не нужна: вызывайте `.venv\Scripts\python.exe -m ...` (см. 5.1). `Set-ExecutionPolicy` на такие блокировки не действует |
| `[WinError 5] Отказано в доступе: 'C:\Users\<имя>\.streamlit'` | Streamlit при первом запуске создаёт `%USERPROFILE%\.streamlit` и пишет туда `credentials.toml`. Если Windows это запрещает — создайте папку один раз вручную: `New-Item -ItemType Directory -Force "$env:USERPROFILE\.streamlit"`, после чего запустите снова |
| `ModuleNotFoundError` при запуске | Команда выполняется системным Python, а не venv: используйте `.venv\Scripts\python.exe` |
| API отвечает 503 «модель не загружена» | Запуск не из корня проекта или неверный `MODEL_PATH` — смотрите JSON-лог API |

---

## 6. API

### 6.1. Авторизация

`POST /auth/token` (form-data `username`, `password`) → JWT на 30 минут.
Далее заголовок `Authorization: Bearer <token>`.

```bash
curl -X POST http://127.0.0.1:8000/auth/token \
  -d "username=student&password=changeme"
```

```json
{"access_token": "eyJhbGciOiJIUzI1NiIs...", "token_type": "bearer", "expires_in": 1800}
```

### 6.2. `GET /info`

Без авторизации. Классы (целевая переменная) и ожидаемый вход модели.

```bash
curl http://127.0.0.1:8000/info
```

```json
{
  "task": "image-classification",
  "target": "class",
  "classes": ["Audi_R8", "BMW_M5", "Ford_Mustang", "Mercedes_AMG_GT", "Porsche_911", "Toyota_Supra"],
  "num_classes": 6,
  "input": {
    "type": "image",
    "width": 256,
    "height": 256,
    "channels": 3,
    "formats": ["jpeg", "png", "webp", "bmp"],
    "max_size_mb": 5
  },
  "model": {"name": "resnet18", "version": "resnet18-finetuned-v2"},
  "top_k_default": 3
}
```

### 6.3. `POST /predict`

Принимает `multipart/form-data`: файл `file` и необязательный `top_k` (1..6).
Нужен JWT.

```bash
curl -X POST "http://127.0.0.1:8000/predict?top_k=3" \
  -H "Authorization: Bearer $TOKEN" \
  -F "file=@examples/porsche_911.jpg"
```

```powershell
$token = (curl.exe -s -X POST http://127.0.0.1:8000/auth/token `
  -d "username=student&password=changeme" | ConvertFrom-Json).access_token
curl.exe -s -X POST "http://127.0.0.1:8000/predict?top_k=3" `
  -H "Authorization: Bearer $token" -F "file=@examples/porsche_911.jpg"
```

Ответ (реальный вывод для `examples/porsche_911.jpg`):

```json
{
  "predicted_label": "Porsche_911",
  "confidence": 0.961,
  "top_k": [
    {"label": "Porsche_911", "probability": 0.961},
    {"label": "Toyota_Supra", "probability": 0.0218},
    {"label": "Mercedes_AMG_GT", "probability": 0.0106}
  ],
  "model_version": "resnet18-finetuned-v2",
  "elapsed_ms": 45.6
}
```

### 6.4. Ошибки

Формат одинаковый для всех ошибок:

```json
{"error": {"code": 422, "message": "top_k должен быть от 1 до 6"}}
```

| Код | Когда |
|---|---|
| 400 | пустой файл или файл не является изображением |
| 401 | нет/неверный/просроченный токен; неверный логин или пароль |
| 413 | файл больше `MAX_UPLOAD_MB` |
| 422 | неверные параметры (`top_k` вне 1..6, нет поля `file`) |
| 429 | превышен лимит запросов, есть заголовок `Retry-After` |
| 500 | внутренняя ошибка (сообщение общее, без трассировки) |
| 503 | модель не загружена |

### 6.5. Документация

Swagger UI: <http://127.0.0.1:8000/docs>, OpenAPI JSON: <http://127.0.0.1:8000/openapi.json>.

---

## 7. Интерфейс

Streamlit-приложение (`ui/app.py`):

* вход по логину и паролю (JWT), токен хранится в `st.session_state`;
* статус API и модели в боковой панели;
* список классов и версия модели из `GET /info`;
* загрузка изображения с превью (drag & drop), выбор `top_k`;
* **состояния**: пустой ввод (подсказка + неактивная кнопка), загрузка (`spinner`),
  ошибка (сообщение из API по коду), успех (класс, уверенность, полосы top-k, время ответа);
* при 401 токен сбрасывается и предлагается войти заново;
* при смене файла старый результат скрывается.

Пример запуска:

```powershell
$env:API_URL = "http://127.0.0.1:8000"
.venv\Scripts\python.exe -m streamlit run ui/app.py
```

---

## 8. Переменные окружения

### API

| Переменная | По умолчанию | Назначение |
|---|---|---|
| `MODEL_PATH` | `resnet18-finetuned-v2.pt` | путь к чекпоинту |
| `CLASS_NAMES_PATH` | `class_names.json` рядом с моделью | список классов |
| `HOST` / `PORT` | `127.0.0.1` / `8000` | адрес и порт |
| `LOG_LEVEL` | `INFO` | уровень логов |
| `MAX_UPLOAD_MB` | `5` | максимальный размер файла |
| `RATE_LIMIT_PER_MIN` | `30` | запросов в минуту на пользователя (0 — выключить) |
| `TOP_K_DEFAULT` | `3` | значение `top_k` по умолчанию |
| `API_USER` / `API_PASSWORD` | `student` / `changeme` | логин и пароль для токена |
| `JWT_SECRET` | случайный при старте | секрет подписи JWT |
| `JWT_EXPIRE_MIN` | `30` | срок жизни токена, минуты |

### UI

| Переменная | По умолчанию | Назначение |
|---|---|---|
| `API_URL` | `http://127.0.0.1:8000` | адрес API |
| `API_USER` / `API_PASSWORD` | `student` / `changeme` | значения по умолчанию в форме входа |
| `API_TIMEOUT` | `30` | таймаут запроса, секунды |

---

## 9. Тесты

```powershell
.venv\Scripts\python.exe -m pytest -q
```

<<<<<<< HEAD
26 тестов: открытые эндпоинты, JWT (нет токена, битый, просроченный), `/info`,
`/predict` (успех, top-k, пустой/битый/слишком большой файл, отсутствие файла),
единый формат ошибок, 429, 503, 500 без трассировки, загрузка чекпоинтов разных форматов.
Тесты создают маленький чекпоинт со случайными весами — настоящая модель не нужна.

---

## 10. Структура проекта

```
car_api/
├── app/                    # API-сервис
│   ├── main.py             # FastAPI: /info, /predict, /auth/token, ...
│   ├── model.py            # загрузка чекпоинта, preprocess, predict_top_k
│   ├── auth.py             # JWT
│   ├── config.py           # настройки из переменных окружения
│   ├── errors.py           # единый формат ошибок
│   ├── logging_setup.py    # JSON-логи
│   └── ratelimit.py        # лимиты запросов
├── ui/
│   └── app.py              # Streamlit-интерфейс
├── notebooks/
│   ├── 01_train_resnet18.ipynb  # создание и обучение модели
│   └── requirements.txt    # зависимости ноутбука
├── tools/
│   └── evaluate_model.py   # метрики на val/test, confusion matrix
├── tests/                  # pytest
├── examples/
│   └── porsche_911.jpg     # пример изображения для демонстрации
├── class_names.json        # классы в порядке обучения
├── resnet18-finetuned-v2.pt
├── requirements.txt        # API
├── requirements-ui.txt     # UI
├── .streamlit/config.toml  # тема и настройки Streamlit
├── pytest.ini
└── .env.example
```

---

## 11. Соответствие требованиям

| Требование | Где реализовано |
|---|---|
| Источник данных, число объектов по классам | README, раздел 2 |
| Нейросеть (PyTorch), transfer learning | `notebooks/01_train_resnet18.ipynb`, `app/model.py` |
| ipynb с созданием модели | `notebooks/01_train_resnet18.ipynb` |
| `GET /info` и `POST /predict` | `app/main.py` |
| Модель загружается один раз при старте | `lifespan` в `app/main.py` |
| Предобработка как при обучении, отдельной функцией | `app/model.py:preprocess` |
| Коды 400/401/413/422/429/500/503, единый формат | `app/errors.py`, `app/main.py`, `README` 6.4 |
| Авторизация на `/predict` | JWT, `app/auth.py` |
| Конфигурация через переменные окружения | `app/config.py`, `.env.example` |
| Документация API (`/docs`, curl-примеры) | `README` 6, Swagger |
| Приложение общается с моделью только через API | `ui/app.py` (только `requests`) |
| Ввод, результат с уверенностью/top-k, состояния загрузки/ошибки/пустого ввода | `ui/app.py`, README 7 |

---

## 12. Ограничения и идеи развития

* Модель всё ещё путает визуально близкие пары (Toyota Supra ↔ Ford Mustang,
  Porsche 911 ↔ Audi R8). Дальше: TTA (усреднение по отражениям), дообучение `layer3`,
  больше данных для Mercedes-AMG GT, либо более сильный backbone (EfficientNet-B0, ConvNeXt-T).
* Инференс на CPU (~31 мс/изображение) без батчинга; при нагрузке имеет смысл
  вынести модель в отдельный воркер или использовать ONNX Runtime.
* Лимиты запросов хранятся в памяти процесса — для нескольких реплик нужен Redis.
* Добавить метрики Prometheus и CI (GitHub Actions) с прогоном тестов и линтера.
=======
>>>>>>> 164754695bb02a6b7a1d2362d0b568d5df8ac63e
