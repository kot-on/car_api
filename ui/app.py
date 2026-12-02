"""Streamlit-приложение: загружает фото и показывает предсказание модели.

Приложение НЕ загружает модель и не импортирует код API: единственный способ
получить предсказание — HTTP-запросы к сервису (см. API_URL).

Запуск:  .venv\\Scripts\\python.exe -m streamlit run ui/app.py
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import requests
import streamlit as st

# общий с API файл .env: логин и пароль по умолчанию совпадают с настройками сервиса
try:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parent.parent / ".env", override=False)
except ModuleNotFoundError:  # python-dotenv не установлен — работаем только на env
    pass

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")
DEFAULT_USER = os.getenv("API_USER", "student")
DEFAULT_PASSWORD = os.getenv("API_PASSWORD", "changeme")
REQUEST_TIMEOUT = float(os.getenv("API_TIMEOUT", "30"))

# Красивые подписи классов: папки датасета -> человекочитаемый вид
PRETTY_NAMES = {
    "Audi_R8": "Audi R8",
    "BMW_M5": "BMW M5",
    "Ford_Mustang": "Ford Mustang",
    "Mercedes_AMG_GT": "Mercedes-AMG GT",
    "Porsche_911": "Porsche 911",
    "Toyota_Supra": "Toyota Supra",
}


def pretty(label: str) -> str:
    return PRETTY_NAMES.get(label, label.replace("_", " "))


class ApiError(Exception):
    """Ошибка API с кодом и сообщением в едином формате."""

    def __init__(self, code: int | None, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


def _raise_for_api_error(resp: requests.Response) -> None:
    """Разбирает {"error": {"code": ..., "message": ...}} и кидает ApiError."""
    try:
        body = resp.json()
    except ValueError:
        body = None
    if isinstance(body, dict) and "error" in body:
        err = body["error"]
        raise ApiError(err.get("code", resp.status_code), err.get("message", "ошибка API"))
    raise ApiError(resp.status_code, f"ошибка API (HTTP {resp.status_code})")


def _request(method: str, path: str, **kwargs: Any) -> dict:
    url = f"{API_URL}{path}"
    try:
        resp = requests.request(method, url, timeout=REQUEST_TIMEOUT, **kwargs)
    except requests.ConnectionError as exc:
        raise ApiError(None, f"не удалось подключиться к API по адресу {API_URL}. "
                             f"Сервис запущен?") from exc
    except requests.Timeout as exc:
        raise ApiError(None, "API не ответил за отведённое время") from exc
    if not resp.ok:
        _raise_for_api_error(resp)
    return resp.json()


@st.cache_data(ttl=30, show_spinner=False)
def fetch_info() -> dict:
    """GET /info: классы и ожидаемый вход модели (без авторизации)."""
    return _request("GET", "/info")


@st.cache_data(ttl=10, show_spinner=False)
def fetch_health() -> dict:
    return _request("GET", "/health")


def login(username: str, password: str) -> str:
    """POST /auth/token -> JWT."""
    data = _request("POST", "/auth/token", data={"username": username, "password": password})
    return data["access_token"]


def predict(token: str, file_name: str, file_bytes: bytes, top_k: int) -> dict:
    """POST /predict с файлом изображения."""
    return _request(
        "POST",
        "/predict",
        params={"top_k": top_k},
        headers={"Authorization": f"Bearer {token}"},
        files={"file": (file_name, file_bytes, "application/octet-stream")},
    )


def ensure_token(username: str, password: str) -> str:
    """Берёт токен из сессии или логинится заново."""
    token = st.session_state.get("token")
    if token:
        return token
    token = login(username, password)
    st.session_state["token"] = token
    return token


def reset_token() -> None:
    st.session_state.pop("token", None)


# ---------------------------------------------------------------- страница
st.set_page_config(
    page_title="Классификация моделей авто",
    page_icon="🚗",
    layout="wide",
)

st.title("🚗 Классификация моделей автомобилей")
st.caption(
    "Загрузите фотографию машины — нейросеть (ResNet18, transfer learning) "
    "определит модель и покажет уверенность. Приложение общается с моделью "
    "только через HTTP API."
)

# ---- боковая панель: подключение и вход ----
with st.sidebar:
    st.header("Подключение")

    # статус сервиса
    try:
        health = fetch_health()
        if health.get("model_loaded"):
            st.success("API доступен, модель загружена")
        else:
            st.warning("API доступен, но модель ещё не загружена")
    except ApiError as exc:
        st.error(f"API недоступен: {exc.message}")

    st.caption(f"API: `{API_URL}`")

    with st.form("login_form"):
        st.subheader("Вход")
        username = st.text_input("Логин", value=DEFAULT_USER)
        password = st.text_input("Пароль", value=DEFAULT_PASSWORD, type="password")
        submitted = st.form_submit_button("Войти", use_container_width=True)
        if submitted:
            reset_token()
            try:
                ensure_token(username, password)
                st.success("Токен получен")
            except ApiError as exc:
                st.error(exc.message)

    if st.session_state.get("token"):
        st.caption("🔑 Токен активен")
        if st.button("Выйти", use_container_width=True):
            reset_token()
            st.rerun()

    st.divider()

    # информация о модели
    default_top_k = 3
    max_top_k = 6
    try:
        info = fetch_info()
        classes = info.get("classes", [])
        max_top_k = max(1, len(classes))
        default_top_k = min(info.get("top_k_default", 3), max_top_k)
        st.subheader("Модель")
        st.write(f"**{info['model']['name']}** · версия `{info['model']['version']}`")
        st.write(f"Вход: {info['input']['width']}×{info['input']['height']}, "
                 f"до {info['input']['max_size_mb']} МБ")
        with st.expander(f"Классы ({len(classes)})"):
            for label in classes:
                st.write(f"• {pretty(label)}")
    except ApiError as exc:
        st.info(f"Информация о модели недоступна: {exc.message}")

    top_k = st.slider(
        "Сколько вариантов показать (top-k)",
        min_value=1,
        max_value=max_top_k,
        value=default_top_k,
        help="Top-k — самые вероятные классы по мнению модели",
    )

# ---- основная область ----
left, right = st.columns([1, 1], gap="large")

with left:
    st.subheader("1. Фото автомобиля")
    uploaded = st.file_uploader(
        "Перетащите изображение или выберите файл",
        type=["jpg", "jpeg", "png", "webp", "bmp"],
        help="Поддерживаются jpeg, png, webp, bmp",
    )
    if uploaded is not None:
        st.image(uploaded, caption=uploaded.name, use_container_width=True)

with right:
    st.subheader("2. Результат")
    current_file = uploaded.name if uploaded is not None else None
    if st.session_state.get("shown_for") != current_file:
        # при смене файла старый результат больше не показываем
        st.session_state["shown_for"] = current_file
        st.session_state.pop("result", None)

    run = st.button(
        "Определить модель",
        type="primary",
        use_container_width=True,
        disabled=uploaded is None,
    )

    if uploaded is None:
        st.info("Загрузите фото — кнопка станет активной.")
    elif run:
        # пустой ввод на всякий случай
        data = uploaded.getvalue()
        if not data:
            st.error("Файл пустой. Выберите другое изображение.")
        else:
            with st.spinner("Отправляем фото в модель…"):
                try:
                    token = ensure_token(username, password)
                    result = predict(token, uploaded.name, data, top_k)
                    st.session_state["result"] = result
                    st.session_state["result_name"] = uploaded.name
                except ApiError as exc:
                    st.session_state.pop("result", None)
                    if exc.code == 401:
                        reset_token()
                        st.error("Требуется вход: неверный или просроченный токен. "
                                 "Войдите заново в боковой панели.")
                    elif exc.code in (400, 413, 422):
                        st.error(f"Не получилось обработать файл: {exc.message}")
                    elif exc.code == 503:
                        st.error("Модель ещё не готова (503). Попробуйте позже.")
                    else:
                        st.error(f"Ошибка API: {exc.message}")

    result = st.session_state.get("result")
    if result:
        st.success(f"Это **{pretty(result['predicted_label'])}**")
        col_a, col_b = st.columns(2)
        col_a.metric("Уверенность", f"{result['confidence']:.1%}")
        col_b.metric("Время ответа", f"{result['elapsed_ms']:.0f} мс")

        st.write("**Варианты модели:**")
        for item in result["top_k"]:
            st.progress(
                max(0.0, min(1.0, float(item["probability"]))),
                text=f"{pretty(item['label'])} — {item['probability']:.1%}",
            )
        st.caption(
            f"Модель: `{result['model_version']}` · "
            f"файл: {st.session_state.get('result_name', '—')}"
        )

st.divider()
st.caption(
    "Данные: Car Model Images (Kaggle, 6 классов). "
    "API: FastAPI + PyTorch. UI: Streamlit."
)
