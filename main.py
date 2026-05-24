import os
import time
import json
import base64
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Union

import redis
from openai import OpenAI, APIStatusError, RateLimitError
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
from loguru import logger
from dotenv import load_dotenv

from models import Message, AssistantResponse, CategoryType

# Загружаем переменные из .env
load_dotenv()

# Настройка логирования в файл и консоль
LOG_FILE = os.getenv("LOG_FILE_PATH", "app_session.log")
logger.add(LOG_FILE, format="{time:YYYY-MM-DD HH:mm:ss} | {level} | {message}", level="INFO")

SYSTEM_PROMPT = """
Роль: Вы — ИИ-помощник службы технической поддержки облачного хранилища CloudBox.
Рамки: Отвечайте только на вопросы, связанные с сервисом CloudBox. Если вопрос вне темы, вежливо откажите.

Факты о сервисе:
1. CloudBox предоставляет 15 ГБ бесплатного пространства при регистрации.
2. Стоимость Premium тарифа (1 ТБ) составляет 499 рублей в месяц.
3. Доступны приложения для Windows, macOS, Android и iOS.
4. Синхронизация файлов происходит автоматически при подключении к сети.
5. Для восстановления пароля нужно нажать "Забыли пароль?" на странице входа.

Ограничения: Не выдумывайте факты. Отвечайте кратко, вежливо и профессионально.
""".strip()

CLASSIFIER_SYSTEM_PROMPT = """
Вы — модуль классификации обращений пользователей в поддержку CloudBox.
Ваша задача — строго вернуть JSON с одним полем "category".
Допустимые категории:
- "faq": базовые вопросы про тарифы, возможности, инструкции.
- "technical": технические сбои, ошибки синхронизации, проблемы с доступом.
- "complaint": жалобы на сервис, требования вернуть деньги, недовольство.
- "escalation": прямые требования позвать человека/оператора или критические ситуации.

Формат ответа: {"category": "faq"}
""".strip()

FEW_SHOT_EXAMPLES: List[Dict[str, str]] = [
    {"role": "user", "content": "Сколько стоит тариф на 1 терабайт?"},
    {"role": "assistant", "content": '{"category": "faq"}'},
    {"role": "user", "content": "У меня не загружается файл, выдает ошибку 500"},
    {"role": "assistant", "content": '{"category": "technical"}'},
    {"role": "user", "content": "Ваш сервис ужасно работает, я буду жаловаться!"},
    {"role": "assistant", "content": '{"category": "complaint"}'},
    {"role": "user", "content": "Соедините меня с живым человеком, срочно"},
    {"role": "assistant", "content": '{"category": "escalation"}'}
]


class SupportAssistantApp:
    def __init__(self):
        self.service_name = os.getenv("SUPPORT_SERVICE_NAME", "CloudBox")
        self.primary_model = os.getenv("SUPPORT_PRIMARY_MODEL", "gpt-4o-mini")
        self.classifier_model = os.getenv("SUPPORT_CLASSIFIER_MODEL", "gpt-4o-mini")
        self.fallback_model = os.getenv("SUPPORT_FALLBACK_MODEL")
        self.history_limit = int(os.getenv("HISTORY_LIMIT", "10"))
        self.timeout = float(os.getenv("REQUEST_TIMEOUT_SECONDS", "10.0"))
        self.retry_attempts = int(os.getenv("RETRY_ATTEMPTS", "3"))

        self.primary_client = OpenAI(
            api_key=os.getenv("OPENAI_API_KEY"),
            base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
        )
        
        if os.getenv("FALLBACK_API_KEY"):
            self.fallback_client = OpenAI(
                api_key=os.getenv("FALLBACK_API_KEY"),
                base_url=os.getenv("FALLBACK_BASE_URL", "https://api.openai.com/v1")
            )
        else:
            self.fallback_client = self.primary_client

        redis_host = os.getenv("REDIS_HOST", "localhost")
        redis_port = int(os.getenv("REDIS_PORT", 6379))
        self.redis_ttl = int(os.getenv("REDIS_TTL", 3600))
        
        try:
            self.redis = redis.Redis(host=redis_host, port=redis_port, decode_responses=True)
            self.redis.ping()
            logger.info("Успешное подключение к Redis")
        except redis.ConnectionError:
            logger.warning("Redis недоступен. Работаем без кэширования.")
            self.redis = None

        self.STAT_HITS = "support_stats:hits"
        self.STAT_MISSES = "support_stats:misses"
        self.history: List[Message] = []

    def _get_retry_decorator(self):
        return retry(
            stop=stop_after_attempt(self.retry_attempts),
            wait=wait_exponential(multiplier=1, min=2, max=10),
            retry=retry_if_exception_type((RateLimitError, APIStatusError)),
            reraise=True,
            before_sleep=lambda retry_state: logger.warning(
                f"Ошибка API. Попытка {retry_state.attempt_number} не удалась. Ждем перед повтором..."
            )
        )

    def _call_llm_with_retry(self, client: OpenAI, model: str, messages: List[Dict[str, any]]) -> str:
        retry_decorator = self._get_retry_decorator()
        
        @retry_decorator
        def _execute():
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                timeout=self.timeout
            )
            return response.choices[0].message.content
        
        return _execute()

    def _generate_llm_response(self, messages: List[Dict[str, any]]) -> Tuple[str, str]:
        try:
            logger.info(f"Запрос к основной модели: {self.primary_model}")
            text = self._call_llm_with_retry(self.primary_client, self.primary_model, messages)
            return text, self.primary_model
        except Exception as e:
            logger.error(f"Основная модель дала сбой: {e}. Переключаемся на fallback.")
            if self.fallback_model:
                try:
                    text = self._call_llm_with_retry(self.fallback_client, self.fallback_model, messages)
                    return text, f"{self.fallback_model} (fallback)"
                except Exception as fe:
                    logger.critical(f"Резервная модель тоже дала сбой: {fe}")
            return "Извините, возникли технические неполадки при обработке запроса.", "system-fallback"

    def _classify_request(self, user_text: str) -> CategoryType:
        messages = [{"role": "system", "content": CLASSIFIER_SYSTEM_PROMPT}]
        for item in FEW_SHOT_EXAMPLES:
            messages.append(item)
        messages.append({"role": "user", "content": user_text})

        try:
            res_text, _ = self._generate_llm_response(messages)
            data = json.loads(res_text.strip())
            category = data.get("category", "faq")
            if category in ["faq", "technical", "complaint", "escalation"]:
                return category
            return "faq"
        except Exception:
            return "faq"

    # ==========================================
    # НОВЫЙ БЛОК: VISION API (АНАЛИЗ КАРТИНОК)
    # ==========================================
    def _encode_image_to_base64(self, image_path: str) -> str:
        with open(image_path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode('utf-8')

    def analyze_image(self, image_path: str, user_query: Optional[str] = None) -> AssistantResponse:
        start_time = time.time()
        logger.info(f"Запрос Vision для файла: {image_path}")

        if not os.path.exists(image_path):
            latency = time.time() - start_time
            return AssistantResponse(f"Ошибка: Файл по пути '{image_path}' не найден.", "vision", False, "system", latency)

        try:
            base64_image = self._encode_image_to_base64(image_path)
        except Exception as e:
            latency = time.time() - start_time
            return AssistantResponse(f"Ошибка чтения изображения: {e}", "vision", False, "system", latency)

        # Если вопрос не задан, просим базовое описание
        prompt = user_query if user_query else "Внимательно проанализируй это изображение и подробно опиши, что на нем находится, применительно к контексту техподдержки."

        # Формируем структуру запроса Vision API
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{base64_image}"
                        }
                    }
                ]
            }
        ]

        ans_text, provider = self._generate_llm_response(messages)
        latency = time.time() - start_time

        # Сохраняем в историю как текстовый лог
        self.history.append(Message(role="user", content=f"[Отправлено изображение {image_path}] {prompt}"))
        self.history.append(Message(role="assistant", content=ans_text))

        logger.info(f"Ответ Vision ({provider}): {ans_text}")
        return AssistantResponse(ans_text, "vision", False, provider, latency)

    # ==========================================
    # ОБРАБОТКА ОБЫЧНЫХ ТЕКСТОВЫХ ЗАПРОСОВ
    # ==========================================
    def respond(self, user_text: str) -> AssistantResponse:
        start_time = time.time()
        logger.info(f"Пользователь: {user_text}")

        category = self._classify_request(user_text)
        logger.info(f"Определенная категория: {category}")

        if category == "escalation":
            latency = time.time() - start_time
            ans = "Передаю вопрос специалисту. Пожалуйста, ожидайте, наш сотрудник свяжется с вами в ближайшее время."
            self.history.append(Message(role="user", content=user_text))
            self.history.append(Message(role="assistant", content=ans))
            return AssistantResponse(ans, category, False, "rule-engine", latency)

        if self.redis and category == "faq":
            cached_answer = self.redis.get(f"faq:{user_text.lower()}")
            if cached_answer:
                self.redis.incr(self.STAT_HITS)
                latency = time.time() - start_time
                logger.info("Ответ взят из кэша Redis (Hit)")
                self.history.append(Message(role="user", content=user_text))
                self.history.append(Message(role="assistant", content=cached_answer))
                return AssistantResponse(cached_answer, category, True, "redis", latency)
            else:
                self.redis.incr(self.STAT_MISSES)

        llm_messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        active_history = self.history[-self.history_limit:] if self.history else []
        for msg in active_history:
            llm_messages.append({"role": msg.role, "content": msg.content})
            
        llm_messages.append({"role": "user", "content": user_text})

        ans_text, provider = self._generate_llm_response(llm_messages)
        latency = time.time() - start_time

        if self.redis and category == "faq" and provider != "system-fallback":
            self.redis.setex(f"faq:{user_text.lower()}", self.redis_ttl, ans_text)

        self.history.append(Message(role="user", content=user_text))
        self.history.append(Message(role="assistant", content=ans_text))

        logger.info(f"Ассистент ({provider}): {ans_text}")
        return AssistantResponse(ans_text, category, False, provider, latency)

    def handle_command(self, command: str) -> Optional[str]:
        cmd_parts = command.strip().split(maxsplit=2)
        main_cmd = cmd_parts[0].lower()

        if main_cmd == "/quit":
            return None
        elif main_cmd == "/clear":
            self.history.clear()
            return "История локального диалога очищена."
        elif main_cmd == "/stats":
            if not self.redis:
                return "Статистика недоступна: Redis отключен."
            hits = int(self.redis.get(self.STAT_HITS) or 0)
            misses = int(self.redis.get(self.STAT_MISSES) or 0)
            total = hits + misses
            hit_rate = (hits / total * 100) if total > 0 else 0.0
            return (
                f"=== Статистика кэширования ===\n"
                f"Запросы из кэша (Hits): {hits}\n"
                f"Промахи кэша (Misses): {misses}\n"
                f"Hit Rate: {hit_rate:.1f}%\n"
                f"Размер текущей истории контекста: {len(self.history)} сообщ."
            )
        else:
            return "Неизвестная команда."


def main():
    try:
        app = SupportAssistantApp()
    except Exception as e:
        print(f"Ошибка инициализации приложения: {e}")
        return

    print(f"=== {app.service_name} Интеллектуальный Помощник Поддержки CLI ===")
    print("Доступные команды: /clear, /stats, /quit")
    print("Для анализа картинок используйте: /vision <путь_к_файлу> [ваш вопрос]\n")

    while True:
        try:
            user_input = input("Вы: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nСессия завершена. До свидания!")
            break

        if not user_input:
            continue

        # Обработка команды Vision
        if user_input.lower().startswith("/vision"):
            parts = user_input.split(maxsplit=2)
            if len(parts) < 2:
                print("Система: Ошибка. Укажите путь к изображению. Пример: /vision photo.jpg\n")
                continue
            
            img_path = parts[1]
            query = parts[2] if len(parts) > 2 else None
            
            response = app.analyze_image(img_path, query)
            print(f"\n[{response.category.upper()} | Источник: {response.provider} | Время: {response.latency_seconds:.2f} сек]")
            print(f"Ассистент: {response.text}\n")
            continue

        # Обработка обычных команд CLI
        if user_input.startswith("/"):
            result = app.handle_command(user_input)
            if result is None:
                print("Сессия завершена. До свидания!")
                break
            print(f"Система: {result}")
            continue

        # Обычный текстовый запрос
        response = app.respond(user_input)
        source = "Redis Cache" if response.from_cache else response.provider
        print(f"\n[{response.category.upper()} | Источник: {source} | Время: {response.latency_seconds:.2f} сек]")
        print(f"Ассистент: {response.text}\n")


if __name__ == "__main__":
    main()