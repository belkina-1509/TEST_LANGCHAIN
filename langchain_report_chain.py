"""
Цепочка запросов LangChain для подготовки аналитического отчёта.
Запуск: python langchain_report_chain.py <имя_файла_без_расширения>
Пример: python langchain_report_chain.py sales_q1_2025
"""
import argparse
import asyncio
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Добавляем корень проекта в путь для импорта config и api_client
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from config import TEMPERATURE, LOG_LEVEL
from api_client import generate_response as genapi_generate

# LangChain
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.prompts import ChatPromptTemplate

# --- Логирование ---
LOG_FORMAT = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
logging.basicConfig(level=getattr(logging, LOG_LEVEL.upper(), logging.INFO), format=LOG_FORMAT)
logger = logging.getLogger("langchain_report_chain")

LANGCHAIN_DIR = SCRIPT_DIR / "langchain"

# Лимиты токенов для цепочки (не зависят от config — у бота может быть свой MAX_TOKENS).
# Gen API не принимает max_tokens > 4096.
CHAIN_SHORT_MAX_TOKENS = 2000   # шаги 1–2: анализ задачи, подбор инструментов
REPORT_MAX_TOKENS = 4096        # шаги 3–4: генерация и ревью отчёта (макс. по API)


def _messages_to_genapi(messages: List[BaseMessage]) -> List[Dict[str, str]]:
    """Преобразование сообщений LangChain в формат GenAPI."""
    result = []
    for msg in messages:
        if isinstance(msg, HumanMessage):
            result.append({"role": "user", "content": msg.content})
        elif isinstance(msg, AIMessage):
            result.append({"role": "assistant", "content": msg.content})
        elif isinstance(msg, SystemMessage):
            result.append({"role": "system", "content": msg.content})
        else:
            result.append({"role": "user", "content": str(msg.content)})
    return result


def _call_genapi_sync(messages: List[BaseMessage], temperature: float = TEMPERATURE, max_tokens: int = CHAIN_SHORT_MAX_TOKENS) -> str:
    """Синхронный вызов GenAPI (обёртка над асинхронным api_client)."""
    genapi_messages = _messages_to_genapi(messages)
    result = asyncio.run(genapi_generate(genapi_messages, temperature=temperature, max_tokens=max_tokens))
    if result.get("error"):
        raise RuntimeError(result.get("response", result["error"]))
    return result.get("response", "")


class GenAPIChatModel(BaseChatModel):
    """Кастомная модель LangChain для GenAPI."""

    temperature: float = TEMPERATURE
    max_tokens: int = CHAIN_SHORT_MAX_TOKENS

    @property
    def _llm_type(self) -> str:
        return "genapi"

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[Any] = None,
        **kwargs: Any,
    ) -> ChatResult:
        response_text = _call_genapi_sync(messages, temperature=self.temperature, max_tokens=self.max_tokens)
        message = AIMessage(content=response_text)
        return ChatResult(generations=[ChatGeneration(message=message)])


# --- Промпты для этапов цепочки ---

PROMPT_ANALYSIS = """Ты — аналитик. Твоя задача: проанализировать исходные данные и сформулировать чёткое задание на отчёт.

Исходные данные (файл: {source_name}):
---
{source_content}
---

Ответь структурированно:
1. Цель отчёта: для кого и зачем.
2. Ключевые метрики и показатели, которые нужно включить.
3. Ожидаемая структура отчёта (разделы).
4. Ограничения и особые требования (если есть).

Важно: твой ответ ограничен {max_tokens} токенами. Уложись в этот лимит, формулируя полный ответ по заданию — без обрезки смысла, но без лишних слов. Результат будет использован на следующем шаге для подбора инструментов."""

PROMPT_TOOLS = """Ты — эксперт по аналитике. На основе анализа задачи подбери «инструменты» (подходы) для подготовки отчёта.

Анализ задачи от предыдущего шага:
---
{analysis_result}
---

Исходные данные (фрагмент):
---
{source_content}
---

Перечисли конкретные инструменты/подходы:
- Какие виды анализа применить (сравнение, тренды, доли, отклонения от плана и т.д.).
- Какие агрегации и группировки нужны.
- В каком формате представить выводы (таблицы, списки, краткие выводы).

Важно: ответ ограничен {max_tokens} токенами. Уложись в лимит, формулируя полный ответ по заданию. Результат будет использован для генерации текста отчёта."""

PROMPT_IMPLEMENTATION = """Ты — автор аналитического отчёта. Сгенерируй полный текст отчёта в формате Markdown.

Анализ задачи:
---
{analysis_result}
---

Подобранные инструменты и подходы:
---
{tools_result}
---

Исходные данные:
---
{source_content}
---

Требования к отчёту:
- Язык: русский.
- Формат: Markdown (заголовки, списки, таблицы при необходимости).
- Содержание: выводы, цифры, сравнения, рекомендации по данным.
- Без лишней «воды», только по данным выше.

Критично: у тебя есть до {max_tokens} токенов на ответ. Отчёт должен быть ПОЛНЫМ и ЗАКОНЧЕННЫМ:
- Обязательно доведи до конца все разделы (резюме, метрики, выводы, рекомендации).
- Не обрывай текст на середине предложения или раздела.
- Если места много — пиши развёрнуто; если мало — сокращай формулировки, но не удаляй разделы.
- В конце должен быть явный завершающий вывод или блок рекомендаций.

Напиши готовый отчёт целиком от начала до конца."""

PROMPT_REVIEW = """Ты — рецензент аналитических отчётов. Проверь отчёт и при необходимости улучши его.

Исходные данные (фрагмент для контекста):
---
{source_content}
---

Текущий вариант отчёта:
---
{report_draft}
---

Сделай:
1. Кратко оцени: полнота, связность, соответствие данным (1–2 предложения).
2. Если есть ошибки по цифрам или логике — исправь отчёт.
3. Выдай ответ СТРОГО в двух блоках в таком виде (без изменений формата):

ОЦЕНКА РЕЦЕНЗЕНТА:
<твоя краткая оценка 1–2 предложения>

---
ОТЧЁТ:
<полный текст отчёта в Markdown — только сам отчёт, без раздела «Краткая оценка» и без повторения оценки>

Критично: у тебя есть до {max_tokens} токенов. Отчёт в блоке ОТЧЁТ должен быть ПОЛНЫМ и ЗАКОНЧЕННЫМ — все разделы доведены до конца, ничего не обрывай на середине. Сначала краткая оценка (2–3 предложения), затем полный финальный отчёт целиком."""


def load_source_file(base_name: str) -> str:
    """Загружает содержимое исходного файла из папки langchain."""
    for ext in (".txt", ".csv", ".md", ".json"):
        path = LANGCHAIN_DIR / f"{base_name}{ext}"
        if path.exists():
            logger.info("Загружен файл: %s", path)
            return path.read_text(encoding="utf-8")
    raise FileNotFoundError(f"Файл не найден в {LANGCHAIN_DIR}: {base_name}[.txt|.csv|.md|.json]")


def _extract_review_and_report(review_response: str) -> Tuple[str, str]:
    """Извлекает краткую оценку и текст отчёта из ответа ревью. Оценка — в лог, в файл — только отчёт."""
    assessment = ""
    report = review_response.strip()
    if "ОЦЕНКА РЕЦЕНЗЕНТА:" in report and "ОТЧЁТ:" in report:
        parts = report.split("ОТЧЁТ:", 1)
        if len(parts) == 2:
            assessment_block = parts[0].replace("ОЦЕНКА РЕЦЕНЗЕНТА:", "").strip()
            assessment = assessment_block.split("---")[0].strip()
            report = parts[1].strip()
    # Убираем блок «Краткая оценка» из отчёта, если модель всё же его вставила
    for marker in ("**Краткая оценка:**", "Краткая оценка:", "## Краткая оценка"):
        if marker in report:
            idx = report.find(marker)
            end = report.find("---", idx)
            if end == -1:
                end = report.find("\n#", idx)
            if end == -1:
                end = len(report)
            report = (report[:idx] + report[end:]).strip()
            if report.startswith("\n\n"):
                report = report.lstrip()
    return assessment, report


def run_chain(source_name: str, source_content: str, llm: BaseChatModel) -> str:
    """Выполняет четырёхшаговую цепочку: анализ → инструменты → реализация → ревью."""
    # Ограничиваем объём контента для промптов (чтобы не превысить лимиты API)
    max_chars = 12000
    content_for_prompts = source_content if len(source_content) <= max_chars else source_content[:max_chars] + "\n\n[... данные обрезаны ...]"
    # Шаги 1–2: фиксированный лимит из константы (не из config)
    max_tokens_short = CHAIN_SHORT_MAX_TOKENS
    llm_report = GenAPIChatModel(temperature=TEMPERATURE, max_tokens=REPORT_MAX_TOKENS)
    max_tokens_report = REPORT_MAX_TOKENS

    # 1. Анализ задачи
    logger.info("Шаг 1/4: Анализ задачи (max_tokens=%s)", max_tokens_short)
    analysis_prompt = ChatPromptTemplate.from_messages([
        ("human", PROMPT_ANALYSIS),
    ])
    analysis_chain = analysis_prompt | llm
    analysis_result = analysis_chain.invoke({
        "source_name": source_name,
        "source_content": content_for_prompts,
        "max_tokens": max_tokens_short,
    })
    analysis_text = analysis_result.content if hasattr(analysis_result, "content") else str(analysis_result)
    logger.info("Анализ задачи получен, длина: %s символов", len(analysis_text))

    # 2. Подбор инструментов
    logger.info("Шаг 2/4: Подбор инструментов (max_tokens=%s)", max_tokens_short)
    tools_prompt = ChatPromptTemplate.from_messages([
        ("human", PROMPT_TOOLS),
    ])
    tools_chain = tools_prompt | llm
    tools_result = tools_chain.invoke({
        "analysis_result": analysis_text,
        "source_content": content_for_prompts,
        "max_tokens": max_tokens_short,
    })
    tools_text = tools_result.content if hasattr(tools_result, "content") else str(tools_result)
    logger.info("Инструменты подобраны, длина: %s символов", len(tools_text))

    # 3. Реализация (генерация отчёта)
    logger.info("Шаг 3/4: Генерация отчёта (max_tokens=%s)", max_tokens_report)
    impl_prompt = ChatPromptTemplate.from_messages([
        ("human", PROMPT_IMPLEMENTATION),
    ])
    impl_chain = impl_prompt | llm_report
    report_draft = impl_chain.invoke({
        "analysis_result": analysis_text,
        "tools_result": tools_text,
        "source_content": content_for_prompts,
        "max_tokens": max_tokens_report,
    })
    report_text = report_draft.content if hasattr(report_draft, "content") else str(report_draft)
    logger.info("Черновик отчёта получен, длина: %s символов", len(report_text))

    # 4. Проверка / ревью
    logger.info("Шаг 4/4: Проверка и ревью (max_tokens=%s)", max_tokens_report)
    review_prompt = ChatPromptTemplate.from_messages([
        ("human", PROMPT_REVIEW),
    ])
    review_chain = review_prompt | llm_report
    review_result = review_chain.invoke({
        "source_content": content_for_prompts,
        "report_draft": report_text[:8000] if len(report_text) > 8000 else report_text,
        "max_tokens": max_tokens_report,
    })
    review_text = review_result.content if hasattr(review_result, "content") else str(review_result)
    assessment, final_report = _extract_review_and_report(review_text)
    if assessment:
        logger.info("Краткая оценка рецензента: %s", assessment)
    logger.info("Ревью завершено, итоговая длина отчёта: %s символов", len(final_report))

    return final_report


def save_report(base_name: str, content: str) -> Path:
    """Сохраняет отчёт в langchain/<base_name>_report.md."""
    LANGCHAIN_DIR.mkdir(parents=True, exist_ok=True)
    out_path = LANGCHAIN_DIR / f"{base_name}_report.md"
    out_path.write_text(content, encoding="utf-8")
    logger.info("Отчёт сохранён: %s", out_path)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Генерация аналитического отчёта по цепочке LangChain (GenAPI)")
    parser.add_argument(
        "source_name",
        type=str,
        help="Имя исходного файла из папки langchain без расширения (например: sales_q1_2025)",
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Подробный вывод логов",
    )
    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    source_name = args.source_name.strip()
    if not source_name:
        logger.error("Укажите имя файла (например: sales_q1_2025)")
        sys.exit(1)

    try:
        source_content = load_source_file(source_name)
    except FileNotFoundError as e:
        logger.error("%s", e)
        sys.exit(1)

    # Для шагов 1–2 используем CHAIN_SHORT_MAX_TOKENS (не config), для 3–4 — REPORT_MAX_TOKENS внутри run_chain
    llm = GenAPIChatModel(temperature=TEMPERATURE, max_tokens=CHAIN_SHORT_MAX_TOKENS)
    final_report = run_chain(source_name, source_content, llm)
    out_path = save_report(source_name, final_report)
    print(f"Готово. Отчёт сохранён: {out_path}")


if __name__ == "__main__":
    main()
