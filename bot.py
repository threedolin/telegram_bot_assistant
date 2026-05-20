import asyncio
import hashlib
import logging
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from pypdf import PdfReader

from telegram import Update
from telegram.ext import (
    Application,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)


# =========================
# Загрузка настроек
# =========================

load_dotenv()

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_CHAT_MODEL = os.getenv("OLLAMA_CHAT_MODEL", "llama3.2")
OLLAMA_EMBEDDING_MODEL = os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text")

CHROMA_DIR = os.getenv("CHROMA_DIR", "./chroma_db")
TMP_DIR = os.getenv("TMP_DIR", "./tmp")

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))
RETRIEVAL_K = int(os.getenv("RETRIEVAL_K", "4"))

MAX_GENERATION_CONTEXT_CHARS = int(
    os.getenv("MAX_GENERATION_CONTEXT_CHARS", "16000")
)

Path(CHROMA_DIR).mkdir(parents=True, exist_ok=True)
Path(TMP_DIR).mkdir(parents=True, exist_ok=True)


# =========================
# Логирование
# =========================

logging.basicConfig(
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    level=logging.INFO,
)

logger = logging.getLogger(__name__)


# =========================
# Состояние пользователя
# =========================

@dataclass
class MaterialSession:
    collection_name: str
    title: str
    material_hash: str
    chunks_count: int


# MVP-хранилище состояния.
# chat_id -> активный материал пользователя.
#
# В полноценном проекте это можно заменить на Redis или SQLite:
# - Redis: быстрое хранение сессий
# - SQLite: долговременное хранение истории пользователей
sessions: dict[int, MaterialSession] = {}


# =========================
# Модели Ollama
# =========================

llm: Optional[ChatOllama] = None
embeddings: Optional[OllamaEmbeddings] = None


def init_models() -> None:
    """
    Инициализация локальных моделей через Ollama.

    llama3.2 используется для:
    - ответов на вопросы
    - summary
    - генерации тестов
    - карточек для повторения

    nomic-embed-text используется для:
    - создания embeddings
    - поиска похожих чанков в Chroma
    """

    global llm, embeddings

    llm = ChatOllama(
        model=OLLAMA_CHAT_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=0.2,
    )

    embeddings = OllamaEmbeddings(
        model=OLLAMA_EMBEDDING_MODEL,
        base_url=OLLAMA_BASE_URL,
    )


# =========================
# Вспомогательные функции
# =========================

def clean_text(text: str) -> str:
    """
    Чистит текст от лишних пробелов и пустых строк.
    """

    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def short_text(text: str, limit: int = 700) -> str:
    """
    Обрезает длинный текст для вывода в Telegram.
    """

    text = clean_text(text)

    if len(text) <= limit:
        return text

    return text[:limit].rstrip() + "..."


def safe_collection_name(chat_id: int, material_hash: str) -> str:
    """
    Создаёт безопасное имя коллекции Chroma.

    Chroma сохраняет коллекции на диск, поэтому один и тот же материал
    не нужно индексировать заново при каждом запуске.
    """

    safe_chat_id = str(chat_id).replace("-", "m")
    return f"study_{safe_chat_id}_{material_hash[:16]}"


def material_hash_from_docs(docs: list[Document]) -> str:
    """
    Создаёт hash материала.
    Если пользователь загрузит тот же материал повторно,
    можно переиспользовать старую Chroma-коллекцию.
    """

    joined_text = "\n\n".join(doc.page_content for doc in docs)
    return hashlib.sha256(joined_text.encode("utf-8")).hexdigest()


def get_vectorstore(collection_name: str) -> Chroma:
    """
    Возвращает объект Chroma для нужной коллекции.
    """

    if embeddings is None:
        raise RuntimeError("Embeddings-модель не инициализирована.")

    return Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=CHROMA_DIR,
    )


def extract_text_from_pdf(pdf_path: str, source_name: str) -> list[Document]:
    """
    Извлекает текст из PDF постранично.

    Важно:
    если PDF является сканом/фотографией, pypdf не сможет извлечь текст.
    Для таких PDF нужен OCR, например pytesseract.
    """

    try:
        reader = PdfReader(pdf_path)
    except Exception as exc:
        raise ValueError(
            "Не удалось открыть PDF. Возможно, файл повреждён или защищён."
        ) from exc

    docs: list[Document] = []

    for page_index, page in enumerate(reader.pages, start=1):
        try:
            page_text = page.extract_text() or ""
        except Exception:
            page_text = ""

        page_text = clean_text(page_text)

        if page_text:
            docs.append(
                Document(
                    page_content=page_text,
                    metadata={
                        "source": source_name,
                        "page": page_index,
                        "kind": "pdf",
                    },
                )
            )

    if not docs:
        raise ValueError(
            "Из PDF не получилось извлечь текст. "
            "Скорее всего, это скан или изображение. "
            "Для такого файла нужно добавить OCR."
        )

    return docs


async def llm_text(prompt: str) -> str:
    """
    Асинхронный вызов LLM.
    """

    if llm is None:
        raise RuntimeError("LLM-модель не инициализирована.")

    response = await llm.ainvoke(prompt)
    content = response.content

    if isinstance(content, str):
        return content.strip()

    return str(content).strip()


async def send_long_message(update: Update, text: str) -> None:
    """
    Telegram имеет ограничение на длину сообщения.
    Поэтому длинные ответы режем на части.
    """

    if not update.message:
        return

    text = text.strip() or "Пустой ответ."
    max_len = 3900

    for i in range(0, len(text), max_len):
        await update.message.reply_text(text[i:i + max_len])


def parse_count(
    raw_args: list[str],
    default: int = 5,
    min_value: int = 1,
    max_value: int = 15,
) -> int:
    """
    Парсит количество вопросов/карточек из команды.
    Например:
    /quiz 10
    /cards 7
    """

    if not raw_args:
        return default

    try:
        count = int(raw_args[0])
    except ValueError:
        return default

    return max(min_value, min(max_value, count))


def is_probably_topic(text: str) -> bool:
    """
    Если пользователь отправил короткую строку без переносов,
    считаем это названием темы.

    Примеры:
    - RAG в LLM
    - Производная функции
    - Вторая мировая война
    """

    text = text.strip()
    return len(text) <= 120 and "\n" not in text


async def build_topic_material(topic: str) -> str:
    """
    Если пользователь прислал не конспект, а название темы,
    бот сам создаёт краткий учебный материал.
    """

    prompt = f"""
Ты создаёшь учебный материал для студента.

Тема: {topic}

Сделай компактный, но содержательный конспект.

Требования:
- дай определение темы;
- объясни ключевые идеи;
- приведи 2–3 примера;
- добавь важные термины;
- пиши понятно, без воды;
- язык: русский.

Объём: примерно 1000–1800 слов.
"""

    return await llm_text(prompt)


async def index_material(
    chat_id: int,
    docs: list[Document],
    title: str,
) -> MaterialSession:
    """
    Разбивает материал на чанки и сохраняет в Chroma.
    """

    material_hash = material_hash_from_docs(docs)
    collection_name = safe_collection_name(chat_id, material_hash)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = splitter.split_documents(docs)

    if not chunks:
        raise ValueError("Не получилось разбить материал на чанки.")

    for index, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = index
        chunk.metadata["title"] = title

    vectorstore = get_vectorstore(collection_name)

    # Проверяем, есть ли уже документы в этой коллекции.
    # Это позволяет не пересчитывать embeddings при повторной загрузке того же материала.
    existing_count = await asyncio.to_thread(vectorstore._collection.count)

    if existing_count == 0:
        ids = [f"{collection_name}_{i}" for i in range(len(chunks))]

        await asyncio.to_thread(
            vectorstore.add_documents,
            documents=chunks,
            ids=ids,
        )

        logger.info(
            "Indexed %s chunks into collection %s",
            len(chunks),
            collection_name,
        )
    else:
        logger.info(
            "Reused cached collection %s with %s chunks",
            collection_name,
            existing_count,
        )

    session = MaterialSession(
        collection_name=collection_name,
        title=title,
        material_hash=material_hash,
        chunks_count=len(chunks),
    )

    sessions[chat_id] = session

    return session


def get_active_session(chat_id: int) -> Optional[MaterialSession]:
    """
    Возвращает активный материал пользователя.
    """

    return sessions.get(chat_id)


async def get_relevant_docs(
    session: MaterialSession,
    question: str,
    k: int = RETRIEVAL_K,
) -> list[Document]:
    """
    Ищет релевантные фрагменты материала по вопросу пользователя.
    """

    vectorstore = get_vectorstore(session.collection_name)

    return await asyncio.to_thread(
        vectorstore.similarity_search,
        question,
        k,
    )


def format_docs_for_prompt(docs: list[Document]) -> str:
    """
    Подготавливает найденные чанки для промпта.
    """

    parts = []

    for i, doc in enumerate(docs, start=1):
        source = doc.metadata.get("source", "материал")
        page = doc.metadata.get("page")

        if page:
            source_info = f"{source}, стр. {page}"
        else:
            source_info = source

        parts.append(
            f"[Фрагмент {i}: {source_info}]\n"
            f"{short_text(doc.page_content, 1200)}"
        )

    return "\n\n".join(parts)


def format_source_fragments(docs: list[Document]) -> str:
    """
    Форматирует источники для ответа пользователю.
    """

    parts = []

    for i, doc in enumerate(docs, start=1):
        source = doc.metadata.get("source", "материал")
        page = doc.metadata.get("page")

        if page:
            source_info = f"{source}, стр. {page}"
        else:
            source_info = source

        quote = short_text(doc.page_content, 350)

        parts.append(f"{i}. {source_info}: «{quote}»")

    return "\n".join(parts)


async def get_all_material_context(
    session: MaterialSession,
    max_chars: int = MAX_GENERATION_CONTEXT_CHARS,
) -> str:
    """
    Достаёт чанки текущего материала из Chroma.

    Для больших PDF берём только первые чанки до лимита символов.
    Для MVP этого достаточно.
    В более продвинутой версии можно сделать map-reduce summary.
    """

    vectorstore = get_vectorstore(session.collection_name)

    def load_data() -> dict:
        return vectorstore.get(include=["documents", "metadatas"])

    data = await asyncio.to_thread(load_data)

    documents = data.get("documents", []) or []
    metadatas = data.get("metadatas", []) or []

    items = []

    for doc_text, meta in zip(documents, metadatas):
        meta = meta or {}
        chunk_index = meta.get("chunk_index", 0)
        items.append((chunk_index, doc_text, meta))

    items.sort(key=lambda x: x[0])

    result_parts = []
    total_chars = 0

    for _, doc_text, meta in items:
        source = meta.get("source", "материал")
        page = meta.get("page")

        if page:
            header = f"[{source}, стр. {page}]"
        else:
            header = f"[{source}]"

        piece = f"{header}\n{doc_text}"

        if total_chars + len(piece) > max_chars:
            break

        result_parts.append(piece)
        total_chars += len(piece)

    return "\n\n".join(result_parts)


# =========================
# Команды Telegram-бота
# =========================

async def start_cmd(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
) -> None:
    """
    Команда /start.
    """

    text = """
Привет! Я твой учебный ассистент.

Пришли мне:
1. PDF-файл с лекцией или учебником;
2. текстовый конспект;
3. или просто название темы, например: RAG в LLM.

После загрузки материала используй команды:

/ask вопрос — ответить по материалу
/summary — краткий пересказ
/quiz 5 — тест на 5 вопросов
/cards 5 — карточки для повторения
/new — очистить текущий материал

Пример:
/ask Что такое RAG?
"""

    await send_long_message(update, text)


async def help_cmd(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
) -> None:
    """
    Команда /help.
    """

    await start_cmd(update, context)


async def new_cmd(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
) -> None:
    """
    Команда /new.
    Очищает активный материал пользователя.
    """

    chat_id = update.effective_chat.id
    sessions.pop(chat_id, None)

    await update.message.reply_text(
        "Текущий материал очищен. Пришли новый текст, тему или PDF."
    )


async def ask_cmd(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
) -> None:
    """
    Команда /ask <вопрос>.
    Отвечает на вопрос по активному материалу.
    """

    chat_id = update.effective_chat.id
    session = get_active_session(chat_id)

    if session is None:
        await update.message.reply_text(
            "Сначала загрузи материал: пришли PDF, конспект текстом или название темы."
        )
        return

    question = " ".join(context.args).strip()

    if not question:
        await update.message.reply_text(
            "Напиши вопрос после команды.\n\n"
            "Пример:\n"
            "/ask Что такое RAG?"
        )
        return

    await update.message.reply_text("Ищу ответ в материале...")

    try:
        docs = await get_relevant_docs(session, question)

        if not docs:
            await update.message.reply_text(
                "Не нашёл подходящих фрагментов в материале."
            )
            return

        context_text = format_docs_for_prompt(docs)

        prompt = f"""
Ты — учебный ассистент.

Отвечай только на основе фрагментов материала ниже.

Правила:
- ответ должен быть компактным и понятным;
- если в материале нет ответа, напиши: "В загруженном материале этого нет";
- не выдумывай факты;
- не добавляй информацию не из материала;
- в конце добавь строку: "Основано на фрагментах: ..."

Вопрос пользователя:
{question}

Материал:
{context_text}
"""

        answer = await llm_text(prompt)
        sources = format_source_fragments(docs)

        final_text = f"{answer}\n\nФрагменты источников:\n{sources}"

        await send_long_message(update, final_text)

    except Exception as exc:
        logger.exception("Ask failed")

        await update.message.reply_text(
            f"Произошла ошибка при ответе на вопрос:\n{exc}"
        )


async def summary_cmd(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
) -> None:
    """
    Команда /summary.
    Делает краткий пересказ материала.
    """

    chat_id = update.effective_chat.id
    session = get_active_session(chat_id)

    if session is None:
        await update.message.reply_text(
            "Сначала загрузи материал: пришли PDF, конспект текстом или название темы."
        )
        return

    await update.message.reply_text("Делаю краткий пересказ...")

    try:
        context_text = await get_all_material_context(session)

        if not context_text:
            await update.message.reply_text(
                "Не удалось прочитать материал из базы."
            )
            return

        prompt = f"""
Сделай краткий пересказ учебного материала.

Требования:
- 2–3 абзаца;
- выдели главную идею;
- перечисли ключевые понятия;
- без лишних рассуждений;
- язык: русский.

Материал:
{context_text}
"""

        answer = await llm_text(prompt)

        await send_long_message(update, answer)

    except Exception as exc:
        logger.exception("Summary failed")

        await update.message.reply_text(
            f"Произошла ошибка при создании summary:\n{exc}"
        )


async def quiz_cmd(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
) -> None:
    """
    Команда /quiz [количество].
    Генерирует тест по материалу.
    """

    chat_id = update.effective_chat.id
    session = get_active_session(chat_id)

    if session is None:
        await update.message.reply_text(
            "Сначала загрузи материал: пришли PDF, конспект текстом или название темы."
        )
        return

    count = parse_count(context.args, default=5)

    await update.message.reply_text(
        f"Генерирую тест: {count} вопросов..."
    )

    try:
        context_text = await get_all_material_context(session)

        if not context_text:
            await update.message.reply_text(
                "Не удалось прочитать материал из базы."
            )
            return

        prompt = f"""
Сгенерируй тест по учебному материалу.

Требования:
- количество вопросов: {count};
- формат: вопрос + 4 варианта ответа A/B/C/D;
- варианты должны быть правдоподобными;
- после всех вопросов дай блок "Ответы" с правильными вариантами;
- вопросы должны проверять понимание, а не только память;
- язык: русский.

Материал:
{context_text}
"""

        answer = await llm_text(prompt)

        await send_long_message(update, answer)

    except Exception as exc:
        logger.exception("Quiz failed")

        await update.message.reply_text(
            f"Произошла ошибка при генерации теста:\n{exc}"
        )


async def cards_cmd(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
) -> None:
    """
    Команда /cards [количество].
    Генерирует карточки question -> answer.
    """

    chat_id = update.effective_chat.id
    session = get_active_session(chat_id)

    if session is None:
        await update.message.reply_text(
            "Сначала загрузи материал: пришли PDF, конспект текстом или название темы."
        )
        return

    count = parse_count(context.args, default=5)

    await update.message.reply_text(
        f"Генерирую карточки: {count} шт..."
    )

    try:
        context_text = await get_all_material_context(session)

        if not context_text:
            await update.message.reply_text(
                "Не удалось прочитать материал из базы."
            )
            return

        prompt = f"""
Сделай карточки для повторения по материалу.

Требования:
- количество карточек: {count};
- формат строго:
  1. Q: ...
     A: ...
- вопрос должен быть коротким;
- ответ должен быть точным и полезным;
- карточки должны покрывать разные части материала;
- язык: русский.

Материал:
{context_text}
"""

        answer = await llm_text(prompt)

        await send_long_message(update, answer)

    except Exception as exc:
        logger.exception("Cards failed")

        await update.message.reply_text(
            f"Произошла ошибка при генерации карточек:\n{exc}"
        )


# =========================
# Обработка материалов
# =========================

async def handle_text_material(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
) -> None:
    """
    Обрабатывает обычное текстовое сообщение.

    Возможны два случая:
    1. Пользователь прислал длинный конспект.
    2. Пользователь прислал короткую тему.
    """

    chat_id = update.effective_chat.id
    raw_text = clean_text(update.message.text or "")

    if not raw_text:
        await update.message.reply_text(
            "Пришли текст конспекта или название темы."
        )
        return

    try:
        if is_probably_topic(raw_text):
            await update.message.reply_text(
                "Похоже, ты прислал название темы. "
                "Сгенерирую краткий учебный материал и сохраню его..."
            )

            generated_text = await build_topic_material(raw_text)
            title = f"Тема: {raw_text}"

            docs = [
                Document(
                    page_content=generated_text,
                    metadata={
                        "source": title,
                        "kind": "topic",
                    },
                )
            ]

        else:
            await update.message.reply_text(
                "Загружаю текстовый материал в базу..."
            )

            title = "Текстовый конспект из Telegram"

            docs = [
                Document(
                    page_content=raw_text,
                    metadata={
                        "source": title,
                        "kind": "text",
                    },
                )
            ]

        session = await index_material(chat_id, docs, title)

        await update.message.reply_text(
            "Материал загружен. Что хочешь сделать?\n\n"
            f"Название: {session.title}\n"
            f"Чанков в базе: {session.chunks_count}\n\n"
            "Команды:\n"
            "/summary\n"
            "/ask вопрос\n"
            "/quiz 5\n"
            "/cards 5\n"
            "/new"
        )

    except Exception as exc:
        logger.exception("Text material handling failed")

        await update.message.reply_text(
            f"Не получилось обработать материал:\n{exc}"
        )


async def handle_pdf(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
) -> None:
    """
    Обрабатывает PDF-файл, отправленный в Telegram.
    """

    chat_id = update.effective_chat.id
    document = update.message.document

    if document is None:
        return

    filename = document.file_name or "material.pdf"

    if not filename.lower().endswith(".pdf"):
        await update.message.reply_text(
            "Пока я умею обрабатывать только PDF-файлы."
        )
        return

    await update.message.reply_text(
        "PDF получен. Скачиваю и извлекаю текст..."
    )

    tmp_path = None

    try:
        tg_file = await context.bot.get_file(document.file_id)

        with tempfile.NamedTemporaryFile(
            dir=TMP_DIR,
            suffix=".pdf",
            delete=False,
        ) as tmp:
            tmp_path = tmp.name

        await tg_file.download_to_drive(tmp_path)

        docs = await asyncio.to_thread(
            extract_text_from_pdf,
            tmp_path,
            filename,
        )

        await update.message.reply_text(
            f"Текст извлечён. Страниц с текстом: {len(docs)}. "
            "Создаю embeddings..."
        )

        session = await index_material(chat_id, docs, filename)

        await update.message.reply_text(
            "Материал загружен. Что хочешь сделать?\n\n"
            f"Файл: {filename}\n"
            f"Чанков в базе: {session.chunks_count}\n\n"
            "Команды:\n"
            "/summary\n"
            "/ask вопрос\n"
            "/quiz 5\n"
            "/cards 5\n"
            "/new"
        )

    except Exception as exc:
        logger.exception("PDF handling failed")

        await update.message.reply_text(
            f"Не получилось обработать PDF:\n{exc}"
        )

    finally:
        if tmp_path:
            try:
                os.remove(tmp_path)
            except OSError:
                pass


async def unknown_command(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
) -> None:
    """
    Обработка неизвестных команд.
    """

    await update.message.reply_text(
        "Неизвестная команда.\n\n"
        "Доступные команды:\n"
        "/help\n"
        "/summary\n"
        "/ask вопрос\n"
        "/quiz 5\n"
        "/cards 5\n"
        "/new"
    )


async def error_handler(
    update: object,
    context: ContextTypes.DEFAULT_TYPE,
) -> None:
    """
    Глобальная обработка ошибок.
    """

    logger.exception(
        "Unhandled error",
        exc_info=context.error,
    )


# =========================
# Запуск приложения
# =========================

def build_app() -> Application:
    """
    Создаёт Telegram Application и подключает handlers.
    """

    if not TELEGRAM_BOT_TOKEN:
        raise RuntimeError(
            "Не задан TELEGRAM_BOT_TOKEN. "
            "Добавь его в .env."
        )

    init_models()

    app = Application.builder().token(TELEGRAM_BOT_TOKEN).build()

    app.add_handler(CommandHandler("start", start_cmd))
    app.add_handler(CommandHandler("help", help_cmd))
    app.add_handler(CommandHandler("new", new_cmd))
    app.add_handler(CommandHandler("ask", ask_cmd))
    app.add_handler(CommandHandler("summary", summary_cmd))
    app.add_handler(CommandHandler("quiz", quiz_cmd))
    app.add_handler(CommandHandler("cards", cards_cmd))

    app.add_handler(MessageHandler(filters.Document.PDF, handle_pdf))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_text_material))

    app.add_handler(MessageHandler(filters.COMMAND, unknown_command))

    app.add_error_handler(error_handler)

    return app


def main() -> None:
    app = build_app()

    logger.info("Bot started with Ollama model: %s", OLLAMA_CHAT_MODEL)
    logger.info("Embedding model: %s", OLLAMA_EMBEDDING_MODEL)

    app.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()