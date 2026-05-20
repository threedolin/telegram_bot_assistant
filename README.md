# Telegram Study Assistant Bot

Telegram-бот для подготовки к экзаменам по личным учебным материалам. Пользователь может загрузить PDF, текстовый конспект или тему, после чего бот отвечает на вопросы, делает краткий пересказ, генерирует тесты и карточки для повторения.

## Technologies

- Python
- python-telegram-bot
- Ollama
- Llama 3.2
- nomic-embed-text
- LangChain
- Chroma
- pypdf
- RAG

## Run

```bash
pip install -r requirements.txt
ollama pull llama3.2
ollama pull nomic-embed-text
python bot.py