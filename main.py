"""A Telegram bot answered by a local LLM, every answer traced in LangSmith.

    uv run main.py

    bot/       the bot: Telegram, the model, media put into words
    prompts/   the system prompt and the business's context
    stt/       the speech-to-text server, run next to the model
    data/      voice messages and videos the bot was sent
"""

from bot.telegram import main

if __name__ == "__main__":
    main()
