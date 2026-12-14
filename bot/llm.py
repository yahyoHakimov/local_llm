"""The conversation with the local model: the prompt, each chat's history, the reply."""

import re
import time
from collections import defaultdict, deque
from dataclasses import dataclass

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI

from bot import config
from prompts.prompt import ACCOUNT_CONTEXT, DM_NO_POST_HINT, DM_SYSTEM_PROMPT

# The temperature the replies are written at.
TEMPERATURE = 0.7
TIMEOUT_SECONDS = 120
# The longest reply, in tokens. Without a limit the model once wrote for two
# minutes without stopping (2026-12-14), and the customer got nothing.
REPLY_MAX_TOKENS = 600
# The model sometimes ends a reply by repeating a separator with nothing between,
# "· · · · ·", until the limit. Generation stops at the first such run.
SEPARATOR_RUN = "· · · ·"
# The model took a voice message it could read for one it could not, whenever
# the words were not about a product, and answered "I could not open it". With
# this rule two of three such messages got a real answer (2026-12-14).
VOICE_RULE = (
    'Additional instructions: A line `[Voice message, transcribed: "..."]` with words inside '
    "the quotes WAS opened and transcribed successfully: answer those words exactly as if the "
    "customer had typed them, whatever they are about. Say you could not open a voice message "
    "only for the line `[Voice message — it could not be transcribed]`."
)
# Earlier messages kept per chat, in memory only: a restart forgets them.
HISTORY_MESSAGES = 20

# The markdown the prompt forbids and models write anyway; Telegram would show
# the raw symbols.
_EMPHASIS_RE = re.compile(r"(\*\*|__)(?=\S)(.+?)(?<=\S)\1", re.DOTALL)
_INLINE_CODE_RE = re.compile(r"`([^`\n]+)`")
_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+", re.MULTILINE)


@dataclass
class Reply:
    text: str
    seconds: float
    tokens_in: int | str
    tokens_out: int | str


def chat_model(temperature: float, max_tokens: int = REPLY_MAX_TOKENS) -> ChatOpenAI:
    return ChatOpenAI(
        base_url=config.LLM_BASE_URL,
        model=config.LLM_MODEL,
        api_key=config.LLM_API_KEY,
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=TIMEOUT_SECONDS,
        max_retries=0,
    )


def plain_text(reply: str) -> str:
    reply = _EMPHASIS_RE.sub(r"\2", reply)
    reply = _INLINE_CODE_RE.sub(r"\1", reply)
    # What is left of a separator run cut short by the stop rule.
    return _HEADING_RE.sub("", reply).strip().rstrip("· ")


def _build_chain():
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", DM_SYSTEM_PROMPT),
            MessagesPlaceholder("history"),
            ("user", "{content}"),
        ]
    ).partial(
        # The slots, filled for a chat with no post to offer, no phone to ask
        # for and nothing known about the customer.
        context=f"Business context: Account context:\n{ACCOUNT_CONTEXT}",
        prompt=VOICE_RULE,
        forward_hint=DM_NO_POST_HINT,
        phone_hint="",
        customer_hint="",
        language_hint="",
        max_length_hint="",
        live_data_rules="",
    )
    model = chat_model(TEMPERATURE).bind(stop=[SEPARATOR_RUN])
    return (prompt | model).with_config(run_name="dm_reply")


_chain = _build_chain()
_histories: dict[int, deque] = defaultdict(lambda: deque(maxlen=HISTORY_MESSAGES))


def forget(chat_id: int) -> None:
    _histories.pop(chat_id, None)


async def reply(chat_id: int, text: str) -> Reply:
    """Draft the reply to ``text``, a typed message or a media line, and remember both."""
    history = _histories[chat_id]
    started = time.perf_counter()
    result = await _chain.ainvoke(
        {"history": list(history), "content": text},
        config={
            "tags": [config.LLM_MODEL],
            # session_id groups one chat's traces into one LangSmith thread.
            "metadata": {"session_id": str(chat_id), "model": config.LLM_MODEL},
        },
    )
    answer = plain_text(result.text)
    if answer:
        history.append(HumanMessage(content=text))
        history.append(AIMessage(content=answer))
    usage = result.usage_metadata or {}
    return Reply(
        text=answer,
        seconds=time.perf_counter() - started,
        tokens_in=usage.get("input_tokens", "?"),
        tokens_out=usage.get("output_tokens", "?"),
    )
