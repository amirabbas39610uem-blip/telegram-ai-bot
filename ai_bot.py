#!/usr/bin/env python3
"""
ربات هوش مصنوعی ری‌استارت — مثل میوز، داخل تلگرام جواب می‌دهد.

مثال:
  تعریف کوانتوم رو بده
  /define کوانتوم
  توضیح بده هوش مصنوعی چیه؟

چطور کار می‌کند:
- پیام را از تلگرام می‌گیرد
- به Gemini (گوگل) یا Groq یا Claude (آنثروپیک) می‌فرستد
- جواب فارسی ساده برمی‌گرداند — عمیق، ولی ساده که بچه ۱۰ ساله بفهمد

توکن‌ها فقط از متغیر محیطی خوانده می‌شوند، داخل کد ننویس:
  TELEGRAM_BOT_TOKEN  — از @BotFather (اجباری)
  GEMINI_API_KEY      — از Google AI Studio، رایگان (پیشنهاد اول)
  GROQ_API_KEY        — از console.groq.com، رایگان (جایگزین)
  ANTHROPIC_API_KEY   — از platform.claude.com، پولی (اعتبار تست کوچک برای کاربر جدید)
  AI_PROVIDER         — gemini یا groq یا claude، اگر خالی باشد خودکار انتخاب می‌شود

اجرا روی Railway:
  Start Command: python ai_bot.py

اجرا روی کامپیوتر خودت:
  pip install -r requirements.txt
  export TELEGRAM_BOT_TOKEN="توکن تلگرام"
  export GEMINI_API_KEY="کلید جمینای"
  python ai_bot.py
"""

import logging
import os
import re
import sys

import requests
from telegram import Update
from telegram.ext import (
    ApplicationBuilder,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger("restart-ai-bot")

TELEGRAM_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "").strip()
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "").strip()
AI_PROVIDER = os.environ.get("AI_PROVIDER", "").strip().lower()
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.8-flash").strip()
GROQ_MODEL = os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile").strip()
CLAUDE_MODEL = os.environ.get("CLAUDE_MODEL", "claude-sonnet-5-5").strip()
# فقط به سوال‌های صاحب ربات جواب بده.
# OWNER_ID را در Railway بگذار: آیدی عددی تلگرام خودت.
# آیدی را با /myid در چت ربات بگیر.
OWNER_ID = os.environ.get("OWNER_ID", "").strip()
OWNER_ID_INT = int(OWNER_ID) if OWNER_ID.isdigit() else None
# اگر true باشد، ربات در گروه هم به هر پیامی جواب می‌دهد، نه فقط وقتی صدا زده شود.
# در Railway می‌توانی با ANSWER_ALL=false دوباره محدودش کنی.
ANSWER_ALL = os.environ.get("ANSWER_ALL", "true").strip().lower() in (
    "1",
    "true",
    "yes",
    "on",
)

SYSTEM_PROMPT = (
    "تو یک معلم فارسی‌زبان صبور و دقیق هستی. "
    "به سوال کاربر به فارسی جواب بده. "
    "توضیح را در حد فردی با هوش بالا بنویس، ولی آن‌قدر ساده که یک بچه ۱۰ ساله هم بفهمد. "
    "کوتاه و واضح بنویس، مثال روزمره بزن، از اصطلاح سخت بدون توضیح استفاده نکن. "
    "اگر سوال تعریف چیزی است، اول در یک جمله تعریف کن، بعد با مثال توضیح بده. "
    "جواب را حداکثر در ۱۰ خط بده، مگر اینکه کاربر توضیح بیشتر خواسته باشد."
)


def ask_gemini(question: str) -> str:
    # کلیدهای جدید Gemini با AQ. شروع می‌شوند.
    # این کلیدها فقط با هدر x-goog-api-key کار می‌کنند، نه با ?key= در آدرس.
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{GEMINI_MODEL}:generateContent"
    )
    headers = {
        "x-goog-api-key": GEMINI_API_KEY,
        "Content-Type": "application/json",
    }
    payload = {
        "contents": [{"parts": [{"text": f"{SYSTEM_PROMPT}\n\nسوال: {question}"}]}],
        "generationConfig": {"temperature": 0.7, "maxOutputTokens": 1000},
    }
    resp = requests.post(url, json=payload, headers=headers, timeout=60)
    resp.raise_for_status()
    data = resp.json()
    try:
        return data["candidates"][0]["content"]["parts"][0]["text"].strip()
    except (KeyError, IndexError, TypeError):
        raise RuntimeError(f"Gemini جواب نامشخص داد: {data}")


def ask_groq(question: str) -> str:
    url = "https://api.groq.com/openai/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": GROQ_MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ],
        "temperature": 0.7,
        "max_tokens": 1000,
    }
    resp = requests.post(url, json=payload, headers=headers, timeout=60)
    resp.raise_for_status()
    data = resp.json()
    try:
        return data["choices"][0]["message"]["content"].strip()
    except (KeyError, IndexError, TypeError):
        raise RuntimeError(f"Groq جواب نامشخص داد: {data}")


def ask_claude(question: str) -> str:
    url = "https://api.anthropic.com/v1/messages"
    headers = {
        "x-api-key": ANTHROPIC_API_KEY,
        "anthropic-version": "2023-06-01",
        "Content-Type": "application/json",
    }
    payload = {
        "model": CLAUDE_MODEL,
        "max_tokens": 1000,
        "system": SYSTEM_PROMPT,
        "messages": [{"role": "user", "content": question}],
    }
    resp = requests.post(url, json=payload, headers=headers, timeout=60)
    resp.raise_for_status()
    data = resp.json()
    try:
        parts = [
            block.get("text", "")
            for block in data.get("content", [])
            if isinstance(block, dict) and block.get("type") == "text"
        ]
        text = "".join(parts).strip()
        if not text:
            raise ValueError("no text block")
        return text
    except (KeyError, IndexError, TypeError, ValueError):
        raise RuntimeError(f"Claude جواب نامشخص داد: {data}")


def ask_ai(question: str) -> str:
    provider = AI_PROVIDER
    if not provider:
        if GEMINI_API_KEY:
            provider = "gemini"
        elif GROQ_API_KEY:
            provider = "groq"
        elif ANTHROPIC_API_KEY:
            provider = "claude"
        else:
            provider = ""
    if provider == "gemini":
        if not GEMINI_API_KEY:
            raise RuntimeError("GEMINI_API_KEY تنظیم نشده است.")
        return ask_gemini(question)
    if provider == "groq":
        if not GROQ_API_KEY:
            raise RuntimeError("GROQ_API_KEY تنظیم نشده است.")
        return ask_groq(question)
    if provider in ("claude", "anthropic"):
        if not ANTHROPIC_API_KEY:
            raise RuntimeError("ANTHROPIC_API_KEY تنظیم نشده است.")
        return ask_claude(question)
    raise RuntimeError(
        "هیچ کلید هوش مصنوعی تنظیم نشده است. "
        "GEMINI_API_KEY یا GROQ_API_KEY یا ANTHROPIC_API_KEY را در Railway بگذار."
    )


def clean_question(text: str) -> str:
    text = text.strip()
    # /define کوانتوم  ->  کوانتوم
    text = re.sub(r"^/(define|tarif|tozi?h)\s*", "", text, flags=re.IGNORECASE)
    # تعریف کوانتوم رو بده  ->  کوانتوم
    text = re.sub(r"^تعریف\s+", "", text)
    text = re.sub(r"\s*(رو|را)?\s*(بده|بگو|بنویس)\s*$", "", text)
    return text.strip() or text


def should_answer(update: Update) -> bool:
    msg = update.effective_message
    if not msg or not msg.text:
        return False
    if msg.from_user and msg.from_user.is_bot:
        return False
    # فقط صاحب ربات: اگر OWNER_ID تنظیم شده و فرستنده تو نیستی، جواب نده.
    if OWNER_ID_INT is not None:
        sender_id = update.effective_user.id if update.effective_user else None
        if sender_id != OWNER_ID_INT:
            return False
    if ANSWER_ALL:
        return True
    chat_type = update.effective_chat.type if update.effective_chat else "private"
    if chat_type == "private":
        return True
    text = msg.text.strip()
    # در گروه فقط وقتی جواب بده که صدا زده شده باشد
    if text.startswith(("/define", "/tarif", "/tozi")):
        return True
    if text.startswith(("تعریف", "توضیح بده", "توضیح", "ربات")):
        return True
    # ریپلای به ربات یا منشن ربات
    if msg.reply_to_message and msg.reply_to_message.from_user:
        if msg.reply_to_message.from_user.is_bot:
            return True
    entities = msg.entities or []
    for ent in entities:
        if ent.type == "mention":
            mention = text[ent.offset : ent.offset + ent.length]
            if mention.startswith("@"):
                return True
    return False


def split_text(text: str, limit: int = 4000) -> list:
    parts = []
    while len(text) > limit:
        cut = text.rfind("\n", 0, limit)
        if cut <= 0:
            cut = limit
        parts.append(text[:cut])
        text = text[cut:].lstrip()
    if text:
        parts.append(text)
    return parts


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(
        "سلام! من ربات ری‌استارت هستم. 🤖\n\n"
        "بنویس: تعریف کوانتوم رو بده\n"
        "یا: /define کوانتوم\n\n"
        "تو گروه هم همین‌طور صدا بزن، جواب می‌دم."
    )


async def myid_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user = update.effective_user
    chat = update.effective_chat
    msg = update.effective_message
    topic_id = getattr(msg, "message_thread_id", None)
    await update.message.reply_text(
        f"آیدی تو: {user.id if user else '-'}\n"
        f"چت: {chat.id if chat else '-'}\n"
        f"تاپیک: {topic_id if topic_id else '-'}\n\n"
        "این آیدی را در Railway بگذار:\n"
        "OWNER_ID=" + str(user.id if user else "")
    )


async def help_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(
        "دستورها:\n"
        "/define <موضوع> — تعریف چیزی را بده\n"
        "مثال: /define کوانتوم\n\n"
        "در چت خصوصی هر پیامی را جواب می‌دهم.\n"
        "در گروه فقط وقتی جواب می‌دهم که با «تعریف»، «/define» یا منشن صدا بزنی."
    )


async def define_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    topic = " ".join(context.args).strip() if context.args else ""
    if not topic:
        await update.message.reply_text("موضوع را هم بنویس. مثال: /define کوانتوم")
        return
    await answer_question(update, topic)


async def answer_question(update: Update, question: str) -> None:
    question = clean_question(question)
    if not question:
        return
    msg = update.effective_message
    try:
        thinking = await msg.reply_text("دارم فکر می‌کنم… ⏳")
    except Exception:
        thinking = None
    try:
        answer = ask_ai(question)
    except requests.HTTPError as e:
        logger.exception("AI HTTP error")
        detail = ""
        if e.response is not None:
            detail = e.response.text[:300]
        text = "خطا از سرویس هوش مصنوعی. کلید API را چک کن.\n" + detail
        if thinking:
            await thinking.edit_text(text[:4000])
        else:
            await msg.reply_text(text[:4000])
        return
    except Exception as e:  # noqa: BLE001 - show it to the user simply
        logger.exception("AI error")
        text = f"نتونستم جواب بدم: {e}"
        if thinking:
            await thinking.edit_text(text[:4000])
        else:
            await msg.reply_text(text[:4000])
        return

    parts = split_text(answer)
    if thinking:
        await thinking.edit_text(parts[0])
        for part in parts[1:]:
            await msg.reply_text(part)
    else:
        for part in parts:
            await msg.reply_text(part)


async def on_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not should_answer(update):
        return
    await answer_question(update, update.effective_message.text)


def main() -> int:
    if not TELEGRAM_TOKEN:
        print("خطا: TELEGRAM_BOT_TOKEN تنظیم نشده است.", file=sys.stderr)
        return 1
    if not GEMINI_API_KEY and not GROQ_API_KEY and not ANTHROPIC_API_KEY:
        print(
            "هشدار: نه GEMINI_API_KEY و نه GROQ_API_KEY و نه ANTHROPIC_API_KEY تنظیم نشده است. "
            "ربات بالا می‌آید ولی جواب نمی‌دهد تا یکی را بگذاری.",
            file=sys.stderr,
        )
    app = ApplicationBuilder().token(TELEGRAM_TOKEN).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("help", help_cmd))
    app.add_handler(CommandHandler("myid", myid_cmd))
    app.add_handler(CommandHandler(["define", "tarif", "tozi"], define_cmd))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, on_message))
    logger.info("ربات شروع شد. در حال گوش دادن به پیام‌ها…")
    app.run_polling(allowed_updates=Update.ALL_TYPES)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
