import asyncio
import logging
import os
from dotenv import load_dotenv

from aiogram import Bot, Dispatcher, F
from aiogram.enums import ParseMode
from aiogram.filters import CommandStart
from aiogram.types import Message
from aiogram.client.default import DefaultBotProperties
from aiogram.client.session.aiohttp import AiohttpSession

from check_balance import check_balance
from transport_card.test_real import load_detector, recognize_card_yolo


load_dotenv()
BOT_TOKEN = os.getenv("BOT_TOKEN")

dp = Dispatcher()

# грузим YOLO один раз при старте
DETECTOR = load_detector()


@dp.message(CommandStart())
async def cmd_start(message: Message):
    await message.answer(
        "Привет! Отправь фото транспортной карты, я попробую распознать номер "
        "и проверить баланс.\n"
        "Или отправь сразу номер карты)"
    )

# Принимаем файл (документ) с картой
@dp.message(F.document)
async def handle_document(message: Message):
    if DETECTOR is None:
        await message.answer("❌ Детектор карты не загружен, не могу распознать номер.")
        return

    doc = message.document

    # проверка типа файла
    if not (doc.mime_type and doc.mime_type.startswith("image/")):
        await message.answer("Пожалуйста, отправь карту как изображение (фото/скан) или как фото.")
        return

    file = await message.bot.get_file(doc.file_id)
    file_path = file.file_path

    save_dir = "photos"
    os.makedirs(save_dir, exist_ok=True)
    local_path = os.path.join(save_dir, f"{doc.file_id}.jpg")
    print("BOT LOCAL PATH (document):", local_path)
    await message.bot.download_file(file_path, destination=local_path)

    await message.answer("📂 Фото получил, распознаю номер карты...")

    card_number = recognize_card_yolo(local_path, detector=DETECTOR, debug=False)
    print("BOT OCR RESULT (document):", card_number)

    if not card_number:
        await message.answer(
            "❌ Не смог распознать номер карты из файла.\n"
            "Попробуй сделать скан/фото четче или введи номер текстом."
        )
        return

    await message.answer(
        f"🏷️ Я распознал номер карты как: <code>{card_number}</code>\n"
        f"Пробую получить баланс..."
    )

    try:
        balance = check_balance(card_number)
        await message.answer(f"💰 Баланс по карте {card_number}:\n{balance}")
    except Exception as e:
        logging.exception("Ошибка в check_balance (document):")
        await message.answer("❌ Не удалось получить баланс, попробуй позже.")


# Принимаем фото карты
@dp.message(F.photo)
async def handle_photo(message: Message):
    if DETECTOR is None:
        await message.answer("❌ Детектор карты не загружен, не могу распознать номер.")
        return

    # Берём самое большое по размеру фото
    photo = message.photo[-1]
    file = await message.bot.get_file(photo.file_id)
    file_path = file.file_path

    # Сохраняем фото локально
    save_dir = "photos"
    os.makedirs(save_dir, exist_ok=True)
    local_path = os.path.join(save_dir, f"{photo.file_id}.jpg")
    print("BOT LOCAL PATH:", local_path)
    await message.bot.download_file(file_path, destination=local_path)

    await message.answer("📷 Фото получил, распознаю номер карты...")

    # Распознаём номер через YOLO + Tesseract (с debug, чтобы сравнить с test_real.py)
    card_number = recognize_card_yolo(local_path, detector=DETECTOR, debug=True)
    print("BOT OCR RESULT:", card_number)

    if not card_number:
        await message.answer(
            "❌ Не смог распознать номер карты с фотографии.\n"
            "Попробуй сделать фото чётче или отправь номер текстом."
        )
        return

    await message.answer(
        f"🏷️ Я распознал номер карты как: <code>{card_number}</code>\n"
        f"Пробую получить баланс..."
    )

    # Вызываем Selenium-функцию check_balance (как раньше)
    try:
        balance = check_balance(card_number)
        await message.answer(f"Баланс по карте {card_number}:\n{balance}")
    except Exception as e:
        logging.exception("Ошибка в check_balance:")
        await message.answer("❌ Не удалось получить баланс, попробуй позже.")


# Дополнительно: вариант "ввести номер вручную"
@dp.message(F.text)
async def handle_card_text(message: Message):
    text = message.text.strip()

    if not text.isdigit() or len(text) < 10:
        await message.answer("Пожалуйста, отправь номер карты цифрами (обычно 10 цифр).")
        return

    card_number = text
    await message.answer("🔍 Проверяю баланс, подожди немного...")

    try:
        balance = check_balance(card_number)
        await message.answer(f"Баланс по карте {card_number}:\n{balance}")
    except Exception as e:
        logging.exception("Ошибка в check_balance:")
        await message.answer("❌ Не удалось получить баланс, попробуй позже.")


async def main():
    logging.basicConfig(level=logging.INFO)

    # Если тебе нужен прокси для Telegram
    session = AiohttpSession(proxy="socks5://127.0.0.1:2080")
    bot = Bot(
        token=BOT_TOKEN,
        session=session,
        default=DefaultBotProperties(parse_mode=ParseMode.HTML),
    )

    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())