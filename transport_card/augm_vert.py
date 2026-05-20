import os
import random
import numpy as np
from PIL import Image, ImageFilter, ImageDraw, ImageFont, ImageOps
from torchvision import transforms

# ---------- настройки ----------
RAW_DIR = "../data/cards/vert"
OUT_DIR = "data/card_aug_vert"
os.makedirs(OUT_DIR, exist_ok=True)

N_IMAGES = 20

TARGET_H, TARGET_W = 1024, 768


NUM_X1_REL, NUM_Y1_REL = 0.77, 0.07
NUM_X2_REL, NUM_Y2_REL = 0.83, 0.33


FONT_PATH = "C:/Windows/Fonts/arial.ttf"
FONT_SIZE = 30

BG_PATCH_PATH = "bg_patch_vert.png"
# -------------------------------


def augment_colors_and_blur(img: Image.Image) -> Image.Image:
    """Яркость/контраст/blur/шум, БЕЗ поворота."""
    img = img.resize((TARGET_W, TARGET_H))

    color_jitter = transforms.ColorJitter(
        brightness=0.25,
        contrast=0.25,
        saturation=0.15,
        hue=0.03,
    )
    img = color_jitter(img)

    # Гауссов шум
    if random.random() < 0.4:
        arr = np.array(img, dtype=np.float32)
        noise = np.random.normal(0, random.uniform(2, 8), arr.shape)
        arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
        img = Image.fromarray(arr)

    # Размытие
    if random.random() < 0.3:
        img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.3, 1.0)))

    if random.random() < 0.3:
        import io
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=random.randint(60, 85))
        buf.seek(0)
        img = Image.open(buf).copy()

    return img


def draw_number(img: Image.Image, number: str, bg_patch: Image.Image) -> Image.Image:
    """Рисуем номер горизонтально, поворачиваем на 90° и вставляем в вертикальный ROI."""
    W, H = img.size
    x1 = int(NUM_X1_REL * W)
    y1 = int(NUM_Y1_REL * H)
    x2 = int(NUM_X2_REL * W)
    y2 = int(NUM_Y2_REL * H)

    box_w = x2 - x1
    box_h = y2 - y1

    # Патч фона
    patch_resized = bg_patch.resize((box_w, box_h))
    img.paste(patch_resized, (x1, y1))

    try:
        font = ImageFont.truetype(FONT_PATH, FONT_SIZE)
    except Exception:
        font = ImageFont.load_default()

    # Размер номера в горизонтальном виде
    tmp = Image.new("RGBA", (2000, 400), (0, 0, 0, 0))
    tmp_draw = ImageDraw.Draw(tmp)
    bbox = tmp_draw.textbbox((0, 0), number, font=font)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]

    pad_x, pad_y = 10, 10
    horiz_w = text_w + 2 * pad_x
    horiz_h = text_h + 2 * pad_y

    # Рисуем текст горизонтально
    horiz_img = Image.new("RGBA", (horiz_w, horiz_h), (0, 0, 0, 0))
    horiz_draw = ImageDraw.Draw(horiz_img)
    horiz_draw.text((pad_x, pad_y), number, font=font, fill=(0, 0, 0, 255))

    # Поворачиваем на 90° вправо (по часовой)
    rotated = horiz_img.rotate(-90, expand=True)
    rot_w, rot_h = rotated.size

    # Вписываем в ROI
    scale = min(box_w / rot_w, box_h / rot_h, 1.0)
    new_w = int(rot_w * scale)
    new_h = int(rot_h * scale)
    rotated_resized = rotated.resize((new_w, new_h), resample=Image.BICUBIC)

    paste_x = x1 + (box_w - new_w) // 2
    paste_y = y1 + (box_h - new_h) // 2

    img.paste(rotated_resized, (paste_x, paste_y), rotated_resized)
    return img


def random_card_number(length: int = 10) -> str:
    """Казанская транспортная карта — 10 цифр."""
    return ''.join(random.choice("0123456789") for _ in range(length))


def main():

    bg_patch = Image.open(BG_PATCH_PATH).convert("RGB")

    raw_files = [
        f for f in os.listdir(RAW_DIR)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ]
    assert raw_files, f"Положи вертикальную карту в {RAW_DIR}"

    base_img = Image.open(os.path.join(RAW_DIR, raw_files[0]))
    base_img = ImageOps.exif_transpose(base_img)
    base_img = base_img.convert("RGB")

    print("Размер base_img:", base_img.size)

    label_lines = []
    for i in range(N_IMAGES):
        img_bg = augment_colors_and_blur(base_img.copy())

        number = random_card_number()

        img_with_num = draw_number(img_bg, number, bg_patch)

        # угол ±3°
        angle = random.uniform(-3, 3)
        img_final = img_with_num.rotate(angle, expand=False, fillcolor=(255, 255, 255))


        out_fname = f"{i:04d}_{number}.jpg"
        out_path = os.path.join(OUT_DIR, out_fname)
        img_final.save(out_path, quality=95)

        label_lines.append(f"{out_fname} {number}")

    with open("labels_cards_vert.txt", "w", encoding="utf-8") as f:
        for line in label_lines:
            f.write(line + "\n")

    print(f"Сгенерировано {len(label_lines)} вертикальных карт в {OUT_DIR}")


if __name__ == "__main__":
    main()