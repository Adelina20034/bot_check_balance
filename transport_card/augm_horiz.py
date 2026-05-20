import os
import random
import numpy as np
from PIL import Image, ImageFilter, ImageDraw, ImageFont
from torchvision import transforms

# ---------- настройки ----------
RAW_DIR = "../data/cards/hor"
OUT_DIR = "data/card_aug_horiz"
os.makedirs(OUT_DIR, exist_ok=True)

N_IMAGES = 2000

TARGET_H, TARGET_W = 720, 1280

NUM_X1_REL, NUM_Y1_REL = 0.65, 0.05
NUM_X2_REL, NUM_Y2_REL = 0.90, 0.10

FONT_PATH = "C:/Windows/Fonts/arial.ttf"
FONT_SIZE = 32

BG_PATCH_PATH = "bg_patch_horiz.png"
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
    """Накладываем патч фона и рисуем номер."""
    W, H = img.size
    x1 = int(NUM_X1_REL * W)
    y1 = int(NUM_Y1_REL * H)
    x2 = int(NUM_X2_REL * W)
    y2 = int(NUM_Y2_REL * H)

    patch_resized = bg_patch.resize((x2 - x1, y2 - y1))
    img.paste(patch_resized, (x1, y1))

    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype(FONT_PATH, FONT_SIZE)
    except Exception:
        font = ImageFont.load_default()

    bbox = draw.textbbox((0, 0), number, font=font)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]

    tx = x1 + (x2 - x1 - text_w) // 2
    ty = y1 + (y2 - y1 - text_h) // 2

    draw.text((tx, ty), number, font=font, fill=(0, 0, 0))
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
    assert raw_files, f"Положи горизонтальную карту в {RAW_DIR}"

    base_img = Image.open(os.path.join(RAW_DIR, raw_files[0])).convert("RGB")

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

    with open("labels_cards_horiz.txt", "w", encoding="utf-8") as f:
        for line in label_lines:
            f.write(line + "\n")

    print(f"Сгенерировано {len(label_lines)} горизонтальных карт в {OUT_DIR}")


if __name__ == "__main__":
    main()