import os
import time
import torch
from PIL import Image
from torchvision import transforms

from model import CaptchaCNN


def predict_captcha(image_path,
                    model_path="models/captcha_model_best.pth",
                    log_path="captcha_log.txt"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = CaptchaCNN().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    transform = transforms.Compose([
        transforms.Grayscale(),
        transforms.Resize((70, 220)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])

    img = Image.open(image_path).convert("RGB")
    img = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(img)                  # (1, 4, 10)
        pred = output.argmax(dim=2)[0]       # (4,)

    captcha_text = ''.join(str(d.item()) for d in pred)

    # логирование
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"{ts}\t{os.path.basename(image_path)}\t{captcha_text}\n"
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(line)

    return captcha_text


if __name__ == "__main__":
    path = "../data/captcha_real/test/0402.png"  # пример
    print(predict_captcha(path))