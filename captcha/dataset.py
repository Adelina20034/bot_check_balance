import os
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision.transforms import functional as TF
import cv2

class CaptchaDataset(Dataset):
    def __init__(self, root_dir, img_height=70, img_width=220, train=True):
        self.root_dir = root_dir
        self.files = [
            f for f in os.listdir(root_dir)
            if f.lower().endswith((".png", ".jpg", ".jpeg"))
        ]
        self.img_height = img_height
        self.img_width = img_width
        self.train = train  

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        fname = self.files[idx]
        path = os.path.join(self.root_dir, fname)

        # === вместо PIL: читаем через OpenCV и фильтруем шум ===
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise ValueError(f"Не удалось прочитать изображение: {path}")

        img = cv2.resize(img, (self.img_width, self.img_height))

        # медианный фильтр (УСТРАНЕНИЕ ШУМОВ)
        img = cv2.medianBlur(img, 3)

        # обратно в PIL, чтобы использовать TF
        img = Image.fromarray(img)

        # в тензор и нормализация как раньше
        img = TF.to_tensor(img)              # (1, H, W), 0..1
        img = TF.normalize(img, [0.5], [0.5])

        # метка из имени файла
        base = os.path.splitext(fname)[0]
        text = base.split("_")[0]
        if not text.isdigit():
            raise ValueError(f"Имя файла {fname} не является чисто числовой меткой")
        label = torch.tensor([int(c) for c in text], dtype=torch.long)

        return img, label