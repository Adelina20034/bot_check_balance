import torch
import torch.nn as nn
import torch.nn.functional as F


class CaptchaCNN(nn.Module):
    """
    CNN для распознавания капчи фиксированной длины.
    Вход:  (B, 1, H, W)
    Выход: (B, num_chars, num_classes), у нас num_chars=4, num_classes=10 (цифры 0-9).
    """

    def __init__(self, img_height=70, img_width=220, num_chars=4, num_classes=10):
        super().__init__()

        self.num_chars = num_chars
        self.num_classes = num_classes

        # Сверточная часть: 4 блока Conv+BN+ReLU (+ MaxPool в первых трёх)
        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(1, 32, kernel_size=3, padding=1),  # 32 канала, каждый показывает, где в изображении найден определенный признак
            nn.BatchNorm2d(32), # Нормализуем 32 канала (ускоряет обучение)
            nn.ReLU(inplace=True), # Отрицательные значения → 0 (нелинейность)
            nn.MaxPool2d(2),   # 70x220 -> 35x110

            # Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),   # 35x110 -> 17x55

            # Block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),   # 17x55 -> 8x27

            # Block 4 (без доп. pooling, просто ещё свёртка)
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        
        # Автоматически считаем размер признаков после сверточной части
        with torch.no_grad():
            dummy = torch.zeros(1, 1, img_height, img_width)
            out = self.features(dummy)
            feat_dim = out.view(1, -1).shape[1]

        # Полносвязная классификационная "голова" Классификатор (полносвязные слои)
        self.classifier = nn.Sequential(
            nn.Dropout(0.3), # боремся с переобучением
            nn.Linear(feat_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, num_chars * num_classes),
        )

    def forward(self, x):
        # x: (B, 1, H, W)
        x = self.features(x)
        x = x.view(x.size(0), -1) # Каждое изображение теперь описывается вектором из 27,648 чисел. Эти числа кодируют, какие цифры и где были найдены.
        x = self.classifier(x)
        # (B, num_chars, num_classes) => (B, 4, 10)
        x = x.view(-1, self.num_chars, self.num_classes)
#       40 чисел подряд: [позиция1_цифра0, позиция1_цифра1, ..., позиция4_цифра9]

        return x