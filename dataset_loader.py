# dataset_loader.py
import os
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms

MAX_AGE = 116.0  # UTKFace maximum age


class UTKFaceDataset(Dataset):
    """
    PyTorch Dataset for the UTKFace dataset.

    Filename format: <age>_<gender>_<race>_<timestamp>.jpg
        gender: 0 = Male, 1 = Female

    Args:
        root_dir  : Directory containing all .jpg images.
        transform : torchvision transform pipeline. If None, a sensible
                    default (resize + normalize) is applied.
        augment   : If True, apply training-time augmentations on top of
                    the base transform. Set False for validation/test.
    """

    TRAIN_AUGMENT = transforms.Compose([
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.RandomAffine(degrees=0, translate=(0.05, 0.05)),
        transforms.ColorJitter(brightness=0.2, contrast=0.2,
                               saturation=0.2, hue=0.05),
        transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0)),
    ])

    BASE_TRANSFORM = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406),
                             std=(0.229, 0.224, 0.225)),
    ])

    def __init__(self, root_dir: str, transform=None, augment: bool = False):
        self.root_dir = root_dir
        self.augment = augment
        self.image_files = [
            f for f in os.listdir(root_dir)
            if f.lower().endswith(".jpg")
        ]
        # Custom transform overrides BASE_TRANSFORM but NOT augmentation
        self.transform = transform if transform is not None else self.BASE_TRANSFORM

    def __len__(self) -> int:
        return len(self.image_files)

    def __getitem__(self, idx: int):
        img_name = self.image_files[idx]
        parts = img_name.split("_")
        try:
            age = float(parts[0])
            gender = int(parts[1])
            # Clamp age to valid range before normalizing
            age = max(0.0, min(age, MAX_AGE))
        except Exception:
            age, gender = 0.0, 0

        img_path = os.path.join(self.root_dir, img_name)
        image = Image.open(img_path).convert("RGB")

        # Apply augmentations first (PIL-based), then base transform (tensor)
        if self.augment:
            image = self.TRAIN_AUGMENT(image)

        image = self.transform(image)

        age_t = torch.tensor(age / MAX_AGE, dtype=torch.float32)   # normalized [0, 1]
        gender_t = torch.tensor(float(gender), dtype=torch.float32) # 0.0 or 1.0

        return image, age_t, gender_t
