import os
import random
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF

class HandwriteDataset(Dataset):
    def __init__(self, img_dir, label_dir=None, size=(576, 576), is_train=True):
        """
        Args:
            img_dir (str): Path to the directory containing input images.
            label_dir (str, optional): Path to the directory containing label images.
            size (tuple): Target size (height, width) for resizing. 576 is divisible by 16.
            is_train (bool): Whether to apply data augmentation.
        """
        self.img_dir = img_dir
        self.label_dir = label_dir
        self.size = size
        self.is_train = is_train
        self.images = sorted([f for f in os.listdir(img_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_name = self.images[idx]
        img_path = os.path.join(self.img_dir, img_name)
        image = Image.open(img_path).convert("RGB")

        label = None
        if self.label_dir:
            # Construct label path. Input is .jpg, label is .png
            # We try to match the filename without extension
            base_name = os.path.splitext(img_name)[0]
            label_name = base_name + ".png"
            label_path = os.path.join(self.label_dir, label_name)
            
            if not os.path.exists(label_path):
                # Try jpg if png doesn't exist
                label_path = os.path.join(self.label_dir, base_name + ".jpg")
            
            if os.path.exists(label_path):
                label = Image.open(label_path).convert("RGB")
            else:
                raise FileNotFoundError(f"Label not found for {img_name}")

        # Apply transforms
        # Resize
        image = TF.resize(image, self.size)
        if label:
            label = TF.resize(label, self.size)

        # Data Augmentation for training
        if self.is_train and label:
            # Random horizontal flip
            if random.random() > 0.5:
                image = TF.hflip(image)
                label = TF.hflip(label)
            
            # Random vertical flip
            if random.random() > 0.5:
                image = TF.vflip(image)
                label = TF.vflip(label)
            
            # Random rotation (small angle)
            if random.random() > 0.5:
                angle = random.uniform(-10, 10)
                image = TF.rotate(image, angle)
                label = TF.rotate(label, angle)

        # To Tensor
        image = TF.to_tensor(image)
        if label:
            label = TF.to_tensor(label)

        if label is not None:
            return image, label
        return image, img_name
