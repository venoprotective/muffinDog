import kagglehub
import os
from settings import img_size, batch_size, seed
import torch
from torch.utils.data import DataLoader, random_split
from torchvision import transforms
from torchvision.datasets import ImageFolder

# Download latest version
path = kagglehub.dataset_download("samuelcortinhas/muffin-vs-chihuahua-image-classification")

# print("Path to dataset files:", path)

#transform
train_tf = transforms.Compose([
    transforms.Resize((img_size, img_size)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std =[0.229, 0.224, 0.225])
])

test_tf = transforms.Compose([
    transforms.Resize((img_size, img_size)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std =[0.229, 0.224, 0.225])
])

#path to dir
train_dir = os.path.join(path, "train")
test_dir = os.path.join(path, "test")

#dataset for dataloader
test_image_folder = ImageFolder(test_dir, transform=test_tf)

train_img_folder = ImageFolder(train_dir, transform=train_tf)
val_img_folder = ImageFolder(train_dir, transform=test_tf)

val_size = int(0.2 * len(train_img_folder))
train_size = len(train_img_folder) - val_size

train_dataset, val_indices = random_split(
    range(len(train_img_folder)),
    [train_size, val_size],
    generator=torch.Generator().manual_seed(seed)
)

from torch.utils.data import Subset
train_dataset = Subset(train_img_folder, train_dataset.indices)
val_dataset = Subset(val_img_folder, val_indices.indices)

#dataloader
train_loader = DataLoader(
    dataset=train_dataset, 
    batch_size=batch_size, 
    shuffle=True
    )
val_loader = DataLoader(
    dataset=val_dataset,
    batch_size=batch_size, 
    shuffle=False
    )
test_loader = DataLoader(
    dataset=test_image_folder, 
    batch_size=batch_size, 
    shuffle=False
    )