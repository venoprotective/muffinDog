import kagglehub, os
import torch
from torch.utils.data import DataLoader, Subset, random_split
from torchvision import transforms
from torchvision.datasets import ImageFolder
from settings import img_size, batch_size, seed

def get_loaders():
    #path and dir
    path = kagglehub.dataset_download("samuelcortinhas/muffin-vs-chihuahua-image-classification")
    train_dir = os.path.join(path, "train")
    test_dir  = os.path.join(path, "test")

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
    #folders
    base_train = ImageFolder(train_dir, transform=train_tf)
    base_val   = ImageFolder(train_dir, transform=test_tf)
    test_ds    = ImageFolder(test_dir,  transform=test_tf)
    #size
    val_size   = int(0.2 * len(base_train))
    train_size = len(base_train) - val_size
    #split
    tr_idx, vl_idx = random_split(
        range(len(base_train)),
        [train_size, val_size],
        generator=torch.Generator().manual_seed(seed),
    )
    #subset
    train_ds = Subset(base_train, tr_idx.indices)
    val_ds   = Subset(base_val,   vl_idx.indices)
    #dataloader
    common = dict(num_workers=4, pin_memory=True, persistent_workers=True)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  **common)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, **common)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False, **common)
    
    return train_loader, val_loader, test_loader, test_ds.classes