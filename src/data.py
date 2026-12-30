from torchvision import datasets, transforms
from torch.utils.data import DataLoader

IMAGE_SIZE = 224

def build_loaders(data_dir="data", batch_size=24, num_workers=2):
    train_tfms = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.75, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(12),
        transforms.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.08),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    eval_tfms = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    train_ds = datasets.ImageFolder(f"{data_dir}/train", transform=train_tfms)
    val_ds = datasets.ImageFolder(f"{data_dir}/val", transform=eval_tfms)
    test_ds = datasets.ImageFolder(f"{data_dir}/test", transform=eval_tfms)
    if train_ds.classes != val_ds.classes or train_ds.classes != test_ds.classes:
        raise ValueError("Class folders must match in train, val and test.")
    if len(train_ds) == 0 or len(val_ds) == 0 or len(test_ds) == 0:
        raise ValueError("Dataset is empty. Add images to train/val/test class folders.")
    pin = __import__("torch").cuda.is_available()
    return (
        DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin),
        DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin),
        DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin),
        train_ds.classes
    )
