import argparse, json, random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from data import build_loaders
from model import build_model

def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def run_epoch(model, loader, criterion, optimizer, device, training):
    model.train(training)
    total_loss, preds, targets = 0.0, [], []
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        if training: optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
        total_loss += loss.item() * images.size(0)
        preds.extend(logits.argmax(1).detach().cpu().tolist())
        targets.extend(labels.detach().cpu().tolist())
    return total_loss / len(loader.dataset), accuracy_score(targets, preds), f1_score(targets, preds, average="macro"), targets, preds

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=24)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", default="models/best_model.pth")
    args = p.parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_dl, val_dl, test_dl, classes = build_loaders(args.data, args.batch_size)
    model = build_model(len(classes), pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = ReduceLROnPlateau(optimizer, mode="max", patience=2, factor=0.3)
    best_f1 = -1.0
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc, tr_f1, _, _ = run_epoch(model, train_dl, criterion, optimizer, device, True)
        va_loss, va_acc, va_f1, _, _ = run_epoch(model, val_dl, criterion, None, device, False)
        scheduler.step(va_f1)
        print(f"Epoch {epoch:02d}/{args.epochs} | train loss {tr_loss:.4f} acc {tr_acc:.3f} | val loss {va_loss:.4f} acc {va_acc:.3f} macro-F1 {va_f1:.3f}")
        if va_f1 > best_f1:
            best_f1 = va_f1
            torch.save({"state_dict": model.state_dict(), "classes": classes, "image_size": 224}, args.output)
            print(f"Saved best checkpoint: {args.output}")
    checkpoint = torch.load(args.output, map_location=device)
    model.load_state_dict(checkpoint["state_dict"])
    te_loss, te_acc, te_f1, y_true, y_pred = run_epoch(model, test_dl, criterion, None, device, False)
    print("\nTEST RESULTS (held-out test set)")
    print(f"loss={te_loss:.4f} accuracy={te_acc:.4f} macro_f1={te_f1:.4f}")
    print(classification_report(y_true, y_pred, target_names=classes, zero_division=0))
    Path("reports").mkdir(exist_ok=True)
    report = classification_report(y_true, y_pred, target_names=classes, output_dict=True, zero_division=0)
    with open("reports/test_metrics.json", "w") as f: json.dump(report, f, indent=2)
    np.savetxt("reports/confusion_matrix.csv", confusion_matrix(y_true, y_pred), delimiter=",", fmt="%d")
if __name__ == "__main__": main()
