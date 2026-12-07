"""Step 4 — transfer-learn EfficientNet-B0 to tell Adenoma from Hyperplastic.

Why these choices
  * ImageNet-pretrained backbone: only a few hundred labelled crops exist, far too
    few to train a CNN from scratch.
  * Class-weighted loss: adenomas and hyperplastic polyps are not balanced.
  * Model selection on adenoma recall (with balanced accuracy as tie-breaker):
    missing an adenoma (pre-cancerous) is worse than a false alarm, but recall
    alone would reward a model that calls everything "adenoma".

Output: weights/classifier_effnetb0.pth  = {"model", "classes", "epoch",
        "val_adenoma_recall", "val_balanced_acc"}  — the format app/inference.py loads.

    python training/train_classifier.py --data data/cls_crops
"""
import argparse
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

CLASSES = ["hyperplastic", "adenoma"]   # index order used by app/inference.py
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

train_tf = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
    transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(),
    transforms.RandomRotation(20),
    transforms.ColorJitter(0.2, 0.2, 0.1),
    transforms.ToTensor(), transforms.Normalize(MEAN, STD),
])
# must stay identical to _clf_tf in app/inference.py
eval_tf = transforms.Compose([
    transforms.ToTensor(),
    transforms.Resize(224), transforms.CenterCrop(224),
    transforms.Normalize(MEAN, STD),
])


def load(root, tf):
    ds = datasets.ImageFolder(root, transform=tf)
    # ImageFolder sorts folders alphabetically -> remap to CLASSES order
    remap = {ds.class_to_idx[c]: i for i, c in enumerate(CLASSES)}
    ds.target_transform = remap.__getitem__
    return ds


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    cm = torch.zeros(2, 2, dtype=torch.long)            # rows = true, cols = pred
    for x, y in loader:
        pred = model(x.to(device)).argmax(1).cpu()
        for t, p in zip(y, pred):
            cm[t, p] += 1
    recall = cm.diag().float() / cm.sum(1).clamp(min=1)
    return cm, recall[1].item(), recall.mean().item()    # adenoma recall, balanced acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/cls_crops", type=Path)
    ap.add_argument("--epochs", default=30, type=int)
    ap.add_argument("--lr", default=3e-4, type=float)
    ap.add_argument("--batch", default=32, type=int)
    ap.add_argument("--out", default="weights/classifier_effnetb0.pth")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)

    train_ds, val_ds = load(args.data / "train", train_tf), load(args.data / "val", eval_tf)
    train_dl = DataLoader(train_ds, args.batch, shuffle=True, num_workers=4)
    val_dl = DataLoader(val_ds, args.batch, num_workers=4)

    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(CLASSES))
    model.to(device)

    counts = torch.bincount(torch.tensor([train_ds.target_transform(t) for t in train_ds.targets]),
                            minlength=2).float()
    loss_fn = nn.CrossEntropyLoss(weight=(counts.sum() / (2 * counts)).to(device))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)

    best = (-1.0, -1.0)
    for epoch in range(args.epochs):
        model.train()
        for x, y in train_dl:
            opt.zero_grad()
            loss = loss_fn(model(x.to(device)), y.to(device))
            loss.backward()
            opt.step()
        sched.step()

        cm, ad_recall, bal_acc = evaluate(model, val_dl, device)
        print(f"epoch {epoch:2d}  loss {loss.item():.3f}  adenoma-recall {ad_recall:.3f}  "
              f"balanced-acc {bal_acc:.3f}  cm={cm.tolist()}")
        if (ad_recall, bal_acc) > best and bal_acc > 0.5:   # 0.5 = coin flip
            best = (ad_recall, bal_acc)
            torch.save({"model": model.state_dict(), "classes": CLASSES, "epoch": epoch,
                        "val_adenoma_recall": ad_recall, "val_balanced_acc": bal_acc}, args.out)
            print("  -> saved", args.out)


if __name__ == "__main__":
    main()
