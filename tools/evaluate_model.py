"""Оценка чекпоинта на val/test: accuracy, macro-F1, weighted-F1, время инференса.

Читает датасет из структуры ImageFolder (data/<класс>/*.jpg), повторяет
разбиение и предобработку из notebooks/01_train_resnet18.ipynb.

Пример:
    python tools/evaluate_model.py --data ../train \
        --checkpoint resnet18-finetuned-v1.pt --size 256
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.model import load_model  # noqa: E402

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def stratified_split(files_by_class, val_frac=0.15, test_frac=0.15, seed=42):
    """Детерминированное стратифицированное разбиение (как в ноутбуке)."""
    rng = random.Random(seed)
    train, val, test = [], [], []
    for cls in sorted(files_by_class):
        files = list(files_by_class[cls])
        rng.shuffle(files)
        n = len(files)
        n_val = round(n * val_frac)
        n_test = round(n * test_frac)
        val += [(f, cls) for f in files[:n_val]]
        test += [(f, cls) for f in files[n_val:n_val + n_test]]
        train += [(f, cls) for f in files[n_val + n_test:]]
    return train, val, test


def f1_scores(y_true, y_pred, labels):
    tp = defaultdict(int)
    fp = defaultdict(int)
    fn = defaultdict(int)
    support = defaultdict(int)
    for t, p in zip(y_true, y_pred):
        support[t] += 1
        if t == p:
            tp[t] += 1
        else:
            fp[p] += 1
            fn[t] += 1
    f1 = {}
    for c in labels:
        prec = tp[c] / (tp[c] + fp[c]) if tp[c] + fp[c] else 0.0
        rec = tp[c] / (tp[c] + fn[c]) if tp[c] + fn[c] else 0.0
        f1[c] = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    macro = sum(f1.values()) / len(labels)
    weighted = sum(f1[c] * support[c] for c in labels) / max(1, sum(support.values()))
    return macro, weighted, f1


def predict_batch(model, tf, pairs, batch=16):
    ys, preds = [], []
    with torch.inference_mode():
        for i in range(0, len(pairs), batch):
            chunk = pairs[i:i + batch]
            x = torch.stack([tf(Image.open(f).convert("RGB")) for f, _ in chunk])
            preds += model(x).argmax(1).tolist()
            ys += [_label for _, _label in chunk]
    return ys, preds


def run_split(model, class_names, pairs, size, device="cpu"):
    tf = transforms.Compose([transforms.Resize((size, size)), transforms.ToTensor(),
                             transforms.Normalize(MEAN, STD)])
    t0 = time.perf_counter()
    y_true, y_idx = predict_batch(model, tf, pairs)
    elapsed = time.perf_counter() - t0
    y_pred = [class_names[i] for i in y_idx]
    y_idx_true = [class_names.index(y) for y in y_true]
    acc = sum(a == b for a, b in zip(y_idx, y_idx_true)) / len(y_idx)
    macro, weighted, per = f1_scores(y_true, y_pred, sorted(class_names))
    return {
        "n": len(y_true),
        "accuracy": acc,
        "macro_f1": macro,
        "weighted_f1": weighted,
        "per_class_f1": per,
        "ms_per_image": 1000 * elapsed / len(pairs),
        "confusion": _confusion(y_idx_true, y_idx, len(class_names)),
    }


def _confusion(y_true, y_pred, n):
    matrix = [[0] * n for _ in range(n)]
    for t, p in zip(y_true, y_pred):
        matrix[t][p] += 1
    return matrix


def print_confusion(matrix, labels):
    width = max(len(x) for x in labels) + 2
    header = " " * width + "".join(f"{i:>5}" for i in range(len(labels)))
    print(header)
    for i, row in enumerate(matrix):
        print(f"{i:>2} {labels[i]:<{width - 3}}" + "".join(f"{v:>5}" for v in row))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="папка с подпапками классов")
    parser.add_argument("--checkpoint", default="resnet18-finetuned-v1.pt")
    parser.add_argument("--size", type=int, default=256, help="размер входа модели")
    parser.add_argument("--json", dest="json_out", help="куда сохранить метрики")
    args = parser.parse_args()

    data_dir = Path(args.data)
    model, class_names = load_model(Path(args.checkpoint))
    class_names = sorted(class_names)
    files_by_class = {
        p.name: sorted(p.glob("*.jpg"))
        for p in sorted(data_dir.iterdir())
        if p.is_dir() and p.name in class_names
    }
    files_by_class = {k: v for k, v in files_by_class.items() if v}
    missing = [c for c in class_names if c not in files_by_class]
    if missing:
        raise SystemExit(f"в {data_dir} нет папок классов: {', '.join(missing)}")
    train, val, test = stratified_split(files_by_class)

    print(f"классов: {len(class_names)}, всего изображений: {sum(map(len, files_by_class.values()))}")
    print(f"train/val/test: {len(train)}/{len(val)}/{len(test)}\n")

    results = {"class_names": class_names, "size": args.size, "split": {
        "train": len(train), "val": len(val), "test": len(test)}}
    for split_name, pairs in (("val", val), ("test", test)):
        res = run_split(model, class_names, pairs, args.size)
        results[split_name] = res
        print(f"{split_name}: acc={res['accuracy']:.3f}  macro-F1={res['macro_f1']:.3f}  "
              f"weighted-F1={res['weighted_f1']:.3f}  {res['ms_per_image']:.1f} мс/изобр.")
        print("  confusion matrix (строки — истина, столбцы — предсказание):")
        print_confusion(res["confusion"], class_names)
        print()

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(results, ensure_ascii=False, indent=2),
                                       encoding="utf-8")
        print("метрики сохранены в", args.json_out)


if __name__ == "__main__":
    main()
