"""Scores the deployed model on the held-out test photos and lists its mistakes.

Run after train_food101.py, which caches the image features this script reads:

    python evaluate.py

It takes the trained final layer out of food_classifier_food101.tflite and
applies it to the cached features, so all test photos are scored in seconds.
The features come from the full-precision network, using the whole photo only;
the server uses the compressed network and also averages in a zoomed view.
"""
import os
from collections import Counter

import numpy as np
import tensorflow as tf

from train_food101 import CACHE_DIR, CONFIDENCE_THRESHOLD, load_khana, read_split

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "food_classifier_food101.tflite")
CLASSES_PATH = os.path.join(BASE_DIR, "food101_classes.txt")


def final_layer(n_classes):
    interpreter = tf.lite.Interpreter(MODEL_PATH)
    kernel = bias = None
    for tensor in interpreter.get_tensor_details():
        shape = tuple(tensor["shape"])
        if shape == (n_classes, 768) and tensor["dtype"] == np.int8:
            scales = tensor["quantization_parameters"]["scales"]
            kernel = interpreter.get_tensor(tensor["index"]).astype(np.float32) * scales[:, None]
        elif shape == (n_classes,) and tensor["dtype"] == np.float32:
            bias = interpreter.get_tensor(tensor["index"])
    if kernel is None or bias is None:
        raise RuntimeError("Final layer not found in the model file")
    return kernel, bias


def main():
    with open(CLASSES_PATH, encoding="utf-8") as f:
        classes = f.read().split()
    index = {c: i for i, c in enumerate(classes)}
    kernel, bias = final_layer(len(classes))

    def predict(feats):
        logits = feats.astype(np.float32) @ kernel.T + bias
        logits -= logits.max(1, keepdims=True)
        probs = np.exp(logits)
        return probs / probs.sum(1, keepdims=True)

    test_names = read_split()
    probs, truth = [], []
    for name in sorted(n for n in os.listdir(CACHE_DIR) if n.endswith(".npz")):
        chunk = np.load(os.path.join(CACHE_DIR, name))
        test = np.array([n in test_names for n in chunk["names"]])
        probs.append(predict(chunk["feats"][test]))
        truth += [index[n.split("/")[0]] for n in chunk["names"][test]]
    k_names, k_feats, k_split = load_khana()
    is_test = k_split == "test"
    sets = {
        "Food-101": (np.concatenate(probs), np.array(truth)),
        "Khana": (predict(k_feats[is_test, 0]), np.array([index[n] for n in k_names[is_test]])),
    }
    trained_on = Counter(k_names[k_split == "train"])

    for title, (p, y) in sets.items():
        best, top = p.argmax(1), p.max(1)
        hit = best == y
        top3 = (np.argsort(p, 1)[:, -3:] == y[:, None]).any(1)
        recall = {c: hit[y == c].mean() for c in np.unique(y)}
        print(f"\n== {title}: {len(y)} photos, {len(recall)} foods")
        print(f"top-1 {hit.mean():.1%}  top-3 {top3.mean():.1%}  average over foods {np.mean(list(recall.values())):.1%}")
        for threshold in (0.0, CONFIDENCE_THRESHOLD, 0.6, 0.8):
            kept = top >= threshold
            print(f"  threshold {threshold:.1f}: answers {kept.mean():.1%}, of those right {hit[kept].mean():.1%}")
        for low, high in ((0.4, 0.6), (0.6, 0.8), (0.8, 0.95), (0.95, 1.01)):
            band = (top >= low) & (top < high)
            print(f"  confidence {low:.2f}-{min(high, 1):.2f}: says {top[band].mean():.1%}, is right {hit[band].mean():.1%} ({band.sum()})")
        print("  weakest foods (20+ test photos):")
        for c, r in sorted(((c, r) for c, r in recall.items() if (y == c).sum() >= 20), key=lambda x: x[1])[:10]:
            wrong = Counter(best[(y == c) & ~hit]).most_common(2)
            print(f"    {classes[c]} {r:.0%} of {(y == c).sum()}; mistaken for", ", ".join(f"{classes[w]} ({n})" for w, n in wrong))
        pairs = Counter(tuple(sorted((classes[a], classes[b]))) for a, b in zip(y[~hit], best[~hit]))
        print("  most confused pairs:", "; ".join(f"{a} / {b} {n}" for (a, b), n in pairs.most_common(10)))

    p, y = sets["Khana"]
    hit = p.argmax(1) == y
    seen = np.array([trained_on[classes[c]] for c in y])
    shared = np.isin(y, sets["Food-101"][1])
    print("\n== Khana-only dishes by number of training photos")
    for low, high in ((0, 30), (30, 100), (100, 300), (300, 10**6)):
        band = (seen >= low) & (seen < high) & ~shared
        if band.any():
            print(f"  {low}-{high}: {len(np.unique(y[band]))} dishes, {band.sum()} test photos, right {hit[band].mean():.1%}")


if __name__ == "__main__":
    main()
