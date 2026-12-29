"""Train the food classifier on Food-101 plus Indian dishes from Khana.

    python train_food101.py features   # Food-101: ~30 min on CPU, resumable
    python train_food101.py khana      # Khana sample: ~10 min
    python train_food101.py train      # a few minutes

The Khana photos (khana.omkar.xyz) are for non-commercial research and
education only. The sample is huggingface.co/datasets/shuraimi/
khana_data_10percent_all_classes, saved as datasets/khana/khana_subset.zip.

Photos are read straight from datasets/food-101.tar.gz, so the archive never
has to be unpacked. "features" runs every photo through MobileNetV2 (ImageNet
weights) once and caches the result; "train" fits a classifier on top, scores
it on the official Food-101 test split, and writes the candidate model to
datasets/food101_features/candidate.tflite with its class list next to it.
Copy them over food_classifier_food101.tflite and food101_classes.txt to put
them into use, and give any new class an entry in food_model.NUTRITION_DB.
"""
import io
import os
import sys
import tarfile
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import tensorflow as tf
from PIL import Image

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ARCHIVE = os.path.join(BASE_DIR, "datasets", "food-101.tar.gz")
CACHE_DIR = os.path.join(BASE_DIR, "datasets", "food101_features")
KHANA_ZIP = os.path.join(BASE_DIR, "datasets", "khana", "khana_subset.zip")
KHANA_CACHE = os.path.join(CACHE_DIR, "khana.npy")
KHANA_NAMES = os.path.join(CACHE_DIR, "khana_names.txt")
CANDIDATE_CLASSES = os.path.join(CACHE_DIR, "candidate_classes.txt")
CANDIDATE_PATH = os.path.join(CACHE_DIR, "candidate.tflite")

CHUNK = 2048
BATCH = 64
CONFIDENCE_THRESHOLD = 0.40  # keep in step with food_model.py

# Khana dishes that Food-101 already has under another name
KHANA_ALIASES = {
    "margherita_pizza": "pizza",
    "pepperoni_pizza": "pizza",
    "chicken_pizza": "pizza",
    "paneer_pizza": "pizza",
}


# Dishes with under 30 photos in the sample that were recognised less than 40%
# of the time. Remove a name here once there are more photos of it.
KHANA_EXCLUDED = {
    "aloo_methi", "amritsari_kulcha", "balushahi", "boondi_laddu", "chivda", "gujhia",
    "moong_dal_halwa", "murukku", "neer_dosa", "onion_pakoda", "patrode",
}


def build_base():
    return tf.keras.applications.MobileNetV2(
        input_shape=(224, 224, 3), include_top=False, weights="imagenet", pooling="avg")


def decode(data):
    img = Image.open(io.BytesIO(data))
    img.draft("RGB", (256, 256))  # fast JPEG downscale
    return np.asarray(img.convert("RGB").resize((224, 224)), dtype=np.uint8)


def extract_features():
    os.makedirs(CACHE_DIR, exist_ok=True)
    base = build_base()

    @tf.function(input_signature=[tf.TensorSpec((None, 224, 224, 3), tf.uint8)])
    def embed(x):
        return base(tf.cast(x, tf.float32) / 127.5 - 1.0, training=False)

    pool = ThreadPoolExecutor(4)
    started, done = time.time(), 0

    def flush(number, names, blobs):
        nonlocal done
        feats = []
        for i in range(0, len(blobs), BATCH):
            feats.append(embed(np.stack(list(pool.map(decode, blobs[i:i + BATCH])))).numpy())
        path = os.path.join(CACHE_DIR, f"chunk_{number:03d}.npz")
        np.savez(path + ".tmp.npz", names=np.array(names), feats=np.concatenate(feats).astype(np.float16))
        os.replace(path + ".tmp.npz", path)
        done += len(names)
        print(f"chunk {number}: {done} photos, {done / (time.time() - started):.0f}/s", flush=True)

    number, names, blobs = 0, [], []
    with tarfile.open(ARCHIVE, "r|gz") as tar:
        for member in tar:
            if member.name in ("food-101/meta/train.txt", "food-101/meta/test.txt"):
                with open(os.path.join(CACHE_DIR, os.path.basename(member.name)), "wb") as f:
                    f.write(tar.extractfile(member).read())
            if not (member.isfile() and member.name.startswith("food-101/images/")
                    and member.name.endswith(".jpg")):
                continue
            names.append(member.name[len("food-101/images/"):-len(".jpg")])
            # Chunks finished by an earlier run are skipped
            cached = os.path.exists(os.path.join(CACHE_DIR, f"chunk_{number:03d}.npz"))
            if not cached:
                blobs.append(tar.extractfile(member).read())
            if len(names) == CHUNK:
                if not cached:
                    flush(number, names, blobs)
                number, names, blobs = number + 1, [], []
    if names and blobs:
        flush(number, names, blobs)
    print("FEATURES COMPLETE", flush=True)


def extract_khana():
    """Caches features for every Khana photo and its mirror image."""
    base = build_base()

    @tf.function(input_signature=[tf.TensorSpec((None, 224, 224, 3), tf.uint8)])
    def embed(x):
        return base(tf.cast(x, tf.float32) / 127.5 - 1.0, training=False)

    names, feats, started = [], [], time.time()
    with zipfile.ZipFile(KHANA_ZIP) as z:
        files = [i for i in z.namelist() if i.lower().endswith((".jpg", ".jpeg", ".png"))]
        for i in range(0, len(files), BATCH):
            photos = []
            for name in files[i:i + BATCH]:
                try:
                    photos.append(decode(z.read(name)))
                    names.append(name)
                except OSError as e:
                    print("skipped unreadable photo", name, e)
            x = np.stack(photos)
            feats.append(np.stack([embed(x).numpy(), embed(x[:, :, ::-1]).numpy()], 1).astype(np.float16))
            if i % (BATCH * 20) == 0:
                print(f"{len(names)}/{len(files)} photos, {time.time() - started:.0f}s", flush=True)
    np.save(KHANA_CACHE, np.concatenate(feats))
    with open(KHANA_NAMES, "w", encoding="utf-8") as f:
        f.write("\n".join(names))
    print("KHANA COMPLETE", len(names), flush=True)


def load_khana():
    """Returns class names, features (photo, mirrored) and a train/val/test split."""
    feats = np.load(KHANA_CACHE)
    with open(KHANA_NAMES, encoding="utf-8") as f:
        folders = [line.split("/")[-2] for line in f.read().split("\n")]
    names = [f.strip().lower().replace(" ", "_").replace("-", "_") for f in folders]
    names = np.array([KHANA_ALIASES.get(n, n) for n in names])
    keep = ~np.isin(names, list(KHANA_EXCLUDED))
    names, feats = names[keep], feats[keep]
    draw = np.random.RandomState(42).rand(len(names))
    split = np.where(draw < 0.25, "test", np.where(draw < 0.32, "val", "train")).astype("<U7")
    # Web photos repeat: drop training photos that are near-copies of held-out ones
    unit = feats[:, 0].astype(np.float32)
    unit /= np.linalg.norm(unit, axis=1, keepdims=True)
    held = split != "train"
    mirrored = feats[:, 1].astype(np.float32)
    mirrored /= np.linalg.norm(mirrored, axis=1, keepdims=True)
    copy = ~held & (np.maximum((unit @ unit[held].T).max(1), (mirrored @ unit[held].T).max(1)) > 0.95)
    split[copy] = "dropped"
    print("khana split", dict(zip(*np.unique(split, return_counts=True))), flush=True)
    return names, feats, split


def report(title, probs, truth):
    best = probs.argmax(1)
    top3 = (np.argsort(probs, 1)[:, -3:] == truth[:, None]).any(1)
    known = probs.max(1) >= CONFIDENCE_THRESHOLD
    print(f"TEST {title}: n {len(truth)}  top-1 {(best == truth).mean():.3f}  top-3 {top3.mean():.3f}  "
          f"answered {known.mean():.3f}, of those correct {(best == truth)[known].mean():.3f}", flush=True)
    return best


def train():
    tf.keras.utils.set_random_seed(42)
    chunks = [np.load(os.path.join(CACHE_DIR, n)) for n in sorted(os.listdir(CACHE_DIR)) if n.endswith(".npz")]
    names = np.concatenate([c["names"] for c in chunks])
    feats = np.concatenate([c["feats"] for c in chunks])
    food = np.array([n.split("/")[0] for n in names])
    k_names, k_feats, k_split = load_khana()
    classes = sorted(set(food) | set(k_names))
    index = {c: i for i, c in enumerate(classes)}
    labels = np.array([index[n] for n in food])
    k_labels = np.array([index[n] for n in k_names])
    print(f"{len(classes)} classes, {len(set(k_names) - set(food))} new", flush=True)

    with open(os.path.join(CACHE_DIR, "test.txt"), encoding="utf-8") as f:
        test_names = set(f.read().split())
    is_test = np.array([n in test_names for n in names])
    # Early stopping uses a slice of the training split, never the test split
    is_val = ~is_test & (np.random.RandomState(42).rand(len(names)) < 0.08)
    is_train = ~is_test & ~is_val
    k_train, k_val, k_test = (k_split == n for n in ("train", "val", "test"))
    x_train = np.concatenate([feats[is_train], k_feats[k_train, 0], k_feats[k_train, 1]])
    y_train = np.concatenate([labels[is_train], k_labels[k_train], k_labels[k_train]])
    x_val = np.concatenate([feats[is_val], k_feats[k_val, 0]])
    y_val = np.concatenate([labels[is_val], k_labels[k_val]])
    print(f"train {len(y_train)}  val {len(y_val)}", flush=True)
    # New dishes have far fewer photos, so weight them up part of the way
    counts = np.bincount(y_train, minlength=len(classes))
    weights = np.sqrt(counts.max() / counts)
    order = np.random.RandomState(42).permutation(len(y_train))
    x_train, y_train = x_train[order], y_train[order]

    head = tf.keras.Sequential([
        tf.keras.layers.Input((feats.shape[1],)),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(768, activation="relu"),
        tf.keras.layers.Dropout(0.5),
        tf.keras.layers.Dense(len(classes), activation="softmax"),
    ])
    head.compile(tf.keras.optimizers.Adam(1e-3), "sparse_categorical_crossentropy", metrics=["accuracy"])
    head.fit(x_train, y_train, validation_data=(x_val, y_val), class_weight=dict(enumerate(weights)),
             batch_size=256, epochs=40, verbose=2, callbacks=[
                 tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=2),
                 tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)])

    report("Food-101", head.predict(feats[is_test], batch_size=1024, verbose=0), labels[is_test])
    truth = k_labels[k_test]
    best = report("Khana", head.predict(k_feats[k_test, 0], batch_size=1024, verbose=0), truth)
    print("KHANA per dish (correct/tested, wrongly named):")
    for c in np.unique(truth):
        hit = (best[truth == c] == c).sum()
        print(f"KHANA {classes[c]}: {hit}/{(truth == c).sum()}, {((best == c) & (truth != c)).sum()}")

    # The server sends pixels in [0, 1]; MobileNetV2 expects [-1, 1]
    inputs = tf.keras.layers.Input((224, 224, 3))
    x = tf.keras.layers.Rescaling(2.0, offset=-1.0)(inputs)
    model = tf.keras.Model(inputs, head(build_base()(x, training=False), training=False))
    with open(CANDIDATE_PATH, "wb") as f:
        f.write(tf.lite.TFLiteConverter.from_keras_model(model).convert())
    with open(CANDIDATE_CLASSES, "w", encoding="utf-8") as f:
        f.write("\n".join(classes) + "\n")
    print("CANDIDATE SAVED", CANDIDATE_PATH, flush=True)


if __name__ == "__main__":
    steps = {"features": extract_features, "khana": extract_khana, "train": train}
    if len(sys.argv) != 2 or sys.argv[1] not in steps:
        sys.exit(__doc__)
    steps[sys.argv[1]]()
