"""Train the food classifier on the real Food-101 photos.

    python train_food101.py features   # ~30 min on CPU, resumable
    python train_food101.py train      # a few minutes

Photos are read straight from datasets/food-101.tar.gz, so the archive never
has to be unpacked. "features" runs every photo through MobileNetV2 (ImageNet
weights) once and caches the result; "train" fits a classifier on top, scores
it on the official Food-101 test split, and writes the candidate model to
datasets/food101_features/candidate.tflite. Copy that over
food_classifier_food101.tflite to put it into use.
"""
import io
import os
import sys
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import tensorflow as tf
from PIL import Image

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ARCHIVE = os.path.join(BASE_DIR, "datasets", "food-101.tar.gz")
CLASSES_PATH = os.path.join(BASE_DIR, "food101_classes.txt")
CACHE_DIR = os.path.join(BASE_DIR, "datasets", "food101_features")
CANDIDATE_PATH = os.path.join(CACHE_DIR, "candidate.tflite")

CHUNK = 2048
BATCH = 64
CONFIDENCE_THRESHOLD = 0.40  # keep in step with food_model.py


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


def train():
    tf.keras.utils.set_random_seed(42)
    with open(CLASSES_PATH, encoding="utf-8") as f:
        classes = [line.strip() for line in f if line.strip()]
    chunks = [np.load(os.path.join(CACHE_DIR, n)) for n in sorted(os.listdir(CACHE_DIR)) if n.endswith(".npz")]
    names = np.concatenate([c["names"] for c in chunks])
    feats = np.concatenate([c["feats"] for c in chunks])
    index = {c: i for i, c in enumerate(classes)}
    labels = np.array([index[n.split("/")[0]] for n in names])

    with open(os.path.join(CACHE_DIR, "test.txt"), encoding="utf-8") as f:
        test_names = set(f.read().split())
    is_test = np.array([n in test_names for n in names])
    # Early stopping uses a slice of the training split, never the test split
    is_val = ~is_test & (np.random.RandomState(42).rand(len(names)) < 0.08)
    is_train = ~is_test & ~is_val
    print(f"train {is_train.sum()}  val {is_val.sum()}  test {is_test.sum()}", flush=True)

    head = tf.keras.Sequential([
        tf.keras.layers.Input((feats.shape[1],)),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(768, activation="relu"),
        tf.keras.layers.Dropout(0.5),
        tf.keras.layers.Dense(len(classes), activation="softmax"),
    ])
    head.compile(tf.keras.optimizers.Adam(1e-3), "sparse_categorical_crossentropy", metrics=["accuracy"])
    head.fit(feats[is_train], labels[is_train], validation_data=(feats[is_val], labels[is_val]),
             batch_size=256, epochs=40, verbose=2, callbacks=[
                 tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=2),
                 tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)])

    probs = head.predict(feats[is_test], batch_size=1024, verbose=0)
    truth, best = labels[is_test], probs.argmax(1)
    top3 = (np.argsort(probs, 1)[:, -3:] == truth[:, None]).any(1)
    known = probs.max(1) >= CONFIDENCE_THRESHOLD
    print(f"TEST top-1 {(best == truth).mean():.3f}  top-3 {top3.mean():.3f}")
    print(f"TEST answered {known.mean():.3f}, of those correct {(best == truth)[known].mean():.3f}")

    # The server sends pixels in [0, 1]; MobileNetV2 expects [-1, 1]
    inputs = tf.keras.layers.Input((224, 224, 3))
    x = tf.keras.layers.Rescaling(2.0, offset=-1.0)(inputs)
    model = tf.keras.Model(inputs, head(build_base()(x, training=False), training=False))
    with open(CANDIDATE_PATH, "wb") as f:
        f.write(tf.lite.TFLiteConverter.from_keras_model(model).convert())
    print("CANDIDATE SAVED", CANDIDATE_PATH, flush=True)


if __name__ == "__main__":
    steps = {"features": extract_features, "train": train}
    if len(sys.argv) != 2 or sys.argv[1] not in steps:
        sys.exit(__doc__)
    steps[sys.argv[1]]()
