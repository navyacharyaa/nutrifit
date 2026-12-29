"""Train the food classifier on Food-101 plus Indian dishes from Khana.

    python train_food101.py features   # Food-101: ~2 hours on CPU, resumable
    python train_food101.py khana      # Khana sample: ~30 min
    python train_food101.py train      # a few minutes

The Khana photos (khana.omkar.xyz) are for non-commercial research and
education only. The sample is huggingface.co/datasets/shuraimi/
khana_data_10percent_all_classes, saved as datasets/khana/khana_subset.zip.

Photos are read straight from datasets/food-101.tar.gz, so the archive never
has to be unpacked. "features" runs every photo through the CLIP network in
clip_backbone.py once and caches the result; "train" fits a classifier on top, scores
it on the official Food-101 test split, and writes the candidate model to
datasets/clip_features/candidate.tflite with its class list next to it.
Copy them over food_classifier_food101.tflite and food101_classes.txt to put
them into use, and give any new class an entry in food_model.NUTRITION_DB.
"""
import io
import os
import sys
import tarfile
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import tensorflow as tf
from PIL import Image

from clip_backbone import FEATURES, build_embed

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ARCHIVE = os.path.join(BASE_DIR, "datasets", "food-101.tar.gz")
CACHE_DIR = os.path.join(BASE_DIR, "datasets", "clip_features")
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


# Dishes to leave out, for example because there are too few photos of them
KHANA_EXCLUDED = set()


def make_embed():
    embed = build_embed()

    @tf.function(input_signature=[tf.TensorSpec((None, 224, 224, 3), tf.uint8)])
    def run(x):
        return embed(tf.cast(x, tf.float32) / 255.0)

    return run


def decode(data, zoom=1.0, mirror=False):
    img = Image.open(io.BytesIO(data))
    size = int(256 / zoom)
    img.draft("RGB", (size, size))  # fast JPEG downscale
    img = img.convert("RGB")
    if zoom < 1.0:
        width, height = img.size
        dx, dy = int(width * (1 - zoom) / 2), int(height * (1 - zoom) / 2)
        img = img.crop((dx, dy, width - dx, height - dy))
    pixels = np.asarray(img.resize((224, 224)), dtype=np.uint8)
    return pixels[:, ::-1] if mirror else pixels


def read_split():
    """Returns the official Food-101 test photo names."""
    path = os.path.join(CACHE_DIR, "test.txt")
    if not os.path.exists(path):
        with tarfile.open(ARCHIVE, "r|gz") as tar:
            for member in tar:
                if member.name == "food-101/meta/test.txt":
                    with open(path, "wb") as f:
                        f.write(tar.extractfile(member).read())
                    break
    with open(path, encoding="utf-8") as f:
        return set(f.read().split())


def variation(name, test_names):
    """Zooms and mirrors half the training photos; test photos stay as they are."""
    rng = np.random.RandomState(zlib.crc32(name.encode()))
    if name in test_names or rng.rand() < 0.5:
        return 1.0, False
    return rng.uniform(0.6, 1.0), rng.rand() < 0.5


def extract_features():
    os.makedirs(CACHE_DIR, exist_ok=True)
    embed = make_embed()
    test_names = read_split()

    def prepare(item):
        return decode(item[1], *variation(item[0], test_names))

    pool = ThreadPoolExecutor(4)
    started, done = time.time(), 0

    def flush(number, names, blobs):
        nonlocal done
        feats = []
        for i in range(0, len(blobs), BATCH):
            feats.append(embed(np.stack(list(pool.map(prepare, zip(names[i:i + BATCH], blobs[i:i + BATCH]))))).numpy())
        path = os.path.join(CACHE_DIR, f"chunk_{number:03d}.npz")
        np.savez(path + ".tmp.npz", names=np.array(names), feats=np.concatenate(feats).astype(np.float16))
        os.replace(path + ".tmp.npz", path)
        done += len(names)
        print(f"chunk {number}: {done} photos, {done / (time.time() - started):.0f}/s", flush=True)

    number, names, blobs = 0, [], []
    with tarfile.open(ARCHIVE, "r|gz") as tar:
        for member in tar:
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
    """Caches features for every Khana photo and a zoomed, mirrored copy."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    embed = make_embed()

    names, feats, started = [], [], time.time()
    with zipfile.ZipFile(KHANA_ZIP) as z:
        files = [i for i in z.namelist() if i.lower().endswith((".jpg", ".jpeg", ".png"))]
        for i in range(0, len(files), BATCH):
            photos = []
            for name in files[i:i + BATCH]:
                try:
                    data = z.read(name)
                    zoom = np.random.RandomState(zlib.crc32(name.encode())).uniform(0.6, 0.95)
                    photos.append((decode(data), decode(data, zoom, True)))
                    names.append(name)
                except OSError as e:
                    print("skipped unreadable photo", name, e)
            plain, varied = (np.stack(x) for x in zip(*photos))
            feats.append(np.stack([embed(plain).numpy(), embed(varied).numpy()], 1).astype(np.float16))
            if i % (BATCH * 20) == 0:
                print(f"{len(names)}/{len(files)} photos, {time.time() - started:.0f}s", flush=True)
    np.save(KHANA_CACHE, np.concatenate(feats))
    with open(KHANA_NAMES, "w", encoding="utf-8") as f:
        f.write("\n".join(names))
    print("KHANA COMPLETE", len(names), flush=True)


def khana_photos():
    """Returns every photo's path, its class name, and whether that dish is used."""
    with open(KHANA_NAMES, encoding="utf-8") as f:
        paths = np.array(f.read().split("\n"))
    names = [p.split("/")[-2].strip().lower().replace(" ", "_").replace("-", "_") for p in paths]
    names = np.array([KHANA_ALIASES.get(n, n) for n in names])
    return paths, names, ~np.isin(names, list(KHANA_EXCLUDED))


def load_khana():
    """Returns class names, features (photo, varied copy) and a train/val/test split."""
    _, names, keep = khana_photos()
    names, feats = names[keep], np.load(KHANA_CACHE)[keep]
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

    test_names = read_split()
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
        tf.keras.layers.Input((FEATURES,)),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dropout(0.4),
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

    # Weights are stored as 8-bit numbers to fit the server's memory and GitHub
    # The trained layer is written in as constants: left as Keras variables, the
    # converter drops its values and the saved file gives random answers.
    embed = build_embed()
    norm, _, dense = head.layers
    gamma, beta, mean, var = norm.get_weights()
    kernel, bias = dense.get_weights()
    scale = gamma / np.sqrt(var + norm.epsilon)
    kernel, bias = scale[:, None] * kernel, bias + (beta - mean * scale) @ kernel
    serve = tf.function(lambda x: tf.nn.softmax(tf.matmul(embed(x), tf.constant(kernel)) + bias),
                        input_signature=[tf.TensorSpec((1, 224, 224, 3), tf.float32)])
    converter = tf.lite.TFLiteConverter.from_concrete_functions([serve.get_concrete_function()])
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    model = converter.convert()

    # Check the file itself on real test photos before keeping it
    check = np.where(k_test)[0][::40]
    expected = head.predict(k_feats[check, 0], verbose=0)
    interpreter = tf.lite.Interpreter(model_content=model)
    interpreter.allocate_tensors()
    paths, _, keep = khana_photos()
    paths = paths[keep]
    agree = 0
    with zipfile.ZipFile(KHANA_ZIP) as archive:
        for i, want in zip(check, expected):
            pixels = np.asarray(decode(archive.read(paths[i])), np.float32)[None] / 255.0
            interpreter.set_tensor(interpreter.get_input_details()[0]["index"], pixels)
            interpreter.invoke()
            got = interpreter.get_tensor(interpreter.get_output_details()[0]["index"])[0]
            agree += int(got.argmax() == want.argmax())
    print(f"EXPORT CHECK: saved file agrees on {agree}/{len(check)} photos", flush=True)
    if agree < 0.9 * len(check):
        sys.exit("The converted model does not match the trained one; candidate not saved")
    with open(CANDIDATE_PATH, "wb") as f:
        f.write(model)
    with open(CANDIDATE_CLASSES, "w", encoding="utf-8") as f:
        f.write("\n".join(classes) + "\n")
    print("CANDIDATE SAVED", CANDIDATE_PATH, flush=True)


if __name__ == "__main__":
    steps = {"features": extract_features, "khana": extract_khana, "train": train}
    if len(sys.argv) != 2 or sys.argv[1] not in steps:
        sys.exit(__doc__)
    steps[sys.argv[1]]()
