import os
import threading
import numpy as np
from PIL import Image, ImageOps

# The server only needs to run the model, so it uses the small LiteRT runtime:
# full TensorFlow does not fit comfortably in a 512 MB Render instance.
try:
    from ai_edge_litert.interpreter import Interpreter
except ImportError:
    # Development machines that already have TensorFlow installed
    import tensorflow as tf
    Interpreter = tf.lite.Interpreter

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "food_classifier_food101.tflite")
CLASSES_PATH = os.path.join(BASE_DIR, "food101_classes.txt")

# Configurable Unknown / OOD Confidence Threshold
CONFIDENCE_THRESHOLD = 0.40

# Each photo is judged whole and zoomed in on the middle, and the results are
# averaged. This helps when the food only fills part of a phone photo.
VIEW_SCALES = (1.0, 0.6)

print("=" * 60)
print("Loading NutriFit AI Model & Classes...")
print("=" * 60)

# Load the model at startup. If this fails, let the server fail to start so the
# real error shows up in the deploy logs.
interpreter = Interpreter(model_path=MODEL_PATH, num_threads=1)
interpreter.allocate_tensors()
INPUT_DETAILS = interpreter.get_input_details()[0]
OUTPUT_DETAILS = interpreter.get_output_details()[0]
# An interpreter is not thread-safe, and Flask serves requests in threads.
interpreter_lock = threading.Lock()
print(f"Model loaded successfully from {MODEL_PATH}")


def run_model(img_batch):
    """Returns the class probabilities for one preprocessed image batch."""
    with interpreter_lock:
        interpreter.set_tensor(INPUT_DETAILS["index"], img_batch)
        interpreter.invoke()
        return interpreter.get_tensor(OUTPUT_DETAILS["index"])[0]


FOOD_CLASSES = []
if os.path.exists(CLASSES_PATH):
    with open(CLASSES_PATH, "r", encoding="utf-8") as f:
        FOOD_CLASSES = [line.strip() for line in f if line.strip()]
    print(f"Loaded {len(FOOD_CLASSES)} classes from {CLASSES_PATH}")
else:
    print("WARNING: Classes file not found at", CLASSES_PATH)

num_outputs = int(OUTPUT_DETAILS["shape"][-1])
if FOOD_CLASSES and num_outputs != len(FOOD_CLASSES):
    print(f"CRITICAL WARNING: Model output classes ({num_outputs}) mismatch with {CLASSES_PATH} ({len(FOOD_CLASSES)})")

# ------------------------------------------------------------
# NUTRITION DATABASE (per 100g approximate)
# ------------------------------------------------------------
NUTRITION_DB = {
    "apple_pie": {"calories": 237, "protein": 1.9, "carbs": 34.0, "fat": 11.0},
    "baby_back_ribs": {"calories": 320, "protein": 24.0, "carbs": 0.0, "fat": 25.0},
    "baklava": {"calories": 428, "protein": 6.8, "carbs": 53.0, "fat": 23.0},
    "banana": {"calories": 89, "protein": 1.1, "carbs": 22.8, "fat": 0.3},
    "beef_carpaccio": {"calories": 170, "protein": 20.0, "carbs": 1.0, "fat": 10.0},
    "beef_tartare": {"calories": 210, "protein": 19.0, "carbs": 2.0, "fat": 14.0},
    "beet_salad": {"calories": 120, "protein": 2.5, "carbs": 11.0, "fat": 7.5},
    "beignets": {"calories": 390, "protein": 7.0, "carbs": 48.0, "fat": 19.0},
    "bibimbap": {"calories": 170, "protein": 6.5, "carbs": 26.0, "fat": 4.5},
    "bread_pudding": {"calories": 270, "protein": 5.5, "carbs": 42.0, "fat": 9.5},
    "breakfast_burrito": {"calories": 240, "protein": 10.5, "carbs": 23.0, "fat": 12.0},
    "bruschetta": {"calories": 180, "protein": 4.5, "carbs": 24.0, "fat": 7.5},
    "caesar_salad": {"calories": 190, "protein": 7.0, "carbs": 8.0, "fat": 15.0},
    "cannoli": {"calories": 340, "protein": 5.0, "carbs": 38.0, "fat": 19.0},
    "caprese_salad": {"calories": 175, "protein": 9.0, "carbs": 3.0, "fat": 14.0},
    "carrot_cake": {"calories": 415, "protein": 4.2, "carbs": 54.0, "fat": 21.0},
    "ceviche": {"calories": 110, "protein": 15.0, "carbs": 7.0, "fat": 2.0},
    "cheese_plate": {"calories": 380, "protein": 22.0, "carbs": 4.0, "fat": 30.0},
    "cheesecake": {"calories": 321, "protein": 5.5, "carbs": 25.5, "fat": 22.5},
    "chicken_curry": {"calories": 180, "protein": 12.0, "carbs": 8.0, "fat": 11.0},
    "chicken_quesadilla": {"calories": 290, "protein": 16.0, "carbs": 26.0, "fat": 13.0},
    "chicken_wings": {"calories": 203, "protein": 30.0, "carbs": 0.0, "fat": 8.1},
    "chocolate_cake": {"calories": 371, "protein": 5.3, "carbs": 50.0, "fat": 18.0},
    "chocolate_mousse": {"calories": 310, "protein": 4.5, "carbs": 32.0, "fat": 19.0},
    "churros": {"calories": 450, "protein": 4.5, "carbs": 55.0, "fat": 24.0},
    "clam_chowder": {"calories": 130, "protein": 5.0, "carbs": 12.0, "fat": 7.0},
    "club_sandwich": {"calories": 250, "protein": 13.0, "carbs": 22.0, "fat": 12.0},
    "crab_cakes": {"calories": 220, "protein": 16.0, "carbs": 12.0, "fat": 12.0},
    "creme_brulee": {"calories": 340, "protein": 4.0, "carbs": 26.0, "fat": 24.0},
    "croque_madame": {"calories": 290, "protein": 15.0, "carbs": 20.0, "fat": 16.0},
    "cup_cakes": {"calories": 380, "protein": 3.5, "carbs": 56.0, "fat": 16.0},
    "deviled_eggs": {"calories": 200, "protein": 10.0, "carbs": 2.0, "fat": 16.0},
    "donuts": {"calories": 452, "protein": 4.9, "carbs": 51.0, "fat": 25.0},
    "dumplings": {"calories": 210, "protein": 8.0, "carbs": 28.0, "fat": 7.0},
    "edamame": {"calories": 122, "protein": 11.0, "carbs": 10.0, "fat": 5.0},
    "eggs_benedict": {"calories": 260, "protein": 12.0, "carbs": 15.0, "fat": 17.0},
    "escargots": {"calories": 220, "protein": 16.0, "carbs": 3.0, "fat": 16.0},
    "falafel": {"calories": 330, "protein": 13.0, "carbs": 32.0, "fat": 18.0},
    "filet_mignon": {"calories": 267, "protein": 26.0, "carbs": 0.0, "fat": 17.0},
    "fish_and_chips": {"calories": 230, "protein": 11.0, "carbs": 21.0, "fat": 11.0},
    "foie_gras": {"calories": 460, "protein": 11.0, "carbs": 4.0, "fat": 44.0},
    "french_fries": {"calories": 312, "protein": 3.4, "carbs": 41.0, "fat": 15.0},
    "french_onion_soup": {"calories": 95, "protein": 4.0, "carbs": 9.0, "fat": 5.0},
    "french_toast": {"calories": 230, "protein": 7.0, "carbs": 30.0, "fat": 9.0},
    "fried_calamari": {"calories": 280, "protein": 15.0, "carbs": 20.0, "fat": 15.0},
    "fried_rice": {"calories": 163, "protein": 3.0, "carbs": 31.0, "fat": 3.0},
    "frozen_yogurt": {"calories": 160, "protein": 4.0, "carbs": 24.0, "fat": 5.0},
    "garlic_bread": {"calories": 350, "protein": 8.0, "carbs": 45.0, "fat": 16.0},
    "gnocchi": {"calories": 175, "protein": 4.0, "carbs": 36.0, "fat": 1.5},
    "greek_salad": {"calories": 87, "protein": 3.0, "carbs": 6.0, "fat": 6.0},
    "grilled_cheese_sandwich": {"calories": 370, "protein": 14.0, "carbs": 30.0, "fat": 22.0},
    "grilled_salmon": {"calories": 206, "protein": 22.0, "carbs": 0.0, "fat": 12.0},
    "guacamole": {"calories": 160, "protein": 2.0, "carbs": 9.0, "fat": 15.0},
    "gyoza": {"calories": 200, "protein": 8.0, "carbs": 26.0, "fat": 7.0},
    "hamburger": {"calories": 295, "protein": 17.0, "carbs": 30.0, "fat": 14.0},
    "hot_and_sour_soup": {"calories": 65, "protein": 4.0, "carbs": 6.0, "fat": 3.0},
    "hot_dog": {"calories": 290, "protein": 10.0, "carbs": 24.0, "fat": 17.0},
    "huevos_rancheros": {"calories": 210, "protein": 10.0, "carbs": 18.0, "fat": 11.0},
    "hummus": {"calories": 166, "protein": 7.9, "carbs": 14.0, "fat": 9.6},
    "ice_cream": {"calories": 207, "protein": 3.5, "carbs": 24.0, "fat": 11.0},
    "lasagna": {"calories": 135, "protein": 8.0, "carbs": 14.0, "fat": 6.0},
    "lobster_bisque": {"calories": 160, "protein": 6.0, "carbs": 10.0, "fat": 11.0},
    "lobster_roll_sandwich": {"calories": 270, "protein": 16.0, "carbs": 24.0, "fat": 12.0},
    "macaroni_and_cheese": {"calories": 370, "protein": 14.0, "carbs": 40.0, "fat": 17.0},
    "macarons": {"calories": 440, "protein": 6.0, "carbs": 60.0, "fat": 20.0},
    "miso_soup": {"calories": 40, "protein": 3.0, "carbs": 5.0, "fat": 1.2},
    "mussels": {"calories": 172, "protein": 24.0, "carbs": 7.0, "fat": 4.5},
    "nachos": {"calories": 306, "protein": 8.0, "carbs": 36.0, "fat": 15.0},
    "omelette": {"calories": 154, "protein": 11.0, "carbs": 1.0, "fat": 11.0},
    "onion_rings": {"calories": 410, "protein": 4.5, "carbs": 44.0, "fat": 24.0},
    "oysters": {"calories": 80, "protein": 9.0, "carbs": 5.0, "fat": 2.5},
    "pad_thai": {"calories": 210, "protein": 8.0, "carbs": 32.0, "fat": 6.0},
    "paella": {"calories": 160, "protein": 9.0, "carbs": 22.0, "fat": 4.0},
    "pancakes": {"calories": 227, "protein": 6.0, "carbs": 28.0, "fat": 10.0},
    "panna_cotta": {"calories": 290, "protein": 3.5, "carbs": 28.0, "fat": 18.0},
    "peking_duck": {"calories": 330, "protein": 19.0, "carbs": 11.0, "fat": 23.0},
    "pho": {"calories": 110, "protein": 8.0, "carbs": 15.0, "fat": 2.5},
    "pizza": {"calories": 266, "protein": 11.0, "carbs": 33.0, "fat": 10.0},
    "pork_chop": {"calories": 230, "protein": 24.0, "carbs": 0.0, "fat": 14.0},
    "poutine": {"calories": 270, "protein": 8.0, "carbs": 30.0, "fat": 13.0},
    "prime_rib": {"calories": 380, "protein": 22.0, "carbs": 0.0, "fat": 32.0},
    "pulled_pork_sandwich": {"calories": 260, "protein": 18.0, "carbs": 28.0, "fat": 9.0},
    "ramen": {"calories": 436, "protein": 10.0, "carbs": 56.0, "fat": 17.0},
    "ravioli": {"calories": 220, "protein": 9.0, "carbs": 30.0, "fat": 7.0},
    "red_velvet_cake": {"calories": 370, "protein": 4.5, "carbs": 50.0, "fat": 17.0},
    "risotto": {"calories": 170, "protein": 4.0, "carbs": 25.0, "fat": 6.0},
    "samosa": {"calories": 262, "protein": 5.0, "carbs": 32.0, "fat": 13.0},
    "sashimi": {"calories": 130, "protein": 23.0, "carbs": 0.0, "fat": 4.0},
    "scallops": {"calories": 110, "protein": 20.0, "carbs": 3.0, "fat": 1.0},
    "seaweed_salad": {"calories": 70, "protein": 1.5, "carbs": 9.0, "fat": 3.0},
    "shrimp_and_grits": {"calories": 190, "protein": 10.0, "carbs": 18.0, "fat": 8.0},
    "spaghetti_bolognese": {"calories": 160, "protein": 8.0, "carbs": 20.0, "fat": 5.0},
    "spaghetti_carbonara": {"calories": 220, "protein": 9.0, "carbs": 24.0, "fat": 10.0},
    "spring_rolls": {"calories": 210, "protein": 6.0, "carbs": 26.0, "fat": 9.0},
    "steak": {"calories": 271, "protein": 26.0, "carbs": 0.0, "fat": 18.0},
    "strawberry_shortcake": {"calories": 320, "protein": 4.0, "carbs": 48.0, "fat": 13.0},
    "sushi": {"calories": 150, "protein": 7.0, "carbs": 30.0, "fat": 1.0},
    "tacos": {"calories": 226, "protein": 9.0, "carbs": 20.0, "fat": 12.0},
    "takoyaki": {"calories": 210, "protein": 7.0, "carbs": 25.0, "fat": 9.0},
    "tiramisu": {"calories": 340, "protein": 5.0, "carbs": 38.0, "fat": 18.0},
    "tuna_tartare": {"calories": 150, "protein": 22.0, "carbs": 2.0, "fat": 6.0},
    "waffles": {"calories": 291, "protein": 7.9, "carbs": 32.0, "fat": 14.0},

    # Indian dishes: approximate values per 100g, recipes vary widely
    "aloo_gobi": {"calories": 95, "protein": 2.5, "carbs": 11.0, "fat": 4.8},
    "aloo_methi": {"calories": 110, "protein": 2.8, "carbs": 13.0, "fat": 5.5},
    "aloo_mutter": {"calories": 105, "protein": 3.2, "carbs": 14.0, "fat": 4.2},
    "aloo_paratha": {"calories": 240, "protein": 5.5, "carbs": 34.0, "fat": 9.5},
    "amritsari_kulcha": {"calories": 285, "protein": 7.5, "carbs": 44.0, "fat": 9.0},
    "anda_curry": {"calories": 145, "protein": 8.5, "carbs": 5.0, "fat": 10.0},
    "balushahi": {"calories": 470, "protein": 5.0, "carbs": 57.0, "fat": 25.0},
    "banana_chips": {"calories": 520, "protein": 2.3, "carbs": 58.0, "fat": 34.0},
    "besan_laddu": {"calories": 500, "protein": 9.0, "carbs": 53.0, "fat": 28.0},
    "bhindi_masala": {"calories": 95, "protein": 2.2, "carbs": 9.0, "fat": 6.0},
    "biryani": {"calories": 170, "protein": 8.0, "carbs": 21.0, "fat": 6.0},
    "boondi_laddu": {"calories": 440, "protein": 5.0, "carbs": 60.0, "fat": 20.0},
    "chaas": {"calories": 25, "protein": 1.3, "carbs": 2.2, "fat": 1.1},
    "chana_masala": {"calories": 150, "protein": 7.0, "carbs": 20.0, "fat": 5.0},
    "chapati": {"calories": 265, "protein": 9.0, "carbs": 50.0, "fat": 4.0},
    "chikki": {"calories": 510, "protein": 14.0, "carbs": 55.0, "fat": 27.0},
    "chivda": {"calories": 480, "protein": 9.0, "carbs": 55.0, "fat": 25.0},
    "chole_bhature": {"calories": 260, "protein": 7.5, "carbs": 32.0, "fat": 11.5},
    "dabeli": {"calories": 220, "protein": 5.0, "carbs": 33.0, "fat": 8.0},
    "dal_khichdi": {"calories": 120, "protein": 4.5, "carbs": 19.0, "fat": 3.0},
    "dhokla": {"calories": 160, "protein": 6.5, "carbs": 24.0, "fat": 4.5},
    "falooda": {"calories": 140, "protein": 3.0, "carbs": 22.0, "fat": 4.5},
    "fish_curry": {"calories": 125, "protein": 13.0, "carbs": 4.0, "fat": 6.5},
    "gajar_ka_halwa": {"calories": 220, "protein": 3.5, "carbs": 28.0, "fat": 11.0},
    "garlic_naan": {"calories": 310, "protein": 8.8, "carbs": 48.0, "fat": 9.0},
    "ghevar": {"calories": 440, "protein": 5.0, "carbs": 54.0, "fat": 23.0},
    "grilled_sandwich": {"calories": 240, "protein": 8.5, "carbs": 29.0, "fat": 10.0},
    "gujhia": {"calories": 430, "protein": 6.0, "carbs": 52.0, "fat": 22.0},
    "gulab_jamun": {"calories": 320, "protein": 5.0, "carbs": 48.0, "fat": 12.5},
    "hara_bhara_kabab": {"calories": 180, "protein": 5.5, "carbs": 22.0, "fat": 8.0},
    "idiyappam": {"calories": 145, "protein": 2.5, "carbs": 32.0, "fat": 0.5},
    "idli": {"calories": 130, "protein": 4.2, "carbs": 27.0, "fat": 0.6},
    "jalebi": {"calories": 390, "protein": 3.5, "carbs": 63.0, "fat": 14.5},
    "kaju_katli": {"calories": 470, "protein": 10.0, "carbs": 55.0, "fat": 24.0},
    "khakhra": {"calories": 420, "protein": 12.0, "carbs": 64.0, "fat": 13.0},
    "kheer": {"calories": 140, "protein": 3.8, "carbs": 21.0, "fat": 4.8},
    "kulfi": {"calories": 200, "protein": 5.0, "carbs": 22.0, "fat": 10.5},
    "masala_dosa": {"calories": 170, "protein": 4.0, "carbs": 27.0, "fat": 5.5},
    "masala_papad": {"calories": 260, "protein": 14.0, "carbs": 34.0, "fat": 8.0},
    "medu_vada": {"calories": 290, "protein": 10.0, "carbs": 30.0, "fat": 14.5},
    "misal_pav": {"calories": 180, "protein": 7.0, "carbs": 24.0, "fat": 6.5},
    "modak": {"calories": 250, "protein": 3.5, "carbs": 42.0, "fat": 8.0},
    "moong_dal_halwa": {"calories": 360, "protein": 7.0, "carbs": 42.0, "fat": 19.0},
    "murukku": {"calories": 510, "protein": 8.0, "carbs": 57.0, "fat": 28.0},
    "mysore_pak": {"calories": 550, "protein": 6.0, "carbs": 50.0, "fat": 37.0},
    "navratan_korma": {"calories": 145, "protein": 4.0, "carbs": 11.0, "fat": 9.5},
    "neer_dosa": {"calories": 140, "protein": 2.5, "carbs": 28.0, "fat": 2.0},
    "onion_pakoda": {"calories": 310, "protein": 8.0, "carbs": 30.0, "fat": 18.0},
    "palak_paneer": {"calories": 150, "protein": 7.5, "carbs": 5.5, "fat": 11.0},
    "paneer_masala": {"calories": 210, "protein": 9.0, "carbs": 8.0, "fat": 16.0},
    "pani_puri": {"calories": 210, "protein": 5.0, "carbs": 34.0, "fat": 6.0},
    "paniyaram": {"calories": 190, "protein": 4.5, "carbs": 31.0, "fat": 5.5},
    "papdi_chaat": {"calories": 210, "protein": 5.5, "carbs": 29.0, "fat": 8.5},
    "patrode": {"calories": 180, "protein": 5.0, "carbs": 26.0, "fat": 6.5},
    "pav_bhaji": {"calories": 160, "protein": 4.5, "carbs": 23.0, "fat": 6.0},
    "phirni": {"calories": 145, "protein": 3.8, "carbs": 22.0, "fat": 4.7},
    "poha": {"calories": 160, "protein": 3.2, "carbs": 27.0, "fat": 4.5},
    "pongal": {"calories": 145, "protein": 4.2, "carbs": 20.0, "fat": 5.2},
    "puri_bhaji": {"calories": 240, "protein": 5.0, "carbs": 31.0, "fat": 11.0},
    "rajma_chawal": {"calories": 135, "protein": 5.0, "carbs": 23.0, "fat": 2.5},
    "rasgulla": {"calories": 190, "protein": 4.5, "carbs": 40.0, "fat": 1.5},
    "rava_dosa": {"calories": 190, "protein": 4.2, "carbs": 28.0, "fat": 7.0},
    "sabudana_khichdi": {"calories": 210, "protein": 3.0, "carbs": 34.0, "fat": 7.5},
    "sabudana_vada": {"calories": 300, "protein": 4.5, "carbs": 41.0, "fat": 13.5},
    "seekh_kebab": {"calories": 225, "protein": 18.0, "carbs": 5.0, "fat": 15.0},
    "set_dosa": {"calories": 165, "protein": 4.0, "carbs": 29.0, "fat": 3.5},
    "sev_puri": {"calories": 260, "protein": 6.0, "carbs": 32.0, "fat": 12.5},
    "solkadhi": {"calories": 55, "protein": 0.6, "carbs": 3.5, "fat": 4.5},
    "steamed_momo": {"calories": 170, "protein": 8.0, "carbs": 24.0, "fat": 4.5},
    "thali": {"calories": 150, "protein": 5.0, "carbs": 21.0, "fat": 5.0},
    "thukpa": {"calories": 90, "protein": 5.0, "carbs": 12.0, "fat": 2.5},
    "uttapam": {"calories": 160, "protein": 4.3, "carbs": 25.0, "fat": 5.0},
    "vada_pav": {"calories": 270, "protein": 7.0, "carbs": 38.0, "fat": 10.5}
}


def center_view(img, scale):
    """Returns the middle of the image, keeping `scale` of each side."""
    width, height = img.size
    dx = int(width * (1 - scale) / 2)
    dy = int(height * (1 - scale) / 2)
    return img.crop((dx, dy, width - dx, height - dy))


def format_food_name(food_str):
    """Converts snake_case food class names to Title Case."""
    if not food_str:
        return "Unknown"
    return food_str.replace("_", " ").title()


def lookup_nutrition(raw_class):
    """Returns nutrition per 100g for a food class name."""
    entry = NUTRITION_DB.get(
        raw_class.lower(),
        {"calories": 0, "protein": 0.0, "carbs": 0.0, "fat": 0.0}
    )
    return {
        "calories": int(round(entry["calories"])),
        "protein": round(float(entry["protein"]), 1),
        "carbs": round(float(entry["carbs"]), 1),
        "fat": round(float(entry["fat"]), 1)
    }


def predict_food(image_file):
    """
    Classifies a food image using the CLIP-based model from train_food101.py.
    Applies single-pass normalization, OOD / Unknown food thresholding,
    top 3 predictions extraction, and nutrition lookup.
    """
    if len(FOOD_CLASSES) == 0:
        raise RuntimeError("Food Classes are not available.")

    # 1. Load, turn upright (phones store rotation as a tag) & RGB conversion
    pil_img = ImageOps.exif_transpose(Image.open(image_file)).convert("RGB")
    orig_size = pil_img.size

    # 2. Resize each view to 224x224 and scale pixels to [0, 1], matching how
    # the model was trained (see train_food101.py).
    views = [
        np.array(center_view(pil_img, scale).resize((224, 224)), dtype=np.float32) / 255.0
        for scale in VIEW_SCALES
    ]

    # 3. Predict probabilities for every class, averaged over the views
    predictions = np.mean([run_model(view[np.newaxis]) for view in views], axis=0)

    # 4. Pick the most likely class
    top_indices = np.argsort(predictions)[-3:][::-1]
    predicted_index = int(top_indices[0])
    max_prob = float(predictions[predicted_index])
    confidence_pct = max_prob * 100.0

    predicted_food_raw = FOOD_CLASSES[predicted_index] if predicted_index < len(FOOD_CLASSES) else "Unknown"

    # 6. Unknown / Out-of-Distribution (OOD) Decision
    is_unknown = max_prob < CONFIDENCE_THRESHOLD

    # 7. Build Top 3 predictions list
    top_predictions = []
    for rank, idx in enumerate(top_indices, 1):
        raw_name = FOOD_CLASSES[idx] if idx < len(FOOD_CLASSES) else "Unknown"
        prob = float(predictions[idx])
        # Per 100g, so the app can switch to this guess if the user picks it
        guess_nutrition = lookup_nutrition(raw_name)
        top_predictions.append({
            "rank": rank,
            "food": format_food_name(raw_name),
            "raw_class": raw_name,
            "confidence": f"{prob * 100.0:.2f}%",
            "probability": round(prob, 4),
            **guess_nutrition
        })

    # 8. Backend Debug Logging
    print("\n" + "=" * 60)
    print("NUTRIFIT AI PREDICTION LOG")
    print("=" * 60)
    print(f"Received Image Size: {orig_size}")
    print(f"Views Averaged:      {len(views)}")
    print(f"Predicted Index:     {predicted_index}")
    print(f"Predicted Raw Class: {predicted_food_raw}")
    print(f"Confidence:          {confidence_pct:.2f}%")
    print(f"Unknown / OOD:       {is_unknown} (Threshold: {CONFIDENCE_THRESHOLD * 100.0:.0f}%)")
    print("Top 3 Predictions:")
    for item in top_predictions:
        print(f"  {item['rank']}. {item['food']} — {item['confidence']}")

    if is_unknown:
        print("Result: Food not recognized with sufficient confidence.")
        print("=" * 60 + "\n")
        return {
            "food": "Unknown",
            "confidence": f"{confidence_pct:.2f}%",
            "calories": 0,
            "protein": 0.0,
            "carbs": 0.0,
            "fat": 0.0,
            "is_unknown": True,
            "top_predictions": top_predictions
        }

    # 9. Nutrition per 100g lookup
    nutrition = lookup_nutrition(predicted_food_raw)

    formatted_name = format_food_name(predicted_food_raw)

    print(f"Nutrition (per 100g): {nutrition['calories']} kcal | P: {nutrition['protein']}g | C: {nutrition['carbs']}g | F: {nutrition['fat']}g")
    print("=" * 60 + "\n")

    return {
        "food": formatted_name,
        "confidence": f"{confidence_pct:.2f}%",
        **nutrition,
        "is_unknown": False,
        "top_predictions": top_predictions
    }