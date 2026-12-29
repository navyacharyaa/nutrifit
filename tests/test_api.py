"""Checks the API without the network: python -m unittest discover tests"""
import io
import os
import sys
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import food_model
from app import app


def photo(orientation=None):
    """A colourful, uneven picture, so turning it would change the answer."""
    y, x = np.mgrid[0:240, 0:320]
    pixels = np.stack([x * 255 / 320, y * 255 / 240, (x * y) % 255], -1).astype(np.uint8)
    img = Image.fromarray(pixels)
    exif = Image.Exif()
    if orientation == 6:  # stored on its side, as phones do, with a tag saying so
        img = img.rotate(90, expand=True)
        exif[274] = 6
    data = io.BytesIO()
    img.save(data, "PNG", exif=exif)
    data.seek(0)
    return data


class ApiTest(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def predict(self, data):
        response = self.client.post("/predict", data={"image": (data, "meal.png")})
        self.assertEqual(response.status_code, 200)
        return response.get_json()["prediction"]

    def test_health(self):
        self.assertEqual(self.client.get("/health").status_code, 200)

    def test_missing_photo_is_rejected(self):
        self.assertEqual(self.client.post("/predict", data={}).status_code, 400)

    def test_reply_has_three_ranked_guesses_with_nutrition(self):
        guesses = self.predict(photo())["top_predictions"]
        self.assertEqual([g["rank"] for g in guesses], [1, 2, 3])
        chances = [g["probability"] for g in guesses]
        self.assertEqual(chances, sorted(chances, reverse=True))
        for guess in guesses:
            self.assertGreater(guess["calories"], 0)

    def test_sideways_phone_photo_gives_the_same_answer(self):
        self.assertEqual(self.predict(photo()), self.predict(photo(orientation=6)))


class ModelTest(unittest.TestCase):
    def test_every_food_has_an_output_and_nutrition(self):
        self.assertEqual(food_model.num_outputs, len(food_model.FOOD_CLASSES))
        missing = [c for c in food_model.FOOD_CLASSES if c not in food_model.NUTRITION_DB]
        self.assertEqual(missing, [])

    def test_probabilities_are_valid(self):
        probs = food_model.run_model(np.full((1, 224, 224, 3), 0.5, np.float32))
        self.assertTrue(np.isfinite(probs).all())
        self.assertAlmostEqual(float(probs.sum()), 1.0, places=3)


if __name__ == "__main__":
    unittest.main()
