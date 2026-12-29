# NutriFit AI: food recognition from a photo

Take a photo of a meal and get the dish name, two alternative guesses and approximate nutrition per 100 g.
It recognises **174 foods**, including 73 Indian dishes that are not in the standard Food-101 dataset.

This repository holds the model training code and the API. The Flutter app (web and Android) is a separate project.

**Live app:** https://nutrifit-1ac10.web.app · **API health check:** https://nutrifit-bmfw.onrender.com/health

## Screenshots

| Home | Result with other guesses | Dark mode |
|---|---|---|
| <img src="docs/screenshots/home.jpg" width="230" alt="Home screen"> | <img src="docs/screenshots/result.jpg" width="230" alt="Pizza recognised, with two alternatives and nutrition"> | <img src="docs/screenshots/dark.jpg" width="230" alt="Home screen in dark mode"> |

## Results

Measured on photos kept out of training, one view per photo, using the final layer in the deployed model file:

| Test set | Photos | Right first time | Right answer in top 3 |
|---|---|---|---|
| Food-101 (official test split) | 25,250 | **88.6%** | 96.5% |
| Khana sample (mostly Indian dishes) | 3,340 | **87.8%** | 95.6% |

The first deployed version used MobileNetV2 and scored 64.1% on the same Food-101 photos.
See [docs/RESULTS.md](docs/RESULTS.md) for the comparison and an analysis of its mistakes.

## How it works

```mermaid
flowchart LR
    A[Photo from the app] --> B[Turn upright using the EXIF tag]
    B --> C[Two views: whole photo and centre zoom]
    C --> D[CLIP ViT-B/32 image network, 8-bit]
    D --> E[Trained final layer, 174 foods]
    E --> F[Average both views]
    F --> G[Top 3 foods and nutrition lookup]
```

- **Transfer learning.** The pre-trained CLIP ViT-B/32 image network is kept fixed. Only a new final layer is trained, on Food-101 plus a sample of Khana.
- **Uneven data.** Some dishes have hundreds of training photos and a third of the Khana-only dishes fewer than 30, so rarer foods get a higher weight in training.
- **Phone photos.** Training includes zoomed and mirrored copies. The server also averages a zoomed view, which helps when the food is far away.
- **Unsure answers.** Below 40% confidence the API returns "Unknown", but still sends its three best guesses for the user to choose from.
- **Small server.** Compressing the weights to 8 bits takes the network from 335 MB to 89 MB. In a container limited to 512 MB the server used about 154 MB.

## API

`POST /predict` takes a multipart form with an `image` file of up to 5 MB.

```bash
curl -F "image=@meal.jpg" https://nutrifit-bmfw.onrender.com/predict
```

```json
{
  "success": true,
  "prediction": {
    "food": "Pizza",
    "confidence": "99.63%",
    "calories": 266,
    "is_unknown": false,
    "top_predictions": [{"rank": 1, "food": "Pizza", "probability": 0.9963}]
  }
}
```

The example is shortened: the real reply also has protein, carbs and fat, and three entries in `top_predictions`.

## Run it

```bash
pip install -r requirements.txt
python app.py
python -m unittest discover tests
```

## Train it

Training also needs `tensorflow` and `safetensors`, the two datasets and the CLIP weights; `train_food101.py` lists the steps.
On a laptop without a GPU, preparing the photos takes a few hours and training the final layer a few minutes.

```bash
python train_food101.py khana
python train_food101.py features
python train_food101.py train
python evaluate.py
```

| File | Purpose |
|---|---|
| `app.py` | Flask API |
| `food_model.py` | Loads the model, prepares photos, looks up nutrition |
| `clip_backbone.py` | CLIP image network rewritten in TensorFlow so it converts to TFLite |
| `train_food101.py` | Prepares photos, trains, exports and checks the exported file |
| `evaluate.py` | Scores the deployed model and lists its mistakes |

## Credits

[Food-101](https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/) (Bossard et al., 2014), the [Khana](https://khana.omkar.xyz) Indian food dataset (non-commercial research and education use, via a [10% sample](https://huggingface.co/datasets/shuraimi/khana_data_10percent_all_classes)), and
[CLIP ViT-B/32 DataComp weights](https://huggingface.co/timm/vit_base_patch32_clip_224.datacompxl) (Apache-2.0).
