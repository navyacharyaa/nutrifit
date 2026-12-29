# Results and error analysis

Run `python evaluate.py` to reproduce the tables marked *evaluate.py*.

## Why the model was changed

Both image networks were compared on the same 3,270 held-out Khana photos, training only the final layer each time:

| Pre-trained network | Right first time | Top 3 |
|---|---|---|
| MobileNetV2 | 72.9% | 89.3% |
| CLIP ViT-B/32 | **89.4%** | **96.9%** |

On the 25,250 Food-101 test photos, the deployed model went from 64.1% to 88.6%.
The cost is size and speed: the file grew from 13 MB to 89 MB, and a scan on the live server now takes about 2 seconds.

## Confidence *(evaluate.py)*

| Model's confidence | Food-101 photos right | Khana photos right |
|---|---|---|
| 40-60% | 49.2% | 43.5% |
| 60-80% | 68.9% | 64.2% |
| 80-95% | 86.9% | 84.5% |
| 95-100% | 98.8% | 97.8% |

On Food-101 the confidence is close to the real accuracy. On Khana the model is somewhat overconfident in the middle bands.

Raising the "Unknown" limit makes answers more reliable but refuses more photos (Food-101):

| Limit | Photos answered | Of those, right |
|---|---|---|
| 40% (used) | 96.9% | 90.5% |
| 60% | 89.7% | 93.9% |
| 80% | 80.5% | 96.7% |

## What it gets wrong *(evaluate.py)*

Most of the common mistakes are between foods that look alike:

| Confused pair | Mistakes | Test set |
|---|---|---|
| Filet mignon / steak | 80 | Food-101 |
| Chocolate cake / chocolate mousse | 49 | Food-101 |
| Beef tartare / tuna tartare | 47 | Food-101 |
| Prime rib / steak | 42 | Food-101 |
| Chana masala / paneer masala | 9 | Khana |
| Dabeli / vada pav | 8 | Khana |
| Masala dosa / rava dosa | 7 | Khana |

Steak is the weakest Food-101 class, right on 50% of 250 photos. Filet mignon is itself a steak, so part of this is the labels and not the model.

## Fewer training photos, lower accuracy *(evaluate.py)*

The 73 dishes that only Khana has:

| Training photos per dish | Dishes | Test photos | Right first time |
|---|---|---|---|
| Under 30 | 25 | 165 | 70.9% |
| 30-99 | 25 | 482 | 81.3% |
| 100-299 | 16 | 1,086 | 89.4% |
| 300 or more | 7 | 1,090 | 90.3% |

This is why the Khana score is 87.8% over photos but 80.1% averaged over foods. More photos of the 50 rarer dishes would be the most direct improvement.

## Phone photos

418 Khana test photos were shrunk to 60% of the frame to imitate food that is far away. These use the compressed model and the server's photo steps:

| Views averaged | Normal photos | Far-away photos |
|---|---|---|
| Whole photo only | 85.9% | 75.1% |
| Whole and 60% zoom (used) | 88.5% | 84.4% |
| Whole, 80% and 60% zoom | 89.2% | 85.6% |

Two views were chosen because a third adds half as much computing again for about one more point.

## A bug worth knowing about

The first exported CLIP model scored well in training but called a pizza "Aloo Mutter".
The converter had left out the trained final layer's values. The fix writes them in as constants, and
`train_food101.py` now compares the exported file with the trained model on real photos and refuses to save one that disagrees.

## Limits of these numbers

- CLIP was pre-trained on a very large set of web images, which may include some of these test photos. That could make the scores slightly high.
- Khana has no official split here. A random 25% was held out, and training photos that were near-copies of held-out ones were removed.
- Many Khana dishes have fewer than 20 test photos, so their individual scores are rough.
- The number of views was chosen using a sample of the test photos, so that comparison is not fully independent.
- The tests use web photos. Real phone photos may be harder.
