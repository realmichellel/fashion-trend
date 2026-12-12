# Automated Fashion Trend Discovery from Street-Style Images

Class project for Deep Learning for Computer Vision. It uses **RichWear**: 321k street-style photos posted to the Japanese site wear.jp in 2017–2019, with noisy tags written by the people who uploaded them and a hand-verified subset of 3,868 photos.

The project asks three questions:

1. **Recognition.** How well can pretrained vision models label clothing (category, color, pattern) in street photos? Does cutting out each garment help, compared with using the whole photo?
2. **Noisy labels.** Can the uploader tags, which are free but noisy, add to the small hand-verified training set?
3. **Trends.** Run the best model over 20,000 photos from 12 collection rounds. Which labels, and which *discovered* styles, became more or less common from 2017 to 2019?

## Pipeline

```
photo ─► SegFormer clothing parser ─► per-item boxes and pixel masks
      ─► FashionCLIP / DINOv2 embeddings of 4 inputs: whole photo, box crop, masked garment, outfit (all items)
      ─► recognition: zero-shot  vs  linear probe  vs  attention head over the bag of items
      ─► trends: predicted label shares per round (same season compared across years, gender mix fixed)
      ─► styles: k-means per item type and for whole outfits, then the share of each style per round
```

* **Parser:** [`mattmdjaga/segformer_b2_clothes`](https://huggingface.co/mattmdjaga/segformer_b2_clothes). It finds the items without being told what is in the photo: upper clothes, skirt, pants, dress, shoes, bag and scarf. Each item is cut out as a box crop and as a masked crop with the background removed.
* **Embeddings:** [FashionCLIP](https://huggingface.co/patrickjohncyh/fashion-clip) (image and text in one space, so it can also do zero-shot) and [DINOv2-S](https://huggingface.co/facebook/dinov2-small) (image only).
* **Attention head:** a small trained head over a photo's items plus the whole photo. For each of the 41 labels it learns which item to look at, such as the bag for *Bag* or the shoes for *Sneakers*. It also reports that choice, so every prediction comes with the item it looked at.
* **Noisy tags:** uploader tags are used as extra training data with two changes:
  * a label the uploader did *not* tag counts as a **weak "no"** (loss weight 0.3), because people often leave out tags;
  * patterns are left out of the loss, because uploaders almost never tag them.
* **Data roles:**

  | Data | Photos | Labels | Used for |
  |---|---:|---|---|
  | Unverified sample | 20,004 (1,667 per round) | noisy uploader tags | training; trend measurement |
  | Verified train | 3,043 | hand-verified | training |
  | Verified validation | 325 | hand-verified | all model and hyperparameter choices |
  | Verified test | 500 | hand-verified | reported numbers only |

## Key results

**Recognition.** Test mAP over 40 labels, each method with its best input (chosen on validation):

| Method | Input | FashionCLIP | DINOv2 |
|---|---|---:|---:|
| Zero-shot | box crop | 0.793 | – (no text encoder) |
| Linear probe | box crop | 0.848 | 0.739 |
| Attention head | masked garments + whole photo | **0.900** | 0.820 |
| Chance | | 0.192 | 0.192 |

FashionCLIP beats DINOv2 with every method and input. The gap is largest for color: color mAP is 0.86 vs 0.67 with the best head.

**Noisy labels.** Uploader tags help only when a missing tag counts as a *weak* "no" (test mAP, attention head on masked + whole):

| Training data | Test mAP |
|---|---:|
| Verified train only | 0.902 ± 0.001 |
| + uploader tags, missing tag = weak "no" (w = 0.3) | 0.900 ± 0.003 |
| + uploader tags, missing tag = "no" (w = 1) | 0.893 ± 0.003 |
| + uploader tags, missing tag ignored (w = 0) | 0.863 |

The weak "no" closes the gap but does not beat the verified-only model. The 3,043 verified photos already cover these labels well.

**Label trends, 2017 → 2019.** These are shares of photos, in percentage points per year (pp/yr), comparing the same season across years. Uncertainty comes from a bootstrap, and p-values are corrected for multiple testing with Benjamini–Hochberg.

* 23 of the 40 labels changed significantly.
* Rising: **beige** +3.8 pp/yr (25.6% → 33.3%), **brown** +2.5, **sweatshirts** +1.6, **sneakers** +1.2.
* Falling: **blue** −3.5, **plain tops** −2.9, **red** −2.1, **gray** −1.6.
* Check against the uploader tags (measured independently): the two agree with correlation r = 0.87. All 10 trends of at least 1 pp/yr that uploaders can tag (they never tag patterns) move in the same direction in both.

![Biggest label trends, season by season](docs/figures/label_trends.png)

**Discovered styles.** The styles were found by k-means clustering and named by hand after looking at each cluster. An item style's share is measured *within its item type*, so it is separate from that type's own popularity.

* 22 of 33 styles changed significantly.
* Rising: **long light-colored dresses** +4.8 pp/yr, **floral and dotted skirts** +3.1, **tote bags** +2.3, **light wide trousers** +2.0.
* Falling: **dark A-line skirts** −2.4, **floral dresses** −2.3, **pleated midi skirts** −1.9, **plain blouses** −1.5.

![Every style's trend](docs/figures/style_trends.png)

## Setup

Python 3.11. The code runs on Apple Silicon (MPS), CUDA or CPU; the results were produced on an M3 MacBook with 16 GB of memory.

```bash
pip install -r requirements.txt

# RichWear (~30 GB). The server is slow from outside Taiwan; the script uses parallel, resumable downloads.
bash scripts/download_richwear.sh                  # -> data/raw/richwear.tgz
tar -xzf data/raw/richwear.tgz -C data/            # -> data/RichWear/{photos/, *.txt}
```

All settings are in [configs/default.yaml](configs/default.yaml), and paths are relative to the repo root. The model weights download from Hugging Face on first use.

## Reproducing the results

Run the steps in this order. Every step writes under `outputs/` and caches its results, so re-running a step only computes what is missing.

```bash
# 1. sample: 1,667 photos per collection round + all 3,868 verified photos -> outputs/photos.parquet
python scripts/run_stage.py sample

# 2. clothing parsing -> outputs/parsing/
python scripts/run_stage.py parse

# 3. embeddings -> outputs/embeddings/{model}_{input}.npy
for m in fashionclip dinov2; do for i in whole box mask; do
  python scripts/run_stage.py embed --model $m --input $i
done; done
python scripts/run_stage.py embed --model fashionclip --input outfit     # for outfit styles

# 4. zero-shot vs probe vs attention head, noisy-label experiments -> outputs/experiments/
python scripts/run_experiments.py

# 5. label trends (head trained on verified photos only, applied to the unverified sample) -> outputs/trends/
python scripts/run_trends.py

# 6. style discovery and style trends -> outputs/trends/
python scripts/run_styles.py

# 7. report figures and tables -> outputs/report/{figures,tables}/
#    run notebooks/report_results.ipynb (Figures 1-2, Tables 1-2) and notebooks/trend_results.ipynb
#    (Figures 3-4, Table 3) in Jupyter or VS Code; each also prints the numbers quoted in the text
#    and has an appendix section with extra material
```

`run_experiments.py --only zeroshot probe head curve negw` runs a subset of the experiments.

## Demo

```bash
python app.py        # open http://127.0.0.1:7860
```

The demo is built with [Gradio](https://www.gradio.app) and needs the outputs of steps 4–7. It has two tabs:

* **Analyze a photo:** upload a street-style photo and the demo shows
  * the parser's item map;
  * each cut-out item with its nearest discovered style and that style's trend;
  * the outfit style;
  * all 40 predicted labels, each with the item the head looked at and the label's 2017→2019 trend.
* **Trends 2017–2019:** the trend figures.

The example photos are taken from your local copy of RichWear (test split), which you download separately; this repo contains no dataset photos.

## Repository layout

```
app.py                    Gradio demo
configs/default.yaml      all settings (models, sampling, hyperparameter grids, trend/style options, style names)
scripts/
  download_richwear.sh    parallel, resumable dataset download
  run_stage.py            sample / parse / embed
  run_experiments.py      recognition and noisy-label experiments
  run_trends.py           label trends
  run_styles.py           style discovery and style trends
src/fashiontrend/
  data.py                 RichWear loading, label parsing, sampling
  parse.py                SegFormer clothing parser -> items (boxes, masks)
  embed.py                whole / box / mask / outfit crops, FashionCLIP and DINOv2 embeddings
  zeroshot.py             FashionCLIP zero-shot prompts and scoring
  heads.py                linear probe and attention head (training with weak negatives, prediction)
  evaluate.py             mAP, label groups
  trends.py               shares per round, gender standardization, same-season slopes, bootstrap, BH
  styles.py               k-means, choice of k by stability, cluster description
  pipeline.py             end-to-end analysis of one photo (used by the demo)
  report.py, viz.py       tables and plotting helpers
notebooks/
  report_results.ipynb    report Figures 1-2 and Tables 1-2 (recognition, noisy labels)
  trend_results.ipynb     report Figures 3-4 and Table 3 (label and style trends)
docs/figures/             the charts shown in this README
```

## Design notes and limitations

* **What a trend means here:** a trend is a change in what wear.jp users *post*, not in what people in Japan wear in general. The user base and its posting habits may change over time as well.
* **Seasons and gender:** a trend compares the same season across years, because December photos have more coats than July ones. Shares are standardized to a fixed gender mix: women's share of photos varies from 58% to 68% between rounds, and that alone would move labels like *Skirt*.
* **Model choice for trends:** label trends use the head trained on *verified photos only*, so the model never saw the photos it measures. The predicted shares are calibrated to about 1 percentage point per label on the test set.
* **Three years:** with only 2017–2019, a trend is a 2-year change. The data supports describing these trends, not forecasting them.
* **Parser errors:** partly hidden items come out in several pieces. Only single-piece items are clustered into styles. Shoes are left out of style discovery because a pair is always two pieces; shoe types are RichWear labels already. Nine clusters were still made of parser artifacts. They were flagged by inspection and excluded from all style results.
* **Choosing and naming styles:** the number of clusters k is picked automatically as the largest k that k-means reproduces across random seeds (adjusted Rand index ≥ 0.9). The style *names* were written by hand after looking at each cluster's photos; they are listed in the config file.
* **Hardest labels:** for the best head, the hardest labels are similar colors: *Beige* (test AP 0.60), *Brown* (0.74) and *Orange* (0.76).
  * Beige and Brown are also the two biggest rising labels, so their trend sizes are less certain than the bootstrap intervals show. The uploader tags show the same rise (+4.6 and +2.4 pp/yr).
  * *Stockings* is left out of evaluation: the parser has no class for it, and the uploader tags miss 97% of it.* **Search data:** we also tried comparing the trends with Google Trends search interest. Agreement was weak (20 of 35 directions, Spearman ρ = 0.25), so that comparison is not part of the results.

## Acknowledgments

* **Dataset:** F.-H. Huang, H.-M. Lu and Y.-W. Hsu. *From Street Photos to Fashion Trends: Leveraging User-Provided Noisy Labels for Fashion Understanding.* IEEE Access, 2021. [doi:10.1109/ACCESS.2021.3069245](https://doi.org/10.1109/ACCESS.2021.3069245)
* **FashionCLIP:** P. J. Chia et al. *Contrastive language and vision learning of general fashion concepts.* Scientific Reports, 2022.
* **DINOv2:** M. Oquab et al. *DINOv2: Learning Robust Visual Features without Supervision.* TMLR, 2024.
* **SegFormer:** E. Xie et al. *SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers.* NeurIPS, 2021. Clothes checkpoint by mattmdjaga on Hugging Face, fine-tuned on the ATR dataset.

## License

The code in this repository is released under the MIT License (see [LICENSE](LICENSE)). RichWear, FashionCLIP, DINOv2 and the SegFormer checkpoint are not part of this repository and keep their own licenses and terms of use.
