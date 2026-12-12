"""Gradio demo: analyze one street-style photo end to end, and browse the 2017-2019 trends.

  python app.py            # then open http://127.0.0.1:7860

Needs the trained head (scripts/run_experiments.py), label trends (scripts/run_trends.py),
style clusters (scripts/run_styles.py) and the report figures (notebooks/trend_results.ipynb).
Example photos are taken from the local RichWear copy (not redistributed) if it is present.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import gradio as gr  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from fashiontrend.pipeline import Pipeline  # noqa: E402
from fashiontrend.utils import resolve  # noqa: E402

pipe = Pipeline()
FIG = resolve(pipe.cfg["paths"]["outputs"]) / "report" / "figures"


def example_photos(n: int = 8) -> list[str]:
    """A few verified TEST photos (never used for training or model selection), if the dataset is present."""
    f = resolve(pipe.cfg["paths"]["outputs"]) / "photos.parquet"
    if not f.exists():
        return []
    ph = pd.read_parquet(f)
    test = ph[(ph.verified_split == "test") & ph.path.map(lambda p: Path(p).exists())]
    if test.empty:
        return []
    return test.path.iloc[np.random.default_rng(3).choice(len(test), min(n, len(test)), replace=False)].tolist()


def run(img, threshold):
    if img is None:
        return None, [], "", pd.DataFrame()
    r = pipe.analyze(img)
    labels = r["labels"]
    shown = labels[labels.Probability >= threshold]
    items = [(crop, cap.replace("\n", " · ")) for crop, cap in r["items"]]
    return r["overlay"], items, r["outfit"], shown


INTRO = """
# Street-style fashion analysis and trends (Japan, 2017–2019)
Upload a full-body street-style photo (or pick an example). The pipeline:
**1.** a clothing parser (SegFormer) finds the items, **2.** each item is cut out and embedded with FashionCLIP,
**3.** a trained attention head predicts 40 labels (category, color, pattern) and shows which item each label looked at,
**4.** each item and the whole outfit are matched to the styles discovered by clustering 20,000 RichWear photos,
with that style's change in share between 2017 and 2019.
"""

with gr.Blocks(title="Street-style fashion trends") as demo:
    gr.Markdown(INTRO)
    with gr.Tab("Analyze a photo"):
        with gr.Row():
            with gr.Column():
                inp = gr.Image(type="pil", label="Photo", height=440)
                threshold = gr.Slider(0.05, 0.95, value=0.5, step=0.05, label="Show labels with probability ≥")
                btn = gr.Button("Analyze", variant="primary")
                ex = example_photos()
                if ex:
                    gr.Examples(ex, inputs=inp, label="Example test photos")
            with gr.Column():
                overlay = gr.Image(label="1. Clothing parser: items found", height=440)
        items = gr.Gallery(label="2. Items (background removed) and their discovered style + 2017→2019 trend",
                           columns=6, height=300, object_fit="contain")
        outfit = gr.Markdown()
        labels = gr.Dataframe(label="3. Predicted labels · which item the head looked at · the label's 2017→2019 trend",
                              wrap=True)
        btn.click(run, [inp, threshold], [overlay, items, outfit, labels])
        inp.upload(run, [inp, threshold], [overlay, items, outfit, labels])
        threshold.release(run, [inp, threshold], [overlay, items, outfit, labels])
    with gr.Tab("Trends 2017–2019"):
        gr.Markdown("Share of photos per collection round (same season compared across years, gender mix fixed). "
                    "pp/yr = percentage points per year.")
        for name, title in [("fig3_label_trends", "Labels: the biggest risers and fallers, season by season"),
                            ("fig4_style_trends", "Discovered styles: biggest risers and fallers"),
                            ("figA_all_label_trends", "Every label's trend"),
                            ("figA_all_style_trends", "Every style's trend")]:
            p = FIG / f"{name}.png"
            if p.exists():
                gr.Image(str(p), label=title, show_label=True, interactive=False)

if __name__ == "__main__":
    demo.launch()
