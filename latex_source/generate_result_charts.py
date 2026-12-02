from pathlib import Path
import matplotlib.pyplot as plt

OUT = Path("figures")
OUT.mkdir(exist_ok=True)

charts = {
    "traditional_models_results.png": (
        "Traditional machine-learning models",
        ["XGBoost spectral + covariance",
         "Tangent-space logistic regression",
         "Handcrafted logistic regression"],
        [70.88, 67.90, 66.05]),
    "graph_models_results.png": (
        "Graph-based baseline models",
        ["Legacy residual GNN", "Electrode GCN", "Electrode GAT"],
        [66.05, 61.22, 59.23]),
    "transformer_models_results.png": (
        "Transformer-related model results",
        ["SPGT neural (internal Transformer branch)",
         "SPGT without Transformer",
         "Standalone EEG Transformer"],
        [73.72, 72.02, 59.38]),
    "proposed_model_results.png": (
        "Proposed SPGT model and ensemble",
        ["SPGT robust ensemble", "Shallow Power CNN",
         "SPGT without graph", "SPGT neural",
         "SPGT without Transformer"],
        [77.70, 75.28, 74.15, 73.72, 72.02]),
}

for filename, (title, labels, values) in charts.items():
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    y = list(range(len(labels)))
    bars = ax.barh(y, values)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Reserved-subject accuracy (%)")
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.25)
    for bar, value in zip(bars, values):
        ax.text(value + 0.8, bar.get_y() + bar.get_height()/2,
                f"{value:.2f}%", va="center")
    fig.tight_layout()
    fig.savefig(OUT / filename, dpi=300, bbox_inches="tight")
    plt.close(fig)


# Combine the four model-family charts into one two-by-two figure panel.
from PIL import Image
panel_names = [
    "traditional_models_results.png",
    "graph_models_results.png",
    "transformer_models_results.png",
    "proposed_model_results.png",
]
panels = [Image.open(OUT / name).convert("RGB") for name in panel_names]
panel_w, panel_h = panels[0].size
pad, gap = 44, 36
composite = Image.new(
    "RGB",
    (2 * panel_w + 2 * pad + gap, 2 * panel_h + 2 * pad + gap),
    "white",
)
positions = [
    (pad, pad),
    (pad + panel_w + gap, pad),
    (pad, pad + panel_h + gap),
    (pad + panel_w + gap, pad + panel_h + gap),
]
for panel, position in zip(panels, positions):
    composite.paste(panel, position)
composite.save(OUT / "model_family_results_composite.png",
               dpi=(300, 300), optimize=True)
