from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.attention_hook import extract_token_attention
from model.loader import DEFAULT_MODEL_PATH, load_model_and_tokenizer
from visualization.plot_attention import plot_attention_bar, plot_attention_heatmap

RESULTS_DIR = ROOT / "results" / "figures"


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    model, tokenizer = load_model_and_tokenizer(DEFAULT_MODEL_PATH)

    text = (
        "System: You are a helpful assistant. "
        "User: The patient was diagnosed with AML after several rounds of testing. "
        "Earlier lab values included hemoglobin 8.1, platelet count 42000, and WBC 120000. "
        "Question: What was the platelet count?"
    )

    a, layer_attns, tokens = extract_token_attention(model, tokenizer, text, return_attentions=True)
    token_count = len(tokens)
    mean_matrix = torch.stack([layer_attns[idx] for idx in sorted(layer_attns)], dim=0).mean(dim=0).numpy()

    heatmap_path = RESULTS_DIR / "heatmap.png"
    bar_path = RESULTS_DIR / "a_bar.png"
    plot_attention_heatmap(mean_matrix, tokens, heatmap_path)
    plot_attention_bar(a, tokens, bar_path)

    inputs = tokenizer(text, return_tensors="pt").to(next(model.parameters()).device)
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=24)
    generated = tokenizer.decode(outputs[0], skip_special_tokens=True)

    print(f"a.shape: {a.shape}")
    print(f"a.sum(): {a.sum():.4f}")
    print(f"a.max()/a.mean(): {a.max()/a.mean():.4f}")
    print(f"token_count: {token_count}")
    print(f"heatmap: {heatmap_path}")
    print(f"bar: {bar_path}")
    print("generated:", generated)

    assert a.ndim == 1 and len(a) == token_count
    assert abs(float(a.sum()) - 1.0) < 1e-4
    assert heatmap_path.exists()
    assert bar_path.exists()


if __name__ == "__main__":
    main()
