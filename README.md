# MultiSocial++ · Multilingual AI text detection

How much accuracy does a smaller CPU model give up? This project compares text classifiers across 18 languages, including Urdu, using the MultiSocial dataset.

## CPU results

| Model | Macro F1 | Texts per second | ONNX file size |
|---|---:|---:|---:|
| TF-IDF and logistic regression | 0.7262 | — | — |
| Baseline XLM-R in PyTorch | 0.7632 | 5 | — |
| Optimized XLM-R in ONNX | 0.8132 | 6 | 1,112.4 MB |
| INT8 ONNX | 0.7639 | 11 | 278.9 MB |

Quantization reduced the ONNX file size by 74.9% and cost 0.0493 macro F1 compared with the full-precision ONNX model. The saved run reports 1.93× throughput against the **PyTorch baseline**. The script computes that ratio before rounding the displayed rates.

[Raw results by language](outputs/benchmark_results_FINAL.json) · [Training notebook](MultiSocial_Complete_Project.ipynb) · [Dataset plots](outputs/eda_plots.png)

## Inspect the run without training

Run this from the repository root with Python 3. It reads the recorded benchmark, so it needs neither model weights nor a GPU.

```python
import json
from pathlib import Path

run = json.loads(Path("outputs/benchmark_results_FINAL.json").read_text())
sizes = run["model_sizes"]
print(f'Size reduction: {1 - sizes["quantized_mb"] / sizes["onnx_mb"]:.1%}')
for language, score in sorted(run["per_language_f1"].items()):
    print(language, score)
```

## Reproduce the experiment

Start with the notebook and the bundled `multisocial_anonymized.csv.gz`. Review the notebook's paths before running the training cells. [finish_project.py](finish_project.py) resumes a previous run. Set `BASE` to your own output directory containing `preprocessed_cache.pkl`, `xlmr_baseline/` and `xlmr_optimized/`. These artifacts are absent from a fresh clone. Use only a cache you created yourself. The script overwrites the final JSON and summary plot.

The scores describe this dataset. A prediction alone cannot establish who wrote a particular text.

Aimal Khan and Awais Arshad
