# CACL: Cross-lingual Adversarial Contrastive Learning for Low-Resource Sentiment Analysis

Code and data splits for the paper *Low-Resource Sentiment Analysis through Cross-Lingual
Sentiment Alignment and Adversarial Contrastive Learning* (Electronics, under revision).

## Datasets

All corpora are publicly available; we do **not** redistribute the raw text.
Only the train/validation/test assignment is released.

| Language | Source | Train | Val | Test | Total |
|---|---|---|---|---|---|
| Sinhala | three-class version of the Sinhala news-comment corpus (19,875 samples) | 12,918 | 2,982 | 3,975 | 19,875 |
| Tamil   | code-mixed Tamil–English corpus, five labels mapped to three | 13,339 | 2,355 | 1,743 | 17,437 |
| Bengali | three-class Bengali sentiment corpus | 12,624 | 2,228 | 3,000 | 17,852 |

Tamil preprocessing: `Mixed_feelings` and `unknown_state` are merged into `neutral`,
and `not-Tamil` samples are removed, following the three-class protocol of the
baseline study. The 1,743-sample test split is kept unchanged; the validation set is
drawn from the training portion because the baseline study provides no validation split.

## Splits

`splits/<language>.csv` contains three columns:

| column | meaning |
|---|---|
| `id` | row index in the preprocessed corpus (0-based) |
| `label` | `0` = negative, `1` = neutral, `2` = positive |
| `split` | `train`, `val` or `test` |

Splits are produced with `torch.utils.data.random_split` using a fixed seed and are
therefore fully reproducible from the released corpora.

## Training

```bash
python -m src.main --tau 0.1 --eps 0.5 --seed 72 --output_dir outputs/run
```

`--tau` sets the contrastive temperature, `--eps` the FGM perturbation radius.

## Main results (Macro-F1)

| Method | Sinhala | Tamil | Bengali |
|---|---|---|---|
| XLM-R (base) | 69.58 | 53.40 | 44.38 |
| AuxIT | 71.26 | 55.50 | 44.76 |
| CACL (configuration selected per language) | **72.53** | **56.14** | **45.99** |

## Contact

Xiaoling Xiong — xiongxiaoling0124@163.com
