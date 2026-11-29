# CACL: Cross-lingual Adversarial Contrastive Learning for Low-Resource Sentiment Analysis

Code and data splits for the paper *Low-Resource Sentiment Analysis through Cross-Lingual
Sentiment Alignment and Adversarial Contrastive Learning* (Electronics, under revision).

## Datasets

All corpora are publicly available; we do **not** redistribute the raw text.
Only the train/validation/test assignment is released.

| Language | Source | Train | Val | Test | Total |
|---|---|---|---|---|---|
| Sinhala | three-class version (19,875 samples) of the Sinhala news-comment corpus | 12,918 | 2,982 | 3,975 | 19,875 |
| Tamil   | code-mixed Tamil–English corpus, five labels mapped to three | 13,339 | 2,355 | 1,743 | 17,437 |
| Bengali | three-class Bengali sentiment corpus | 12,624 | 2,228 | 3,000 | 17,852 |

Original sources:

- **Sinhala.** The 15,059-comment corpus of Senevirathne et al. (2020),
  [LahiruSen/sinhala_sentiment_anlaysis_tallip](https://github.com/LahiruSen/sinhala_sentiment_anlaysis_tallip),
  extended to 19,875 three-class samples by Bandaranayake and Usoof (IndoNLP 2025),
  [bandaranayake/sinhala-sentiment-analysis](https://github.com/bandaranayake/sinhala-sentiment-analysis).
  We use the extended 19,875-sample version.
- **Tamil.** The code-mixed Tamil–English corpus of Hande et al. (2021),
  [bharathichezhiyan/DravidianCodeMix-Dataset](https://github.com/bharathichezhiyan/DravidianCodeMix-Dataset).
  `Mixed_feelings` and `unknown_state` are merged into `neutral`, and `not-Tamil`
  samples are removed, following the three-class protocol of the baseline study.
  The 1,743-sample test split is kept unchanged; the validation set is drawn from the
  training portion because the baseline study provides no validation split.
- **Bengali.** The three-class Bengali corpus of Islam et al. (2020),
  [KhondokerIslam/Bengali_Sentiment](https://github.com/KhondokerIslam/Bengali_Sentiment).

## Splits

`splits/<language>.csv` contains three columns:

| column | meaning |
|---|---|
| `id` | row index in the preprocessed corpus (0-based) |
| `label` | `0` = negative, `1` = neutral, `2` = positive |
| `split` | `train`, `val` or `test` |

Splits are produced with `torch.utils.data.random_split` using a fixed seed and are
therefore fully reproducible from the released corpora.

## Main results (Macro-F1)

| Method | Sinhala | Tamil | Bengali |
|---|---|---|---|
| XLM-R (base) | 69.58 | 53.40 | 44.38 |
| AuxIT | 71.26 | 55.50 | 44.76 |
| CACL (configuration selected per language) | **72.53** | **56.14** | **45.99** |

## Contact

Xiaoling Xiong — xiongxiaoling0124@163.com
