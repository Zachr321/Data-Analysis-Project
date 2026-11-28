# Toxic Comment Classification (Jigsaw)

Unstructured Data Analysis team project. We detect toxic comments in the [Jigsaw Toxic Comment Classification](https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge) dataset. Each comment can have up to six labels (toxic, severe_toxic, obscene, threat, insult, identity_hate), so this is a multi-label task.

The pipeline: preprocessing that undoes hidden swear words (`f.u.c.k`, `sh1t`) → a Bag of Words + Naive Bayes baseline → TF-IDF (word + character n-grams) with Logistic Regression and NB-SVM → fine-tuned BERT (with and without `pos_weight` for rare labels) → evaluation with ROC-AUC, F1 at validation cut-offs and two hard subsets → future work: finding new slang with fastText.

## Where to look

| File | What it is |
|---|---|
| **`report_notebook.ipynb`** | **The final pipeline: every step and every number in our report, with outputs.** Start here. |
| `Notebook.ipynb` | Our earlier exploration notebook: the Bag of Words baseline, example predictions, comment lookup by ID and a "try your own comment" demo. Its saved outputs come from an earlier run, so some numbers differ slightly from the report. |
| `docs/future_work_slang_detection.md` | Full write-up of the fastText slang detection test. |
| `all reports/` | Our course reports (PDF). |

## Results (test set, 63,978 comments)

| Model | Mean ROC-AUC | Mean F1 (cut-offs chosen on validation) |
|---|---|---|
| Bag of Words + Naive Bayes (toxic only) | 0.902 | – |
| TF-IDF + Logistic Regression | 0.981 | 0.582 |
| TF-IDF + NB-SVM | 0.979 | 0.576 |
| **BERT (final model)** | **0.986** | **0.627** |
| BERT + pos_weight | 0.985 | 0.603 |

## Quick start

Requirements: Python 3.10 or newer (we used 3.12) and [Git LFS](https://git-lfs.com) for the saved BERT model.

```bash
git lfs install             # once, before cloning; already cloned? run `git lfs pull` inside the repo instead
git clone https://github.com/Zachr321/Data-Analysis-Project.git
cd Data-Analysis-Project
python -m pip install -r requirements.txt
python -m pip install jupyter   # to run the notebooks outside VS Code
python preprocess.py        # always first (about 2 minutes): writes the cleaned data to out/
```

Then open `report_notebook.ipynb` and **Run All**. Heavy steps (TF-IDF training, BERT, fastText) are switched off by default and load the saved results; set the `RUN_*` flags at the top to `True` to recompute them.

## Running the scripts

TF-IDF models (choose `C` per label on the validation fold, then predict the test set):

```bash
python train_tfidf.py --data out --preds preds --tune-c
```

BERT (much faster with a GPU; we trained on a Kaggle T4, about 55 minutes per run):

```bash
python train_bert.py --data out --preds preds
python train_bert.py --data out --preds preds --pos-weight --tag bert_pw   # rare labels weighted more
```

The saved BERT predictions (`preds/bert_*.csv`, `preds/bert_pw_*.csv`) and the saved model `preds/bert_best/` come from Kaggle T4 runs on the final preprocessing (Nov 25); the training log with per-epoch validation AUC is in `results/bert_training_log.txt`.

Evaluate: ROC-AUC per label (no cut-off needed), plus precision / recall / F1 / BCR on test with a cut-off per label chosen on the validation fold:

```bash
python evaluate.py --pred preds/tfidf_lr_test.csv preds/bert_test.csv --truth out/test_clean.csv \
                   --val-pred preds/tfidf_lr_val.csv preds/bert_val.csv --val-truth out/train_clean.csv
```

Extras:

```bash
python tsne_bert.py --model preds/bert_best --data out --out results/tsne_bert.png      # t-SNE of BERT sentence vectors
curl -o ldnoobw_en.txt https://raw.githubusercontent.com/LDNOOBW/List-of-Dirty-Naughty-Obscene-and-Otherwise-Bad-Words/master/en   # profanity list for the slang test
python slang_fasttext.py --data out --profanity ldnoobw_en.txt --out slang     # fastText slang detection test
python guess_ablation.py --data out --preds preds                               # TF-IDF + LR with vs without the _guess tokens
```

## Project structure

```
Data-Analysis-Project/
├── report_notebook.ipynb       # Final pipeline and every number in the report, with outputs
├── Notebook.ipynb              # Earlier exploration notebook (BoW baseline, examples, demo)
├── preprocess.py               # Cleaning + deobfuscation -> out/train_clean.csv, out/test_clean.csv, out/folds.csv
├── train_tfidf.py              # TF-IDF + Logistic Regression / NB-SVM
├── train_bert.py               # BERT fine-tuning (optional pos_weight)
├── evaluate.py                 # ROC-AUC, hard subsets, cut-offs, precision / recall / F1 / BCR
├── tsne_bert.py                # t-SNE of BERT [CLS] vectors
├── slang_fasttext.py           # Future work: fastText slang detection test
├── guess_ablation.py           # Test: does the _guess rule help TF-IDF?
├── out/                        # Cleaned data, folds, deobfuscation log
├── preds/                      # Model predictions, chosen C, saved BERT model
├── results/                    # Result tables, training log, t-SNE figure, slang results
├── docs/                       # Slang detection write-up
├── train.csv/, test.csv/, test_labels.csv/, sample_submission.csv/   # Kaggle data
├── all reports/                # Course reports (PDF)
├── requirements.txt
└── README.md
```
