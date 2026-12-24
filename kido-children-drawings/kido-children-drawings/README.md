# Reading Emotion in Children's Drawings (KIDO)

An interpretable pipeline that predicts whether a child's drawing expresses
**Happiness** or **Sadness**, using the KIDO dataset (10,860 scanned drawings by
5,430 children, each with a short written reflection).

Project by Fatima Zeidan and Leen El Sakka, Lebanese American University, for the course Data Science and Its
Applications (instructor: Abbas Rammal). The label is the emotion each child was asked to draw. It is not a
diagnosis.

## Results
| Question | Result |
|---|---|
| Features that differ between a child's happy and sad drawing | 76 of 81 |
| Final model (SVM, RBF kernel) on the test set | balanced accuracy 0.681, ROC-AUC 0.737 |
| Leave-one-school-out | 0.684 |
| Secondary / primary pupils | 0.715 / 0.647 |
| CLIP zero-shot (threshold from training) / CLIP features + logistic regression | 0.684 / 0.746 |
| Children's words with emotion words hidden | 0.903 |

![Features that change most](docs/what_changes.png)

![Test results of the final model](docs/model_results.png)

![Signs of sadness by grade](docs/signs_by_grade.png)

## Limitations
* Catching 86% of sad drawings means flagging 73% of all drawings.
* A 15% darker scan lowers balanced accuracy to 0.593.
* All drawings come from one city, Şanlıurfa in Türkiye.
* The features do not describe faces, objects or scenes.

## Notebook outputs
The notebooks show their results. A few outputs were removed because they contained children's drawings, reflections
or ID codes from the dataset. Run the notebooks on the dataset to see them.

## 1. Get the data
1. Download KIDO from the link in <https://github.com/serdarciftci/KIDO> (Google Drive, about 795 MB).
2. Unzip it so that the `Dataset` folder (with `Images` and `Texts`) is inside `data/KIDO/`.
   Files are found recursively, so extra subfolders are fine.

Dataset paper: Çiftçi, S. et al. (2025). *Emotion Analysis of Children's Drawings.* IEEE Access 13, 159730–159748.
doi:10.1109/ACCESS.2025.3606359

## 2. Install
```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
Notebook 07 also needs Java 17 or 21 for Spark. On Windows, its last step (saving a Hive table) is skipped
unless Hadoop's `winutils.exe` is installed; everything else in the notebook runs. Notebook 09 downloads the
CLIP model (about 600 MB) the first time it runs. Google Colab works as well.

## 3. Run the notebooks in order
| Notebook | Content | Main output |
|---|---|---|
| `01_data_processing_and_eda.ipynb` | loading, cleaning, preprocessing, feature extraction, exploration, RQ1 | `data/features_clean.csv`, `data/split.csv` |
| `02_feature_engineering.ipynb` | transformation, GA/PSO feature selection, dimensionality reduction (RQ2) | `data/selected_features.json` |
| `03_data_augmentation.ipynb` | SMOTE, bootstrap, Mixup and others in two scenarios | augmentation scores |
| `04_models_and_supervised_learning.ipynb` | clustering, eight tuned models, statistical comparison, final test | tuned models in `models/`, test results |
| `05_trust_and_screening.ipynb` | new schools (RQ3), fairness (RQ5), screening threshold and calibration (RQ7), explanation cards, robustness, error analysis | trust results |
| `06_text_and_fusion.ipynb` | text processing, leakage check, image + text fusion (RQ4) | fusion results |
| `07_scalability_spark.ipynb` | size estimates, MapReduce, Spark SQL, distributed extraction and speedup, MLlib, Parquet/Hive | speedup and MLlib results |
| `08_children_and_emotion.ipynb` | comparing a child's two drawings (RQ8), what children are sad about (RQ9), how drawing sadness develops with age (RQ10) | `data/expression_results.json` |
| `09_general_image_ai_clip.ipynb` | a general image AI (CLIP) on the same test drawings: zero-shot and as features (RQ6); needs `torch` and `transformers` | `data/clip_results.json` |

Notebook 01 extracts the features once and caches them in `data/features_raw_v2.csv`
(about 10 to 20 minutes on a laptop). Later notebooks also cache their slow steps, so a
second run is quick. Delete a cache file to recompute it. Figures are saved to `figures/`.

## 4. The app (Drawing Companion)
A small Streamlit app for school counsellors, teachers and therapists. It describes the feeling a drawing
seems to express and why, compares two drawings by the same child, lists what a class wrote about, and makes
sure that worrying things a child writes are read by an adult. It does not diagnose anything and cannot tell
what happens in a child's life. The page "How to use this responsibly" inside the app explains this.

After notebooks 01, 02 and 04 have run:
```bash
python train_app_model.py      # about 5 to 10 minutes, saves models/app_model.joblib
streamlit run app.py           # opens the app in the browser
python tests/test_app_core.py  # optional: checks the word lists
```
Everything runs on your own computer, and uploaded drawings and texts are not saved.

## 5. Running without the real data
```bash
python tests/make_mock_data.py data/mock_kido 150
```
If `data/KIDO` is missing, the notebooks use this small synthetic set instead and print a
warning. Results on mock data have no meaning; it is only for checking that the code runs.

## Layout
```
kido_features.py     metadata parsing, preprocessing, 81 handcrafted features
kido_selection.py    genetic algorithm and binary particle swarm for feature selection
kido_augment.py      feature-space and image-level augmentation, scan perturbations
kido_models.py       model definitions and plain-language feature names
kido_text.py         text cleaning, stop words, stemming, emotion-word masking, themes, concern lists
kido_app_core.py     the logic behind the app
train_app_model.py   trains the models the app uses
app.py               the Streamlit app
notebooks/           the nine notebooks
tests/               mock-data generator, checks for the app
data/                KIDO and generated files (not included)
figures/             figures saved by the notebooks
```

## Avoiding data leakage
* The official test set (1,631 drawings, no child on both sides) is used once, for the final evaluation.
* Scaling, transformations, feature selection, dimensionality reduction and augmentation are steps inside scikit-learn / imbalanced-learn pipelines, so they are fitted on training folds only.
* Every cross-validation split is grouped by child, so a child's two drawings never end up on both sides.
* The final model and the screening threshold are chosen with training data only.
* Fixed random seed 42 everywhere.
