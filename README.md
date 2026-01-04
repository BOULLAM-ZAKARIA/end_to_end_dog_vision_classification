# 🐶 Dog Vision — End-to-End Dog Breed Classification (Kaggle)

An end-to-end **multi-class image classification** project that predicts a dog’s breed from a photo using **transfer learning** with **MobileNetV2** (TensorFlow Hub) and a lightweight Keras head.

> Dataset: **Kaggle — Dog Breed Identification** (120 breeds, ~10k labeled training images)

---

## Project highlights

- **Problem**: Given a dog image, predict one of **120** possible breeds.
- **Approach**: **Transfer learning** using a pretrained **MobileNetV2** backbone from **TensorFlow Hub**, then a **Dense softmax** classifier.
- **Training setup**: `tf.data` pipelines, categorical cross-entropy, **Adam**, **EarlyStopping**, and **TensorBoard** tracking.
- **Result (quick experiment)**: **~63% validation accuracy** on a **1,000-image subset** (80/20 split) with `IMG_SIZE=224` and `BATCH_SIZE=32`.

---

## Tech stack

- Python
- TensorFlow / Keras
- TensorFlow Hub (`mobilenet_v2_130_224`)
- scikit-learn (train/val split)
- pandas (labels handling)
- Jupyter Notebook (Colab friendly)

---

## Repo contents

- `end_to_end_dog_vision_classification.ipynb` — main notebook (data prep → training → evaluation → inference)

---

## Method overview

1. **Load labels** from `labels.csv` and map image IDs → breed labels  
2. **Preprocess images**
   - Decode JPEG → resize to **224×224** → normalize to `[0,1]`
3. **Build data batches** with `tf.data` (shuffle, batch, prefetch)
4. **Model**
   - Backbone: TF Hub MobileNetV2  
     `https://tfhub.dev/google/imagenet/mobilenet_v2_130_224/classification/4`
   - Head: Dense layer with `softmax` over `120` breeds
5. **Train + monitor**
   - EarlyStopping (patience=3)
   - TensorBoard logs
6. **Evaluate** on validation set + run predictions for sample images

---

## Results

| Setup | Train set | Val set | Val accuracy | Val loss |
|------|-----------:|--------:|-------------:|---------:|
| Quick run (subset) | 800 | 200 | **0.63** | **1.26** |

**Note:** This metric comes from the notebook’s fast prototype run on a 1,000-image subset (use the full dataset for stronger generalization).

---

## How to run (local)

### 1) Create environment
```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
source .venv/bin/activate

pip install -U pip
pip install tensorflow tensorflow-hub pandas scikit-learn matplotlib jupyter
