# CIFAR-10 Image Classifier with Transfer Learning

Frozen MobileNetV2 (ImageNet weights) + small trainable head, fine-tuned on
CIFAR-10, targeting >80% test accuracy. Includes training curves, a
confusion matrix, and an honest look at what the model gets wrong.

## ⚠️ A note on how this was produced

This notebook was authored and validated for correctness (structure, API
usage, shapes) in a sandboxed environment that has **no internet access to
Google's model-weight servers or the CIFAR-10 dataset host** — only package
registries (PyPI/npm/GitHub) are reachable. So the code has **not been
executed end-to-end here**, and the outputs (curves, confusion matrix,
misclassified images, the saved `.h5`) are not yet baked into the repo.

**Run it yourself in ~10–15 minutes** — see setup below. This is standard,
well-tested Keras/TensorFlow code (no exotic APIs), so it should run
cleanly as-is.

## What's in this repo

- `cifar10_transfer_learning.ipynb` — the full notebook: data loading,
  augmentation, model build, training (head + fine-tune), evaluation
- `README.md` — this file

Running the notebook will additionally produce:
- `cifar10_mobilenetv2.h5` — the saved trained model
- `training_curves.png` — accuracy/loss over epochs
- `confusion_matrix.png` — 10x10 confusion matrix on the test set
- `misclassified_examples.png` — 10 misclassified test images with predictions

## Setup

### Option A — Google Colab (recommended, free GPU)
1. Go to [colab.research.google.com](https://colab.research.google.com/) and upload `cifar10_transfer_learning.ipynb`
2. **Runtime → Change runtime type → T4 GPU**
3. **Runtime → Run all**
4. Training takes roughly 10–15 minutes on a T4. The notebook downloads
   CIFAR-10 automatically via `keras.datasets.cifar10.load_data()` and the
   MobileNetV2 ImageNet weights automatically via `keras.applications`.

### Option B — Local machine
```bash
python -m venv venv
source venv/bin/activate         # Windows: venv\Scripts\activate
pip install tensorflow scikit-learn matplotlib seaborn jupyter
jupyter notebook cifar10_transfer_learning.ipynb
```
Then Run All. CPU-only will work but expect 45–90+ minutes; a GPU (CUDA-enabled TensorFlow) is strongly recommended.

## Approach

1. **Data**: CIFAR-10 (50k train / 10k test, 32×32 RGB), with a 10% carve-out for validation.
2. **Resize to 96×96**: MobileNetV2's learned filters transfer poorly at native 32×32 resolution (too small for its stride pattern); 96×96 is a practical middle ground between transfer quality and compute cost.
3. **Augmentation** (train only): random horizontal flip + pad-and-random-crop, applied in a `tf.data` pipeline so it's cheap and doesn't blow up memory.
4. **Model**: `MobileNetV2(weights='imagenet', include_top=False)`, frozen → `GlobalAveragePooling2D` → `Dropout` → `Dense(128, relu)` → `Dropout` → `Dense(10, softmax)`.
5. **Two-phase training**:
   - Phase 1: train only the new head, backbone frozen, `Adam(1e-3)`.
   - Phase 2: unfreeze the last ~30 layers of MobileNetV2, fine-tune the whole thing at `Adam(1e-5)`.
6. **Evaluation**: test accuracy/loss, classification report, confusion matrix, and manual inspection of 10 misclassified examples with a hypothesis for each type of failure (adjacent-class confusion, upscaling artifacts, atypical pose, ImageNet/CIFAR domain mismatch).

## Reflection

*(To be filled in with real numbers after running — see the notebook's
final section. Keep it short and honest: final accuracy, what helped,
what didn't, what you'd try next. That's more valuable to a reviewer than
a longer pipeline.)*

## Real-life relevance

This mirrors a very common ML-role deliverable: not "build the biggest
model," but "get a solid baseline up fast using transfer learning, and be
honest and clear about where it still fails." The confusion matrix and
misclassified-example review matter more here than squeezing out an extra
percentage point of accuracy.