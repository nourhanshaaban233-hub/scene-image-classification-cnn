# 🏔️ Scene Classification · Sprints AI & ML Competition 2022

**🏆 6th place** in the Sprints AI & ML Summer Program Kaggle competition (Jul–Oct 2022).

Classify natural and urban scenes into **6 classes** (buildings, forest, glacier, mountain, sea, street) using transfer learning and a custom residual CNN.

![Python](https://img.shields.io/badge/Python-3.8-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow%20%2F%20Keras-CNN-FF6F00?logo=tensorflow&logoColor=white)
![Kaggle](https://img.shields.io/badge/Kaggle-Competition-20BEFF?logo=kaggle&logoColor=white)
![Task](https://img.shields.io/badge/Task-Image%20Classification-5A48C2)

<p align="center">
  <img src="assets/01_vgg16_transfer_learning_c006.png" width="60%" alt="One sample image from each of the 6 scene classes">
</p>
<p align="center"><sub>One training image per class</sub></p>

---

## Approach

I compared four modelling strategies on 150×150 RGB images, with an 80/20 train/validation split, early stopping and learning-rate reduction on plateau.

| # | Notebook | Model | Idea |
|---|---|---|---|
| 1 | `01_vgg16_transfer_learning` | **VGG16** (ImageNet) + dense head | Freeze the base, train the head, then fine-tune from `block5_conv1` with a lower learning rate |
| 2 | `02_resnet50_transfer_learning` | **ResNet50** (ImageNet) | Transfer learning with early stopping and learning-rate decay |
| 3 | `03_cnn_end_to_end_pipeline` | **Custom residual CNN** (Keras functional API) | Built from scratch with skip connections; full pipeline from image loading to predictions on unseen test images |
| 4 | `04_xception_and_hyperparameter_search` | **Xception** (ImageNet) + BatchNorm dense head | Deeper pretrained backbone, plus a search grid over dropout, batch size, epochs and neurons |

## Architecture

```mermaid
flowchart LR
    A[Scene images<br/>6 classes] --> B[Resize 150×150<br/>rescale 1/255]
    B --> C{Backbone}
    C -->|Transfer learning| D[VGG16 · ResNet50 · Xception<br/>ImageNet weights]
    C -->|From scratch| E[Residual CNN<br/>Conv2D + skip connections]
    D --> F[Dense head<br/>Dropout / BatchNorm]
    E --> F
    F --> G[Softmax · 6 classes]
    G --> H[Early stopping<br/>+ ReduceLROnPlateau]
    H --> I[Predictions on<br/>competition test set]
```

## Results (from the notebooks)

| Model | Metric | Score |
|---|---|---|
| VGG16, fine-tuned | Training accuracy | 0.91 |
| Custom residual CNN | Accuracy on the held-out split | **0.86** |
| ResNet50 | Validation accuracy | 0.73 |
| Competition | Leaderboard | **6th place** |

## How to run

```bash
git clone https://github.com/nourhanshaaban233-hub/scene-image-classification-cnn.git
cd scene-image-classification-cnn
pip install -r requirements.txt
jupyter lab notebooks/
```

The notebooks were run on Kaggle. Set `train_path` and `test_path` to your copy of the competition data (`Scenes training set`, `Scenes testing test`).

## What I learned

- Fine-tuning only the top convolutional block of a pretrained network gives large gains over training the head alone.
- A small residual CNN trained from scratch can compete with heavier pretrained models on 150×150 images.
- Early stopping with `restore_best_weights` and learning-rate decay keeps validation accuracy stable.

---

**Nourhan Aly El-Deweek** · [LinkedIn](https://www.linkedin.com/in/nourhan-aly-el-deweek-09853a221)
