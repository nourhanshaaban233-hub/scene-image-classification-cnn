# 🏔️ Scene Classification: What Is in This Photo?

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/overview-dark.svg">
  <img src="assets/overview-light.svg" width="480" alt="A model sorts landscape photos into six types. One example photo of each type: buildings, forest, glacier, mountain, sea and street. 6th place in the Sprints AI competition. 86% of unseen photos correct.">
</picture>
</p>

A model looks at a photo and says whether it shows buildings, a forest, a glacier, a mountain, the sea or a street. Built for the Sprints AI and ML summer program competition on Kaggle, where it finished **6th**.

- **Problem:** Some scenes look alike, such as glaciers and mountains, and the photos are small (150×150 pixels).
- **What I did:** Compared four models: three that already learned from millions of photos, and one built from scratch.
- **Result:** 6th place. The model built from scratch names 86% of photos it had never seen correctly.

**[Open the best notebook](notebooks/03_cnn_end_to_end_pipeline.ipynb)** · **[Compare the four experiments](notebooks/README.md)** · [Run it yourself](#how-to-run)

*Python, TensorFlow, Keras · Sprints AI and ML Summer Program, July to October 2022*

---

## Results in detail

| Model | Tested on | Accuracy |
|---|---|---|
| **Residual CNN, built from scratch** | **About 2,800 photos kept aside** | **0.86** |
| ResNet50 | Validation photos | 0.73 |
| VGG16, fine-tuned | Its own training photos | 0.91 |

VGG16's 0.91 is not comparable with the others: it was measured on photos the model had already seen.

## The four experiments

All models use 150×150 RGB images, with an 80/20 train/validation split, early stopping and learning-rate reduction on plateau.

| # | Notebook | Model | Idea |
|---|---|---|---|
| 1 | `01_vgg16_transfer_learning` | **VGG16** (ImageNet) + dense head | Freeze the base, train the head, then fine-tune from `block5_conv1` with a lower learning rate |
| 2 | `02_resnet50_transfer_learning` | **ResNet50** (ImageNet) | Transfer learning with early stopping and learning-rate decay |
| 3 | `03_cnn_end_to_end_pipeline` | **Custom residual CNN** (Keras functional API) | Built from scratch with skip connections; full pipeline from image loading to predictions on unseen test images |
| 4 | `04_xception_and_hyperparameter_search` | **Xception** (ImageNet) + BatchNorm dense head | Deeper pretrained backbone, plus a search grid over dropout, batch size, epochs and neurons |

📖 **[Experiment guide](notebooks/README.md):** the architecture, training recipe and result of each notebook.

## How it works

```mermaid
%%{init: {'theme':'base','flowchart':{'curve':'basis','htmlLabels':true},'themeVariables':{'fontFamily':'Segoe UI, Inter, Helvetica, Arial, sans-serif','fontSize':'14px','primaryColor':'#D7F2EE','primaryBorderColor':'#0A7D70','primaryTextColor':'#053B35','secondaryColor':'#E4E1FA','secondaryBorderColor':'#5A48C2','secondaryTextColor':'#2A1F72','tertiaryColor':'#FDF1D2','tertiaryBorderColor':'#C98A0B','tertiaryTextColor':'#5C3E00','lineColor':'#7A8BA0','clusterBkg':'#F4F7FB','clusterBorder':'#B8C4D6','edgeLabelBackground':'#FFFFFF','actorBkg':'#D7F2EE','actorBorder':'#0A7D70','actorTextColor':'#053B35','signalColor':'#5A6B80','noteBkgColor':'#FDF1D2','noteBorderColor':'#C98A0B','labelBoxBkgColor':'#E4E1FA','cScale0':'#0A7D70','cScale1':'#5A48C2','cScale2':'#E07A5F','cScale3':'#2C62A0','cScale4':'#C98A0B','cScale5':'#C2477D','cScale6':'#4C8A2B','cScale7':'#0E9AA7','cScaleLabel0':'#ffffff','cScaleLabel1':'#ffffff','cScaleLabel2':'#ffffff','cScaleLabel3':'#ffffff','cScaleLabel4':'#ffffff','cScaleLabel5':'#ffffff','cScaleLabel6':'#ffffff','cScaleLabel7':'#ffffff'}}}%%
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
    classDef c0 fill:#D7F2EE,stroke:#0A7D70,stroke-width:1.5px,color:#053B35
    class A,H c0
    classDef c1 fill:#E4E1FA,stroke:#5A48C2,stroke-width:1.5px,color:#2A1F72
    class B,I c1
    classDef c2 fill:#FCE3DA,stroke:#E07A5F,stroke-width:1.5px,color:#6B2A17
    class C c2
    classDef c3 fill:#DCEBFB,stroke:#2C62A0,stroke-width:1.5px,color:#12345C
    class D c3
    classDef c4 fill:#FDF1D2,stroke:#C98A0B,stroke-width:1.5px,color:#5C3E00
    class E c4
    classDef c5 fill:#FBE0EC,stroke:#C2477D,stroke-width:1.5px,color:#5E1638
    class F c5
    classDef c6 fill:#E2F4D8,stroke:#4C8A2B,stroke-width:1.5px,color:#24451A
    class G c6
```

## What I learned

- Fine-tuning only the top convolutional block of a pretrained network gives large gains over training the head alone.
- A small residual CNN trained from scratch can compete with heavier pretrained models on 150×150 images.
- Early stopping with `restore_best_weights` and learning-rate decay keeps validation accuracy stable.

## How to run

```bash
git clone https://github.com/nourhanshaaban233-hub/scene-image-classification-cnn.git
cd scene-image-classification-cnn
pip install -r requirements.txt
jupyter lab notebooks/
```

The notebooks were run on Kaggle. Set `train_path` and `test_path` to your copy of the competition data (`Scenes training set`, `Scenes testing test`).

---

**Nourhan Aly El-Deweek** · [LinkedIn](https://www.linkedin.com/in/nourhan-aly-el-deweek-09853a221) · [More projects](https://github.com/nourhanshaaban233-hub)
