# 🧪 Scene Classification · Experiment Guide

Four experiments behind the **6th-place** finish in the Sprints AI & ML Kaggle competition. Each notebook tests one idea; this page explains what each one does, how it's built and what it scored.

![Keras](https://img.shields.io/badge/TensorFlow%20%2F%20Keras-CNN-FF6F00?logo=tensorflow&logoColor=white)
![Images](https://img.shields.io/badge/Input-150×150%20RGB-2C62A0)
![Classes](https://img.shields.io/badge/Classes-6-5A48C2)

---

## Experiment map

```mermaid
%%{init: {'theme':'base','flowchart':{'curve':'basis','htmlLabels':true},'themeVariables':{'fontFamily':'Segoe UI, Inter, Helvetica, Arial, sans-serif','fontSize':'14px','primaryColor':'#D7F2EE','primaryBorderColor':'#0A7D70','primaryTextColor':'#053B35','secondaryColor':'#E4E1FA','secondaryBorderColor':'#5A48C2','secondaryTextColor':'#2A1F72','tertiaryColor':'#FDF1D2','tertiaryBorderColor':'#C98A0B','tertiaryTextColor':'#5C3E00','lineColor':'#7A8BA0','clusterBkg':'#F4F7FB','clusterBorder':'#B8C4D6','edgeLabelBackground':'#FFFFFF','actorBkg':'#D7F2EE','actorBorder':'#0A7D70','actorTextColor':'#053B35','signalColor':'#5A6B80','noteBkgColor':'#FDF1D2','noteBorderColor':'#C98A0B','labelBoxBkgColor':'#E4E1FA','cScale0':'#0A7D70','cScale1':'#5A48C2','cScale2':'#E07A5F','cScale3':'#2C62A0','cScale4':'#C98A0B','cScale5':'#C2477D','cScale6':'#4C8A2B','cScale7':'#0E9AA7','cScaleLabel0':'#ffffff','cScaleLabel1':'#ffffff','cScaleLabel2':'#ffffff','cScaleLabel3':'#ffffff','cScaleLabel4':'#ffffff','cScaleLabel5':'#ffffff','cScaleLabel6':'#ffffff','cScaleLabel7':'#ffffff'}}}%%
flowchart TB
    D[(Scenes dataset<br/>buildings · forest · glacier ·<br/>mountain · sea · street)] --> E1 & E2 & E3 & E4
    subgraph TL["Transfer learning (ImageNet weights)"]
        E1[01 · VGG16<br/>freeze → fine-tune block5]
        E2[02 · ResNet50<br/>early stopping + LR decay]
        E4[04 · Xception<br/>+ hyperparameter grid]
    end
    subgraph SC["From scratch"]
        E3[03 · Residual CNN<br/>full end-to-end pipeline]
    end
    E1 --> R1[train acc 0.91]
    E2 --> R2[val acc 0.73]
    E3 --> R3[held-out acc 0.86 ⭐]
    E4 --> R4[search set-up]
    classDef c0 fill:#D7F2EE,stroke:#0A7D70,stroke-width:1.5px,color:#053B35
    class R1 c0
    classDef c1 fill:#E4E1FA,stroke:#5A48C2,stroke-width:1.5px,color:#2A1F72
    class R2 c1
    classDef c2 fill:#FCE3DA,stroke:#E07A5F,stroke-width:1.5px,color:#6B2A17
    class D,R3 c2
    classDef c3 fill:#DCEBFB,stroke:#2C62A0,stroke-width:1.5px,color:#12345C
    class E1,R4 c3
    classDef c4 fill:#FDF1D2,stroke:#C98A0B,stroke-width:1.5px,color:#5C3E00
    class E2 c4
    classDef c5 fill:#FBE0EC,stroke:#C2477D,stroke-width:1.5px,color:#5E1638
    class E3 c5
    classDef c6 fill:#E2F4D8,stroke:#4C8A2B,stroke-width:1.5px,color:#24451A
    class E4 c6
    style TL fill:#F4F7FB,stroke:#B8C4D6,stroke-width:1px,color:#33415C
    style SC fill:#F4F7FB,stroke:#B8C4D6,stroke-width:1px,color:#33415C
```

---

## 01 · VGG16 transfer learning

```mermaid
%%{init: {'theme':'base','flowchart':{'curve':'basis','htmlLabels':true},'themeVariables':{'fontFamily':'Segoe UI, Inter, Helvetica, Arial, sans-serif','fontSize':'14px','primaryColor':'#D7F2EE','primaryBorderColor':'#0A7D70','primaryTextColor':'#053B35','secondaryColor':'#E4E1FA','secondaryBorderColor':'#5A48C2','secondaryTextColor':'#2A1F72','tertiaryColor':'#FDF1D2','tertiaryBorderColor':'#C98A0B','tertiaryTextColor':'#5C3E00','lineColor':'#7A8BA0','clusterBkg':'#F4F7FB','clusterBorder':'#B8C4D6','edgeLabelBackground':'#FFFFFF','actorBkg':'#D7F2EE','actorBorder':'#0A7D70','actorTextColor':'#053B35','signalColor':'#5A6B80','noteBkgColor':'#FDF1D2','noteBorderColor':'#C98A0B','labelBoxBkgColor':'#E4E1FA','cScale0':'#0A7D70','cScale1':'#5A48C2','cScale2':'#E07A5F','cScale3':'#2C62A0','cScale4':'#C98A0B','cScale5':'#C2477D','cScale6':'#4C8A2B','cScale7':'#0E9AA7','cScaleLabel0':'#ffffff','cScaleLabel1':'#ffffff','cScaleLabel2':'#ffffff','cScaleLabel3':'#ffffff','cScaleLabel4':'#ffffff','cScaleLabel5':'#ffffff','cScaleLabel6':'#ffffff','cScaleLabel7':'#ffffff'}}}%%
flowchart LR
    IN[150×150×3] --> VGG[VGG16 conv base<br/>frozen] --> FL[Flatten] --> D1[Dense 250 · ReLU] --> DO[Dropout 0.5] --> OUT[Dense 6 · softmax]
    classDef c0 fill:#D7F2EE,stroke:#0A7D70,stroke-width:1.5px,color:#053B35
    class IN c0
    classDef c1 fill:#E4E1FA,stroke:#5A48C2,stroke-width:1.5px,color:#2A1F72
    class VGG c1
    classDef c2 fill:#FCE3DA,stroke:#E07A5F,stroke-width:1.5px,color:#6B2A17
    class FL c2
    classDef c3 fill:#DCEBFB,stroke:#2C62A0,stroke-width:1.5px,color:#12345C
    class D1 c3
    classDef c4 fill:#FDF1D2,stroke:#C98A0B,stroke-width:1.5px,color:#5C3E00
    class DO c4
    classDef c5 fill:#FBE0EC,stroke:#C2477D,stroke-width:1.5px,color:#5E1638
    class OUT c5
```

| Phase | What's trainable | Optimiser |
|---|---|---|
| 1 · Train the head | Only the dense layers | Nadam, lr 2e-5 |
| 2 · Fine-tune | Head + VGG16 from `block5_conv1` | Nadam, lr 1e-5 |

Batch 20, up to 20 epochs, Keras image generators. **Training accuracy 0.91.** Unfreezing only the last block gives the gain without destroying the pretrained features.

## 02 · ResNet50 transfer learning

ResNet50 base with a new classification head, `EarlyStopping(restore_best_weights=True)` and `ReduceLROnPlateau`. **Validation accuracy 0.73** (training 0.72), so it isn't overfitting, but in this set-up it learned these scenes less well than VGG16.

## 03 · Custom residual CNN: the end-to-end pipeline ⭐

```mermaid
%%{init: {'theme':'base','flowchart':{'curve':'basis','htmlLabels':true},'themeVariables':{'fontFamily':'Segoe UI, Inter, Helvetica, Arial, sans-serif','fontSize':'14px','primaryColor':'#D7F2EE','primaryBorderColor':'#0A7D70','primaryTextColor':'#053B35','secondaryColor':'#E4E1FA','secondaryBorderColor':'#5A48C2','secondaryTextColor':'#2A1F72','tertiaryColor':'#FDF1D2','tertiaryBorderColor':'#C98A0B','tertiaryTextColor':'#5C3E00','lineColor':'#7A8BA0','clusterBkg':'#F4F7FB','clusterBorder':'#B8C4D6','edgeLabelBackground':'#FFFFFF','actorBkg':'#D7F2EE','actorBorder':'#0A7D70','actorTextColor':'#053B35','signalColor':'#5A6B80','noteBkgColor':'#FDF1D2','noteBorderColor':'#C98A0B','labelBoxBkgColor':'#E4E1FA','cScale0':'#0A7D70','cScale1':'#5A48C2','cScale2':'#E07A5F','cScale3':'#2C62A0','cScale4':'#C98A0B','cScale5':'#C2477D','cScale6':'#4C8A2B','cScale7':'#0E9AA7','cScaleLabel0':'#ffffff','cScaleLabel1':'#ffffff','cScaleLabel2':'#ffffff','cScaleLabel3':'#ffffff','cScaleLabel4':'#ffffff','cScaleLabel5':'#ffffff','cScaleLabel6':'#ffffff','cScaleLabel7':'#ffffff'}}}%%
flowchart LR
    P[Read image paths<br/>+ labels → DataFrame] --> A[Resize & convert<br/>to pixel arrays] --> T[Normalise /<br/>transform] --> S[Train / val split]
    S --> M[Residual CNN<br/>Conv2D blocks +<br/>skip connections]
    M --> EV[Evaluate:<br/>accuracy 0.86]
    EV --> U[Predict unseen<br/>test images → submission]
    classDef c0 fill:#D7F2EE,stroke:#0A7D70,stroke-width:1.5px,color:#053B35
    class P c0
    classDef c1 fill:#E4E1FA,stroke:#5A48C2,stroke-width:1.5px,color:#2A1F72
    class A c1
    classDef c2 fill:#FCE3DA,stroke:#E07A5F,stroke-width:1.5px,color:#6B2A17
    class T c2
    classDef c3 fill:#DCEBFB,stroke:#2C62A0,stroke-width:1.5px,color:#12345C
    class S c3
    classDef c4 fill:#FDF1D2,stroke:#C98A0B,stroke-width:1.5px,color:#5C3E00
    class M c4
    classDef c5 fill:#FBE0EC,stroke:#C2477D,stroke-width:1.5px,color:#5E1638
    class EV c5
    classDef c6 fill:#E2F4D8,stroke:#4C8A2B,stroke-width:1.5px,color:#24451A
    class U c6
```

Built with the Keras functional API so skip connections can add a block's input to its output. This is the **most complete notebook**: it goes from raw files to competition predictions. It reached **0.86 accuracy** on the held-out split (training 0.90, validation 0.84), close to the much heavier pretrained models.

## 04 · Xception + hyperparameter search

Same two-phase recipe as VGG16 on an **Xception** backbone, plus a search space for the head:

| Hyperparameter | Values searched |
|---|---|
| Dropout rate | several rates |
| Batch size | 10, 20, 30, 50, 100, 200 |
| Epochs | several |
| Neurons in the dense layer | several |

Set up for `GridSearchCV` / `RandomizedSearchCV`; the saved notebook has no final score.

---

## Lessons across the four experiments

1. **Fine-tune the top block, not the whole network:** big gains, little overfitting.
2. **A small residual CNN can compete** with heavy pretrained models on 150×150 images.
3. **Early stopping + learning-rate decay** keep validation accuracy stable.

[← Back to the project](../README.md) · **Nourhan Aly El-Deweek** · [LinkedIn](https://www.linkedin.com/in/nourhan-aly-el-deweek-09853a221)
