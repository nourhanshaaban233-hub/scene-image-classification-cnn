# How the photo classifier works

This guide shows how a photo gets one of six names, such as forest, sea or street. There is no code here, only diagrams and tables.

[Back to the project](README.md)

---

## 1. Architecture

```mermaid
%%{init: {'theme':'base','flowchart':{'curve':'basis','htmlLabels':true},'themeVariables':{'fontSize':'14px','primaryColor':'#D7F2EE','primaryBorderColor':'#0A7D70','primaryTextColor':'#053B35','secondaryColor':'#E4E1FA','secondaryBorderColor':'#5A48C2','secondaryTextColor':'#2A1F72','tertiaryColor':'#FDF1D2','tertiaryBorderColor':'#C98A0B','tertiaryTextColor':'#5C3E00','lineColor':'#7A8BA0','clusterBkg':'#F4F7FB','clusterBorder':'#B8C4D6','edgeLabelBackground':'#FFFFFF','actorBkg':'#D7F2EE','actorBorder':'#0A7D70','actorTextColor':'#053B35','signalColor':'#5A6B80','noteBkgColor':'#FDF1D2','noteBorderColor':'#C98A0B','labelBoxBkgColor':'#E4E1FA','cScale0':'#0A7D70','cScale1':'#5A48C2','cScale2':'#E07A5F','cScale3':'#2C62A0','cScale4':'#C98A0B','cScale5':'#C2477D','cScale6':'#4C8A2B','cScale7':'#0E9AA7','cScaleLabel0':'#ffffff','cScaleLabel1':'#ffffff','cScaleLabel2':'#ffffff','cScaleLabel3':'#ffffff','cScaleLabel4':'#ffffff','cScaleLabel5':'#ffffff','cScaleLabel6':'#ffffff','cScaleLabel7':'#ffffff'}}}%%
flowchart LR
    S0["<b>Input</b><br/>Photo<br/>150 × 150"]
    S1["<b>Prepare</b><br/>Colours from<br/>0 to 1"]
    S2["<b>Find patterns</b><br/>Edges, then shapes<br/>then scenes"]
    S3["<b>Decide</b><br/>A chance for each<br/>of 6 names"]
    S4["<b>Output</b><br/>The name with the<br/>highest chance"]
    S0 --> S1 --> S2 --> S3 --> S4
    classDef k0 fill:#D7F2EE,stroke:#0A7D70,stroke-width:1.5px,color:#053B35
    class S0 k0
    classDef k1 fill:#FDF1D2,stroke:#C98A0B,stroke-width:1.5px,color:#5C3E00
    class S1 k1
    classDef k2 fill:#E4E1FA,stroke:#5A48C2,stroke-width:1.5px,color:#2A1F72
    class S2 k2
    classDef k3 fill:#DCEBFB,stroke:#2C62A0,stroke-width:1.5px,color:#12345C
    class S3 k3
    classDef k4 fill:#E2F4D8,stroke:#4C8A2B,stroke-width:1.5px,color:#24451A
    class S4 k4
```

## 2. Steps

| Step | Input | What happens | Rule | Output |
|---|---|---|---|---|
| **1. Load** | Folders of photos | The folder name is the answer | 6 folders | Photos with names |
| **2. Prepare** | Photos | Same size, colours divided by 255 | 150 × 150 pixels, 3 colours | Numbers from 0 to 1 |
| **3. Split** | Photos | A part is kept aside | 80% to learn, 20% to check | Two sets |
| **4. Learn** | Learning set | The model guesses, measures the error and corrects itself | Error for 6 names (cross-entropy) | Trained model |
| **5. Control** | Checking set | Learning becomes slower, then stops | Speed ÷ 10 when there is no progress. Stop after 4 rounds with no progress | Best version is kept |
| **6. Answer** | Competition photos | A chance for each name | Highest wins | Result file |

## 3. Two ways to build the model

Ready knowledge (transfer learning):

```mermaid
%%{init: {'theme':'base','flowchart':{'curve':'basis','htmlLabels':true},'themeVariables':{'fontSize':'14px','primaryColor':'#D7F2EE','primaryBorderColor':'#0A7D70','primaryTextColor':'#053B35','secondaryColor':'#E4E1FA','secondaryBorderColor':'#5A48C2','secondaryTextColor':'#2A1F72','tertiaryColor':'#FDF1D2','tertiaryBorderColor':'#C98A0B','tertiaryTextColor':'#5C3E00','lineColor':'#7A8BA0','clusterBkg':'#F4F7FB','clusterBorder':'#B8C4D6','edgeLabelBackground':'#FFFFFF','actorBkg':'#D7F2EE','actorBorder':'#0A7D70','actorTextColor':'#053B35','signalColor':'#5A6B80','noteBkgColor':'#FDF1D2','noteBorderColor':'#C98A0B','labelBoxBkgColor':'#E4E1FA','cScale0':'#0A7D70','cScale1':'#5A48C2','cScale2':'#E07A5F','cScale3':'#2C62A0','cScale4':'#C98A0B','cScale5':'#C2477D','cScale6':'#4C8A2B','cScale7':'#0E9AA7','cScaleLabel0':'#ffffff','cScaleLabel1':'#ffffff','cScaleLabel2':'#ffffff','cScaleLabel3':'#ffffff','cScaleLabel4':'#ffffff','cScaleLabel5':'#ffffff','cScaleLabel6':'#ffffff','cScaleLabel7':'#ffffff'}}}%%
flowchart LR
    S0["<b>Photo</b><br/>"]
    S1["<b>Ready network</b><br/>VGG16, ResNet50 or<br/>Xception. Learned from<br/>millions of photos"]
    S2["<b>New last part</b><br/>Learns our 6 names"]
    S3["<b>Name</b><br/>"]
    S0 --> S1 --> S2 --> S3
    classDef k0 fill:#D7F2EE,stroke:#0A7D70,stroke-width:1.5px,color:#053B35
    class S0 k0
    classDef k2 fill:#E4E1FA,stroke:#5A48C2,stroke-width:1.5px,color:#2A1F72
    class S1 k2
    classDef k3 fill:#DCEBFB,stroke:#2C62A0,stroke-width:1.5px,color:#12345C
    class S2 k3
    classDef k4 fill:#E2F4D8,stroke:#4C8A2B,stroke-width:1.5px,color:#24451A
    class S3 k4
```

From zero (the best model here):

```mermaid
%%{init: {'theme':'base','flowchart':{'curve':'basis','htmlLabels':true},'themeVariables':{'fontSize':'14px','primaryColor':'#D7F2EE','primaryBorderColor':'#0A7D70','primaryTextColor':'#053B35','secondaryColor':'#E4E1FA','secondaryBorderColor':'#5A48C2','secondaryTextColor':'#2A1F72','tertiaryColor':'#FDF1D2','tertiaryBorderColor':'#C98A0B','tertiaryTextColor':'#5C3E00','lineColor':'#7A8BA0','clusterBkg':'#F4F7FB','clusterBorder':'#B8C4D6','edgeLabelBackground':'#FFFFFF','actorBkg':'#D7F2EE','actorBorder':'#0A7D70','actorTextColor':'#053B35','signalColor':'#5A6B80','noteBkgColor':'#FDF1D2','noteBorderColor':'#C98A0B','labelBoxBkgColor':'#E4E1FA','cScale0':'#0A7D70','cScale1':'#5A48C2','cScale2':'#E07A5F','cScale3':'#2C62A0','cScale4':'#C98A0B','cScale5':'#C2477D','cScale6':'#4C8A2B','cScale7':'#0E9AA7','cScaleLabel0':'#ffffff','cScaleLabel1':'#ffffff','cScaleLabel2':'#ffffff','cScaleLabel3':'#ffffff','cScaleLabel4':'#ffffff','cScaleLabel5':'#ffffff','cScaleLabel6':'#ffffff','cScaleLabel7':'#ffffff'}}}%%
flowchart LR
    S0["<b>Photo</b><br/>"]
    S1["<b>First layers</b><br/>32 and 64 filters"]
    S2["<b>Blocks with a shortcut</b><br/>The input is added<br/>to the result"]
    S3["<b>Average</b><br/>One number for<br/>each pattern"]
    S4["<b>256 units</b><br/>then 6 names"]
    S5["<b>Name</b><br/>"]
    S0 --> S1 --> S2 --> S3 --> S4 --> S5
    classDef k0 fill:#D7F2EE,stroke:#0A7D70,stroke-width:1.5px,color:#053B35
    class S0 k0
    classDef k2 fill:#E4E1FA,stroke:#5A48C2,stroke-width:1.5px,color:#2A1F72
    class S1,S2,S3 k2
    classDef k3 fill:#DCEBFB,stroke:#2C62A0,stroke-width:1.5px,color:#12345C
    class S4 k3
    classDef k4 fill:#E2F4D8,stroke:#4C8A2B,stroke-width:1.5px,color:#24451A
    class S5 k4
```

The **shortcut** lets old information pass the block. Deep networks learn better with it.

## 4. The four experiments

| Model | How it learns | Tested on | Accuracy |
|---|---|---|---|
| VGG16 | Last part first. Then its last block too, with a lower speed | Its own learning photos | 0.91 (not comparable) |
| ResNet50 | The new last part | Checking photos | 0.73 |
| **From zero, with shortcuts** | Everything, 15 rounds | Photos kept aside | **0.86** |
| Xception | Only the new last part. A search for the best settings was started | - | Not finished |

## 5. Libraries and functions

| Library | Functions | Used here for |
|---|---|---|
| Keras | `ImageDataGenerator` `flow_from_directory` | Load photos from folders, change colours to 0 to 1 |
| Keras | `VGG16` `ResNet50` `Xception` | Ready networks |
| Keras | `Conv2D` `add` `GlobalAveragePooling2D` `Dense` `Dropout` `BatchNormalization` | Parts of the networks |
| Keras | `EarlyStopping` `ReduceLROnPlateau` | Stop or slow down at the right time |
| OpenCV | `imread` `resize` | Read and resize in the model from zero |
| NumPy | `argmax` | Take the highest chance |

## 6. Limits

- The results of the four models are not from the same test photos, so only 0.86 and 0.73 can be compared, and with care.
- Glaciers and mountains are often mixed up.
- Next step: test all four on the same photos, and turn or flip the learning photos to get more examples.

---

[Back to the project](README.md)
