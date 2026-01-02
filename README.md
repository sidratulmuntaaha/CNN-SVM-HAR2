@@ -1,639 +1,448 @@
# CNN-SVM Human Activity Recognition - Complete Code Explanation
# Human Activity Recognition with GA-Optimized Keyframe Extraction

This document provides a comprehensive step-by-step explanation of the `CNN_SVM_HAR_Complete.ipynb` notebook with examples.

---
A comprehensive Human Activity Recognition (HAR) system combining **Genetic Algorithm (GA)** optimized keyframe selection, **ResNet-50** feature extraction, and **Linear SVM** classification for the **MSRDailyActivity3D** dataset.

## 📋 Table of Contents

1. [Overview](#overview)
2. [Setup & Configuration](#1-setup--configuration)
3. [VideoDataset Class](#2-videodataset-class)
4. [Data Transformations](#3-data-transformations)
5. [Visualization Functions](#4-visualization-functions)
6. [ResNet Feature Extractor](#5-resnet-feature-extractor)
7. [Fine-Tuning the CNN](#6-fine-tuning-the-cnn)
8. [Feature Extraction](#7-feature-extraction)
9. [SVM Training](#8-svm-training)
10. [Complete Pipeline Flow](#complete-pipeline-flow)
- [Overview](#overview)
- [System Architecture](#system-architecture)
- [Pipeline Workflow](#pipeline-workflow)
- [Detailed Code Walkthrough](#detailed-code-walkthrough)
- [Key Components](#key-components)
- [Requirements](#requirements)
- [Configuration](#configuration)
- [Results & Visualizations](#results--visualizations)
- [File Outputs](#file-outputs)

---

## Overview

This notebook implements a **Human Activity Recognition (HAR)** system using a hybrid **CNN-SVM architecture**:

```
┌────────────────┐      ┌───────────────────┐      ┌─────────────────┐      ┌─────────────┐
│  Video Files   │─────▶│ Random Frame      │─────▶│ ResNet-50       │─────▶│ Linear SVM  │
│  (.avi)        │      │ Extraction        │      │ (Feature        │      │ Classifier  │
│                │      │ + Augmentation    │      │  Extractor)     │      │             │
└────────────────┘      └───────────────────┘      └─────────────────┘      └─────────────┘
                                                       ▼ 2048-D
                                                       Features
```
This implementation addresses the challenge of recognizing human activities from video sequences by:

### Dataset: MSRDailyActivity3D
- **16 Activity Classes** (Drinking, Eating, Walking, etc.)
- **Video Format**: .avi files
- **Structure**: `root/Class_Name/video_file.avi`
1. **Intelligent Frame Selection**: Using Genetic Algorithm to select the most informative keyframes
2. **Deep Feature Learning**: Fine-tuning ResNet-50 on selected keyframes
3. **Robust Classification**: Video-level feature aggregation with Linear SVM

---
### Key Innovations

## 1. Setup & Configuration
| Feature | Description |
|---------|-------------|
| **Proxy-based GA** | Uses 32×32 grayscale thumbnails for fast SSIM computation |
| **Coverage-Redundancy Balance** | Fitness function maximizes coverage while minimizing redundancy |
| **Video-Level Aggregation** | Average pooling of keyframe features for classification |

### 1.1 Plot Styling
---

```python
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")
## System Architecture

```mermaid
flowchart TB
    subgraph Input["📹 Input Layer"]
        V[("Video Files<br/>.avi format")]
    end

    subgraph GA["🧬 GA Keyframe Selection"]
        P["Create Proxy Frames<br/>(32×32 Grayscale)"]
        F["Fitness Evaluation<br/>(SSIM-based)"]
        S["Select Best Keyframes<br/>(5 frames/video)"]
    end

    subgraph CNN["🔷 CNN Feature Extraction"]
        R["ResNet-50<br/>(Pretrained)"]
        FT["Fine-Tune on<br/>Keyframes"]
        FE["Extract 2048-D<br/>Features"]
    end

    subgraph AGG["📊 Aggregation"]
        AVG["Average Pooling<br/>(Video-Level)"]
    end

    subgraph SVM["🎯 SVM Classification"]
        CL["Linear SVM<br/>Classifier"]
        PR["Activity<br/>Prediction"]
    end

    V --> P
    P --> F
    F --> S
    S --> R
    R --> FT
    FT --> FE
    FE --> AVG
    AVG --> CL
    CL --> PR

    style Input fill:#e1f5fe,stroke:#01579b
    style GA fill:#f3e5f5,stroke:#7b1fa2
    style CNN fill:#e8f5e9,stroke:#2e7d32
    style AGG fill:#fff3e0,stroke:#e65100
    style SVM fill:#fce4ec,stroke:#c2185b
```

| Line | What it does |
|------|--------------|
| `plt.style.use('seaborn-v0_8-darkgrid')` | Sets matplotlib to use a dark grid theme for professional-looking plots |
| `sns.set_palette("husl")` | Uses HUSL color palette for visually distinct, evenly-spaced colors |

### 1.2 Random Seeds for Reproducibility

```python
SEED = 42
random.seed(SEED)      # Python's random module
np.random.seed(SEED)   # NumPy's random
torch.manual_seed(SEED) # PyTorch CPU operations
if torch.cuda.is_available():
    torch.cuda.manual_seed(SEED)  # PyTorch GPU operations
```
---

**What is a Seed?**
## Pipeline Workflow

A **seed** is a starting number given to a random number generator that determines the sequence of "random" numbers it produces.
### End-to-End Process

- **Same seed** → Same sequence of random numbers → Same results
- **Different seed** → Different sequence → Different results
- **No seed** → Uses system time → Different results every run
```mermaid
flowchart LR
    subgraph Phase1["Phase 1: Data Processing"]
        A[Load Videos] --> B[Extract Frames]
        B --> C[Create Proxy<br/>32×32 Gray]
    end

**Example:**
```python
random.seed(42)
random.randint(1, 100)  # → 82 (always same with seed=42)
```
    subgraph Phase2["Phase 2: GA Selection"]
        C --> D[Initialize<br/>Population]
        D --> E[Evaluate<br/>Fitness]
        E --> F{Generations<br/>Complete?}
        F -->|No| G[Selection &<br/>Crossover]
        G --> H[Mutation]
        H --> E
        F -->|Yes| I[Best Keyframes]
    end

### 1.3 Environment Info
    subgraph Phase3["Phase 3: CNN Training"]
        I --> J[Create Dataset]
        J --> K[Fine-tune<br/>ResNet-50]
    end

```python
print(f"PyTorch Version: {torch.__version__}")
print(f"OpenCV Version: {cv2.__version__}")
print(f"CUDA Available: {torch.cuda.is_available()}")
```
    subgraph Phase4["Phase 4: Classification"]
        K --> L[Extract Features]
        L --> M[Train SVM]
        M --> N[Evaluate]
    end

**Example Output:**
```
PyTorch Version: 2.9.0+cu126
OpenCV Version: 4.12.0
CUDA Available: True
GPU: Tesla T4
    style Phase1 fill:#e3f2fd
    style Phase2 fill:#f3e5f5
    style Phase3 fill:#e8f5e9
    style Phase4 fill:#fff8e1
```

---

## 2. VideoDataset Class

This custom PyTorch Dataset class handles loading video files and extracting frames.

### 2.1 The `__init__` Method
## Detailed Code Walkthrough

```python
def __init__(self, video_paths, labels, class_to_idx, transform=None, is_train=True):
    self.video_paths = video_paths    # Store list of video file paths
    self.labels = labels              # Store corresponding labels (0, 1, 2, ...)
    self.class_to_idx = class_to_idx  # Store class name → index mapping
    self.transform = transform        # Store image transformations
    self.is_train = is_train          # Store whether this is training data
```

### 2.2 The `__len__` Method
### Section 1: Setup & Dependencies

```python
def __len__(self):
    return len(self.video_paths)  # Returns total number of videos
# Install required packages
!pip install pygad scikit-image -q
```

### 2.3 The `__getitem__` Method (Core Logic)
**Purpose**: Install `pygad` for genetic algorithm and `scikit-image` for SSIM computation.

```python
def __getitem__(self, idx):
    video_path = self.video_paths[idx]
    label = self.labels[idx]
    
    # Open video with OpenCV
    cap = cv2.VideoCapture(video_path)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Select random frame
    random_frame_idx = random.randint(0, frame_count - 1)
    cap.set(cv2.CAP_PROP_POS_FRAMES, random_frame_idx)
    ret, frame = cap.read()
    
    cap.release()
    
    # Convert BGR → RGB → PIL Image
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    frame = Image.fromarray(frame)
    
    # Apply transformations
    if self.transform:
        frame = self.transform(frame)
    
    return frame, label
```
**Key Imports**:
- `torch`, `torchvision`: Deep learning framework
- `cv2`, `PIL`: Image processing
- `pygad`: Genetic algorithm library
- `sklearn`: Machine learning utilities

**Flow:**
```
Video: [Frame0][Frame1][Frame2]...[Frame299]
                         ↑
              random_frame_idx = 147 (picked randomly)
```

**Why Random Frames?**
Each epoch samples different frames, effectively augmenting data temporally without loading entire videos.

### 2.4 What is PIL Image?

**PIL (Python Imaging Library)** is represented by `PIL.Image` - a standard Python format for images.

| Format | Type | Used By |
|--------|------|---------|
| **NumPy array** | `np.ndarray` | OpenCV, NumPy operations |
| **PIL Image** | `PIL.Image.Image` | PyTorch transforms, image saving |
---

PyTorch's `torchvision.transforms` expects PIL Images as input.
### Section 2: GA Keyframe Extraction

### 2.5 The `load_video_dataset` Function
#### 2.1 Frame Extraction with Proxies

```python
def load_video_dataset(data_root):
    # Get all class directories
    class_dirs = sorted([d for d in os.listdir(data_root) 
                        if os.path.isdir(os.path.join(data_root, d))])
    
    # Create mappings
    class_to_idx = {cls_name: idx for idx, cls_name in enumerate(class_dirs)}
    idx_to_class = {idx: cls_name for cls_name, idx in class_to_idx.items()}
```mermaid
flowchart LR
    A["Video File"] --> B["Read Frame"]
    B --> C["Store Full<br/>Resolution"]
    B --> D["Convert to<br/>Grayscale"]
    D --> E["Resize to<br/>32×32"]
    E --> F["Store Proxy"]
    
    # Load all video paths and labels
    for class_name in class_dirs:
        video_files = [f for f in os.listdir(class_dir) if f.endswith('.avi')]
        for video_file in video_files:
            video_paths.append(video_path)
            labels.append(class_idx)
    
    return video_paths, labels, class_to_idx, idx_to_class
    style A fill:#bbdefb
    style C fill:#c8e6c9
    style F fill:#f3e5f5
```

**Example:**
```python
class_to_idx = {"CallingCellphone": 0, "Drinking": 1, "Eating": 2, ...}
idx_to_class = {0: "CallingCellphone", 1: "Drinking", 2: "Eating", ...}
```
**Function**: `extract_frames_with_proxies(video_path, max_frames=100)`

---
| Parameter | Type | Description |
|-----------|------|-------------|
| `video_path` | str | Path to video file |
| `max_frames` | int | Maximum frames to extract |

## 3. Data Transformations
**Returns**:
- `full_frames`: List of BGR frames (original resolution)
- `proxy_frames`: List of 32×32 grayscale arrays

### 3.1 The `get_transforms` Function
---

```python
def get_transforms(is_train=True):
    if is_train:
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])
    else:
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])
    return transform
#### 2.2 Fast GA Selector

```mermaid
flowchart TB
    subgraph Init["Initialization"]
        A[Set Parameters] --> B[Create Gene Space<br/>0 to N-1]
    end

    subgraph Fitness["Fitness Evaluation"]
        C[Get Selected<br/>Indices]
        C --> D[Sample Unselected<br/>stride=5]
        D --> E["Coverage Score<br/>∑ max(SSIM)"]
        C --> F["Redundancy Score<br/>Pairwise SSIM"]
        E --> G["Fitness = Coverage - α×Redundancy"]
        F --> G
    end

    subgraph Evolution["Evolution"]
        G --> H[Parent Selection]
        H --> I[Crossover]
        I --> J[Mutation<br/>20%]
        J --> K{15 Generations?}
        K -->|No| C
        K -->|Yes| L[Return Best<br/>Solution]
    end

    Init --> Fitness
    
    style Init fill:#e3f2fd
    style Fitness fill:#f3e5f5
    style Evolution fill:#e8f5e9
```

### 3.2 Transform Details
**Class**: `FastGASelector`

| Transform | What it does |
|-----------|--------------|
| `Resize((224, 224))` | Resizes image to 224×224 (ResNet input size) |
| `RandomHorizontalFlip(p=0.5)` | 50% chance to flip horizontally |
| `RandomAffine(translate=(0.1, 0.1))` | Random ±10% shift in X and Y |
| `ToTensor()` | Converts to tensor, scales 0-255 → 0.0-1.0 |
| `Normalize(mean, std)` | Normalizes using ImageNet statistics |
**GA Parameters**:

### 3.3 Normalization Formula
| Parameter | Value | Description |
|-----------|-------|-------------|
| `num_keyframes` | 5 | Frames to select per video |
| `population` | 20 | Solutions per generation |
| `generations` | 15 | Evolution iterations |
| `coverage_stride` | 5 | Sparse sampling interval |
| `redundancy_weight` | 0.5 | Balance factor (α) |

**Fitness Formula**:
```
normalized_pixel = (pixel - mean) / std
Fitness = Coverage - α × Redundancy
```

| Channel | Mean | Std |
|---------|------|-----|
| Red | 0.485 | 0.229 |
| Green | 0.456 | 0.224 |
| Blue | 0.406 | 0.225 |

These are ImageNet statistics - using them ensures input matches what ResNet expects.
Where:
- **Coverage**: How well selected frames represent unselected ones
- **Redundancy**: Pairwise similarity among selected frames (lower = better)

---

## 4. Visualization Functions
### Section 3: CNN Dataset & Training

### 4.1 The `visualize_batch` Function
#### 3.1 KeyframeDataset

```python
def visualize_batch(dataset, idx_to_class, num_images=8):
    indices = random.sample(range(len(dataset)), num_images)
    
    fig, axes = plt.subplots(2, 4, figsize=(15, 8))
    axes = axes.flatten()
```mermaid
flowchart LR
    A["Video Data<br/>(path, indices, label)"] --> B["Individual Samples<br/>(path, frame_idx, label)"]
    B --> C["Load Frame<br/>from Video"]
    C --> D["Apply<br/>Transforms"]
    D --> E["Return<br/>(tensor, label)"]
    
    for i, idx in enumerate(indices):
        image, label = dataset[idx]
        
        # Denormalize
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        image = image * std + mean
        image = torch.clamp(image, 0, 1)
        
        # Convert for display
        image_np = image.permute(1, 2, 0).numpy()
        
        axes[i].imshow(image_np)
        axes[i].set_title(f"{idx_to_class[label]}")
    style A fill:#e3f2fd
    style E fill:#c8e6c9
```

**Key Concepts:**
**Transforms Applied**:

1. **Denormalization**: Reverses normalization for display
   - `pixel = normalized * std + mean`
| Training | Validation |
|----------|------------|
| Resize(224×224) | Resize(224×224) |
| RandomHorizontalFlip(0.5) | ToTensor |
| RandomAffine(translate=0.1) | Normalize |
| ToTensor | |
| Normalize | |

2. **Permute**: Converts tensor format
   - PyTorch: `(3, 224, 224)` → Channels, Height, Width
   - Display: `(224, 224, 3)` → Height, Width, Channels
**Normalization**: ImageNet mean `[0.485, 0.456, 0.406]` and std `[0.229, 0.224, 0.225]`

---

## 5. ResNet Feature Extractor
#### 3.2 Model Architecture

### 5.1 The Class Definition

```python
class ResNetFeatureExtractor(nn.Module):
    def __init__(self, pretrained=True):
        super(ResNetFeatureExtractor, self).__init__()
        resnet = models.resnet50(pretrained=pretrained)
        # Remove the final FC layer
        self.features = nn.Sequential(*list(resnet.children())[:-1])
        
    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        return x
```
```mermaid
flowchart TB
    subgraph ResNetExtractor["ResNetExtractor"]
        A["Input Image<br/>(3, 224, 224)"] --> B["ResNet-50 Backbone<br/>(Pretrained)"]
        B --> C["Global Average Pool"]
        C --> D["Flatten<br/>(2048,)"]
    end

### 5.2 Architecture
    subgraph FineTuneModel["FineTuneModel"]
        D --> E["Linear Layer<br/>(2048 → 16)"]
        E --> F["Activity Logits"]
    end

```
Original ResNet-50:
Input (3, 224, 224)
    ↓
[Conv + Residual Blocks]
    ↓
Global Average Pooling → (2048, 1, 1)
    ↓
FC Layer (2048 → 1000)  ← REMOVED!
    ↓
1000 class scores

Feature Extractor:
Input (3, 224, 224)
    ↓
[Conv + Residual Blocks]
    ↓
Global Average Pooling → (2048, 1, 1)
    ↓
Flatten → (2048,)  ← OUTPUT
    style ResNetExtractor fill:#e8f5e9
    style FineTuneModel fill:#fff3e0
```

### 5.3 Why Remove FC Layer?
**Training Configuration**:

- We don't want ImageNet's 1000-class predictions
- We want the **2048-dimensional feature vectors** for SVM classification
| Parameter | Value |
|-----------|-------|
| Optimizer | SGD (momentum=0.9) |
| Learning Rate | 1e-4 |
| Loss | CrossEntropyLoss |
| Epochs | 6 |
| Batch Size | 32 |

---

## 6. Fine-Tuning the CNN
### Section 4: Feature Extraction

### 6.1 The `train_cnn_backbone` Function
```mermaid
flowchart LR
    subgraph PerVideo["Per Video Processing"]
        A["Video"] --> B["Load Keyframes<br/>(5 frames)"]
        B --> C["Extract Features<br/>per Frame"]
        C --> D["Stack Features<br/>(5, 2048)"]
        D --> E["Average Pooling<br/>(2048,)"]
    end

```python
def train_cnn_backbone(model, train_loader, test_loader, device, num_epochs=6):
    # Temporary model with classification layer
    class FineTuneModel(nn.Module):
        def __init__(self, feature_extractor, num_classes):
            super().__init__()
            self.feature_extractor = feature_extractor
            self.fc = nn.Linear(2048, num_classes)
        
        def forward(self, x):
            features = self.feature_extractor(x)
            return self.fc(features)
    
    finetune_model = FineTuneModel(model, num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(finetune_model.parameters(), lr=1e-4, momentum=0.9)
```

### 6.2 Training Loop
    subgraph AllVideos["All Videos"]
        E --> F["Video Features<br/>(N, 2048)"]
    end

```python
for epoch in range(num_epochs):
    # Training phase
    finetune_model.train()
    
    for inputs, labels in train_loader:
        optimizer.zero_grad()           # Clear gradients
        outputs = finetune_model(inputs) # Forward pass
        loss = criterion(outputs, labels) # Calculate loss
        loss.backward()                  # Backpropagation
        optimizer.step()                 # Update weights
    
    # Validation phase
    finetune_model.eval()
    with torch.no_grad():
        for inputs, labels in test_loader:
            outputs = finetune_model(inputs)
            # Calculate accuracy...
    style PerVideo fill:#e3f2fd
    style AllVideos fill:#c8e6c9
```

### 6.3 Key Concepts

| Concept | Purpose |
|---------|---------|
| `model.train()` | Enables dropout, uses batch statistics for BatchNorm |
| `model.eval()` | Disables dropout, uses running statistics |
| `torch.no_grad()` | Disables gradient computation (saves memory) |
| `optimizer.zero_grad()` | Clears previous gradients |
| `loss.backward()` | Computes gradients |
| `optimizer.step()` | Updates weights |
**Output**: 2048-dimensional feature vector per video

### 6.4 Return Value
---

```python
return finetune_model.feature_extractor, history
### Section 5: SVM Classification

```mermaid
flowchart TB
    A["Train Features<br/>(N_train, 2048)"] --> B["Linear SVM<br/>Training"]
    C["Test Features<br/>(N_test, 2048)"] --> D["Prediction"]
    B --> D
    D --> E["Evaluation Metrics"]
    E --> F["Accuracy"]
    E --> G["Precision"]
    E --> H["Recall"]
    E --> I["F1-Score"]
    
    style A fill:#c8e6c9
    style C fill:#c8e6c9
    style E fill:#fff3e0
```

Returns only the feature extractor (without FC layer) - the FC was only needed for training!
**Metrics Generated**:
- Accuracy, Precision, Recall, F1-Score
- Per-class Classification Report
- Confusion Matrix Heatmap

---

## 7. Feature Extraction
## Key Components

### 7.1 The `extract_features` Function
### Component Summary

```python
def extract_features(model, data_loader, device):
    model.eval()
    features_list = []
    labels_list = []
    
    with torch.no_grad():
        for inputs, labels in data_loader:
            inputs = inputs.to(device)
            features = model(inputs)
            features_list.append(features.cpu().numpy())
            labels_list.append(labels.numpy())
    
    features_array = np.vstack(features_list)
    labels_array = np.hstack(labels_list)
    
    return features_array, labels_array
```
```mermaid
graph TB
    subgraph Components["System Components"]
        A["extract_frames_with_proxies()"]
        B["FastGASelector"]
        C["KeyframeDataset"]
        D["ResNetExtractor"]
        E["FineTuneModel"]
        F["extract_video_features()"]
        G["Linear SVM"]
    end

### 7.2 Flow Diagram
    A -->|"Full + Proxy Frames"| B
    B -->|"Keyframe Indices"| C
    C -->|"Frame Tensors"| D
    D -->|"Features"| E
    E -->|"Trained Model"| F
    F -->|"Video Features"| G

    style Components fill:#fafafa
```
DataLoader (560 images, batch_size=50)

Batch 1: [50, 3, 224, 224] → ResNet → [50, 2048]
Batch 2: [50, 3, 224, 224] → ResNet → [50, 2048]
...
Batch 12: [10, 3, 224, 224] → ResNet → [10, 2048]

np.vstack() → features_array: (560, 2048)
np.hstack() → labels_array: (560,)
```
---

### 7.3 Key Operations
## Requirements

| Operation | Purpose |
|-----------|---------|
| `.cpu()` | Move tensor from GPU to CPU |
| `.numpy()` | Convert PyTorch tensor to NumPy array |
| `np.vstack()` | Stack arrays vertically (combine rows) |
| `np.hstack()` | Stack arrays horizontally (combine labels) |
```bash
pip install torch torchvision
pip install pygad scikit-image
pip install opencv-python pillow
pip install scikit-learn
pip install matplotlib seaborn tqdm
```

---

## 8. SVM Training

### 8.1 The `train_svm` Function
## Configuration

```python
def train_svm(train_features, train_labels, test_features, test_labels):
    svm_classifier = SVC(kernel='linear', random_state=SEED, verbose=True)
    svm_classifier.fit(train_features, train_labels)
    predictions = svm_classifier.predict(test_features)
    return svm_classifier, predictions
```

### 8.2 What is SVM?
# Configuration
DATA_ROOT = './MSRDailyActivity3D'  # Dataset path

**SVM (Support Vector Machine)** finds the best hyperplane to separate classes:
# GA Parameters
NUM_KEYFRAMES = 5        # Frames per video
GA_POPULATION = 20       # Solutions per generation
GA_GENERATIONS = 15      # Evolution iterations
PROXY_SIZE = 32          # Proxy resolution
COVERAGE_STRIDE = 5      # Sparse sampling

```
Class A (●)                Class B (■)
                    
    ●  ●                      ■  ■
  ●   ●  ●    ─────────────    ■   ■
    ●  ●      ← Hyperplane →      ■  ■
# Training Parameters
BATCH_SIZE = 32
NUM_EPOCHS = 6
LEARNING_RATE = 1e-4
```

### 8.3 Parameters
---

| Parameter | Value | Purpose |
|-----------|-------|---------|
| `kernel='linear'` | Linear | Straight separating hyperplane |
| `random_state=SEED` | 42 | Reproducibility |
| `verbose=True` | True | Show training progress |
## Results & Visualizations

### 8.4 Why Linear Kernel?
### Generated Visualizations

- Deep learning features are typically **linearly separable**
- Linear SVM is **faster** than non-linear kernels
- Works well for high-dimensional data (2048 dimensions)
| Visualization | Description |
|---------------|-------------|
| **Keyframe Comparison** | Random vs GA-selected frames |
| **Training Curves** | Loss and Accuracy per epoch |
| **t-SNE Plot** | Feature space visualization |
| **Confusion Matrix** | Per-class performance heatmap |

---

## Complete Pipeline Flow
## File Outputs

```
┌─────────────────────────────────────────────────────────────────┐
│                    PHASE 1: Data Loading                        │
├─────────────────────────────────────────────────────────────────┤
│  1. Scan dataset folder for video files                        │
│  2. Create class mappings (class_to_idx, idx_to_class)         │
│  3. Split into train (70%) and test (30%)                      │
│  4. Create VideoDataset and DataLoader                          │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│                    PHASE 2: Fine-Tuning                         │
├─────────────────────────────────────────────────────────────────┤
│  1. Load pretrained ResNet-50                                   │
│  2. Add temporary FC layer for classification                   │
│  3. Train for 6 epochs on HAR dataset                           │
│  4. Track loss and accuracy                                     │
│  5. Return fine-tuned feature extractor                         │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│                    PHASE 3: Feature Extraction                  │
├─────────────────────────────────────────────────────────────────┤
│  1. Pass all images through fine-tuned ResNet                   │
│  2. Extract 2048-D feature vectors                              │
│  3. Store as NumPy arrays for SVM                               │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│                    PHASE 4: SVM Classification                  │
├─────────────────────────────────────────────────────────────────┤
│  1. Train Linear SVM on extracted features                      │
│  2. Predict on test set                                         │
│  3. Calculate metrics (Accuracy, Precision, Recall, F1)         │
│  4. Generate confusion matrix                                   │
└─────────────────────────────────────────────────────────────────┘
```
| File | Type | Description |
|------|------|-------------|
| `resnet_ga_extractor.pth` | PyTorch | Fine-tuned ResNet-50 weights |
| `svm_classifier.pkl` | Pickle | Trained SVM model |
| `class_mappings.pkl` | Pickle | Class name ↔ index mappings |

---

## Summary Table
## Dataset Structure

| Phase | Input | Output |
|-------|-------|--------|
| Data Loading | Video files | DataLoaders |
| Fine-Tuning | Images (224×224) | Trained feature extractor |
| Feature Extraction | Images | 2048-D vectors |
| SVM Classification | Feature vectors | Activity predictions |
```
MSRDailyActivity3D/
├── Drinking/
│   ├── video1.avi
│   ├── video2.avi
│   └── ...
├── Eating/
│   └── ...
├── Reading/
│   └── ...
└── ... (16 activity classes)
```

---

## Key Takeaways

1. **Random Frame Selection**: Each epoch samples different frames, acting as temporal augmentation.

2. **Transfer Learning**: Using pretrained ImageNet weights gives a strong starting point.

3. **Fine-Tuning**: Adapts generic ImageNet features to recognize human activities.

4. **CNN + SVM**: This hybrid approach often outperforms end-to-end CNNs on small datasets.

5. **Linear SVM**: Works well because deep features are typically linearly separable.





This code snippet acts as the Configuration (or "Control Panel") for a Machine Learning project. Specifically, it looks like a setup for Video Summarization or Action Recognition using the MSRDailyActivity3D dataset. The goal seems to be using a Genetic Algorithm (GA) to intelligently pick the best "snapshots" (keyframes) from a video to speed up training.

Here is a step-by-step breakdown of what each parameter controls.

1. Data Setup
Python

DATA_ROOT = './MSRDailyActivity3D'
What it is: The folder path on your computer where the dataset lives.

The Context: The MSRDailyActivity3D dataset contains videos of daily activities (like drinking, eating, reading). The code needs to know where to find these video files to load them.

2. Genetic Algorithm (GA) Parameters
This section controls how the AI selects the best frames from the video. It uses "Evolutionary" logic to guess, check, and improve its selection.

NUM_KEYFRAMES = 5:

Goal: Instead of processing the whole video (which might be hundreds of frames), the code wants to summarize the video into just 5 essential images.

GA_POPULATION = 20:

The "Gene Pool": In every round of the algorithm, it creates 20 different guesses.

Example: Guess #1 might be frames {1, 10, 20, 30, 40}. Guess #2 might be {5, 15, 25, 35, 45}. It creates 20 of these sets to see which one is best.

GA_GENERATIONS = 15:

The "Evolution Loops": The algorithm will refine its guesses 15 times.

It takes the best guesses from the "Population," mixes them up (crossover/mutation), and tries again. After 15 rounds, it picks the final winner.

PROXY_SIZE = 32:

The "Speed Hack": Real video frames are large (e.g., 640x480 pixels). Processing them in a loop is slow.

This setting shrinks every frame down to a tiny 32x32 pixel thumbnail (grayscale) just for the selection process. This makes the Genetic Algorithm run lightning fast.

COVERAGE_STRIDE = 5:

The "Skip" Step: When checking if a keyframe is "good," the algorithm doesn't compare it against every single frame in the video. It only checks against every 5th frame to save time.

3. Training Parameters
Once the best 5 keyframes are found, these parameters control the actual Neural Network training.

BATCH_SIZE = 32: The model processes 32 videos at a time before updating its brain (weights).

NUM_EPOCHS = 6: The model will look through the entire dataset 6 times completely.

LEARNING_RATE = 1e-4: (0.0001) This controls how "fast" the model changes its mind. A low number means it learns carefully and slowly; a high number means it learns quickly but might miss the optimal solution.

4. Hardware Setup
Python

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
What it is: This checks if you have a NVIDIA GPU (cuda).

Why: Neural networks train 10x-50x faster on a GPU. If you don't have one, it falls back to the CPU (processor), which will be much slower.

Putting it together: A Concrete Example
Imagine you have a 10-second video of a person drinking water (300 frames total).

Preprocessing: The code loads the video from DATA_ROOT.

The Speed Hack: It creates a temporary version of the video where every frame is tiny (32x32 pixels, via PROXY_SIZE).

The Genetic Algorithm Starts:

It generates 20 random sets of 5 frame numbers (e.g., Set A: [10, 50, 90, 120, 200]).

It checks how well these frames "cover" the content of the video (skipping every 5 frames via COVERAGE_STRIDE to measure faster).

It repeats this process 15 times (GA_GENERATIONS), mixing the best sets together.
## Summary

The Result: It settles on the "perfect" 5 frames (NUM_KEYFRAMES) that best summarize the action of drinking water (e.g., picking up cup, bringing to lips, tilting, swallowing, putting down).
This pipeline achieves Human Activity Recognition through:

Training: It feeds those 5 high-quality frames into the neural network in groups of 32 videos (BATCH_SIZE) to learn what "Drinking Water" looks like.
1. **Smart Keyframe Selection** → GA optimizes for coverage and diversity
2. **Transfer Learning** → ResNet-50 pretrained on ImageNet
3. **Fine-tuning** → Adapted to HAR domain
4. **Video-level Classification** → Aggregated features enable robust predictions

Would you like me to explain how the "Genetic Algorithm" actually calculates which frames are better than others?
> **Note**: The proxy-based GA approach provides significant speedup (32×32 grayscale vs full resolution) while maintaining selection quality through SSIM similarity metrics.
