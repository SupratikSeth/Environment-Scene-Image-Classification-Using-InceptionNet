
# Scene Classification using Transfer Learning (InceptionV3)

This project implements a deep learning-based image classification system to categorize natural and urban scenes into six distinct classes:
🏢 Buildings, 🛣️ Street, 🌊 Sea, ⛰️ Mountain, 🧊 Glacier, and 🌳 Forest.

Using Transfer Learning with the InceptionV3 architecture pretrained on ImageNet, the model was fine-tuned to adapt to this dataset. The final model achieved an impressive 91.46% accuracy on the test set.

## Dataset

The dataset used is the [Intel Image Classification dataset](https://www.kaggle.com/datasets/puneet6060/intel-image-classification), which contains ~25,000 images across 6 classes.

All images were resized to 160 × 160 × 3 before training.
## Workflow

### 1. Data Loading & Preprocessing
- Images loaded using `image_dataset_from_directory`
- Shuffled and batched (batch_size=32)
- Resized to (160, 160)
- Applied Data Augmentation:
    - Random horizontal flips
    - Random rotations (20%)

### 2. Base Model: InceptionV3
- Loaded pretrained InceptionV3 from Keras applications with the imagenet weight.
- Used with `include_top=False` (removed the fully connected layers).
- Extracted feature representations while keeping convolutional layers intact.

### 3. Custom Classification Head
- Global Average Pooling layer
- Dropout (0.2) for regularization
- Dense layer with 6 output units (one per class) for the multiclass classification

### 4. Training Strategy
- Phase 1: Feature Extraction
    - Base model frozen (weights not updated).
    - Only custom layers trained (last classification layer).
    - Optimizer: Adam (learning rate = 0.001)
    - Loss: Sparse Categorical Crossentropy (from logits) in order to get a more numerically stable result.
    - Epochs: 5
- Phase 2: Fine-Tuning
    - Unfroze top layers from index 241 onwards in InceptionV3.
    - Trained with a smaller learning rate (0.0001) to avoid destroying pretrained weights.
    - Additional 5 epochs for fine-tuning.
## Results
- Test Accuracy: 91.46%
- Model shows strong generalization on unseen test images.
- Predictions were also validated on custom images (`seg_pred`).
## Tech Stack

- Programming Language: Python
- Deep Learning Framework: TensorFlow / Keras
- Pretrained Model: InceptionV3 (ImageNet)
- Visualization: Matplotlib