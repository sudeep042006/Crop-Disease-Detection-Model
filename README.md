# Crop Disease Detection Model

An image-based crop disease detection and classification project built with Python, PyTorch, and YOLO11 nano. The model identifies disease regions in crop images and returns the detected class and confidence score.

The project was trained on **13,000+ labeled images covering 24 crop varieties**, with a reported accuracy of approximately **85%**. The included 10-epoch training run reached **85.27% mAP@50** on its validation split.

## Features

- Detects crop disease regions with bounding boxes
- Classifies 24 crop disease classes
- Uses the lightweight YOLO11 nano model
- Includes a trained `best.pt` weight file
- Provides a Google Colab notebook for training and inference
- Includes training plots, metrics, validation examples, and a test image

## Repository Structure

```text
Colab Notebooks/
  crop disease training.ipynb
Testing Images/
  images.jpg
runs/colab_crop_disease_10e/
  weights/
    best.pt
    last.pt
  results.csv
  results.png
  confusion_matrix.png
  val_batch0_pred.jpg
  ...
```

## Model and Training

- **Framework:** PyTorch / Ultralytics YOLO
- **Model:** YOLO11 nano (`yolo11n.pt`)
- **Task:** Object detection and disease classification
- **Image size:** 640 px
- **Epochs:** 10
- **Batch size:** 16
- **GPU:** NVIDIA Tesla T4 in Google Colab
- **Classes:** 24
- **Dataset:** 13,000+ labeled images

The training configuration is stored in `runs/colab_crop_disease_10e/args.yaml`, and the complete epoch metrics are available in `results.csv`.

### Final Epoch Metrics

| Metric | Value |
|---|---:|
| Precision | 86.34% |
| Recall | 77.99% |
| mAP@50 | 85.27% |
| mAP@50-95 | 66.01% |

## Quick Start

### 1. Install dependencies

```bash
pip install ultralytics torch
```

### 2. Run inference

```python
from ultralytics import YOLO

model = YOLO("runs/colab_crop_disease_10e/weights/best.pt")
image_path = "Testing Images/images.jpg"

results = model.predict(source=image_path, conf=0.25)
result = results[0]

for box in result.boxes:
    class_name = result.names[int(box.cls[0])]
    confidence = float(box.conf[0]) * 100
    print(f"{class_name}: {confidence:.1f}%")

annotated = result.plot()
```

To save the annotated image:

```python
result.save(filename="detected_crop_disease.jpg")
```

## Training with Google Colab

Open `Colab Notebooks/crop disease training.ipynb` in Google Colab and enable a GPU runtime:

1. Select **Runtime > Change runtime type > T4 GPU**.
2. Place your YOLO-formatted crop dataset in Google Drive.
3. Provide a `data.yaml` file defining the dataset paths and class names.
4. Update the notebook paths for your Drive location.
5. Run the notebook to train and export the model.

The notebook uses Ultralytics with the following core configuration:

```python
model = YOLO("yolo11n.pt")

results = model.train(
    data="/path/to/crop_dataset/data.yaml",
    epochs=10,
    imgsz=640,
    batch=16,
    device=0,
    project="/path/to/runs",
    name="colab_crop_disease_10e",
)
```

The trained weights are saved under `runs/colab_crop_disease_10e/weights/`.

## Example

The repository includes a test image and validation predictions:

| Test image | Validation prediction |
|---|---|
| ![Test crop image](Testing%20Images/images.jpg) | ![Validation prediction](runs/colab_crop_disease_10e/val_batch0_pred.jpg) |

On the included test image, the notebook detected `tomato_blossom_end_rot` twice with confidence scores of approximately **87.1%** and **85.6%**.

## Dataset Format

The dataset should follow the Ultralytics YOLO structure:

```text
crop_dataset/
  data.yaml
  images/
    train/
    val/
  labels/
    train/
    val/
```

Example `data.yaml`:

```yaml
path: /absolute/path/to/crop_dataset
train: images/train
val: images/val

names:
  0: class_name_1
  1: class_name_2
  # Continue through all 24 classes
```

The original dataset ZIP and `data.yaml` are not included in the repository.

## Evaluation Artifacts

- [Training and validation curves](runs/colab_crop_disease_10e/results.png)
- [Precision-recall curve](runs/colab_crop_disease_10e/BoxPR_curve.png)
- [Confusion matrix](runs/colab_crop_disease_10e/confusion_matrix.png)
- [Epoch metrics](runs/colab_crop_disease_10e/results.csv)

## Requirements

- Python 3.10 or newer
- PyTorch
- Ultralytics
- CUDA-capable GPU recommended
- Google Colab supported

## Notes

- The 85% accuracy figure should be interpreted as project-level performance; the reproducible validation metric in this repository is `mAP@50 = 85.27%`.
- Detection quality depends on image quality, lighting, crop type, disease stage, and training data diversity.
- Inference is intended as a decision-support tool and should be validated by an agronomist or plant-health expert before action.
