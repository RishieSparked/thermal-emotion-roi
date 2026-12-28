# Thermal emotion recognition from facial regions

Recognises seven emotions from thermal face images and turns them into a fatigue estimate, by measuring five regions of the face. Built during a research internship at the Department of Electrical Engineering, NIT Rourkela (May to July 2026), supervised by Prof. Anwesha Sengupta.

Emotions: neutral, happy, sad, angry, fear, disgust, surprise.

## How it works

1. **Find the face** with YOLOv8 (`core/face_detection.py`)
2. **Align it** to 256 × 256 using MediaPipe Face Mesh landmarks (`core/face_alignment.py`)
3. **Cut out five regions**: forehead, nasal tip, left cheek, right cheek and the area around the eyes (`core/roi_extraction.py`)
4. **Describe each region** with LBP and HOG features (`core/feature_extraction.py`)
5. **Classify the emotion** with an SVM, a Random Forest or a CNN: ResNet18, ResNet50 or EfficientNet-B0 (`models/`)
6. **Score fatigue** over time as cognitive, physical and alertness scores (`analysis/fatigue.py`)

## Install

Use Python 3.11.

```
python -m venv venv
venv\Scripts\activate          # Windows
source venv/bin/activate       # macOS and Linux
pip install -r requirements.txt
```

MediaPipe is kept below 0.10.30 because later versions removed the Face Mesh interface this code uses. The first run downloads the YOLOv8 and ImageNet weights.

## Run

```
python pipeline.py image photo.jpg
python pipeline.py video clip.mp4
python pipeline.py webcam
python pipeline_2.py webcam-debug      # also shows each stage
```

Results are saved in `outputs/`. No trained models are included, so predictions mean nothing until you train one.

## Train

Put images in one folder per emotion, named as in the list above:

```
my_dataset/thermal_sorted/
  neutral/  happy/  sad/  angry/  fear/  disgust/  surprise/
```

`organize_dataset.py` sorts a flat folder of images into this layout by file name.

```
python models/classical_ml.py --train my_dataset/thermal_sorted --method both
python models/cnn_models.py --train my_dataset/thermal_sorted --arch ResNet18
```

## Results

From the charts in `docs/results`:

| Model | Test images | Accuracy | Macro F1 |
|---|---|---|---|
| SVM on LBP and HOG features | 456 | 85.1% | 86.7% |
| Random Forest on the same features | 456 | 76.3% | 79.4% |

![SVM confusion matrix](docs/results/svm_confusion_matrix.png)

ResNet18 passed 98% validation accuracy within a few epochs. See the first limitation before relying on that figure.

![ResNet18 training](docs/results/ResNet18_training.png)

## Known limitations

- **The scores are likely too high for new people.** Images are video frames, and they are split at random, so frames from the same clip of the same person can be in both training and test sets. A split by person is needed to measure how well this works on someone new.
- **"Angry" has very little data:** four test images.
- **CNN labels need care.** `cnn_models.py` numbers the classes alphabetically when training, while `config.py` lists them in another order.
- The fatigue weights are set by hand and have not been validated. This is not a medical device.

## Data

The dataset is not included, because it contains images of people's faces.

## Files

| File | Purpose |
|---|---|
| `pipeline.py`, `pipeline_2.py` | Full pipeline for images, video and webcam |
| `fused_thermal_pipeline.py` | Earlier single-file version with its own training |
| `pipeline_fused_webcam.py` | Webcam view of the regions only |
| `config.py` | Labels, regions and settings |
| `core/`, `models/`, `analysis/` | The stages above |
