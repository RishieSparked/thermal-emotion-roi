# Thermal emotion recognition from facial regions

Recognises seven emotions from thermal face images and turns them into a fatigue estimate, by measuring five regions of the face. Built during a research internship at the Department of Electrical Engineering, NIT Rourkela (May to July 2026), supervised by Prof. Anwesha Sengupta.

Emotions: neutral, happy, sad, angry, fear, disgust, surprise.

## How it works

1. **Read the picture.** False-colour thermal images are turned back into a cool-to-hot scale (`core/thermal.py`). Plain greyscale would make green look hotter than red.
2. **Find the face.** In thermal images it is the warm shape on a black background. In ordinary photos, YOLOv8 finds it and MediaPipe Face Mesh aligns it by the eyes.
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
python pipeline.py webcam-debug        # also shows each stage
```

Results are saved in `outputs/`. No trained models are included. Until you train one, the app warns you and scores every emotion the same.

For ordinary photos and webcams, to detect faces instead of whole people, put YOLOv8 face weights in this folder as `yolov8n-face.pt`. They are used automatically.

## Train

On Windows, put the images in `my_dataset/thermal` and double-click `TRAIN.bat`. Anywhere else, run `python train_all.py`. Either one sorts the images, trains every model and writes the scores to `outputs/RESULTS.md`.

To run the steps yourself:

1. Sort a flat folder of images into one folder per emotion. The emotion is read from the file name, and `anger` and `sadness` are understood as `angry` and `sad`.

   ```
   python organize_dataset.py my_dataset/thermal my_dataset/thermal_sorted
   ```

2. Train and score the models.

   ```
   python models/classical_ml.py --train my_dataset/thermal_sorted
   python models/cnn_models.py --train my_dataset/thermal_sorted --arch ResNet18
   ```

The first run finds and aligns every face, and keeps them in `.cache/`. Later runs reuse them.

Each run prints how many people there are per emotion, and saves a confusion matrix and a `_scores.json` in `outputs/`.

## How the models are scored

The images are video frames, so frames of one clip are almost identical. Every split here is **by person**: nobody appears in both training and test sets.

- **SVM and Random Forest:** five rounds, each tested on people left out of training. The saved model is then trained on everyone.
- **CNNs:** separate people for training, validation and testing. The test people are used once, after training.

The person is read from the file name (`core/dataset.py`). Check the printed count of people if your files are named differently.

## Results

Scores with the split by person will be added after retraining.

An earlier version split the frames at random and reached 85.1% with the SVM and 76.3% with the Random Forest, on 456 test images. Those figures are too high for new people, because frames of the same clip were in both sets. Its charts are in `docs/earlier_random_split`.

## Limitations

- **Use the same kind of image you trained on.** Models trained on thermal images do not work on an ordinary webcam.
- Many of the thermal images are clipped to white in the warmest areas, so the detail there is lost. Values are relative within a picture, not degrees.
- The fatigue weights are set by hand and have not been validated. This is not a medical device.
- The dataset is small, so scores can change a lot with a few people more or less.

## Data

The dataset is not included, because it contains images of people's faces.

## Files

| File | Purpose |
|---|---|
| `pipeline.py` | Full pipeline for images, video and webcam |
| `config.py` | Labels, regions and settings |
| `TRAIN.bat`, `train_all.py` | Do all the training in one go |
| `organize_dataset.py` | Sorts images into emotion folders |
| `core/dataset.py` | Labels, people and splits |
| `core/thermal.py` | Reads false-colour thermal images and finds the face |
| `core/preprocess.py` | Image steps shared by training and live prediction |
| `core/`, `models/`, `analysis/` | The stages above |
| `legacy/` | Earlier standalone scripts, kept for reference |
| `tests/` | Run with `python -m pytest tests` |
