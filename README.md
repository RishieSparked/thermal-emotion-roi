# Human Monitoring System

**Emotion recognition and fatigue analysis from thermal imaging, computer vision and machine learning.**

[![Tests](https://github.com/RishieSparked/thermal-emotion-roi/actions/workflows/tests.yml/badge.svg)](https://github.com/RishieSparked/thermal-emotion-roi/actions/workflows/tests.yml)
![Python 3.11](https://img.shields.io/badge/python-3.11-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white)
[![Licence: MIT](https://img.shields.io/badge/licence-MIT-green)](LICENSE)

[Results](#results) · [Install](#install) · [Run](#run) · [Train](#train) · [Limitations](#limitations) · [Portfolio](https://rishiesparked.github.io)

An end-to-end system that finds a face, measures six regions of it, recognises the emotion and scores fatigue. It works on thermal pictures, ordinary pictures, or both together. Started during a research internship at the Department of Electrical Engineering, NIT Rourkela (May to July 2026), supervised by Prof. Anwesha Sengupta.

- **75.7% accuracy** at telling positive, negative and neutral expressions apart, on people the model has never seen (always giving the most common answer: 60.2%). It compares each clip with other clips of the same person. Telling all seven emotions apart is harder: see [Results](#results)
- **12-stage pipeline** with YOLOv8, MediaPipe Face Mesh, thermal region extraction, LBP and HOG features, SVM and Random Forest
- **Privacy mode** that saves numbers only, never a picture of a face
- **Thermal input**, which needs no light and no ordinary photo
- **Tested on people the model has never seen**, with every score and its uncertainty reported below

Emotions: neutral, happy, sad, angry, fear, disgust, surprise. Built with Python, OpenCV, scikit-learn, NumPy and PyTorch.

## How it works

```mermaid
flowchart LR
    V[Visible image] --> D[Find the face<br/>YOLOv8]
    T[Thermal image] --> W[Find the warm<br/>face outline]
    D --> A[468 landmarks<br/>and alignment]
    A --> R[Six face regions]
    W --> R
    R --> F[Heat, LBP<br/>and HOG features]
    F --> C[SVM, Random Forest<br/>and CNN]
    A --> N[Emotion network]
    C --> E[Emotion]
    N --> E
    E --> S[Fatigue scores]
    F --> S
    A --> G[Eyes, mouth<br/>and head pose]
    G --> Z[Drowsiness watch]
```

### The 12 stages

| | Stage | Where |
|---|---|---|
| 1 | Read the picture, and turn false-colour thermal images back into a cool-to-hot scale | `core/thermal.py` |
| 2 | Find the face: YOLOv8 in ordinary photos, the warm outline in thermal images | `core/face_detection.py` |
| 3 | Find 468 face points with MediaPipe Face Mesh (ordinary photos) | `core/face_alignment.py` |
| 4 | Align the face by the eyes (ordinary photos) | `core/face_alignment.py` |
| 5 | Bring every face to the same detail, then enhance it | `core/preprocess.py` |
| 6 | Cut out six regions: forehead, nasal tip, both cheeks, around the eyes, mouth and chin | `core/roi_extraction.py` |
| 7 | Measure the heat in each region, and compare the regions | `core/roi_extraction.py` |
| 8 | Describe the texture with LBP | `core/feature_extraction.py` |
| 9 | Describe the shape with HOG | `core/feature_extraction.py` |
| 10 | Recognise the emotion with an SVM, a Random Forest and a CNN | `models/` |
| 11 | Score cognitive fatigue, physical fatigue and alertness, and watch for closed eyes, yawns and a dropping head | `analysis/` |
| 12 | Follow the session over time and write the report | `analysis/fatigue.py` |

## Real time

`python pipeline.py webcam` finds every face in view and shows the emotion and fatigue readings on it as they change. It finds faces, but it does not recognise who somebody is.

## Privacy

Add `--private` to any command:

```bash
python pipeline.py image thermal.png --private
python pipeline.py webcam --private
```

Emotions, fatigue scores and the session chart are saved. No picture or video of a face is written to disk, and a test checks this. With a thermal camera, no ordinary photo of the person is needed at any point. Training is different: it reads the pictures you give it and keeps aligned faces in `.cache/`, which you can delete afterwards.

### Visible and thermal together

When both cameras caught the same moment, `models/fusion.py` joins them:

1. Every region is described in each picture, which gives twelve descriptions per moment.
2. A soft-attention layer learns how much each description should count, and adds them up with those weights.
3. The result is averaged with an SVM and a Random Forest.

The pictures are matched by region, not pixel by pixel. That would need a calibration of the two cameras, and most of the visible images are already cropped to the face.

### A network that already knows emotions

`models/emotion_net.py` describes each face with a network trained on a large set of emotion photos ([EmotiEffLib](https://github.com/sb-ai-lab/EmotiEffLib), trained on AffectNet), then learns this dataset's emotions from that. This gives the best results here. Download `enet_b0_8_best_vgaf.onnx` from [its model folder](https://github.com/sb-ai-lab/EmotiEffLib/tree/main/models/affectnet_emotions/onnx), then run:

```bash
python models/emotion_net.py --weights enet_b0_8_best_vgaf.onnx --visible my_dataset/visible --thermal my_dataset/thermal_sorted
```

`TRAIN.bat` and `train_all.py` do this by themselves if the file is in this folder or the one above it. Once trained, the app uses it for ordinary photos, video and the webcam. It then judges one picture at a time. Thermal images still go to the SVM, Random Forest and CNN.

## Install

Use Python 3.11.

```bash
python -m venv venv
venv\Scripts\activate          # Windows
source venv/bin/activate       # macOS and Linux
pip install -r requirements.txt
```

MediaPipe is kept below 0.10.30 because later versions removed the Face Mesh interface this code uses. The first run downloads the YOLOv8 and ImageNet weights.

## Run

```bash
python pipeline.py image photo.jpg
python pipeline.py video clip.mp4
python pipeline.py webcam
python pipeline.py webcam-debug        # also shows each stage
python pipeline.py pair visible.jpg thermal.jpg
python pipeline.py image photo.jpg --private   # saves numbers only
```

Results are saved in `outputs/`. No trained models are included. Until you train one, the app warns you and scores every emotion the same.

For ordinary photos and webcams, to detect faces instead of whole people, put YOLOv8 face weights in this folder as `yolov8n-face.pt`. They are used automatically.

## Train

On Windows, put the thermal images in `my_dataset/thermal`, the visible ones in `my_dataset/visible`, and double-click `TRAIN.bat`. Anywhere else, run `python train_all.py`. Either one sorts the images, trains every model and writes the scores to `outputs/RESULTS.md`.

To run the steps yourself:

1. Sort a flat folder of images into one folder per emotion. The emotion is read from the file name, and `anger` and `sadness` are understood as `angry` and `sad`.

   ```bash
   python organize_dataset.py my_dataset/thermal my_dataset/thermal_sorted
   ```

2. Train and score the models.

   ```bash
   python models/classical_ml.py --train my_dataset/thermal_sorted
   python models/cnn_models.py --train my_dataset/thermal_sorted --arch ResNet18
   python models/fusion.py --visible my_dataset/visible --thermal my_dataset/thermal_sorted
   ```

A visible and a thermal image belong together when their names match after the first field, as in `VI_IR_happy_roba1_1019.jpg` and `IR_IR_happy_roba1_1019.jpg`.

The first run finds and aligns every face, and keeps them in `.cache/`. Later runs reuse them.

Each run prints how many people there are per emotion, and saves a confusion matrix and a `_scores.json` in `outputs/`.

## How the models are scored

The images are video frames, so frames of one clip are almost identical. Every split here is **by person**: nobody appears in both training and test sets.

- **SVM and Random Forest:** five rounds, each tested on people left out of training. The saved model is then trained on everyone.
- **Fusion:** five rounds like the SVM. Visible only, thermal only, fusion, and fusion with attention are all tested on the same people. Emotions with fewer than five people are left out.
- **CNNs:** separate people for training, validation and testing. The test people are used once, after training.

The person is read from the file name (`core/dataset.py`). For a dataset with other names, put a `people.csv` next to the emotion folders, with the columns `file` (such as `happy/001.png`) and `person`. Then run `python train_all.py --data that_folder`. Emotions the dataset does not have are skipped.

## Results

### Positive, negative or neutral

The emotion network, trained on three broad feelings. Happy is positive; sad, angry, fear and disgust are negative. Surprise is left out, because it can be good or bad. 108 clips, visible and thermal together, people left out of training, average over ten groupings.

| Version | Whole clips | 95% range | Balanced |
|---|---|---|---|
| No comparison | 63.9% | 53% to 73% | 57.4% |
| **Person's average** | **75.7%** | 69% to 82% | 63.9% |
| Always answering "negative" | 60.2% | | 33.3% |

"Person's average" compares each clip with the average of all of that person's clips. It uses no labels, but the system must first see several clips of the person showing different emotions. For a stranger, use the "no comparison" scores.

Most clips are negative, so always answering "negative" already scores 60.2%. "Balanced" counts each of the three equally.

### All seven emotions

The same network, tested on **all seven emotions**: 121 clips, 2,417 matched frames, 24 people. Every score is on people left out of training, averaged over ten ways of grouping them.

| Version | Whole clips | 95% range | Macro F1 | Single frames |
|---|---|---|---|---|
| Visible, no comparison | 37.5% | 29% to 46% | 31.7% | 33.5% |
| Thermal, no comparison | 25.5% | 19% to 32% | 25.8% | 23.5% |
| Visible + thermal, no comparison | 37.3% | 29% to 45% | 32.3% | 34.0% |
| Visible, person's average | 49.6% | 41% to 58% | 45.0% | 40.7% |
| Thermal, person's average | 31.1% | 24% to 39% | 32.1% | 27.4% |
| **Visible + thermal, person's average** | **48.8%** | 41% to 56% | 46.5% | 41.4% |
| Always guessing the most common emotion | 19.0% | | | |

**It gets about half of the clips right, out of seven emotions, for people it has never seen.** That is about two and a half times as good as guessing, and not yet good enough for real use. Happy is recognised best and surprise worst. Without angry, on the other six emotions, the average is 52.3%.

The score does not come from quirks of the visible photos. Image size, brightness, colour and the edge of the picture score between 11% and 25%, and shuffling the emotions within each person gives 14.8%. Thermal adds nothing clear to the visible picture here.

### When the model is sure

On seven emotions, the model is right on 62.6% of the half of the clips it is most sure about, and on 75.7% of the surest 30%. The right emotion is among its first two answers for 69.6% of clips. These are for the visible and thermal version with the person's average.

### LBP and HOG versions

These use a smaller set: 215 matched pairs, two moments from each of 106 clips, 24 people, six emotions. That set had angry thermal pictures of only one person, so angry was left out.

| Version | Accuracy | 95% range | Macro F1 |
|---|---|---|---|
| Visible only | 23.3% | 17% to 29% | 17.5% |
| Thermal only | 20.9% | 16% to 26% | 18.7% |
| Fusion, no attention | 26.0% | 20% to 33% | 18.9% |
| Fusion + attention, 5 regions | 21.9% | 16% to 28% | 21.9% |
| Fusion + attention, 6 regions | 19.5% | 15% to 24% | 19.6% |
| Fusion + attention + SVM + Random Forest | 29.3% | 23% to 36% | 26.6% |
| Emotion network, single pictures | 38.1% | 31% to 46% | 35.1% |
| Emotion network, person's average | 47.4% | 39% to 56% | 45.5% |
| Always guessing the most common emotion | 21.4% | | |

The numbers are saved in [fusion_scores.json](docs/results/fusion_scores.json) and [emotion_net_small_set_scores.json](docs/results/emotion_net_small_set_scores.json).

Among the versions built from LBP and HOG, the full ensemble is only a little above guessing. Compared person by person it beats thermal only by 8.4 points (95% range 2.3 to 15.1). It is the best of several versions, so the real gain may be smaller. Attention alone does not help.

Why earlier scores looked much better:

- **Same people on both sides.** With frames split at random, the fusion SVM reaches 60.9% instead of 26.0%. The same features tell the 24 people apart with 95% accuracy, so such a test mostly measures who is in the picture.
- **The best model shows the same effect.** On seven emotions, the emotion network gets 41.4% of single frames right for new people. With frames of the same clips mixed into training and testing it gets 95.7%, and tested on its own training data 97.9%. These two numbers only show that it remembers the pictures. They are not its accuracy.
- **The image size gives the emotion away.** The width and height of the thermal files alone predict the emotion with 58.6% accuracy. Every face is now brought to the same sharpness first.
- **Some visible pictures are empty**, mostly those labelled fear. They are left out.

### Deep training

`experiments/fine_tune.py` trains the deepest layers of the emotion network on this dataset. It did not give a reliable gain. Scores with the person's average, visible and thermal together, for two ways of grouping the people:

| Version | Small set, single pictures | Full set, whole clips |
|---|---|---|
| Emotion network as it is | 47.4%, 43.7% | 54.5%, 48.8% |
| Deep-trained | 43.3%, 44.7% | 41.3%, 45.5% |
| Average of both | 52.6%, 48.8% | 52.1%, 50.4% |

On the small set, averaging both seemed to add 5 points. On the full set the gain disappeared, so the simpler network is used. A ResNet18 trained from scratch on the visible pictures of the small set reaches 26.5%. With 24 people there is too little to learn faces from zero.

### More people from normal videos

110 more people were added to the training from two open sets, [CREMA-D](https://github.com/CheyneyComputerScience/CREMA-D) (91 actors) and [RAVDESS](https://zenodo.org/records/1188976) (19 of 24 actors): 1,729 clips. It did not help. On the same test clips the score went from 48.8% to 46.5%, so they are not used. These are actors speaking to a camera, while this dataset shows quiet reactions. People recorded in a similar way would be a better test.

Also tried, without a clear gain: features from a network trained on general photos (EfficientNet-Lite0), and comparing the LBP and HOG features with each person's own neutral picture.

For comparison, on posed thermal expressions from another dataset, [Kopaczka et al. (2019)](https://doi.org/10.1109/TIM.2018.2884364) report 46.7% for eight emotions on people left out of training. Human raters reached 42.0%.

The charts are in `docs/results`. `train_all.py` scores all frames, adds EfficientNet-B0 features, and writes `outputs/RESULTS.md`.

An earlier version split the frames at random and reached 85.1% with the SVM and 76.3% with the Random Forest, on 456 test images. Those figures are too high for new people, because frames of the same clip were in both sets. Its charts are in `docs/earlier_random_split`.

## Where it could be used

Driver monitoring, industrial safety, healthcare, mental health, human-computer interaction and remote patient monitoring. These are the areas the project explores, not uses it has been approved or tested for. The accuracy above is too low for decisions about people.

## Limitations

- **Use the same kind of image you trained on.** Models trained on thermal images do not work on an ordinary webcam.
- Many of the thermal images are clipped to white in the warmest areas, so the detail there is lost. Values are relative within a picture, not degrees.
- Glasses and hair block heat, so regions behind them are less accurate in thermal images.
- The fatigue and drowsiness weights are set by hand and have not been validated. This is not a medical device.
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
| `core/pairs.py` | Matches visible and thermal images |
| `models/fusion.py` | Attention, fusion and their scores |
| `models/emotion_net.py` | Network trained on emotion photos, and its scores |
| `analysis/drowsiness.py` | Eyes, yawns and head position |
| `core/dataset.py` | Labels, people and splits |
| `core/thermal.py` | Reads false-colour thermal images and finds the face |
| `core/preprocess.py` | Image steps shared by training and live prediction |
| `core/`, `models/`, `analysis/` | The stages above |
| `experiments/` | Deep training of the emotion network |
| `legacy/` | Earlier standalone scripts, kept for reference |
| `tests/` | Run with `python -m pytest tests` |

## Author

**Rishit Dutta**, B.Tech student in Computer Science and Engineering, KIIT, Bhubaneswar, India

[Portfolio](https://rishiesparked.github.io) · [LinkedIn](https://www.linkedin.com/in/rishit-dutta-3127a5355) · [Email](mailto:rishitdutta.official@gmail.com)
