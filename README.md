# Voice Pitch Accuracy Detector

## Project Overview

A Python-based machine learning project that analyses vocal audio and determines whether a sung note matches a predefined reference pitch of C3 (130.81 Hz).

The system accepts WAV audio files or live microphone recordings, extracts relevant acoustic features and uses a neural network to classify pitch accuracy into three categories: In Tune, Slightly Off and Off Tune.

## Objectives

- Develop an automated vocal pitch accuracy detection system.
- Analyse deviations from a predefined reference pitch.
- Extract relevant spectral and time-domain audio features.
- Apply machine learning for three-class pitch classification.
- Explore pitch analysis through recorded and live audio inputs.

## Pitch Classification

The system classifies audio samples into three categories:

| Class | Description | Reference frequencies |
|---|---|---|
| In Tune | Matches the target pitch | C3 – 130.81 Hz |
| Slightly Off | Neighbouring notes | B2 – 123.47 Hz, D3 – 146.83 Hz |
| Off Tune | Frequencies further away from the target | Other frequencies |

## System Workflow

Audio Input → Preprocessing → Feature Extraction → Normalisation → Neural Network Classification → Result

## Methodology

**1. Audio Input and Preprocessing**
- Accepts WAV files and live microphone recordings.
- Converts audio to mono and a fixed sampling rate.
- Performs amplitude normalisation.

**2. Feature Extraction**

Extracts the following acoustic features:
- Mel-Frequency Cepstral Coefficients (MFCC)
- Spectral Centroid
- Zero Crossing Rate (ZCR)
- Root Mean Square (RMS) Energy
- Chroma Features

**3. Machine Learning Model**
- Uses a fully connected neural network.
- Implements a three-class softmax output layer.
- Uses cross-entropy loss and the Adam optimiser.
- Applies an 80:20 training and testing split.

**4. Model Evaluation**

Evaluates classification performance using:
- Accuracy
- Confusion Matrix
- ROC-AUC
- Precision and Recall

## Dataset

The project uses synthetically generated audio samples with controlled frequencies.

The dataset is organised into three categories:

- `in_tune`
- `slightly_off`
- `off_tune`

Extracted acoustic features are stored in `features.csv` for model training and evaluation.

## Project Structure

| File | Description |
|---|---|
| `train_model.py` | Trains the pitch classification model |
| `test_model.py` | Tests the trained model |
| `app.py` | Provides the application interface |
| `features.csv` | Stores extracted audio features |
| `pitch_classifier_v2.pkl` | Saved trained model |
| `label_encoder_v2.pkl` | Saved label encoder |

## Technologies Used

- Python
- NumPy
- Pandas
- Scikit-learn
- Librosa
- Machine Learning
- Digital Signal Processing
- Audio Signal Processing

## Getting Started

Clone the repository:

```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>
```

Install the required dependencies:

```bash
pip install numpy pandas scikit-learn librosa
```

Run the application:

```bash
python app.py
```

To retrain and test the model:

```bash
python train_model.py
python test_model.py
```

## Results

The model demonstrated near-perfect class separation on the held-out synthetic test dataset, with an AUC of approximately 1.0.

However, its performance on real human vocal recordings has not yet been established.

## Limitations

- Currently supports only C3 (130.81 Hz) as the reference pitch.
- Uses a relatively small, synthetically generated dataset.
- Real-world performance across different singers and vocal characteristics is not established.
- Background noise, vocal timbre and recording conditions may affect classification accuracy.
- The current classification approach is designed for individual reference-note assessment rather than complete melody evaluation.

## Future Scope

- Extend support to multiple reference pitches.
- Expand the dataset using real human singing recordings.
- Explore learning directly from raw audio waveforms.
- Improve robustness under different recording conditions.
- Develop continuous real-time pitch analysis and feedback.
- Explore mobile application development.

## Team

- C Cynthia Jane
- Preethika Munaganti
- Jeslyn Sara Manu
- Tejaskumar SH
