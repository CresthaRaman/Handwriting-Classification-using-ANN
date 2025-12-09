# Handwriting Classification using a Simple ANN (MNIST)

This repository contains a Jupyter Notebook (Prediction.ipynb) that builds, trains, and evaluates a simple Artificial Neural Network (ANN) to classify handwritten digits from the MNIST dataset.

## Contents

- `Prediction.ipynb` — The notebook that:
  - Loads the MNIST dataset
  - Preprocesses the images (normalization)
  - Builds a Sequential ANN (Flatten → Dense(128, ReLU) → Dense(10, Softmax))
  - Compiles and trains the model (Adam, sparse categorical crossentropy)
  - Evaluates the model and prints accuracy, confusion matrix, and classification report
  - Plots sample images

## Key points from the notebook

- Dataset
  - MNIST (handwritten digits)
  - Training set shape: (60000, 28, 28)
  - Test set shape: (10000, 28, 28)
  - Labels are integers 0–9 (sparse labels)

- Preprocessing
  - Pixel values are scaled to [0, 1] by dividing by 255:
    X_train = X_train / 255
    X_test  = X_test / 255

- Model architecture
  - Sequential model:
    - Flatten(input_shape=(28, 28)) — flattens to 784 features
    - Dense(128, activation='relu')
    - Dense(10, activation='softmax')
  - Total trainable parameters: 101,770

- Compilation & training
  - Loss: `sparse_categorical_crossentropy`
  - Optimizer: `adam`
  - Metric: `sparse_categorical_accuracy`
  - Training used `validation_split=0.2`
  - Notebook trains for 100 epochs (can be reduced; see recommendations below)

- Evaluation (as run in the notebook)
  - Reported accuracy (accuracy_score on test set): ~0.977
  - The classification report and confusion matrix show strong per-class precision/recall (overall ~97.7–98% depending on rounding).

## How to run

1. Install required packages (example):
   pip install tensorflow matplotlib scikit-learn notebook

2. Open the notebook in Jupyter:
   jupyter notebook Prediction.ipynb

3. Run the cells in order. The notebook loads MNIST automatically via `keras.datasets.mnist.load_data()` so no external dataset download is necessary.

## Recommended improvements / notes

- Flatten layer warning:
  - The notebook uses `Flatten(input_shape=(28, 28))`. When using Sequential models it's often recommended to use an `Input(shape=(28,28))` as the first layer to avoid the Flatten warning:
    model = Sequential([ keras.Input(shape=(28, 28)), Flatten(), Dense(128, activation='relu'), Dense(10, activation='softmax') ])
- Training length:
  - 100 epochs is overkill for this simple model and can lead to wasted time or slight overfitting. Consider 10–20 epochs with an EarlyStopping callback monitoring validation loss.
- Regularization and improvements:
  - Add dropout, batch normalization, or L2 regularization to reduce overfitting.
  - For better performance on images, convolutional networks (CNNs) typically outperform fully connected models.
- Save the trained model for later inference:
  - model.save('mnist_ann.h5')

## Requirements

- Python 3.8+
- TensorFlow (2.x)
- matplotlib
- scikit-learn
- numpy (installed as a dependency of tensorflow)

Example (pip):
pip install tensorflow matplotlib scikit-learn

## Reproducing results in a script

If you prefer to run the notebook steps in a Python script, implement the same sequence:
1. Load MNIST with keras.datasets.mnist.load_data()
2. Normalize images (divide by 255)
3. Build the model (Flatten → Dense(128, relu) → Dense(10, softmax))
4. Compile with `sparse_categorical_crossentropy` and `adam`
5. Fit the model with `validation_split=0.2`
6. Predict on X_test and evaluate with sklearn.metrics

## License

Specify a license for your code/data if needed (e.g., MIT). The notebook uses MNIST which is public domain for research purposes.

---

This README was generated from the notebook at:
https://github.com/CresthaRaman/Handwriting-Classification-using-ANN/blob/main/Prediction.ipynb
