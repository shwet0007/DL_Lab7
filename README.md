# DL Lab 7: Plant Disease Image Classification

This project trains a deep learning model to identify plant leaf diseases from images in the `PlantVillage` dataset. The main code is written in the Jupyter notebook `DL_7.ipynb`.

The notebook is beginner friendly because it follows the complete machine learning workflow:

1. load the image dataset
2. explore how many images are in each class
3. split the data into training, validation, and test sets
4. prepare images for TensorFlow
5. build a transfer learning model using MobileNetV2
6. train the model
7. evaluate its performance
8. test the model on one image

## Project Files

```text
DL_Lab7/
|-- DL_7.ipynb        # Main notebook with all code
|-- PlantVillage/     # Image dataset, grouped by class folders
`-- README.md         # Project explanation
```

Inside `PlantVillage`, each folder name is treated as a class label. For example:

```text
PlantVillage/
|-- Potato___Early_blight/
|-- Potato___healthy/
|-- Tomato_Bacterial_spot/
|-- Tomato_healthy/
`-- ...
```

Each image inside a folder belongs to that folder's class.

## What The Code Does

### 1. Imports Libraries

The notebook starts by importing common Python and deep learning libraries:

- `os` and `glob` are used to find image files inside folders.
- `numpy` and `pandas` help store and handle data.
- `matplotlib` and `seaborn` are used for graphs and visualizations.
- `tensorflow` and `keras` are used to build and train the neural network.
- `sklearn` is used to split the dataset and create evaluation reports.

The code also sets a fixed random seed:

```python
SEED = 42
```

This helps make the train/validation/test split more consistent each time the notebook is run.

## Dataset Preparation

### 2. Dataset Path And Image Settings

```python
DATA_DIR = "PlantVillage"
IMG_SIZE = (128, 128)
BATCH_SIZE = 32
```

These settings mean:

- The dataset is stored in the `PlantVillage` folder.
- Every image is resized to `128 x 128` pixels.
- The model processes images in groups of 32 at a time.

### 3. Create A DataFrame Of Image Paths And Labels

The code reads all class folders inside `PlantVillage`. Then it stores each image path and its label in a pandas DataFrame.

Example:

| path | label |
| --- | --- |
| PlantVillage/Tomato_healthy/image1.JPG | Tomato_healthy |
| PlantVillage/Potato___Early_blight/image2.JPG | Potato___Early_blight |

This makes the dataset easier to inspect, split, and process.

### 4. Visualize Class Distribution

The notebook uses bar charts to show how many images are present in each class.

This is important because image datasets can be imbalanced. An imbalanced dataset means one class may have many more images than another class, which can make the model biased toward the larger classes.

### 5. Limit Images Per Class

```python
df = df.groupby("label").head(300)
```

This line keeps a maximum of 300 images per class.

This makes training faster and helps keep the dataset more balanced for a lab experiment.

## Data Splitting

### 6. Convert Labels To Numbers

Neural networks work with numbers, not text labels. So the code converts class names into numeric labels.

Example:

```text
Potato___Early_blight -> 0
Potato___Late_blight  -> 1
Tomato_healthy        -> 14
```

The exact numbers depend on the sorted order of the class folders.

### 7. Split Into Train, Validation, And Test Sets

The dataset is split into three parts:

- Training set: used to teach the model.
- Validation set: used during training to check if the model is improving.
- Test set: used after training to measure final performance on unseen images.

The notebook uses this split:

```text
70% training
15% validation
15% testing
```

It also uses stratified splitting, which keeps the class distribution similar in all three sets.

## Image Preprocessing

### 8. Data Augmentation

```python
data_aug = keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1),
])
```

Data augmentation creates slightly modified versions of training images.

For example, it may:

- flip an image horizontally
- rotate it a little
- zoom in or out slightly

This helps the model learn general patterns instead of memorizing exact images.

### 9. Preprocess Each Image

The `preprocess` function:

1. reads the image file
2. decodes it into pixels
3. resizes it to `128 x 128`
4. converts it to floating point numbers
5. converts the label into one-hot encoding

One-hot encoding means only the correct class has value `1`, while all other classes have value `0`.

Example for 3 classes:

```text
class 0 -> [1, 0, 0]
class 1 -> [0, 1, 0]
class 2 -> [0, 0, 1]
```

### 10. Create TensorFlow Datasets

The `make_ds` function converts pandas DataFrames into efficient TensorFlow datasets.

For training data, it also:

- shuffles the images
- applies data augmentation
- batches images together
- prefetches data for faster training

## Model Building

### 11. Transfer Learning With MobileNetV2

The notebook uses MobileNetV2:

```python
base_model = MobileNetV2(
    include_top=False,
    weights="imagenet",
    input_shape=IMG_SIZE + (3,)
)
```

MobileNetV2 is a pre-trained image recognition model. It has already learned useful visual features from a large dataset called ImageNet.

Instead of training a model from zero, the notebook reuses MobileNetV2 as a feature extractor. This is called transfer learning.

```python
base_model.trainable = False
```

This freezes the MobileNetV2 layers, so their existing knowledge is not changed during training.

### 12. Add A Custom Classifier

After MobileNetV2 extracts image features, the notebook adds new layers:

- `GlobalAveragePooling2D`: reduces feature maps into a smaller feature vector.
- `BatchNormalization`: stabilizes training.
- `Dense(128, activation="relu")`: learns task-specific patterns.
- `Dropout(0.3)`: reduces overfitting.
- `Dense(..., activation="softmax")`: outputs the final class probabilities.

The last layer uses `softmax` because this is a multi-class classification problem.

## Model Training

### 13. Compile The Model

```python
model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)
```

This tells the model:

- Use Adam optimizer to update weights.
- Use categorical crossentropy because there are multiple classes.
- Track accuracy while training.

### 14. Train The Model

```python
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=15,
    callbacks=callbacks
)
```

The model trains for up to 15 epochs.

One epoch means the model has seen the full training dataset once.

The notebook also uses two callbacks:

- `EarlyStopping`: stops training if validation performance stops improving.
- `ModelCheckpoint`: saves the best model as `best_model.keras`.

## Results And Evaluation

### 15. Plot Accuracy And Loss

After training, the notebook plots:

- training accuracy vs validation accuracy
- training loss vs validation loss

These graphs help show whether the model is learning well or overfitting.

Overfitting happens when the model performs well on training data but poorly on new data.

### 16. Evaluate On Test Data

The notebook loads the best saved model:

```python
model = keras.models.load_model("best_model.keras")
```

Then it evaluates the model on the test set.

It also prints:

- precision
- recall
- F1-score
- confusion matrix

The confusion matrix helps show which classes the model predicts correctly and which classes it confuses with each other.

## Single Image Prediction

The `predict_image` function loads one image and predicts its class.

```python
predict_image(image_path_for_inference)
```

It prints:

- the predicted disease class
- the confidence score

It also displays the image so the prediction can be visually checked.

## How To Run

1. Open `DL_7.ipynb` in Jupyter Notebook, JupyterLab, or VS Code.
2. Make sure the `PlantVillage` folder is in the same directory as the notebook.
3. Install the required Python packages if needed:

```bash
pip install tensorflow numpy pandas matplotlib seaborn scikit-learn jupyter
```

4. Run the notebook cells from top to bottom.

Note: The first run may need an internet connection because MobileNetV2 downloads pre-trained ImageNet weights if they are not already cached.

## Google Drive Folder

Project files and related resources are available here:

[DL Lab 7 Google Drive Folder](https://drive.google.com/drive/folders/1tq9TehV3p8IGtAUU-DI1CQSSOO3FO_5r)

## Key Concepts Learned

- Image classification
- Dataset exploration
- Class distribution checking
- Train/validation/test splitting
- Data augmentation
- TensorFlow `tf.data` pipelines
- Transfer learning
- MobileNetV2
- Model training callbacks
- Accuracy and loss curves
- Classification report
- Confusion matrix
- Single-image inference

## In Simple Words

This notebook teaches a computer to look at a plant leaf image and decide which disease class it belongs to. Instead of learning from scratch, it uses a model that already knows how to understand images, then adds a small custom classifier for plant disease categories.

The final saved model, `best_model.keras`, can be used to make predictions on new plant leaf images.
