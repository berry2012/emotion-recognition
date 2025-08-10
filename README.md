# Emotion-Recognition

## Introduction

Facial emotion recognition can be regarded as an important task in the
field of computer vision with applications in human-computer
interaction, mental health monitoring, and entertainment. The ability to
accurately classify facial expressions into emotions such as happy, sad,
angry, surprise, fear, disgust, and neutral enables machines to better
understand and respond to human emotions.

In this project, I developed a Convolutional Neural Network (CNN) model
to classify facial expressions using the [Facial Expression Recognition
(FER2013)](https://www.kaggle.com/c/challenges-in-representation-learning-facial-expression-recognition-challenge/data)
dataset. The dataset consists of 35,887 grayscale images of facial
expressions, making it a suitable data source to benchmark emotion
classification tasks. To enhance model performance, I employed advanced
deep learning techniques, including data augmentation, batch
normalization, dropout regularization, and hyperparameter tuning with
Optuna.

The objective of this project is to build a robust and accurate deep
learning model that generalizes well across different facial
expressions, ensuring effective emotion recognition in real-world
applications.

## Data Exploration

This section provides an overview of the FER2013 dataset, analyzing its
structure, distribution, and contents. It examines the class
distribution of emotions, to reveal representation across categories.
Sample images are visualized to understand the dataset\'s quality and
variations in facial expressions. This step helps identify potential
challenges, such as class imbalances or image inconsistencies, that
could impact model training.

To preview the dataset, the code below reads the full FER2013 dataset
from "data/fer2013/fer2013.csv" in the downloaded dataset and shows a
sample of the entire dataset. 



## Data Pre-processing

Two stages of data pre-processing were carried out including data
splitting, and data normalization.

The dataset was divided into training, validation, and testing sets. The
dataset containing 35,887 samples was split into:

- 80% for training. Training samples: 22967

- 20% for validation. Validation samples: 5742

- A separate test set for evaluation. Test samples: 7178

The training set was used to train the model, while the validation set
monitored performance to prevent overfitting.

To normalize the image data, Pixel values were scaled to the range
\[0,1\] using MinMaxScaler to enhance model generalization. Figure 7
shows a sample comparison between the original images and normalized
images from the training samples.


## Data Augmentation

In an attempt to improve the model's ability to generalize, the
following augmentation techniques were applied:

- Random horizontal flip

- Random rotation (up to 30 degrees)

- Random affine transformations (scaling, translation, and perspective
  distortion)

- Color jitter for brightness and contrast adjustments

Different combinations of these techniques were used to create 5
different augmentation strategies as shown in Figure 8:

1.  Basic transformation (no augmentation)

    a.  Simply converts the input to a PIL Image and then to a PyTorch
        tensor

    b.  No actual augmentation is performed, and it is to be used as a
        baseline

2.  Light augmentation: This is the most minimal augmentation setup

    a.  Includes basic conversion

    b.  Includes random horizontal flipping with 50% probability

3.  Moderate augmentation

    a.  Includes all light transformations

    b.  Includes random rotation up to 15 degrees

    c.  Includes random translation up to 10% of image size in both x
        and y directions

4.  Heavy augmentation: this is the most aggressive augmentation

    a.  Random horizontal flips (50% probability)

    b.  Larger rotation range (up to 30 degrees)

    c.  Larger translation (up to 20% of image size)

    d.  Scale changes (80% to 120% of original size)

    e.  Perspective distortion (20% distortion scale, 50% probability)

    f.  Color jittering (brightness and contrast adjustments)

5.  Custom augmentation: a custom combination including

    a.  Random horizontal flips

    b.  20-degree rotation range

    c.  Moderate translation and scaling

    d.  Gaussian blur applied with 30% probability


## Model Development

### CNN Architecture

The presented CNN architecture is a comprehensive solution for emotion recognition, featuring a deep network structure with four convolutional blocks. Each block contains dual convolutional layers enhanced with batch normalization and LeakyReLU activation functions, creating a robust foundation for feature extraction. The architecture progressively expands channel dimensions from 1 to 256 while reducing spatial dimensions through max pooling, effectively capturing hierarchical emotional features from grayscale input images of size 48x48.

The network incorporates multiple regularization techniques to combat overfitting, including both 2D and 1D dropout layers, proper weight initialization, and batch normalization for training stability. The dense layer configuration efficiently reduces dimensions from 25633 to the final emotion class probabilities through intermediate layers of 512 and 256 nodes.

Architecture Functionalities:

- Deep network with 4 conv blocks

- Double conv layers in each block

- Batch normalization for stability

- LeakyReLU activation

- Dropout for regularization

Regularization Techniques:

- Batch Normalization

- Dropout (both 2D and 1D)

- Weight initialization

- LeakyReLU (prevents dying ReLU)

Progressive Feature Extraction:

- Channel increase: 1→32→64→128→256

- Spatial dimension reduction through max pooling

- Dense layers: 25633 → 512 → 256 → num_classes

Input/Output:

- Input: (batch_size, 1, 48, 48) - grayscale images

- Output: (batch_size, num_classes) - emotion probabilities

The class definition inherits from PyTorch\'s nn.Module and takes number of classes and dropout rate as parameters.



