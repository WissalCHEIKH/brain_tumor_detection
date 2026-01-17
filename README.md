# 🧠 Brain Tumor Detection using Deep Learning

## Project Overview
This project focuses on detecting and classifying brain tumors from MRI images using Deep Learning techniques.
Two approaches are explored:
- A custom Convolutional Neural Network (CNN) trained from scratch
- A Transfer Learning approach using the pre-trained VGG16 model

The final system classifies MRI images into four categories:
- Glioma
- Meningioma
- Pituitary Tumor
- No Tumor

---

## Objectives
- Apply Deep Learning to medical image classification
- Explore and compare CNN trained from scratch vs Transfer Learning (VGG16)
- Improve classification accuracy using data augmentation
- Evaluate model performance using accuracy, confusion matrix, and classification report
- Predict tumor type from a single MRI image
- Prepare the model for integration into a graphical interface (Streamlit)

---

## Dataset
The dataset is organized as follows:
    brain_tumor_dataset/
    ├── Training/
    │ ├── glioma/
    │ ├── meningioma/
    │ ├── pituitary/
    │ └── notumor/
    └── Testing/
    ├── glioma/
    ├── meningioma/
    ├── pituitary/
    └── notumor/


**Source**: Kaggle – Brain Tumor MRI Dataset

---

## Technologies Used
- Python 3.11
- TensorFlow / Keras
- NumPy
- Matplotlib
- Scikit-learn
- OpenCV (optional for future extensions)
- Streamlit (for GUI – upcoming)

---

## Models Architecture

### Model 1: CNN from Scratch
- 3 Convolutional layers + MaxPooling
- Fully connected layers
- Softmax output layer
- Input size: 128 × 128
- Accuracy ≈ 79%

### Model 2: VGG16 (Transfer Learning)
- Pre-trained VGG16 on ImageNet
- Frozen convolutional layers
- Custom classification head
- GlobalAveragePooling + Dense + Dropout
- Input size: 224 × 224
- Higher accuracy and better generalization

---

## How to Run the Project

### 1️⃣ Activate virtual environment
```bash
venv\Scripts\activate
```

### 2️⃣ Train the models

## Train CNN from scratch:
python train_cnn.py

## Train VGG16 model:
python train_vgg16.py

### 3️⃣ Evaluate the model
python evaluate_model.py

## This step displays:
- Test accuracy and loss
- Confusion matrix
- Classification report
- Sample predictions with images

### 4️⃣ Predict a single MRI image
python predict_image.py

## Results

- The CNN model achieves around 79% accuracy
- The VGG16 model provides better performance and stability
- EarlyStopping and ModelCheckpoint help prevent overfitting
- Transfer Learning significantly improves classification results on medical images

## Limitations

- Dataset size is limited
- Model performance depends on MRI image quality
- No clinical validation (educational purpose only)

## Future Work

- Develop a graphical interface using Streamlit
- Allow image upload or camera capture
- Display prediction probabilities
- Improve performance with fine-tuning
- Deploy the application as a web app

## Conclusion

This project demonstrates the effectiveness of Deep Learning and Transfer Learning in medical image analysis.
Using VGG16 significantly improves classification accuracy compared to a CNN trained from scratch, making it a strong candidate for real-world AI-assisted diagnostic tools.


## Authors
Wissal CHEIKH
Radwa TOURABI