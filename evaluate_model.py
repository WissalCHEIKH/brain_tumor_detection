import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report

# ===== Charger le modèle VGG16 =====
model = tf.keras.models.load_model("brain_tumor_vgg16_model.h5")

# ===== Préparer le générateur pour le test =====
test_dir = "brain_tumor_dataset/Testing"  # vérifie le chemin exact

test_datagen = ImageDataGenerator(rescale=1./255)

test_generator = test_datagen.flow_from_directory(
    test_dir,
    target_size=(224, 224),  # taille utilisée pour VGG16
    batch_size=32,
    class_mode='categorical',
    shuffle=False  # important pour garder le bon ordre
)

# ===== Évaluer le modèle =====
loss, accuracy = model.evaluate(test_generator)
print(f"\nTest Loss: {loss:.4f}")
print(f"Test Accuracy: {accuracy*100:.2f}%\n")

# ===== Matrice de confusion =====
y_pred = model.predict(test_generator)
y_pred_classes = np.argmax(y_pred, axis=1)
y_true = test_generator.classes
class_names = list(test_generator.class_indices.keys())

cm = confusion_matrix(y_true, y_pred_classes)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
disp.plot(cmap=plt.cm.Blues, xticks_rotation='vertical')
plt.title("Matrice de confusion")
plt.show()

# ===== Rapport de classification (précision, rappel, f1-score par classe) =====
report = classification_report(y_true, y_pred_classes, target_names=class_names)
print("Classification Report:\n")
print(report)

# ===== Afficher quelques images avec prédictions =====
images, labels = next(test_generator)
preds = model.predict(images)
pred_classes = np.argmax(preds, axis=1)
true_classes = np.argmax(labels, axis=1)

plt.figure(figsize=(12,8))
for i in range(9):  # afficher 9 images
    plt.subplot(3,3,i+1)
    plt.imshow(images[i])
    is_correct = "✓" if pred_classes[i]==true_classes[i] else "✗"
    plt.title(f"Vraie: {class_names[true_classes[i]]}\nPred: {class_names[pred_classes[i]]} {is_correct}")
    plt.axis('off')
plt.tight_layout()
plt.show()

