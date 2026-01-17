import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import VGG16
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.optimizers import Adam

# =============================
# Paramètres
# =============================
IMG_HEIGHT = 224
IMG_WIDTH = 224
BATCH_SIZE = 32
EPOCHS = 10

train_dir = "brain_tumor_dataset/Training"
test_dir = "brain_tumor_dataset/Testing"

# =============================
# Data Augmentation
# =============================
print("Préparation des générateurs de données...")
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.1,
    height_shift_range=0.1,
    zoom_range=0.1,
    horizontal_flip=True
)

test_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    class_mode="categorical"
)

test_generator = test_datagen.flow_from_directory(
    test_dir,
    target_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    class_mode="categorical"
)

NUM_CLASSES = train_generator.num_classes
print("Classes :", train_generator.class_indices)

# =============================
# Charger VGG16 (sans la tête)
# =============================
print("Chargement du modèle VGG16 pré-entraîné...")
base_model = VGG16(
    weights="imagenet",
    include_top=False,
    input_shape=(IMG_HEIGHT, IMG_WIDTH, 3)
)

# =============================
# Fine-tuning des dernières couches
# =============================
# On gèle toutes les couches sauf les 4 dernières convolutionnelles
for layer in base_model.layers[:-4]:
    layer.trainable = False
for layer in base_model.layers[-4:]:
    layer.trainable = True

# =============================
# Ajouter la tête personnalisée
# =============================
x = base_model.output
x = GlobalAveragePooling2D()(x)  # remplace Flatten pour moins de paramètres
x = Dense(256, activation="relu")(x)
x = Dropout(0.5)(x)
output = Dense(NUM_CLASSES, activation="softmax")(x)

model = Model(inputs=base_model.input, outputs=output)

# =============================
# Compilation
# =============================
optimizer = Adam(learning_rate=1e-5)  # plus petit LR pour fine-tuning
model.compile(
    optimizer=optimizer,
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# =============================
# Callbacks
# =============================
early_stop = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)

checkpoint = ModelCheckpoint(
    "brain_tumor_vgg16_model.h5",
    monitor="val_accuracy",
    save_best_only=True
)

# =============================
# Entraînement
# =============================
print("Début de l'entraînement...")
history = model.fit(
    train_generator,
    epochs=EPOCHS,
    validation_data=test_generator,
    callbacks=[early_stop, checkpoint]
)

print("Entraînement terminé. Modèle sauvegardé dans 'brain_tumor_vgg16_model.h5'")
