# ==============================================================================
# 1. Setup, Data Loading, and Generator Fix
# ==============================================================================
import tensorflow as tf
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report
import os
import sys

# Define constants
IMAGE_SIZE = (150, 150)
BATCH_SIZE = 32
EPOCHS = 10 

# ***CRITICAL FIX: Use the single root folder path found from your image.***
DATA_DIR = '/Users/mac/Desktop/CropClassifier_Project/PlantVillage' 

# 2. Data Preprocessing and Augmentation
train_datagen = tf.keras.preprocessing.image.ImageDataGenerator(
    rescale=1./255, 
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    rotation_range=20, 
    validation_split=0.2 # Reserves 20% of the data for validation/testing
)

# Create Data Generators
train_generator = train_datagen.flow_from_directory(
    DATA_DIR, 
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='training'
)

validation_generator = train_datagen.flow_from_directory(
    DATA_DIR, 
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation'
)

NUM_CLASSES = train_generator.num_classes
print(f"Number of classes detected: {NUM_CLASSES}")


# ==============================================================================
# 3. Model Construction
# ==============================================================================

# Load the VGG16 base model, excluding the top (classification) layer
base_model = tf.keras.applications.VGG16(
    weights='imagenet', 
    include_top=False, 
    input_shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3)
)

# Freeze the layers in the base model
for layer in base_model.layers:
    layer.trainable = False

# Add custom classification layers (Head)
x = base_model.output
x = tf.keras.layers.Flatten()(x) 
x = tf.keras.layers.Dense(256, activation='relu')(x)
x = tf.keras.layers.Dropout(0.5)(x) 
predictions = tf.keras.layers.Dense(NUM_CLASSES, activation='softmax')(x) 

# Combine base model and custom head
model = tf.keras.models.Model(inputs=base_model.input, outputs=predictions)

# Compile the model
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001), 
    loss='categorical_crossentropy', 
    metrics=['accuracy']
)

# ==============================================================================
# 4. Model Training and Evaluation (with Fix for OUT_OF_RANGE error)
# ==============================================================================

# FIX: Wrapper function to create an infinite generator. This prevents the 
# 'OUT_OF_RANGE: End of sequence' error by ensuring the generator always loops.
def infinite_generator(generator):
    while True:
        yield from generator

# Calculate steps using total samples for precise epoch control
TRAIN_STEPS = train_generator.samples // BATCH_SIZE
VAL_STEPS = validation_generator.samples // BATCH_SIZE


print("\n--- Training Model ---")
history = model.fit(
    infinite_generator(train_generator), # Use the wrapped generator
    steps_per_epoch=TRAIN_STEPS,
    epochs=EPOCHS,
    validation_data=infinite_generator(validation_generator), # Use the wrapped generator
    validation_steps=VAL_STEPS
)


# 5. Evaluate the Model (using the validation_generator as the test set)
print("\n--- Evaluating Model Performance on Validation Data ---")

# Must reset the generator before prediction/evaluation to ensure results align
validation_generator.reset() 

loss, accuracy = model.evaluate(validation_generator, steps=VAL_STEPS)
print(f"Test Loss: {loss:.4f}")
print(f"Test Accuracy: {accuracy*100:.2f}%")

# 6. Detailed Classification Report and Confusion Matrix (For F1-Score)

# Must reset the generator before prediction/evaluation
validation_generator.reset() 

# Get predictions on the test set
test_steps_per_epoch = np.ceil(validation_generator.samples / BATCH_SIZE)
y_pred = model.predict(validation_generator, steps=test_steps_per_epoch, verbose=1)
y_pred_classes = np.argmax(y_pred, axis=1)
y_true = validation_generator.classes 

# Get class names
class_labels = list(validation_generator.class_indices.keys())

# Classification Report (Includes F1-Score, Precision, and Recall - Critical for SDG 2)
print("\n--- Classification Report (Primary Deliverable Metric) ---")
print(classification_report(y_true, y_pred_classes, target_names=class_labels))

# Confusion Matrix (Visualization for the Report)
conf_mat = confusion_matrix(y_true, y_pred_classes)
print("\n--- Confusion Matrix ---")
print(conf_mat)