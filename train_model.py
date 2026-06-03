import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV3Large # Ganti import ke V3
from tensorflow.keras.applications.mobilenet_v3 import preprocess_input # Import preprocessor bawaan V3
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.models import Model
import os

print("Memulai persiapan data...")

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
NUM_CLASSES = 10 
EPOCHS = 10 

base_dir = 'dataset_final'
train_dir = os.path.join(base_dir, 'train')
val_dir = os.path.join(base_dir, 'val')

# 1. PERUBAHAN DI SINI: Gunakan preprocess_input bawaan, bukan rescale
datagen = ImageDataGenerator(preprocessing_function=preprocess_input)

print("\nMemuat Data Training:")
train_generator = datagen.flow_from_directory(
    train_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical'
)

print("\nMemuat Data Validasi:")
val_generator = datagen.flow_from_directory(
    val_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical'
)

# 2. PERUBAHAN DI SINI: Panggil MobileNetV3Large
print("\nMembangun arsitektur model MobileNetV3Large...")
base_model = MobileNetV3Large(input_shape=(224, 224, 3), include_top=False, weights='imagenet')
base_model.trainable = False 

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(128, activation='relu')(x)
predictions = Dense(NUM_CLASSES, activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=predictions)
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

print("\n=== MULAI PROSES TRAINING ===")
history = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=EPOCHS
)

# 3. Simpan dengan nama baru
model.save('model_mobilenetv3_burung.h5')
print("\nSelesai! Model berhasil disimpan sebagai 'model_mobilenetv3_burung.h5'")