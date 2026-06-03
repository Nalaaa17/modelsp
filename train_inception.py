import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import InceptionV3
from tensorflow.keras.applications.inception_v3 import preprocess_input # Preprocessor khusus Inception
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.models import Model
import os

print("Memulai persiapan data untuk InceptionV3...")

# Kita tetap gunakan 224x224 agar adil (apple-to-apple) saat dikomparasi dengan MobileNetV3
IMG_SIZE = (224, 224) 
BATCH_SIZE = 32
NUM_CLASSES = 10 
EPOCHS = 10 

base_dir = 'dataset_final'
train_dir = os.path.join(base_dir, 'train')
val_dir = os.path.join(base_dir, 'val')

# 1. PERUBAHAN PENTING: Gunakan preprocess_input bawaan InceptionV3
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

# 2. MEMBANGUN ARSITEKTUR INCEPTION V3
print("\nMembangun arsitektur model InceptionV3...")
base_model = InceptionV3(input_shape=(224, 224, 3), include_top=False, weights='imagenet')
base_model.trainable = False # Kunci bobot awal agar tidak rusak

# Tambahkan layer klasifikasi khusus untuk 10 kelas burung kita
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(128, activation='relu')(x)
predictions = Dense(NUM_CLASSES, activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=predictions)
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# 3. MULAI TRAINING
print("\n=== MULAI PROSES TRAINING INCEPTION V3 (MENGGUNAKAN CPU) ===")
history = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=EPOCHS
)

# 4. SIMPAN MODEL
model.save('model_inceptionv3_burung.h5')
print("\nSelesai! Model berhasil disimpan sebagai 'model_inceptionv3_burung.h5'")