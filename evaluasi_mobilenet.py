import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV3Large
from tensorflow.keras.applications.mobilenet_v3 import preprocess_input
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.models import Model
import os

print("Membangun ulang kerangka model MobileNetV3...")

# 1. RAKIT ULANG KERANGKA MODEL (Sama persis seperti saat training)
base_model = MobileNetV3Large(input_shape=(224, 224, 3), include_top=False, weights=None)
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(128, activation='relu')(x)
predictions = Dense(10, activation='softmax')(x) # 10 adalah jumlah kelas burung

model = Model(inputs=base_model.input, outputs=predictions)

print("Menyuntikkan bobot hasil belajar (weights) dari file .h5...")
# 2. LOAD WEIGHTS (Bukan load_model) untuk menghindari bug Keras 3
model.load_weights('model_mobilenetv3_burung.h5')

# 3. Siapkan Data Validasi (Data Ujian)
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
val_dir = os.path.join('dataset_final', 'val')

val_datagen = ImageDataGenerator(preprocessing_function=preprocess_input)

print("\nMenyiapkan data ujian (Validation Data)...")
val_generator = val_datagen.flow_from_directory(
    val_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False 
)

# 4. Menyuruh Model Menebak Semua Data Ujian
print("\nModel sedang menebak gambar, harap tunggu sebentar...")
predictions = model.predict(val_generator)
y_pred = np.argmax(predictions, axis=1)
y_true = val_generator.classes          
class_names = list(val_generator.class_indices.keys()) 

# 5. Menampilkan Laporan Angka (Classification Report)
print("\n" + "="*50)
print("CLASSIFICATION REPORT MOBILENETV3")
print("="*50)
print(classification_report(y_true, y_pred, target_names=class_names))

# 6. Membuat Gambar Confusion Matrix
print("\nMembuat grafik Confusion Matrix...")
cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=class_names, yticklabels=class_names)
plt.title('Confusion Matrix - MobileNetV3Large', fontsize=16)
plt.ylabel('Kunci Jawaban Asli (True Label)', fontsize=12)
plt.xlabel('Tebakan Model (Predicted Label)', fontsize=12)
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig('confusion_matrix_mobilenetv3.png', dpi=300)
print("Selesai! Gambar grafik telah disimpan sebagai 'confusion_matrix_mobilenetv3.png'")
plt.show()