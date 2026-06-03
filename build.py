import os
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm # Untuk progress bar

# Folder input (audio) dan folder output (gambar)
AUDIO_DIR = 'dataset_audio'
IMAGE_DIR = 'dataset_spectrogram'

# Buat folder utama untuk gambar
os.makedirs(IMAGE_DIR, exist_ok=True)

# Parameter Batasan Masalah: Ambil 5 detik pertama, Sampling Rate 32kHz
DURATION = 5
SR = 32000 

def create_spectrogram(audio_path, save_path):
    # 1. Load audio (hanya ambil 5 detik)
    y, sr = librosa.load(audio_path, sr=SR, duration=DURATION)
    
    # 2. PADDING: Jika durasi audio aslinya kurang dari 5 detik, 
    # kita tambahkan keheningan (angka 0) di belakangnya agar panjangnya seragam.
    target_length = SR * DURATION
    if len(y) < target_length:
        padding = target_length - len(y)
        y = np.pad(y, (0, padding), 'constant')
        
    # 3. Ekstraksi menjadi Mel-Spectrogram
    melspec = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128, fmax=11000)
    melspec_db = librosa.power_to_db(melspec, ref=np.max)
    
    # 4. Simpan sebagai gambar (Tanpa garis tepi, angka, atau sumbu X/Y)
    plt.figure(figsize=(3, 3)) # Bikin bentuk gambarnya kotak (square)
    plt.axes([0., 0., 1., 1.], frameon=False, xticks=[], yticks=[])
    librosa.display.specshow(melspec_db, sr=sr, cmap='viridis')
    
    plt.savefig(save_path, bbox_inches=None, pad_inches=0)
    plt.close() # Tutup figure agar RAM laptop tidak jebol

# Proses Looping ke semua folder burung
for label in os.listdir(AUDIO_DIR):
    folder_audio = os.path.join(AUDIO_DIR, label)
    
    # Lewati jika bukan folder
    if not os.path.isdir(folder_audio):
        continue
        
    # Buat folder tujuan (misal: dataset_spectrogram/grekis)
    folder_image = os.path.join(IMAGE_DIR, label)
    os.makedirs(folder_image, exist_ok=True)
    
    list_file = os.listdir(folder_audio)
    print(f"\nMemproses spesies: {label} ({len(list_file)} file)")
    
    # Mulai proses satu per satu dengan progress bar (tqdm)
    for file_name in tqdm(list_file):
        if file_name.endswith('.mp3') or file_name.endswith('.wav') or file_name.endswith('.ogg'):
            audio_path = os.path.join(folder_audio, file_name)
            
            # Ubah nama belakang file jadi .png
            image_name = file_name.rsplit('.', 1)[0] + '.png'
            image_path = os.path.join(folder_image, image_name)
            
            # Fitur Resume: Jika gambar sudah ada, lewati
            if not os.path.exists(image_path):
                try:
                    create_spectrogram(audio_path, image_path)
                except Exception as e:
                    pass # Abaikan jika ada file audio korup