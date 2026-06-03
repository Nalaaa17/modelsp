import pandas as pd
import os
import requests
import time

# 1. Baca file CSV yang sudah kita saring
print("Membaca target_10_burung.csv...")
df = pd.read_csv('target_10_burung.csv')

# 2. Buat folder utama untuk menampung audio
base_dir = 'dataset_audio'
os.makedirs(base_dir, exist_ok=True)

print(f"Memulai proses download {len(df)} file audio...")

# 3. Looping untuk mendownload setiap baris
for index, row in df.iterrows():
    label = row['primary_label']
    record = row['record_name'] # Contoh: 'XC114463'
    
    # Buat sub-folder untuk masing-masing burung
    folder_path = os.path.join(base_dir, label)
    os.makedirs(folder_path, exist_ok=True)
    
    # Path file tujuan disimpan (biasanya Xeno-Canto memberikan format mp3)
    file_path = os.path.join(folder_path, f"{record}.mp3")
    
    # Fitur Resume: Jika file sudah ada, lewati. 
    # (Berguna jika internetmu putus di tengah jalan, tinggal jalankan ulang scriptnya)
    if os.path.exists(file_path):
        continue
        
    # Ambil ID angkanya saja (hilangkan huruf 'XC' di depannya)
    xc_id = str(record).replace('XC', '')
    url = f"https://xeno-canto.org/{xc_id}/download"
    
    try:
        print(f"[{index+1}/{len(df)}] Downloading {record} untuk kelas {label}...")
        response = requests.get(url, timeout=15)
        
        if response.status_code == 200:
            with open(file_path, 'wb') as f:
                f.write(response.content)
        else:
            print(f"  -> Gagal download (Status: {response.status_code})")
            
        # Beri jeda 1 detik agar IP laptop kita tidak diblokir oleh server Xeno-Canto
        time.sleep(1) 
        
    except Exception as e:
        print(f"  -> Error jaringan saat mendownload {record}: {e}")

print("PROSES DOWNLOAD SELESAI!")