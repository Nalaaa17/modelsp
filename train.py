import pandas as pd

# 1. Buka buku petanya (28.000 baris)
print("Membaca file all_train.csv...")
df = pd.read_csv('all_train.csv')

# 2. Hitung jumlah rekaman untuk masing-masing spesies burung
jumlah_per_burung = df['primary_label'].value_counts()

# 3. Ambil 10 spesies dengan jumlah data paling banyak
top_10_spesies = jumlah_per_burung.head(10)
print("\n=== 10 SPESIES BURUNG TERBANYAK ===")
print(top_10_spesies)

# 4. Buat tabel baru yang HANYA berisi 10 burung tersebut
daftar_top_10 = top_10_spesies.index.tolist()
df_top_10 = df[df['primary_label'].isin(daftar_top_10)]

# 5. Simpan menjadi file CSV baru agar lebih ringan!
df_top_10.to_csv('target_10_burung.csv', index=False)
print(f"\nSelesai! File 'target_10_burung.csv' berhasil dibuat.")
print(f"Total baris yang akan kita proses sisa: {len(df_top_10)} baris.")

import pandas as pd

df_top = pd.read_csv('target_10_burung.csv')
print(df_top.head(3))