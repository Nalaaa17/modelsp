import splitfolders

print("Mulai membagi dataset...")
# Membagi 80% untuk bahan belajar (Train), dan 20% untuk ujian (Val)
splitfolders.ratio("dataset_spectrogram", output="dataset_final", seed=42, ratio=(0.8, 0.2))

print("Selesai! Sekarang cek folder 'dataset_final' di laptopmu.")