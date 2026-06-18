# CNN Image Classification: Ayam vs Anjing (Animals-10 subset)

## Dataset
Menggunakan dataset Kaggle **Animals-10** (~28K gambar, 10 kelas), diambil 2 kelas:
- `cane` (anjing)
- `gallina` (ayam)

Catatan: Nama folder kelas menggunakan bahasa Italia (sesuai dataset).

## Pembagian Data
- Train & Validation dibuat menggunakan `ImageDataGenerator(validation_split=0.2)` dari folder TRAIN.
- Test berada pada folder terpisah (TEST_DIR).

Rasio:
- Train : Validation = 80% : 20%
- Test = dataset terpisah

## Arsitektur Model
- CNN dengan Keras Sequential
- Menggunakan Conv2D + Pooling (MaxPooling2D)
- Input gambar: 150x150, **grayscale (1 channel)**
- Output: binary classification (sigmoid)

## Pipeline
1. Download dataset dari Kaggle
2. Ambil 2 kelas (cane & gallina) dan siapkan folder dataset
3. Training CNN + validasi (split 80/20)
4. Evaluasi pada test set
5. Plot akurasi dan loss
6. Simpan model ke 3 format:
   - SavedModel (export)
   - TFLite (+ label.txt)
   - TFJS (model.json + shard)
7. Inference menggunakan model TFLite (bukti output di notebook)

## Penyimpanan Model (Keras 3)
- SavedModel disimpan menggunakan `model.export(SAVEDMODEL_DIR)` (bukan `model.save(folder)`).

## Struktur Submission

```text
submission/
├── tfjs_model/
│   ├── model.json
│   └── group1-shard1of1.bin
├── tflite/
│   ├── model.tflite
│   └── label.txt
├── saved_model/
│   ├── saved_model.pb
│   └── variables/
├── notebook.ipynb
├── README.md
└── requirements.txt