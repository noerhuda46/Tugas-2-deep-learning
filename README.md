# Hyperparameter Tuning - Analisis Sentimen (IMDB)

Instruksi singkat:

- Install dependensi:
```
pip install -r requirements.txt
```
- Jalankan notebook `tugas-hyperparameter-tuning.ipynb` atau jalankan tuning langsung:
```
python src/tune.py --data "Data/IMDB Dataset-1.csv" --out outputs --trials 12
```

Hasil tuning disimpan di `outputs/tuning_results.csv` dan tokenizer di `outputs/tokenizer.json`.
