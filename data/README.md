# Veri Seti İndirme Talimatları

> Milli Teknoloji Akademisi — Yapay Zeka Uzmanlık Programı Bitirme Projesi
> "Hava Araçlarında GPS Kullanmadan Konum Tahmini" (Mentör: Murat İşbilen)

Ham `.ulg` uçuş log dosyaları bu repoya dahil değil (toplam boyut birkaç GB). Aşağıdaki iki kaynaktan indirip bu klasör altına yerleştiriyorum.

---

## 1. IDF_DS — Fixed-Wing UAS Telemetry Benchmark (Ana Veri Seti)

- **Kaynak:** Zenodo, DOI: [10.5281/zenodo.16992976](https://doi.org/10.5281/zenodo.16992976)
- **Atıf:** García Gascón, C. (2025). *Fixed-Wing UAS Telemetry Benchmark (IDF_DS): 240 Flights for ML and Intelligent Trajectory Optimization* (v1.0). Zenodo.
- **Lisans:** CC-BY 4.0

**İndirme:**

```bash
wget -c "https://zenodo.org/records/16992976/files/Holybro%20Pixhawk.zip" -O data/idf_ds_pixhawk.zip
unzip data/idf_ds_pixhawk.zip -d data/idf_ds/
```

**MD5 doğrulama:** `8b990cc4c7ec1225a16e9a28225e5162` (Zenodo sayfasındaki değerle karşılaştırıyorum)

---

## 2. PX4 Public Logs

- **Kaynak:** [review.px4.io](https://review.px4.io) — PX4 kullanıcılarının paylaştığı gerçek uçuş logları
- Kullandığım spesifik uçuşların listesi `results/splits.json` içinde (train/val/test ayrımıyla birlikte) mevcut
- Bu logları PX4 Flight Review arayüzünden log ID'leriyle tek tek indiriyorum

---

## Beklenen Klasör Yapısı

```
data/
├── idf_ds/
│   └── Holybro Pixhawk/
│       └── rawdata/
│           └── *.ulg
└── px4_public/
    └── *.ulg
```

---

## Neden Veri Buraya Dahil Değil

- Toplam boyut GitHub'ın önerdiği repo boyutunun çok üzerinde
- Kaynak veri setleri zaten halka açık ve kalıcı DOI/link ile erişilebilir
- Tekrarlanabilirlik için asıl önemli olan (hangi 266 uçuşun kullanıldığı, hangi 3 dosyanın veri kalitesi sorunları nedeniyle çıkarıldığı) `results/splits.json` ve teknik raporda tam olarak belgelendi