# Hava Araçlarında GPS Kullanmadan Konum Tahmini

**Milli Teknoloji Akademisi — Yapay Zeka Uzmanlık Programı Bitirme Projesi**

Bu proje, Milli Teknoloji Akademisi Yapay Zeka Uzmanlık Programı kapsamında,
mentör **Murat İşbilen** tarafından verilen "Hava Araçlarında GPS Kullanmadan
Konum Tahmini" başlıklı bitirme projesi için geliştirilmiştir.

Projenin amacı, hava aracının GPS/GNSS sinyali olmadan (jamming/spoofing/sinyal
kaybı senaryolarında) yalnızca üzerindeki sensörlerden (ivmeölçer, jiroskop,
manyetometre, barometre, hava hızı) konumunu (enlem/boylam/irtifa) tahmin eden
bir derin öğrenme modeli geliştirmektir.

Model, GPS'in mevcut olduğu dönemde eğitiliyor (GPS verisi sadece etiket/referans
olarak kullanılıyor), ama tahmin aşamasında hiçbir GNSS-kaynaklı veri girdi olarak
kullanılmıyor. Bu kısıt, `src/schema.py` içindeki `FORBIDDEN_SIGNALS` listesiyle ve
`src/preprocessing.py` içindeki `check_no_leakage()` sızıntı testiyle kod seviyesinde
garanti ediliyor.

## Kurulum

### 1. Python ortamı

Python 3.10+ ile test ettim. Sanal ortam oluşturup bağımlılıkları kuruyorum:

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install --upgrade pip
```

**Torch kurulumu ayrı**, çünkü CPU-only ve CUDA'lı sürümler farklı index'lerden geliyor:

```bash
# GPU yoksa (CPU-only önerilen .Bu projede eğitim Google Colab üzerinden A100 GPU ile yapıldı, yerelde yalnızca bu eğitimden gelen inference (çıkarım) var.)
pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cpu

# GPU varsa (CUDA otomatik algılanır):
pip install torch==2.4.1
```

Sonra kalan bağımlılıklar:

```bash
pip install -r requirements.txt
```

### 2. Yol ayarları

```bash
cp configs/paths.example.yaml configs/paths.yaml
```

Sonra `configs/paths.yaml` içindeki yolları kendi makinene göre düzenliyorum.

### 3. Veri

Ham `.ulg` uçuş dosyaları bu repoya dahil değil (toplam birkaç GB). İndirme
talimatları için `data/README.md`'ye bakıyorum.

### 4. Checkpoint

Nihai eğitilmiş model `checkpoints/gru_v2_clean_best.pt` Bu dosya boyut
nedeniyle repoya dahil değil (`.gitignore`'da), Drive/Colab'dan ayrıca indirip
`checkpoints/` klasörüne koyuyorum.

## Çalıştırma Sırası

```bash
# Tek bir uçuşu işleyip özet bilgi al (hızlı sağlık kontrolü)
python scripts/run_preprocess.py --flight data/px4_public/ORNEK.ulg

# Test setindeki tüm uçuşlarda toplu değerlendirme (Baseline-1/2 vs GRU)
python scripts/run_evaluate.py --checkpoint checkpoints/gru_v2_clean_best.pt

# Tek bir uçuş için gerçek zamanlı sistem demosu (TorchScript + hız ölçümü + replay)
python scripts/run_realtime_demo.py --flight data/px4_public/ORNEK.ulg --checkpoint checkpoints/gru_v2_clean_best.pt

# (Opsiyonel) Modeli sıfırdan eğitmek istersem — normalde GEREKMİYOR, checkpoint zaten hazır
python scripts/run_train.py --data-dir results/ --checkpoint-dir checkpoints/
```

## Proje Yapısı