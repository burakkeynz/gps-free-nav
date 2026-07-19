# Hava Araçlarında GPS Kullanmadan Konum Tahmini

**Milli Teknoloji Akademisi — Yapay Zekâ Uzmanlık Programı Bitirme Projesi**

Bu proje, Milli Teknoloji Akademisi Yapay Zekâ Uzmanlık Programı kapsamında,  
mentör **Murat İşbilen** tarafından verilen **“Hava Araçlarında GPS Kullanmadan Konum Tahmini”** başlıklı bitirme projesi için geliştirilmiştir.

Projenin amacı; hava aracının GPS/GNSS sinyali bulunmadığında, örneğin sinyal karıştırma (*jamming*), sahte sinyal üretme (*spoofing*) veya sinyal kaybı senaryolarında, yalnızca araç üzerindeki sensörleri kullanarak konumunu tahmin eden bir derin öğrenme sistemi geliştirmektir.

Kullanılan temel sensörler:

- İvmeölçer
- Jiroskop
- Manyetometre
- Barometre
- Hava hızı sensörü

Sistem, hava aracının **enlem, boylam ve irtifa** bilgisini tahmin etmeyi amaçlamaktadır.

Modelin eğitimi sırasında GPS verisi yalnızca doğru cevabı göstermek amacıyla **etiket/referans** olarak kullanılmaktadır. Tahmin aşamasında ise hiçbir GPS/GNSS kaynaklı veri model girdilerine dahil edilmemektedir.

Bu kısıt:

- `src/schema.py` içerisindeki `FORBIDDEN_SIGNALS` listesiyle,
- `src/preprocessing.py` içerisindeki `check_no_leakage()` kontrolüyle

kod seviyesinde güvence altına alınmıştır.

## Bağlantılar

- **Teknik rapor:** `report/`
- **Canlı demo:** [Hugging Face Spaces — GPS-Free Navigation Demo](https://huggingface.co/spaces/burakkeynz/gps-free-nav-demo)
- **GitHub deposu:** [burakkeynz/gps-free-nav](https://github.com/burakkeynz/gps-free-nav)

---

## İçindekiler

- [Kurulum](#kurulum)
- [Veri ve Model Dosyaları](#veri-ve-model-dosyaları)
- [Çalıştırma Sırası](#çalıştırma-sırası)
- [Proje Yapısı](#proje-yapısı)
- [Girdi ve Çıktı Sözleşmesi](#girdi-ve-çıktı-sözleşmesi)
- [Model Mimarileri](#model-mimarileri)
- [Değerlendirme Senaryosu](#değerlendirme-senaryosu)
- [Sonuçların Özeti](#sonuçların-özeti)
- [Gerçek Zamanlı Çalışma](#gerçek-zamanlı-çalışma)
- [Ortam Notları](#ortam-notları)
- [Lisans ve Atıf](#lisans-ve-atıf)

---

# Kurulum

## 1. Depoyu klonlama

```bash
git clone https://github.com/burakkeynz/gps-free-nav.git
cd gps-free-nav
```

## 2. Python ortamını hazırlama

Proje **Python 3.10 ve üzeri** sürümlerle test edilmiştir.

### Linux / macOS

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
```

### Windows

```powershell
python -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
```

## 3. PyTorch kurulumu

PyTorch kurulumu, CPU ve CUDA sürümlerinin farklı paket kaynaklarından gelmesi nedeniyle ayrı yapılmaktadır.

### CPU kullanımı

Yerel makinede yalnızca çıkarım yapılacaksa CPU sürümü yeterlidir.

```bash
pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cpu
```

### CUDA destekli GPU kullanımı

CUDA destekli bir GPU bulunuyorsa standart PyTorch paketi kurulabilir.

```bash
pip install torch==2.4.1
```

> [!NOTE]
> Modellerin eğitimi Google Colab Pro+ üzerinde NVIDIA A100 GPU kullanılarak gerçekleştirilmiştir. Yerel kullanımda temel hedef, eğitilmiş modellerle çıkarım ve değerlendirme yapmaktır.

## 4. Diğer bağımlılıkları kurma

```bash
pip install -r requirements.txt
```

## 5. Yol ayarlarını oluşturma

Örnek yol yapılandırmasını kopyalayın:

```bash
cp configs/paths.example.yaml configs/paths.yaml
```

Windows PowerShell için:

```powershell
Copy-Item configs/paths.example.yaml configs/paths.yaml
```

Ardından `configs/paths.yaml` dosyasındaki yolları kendi sisteminize göre düzenleyin.

---

# Veri ve Model Dosyaları

## Ham uçuş verileri

Ham `.ulg` uçuş kayıtları, toplam boyutları birkaç gigabaytı bulduğu için GitHub deposuna dahil edilmemiştir.

Veri kaynakları, indirme adımları, lisans bilgileri ve tam atıflar için aşağıdaki dosyayı inceleyin:

```text
data/README.md
```

Projede kullanılan temel veri kaynakları:

1. **IDF_DS**  
   Sabit kanatlı İHA uçuşlarından oluşan akademik veri seti.

2. **PX4 Flight Review**  
   Halka açık PX4 uçuş kayıtları.

Ön işleme ve kalite kontrolü sonrasında toplam **266 gerçek uçuş** kullanılabilir durumda kalmıştır. Bu uçuşların **41 tanesi**, eğitim sırasında hiçbir şekilde kullanılmadan test kümesine ayrılmıştır.

## Eğitilmiş model dosyaları

Nihai GRU modeli:

```text
checkpoints/gru_v2_clean_best.pt
```

Karşılaştırma modelleri:

```text
checkpoints/tcn_best.pt
checkpoints/transformer_best.pt
```

Checkpoint dosyaları boyutları nedeniyle depoya dahil edilmemiş ve `.gitignore` içerisinde hariç tutulmuştur. Kullanımdan önce Drive veya Colab ortamından indirilerek `checkpoints/` klasörüne yerleştirilmelidir.

Beklenen klasör yapısı:

```text
checkpoints/
├── gru_v2_clean_best.pt
├── tcn_best.pt
└── transformer_best.pt
```

---

# Çalıştırma Sırası

## 1. Tek bir uçuşu ön işleme

Tek bir uçuş kaydını işlemek ve veri kalitesini hızlıca kontrol etmek için:

```bash
python scripts/run_preprocess.py \
  --flight data/px4_public/ORNEK.ulg
```

Windows PowerShell:

```powershell
python scripts/run_preprocess.py `
  --flight data/px4_public/ORNEK.ulg
```

Bu işlem genel olarak:

- ULog dosyasını yükler,
- sensör alanlarını standartlaştırır,
- eksik verileri yönetir,
- sensörleri 20 Hz zaman ekseninde eşler,
- fiziksel aykırı değerleri sınırlar,
- Madgwick filtresiyle yönelim bilgisini hesaplar,
- GPS/GNSS veri sızıntısı kontrolünü çalıştırır,
- işlenen uçuşla ilgili özet bilgiler üretir.

## 2. Test kümesinde toplu değerlendirme

Baseline yöntemlerini ve üç derin öğrenme modelini tüm test uçuşlarında karşılaştırmak için:

```bash
python scripts/run_evaluate.py \
  --checkpoint checkpoints/gru_v2_clean_best.pt
```

Değerlendirme sırasında aşağıdaki yöntemler karşılaştırılır:

- Baseline-1: İvmeölçer entegrasyonu
- Baseline-2: Hava hızı ve yön bilgisine dayalı kestirim
- Conv1D + BiGRU
- TCN
- Transformer

## 3. Gerçek zamanlı sistem demosu

Tek bir uçuş için TorchScript dönüşümü, çıkarım süresi ölçümü ve 20 Hz yeniden oynatma testi:

```bash
python scripts/run_realtime_demo.py \
  --flight data/px4_public/ORNEK.ulg \
  --checkpoint checkpoints/gru_v2_clean_best.pt
```

## 4. Modeli sıfırdan eğitme

Eğitilmiş checkpoint mevcutsa bu adım normal kullanım için gerekli değildir.

```bash
python scripts/run_train.py \
  --data-dir results/ \
  --checkpoint-dir checkpoints/
```

---

# Proje Yapısı

```text
gps-free-nav/
├── README.md
├── requirements.txt
├── .gitignore
│
├── configs/
│   ├── paths.example.yaml
│   └── paths.yaml
│
├── src/
│   ├── schema.py
│   ├── loaders.py
│   ├── preprocessing.py
│   ├── pipeline.py
│   ├── datasets.py
│   ├── models.py
│   ├── train.py
│   └── evaluate.py
│
├── scripts/
│   ├── run_preprocess.py
│   ├── run_train.py
│   ├── run_evaluate.py
│   └── run_realtime_demo.py
│
├── notebooks/
│   └── gps_free_nav_final.ipynb
│
├── checkpoints/
│   ├── gru_v2_clean_best.pt
│   ├── tcn_best.pt
│   └── transformer_best.pt
│
├── results/
│   ├── splits.json
│   ├── norm_stats.json
│   ├── dataset_train.npz
│   ├── dataset_val.npz
│   ├── dataset_test.npz
│   ├── five_model_comparison_final.csv
│   └── eda/
│
├── report/
│   └── ...
│
└── data/
    └── README.md
```

## Dosya ve klasör açıklamaları

### Kök dizin

| Dosya | Açıklama |
|---|---|
| `README.md` | Projenin genel açıklaması ve kullanım talimatları |
| `requirements.txt` | Sabitlenmiş Python bağımlılıkları |
| `.gitignore` | Ham veri, checkpoint, sanal ortam ve kullanıcıya özel dosyaları hariç tutar |

### `configs/`

| Dosya | Açıklama |
|---|---|
| `paths.example.yaml` | Örnek yol yapılandırması |
| `paths.yaml` | Kullanıcının yerel yollarını içerir; repoya dahil edilmez |

### `src/`

| Dosya | Açıklama |
|---|---|
| `schema.py` | `PX4_ULOG_SCHEMA`, `INPUT_SIGNALS`, `FORBIDDEN_SIGNALS` ve `ACCEL_FLIP_SIGN` tanımları |
| `loaders.py` | PX4 ULog yükleme ve sütun standartlaştırma işlemleri |
| `preprocessing.py` | Eksik veri yönetimi, Madgwick filtresi, yeniden örnekleme, fiziksel sınırlar ve sızıntı kontrolü |
| `pipeline.py` | Uçuş işleme hattı, pencere üretimi ve `COMMON_FEATURE_COLS` tanımı |
| `datasets.py` | `FlightWindowDataset` veri kümesi sınıfı ve normalizasyon işlemleri |
| `models.py` | GRU, TCN ve Transformer modelleri ile `WeightedHuberLoss` |
| `train.py` | Eğitim döngüsü, epoch yönetimi, checkpoint ve geçmiş kayıtları |
| `evaluate.py` | GPS kesinti senaryosu, baseline yöntemleri, rota üretimi ve değerlendirme metrikleri |

### `scripts/`

| Dosya | Açıklama |
|---|---|
| `run_preprocess.py` | Tek uçuş için ön işleme ve sağlık kontrolü |
| `run_train.py` | Modeli sıfırdan eğitme |
| `run_evaluate.py` | Test kümesinde toplu değerlendirme |
| `run_realtime_demo.py` | TorchScript, çıkarım süresi ve 20 Hz yeniden oynatma testi |

### `notebooks/`

| Dosya | Açıklama |
|---|---|
| `gps_free_nav_final.ipynb` | Faz 0–8 ve ek deneyleri içeren uçtan uca notebook |

### `checkpoints/`

| Dosya | Açıklama |
|---|---|
| `gru_v2_clean_best.pt` | Nihai ana model; epoch 57, doğrulama kaybı 0.9187 |
| `tcn_best.pt` | TCN karşılaştırma modeli |
| `transformer_best.pt` | Transformer karşılaştırma modeli |

### `results/`

| Dosya | Açıklama |
|---|---|
| `splits.json` | Uçuş bazlı eğitim, doğrulama ve test ayrımı |
| `norm_stats.json` | Yalnızca eğitim kümesinden hesaplanan ortalama ve standart sapmalar |
| `dataset_train.npz` | Eğitim pencereleri ve yer değiştirme etiketleri |
| `dataset_val.npz` | Doğrulama pencereleri ve etiketleri |
| `dataset_test.npz` | Test pencereleri ve etiketleri |
| `five_model_comparison_final.csv` | Beş yöntem ve dört kesinti süresi için karşılaştırma sonuçları |
| `eda/` | Kayıp eğrileri, rota grafikleri ve hata analizleri |

---

# Girdi ve Çıktı Sözleşmesi

## Model girdisi

Modelin girdisi:

```text
19 sensör kanalı × 200 zaman adımı
```

Bu yapı, 20 Hz örnekleme frekansında 10 saniyelik bir pencereye karşılık gelir:

```text
10 saniye × 20 Hz = 200 zaman adımı
```

Kanal sırası `src/pipeline.py` içerisindeki `COMMON_FEATURE_COLS` değişkeninde sabitlenmiştir.

> [!IMPORTANT]
> Model eğitim sırasında belirli bir kanal sırasıyla eğitildiği için çıkarım aşamasında da aynı sıra korunmalıdır. Kanal sırasının değişmesi, boyutlar aynı kalsa bile hatalı tahminlere yol açabilir.

## Model çıktısı

Modelin çıktısı:

```text
[delta_east, delta_north, delta_up]
```

Bu değerler, hava aracının bir saniye içerisindeki yer değiştirmesini metre cinsinden ifade eder.

| Çıktı | Açıklama |
|---|---|
| `delta_east` | Doğu yönündeki yer değiştirme |
| `delta_north` | Kuzey yönündeki yer değiştirme |
| `delta_up` | Dikey yöndeki yer değiştirme |

Model doğrudan mutlak enlem, boylam veya irtifa üretmez.

GPS kesintisinin başladığı andaki son güvenilir konum başlangıç noktası olarak alınır. Ardışık yer değiştirme tahminleri kümülatif olarak toplanarak ENU koordinat sisteminde rota oluşturulur. Daha sonra `enu_to_latlon()` fonksiyonu kullanılarak bu rota enlem, boylam ve irtifa değerlerine dönüştürülür.

## GPS/GNSS yasağı

Aşağıdaki bilgi gruplarının model girdilerine alınması yasaktır:

- GPS enlem, boylam ve irtifa bilgileri
- GPS tabanlı hız bilgileri
- PX4 tarafından GPS ile birleştirilmiş `vehicle_local_position` kestirimleri
- PX4 tarafından GPS ile birleştirilmiş `vehicle_global_position` kestirimleri
- Diğer GNSS veya EKF-füzyonlu konum ve hız alanları

Yasaklı sinyaller `FORBIDDEN_SIGNALS` içerisinde tanımlanır ve her çalıştırmada `check_no_leakage()` tarafından kontrol edilir.

---

# Model Mimarileri

Projede üç farklı derin öğrenme mimarisi karşılaştırılmıştır.

## 1. Conv1D + Çift Yönlü GRU

Ana model, iki temel bölümden oluşur:

1. Conv1D katmanlarıyla sensör sinyallerindeki kısa süreli yerel örüntülerin çıkarılması
2. Çift yönlü GRU katmanlarıyla zamansal ilişkilerin modellenmesi

Nihai ana model yaklaşık **489 bin eğitilebilir parametreye** sahiptir.

## 2. Temporal Convolutional Network

TCN modeli, genişleyen evrişimler aracılığıyla uzun zaman aralıklarını kapsayan ilişkileri öğrenir.

Model, GRU mimarisiyle adil biçimde karşılaştırılabilmesi amacıyla benzer parametre bütçesiyle hazırlanmıştır.

## 3. Transformer

Transformer modeli, sensör penceresinin farklı zaman noktaları arasındaki ilişkileri öz-dikkat mekanizmasıyla öğrenir.

Üç model de:

- Aynı uçuş bölünmeleriyle,
- aynı normalizasyon değerleriyle,
- aynı kayıp fonksiyonuyla,
- benzer parametre bütçeleriyle,
- aynı değerlendirme senaryolarıyla

eğitilmiş ve karşılaştırılmıştır.

---

# Değerlendirme Senaryosu

Veri kümesi pencere bazında değil, **uçuş bazında** eğitim, doğrulama ve test kümelerine ayrılmıştır.

Bu sayede aynı uçuşun farklı parçalarının hem eğitim hem de test kümelerinde bulunması engellenmiştir.

Nihai veri ayrımından yaklaşık olarak:

- **110 bin eğitim penceresi**
- **19 bin doğrulama penceresi**
- **41 tamamen bağımsız test uçuşu**

elde edilmiştir.

Test sırasında her uçuş için güvenli bir GPS kesinti anı belirlenir. Bu andan sonra model, son bilinen GPS konumundan başlayarak yalnızca GPS dışındaki sensörlerden yararlanır.

Aşağıdaki GPS kesinti süreleri değerlendirilmiştir:

- 30 saniye
- 60 saniye
- 120 saniye
- 300 saniye

## Referans yöntemler

### Baseline-1

İvmeölçer verisinin entegrasyonuna dayalı klasik ataletsel kestirim yöntemidir.

Bu yöntem, sensör ofsetleri ve küçük ivme hatalarının zamanla iki kez entegre edilmesi nedeniyle hızlı biçimde sürüklenmektedir.

### Baseline-2

Hava hızı ve araç yönelimi bilgisinden yararlanan daha güçlü fizik tabanlı referans yöntemidir.

Bu yöntem özellikle barometrik irtifa kestiriminde derin öğrenme modellerinden daha başarılı sonuç vermiştir.

---

# Sonuçların Özeti

Aşağıdaki tablo, **41 test uçuşu** üzerindeki medyan yatay konum hatalarını göstermektedir.

| GPS kesinti süresi | Baseline-1 | Baseline-2 | GRU | TCN | Transformer |
|---:|---:|---:|---:|---:|---:|
| 30 saniye | 477.6 m | 146.8 m | 39.6 m | **37.0 m** | 38.1 m |
| 60 saniye | 1771.1 m | 260.4 m | **61.2 m** | 72.4 m | 68.3 m |
| 120 saniye | 4408.6 m | 385.6 m | **105.3 m** | 154.0 m | 148.3 m |
| 300 saniye | 15065.3 m | 720.0 m | 281.2 m | 317.8 m | **258.9 m** |
| **Ortalama** | 5430.7 m | 378.2 m | **121.8 m** | 145.3 m | 128.4 m |

## Temel bulgular

- Tek bir mimari bütün kesinti sürelerinde en iyi sonucu vermemiştir.
- TCN, 30 saniyelik kısa kesintide en düşük yatay hatayı üretmiştir.
- Transformer, 300 saniyelik uzun kesintide en düşük yatay hatayı üretmiştir.
- Dört sürenin ortalamasında en düşük hata GRU modeline aittir.
- GRU modeli, Baseline-1'e göre 30 saniyede yaklaşık 12 kat daha düşük hata üretmiştir.
- GRU modeli, Baseline-1'e göre 300 saniyede yaklaşık 53 kat daha düşük hata üretmiştir.
- Öğrenilmiş modeller, yatay konumda Baseline-2'den belirgin biçimde daha başarılıdır.
- Dikey konumda ise barometreye dayalı Baseline-2, üç öğrenilmiş modelden de daha düşük hata üretmiştir.

Dikey ve yatay konumun farklı fiziksel özelliklere sahip olması nedeniyle bu sonuç beklenebilir:

- İrtifa, barometrik basınçtan doğrudan ve güçlü bir fiziksel ilişkiyle hesaplanabilir.
- Yatay konum ise herhangi bir sensörden doğrudan okunamaz ve dolaylı hareket örüntülerinden tahmin edilmelidir.

Bu nedenle projenin önemli sonuçlarından biri, gelecekteki en güçlü sistemin derin öğrenme ile fizik tabanlı yöntemleri birlikte kullanan hibrit bir yapı olması gerektiğidir.

---

# Gerçek Zamanlı Çalışma

Nihai model TorchScript formatına dönüştürülmüş ve standart bir işlemci üzerinde test edilmiştir.

Ortalama tek pencere çıkarım süresi:

```text
8 ms
```

20 Hz çalışan gerçek zamanlı bir sistemde kullanılabilir süre bütçesi:

```text
50 ms
```

Dolayısıyla model, gerekli zaman bütçesinin yaklaşık altıda biri içerisinde tahmin üretebilmektedir.

Bu sonuç, modelin özel bir GPU olmadan da gerçek zamanlı çalıştırılabileceğini göstermektedir.

Canlı arayüz üzerinden:

- 41 test uçuşundan biri seçilebilir,
- GRU, TCN ve Transformer modelleri karşılaştırılabilir,
- gerçek ve tahmin edilen rotalar görüntülenebilir,
- yatay ve dikey hata grafikleri incelenebilir.

**Demo:** [https://huggingface.co/spaces/burakkeynz/gps-free-nav-demo](https://huggingface.co/spaces/burakkeynz/gps-free-nav-demo)

---

# Ortam Notları

Geliştirme ve eğitim çalışmaları **Google Colab Pro+** üzerinde, **NVIDIA A100 GPU** kullanılarak gerçekleştirilmiştir.

Yerel makinede temel hedef:

- ön işleme,
- eğitilmiş modellerle çıkarım,
- test kümesi değerlendirmesi,
- TorchScript performans ölçümü,
- uçuş yeniden oynatma

işlemleridir.

Colab oturumlarının kesilme riskine karşı eğitim döngüsü:

- her epoch sonunda checkpoint kaydeder,
- eğitim geçmişini saklar,
- Google Drive'a çıktı yazar,
- mevcut checkpoint üzerinden eğitime devam edebilir.

---

# Lisans ve Atıf

Kod, bu GitHub deposu altında sunulmaktadır.

IDF_DS veri seti **CC BY 4.0** lisansı altında yayımlanmıştır. Veri setinin kullanılması durumunda orijinal çalışmaya atıf yapılması gerekmektedir.

## IDF_DS atfı

```text
García Gascón (2025).
IDF_DS.
Zenodo.
https://doi.org/10.5281/zenodo.16992976
```

Tam kaynakça ve kullanılan çalışmaların ayrıntılı atıfları teknik raporun kaynakça bölümünde bulunmaktadır.

---

## Projenin Kısa Özeti

Bu çalışma:

- GPS/GNSS verisini tahmin girdisi olarak kullanmadan konum kestirimi yapmaktadır.
- Gerçek sabit kanatlı uçuş kayıtlarından yararlanmaktadır.
- Veri sızıntısını kod seviyesinde otomatik olarak denetlemektedir.
- GRU, TCN ve Transformer mimarilerini adil koşullarda karşılaştırmaktadır.
- 30, 60, 120 ve 300 saniyelik GPS kesinti senaryolarını değerlendirmektedir.
- Yatay konumda derin öğrenme modellerinin klasik yöntemlerden üstün olduğunu göstermektedir.
- Dikey konumda fizik tabanlı barometrik yöntemin daha başarılı olduğunu ortaya koymaktadır.
- Standart işlemci üzerinde gerçek zamanlı çalışabilmektedir.
- Sonuçları herkese açık bir Hugging Face arayüzünde sunmaktadır.

---


