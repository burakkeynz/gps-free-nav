"""
pipeline.py — Bu dosyada tüm uçuş veri işleme adımlarını uçtan uca birbirine bağlıyorum: 
veriyi yükleme, eksik verileri yönetme, yönelim (attitude) tahmini yapma, 
yeniden örnekleme (resample), veri sızıntı testinden geçirme ve son olarak ENU/delta etiketlerini oluşturma.
Proje: Hava Araçlarında GPS Kullanmadan Konum Tahmini
"""
import numpy as np
import pandas as pd
import loaders
import preprocessing


def process_flight(source, filepath=None, flight_dir=None, flight_name=None):
    """
    Tek bir uçuşu alıp ham veriden başlayarak 20Hz'lik model girişlerine (X_df) ve 
    etiketlere (enu_df) kadar tamamen işliyorum.

    'source' parametresi "px4" veya "alfa" olabiliyor:
    Eğer px4 ise 'filepath' vermem gerekiyor,
    Eğer alfa ise 'flight_dir' ve 'flight_name' belirtmem gerekiyor.

    Dönüş olarak:
        X_df: Modele vereceğim giriş sinyalleri (IMU, manyetometre, barometre, hava hızı, yönelim açıları). Bunları 20Hz'e hizalıyor ve sızıntı testinden geçiriyorum.
        enu_df: Modelin tahmin etmesini beklediğim etiketler (LABEL) - Doğu/Kuzey/Yukarı pozisyonları ve bunlardaki değişimler (delta), yine 20Hz.
        meta: Uçuşun süresi, sabit kanat oranı, veri kesinti noktaları (split_points) gibi meta veriler.
    """
    if source == "px4":
        inputs, labels, meta = loaders.load_px4_ulog(filepath)
    elif source == "alfa":
        inputs, labels, meta = loaders.load_alfa_csv(flight_dir, flight_name)
    else:
        raise ValueError(f"Bilinmeyen kaynak: {source}")

    # Sensörlerde oluşan, fiziksel olarak imkansız ani sıçramaları (spike) temizliyorum (hava hızı, manyetometre ve barometre için).
    for sig in ['airspeed', 'mag', 'baro']:
        if sig in inputs:
            inputs[sig] = preprocessing.clip_physical_outliers(inputs[sig])

    inputs_flagged, split_points = preprocessing.handle_missing_data(inputs)

    attitude = preprocessing.compute_attitude_madgwick(
        inputs_flagged['imu'], inputs_flagged.get('mag'), source=source
    )
    imu_with_attitude = inputs_flagged['imu'].copy().reset_index(drop=True)
    imu_with_attitude['roll'] = attitude['roll'].values
    imu_with_attitude['pitch'] = attitude['pitch'].values
    imu_with_attitude['yaw_sin'] = attitude['yaw_sin'].values
    imu_with_attitude['yaw_cos'] = attitude['yaw_cos'].values
    inputs_flagged['imu'] = imu_with_attitude

    X_df, Y_df = preprocessing.resample_20hz(inputs_flagged, labels)

    preprocessing.check_no_leakage(X_df)

    enu_df = None
    if Y_df is not None and 'lat' in Y_df.columns:
        enu_df = preprocessing.gps_to_enu_delta(Y_df)

    meta['split_points'] = split_points
    meta['n_rows'] = len(X_df)

    return X_df, enu_df, meta


# Elimdeki üç farklı veri kaynağında (idf_ds, px4_public, alfa) kesin olarak ORTAK bulunan kolonları burada tanımlıyorum.
# ALFA veri setinde 'baro_alt' ve 'airspeed_indicated' doğrudan yok (farklı isimlerle türetilmiş), 
# bu yüzden model eğitiminde kaynaklar arası boyut tutarsızlığı yaşamamak için sadece ortak kesişimi alıyorum. 
# 'baro_pressure' (ham basınç) her kaynakta bulunduğundan, barometre verisini modele sağlama ihtiyacımı bu şekilde karşılıyorum.
COMMON_FEATURE_COLS = [
    'airspeed', 'airspeed_is_imputed', 'baro_is_imputed', 'baro_pressure',
    'imu_accel_x', 'imu_accel_y', 'imu_accel_z',
    'imu_gyro_x', 'imu_gyro_y', 'imu_gyro_z', 'imu_is_imputed',
    'imu_pitch', 'imu_roll', 'imu_yaw_cos', 'imu_yaw_sin',
    'mag_is_imputed', 'mag_x', 'mag_y', 'mag_z',
]


def create_windows(X_df, enu_df, window_sec=10, stride_sec=1, target_hz=20):
    """
    Modelin zaman serisi tahmini yapabilmesi için X_df ve enu_df verilerinden kayan pencereler (sliding windows) üretiyorum.
    Kaynaklar arası tutarlılığı bozmamak adına sadece yukarıda tanımladığım ortak kolonları (COMMON_FEATURE_COLS) kullanıyorum.
    Eğer bir pencere içinde NaN (eksik) değer varsa (örneğin sensör kesintisinin olduğu bir bölgeyse) o pencereyi 
    otomatik olarak atlıyorum, böylece dosyanın sağlam kalan diğer kısımlarını ziyan etmemiş oluyorum.

    Return olarak:
        windows_X: Modele girecek olan (pencere_sayısı, pencere_boyutu, özellik_sayısı) şeklindeki matris.
        windows_Y: Modele hedef olarak vereceğim (pencere_sayısı, 3) şeklindeki matris [delta_east, delta_north, delta_up].
    """
    window_size = int(window_sec * target_hz)
    stride = int(stride_sec * target_hz)

    feature_cols = [c for c in COMMON_FEATURE_COLS if c in X_df.columns]
    X_values = X_df[feature_cols].values

    enu_aligned = enu_df.set_index('t_sec').reindex(X_df['t_sec'], method='nearest')

    windows_X = []
    windows_Y = []

    n_samples = len(X_df)
    for start_idx in range(0, n_samples - window_size, stride):
        end_idx = start_idx + window_size
        window_x = X_values[start_idx:end_idx]

        if np.isnan(window_x).any():
            continue

        label_row = enu_aligned.iloc[end_idx - 1]
        delta = [label_row.get('delta_east'), label_row.get('delta_north'), label_row.get('delta_up')]

        if any(pd.isna(d) for d in delta):
            continue

        windows_X.append(window_x)
        windows_Y.append(delta)

    return np.array(windows_X), np.array(windows_Y)