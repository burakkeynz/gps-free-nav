"""
evaluate.py — GPS kesinti senaryosunu simüle etmek için kullandığım fonksiyonlar burada.

Bu dosyada 5 fonksiyon var, sırasıyla şunları yapıyorlar:
1. find_safe_t_cut: Uçuşun neresinde GPS'i "kesersem" gerçekçi bir senaryo olur, onu buluyorum.
2. baseline1_dead_reckoning: Sadece IMU'yu çift entegre ederek (klasik INS mantığı) saf ataletsel tahmin yapan kıyas modelim.
3. baseline2_airspeed_heading_dr: Hava hızı + yön bilgisini kullanan, biraz daha akıllı ikinci kıyas modelim.
4. predict_trajectory_gru: Asıl modelimin (GRU) kesinti sonrası rotayı nasıl tahmin ettiğini üreten fonksiyon.
5. enu_to_latlon: Tahmin ettiğim yerel ENU koordinatlarını, PDF'in istediği enlem/boylam/irtifa formatına geri çeviriyorum.
"""
import numpy as np
import pandas as pd
import torch
from pyproj import Transformer


def find_safe_t_cut(X_df, airspeed_threshold=5.0, safety_margin_sec=20, target_hz=20, fraction_fallback=0.30):
    """
    GPS kesintisini uçuşun neresinde başlatacağıma karar veriyorum.
    Mantığım şu: uçak havalandıktan (airspeed eşiği aşıldıktan) sonra 20 saniye
    daha bekliyorum ki kalkış/tırmanış gibi dengesiz bir fazda değil, seyir
    halindeyken kesinti başlasın. Eğer uçuş çok kısaysa ya da bu hesaplama
    uçuşun sonuna çok yaklaşıyorsa, güvenlik amacıyla uçuşun %30'una geri dönüyorum.
    """
    airspeed = X_df['airspeed'].values
    n_total = len(X_df)
    above_threshold = np.where(airspeed > airspeed_threshold)[0]
    if len(above_threshold) == 0:
        return int(n_total * fraction_fallback)
    first_flight_idx = above_threshold[0]
    safe_idx = first_flight_idx + int(safety_margin_sec * target_hz)
    if safe_idx + 30 * target_hz >= n_total:
        fallback_idx = int(n_total * fraction_fallback)
        return fallback_idx if fallback_idx > first_flight_idx else safe_idx
    return safe_idx


def baseline1_dead_reckoning(X_df, enu_df, t_cut_idx, target_hz=20):
    """
    Bu benim en basit kıyas modelim: klasik ataletsel seyrüsefer (dead reckoning).
    Sadece ivmeölçer verisini alıp, roll/pitch/yaw ile body eksenden ENU eksenine
    döndürüyorum, yerçekimini telafi ediyorum, sonra çift entegrasyon (ivme->hız->konum)
    yapıyorum. Herhangi bir öğrenme yok, saf fizik. Bunun amacı: modelimin (GRU)
    ne kadar iyi olduğunu gösterebilmek için "en kötü durumda ne olurdu" referansını vermek.

    Rotasyon matrisinde dikkat ettiğim nokta: R = Rz(yaw) @ Ry(pitch) @ Rx(roll) sırası
    kullanıyorum (standart havacılık body->NED dönüşümü). Bunu ahrs kütüphanesinin
    rpy2q+q2R fonksiyonlarıyla çapraz doğruladım, 10 saniyelik gerçek veride 0.000000m
    farkla aynı sonucu verdi.
    """
    dt = 1.0 / target_hz
    start_east = enu_df['east'].iloc[t_cut_idx]
    start_north = enu_df['north'].iloc[t_cut_idx]
    start_up = enu_df['up'].iloc[t_cut_idx]
    start_vel_east = enu_df['delta_east'].iloc[t_cut_idx]
    start_vel_north = enu_df['delta_north'].iloc[t_cut_idx]
    start_vel_up = enu_df['delta_up'].iloc[t_cut_idx]

    roll = X_df['imu_roll'].values[t_cut_idx:]
    pitch = X_df['imu_pitch'].values[t_cut_idx:]
    yaw = np.arctan2(X_df['imu_yaw_sin'].values[t_cut_idx:], X_df['imu_yaw_cos'].values[t_cut_idx:])
    acc_body = X_df[['imu_accel_x', 'imu_accel_y', 'imu_accel_z']].values[t_cut_idx:]

    n = len(acc_body)
    acc_enu = np.zeros((n, 3))
    for i in range(n):
        cr, sr = np.cos(roll[i]), np.sin(roll[i])
        cp, sp = np.cos(pitch[i]), np.sin(pitch[i])
        cy, sy = np.cos(yaw[i]), np.sin(yaw[i])
        Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
        Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
        Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
        R = Rz @ Ry @ Rx
        acc_ned = R @ acc_body[i]
        acc_ned[2] += 9.81  # yercekimi telafisi, NED uzerinde ENU'ya cevirmeden ONCE yapiyorum
        acc_enu[i] = [acc_ned[1], acc_ned[0], -acc_ned[2]]

    vel = np.zeros((n, 3)); pos = np.zeros((n, 3))
    vel[0] = [start_vel_east, start_vel_north, start_vel_up]
    pos[0] = [start_east, start_north, start_up]
    for i in range(1, n):
        vel[i] = vel[i-1] + acc_enu[i] * dt
        pos[i] = pos[i-1] + vel[i] * dt
    return pos[:, 0], pos[:, 1], pos[:, 2]


def baseline2_airspeed_heading_dr(X_df, enu_df, t_cut_idx, target_hz=20):
    """
    İkinci kıyas modelim, birinciden biraz daha akıllı: ham ivmeyi entegre etmek
    yerine doğrudan hava hızı (airspeed) büyüklüğünü ve yön (yaw) açısını kullanarak
    yatay hızı hesaplıyorum. İrtifa için ise barometrik basıncı standart atmosfer
    formülüyle (44330 katsayısı) yüksekliğe çeviriyorum. Bu, gerçek bir pilotun
    "hızım şu, yönüm bu, demek ki şuradayımdır" tahminine benziyor.
    """
    dt = 1.0 / target_hz
    start_east = enu_df['east'].iloc[t_cut_idx]
    start_north = enu_df['north'].iloc[t_cut_idx]
    start_up = enu_df['up'].iloc[t_cut_idx]
    airspeed = X_df['airspeed'].values[t_cut_idx:]
    yaw = np.arctan2(X_df['imu_yaw_sin'].values[t_cut_idx:], X_df['imu_yaw_cos'].values[t_cut_idx:])
    baro_pressure = X_df['baro_pressure'].values[t_cut_idx:]
    vel_east = airspeed * np.sin(yaw)
    vel_north = airspeed * np.cos(yaw)
    n = len(airspeed)
    pos_east = np.zeros(n); pos_north = np.zeros(n)
    pos_east[0] = start_east; pos_north[0] = start_north
    for i in range(1, n):
        pos_east[i] = pos_east[i-1] + vel_east[i] * dt
        pos_north[i] = pos_north[i-1] + vel_north[i] * dt
    P0 = baro_pressure[0]
    h_baro_relative = 44330 * (1 - (baro_pressure / P0) ** (1/5.255))
    pos_up = start_up + h_baro_relative
    return pos_east, pos_north, pos_up


def predict_trajectory_gru(model, X_df, enu_df, t_cut_idx, feature_names, norm_mean, norm_std,
                             window_size=200, stride=20, target_hz=20, device='cuda'):
    """
    Asıl modelimin (GRU) kesinti sonrası rotayı nasıl ürettiğini burada topluyorum.
    Mantık: t_cut_idx'ten itibaren her 1 saniyede (stride=20 örnek) bir, son 10
    saniyelik pencereyi modele veriyorum, modelden gelen [delta_e, delta_n, delta_u]
    tahminini önceki konuma ekleyerek (kümülatif toplama) rotayı adım adım inşa ediyorum.
    Bu, gerçek zamanlı bir sistemde de birebir aynı şekilde çalışacak mantık.
    """
    model.eval()
    start_east = enu_df['east'].iloc[t_cut_idx]
    start_north = enu_df['north'].iloc[t_cut_idx]
    start_up = enu_df['up'].iloc[t_cut_idx]
    feature_cols = [c for c in feature_names if c in X_df.columns]
    X_values = X_df[feature_cols].values
    n_total = len(X_df)
    positions = [(start_east, start_north, start_up)]
    timestamps = [t_cut_idx / target_hz]
    current_pos = np.array([start_east, start_north, start_up])
    idx = t_cut_idx
    while idx + stride <= n_total:
        window_start = idx - window_size + stride
        window_end = idx + stride
        if window_start < 0:
            idx += stride
            continue
        window_x = X_values[window_start:window_end]
        if np.isnan(window_x).any():
            idx += stride
            continue
        x_norm = (window_x - norm_mean) / norm_std
        x_tensor = torch.from_numpy(x_norm.T.astype(np.float32)).unsqueeze(0).to(device)
        with torch.no_grad():
            pred = model(x_tensor).cpu().numpy()[0]
        current_pos = current_pos + pred
        positions.append(tuple(current_pos))
        timestamps.append(window_end / target_hz)
        idx += stride
    positions = np.array(positions)
    return positions[:, 0], positions[:, 1], positions[:, 2], np.array(timestamps)


def enu_to_latlon(east, north, up, lat0, lon0, alt0):
    """
    Modelin (ya da baseline'ların) ürettiği yerel ENU koordinatlarını, PDF'in
    istediği nihai çıktı formatı olan gerçek enlem/boylam/irtifa'ya geri çeviriyorum.
    lat0/lon0/alt0, kesintinin başladığı andaki referans (son bilinen GPS) noktası.
    """
    transformer = Transformer.from_crs(
        f"+proj=tmerc +lat_0={lat0} +lon_0={lon0} +k=1 +x_0=0 +y_0=0 +ellps=WGS84 +units=m +no_defs",
        "EPSG:4979", always_xy=True
    )
    lon, lat = transformer.transform(east, north)
    alt = alt0 + up
    return lat, lon, altS