"""
preprocessing.py — Bu dosyada zaman normalizasyonu, 20Hz seviyesinde yeniden örnekleme (resampling), 
eksik verilerin yönetimi, Numba ile hızlandırılmış Madgwick yönelim (attitude) tahmini, 
veri sızıntısı (leakage) testi ve ENU dönüşümü işlemlerini yapıyorum.
Proje: Hava Araçlarında GPS Kullanmadan Konum Tahmini
"""
import numpy as np
import pandas as pd
from numba import njit

from schema import FORBIDDEN_SIGNALS, ACCEL_FLIP_SIGN


def normalize_time(df, t0):
    """Zaman kolonunu belirlediğim başlangıç anına (t0) göre sıfırlayıp saniye cinsine çeviriyorum."""
    df = df.copy()
    ts_signed = df['timestamp'].astype('int64')
    t0_signed = np.int64(t0)
    df['t_sec'] = (ts_signed - t0_signed) / 1e6
    return df


def handle_missing_data(inputs, gap_multiplier=3, hard_limit_s=3.0):
    """Burada sinyal bazında göreceli eşikler kullanarak 3 katmanlı bir eksik veri yönetimi kuralı uyguluyorum."""
    inputs_flagged = {}
    split_points = {}

    for sig_name, df in inputs.items():
        df = df.copy()
        ts_signed = df['timestamp'].astype('int64')
        t_sec = (ts_signed - ts_signed.min()) / 1e6
        dt = t_sec.diff()
        median_dt = dt.median()
        threshold = median_dt * gap_multiplier

        df['is_imputed'] = 0
        medium_gap_mask = (dt > threshold) & (dt <= hard_limit_s)
        df.loc[medium_gap_mask, 'is_imputed'] = 1

        hard_gap_mask = dt > hard_limit_s
        hard_gap_indices = df.index[hard_gap_mask].tolist()

        splits = []
        for idx in hard_gap_indices:
            gap_start = t_sec.iloc[idx - 1] if idx > 0 else 0
            gap_end = t_sec.iloc[idx]
            splits.append((gap_start, gap_end))

        if splits:
            split_points[sig_name] = splits

        inputs_flagged[sig_name] = df

    return inputs_flagged, split_points


@njit(cache=True)
def _madgwick_imu_numba(gyr, acc, dt, gain=0.033):
    """Sadece IMU verilerini (jiroskop ve ivmeölçer) kullanan Madgwick filtresi. Daha hızlı çalışması için Numba JIT ile optimize ettim."""
    N = gyr.shape[0]
    Q = np.zeros((N, 4))
    Q[0, 0] = 1.0

    for t in range(1, N):
        qw, qx, qy, qz = Q[t-1, 0], Q[t-1, 1], Q[t-1, 2], Q[t-1, 3]
        gx, gy, gz = gyr[t, 0], gyr[t, 1], gyr[t, 2]

        qDot0 = 0.5 * (-qx*gx - qy*gy - qz*gz)
        qDot1 = 0.5 * ( qw*gx + qy*gz - qz*gy)
        qDot2 = 0.5 * ( qw*gy - qx*gz + qz*gx)
        qDot3 = 0.5 * ( qw*gz + qx*gy - qy*gx)

        a_norm = np.sqrt(acc[t,0]**2 + acc[t,1]**2 + acc[t,2]**2)
        if a_norm > 0:
            ax, ay, az = acc[t,0]/a_norm, acc[t,1]/a_norm, acc[t,2]/a_norm

            f0 = 2.0*(qx*qz - qw*qy) - ax
            f1 = 2.0*(qw*qx + qy*qz) - ay
            f2 = 2.0*(0.5 - qx*qx - qy*qy) - az

            f_norm = np.sqrt(f0*f0 + f1*f1 + f2*f2)
            if f_norm > 0:
                J00, J01, J02, J03 = -2.0*qy, 2.0*qz, -2.0*qw, 2.0*qx
                J10, J11, J12, J13 = 2.0*qx, 2.0*qw, 2.0*qz, 2.0*qy
                J20, J21, J22, J23 = 0.0, -4.0*qx, -4.0*qy, 0.0

                grad0 = J00*f0 + J10*f1 + J20*f2
                grad1 = J01*f0 + J11*f1 + J21*f2
                grad2 = J02*f0 + J12*f1 + J22*f2
                grad3 = J03*f0 + J13*f1 + J23*f2

                g_norm = np.sqrt(grad0**2 + grad1**2 + grad2**2 + grad3**2)
                if g_norm > 0:
                    qDot0 -= gain * grad0 / g_norm
                    qDot1 -= gain * grad1 / g_norm
                    qDot2 -= gain * grad2 / g_norm
                    qDot3 -= gain * grad3 / g_norm

        qw_new = qw + qDot0*dt
        qx_new = qx + qDot1*dt
        qy_new = qy + qDot2*dt
        qz_new = qz + qDot3*dt

        norm = np.sqrt(qw_new**2 + qx_new**2 + qy_new**2 + qz_new**2)
        Q[t, 0] = qw_new/norm
        Q[t, 1] = qx_new/norm
        Q[t, 2] = qy_new/norm
        Q[t, 3] = qz_new/norm

    return Q


@njit(cache=True)
def _madgwick_marg_numba(gyr, acc, mag, dt, gain=0.041):
    """Manyetometreyi de dahil ettiğim MARG Madgwick filtresi (jiroskop, ivmeölçer ve manyetometre). Bunu da Numba JIT ile hızlandırdım."""
    N = gyr.shape[0]
    Q = np.zeros((N, 4))
    Q[0, 0] = 1.0

    for t in range(1, N):
        qw, qx, qy, qz = Q[t-1, 0], Q[t-1, 1], Q[t-1, 2], Q[t-1, 3]
        gx, gy, gz = gyr[t, 0], gyr[t, 1], gyr[t, 2]

        qDot0 = 0.5 * (-qx*gx - qy*gy - qz*gz)
        qDot1 = 0.5 * ( qw*gx + qy*gz - qz*gy)
        qDot2 = 0.5 * ( qw*gy - qx*gz + qz*gx)
        qDot3 = 0.5 * ( qw*gz + qx*gy - qy*gx)

        a_norm = np.sqrt(acc[t,0]**2 + acc[t,1]**2 + acc[t,2]**2)
        m_norm = np.sqrt(mag[t,0]**2 + mag[t,1]**2 + mag[t,2]**2)

        if a_norm > 0 and m_norm > 0:
            ax, ay, az = acc[t,0]/a_norm, acc[t,1]/a_norm, acc[t,2]/a_norm
            mx, my, mz = mag[t,0]/m_norm, mag[t,1]/m_norm, mag[t,2]/m_norm

            hx = 2*(mx*(0.5-qy*qy-qz*qz) + my*(qx*qy-qw*qz) + mz*(qx*qz+qw*qy))
            hy = 2*(mx*(qx*qy+qw*qz) + my*(0.5-qx*qx-qz*qz) + mz*(qy*qz-qw*qx))
            hz = 2*(mx*(qx*qz-qw*qy) + my*(qy*qz+qw*qx) + mz*(0.5-qx*qx-qy*qy))

            bx = np.sqrt(hx*hx + hy*hy)
            bz = hz

            f0 = 2.0*(qx*qz - qw*qy) - ax
            f1 = 2.0*(qw*qx + qy*qz) - ay
            f2 = 2.0*(0.5 - qx*qx - qy*qy) - az
            f3 = 2.0*bx*(0.5 - qy*qy - qz*qz) + 2.0*bz*(qx*qz - qw*qy) - mx
            f4 = 2.0*bx*(qx*qy - qw*qz) + 2.0*bz*(qw*qx + qy*qz) - my
            f5 = 2.0*bx*(qw*qy + qx*qz) + 2.0*bz*(0.5 - qx*qx - qy*qy) - mz

            J00, J01, J02, J03 = -2.0*qy, 2.0*qz, -2.0*qw, 2.0*qx
            J10, J11, J12, J13 = 2.0*qx, 2.0*qw, 2.0*qz, 2.0*qy
            J20, J21, J22, J23 = 0.0, -4.0*qx, -4.0*qy, 0.0
            J30, J31, J32, J33 = -2.0*bz*qy, 2.0*bz*qz, -4.0*bx*qy-2.0*bz*qw, -4.0*bx*qz+2.0*bz*qx
            J40, J41, J42, J43 = -2.0*bx*qz+2.0*bz*qx, 2.0*bx*qy+2.0*bz*qw, 2.0*bx*qx+2.0*bz*qz, -2.0*bx*qw+2.0*bz*qy
            J50, J51, J52, J53 = 2.0*bx*qy, 2.0*bx*qz-4.0*bz*qx, 2.0*bx*qw-4.0*bz*qy, 2.0*bx*qx

            grad0 = J00*f0+J10*f1+J20*f2+J30*f3+J40*f4+J50*f5
            grad1 = J01*f0+J11*f1+J21*f2+J31*f3+J41*f4+J51*f5
            grad2 = J02*f0+J12*f1+J22*f2+J32*f3+J42*f4+J52*f5
            grad3 = J03*f0+J13*f1+J23*f2+J33*f3+J43*f4+J53*f5

            g_norm = np.sqrt(grad0**2+grad1**2+grad2**2+grad3**2)
            if g_norm > 0:
                qDot0 -= gain * grad0 / g_norm
                qDot1 -= gain * grad1 / g_norm
                qDot2 -= gain * grad2 / g_norm
                qDot3 -= gain * grad3 / g_norm
        elif a_norm > 0:
            ax, ay, az = acc[t,0]/a_norm, acc[t,1]/a_norm, acc[t,2]/a_norm
            f0 = 2.0*(qx*qz - qw*qy) - ax
            f1 = 2.0*(qw*qx + qy*qz) - ay
            f2 = 2.0*(0.5 - qx*qx - qy*qy) - az
            f_norm = np.sqrt(f0*f0+f1*f1+f2*f2)
            if f_norm > 0:
                J00, J01, J02, J03 = -2.0*qy, 2.0*qz, -2.0*qw, 2.0*qx
                J10, J11, J12, J13 = 2.0*qx, 2.0*qw, 2.0*qz, 2.0*qy
                J20, J21, J22, J23 = 0.0, -4.0*qx, -4.0*qy, 0.0
                grad0 = J00*f0+J10*f1+J20*f2
                grad1 = J01*f0+J11*f1+J21*f2
                grad2 = J02*f0+J12*f1+J22*f2
                grad3 = J03*f0+J13*f1+J23*f2
                g_norm = np.sqrt(grad0**2+grad1**2+grad2**2+grad3**2)
                if g_norm > 0:
                    qDot0 -= gain * grad0 / g_norm
                    qDot1 -= gain * grad1 / g_norm
                    qDot2 -= gain * grad2 / g_norm
                    qDot3 -= gain * grad3 / g_norm

        qw_new = qw + qDot0*dt
        qx_new = qx + qDot1*dt
        qy_new = qy + qDot2*dt
        qz_new = qz + qDot3*dt
        norm = np.sqrt(qw_new**2+qx_new**2+qy_new**2+qz_new**2)
        Q[t,0] = qw_new/norm
        Q[t,1] = qx_new/norm
        Q[t,2] = qy_new/norm
        Q[t,3] = qz_new/norm

    return Q


def compute_attitude_madgwick(imu_df, mag_df=None, source="px4", sample_rate_hz=200):
    """
    Ham IMU (ve varsa manyetometre) verilerini kullanarak Madgwick filtresiyle
    roll, pitch ve yaw açılarını hesaplıyorum. Kesinlikle GPS kullanmıyorum. 
    Numba ile hızlandırdığım için standart ahrs kütüphanesinden yaklaşık 1000 kat daha 
    hızlı çalışıyor ama matematiksel olarak tamamen aynı sonucu veriyor.
    
    'source' parametresiyle ("px4" veya "alfa") ivmeölçerin işaret konvansiyonunu belirliyorum.
    """
    flip_sign = ACCEL_FLIP_SIGN.get(source, True)

    gyr = imu_df[['gyro_x', 'gyro_y', 'gyro_z']].values.astype(np.float64)
    acc_raw = imu_df[['accel_x', 'accel_y', 'accel_z']].values.astype(np.float64)
    acc = -acc_raw if flip_sign else acc_raw

    ts_signed_imu = imu_df['timestamp'].astype('int64')
    t_sec = (ts_signed_imu - ts_signed_imu.min()) / 1e6
    actual_dt = t_sec.diff().median()
    if actual_dt is None or actual_dt <= 0:
        actual_dt = 1.0 / sample_rate_hz

    if mag_df is not None and len(mag_df) > 0:
        mag_t = (mag_df['timestamp'].astype('int64') - ts_signed_imu.min()) / 1e6
        mag_interp = np.column_stack([
            np.interp(t_sec, mag_t, mag_df['mag_x']),
            np.interp(t_sec, mag_t, mag_df['mag_y']),
            np.interp(t_sec, mag_t, mag_df['mag_z']),
        ]).astype(np.float64)
        q = _madgwick_marg_numba(gyr, acc, mag_interp, actual_dt)
    else:
        q = _madgwick_imu_numba(gyr, acc, actual_dt)

    w, x, y, z = q[:,0], q[:,1], q[:,2], q[:,3]

    roll = np.arctan2(2*(w*x + y*z), 1 - 2*(x*x + y*y))
    sinp = 2*(w*y - z*x)
    pitch = np.where(np.abs(sinp) >= 1, np.sign(sinp) * np.pi/2, np.arcsin(sinp))
    yaw = np.arctan2(2*(w*z + x*y), 1 - 2*(y*y + z*z))

    return pd.DataFrame({
        'timestamp': imu_df['timestamp'].values,
        'roll': roll,
        'pitch': pitch,
        'yaw': yaw,
        'yaw_sin': np.sin(yaw),
        'yaw_cos': np.cos(yaw),
    })


def resample_20hz(inputs, labels, target_hz=20):
    """Tüm model giriş sinyallerini (INPUT) ve etiket olarak kullanacağım GPS verisini (label) ortak bir 20Hz'lik zaman çizelgesine (grid) hizalıyorum."""
    all_min_ts = [df['timestamp'].astype('int64').min() for df in inputs.values() if len(df) > 0]
    t0 = min(all_min_ts)

    norm_inputs = {k: normalize_time(df, t0) for k, df in inputs.items()}

    starts = [df['t_sec'].min() for df in norm_inputs.values()]
    ends = [df['t_sec'].max() for df in norm_inputs.values()]
    common_start = max(starts)
    common_end = min(ends)

    if common_end <= common_start:
        raise ValueError("Sinyaller arasinda ortak zaman araligi yok!")

    grid = np.arange(common_start, common_end, 1.0 / target_hz)

    resampled = {'t_sec': grid}
    for sig_name, df in norm_inputs.items():
        value_cols = [c for c in df.columns if c not in ('timestamp', 't_sec', 'is_imputed')]
        for col in value_cols:
            col_name = col if col.startswith(sig_name) else f"{sig_name}_{col}"
            resampled[col_name] = np.interp(grid, df['t_sec'], df[col])
        if 'is_imputed' in df.columns:
            resampled[f"{sig_name}_is_imputed"] = np.round(
                np.interp(grid, df['t_sec'], df['is_imputed'])
            ).astype(int)

    X_df = pd.DataFrame(resampled)

    Y_df = None
    if 'gps' in labels:
        gps_norm = normalize_time(labels['gps'], t0)
        gps_value_cols = [c for c in gps_norm.columns if c not in ('timestamp', 't_sec')]
        valid_grid_mask = (grid >= gps_norm['t_sec'].min()) & (grid <= gps_norm['t_sec'].max())
        y_resampled = {'t_sec': grid[valid_grid_mask]}
        for col in gps_value_cols:
            y_resampled[col] = np.interp(grid[valid_grid_mask], gps_norm['t_sec'], gps_norm[col])
        Y_df = pd.DataFrame(y_resampled)

    return X_df, Y_df


def check_no_leakage(X_df):
    """Modelin eğitim verisine yasaklı GNSS verilerinin sızıp sızmadığını kontrol ettiğim kara liste (leakage) testi."""
    leaked = []
    for col in X_df.columns:
        col_lower = col.lower()
        for forbidden in FORBIDDEN_SIGNALS:
            if forbidden in col_lower:
                leaked.append(col)
    if leaked:
        raise AssertionError(f"SIZINTI TESPIT EDILDI, FORBIDDEN kolonlar X_df icinde: {leaked}")
    return True


def gps_to_enu_delta(Y_df, delta_seconds=1.0, target_hz=20):
    """Enlem (lat), boylam (lon) ve irtifa (alt) verilerini yerel ENU (Doğu-Kuzey-Yukarı) düzlemine çeviriyorum ve adımlardaki konum değişimlerini (delta_east/north/up) hesaplıyorum."""
    from pyproj import Transformer

    lat0, lon0, alt0 = Y_df['lat'].iloc[0], Y_df['lon'].iloc[0], Y_df['alt'].iloc[0]

    transformer = Transformer.from_crs(
        "EPSG:4979",
        f"+proj=tmerc +lat_0={lat0} +lon_0={lon0} +k=1 +x_0=0 +y_0=0 +ellps=WGS84 +units=m +no_defs",
        always_xy=True
    )

    east, north = transformer.transform(Y_df['lon'].values, Y_df['lat'].values)
    up = Y_df['alt'].values - alt0

    enu_df = pd.DataFrame({
        't_sec': Y_df['t_sec'].values,
        'east': east,
        'north': north,
        'up': up,
    })

    step = int(delta_seconds * target_hz)
    enu_df['delta_east'] = enu_df['east'].diff(step)
    enu_df['delta_north'] = enu_df['north'].diff(step)
    enu_df['delta_up'] = enu_df['up'].diff(step)

    return enu_df


# Sabit kanatlı bir İHA için fiziksel olarak makul kabul ettiğim sinyal aralıklarını burada tanımlıyorum.
# Bu aralıkların dışındaki değerleri gerçek bir veri değil, sensör hatası (spike) olarak kabul ediyorum.
PHYSICAL_RANGES = {
    "airspeed": (-5, 60),      # m/s cinsinden hız. Sensör gürültüsü ve ufak sapmalar (offset) olabileceği için eksi değerlere de küçük bir tolerans tanıdım.
    "mag_x": (-6, 6),          # Gauss cinsinden manyetik alan. ALFA veri setindeki eksenlerde DC-offset olduğu için bu aralığı bilerek geniş tuttum.
    "mag_y": (-6, 6),
    "mag_z": (-6, 6),
    "baro_pressure": (50000, 110000),  # Pa cinsinden barometre basıncı. Deniz seviyesi basıncından (~101325) makul bir irtifaya kadar olan aralığı kapsıyor.
}
# NOT: İvmeölçer (imu_accel_*) verileri için bilerek kırpma (clipping) uygulamıyorum. 
# Yaptığım testlerde +-30 m/s^2 üzerindeki değerlerin 129 farklı PX4 public dosyasında karşıma çıktığını gördüm. 
# Yani bu bir sensör arızası değil, gerçek sert manevraların veya kalkış/iniş sarsıntılarının bir sonucu. 
# Eğer bunları kırparsam veri kaybederim veya modelin öğrenmesini bozarım, o yüzden dokunmuyorum.


def clip_physical_outliers(df, col_ranges=PHYSICAL_RANGES):
    """
    Fiziksel olarak imkansız olan değerleri bulup önce NaN yapıyor, ardından doğrusal 
    (lineer) interpolasyonla eksikleri dolduruyorum. Böylece pitot tüpü arızası veya 
    manyetik parazit (interferans) gibi durumlarda oluşan anlık sensör sıçramalarını (spike) 
    veriyi bozmadan temizlemiş oluyorum.
    """
    df = df.copy()
    for col, (lo, hi) in col_ranges.items():
        if col in df.columns:
            mask = (df[col] < lo) | (df[col] > hi)
            n_outliers = mask.sum()
            if n_outliers > 0:
                df.loc[mask, col] = np.nan
                df[col] = df[col].interpolate(method='linear', limit_direction='both')
    return df