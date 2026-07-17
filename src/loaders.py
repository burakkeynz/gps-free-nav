"""
loaders.py — Bu dosyada farklı kaynaklardan (PX4 veya ALFA) gelen verileri yüklüyorum 
ve karmaşıklığı önlemek için hepsini ortak bir kolon şemasına dönüştürüp standartlaştırıyorum.
"""
import os
import pandas as pd
from pyulog import ULog

from schema import PX4_ULOG_SCHEMA, ALFA_SCHEMA, INPUT_SIGNALS, FORBIDDEN_SIGNALS


def standardize_columns(df, source, sig_type):
    """Hangi kaynaktan gelirse gelsin, kolon isimlerini kendi belirlediğim standart formata dönüştürüyorum."""
    rename_map = {}

    if source == "px4":
        if sig_type == "imu":
            rename_map = {
                "gyro_rad[0]": "gyro_x", "gyro_rad[1]": "gyro_y", "gyro_rad[2]": "gyro_z",
                "accelerometer_m_s2[0]": "accel_x", "accelerometer_m_s2[1]": "accel_y", "accelerometer_m_s2[2]": "accel_z",
            }
        elif sig_type == "mag":
            rename_map = {"magnetometer_ga[0]": "mag_x", "magnetometer_ga[1]": "mag_y", "magnetometer_ga[2]": "mag_z"}
        elif sig_type == "baro":
            rename_map = {"baro_alt_meter": "baro_alt", "baro_pressure_pa": "baro_pressure"}
        elif sig_type == "airspeed":
            rename_map = {"true_airspeed_m_s": "airspeed", "indicated_airspeed_m_s": "airspeed_indicated"}
        elif sig_type == "gps":
            # PX4 loglarında iki farklı GPS şemasıyla karşılaştım:
            # Yeni formatta (örn IDF_DS 2025) veriler latitude_deg/longitude_deg/altitude_msl_m olarak doğrudan derece ve metre cinsinden geliyor.
            # Eski formatta ise (örn PX4 public v1.8.0) lat/lon int32 olarak (derece*1e7), alt ise milimetre cinsinden loglanmış.
            df = df.copy()
            if "latitude_deg" in df.columns:
                rename_map = {
                    "latitude_deg": "lat", "longitude_deg": "lon", "altitude_msl_m": "alt",
                    "vel_n_m_s": "gps_vel_n", "vel_e_m_s": "gps_vel_e", "vel_d_m_s": "gps_vel_d",
                }
            elif "lat" in df.columns:
                # Eğer veri eski formattaysa, burada önce birim dönüşümlerini yapıp derece/metreye çeviriyorum, ardından standart isimlerle devam ediyorum.
                df["lat"] = df["lat"] / 1e7
                df["lon"] = df["lon"] / 1e7
                df["alt"] = df["alt"] / 1000.0
                rename_map = {
                    "lat": "lat", "lon": "lon", "alt": "alt",
                    "vel_n_m_s": "gps_vel_n", "vel_e_m_s": "gps_vel_e", "vel_d_m_s": "gps_vel_d",
                }

    elif source == "alfa":
        if sig_type == "imu":
            rename_map = {
                "field.angular_velocity.x": "gyro_x", "field.angular_velocity.y": "gyro_y", "field.angular_velocity.z": "gyro_z",
                "field.linear_acceleration.x": "accel_x", "field.linear_acceleration.y": "accel_y", "field.linear_acceleration.z": "accel_z",
            }
        elif sig_type == "mag":
            # Normalde ROS sensor_msgs/MagneticField Tesla cinsinden veri verir ancak ALFA kayıtlarında bu nanoTesla olarak loglanmış. 
            # PX4 tarafında ise veriler Gauss cinsinden geliyor. Model tarafında tutarsızlık olmasın diye burada nanoTesla'yı Gauss'a çeviriyorum.
            # (1 Gauss = 100000 nanoTesla dönüşümünü uyguluyorum)
            df = df.copy()
            for c in ["field.magnetic_field.x", "field.magnetic_field.y", "field.magnetic_field.z"]:
                if c in df.columns:
                    df[c] = df[c] / 100000.0
            rename_map = {"field.magnetic_field.x": "mag_x", "field.magnetic_field.y": "mag_y", "field.magnetic_field.z": "mag_z"}
        elif sig_type == "baro":
            rename_map = {"field.fluid_pressure": "baro_pressure"}
        elif sig_type == "airspeed":
            rename_map = {"field.measured": "airspeed", "field.commanded": "airspeed_commanded"}
        elif sig_type == "gps":
            rename_map = {"field.latitude": "lat", "field.longitude": "lon", "field.altitude": "alt"}

    df = df.rename(columns=rename_map)
    keep_cols = ["timestamp"] + list(rename_map.values())
    keep_cols = [c for c in keep_cols if c in df.columns]
    return df[keep_cols]


def load_px4_ulog(filepath, schema=PX4_ULOG_SCHEMA):
    """PX4 loglarını tutan .ulg uzantılı dosyaları okuyorum. Hem IDF_DS veri seti hem de genel PX4 public logları için bu fonksiyonu ortak kullanıyorum."""
    ulog = ULog(filepath)
    msg_dict = {d.name: d for d in ulog.data_list}

    def get_df(msg_key):
        msg_name = schema.get(msg_key)
        if msg_name and msg_name in msg_dict:
            return pd.DataFrame(msg_dict[msg_name].data)
        return None

    inputs = {}
    for sig in INPUT_SIGNALS:
        df = get_df(sig)
        if df is None and sig == "baro":
            # Eski PX4 sürümlerinde barometre verisi 'vehicle_air_data' yerine 'sensor_baro' adı altında tutuluyordu. 
            # Ana mesajı bulamazsam veri kaybı yaşamamak için bu eski isme başvuruyorum (fallback yapıyorum).
            fallback_name = schema.get("baro_fallback")
            if fallback_name and fallback_name in msg_dict:
                raw_baro = pd.DataFrame(msg_dict[fallback_name].data)
                df = raw_baro.rename(columns={"pressure": "baro_pressure_pa", "altitude": "baro_alt_meter"})
        if df is not None:
            inputs[sig] = standardize_columns(df, "px4", sig)

    labels = {}
    for sig in FORBIDDEN_SIGNALS:
        df = get_df(sig)
        if df is not None:
            labels[sig] = standardize_columns(df, "px4", "gps") if sig == "gps" else df

    meta = {"filepath": filepath}
    status_df = pd.DataFrame(msg_dict["vehicle_status"].data) if "vehicle_status" in msg_dict else None

    meta["fixed_wing_pct"] = None
    if status_df is not None:
        if "is_rotary_wing" in status_df.columns:
            meta["fixed_wing_pct"] = (status_df["is_rotary_wing"] == 0).mean() * 100
        elif "is_vtol" in status_df.columns and "in_transition_mode" in status_df.columns:
            is_vtol_val = status_df["is_vtol"].iloc[0]
            if is_vtol_val == 0:
                meta["fixed_wing_pct"] = 100.0
            else:
                meta["fixed_wing_pct"] = (status_df["in_transition_mode"] == 0).mean() * 100

    if "imu" in inputs:
        t = inputs["imu"]["timestamp"]
        meta["duration_s"] = (t.iloc[-1] - t.iloc[0]) / 1e6

    return inputs, labels, meta


def load_alfa_csv(flight_dir, flight_name, schema=ALFA_SCHEMA):
    """ALFA takımından gelen ROS/mavros formatındaki CSV klasörünü okuyorum ve işlem sürecinin bozulmaması için PX4 veri yükleyicisiyle birebir aynı formata getirip döndürüyorum."""
    def get_df(sig_key):
        suffix = schema.get(sig_key)
        if not suffix:
            return None
        path = f"{flight_dir}/{flight_name}-{suffix}.csv"
        if os.path.exists(path):
            df = pd.read_csv(path)
            if "%time" in df.columns:
                df = df.rename(columns={"%time": "timestamp"})
                df["timestamp"] = df["timestamp"] / 1000
            return df
        return None

    inputs = {}
    for sig in INPUT_SIGNALS:
        df = get_df(sig)
        if df is not None:
            inputs[sig] = standardize_columns(df, "alfa", sig)

    labels = {}
    for sig in ["gps", "gps_vel", "ekf_local_pos"]:
        df = get_df(sig)
        if df is not None:
            labels[sig] = standardize_columns(df, "alfa", "gps") if sig == "gps" else df

    meta = {"flight_name": flight_name, "fixed_wing_pct": None}
    if "imu" in inputs:
        t = inputs["imu"]["timestamp"]
        meta["duration_s"] = (t.iloc[-1] - t.iloc[0]) / 1e6

    return inputs, labels, meta