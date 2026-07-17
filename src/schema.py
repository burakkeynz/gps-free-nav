"""
schema.py — Bu dosyada veri kaynaklarından gelen mesaj ve kolonların eşleştirmesini yapıyorum. 
Ayrıca modelin kullanacağı (INPUTS), kesinlikle görmemesi gereken (FORBIDDEN) ve 
tahmin etmeye çalışacağımız (LABELS) veri tiplerini tanımlıyorum.
"""

PX4_ULOG_SCHEMA = {
    "imu": "sensor_combined",
    "mag": "vehicle_magnetometer",
    "baro": "vehicle_air_data",
    "airspeed": "airspeed",
    "gps": "vehicle_gps_position",
    "ekf_local_pos": "vehicle_local_position",
    "ekf_global_pos": "vehicle_global_position",
    "wind": "wind_estimate",
    "status": "vehicle_status",
}

ALFA_SCHEMA = {
    "imu": "mavros-imu-data_raw",
    "mag": "mavros-imu-mag",
    "baro": "mavros-imu-atm_pressure",
    "airspeed": "mavros-nav_info-airspeed",
    "gps": "mavros-global_position-global",
    "gps_vel": "mavros-global_position-raw-gps_vel",
    "ekf_local_pos": "mavros-local_position-odom",
    "wind": "mavros-wind_estimation",
}

INPUT_SIGNALS = ["imu", "mag", "baro", "airspeed"]
FORBIDDEN_SIGNALS = ["gps", "gps_vel", "ekf_local_pos", "ekf_global_pos"]
LABEL_SIGNALS = ["gps"]
BONUS_SIGNALS = ["wind"]

TARGET_FREQ_HZ = 20

# Madgwick filtresini kullanırken veri kaynağına göre ivmeölçer işaretlerini (sign) ayarlamam gerekiyor:
# PX4 (FRD gövde ekseni): Burada ivmeölçer reaksiyon kuvveti verdiği için araç durgunken -g ölçüyor. 
#   Ancak kullandığım AHRS kütüphanesindeki Madgwick filtresi +g beklediği için px4 verisinde işareti tersine çeviriyorum.
# ALFA (ROS/mavros, ENU/FLU): Burada ivmeölçer zaten +g değeri verdiği için filtreyle doğrudan uyumlu çalışıyor, 
#   bu yüzden işareti çevirmeme gerek kalmıyor.
ACCEL_FLIP_SIGN = {
    "px4": True,
    "alfa": False,
}