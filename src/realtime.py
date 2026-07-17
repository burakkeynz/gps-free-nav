"""
realtime.py — Gerçek zamanlı çalışan sistem (PDF Madde 9 Bonus #1) için yazdığım kod.
Proje: Hava Araçlarında GPS Kullanmadan Konum Tahmini

Burada iki şey yapıyorum:
1. Eğitilmiş modelimi TorchScript'e çeviriyorum, böylece Python/PyTorch'un tam
   kurulu olmadığı bir ortamda (örneğin gerçek bir uçuş bilgisayarında, sadece
   libtorch C++ runtime'ıyla) da çalıştırılabilir hale geliyor.
2. Kayıtlı bir uçuşu, sanki verisi o an 20Hz'de geliyormuş gibi adım adım
   "replay" ediyorum — her adımda modelden bir tahmin alıp konumu güncelliyorum,
   aynı zamanda gerçek GPS konumuyla karşılaştırıp anlık hatayı hesaplıyorum.

ÖNEMLİ NOT (kendi tecrübemden): TorchScript'i GPU üzerinde trace edip sonra
CPU'da çalıştırmaya çalışınca "Input and hidden tensor are not at the same
device" hatası aldım, çünkü trace sırasında GRU'nun gizli durumunu (hx)
oluşturan zeros() çağrısı hangi cihazda çalıştıysa o cihazı koda sabit olarak
gömüyor. Çözüm: trace işlemini HER ZAMAN CPU modeliyle, CPU tensörüyle yapmak.
Bunu yaptığımda eager ve traced model arasındaki fark tam 0.0000000000 çıktı.
"""
import time
import numpy as np
import pandas as pd
import torch


def convert_to_torchscript(model, n_features=19, window_size=200, save_path=None):
    """
    Eğitilmiş modelimi TorchScript'e çeviriyorum. Modeli ve örnek girdiyi
    BİLEREK CPU'da tutuyorum (yukarıdaki not'ta anlattığım cihaz sorununu
    yaşamamak için). Eager model ile traced model'in aynı çıktıyı verip
    vermediğini de burada doğruluyorum.
    """
    model_cpu = model.to('cpu')
    model_cpu.eval()

    example_input = torch.randn(1, n_features, window_size)

    with torch.no_grad():
        traced_model = torch.jit.trace(model_cpu, example_input)
        out_eager = model_cpu(example_input)
        out_traced = traced_model(example_input)

    max_diff = (out_eager - out_traced).abs().max().item()
    print(f"Eager ve TorchScript modeli arasindaki maksimum fark: {max_diff:.10f}")
    print("(0'a yakin/esit olmasi bekleniyor - ayni CPU backend'i kullaniliyor)")

    if save_path is not None:
        traced_model.save(save_path)
        print(f"TorchScript modeli kaydedildi: {save_path}")

    return traced_model, max_diff


def measure_inference_speed(traced_model, n_features=19, window_size=200, n_reps=200, budget_ms=50):
    """
    Modelimin CPU'da pencere basina ne kadar surede calistigini olcuyorum.
    20Hz gercek zamanli calisma icin butcem 50ms (1000ms / 20Hz). Bu fonksiyon,
    bonus #1'in "gercek zamanli calisabilir" iddiasinin sayisal kanitini uretiyor.

    Kendi olcumlerimde medyan ~8ms, yani butcenin yaklasik 6 kati hizli cikti.
    """
    traced_model.eval()
    example_input = torch.randn(1, n_features, window_size)

    # Isinma turlari - ilk birkac cagri JIT optimizasyonlari nedeniyle daha yavas olabiliyor
    with torch.no_grad():
        for _ in range(10):
            _ = traced_model(example_input)

    times = []
    with torch.no_grad():
        for _ in range(n_reps):
            t0 = time.perf_counter()
            _ = traced_model(example_input)
            t1 = time.perf_counter()
            times.append((t1 - t0) * 1000)

    times = np.array(times)
    stats = {
        'mean_ms': times.mean(),
        'median_ms': np.median(times),
        'p95_ms': np.percentile(times, 95),
        'min_ms': times.min(),
        'max_ms': times.max(),
        'budget_ms': budget_ms,
        'budget_ok': np.percentile(times, 95) < budget_ms,
    }
    return stats


def run_realtime_replay(model_cpu, X_df, enu_df, t_cut_idx, feature_names, norm_mean, norm_std,
                          window_size=200, stride=20, target_hz=20):
    """
    Asil replay motorum burasi. t_cut_idx'ten (GPS'in "kesildigi" an) itibaren
    her 1 saniyede (stride=20 ornek @ 20Hz) bir yeni pencere olusturup modelden
    tahmin aliyorum, bu tahmini onceki konuma ekleyerek (kumulatif toplama)
    rotayi adim adim insa ediyorum. Ayni zamanda o anki gercek GPS konumunu da
    kaydediyorum ki her adimda anlik yatay hatayi hesaplayabileyim.

    predict_trajectory_gru (evaluate.py) ile mantik olarak ayni, ama burada
    ek olarak her adimin ne kadar surdugunu (inference_ms) de olcuyorum -
    boylece "gercek zamanli calisirken de hiz butcesini karsiliyor muyum"
    sorusuna adim adim cevap verebiliyorum.
    """
    feature_cols = [c for c in feature_names if c in X_df.columns]
    X_values = X_df[feature_cols].values
    n_total = len(X_df)

    enu_aligned = enu_df.set_index('t_sec').reindex(X_df['t_sec'], method='nearest')

    start_east = enu_df['east'].iloc[t_cut_idx]
    start_north = enu_df['north'].iloc[t_cut_idx]
    start_up = enu_df['up'].iloc[t_cut_idx]
    current_pos = np.array([start_east, start_north, start_up])

    records = []
    records.append({
        't_sec': t_cut_idx / target_hz,
        'pred_e': current_pos[0], 'pred_n': current_pos[1], 'pred_u': current_pos[2],
        'true_e': enu_aligned['east'].iloc[t_cut_idx], 'true_n': enu_aligned['north'].iloc[t_cut_idx],
        'true_u': enu_aligned['up'].iloc[t_cut_idx],
        'inference_ms': 0.0,
    })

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
        x_tensor = torch.from_numpy(x_norm.T.astype(np.float32)).unsqueeze(0)

        t0 = time.perf_counter()
        with torch.no_grad():
            pred = model_cpu(x_tensor).numpy()[0]
        t1 = time.perf_counter()

        current_pos = current_pos + pred

        true_row = enu_aligned.iloc[window_end - 1]
        records.append({
            't_sec': window_end / target_hz,
            'pred_e': current_pos[0], 'pred_n': current_pos[1], 'pred_u': current_pos[2],
            'true_e': true_row['east'], 'true_n': true_row['north'], 'true_u': true_row['up'],
            'inference_ms': (t1 - t0) * 1000,
        })
        idx += stride

    df = pd.DataFrame(records)
    df['horiz_error_m'] = np.sqrt((df['pred_e'] - df['true_e'])**2 + (df['pred_n'] - df['true_n'])**2)
    return df