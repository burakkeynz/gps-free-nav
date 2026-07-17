"""
run_evaluate.py — Test setindeki ucuslar uzerinde toplu degerlendirme yapan script.

Bu script, Faz 5'te Colab'da urettigim faz5_three_way_comparison_final.csv'yi
CLI'dan tekrar uretebilmemi sagliyor. splits.json'daki test ucuslarinin
hepsini (ya da --flight ile tek birini) gezip Baseline-1, Baseline-2 ve
GRU modelimin GPS kesinti senaryosundaki performansini karsilastiriyorum.

Kullanim:
    python scripts/run_evaluate.py --checkpoint checkpoints/gru_v2_clean_best.pt
    python scripts/run_evaluate.py --checkpoint checkpoints/gru_v2_clean_best.pt --flight /yol/log_112.ulg
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import pipeline
from model import ConvGRUOdometry
from evaluate import (
    find_safe_t_cut,
    baseline1_dead_reckoning,
    baseline2_airspeed_heading_dr,
    predict_trajectory_gru,
)

OUTAGE_DURATIONS = [30, 60, 120, 300]
SOURCE_MAP = {"idf_ds": "px4", "px4_public": "px4", "alfa": "alfa"}


def load_model(checkpoint_path, n_features, device):
    """
    Nihai modelimi CPU'ya yukluyorum. Retrain yapmiyorum, sadece
    daha once egitilmis agirliklari okuyup degerlendirme modunda kullaniyorum.
    """
    model = ConvGRUOdometry(n_features=n_features).to(device)
    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print(f"Checkpoint yuklendi: epoch={ckpt['epoch']}, best_val_loss={ckpt['best_val_loss']:.4f}")
    return model


def evaluate_single_flight(source, filepath, model, feature_names, norm_mean, norm_std, device):
    """
    Tek bir ucusu isleyip 3 yontemin (Baseline-1, Baseline-2, GRU) 30/60/120/300s
    kesinti sonrasi yatay hatasini hesapliyorum. Kesinti noktasindan itibaren
    her yontemin urettigi rotayi gercek GPS rotasiyla karsilastiriyorum.
    """
    pf_source = SOURCE_MAP[source]
    X_df, enu_df, meta = pipeline.process_flight(pf_source, filepath=filepath)

    if enu_df is None:
        return None  # GPS etiketi olmayan ucus - degerlendirilemez

    t_cut = find_safe_t_cut(X_df)

    e1, n1, u1 = baseline1_dead_reckoning(X_df, enu_df, t_cut)
    e2, n2, u2 = baseline2_airspeed_heading_dr(X_df, enu_df, t_cut)
    e3, n3, u3, t3 = predict_trajectory_gru(
        model, X_df, enu_df, t_cut, feature_names, norm_mean, norm_std, device=str(device)
    )

    enu_aligned = enu_df.set_index("t_sec").reindex(X_df["t_sec"], method="nearest")
    true_e = enu_aligned["east"].values[t_cut:]
    true_n = enu_aligned["north"].values[t_cut:]

    row = {"flight": Path(filepath).name}
    for dur in OUTAGE_DURATIONS:
        idx1 = min(dur * 20, len(e1) - 1)
        idx2 = min(dur * 20, len(e2) - 1)
        idx3 = min(int(dur), len(e3) - 1)  # GRU 1 saniyede bir tahmin uretiyor

        row[f"baseline1_{dur}s"] = np.sqrt((e1[idx1] - true_e[idx1])**2 + (n1[idx1] - true_n[idx1])**2)
        row[f"baseline2_{dur}s"] = np.sqrt((e2[idx2] - true_e[idx2])**2 + (n2[idx2] - true_n[idx2])**2)
        row[f"gru_{dur}s"] = np.sqrt((e3[idx3] - true_e[min(idx3*20, len(true_e)-1)])**2 +
                                       (n3[idx3] - true_n[min(idx3*20, len(true_n)-1)])**2)
    return row


def main():
    parser = argparse.ArgumentParser(description="Test ucuslarinda toplu degerlendirme yap.")
    parser.add_argument("--checkpoint", required=True, help="Model checkpoint (.pt) yolu")
    parser.add_argument("--splits", default="results/splits.json", help="splits.json yolu")
    parser.add_argument("--norm-stats", default="results/norm_stats.json", help="norm_stats.json yolu")
    parser.add_argument("--flight", default=None, help="Sadece bu tek ucusu degerlendir (opsiyonel)")
    parser.add_argument("--output", default="results/realtime_evaluate_output.csv",
                         help="Sonuc CSV'sinin kaydedilecegi yol")
    args = parser.parse_args()

    device = torch.device("cpu")

    with open(args.norm_stats) as f:
        norm_stats = json.load(f)
    feature_names = norm_stats["feature_names"]
    norm_mean = np.array(norm_stats["mean"], dtype=np.float32)
    norm_std = np.array(norm_stats["std"], dtype=np.float32)

    model = load_model(args.checkpoint, n_features=len(feature_names), device=device)

    if args.flight:
        flights_to_run = [("px4_public", args.flight)]
    else:
        with open(args.splits) as f:
            splits = json.load(f)
        flights_to_run = []
        for source in splits:
            flights_to_run.extend([(source, fp) for fp in splits[source]["test"]])
        print(f"Test setinden toplam {len(flights_to_run)} ucus bulundu.")

    results = []
    for i, (source, filepath) in enumerate(flights_to_run, 1):
        print(f"[{i}/{len(flights_to_run)}] {Path(filepath).name}")
        try:
            row = evaluate_single_flight(source, filepath, model, feature_names, norm_mean, norm_std, device)
            if row is not None:
                results.append(row)
        except Exception as e:
            print(f"  ATLANDI (hata): {e}")

    if not results:
        print("Hicbir ucus basariyla degerlendirilemedi.")
        sys.exit(1)

    df = pd.DataFrame(results)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)

    print(f"\n--- MEDYAN SONUCLAR ({len(df)} ucus) ---")
    for dur in OUTAGE_DURATIONS:
        print(f"{dur}s  | Baseline-1: {df[f'baseline1_{dur}s'].median():.1f}m  "
              f"Baseline-2: {df[f'baseline2_{dur}s'].median():.1f}m  "
              f"GRU: {df[f'gru_{dur}s'].median():.1f}m")

    print(f"\nSonuclar kaydedildi: {args.output}")


if __name__ == "__main__":
    main()