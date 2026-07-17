"""
run_realtime_demo.py — Bonus #1 (gercek zamanli calisan sistem) icin CLI script.

Bugun Colab'da hucre hucre yaptigim seyi (TorchScript'e cevirme, hiz olcumu,
20Hz replay, MP4 kaydi) tek bir komutla calisacak sekilde topluyorum. Boylece
sunumdan once ya da farkli bir ucusla tekrar denemek istedigimde tek satirlik
bir komutla tekrarlayabiliyorum.

Kullanim:
    python scripts/run_realtime_demo.py --flight /yol/log_112.ulg --checkpoint checkpoints/gru_v2_clean_best.pt
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import pipeline
from model import ConvGRUOdometry
from evaluate import find_safe_t_cut
from realtime import convert_to_torchscript, measure_inference_speed, run_realtime_replay


def main():
    parser = argparse.ArgumentParser(description="Tek bir ucus icin gercek zamanli demo uret.")
    parser.add_argument("--flight", required=True, help="Demo icin kullanilacak .ulg dosyasi")
    parser.add_argument("--checkpoint", required=True, help="Model checkpoint (.pt) yolu")
    parser.add_argument("--norm-stats", default="results/norm_stats.json", help="norm_stats.json yolu")
    parser.add_argument("--source", default="px4", choices=["px4", "alfa"], help="Veri kaynagi")
    parser.add_argument("--output-dir", default="results/eda", help="Ciktilarin kaydedilecegi klasor")
    args = parser.parse_args()

    device = torch.device("cpu")  # gercek zamanli demo bilerek CPU'da - hedef zaten CPU-only calisabilirlik

    with open(args.norm_stats) as f:
        norm_stats = json.load(f)
    feature_names = norm_stats["feature_names"]
    norm_mean = np.array(norm_stats["mean"], dtype=np.float32)
    norm_std = np.array(norm_stats["std"], dtype=np.float32)

    print("1) Ucus isleniyor...")
    X_df, enu_df, meta = pipeline.process_flight(args.source, filepath=args.flight)
    t_cut = find_safe_t_cut(X_df)
    print(f"   {len(X_df)} satir, t_cut={t_cut} ({t_cut/20:.1f}s)")

    print("\n2) Model yukleniyor ve TorchScript'e cevriliyor...")
    model = ConvGRUOdometry(n_features=len(feature_names))
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    traced_path = f"{Path(args.checkpoint).parent}/gru_v2_clean_traced.pt"
    traced_model, max_diff = convert_to_torchscript(
        model, n_features=len(feature_names), save_path=traced_path
    )

    print("\n3) CPU'da hiz olculuyor...")
    speed_stats = measure_inference_speed(traced_model)
    print(f"   Medyan: {speed_stats['median_ms']:.2f}ms, P95: {speed_stats['p95_ms']:.2f}ms, "
          f"20Hz butcesi (50ms): {'GECTI' if speed_stats['budget_ok'] else 'ASILDI'}")

    print("\n4) 20Hz replay calistiriliyor...")
    replay_df = run_realtime_replay(
        traced_model, X_df, enu_df, t_cut, feature_names, norm_mean, norm_std
    )
    print(f"   {len(replay_df)} adim uretildi.")

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    flight_name = Path(args.flight).stem
    csv_path = f"{args.output_dir}/realtime_replay_{flight_name}.csv"
    replay_df.to_csv(csv_path, index=False)

    print(f"\n--- SONUC ---")
    print(f"Replay CSV: {csv_path}")
    print(f"60s'deki yatay hata: "
          f"{replay_df[replay_df['t_sec'] <= t_cut/20 + 60]['horiz_error_m'].iloc[-1]:.1f}m")
    print(f"\nNOT: Canli gorsellestirme (MP4) icin Colab notebook'undaki gorsellestirme "
          f"hucresini kullaniyorum (matplotlib FuncAnimation, ffmpeg gerektiriyor) - "
          f"bu script sadece replay verisini uretir.")


if __name__ == "__main__":
    main()