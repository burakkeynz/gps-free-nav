"""
run_train.py — Modeli sifirdan (ya da kaldigi yerden) egitmek icin CLI script.

ONEMLI NOT: Nihai modelim (checkpoints/gru_v2_clean_best.pt) zaten Colab'da
A100 GPU'da egitildi ve elimde hazir. Bu scripti calistirmam GEREKMIYOR - sadece
"model nasil egitildi" sorusuna kod duzeyinde net bir cevap olsun, ve ileride
farkli bir veri setiyle ya da farkli hiperparametrelerle egitmek istersem
hazir bir baslangic noktam olsun diye burada tutuyorum.

CPU'da egitim GPU'ya gore cok daha yavas olacaktir (ozellikle 184 ucustan
uretilen ~110K pencere ile) - bu yuzden gercekten yeniden egitim yapacaksam
Colab'a (ya da baska bir GPU ortamina) donmemi tavsiye ederim.

Kullanim:
    python scripts/run_train.py --data-dir results/ --checkpoint-dir checkpoints/ --run-name gru_v3
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from model import ConvGRUOdometry, FlightWindowDataset, WeightedHuberLoss
from train import train_model


def main():
    parser = argparse.ArgumentParser(
        description="Modeli sifirdan/kaldigi yerden egit. "
                     "NOT: nihai checkpoint zaten hazir, bu genelde gerekmez."
    )
    parser.add_argument("--data-dir", required=True,
                         help="dataset_train.npz, dataset_val.npz, norm_stats.json'un bulundugu klasor")
    parser.add_argument("--checkpoint-dir", required=True, help="Checkpoint'lerin kaydedilecegi klasor")
    parser.add_argument("--run-name", default="gru_retrain", help="Bu egitim kosusunun ismi")
    parser.add_argument("--max-epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # Tekrarlanabilirlik icin sabit seed - Colab'daki egitimde de ayni seed (42) kullanildi
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Kullanilan cihaz: {device}")
    if device.type == "cpu":
        print("UYARI: GPU bulunamadi, CPU'da egitim COK yavas olacaktir "
              "(110K+ pencere icin saatler surebilir). Devam etmeden once "
              "gercekten CPU'da egitmek istedigimden emin olmaliyim.")

    data_dir = Path(args.data_dir)
    train_npz = np.load(data_dir / "dataset_train.npz", allow_pickle=True)
    val_npz = np.load(data_dir / "dataset_val.npz", allow_pickle=True)
    with open(data_dir / "norm_stats.json") as f:
        norm_stats = json.load(f)

    feature_names = norm_stats["feature_names"]
    norm_mean = np.array(norm_stats["mean"], dtype=np.float32)
    norm_std = np.array(norm_stats["std"], dtype=np.float32)

    train_dataset = FlightWindowDataset(train_npz["X"], train_npz["Y"], norm_mean, norm_std)
    val_dataset = FlightWindowDataset(val_npz["X"], val_npz["Y"], norm_mean, norm_std)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)

    print(f"Egitim penceresi: {len(train_dataset)}, dogrulama penceresi: {len(val_dataset)}")

    model = ConvGRUOdometry(n_features=len(feature_names)).to(device)
    criterion = WeightedHuberLoss(alt_weight=2.0, delta=1.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=5)

    Path(args.checkpoint_dir).mkdir(parents=True, exist_ok=True)
    Path(args.data_dir).mkdir(parents=True, exist_ok=True)

    history_path = train_model(
        model, train_loader, val_loader, criterion, optimizer, scheduler,
        checkpoint_dir=args.checkpoint_dir, results_dir=args.data_dir,
        device=device, max_epochs=args.max_epochs, run_name=args.run_name,
    )
    print(f"\nEgitim tamamlandi. Loss gecmisi: {history_path}")
    print(f"En iyi checkpoint: {args.checkpoint_dir}/{args.run_name}_best.pt")


if __name__ == "__main__":
    main()