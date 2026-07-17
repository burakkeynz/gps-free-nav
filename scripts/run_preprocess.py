"""
run_preprocess.py — Tek bir ucusu (.ulg) komut satirindan isleyip sonucu ozetleyen script.

Bunu, yeni bir makinede/ortamda pipeline'imin gercekten calisip calismadigini
hizlica dogrulamak icin yaziyorum. src/pipeline.py'deki process_flight()
fonksiyonunu cagirip sonucu ekrana basiyorum, herhangi bir dosya kaydetmiyorum
(sadece "calisiyor mu" kontrolu.Kalici sonuc uretmek istersem run_evaluate.py'yi kullanacagim).

Kullanim:
    python scripts/run_preprocess.py --flight /yol/log_112.ulg
    python scripts/run_preprocess.py --flight /yol/log_112.ulg --source px4
"""
import argparse
import sys
import time
from pathlib import Path

# src/ klasorunu import yoluna ekliyorum, ciktim ne olursa olsun bu scripti calistirabileyim diye
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import pipeline
from evaluate import find_safe_t_cut


def main():
    parser = argparse.ArgumentParser(description="Tek bir ucusu isle ve ozet bilgi bas.")
    parser.add_argument("--flight", required=True, help="Islenecek .ulg dosyasinin yolu")
    parser.add_argument("--source", default="px4", choices=["px4", "alfa"],
                         help="Veri kaynagi (varsayilan: px4)")
    args = parser.parse_args()

    flight_path = Path(args.flight)
    if not flight_path.exists():
        print(f"HATA: dosya bulunamadi: {flight_path}")
        sys.exit(1)

    print(f"Isleniyor: {flight_path.name}")
    t0 = time.time()
    X_df, enu_df, meta = pipeline.process_flight(args.source, filepath=str(flight_path))
    elapsed = time.time() - t0

    print(f"\n--- OZET ---")
    print(f"Isleme suresi: {elapsed:.2f}s")
    print(f"Satir sayisi (20Hz orneklem): {len(X_df)}")
    print(f"Sure: {len(X_df) / 20:.1f} saniye (~{len(X_df) / 20 / 60:.1f} dakika)")
    print(f"Girdi kolonlari ({len(X_df.columns)} adet): {list(X_df.columns)}")

    if enu_df is not None:
        print(f"GPS etiketi mevcut: {len(enu_df)} satir")
        t_cut = find_safe_t_cut(X_df)
        print(f"Onerilen GPS kesinti noktasi (find_safe_t_cut): {t_cut} ({t_cut/20:.1f}s)")
    else:
        print("UYARI: Bu ucusta GPS etiketi (enu_df) yok - egitim/degerlendirme icin kullanilamaz.")

    print(f"\nSizinti testi (check_no_leakage): pipeline.process_flight() icinde "
          f"otomatik calisti ve gecti (aksi halde AssertionError firlatirdi).")


if __name__ == "__main__":
    main()