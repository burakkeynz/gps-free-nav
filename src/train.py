"""
train.py — Modeli eğitmek ve checkpoint'leri yönetmek için kullandığım yardımcı fonksiyonlar.
Proje: Hava Araçlarında GPS Kullanmadan Konum Tahmini

Nihai modelim (checkpoints/gru_v2_clean_best.pt) zaten eğitilmiş durumda, bu yüzden bu
dosyayı normal analiz/değerlendirme için ÇALIŞTIRMAM gerekmiyor. Bu dosyayı sadece
modeli sıfırdan (ya da kaldığı yerden) yeniden eğitmem gerekirse kullanacağım.

Colab'da oturumlar sık sık düşebiliyor, bu yüzden her epoch sonunda checkpoint
kaydediyorum (last.pt) ve doğrulama kaybı iyileştiyse ayrıca best.pt'yi de güncelliyorum.
Böylece oturum düşse bile kaldığım epoch'tan devam edebiliyorum.
"""
import os
import csv
import torch


GRAD_CLIP = 1.0
EARLY_STOP_PATIENCE = 12


def run_epoch(loader, model, criterion, optimizer=None, device='cpu'):
    """
    Tek bir epoch'u çalıştırıyorum. optimizer verilmişse eğitim modunda
    (gradyan hesaplayıp ağırlıkları güncelliyorum), verilmemişse sadece
    değerlendirme modunda (doğrulama/test kaybını ölçüyorum) çalışıyor.
    """
    is_train = optimizer is not None
    model.train() if is_train else model.eval()
    total_loss, n_batches = 0.0, 0
    with torch.set_grad_enabled(is_train):
        for xb, yb in loader:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            pred = model(xb)
            loss = criterion(pred, yb)
            if is_train:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                optimizer.step()
            total_loss += loss.item()
            n_batches += 1
    return total_loss / n_batches


def save_checkpoint(path, model, optimizer, scheduler, epoch, best_val_loss):
    """
    Modelin durumunu, optimizer'ı, scheduler'ı ve o ana kadarki en iyi
    doğrulama kaybını tek bir dosyaya kaydediyorum. Bu sayede eğitime
    kaldığı yerden devam edebiliyorum (sadece model ağırlıkları değil,
    optimizer'ın momentum/adaptif öğrenme oranı durumu da korunuyor).
    """
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'best_val_loss': best_val_loss,
    }, path)


def load_checkpoint_if_exists(path, model, optimizer, scheduler, device='cpu'):
    """
    Eğer belirtilen yolda bir checkpoint varsa onu yüklüyorum ve kaldığım
    epoch numarasıyla o ana kadarki en iyi doğrulama kaybını döndürüyorum.
    Yoksa sıfırdan başlıyorum (epoch=0, best_val_loss=sonsuz).
    """
    if os.path.exists(path):
        ckpt = torch.load(path, map_location=device)
        model.load_state_dict(ckpt['model_state_dict'])
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        scheduler.load_state_dict(ckpt['scheduler_state_dict'])
        return ckpt['epoch'], ckpt['best_val_loss']
    return 0, float('inf')


def train_model(model, train_loader, val_loader, criterion, optimizer, scheduler,
                 checkpoint_dir, results_dir, device='cpu', max_epochs=100, run_name="run"):
    """
    Eğitim döngümün tamamı burada. Her epoch sonunda:
      1. train ve val kaybını hesaplıyorum,
      2. scheduler'a val kaybını bildiriyorum (ReduceLROnPlateau, iyileşme
         durmasa öğrenme oranını düşürüyor),
      3. history.csv dosyasına bir satır ekliyorum (loss eğrisi grafiği için),
      4. last.pt'yi her zaman güncelliyorum, val kaybı iyileştiyse best.pt'yi de.

    early stopping: EARLY_STOP_PATIENCE (12) epoch boyunca doğrulama kaybı
    iyileşmezse eğitimi durduruyorum, gereksiz yere fazla epoch harcamıyorum.
    """
    last_path = f"{checkpoint_dir}/{run_name}_last.pt"
    best_path = f"{checkpoint_dir}/{run_name}_best.pt"
    history_path = f"{results_dir}/{run_name}_history.csv"

    start_epoch, best_val_loss = load_checkpoint_if_exists(last_path, model, optimizer, scheduler, device)

    if not os.path.exists(history_path) or start_epoch == 0:
        with open(history_path, 'w', newline='') as f:
            csv.writer(f).writerow(['epoch', 'train_loss', 'val_loss', 'lr'])

    epochs_no_improve = 0
    for epoch in range(start_epoch + 1, max_epochs + 1):
        train_loss = run_epoch(train_loader, model, criterion, optimizer, device)
        val_loss = run_epoch(val_loader, model, criterion, optimizer=None, device=device)
        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]['lr']

        with open(history_path, 'a', newline='') as f:
            csv.writer(f).writerow([epoch, train_loss, val_loss, current_lr])

        save_checkpoint(last_path, model, optimizer, scheduler, epoch, best_val_loss)

        improved = val_loss < best_val_loss
        if improved:
            best_val_loss = val_loss
            epochs_no_improve = 0
            save_checkpoint(best_path, model, optimizer, scheduler, epoch, best_val_loss)
        else:
            epochs_no_improve += 1

        print(f"Epoch {epoch:3d} | train={train_loss:.4f} val={val_loss:.4f} lr={current_lr:.2e}"
              f"{' (en iyi)' if improved else ''}")

        if epochs_no_improve >= EARLY_STOP_PATIENCE:
            print(f"Erken durdurma: {EARLY_STOP_PATIENCE} epoch boyunca iyilesme olmadi.")
            break

    return history_path