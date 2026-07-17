"""
model.py — Bu dosyada modelin mimarisini, eğitimde kullanacağım kayıp fonksiyonunu (loss function) ve PyTorch Dataset sınıfını tanımlıyorum.
Proje: Hava Araçlarında GPS Kullanmadan Konum Tahmini

Kurduğum model mimarisi: 2 adet Conv1d katmanı + 2 katmanlı BiGRU + MLP çıkış katmanı.
Girdi olarak: (batch, 19, 200) formatında veri veriyorum. Yani 19 farklı sensör kanalı ve 200 zaman adımı (20Hz'de 10 saniyelik veri).
Çıktı olarak: (batch, 3) formatında, aracın o anki 1 saniyelik yer değiştirmesini [delta_east, delta_north, delta_up] metre cinsinden tahmin etmesini istiyorum.
Modelin toplam parametre sayısı: 489,285
"""
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset


class ConvGRUOdometry(nn.Module):
    """
    Sensörlerden gelen 10 saniyelik veri penceresine bakarak, aracın 1 saniye sonraki yer değiştirmesini (regresyon) tahmin etmesi için bu modeli tasarladım.
    Mantık şu: Önce 2 tane Conv1d katmanıyla boyut düşürme (downsampling) ve özellik çıkarma yapıyorum, ardından zaman serisi ilişkilerini yakalaması için 2 katmanlı çift yönlü (bidirectional) GRU'ya veriyorum ve en son MLP katmanıyla 3 boyutlu çıkışı alıyorum.
    """
    def __init__(self, n_features=19, conv_channels=64, gru_hidden=128, dropout=0.2):
        super().__init__()
        self.conv1 = nn.Conv1d(n_features, conv_channels, kernel_size=5, stride=2, padding=2)
        self.bn1   = nn.BatchNorm1d(conv_channels)
        self.conv2 = nn.Conv1d(conv_channels, conv_channels, kernel_size=5, stride=2, padding=2)
        self.bn2   = nn.BatchNorm1d(conv_channels)
        self.act   = nn.ReLU()
        self.drop_conv = nn.Dropout(dropout)
        self.gru = nn.GRU(input_size=conv_channels, hidden_size=gru_hidden, num_layers=2,
                           batch_first=True, bidirectional=True, dropout=dropout)
        gru_out_dim = gru_hidden * 2
        self.head = nn.Sequential(nn.Linear(gru_out_dim, 64), nn.ReLU(), nn.Dropout(dropout), nn.Linear(64, 3))

    def forward(self, x):
        x = self.act(self.bn1(self.conv1(x)))
        x = self.drop_conv(x)
        x = self.act(self.bn2(self.conv2(x)))
        x = self.drop_conv(x)
        x = x.transpose(1, 2)
        out, _ = self.gru(x)
        last = out[:, -1, :]
        return self.head(last)


class FlightWindowDataset(Dataset):
    """
    Oluşturduğum kayan pencere (sliding window) verilerini modelin eğitiminde kullanabilmek için PyTorch Dataset formatına çeviriyorum.
    Burada çok önemli bir detay var: Normalizasyonu SADECE giriş verisine (X) uyguluyorum. Modelin tahmin etmesini beklediğim hedef verileri (Y yani delta_east/north/up) fiziksel anlamlarını yitirmemesi için ham metre cinsinde bırakıyorum.
    """
    def __init__(self, X, Y, mean, std):
        self.X = X.astype(np.float32)
        self.Y = Y.astype(np.float32)
        self.mean = mean
        self.std = std

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        x = (self.X[idx] - self.mean) / self.std
        y = self.Y[idx]
        x = np.transpose(x, (1, 0))  # Conv1d katmanının beklediği kanal sıralamasına uyması için boyutu (200, 19)'dan (19, 200)'e çeviriyorum.
        return torch.from_numpy(x), torch.from_numpy(y)


class WeightedHuberLoss(nn.Module):
    """
    Modeli eğitirken standart bir kayıp fonksiyonu yerine kendi yazdığım Ağırlıklı Huber (Weighted Huber) kaybını kullanıyorum.
    Bunu yapmamın sebebi şu: İrtifa (delta_up) bileşenindeki sapmalar, konum tahmininde yatay hatalara kıyasla genelde daha kritik sorunlara yol açıyor. Bu yüzden modelin dikey hatayı daha fazla önemsemesi için bu bileşene daha yüksek bir ceza (varsayılan lambda=2) atıyorum.
    """
    def __init__(self, alt_weight=2.0, delta=1.0):
        super().__init__()
        self.huber = nn.HuberLoss(delta=delta, reduction='none')
        self.alt_weight = alt_weight

    def forward(self, pred, target):
        per_component = self.huber(pred, target)
        weights = torch.tensor([1.0, 1.0, self.alt_weight], device=pred.device, dtype=pred.dtype)
        return (per_component * weights).mean()