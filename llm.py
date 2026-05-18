import torch
import torch.nn.functional as F

# 1. Veri ve Şifre Kitabı
text = "yapay zeka inşa ediyorum"
chars = sorted(list(set(text)))
vocab_size = len(chars)
stoi = { ch:i for i,ch in enumerate(chars) }
itos = { i:ch for i,ch in enumerate(chars) }

# 2. Veriyi 3 Harflik Pencerelere Bölmek
block_size = 3 
xs, ys = [], []
for i in range(len(text) - block_size):
    xs.append([stoi[ch] for ch in text[i : i + block_size]])
    ys.append(stoi[text[i + block_size]])

xs = torch.tensor(xs)
ys = torch.tensor(ys)
num_samples = xs.shape[0]

# ---------------------------------------------------------
# DEĞİŞİKLİK 1: Çok Katmanlı Beyin (MLP) Kurulumu
# ---------------------------------------------------------
girdi_boyutu = block_size * vocab_size # 3 * 16 = 48
gizli_katman_boyutu = 100 # Uzmanlar odasındaki nöron sayısı!

# 1. Katman (Girişten -> Gizli Odaya)
W1 = torch.randn((girdi_boyutu, gizli_katman_boyutu))
b1 = torch.randn(gizli_katman_boyutu) # BİAS: Her uzmanın kendi varsayılan "ses seviyesi"

# 2. Katman (Gizli Odadan -> Çıkış Kapısına)
W2 = torch.randn((gizli_katman_boyutu, vocab_size))
b2 = torch.randn(vocab_size) # BİAS: Çıkış kapılarının varsayılan seviyesi

# Tüm beyin parçalarını bir listeye toplayalım (İşlem kolaylığı için)
parameters = [W1, b1, W2, b2]

# Hepsine "Kamera kay dını başlat" (requires_grad=True) diyoruz
for p in parameters:
    p.requires_grad = True

toplam_parametre = sum(p.nelement() for p in parameters)
print(f"Modelin Toplam Beyin Hücresi (Parametresi): {toplam_parametre}")
print("Eğitim Başlıyor...\n")

# ---------------------------------------------------------
# EĞİTİM DÖNGÜSÜ
# ---------------------------------------------------------
for k in range(500):
    
    # --- İLERİ BESLEME ---
    xenc = F.one_hot(xs, num_classes=vocab_size).float()
    xenc_duz = xenc.view(-1, girdi_boyutu)
    
    # YENİ SİHİR: İki adımlı düşünme süreci!
    # Adım 1: Sinyaller gizli odaya girer (W1 ve b1 ile çarpılır/toplanır)
    # torch.tanh: Uzmanların kararlarını -1 ile 1 arasına sıkıştıran "Filtre" (Aktivasyon)
    h = torch.tanh(xenc_duz @ W1 + b1) 
    
    # Adım 2: Gizli odadan çıkan (h) kararlar, nihai çıkışa (W2 ve b2) gider
    logits = h @ W2 + b2 
    
    # (Softmax kısmı aynı, PyTorch'un hazır fonksiyonunu kullanarak hızlandırıyoruz)
    # F.cross_entropy arka planda log, exp, sum ve mean işlemlerinin HESPSİNİ tek satırda yapar!
    loss = F.cross_entropy(logits, ys) 
    
    # --- GERİ YAYILIM VE GÜNCELLEME ---
    for p in parameters:
        p.grad = None 
        
    loss.backward()
    
    for p in parameters:
        p.data += -10.0 * p.grad

    if k % 50 == 0:
        print(f"Adım {k} | Kayıp (Loss): {loss.item():.4f}")

print(f"\nEğitim bitti! Son Kayıp (Loss): {loss.item():.4f}")

# ---------------------------------------------------------
# METİN ÜRETİMİ
# ---------------------------------------------------------
print("\n--- Model Konuşuyor ---")
g = torch.Generator().manual_seed(2147483647) 

baslangic_metni = "yap"
uretilen_metin = baslangic_metni
su_anki_pencere = [stoi[ch] for ch in baslangic_metni]

for _ in range(20):
    x_girdi = torch.tensor([su_anki_pencere]) 
    xenc = F.one_hot(x_girdi, num_classes=vocab_size).float()
    xenc_duz = xenc.view(-1, girdi_boyutu) 
    
    # Üretim yaparken de beynin iki katmanından geçmeliyiz!
    h = torch.tanh(xenc_duz @ W1 + b1)
    logits = h @ W2 + b2
    
    # Çıktıları olasılığa çevir (Softmax)
    p = F.softmax(logits, dim=1)
    
    siradaki_idx = torch.multinomial(p, num_samples=1, replacement=True, generator=g).item()
    uretilen_metin += itos[siradaki_idx]
    su_anki_pencere = su_anki_pencere[1:] + [siradaki_idx]

print(f"Üretilen Cümle: '{uretilen_metin}'\n")