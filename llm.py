import torch
import torch.nn.functional as F

# 1. Veri ve Şifre Kitabı
text = "yapay zeka inşa ediyorum"
chars = sorted(list(set(text)))
vocab_size = len(chars)
stoi = { ch:i for i,ch in enumerate(chars) }
itos = { i:ch for i,ch in enumerate(chars) }

xs, ys = [], []
for i in range(len(text) - 1):
    xs.append(stoi[text[i]])
    ys.append(stoi[text[i+1]])

xs = torch.tensor(xs)
ys = torch.tensor(ys)
num = xs.nelement()

# Akai-LLM'in beyni (Ağırlıklar)
W = torch.randn((vocab_size, vocab_size), requires_grad=True)

# ---------------------------------------------------------
# YENİ ADIM: EĞİTİM DÖNGÜSÜ (Gradient Descent)
# ---------------------------------------------------------
print("Eğitim Başlıyor...\n")

# Modelin üzerinden 500 defa geçeceğiz (500 Epoch)
for k in range(500):

    # --- 1. İLERİ BESLEME (FORWARD PASS) ---
    xenc = F.one_hot(xs, num_classes=vocab_size).float()
    logits = xenc @ W 
    counts = logits.exp()
    probs = counts / counts.sum(1, keepdims=True)

    # --- 2. KAYIP HESAPLAMA (LOSS) ---
    # PyTorch Sihri: probs[torch.arange(num), ys] 
    # Bu kod her bir satırdan SADECE cevap anahtarındaki (ys) harfin olasılığını cımbızla çeker.
    loss = -probs[torch.arange(num), ys].log().mean()

    # --- 3. GERİ YAYILIM (BACKWARD PASS) ---
    # W.grad = None: Önceki adımdan kalan eski hata paylarını temizler.
    W.grad = None 
    
    # loss.backward(): PyTorch'un en büyük icadı! Zamanda geriye gidip W matrisindeki 
    # her bir hücrenin bu hataya ne kadar sebep olduğunu hesaplar (Türev alır).
    loss.backward()

    # --- 4. AĞIRLIKLARI GÜNCELLEME (LEARNING / UPDATE) ---
    # Hatayı azaltmak için ağırlıkları hatanın (gradient) tersi yönünde (-) güncelliyoruz.
    # 50.0 bizim "Öğrenme Hızımız" (Learning Rate).
    W.data += -10.0 * W.grad

    # Her 10 adımda bir gidişatı ekrana yazdır
    if k % 10 == 0:
        print(f"Adım {k} | Kayıp (Loss): {loss.item():.4f}")

print(f"\nEğitim bitti! Son Kayıp (Loss): {loss.item():.4f}")

# (Yukarıdaki eğitim döngüsü ve print komutları aynı kalıyor)

# ---------------------------------------------------------
# YENİ ADIM: METİN ÜRETİMİ (INFERENCE / ÜRETİM)
# ---------------------------------------------------------
print("\n--- Model Konuşuyor ---")

# Rastgeleliği kontrol etmek için jeneratör (Sonuçlarımız aynı çıksın diye)
g = torch.Generator().manual_seed(2147483647) 

# Üretime 'y' harfi ile başlayalım
baslangic_harfi = 'y'
uretilen_metin = baslangic_harfi
su_anki_idx = stoi[baslangic_harfi]

# Modelden ardışık olarak 20 karakter üretmesini isteyelim
for _ in range(20):
    # 1. Şu anki harfi One-Hot formatına çevir (Sınava giriş formatı)
    # Elimizde sadece 1 harf olduğu için önce listeye alıp sonra tensöre çeviriyoruz.
    x_girdi = torch.tensor([su_anki_idx])
    xenc = F.one_hot(x_girdi, num_classes=vocab_size).float()
    
    # 2. İLERİ BESLEME (Forward Pass) 
    # Eğittiğimiz akıllı beyinle (W) tahmin yapıyoruz!
    logits = xenc @ W
    counts = logits.exp()
    p = counts / counts.sum(1, keepdims=True)
    
    # 3. Zarı At: Olasılıklara göre (p) sıradaki harfi seç
    siradaki_idx = torch.multinomial(p, num_samples=1, replacement=True, generator=g).item()
    
    # 4. Seçilen harfi metne ekle ve bir sonraki tur için hazırla
    uretilen_metin += itos[siradaki_idx]
    su_anki_idx = siradaki_idx

print(f"Üretilen Cümle: '{uretilen_metin}'\n")