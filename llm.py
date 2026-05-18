import torch
import torch.nn.functional as F

# 1. Veri ve Şifre Kitabı
text = "yapay zeka inşa ediyorum"
chars = sorted(list(set(text)))
vocab_size = len(chars)
stoi = { ch:i for i,ch in enumerate(chars) }
itos = { i:ch for i,ch in enumerate(chars) }

# ---------------------------------------------------------
# DEĞİŞİKLİK 1: Veriyi 3 Harflik Pencerelere Bölmek
# ---------------------------------------------------------
block_size = 3 
xs, ys = [], []

for i in range(len(text) - block_size):
    # i'den başla, 3 harf al. (Artık tek bir sayı değil, 3 sayılık bir liste alıyoruz)
    x_seq = [stoi[ch] for ch in text[i : i + block_size]]
    # 4. harfi cevap olarak al
    y_target = stoi[text[i + block_size]]
    
    xs.append(x_seq)
    ys.append(y_target)

xs = torch.tensor(xs)
ys = torch.tensor(ys)
num_samples = xs.shape[0] # Elimizde kaç tane 3'lü paket var (21 tane)

# ---------------------------------------------------------
# DEĞİŞİKLİK 2: Beyni (W) Büyütmek
# ---------------------------------------------------------
# Eskiden 1 harf (16 şalter) giriyordu. Şimdi 3 harf giriyor.
# Yani 3 * 16 = 48 tane giriş şalterimiz (kablosu) olmak zorunda!
girdi_boyutu = block_size * vocab_size 

# Yeni beynimiz 48 satır, 16 sütundan oluşuyor
W = torch.randn((girdi_boyutu, vocab_size), requires_grad=True)

print(f"Bağlam Penceresi: {block_size} harf | Toplam Soru: {num_samples}")
print("Eğitim Başlıyor...\n")

for k in range(500):
    
    # --- 1. İLERİ BESLEME ---
    xenc = F.one_hot(xs, num_classes=vocab_size).float()
    
    # YENİ SİHİR: Tensor Ezme (Flattening)
    # xenc şu an 3 boyutlu bir küp gibi [21, 3, 16]. Bizim bunu W ile çarpabilmemiz
    # için dümdüz 2 boyutlu bir matrise [21, 48] çevirmemiz lazım.
    xenc_duz = xenc.view(-1, girdi_boyutu)
    
    logits = xenc_duz @ W 
    counts = logits.exp()
    probs = counts / counts.sum(1, keepdims=True)

    # --- 2. KAYIP VE GERİ YAYILIM ---
    loss = -probs[torch.arange(num_samples), ys].log().mean()
    
    W.grad = None 
    loss.backward()
    W.data += -10.0 * W.grad

    if k % 50 == 0:
        print(f"Adım {k} | Kayıp (Loss): {loss.item():.4f}")

print(f"\nEğitim bitti! Son Kayıp (Loss): {loss.item():.4f}")

# ---------------------------------------------------------
# DEĞİŞİKLİK 3: Kayan Pencere ile Metin Üretimi
# ---------------------------------------------------------
print("\n--- Model Konuşuyor ---")
g = torch.Generator().manual_seed(2147483647) 

# Artık modele 1 harf fısıldamak yetmez, pencere boyutu kadar (3 harf) fısıldamalıyız
baslangic_metni = "yap"
uretilen_metin = baslangic_metni

# "yap" kelimesini sayılara çeviriyoruz (Örn: [12, 1, 9])
su_anki_pencere = [stoi[ch] for ch in baslangic_metni]

for _ in range(20):
    # 1. Elimizdeki 3 sayıyı Tensöre ve One-Hot'a çevir
    x_girdi = torch.tensor([su_anki_pencere]) 
    xenc = F.one_hot(x_girdi, num_classes=vocab_size).float()
    
    # 3 boyutlu veriyi tekrar ezip düzleştiriyoruz
    xenc_duz = xenc.view(-1, girdi_boyutu) 
    
    # 2. Beyinden (W) tahmin al
    logits = xenc_duz @ W
    counts = logits.exp()
    p = counts / counts.sum(1, keepdims=True)
    
    # 3. Zarı At ve harfi metne ekle
    siradaki_idx = torch.multinomial(p, num_samples=1, replacement=True, generator=g).item()
    uretilen_metin += itos[siradaki_idx]
    
    # PENCEREYİ KAYDIR: Listenin en başındaki ilk harfi sil, yeni bulduğun harfi sona ekle!
    su_anki_pencere = su_anki_pencere[1:] + [siradaki_idx]

print(f"Üretilen Cümle: '{uretilen_metin}'\n")