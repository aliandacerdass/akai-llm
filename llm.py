import torch

# 1. Eğitim Verimiz ve Şifre Kitabımız
text = "yapay zeka inşa ediyorum"
chars = sorted(list(set(text)))
vocab_size = len(chars)
stoi = { ch:i for i,ch in enumerate(chars) }
itos = { i:ch for i,ch in enumerate(chars) }

# 2. Matrisi (Tensörü) Oluşturma ve Doldurma (Eğitim)
N = torch.zeros((vocab_size, vocab_size), dtype=torch.int32)
for i in range(len(text) - 1):
    N[stoi[text[i]], stoi[text[i+1]]] += 1

# ---------------------------------------------------------
# YENİ ADIM 1: Tüm Matrisi Tek Seferde Olasılığa Çevirme
# ---------------------------------------------------------
# P = N.float() satırını şu şekilde güncelle:
P = (N + 1).float() # Her şeye 1 ekleyerek '0/0' riskini yok ediyoruz

# Tüm matrisi (P), her bir satırın kendi toplamına bölüyoruz!
# keepdim=True komutu, PyTorch'un satır satır bölme işlemini karıştırmadan yapmasını sağlar.
P = P / P.sum(dim=1, keepdim=True) 

# ---------------------------------------------------------
# YENİ ADIM 2: PyTorch ile Metin Üretimi (Inference)
# ---------------------------------------------------------
# Karpathy'nin meşhur "manual_seed" taktiği: Zar atışlarının rastgele ama 
# hepimizde aynı sonucu vermesi için zarların başlangıç noktasını sabitliyoruz.
g = torch.Generator().manual_seed(2147483647) 

baslangic_harfi = 'y'
uretilen_metin = baslangic_harfi
su_anki_idx = stoi[baslangic_harfi]

# Modelden 15 karakterlik bir tahmin yapmasını istiyoruz
for _ in range(15):
    # Şu anki harfin olasılık satırını (rulet çarkını) al
    p = P[su_anki_idx]
    
    # Eğer çıkmaz sokağa girerse (bütün olasılıklar 0 ise) döngüyü kır
    if p.sum() == 0:
        break
        
    # torch.multinomial: PyTorch'un rulet çarkı! Olasılıklara göre rastgele bir indeks çeker.
    siradaki_idx = torch.multinomial(p, num_samples=1, replacement=True, generator=g).item()
    
    # Seçilen sayıyı tekrar harfe çevir ve metne ekle
    siradaki_harf = itos[siradaki_idx]
    uretilen_metin += siradaki_harf
    
    # Bir sonraki adım için şu anki harfimizi güncelleyelim
    su_anki_idx = siradaki_idx

print(f"\nModelin Ürettiği Metin: '{uretilen_metin}'")