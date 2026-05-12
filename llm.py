import torch

# 1. Eğitim Verimiz
text = "yapay zeka inşa ediyorum"

# 2. Şifre Kitabımız (Sözlük)
chars = sorted(list(set(text)))
vocab_size = len(chars)
stoi = { ch:i for i,ch in enumerate(chars) }
itos = { i:ch for i,ch in enumerate(chars) }

# ---------------------------------------------------------
# YENİ ADIM: PyTorch ile 2 Boyutlu Boş Bir Matris (Tensör) Oluşturma
# ---------------------------------------------------------

# vocab_size x vocab_size (bizim metin için 17x17) boyutlarında, 
# içi tamamen 0'larla dolu bir tablo oluşturuyoruz.
N = torch.zeros((vocab_size, vocab_size), dtype=torch.int32)

# 3. Eğitime Başlıyoruz (Matrisi Doldurma)
for i in range(len(text) - 1):
    su_anki_harf = text[i]
    sonraki_harf = text[i+1]
    
    # Harfleri sayılara (koordinatlara/indekslere) çeviriyoruz
    idx1 = stoi[su_anki_harf]
    idx2 = stoi[sonraki_harf]
    
    # Matristeki [satır, sütun] koordinatına gidip o hücredeki sayıyı 1 artırıyoruz!
    N[idx1, idx2] += 1

# Sonuçları Görelim
print(f"Eğitim tamamlandı! Oluşan Tensörün Boyutu: {N.shape}")

# Eski kodumuzda istatistik.get('a') diyorduk. 
# Şimdi 'a' harfinin satır numarasını bulup, o satırı komple ekrana basacağız:
a_koordinati = stoi['a']
print(f"\n'a' harfinden sonra gelenlerin tensördeki (satırındaki) hali:")
print(N[a_koordinati])

# ... (Önceki kodlar aynı kalacak. N matrisini oluşturduğumuz yerin altına ekliyoruz) ...

# 4. Sayıları (Frekansları) Olasılıklara (Yüzdelere) Çevirme
# PyTorch'un tensörleri tam sayılarla (int) bölme işlemi yapamaz, çünkü sonuç ondalıklı çıkacaktır.
# Bu yüzden önce matrisimizi ondalıklı sayılara (float) çeviriyoruz.
P = N.float()

# Şimdi 'a' harfinin satırını alalım
p_a = P[stoi['a']]

# 'a' satırındaki tüm sayıların toplamını bulalım
toplam = p_a.sum()

# Satırdaki her bir sayıyı toplama bölerek olasılıkları elde edelim!
p_a_olasilik = p_a / toplam

print(f"\n'a' satırındaki toplam geçiş sayısı: {toplam.item()}")
print("Artık sayılar yerine Olasılıklar (% değerleri) var:")
print(p_a_olasilik)