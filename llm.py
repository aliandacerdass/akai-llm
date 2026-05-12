# 1. Eğitim Verimiz
text = "yapay zeka inşa ediyorum"

# 2. İstatistikleri tutacağımız boş bir sözlük (Yapay zekanın kütüphanesiz hafızası)
istatistik = {}

# 3. Metnin içinde harf harf geziyoruz (Son harfe kadar)
for i in range(len(text) - 1):
    su_anki_harf = text[i]
    sonraki_harf = text[i+1]
    
    # Eğer "şu anki harf" hafızamızda (sözlükte) yoksa, ona yeni bir kayıt açıyoruz
    if su_anki_harf not in istatistik:
        istatistik[su_anki_harf] = {}
        
    # Eğer "sonraki harf" bu kaydın içinde yoksa, sayacını 0'dan başlatıyoruz
    if sonraki_harf not in istatistik[su_anki_harf]:
        istatistik[su_anki_harf][sonraki_harf] = 0
        
    # Sayacı 1 artırıyoruz (Modelin öğrenme/eğitim aşaması tam olarak burası!)
    istatistik[su_anki_harf][sonraki_harf] += 1

# Sonuçları inceleyelim
print("Eğitim tamamlandı. Modelin hafızasından bazı kesitler:\n")
print("'a' harfinden sonra gelenler ve frekansları:", istatistik.get('a', 'Bulunamadı'))
print("'y' harfinden sonra gelenler ve frekansları:", istatistik.get('y', 'Bulunamadı'))
print("'e' harfinden sonra gelenler ve frekansları:", istatistik.get('e', 'Bulunamadı'))