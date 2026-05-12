import random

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

# ---------------------------------------------------------
# YENİ ADIM: Modelin Konuşması (Inference / Generation)
# ---------------------------------------------------------

def metin_uret(baslangic_harfi, uretilecek_uzunluk):
    uretilen_metin = baslangic_harfi
    su_anki_harf = baslangic_harfi
    
    for _ in range(uretilecek_uzunluk - 1):
        # 1. Şu anki harf hafızamızda var mı bakıyoruz
        if su_anki_harf in istatistik:
            olasi_sonraki_harfler_sozlugu = istatistik[su_anki_harf]
            
            # 2. Olası harfleri ve onların frekanslarını (ağırlıklarını) ayırıyoruz
            harfler = list(olasi_sonraki_harfler_sozlugu.keys())
            agirliklar = list(olasi_sonraki_harfler_sozlugu.values())
            
            # 3. Zarları atıyoruz! (Frekansı yüksek olanın gelme ihtimali daha fazla)
            # random.choices bize olasılıklara göre rastgele bir harf seçer.
            secilen_harf = random.choices(harfler, weights=agirliklar)[0]
            
            # Seçilen harfi metnimize ekliyoruz
            uretilen_metin += secilen_harf
            
            # Döngünün bir sonraki adımı için yeni harfimiz artık bu oluyor
            su_anki_harf = secilen_harf 
        else:
            # Eğer modelin hiç bilmediği bir harfe denk gelirsek (çıkmaz sokak) üretimi durdur
            break
            
    return uretilen_metin

# Akai-LLM v0.1'i Test Edelim!
print("\n--- ÜRETİLEN METİNLER ---")
print("Test 1 ('y' ile başlayan):", metin_uret("y", 15))
print("Test 2 ('z' ile başlayan):", metin_uret("z", 10))
print("Test 3 ('i' ile başlayan):", metin_uret("i", 12))