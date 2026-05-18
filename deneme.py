# Sadece veri hazırlama mantığını görmek için test kodumuz
text = "yapay zeka"
block_size = 3 # Modele "Geçmişteki 3 harfe bak" diyoruz

print(f"Bağlam Penceresi (Context Window) = {block_size} harf\n")

# Cümlenin başından başla, son 3 harf kalana kadar git
for i in range(len(text) - block_size):
    # i'den başla, i + 3'e kadar olan kısmı kes (Sorumuz / Girdi)
    x_sorusu = text[i : i + block_size] 
    
    # i + 3. indeksteki tek harfi al (Doğru Cevabımız / Hedef)
    y_cevabi = text[i + block_size]     
    
    print(f"Modelin Gördüğü: '{x_sorusu}' ---> Tahmin Etmesi Gereken: '{y_cevabi}'")