# Dogs vs Cats CNN Classifier
Bu repo, Akbank Derin Öğrenme Bootcamp projesi kapsamında hazırlanmıştır. Proje, Kaggle Dogs vs Cats yarışma verisi kullanılarak kedi-köpek görsellerini sınıflandıran derin öğrenme modellerini içerir: sıfırdan eğitilen bir CNN ve transfer learning ile eğitilen MobileNetV2.

# Sonuçlar
Doğrulama seti: 5.000 görüntü (25.000 etiketli görüntünün %20'si).

| Model | Doğruluk | F1 (macro) | AUC |
|---|---|---|---|
| İlk sürüm CNN | %77,80 | 0,7775 | – |
| **CNN (5 blok, sıfırdan)** | **%96,88** | 0,9688 | 0,9961 |
| **MobileNetV2 (transfer learning)** | **%98,98** | 0,9898 | 0,9995 |

CNN karmaşıklık matrisi: 2.500 kediden 2.444'ü, 2.500 köpekten 2.400'ü doğru sınıflandırıldı.

# Notebook'un Akışı
1. **Kurulum ve veri:** Yarışmanın `train.zip` (25.000 etiketli) ve `test1.zip` (12.500 etiketsiz) dosyaları açılır. 2 GPU varsa `MirroredStrategy` ile ikisi birlikte kullanılır.
2. **Veri hattı:** `tf.data` ile görüntüler 224×224'e boyutlandırılır ve önbelleğe alınır. Augmentation (çevirme, döndürme, yakınlaştırma) batch halinde GPU'da uygulanır.
3. **CNN, katman katman:** 5 blok; her blokta 2× (Conv 3×3 → BatchNorm → ReLU) ve MaxPooling. Filtre sayısı 32 → 64 → 128 → 256 → 256 olarak artar. Ardından GlobalAveragePooling → Dropout → Dense(256) → Dropout → Dense(1, sigmoid). Toplam yaklaşık 2,4 milyon parametre.
4. **Eğitim:** Adam (öğrenme oranı 5e-4, gradyan kırpma), label smoothing, L2 düzenlileştirme. EarlyStopping, ReduceLROnPlateau ve en iyi modeli kaydetme `val_loss`'u izler; eğitim bitince en iyi ağırlıklar geri yüklenir.
5. **Eğitim eğrileri:** Kayıp ve doğruluk grafikleri.
6. **Değerlendirme:** Accuracy, precision, recall, F1, AUC ve confusion matrix.
7. **Grad-CAM:** Modelin karar verirken görüntünün hangi bölgelerine baktığı, doğru ve yanlış sınıflandırılmış birer örnekle gösterilir.
8. **Transfer learning:** ImageNet'te önceden eğitilmiş, dondurulmuş MobileNetV2'nin üstüne küçük bir sınıflandırıcı eklenir.
9. **Karşılaştırma:** İki modelin metrikleri yan yana.

# İlk Sürüme Göre Yapılan İyileştirmeler
- **Hata düzeltmeleri:** Grad-CAM artık tahmin edilen sınıfın puanını kullanıyor ve ısı haritası görüntü boyutuna büyütülüyor. MobileNetV2'ye girdiler beklediği [-1, 1] aralığında veriliyor. Eğitim, checkpoint ve raporlanan metrikler aynı (en iyi `val_loss`) modeli kullanıyor. Önbellek uint8 tutuluyor (float32'ye göre dörtte bir yer).
- **Daha büyük CNN:** 5 blok ve BatchNorm. Doğruluk %77,8'den %96,9'a çıktı.
- **Hız:** Önbellekli `tf.data` hattı, batch halinde augmentation ve 2 GPU ile eğitim.
- **Kararlılık:** Eğitim float32 ile yapılıyor (yarı hassasiyette `NaN` sorunu görüldü). Gradyan kırpma ve `TerminateOnNaN` ek güvenlik sağlıyor.
- **Transfer learning:** Aynı veride %99'a yakın doğruluk için MobileNetV2 eklendi.
- **Sadeleştirme:** Uzun süren ve kararsız sonuç veren KerasTuner hiperparametre araması kaldırıldı. Açıklamalar sade bir dille yeniden yazıldı.

# Çalıştırma
Notebook Kaggle'da **GPU T4 x2** ve internet açık şekilde, Dogs vs Cats yarışma verisi eklenerek çalıştırılır (yarışma kurallarının kabul edilmiş olması gerekir). Tam eğitim yaklaşık 70 dakika sürer. Kodu hızlıca denemek için ilk hücredeki `QUICK_RUN = True` yapılabilir.

# Gelecek Çalışmalar
- MobileNetV2'nin üst katmanlarının açılıp düşük öğrenme oranıyla ince ayar (fine-tuning) yapılması.
- EfficientNet veya ConvNeXt gibi daha güçlü omurgaların denenmesi.
- Modelin Streamlit veya Gradio ile web arayüzü üzerinden sunulması.

# Linkler
Kaggle notebook: https://www.kaggle.com/code/erayognzdemir/dogs-vs-cats-improved
