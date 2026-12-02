# Face Detection and People Counting Under Challenging Imaging Conditions

## 1. Introduction and research question

Amaç: aydınlatma ve görüntü iyileştirme işlemlerinin klasik ve YOLO tabanlı yüz tespitine etkisini karşılaştırmak.

## 2. Dataset and annotation

- Group member numbers: 221015034, 221015053, 221015014
- Number of images:
- Normal / low-light / challenging counts:
- Consent and privacy statement:
- Annotation method and ground-truth definition:

## 3. Methods

### 3.1 Haar Cascade

### 3.2 YOLO face detector

Model adı, sürümü, kaynak adresi, confidence eşiği ve diğer sabit ayarlar `MODEL_CARD.md` ile uyumlu yazılmalıdır.

### 3.3 Image processing

Brightness/contrast, kendi yazılan histogram eşitleme ve CLAHE yöntemleri; parametreleriyle açıklanmalıdır.

### 3.4 Evaluation

IoU >= 0.50 one-to-one eşleştirme; TP, FP, FN, precision, recall, F1, absolute counting error ve dataset-level MAE.

## 4. Experimental results

`outputs/metrics.csv` üzerinden detector x condition tabloları ve süre karşılaştırmaları eklenmelidir.

## 5. Error analysis and discussion

Hangi koşullarda kaçırılan yüzler, yanlış pozitifler ve sayım hataları arttı? Görsel iyileşme ile doğruluk her zaman birlikte arttı mı?

## 6. Conclusion

## 7. AI use, external sources and reproducibility

Kullanılan AI desteği, dış kaynaklar, Python sürümü, paket sürümleri, komut ve sabit parametreler açıkça verilmelidir.
