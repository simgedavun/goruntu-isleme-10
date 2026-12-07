# Görüntü İşleme Ödevi 10

## Dosyalar

| Dosya | Görev |
| --- | --- |
| `parlaklık_histogramı.py` | 1. Her pikselin n×n komşuluğu için 8 seleli parlaklık histogramı, en yüksek sele id'si ×32 |
| `lbp.py` | 2. LBP (Local Binary Patterns) öznitelikleri ve görselleştirme |
| `hog.py` | 3. HOG (Histogram of Oriented Gradients) öznitelikleri ve görselleştirme |
| `sift.py` | 4. SIFT öznitelikleri ve görselleştirme |
| `orb.py` | 5. ORB öznitelikleri ve görselleştirme |
| `Oznitelik_Cikarma_Raporu.docx` | 6. FAST, BRIEF, ORB, HOG, SIFT, LBP ve renk histogramının avantaj/dezavantaj raporu |
| `peanuts.jpg` | Kodlarda kullanılan girdi resmi |

## Kurulum

```
pip install opencv-python numpy
```

## Çalıştırma

Kodlar `peanuts.jpg` dosyasını kendi bulundukları klasörden okur ve çıktıları aynı klasöre kaydeder.

```
python3 parlaklık_histogramı.py
python3 lbp.py
python3 hog.py
python3 sift.py
python3 orb.py
```

`parlaklık_histogramı.py` çalışınca komşuluk boyutu n'yi sorar (tek sayı, örn. 3, 7, 15).
