import os

import cv2
import numpy as np

KLASOR = os.path.dirname(os.path.abspath(__file__))
RESIM = os.path.join(KLASOR, "peanuts.jpg")

KOMSULAR = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]


def lbp_hesapla(gri):
    gri = gri.astype(np.int16)
    h, w = gri.shape
    dolgulu = cv2.copyMakeBorder(gri, 1, 1, 1, 1, cv2.BORDER_REFLECT_101)
    merkez = dolgulu[1:h + 1, 1:w + 1]
    lbp = np.zeros((h, w), dtype=np.uint8)

    for bit, (dy, dx) in enumerate(KOMSULAR):
        komsu = dolgulu[1 + dy:h + 1 + dy, 1 + dx:w + 1 + dx]
        lbp |= ((komsu >= merkez).astype(np.uint8) << (7 - bit))
    return lbp


def histogram_ciz(hist, genislik=768, yukseklik=300):
    resim = np.full((yukseklik, genislik, 3), 255, dtype=np.uint8)
    en_buyuk = hist.max() if hist.max() > 0 else 1
    cubuk = genislik / len(hist)
    for i, deger in enumerate(hist):
        boy = int(deger / en_buyuk * (yukseklik - 30))
        x1 = int(i * cubuk)
        x2 = max(x1 + 1, int((i + 1) * cubuk) - 1)
        cv2.rectangle(resim, (x1, yukseklik - boy), (x2, yukseklik), (180, 90, 30), -1)
    cv2.putText(resim, "LBP histogrami (256 kod)", (10, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
    return resim


def main():
    renkli = cv2.imread(RESIM)
    if renkli is None:
        raise FileNotFoundError(f"Resim okunamadı: {RESIM}")
    gri = cv2.cvtColor(renkli, cv2.COLOR_BGR2GRAY)

    lbp = lbp_hesapla(gri)

    hist = np.bincount(lbp.ravel(), minlength=256)
    oznitelik = hist / hist.sum()
    print(f"Öznitelik vektörü boyutu: {oznitelik.shape[0]}")
    print(f"En sık 5 LBP kodu: {np.argsort(hist)[::-1][:5].tolist()}")

    hist_resmi = histogram_ciz(hist)

    cv2.imwrite(os.path.join(KLASOR, "lbp_cikti.png"), lbp)
    cv2.imwrite(os.path.join(KLASOR, "lbp_histogram.png"), hist_resmi)
    print("Kaydedildi: lbp_cikti.png, lbp_histogram.png")

    cv2.imshow("Girdi (gri)", gri)
    cv2.imshow("LBP oznitelik resmi", lbp)
    cv2.imshow("LBP histogrami", hist_resmi)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()