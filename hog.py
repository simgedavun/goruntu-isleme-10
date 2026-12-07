import os

import cv2
import numpy as np

KLASOR = os.path.dirname(os.path.abspath(__file__))
RESIM = os.path.join(KLASOR, "peanuts.jpg")

HUCRE = 8
BLOK = 2
SELE_SAYISI = 9
SELE_GENISLIGI = 180 / SELE_SAYISI


def gradyan_hesapla(gri):
    gri = gri.astype(np.float32)
    gx = cv2.Sobel(gri, cv2.CV_32F, 1, 0, ksize=1)
    gy = cv2.Sobel(gri, cv2.CV_32F, 0, 1, ksize=1)
    buyukluk, aci = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    aci = aci % 180
    return buyukluk, aci


def hucre_histogramlari(buyukluk, aci):
    h, w = buyukluk.shape
    hy, hx = h // HUCRE, w // HUCRE
    histler = np.zeros((hy, hx, SELE_SAYISI), dtype=np.float32)

    konum = aci / SELE_GENISLIGI - 0.5
    alt = np.floor(konum).astype(int)
    oran = konum - alt
    alt_sele = alt % SELE_SAYISI
    ust_sele = (alt + 1) % SELE_SAYISI

    for i in range(hy):
        for j in range(hx):
            y0, x0 = i * HUCRE, j * HUCRE
            b = buyukluk[y0:y0 + HUCRE, x0:x0 + HUCRE].ravel()
            o = oran[y0:y0 + HUCRE, x0:x0 + HUCRE].ravel()
            a = alt_sele[y0:y0 + HUCRE, x0:x0 + HUCRE].ravel()
            u = ust_sele[y0:y0 + HUCRE, x0:x0 + HUCRE].ravel()
            np.add.at(histler[i, j], a, b * (1 - o))
            np.add.at(histler[i, j], u, b * o)
    return histler


def blok_normalizasyonu(histler):
    hy, hx, _ = histler.shape
    vektorler = []
    for i in range(hy - BLOK + 1):
        for j in range(hx - BLOK + 1):
            v = histler[i:i + BLOK, j:j + BLOK].ravel()
            v = v / np.sqrt(np.sum(v ** 2) + 1e-6)
            v = np.minimum(v, 0.2)
            v = v / np.sqrt(np.sum(v ** 2) + 1e-6)
            vektorler.append(v)
    return np.concatenate(vektorler)


def hog_gorsellestir(histler, olcek=2):
    hy, hx, _ = histler.shape
    boyut = HUCRE * olcek
    resim = np.zeros((hy * boyut, hx * boyut), dtype=np.float32)
    en_buyuk = np.percentile(histler, 99)
    en_buyuk = en_buyuk if en_buyuk > 0 else 1
    yaricap = boyut / 2 - 1

    for i in range(hy):
        for j in range(hx):
            cy, cx = i * boyut + boyut / 2, j * boyut + boyut / 2
            for s in range(SELE_SAYISI):
                deger = min(histler[i, j, s] / en_buyuk, 1.0)
                if deger <= 0:
                    continue
                aci = np.deg2rad((s + 0.5) * SELE_GENISLIGI + 90)
                dx, dy = yaricap * np.cos(aci), yaricap * np.sin(aci)
                p1 = (int(round(cx - dx)), int(round(cy - dy)))
                p2 = (int(round(cx + dx)), int(round(cy + dy)))
                cv2.line(resim, p1, p2, float(deger), 1)

    resim = np.clip(resim, 0, 1)
    return (resim * 255).astype(np.uint8)


def main():
    renkli = cv2.imread(RESIM)
    if renkli is None:
        raise FileNotFoundError(f"Resim okunamadı: {RESIM}")
    gri = cv2.cvtColor(renkli, cv2.COLOR_BGR2GRAY)

    buyukluk, aci = gradyan_hesapla(gri)
    histler = hucre_histogramlari(buyukluk, aci)
    oznitelik = blok_normalizasyonu(histler)

    print(f"Hücre sayısı: {histler.shape[0]} x {histler.shape[1]}")
    print(f"Öznitelik vektörü boyutu: {oznitelik.shape[0]}")

    hog_resmi = hog_gorsellestir(histler)
    gradyan_resmi = cv2.normalize(buyukluk, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    cv2.imwrite(os.path.join(KLASOR, "hog_cikti.png"), hog_resmi)
    cv2.imwrite(os.path.join(KLASOR, "hog_gradyan.png"), gradyan_resmi)
    print("Kaydedildi: hog_cikti.png, hog_gradyan.png")

    cv2.imshow("Girdi (gri)", gri)
    cv2.imshow("Gradyan buyuklugu", gradyan_resmi)
    cv2.imshow("HOG oznitelik resmi", hog_resmi)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()