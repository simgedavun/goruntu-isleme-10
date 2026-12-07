import os
import time

import cv2
import numpy as np

SELE_SAYISI = 8
SELE_GENISLIGI = 256 // SELE_SAYISI
KLASOR = os.path.dirname(os.path.abspath(__file__))
RESIM = os.path.join(KLASOR, "peanuts.jpg")


def histogram_mod_yavas(gri, n):
    r = n // 2
    sele = (gri // SELE_GENISLIGI).astype(np.uint8)
    dolgulu = cv2.copyMakeBorder(sele, r, r, r, r, cv2.BORDER_REFLECT_101)
    h, w = gri.shape
    cikti = np.zeros((h, w), dtype=np.uint8)

    for y in range(h):
        for x in range(w):
            komsuluk = dolgulu[y:y + n, x:x + n]
            hist = np.bincount(komsuluk.ravel(), minlength=SELE_SAYISI)
            cikti[y, x] = np.argmax(hist)
    return cikti


def histogram_mod_hizli(gri, n):
    sele = gri // SELE_GENISLIGI
    sayimlar = np.zeros((SELE_SAYISI,) + gri.shape, dtype=np.float32)
    for b in range(SELE_SAYISI):
        maske = (sele == b).astype(np.float32)
        sayimlar[b] = cv2.boxFilter(maske, -1, (n, n), normalize=False,
                                    borderType=cv2.BORDER_REFLECT_101)
    return np.argmax(sayimlar, axis=0).astype(np.uint8)


def main():
    n = int(input("Komşuluk boyutu n (tek sayı, örn. 5): ") or 5)
    if n % 2 == 0:
        raise ValueError("n tek sayı olmalı (3, 5, 7, ...)")

    gri = cv2.imread(RESIM, cv2.IMREAD_GRAYSCALE)
    if gri is None:
        raise FileNotFoundError(f"Resim okunamadı: {RESIM}")

    t = time.time()
    sele_id = histogram_mod_hizli(gri, n)
    print(f"Süre: {time.time() - t:.3f} sn")

    cikti = (sele_id * 32).astype(np.uint8)
    cikti_yolu = os.path.join(KLASOR, f"cikti_n{n}.png")
    cv2.imwrite(cikti_yolu, cikti)
    print(f"Kaydedildi: {cikti_yolu}  | sele id aralığı: {sele_id.min()}-{sele_id.max()}")

    cv2.imshow("Girdi (gri)", gri)
    cv2.imshow(f"Cikti (n={n}) x32", cikti)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()