import os
import time

import cv2
import numpy as np

KLASOR = os.path.dirname(os.path.abspath(__file__))
RESIM = os.path.join(KLASOR, "peanuts.jpg")


def main():
    renkli = cv2.imread(RESIM)
    if renkli is None:
        raise FileNotFoundError(f"Resim okunamadı: {RESIM}")
    gri = cv2.cvtColor(renkli, cv2.COLOR_BGR2GRAY)

    orb = cv2.ORB_create(nfeatures=1000)

    t = time.time()
    noktalar, tanimlayicilar = orb.detectAndCompute(gri, None)
    sure = time.time() - t

    print(f"Bulunan anahtar nokta sayısı: {len(noktalar)}")
    print(f"Tanımlayıcı matrisi boyutu: {tanimlayicilar.shape} ({tanimlayicilar.dtype})")
    print(f"Her nokta için {tanimlayicilar.shape[1]} bayt = {tanimlayicilar.shape[1] * 8} bitlik ikili tanımlayıcı")
    print(f"Süre: {sure * 1000:.1f} ms")

    en_guclu = sorted(noktalar, key=lambda kp: kp.response, reverse=True)[:150]
    zengin = cv2.drawKeypoints(
        renkli, en_guclu, None, color=(0, 255, 0),
        flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
    )
    sade = cv2.drawKeypoints(renkli, noktalar, None, color=(0, 0, 255))

    bitler = np.unpackbits(tanimlayicilar[:100], axis=1) * 255
    bit_resmi = cv2.resize(bitler, (bitler.shape[1] * 3, bitler.shape[0] * 3),
                           interpolation=cv2.INTER_NEAREST)

    cv2.imwrite(os.path.join(KLASOR, "orb_cikti.png"), zengin)
    cv2.imwrite(os.path.join(KLASOR, "orb_noktalar.png"), sade)
    cv2.imwrite(os.path.join(KLASOR, "orb_tanimlayici_bitleri.png"), bit_resmi)
    print("Kaydedildi: orb_cikti.png, orb_noktalar.png, orb_tanimlayici_bitleri.png")

    cv2.imshow("En guclu 150 ORB noktasi (olcek ve yon)", zengin)
    cv2.imshow("ORB noktalar", sade)
    cv2.imshow("Ilk 100 noktanin 256 bitlik tanimlayicisi", bit_resmi)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()