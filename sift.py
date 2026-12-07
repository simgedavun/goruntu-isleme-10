import os

import cv2
import numpy as np

KLASOR = os.path.dirname(os.path.abspath(__file__))
RESIM = os.path.join(KLASOR, "peanuts.jpg")


def main():
    renkli = cv2.imread(RESIM)
    if renkli is None:
        raise FileNotFoundError(f"Resim okunamadı: {RESIM}")
    gri = cv2.cvtColor(renkli, cv2.COLOR_BGR2GRAY)

    sift = cv2.SIFT_create()
    noktalar, tanimlayicilar = sift.detectAndCompute(gri, None)

    print(f"Bulunan anahtar nokta sayısı: {len(noktalar)}")
    print(f"Tanımlayıcı matrisi boyutu: {tanimlayicilar.shape}")

    boyutlar = np.array([kp.size for kp in noktalar])
    print(f"Anahtar nokta ölçekleri: en küçük {boyutlar.min():.1f}, en büyük {boyutlar.max():.1f}")

    zengin = cv2.drawKeypoints(
        renkli, noktalar, None, color=(0, 255, 0),
        flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
    )
    sade = cv2.drawKeypoints(renkli, noktalar, None, color=(0, 0, 255))

    en_buyuk = sorted(noktalar, key=lambda kp: kp.size, reverse=True)[:100]
    buyuk = cv2.drawKeypoints(
        renkli, en_buyuk, None, color=(0, 255, 255),
        flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
    )

    cv2.imwrite(os.path.join(KLASOR, "sift_cikti.png"), zengin)
    cv2.imwrite(os.path.join(KLASOR, "sift_noktalar.png"), sade)
    cv2.imwrite(os.path.join(KLASOR, "sift_en_buyuk_100.png"), buyuk)
    print("Kaydedildi: sift_cikti.png, sift_noktalar.png, sift_en_buyuk_100.png")

    cv2.imshow("SIFT (olcek ve yon)", zengin)
    cv2.imshow("SIFT noktalar", sade)
    cv2.imshow("Olcegi en buyuk 100 SIFT noktasi", buyuk)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()