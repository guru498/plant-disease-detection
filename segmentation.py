import cv2
import numpy as np


def otsu_threshold(img_gray):
    # img_gray should be single-channel uint8
    blur = cv2.GaussianBlur(img_gray, (5, 5), 0)
    _, th = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return th


def kmeans_segmentation(img_color, k=2, attempts=10):
    # reshape image to a 2D array of pixels
    Z = img_color.reshape((-1, 3))
    Z = np.float32(Z)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
    _, labels, centers = cv2.kmeans(Z, k, None, criteria, attempts, cv2.KMEANS_RANDOM_CENTERS)
    centers = np.uint8(centers)
    res = centers[labels.flatten()]
    segmented = res.reshape((img_color.shape))
    return segmented, labels.reshape((img_color.shape[0], img_color.shape[1]))


if __name__ == '__main__':
    import argparse
    from preprocessing import preprocess_image

    p = argparse.ArgumentParser()
    p.add_argument('--img', required=True)
    args = p.parse_args()
    color, gray = preprocess_image(args.img)
    th = otsu_threshold(gray)
    seg, labels = kmeans_segmentation(color, k=2)
    cv2.imwrite('otsu.png', th)
    cv2.imwrite('kmeans.png', seg)
    print('Saved otsu.png and kmeans.png')
