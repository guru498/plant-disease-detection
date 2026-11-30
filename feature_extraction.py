import cv2
import numpy as np
from skimage.feature import greycomatrix, greycoprops


def color_histogram(img, bins=8):
    # img in BGR
    chans = cv2.split(img)
    features = []
    for ch in chans:
        hist = cv2.calcHist([ch], [0], None, [bins], [0, 256])
        hist = cv2.normalize(hist, hist).flatten()
        features.extend(hist.tolist())
    return np.array(features)


def texture_glcm(img_gray, distances=[1], angles=[0], levels=256):
    if img_gray.dtype != np.uint8:
        img_gray = (255 * (img_gray - img_gray.min()) / (img_gray.ptp() + 1e-8)).astype('uint8')
    glcm = greycomatrix(img_gray, distances=distances, angles=angles, levels=levels, symmetric=True, normed=True)
    feats = {}
    feats['contrast'] = greycoprops(glcm, 'contrast')[0, 0]
    feats['dissimilarity'] = greycoprops(glcm, 'dissimilarity')[0, 0]
    feats['homogeneity'] = greycoprops(glcm, 'homogeneity')[0, 0]
    feats['energy'] = greycoprops(glcm, 'energy')[0, 0]
    feats['correlation'] = greycoprops(glcm, 'correlation')[0, 0]
    return feats


def shape_features(img_gray):
    # threshold and find contours
    _, th = cv2.threshold(img_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return {'area': 0, 'perimeter': 0, 'circularity': 0}
    c = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(c)
    perimeter = cv2.arcLength(c, True)
    circularity = 4 * np.pi * area / (perimeter ** 2 + 1e-8)
    return {'area': float(area), 'perimeter': float(perimeter), 'circularity': float(circularity)}


def extract_all_features(img_color, img_gray):
    color_feats = color_histogram(img_color)
    texture_feats = texture_glcm(img_gray)
    shape_feats = shape_features(img_gray)
    features = {
        'color_histogram': color_feats.tolist(),
        'texture': texture_feats,
        'shape': shape_feats
    }
    return features


if __name__ == '__main__':
    import argparse
    from preprocessing import preprocess_image

    p = argparse.ArgumentParser()
    p.add_argument('--img', required=True)
    args = p.parse_args()
    color, gray = preprocess_image(args.img)
    feats = extract_all_features(color, gray)
    import pprint
    pprint.pprint(feats)
