import cv2
import numpy as np
import os


def read_image(path):
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Image not found: {path}")
    return img


def resize_image(img, size=(224, 224)):
    return cv2.resize(img, size, interpolation=cv2.INTER_AREA)


def to_grayscale(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def median_denoise(img, ksize=5):
    return cv2.medianBlur(img, ksize)


def hist_equalization(img_gray):
    return cv2.equalizeHist(img_gray)


def preprocess_image(path, size=(224, 224)):
    img = read_image(path)
    img_resized = resize_image(img, size)
    gray = to_grayscale(img_resized)
    denoised = median_denoise(gray, 5)
    equalized = hist_equalization(denoised)
    # return both color resized and preprocessed gray
    return img_resized, equalized


def batch_preprocess(input_dir, output_dir=None, size=(224, 224)):
    os.makedirs(output_dir, exist_ok=True) if output_dir else None
    records = []
    for root, _, files in os.walk(input_dir):
        for f in files:
            if f.lower().endswith(('.png', '.jpg', '.jpeg')):
                p = os.path.join(root, f)
                color, proc = preprocess_image(p, size)
                if output_dir:
                    rel = os.path.relpath(root, input_dir)
                    target_dir = os.path.join(output_dir, rel)
                    os.makedirs(target_dir, exist_ok=True)
                    save_path = os.path.join(target_dir, f)
                    cv2.imwrite(save_path, proc)
                records.append((p, proc.shape))
    return records


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=False)
    args = parser.parse_args()
    print('Running batch preprocess...')
    recs = batch_preprocess(args.input, args.output)
    print(f'Processed {len(recs)} images')
