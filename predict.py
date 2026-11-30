import cv2
import numpy as np
import tensorflow as tf
from preprocessing import preprocess_image
from database import insert_prediction, init_db


CLASS_MAP = None


def load_model(model_path):
    model = tf.keras.models.load_model(model_path)
    return model


def prepare_image_for_model(path, size=(224, 224)):
    color, gray = preprocess_image(path, size)
    img = cv2.cvtColor(color, cv2.COLOR_BGR2RGB)
    img = img.astype('float32') / 255.0
    img = np.expand_dims(img, axis=0)
    return img


def predict_image(model, img_path, class_names=None):
    img = prepare_image_for_model(img_path)
    preds = model.predict(img)[0]
    idx = int(np.argmax(preds))
    label = class_names[idx] if class_names else str(idx)
    confidence = float(preds[idx])
    return label, confidence, preds


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    parser.add_argument('--img', required=True)
    parser.add_argument('--classes', required=False, help='Optional class names file (one per line)')
    args = parser.parse_args()
    if args.classes:
        with open(args.classes) as f:
            classes = [l.strip() for l in f.readlines()]
    else:
        classes = None
    model = load_model(args.model)
    init_db()
    label, conf, preds = predict_image(model, args.img, classes)
    insert_prediction(args.img, label, conf)
    print('Predicted:', label, conf)
