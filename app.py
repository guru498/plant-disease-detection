import streamlit as st
from predict import load_model, predict_image
from database import init_db, insert_prediction, fetch_predictions
import os

MODEL_PATH = 'models/plant_cnn.h5'


DISEASE_INFO = {
    # sample entries — extend for full PlantVillage classes
    'Apple___Apple_scab': {
        'info': 'Apple scab is a fungal disease that causes dark lesions on leaves and fruit.',
        'treatment': 'Prune affected areas, use fungicides, and practice crop rotation.'
    },
}


def main():
    st.title('Plant Disease Detection')
    st.markdown('Upload a leaf image to predict disease using a CNN model.')

    uploaded = st.file_uploader('Choose an image', type=['jpg', 'jpeg', 'png'])
    if uploaded is not None:
        img_bytes = uploaded.read()
        with open('temp_upload.jpg', 'wb') as f:
            f.write(img_bytes)
        st.image('temp_upload.jpg', caption='Uploaded Image', use_column_width=True)

        if st.button('Predict'):
            if not os.path.exists(MODEL_PATH):
                st.error('Model not found. Train model first and place it at models/plant_cnn.h5')
                return
            model = load_model(MODEL_PATH)
            # optionally load class names
            classes = None
            label, conf, preds = predict_image(model, 'temp_upload.jpg', classes)
            init_db()
            insert_prediction('temp_upload.jpg', label, conf)
            st.success(f'Prediction: {label} ({conf*100:.2f}%)')
            info = DISEASE_INFO.get(label, None)
            if info:
                st.write('Disease information:')
                st.write(info['info'])
                st.write('Recommended treatment:')
                st.write(info['treatment'])
            else:
                st.info('No disease info available for this class.')

    st.sidebar.header('Predictions DB')
    if st.sidebar.button('Show recent predictions'):
        init_db()
        rows = fetch_predictions(50)
        for r in rows:
            st.sidebar.write({'id': r[0], 'path': r[1], 'class': r[2], 'conf': r[3], 'ts': r[4]})


if __name__ == '__main__':
    main()
