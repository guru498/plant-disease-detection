# Plant Disease Detection Using Digital Image Processing and Deep Learning

This project implements an end-to-end pipeline for plant disease detection using the PlantVillage dataset.

Folder structure
```
PlantDiseaseDetection/
│
├── dataset/                # Place PlantVillage dataset here (class subfolders)
├── models/                 # Trained model output
├── notebooks/              # Optional Jupyter notebooks
├── preprocessing.py
├── segmentation.py
├── feature_extraction.py
├── train.py
├── predict.py
├── app.py                  # Streamlit GUI
├── database.py             # SQLite helper
├── requirements.txt
└── README.md
```

Installation

1. Create and activate virtualenv

```bash
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Dataset Preparation

- Download PlantVillage dataset and place extracted folder under `dataset/`.
- The dataset is expected to be organized as `dataset/<class_name>/*.jpg`.

Training

```bash
python train.py --data dataset/PlantVillage --epochs 25
```

Testing / Prediction

```bash
python predict.py --model models/plant_cnn.h5 --img path/to/test.jpg
```

Run GUI

```bash
streamlit run app.py
```

Documentation and additional artifacts are included in the `docs/` folder.
