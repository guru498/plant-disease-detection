import sqlite3
from datetime import datetime


DB_PATH = 'predictions.db'


def init_db(db_path=DB_PATH):
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute('''
    CREATE TABLE IF NOT EXISTS predictions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        image_path TEXT,
        predicted_class TEXT,
        confidence REAL,
        timestamp TEXT
    )
    ''')
    conn.commit()
    conn.close()


def insert_prediction(image_path, predicted_class, confidence, db_path=DB_PATH):
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute('''INSERT INTO predictions (image_path, predicted_class, confidence, timestamp)
                   VALUES (?, ?, ?, ?)''', (image_path, predicted_class, float(confidence), datetime.utcnow().isoformat()))
    conn.commit()
    conn.close()


def fetch_predictions(limit=100, db_path=DB_PATH):
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute('SELECT id, image_path, predicted_class, confidence, timestamp FROM predictions ORDER BY id DESC LIMIT ?', (limit,))
    rows = cur.fetchall()
    conn.close()
    return rows


if __name__ == '__main__':
    init_db()
    print('Database initialized:', DB_PATH)
