import pyodbc

# НАЛАШТУВАННЯ ПІДКЛЮЧЕННЯ
# Ми взяли це точно з ваших скріншотів
CONN_STR = (
    r'DRIVER={ODBC Driver 17 for SQL Server};'
    r'SERVER=.\SQLEXPRESS;'
    r'DATABASE=MilitaryDetectionDB;'
    r'Trusted_Connection=yes;'
    r'TrustServerCertificate=yes;'
)

def save_detection_to_db(image_name, v_type, v_status, conf):
    """
    Зберігає результат у БД.
    """
    try:
        # Підключення
        conn = pyodbc.connect(CONN_STR)
        cursor = conn.cursor()
        
        # SQL запит
        query = """
            INSERT INTO DetectionLogs (image_name, vehicle_type, vehicle_status, confidence)
            VALUES (?, ?, ?, ?)
        """
        # Виконання
        cursor.execute(query, (image_name, v_type, v_status, float(conf)))
        
        # Фіксація змін (Save)
        conn.commit()
        
        # Закриття
        cursor.close()
        conn.close()
        print(f"✅ [DB] Запис збережено: {v_status}")
        
    except Exception as e:
        # Виводимо помилку, але не зупиняємо програму
        print(f"⚠️ [DB Error] Не вдалося зберегти в БД: {e}")