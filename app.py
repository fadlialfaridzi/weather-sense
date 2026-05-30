from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import pandas as pd

app = Flask(__name__)
CORS(app)  # Izinkan request dari Laravel (port 8000)

# 1. MUAT SEMUA OTAK MODEL YANG SUDAH DIEKSPOR
model = joblib.load('model_rf_hujan.pkl')
fitur_columns = joblib.load('fitur_model.pkl')

try:
    le = joblib.load('label_encoder_hujan.pkl')
except:
    le = None

@app.route('/api/predict-ekstrem', methods=['POST'])
def predict():
    try:
        # 2. TERIMA DATA MENTAH DARI LARAVEL
        data = request.json
        
        # Ubah data dari Laravel menjadi DataFrame
        df_input = pd.DataFrame([data])
        
        # 3. PROSES DATA SESUAI STANDAR JUPYTER KEMARIN
        # Terapkan Label Encoder jika user mengirimkan arah angin 'DDD_CAR' berbentuk teks
        if le and 'DDD_CAR' in df_input.columns:
            df_input['DDD_CAR'] = le.transform(df_input['DDD_CAR'].astype(str))
            
        # PAKSA urutan kolomnya harus sama persis dengan 'fitur_model.pkl'
        # Ini kunci agar model tidak salah membaca parameter cuaca!
        df_input = df_input[fitur_columns]
        
        # 4. HITUNG PROBABILITAS (Bukan tebakan mentah)
        proba_ekstrem = model.predict_proba(df_input)[:, 1][0]
        
        # 5. TERAPKAN CUSTOM THRESHOLD 10% YANG SUDAH KITA AKALI
        CUSTOM_THRESHOLD = 0.10
        status_prediksi = 1 if proba_ekstrem >= CUSTOM_THRESHOLD else 0
        
        # 6. KIRIM BALIK HASILNYA KE LARAVEL
        return jsonify({
            'status': 'success',
            'probabilitas_ekstrem': round(float(proba_ekstrem) * 100, 2), # dalam persen
            'potensi_ekstrem_besok': status_prediksi
        })
        
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 400

@app.route('/api/model-info', methods=['GET'])
def model_info():
    """Endpoint untuk mengambil informasi model: feature importance, metadata, dll."""
    try:
        # Feature Importance dari Random Forest
        importances = model.feature_importances_
        fi_data = {str(col): round(float(val) * 100, 2) for col, val in zip(fitur_columns, importances)}
        
        # Urutkan dari terbesar ke terkecil
        fi_sorted = dict(sorted(fi_data.items(), key=lambda x: x[1], reverse=True))

        # Label deskriptif untuk setiap fitur
        label_map = {
            'TN': 'Suhu Minimum (TN)',
            'TX': 'Suhu Maksimum (TX)',
            'TAVG': 'Suhu Rata-rata (TAVG)',
            'RH_AVG': 'Kelembapan Rata-rata (RH_AVG)',
            'RR': 'Curah Hujan (RR)',
            'SS': 'Lama Penyinaran (SS)',
            'FF_X': 'Kec. Angin Maks (FF_X)',
            'DDD_X': 'Arah Angin Maks (DDD_X)',
            'FF_AVG': 'Kec. Angin Rata-rata (FF_AVG)',
            'DDD_CAR': 'Arah Angin Dominan (DDD_CAR)',
            'RR_1_Hari_Lalu': 'Curah Hujan Kemarin',
            'RH_AVG_1_Hari_Lalu': 'Kelembapan Kemarin',
            'TAVG_1_Hari_Lalu': 'Suhu Rata-rata Kemarin',
        }

        return jsonify({
            'status': 'success',
            'feature_importance': {
                'labels': [label_map.get(k, k) for k in fi_sorted.keys()],
                'keys': list(fi_sorted.keys()),
                'values': list(fi_sorted.values())
            },
            'model_metadata': {
                'algorithm': 'Random Forest Classifier',
                'n_estimators': model.n_estimators,
                'n_features': model.n_features_in_,
                'classes': [int(c) for c in model.classes_],
                'custom_threshold': 0.10
            }
        })
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 400

if __name__ == '__main__':
    # Jalankan di port 5000
    app.run(host='0.0.0.0', port=5000, debug=True)