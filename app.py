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
        
        # Safety net: paksa semua kolom numerik ke float agar konsisten
        numeric_cols = [c for c in df_input.columns if c != 'DDD_CAR']
        df_input[numeric_cols] = df_input[numeric_cols].apply(pd.to_numeric, errors='coerce')
        
        # 3. PROSES DATA SESUAI STANDAR JUPYTER KEMARIN
        # Terapkan Label Encoder HANYA jika DDD_CAR berupa teks (bukan angka)
        if le and 'DDD_CAR' in df_input.columns:
            sample_val = str(df_input['DDD_CAR'].iloc[0]).strip()
            if not sample_val.replace('.','',1).replace('-','',1).isdigit():
                df_input['DDD_CAR'] = le.transform(df_input['DDD_CAR'].astype(str))
            else:
                df_input['DDD_CAR'] = pd.to_numeric(df_input['DDD_CAR'], errors='coerce')
            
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

@app.route('/api/predict-batch', methods=['POST'])
def predict_batch():
    """Endpoint untuk batch prediction dari array data CSV."""
    try:
        data_list = request.json.get('data', [])
        if not data_list:
            return jsonify({'status': 'error', 'message': 'Data kosong'}), 400
        
        df_input = pd.DataFrame(data_list)
        
        # Cast semua kolom numerik ke float
        numeric_cols = [c for c in df_input.columns if c != 'DDD_CAR']
        df_input[numeric_cols] = df_input[numeric_cols].apply(pd.to_numeric, errors='coerce')
        
        # Label encode DDD_CAR HANYA jika berupa teks (bukan angka)
        if le and 'DDD_CAR' in df_input.columns:
            sample_val = str(df_input['DDD_CAR'].iloc[0]).strip()
            if not sample_val.replace('.','',1).replace('-','',1).isdigit():
                df_input['DDD_CAR'] = le.transform(df_input['DDD_CAR'].astype(str))
            else:
                df_input['DDD_CAR'] = pd.to_numeric(df_input['DDD_CAR'], errors='coerce')
        
        # Paksa urutan kolom sesuai model
        df_input = df_input[fitur_columns]
        
        # Batch predict
        probas = model.predict_proba(df_input)[:, 1]
        CUSTOM_THRESHOLD = 0.10
        
        results = []
        for i, proba in enumerate(probas):
            results.append({
                'row': i + 1,
                'probabilitas_ekstrem': round(float(proba) * 100, 2),
                'potensi_ekstrem_besok': 1 if proba >= CUSTOM_THRESHOLD else 0
            })
        
        return jsonify({
            'status': 'success',
            'results': results,
            'summary': {
                'total': len(results),
                'ekstrem': sum(1 for r in results if r['potensi_ekstrem_besok'] == 1),
                'tidak_ekstrem': sum(1 for r in results if r['potensi_ekstrem_besok'] == 0)
            }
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