import requests, json

# Data yang sudah dikoreksi dari screenshot user
rows = [
    # Row 1 (4/20/2024) - DIKOREKSI: TAVG=26.8, DDD_X=70
    {"TN":25.1,"TX":29.8,"TAVG":26.8,"RH_AVG":87,"RR":0.1,"SS":8.6,"FF_X":2,"DDD_X":70,"FF_AVG":0,"DDD_CAR":1,"RR_1_Hari_Lalu":0,"RH_AVG_1_Hari_Lalu":74,"TAVG_1_Hari_Lalu":29.6},
    # Row 2 (4/21/2024) - DIKOREKSI: SS=0, TAVG_1_Hari_Lalu=26.8
    {"TN":24.7,"TX":34,"TAVG":29.9,"RH_AVG":75,"RR":24.6,"SS":0,"FF_X":2,"DDD_X":250,"FF_AVG":0,"DDD_CAR":1,"RR_1_Hari_Lalu":0.1,"RH_AVG_1_Hari_Lalu":87,"TAVG_1_Hari_Lalu":26.8},
    # Row 3 (4/22/2024) - DIKOREKSI: TAVG_1_Hari_Lalu=29.9
    {"TN":25,"TX":34.3,"TAVG":28.6,"RH_AVG":79,"RR":0.5,"SS":8.3,"FF_X":3,"DDD_X":340,"FF_AVG":1,"DDD_CAR":1,"RR_1_Hari_Lalu":24.6,"RH_AVG_1_Hari_Lalu":75,"TAVG_1_Hari_Lalu":29.9},
]

r = requests.post('http://127.0.0.1:5000/api/predict-batch', json={'data': rows})
res = r.json()

print("=== VERIFIKASI DENGAN NILAI YANG BENAR ===")
print(f"{'Row':<6} {'Hasil Saya':<15} {'Hasil Batch User':<20}")
print("-" * 45)
expected = [6.98, 2.8, 2.5]
for i, x in enumerate(res['results']):
    match = "✅" if abs(x['probabilitas_ekstrem'] - expected[i]) < 0.5 else "❌"
    print(f"Row {x['row']:<3} {x['probabilitas_ekstrem']:>8.2f}%       {expected[i]:>8.2f}%          {match}")
