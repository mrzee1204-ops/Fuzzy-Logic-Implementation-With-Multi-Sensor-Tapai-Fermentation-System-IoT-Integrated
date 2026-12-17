import numpy as np
import pandas as pd

# 1. Baca CSV dengan pemisah titik koma (;) dan desimal koma (,)
df = pd.read_csv("log_suhu.csv", sep=";", decimal=",")

# Bersihkan spasi berlebih pada nama kolom jika ada
df.columns = df.columns.str.strip()

# 2. Konversi kolom 'waktu' dari format "menit detik" (misal "1 02") ke angka menit desimal
def konversi_ke_menit(val):
    if isinstance(val, str):
        bagian = val.strip().split()
        if len(bagian) == 2:
            menit = float(bagian[0])
            detik = float(bagian[1])
            return menit + (detik / 60.0)
        elif len(bagian) == 1:
            return float(bagian[0])
    return float(val)

t = df["waktu"].apply(konversi_ke_menit).to_numpy()
T = df["suhu"].astype(float).to_numpy()

SP, T0 = 35.0, T[0]

# 3. Rise time 10% -> 90%
lo, hi = T0 + 0.1 * (SP - T0), T0 + 0.9 * (SP - T0)
# Cek apakah suhu pernah mencapai batas lo dan hi
t10 = t[np.argmax(T >= lo)] if np.any(T >= lo) else np.nan
t90 = t[np.argmax(T >= hi)] if np.any(T >= hi) else np.nan
rise_time = t90 - t10

# 4. Overshoot pada transien awal (0-60 menit)
win = t <= 60
Tmax = T[win].max()
os_c = max(Tmax - SP, 0.0)
os_pct = (os_c / (SP - T0)) * 100.0 if SP != T0 else 0.0

# 5. Settling time (pita +-0.5 °C)
out = np.abs(T - SP) > 0.5
if out.any():
    idx_terakhir_luar = np.where(out)[0][-1]
    # Settling time diambil pada titik tepat setelah keluar terakhir kali (jika ada)
    ts = t[idx_terakhir_luar + 1] if (idx_terakhir_luar + 1) < len(t) else t[idx_terakhir_luar]
else:
    ts = t[0]

# 6. Metrik fase tunak (steady-state)
e = T[t >= ts] - SP
mae  = np.mean(np.abs(e))
rmse = np.sqrt(np.mean(e**2))
sse  = e.mean()                 # error tunak (steady-state error)
emax = np.max(np.abs(e))        # simpangan maksimum

# 7. Tampilkan hasil dengan format yang jelas
print(f"Suhu Awal (T0)     : {T0:.2f} °C")
print(f"Suhu Maksimum      : {Tmax:.2f} °C")
print(f"Rise Time (10-90%) : {rise_time:.2f} menit")
print(f"Overshoot (°C)     : {os_c:.2f} °C")
print(f"Overshoot (%)      : {os_pct:.2f} %")
print(f"Settling Time (ts) : {ts:.2f} menit")
print(f"MAE                : {mae:.4f} °C")
print(f"RMSE               : {rmse:.4f} °C")
print(f"Steady-State Error : {sse:.4f} °C")
print(f"Simpangan Maks     : {emax:.4f} °C")