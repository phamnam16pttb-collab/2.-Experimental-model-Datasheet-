import math
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import least_squares

# BƯỚC 1. SỐ LIỆU THẬT TỪ DATASHEET
THOI_GIAN = [5/60, 10/60, 15/60, 20/60, 0.5, 0.75, 1, 2, 3, 4, 5, 6, 8, 10, 20]

# Bảng xả: với mỗi điện áp cắt (V/cell), đây là DÒNG XẢ (A) để pin cạn đúng sau các mốc ở trên
BANG_XA = {
    1.85: [30.5, 21.3, 15.9, 13.0, 10.0, 7.16, 5.59, 3.09, 2.17, 1.70, 1.42, 1.24, 0.969, 0.803, 0.441],
    1.80: [33.9, 22.9, 16.9, 13.7, 10.4, 7.34, 5.74, 3.15, 2.21, 1.74, 1.45, 1.27, 0.989, 0.822, 0.445],
    1.75: [37.5, 24.5, 17.8, 14.3, 10.7, 7.53, 5.86, 3.20, 2.25, 1.78, 1.49, 1.29, 1.02, 0.834, 0.450],
    1.70: [41.2, 26.0, 18.4, 14.8, 11.0, 7.68, 5.95, 3.26, 2.29, 1.81, 1.52, 1.32, 1.04, 0.849, 0.458],
    1.65: [43.4, 27.1, 19.2, 15.4, 11.2, 7.86, 6.06, 3.31, 2.33, 1.85, 1.55, 1.35, 1.05, 0.864, 0.464],
    1.60: [46.5, 28.2, 20.0, 16.1, 11.6, 7.99, 6.17, 3.36, 2.37, 1.89, 1.58, 1.37, 1.07, 0.877, 0.467]}

# Dung lượng khả dụng theo nhiệt độ (chỉ để tham khảo, chưa dùng trong mô phỏng)
NHIET_DO = [-20, -10, 0, 5, 10, 20, 25, 30, 40, 45]
HE_SO_NHIET = [0.46, 0.66, 0.86, 0.89, 0.93, 0.98, 1.0, 1.02, 1.03, 1.05]

# Chia dữ liệu làm hai nhóm: nhóm "học" để tìm thông số, nhóm "thi" để kiểm tra
MUC_HOC = [1.85, 1.75, 1.60]
MUC_THI = [1.80, 1.70, 1.65]

def lay_diem(cac_muc):
    """Gom các điểm đo thành danh sách (dòng xả, thời gian thật, điện áp cắt của cả pin)."""
    diem = []
    for muc in cac_muc:
        for I, t in zip(BANG_XA[muc], THOI_GIAN):
            diem.append((I, t, muc * 6))      # pin 12V có 6 cell nên nhân 6
    return diem


DIEM_HOC = lay_diem(MUC_HOC)
DIEM_THI = lay_diem(MUC_THI)

# BƯỚC 2. THÔNG SỐ CỐ ĐỊNH (lấy từ datasheet) VÀ 6 THÔNG SỐ CẦN TÌM
C = 9.0               # Dung lượng (Ah)
C1 = 3000.0           # Tụ nhánh phân cực (F)
A_ov, B_ov = 60.0, 8.0    # Quá thế khi sạc (giá trị mặc định, chưa có số liệu để tìm)
eta = 0.95            # Hiệu suất sạc
V_cat = 6 * 1.75      # Điện áp cắt xả = 10.5 V
V_cv = 14.4           # Điện áp CV (V)
V_float = 13.65       # Điện áp Float (V)
I_cc = 2.7            # Dòng sạc tối đa theo datasheet (A)
I_cuoi = 0.02 * C     # Dòng kết thúc CV (A)
I_float = 0.015 * C   # Dòng Float (A)
SOC_BANG = [0.0, 0.25, 0.5, 0.75, 1.0]

P_DAU = [1.2, 2.0, 10.0, 11.5, 0.019, 0.012]            # giá trị đoán ban đầu
CAN_DUOI = [1.0, 0.0, 1.0, 10.8, 0.010, 0.002]          # giới hạn nhỏ nhất cho phép
CAN_TREN = [1.5, 15.0, 40.0, 11.9, 0.040, 0.060]        # giới hạn lớn nhất cho phép

# BƯỚC 3. MÔ HÌNH PIN (giống Part2): TÍNH SAU MỖI BƯỚC THỜI GIAN dt (giây)
def tinh_buoc(soc, v1, I, dt, p, soc_min=0.0):
    k, Ak, Bk, E0, R0, R1 = p
    E_bang = [E0, 11.95, 12.25, 12.55, 12.85]

    # (a) Dòng hiệu dụng: xả theo Peukert, sạc hao 5 %
    if I > 0:
        I_hd = I * (I / (C / 20)) ** (k - 1)
    else:
        I_hd = eta * I

    # (b) Mức điện còn lại SOC
    soc = soc - I_hd * dt / (3600 * C)
    soc = min(max(soc, soc_min), 1.0)

    # (c) Điện áp "độ trễ" của nhánh RC
    a = math.exp(-dt / (R1 * C1))
    v1 = v1 * a + R1 * I * (1 - a)

    # (d) Điện áp hai cực pin
    V = float(np.interp(soc, SOC_BANG, E_bang)) - I * R0 - v1
    if I > 0:
        V = V - Ak * (I / C) * math.exp(-Bk * soc)
    else:
        V = V - A_ov * (I / C) * math.exp(B_ov * (soc - 1))
    return V, soc, v1

# BƯỚC 4. HÀM ĐO "MÔ HÌNH XẢ ĐƯỢC BAO LÂU" (dùng để so với datasheet)
def thoi_gian_xa(I, V_ngung, p, dt=15):
    """Cho pin xả dòng I đến khi điện áp chạm V_ngung, trả về thời gian (giờ)."""
    soc, v1, t = 1.0, 0.0, 0
    v_truoc = 12.9
    while t < 22 * 3600:
        V, soc, v1 = tinh_buoc(soc, v1, I, dt, p, soc_min=-0.3)
        if V <= V_ngung:
            # điểm chạm nằm giữa hai bước: tính chính xác bằng tỉ lệ
            t_cham = t + dt * (v_truoc - V_ngung) / (v_truoc - V)
            return t_cham / 3600
        v_truoc = V
        t = t + dt
    return 50.0        # không bao giờ chạm ngưỡng: coi như rất sai

# BƯỚC 5. TỰ TÌM 6 THÔNG SỐ SAO CHO MÔ HÌNH KHỚP DATASHEET
def do_lech(p):
    """Độ lệch giữa mô hình và datasheet. Bằng 0 nghĩa là khớp hoàn toàn."""
    ds = []
    for I, t_that, V_ngung in DIEM_HOC:
        t_mh = thoi_gian_xa(I, V_ngung, p)
        ds.append(math.log(t_mh / t_that))     # lấy log của tỉ số để sai số 5 % ở đâu cũng "nặng" như nhau
    return ds

def sai_so_phan_tram(p, diem):
    """Sai số (%) của mô hình: dương = xả lâu hơn datasheet, âm = ngắn hơn."""
    return [(thoi_gian_xa(I, V, p) - t) / t * 100 for I, t, V in diem]

def bao_cao(ten, err):
    print(f"{ten}: {len(err)} điểm, sai số trung bình = {np.mean(np.abs(err)):.2f} %, "
          f"lớn nhất = {np.max(np.abs(err)):.2f} %")

# BƯỚC 6. XẢ VÀ SẠC VỚI THÔNG SỐ ĐÃ TÌM 
def xa(I, p, dt=5):
    soc, v1, t = 1.0, 0.0, 0
    gio, volt = [], []
    while t < 60 * 3600:
        V, soc, v1 = tinh_buoc(soc, v1, I, dt, p)
        t = t + dt
        gio.append(t / 3600)
        volt.append(V)
        if V <= V_cat or soc <= 0:
            break
    return gio, volt, I * t / 3600, soc


def sac(soc_dau, p, dt=20, gio_toi_da=14):
    k, Ak, Bk, E0, R0, R1 = p
    E_bang = [E0, 11.95, 12.25, 12.55, 12.85]
    soc, v1, t = soc_dau, 0.0, 0
    che_do = "CC"
    gio, volt, dong, ten = [], [], [], []
    while t < gio_toi_da * 3600:
        if che_do == "CC":
            I = -I_cc
            V, soc, v1 = tinh_buoc(soc, v1, I, dt, p)
            if V >= V_cv:
                che_do = "CV"
        elif che_do == "CV":
            Rch = R0 + (A_ov / C) * math.exp(B_ov * (soc - 1))
            E = float(np.interp(soc, SOC_BANG, E_bang))
            I = -min(I_cc, max((V_cv - E + v1) / Rch, 0))
            V_bo, soc, v1 = tinh_buoc(soc, v1, I, dt, p)
            V = V_cv
            if abs(I) <= I_cuoi or soc >= 0.995:
                che_do = "FLOAT"
        else:
            I = -I_float
            V = V_float
        t = t + dt
        gio.append(t / 3600)
        volt.append(V)
        dong.append(-I)
        ten.append(che_do)
    return gio, volt, dong, ten

# BƯỚC 7. CHẠY CHƯƠNG TRÌNH
if __name__ == "__main__":
    # 7.1 Tìm thông số bằng bình phương tối thiểu (mất khoảng 1 đến 2 phút)
    ket_qua = least_squares(do_lech, P_DAU, bounds=(CAN_DUOI, CAN_TREN), diff_step=1e-3)
    p = list(ket_qua.x)
    print(f"Thông số tìm được: k={p[0]:.3f}, Ak={p[1]:.1f} V, Bk={p[2]:.1f}, "
          f"E0={p[3]:.2f} V, R0={p[4]*1000:.1f} mΩ, R1={p[5]*1000:.1f} mΩ")

    # 7.2 Chấm điểm: nhóm học, nhóm thi, toàn bộ
    err_hoc = sai_so_phan_tram(p, DIEM_HOC)
    err_thi = sai_so_phan_tram(p, DIEM_THI)
    bao_cao("Nhóm học (1.85 / 1.75 / 1.60 V/cell)", err_hoc)
    bao_cao("Nhóm thi - kiểm chứng (1.80 / 1.70 / 1.65 V/cell)", err_thi)
    bao_cao("Toàn bộ 6 mức", err_hoc + err_thi)

    # 7.3 Một chu kỳ: xả 1.8 A (0.2C) rồi sạc lại
    gio_xa, volt_xa, Ah, soc_cuoi = xa(C / 5, p)
    gio_sac, volt_sac, dong_sac, ten_sac = sac(soc_cuoi, p)
    t_cc = gio_sac[ten_sac.index("CV")]
    t_cv = gio_sac[ten_sac.index("FLOAT")]
    print(f"Chu kỳ: xả 1.8 A kéo dài {gio_xa[-1]:.2f} giờ, lấy ra {Ah:.2f} Ah; "
          f"sạc: CC hết sau {t_cc:.1f} giờ, CV hết sau {t_cv:.1f} giờ")

    # 7.4 Vẽ đồ thị (6 hình, hình sai số kiểm chứng ở cuối)
    plt.figure(figsize=(17, 9))
    mau = ["blue", "green", "orange", "red", "purple", "brown"]

    # Hình 1: thời gian xả theo dòng (chấm = datasheet, nét = mô hình)
    plt.subplot(2, 3, 1)
    for i, muc in enumerate(BANG_XA):
        diem = lay_diem([muc])
        dong = [d[0] for d in diem]
        t_that = [d[1] for d in diem]
        t_mh = [thoi_gian_xa(d[0], d[2], p) for d in diem]
        plt.loglog(dong, t_that, "o", color=mau[i], label=f"{muc} V/cell (datasheet)")
        plt.loglog(dong, t_mh, "-", color=mau[i])
    plt.title("Thời gian xả theo dòng (chấm: datasheet, nét: mô hình)")
    plt.xlabel("I (A)"); plt.ylabel("t (h)"); plt.legend(fontsize=7); plt.grid(True, which="both", alpha=0.4)

    # Hình 2: dung lượng theo nhiệt độ
    plt.subplot(2, 3, 2)
    plt.plot(NHIET_DO, HE_SO_NHIET, "o-")
    plt.title("Hệ số dung lượng theo nhiệt độ")
    plt.xlabel("T (°C)"); plt.ylabel("kT"); plt.grid(True)

    # Hình 3: đường cong xả của mô hình tại 4 dòng datasheet (20h, 10h, 5h, 1h)
    plt.subplot(2, 3, 3)
    for I in [0.45, 0.834, 1.49, 5.86]:
        gio, volt, Ah_xa, _ = xa(I, p)
        plt.plot(gio, volt, label=f"{I} A ({Ah_xa:.1f} Ah)")
    plt.title("Đường cong xả (mô hình)")
    plt.xlabel("t (h)"); plt.ylabel("V"); plt.legend(); plt.grid(True)

    # Hình 4: dòng sạc
    plt.subplot(2, 3, 4)
    plt.plot(gio_sac, dong_sac)
    plt.title("Sạc CC-CV-float: Dòng (A)")
    plt.xlabel("t (h)"); plt.ylabel("A"); plt.grid(True)

    # Hình 5: một chu kỳ xả rồi sạc
    plt.subplot(2, 3, 5)
    plt.plot(gio_xa, volt_xa, label="Xả 1.8 A (0.2C)")
    gio_sac_tiep = [g + gio_xa[-1] for g in gio_sac]      # nối tiếp thời gian sau lúc xả
    plt.plot(gio_sac_tiep, volt_sac, label="Sạc")
    plt.title("1 chu kỳ xả 1.8 A + sạc")
    plt.xlabel("t (h)"); plt.ylabel("V"); plt.legend(); plt.grid(True)

    # Hình 6: sai số trên nhóm kiểm chứng
    plt.subplot(2, 3, 6)
    plt.plot(err_thi, "o-")
    plt.axhline(0, color="black")
    plt.title("Sai số trên tập kiểm chứng (%)")
    plt.xlabel("Chỉ số điểm"); plt.ylabel("%"); plt.grid(True)

    plt.tight_layout()
    plt.savefig("part3_empirical_results.png", dpi=110)
    plt.show()
