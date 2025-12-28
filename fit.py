import numpy as np
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt
import pandas as pd

# 定数の設定
e = 1.602176634e-19  # 電子電荷 [C]
hbar = 1.0545718e-34  # 揺らぎプランク定数 [J·s]
prefactor = -1
C = 0.577  # 定数C
R0 = 7.8348

# データの読み込み
data = pd.read_csv("E0_P1_0V.dat", sep="\t")
# print(data)
B_T = data["H(Oe)"]
Delta_sigma = data["Rx(Ohm)"]

B_T = B_T.apply(pd.to_numeric, errors="coerce")
Delta_sigma = Delta_sigma.apply(pd.to_numeric, errors="coerce")
B_T = B_T.to_numpy(dtype=float)
Delta_sigma = Delta_sigma.to_numpy(dtype=float)

# B_T = B_T[~np.isnan(B_T).any(axis=1)]
# Delta_sigma = Delta_sigma[~np.isnan(B_T).any(axis=1)]


B_T = B_T *1e-4  # 磁場 (T)
Delta_sigma = Delta_sigma #* (4 * np.pi**2 * hbar) / e**2 / R0**2  # Δσに変換

B_T_up,B_T_down = np.array_split(B_T, 2)
Delta_sigma_up,Delta_sigma_down = np.array_split(Delta_sigma, 2)


# フィルタリング: 0 < B < 0.1 T
mask = (B_T > 0) #& (B_T < 0.01)
B_T_filtered = B_T[mask]
Delta_sigma_filtered = Delta_sigma[mask]

idx_up = np.argmin(Delta_sigma_up)
print(idx_up,B_T_up[idx_up])
idx_down = np.argmin(Delta_sigma_down)
print(idx_down,B_T_up[idx_down])

B_T_upNew = B_T_up-B_T_up[idx_up]
B_T_downNew = B_T_down-B_T_down[idx_down]

mask = (B_T_upNew > 0)
B_T_upNew_mask = B_T_upNew[mask]
Delta_sigma_up_mask = Delta_sigma_up[mask]

def model(x, a, b, n, c):
    return a * (x-c)**n / ((x-c)**n + b**n)

initial_guess = [7.0, 0.1, 0.1, 0.0]
# lower = [ 0,  -np.inf, -np.inf, -np.inf]
# upper = [np.inf,  0,    0, np.inf]
popt, pcov = curve_fit(model, B_T_upNew_mask, Delta_sigma_up_mask, p0=initial_guess)#, bounds=(lower, upper))

print("最適パラメータ:", popt)
print("分散共分散行列:\n", pcov)



plt.figure(figsize=(15, 6))
# plt.scatter(B_T_up-B_T_up[idx_up], Delta_sigma_up, label="Data", color="blue", s=10)
# plt.scatter(B_T_down-B_T_down[idx_down], Delta_sigma_down, label="Data", color="red", s=10)
plt.scatter(B_T_upNew_mask, Delta_sigma_up[mask], label="Data", color="blue", s=10)
plt.plot(np.linspace(0,5,1000), model(np.linspace(0,5,1000),popt[0],popt[1],popt[2],popt[3]),label="Fit", color="black")
plt.xlabel(r"$B$ (T)")
plt.ylabel(r"$R_x$ (Ohm)")
plt.title("")
plt.legend()
plt.grid()
plt.savefig("2K_fit_ILP.png")
plt.show()