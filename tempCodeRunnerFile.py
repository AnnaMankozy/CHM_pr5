import numpy as np
import pandas as pd

# Вхідні дані
x = np.array([0.23, 0.29, 0.39, 0.53, 0.67, 0.82, 0.99, 1.23, 1.40])
y = np.array([95.2, 89.2, 73.4, 62.7, 55.5, 49.3, 38.4, 26.7, 16.4])
n = len(x)

def print_matrix(name, matrix):
    print(f"{name}:")
    for row in matrix:
        if isinstance(row, np.ndarray):
            print("  " + "  ".join(f"{val:10.4f}" for val in row))
        else:
            print(f"  {row:10.4f}")

# --- 1. ТАБЛИЦЯ ВХІДНИХ ДАНИХ (БЕЗ ФІ) ---
sum_x, sum_y = x.sum(), y.sum()
sum_xy, sum_x2, sum_y2 = (x*y).sum(), (x**2).sum(), (y**2).sum()

df_start = pd.DataFrame({
    'x': x, 'y': y, 'x*y': x*y, 'x^2': x**2, 'y^2': y**2
})
df_start.loc['Сума'] = [sum_x, sum_y, sum_xy, sum_x2, sum_y2]

print("ТАБЛИЦЯ ВХІДНИХ ДАНИХ")
print(df_start.round(4).to_string(), "\n")

# --- 2. РОЗРАХУНКИ ЛІНІЙНИХ КОЕФІЦІЄНТІВ ---
A1 = np.array([[n, sum_x], [sum_x, sum_x2]])
B1 = np.array([sum_y, sum_xy])
A1_inv = np.linalg.inv(A1)
a0_1, a1_1 = A1_inv @ B1

print_matrix("Матриця A", A1)
print_matrix("Вектор B", B1)
print_matrix("Обернена матриця A^-1", A1_inv)
print(f"a0 = {a0_1:.4f}")
print(f"a1 = {a1_1:.4f}\n")

# --- 3. ТАБЛИЦЯ ФІ (ЛІНІЙНА РЕГРЕСІЯ) ---
phi1 = a0_1 + a1_1 * x
df_phi = pd.DataFrame({'x': x, 'y': y, 'phi': phi1})
print("ТАБЛИЦЯ ФІ (ЛІНІЙНА МОДЕЛЬ)")
print(df_phi.round(4).to_string(index=False), "\n")

# --- 4. ТАБЛИЦЯ АПРОКСИМАЦІЇ (9 ВАРІАНТІВ) ---
x_avg = {'ариф': np.mean(x), 'геом': np.exp(np.mean(np.log(x))), 'гарм': n / np.sum(1/x)}
y_avg = {'ариф': np.mean(y), 'геом': np.exp(np.mean(np.log(y))), 'гарм': n / np.sum(1/y)}

def get_y_reg(qx):
    idx = np.searchsorted(x, qx) - 1
    idx = max(0, min(idx, len(x) - 2))
    return y[idx] + (y[idx+1] - y[idx]) / (x[idx+1] - x[idx]) * (qx - x[idx])

rows = []
for yt, yv in y_avg.items():
    for xt, xv in x_avg.items():
        y_reg = get_y_reg(xv)
        mod = abs((y_reg - yv) / y_reg)
        rows.append([f"X {xt}", xv, f"Y {yt}", yv, y_reg, mod])

df_approx = pd.DataFrame(rows, columns=['X тип', 'X сер', 'Y тип', 'Y сер', 'Y регр', 'Модуль'])
print("ТАБЛИЦЯ АПРОКСИМАЦІЇ")
print(df_approx.round(6).to_string(index=False))
print(f"min = {df_approx['Модуль'].min():.6f}\n")

# --- 5. ЛОГАРИФМІЧНА МОДЕЛЬ (ЗА МІНІМУМОМ) ---
ln_x = np.log(x)
sum_lnx, sum_lnx2, sum_ylnx = ln_x.sum(), (ln_x**2).sum(), (y * ln_x).sum()

A2 = np.array([[n, sum_lnx], [sum_lnx, sum_lnx2]])
B2 = np.array([sum_y, sum_ylnx])
A2_inv = np.linalg.inv(A2)
a0_2, a1_2 = A2_inv @ B2

print("--- РОЗРАХУНКИ ДЛЯ ЛОГАРИФМІЧНОЇ МОДЕЛІ ---")
print_matrix("Матриця A", A2)
print_matrix("Вектор B", B2)
print_matrix("Обернена матриця A^-1", A2_inv)
print(f"a0 = {a0_2:.4f}, a1 = {a1_2:.4f}\n")

phi2 = a0_2 + a1_2 * ln_x
df_log = pd.DataFrame({
    'x': x, 'y': y, 'ln x': ln_x, '(ln x)^2': ln_x**2, 'y*ln x': y*ln_x, 'phi2': phi2
})
df_log.loc['Сума'] = df_log.sum()

print("ТАБЛИЦЯ ЛОГАРИФМІЧНОЇ МОДЕЛІ (ФІ 2)")
print(df_log.round(4).to_string(), "\n")

# --- 6. КОЕФІЦІЄНТ ДЕТЕРМІНАЦІЇ ТА КРИТЕРІЙ ФІШЕРА ---
# Розрахунок R^2 за формулою з фото
# R^2 = a1 * (n*sum(x*y) - sum(x)*sum(y)) / (n*sum(y^2) - (sum(y))^2)
r2 = a1_2 * (n * sum_ylnx - sum_lnx * sum_y) / (n * sum_y2 - sum_y**2)

# Висновок про якість моделі
if 0.8 <= r2 <= 1:
    quality = "модель гарної якості"
elif 0.5 <= r2 < 0.8:
    quality = "модель прийнятної якості"
else:
    quality = "модель поганої якості"

# Розрахунок Критерію Фішера
# F = (R^2 / (1 - R^2)) * ((n - m - 1) / m), де m = 1
m = 1
f_calc = (r2 / (1 - r2)) * ((n - m - 1) / m)
f_kr = 5.59

print("--- ОЦІНКА ЯКОСТІ МОДЕЛІ ---")
print(f"Коефіцієнт детермінації R^2 = {r2:.10f} ({quality})")
print(f"Критерій Фішера F = {f_calc:.8f}")
print(f"F_кр = {f_kr}")

if f_calc > f_kr:
    print(f"ВИСНОВОК: розрахункове значення {f_calc:.8f} > {f_kr}, модель якісна.")
else:
    print(f"ВИСНОВОК: розрахункове значення {f_calc:.8f} <= {f_kr}, модель не підтверджена.")