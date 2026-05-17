import pickle
import json
import pandas as pd
import numpy as np

print("="*50)
print("吸波性能预测器")
print("="*50)

# 加载模型
model = pickle.load(open("model_all.pkl", "rb"))

# 加载原子编码
with open("atom_mapping.json", "r") as f:
    atom_to_code = json.load(f)

print(f"\n可用的掺杂原子：{list(atom_to_code.keys())}")

# 手动输入
print("\n请输入预测参数：")
site = input("掺杂位点 (A位/B位/X位): ")
atom = input("掺杂原子: ")
ratio = float(input("掺杂比例 (如 0.1): "))

# 编码
site_code = {"A位":0, "B位":1, "X位":2}[site]
if atom not in atom_to_code:
    print(f"错误：'{atom}' 不在训练数据中")
    print(f"可用原子：{list(atom_to_code.keys())}")
    exit()
atom_code = atom_to_code[atom]

# 预测
X_input = np.array([[site_code, atom_code, ratio]])
result = model.predict(X_input)[0]

print("\n" + "="*50)
print("预测结果：")
print("="*50)
print(f"输入：{site}位掺杂{atom}，比例{ratio}")
print(f"R（最大吸收强度） = {result[0]:.2f} dB")
print(f"P（最强吸收峰位） = {result[1]:.2f} GHz")
print(f"B（有效吸收频宽） = {result[2]:.2f} GHz")
print(f"T（理论匹配厚度） = {result[3]:.2f} mm")
print("="*50)