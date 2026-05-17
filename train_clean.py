import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error
import pickle
import json
import warnings
warnings.filterwarnings("ignore")

print("="*60)
print("卤素钙钛矿吸波性能预测模型训练")
print("="*60)

# 1. 读取数据
df = pd.read_excel("data_cleaned.xlsx", engine="openpyxl")
print(f"\n读取数据成功，共 {len(df)} 条")

# 2. 删除重复行（可选）
df = df.drop_duplicates()
print(f"删除重复后，共 {len(df)} 条")

# 3. 查看数据基本信息
print(f"\n数据列名: {list(df.columns)}")
print(f"\n掺杂位点分布:\n{df['掺杂位点'].value_counts()}")
print(f"\n掺杂原子分布:\n{df['掺杂原子'].value_counts()}")

# 4. 数据清洗：删除异常值
# 删除R值大于0的（吸收强度应该是负数）
df = df[df['R'] < 0]
# 删除P值超出合理范围的
df = df[(df['P'] >= 2) & (df['P'] <= 20)]
# 删除B值超出合理范围的
df = df[(df['B'] >= 0) & (df['B'] <= 15)]
# 删除T值超出合理范围的
df = df[(df['T'] >= 0.5) & (df['T'] <= 8)]
print(f"清洗后，共 {len(df)} 条")

# 5. 编码
# 掺杂位点编码
site_to_code = {"A位": 0, "B位": 1}
df["掺杂位点编码"] = df["掺杂位点"].map(site_to_code)

# 掺杂原子编码（自动生成所有出现的原子）
unique_atoms = df["掺杂原子"].unique()
atom_to_code = {atom: i for i, atom in enumerate(unique_atoms)}
df["掺杂原子编码"] = df["掺杂原子"].map(atom_to_code)

print(f"\n发现 {len(unique_atoms)} 种掺杂原子:")
print(list(unique_atoms))
print(f"\n原子编码映射: {atom_to_code}")

# 6. 准备特征和标签
features = ["掺杂位点编码", "掺杂原子编码", "掺杂比例"]
X = df[features].values
y_R = df["R"].values
y_P = df["P"].values
y_B = df["B"].values
y_T = df["T"].values

# 组合成多输出
Y = np.column_stack([y_R, y_P, y_B, y_T])

# 7. 划分训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2, random_state=42)
print(f"\n训练集: {len(X_train)} 条")
print(f"测试集: {len(X_test)} 条")

# 8. 训练模型
print("\n正在训练随机森林模型...")
model = RandomForestRegressor(
    n_estimators=100,      # 决策树数量
    max_depth=10,          # 最大深度
    min_samples_split=5,   # 内部节点再划分所需最小样本数
    min_samples_leaf=2,    # 叶子节点最少样本数
    random_state=42,
    n_jobs=-1              # 使用所有CPU核心
)
model.fit(X_train, y_train)

# 9. 评估模型
y_pred = model.predict(X_test)

print("\n" + "="*60)
print("模型评估结果（测试集）:")
print("="*60)

results = []
for i, name in enumerate(["R (dB)", "P (GHz)", "B (GHz)", "T (mm)"]):
    r2 = r2_score(y_test[:, i], y_pred[:, i])
    mae = mean_absolute_error(y_test[:, i], y_pred[:, i])
    rmse = np.sqrt(np.mean((y_test[:, i] - y_pred[:, i])**2))
    results.append([name, r2, mae, rmse])
    print(f"{name}:")
    print(f"  R² = {r2:.4f}")
    print(f"  MAE = {mae:.4f}")
    print(f"  RMSE = {rmse:.4f}")
    print()

# 10. 保存模型
pickle.dump(model, open("model_all.pkl", "wb"))
print("✓ 模型已保存为 model_all.pkl")

# 11. 保存原子映射
with open("atom_mapping.json", "w", encoding="utf-8") as f:
    json.dump(atom_to_code, f, ensure_ascii=False, indent=2)
print("✓ 原子映射已保存为 atom_mapping.json")

# 12. 保存位点映射
with open("site_mapping.json", "w", encoding="utf-8") as f:
    json.dump(site_to_code, f, ensure_ascii=False, indent=2)
print("✓ 位点映射已保存为 site_mapping.json")

print("\n" + "="*60)
print("训练完成！")
print("="*60)

# 13. 显示一个预测示例
print("\n预测示例（使用测试集第一条数据）:")
sample_X = X_test[0:1]
sample_y_true = y_test[0]
sample_y_pred = model.predict(sample_X)[0]

print(f"输入: 位点编码={sample_X[0][0]}, 原子编码={sample_X[0][1]}, 比例={sample_X[0][2]:.3f}")
print(f"真实值: R={sample_y_true[0]:.2f}, P={sample_y_true[1]:.2f}, B={sample_y_true[2]:.2f}, T={sample_y_true[3]:.2f}")
print(f"预测值: R={sample_y_pred[0]:.2f}, P={sample_y_pred[1]:.2f}, B={sample_y_pred[2]:.2f}, T={sample_y_pred[3]:.2f}")