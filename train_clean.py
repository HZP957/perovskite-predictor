import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error
import pickle
import json

print("="*50)
print("开始重新训练模型...")
print("="*50)

# 读取清洗后的数据
df = pd.read_excel("data_cleaned.xlsx", engine="openpyxl")
print(f"读取数据成功，共 {len(df)} 条")

# 显示数据预览
print("\n数据预览：")
print(df.head())

# 编码
site_to_code = {"A位": 0, "B位": 1, "X位": 2}
df["掺杂位点编码"] = df["掺杂位点"].map(site_to_code)

# 自动生成原子编码
unique_atoms = df["掺杂原子"].unique()
atom_to_code = {atom: i for i, atom in enumerate(unique_atoms)}
df["掺杂原子编码"] = df["掺杂原子"].map(atom_to_code)

print(f"\n发现的掺杂原子: {list(unique_atoms)}")
print(f"原子编码映射: {atom_to_code}")

# 准备特征和标签
features = ["掺杂位点编码", "掺杂原子编码", "掺杂比例"]
X = df[features]
Y = df[["R", "P", "B", "T"]]

# 划分数据集
X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2, random_state=42)
print(f"\n训练集: {len(X_train)} 条")
print(f"测试集: {len(X_test)} 条")

# 训练模型
print("\n训练模型中...")
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 评估
y_pred = model.predict(X_test)
print("\n模型评估结果：")
for i, name in enumerate(["R", "P", "B", "T"]):
    r2 = r2_score(y_test.iloc[:, i], y_pred[:, i])
    mae = mean_absolute_error(y_test.iloc[:, i], y_pred[:, i])
    print(f"{name}: R² = {r2:.3f}, MAE = {mae:.3f}")

# 保存模型和映射
pickle.dump(model, open("model_all.pkl", "wb"))
with open("atom_mapping.json", "w", encoding="utf-8") as f:
    json.dump(atom_to_code, f, ensure_ascii=False)

print("\n✅ 模型已保存为 model_all.pkl")
print("✅ 原子映射已保存为 atom_mapping.json")