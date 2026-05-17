import pandas as pd
import re

# 读取原始数据
df = pd.read_excel("data.xlsx", engine="openpyxl")

print(f"原始数据行数: {len(df)}")
print("\n原始掺杂原子列的唯一值:")
print(df["掺杂原子"].unique())

# 定义合法的原子列表（根据你的实际数据调整）
valid_atoms = [
    "Ba", "Gd", "Ca", "Sm", "Sr", "Er", "Fe", "Ni", "Pr",
    "La", "Cs", "Rb", "Mn", "Pb"
]

# 清洗函数
def clean_atom(atom):
    if pd.isna(atom):
        return None
    atom_str = str(atom).strip()
    
    # 处理 La空位 的情况
    if "La空位" in atom_str or "La" in atom_str:
        return "La"
    
    # 检查是否在合法列表中
    if atom_str in valid_atoms:
        return atom_str
    
    # 检查是否包含多个原子（用逗号分隔）
    if "," in atom_str:
        return None  # 标记为无效，需要删除
    
    # 其他情况
    return None

# 清洗掺杂原子列
df["掺杂原子_清洗"] = df["掺杂原子"].apply(clean_atom)

# 删除无效行
df_clean = df[df["掺杂原子_清洗"].notna()].copy()
df_clean["掺杂原子"] = df_clean["掺杂原子_清洗"]
df_clean = df_clean.drop(columns=["掺杂原子_清洗"])

# 删除有缺失值的行
df_clean = df_clean.dropna(subset=["R", "P", "B", "T", "掺杂比例"])

# 确保掺杂比例在0-1之间
df_clean = df_clean[(df_clean["掺杂比例"] >= 0) & (df_clean["掺杂比例"] <= 1)]

print(f"\n清洗后数据行数: {len(df_clean)}")
print("\n清洗后掺杂原子列的唯一值:")
print(df_clean["掺杂原子"].unique())

# 保存清洗后的数据
df_clean.to_excel("data_cleaned.xlsx", index=False)
print("\n✅ 清洗后的数据已保存为 data_cleaned.xlsx")

# 显示需要手动检查的原始异常行
invalid_rows = df[df["掺杂原子"].apply(clean_atom).isna()]
if len(invalid_rows) > 0:
    print("\n⚠️ 以下行已被删除，请检查原始数据:")
    print(invalid_rows[["掺杂位点", "掺杂原子", "掺杂比例", "R", "P", "B", "T"]])