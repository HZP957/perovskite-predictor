from flask import Flask, request, jsonify
from flask_cors import CORS
import pickle
import json
import numpy as np
import pandas as pd

app = Flask(__name__)
CORS(app)  # 允许网页跨域访问

# 加载你的模型
print("正在加载模型...")
model = pickle.load(open("model_all.pkl", "rb"))

# 加载原子编码映射
with open("atom_mapping.json", "r") as f:
    atom_to_code = json.load(f)

# 反向映射（用于显示）
code_to_atom = {v: k for k, v in atom_to_code.items()}

print(f"模型加载成功！可用原子：{list(atom_to_code.keys())}")

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # 获取前端发送的数据
        data = request.get_json()
        
        site = data.get('site')      # "A位"/"B位"/"X位"
        atom = data.get('atom')      # "Cs"/"Rb"等
        ratio = float(data.get('ratio'))  # 掺杂比例
        
        # 编码
        site_code = {"A位": 0, "B位": 1, "X位": 2}[site]
        
        # 检查原子是否在训练集中
        if atom not in atom_to_code:
            return jsonify({
                "error": f"原子 '{atom}' 不在训练数据中",
                "available_atoms": list(atom_to_code.keys())
            }), 400
        
        atom_code = atom_to_code[atom]
        
        # 构建输入特征（必须和训练时顺序一致）
        # 特征顺序：掺杂位点编码, 掺杂原子编码, 掺杂比例
        X_input = np.array([[site_code, atom_code, ratio]])
        
        # 模型预测
        result = model.predict(X_input)[0]  # [R, P, B, T]
        
        # 返回结果
        return jsonify({
            "success": True,
            "R": float(result[0]),
            "P": float(result[1]),
            "B": float(result[2]),
            "T": float(result[3]),
            "input": {
                "site": site,
                "atom": atom,
                "ratio": ratio
            }
        })
    
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

@app.route('/atoms', methods=['GET'])
def get_atoms():
    """返回可用的掺杂原子列表"""
    return jsonify({
        "atoms": list(atom_to_code.keys())
    })

if __name__ == '__main__':
    print("="*50)
    print("启动预测API服务器...")
    print("访问地址: http://127.0.0.1:5000")
    print("预测接口: POST http://127.0.0.1:5000/predict")
    print("="*50)
    app.run(debug=True, host='0.0.0.0', port=5000)