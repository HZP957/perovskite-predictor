from flask import Flask, request, jsonify
from flask_cors import CORS
import pickle
import json
import numpy as np

app = Flask(__name__)
CORS(app)

# 加载模型
print("正在加载模型...")
model = pickle.load(open("model_all.pkl", "rb"))

# 加载原子映射
with open("atom_mapping.json", "r", encoding="utf-8") as f:
    atom_to_code = json.load(f)

site_to_code = {"A位": 0, "B位": 1, "X位": 2}

print(f"模型加载成功！可用原子: {list(atom_to_code.keys())}")

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        site = data.get('site')
        atom = data.get('atom')
        ratio = float(data.get('ratio'))
        
        if site not in site_to_code:
            return jsonify({"success": False, "error": f"无效位点: {site}"}), 400
        if atom not in atom_to_code:
            return jsonify({"success": False, "error": f"无效原子: {atom}，可用: {list(atom_to_code.keys())}"}), 400
        
        X_input = np.array([[site_to_code[site], atom_to_code[atom], ratio]])
        result = model.predict(X_input)[0]
        
        return jsonify({
            "success": True,
            "R": float(result[0]),
            "P": float(result[1]),
            "B": float(result[2]),
            "T": float(result[3])
        })
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

@app.route('/atoms', methods=['GET'])
def get_atoms():
    return jsonify({"atoms": list(atom_to_code.keys())})

if __name__ == '__main__':
    print("启动服务器: http://127.0.0.1:5000")
    app.run(debug=True, host='0.0.0.0', port=5000)