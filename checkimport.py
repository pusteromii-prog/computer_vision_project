import sys
import os

print("=== Python路径检查 ===")
for path in sys.path:
    print(f"  {path}")

print("\n=== 当前目录结构 ===")
for root, dirs, files in os.walk("."):
    level = root.replace(".", "").count(os.sep)
    indent = " " * 2 * level
    print(f"{indent}{os.path.basename(root)}/")
    subindent = " " * 2 * (level + 1)
    for file in files:
        if file.endswith(".py"):
            print(f"{subindent}{file}")

print("\n=== 尝试导入 ===")
try:
    from models.resnet import resnet18
    print("✅ 导入成功！")
except ImportError as e:
    print(f"❌ 导入失败: {e}")
    
    # 手动查找
    print("\n=== 手动查找 ===")
    for path in sys.path:
        test_path = os.path.join(path, "models", "resnet.py")
        if os.path.exists(test_path):
            print(f"✅ 找到 resnet.py 在: {test_path}")
            break
    else:
        print("❌ 在任何路径中都找不到 models/resnet.py")