import os
import glob
from params import Params

def check_data_structure():
    """检查数据文件夹结构"""
    params = Params()
    data_path = params.data_path
    
    print("=" * 60)
    print("数据文件夹结构检查")
    print("=" * 60)
    
    if not os.path.exists(data_path):
        print(f"❌ 数据目录不存在: {data_path}")
        return False
    
    print(f"✅ 数据目录存在: {data_path}")
    
    required_folders = list(params.folder_mapping.keys())
    missing_folders = []
    
    for folder in required_folders:
        folder_path = os.path.join(data_path, folder)
        if os.path.exists(folder_path):
            image_files = []
            for ext in ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG']:
                image_files.extend(glob.glob(os.path.join(folder_path, ext)))
            print(f"✅ {folder}: {len(image_files)} 张图片")
        else:
            missing_folders.append(folder)
            print(f"❌ {folder}: 文件夹不存在")
    
    if missing_folders:
        print(f"❌ 缺少以下文件夹: {missing_folders}")
        return False
    
    print("✅ 数据文件夹结构正确！")
    return True

if __name__ == "__main__":
    check_data_structure()