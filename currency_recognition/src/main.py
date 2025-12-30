from train import train_currency_model_simple, train_currency_model
import mindspore.nn as nn
from mindspore import context
from params import Params
from data_check import check_data_structure

def main():
    # 设置上下文
    context.set_context(mode=context.GRAPH_MODE, device_target="CPU")
    
    # 先检查数据
    if not check_data_structure():
        print("数据检查失败，请先准备数据！")
        return
    
    print("开始货币识别模型训练...")
    
    # 尝试简化版本训练
    try:
        print("尝试简化版本训练...")
        model, net, test_set = train_currency_model_simple()
        print("简化版本训练成功！")
    except Exception as e:
        print(f"简化版本训练失败: {e}")
        print("尝试完整版本训练...")
        try:
            model, net, test_set = train_currency_model()
            print("完整版本训练成功！")
        except Exception as e2:
            print(f"完整版本训练也失败: {e2}")
            return
    
    print("训练完成！")

if __name__ == "__main__":
    main()