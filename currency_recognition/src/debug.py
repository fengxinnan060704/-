import mindspore as ms
from mindspore import context
from dataset import create_dataset_simple
from model import CurrencyNetSimple

def debug_model():
    """调试模型和数据类型"""
    context.set_context(mode=context.GRAPH_MODE, device_target="CPU")
    
    # 测试模型前向传播
    net = CurrencyNetSimple(num_classes=5)
    
    # 创建测试数据
    import numpy as np
    test_input = ms.Tensor(np.random.randn(2, 3, 224, 224).astype(np.float32))
    
    print("测试模型前向传播...")
    output = net(test_input)
    print(f"输出形状: {output.shape}, 类型: {output.dtype}")
    
    # 测试数据集
    print("\n测试数据集...")
    dataset = create_dataset_simple()
    
    for i, data in enumerate(dataset.create_dict_iterator()):
        print(f"批次 {i}: 图像形状: {data['image'].shape}, 类型: {data['image'].dtype}")
        print(f"批次 {i}: 标签形状: {data['label'].shape}, 类型: {data['label'].dtype}")
        
        # 测试模型处理
        output = net(data['image'])
        print(f"模型输出形状: {output.shape}")
        
        if i >= 1:  # 只测试前2个批次
            break

if __name__ == "__main__":
    debug_model()