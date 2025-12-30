import mindspore as ms
import mindspore.nn as nn
from mindspore import Model, context
from mindspore.train.callback import LossMonitor, ModelCheckpoint, CheckpointConfig
from dataset import create_dataset, create_dataset_simple
from model import CurrencyNet, CurrencyNetSimple
from params import Params
import numpy as np

def check_data_types(dataset):
    """检查数据集的数据类型"""
    print("检查数据集数据类型...")
    for i, data in enumerate(dataset.create_dict_iterator()):
        image = data['image']
        label = data['label']
        print(f"样本 {i}: 图像形状: {image.shape}, 类型: {image.dtype}")
        print(f"样本 {i}: 标签形状: {label.shape}, 类型: {label.dtype}")
        if i >= 2:  # 只检查前3个样本
            break

def train_currency_model_simple():
    """简化版本的训练函数"""
    # 设置运行环境
    context.set_context(mode=context.GRAPH_MODE, device_target="CPU")
    
    params = Params()
    
    # 创建简化数据集
    dataset = create_dataset_simple()
    total_size = dataset.get_dataset_size()
    
    # 划分数据集
    train_size = int(total_size * 0.8)
    test_size = total_size - train_size
    train_set, test_set = dataset.split([train_size, test_size])
    
    # 使用简化模型
    net = CurrencyNetSimple(num_classes=params.num_classes)
    
    # 定义损失函数和优化器
    loss = nn.SoftmaxCrossEntropyWithLogits(sparse=True, reduction='mean')
    optimizer = nn.Momentum(net.trainable_params(), 
                          learning_rate=params.learning_rate, 
                          momentum=0.9)
    
    # 定义模型
    model = Model(net, loss_fn=loss, optimizer=optimizer, metrics={"accuracy"})
    
    # 训练配置
    config_ck = CheckpointConfig(save_checkpoint_steps=10, keep_checkpoint_max=3)
    ckpoint_cb = ModelCheckpoint(prefix="currency_simple", directory="./checkpoints", config=config_ck)
    loss_cb = LossMonitor(per_print_times=5)
    
    print("开始简化版本训练...")
    model.train(
        epoch=min(params.epochs, 2),  # 先训练2个epoch测试
        train_dataset=train_set,
        callbacks=[ckpoint_cb, loss_cb],
        dataset_sink_mode=False  # 重要：关闭数据下沉模式
    )
    
    # 测试模型
    print("开始测试...")
    res = model.eval(test_set)
    print(f"测试集准确率: {res}")
    
    return model, net, test_set

def train_currency_model():
    """完整版本的训练函数"""
    # 设置运行环境
    context.set_context(mode=context.GRAPH_MODE, device_target="CPU")
    
    params = Params()
    
    # 创建数据集
    train_set, val_set, test_set = create_dataset()
    
    # 检查数据类型
    print("=== 训练集数据类型 ===")
    check_data_types(train_set)
    
    # 初始化模型
    net = CurrencyNet(num_classes=params.num_classes)
    
    # 定义损失函数和优化器
    loss = nn.SoftmaxCrossEntropyWithLogits(sparse=True, reduction='mean')
    optimizer = nn.Momentum(net.trainable_params(), 
                          learning_rate=params.learning_rate, 
                          momentum=0.9)
    
    # 定义模型
    model = Model(net, loss_fn=loss, optimizer=optimizer, metrics={"accuracy"})
    
    # 训练配置
    config_ck = CheckpointConfig(save_checkpoint_steps=10, keep_checkpoint_max=5)
    ckpoint_cb = ModelCheckpoint(prefix="currency_model", directory="./checkpoints", config=config_ck)
    loss_cb = LossMonitor(per_print_times=10)
    
    print("开始训练...")
    model.train(
        epoch=params.epochs,
        train_dataset=train_set,
        callbacks=[ckpoint_cb, loss_cb],
        dataset_sink_mode=False  # 重要：关闭数据下沉模式
    )
    
    # 验证模型
    print("开始验证...")
    res = model.eval(val_set)
    print(f"验证集准确率: {res}")
    
    return model, net, test_set

if __name__ == "__main__":
    # 先尝试简化版本
    try:
        train_currency_model_simple()
    except Exception as e:
        print(f"简化版本训练失败: {e}")
        print("尝试完整版本...")
        train_currency_model()