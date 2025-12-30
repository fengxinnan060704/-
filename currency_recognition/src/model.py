from mindspore.common.initializer import Normal
import mindspore.nn as nn
from mindspore import Tensor
import mindspore.ops as ops
import mindspore.common.dtype as mstype

class CurrencyNet(nn.Cell):
    def __init__(self, num_classes=5):
        super(CurrencyNet, self).__init__()
        
        # 卷积层定义
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1, pad_mode='pad', weight_init=Normal(0.02))
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1, pad_mode='pad', weight_init=Normal(0.02))
        
        # 全连接层
        self.flatten = nn.Flatten()
        self.fc1 = nn.Dense(32 * 56 * 56, 128, weight_init=Normal(0.02))
        self.fc2 = nn.Dense(128, num_classes, weight_init=Normal(0.02))
        
        # 用于调试的打印操作
        self.print_op = ops.Print()
        self.cast = ops.Cast()
        
    def construct(self, x):
        # 确保输入数据是float32类型
        x = self.cast(x, mstype.float32)
        
        # 调试信息
        self.print_op("输入数据形状:", x.shape)
        self.print_op("输入数据类型:", x.dtype)
        
        # 第一层卷积
        x = self.conv1(x)
        x = self.relu(x)
        x = self.pool(x)  # 224 -> 112
        
        # 第二层卷积
        x = self.conv2(x)
        x = self.relu(x)
        x = self.pool(x)  # 112 -> 56
        
        # 全连接层
        x = self.flatten(x)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        
        return x

class CurrencyNetSimple(nn.Cell):
    """简化版本，移除调试代码"""
    def __init__(self, num_classes=5):
        super(CurrencyNetSimple, self).__init__()
        
        self.conv1 = nn.Conv2d(3, 16, 3, padding=1, pad_mode='pad')
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1, pad_mode='pad')
        self.flatten = nn.Flatten()
        self.fc1 = nn.Dense(32 * 56 * 56, 128)
        self.fc2 = nn.Dense(128, num_classes)
        self.cast = ops.Cast()

    def construct(self, x):
        x = self.cast(x, mstype.float32)
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = self.flatten(x)
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x