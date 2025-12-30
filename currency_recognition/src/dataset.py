import mindspore.dataset as ds
import mindspore.dataset.vision as vision
import mindspore.dataset.transforms as transforms
from mindspore import dtype as mstype
from params import Params

def create_dataset_simple():
    """
    创建简化版本的数据集，避免复杂的数据转换
    """
    params = Params()
    dataset_dir = params.data_path
    
    # 直接使用简单的数据加载方式
    dataset = ds.ImageFolderDataset(
        dataset_dir=dataset_dir,
        shuffle=True,
        num_parallel_workers=1  # 减少并行工作器避免冲突
    )
    
    # 简化的预处理管道
    def apply_transforms(image, label):
        # 图像预处理
        image = vision.Decode()(image)
        image = vision.Resize((224, 224))(image)
        image = vision.HWC2CHW()(image)  # 直接转换通道顺序
        
        # 转换为numpy数组并确保数据类型
        image = image.astype('float32') / 255.0
        
        # 简单的归一化
        image = (image - 0.5) / 0.5
        
        return image, label
    
    # 应用转换
    dataset = dataset.map(
        operations=apply_transforms,
        input_columns=["image", "label"],
        output_columns=["image", "label"],
        num_parallel_workers=1
    )
    
    # 批量处理
    dataset = dataset.batch(params.batch_size, drop_remainder=True)
    
    return dataset

def create_dataset():
    """
    创建数据集 - 修复数据类型问题
    """
    params = Params()
    dataset_dir = params.data_path
    
    # 加载图像数据集
    dataset = ds.ImageFolderDataset(
        dataset_dir=dataset_dir,
        shuffle=True,
        num_parallel_workers=2
    )
    
    # 定义图像预处理操作
    image_transforms = [
        vision.Decode(to_pil=False),  # 直接解码为numpy数组
        vision.Resize((224, 224)),
        vision.Normalize(mean=[127.5, 127.5, 127.5], std=[127.5, 127.5, 127.5]),  # 归一化到[-1,1]
        vision.HWC2CHW(),  # 转换通道顺序
    ]
    
    # 应用图像预处理
    dataset = dataset.map(
        operations=image_transforms,
        input_columns="image",
        num_parallel_workers=2
    )
    
    # 类型转换操作
    type_cast_op_image = transforms.TypeCast(mstype.float32)
    type_cast_op_label = transforms.TypeCast(mstype.int32)
    
    dataset = dataset.map(operations=type_cast_op_image, input_columns="image")
    dataset = dataset.map(operations=type_cast_op_label, input_columns="label")
    
    # 获取数据集总大小
    total_size = dataset.get_dataset_size()
    print(f"数据集总大小: {total_size}")
    
    # 数据集划分
    train_size = int(total_size * 0.7)
    val_size = int(total_size * 0.15)
    test_size = total_size - train_size - val_size
    
    print(f"数据集划分: 训练集={train_size}, 验证集={val_size}, 测试集={test_size}")
    
    # 使用split方法划分
    train_set, remaining = dataset.split([train_size, total_size - train_size])
    val_set, test_set = remaining.split([val_size, test_size])
    
    # 批量处理
    train_set = train_set.batch(params.batch_size, drop_remainder=True)
    val_set = val_set.batch(params.batch_size, drop_remainder=True)
    test_set = test_set.batch(params.batch_size, drop_remainder=True)
    
    return train_set, val_set, test_set

def get_dataset_info():
    """获取数据集信息用于调试"""
    params = Params()
    dataset_dir = params.data_path
    
    dataset = ds.ImageFolderDataset(dataset_dir)
    
    # 检查第一个样本的数据类型
    for i, data in enumerate(dataset.create_tuple_iterator()):
        image, label = data
        print(f"样本 {i}: 图像类型: {type(image)}, 形状: {image.shape if hasattr(image, 'shape') else 'N/A'}")
        print(f"样本 {i}: 标签类型: {type(label)}, 值: {label}")
        if i >= 2:  # 只检查前3个样本
            break
    
    return dataset