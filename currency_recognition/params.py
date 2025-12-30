class Params:
    data_path = r"C:\Users\14642\Desktop\exp-ext\pinpai_photos"
    img_size = 128
    batch_size = 8
    num_classes = 5
    learning_rate = 0.001
    epochs = 3
    dropout_rate = 0.3
    
    folder_mapping = {
        "renminbi": 0, "meiyuan": 1, "ouyuan": 2, 
        "riyuan": 3, "yingbang": 4
    }
    
    currency_mapping = {
        0: {"name": "人民币100元", "code": "CNY", "denomination": 100, "year": 2019},
        1: {"name": "美元100元", "code": "USD", "denomination": 100, "year": 2017},
        2: {"name": "欧元100元", "code": "EUR", "denomination": 100, "year": 2019},
        3: {"name": "日元10000元", "code": "JPY", "denomination": 10000, "year": 2004},
        4: {"name": "英镑50元", "code": "GBP", "denomination": 50, "year": 2011}
    }