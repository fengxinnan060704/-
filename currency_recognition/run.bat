@echo off
echo 激活虚拟环境...
call currency_env\Scripts\activate

echo 检查数据...
python check_data.py

echo 运行货币识别系统...
python src\main.py --mode train

pause