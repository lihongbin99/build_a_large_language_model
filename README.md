``` shell
conda create -n build_a_large_language_model python=3.10
source activate build_a_large_language_model

pip install -r requirements.txt -i https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple

python 01_pretraining.py

python 02_classification.py

python 03_instructions.py

python 04_lora.py
```
