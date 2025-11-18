import json
from functools import partial

import tiktoken
import torch
from torch.utils.data import Dataset, DataLoader

from model import GPTModel

# 0.1 设置设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 0.2 初始化文本分词器
tokenizer = tiktoken.get_encoding("gpt2")

# 0.3 定义GPT配置
GPT_CONFIG = {
    "vocab_size": 50257,    # 词表大小, GPT-2的词表大小
    "emb_dim": 768,         # 词嵌入维度, GPT-2的词嵌入维度
    "context_length": 256,  # 最长上下文长度
    "n_layers": 12,         # 层数, GPT-2的层数
    "n_heads": 12,          # 注意力头数量, GPT-2的注意力头数量
    "drop_rate": 0.1,       # dropout率, 避免过拟合
    "qkv_bias": False       # qkv偏置
}

# 1. 格式化提示风格(使用Alpaca格式而不是Phi-3格式)
def format_input(entry):
    instruction_text = (
        f"Below is an instruction that describes a task. "
        f"Write a response that appropriately completes the request."
        f"\n\n### Instruction:\n{entry['instruction']}"
    )
    input_text = f"\n\n### Input:\n{entry['input']}" if entry["input"] else ""
    return instruction_text + input_text

# 2.1 加载数据
with open("data/instruction-data.json", "r", encoding="utf-8") as file:
    data = json.load(file)

# 2.2 划分训练集、验证集和测试集
train_portion = int(len(data) * 0.85)                        # 训练集85%
test_portion = int(len(data) * 0.1)                          # 测试集10%
val_portion = len(data) - train_portion - test_portion       # 验证集5%

train_data = data[:train_portion]
test_data = data[train_portion:train_portion + test_portion]
val_data = data[train_portion + test_portion:]

# 2.3 定义数据集
class InstructionDataset(Dataset):
    def __init__(self, data, tokenizer):
        self.data = data
        self.encoded_texts = []

        for entry in data:
            instruction_plus_input = format_input(entry)            # 输入文本
            response_text = f"\n\n### Response:\n{entry['output']}" # 输出文本
            full_text = instruction_plus_input + response_text
            self.encoded_texts.append(
                tokenizer.encode(full_text)
            )

    def __getitem__(self, index):
        return self.encoded_texts[index]

    def __len__(self):
        return len(self.data)

# 2.4 自定义数据加载器的collate函数(包含目标序列, 并屏蔽填充标记) TODO
def custom_collate_fn(
    batch,
    pad_token_id=50256,                                                         # 填充标记的token ID
    ignore_index=-100,                                                          # 忽略填充标记的索引
    allowed_max_length=None,
    device="cpu"
):
    batch_max_length = max(len(item)+1 for item in batch)                       # 批量中的最长序列长度
    inputs_lst, targets_lst = [], []                                            # 输入序列和目标序列

    for item in batch:
        new_item = item.copy()
        new_item += [pad_token_id]                                              # 添加填充标记
        padded = new_item + [pad_token_id] * (batch_max_length - len(new_item)) # 填充序列
        inputs = torch.tensor(padded[:-1])
        targets = torch.tensor(padded[1:])

        # 屏蔽填充标记, 不参与损失计算
        mask = targets == pad_token_id
        indices = torch.nonzero(mask).squeeze()
        if indices.numel() > 1:
            targets[indices[1:]] = ignore_index

        if allowed_max_length is not None:
            inputs = inputs[:allowed_max_length]
            targets = targets[:allowed_max_length]

        inputs_lst.append(inputs)
        targets_lst.append(targets)

    inputs_tensor = torch.stack(inputs_lst).to(device)
    targets_tensor = torch.stack(targets_lst)
    return inputs_tensor, targets_tensor

# 2.5 创建数据加载器
customized_collate_fn = partial(custom_collate_fn, device=device,
allowed_max_length=1024)

train_dataset = InstructionDataset(train_data, tokenizer) # 创建训练数据集
train_loader = DataLoader(
    train_dataset,                                        # 训练数据集
    batch_size=8,                                         # 批量大小
    collate_fn=customized_collate_fn,                     # 使用自定义的collate函数
    shuffle=True,                                         # 是否打乱
    drop_last=True,                                       # 是否丢弃最后一个批次
    num_workers=0                                         # 工作线程数
)

val_dataset = InstructionDataset(val_data, tokenizer)     # 创建验证数据集
val_loader = DataLoader(
    val_dataset,                                          # 验证数据集
    batch_size=8,                                         # 批量大小
    collate_fn=customized_collate_fn,                     # 使用自定义的collate函数
    shuffle=False,                                        # 是否打乱
    drop_last=False,                                      # 是否丢弃最后一个批次
    num_workers=0                                         # 工作线程数
)

test_dataset = InstructionDataset(test_data, tokenizer)   # 创建测试数据集
test_loader = DataLoader(
    test_dataset,                                         # 测试数据集
    batch_size=8,                                         # 批量大小
    collate_fn=customized_collate_fn,                     # 使用自定义的collate函数
    shuffle=False,                                        # 是否打乱
    drop_last=False,                                      # 是否丢弃最后一个批次
    num_workers=0                                         # 工作线程数
)

# 3.1 定义损失函数(用于计算生成的结果距离正确结果的距离)
def calc_loss_batch(input_batch, target_batch, model, device):
    input_batch, target_batch = input_batch.to(device), target_batch.to(device)
    logits = model(input_batch)                                                 # 获取结果
    loss = torch.nn.functional.cross_entropy(                                   # 使用 交叉熵损失 来计算损失距离
        logits.flatten(0, 1), target_batch.flatten()
    )
    return loss

# 3.2 定义评估函数(对多个批次进行计算损失)
def calc_loss_loader(data_loader, model, device, num_batches=None):
    total_loss = 0.                                                          # 总损失
    
    if len(data_loader) == 0:                                                # 获取需要计算的批次数量
        return float("nan")
    elif num_batches is None:
        num_batches = len(data_loader)
    else:
        num_batches = min(num_batches, len(data_loader))

    for i, (input_batch, target_batch) in enumerate(data_loader):       # 遍历数据加载器
        if i < num_batches:
            loss = calc_loss_batch(input_batch, target_batch, model, device) # 计算损失
            total_loss += loss.item()                                        # 累加损失
        else:
            break

    return total_loss / num_batches                                          # 返回平均损失

def evaluate_model(model, train_loader, val_loader, device, eval_iter):
    model.eval()                                                                          # 切换成评估模式
    with torch.no_grad():                                                                 # 禁用梯度跟踪
        train_loss = calc_loss_loader(train_loader, model, device, num_batches=eval_iter) # 计算训练集损失
        val_loss = calc_loss_loader(val_loader, model, device, num_batches=eval_iter)     # 计算验证集损失
    model.train()                                                                         # 切换成训练模式
    return train_loss, val_loss

# 4.1 加载模型
model = GPTModel(GPT_CONFIG)                            # 创建模型
model.to(device)                                        # 将模型移动到指定设备
checkpoint = torch.load("model.pth", weights_only=True) # 加载模型
model.load_state_dict(checkpoint["model_state_dict"])   # 加载模型参数
model.eval()                                            # 切换成评估模式

# 4.2 加载优化器
optimizer = torch.optim.AdamW(model.parameters(), lr=0.0004, weight_decay=0.1) # 创建优化器
optimizer.load_state_dict(checkpoint["optimizer_state_dict"])                  # 加载优化器状态

# 5. 训练模型
global_step = -1
for epoch in range(10):                                                                       # 对模型进行10轮训练
    model.train()                                                                             # 切换成训练模式
    for input_batch, target_batch in train_loader:                                            # 遍历训练集
        optimizer.zero_grad()                                                                 # 清空梯度
        loss = calc_loss_batch(input_batch, target_batch, model, device)                      # 计算损失
        loss.backward()                                                                       # 反向传播
        optimizer.step()                                                                      # 更新模型参数

        global_step += 1                                                                      # 更新步数

        if global_step % 5 == 0:                                                              # 每5步评估一次
            train_loss, val_loss = evaluate_model(model, train_loader, val_loader, device, 1) # 评估模型在训练集和验证集上的损失
            print(f"Ep {epoch+1} (Step {global_step:06d}): "
                    f"Train loss {train_loss:.3f}, Val loss {val_loss:.3f}")

# 7.1 保存模型
torch.save(model.state_dict(), "sft.pth")

# 7.2 加载模型
model.load_state_dict(torch.load("sft.pth", weights_only=True))
