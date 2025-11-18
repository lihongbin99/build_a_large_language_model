import tiktoken
import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd

from model import GPTModel, LinearWithLoRA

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

# 1.1 创建数据集
class SpamDataset(Dataset):
    def __init__(self, csv_file, tokenizer, max_length=None, pad_token_id=50256):
        self.data = pd.read_csv(csv_file)                                         # 读取csv文件

        self.encoded_texts = [
            tokenizer.encode(text) for text in self.data["Text"]                  # 将文本转换为token id
        ]

        if max_length is None:
            self.max_length = self._longest_encoded_length()                      # 获取最长编码长度
        else:
            self.max_length = max_length                                          # 设置最大长度

            self.encoded_texts = [
                encoded_text[:self.max_length]                                    # 截断文本长度
                for encoded_text in self.encoded_texts
            ]

        self.encoded_texts = [
            encoded_text + [pad_token_id] * (self.max_length - len(encoded_text)) # 填充文本长度, 使每个样本的长度都一样
            for encoded_text in self.encoded_texts
        ]

    def __getitem__(self, index):
        encoded = self.encoded_texts[index]                                       # 获取输入
        label = self.data.iloc[index]["Label"]                                    # 获取目标
        return (
            torch.tensor(encoded, dtype=torch.long),
            torch.tensor(label, dtype=torch.long)
        )

    def __len__(self):
        return len(self.data)

    def _longest_encoded_length(self):                                            # 获取最长编码长度
        max_length = 0
        for encoded_text in self.encoded_texts:
            encoded_length = len(encoded_text)
            if encoded_length > max_length:
                max_length = encoded_length
        return max_length

# 1.2 创建数据集
train_dataset = SpamDataset(
    csv_file="data/train.csv",                # 训练集
    max_length=None,                     # 不设置最大长度, 根据数据集自动计算
    tokenizer=tokenizer                  # 分词器
)
val_dataset = SpamDataset(
    csv_file="data/validation.csv",           # 验证集
    max_length=train_dataset.max_length, # 使用训练集的最大长度
    tokenizer=tokenizer                  # 分词器
)
test_dataset = SpamDataset(
    csv_file="data/test.csv",                 # 测试集
    max_length=train_dataset.max_length, # 使用训练集的最大长度
    tokenizer=tokenizer                  # 分词器
)

# 1.3 创建数据加载器
train_loader = DataLoader(
    dataset=train_dataset,      # 训练集
    batch_size=8,               # 批量大小
    shuffle=True,               # 是否打乱
    num_workers=0,              # 工作线程数
    drop_last=True,             # 是否丢弃最后一个批次
)
val_loader = DataLoader(
    dataset=val_dataset,        # 验证集
    batch_size=8,               # 批量大小
    num_workers=0,              # 工作线程数
    drop_last=False,            # 是否丢弃最后一个批次
)
test_loader = DataLoader(
    dataset=test_dataset,       # 测试集
    batch_size=8,               # 批量大小
    num_workers=0,              # 工作线程数
    drop_last=False,            # 是否丢弃最后一个批次
)

# 2.1 加载模型
model = GPTModel(GPT_CONFIG)                            # 创建模型
model.to(device)                                        # 将模型移动到指定设备
checkpoint = torch.load("model.pth", weights_only=True) # 加载模型
model.load_state_dict(checkpoint["model_state_dict"])   # 加载模型参数
model.eval()                                            # 切换成评估模式

# 2.2 加载优化器
optimizer = torch.optim.AdamW(model.parameters(), lr=0.0004, weight_decay=0.1) # 创建优化器
optimizer.load_state_dict(checkpoint["optimizer_state_dict"])                  # 加载优化器状态

# 3. 冻结所有层的参数
for param in model.parameters():
    param.requires_grad = False

# 4. 替换输出层
model.out_head = torch.nn.Linear(
    in_features=GPT_CONFIG["emb_dim"],
    out_features=2                     # 输出两个结果的概率
).to(device)

# 5. 替换线性层
def replace_linear_with_lora(model, rank, alpha):                     # 替换线性层函数
    for name, module in model.named_children():
        if isinstance(module, torch.nn.Linear):
            setattr(model, name, LinearWithLoRA(module, rank, alpha).to(device)) # 将线性层替换为 LinearWithLoRA
        else:
            replace_linear_with_lora(module, rank, alpha)             # 递归地替换子模块

replace_linear_with_lora(model, rank=16, alpha=16)                    # 替换线性层

# 6. 定义损失函数
def calc_loss_batch(input_batch, target_batch, model, device):
    input_batch, target_batch = input_batch.to(device), target_batch.to(device)
    logits = model(input_batch)[:, -1, :]                                       # 只取最后一行的token做损失函数
    loss = torch.nn.functional.cross_entropy(logits, target_batch)              # 交叉熵损失
    return loss

def calc_loss_loader(data_loader, model, device, num_batches=None):
    total_loss = 0.
    if len(data_loader) == 0:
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
    return total_loss / num_batches                                        # 返回平均损失

def evaluate_model(model, train_loader, val_loader, device, eval_iter):
    model.eval()
    with torch.no_grad():
        train_loss = calc_loss_loader(train_loader, model, device, num_batches=eval_iter)
        val_loss = calc_loss_loader(val_loader, model, device, num_batches=eval_iter)
    model.train()
    return train_loss, val_loss

# 8.1 训练前计算训练集、验证集和测试集的损失
with torch.no_grad():
    train_loss = calc_loss_loader(train_loader, model, device, num_batches=5)
    val_loss = calc_loss_loader(val_loader, model, device, num_batches=5)
    test_loss = calc_loss_loader(test_loader, model, device, num_batches=5)
print(f"Training loss: {train_loss*100:.2f}%")
print(f"Validation loss: {val_loss*100:.2f}%")
print(f"Test loss: {test_loss*100:.2f}%")

# 7. 训练模型
global_step = -1

for epoch in range(5):                                                   # 训练5轮
    model.train()                                                        # 切换成训练模式

    for input_batch, target_batch in train_loader:                       # 遍历训练集
        optimizer.zero_grad()                                            # 清空梯度
        loss = calc_loss_batch(input_batch, target_batch, model, device) # 计算损失
        loss.backward()                                                  # 反向传播
        optimizer.step()                                                 # 更新模型参数

        global_step += 1

        if global_step % 50 == 0:                                        # 每50步评估一次
            train_loss, val_loss = evaluate_model(
                model, train_loader, val_loader, device, 5)
            print(f"Ep {epoch+1} (Step {global_step:06d}): "
                    f"Train loss {train_loss*100:.2f}%, Val loss {val_loss*100:.2f}%")

# 8.2 训练后计算训练集、验证集和测试集的损失
with torch.no_grad():
    train_loss = calc_loss_loader(train_loader, model, device)
    val_loss = calc_loss_loader(val_loader, model, device)
    test_loss = calc_loss_loader(test_loader, model, device)
print(f"Training loss: {train_loss*100:.2f}%")
print(f"Validation loss: {val_loss*100:.2f}%")
print(f"Test loss: {test_loss*100:.2f}%")

# 9. 验证模型效果
model.eval()                                                                    # 切换成评估模式

text = (                                                                        # 测试文本
    "You are a winner you have been specially"
    " selected to receive $1000 cash or a $2000 award."
)
input_ids = tokenizer.encode(text)                                              # 将文本转换为token id

supported_context_length = model.pos_emb.weight.shape[1]                        # 获取支持的最大上下文长度
input_ids = input_ids[:min(train_dataset.max_length, supported_context_length)] # 截断文本长度

input_ids += [50256] * (train_dataset.max_length - len(input_ids))              # 填充文本长度, 使得样本长度跟训练长度一样
input_tensor = torch.tensor(input_ids, device=device).unsqueeze(0)              # 将token id转换为tensor

with torch.no_grad():                                                           # 不计算梯度
    logits = model(input_tensor)[:, -1, :]                                      # 只取最后一行的结果
predicted_label = torch.argmax(logits, dim=-1).item()                           # 选择该行概率最大的标签

print("spam" if predicted_label == 1 else "not spam")                           # 输出预测结果

# 10.1 保存模型
torch.save(model.state_dict(), "review_classifier_lora.pth")

# 10.2 加载模型
model_state_dict = torch.load("review_classifier_lora.pth", weights_only=True)
model.load_state_dict(model_state_dict)
