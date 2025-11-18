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

# 1. 读取文本数据
file_path = "data/the-verdict.txt"
with open(file_path, "r", encoding="utf-8") as file:
    text_data = file.read()

# 2. 将文本数据划分成 训练集 和 验证集
train_ratio = 0.90                            # 训练集占90%
split_idx = int(train_ratio * len(text_data)) # 划分索引
train_data = text_data[:split_idx]            # 训练集
val_data = text_data[split_idx:]              # 验证集

# 3. 创建数据加载器(训练时模型直接从加载器里面拿数据)
class GPTDataSet(Dataset):
    def __init__(self, txt, tokenizer, max_length, stride):
        self.input_ids = []                                                  # 输入序列
        self.target_ids = []                                                 # 目标序列
        
        token_ids = tokenizer.encode(txt, allowed_special={"<|endoftext|>"}) # 将文本转换为token id

        for i in range(0, len(token_ids) - max_length, stride):              # 滑动窗口(目标序列就是输入序列往后挪一个位置)
            input_chunk = token_ids[i:i + max_length]                        # 输入序列
            target_chunk = token_ids[i + 1: i + max_length + 1]              # 目标序列
            self.input_ids.append(torch.tensor(input_chunk))                 # 将输入序列添加到数组中, 后面直接通过索引获取
            self.target_ids.append(torch.tensor(target_chunk))               # 将目标序列添加到数组中, 后面直接通过索引获取

    def __len__(self):                                                       # 返回数据集长度
        return len(self.input_ids)

    def __getitem__(self, idx):                                              # 返回输入序列和目标序列
        return self.input_ids[idx], self.target_ids[idx]                     # 返回idx位置的输入序列和目标序列

train_loader = DataLoader(                  # 创建训练数据加载器
    GPTDataSet(
        txt=train_data,                          # 训练数据
        tokenizer=tokenizer,                     # 分词器
        max_length=GPT_CONFIG["context_length"], # 最大长度
        stride=GPT_CONFIG["context_length"]      # 步长
    ),
    batch_size=2,                                # 批量大小
    shuffle=True,                                # 是否打乱
    drop_last=True,                              # 是否丢弃最后一个批次
    num_workers=0                                # 工作线程数
)

val_loader = DataLoader(                    # 创建验证数据加载器
    GPTDataSet(
        txt=val_data,                            # 训练数据
        tokenizer=tokenizer,                     # 分词器
        max_length=GPT_CONFIG["context_length"], # 最大长度
        stride=GPT_CONFIG["context_length"]      # 步长
    ),
    batch_size=2,                                # 批量大小
    shuffle=False,                               # 是否打乱
    drop_last=False,                             # 是否丢弃最后一个批次
    num_workers=0                                # 工作线程数
)

# 4. 定义损失函数(用于计算生成的结果距离正确结果的距离)
def calc_loss_batch(input_batch, target_batch, model, device):
    input_batch, target_batch = input_batch.to(device), target_batch.to(device)
    logits = model(input_batch)                                                 # 获取结果
    loss = torch.nn.functional.cross_entropy(                                   # 使用 交叉熵损失 来计算损失距离
        logits.flatten(0, 1), target_batch.flatten()
    )
    return loss

# 4.1 定义评估函数(对多个批次进行计算损失)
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

# 5. 创建模型
model = GPTModel(GPT_CONFIG) # 创建模型
model.to(device)             # 将模型移动到指定设备

# 6. 创建优化器, lr: 学习率, weight_decay: 权重衰减
optimizer = torch.optim.AdamW(model.parameters(), lr=0.0004, weight_decay=0.1)

# 7. 训练模型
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

# 8. 保存模型
torch.save({
    "model_state_dict": model.state_dict(),         # 保存模型参数
    "optimizer_state_dict": optimizer.state_dict(), # 如果需要恢复训练, 需要保存优化器状态
}, "model.pth")                                     # 保存模型到文件

# 9. 加载模型
model = GPTModel(GPT_CONFIG)                                  # 创建模型
model.to(device)                                              # 将模型移动到指定设备
checkpoint = torch.load("model.pth", weights_only=True)       # 加载模型
model.load_state_dict(checkpoint["model_state_dict"])         # 加载模型参数
model.eval()                                                  # 切换成评估模式

# 9.1 加载优化器
optimizer = torch.optim.AdamW(model.parameters(), lr=0.0004, weight_decay=0.1) # 创建优化器
optimizer.load_state_dict(checkpoint["optimizer_state_dict"])                  # 加载优化器状态

# 10. 生成文本
def generate(model, idx, max_new_tokens, context_size,
             temperature=1.0, top_k=None, eos_id=None):
    for _ in range(max_new_tokens):                               # 生成max_new_tokens个新词
        idx_cond = idx[:, -context_size:]
        with torch.no_grad():
            logits = model(idx_cond)                              # 获取模型生成的结果
        logits = logits[:, -1, :]                                 # 只要结果中的最后一个字

        if top_k is not None:                                     # 如果top_k不为空, 则进行top-k采样
            top_logits, _ = torch.topk(logits, top_k)
            min_val = top_logits[:, -1]
            logits = torch.where(
                logits < min_val,
                torch.tensor(float('-inf')).to(logits.device),
                logits
            )

        if temperature > 0.0:                                     # 如果temperature大于0, 则进行temperature缩放
            logits = logits / temperature
            probs = torch.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)    # 按照概率随机选择一个词, 概率越大, 被选中的概率越大, 概率小的词也有机会被选中
        else:
            idx_next = torch.argmax(logits, dim=-1, keepdim=True) # 选择概率最大的词

        if idx_next == eos_id:                                    # 如果遇到序列结束token且指定了eos_id，则提前停止生成
            break

        idx = torch.cat((idx, idx_next), dim=1)
    return idx

# 10.1 将文本转换为token id
def text_to_token_ids(text, tokenizer):
    encoded = tokenizer.encode(text, allowed_special={"<|endoftext|>"})
    encoded_tensor = torch.tensor(encoded).unsqueeze(0)
    return encoded_tensor

# 10.2 将token id转换为文本
def token_ids_to_text(token_ids, tokenizer):
    flat = token_ids.squeeze()
    return tokenizer.decode(flat.tolist())

### 生成文本 ###
token_ids = generate(
    model=model,                                                           # 模型
    idx=text_to_token_ids("Every effort moves you", tokenizer).to(device), # 将文本转换为token id
    max_new_tokens=15,                                                     # 生成新词的最大数量
    context_size=GPT_CONFIG["context_length"],                             # 上下文长度
    top_k=25,                                                              # top-k采样
    temperature=1.4                                                        # 温度
)
print("Output text:\n", token_ids_to_text(token_ids, tokenizer))           # 将token id转换为文本
