import math

import torch
import torch.nn as nn

# 定义GPT模型
class GPTModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])     # 词嵌入层, vocab_size个词, 每个词的向量长度为emb_dim
        self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"]) # 位置嵌入层, context_length个位置, 每个位置的向量长度为emb_dim
        self.drop_emb = nn.Dropout(cfg["drop_rate"])                       # dropout层, 随机丢弃一些词, 避免过拟合

        self.trf_blocks = nn.Sequential(                                   # Transformer Blocks, n_layers个Transformer Block
            *[TransformerBlock(cfg) for _ in range(cfg["n_layers"])]
        )

        self.final_norm = LayerNorm(cfg["emb_dim"])                        # 最终归一化层, 将每个词的向量长度为emb_dim
        self.out_head = nn.Linear(                                         # 输出头, 将每个词的向量长度为emb_dim, 输出vocab_size个词的概率
            cfg["emb_dim"], cfg["vocab_size"], bias=False
        )
    
    def forward(self, in_idx):                                             # 前向传播
        batch_size, seq_len = in_idx.shape                                 # 获取文本的token长度
        tok_embeds = self.tok_emb(in_idx)                                  # 获取词嵌入

        pos_embeds = self.pos_emb(                                         # 获取位置嵌入
            torch.arange(seq_len, device=in_idx.device)
        )
        x = tok_embeds + pos_embeds                                        # 将词嵌入和位置嵌入相加

        x = self.drop_emb(x)                                               # dropout
        x = self.trf_blocks(x)                                             # Transformer Blocks
        x = self.final_norm(x)                                             # 最终归一化

        logits = self.out_head(x)                                          # 输出logits
        return logits

# 定义Transformer Block
class TransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.att = MultiHeadAttention(                     # 多头注意力层
            d_in=cfg["emb_dim"],                           # 输入向量长度
            d_out=cfg["emb_dim"],                          # 输出向量长度
            context_length=cfg["context_length"],          # 上下文长度
            num_heads=cfg["n_heads"],                      # 多头注意力头数
            dropout=cfg["drop_rate"],                      # dropout率
            qkv_bias=cfg["qkv_bias"]                       # 是否使用qkv偏置
        )
        self.ff = FeedForward(cfg)                         # 前馈神经网络层
        self.norm1 = LayerNorm(cfg["emb_dim"])             # 归一化层
        self.norm2 = LayerNorm(cfg["emb_dim"])             # 归一化层
        self.drop_shortcut = nn.Dropout(cfg["drop_rate"])  # dropout层
    
    def forward(self, x):
        shortcut = x                                       # 快捷连接
        x = self.norm1(x)                                   # 归一化
        x = self.att(x)                                     # 多头注意力
        x = self.drop_shortcut(x)                           # dropout
        x = x + shortcut                                    # 将原始输入添加回去

        shortcut = x
        x = self.norm2(x)                                   # 归一化
        x = self.ff(x)                                      # 前馈神经网络
        x = self.drop_shortcut(x)                           # dropout
        x = x + shortcut                                    # 将原始输入添加回去

        return x

# 定义多头注意力层
class MultiHeadAttention(nn.Module):
    def __init__(self, d_in, d_out, context_length, dropout, num_heads, qkv_bias=False):
        super().__init__()
        assert (d_out % num_heads == 0), "d_out must be divisible by num_heads"                          # 确保d_out可以被num_heads整除

        self.d_out = d_out                                                                               # 输出向量长度
        self.num_heads = num_heads                                                                       # 多头注意力头数
        self.head_dim = d_out // num_heads                                                               # 多头注意力中每个头的维度
        
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)                                             # 查询权重矩阵
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)                                               # 键权重矩阵
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)                                             # 值权重矩阵

        self.out_proj = nn.Linear(d_out, d_out)                                                          # 输出投影层, 可有可无
        self.dropout = nn.Dropout(dropout)                                                               # dropout层
        self.register_buffer("mask", torch.triu(torch.ones(context_length, context_length), diagonal=1)) # 掩码矩阵

    def forward(self, x):                                                                                # 前向传播
        b, num_tokens, d_in = x.shape
        
        queries = self.W_query(x)                                                                        # 获取查询向量
        keys = self.W_key(x)                                                                             # 获取键向量
        values = self.W_value(x)                                                                         # 获取值向量

        queries = queries.view(b, num_tokens, self.num_heads, self.head_dim)                             # 将查询向量拆分成多头注意力头
        keys = keys.view(b, num_tokens, self.num_heads, self.head_dim)                                   # 将键向量拆分成多头注意力头
        values = values.view(b, num_tokens, self.num_heads, self.head_dim)                               # 将值向量拆分成多头注意力头

        queries = queries.transpose(1, 2)                                                                # 将查询向量转置
        keys = keys.transpose(1, 2)                                                                      # 将键向量转置
        values = values.transpose(1, 2)                                                                  # 将值向量转置
        
        attn_scores = queries @ keys.transpose(2, 3)                                                     # 计算注意力得分

        mask_bool = self.mask.bool()[:num_tokens, :num_tokens]                                           # 将掩码矩阵截取到num_tokens的长度
        
        attn_scores.masked_fill_(mask_bool, -torch.inf)                                                  # 将注意力得分掩码

        attn_weights = torch.softmax(attn_scores / keys.shape[-1]**0.5, dim=-1)                          # 归一化注意力得分
        attn_weights = self.dropout(attn_weights)                                                        # dropout

        context_vec = (attn_weights @ values).transpose(1, 2)                                            # 计算上下文向量

        context_vec = context_vec.contiguous().view(b, num_tokens, self.d_out)                           # 将上下文向量展平
        context_vec = self.out_proj(context_vec)                                                         # 输出投影层, 可有可无

        return context_vec

# 定义归一化层
class LayerNorm(nn.Module):
    def __init__(self, emb_dim):
        super().__init__()
        self.eps = 1e-5                                   # 防止除以0的小常数
        self.scale = nn.Parameter(torch.ones(emb_dim))    # 可学习缩放参数, LLM会在训练中调整这个参数
        self.shift = nn.Parameter(torch.zeros(emb_dim))   # 可学习平移参数, LLM会在训练中调整这个参数
    
    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)               # 计算均值
        var = x.var(dim=-1, keepdim=True, unbiased=False) # 计算方差
        norm_x = (x - mean) / torch.sqrt(var + self.eps)   # 标准化
        return self.scale * norm_x + self.shift            # 返回标准化后的向量

# 定义GELU激活函数
class GELU(nn.Module):
    def __init__(self):
        super().__init__()
    
    def forward(self, x):                               # 前向传播
        return 0.5 * x * (1 + torch.tanh(               # 一个近似版本的GELU激活函数
            torch.sqrt(torch.tensor(2.0 / torch.pi)) *
            (x + 0.044715 * torch.pow(x, 3))
        ))

# 定义前馈神经网络层
class FeedForward(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(cfg["emb_dim"], 4 * cfg["emb_dim"]), # 线性层, 将输入向量长度为emb_dim, 输出向量长度为4 * emb_dim
            GELU(),                                        # GELU激活函数
            nn.Linear(4 * cfg["emb_dim"], cfg["emb_dim"])  # 线性层, 将输入向量长度为4 * emb_dim, 输出向量长度为emb_dim
        )
    
    def forward(self, x):
        return self.layers(x)                              # 前向传播

### LoRA ###
class LoRALayer(torch.nn.Module):
    """
    in_dim: 输入维度
    out_dim: 输出维度
    rank: 秩, 用于控制模型的复杂度, 秩越大, 模型的参数越大, 一般是16或者更多
    alpha: 缩放因子, LoRA对模型的影响程度, alpha越大, LoRA对模型的影响越大, 一般是秩的0.5、1、2倍
    """
    def __init__(self, in_dim, out_dim, rank, alpha):
        super().__init__()
        self.A = torch.nn.Parameter(torch.empty(in_dim, rank))  # 初始化矩阵A
        torch.nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))  # 使用与 PyTorch 中线性层相同的初始化方式
        self.B = torch.nn.Parameter(torch.zeros(rank, out_dim)) # 初始化矩阵B
        self.alpha = alpha                                      # 缩放因子
        
    def forward(self, x):                                       # 前向传播
        x = self.alpha * (x @ self.A @ self.B)                  # 计算LoRA输出
        return x

# 带LoRA的线线性层
class LinearWithLoRA(torch.nn.Module):
    def __init__(self, linear, rank, alpha):
        super().__init__()
        self.linear = linear
        self.lora = LoRALayer(
            linear.in_features, linear.out_features, rank, alpha
        )

    def forward(self, x):
            return self.linear(x) + self.lora(x)
