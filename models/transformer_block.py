import math
import jittor as jt
from jittor import nn

# 初始化线性层
def init_linear(layer, stddev):
    nn.init.gauss_(layer.weight, mean=0, std=stddev)
    if layer.bias is not None:
        nn.init.constant_(layer.bias, 0.0)

# Flash Attention
def flash_attention(q, k, v):
    q = q.transpose(1, 2)
    k = k.transpose(1, 2)
    v = v.transpose(1, 2)
    # 手动实现scaled dot-product attention
    scale = 1.0 / math.sqrt(q.shape[-1])
    weight = jt.matmul(q, k.transpose(-1, -2)) * scale
    weight = nn.softmax(weight, dim=-1)
    out = jt.matmul(weight, v)
    out = out.transpose(1, 2)
    return out

# 多头注意力
class MultiheadAttention(nn.Module):
    def __init__(self, n_ctx=0, width=0, heads=0, init_scale=0.0, qkv_bias=True, flash=False):
        super().__init__()
        self.n_ctx = n_ctx
        self.width = width
        self.heads = heads
        self.c_qkv = nn.Linear(width, width * 3, bias=qkv_bias)
        self.c_proj = nn.Linear(width, width)
        self.attention = QKVMultiheadAttention(heads=heads, n_ctx=n_ctx, flash=flash)
        init_linear(self.c_qkv, init_scale)
        init_linear(self.c_proj, init_scale)

    def execute(self, x):
        x = self.c_qkv(x)
        x = self.attention(x)
        x = self.c_proj(x)
        return x

# QKV多头注意力
class QKVMultiheadAttention(nn.Module):
    def __init__(self, heads=0, n_ctx=0, flash=False):
        super().__init__()
        self.heads = heads
        self.n_ctx = n_ctx
        self.flash = flash

    def execute(self, qkv):
        bs, n_ctx, width = qkv.shape
        attn_ch = width // self.heads // 3
        scale = 1 / math.sqrt(math.sqrt(attn_ch))
        qkv = qkv.view(bs, n_ctx, self.heads, -1)
        q, k, v = jt.split(qkv, attn_ch, dim=-1)

        if self.flash:
            out = flash_attention(q, k, v)
            out = out.reshape(out.shape[0], out.shape[1], -1)
        else:
            weight = jt.einsum("bthc,bshc->bhts", q * scale, k * scale)
            wdtype = weight.dtype
            weight = nn.softmax(weight.float(), dim=-1).cast(wdtype)
            out = jt.einsum("bhts,bshc->bthc", weight, v).reshape(bs, n_ctx, -1)

        return out

# 残差注意力块
class ResidualAttentionBlock(nn.Module):
    def __init__(self, n_ctx=0, width=0, heads=0, init_scale=1.0, qkv_bias=True, flash=False):
        super().__init__()
        self.attn = MultiheadAttention(n_ctx=n_ctx, width=width, heads=heads, init_scale=init_scale, qkv_bias=qkv_bias, flash=flash)
        self.ln_1 = nn.LayerNorm(width)
        self.mlp = MLP(width=width, init_scale=init_scale)
        self.ln_2 = nn.LayerNorm(width)

    def execute(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x

# 多头交叉注意力
class MultiheadCrossAttention(nn.Module):
    def __init__(self, width=0, heads=0, init_scale=0.0, qkv_bias=True, flash=False, n_data=None, data_width=None):
        super().__init__()
        self.n_data = n_data
        self.width = width
        self.heads = heads
        self.data_width = width if data_width is None else data_width
        self.c_q = nn.Linear(width, width, bias=qkv_bias)
        self.c_kv = nn.Linear(self.data_width, width * 2, bias=qkv_bias)
        self.c_proj = nn.Linear(width, width)
        self.attention = QKVMultiheadCrossAttention(heads=heads, n_data=n_data, flash=flash)
        init_linear(self.c_q, init_scale)
        init_linear(self.c_kv, init_scale)
        init_linear(self.c_proj, init_scale)

    def execute(self, x, data):
        x = self.c_q(x)
        data = self.c_kv(data)
        x = self.attention(x, data)
        x = self.c_proj(x)
        return x

# QKV多头交叉注意力
class QKVMultiheadCrossAttention(nn.Module):
    def __init__(self, heads=0, flash=False, n_data=None):
        super().__init__()
        self.heads = heads
        self.n_data = n_data
        self.flash = flash

    def execute(self, q, kv):
        _, n_ctx, _ = q.shape
        bs, n_data, width = kv.shape
        attn_ch = width // self.heads // 2
        scale = 1 / math.sqrt(math.sqrt(attn_ch))
        q = q.view(bs, n_ctx, self.heads, -1)
        kv = kv.view(bs, n_data, self.heads, -1)
        k, v = jt.split(kv, attn_ch, dim=-1)

        if self.flash:
            out = flash_attention(q, k, v)
            out = out.reshape(out.shape[0], out.shape[1], -1)
        else:
            weight = jt.einsum("bthc,bshc->bhts", q * scale, k * scale)
            wdtype = weight.dtype
            weight = nn.softmax(weight.float(), dim=-1).cast(wdtype)
            out = jt.einsum("bhts,bshc->bthc", weight, v).reshape(bs, n_ctx, -1)

        return out

# 残差交叉注意力块
class ResidualCrossAttentionBlock(nn.Module):
    def __init__(self, n_data=None, width=0, heads=0, data_width=None, mlp_width_scale=4, init_scale=0.25, qkv_bias=True, flash=False):
        super().__init__()
        if data_width is None:
            data_width = width
        self.attn = MultiheadCrossAttention(n_data=n_data, width=width, heads=heads, data_width=data_width, init_scale=init_scale, qkv_bias=qkv_bias, flash=flash)
        self.ln_1 = nn.LayerNorm(width)
        self.ln_2 = nn.LayerNorm(data_width)
        self.mlp = MLP(width=width, hidden_width_scale=mlp_width_scale, init_scale=init_scale)
        self.ln_3 = nn.LayerNorm(width)

    def execute(self, x, data):
        x = x + self.attn(self.ln_1(x), self.ln_2(data))
        x = x + self.mlp(self.ln_3(x))
        return x

# 多层感知机
class MLP(nn.Module):
    def __init__(self, width=0, hidden_width_scale=4, init_scale=0.0):
        super().__init__()
        self.width = width
        self.c_fc = nn.Linear(width, width * hidden_width_scale)
        self.c_proj = nn.Linear(width * hidden_width_scale, width)
        self.gelu = nn.GELU()
        init_linear(self.c_fc, init_scale)
        init_linear(self.c_proj, init_scale)

    def execute(self, x):
        return self.c_proj(self.gelu(self.c_fc(x)))

# Transformer
class Transformer(nn.Module):
    def __init__(self, n_ctx=0, width=0, layers=0, heads=0, init_scale=0.25, qkv_bias=True, flash=False):
        super().__init__()
        self.n_ctx = n_ctx
        self.width = width
        self.layers = layers
        self.resblocks = nn.ModuleList([ResidualAttentionBlock(n_ctx=n_ctx, width=width, heads=heads, init_scale=init_scale, qkv_bias=qkv_bias, flash=flash) for _ in range(layers)])

    def execute(self, x):
        for block in self.resblocks:
            x = block(x)
        return x

# 测试函数
def test_module(module, *inputs):
    print(f"Testing {module.__class__.__name__}...")
    outputs = module(*inputs)
    print(f"Output shape: {outputs.shape}")
    print(f"Sample output: {outputs.numpy()[0][:5]}")  # 使用 numpy() 方法转换为 NumPy 数组
    print("Test passed!")

# 测试代码
if __name__ == "__main__":
    # 创建测试输入
    batch_size = 2
    seq_len = 10
    width = 64
    heads = 8

    # 测试 MultiheadAttention
    attn = MultiheadAttention(n_ctx=seq_len, width=width, heads=heads)
    x = jt.randn(batch_size, seq_len, width)
    test_module(attn, x)

    # 测试 ResidualAttentionBlock
    res_attn_block = ResidualAttentionBlock(n_ctx=seq_len, width=width, heads=heads)
    test_module(res_attn_block, x)

    # 测试 MultiheadCrossAttention
    data_width = 128
    n_data = 20
    cross_attn = MultiheadCrossAttention(width=width, heads=heads, data_width=data_width)
    data = jt.randn(batch_size, n_data, data_width)
    test_module(cross_attn, x, data)

    # 测试 ResidualCrossAttentionBlock
    res_cross_attn_block = ResidualCrossAttentionBlock(width=width, heads=heads, data_width=data_width)
    test_module(res_cross_attn_block, x, data)

    # 测试 Transformer
    layers = 3
    transformer = Transformer(n_ctx=seq_len, width=width, layers=layers, heads=heads,flash=False)
    test_module(transformer, x)