import jittor as jt
import numpy as np

class FourierEmbedder(jt.Module):
    """
    Jittor re-implementation of the PyTorch FourierEmbedder shown above.
    """
    def __init__(self,
                 num_freqs: int = 8,
                 logspace: bool = True,
                 input_dim: int = 3,
                 include_input: bool = True,
                 include_pi: bool = False):
        super().__init__()

        if logspace:
            frequencies = 2.0 ** np.arange(num_freqs, dtype=np.float32)
        else:
            frequencies = np.linspace(
                1.0, 2.0 ** (num_freqs - 1), num_freqs, dtype=np.float32)

        if include_pi:
            frequencies *= np.pi

        # register_buffer -> 不参与优化但保存到 state_dict
        self.frequencies = jt.array(frequencies).stop_grad()
        self.include_input = include_input
        self.num_freqs = num_freqs
        self.out_dim = self.get_dims(input_dim)

    def get_dims(self, input_dim):
        temp = 1 if (self.include_input and self.num_freqs > 0) else 0
        return input_dim * (self.num_freqs * 2 + temp)

    def execute(self, x):
        """
        x: [..., input_dim]
        returns: [..., out_dim]
        """
        if self.num_freqs == 0:
            return x

        # [..., input_dim, 1] * [num_freqs] -> [..., input_dim, num_freqs]
        embed = (x.unsqueeze(-1) * self.frequencies).reshape(*x.shape[:-1], -1)

        sin_part = jt.sin(embed)
        cos_part = jt.cos(embed)
        # 拼接顺序：原始值, sin, cos
        if self.include_input:
            return jt.concat([x, sin_part, cos_part], dim=-1)
        else:
            return jt.concat([sin_part, cos_part], dim=-1)


# ---------------------- 测试 ----------------------
if __name__ == "__main__":
    embedder = FourierEmbedder(num_freqs=8, logspace=True,
                               input_dim=3, include_input=True, include_pi=False)
    print("out_dim =", embedder.out_dim)   # 3*(8*2+1)=51

    # 构造一个 batch: [B=2, N=5, 3]
    x_np = np.random.randn(2, 5, 3).astype(np.float32)
    x = jt.array(x_np)

    emb = embedder(x)     # [2,5,51]
    print("input shape :", x.shape)
    print("embed shape :", emb.shape)

    # 验证数值：打印第一个点的前几项
    print("\nfirst point first 10 dims:")
    print(emb[0, 0, :10])