import jittor as jt
from jittor import nn
from jittor.contrib import concat
#==============================================================
from PCT.misc.ops import knn_point, index_points
from PCT.networks.cls.pct import sample_and_group
# We use the same implementation as Point Cloud Transformer
# The code is from https://github.com/MenghaoGuo/PCT
#==============================================================

from models.transformer_block import ResidualAttentionBlock,ResidualCrossAttentionBlock
from models.FourierEmbedder import FourierEmbedder 

class SA_Block(nn.Module):
    def __init__(self, channels, expansion=4):
        super().__init__()
        self.inner_dim = channels // 4
        self.xyz_proj = nn.Sequential(
            nn.Conv1d(3, channels, 1),
            nn.BatchNorm1d(channels),
            nn.ReLU(),
            nn.Conv1d(channels, channels, 1)
        )
        self.q = nn.Conv1d(channels, self.inner_dim, 1)
        self.k = nn.Conv1d(channels, self.inner_dim, 1)
        self.v = nn.Conv1d(channels, channels * expansion, 1)
        self.out_conv = nn.Sequential(
            nn.Conv1d(channels * expansion, channels, 1),
            nn.BatchNorm1d(channels)
        )
        self.res_conv = nn.Conv1d(channels, channels, 1) if channels != channels else nn.Identity()
        self.norm = nn.LayerNorm(channels)
        self.act = nn.GELU()
        self.softmax = nn.Softmax(dim=-1)

    def execute(self, x, xyz):
        pos_enc = self.xyz_proj(xyz)
        x = x + pos_enc
        q = self.q(x).permute(0, 2, 1)
        k = self.k(x)
        v = self.v(x)
        attn = jt.bmm(q, k)
        attn = self.softmax(attn)
        out = jt.bmm(v, attn)
        out = self.out_conv(out)
        res = self.res_conv(x)
        out = res + out
        out = out.permute(0, 2, 1)
        out = self.norm(out)
        out = self.act(out)
        return out.permute(0, 2, 1)

class PT2_Backbone(nn.Module):
    def __init__(self, fourier_freqs=8, include_pi=True, feature_dims=[128, 256, 512, 1024],use_normals=False):
        super().__init__()
        self.pos_embed = FourierEmbedder(num_freqs=fourier_freqs,
                                         input_dim=3,
                                         include_input=True,
                                         include_pi=include_pi)     # 51
        backbone_in = self.pos_embed.out_dim + (3 if use_normals else 0 )                   # 54
        self.conv1 = nn.Conv1d(backbone_in, feature_dims[0], 1)
        self.conv2 = nn.Conv1d(feature_dims[0], feature_dims[0], 1)
        self.bn1 = nn.BatchNorm1d(feature_dims[0])
        self.bn2 = nn.BatchNorm1d(feature_dims[0])
        self.gather_local0 = Local_op(in_channels=feature_dims[0]*2, out_channels=feature_dims[1])
        self.gather_local1 = Local_op(in_channels=feature_dims[1]*2, out_channels=feature_dims[2])
        self.pt_blocks = nn.ModuleList([SA_Block(feature_dims[2]) for _ in range(4)])
        self.conv_fuse = nn.Sequential(
            nn.Conv1d(feature_dims[2]*5, feature_dims[3], 1),
            nn.BatchNorm1d(feature_dims[3]),
            nn.ReLU()
        )
        self.relu = nn.ReLU()
        self.use_normals = use_normals
    def execute(self, xyz_in, normals_in=None):
        pos_feat = self.pos_embed(xyz_in.permute(0, 2, 1))        # [B,N,51]
        if self.use_normals:
            nor_feat = normals_in.permute(0, 2, 1)                    # [B,N,3]
            x = concat([pos_feat, nor_feat], dim=-1).permute(0, 2, 1) # [B,54,N]
        else:
            x = pos_feat.permute(0, 2, 1)                            # [B,51,N]
        xyz_lvls, feat_lvls = [], []
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))
        feat_lvls.append(x); xyz_lvls.append(xyz_in)
        # print(x.shape)
        xyz0 = xyz_in.permute(0, 2, 1)
        new_xyz1, new_feat1 = sample_and_group(512, 32, xyz0, x.permute(0, 2, 1))
        # print(new_xyz1.shape, new_feat1.shape)
        feat1 = self.gather_local0(new_feat1)
        feat_lvls.append(feat1)
        xyz_lvls.append(new_xyz1.permute(0, 2, 1))

        new_xyz2, new_feat2 = sample_and_group(256, 32, new_xyz1, feat1.permute(0, 2, 1))
        feat2 = self.gather_local1(new_feat2)
        feat_lvls.append(feat2)
        xyz_lvls.append(new_xyz2.permute(0, 2, 1))

        feats = [feat2]
        for blk in self.pt_blocks:
            feat2 = blk(feat2, new_xyz2.permute(0, 2, 1))
            feats.append(feat2)

        feat3 = concat(feats, dim=1)
        feat3 = self.conv_fuse(feat3)
        feat_lvls.append(feat3); xyz_lvls.append(new_xyz2.permute(0, 2, 1))

        global_feat = jt.max(feat3, 2)
        point_feat  = feat3.permute(0, 2, 1)
        return global_feat, point_feat, feat_lvls[::-1], xyz_lvls[::-1]

class Local_op(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, 1, bias=False)
        self.conv2 = nn.Conv1d(out_channels, out_channels, 1, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU()
    def execute(self, x):
        b, n, s, d = x.size()  # [B, N, S, D]
        x = x.permute(0, 1, 3, 2)  # [B, N, D, S]
        x = x.reshape(-1, d, s)    # [B*N, D, S]
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))
        x = jt.max(x, 2)           # [B*N, out_channels]
        x = x.reshape(b, n, -1)    # [B, N, out_channels]
        return x.permute(0, 2, 1)

def three_interpolate(src_xyz, tgt_xyz, src_feat):
    idx = knn_point(3, src_xyz.permute(0, 2, 1), tgt_xyz.permute(0, 2, 1))
    grouped_feat = index_points(src_feat.permute(0, 2, 1), idx)
    dists = (index_points(src_xyz.permute(0, 2, 1), idx) - tgt_xyz.permute(0, 2, 1).unsqueeze(2)) ** 2
    dists = jt.sqrt(dists.sum(-1) + 1e-9)
    weight = 1.0 / dists
    weight = weight / weight.sum(-1, keepdims=True)
    interpolated = (grouped_feat * weight.unsqueeze(-1)).sum(2)
    return interpolated.permute(0, 2, 1)

class DecoderStep(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.fuse = nn.Sequential(
            nn.Conv1d(in_ch + skip_ch, out_ch, 1),
            nn.BatchNorm1d(out_ch),
            nn.ReLU(),
            nn.Conv1d(out_ch, out_ch, 1),
            nn.BatchNorm1d(out_ch),
            nn.ReLU()
        )
        self.sa = SA_Block(out_ch)
        self.res_conv = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
    def execute(self, x_up, x_skip, xyz):
        x = concat([x_up, x_skip], dim=1)
        x = self.fuse(x)
        x = self.sa(x, xyz)
        return x + self.res_conv(x_up)

class SkinDecoder(nn.Module):
    def __init__(self, num_joints, feature_dims=[1024, 512, 256, 128]):
        super().__init__()
        self.init_proj = nn.Sequential(
            nn.Conv1d(feature_dims[0], feature_dims[0], 1),
            nn.BatchNorm1d(feature_dims[0]), nn.ReLU()
        )
        self.dec3 = DecoderStep(feature_dims[0], feature_dims[1], feature_dims[1])
        self.dec2 = DecoderStep(feature_dims[1], feature_dims[2], feature_dims[2])
        self.dec1 = DecoderStep(feature_dims[2], feature_dims[3], feature_dims[3])
        self.dec0 = DecoderStep(feature_dims[3], feature_dims[3], feature_dims[3])
        self.head = nn.Sequential(
            nn.Conv1d(feature_dims[3], 512, 1),
            nn.BatchNorm1d(512), nn.ReLU(),
            nn.Conv1d(512, 256, 1),
            nn.BatchNorm1d(256), nn.ReLU(),
            nn.Conv1d(256, num_joints, 1)
        )
        self.softmax = nn.Softmax(dim=1)
    def execute(self, feat_lvls, xyz_lvls):
        x = self.init_proj(feat_lvls[0])
        x_up = three_interpolate(xyz_lvls[0], xyz_lvls[1], x)
        x = self.dec3(x_up, feat_lvls[1], xyz_lvls[1])
        x_up = three_interpolate(xyz_lvls[1], xyz_lvls[2], x)
        x = self.dec2(x_up, feat_lvls[2], xyz_lvls[2])
        x_up = three_interpolate(xyz_lvls[2], xyz_lvls[3], x)
        x = self.dec1(x_up, feat_lvls[3], xyz_lvls[3])
        x = self.dec0(x, feat_lvls[3], xyz_lvls[3])
        skin = self.softmax(self.head(x))
        return skin.permute(0, 2, 1)

class JointSkinModel(nn.Module):
    def __init__(self, feat_dim=256, num_joints=22,
                 backbone_dims=[128, 256, 512, 1024],
                 fourier_freqs=8, include_pi=False,
                 refine_layers=3, attn_heads=8):
        super().__init__()
        self.num_joints = num_joints
        self.backbone = PT2_Backbone(fourier_freqs=fourier_freqs,
                                     include_pi=include_pi,
                                     feature_dims=backbone_dims)
        self.regressor = nn.Sequential(
            nn.Linear(backbone_dims[-1], backbone_dims[-1]),
            nn.ReLU(),
            nn.Linear(backbone_dims[-1], num_joints * 3)
        )
        self.refine_layers = refine_layers
        if refine_layers > 0:
            self.joint_feat_proj = nn.Linear(3, feat_dim)  
            self.refine_blocks = nn.ModuleList()
            for _ in range(refine_layers):
                self.refine_blocks.append(
                    ResidualAttentionBlock(
                        n_ctx=num_joints,
                        width=feat_dim,
                        heads=attn_heads,
                        init_scale=0.1
                    )
                )
                self.refine_blocks.append(
                    ResidualCrossAttentionBlock(
                        n_data=None,
                        width=feat_dim,
                        heads=attn_heads,
                        data_width=backbone_dims[0],
                        init_scale=0.1
                    )
                )
            self.joint_delta = nn.Linear(feat_dim, 3)
        
        self.decoder = SkinDecoder(num_joints,
                                   feature_dims=[backbone_dims[-1],
                                                 backbone_dims[-2],
                                                 backbone_dims[-3],
                                                 backbone_dims[0]])
        print(f"refine_blocks_parameters: {sum(p.numel() for p in self.refine_blocks.parameters())}")
    def execute(self, vertices, normals):
        B, N, _ = vertices.shape
        xyz = vertices.permute(0, 2, 1)     # [B,3,N]
        nor = normals.permute(0, 2, 1)      # [B,3,N]
        global_feat, point_feat, feat_lvls, xyz_lvls = self.backbone(xyz, nor)

        joints_init = self.regressor(global_feat).reshape(B, self.num_joints, 3)

        # joints_refined = joints_init
        if self.refine_layers > 0:
            joints_init_detached = joints_init.detach()
            joint_feat = self.joint_feat_proj(joints_init_detached)
            
            point_feat = feat_lvls[-1].permute(0, 2, 1)
            
            for block in self.refine_blocks:
                if isinstance(block, ResidualAttentionBlock):
                    joint_feat = block(joint_feat)
                elif isinstance(block, ResidualCrossAttentionBlock):
                    joint_feat = block(joint_feat, point_feat)

            delta = self.joint_delta(joint_feat)
            # joints_refined = joints_init + delta

        skin = self.decoder(feat_lvls, xyz_lvls)
        
        return joints_init, delta, skin

if __name__ == "__main__":
    jt.flags.use_cuda = 1
    model = JointSkinModel(num_joints=22, fourier_freqs=8, include_pi=True, refine_layers=3)
    vertices = jt.randn(2, 1024, 3)
    normals  = jt.randn(2, 1024, 3)
    joints_init, delta, skin = model(vertices, normals)
    print("Initial joints:", joints_init.shape)     # [2,22,3]
    print("delta:", delta.shape)  # [2,22,3]
    print("Skin weights:", skin.shape)             # [2,1024,22]
