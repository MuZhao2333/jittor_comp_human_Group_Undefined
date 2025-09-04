import jittor as jt
import numpy as np
import os
from jittor.dataset import Dataset

import os
from typing import List, Dict, Callable, Union
import glob
from .asset import Asset
from .sampler import Sampler
# --------------------------------------------------
# 1. 全局缓存：一次性把 data/track 所有动捕矩阵读进来
#     同时裁剪掉每段动作尾部的静止帧
# --------------------------------------------------
_TRACK_FRAMES = None       # shape: (TOTAL, 52, 4, 4)
_TRACK_LUT   = None       # list[(file_idx, frame_idx)]

def _detect_static_tail_one(matrices: np.ndarray,
                            trans_weight: float = 1.0,
                            rot_threshold: float = 1e-3,
                            min_static_len: int = 30) -> int:
    """
    对单条 (F,52,4,4) 序列，返回“从哪一帧开始静止”。
    如果全程都在运动，则返回 F（即不裁剪）。
    """
    F = matrices.shape[0]
    root = matrices[:, 0]                 # (F,4,4)
    trans = root[:, :3, 3]                # (F,3)
    rot   = root[:, :3, :3]               # (F,3,3)

    trans_diff = np.linalg.norm(trans[1:] - trans[:-1], axis=-1)     # (F-1,)
    rot_diff   = np.arccos(
        np.clip((np.trace(rot[:-1] @ rot[1:].transpose(0, 2, 1), axis1=1, axis2=2) - 1) / 2,
                -1, 1)
    )

    diff = trans_weight * trans_diff + rot_diff          # (F-1,)
    is_static = diff < rot_threshold

    run_len = 0
    for t in range(F - 1):
        if is_static[t]:
            run_len += 1
            if run_len >= min_static_len:
                return t + 1 - run_len
        else:
            run_len = 0
    return F   # 没有检测到静止尾巴


def _load_track_poses(track_root: str = 'data/track',
                      trans_weight: float = 1.0,
                      rot_threshold: float = 1e-3,
                      min_static_len: int = 30):
    """
    读入所有 *.npz，裁剪静止尾巴，再缓存。
    额外参数与静止检测相关，可在外部通过环境变量或调用时传参修改。
    """
    global _TRACK_FRAMES, _TRACK_LUT
    if _TRACK_FRAMES is not None:
        return _TRACK_FRAMES, _TRACK_LUT

    files = sorted(glob.glob(os.path.join(track_root, '*.npz')))
    frames_list = []
    _TRACK_LUT  = []

    for file_idx, f in enumerate(files):
        arr = np.load(f)['matrix_basis']          # (F_raw, 52, 4, 4)
        first_static = _detect_static_tail_one(
            arr, trans_weight, rot_threshold, min_static_len
        )
        print(f"file_idx={file_idx}, first_static={first_static} , len={arr.shape[0]}")
        arr = arr[:first_static] 
        frames_list.append(arr.astype(np.float32))

        for frame_idx in range(arr.shape[0]):
            _TRACK_LUT.append((file_idx, frame_idx))

    _TRACK_FRAMES = np.concatenate(frames_list, axis=0)   # (TOTAL_clean, 52, 4, 4)
    print(f'[dataset] load & crop static tails: {len(_TRACK_LUT)} frames kept.')
    return _TRACK_FRAMES, _TRACK_LUT

def transform(asset: Asset):
    """
    Transform the asset data into [-1, 1]^3.
    """
    # Find min and max values for each dimension of points
    min_vals = np.min(asset.vertices, axis=0)
    max_vals = np.max(asset.vertices, axis=0)
    
    # Calculate the center of the bounding box
    center = (min_vals + max_vals) / 2
    
    # Calculate the scale factor to normalize to [-1, 1]
    # We take the maximum range across all dimensions to preserve aspect ratio
    scale = np.max(max_vals - min_vals) / 2
    
    # Normalize points to [-1, 1]^3
    normalized_vertices = (asset.vertices - center) / scale
    
    # Apply the same transformation to joints
    if asset.joints is not None:
        normalized_joints = (asset.joints - center) / scale
    else:
        normalized_joints = None
    
    asset.vertices  = normalized_vertices
    asset.joints    = normalized_joints
    # remember to change matrix_local !
    asset.matrix_local[:, :3, 3] = normalized_joints

class RigDataset(Dataset):
    '''
    A simple dataset class.
    '''
    def __init__(
        self,
        data_root: str,
        paths: List[str],
        train: bool,
        batch_size: int,
        shuffle: bool,
        sampler: Sampler,
        transform: Union[Callable, None] = None,
        return_origin_vertices: bool = False,
        random_pose: bool = False,
        use_approx_normals: bool = True,
        pretrain: bool = True,
    ):
        super().__init__()
        self.data_root  = data_root
        self.paths      = paths.copy()
        self.batch_size = batch_size
        self.train      = train
        self.pretrain   = pretrain
        self.shuffle    = shuffle
        self._sampler   = sampler # do not use `sampler` to avoid name conflict
        self.transform  = transform
        self.random_pose = random_pose
        self.return_origin_vertices = return_origin_vertices
        self.set_attrs(
            batch_size=self.batch_size,
            total_len=len(self.paths),
            shuffle=self.shuffle,
        )
        self.use_approx_normals = use_approx_normals
    def __getitem__(self, index) -> Dict:
        """
        Get a sample from the dataset
        
        Args:
            index (int): Index of the sample
            
        Returns:
            data (Dict): Dictionary containing the following keys:
                - vertices: jt.Var, (B, N, 3) point cloud data
                - normals: jt.Var, (B, N, 3) point cloud normals
                - joints: jt.Var, (B, J, 3) joint positions
                - skin: jt.Var, (B, J, J) skinning weights
        """
        
        path = self.paths[index]
        asset = Asset.load(os.path.join(self.data_root, path))
        if self.random_pose:
            dice = np.random.rand()
            if(self.train):
                if(not self.pretrain):
                    # 微调阶段
                    # 以概率p=0.2加上整个点云的随机旋转
                    asset.random_rotate_xyz(prob= 0.2,max_angle_deg= 30)
                    if dice < 0.5:                          # 50% 动捕帧
                        frames, lut = _load_track_poses()
                        total = len(lut)
                        if total:
                            pick = np.random.randint(total)
                            file_idx, frame_idx = lut[pick]
                            offset = 0
                            for i in range(file_idx):
                                offset += _load_track_poses()[0][i].shape[0]
                            matrix_basis = frames[offset + frame_idx]   # (52,4,4)
                            asset.apply_matrix_basis(matrix_basis,
                                                    use_approx_normals=self.use_approx_normals)
                    elif dice < 0.85:                        # 35% 随机动作
                        matrix_basis = asset.get_random_matrix_basis(30.0)
                        asset.apply_matrix_basis(matrix_basis,
                                                use_approx_normals=self.use_approx_normals)
                    # 其余 15% 保持原姿态
                else:
                    # 预训练
                    if dice < 0.5:                        # 50% 随机动作
                        matrix_basis = asset.get_random_matrix_basis(30.0)
                        asset.apply_matrix_basis(matrix_basis,
                                                use_approx_normals=self.use_approx_normals)
                    # 其余 50% 保持原姿态
            else:
                # val阶段：50% 动捕动作，50% 保持原姿态
                if(dice <0.5):
                    frames, lut = _load_track_poses()
                    total = len(lut)
                    if total:
                        pick = np.random.randint(total)
                        file_idx, frame_idx = lut[pick]
                        offset = 0
                        for i in range(file_idx):
                            offset += _load_track_poses()[0][i].shape[0]
                        matrix_basis = frames[offset + frame_idx]   # (52,4,4)
                        asset.apply_matrix_basis(matrix_basis,
                                                use_approx_normals=self.use_approx_normals)
                
        if self.transform is not None:
            self.transform(asset)
        origin_vertices = jt.array(asset.vertices.copy()).float32()
        
        sampled_asset = asset.sample(sampler=self._sampler)

        vertices    = jt.array(sampled_asset.vertices).float32()
        normals     = jt.array(sampled_asset.normals).float32()

        if sampled_asset.joints is not None:
            joints      = jt.array(sampled_asset.joints).float32()
        else:
            joints      = None

        if sampled_asset.skin is not None:
            skin        = jt.array(sampled_asset.skin).float32()
        else:
            skin        = None

        res = {
            'vertices': vertices,
            'normals': normals,
            'cls': asset.cls,
            'id': asset.id,
        }
        if joints is not None:
            res['joints'] = joints
        if skin is not None:
            res['skin'] = skin
        if self.return_origin_vertices:
            res['origin_vertices'] = origin_vertices
        return res

    def collate_batch(self, batch):
        if self.return_origin_vertices:
            max_N = max(b['origin_vertices'].shape[0] for b in batch)
            for b in batch:
                N = b['origin_vertices'].shape[0]
                b['origin_vertices'] = np.pad(
                    b['origin_vertices'], ((0, max_N-N), (0,0)), 'constant')
                b['N'] = N

        max_n = max(b['vertices'].shape[0] for b in batch)
        for b in batch:
            n = b['vertices'].shape[0]
            if n < max_n:
                b['vertices'] = np.pad(
                    b['vertices'], ((0, max_n-n), (0,0)), 'constant')
                b['normals']  = np.pad(
                    b['normals'],  ((0, max_n-n), (0,0)), 'constant')
                if 'joints' in b and b['joints'] is not None:
                    b['joints'] = np.pad(
                        b['joints'], ((0, max_n-n), (0,0)), 'constant')
                if 'skin' in b and b['skin'] is not None:
                    b['skin'] = np.pad(
                        b['skin'], ((0, max_n-n), (0,0)), 'constant')

        return super().collate_batch(batch)

# Example usage of the dataset
def get_dataloader(
    data_root: str,
    data_list: str,
    train: bool,
    batch_size: int,
    shuffle: bool,
    sampler: Sampler,
    transform: Union[Callable, None] = None,
    return_origin_vertices: bool = False,
    random_pose: bool = False,
    use_approx_normals: bool = True,
    pretrain: bool = True,
):
    """
    Create a dataloader for point cloud data
    
    Args:
        data_root (str): Root directory for the data files
        data_list (str): Path to the file containing list of data files
        train (bool): Whether the dataset is for training
        batch_size (int): Batch size
        shuffle (bool): Whether to shuffle the dataset
        sampler (Sampler): Sampler to use for point cloud sampling
        transform (callable, optional): Optional post-transform to be applied on a sample
        return_origin_vertices (bool): Whether to return original vertices
        
    Returns:
        dataset (RigDataset): The dataset
    """
    with open(data_list, 'r') as f:
        paths = [line.strip() for line in f.readlines()]
    dataset = RigDataset(
        data_root=data_root,
        paths=paths,
        train=train,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=sampler,
        transform=transform,
        return_origin_vertices=return_origin_vertices,
        random_pose=random_pose,
        use_approx_normals=use_approx_normals,
        pretrain=pretrain,
    )
    from jittor.dataset import DataLoader
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=8
    )
    # return dataset
