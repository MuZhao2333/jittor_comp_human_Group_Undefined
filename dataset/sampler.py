import numpy as np
from numpy import ndarray
from typing import Tuple
from abc import ABC, abstractmethod

class Sampler(ABC):
    def __init__(self):
        pass
    
    def _sample_barycentric(self, vertex_groups, faces, face_index, random_lengths):
        v0 = vertex_groups[faces[face_index, 0]]
        v1 = vertex_groups[faces[face_index, 1]]
        v2 = vertex_groups[faces[face_index, 2]]
        w = 1.0 - random_lengths[:, 0, 0] - random_lengths[:, 1, 0]
        u = random_lengths[:, 0, 0]
        v = random_lengths[:, 1, 0]
        v_samples = w[:, None] * v0 + u[:, None] * v1 + v[:, None] * v2
        return v_samples
    
    @abstractmethod
    def sample(
        self,
        vertices: ndarray,
        vertex_normals: ndarray,
        face_normals: ndarray,
        vertex_groups: dict[str, ndarray],
        faces: ndarray,
    ) -> Tuple[ndarray, ndarray, dict[str, ndarray]]:
        '''
        Args:
            vertices: (N, 3)
            vertex_normals: (N, 3)
            face_normals: (F, 3)
            vertex_groups: dict{name: shape (N, x)}
            face: (F, 3)
        Returns:
            vertices, vertex_normals, vertex_groups
        '''
        return vertices, vertex_normals, vertex_groups

class SamplerMix(Sampler):
    '''
    Pick `vertex_samples` samples with SamplerOrigin, then pick `num_vertices`-`vertex_samples` samples
    with SamplerRandom.
    '''
    def __init__(self, num_samples: int, vertex_samples: int):
        super().__init__()
        self.num_samples = num_samples
        self.vertex_samples = vertex_samples
    
    def sample(
        self,
        vertices: ndarray,
        vertex_normals: ndarray,
        face_normals: ndarray,
        vertex_groups: dict[str, ndarray],
        faces: ndarray,
    ) -> Tuple[ndarray, ndarray, dict[str, ndarray]]:
        '''
        Args:
            vertices: (N, 3)
            vertex_normals: (N, 3)
            face_normals: (F, 3)
            vertex_groups: dict{name: shape (N, x)}
            face: (F, 3)
        Returns:
            vertices, vertex_normals, vertex_groups
        '''
        if self.num_samples==-1:
            return vertices, vertex_normals, vertex_groups
        
        # 1. sample vertices
        num_samples = self.num_samples
        perm = np.random.permutation(vertices.shape[0])
        vertex_samples = min(self.vertex_samples, vertices.shape[0])
        num_samples -= vertex_samples
        perm = perm[:vertex_samples]
        n_vertices = vertices[perm]
        n_normal = vertex_normals[perm]
        n_v = {name: v[perm] for name, v in vertex_groups.items()}
        
        # 2. sample surface
        perm = np.random.permutation(num_samples)
        vertex_samples, face_index, random_lengths = sample_surface(
            num_samples=num_samples,
            vertices=vertices,
            faces=faces,
            return_weight=True,
            apply_fps=True,  # 加上这个参数
        )

        vertex_samples = np.concatenate([n_vertices, vertex_samples], axis=0)
        normal_samples = np.concatenate([n_normal, face_normals[face_index]], axis=0)
        vertex_groups_samples = {}
        for n, v in vertex_groups.items():
            g = self._sample_barycentric(
                vertex_groups=v,
                faces=faces,
                face_index=face_index,
                random_lengths=random_lengths,
            )
            vertex_groups_samples[n] = np.concatenate([n_v[n], g], axis=0)
        return vertex_samples, normal_samples, vertex_groups_samples

def sample_surface(
    num_samples: int,
    vertices: ndarray,
    faces: ndarray,
    return_weight: bool = False,
    apply_fps: bool = True,
):
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    face_area = np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1) / 2
    cum_area = np.cumsum(face_area)
    
    oversample = int(num_samples * 2) if apply_fps else num_samples
    r = np.random.rand(oversample) * cum_area[-1]
    face_index = np.searchsorted(cum_area, r)

    u = np.random.rand(oversample, 1)
    v = np.random.rand(oversample, 1)
    mask = u + v > 1
    u[mask] = 1 - u[mask]
    v[mask] = 1 - v[mask]
    w = 1 - u - v
    v0 = vertices[faces[face_index, 0]]
    v1 = vertices[faces[face_index, 1]]
    v2 = vertices[faces[face_index, 2]]
    samples = w * v0 + u * v1 + v * v2

    if apply_fps:
        selected_idx = farthest_point_sampling(samples, num_samples)
        samples = samples[selected_idx]
        face_index = face_index[selected_idx]
        w = w[selected_idx]
        u = u[selected_idx]
        # 重建 random_lengths
        random_lengths = np.concatenate([u, v[selected_idx]], axis=1)[:, :, np.newaxis]
    else:
        random_lengths = np.concatenate([w, u], axis=1)[:, :, np.newaxis]

    if not return_weight:
        return samples
    return samples, face_index, random_lengths

def farthest_point_sampling(points: ndarray, k: int) -> ndarray:
    """
    从points中选出k个点，使它们尽可能均匀分布。
    Args:
        points: (N, 3)
        k: int, 目标点数
    Returns:
        selected_points: (k, 3)
    """
    N = points.shape[0]
    selected_idx = np.zeros(k, dtype=np.int32)
    distances = np.full(N, np.inf)

    # 随机选第一个点
    selected_idx[0] = np.random.randint(0, N)
    selected_point = points[selected_idx[0]]

    for i in range(1, k):
        dist = np.linalg.norm(points - selected_point, axis=1)
        distances = np.minimum(distances, dist)
        selected_idx[i] = np.argmax(distances)
        selected_point = points[selected_idx[i]]

    return selected_idx
