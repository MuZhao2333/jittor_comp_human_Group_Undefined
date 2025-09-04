import jittor as jt
import numpy as np
import os
import argparse
from tqdm import tqdm
import random

from dataset.dataset import get_dataloader, transform
from dataset.sampler import SamplerMix
from models.joint_model import JointSkinModel
from scipy.spatial import cKDTree
from dataset.format import num_joints
jt.flags.use_cuda = 1

def seed_all(seed):
    jt.set_global_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

def predict(args):
    model = JointSkinModel(feat_dim=256, num_joints=num_joints)
    print(f"num_joints: {num_joints}")

    if args.pretrained_model:
        model.load(args.pretrained_model)

    sampler = SamplerMix(num_samples=2048, vertex_samples=1024)

    predict_loader = get_dataloader(
        data_root=args.data_root,
        data_list=args.predict_data_list,
        train=False,
        batch_size=args.batch_size,
        shuffle=False,
        sampler=sampler,
        transform=transform,
        return_origin_vertices=True,
        use_approx_normals=args.use_approx_normals
    )

    predict_output_dir = args.predict_output_dir
    print("start predicting...")

    for batch_idx, data in tqdm(enumerate(predict_loader)):
        vertices, cls, id = data['vertices'], data['cls'], data['id']
        origin_vertices, N = data['origin_vertices'], data['N']
        normals= data['normals']
        pred_joints,delta, pred_skin = model(vertices,normals)
        pred_joints=pred_joints+delta
        B = vertices.shape[0]
        for i in range(B):
            path = os.path.join(predict_output_dir, cls[i], str(id[i].item()))
            os.makedirs(path, exist_ok=True)

            joints_np = pred_joints[i].numpy()
            np.save(os.path.join(path, "predict_skeleton"), joints_np)

            # resample
            skin = pred_skin[i].numpy()
            o_vertices = origin_vertices[i, :N[i]].numpy()

            tree = cKDTree(vertices[i].numpy())
            distances, indices = tree.query(o_vertices, k=3)

            weights = 1 / (distances + 1e-6)
            weights /= weights.sum(axis=1, keepdims=True)

            skin_resampled = np.zeros((o_vertices.shape[0], skin.shape[1]))
            for v in range(o_vertices.shape[0]):
                skin_resampled[v] = weights[v] @ skin[indices[v]]

            np.save(os.path.join(path, "predict_skin"), skin_resampled)
            np.save(os.path.join(path, "transformed_vertices"), o_vertices)
    print("finished")

def main():
    parser = argparse.ArgumentParser(description='Joint prediction of skeleton and skin')
    parser.add_argument('--data_root', type=str, default='data')
    parser.add_argument('--predict_data_list', type=str, required=True)
    parser.add_argument('--pretrained_model', type=str, required=True)
    parser.add_argument('--predict_output_dir', type=str, required=True)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--use_approx_normals', type=int, required=True,
                        help='Use approximate normals for faster computation')
    args = parser.parse_args()
    seed_all(123)
    predict(args)

if __name__ == '__main__':
    main()