import jittor as jt
import numpy as np
import os, argparse, random, time
from jittor import nn, optim
from jittor.lr_scheduler import CosineAnnealingLR
import wandb
from dataset.dataset import get_dataloader, transform
from dataset.sampler import SamplerMix
from models.joint_model import JointSkinModel
from models.metrics import J2J
from dataset.exporter import Exporter
from dataset.format import parents, id_to_name
from dataset.format import num_joints
jt.flags.use_cuda = 1

def seed_all(seed):
    jt.set_global_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
def validate(model, val_loader, precise_val_loader, args, epoch):
    model.eval()
    def _run_validation(loader, log_prefix: str):
        total_joint_mse = 0.0
        total_skin_mse = 0.0
        total_skin_l1 = 0.0
        total_j2j = 0.0
        total_samples = 0

        if jt.rank == 0:
            exporter = Exporter()
            tmp_dir = f"./tmp/decoder/{log_prefix}_epoch_{epoch + 1}"
            os.makedirs(tmp_dir, exist_ok=True)
            show_id = np.random.randint(0, len(loader))
        else:
            exporter = None
            tmp_dir = ""
            show_id = -1

        mse_loss = nn.MSELoss()
        l1_loss = nn.L1Loss()

        for batch_idx, data in enumerate(loader):
            v, j, s, n = data['vertices'], data['joints'], data['skin'], data['normals']
            batch_size = v.shape[0]
            pred_j, delta,pred_s = model(v, n)
            pred_j=pred_j+delta
            batch_joint_mse = mse_loss(pred_j, j) * batch_size
            batch_skin_mse = mse_loss(pred_s, s) * batch_size
            batch_skin_l1 = l1_loss(pred_s, s) * batch_size

            batch_j2j = 0.0
            for i in range(batch_size):
                batch_j2j += J2J(pred_j[i], j[i])

            total_joint_mse += batch_joint_mse.item()
            total_skin_mse += batch_skin_mse.item()
            total_skin_l1 += batch_skin_l1.item()
            total_j2j += batch_j2j
            total_samples += batch_size

            if jt.rank == 0 and batch_idx == show_id:
                exporter._render_skeleton(f"{tmp_dir}/skeleton_pred.png", pred_j[0].numpy(), parents)
                exporter._render_skeleton(f"{tmp_dir}/skeleton_gt.png", j[0].numpy(), parents)
                exporter._render_pc(f"{tmp_dir}/pc.png", v[0].numpy())

                for i in id_to_name:
                    name = id_to_name[i]
                    exporter._render_skin(f"{tmp_dir}/{name}_pred.png",
                                          vertices=v.numpy()[0],
                                          skin=pred_s.numpy()[0, :, i],
                                          joint=pred_j[0, i])
                    exporter._render_skin(f"{tmp_dir}/{name}_gt.png",
                                          vertices=v.numpy()[0],
                                          skin=s.numpy()[0, :, i],
                                          joint=j[0, i])

        joint_mse_var = jt.array([total_joint_mse])
        skin_mse_var = jt.array([total_skin_mse])
        skin_l1_var = jt.array([total_skin_l1])
        j2j_var = jt.array([total_j2j])
        samples_var = jt.array([total_samples])

        if jt.in_mpi:
            joint_mse_var = joint_mse_var.mpi_all_reduce()
            skin_mse_var = skin_mse_var.mpi_all_reduce()
            skin_l1_var = skin_l1_var.mpi_all_reduce()
            j2j_var = j2j_var.mpi_all_reduce()
            samples_var = samples_var.mpi_all_reduce()

        global_joint_mse = joint_mse_var.item()
        global_skin_mse = skin_mse_var.item()
        global_skin_l1 = skin_l1_var.item()
        global_j2j = j2j_var.item()
        global_samples = samples_var.item()

        avg_joint_mse = global_joint_mse / global_samples
        avg_skin_mse = global_skin_mse / global_samples
        avg_skin_l1 = global_skin_l1 / global_samples
        avg_j2j = global_j2j / global_samples
        global_val_total = args.lambda_skel * avg_j2j + args.lambda_skin * avg_skin_l1

        if jt.rank == 0:
            print(f"[Epoch {epoch + 1}] {log_prefix.upper()} Loss Total: {global_val_total:.4f} | "
                  f"J_MSE: {avg_joint_mse:.4f} | S_MSE: {avg_skin_mse:.4f} | "
                  f"S_L1: {avg_skin_l1:.4f} | J2J: {avg_j2j:.4f}")

            wandb.log({
                f'{log_prefix}/loss_total': global_val_total,
                f'{log_prefix}/loss_joint_mse': avg_joint_mse,
                f'{log_prefix}/loss_skin_mse': avg_skin_mse,
                f'{log_prefix}/loss_skin_l1': avg_skin_l1,
                f'{log_prefix}/J2J': avg_j2j,
                f'{log_prefix}/epoch': epoch + 1
            })

        return global_val_total

    val_total = _run_validation(val_loader, log_prefix='val')
    # val_total = _run_validation(precise_val_loader, log_prefix='precise_val')
    return val_total

def train(args):
    model = JointSkinModel(feat_dim=256, num_joints=num_joints)
    print(f"num_joints: {num_joints}")
    if jt.in_mpi:
        model.mpi_param_broadcast(root=0)
    
    def count_parameters(model):
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    if jt.rank == 0:
        print(f"Total parameters: {count_parameters(model)}")
        if not os.path.exists(args.output_dir):
            os.makedirs(args.output_dir, exist_ok=True)
    
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.T_max)

    mse_loss = nn.MSELoss()
    l1_loss = nn.L1Loss()

    train_loader = get_dataloader(args.data_root, args.train_data_list, True, args.batch_size, True,
                                  SamplerMix(2048, 1024), transform,random_pose=args.random_pose,use_approx_normals=args.use_approx_normals,pretrain=args.pretrain)
    
    val_loader = get_dataloader(args.data_root, args.val_data_list, False, args.batch_size, False,
                                SamplerMix(2048, 1024), transform,random_pose=True,use_approx_normals=True)
    precise_val_loader = get_dataloader(args.data_root, args.val_data_list, False, args.batch_size, False,
                                SamplerMix(2048, 1024), transform,random_pose=True,use_approx_normals=False)
    best_loss = float("inf")
    if args.resume:
        if jt.rank == 0:
            print(f"=> Loading checkpoint '{args.resume}'")

        model.load(args.resume)
        if jt.rank == 0:
            print(f"   Best loss: {best_loss:.4f}")
            print(f"   Current LR: {optimizer.lr}")
    for epoch in range(args.epochs):
        model.train()
        total_loss = 0
        start_time = time.time()

        for batch_idx, data in enumerate(train_loader):
            v, j, s,n = data['vertices'], data['joints'], data['skin'],data['normals']

            pred_j, delta,pred_s = model(v,n)
            true_delta = (j - pred_j).detach()
            loss_delta_mse = mse_loss(delta,true_delta)
            loss_joint_mse = mse_loss(pred_j, j)
            loss_skin_mse = mse_loss(pred_s, s)
            loss_skin_l1 = l1_loss(pred_s, s)

            loss = args.lambda_skel * loss_joint_mse + args.lambda_skin * (loss_skin_mse + loss_skin_l1) + args.lambda_delta*loss_delta_mse 

            optimizer.zero_grad()
            optimizer.backward(loss)
            optimizer.step()

            total_loss += loss.item()
            
            if jt.rank == 0 and ((batch_idx + 1) % args.print_freq == 0 or (batch_idx + 1) == len(train_loader)):
                print(f"[Epoch {epoch+1}][Step {batch_idx+1}/{len(train_loader)}] "
                      f"Total: {loss.item():.4f} | J_MSE: {loss_joint_mse.item():.4f} | J_Delta_MSE: { loss_delta_mse.item():.4f} | "
                      f"S_MSE: {loss_skin_mse.item():.4f} | S_L1: {loss_skin_l1.item():.4f}")
                wandb.log({
                    'train/step_loss_total': loss.item(),
                    'train/step_loss_joint_mse': loss_joint_mse.item(),
                    'train/step_loss_skin_mse': loss_skin_mse.item(),
                    'train/step_loss_delta_mse':loss_delta_mse.item(),
                    'train/step_loss_skin_l1': loss_skin_l1.item(),
                    'train/lr': optimizer.lr,
                    'train/epoch': epoch + 1
                })

        if jt.rank == 0:
            avg_loss = total_loss / len(train_loader)
            elapsed = time.time() - start_time
            print(f"[Epoch {epoch+1}] Time elapsed: {elapsed:.2f} seconds")
            print(f"[Epoch {epoch+1}] Train Loss: {avg_loss:.4f}")
            wandb.log({'train/epoch_loss_total': avg_loss})

        if (epoch + 1) % args.val_freq == 0:
            val_total = validate(model, val_loader,precise_val_loader, args, epoch)

            if jt.rank == 0:
                if val_total < best_loss:
                    best_loss = val_total
                    model.save(os.path.join(args.output_dir, "best_model.pkl"))
                    print("Saved best model.")
                
                model.save(os.path.join(args.output_dir, f"checkpoint_epoch_{epoch+1}.pkl"))
                print(f"Saved checkpoint for epoch {epoch+1}.")
        if(epoch +1)%20 ==0:
            scheduler.step()

    if jt.rank == 0:
        model.save(os.path.join(args.output_dir, "final_model.pkl"))
        print("Training complete.")

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_root', type=str, default='data')
    parser.add_argument('--train_data_list', type=str, required=True)
    parser.add_argument('--val_data_list', type=str, required=True)
    parser.add_argument('--output_dir', type=str, default='output/joint_skin')
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--lr', type=float, default=1e-5)
    parser.add_argument('--T_max', type=int, default=2000)
    parser.add_argument('--val_freq', type=int, default=10)
    parser.add_argument('--print_freq', type=int, default=10)
    parser.add_argument('--factor', type=float, default=0.6)
    parser.add_argument('--patience', type=int, default=10)
    parser.add_argument('--min_lr', type=float, default=1e-6)
    parser.add_argument('--lambda_skel', type=float, default=1.5)
    parser.add_argument('--lambda_skin', type=float, default=1.0)
    parser.add_argument('--lambda_delta', type=float, default=1.0)
    parser.add_argument('--random_pose', type=int, default=1,
                        help='Apply random pose to asset')
    parser.add_argument('--use_approx_normals', type=int, default=1,
                        help='Use approximate normals for faster computation')
    parser.add_argument('--resume', type=str, default='',
                        help='Path to checkpoint for resuming training')
    parser.add_argument('--pretrain', type=int, default=1)
    
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()
    seed_all(123)
    if jt.rank == 0:
        run_name = f"TransRefiner_MoreAug_rotate_use_approx_normals_{args.use_approx_normals}"
        if args.resume:
            run_name += "_resumed"
        wandb.init(project="joint_skin_model", config=args, name=run_name)  
    train(args)