#!/usr/bin/env python3
"""Cluster LoDoPaB supervised FBP -> benchmark UNet, image-space MSE."""
import argparse, csv, hashlib, json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.tensorboard import SummaryWriter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from skimage.metrics import structural_similarity, peak_signal_noise_ratio
from models import UNet
from utils_lodopab import get_images_from_pt
import utils as u

HERE = Path(__file__).resolve().parent
PHOTONS, H = 6000, 336

def parse():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gt-dir',type=Path,default=Path('/scratch/nadja/homebackup/john/gt_pt/'))
    p.add_argument('--output-dir',type=Path)
    p.add_argument('--tb-dir',type=Path)
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--epochs',type=int,default=10000)
    p.add_argument('--number-training-imgs','--number_training_imgs',type=int,default=1000)
    p.add_argument('--batch-size','--batch_size',type=int,default=32)
    p.add_argument('--fbp-batch',type=int,default=4)
    p.add_argument('--angles',type=int,choices=[16,32],default=32)
    p.add_argument('--noise_intensity','--noise-intensity',type=float,choices=[6000.],default=6000.)
    p.add_argument('--random_mask',action='store_true',help='TensorBoard group only; no training masks')
    p.add_argument('--learning-rate','--learning_rate',type=float,default=1e-4)
    p.add_argument('--eval-every','--eval_every',type=int,default=10)
    p.add_argument('--save-every','--save_every',type=int,default=100)
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--smoke-test',action='store_true')
    return p.parse_args()

def sha(t):
    return hashlib.sha256(t.contiguous().numpy().tobytes()).hexdigest()

@torch.no_grad()
def prepare(ref, reconstructor, device, batch, angles):
    # Generate entire split in one call: helper uses split-wide maximum and seed 41.
    raw=u.create_noisy_sinograms_poisson(ref.to(device),angles,attenuation_factor=2.76,photon_count=PHOTONS,correlated_noise=False).detach().cpu().float()
    if tuple(raw.shape)!=(len(ref),1,H,angles): raise ValueError(f'Unexpected sinograms {raw.shape}')
    digest=sha(raw.transpose(-1,-2)) # same orientation as E2I manifest
    inputs=[]
    for z in raw.split(batch):
        # Use the exact CPU, per-image FBP path of benchmark direct inference.
        inputs.append(reconstructor.prepare_batch_test(z)[0].detach().cpu().float())
    x=torch.cat(inputs)
    if x.shape!=(len(ref),1,H,H) or not torch.isfinite(x).all(): raise ValueError('Invalid FBP output')
    return x,digest

@torch.no_grad()
def evaluate(model,loader,device,mask,lp):
    from piq import haarpsi
    model.eval(); preds=[]; scores={k:[] for k in ('mse','ssim','psnr','lpips','haarpsi')}
    for x,y in loader:
        pred=model(x.to(device)).float()*mask
        y=y.to(device); preds.append(pred.cpu())
        for p,g in zip(pred,y):
            a,b=p[0].cpu().numpy(),g[0].cpu().numpy(); rng=max(float(np.ptp(b)),1e-8)
            scores['mse'].append(float(np.mean((a-b)**2)))
            scores['ssim'].append(float(structural_similarity(b,a,data_range=rng)))
            scores['psnr'].append(float(peak_signal_noise_ratio(b,a,data_range=rng)))
            scores['lpips'].append(u.compute_lpips(lp,p[None],g[None],device))
            scores['haarpsi'].append(float(haarpsi(p[None].clamp(0,1),g[None].clamp(0,1),data_range=1.).item()))
    return torch.cat(preds),{k:np.asarray(v) for k,v in scores.items()}

def main():
    a=parse(); device=torch.device(a.device)
    if min(a.epochs,a.batch_size,a.fbp_batch,a.eval_every,a.number_training_imgs)<=0 or a.save_every<0 or a.learning_rate<=0: raise ValueError('Invalid arguments')
    if device.type=='cuda': torch.cuda.set_device(device)
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    if not a.gt_dir.is_dir(): raise FileNotFoundError(a.gt_dir)
    images=get_images_from_pt(str(a.gt_dir),amount_of_images='all',scale_number=1)
    images=u.rescale_images(images,str(device),target_size=(len(images),H,H)).cpu().float()
    if len(images)<584+a.number_training_imgs or not torch.isfinite(images).all(): raise ValueError('Invalid dataset')
    train=images[584:584+a.number_training_imgs]; val=images[400:584]
    reconstructor=u.Proj2Proj(device=str(device))
    xtrain,trainhash=prepare(train,reconstructor,device,a.fbp_batch,a.angles)
    xval,valhash=prepare(val,reconstructor,device,a.fbp_batch,a.angles)
    del reconstructor
    model=UNet(in_channels=1,out_channels=1).to(device)
    opt=torch.optim.Adam(model.parameters(),lr=a.learning_rate)
    mask=torch.from_numpy(u.create_circular_mask(H,H,H//2)).to(device)[None,None]
    trainloader=DataLoader(TensorDataset(xtrain,train[:,None]),batch_size=a.batch_size,shuffle=True)
    valloader=DataLoader(TensorDataset(xval,val[:,None]),batch_size=a.batch_size,shuffle=False)
    if a.smoke_test:
        p=model(xtrain[:2].to(device)); loss=F.mse_loss(p,train[:2,None].to(device)); loss.backward()
        if not torch.isfinite(loss) or not all(torch.isfinite(q.grad).all() for q in model.parameters() if q.grad is not None): raise ValueError('Nonfinite loss/gradient')
        print('Smoke test passed; train/validation sinogram SHA256:',trainhash,valhash,flush=True); return
    exp=f'Supervised_loss_MSE_image_lr_{a.learning_rate}_angles_{a.angles}_intensity_6000.0_train_{a.number_training_imgs}'
    out=(a.output_dir or HERE.parent/'outputs_revision'/'weights_paper_6000.0_s2i_checkpointed'/exp).resolve()
    tb=(a.tb_dir or HERE.parent/'tensorboards_revision'/f'tensorboard_ii_{a.angles}_6000.0_random_{a.random_mask}'/exp).resolve()
    out.mkdir(parents=True,exist_ok=False)
    print('Weights:',out,'\nTensorBoard:',tb,flush=True)
    cfg={**vars(a),'angles':a.angles,'photon_count':PHOTONS,'correlated_noise':False,'target_scale':1.,'global_factor':1.,'loss':'image MSE','input_normalization':'none beyond benchmark GT preprocessing','fbp_path':'Proj2Proj.prepare_batch_test (CPU per-image)','random_mask_training':False,'output_mask_radius':168,'gt_rotation_degrees':0,'train_indices':[584,584+a.number_training_imgs],'validation_indices':[400,584],'test_indices':[0,400],'train_sinogram_sha256':trainhash,'validation_sinogram_sha256':valhash}
    (out/'config.json').write_text(json.dumps(cfg,default=str,indent=2))
    import lpips
    lp=lpips.LPIPS(net='alex').to(device).eval()
    best={'mse':float('inf'),'ssim':-float('inf'),'psnr':-float('inf')}; history=[]
    writer=SummaryWriter(str(tb))
    try:
        for epoch in range(a.epochs):
            model.train(); total=0.; count=0
            for x,y in trainloader:
                x,y=x.to(device),y.to(device); opt.zero_grad(set_to_none=True)
                loss=F.mse_loss(model(x).float(),y); loss.backward(); opt.step()
                total+=loss.item()*y.numel(); count+=y.numel()
            writer.add_scalar('Train/MSE',total/count,epoch); writer.add_scalar('Training/Loss',total/count,epoch)
            if a.save_every and (epoch+1)%a.save_every==0: torch.save(model.state_dict(),out/f'checkpoint_epoch_{epoch+1}.pth')
            if epoch%a.eval_every!=0 and epoch+1!=a.epochs: continue
            pred,scores=evaluate(model,valloader,device,mask,lp); row={k:float(v.mean()) for k,v in scores.items()}
            for k,v in row.items():
                writer.add_scalar(f'Validation/{k.upper()}',v,epoch)
                writer.add_scalar(f'SupervisedValidation/P2P_{k.upper()}',v,epoch)
                writer.add_scalar(f'P2P/{k.upper()}_Last',v,epoch)
                writer.add_scalar(f'Performance/{k.upper()}',v,epoch)
            for k in best:
                v=row[k]
                if np.isfinite(v) and (v<best[k] if k=='mse' else v>best[k]):
                    best[k]=v; name=f'best_validation_{k}'
                    torch.save(model.state_dict(),out/f'{name}.pth')
                    (out/f'{name}.json').write_text(json.dumps(dict(checkpoint=f'{name}.pth',epoch=epoch+1,selection_metric=k,selection_score=v,validation=row,target_scale=1.),indent=2))
            for k in ('ssim','psnr'): writer.add_scalar(f'P2P/{k.upper()}_Max',best[k],epoch)
            fig,axes=plt.subplots(1,3,figsize=(12,4))
            for ax,img,title in zip(axes,(val[0],pred[0,0],xval[0,0]),('Ground truth','Supervised UNet','FBP input')):
                ax.imshow(img,cmap='gray',vmin=0,vmax=1); ax.set_title(title); ax.axis('off')
            fig.tight_layout(); writer.add_figure('Reconstruction_Comparison/Supervised',fig,epoch); plt.close(fig)
            history.append(dict(epoch=epoch+1,**row))
            with (out/'validation_metrics.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(history[0])); w.writeheader(); w.writerows(history)
            writer.flush(); print(f'Epoch {epoch+1}: train MSE={total/count:.7g}, validation={row}',flush=True)
        checkpoint=out/'best_validation_mse.pth'; model.load_state_dict(torch.load(checkpoint,map_location=device,weights_only=True))
        # Independent test measurements generated only after selection.
        test=images[:400]; reconstructor=u.Proj2Proj(device=str(device)); xtest,testhash=prepare(test,reconstructor,device,a.fbp_batch,a.angles)
        pred,scores=evaluate(model,DataLoader(TensorDataset(xtest,test[:,None]),batch_size=a.batch_size),device,mask,lp)
        dst=out/'final_test'/'best_validation_mse'/'supervised'; dst.mkdir(parents=True,exist_ok=False)
        torch.save(pred[:,0],dst/'all_reconstructions.pt'); np.savez(dst/'metrics.npz',**scores)
        import pandas as pd
        pd.DataFrame(scores).assign(test_index=np.arange(400),gt_rotation_degrees=0.).to_csv(dst/'metrics.csv',index=False)
        row={k:float(v.mean()) for k,v in scores.items()}; pd.DataFrame([dict(method='Supervised',global_factor=1.,**{k.upper():v for k,v in row.items()})]).to_csv(out/'final_test_metrics.csv',index=False)
        (dst/'reconstruction_manifest.json').write_text(json.dumps(dict(checkpoint=str(checkpoint),checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),dataset_indices=list(range(400)),global_factor=1.,calibrated=True,output_mask_radius=168,gt_rotation_degrees=0,angles=a.angles,photon_count=6000,test_sinogram_sha256=testhash,shape=list(pred[:,0].shape)),indent=2))
        print('FINAL TEST:',row,'\nWeights:',out,'\nTensorBoard:',tb,flush=True)
    finally: writer.close()

if __name__=='__main__': main()