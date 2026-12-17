#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch
import torch.nn.functional as F
import pytorch_lightning as pl
import torchvision

from unet import UNet

def log_transform(proj):
    return -torch.log(torch.clamp(proj, min=1e-6))

def inv_log_transform(proj):
    return torch.exp(-proj)

def correct_flatfield(proj, flat, dark):
    return (proj-dark)/(flat-dark)

def inv_correct_flatfield(proj, flat, dark):
    return proj*(flat-dark)+dark

class NoLearningModule():
    def __init__(self, op, recon_fun):
        super().__init__()
        
        self.op = op
        self.recon_fun = recon_fun
        
    def reconstruct(self, proj_in, pre_log=False):
        if pre_log:
            proj_in = log_transform(proj_in)
            
        return self.recon_fun(self.op, proj_in)

class LRModule(pl.LightningModule):
    """
    Base class for learned CT reconstruction methods
    """
    def __init__(self, op, recon_fun, norm_factor, n_features, n_depth, n_group_channels):
        super().__init__()
        
        # op is the linear projection operator
        self.op = op
        # We used a normalization factor to ensure the network input has
        # roughly a variance of 1. This way the input matches the initial
        # weights of the network better.
        self.norm_factor = norm_factor
        # recon_fun stores an FBP or FDK reconstruction function depending
        # on whether the geometry is parallel or cone-beam
        self.recon_fun = recon_fun
        
        self.model = UNet(1, 1, n_features=n_features, n_depth=n_depth, n_group_channels=n_group_channels)

    def forward(self, x):
        return self.model(x/self.norm_factor)*self.norm_factor
        
    def reconstruct(self, proj_in, pre_log=False):
        if pre_log:
            proj_in = log_transform(proj_in)
            
        return self.forward(self.recon_fun(self.op, proj_in))
    
    def configure_optimizers(self):
        optimizer_g = torch.optim.Adam(self.parameters(), lr=1e-2)
        
        return [optimizer_g], []
    
class SupervisedVolLRModule(LRModule):
    """
    Supervised learned CT reconstruction using a volume as reference data.
    
    Using a network as post-process to a FBP/FDK was based on the FBPConvNet method in:
    - Jin, Kyong Hwan, et al. "Deep convolutional neural network for inverse problems in imaging." IEEE transactions on image processing 26.9 (2017): 4509-4522.
    
    """
    def __init__(self, op, recon_fun, norm_factor, n_features, n_depth, n_group_channels):
        super().__init__(op, recon_fun, norm_factor, n_features, n_depth, n_group_channels)

        self.save_hyperparameters(ignore=["op", "recon_fun"])
    
    def calc_loss(self, batch):
        proj_in, vol_ref = batch
        
        vol_out = self.reconstruct(proj_in)
        
        mse = F.mse_loss(vol_ref, vol_out)
        
        return mse

    def training_step(self, batch):
        mse = self.calc_loss(batch)
        
        self.log('mse_t', mse, on_step=True, on_epoch=True, prog_bar=True, logger=True, sync_dist=True)
        
        return mse
        
    def validation_step(self, batch):
        mse = self.calc_loss(batch)
        
        self.log('mse_v', mse, on_step=True, on_epoch=True, prog_bar=True, logger=True, sync_dist=True)
        
        return mse
    
class SupervisedProjLRModule(LRModule):
    """
    Supervised learned CT reconstruction using projection data as reference.
    An FBP/FDK reconstruction is calculated on-the-fly, to avoid having to store the reconstructions.
    
    Using a network as post-process to a FBP/FDK was based on the FBPConvNet method in:
    - Jin, Kyong Hwan, et al. "Deep convolutional neural network for inverse problems in imaging." IEEE transactions on image processing 26.9 (2017): 4509-4522.
    
    """
    def __init__(self, op, op_ref, recon_fun, norm_factor, n_features, n_depth, n_group_channels):
        super().__init__(op, recon_fun, norm_factor, n_features, n_depth, n_group_channels)
        
        self.op_ref = op_ref

        self.save_hyperparameters(ignore=["op", "op_ref", "recon_fun"])
    
    def calc_loss(self, batch):
        proj_in, proj_ref = batch
        
        vol_out = self.reconstruct(proj_in)
        vol_ref = self.recon_fun(self.op_ref, proj_ref)
        
        mse = F.mse_loss(vol_ref, vol_out)
        
        return mse

    def training_step(self, batch):
        mse = self.calc_loss(batch)
        
        self.log('mse_t', mse, on_step=True, on_epoch=True, prog_bar=True, logger=True, sync_dist=True)
        
        return mse
        
    def validation_step(self, batch):
        mse = self.calc_loss(batch)
        
        self.log('mse_v', mse, on_step=True, on_epoch=True, prog_bar=True, logger=True, sync_dist=True)
        
        return mse
    
class Noise2InverseLRModule(LRModule):
    """
    Self-supervised CT construction using the Noise2Inverse (N2I) or 
    Sparse2Inverse (S2I) methods.
    
    The papers:
    - Hendriksen, Allard Adriaan, Daniël Maria Pelt, and K. Joost Batenburg. "Noise2inverse: Self-supervised deep convolutional denoising for tomography." IEEE Transactions on Computational Imaging 6 (2020): 1320-1335.
    - Gruber, Nadja, et al. "Sparse2inverse: self-supervised inversion of sparse-view CT data." arXiv preprint arXiv:2402.16921 (2024).
    
    The original code can be found at:
    - https://github.com/ahendriksen/noise2inverse
    - https://github.com/Nadja1611/Sparse2Inverse-Self-supervised-inversion-of-sparse-view-CT-data
    """
    def __init__(self, op, sub_ops, recon_fun, norm_factor, n_features, n_depth, n_group_channels, method="N2I", num_splits=4):
        super().__init__(op, recon_fun, norm_factor, n_features, n_depth, n_group_channels)
        
        self.sub_ops = sub_ops
        self.method = method
        self.num_splits = num_splits

        self.save_hyperparameters(ignore=["op", "sub_ops", "recon_fun"])
    
    def calc_loss(self, batch):
        proj_in, op_indices = batch
        
        def recon_except(batch_i, op_i):
            subrecons = []
            for i in range(self.num_splits):
                if i == op_i:
                    continue
                subrecon = self.recon_fun(self.sub_ops[i], proj_in[batch_i,None,:,i,...])
                subrecons.append(subrecon)
            
            return self.forward(torch.mean(torch.stack(subrecons), dim=0))
        
        if self.method == "N2I":
            mses = []
            for batch_i, op_i in enumerate(op_indices):
                vol_out = recon_except(batch_i, op_i)
                vol_ref = self.recon_fun(self.sub_ops[op_i], proj_in[batch_i,None,:,op_i,...])
                mses.append(F.mse_loss(vol_ref, vol_out))
            mse = torch.mean(torch.stack(mses))
        elif self.method == "S2I":
            mses = []
            for batch_i, op_i in enumerate(op_indices):
                vol_out = recon_except(batch_i, op_i)
                proj_out = self.sub_ops[op_i](vol_out)
                mses.append(F.mse_loss(proj_in[batch_i,None,:,op_i,...], proj_out))
            mse = torch.mean(torch.stack(mses))
        
        return mse

    def training_step(self, batch):
        mse = self.calc_loss(batch)
        
        self.log('mse_t', mse, on_step=True, on_epoch=True, prog_bar=True, logger=True, sync_dist=True)
        
        return mse
        
    def validation_step(self, batch):
        mse = self.calc_loss(batch)
        
        self.log('mse_v', mse, on_step=True, on_epoch=True, prog_bar=True, logger=True, sync_dist=True)
        
        return mse
    
class Proj2ProjLRModule(LRModule):
    """
    Self-supervised CT construction using the Noise2Inverse (N2I) or 
    Sparse2Inverse (S2I) methods.
    
    The paper:
    - Unal, Mehmet Ozan, Metin Ertas, and Isa Yildirim. "Proj2Proj: self-supervised low-dose CT reconstruction." PeerJ Computer Science 10 (2024): e1849.
    
    The original code can be found at:
    - https://github.com/mozanunal/SparseCT
    """
    def __init__(self, op, recon_fun, norm_factor, n_features, n_depth, n_group_channels):
        super().__init__(op, recon_fun, norm_factor, n_features, n_depth, n_group_channels)
        
        self.conv_local_avg = torch.nn.Conv2d(in_channels=1, out_channels=1, kernel_size=(3, 3), bias=False, padding="same", padding_mode="reflect")
        self.conv_local_avg.requires_grad_(False)
        self.conv_local_avg.weight[...] = torch.tensor([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=torch.float32)
        
        self.save_hyperparameters(ignore=["op", "recon_fun", "conv_local_avg"])
    
    def calc_loss(self, batch):
        proj_in, pixel_indices = batch
        # Replace every 4-th pixel with its local average
        # The offsets for the columns (c) and rows (r) vary based on the
        # [0, 15] index provided in pixel_indices
        # no_grad is used just to be sure that torch doesn't start optimizing
        # conv_local_avg
        with torch.no_grad():
            proj_in_copy = torch.clone(proj_in)
            proj_in_local_avg = self.conv_local_avg(proj_in)
            for i in range(proj_in.size()[0]):
                c = pixel_indices[i] // 4
                r = pixel_indices[i] % 4
                
                proj_in[i, 0, c::4, r::4] = proj_in_local_avg[i, 0, c::4, r::4]
        
        vol = self.reconstruct(proj_in)
        proj_out = self.op(vol)
        
        # Only calculate the loss over the replaced pixels
        mse = 0
        for i in range(proj_in.size()[0]):
            c = pixel_indices[i] // 4
            r = pixel_indices[i] % 4
            mse += F.mse_loss(proj_out[i, 0, c::4, r::4],
                              proj_in_copy[i, 0, c::4, r::4])
        mse /= proj_in.size()[0]
        
        return mse

    def training_step(self, batch):
        mse = self.calc_loss(batch)
        
        self.log('mse_t', mse, on_step=True, on_epoch=True, prog_bar=True, logger=True, sync_dist=True)
        
        return mse
        
    def validation_step(self, batch):
        mse = self.calc_loss(batch)
        
        self.log('mse_v', mse, on_step=True, on_epoch=True, prog_bar=True, logger=True, sync_dist=True)
        
        return mse
    
class Equivariance2InverseLRModule(LRModule):
    """
    Self-supervised CT construction using our Equivariance2Inverse (E2I) method.
    
    This is the original implementation of E2I.
    """
    def __init__(self, op, recon_fun, norm_factor, n_features, n_depth, n_group_channels, eq_weight, noise_std, noise_prf, num_remove_angles):
        """
        Parameters
        ----------
        op : 
            Projection operator.
        recon_fun : 
            FBP or FDK reconstruction function.
        norm_factor : float
            Factor to normalize the NN input data.
        n_features : int
            Number of features of first layers of the trained U-net.
        n_depth : int
            Depth of the trained U-net.
        n_group_channels : int
            Depth of the trained U-net.
        eq_weight : float
            Weight of the equivariance term (lambda in the paper).
        noise_std : float
            Standard deviation of the noise (before blurring).
        noise_prf : 
            Blur point response function.
        num_remove_angles : int
            Number of projection images/angles that are removed.

        Returns
        -------
        None.

        """
        super().__init__(op, recon_fun, norm_factor, n_features, n_depth, n_group_channels)
        
        self.eq_weight = eq_weight
        self.noise_std = noise_std
        self.noise_prf = noise_prf
        self.num_remove_angles = num_remove_angles
        
        if noise_prf is not None:
            self.conv_noise = torch.nn.Conv2d(in_channels=1, out_channels=1, kernel_size=noise_prf.size(), bias=False, padding="same", padding_mode="reflect")
            self.conv_noise.requires_grad_(False)
            self.conv_noise.weight[...] = noise_prf[...]

        self.save_hyperparameters(ignore=["op", "recon_fun"])


    def calc_equivariance(self, vol, rot_angles):
        """
        Calculates the equivariance loss term.
        This function calculates Equation 9 in the paper.

        Parameters
        ----------
        vol : 
            The images that were reconstructed in the data-consistency term.
        rot_angles : 
            Randomly sampled rotation angle for each projection image in the
            batch.

        Returns
        -------
        TYPE
            Equivariance loss term.

        """
        mses_rot = []
        for i in range(vol.size()[0]):
            # Rotate the original reconstructed image
            vol_rot = torchvision.transforms.functional.rotate(
            vol[i:i+1, ...],
            rot_angles[i].cpu().item(),
            interpolation = torchvision.transforms.InterpolationMode.BILINEAR)
            
            # Generate new projection data from the rotated image
            proj_rot = self.op(vol_rot)
            
            # Generate new noise
            with torch.no_grad():
                noise_new = torch.randn_like(proj_rot) * self.noise_std
                # Blur the noise if a PRF was provided
                if self.noise_prf is not None:
                    noise_new = self.conv_noise(noise_new)
                
            # Reconstruct a new image from the newly generate projection data
            vol2 = self.reconstruct(proj_rot+noise_new)
                    
            # Calculate the MSE between the rotated original reconstructed
            # image and the image that was reconstructed from the new 
            # projection data generated in this function
            mses_rot.append(F.mse_loss(vol_rot, vol2))
        return (sum(mses_rot)/len(mses_rot))*self.eq_weight
    
    def calc_data_consistency(self, proj_in, removed_angles):
        """
        Calculates the data consistency term (called cross validation term in
                                              the paper)
        This function calculates Equation 8 in the paper.
        
        Parameters
        ----------
        proj_in :
            One batch of projection images
        removed_angles : 
            Randomly sampled projection angles that should be removed for each
            projection image in the batch.

        Returns
        -------
        mse_proj : 
            Data consistency loss term.
        vol : 
            Reconstructed volume.

        """
        
        proj_in_copy = torch.clone(proj_in)
        # Set one or more (randomly sampled) projection images/angles to zero 
        # for each slice
        for i, angles in enumerate(removed_angles):
            proj_in_copy[i,:,angles,:] = 0
            
        num_angles = proj_in_copy.size()[2]
        
        # Weigh the projection data to correct for the removed projection
        # image(s)
        removed_angles_weight = num_angles/(num_angles-self.num_remove_angles)
        proj_in_copy = proj_in_copy*removed_angles_weight
        
        # Reconstruct an image and post-process it with the neural network
        vol = self.recon_fun(self.op, proj_in_copy)
        vol = self.forward(vol)

        # Project the reconstructed image back to projection domain
        proj_out = self.op(vol)
                
        # Calculate the loss only on the removed projection images/angles
        mses_proj = []
        for i, angles in enumerate(removed_angles):
            mses_proj.append(F.mse_loss(proj_in[i,:,angles,:], proj_out[i,:,angles,:]))
        mse_proj = sum(mses_proj)/len(mses_proj)
        
        return mse_proj, vol
    
    def calc_loss(self, batch):
        """
        The loss consists of two terms:
        - A data consitency term (called cross-validation term in the paper)
        - An equivariance term
        
        It expects batches generated with the Equivariance2InverseDataset class
        from data_loaders.py.

        Parameters
        ----------
        batch : 
            Input data for calculating the loss on one batch of sinograms.

        Returns
        -------
        mse_dc : 
            Data consistency loss term.
        mse_eq : 
            Equivariance loss term.
        """
        proj_in, removed_angles, rot_angles = batch
        mse_dc, vol = self.calc_data_consistency(proj_in, removed_angles)
        if self.eq_weight != 0:
            mse_eq = self.calc_equivariance(vol, rot_angles)
        else:
            mse_eq = 0
        
        return mse_dc, mse_eq
        
    def training_step(self, batch):
        """
        This function called every training step

        Parameters
        ----------
        batch : 
            Input data for calculating the loss on one batch of sinograms.

        Returns
        -------
        loss : 
            Calculated loss for this training step.
        """
        mse_dc, mse_eq = self.calc_loss(batch)
        loss = mse_dc + mse_eq
        
        self.log('mse_t_dc', mse_dc, on_step=True, on_epoch=True, prog_bar=True, logger=True, sync_dist=True)
        self.log('mse_t_eq', mse_eq, on_step=True, on_epoch=True, prog_bar=True, logger=True, sync_dist=True)
        self.log('mse_t', loss, on_step=True, on_epoch=True, prog_bar=True, logger=True, sync_dist=True)
        
        return loss
        
    
    def validation_step(self, batch):
        """
        This function called every validation step

        Parameters
        ----------
        batch : 
            Input data for calculating the loss on one batch of sinograms.

        Returns
        -------
        loss : 
            Calculated loss for this validation step.
        """
        mse_dc, mse_eq = self.calc_loss(batch)
        loss = mse_dc + mse_eq
        
        self.log('mse_v_dc', mse_dc, on_step=False, on_epoch=True, prog_bar=True, logger=True, sync_dist=True)
        self.log('mse_v_eq', mse_eq, on_step=False, on_epoch=True, prog_bar=True, logger=True, sync_dist=True)
        self.log('mse_v', loss, on_step=True, on_epoch=True, prog_bar=True, logger=True, sync_dist=True)
        
        return loss
    
class RobustEquivariantImagingLRModule(LRModule):
    """
    Self-supervised CT construction using the Robust Equivariant Imaging (REI) method.
    
    The paper:
    - Chen, Dongdong, Julián Tachella, and Mike E. Davies. "Robust equivariant imaging: a fully unsupervised framework for learning to image from noisy and partial measurements." Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition. 2022.
    
    The original code can be found at:
    - https://github.com/edongdongchen/REI
    """
    
    def __init__(self, op, recon_fun, norm_factor, n_features, n_depth, n_group_channels, eq_weight, noise_std, tau, gain):
        super().__init__(op, recon_fun, norm_factor, n_features, n_depth, n_group_channels)
        
        self.eq_weight = eq_weight
        self.noise_std = noise_std
        self.tau = tau
        self.gain = gain
        self.img_i = 0

        self.save_hyperparameters(ignore=["op", "recon_fun"])

    
    def reconstruct_from_raw(self, proj_in, flat_field, dark_field):
        proj_processed = log_transform(correct_flatfield(proj_in, flat_field, dark_field))
        return self.reconstruct(proj_processed)
    
    def project_to_raw(self, vol, flat_field, dark_field, add_noise=False):
        proj_raw = inv_correct_flatfield(inv_log_transform(self.op(vol)), flat_field, dark_field)
        if add_noise:
            proj_noisy = torch.poisson(torch.clamp(proj_raw, min=0)/self.gain).to(dtype=torch.float32)*self.gain
            if self.noise_std > 0:
                proj_noisy = torch.normal(proj_noisy, self.noise_std)
            return proj_noisy
        else:
            return proj_raw
        
    def calc_equivariance(self, vol, rot_angles, flat_field, dark_field):
        mses_rot = []
        for i in range(vol.size()[0]):
            flat_i = flat_field[i:i+1,...]
            dark_i = dark_field[i:i+1,...]
            vol_rot = torchvision.transforms.functional.rotate(
                vol[i:i+1, ...],
                rot_angles[i].cpu().item(),
                interpolation = torchvision.transforms.InterpolationMode.BILINEAR)
            
            proj_rot = self.project_to_raw(vol_rot, flat_i, dark_i, add_noise=True)
                
            vol2 = self.reconstruct_from_raw(proj_rot, flat_i, dark_i)
                    
            mses_rot.append(F.mse_loss(vol_rot, vol2))
        return (sum(mses_rot)/len(mses_rot))*self.eq_weight
    
    def calc_data_consistency(self, proj_in, flat_field, dark_field):
        """
        Calculates the SURE loss.
        
        This code is strongly based on the original implementation of REI:
        https://github.com/edongdongchen/REI/blob/main/rei/closure/rei_end2end_ct.py
        Indended changes from the original implementation:
        - Flatfielding is incorporated into the operator (The mixed Poisson-Gaussian noise is assumed on the unprocessed (raw) measurements)
        """
        gamma = self.gain
        sigma2 = self.noise_std**2
        
        b1 = torch.randn_like(proj_in)
        b2 = torch.rand_like(proj_in) > 0.5
        b2 = (2 * b2.int() - 1).to(dtype=torch.float32)  # binary [-1, 1]
        
        vol1 = self.reconstruct_from_raw(proj_in, flat_field, dark_field)
        vol2 = self.reconstruct_from_raw(proj_in + self.tau * b1, flat_field, dark_field)
        proj1 = self.project_to_raw(vol1, flat_field, dark_field)
        proj2 = self.project_to_raw(vol2, flat_field, dark_field)
        
        if self.noise_std != 0:
            vol2p = self.reconstruct_from_raw(proj_in + self.tau * b2, flat_field, dark_field)
            vol2n = self.reconstruct_from_raw(proj_in - self.tau * b2, flat_field, dark_field)
            proj2p = self.project_to_raw(vol2p, flat_field, dark_field)
            proj2n = self.project_to_raw(vol2n, flat_field, dark_field)

        m = torch.numel(proj_in)

        loss_A = torch.sum((proj1 - proj_in).pow(2)) / (m) - sigma2
        loss_div1 = 2 / (self.tau * m) * ((b1 * (gamma * proj_in + sigma2)) * (proj2 - proj1)).sum()
        if self.noise_std != 0:
            loss_div2 = 2 * sigma2 * gamma / (self.tau ** 2 * m) * (b2 * (proj2p + proj2n - 2 * proj1)).sum()
        else:
            loss_div2 = 0

        loss_sure = loss_A + loss_div1 + loss_div2
        
        return loss_sure, vol1
    
    def calc_loss(self, batch):
        proj_in, flat_field, dark_field, rot_angles = batch
        mse_dc, vol = self.calc_data_consistency(proj_in, flat_field, dark_field)
        if self.eq_weight != 0:
            mse_eq = self.calc_equivariance(vol, rot_angles, flat_field, dark_field)
        else:
            mse_eq = 0
        
        return mse_dc, mse_eq
        
    def training_step(self, batch):       
        mse_dc, mse_eq = self.calc_loss(batch)
        loss = mse_dc + mse_eq
        
        self.log('mse_t_dc', mse_dc, on_step=True, on_epoch=True, prog_bar=True, logger=True, sync_dist=True)
        self.log('mse_t_eq', mse_eq, on_step=True, on_epoch=True, prog_bar=True, logger=True, sync_dist=True)
        self.log('mse_t', loss, on_step=True, on_epoch=True, prog_bar=True, logger=True, sync_dist=True)
        
        return loss
        
    
    def validation_step(self, batch):
        mse_dc, mse_eq = self.calc_loss(batch)
        loss = mse_dc + mse_eq
        
        self.log('mse_v_dc', mse_dc, on_step=False, on_epoch=True, prog_bar=True, logger=True, sync_dist=True)
        self.log('mse_v_eq', mse_eq, on_step=False, on_epoch=True, prog_bar=True, logger=True, sync_dist=True)
        self.log('mse_v', loss, on_step=True, on_epoch=True, prog_bar=True, logger=True, sync_dist=True)
        
        return loss
    
class Noisier2InverseLRModule(LRModule):
    """
    Self-supervised CT construction using the Noiser2Inverse (NN2I) method.
    
    The paper:
    - Gruber, Nadja, et al. "Noisier2Inverse: Self-Supervised Learning for Image Reconstruction with Correlated Noise." arXiv preprint arXiv:2503.19468 (2025).
    
    The original code can be found at:
    - https://github.com/Nadja1611/Noisier2Inverse-Joint-Denoising-and-Reconstruction-of-correlated-noise
    """
    def __init__(self, op, recon_fun, norm_factor, n_features, n_depth, n_group_channels, noise_std, noise_prf=None):
        super().__init__(op, recon_fun, norm_factor, n_features, n_depth, n_group_channels)
        
        self.noise_std = noise_std
        self.noise_prf = noise_prf
        if noise_prf is not None:
            self.conv_noise = torch.nn.Conv2d(in_channels=1, out_channels=1, kernel_size=noise_prf.size(), bias=False, padding="same", padding_mode="reflect")
            self.conv_noise.requires_grad_(False)
            self.conv_noise.weight[...] = noise_prf[...]

        self.save_hyperparameters(ignore=["op", "recon_fun"])
    
    def calc_loss(self, proj_in):
        with torch.no_grad():
            noise_new = torch.randn_like(proj_in) * self.noise_std
            if self.noise_prf is not None:
                noise_new = self.conv_noise(noise_new)
        
        vol = self.reconstruct(proj_in+noise_new)
        proj_out = self.op(vol)
        
        proj_ref = proj_in - noise_new
                
        mse = F.mse_loss(proj_out, proj_ref)
        
        return mse

    def training_step(self, batch):
        mse = self.calc_loss(batch)
        
        self.log('mse_t', mse, on_step=True, on_epoch=True, prog_bar=True, logger=True, sync_dist=True)
        
        return mse
        
    def validation_step(self, batch):
        mse = self.calc_loss(batch)
        
        self.log('mse_v', mse, on_step=True, on_epoch=True, prog_bar=True, logger=True, sync_dist=True)
        
        return mse
