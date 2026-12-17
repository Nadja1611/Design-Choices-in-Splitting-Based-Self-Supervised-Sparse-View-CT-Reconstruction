#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
import torch
import random
import tifffile
from scipy.fft import fft, ifft
from skimage.transform import downscale_local_mean

def deconvolve_img(im, prf, axis=-1):
    otf = fft(prf, im.shape[axis], axis=axis)
    fact = np.conj(otf) / (np.abs(otf) ** 2)
    
    out = np.real(ifft(fft(im, axis=axis) * fact, axis=axis))
    out = np.roll(out, shift=prf.shape[axis] // 2, axis=axis)
    return out.astype(np.float32)

class TiffFolderLoader():
    def __init__(self, data_path, photon_count=None, log_transform=False, filename_template = "output{:05d}.tif", deconvolve_prf = None):
        
        self.data_path = data_path
        self.filename_template = filename_template
        self.log_transform = log_transform
        self.photon_count = photon_count
        self.deconvolve_prf = deconvolve_prf
        
    def __getitem__(self, index):
        filename = self.filename_template.format(index)
        proj = tifffile.imread(str(self.data_path / filename)).astype(np.float32)
        if self.deconvolve_prf is not None:
            proj = deconvolve_img(proj, self.deconvolve_prf)
        if self.photon_count is not None:
            proj = proj / self.photon_count
        if self.log_transform:
            proj = -np.log(proj.clip(1/self.photon_count, None))
        return proj
    
class ProjectionLoader2Detect():
    def __init__(self, data_path, mode=2, log_transform=True, correct_flatfield=True, output_flatfield=False, deconvolve_prf = None, downsampling = 1):
        self.data_path = data_path
        self.mode = mode
        self.log_transform = log_transform
        self.correct_flatfield = correct_flatfield
        self.output_flatfield = output_flatfield
        self.deconvolve_prf = deconvolve_prf
        self.downsampling = downsampling
        
    def getSubfolder(self, index):    
        if index <= 1000:
            folder = self.data_path / "2DeteCT_slices1-1000"
        elif index <= 2000:
            folder = self.data_path / "2DeteCT_slices1001-2000"
        elif index <= 3000:
            folder = self.data_path / "2DeteCT_slices2001-3000"
        elif index <= 4000:
            folder = self.data_path / "2DeteCT_slices3001-4000"
        elif index <= 5000:
            folder = self.data_path / "2DeteCT_slices4001-5000"
            
        return folder
    
    def shift_img(self, img, num):
        # Pre-allocating an empty array is the fasted way to shift data. See:
        # https://stackoverflow.com/questions/30399534/shift-elements-in-a-numpy-array
        result = np.empty_like(img)
        result[:,:-num] = img[:,num:]
        result[:,-num:] = img[:,-1, None]
        
        return result
    
    def load_and_preprocess(self, index):
        # Get the current path for respective slice and mode within the dataset structure.
        slice_path = self.getSubfolder(index) / f"slice{index:05}" / f"mode{self.mode}"

        # load flat-field and dark-fields.
        # There are two flat-field images (taken before and after the acquisition of ten slices),
        # we simply average them.
        dark = tifffile.imread(slice_path / "dark.tif").astype(np.float64)
        flat1 = tifffile.imread(slice_path / "flat1.tif").astype(np.float64)
        flat2 = tifffile.imread(slice_path / "flat2.tif").astype(np.float64)
        flat = np.mean(np.array([ flat1, flat2 ]), axis=0 )

        # Read in the sinogram.
        sinogram = tifffile.imread(slice_path / "sinogram.tif").astype(np.float64)
        
        # Exclude last projection
        sinogram = sinogram[0:-1,:]
        
        # Shift the detector measurements to compensate for a calibration error
        if (index >=1 and index <= 2830) or (index >= 5521 and index <= 5870):
            detShift = 3
        else:
            detShift = 1
        sinogram = self.shift_img(sinogram, detShift)
        dark = self.shift_img(dark, detShift)
        flat = self.shift_img(flat, detShift)
        
        if self.downsampling != 1:
            factors = (1, self.downsampling)
            sinogram = downscale_local_mean(sinogram, factors)
            dark = downscale_local_mean(dark, factors)
            flat = downscale_local_mean(flat, factors)
            
        if self.deconvolve_prf is not None:
            sinogram = deconvolve_img(sinogram, self.deconvolve_prf, axis=1)
            dark = deconvolve_img(dark, self.deconvolve_prf, axis=1)
            flat = deconvolve_img(flat, self.deconvolve_prf, axis=1)

        # Subtract the dark field, divide by the flat field
        if self.correct_flatfield:
            sinogram -= dark
            sinogram /= (flat - dark)
        
        # Take the negative log to linearize the data according to the Beer-Lambert law.
        # Clip the data on the lower end to 1e-6 to avoid division by zero.
        if self.log_transform:
            sinogram = -np.log(sinogram.clip(1e-6, None))
        sinogram = sinogram.astype(np.float32)
        
        if self.output_flatfield:
            return sinogram, flat.astype(np.float32), dark.astype(np.float32)
        else:
            return sinogram
    
    def __getitem__(self, index):
        return self.load_and_preprocess(index)

class SupervisedProjDataset(torch.utils.data.Dataset):
    def __init__(self, proj_in_loader, proj_ref_loader, la_angles, selected_slices):
        self.proj_in_loader = proj_in_loader
        self.proj_ref_loader = proj_ref_loader
        self.la_angles = la_angles
        self.selected_slices = selected_slices
                
    def __len__(self):
        return len(self.selected_slices)
        
    def __getitem__(self, index):
        index = self.selected_slices[index]
        proj_in = torch.from_numpy(self.proj_in_loader[index])[self.la_angles]
        proj_ref = torch.from_numpy(self.proj_ref_loader[index])
        
        return proj_in[None, ...], proj_ref[None, ...]
    
class SupervisedVolDataset(torch.utils.data.Dataset):
    def __init__(self, proj_in_loader, vol_ref_loader, la_angles, selected_slices):
        self.proj_in_loader = proj_in_loader
        self.vol_ref_loader = vol_ref_loader
        self.la_angles = la_angles
        self.selected_slices = selected_slices
                
    def __len__(self):
        return len(self.selected_slices)
        
    def __getitem__(self, index):
        index = self.selected_slices[index]
        proj_in = torch.from_numpy(self.proj_in_loader[index])[self.la_angles]
        vol_ref = torch.from_numpy(self.vol_ref_loader[index])
        
        return proj_in[None, ...], vol_ref[None, ...]

class Noise2InverseDataset(torch.utils.data.Dataset):
    def __init__(self, proj_loader, la_angles, selected_slices, num_splits):
        self.proj_loader = proj_loader
        self.la_angles = la_angles
        self.selected_slices = selected_slices
        self.num_splits = num_splits
        self.len = len(self.selected_slices)
        
        self.angle_splits = []
        for i in range(num_splits):
            self.angle_splits.append(la_angles[i::num_splits])
                
    def __len__(self):
        return self.len*self.num_splits
        
    def __getitem__(self, index):
        proj_index = self.selected_slices[index%self.len]
        proj_in = torch.from_numpy(self.proj_loader[proj_index])
        projs_in = []
        for angles in self.angle_splits:
            projs_in.append(proj_in[angles])
        
        projs_in = torch.stack(projs_in)
        
        op_index = torch.tensor(index // self.len)
        
        return projs_in[None, ...], op_index

class Proj2ProjDataset(torch.utils.data.Dataset):
    def __init__(self, proj_loader, la_angles, selected_slices):
        self.proj_loader = proj_loader
        self.la_angles = la_angles
        self.selected_slices = selected_slices
        self.len = len(self.selected_slices)
                
    def __len__(self):
        return self.len*16
        
    def __getitem__(self, index):
        proj_index = self.selected_slices[index%self.len]
        proj_in = torch.from_numpy(self.proj_loader[proj_index][self.la_angles])
        
        op_index = torch.tensor(index // self.len)
        
        return proj_in[None, ...], op_index    

class Equivariance2InverseDataset(torch.utils.data.Dataset):
    def __init__(self, proj_loader, la_angles, selected_slices, num_remove_angles=1, num_record_items=None):
        """
        Equivariance2InverseDataset is a torch Dataset object to create batches
        for the Equivariance2Inverse method

        Parameters
        ----------
        proj_loader : 
            Projection loader object.
        la_angles : 
            Array of angle indices used (for limited angle (la) reconstruction)
        selected_slices : 
            Array of slices used (for separating the train, val, and test set).
        num_remove_angles : int, optional
            The number of angles that should be removed in the data consistency
            /cross-validation term. The default is 1.
        num_record_items : int, optional
            Number of random items to record. Used to have a consistent
            validation set. The default is None, which means no recording.

        Returns
        -------
        None.
        """
        self.proj_loader = proj_loader
        self.la_angles = la_angles
        self.selected_slices = selected_slices
        self.num_remove_angles = num_remove_angles
        self.num_record_items = num_record_items
        
        if num_record_items is not None:
            self.recorded_random_elements = []
            for _ in range(num_record_items):
                self.recorded_random_elements.append(self._generate_random_elements())
                
    def __len__(self):
        """
        Returns
        -------
        int
            Number of items in the dataset.

        """
        if self.num_record_items is not None:
            return self.num_record_items
        else:
            return len(self.selected_slices)
    
    def _generate_random_elements(self):
        """
        Generate the random elements for one slice. Here only a random rotation
        angle for the equivariance loss term is generated.

        Returns
        -------
        random_elements : 
            Tuple with the generated random elements.

        """
        random_elements = (
            torch.tensor(random.sample(range(len(self.la_angles)), self.num_remove_angles)),
            torch.tensor(random.uniform(0, 360))
            )
        return random_elements

    def __getitem__(self, index):
        """
        Return the training/validation data for one slice. Pytorch will bundle
        this into batches.

        Parameters
        ----------
        index : int
            The index of the slice to return.

        Returns
        -------
        TYPE
            Projection images of one slice.
        TYPE
            Random elements of one slice.

        """
        proj_index = self.selected_slices[index%len(self.selected_slices)]
        proj_in = self.proj_loader[proj_index]
        proj_in = proj_in[self.la_angles]
        
        if self.num_record_items is not None:
            random_elements = self.recorded_random_elements[index]
        else:
            random_elements = self._generate_random_elements()
            
        return proj_in[None, ...], *random_elements
    
    
class RobustEquivariantImagingDataset(torch.utils.data.Dataset):
    def __init__(self, proj_loader, la_angles, selected_slices, photon_count=None, num_record_items=None):
        self.proj_loader = proj_loader
        self.la_angles = la_angles
        self.selected_slices = selected_slices
        self.num_record_items = num_record_items
        self.photon_count = photon_count
        if photon_count is not None:
            self.flat_field = torch.tensor([[photon_count]]).to(dtype=torch.float32)
            self.dark_field = torch.tensor([[0]]).to(dtype=torch.float32)
        
        if num_record_items is not None:
            self.recorded_random_elements = []
            for _ in range(num_record_items):
                self.recorded_random_elements.append(self._generate_random_rot_angles())
                
    def __len__(self):
        if self.num_record_items is not None:
            return self.num_record_items
        else:
            return len(self.selected_slices)
    
    def _generate_random_rot_angles(self):
        return torch.tensor(random.uniform(0, 360))

    def __getitem__(self, index):
        proj_index = self.selected_slices[index%len(self.selected_slices)]
        if self.photon_count is None:
            proj_in, flat_field, dark_field = self.proj_loader[proj_index]
        else:
            proj_in = self.proj_loader[proj_index]
            flat_field, dark_field = self.flat_field, self.dark_field
        proj_in = proj_in[self.la_angles]
        
        if self.num_record_items is not None:
            random_elements = self.recorded_random_elements[index]
        else:
            random_elements = self._generate_random_rot_angles()
            
        return proj_in[None, ...], flat_field[None, ...], dark_field[None, ...], random_elements
    
class Noisier2NoiseDataset(torch.utils.data.Dataset):
    def __init__(self, proj_loader, la_angles, selected_slices):
        self.proj_loader = proj_loader
        self.la_angles = la_angles
        self.selected_slices = selected_slices
        self.len = len(self.selected_slices)
                
    def __len__(self):
        return self.len
        
    def __getitem__(self, index):
        proj_index = self.selected_slices[index]
        proj_in = torch.from_numpy(self.proj_loader[proj_index][self.la_angles])
        
        return proj_in[None, ...]
