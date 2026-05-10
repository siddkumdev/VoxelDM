import os
import h5py
import torch
import numpy as np
import pandas as pd
from torch.utils.data import Dataset

class MinecraftSparseDataset(Dataset):
    def __init__(self, csv_file, h5_dir, target_size=48, air_id=18):
        self.annotations = pd.read_csv(csv_file)
        self.h5_dir = h5_dir
        self.target_size = target_size
        self.air_id = air_id
        
        self.valid_data = []
        
        print(f"Filtering dataset to fit {target_size}x{target_size}x{target_size} constraints...")
        for idx in range(len(self.annotations)):
            filename = self.annotations.iloc[idx, 0]
            text_prompt = self.annotations.iloc[idx, 1]
            h5_path = os.path.join(self.h5_dir, filename)
            
            try:
                # Only read the shape
                with h5py.File(h5_path, 'r') as hf:
                    key = list(hf.keys())[0]
                    x, y, z = hf[key].shape
                    
                # Strict Filtering
                if x <= target_size and y <= target_size and z <= target_size:
                    self.valid_data.append((filename, text_prompt))
            except Exception:
                pass
                
        print(f"Retained {len(self.valid_data)} valid builds out of {len(self.annotations)}.")

    def __len__(self):
        return len(self.valid_data)

    def __getitem__(self, index):
        filename, text_prompt = self.valid_data[index]
        h5_path = os.path.join(self.h5_dir, filename)
        
        with h5py.File(h5_path, 'r') as hf:
            key = list(hf.keys())[0]
            voxel_grid = hf[key][:] 
            
        x, y, z = voxel_grid.shape
            
        # 1. Find all coordinates that are NOT air.
        coords = np.argwhere(voxel_grid != self.air_id)
        
        # 2. Grab the actual Block IDs
        features = voxel_grid[coords[:, 0], coords[:, 1], coords[:, 2]]
        
        # 3. CENTER THE BUILD: Calculate offsets to push the house to the middle of the 48^3 box
        pad_x = (self.target_size - x) // 2
        pad_y = (self.target_size - y) // 2
        pad_z = (self.target_size - z) // 2
        
        # Shift all coordinates by the offset
        if len(coords) > 0:
            coords[:, 0] += pad_x
            coords[:, 1] += pad_y
            coords[:, 2] += pad_z
        
        # 4. Convert to Tensors
        coords_tensor = torch.tensor(coords, dtype=torch.int32)
        features_tensor = torch.tensor(features, dtype=torch.long)
        
        # Failsafe for 100% empty files
        if len(coords_tensor) == 0:
            coords_tensor = torch.tensor([[0, 0, 0]], dtype=torch.int32)
            features_tensor = torch.tensor([1], dtype=torch.long)
            
        return coords_tensor, features_tensor, text_prompt


# =====================================================================
# THE SPARSE COLLATE FUNCTION
# =====================================================================
def sparse_collate_fn(batch):
    coords_list = []
    features_list = []
    prompts_list = []
    
    for batch_idx, (coords, features, prompt) in enumerate(batch):
        batch_id_column = torch.full((coords.shape[0], 1), batch_idx, dtype=torch.int32)
        batched_coords = torch.cat([batch_id_column, coords], dim=1)
        
        coords_list.append(batched_coords)
        features_list.append(features)
        prompts_list.append(prompt)
        
    final_coords = torch.cat(coords_list, dim=0)
    final_features = torch.cat(features_list, dim=0)
    
    return final_coords, final_features, prompts_list