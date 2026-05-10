import os
import glob
import json
import h5py
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F

class MinecraftBuildDataset(Dataset):
    def __init__(self, data_dir, tok2block_path, target_size=(64, 64, 64)):
        """
        Args:
            data_dir (str): Folder containing all the .h5 files.
            tok2block_path (str): Path to the tok2block.json file.
            target_size (tuple): The uniform (X, Y, Z) size to pad/crop all builds to.
        """
        self.file_paths = glob.glob(os.path.join(data_dir, "*.h5"))
        self.target_size = target_size
        
        # Load vocabulary to dynamically find the ID for empty air
        with open(tok2block_path, 'r') as f:
            self.tok2block = json.load(f)
            
        self.block2tok = {v: int(k) for k, v in self.tok2block.items()}
        self.air_id = self.block2tok.get("minecraft:air", 0)
        
        print(f"Dataset initialized with {len(self.file_paths)} builds.")
        print(f"Padding empty space with air_id: {self.air_id}")

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        path = self.file_paths[idx]
        
        # 1. Load the raw numpy array
        with h5py.File(path, 'r') as hf:
            key = list(hf.keys())[0]
            # PyTorch embedding layers require 64-bit integers (LongTensors)
            voxel_array = np.array(hf[key], dtype=np.int64) 
            
        tensor = torch.from_numpy(voxel_array)
        
        # 2. Standardization: Get current dimensions and target dimensions
        x, y, z = tensor.shape
        tx, ty, tz = self.target_size
        
        # 3. Crop the build if it is larger than our target bounding box
        if x > tx or y > ty or z > tz:
            start_x = max(0, (x - tx) // 2)
            start_y = max(0, (y - ty) // 2)
            start_z = max(0, (z - tz) // 2)
            tensor = tensor[start_x:start_x+tx, start_y:start_y+ty, start_z:start_z+tz]

        # 4. Pad the build with AIR if it is smaller than our target bounding box
        # PyTorch F.pad expects padding from the last dimension backwards: (pad_front, pad_back, pad_top, pad_bottom, pad_left, pad_right)
        pad_x = max(0, tx - tensor.shape[0])
        pad_y = max(0, ty - tensor.shape[1])
        pad_z = max(0, tz - tensor.shape[2])
        
        padding = (0, pad_z, 0, pad_y, 0, pad_x) 
        tensor = F.pad(tensor, padding, value=self.air_id)
        
        return tensor

# --- Test the DataLoader ---
if __name__ == "__main__":
    # Update these paths to where you saved the Kaggle data
    DATA_DIR = "./Data/processed_builds/processed_builds" 
    DICT_PATH = "./Data/tok2block.json"
    
    # Initialize the dataset
    dataset = MinecraftBuildDataset(DATA_DIR, DICT_PATH, target_size=(256, 256, 256))
    
    # Create the DataLoader (This handles batching, shuffling, and multi-threading)
    dataloader = DataLoader(dataset, batch_size=4, shuffle=True, num_workers=0)
    
    # Fetch one batch to prove it works
    for batch in dataloader:
        print("\nSUCCESS! Extracted a batch.")
        print(f"Batch Tensor Shape: {batch.shape}") 
        print(f"Data Type: {batch.dtype}")
        print(f"Memory size of this batch: {batch.element_size() * batch.nelement() / 1024 / 1024:.2f} MB")
        break # We just want to test one batch