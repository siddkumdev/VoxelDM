import os
import json
import numpy as np
from scipy.ndimage import convolve
from litemapy import Schematic, Region, BlockState

def run_hacker_cleanup(grid, idx_to_block):
    """Sweeps the 3D grid and applies hardcoded Minecraft physics rules."""
    print("\n🧹 Deploying 10-Rule Hacker Cleanup...")
    block_to_idx = {v.split('[')[0].replace('minecraft:', ''): k for k, v in idx_to_block.items()}
    AIR = 18
    DIRT = block_to_idx.get('dirt', AIR)
    GRASS_BLOCK = block_to_idx.get('grass_block', AIR)
    STONE = block_to_idx.get('stone', AIR)
    WATER = block_to_idx.get('water', AIR)

    GRAVITY_BLOCKS = [block_to_idx.get(b, -1) for b in ['sand', 'gravel', 'anvil']]
    PLANT_BLOCKS = [block_to_idx.get(b, -1) for b in ['tall_grass', 'poppy', 'dandelion', 'oak_sapling', 'wheat', 'carrots']]
    LEAF_BLOCKS = [k for name, k in block_to_idx.items() if 'leaves' in name]
    WOOD_BLOCKS = [k for name, k in block_to_idx.items() if 'log' in name or 'wood' in name]
    GLASS_BLOCKS = [k for name, k in block_to_idx.items() if 'glass' in name]

    padded = np.pad(grid, pad_width=1, mode='constant', constant_values=AIR)
    new_grid = padded.copy()

    kernel_6 = np.array([[[0, 0, 0], [0, 1, 0], [0, 0, 0]],
                         [[0, 1, 0], [1, 0, 1], [0, 1, 0]],
                         [[0, 0, 0], [0, 1, 0], [0, 0, 0]]])

    is_solid = (padded != AIR)
    is_air = (padded == AIR)
    solid_neighbors = convolve(is_solid.astype(int), kernel_6, mode='constant', cval=0)

    new_grid[is_solid & (solid_neighbors == 0)] = AIR
    new_grid[is_air & (solid_neighbors == 6)] = STONE
    new_grid[is_solid & (solid_neighbors == 1)] = AIR

    for x in range(1, padded.shape[0] - 1):
        for y in range(1, padded.shape[1] - 1):
            for z in range(1, padded.shape[2] - 1):
                block = new_grid[x, y, z]
                block_below = new_grid[x, y-1, z]
                block_above = new_grid[x, y+1, z]

                if block == AIR: continue

                if block in GRAVITY_BLOCKS and block_below == AIR:
                    new_grid[x, y, z] = AIR
                elif block == WATER:
                    if AIR in [new_grid[x+1,y,z], new_grid[x-1,y,z], new_grid[x,y,z+1], new_grid[x,y,z-1]]:
                        new_grid[x, y, z] = AIR
                elif block in PLANT_BLOCKS and block_below == AIR:
                    new_grid[x, y, z] = AIR
                elif block == GRASS_BLOCK and block_above != AIR and block_above not in PLANT_BLOCKS:
                    new_grid[x, y, z] = DIRT
                elif block == DIRT and block_above == AIR:
                    new_grid[x, y, z] = GRASS_BLOCK
                elif block in LEAF_BLOCKS:
                    neighborhood = new_grid[x-1:x+2, y-1:y+2, z-1:z+2]
                    if not any(w in neighborhood for w in WOOD_BLOCKS):
                        new_grid[x, y, z] = AIR
                elif block in GLASS_BLOCKS and solid_neighbors[x, y, z] == 6:
                    new_grid[x, y, z] = STONE

    final_cleaned_grid = new_grid[1:-1, 1:-1, 1:-1]
    print(f"  ✅ Cleanup Complete! Altered/Deleted {np.sum(grid != final_cleaned_grid)} noisy blocks.")
    return final_cleaned_grid

def load_reverse_mapping(json_path):
    with open(json_path, 'r') as f: tok2block = json.load(f)
    return {int(k): str(v) for k, v in tok2block.items()}, len(tok2block)

def array_to_litematic(voxel_grid, output_path, idx_to_block):
    width, height, length = voxel_grid.shape
    reg = Region(0, 0, 0, width, height, length)
    schem = Schematic(name="Diffused_Build", author="Latent_AI", regions={"main": reg})

    for x in range(width):
        for y in range(height):
            for z in range(length):
                block_id = int(voxel_grid[x, y, z])
                if block_id == 18: continue

                raw_block_string = idx_to_block.get(block_id, "minecraft:air")
                base_id = raw_block_string
                properties = {}

                if "[" in raw_block_string and raw_block_string.endswith("]"):
                    base_id, prop_str = raw_block_string[:-1].split("[", 1)
                    for pair in prop_str.split(","):
                        if "=" in pair:
                            key, val = pair.split("=", 1)
                            properties[key] = val

                if ":" not in base_id: base_id = f"minecraft:{base_id}"
                reg.setblock(x, y, z, BlockState(base_id, **properties))

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    schem.save(output_path)
    print(f"  ✅ Saved: {output_path}")
