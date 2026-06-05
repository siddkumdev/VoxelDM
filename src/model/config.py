import os

# --- Paths ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "..", "..", "latent_dataset.pt")
OUTPUT_WEIGHT = os.path.join(BASE_DIR, "..", "..", "weights", "diffusion_best.pth")
VAE_WEIGHTS = os.path.join(BASE_DIR, "..", "..", "weights", "best_vae.pth")
DIFFUSION_WEIGHTS = os.path.join(BASE_DIR, "..", "..", "weights", "diffusion_best.pth")
JSON_MAPPING = os.path.join(BASE_DIR, "..", "..", "Data", "smart_tok2block.json")
OUTPUT_FOLDER = os.path.join(BASE_DIR, "..", "..", "generated_schematics")

# --- Diffusion Training Hyperparameters ---
DIFFUSION_EPOCHS = 20000
DIFFUSION_BATCH_SIZE = 256
DIFFUSION_LR = 1e-4

# --- VAE Training Hyperparameters ---
VAE_BATCH_SIZE = 4
VAE_EPOCHS = 300
VAE_LEARNING_RATE = 2e-4
KL_WEIGHT_MAX = 0.0025
KL_WARMUP_EPOCHS = 10
START_EPOCH = 0

# --- Diffusion Hyperparameters ---
TIMESTEPS = 1000
BETA_START = 1e-4
BETA_END = 0.02
SEQ_LEN = 32   # Cuts the 1024 latent into 32 tokens of size 32
DEPTH = 8      # Number of Transformer Blocks
HEADS = 8      # Number of Attention Heads
SCALING_FACTOR = 1.643004

# --- Generation Settings ---
PROMPTS = ["A tall ruined building built with oak, and stone",]
AIR_PENALTY = 6.0
GUIDANCE_SCALE = 5.5
RESCALE_PHI = 0.5
TARGET_STD = 0.8355
TARGET_MEAN = -0.0009

# Note: The following values should be updated based on the output of train_diffuser.py
# SCALING_FACTOR = 1.0 / raw_std
# MIN_BOUND = z_data.min().item()
# MAX_BOUND = z_data.max().item()

# --- Model Architectures ---
LATENT_DIM = 1024
MINILM_DIM = 384
STRUCT_DIM  = 16
TEXT_DIM    = MINILM_DIM + STRUCT_DIM  # 400: 384 MiniLM + 16 structural features
TIME_DIM = 256
HIDDEN_DIM = 1024
NUM_BLOCKS = 6

# VAE Configuration
NUM_CLASSES = None # Loaded dynamically
EMBED_DIM = 64
VAE_LATENT_DIM = 1024
SPATIAL_SHAPE = (48, 48, 48)

# --- Bounds ---
MAX_WIDTH = 48
MAX_HEIGHT = 48
MAX_LENGTH = 48
