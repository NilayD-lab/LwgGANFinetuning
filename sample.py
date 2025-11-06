import os
import json
import multiprocessing
from random import random
import math
from math import log2, floor
from functools import lru_cache, partial
from contextlib import contextmanager, ExitStack
from pathlib import Path
from shutil import rmtree

import torch
from torch.amp import autocast, GradScaler
from torch.optim import Adam
from torch import nn, einsum
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.autograd import grad as torch_grad
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP

from PIL import Image
import torchvision
from torchvision import transforms
from kornia.filters import filter2d

from lightweight_gan.diff_augment import DiffAugment
from lightweight_gan.version import __version__

from tqdm import tqdm
from einops import rearrange, reduce, repeat
from einops.layers.torch import Rearrange

from adabelief_pytorch import AdaBelief

from ImageDataset import *

from models import *

from torchvision.utils import save_image

DEVICE = 'cpu'
NUM_SAMPLES = 16

generator = Generator().to('cpu')
checkpoint = torch.load(r"C:\Users\akani\Downloads\model.pt", map_location=DEVICE)
generator.load_state_dict(checkpoint["generator"])
generator.eval()

with torch.no_grad():
    z = torch.randn(NUM_SAMPLES, 256, device=DEVICE)
    fake_images = generator(z)

save_path = os.path.join(r"C:\Users\akani\Downloads", "generated_samples.png")
save_image(fake_images, save_path, nrow=4, normalize=True, value_range=(-1, 1))