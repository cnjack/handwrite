# Changelog

## [Unreleased] - 2025-12-12

### Added - Advanced Loss Functions
- **Multi-Component Combined Loss**:
  - Implemented `CombinedLoss` class combining four complementary loss components:
    - **Charbonnier Loss**: Base reconstruction loss, robust to outliers
    - **Perceptual Loss**: VGG16-based feature matching (relu1_2, relu2_2, relu3_3 layers)
    - **SSIM Loss**: Structural similarity preservation
    - **Edge Loss**: Sobel-based edge preservation for sharp details
  - **Purpose**: Achieve better visual quality by optimizing multiple aspects simultaneously
- **Loss Function Selection**:
  - Added `--loss` argument supporting 4 types: `charbonnier`, `mse`, `l1`, `combined`
  - Added `--loss-preset` with 3 configurations: `conservative`, `balanced`, `aggressive`
  - Preset weights automatically adjust the balance between loss components
  - Real-time loss component logging to TensorBoard for detailed monitoring
  - **Purpose**: Easy experimentation with different loss strategies without code modification

### Changed
- **Default Training Configuration**:
  - Changed default loss from `CharbonnierLoss` to `CombinedLoss` with balanced preset
  - Updated default image size from 576 to 1024 pixels
  - Updated default epochs from 50 to 200
- **TensorBoard Logging**:
  - Enhanced logging to track individual loss components (`train_char`, `train_perc`, `train_ssim`, `train_edge`)
  - Better visualization of training dynamics

## [Previous] - 2025-12-12

### Added
- **Multi-GPU Training Support**:
  - Integrated `nn.DataParallel` in `train.py` for automatic multi-GPU parallelization.
  - Automatically detects and utilizes all available GPUs to distribute training workload.
  - Backward compatible with single-GPU and CPU environments.
  - Proper model saving logic to handle DataParallel wrapper (saves underlying model state).
  - **Purpose**: Address memory constraints on single GPUs, enable training with larger batch sizes and models.

### Changed
- **Makefile Enhancements**:
  - Modified backup strategy: Now creates `snapshot/YYYY-MM-DD-HHMMSS` directory structure.
  - Both `checkpoints/` and `runs/` are now backed up together in timestamped snapshots.
  - Added support for passing command-line arguments to `train.py` via `ARGS` variable.
  - Usage: `make train ARGS="--epochs 100 --batch-size 8"`.
  - **Purpose**: Better organization of training artifacts and flexible parameter configuration.

## [Previous] - 2025-12-11

### Added
- **Comprehensive Data Augmentation in `dataset.py`**:
  - Added `augment_level` parameter supporting three levels: 'light', 'medium', 'heavy' for flexible augmentation intensity.
  - **Synchronized geometric transforms** (applied to both input and label):
    - Random cropping (70%-95% of original area)
    - Affine transformations (rotation, translation, scaling, shearing)
    - Perspective transformations (simulating different camera angles)
    - Improved rotation with white fill for documents
  - **Input-only transforms** (simulate real-world degradation):
    - Brightness, contrast, and saturation adjustments
    - Gaussian noise injection
    - Gaussian blur
    - JPEG compression artifacts
  - Enhanced robustness through multi-level augmentation to prevent overfitting on limited dataset (~1080 training images)
- **Attention Mechanism**:
  - Integrated **CBAM (Convolutional Block Attention Module)** into `model.py`.
  - Added `ChannelAttention` and `SpatialAttention` sub-modules.
  - Applied CBAM within the `DoubleConv` block to help the model focus on handwriting features and suppress background noise.
- **Workflow Automation**:
  - Created a `Makefile` for streamlined training operations.
  - `make train`: Automatically backs up existing checkpoints with timestamps, clears TensorBoard logs (`runs/`), and executes training via `uv`.

## [Previous] - 2025-12-10

### Core Improvements

#### Model Architecture
- **Upgraded to ResUNet**: Modified the `DoubleConv` module in `model.py` by introducing Residual Connections.
  - Current convolutional block structure: `Input + Conv-BN-ReLU-Conv-BN`.
  - Added 1x1 convolutions to handle channel dimension mismatches.
  - **Purpose**: Improve gradient propagation in deep networks, prevent gradient vanishing, and better preserve high-frequency image details.

#### Training Strategy
- **Optimized Loss Function**: Replaced `MSELoss` with `CharbonnierLoss` (smooth L1 loss) in `train.py`.
  - **Purpose**: L1-based losses are more robust to outliers than MSE, producing sharper edges with less blur.
- **Learning Rate Scheduling**: Introduced `ReduceLROnPlateau` scheduler.
  - Automatically halves learning rate when validation loss doesn't improve for 5 consecutive epochs.
  - **Purpose**: Help the model break through training plateaus and achieve further convergence.
- **Mixed Precision Training (AMP)**: Implemented `torch.amp.autocast` and `GradScaler`.
  - **Purpose**: Significantly reduce memory consumption and accelerate training.

### Fixes & Adjustments

#### Prediction Script (`predict.py`)
- **Fixed Image Artifacts**: Added `torch.clamp(output, 0, 1)` before `transforms.ToPILImage()`.
  - **Reason**: Model outputs may slightly exceed [0, 1] range, causing numerical overflow during image conversion (noise or color inversion).

#### Training Script (`train.py`)
- **Resolved Out-of-Memory (OOM)**: Adjusted default `batch_size` from 4 to 2 to accommodate increased parameters from ResBlock.
- **API Compatibility**:
  - Fixed `ReduceLROnPlateau` errors (removed unsupported `verbose` parameter).
  - Updated deprecated `torch.cuda.amp` calls to the new `torch.amp` standard.
