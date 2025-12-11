# Handwriting Removal Project

This project trains a U-Net model to remove handwritten text from images (e.g., exam papers).

## Project Structure

- `data/train`: Input images (with handwriting)
- `data/train_label`: Target images (clean, without handwriting)
- `data/test`: Test images to process
- `model.py`: U-Net architecture definition
- `dataset.py`: Data loading and augmentation
- `train.py`: Training script
- `predict.py`: Inference script

## Prerequisites

This project uses `uv` for dependency management.

1.  **Install uv** (if not installed):
    ```bash
    curl -LsSf https://astral.sh/uv/install.sh | sh
    ```

2.  **Create Virtual Environment and Install Dependencies**:
    ```bash
    uv sync
    ```
    Or manually:
    ```bash
    uv venv
    source .venv/bin/activate
    uv pip install -r pyproject.toml
    ```

## Training

To train the model, run:

```bash
uv run train.py --epochs 50 --batch_size 4
```

**Arguments:**
- `--train_img_dir`: Path to training images (default: `data/train`)
- `--train_label_dir`: Path to training labels (default: `data/train_label`)
- `--epochs`: Number of training epochs (default: 50)
- `--batch_size`: Batch size (default: 4)
- `--lr`: Learning rate (default: 1e-4)
- `--checkpoint_dir`: Directory to save models (default: `checkpoints`)

**Monitoring:**
You can monitor training progress using TensorBoard:

```bash
uv run tensorboard --logdir runs
```

## Inference (Prediction)

To remove handwriting from new images:

```bash
uv run predict.py --input_dir data/test --output_dir results --model_path checkpoints/best_model.pth
```

**Arguments:**
- `--input_dir`: Directory containing images to process
- `--output_dir`: Directory to save processed images
- `--model_path`: Path to the trained model checkpoint

## Model Details

- **Architecture**: U-Net with Bilinear Upsampling
- **Input**: RGB Image (resized to 576x576 by default)
- **Output**: RGB Image (Cleaned)
- **Loss Function**: MSE Loss (Mean Squared Error)
