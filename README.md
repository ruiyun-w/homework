# Codebase Assistant Training Pipeline

This project implements an automated pipeline to generate instruction-tuning data from a software repository, and uses it to fine-tune a Large Language Model (Qwen 2.5) to become an expert assistant for that specific codebase.

## 🎯 Goal
Create a localized AI expert that can:
1.  **Answer Questions** about the codebase architecture, classes, and functions (Scene 1).
2.  **Propose Design Solutions** that strictly follow the project's existing patterns and style (Scene 2).

## 🚀 Workflow

The pipeline consists of four main stages:

1.  **Parse & Generate**: Clone repo, extract code/docstrings, and generate QA/Design pairs.
2.  **Format**: Convert raw data into HuggingFace Chat format.
3.  **Train**: Fine-tune Qwen2.5-0.5B using QLoRA.
4.  **Verify**: Run inference to validate the model's new capabilities.

## 🛠️ Installation

1.  **Clone this repository**
    ```bash
    git clone <your-repo-url>
    cd <repo-name>
    ```

2.  **Install Dependencies**
    ```bash
    pip install -r requirements_finetune.txt
    ```

    > **⚠️ Windows GPU Users:**
    > If you have an NVIDIA GPU, standard `pip install torch` might install the CPU version. Ensure you install the CUDA version:
    > ```powershell
    > pip uninstall torch torchvision torchaudio -y
    > pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
    > ```
    > Also, for `bitsandbytes` support on Windows, you may need a specific wheel if you encounter DLL errors (though modern versions are improving).

## 🖥️ Usage

### 1. Generate Training Data
Clones the target repo and produces `scene1_*.jsonl` and `scene2_*.jsonl` in `output/`.
```bash
python generate_data.py --repo_url https://github.com/x4nth055/emotion-recognition-using-speech.git
```

### 2. Prepare for Fine-tuning
Merges training data and converts it to the standard Chat format (`finetune_data.jsonl`).
```bash
python convert_to_chat_format.py
```

### 3. Fine-tune Model (QLoRA)
Starts the training process. Requires GPU.
*   **Model**: Qwen/Qwen2.5-0.5B-Instruct (Configurable in script)
*   **Output**: `qwen2.5-finetuned-repo-assistant/`
```bash
python train_lora.py
```

### 4. Verify & Inference
Loads the base model + LoRA adapter and runs test cases (randomly sampled from validation set).
Results are printed to console and saved to `verification_results.txt`.
```bash
python verify_lora.py
```

## 📂 Project Structure

*   `modules/`: Core logic packages.
    *   `repo_parser.py`: Handles Git operations and file reading.
    *   `info_extractor.py`: AST parsing to extract classes/functions.
    *   `data_generator.py`: Generates QA and Design JSONs.
*   `generate_data.py`: Main entry point for data generation.
*   `convert_to_chat_format.py`: Data formatting utility.
*   `train_lora.py`: Training script using `trl`, `peft`, and `transformers`.
*   `verify_lora.py`: Inference script for validation.
*   `output/`: Generated raw JSONL datasets (Ignored by Git).
*   `workspace/`: Temporary storage for cloned repos (Ignored by Git).
