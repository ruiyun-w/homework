import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from peft import LoraConfig
from trl import SFTTrainer, SFTConfig
import os

# Configuration
MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct" # Change to 1.5B or 7B if hardware permits
DATA_FILE = "finetune_data.jsonl"
OUTPUT_DIR = "qwen2.5-finetuned-repo-assistant"

def main():
    print(f"Loading model: {MODEL_NAME}")
    
    # 1. Quantization Config (for QLoRA)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
    )

    # 2. Load Model & Tokenizer
    try:
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True
        )
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
        tokenizer.pad_token = tokenizer.eos_token
    except Exception as e:
        print(f"Error loading model: {e}")
        print("Please ensure you have internet access and 'bitsandbytes' installed.")
        return

    # 3. Load Dataset
    print(f"Loading dataset from {DATA_FILE}")
    if not os.path.exists(DATA_FILE):
        print("Data file not found. Run convert_to_chat_format.py first.")
        return

    dataset = load_dataset("json", data_files=DATA_FILE, split="train")

    # 4. LoRA Config
    peft_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    )

    # 5. Training Arguments (SFTConfig)
    # Using SFTConfig for TRL >= 0.24.0 compatibility
    training_args = SFTConfig(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        save_strategy="steps",
        save_steps=50,
        logging_steps=10,
        num_train_epochs=3,
        max_steps=-1,
        fp16=True,
        report_to="none",
        packing=False, # Explicitly passed here for new version
        dataset_text_field=None, # Explicitly ignored
    )

    # Formatting function
    def formatting_prompts_func(example):
        msgs = example['messages']
        # Check if msgs is a list of lists (batched) or list of dicts (single)
        if isinstance(msgs, list) and len(msgs) > 0 and isinstance(msgs[0], list):
            # Batched processing
            output_texts = []
            for convo in msgs:
                text = tokenizer.apply_chat_template(convo, tokenize=False, add_generation_prompt=False)
                output_texts.append(text)
            return output_texts
        else:
            # Unbatched processing (single conversation)
            text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
            return [text] # Return list as SFTTrainer usually expects list format for text column

    # 6. Trainer
    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        peft_config=peft_config,
        formatting_func=formatting_prompts_func,
        processing_class=tokenizer, # tokenizer renamed to processing_class in new trl
        args=training_args,
    )

    # 7. Train
    print("Starting training...")
    trainer.train()

    # 8. Save
    print(f"Saving model to {OUTPUT_DIR}")
    trainer.save_model(OUTPUT_DIR)

if __name__ == "__main__":
    main()
