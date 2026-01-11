import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
import sys

# Configuration
BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
ADAPTER_PATH = "qwen2.5-finetuned-repo-assistant"

def main():
    print(f"Loading base model: {BASE_MODEL}")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
    )

    try:
        base_model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True
        )
        tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    print(f"Loading LoRA adapter from: {ADAPTER_PATH}")
    model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)
    
    # Load Validation Data
    val_files = [
        ("output/scene1_val.jsonl", "Scene 1 (Q&A)"),
        ("output/scene2_val.jsonl", "Scene 2 (Design)")
    ]
    
    samples = []
    
    print("\n" + "="*50)
    print("Loading Validation Samples")
    print("="*50)

    import json
    import random
    import os

    for file_path, scene_name in val_files:
        if not os.path.exists(file_path):
            print(f"Skipping {scene_name}: File not found ({file_path})")
            continue
            
        with open(file_path, 'r', encoding='utf-8') as f:
            lines = [line for line in f if line.strip()]
            
        if not lines:
            print(f"Skipping {scene_name}: File is empty")
            continue

        # Select up to 2 random samples
        selected_lines = random.sample(lines, min(len(lines), 2))
        
        for line in selected_lines:
            data = json.loads(line)
            
            # Normalize to (User Prompt, Ground Truth)
            if "question" in data:
                prompt = data["question"]
                truth = data["answer"]
            elif "requirement" in data:
                prompt = data["requirement"]
                truth = data["design"]
            else:
                continue
                
            samples.append({
                "scene": scene_name,
                "prompt": prompt,
                "truth": truth
            })

    print(f"Loaded {len(samples)} samples for verification.")
    print("\n" + "="*50)
    print("Running Verification Inference")
    print("="*50)

    output_file = "verification_results.txt"
    print(f"Results will be saved to: {output_file}")

    with open(output_file, "w", encoding="utf-8") as f_out:
        f_out.write(f"Verification Results ({ADAPTER_PATH})\n")
        f_out.write("="*50 + "\n\n")

        for i, sample in enumerate(samples):
            print(f"\n[Test Case {i+1} - {sample['scene']}]")
            f_out.write(f"[Test Case {i+1} - {sample['scene']}]\n")
            
            print(f"User: {sample['prompt']}")
            f_out.write(f"User: {sample['prompt']}\n")
            
            messages = [
                {"role": "system", "content": "You are a helpful coding assistant expert in the emotion-recognition-using-speech repository."},
                {"role": "user", "content": sample['prompt']}
            ]
            
            text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            model_inputs = tokenizer([text], return_tensors="pt").to(model.device)

            generated_ids = model.generate(
                model_inputs.input_ids,
                max_new_tokens=256,
                do_sample=True,
                temperature=0.7
            )
            
            generated_ids = [
                output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
            ]
            
            response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
            
            # Console Output
            print(f"\n[Model Output]:\n{response.strip()}")
            truth_display = f"\n[Ground Truth (excerpt)]:\n{sample['truth'][:200]}..." if len(sample['truth']) > 200 else f"\n[Ground Truth]:\n{sample['truth']}"
            print(truth_display)
            print("-" * 50)
            
            # File Output
            f_out.write(f"\n[Model Output]:\n{response.strip()}\n")
            f_out.write(f"\n[Ground Truth]:\n{sample['truth']}\n")
            f_out.write("-" * 50 + "\n\n")

if __name__ == "__main__":
    main()
