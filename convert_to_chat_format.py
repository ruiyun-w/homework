import json
import argparse
import os

def convert_to_chat(input_file, output_file, scene_type):
    """
    Converts raw JSONL data to Chat format:
    [
      {"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
    ]
    """
    with open(input_file, 'r', encoding='utf-8') as f_in, \
         open(output_file, 'w', encoding='utf-8') as f_out:
        
        for line in f_in:
            if not line.strip():
                continue
            entry = json.loads(line)
            
            messages = []
            if scene_type == "scene1":
                # User asks question, Assistant answers with optional source code context
                question = entry.get("question", "")
                answer = entry.get("answer", "")
                
                user_content = question
                assistant_content = answer
                
                # Optional: Attach source code to answer for context, or maybe system prompt
                if entry.get("source_code"):
                     assistant_content += f"\n\nReference Code:\n```python\n{entry['source_code']}\n```"

                messages = [
                    {"role": "user", "content": user_content},
                    {"role": "assistant", "content": assistant_content}
                ]
                
            elif scene_type == "scene2":
                # User gives requirement, Assistant gives design
                req = entry.get("requirement", "")
                design = entry.get("design", "")
                reasoning = entry.get("reasoning", "")
                
                user_content = f"Design a solution for the following requirement in the emotion-recognition project:\n{req}"
                assistant_content = f"## Design Proposal\n{design}\n\n## Reasoning\n{reasoning}"
                
                messages = [
                    {"role": "user", "content": user_content},
                    {"role": "assistant", "content": assistant_content}
                ]
            
            if messages:
                json_line = json.dumps({"messages": messages}, ensure_ascii=False)
                f_out.write(json_line + "\n")

def main():
    parser = argparse.ArgumentParser(description="Convert generated metadata to Chat format for SFT.")
    parser.add_argument("--data_dir", default="output", help="Directory containing generated scene data")
    parser.add_argument("--output_file", default="finetune_data.jsonl", help="Output merged chat data")
    args = parser.parse_args()

    files = [
        ("scene1_train.jsonl", "scene1"),
        # ("scene1_val.jsonl", "scene1"), # Exclude validation data
        ("scene2_train.jsonl", "scene2"),
        # ("scene2_val.jsonl", "scene2") # Exclude validation data
    ]

    print(f"Converting files from {args.data_dir} to {args.output_file}...")
    
    # We will merge all into one training file for simplicity, or keep splits if requested.
    # For this script let's produce a single merged dataset for 'train' and 'val' separated?
    # Or just one big pile for the user to split in training script. 
    # Let's write everything to one file for inspection.
    
    with open(args.output_file, 'w', encoding='utf-8') as outfile:
        # Just clear it first
        pass
    
    count = 0
    for filename, stype in files:
        filepath = os.path.join(args.data_dir, filename)
        if os.path.exists(filepath):
            temp_out = f"temp_{filename}"
            convert_to_chat(filepath, temp_out, stype)
            
            # Append to main output
            with open(temp_out, "r", encoding='utf-8') as f_in, open(args.output_file, "a", encoding='utf-8') as f_out:
                for line in f_in:
                    f_out.write(line)
                    count += 1
            
            os.remove(temp_out)
        else:
            print(f"Warning: {filename} not found.")

    print(f"Conversion complete. Total {count} samples written to {args.output_file}")

if __name__ == "__main__":
    main()
