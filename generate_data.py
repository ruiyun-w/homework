import argparse
import os
import shutil
from modules.repo_parser import RepoParser
from modules.info_extractor import InfoExtractor
from modules.data_generator import DataGenerator

def main():
    parser = argparse.ArgumentParser(description="Generate training data from a GitHub repository.")
    parser.add_argument("--repo_url", required=True, help="URL of the git repository")
    parser.add_argument("--output_dir", default="output", help="Directory to save generated data")
    args = parser.parse_args()

    # Setup directories
    workspace_dir = "workspace"
    if not os.path.exists(workspace_dir):
        os.makedirs(workspace_dir)
    
    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)

    # 1. Clone & Parse Repo
    print("Step 1: Cloning and parsing repository...")
    repo_parser = RepoParser(args.repo_url, workspace_dir)
    repo_parser.clone_repo()
    structure = repo_parser.get_file_structure()

    # 2. Extract Info
    print("Step 2: Extracting information from code...")
    extractor = InfoExtractor()
    extracted_data = [] # List of tuples (file_path, info)

    for rel_path, files in structure.items():
        for filename in files:
            file_path = os.path.join(rel_path, filename).replace("\\", "/") # Normalize path
            if filename.endswith(".py"):
                content = repo_parser.read_file(file_path)
                if content:
                    info = extractor.extract_python_info(content, file_path)
                    extracted_data.append((file_path, content, info))

    # 3. Generate Data
    print("Step 3: Generating training data...")
    generator = DataGenerator(args.output_dir)
    
    scene1_data = []
    for file_path, content, info in extracted_data:
        if "error" not in info:
            scene1_data.extend(generator.generate_scene1(file_path, content, info))
            
    scene2_data = generator.generate_scene2(structure)

    # 4. Save Data
    print(f"Step 4: Saving {len(scene1_data)} Scene 1 samples and {len(scene2_data)} Scene 2 samples...")
    
    # Simple split for demo
    split_idx = int(len(scene1_data) * 0.8)
    train_data = scene1_data[:split_idx]
    val_data = scene1_data[split_idx:]

    generator.save_jsonl(train_data, "scene1_train.jsonl")
    generator.save_jsonl(val_data, "scene1_val.jsonl")
    
    # Split Scene 2
    split_idx_2 = int(len(scene2_data) * 0.8)
    # Ensure at least one sample if possible, or just split arithmetic
    # Since scene2 might be small (1 item in demo), let's handle that case gracefully?
    # For now, standard split:
    train_data_2 = scene2_data[:split_idx_2]
    val_data_2 = scene2_data[split_idx_2:]
    
    # If single item, it goes to val by this logic if len=1, 0.8 -> 0. 
    # Let's force at least something in train if len > 1? 
    # Actually for len=1, 1*0.8 = 0. train=[:0] empty. val=[0:].
    # That is fine for strict 80/20.
    
    generator.save_jsonl(train_data_2, "scene2_train.jsonl")
    generator.save_jsonl(val_data_2, "scene2_val.jsonl")

    print(f"Done! Data saved to {args.output_dir}/")

if __name__ == "__main__":
    main()
