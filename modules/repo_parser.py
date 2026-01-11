import os
import subprocess
from pathlib import Path

class RepoParser:
    def __init__(self, repo_url, target_dir):
        """
        Initialize the RepoParser.
        :param repo_url: URL of the git repository.
        :param target_dir: Local directory to clone the repo into.
        """
        self.repo_url = repo_url
        self.target_dir = Path(target_dir)
        self.repo_name = repo_url.split("/")[-1].replace(".git", "")
        self.repo_path = self.target_dir / self.repo_name

    def clone_repo(self):
        """
        Clones the repository if it doesn't exist.
        """
        if self.repo_path.exists():
            print(f"Repository already exists at {self.repo_path}")
            return

        print(f"Cloning {self.repo_url} into {self.target_dir}...")
        try:
            subprocess.run(["git", "clone", self.repo_url], cwd=self.target_dir, check=True)
            print("Clone successful.")
        except subprocess.CalledProcessError as e:
            print(f"Failed to clone repository: {e}")
            raise

    def get_file_structure(self):
        """
        Generates a dictionary representing the directory structure.
        Filtered to useful text files (py, md, txt).
        """
        structure = {}
        for root, dirs, files in os.walk(self.repo_path):
            # Skip hidden folders .git etc
            dirs[:] = [d for d in dirs if not d.startswith('.')]
            
            rel_path = os.path.relpath(root, self.repo_path)
            if rel_path == ".":
                rel_path = ""
            
            structure[rel_path] = []
            for f in files:
                if f.endswith(('.py', '.md', '.txt', '.rst')):
                    structure[rel_path].append(f)
        return structure

    def read_file(self, file_path):
        """
        Reads content of a file within the repo.
        """
        full_path = self.repo_path / file_path
        if not full_path.exists():
            return None
        
        try:
            with open(full_path, 'r', encoding='utf-8') as f:
                return f.read()
        except Exception as e:
            print(f"Error reading {full_path}: {e}")
            return None
