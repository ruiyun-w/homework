import ast

class InfoExtractor:
    def __init__(self):
        pass

    def extract_python_info(self, file_content, file_path):
        """
        Parses python code to extract classes, functions, and docstrings.
        """
        try:
            tree = ast.parse(file_content)
        except SyntaxError:
            return {"error": "SyntaxError", "file": file_path}

        info = {
            "classes": [],
            "functions": [],
            "imports": []
        }

        lines = file_content.splitlines()

        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                class_info = {
                    "type": "class",
                    "name": node.name,
                    "docstring": ast.get_docstring(node),
                    "methods": [n.name for n in node.body if isinstance(n, ast.FunctionDef)],
                    "lineno": node.lineno,
                    "end_lineno": node.end_lineno
                }
                info["classes"].append(class_info)
            
            elif isinstance(node, ast.FunctionDef):
                func_info = {
                    "type": "function",
                    "name": node.name,
                    "docstring": ast.get_docstring(node),
                    "args": [a.arg for a in node.args.args],
                    "lineno": node.lineno,
                    "end_lineno": node.end_lineno
                }
                info["functions"].append(func_info)

            elif isinstance(node, ast.Import) or isinstance(node, ast.ImportFrom):
                # Basic import extraction could be done here if needed
                pass

        return info
