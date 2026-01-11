import json

class DataGenerator:
    def __init__(self, output_dir):
        self.output_dir = output_dir

    def _get_source_segment(self, file_content, start_line, end_line):
        lines = file_content.splitlines()
        # lines are 1-indexed in AST, list is 0-indexed
        return "\n".join(lines[start_line-1:end_line])

    def generate_scene1(self, file_path, file_content, extracted_info):
        """
        Generates Scene 1 (Q&A) data.
        """
        data = []
        
        # 1. Ask about classes
        for cls in extracted_info.get("classes", []):
            question = f"What is the purpose of the class `{cls['name']}` in `{file_path}`?"
            answer = cls['docstring'] if cls['docstring'] else f"The class `{cls['name']}` is defined in `{file_path}` with methods: {', '.join(cls['methods'])}."
            source_code = self._get_source_segment(file_content, cls['lineno'], cls['end_lineno'])
            
            entry = {
                "question": question,
                "answer": answer,
                "source_code": source_code,
                "source_path": file_path,
                "reasoning": "Extracted from class definition and docstring."
            }
            data.append(entry)

        # 2. Ask about functions
        for func in extracted_info.get("functions", []):
            question = f"Explain the function `{func['name']}` in `{file_path}`."
            answer = func['docstring'] if func['docstring'] else f"The function `{func['name']}` takes arguments {func['args']}."
            source_code = self._get_source_segment(file_content, func['lineno'], func['end_lineno'])
            
            entry = {
                "question": question,
                "answer": answer,
                "source_code": source_code,
                "source_path": file_path,
                "reasoning": "Extracted from function definition."
            }
            data.append(entry)

        return data

    def generate_scene2(self, repo_structure):
        """
        Generates Scene 2 (Design) data.
        Includes templates for: New Emotion, New Feature, Model Extension, Real-time Processing, New Dataset.
        """
        data = []
        
        # 1. New Emotion Category
        data.append({
            "requirement": "Add support for a new emotion category 'Surprise' to the existing emotion recognition system.",
            "design": "1. Update `AVAILABLE_EMOTIONS` constant.\n2. In `EmotionRecognizer.__init__`, ensure 'surprise' is accepted in `emotions` list.\n3. Verify dataset loaders in `create_csv.py` can parse 'surprise' labels (e.g. from RAVDESS).\n4. Retrain model with new class output dimension.",
            "reasoning": "Standard procedure for expanding classification scope. Requires consistent updates across data loading and model output layer.",
            "architecture_pattern": "Configuration Update & Model Retraining",
            "module_structure": "emotion_recognition.py, create_csv.py"
        })

        # 2. New Feature
        data.append({
            "requirement": "Integrate 'Zero Crossing Rate' (ZCR) as an additional audio feature for training.",
            "design": "1. Modify `get_audio_config` in `utils.py` to include `zcr` flag.\n2. Update `extract_feature` function to call `librosa.feature.zero_crossing_rate` when flag is set.\n3. Concatenate ZCR to existing features vector.\n4. Update `EmotionRecognizer` to accept `zcr` in `features` list.",
            "reasoning": "ZCR is a low-level feature useful for distinguishing voiced/unvoiced speech. Modularizing feature extraction allows easy addition.",
            "architecture_pattern": "Feature Pipeline Extension",
            "module_structure": "utils.py"
        })

        # 3. Model Extension
        data.append({
            "requirement": "Extend the system to support XGBoost classifier as a model backend.",
            "design": "1. Import `XGBClassifier` from `xgboost`.\n2. In `EmotionRecognizer` (or main script), allow passing `XGBClassifier` instance to `model` parameter.\n3. Ensure `grid_search` parameters are compatible with XGBoost hyperparameters (max_depth, learning_rate).",
            "reasoning": "The system uses scikit-learn compatible API (`fit`/`predict`), so XGBoost (which follows sklearn interface) can be integrated seamlessly.",
            "architecture_pattern": "Strategy Pattern / Dependency Injection",
            "module_structure": "emotion_recognition.py"
        })

        # 4. Real-time Processing
        data.append({
            "requirement": "Add a new feature for real-time audio processing from microphone input.",
            "design": "Create a new module `realtime.py`. Use `pyaudio` to capture audio stream. Implement a loop that: 1. Buffers audio frames. 2. Calls `extract_feature` on buffer. 3. Calls `model.predict` on features. 4. Visualizes/Prints result.",
            "reasoning": "Real-time inference requires stream handling separate from file-based training. `pyaudio` is efficient for this.",
            "architecture_pattern": "Real-time Event Loop",
            "module_structure": "realtime.py"
        })

        # 5. New Dataset Integration
        data.append({
            "requirement": "Integrate the IEMOCAP dataset into the training pipeline.",
            "design": "1. Create `write_iemocap_csv` in `create_csv.py` to parse IEMOCAP directory structure/labels.\n2. Map IEMOCAP labels (e.g., 'hap', 'sad') to system standard ('happy', 'sad').\n3. Update `EmotionRecognizer` to accept `iemocap=True` flag and load the generated CSV.",
            "reasoning": "Following the existing adapter pattern for datasets (like `write_emodb_csv`), ensuring uniform metadata format (CSV with path/emotion columns).",
            "architecture_pattern": "Data Adapter",
            "module_structure": "create_csv.py, emotion_recognition.py"
        })
        
        return data

    def save_jsonl(self, data, filename):
        import os
        filepath = os.path.join(self.output_dir, filename)
        with open(filepath, 'w', encoding='utf-8') as f:
            for entry in data:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
