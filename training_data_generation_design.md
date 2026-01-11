训练数据生成系统设计文档
1. 项目概述
本项目面向 “基于本地代码仓的智能训练数据生成与处理” 任务，设计一套自动化训练数据生成系统，用于为 Qwen 2.5 系列模型生成可直接用于微调的高质量训练数据。系统面向两类任务场景：
场景 1：代码仓业务流程 / 规则问答
输入用户问题，模型给出基于代码仓内容的准确回答，并提供代码溯源与推理过程。
场景 2：基于代码仓架构的设计方案生成
输入需求，模型输出符合该代码仓架构风格与规范的设计方案，并给出设计理由与推理 trace。
本设计文档以 情感识别 Python 项目：emotion-recognition-using-speech（https://github.com/x4nth055/emotion-recognition-using-speech）作为公开代码仓示例，完整阐述数据生成流程、数据结构、质量控制与输出格式。
2. 目标与范围
2.1 目标
从 emotion-recognition-using-speech 代码仓自动提取：目录结构、音频预处理流程、特征提取方法、模型训练 / 评估 / 预测流程、依赖与配置等信息。
生成场景 1 问答数据：覆盖 “音频预处理、特征提取、模型训练、预测推理、评估指标、依赖安装” 等主题。
生成场景 2 设计数据：覆盖 “新增情感类别、新增特征提取方法、扩展模型类型、实时流处理、集成新数据集” 等需求。
输出可用于微调 Qwen 2.5 的 JSONL 数据集（含 train/val/test）。
2.2 范围
语言：Python
架构风格：“预处理 → 特征提取 → 模型训练 → 评估 → 推理” 的典型机器学习项目架构
主要数据来源：emotion_recognition/ 源码、datasets/、examples/、README.md、requirements.txt
不涉及：模型训练、模型部署、线上服务
3. 数据来源
3.1 公开代码仓选择
代码仓：emotion-recognition-using-speech
地址：https://github.com/x4nth055/emotion-recognition-using-speech
特点：Python 实现、流程清晰、规则明确、文档齐全，适合做场景 1 和场景 2 的数据集生成
许可：MIT（允许使用）
3.2 数据采集范围
核心源码：emotion_recognition/ 下 __init__.py、emotion_recognition.py、features.py、utils.py
数据集：datasets/（如 RAVDESS 等情感音频数据集）
示例：examples/
文档：README.md、requirements.txt、setup.py
4. 系统总体架构
系统由 4 个模块组成：
代码仓解析模块
git clone 获取代码仓
遍历目录生成结构树
读取源码与文档文本
信息提取模块
流程提取：从 emotion_recognition.py 提取 “音频预处理 → 特征提取 → 模型训练 → 评估 → 预测” 全流程。
关键方法提取：load_data()、extract_features()、train()、evaluate()、predict() 等核心函数逻辑。
架构特征提取：基于 EmotionRecognizer 类的面向对象设计、特征提取（MFCC、chroma、mel 等）、模型集成（SVM、RandomForest、TensorFlow 模型）。
规则提取：依赖安装、数据集准备、训练参数配置、评估指标（accuracy、F1）等。
训练数据生成模块
场景 1：基于提取的 “预处理、特征、训练、预测、评估、依赖” 生成问答对。
场景 2：基于 “新增情感类别、新增特征、扩展模型、实时处理、新数据集集成” 等需求生成设计方案。
统一附加 reasoning 与溯源信息。
数据质量保障与输出模块
去重、过滤无依据样本、长度过滤。
划分 train/val/test。
输出 JSONL。
5. 数据结构设计
5.1 场景 1：代码仓问答数据结构
json
{
  "question": "string",
  "answer": "string",
  "source_code": "string",
  "source_path": "string",
  "reasoning": "string"
}
字段说明：
question：用户问题
answer：基于代码仓内容的答案
source_code：支撑答案的关键代码片段（可截断）
source_path：代码片段所在文件路径
reasoning：从代码到答案的推导过程（用于增强模型可解释性与训练稳定性）
5.2 场景 2：需求 - 设计方案数据结构
json
{
  "requirement": "string",
  "design": "string",
  "reasoning": "string",
  "architecture_pattern": "string",
  "module_structure": "string"
}
字段说明：
requirement：新增功能 / 模块需求
design：符合 emotion-recognition-using-speech 架构风格的设计方案（模块划分、流程、接口、参数）
reasoning：设计决策依据（参考现有代码仓结构与规范）
architecture_pattern：采用的模式（如 “数据管道 + 模型集成”“面向对象封装”“模块化特征提取”）
module_structure：推荐目录 / 文件结构（便于落地）
6. 数据生成流程
6.1 场景 1 数据生成流程（问答）
以 “音频预处理与特征提取” 为例：
提取信息
从 emotion_recognition/features.py 提取音频预处理（重采样、降噪、分帧）与特征提取（MFCC、chroma、mel、contrast、tonnetz）逻辑。
从 examples/ 提取典型用法（如 basic_usage.py）。
生成问题
“emotion-recognition-using-speech 中音频预处理包含哪些步骤？如何实现？”
“该项目支持哪些音频特征提取方法？如何添加新的特征？”
“如何在项目中使用 MFCC 特征训练情感识别模型？”
生成答案与溯源
答案基于真实代码片段（如 librosa.load()、librosa.feature.mfcc()、extract_features() 函数）。
记录 source_path 如 emotion_recognition/features.py、examples/basic_usage.py。
补充推理
说明 “预处理为特征提取提供高质量输入”“MFCC 是语音情感识别常用特征”“特征提取函数返回 numpy 数组用于模型输入” 等。
写入数据集
单条 JSON 写入 scene1_*.jsonl。
6.2 场景 2 数据生成流程（需求→设计）
以 “新增情感类别‘惊讶（surprise）’并集成 XGBoost 模型” 为例：
提取架构特征
典型流程：EmotionRecognizer 初始化 → load_data() → extract_features() → train() → predict()。
模型集成：支持 SVC、RandomForestClassifier、TensorFlow 模型等，通过 model 参数传入。
情感类别：默认支持 happy/sad/angry/disgust/fear/neutral，通过 emotions 参数指定。
生成需求
“在现有情感识别系统中新增‘惊讶（surprise）’情感类别，并集成 XGBoost 模型用于训练和预测，要求保持原有 API 兼容。”
生成设计方案
数据准备：扩展数据集，添加 surprise 类音频样本，更新标签映射。
代码修改：在 EmotionRecognizer 初始化中支持 emotions 参数包含 surprise；在 train() 中适配新标签。
模型集成：导入 xgboost.XGBClassifier，允许用户传入 model=XGBClassifier() 进行训练。
接口兼容：保持 train()、predict()、evaluate() API 不变，确保现有代码无需修改即可使用新功能。
评估：新增 surprise 类的 precision、recall、F1 指标，更新评估报告。
补充推理
参考 EmotionRecognizer 类的现有设计，通过参数扩展支持新情感类别，符合 “开闭原则”；模型集成方式沿用现有模式，保持一致性；接口兼容确保用户平滑迁移。
写入数据集
单条 JSON 写入 scene2_*.jsonl。
7. 数据质量保障
7.1 去重策略
场景 1：对 question 做近似去重（如 SimHash / 编辑距离阈值），避免重复问法。
场景 2：对 requirement 做去重，避免同一需求生成过多重复设计。
7.2 过滤策略
过滤 source_code 为空或过短的场景 1 样本（无溯源依据）。
过滤设计方案中明显与项目架构冲突的内容（如修改核心 API 导致兼容性问题）。
长度过滤：问答与设计内容过长可能导致训练不稳定，设置合理上限（如 8192 tokens）。
7.3 一致性与准确性
场景 1 答案必须可追溯到具体代码片段与文件路径。
场景 2 设计方案必须体现 “面向对象封装 + 模块化流程 + 模型可插拔” 的架构风格。
7.4 评估方式（可选）
人工抽检：随机抽取 5% 样本检查 “溯源是否真实、推理是否合理、设计是否符合风格”。
自动校验：检查 source_path 是否存在于代码仓中。
8. 数据集划分
训练集：80%
验证集：10%
测试集：10%
划分方式：按样本类型分层抽样，确保场景 1 / 场景 2 在各集合中比例一致。
9. 输出格式与交付物
9.1 输出格式
格式：JSONL（每行一条样本）
编码：UTF-8
字段：严格遵循 5.1 / 5.2 定义
9.2 交付物清单
scene1_train.jsonl
scene1_val.jsonl
scene1_test.jsonl
scene2_train.jsonl
scene2_val.jsonl
scene2_test.jsonl
data_generation_report.md（可选：统计样本数量、覆盖主题、过滤情况）
10. 系统运行流程（可执行流程）
输入：代码仓 URL（emotion-recognition-using-speech）
执行：git clone
执行：代码仓解析（目录树、文件读取）
执行：信息提取（流程、特征、模型、规则）
执行：场景 1 数据生成（问答对）
执行：场景 2 数据生成（需求→设计）
执行：质量过滤与去重
执行：划分 train/val/test
输出：上述 JSONL 文件
11. 未来扩展
支持多代码仓：同时处理语音情感识别 + 文本情感识别代码仓，生成跨模态对比类设计数据。
特征增强：使用 librosa 高级特征提取方法，提高特征多样性与模型性能。
多轮推理：对复杂设计需求采用多轮生成（需求拆解→方案→评审→修正）。
自动评估：用一个 “评审模型” 对生成的设计方案打分，过滤低分样本。
