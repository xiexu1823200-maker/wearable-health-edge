# 项目名称
基于 ONNX Runtime 的 IMU 时序动作分类轻量化部署项目

# 一、项目背景
时序信号分类模型常常停留在训练与离线评估阶段，缺少从模型训练到部署推理的完整验证流程。本项目以 IMU 动作识别为任务对象，基于 UCI HAR Dataset 构建轻量级时序分类模型，并完成 ONNX 导出与 ONNX Runtime 推理部署，验证模型在精度、模型体积与推理效率之间的平衡关系。

# 二、项目目标
1. 完成 UCI HAR 数据集的读取、整理与可视化分析。
2. 构建一个轻量级 IMU 时序动作分类基线模型。
3. 完成模型训练、测试与性能评估。
4. 对模型进行轻量化优化，比较不同模型结构的性能差异。
5. 将训练好的模型导出为 ONNX 格式。
6. 基于 ONNX Runtime 完成推理部署与性能测试。
7. 形成可复现、可展示、可写入简历和 GitHub 的完整项目。

# 三、数据集说明
- 数据集：UCI HAR Dataset
- 任务类型：6 类人体动作分类
- 动作类别：
  - WALKING
  - WALKING_UPSTAIRS
  - WALKING_DOWNSTAIRS
  - SITTING
  - STANDING
  - LAYING
- 输入信号：
  - body_acc_x
  - body_acc_y
  - body_acc_z
  - body_gyro_x
  - body_gyro_y
  - body_gyro_z
- 输入形状：
  - 单样本 shape = (6, 128)
- 数据规模：
  - Train: 7352
  - Test: 2947

# 四、技术路线
1. 数据读取  
   从 UCI HAR Dataset 中读取 6 通道 IMU 时序数据，整理为 [N, 6, 128] 格式，并读取对应标签。

2. 数据分析与可视化  
   绘制样本波形图、类别分布图，分析各类动作时序特征差异。

3. 基线模型构建  
   使用轻量级 1D CNN 搭建 IMU 时序分类模型，完成训练与测试。

4. 模型评估  
   使用 Accuracy、Macro F1、混淆矩阵等指标评估模型效果。

5. 模型轻量化  
   通过减少卷积通道数、减少层数、缩减全连接层规模等方式构建轻量化模型，与基线模型进行对比。

6. ONNX 导出  
   将训练完成的 PyTorch 模型导出为 ONNX 格式，并验证导出结果正确性。

7. ONNX Runtime 推理部署  
   使用 ONNX Runtime 加载模型进行推理，对比 PyTorch 与 ONNX 模型的精度、模型大小和推理时延。

8. 项目整理与展示  
   整理代码结构、实验结果与 README 文档，上传 GitHub 形成完整项目仓库。

# 五、项目阶段规划

## 阶段 1：项目初始化与数据准备
### 目标
完成环境搭建、数据下载和数据读取验证。

### 任务
- 创建 conda 环境与项目目录结构
- 下载 UCI HAR Dataset
- 编写 `check_data.py`
- 验证数据 shape、类别数和标签映射

### 当前状态
已完成

---

## 阶段 2：数据理解与可视化
### 目标
理解输入信号结构与不同动作类别的时序特征。

### 任务
- 编写 `visualize_sample.py`
- 绘制单样本 6 通道时序曲线
- 绘制类别分布图
- 对比不同动作类别样本波形

### 产出
- 样本波形图
- 类别分布图
- 数据分析结论

---

## 阶段 3：基线模型训练
### 目标
训练一个轻量级基线模型，得到第一版分类结果。

### 任务
- 编写 `dataset.py`
- 编写 `model.py`
- 编写 `train.py`
- 编写 `evaluate.py`
- 训练 1D CNN 基线模型
- 保存最佳模型权重




### 评价指标
- Accuracy
- Macro F1
- Confusion Matrix

### 产出
- 基线模型权重
- 训练日志
- 测试结果

---

## 阶段 4：模型轻量化优化
### 目标
在保持合理精度的前提下降低模型复杂度。

### 任务
- 减少卷积层通道数
- 减少网络层数
- 缩减全连接层参数
- 对比 baseline 与 lite 模型

### 对比指标
- 参数量
- 模型大小
- Accuracy
- Macro F1
- 推理时延

### 产出
- baseline 与 lite 模型对比表

---

## 阶段 5：ONNX 导出与验证
### 目标
将训练好的模型转换为 ONNX，并验证可用性。

### 任务
- 编写 `export_onnx.py`
- 导出 `.onnx` 模型
- 验证 ONNX 模型输入输出是否正确
- 对比 PyTorch 与 ONNX 的预测结果一致性

### 产出
- `.pth` 模型
- `.onnx` 模型
- 导出验证结果

---

## 阶段 6：ONNX Runtime 推理与部署评估
### 目标
实现 ONNX Runtime 推理并完成部署性能分析。

### 任务
- 编写 `infer_pytorch.py`
- 编写 `infer_onnx.py`
- 编写 `benchmark.py`
- 对比 PyTorch 与 ONNX Runtime 的推理性能

### 对比内容
- 推理时间
- 模型体积
- 准确率
- F1 分数

### 产出
- 推理性能对比表
- benchmark 结果

---

## 阶段 7：项目整理与开源发布
### 目标
形成完整、可复现、可展示的项目成果。

### 任务
- 规范目录结构
- 整理结果图和模型文件
- 编写 README
- 上传 GitHub

### 产出
- GitHub 仓库
- README 文档
- 可用于简历展示的项目说明

# 六、项目目录规划
```text
imu-onnx-deploy/
├─ data/
│  └─ UCI HAR Dataset/
├─ src/
│  ├─ check_data.py
│  ├─ visualize_sample.py
│  ├─ dataset.py
│  ├─ model.py
│  ├─ train.py
│  ├─ evaluate.py
│  ├─ export_onnx.py
│  ├─ infer_pytorch.py
│  ├─ infer_onnx.py
│  ├─ benchmark.py
│  └─ utils.py
├─ results/
│  ├─ figures/
│  ├─ logs/
│  ├─ metrics/
│  └─ models/
├─ README.md
├─ requirements.txt
└─ project_plan.md
```

# 七、预期成果
1. 一个基于 IMU 时序数据的轻量级动作分类模型。
2. 一个可导出为 ONNX 并由 ONNX Runtime 运行的部署版本。
3. 一份 baseline 与 lite 模型的性能对比结果。
4. 一个完整、规范、可复现的 GitHub 项目仓库。
5. 一段可以写入简历的项目描述。

# 八、风险与注意事项
1. 不以追求最高精度为唯一目标，重点在于“训练—导出—部署”的完整流程。
2. 第一版模型保持简单，优先使用轻量级 1D CNN。
3. 在每个阶段及时保存中间结果，避免重复训练和重复整理。
4. 保持代码结构清晰，便于后期写 README 和上传 GitHub。

# 九、近期任务
- [x] 完成数据集读取与标签检查
- [ ] 完成样本可视化脚本
- [ ] 完成 PyTorch Dataset 与 DataLoader
- [ ] 完成基线 1D CNN 模型
- [ ] 跑通第一版训练与测试
- [ ] 完成 ONNX 导出
- [ ] 完成 ONNX Runtime 推理验证
- [ ] 完成性能对比与 README 整理