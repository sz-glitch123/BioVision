# 补充物种训练 · Supplemental species training

## 准备数据

在 `windows/` 目录安装桌面端依赖并按主文档准备 BioCLIP 2。训练只读取
`species_broad/visual.safetensors`，无需候选索引。请使用有权用于训练的照片，
将数据放在仓库外。为每个新增物种建立以学名命名的目录，另建 `_other`
收纳应交回基础模型处理的其他动物。每个分区都需要同一组非空类别目录。

```text
my-data/
├── train/
│   ├── Genus species/
│   └── _other/
├── validation/
│   ├── Genus species/
│   └── _other/
└── test/
    ├── Genus species/
    └── _other/
```

将示意学名换成真实名称。直接放入 JPG、JPEG、PNG、WebP 或 BMP 文件。
按个体或观测记录分组划分数据，同一张图的裁剪、调色和连拍版本应留在同一分区。
脚本检查完全相同的文件，无法发现所有近似重复。

```powershell
python train_supplement.py ..\..\my-data --epochs 80 --batch-size 4
```

默认在 `species_broad/` 生成 `extra_ensemble.json` 与
`extra_ensemble.safetensors`。重启应用加载两者。已有同名文件时脚本会停止。
可用 `--output ..\..\experiment` 另存实验结果。应用默认只读取
`species_broad/` 下的配对文件。显存不足时尝试 `--batch-size 1`。

脚本冻结 BioCLIP 2，使用原项目第二轮训练的两个线性头和两个多层感知机，
仅用验证集选择训练轮次、分类头组合与置信度阈值。低于阈值或判为
`_other` 的输入交给基础模型。测试集的 `new_acc` 是新增物种分类正确率，
`old_reject_acc` 是其他动物正确退回的比例，`overall` 合并这两类判定。
这些指标仅衡量补充分类头。基础模型最终能否识别退回的图片需单独评估。
本版以本地三分区替代历史采集与多轮样本清单，学名兼作显示名。
数据、硬件和软件版本改变都会影响结果。

## English

Install the desktop dependencies and prepare BioCLIP 2 as described in the main
guide. Training uses only `species_broad/visual.safetensors`. Keep your licensed
images outside the repository. Follow the tree above, replacing the example
species name with each scientific name. Include the same nonempty class folders
in all three splits. Put images to defer to the base classifier in `_other`.
Place JPG, JPEG, PNG, WebP or BMP files directly inside each class folder.
Group related images by observation or individual before splitting. The script
rejects byte-identical files but cannot detect all crops or near duplicates.

Run the command above from `windows/`. Reduce `--batch-size` to 1 for lower
encoder memory use. Restart the app to load the generated JSON and safetensors
pair in `species_broad/`. Existing outputs are protected. Use
`--output ..\..\experiment` for a separate run outside the app's search path.

The frozen encoder produces 768-dimensional features. The script follows the
original second-round recipe with two linear and two MLP heads. Only validation
data select epochs, ensemble members and the confidence threshold. Predictions
below that threshold or assigned to `_other` return to the base classifier.
On the test split, `new_acc` measures supplemental identification,
`old_reject_acc` measures correct deferrals and `overall` counts both kinds of
correct decisions. Evaluate downstream classification separately. This version
uses three local splits in place of historical collection manifests and uses
scientific names as display names. Results depend on data, hardware and software
versions.
