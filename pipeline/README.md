# 数据构造与训练

训练须使用原始 Qwen3.5-4B-Base。运行命令前进入项目根目录，设置 BASE_MODEL 指向本地基座，CUDA_VISIBLE_DEVICES 指向分配的 GPU。训练与 vLLM 使用独立环境。

## 数据

~~~bash
python -m pip install -r env/train.txt
bash scripts/data.sh
python -m pipeline.sft check
~~~

脚本构造八类题的混合训练集，并分别生成诗经掩码和双语图表。混合数据由三个阶段逐步扩展，每次都检查样本分组、图像、上下文长度和答案标签。可通过 LMFS_DEV_CARDS 指定课程开发样例 JSON 用于排重。图片渲染需配置 FONT_EMOJI、FONT_CJK、FONT_LATIN 字体文件，默认使用 Apple Color Emoji、STHeiti 和 Arial。可在装有对应字体的机器上构造数据，再复制 data 目录进行训练。

- [第一阶段](../preparation/fetch.py)使用 ARC-AGI-2、chinese-poetry、MBPP 和 genshindev/api。只静态筛选 Python 源码，不执行下载的程序。
- [第二阶段](../preparation/fetch_v2.py)加入 Geometry3K、ChineseDatasets、StarRailRes 和 PokéAPI。第三阶段生成组合函数、交互式猜物和图标题。外部数据的使用与分发遵循各自许可。
- [诗经](../preparation/poem.py)按篇目和遮挡去重，训练三轮，每轮 610 个状态。验证集使用已学篇目的新遮挡。
- [图表](../preparation/chart.py)生成 2,400 个训练样本和 240 个验证样本，另留 120 个选型样本和 192 个迁移样本。

## 微调与合并

~~~bash
python -m pipeline.sft fit --out outputs/mixed
python -m pipeline.specialist math --base "$BASE_MODEL" --data data/lmfs-v3 --out outputs/math
python -m pipeline.specialist poem --base "$BASE_MODEL" --data data/poem --out outputs/poem
~~~

混合训练使用 [qwen.json](qwen.json) 的题型配额，只更新语言侧投影。专项训练以验证词元平均损失选轮次，结果保存在各输出目录的 selection.json。诗经训练可用 --parent 传入先前的整篇复原适配器，续训仅监督与缺字重叠的词元。

已有独立检查点时，按照 [recipe.json](recipe.json) 把九个适配器目录放在 COMPONENTS 下，另放独立训练的 math、poem 两个目录。每个目录保留训练时的处理器、权重、适配器配置和 run.json。所有分量须源自同一原始基座。

~~~bash
export SHARED="$PWD/outputs/shared"
python -m pipeline.assemble --components "$COMPONENTS" --out outputs/bank --shared "$SHARED"
python -m pipeline.sft merge --adapter outputs/bank/shared --out "$SHARED"
python -m pipeline.specialist math --base "$SHARED" --data data/chart --out outputs/chart
~~~

合并逐层计算加权增量之和。两个独立专项各自减去共享增量后，以 QR 和 SVD 压缩至秩 64。图表分支直接在共享模型上训练。自行部署时将 outputs/bank 中的 poem 和 math，以及图表训练选中的检查点分别放入共享模型下的 adapters/poem、adapters/math、adapters/chart。只用已发布的四份权重时无需重新训练。

这套精简流程保留训练方法与最终融合系数。课程原始划分、逐轮中间检查点、历史掩码和离线判题环境未分发，重训结果可能与发布权重不同。
