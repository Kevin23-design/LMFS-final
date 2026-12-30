# LMFS · 限时多模态问答

[项目主页](https://kevin23-design.github.io/LMFS-final/) · [Hugging Face 模型](https://huggingface.co/zzy6278594732/LMFS-Qwen3.5-4B) · [下载与校验](#下载与校验)

基于 **Qwen3.5-4B-Base** 的八任务问答系统。九份 LoRA 融合为共享模型，三个适配器常驻同一 vLLM 服务。智能体按题型选择模型，在每个请求内独立绑定适配器。

~~~mermaid
flowchart TD
    Q[公开题面 · 图片 · 本题反馈] --> A[智能体预读与抢答]
    A --> R{按题型路由}
    R -->|网格 / 看图 / 短答 / 代码 / 角色 / 猜物| B[共享模型]
    R -->|诗经| P[诗经差分 · rank 64]
    R -->|数学| M[数学差分 · rank 64]
    M -.->|特定图表题并行复核| C[算式适配器 · rank 16]
    B --> V[候选校验与时限控制]
    P --> V
    M --> V
    C -->|题意和运算一致| V
    V --> D[核对回合版本并提交动作]
~~~

- [路由](agent/routing.py)按题型切换，预读、作答和重试共享请求配置。图表复核失败时保留数学主答。
- [求助](agent/hints.py)每局最多两次，只用于成语和数学。首答时考虑对手能否继承提示。
- [猜物](agent/questions.py)用正反线索筛选候选、合并重复问题，并根据证据决定继续提问或猜名。

## 下载与校验

[模型文件](https://huggingface.co/zzy6278594732/LMFS-Qwen3.5-4B/tree/main)已公开，无需登录。在项目根目录执行以下命令，将 BF16 共享模型、诗经、数学和图表三个 LoRA 及配套配置下载到 `models/team`（约 9.4 GiB）。

~~~bash
python -m pip install huggingface_hub
export MODEL_DIR="$PWD/models/team"
hf download zzy6278594732/LMFS-Qwen3.5-4B --local-dir "$MODEL_DIR"
python scripts/verify_model.py "$MODEL_DIR"
~~~

四个权重文件均显示 `OK` 即通过校验。三个 LoRA 均基于仓库中的共享模型，无需另行下载 Qwen 基座。

## 运行模型与客户端

推理环境需要 Linux、单张支持 BF16 的 NVIDIA GPU 和 Python 3.12。

在两个独立环境运行。通过环境变量给两个进程提供相同的 VLLM_API_KEY，服务只监听本机。选定可用的 CUDA_VISIBLE_DEVICES，在客户端设置 VLLM_BASE_URL（本机服务的 /v1/ 路径）、JUDGE_IP 和 JUDGE_PORT。

~~~bash
# 模型服务，默认端口 8000
python -m pip install -r env/serve.txt
bash scripts/serve.sh
~~~

~~~bash
# 客户端
python -m pip install -r requirements.txt
python scripts/check.py
python -m agent --judge-ip "$JUDGE_IP" --judge-port "$JUDGE_PORT"
~~~

服务默认使用 32K 上下文、48 条并发序列，显存比例为 0.32。按硬件调整 GPU_MEMORY_UTILIZATION 和 LMFS_MAX_NUM_SEQS。连接码只交给本局裁判。

## 开发

[数据构造与训练](pipeline/README.md) · [策略入口](agent/student_agent.py) · [协议处理](agent/protocol.py) · [测试](tests)

~~~bash
python -m pip install -r requirements.txt pytest
python -m pytest -q
~~~

融合测试另需 PyTorch 与 safetensors。协议与模型请求层改编自课程提供的 Python SDK。仓库不含裁判、题库、对局记录、服务器配置或模型文件。
