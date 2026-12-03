# TV2V-benchmark · 连续属性视频编辑评测

本项目评价同一源视频的五档编辑结果，强度依次为 −4、−2、0、+2、+4。生成的 0 档参与评分，真实源片作为独立参照。

| 入口 | 每个样本需要提供 | 运行后得到 |
|---|---|---|
| 量化评测 | 对齐的源片、五档输出、文件哈希及固定的属性评价文本 | 每个样本的 CR、Mono、CSM、LPIPS、Overall，以及每档的原始匹配分 |
| Gemini VLM 评测 | 源片和五档输出的路径、属性方向，可选的逐档编辑指令 | 五项 0–5 分评价、各时间点的文字理由和四项平均分 |

**使用顺序**：选择源片和目标属性 → 用待测模型生成五档视频 → 对齐输入与输出 → 运行量化或 VLM 入口。两套评测可以独立运行。提示词表覆盖 40 个属性，随附的量化配置对应已验证的 8 个属性案例。

## 数据与提示词

- [优先源视频压缩包（Release v1）](https://github.com/lyxrzsg/TV2V-benchmark/releases/download/v1/tv2v-priority-originals.zip) 含 8 个概念目录、52 条原始 MP4。原文件名和目录名保留。[视频清单](data/manifest.json) 记录每条视频的字节数、SHA-256 以及压缩包的 SHA-256。
- [40 项属性的五档指令表](prompts/完整表.md) 含 200 条英文指令。[纯文本](prompts/prompts.txt) 每行一条，按表中属性顺序排列，每项从 −4 到 +4。

## 量化评测

使用 Python 3.10 或 3.11、CUDA 兼容的 PyTorch 和 torchvision（实验环境为 PyTorch 2.8）。安装量化依赖后，在本地准备 CLIP ViT-B/32、LPIPS AlexNet 权重及 ViCLIP-B/16。CLIP 使用配置指定的 Hugging Face revision，本地缓存需要包含 pytorch_model.bin。ViCLIP 使用 OpenGVLab/ViCLIP-B-16-hf 的 03a425ddd5a953dea93d56cc61e9686060aa3684 版本，提供含权重、词表、配置和模型 Python 文件的目录。评测入口按离线模式读取两个编码器。

```bash
pip install -r quantitative/requirements.txt
python quantitative/evaluate.py --videos /path/to/experiment --viclip-dir /path/to/viclip-b --inputs quantitative/inputs.json --out results/quantitative
```

输入目录按 person、flower、mammal、bird、car、weather、fire、waves 分组。每组放入 source.mp4、s-4.mp4、s-2.mp4、s+0.mp4、s+2.mp4、s+4.mp4。六条视频需按相同起点对齐，16 fps、832×480、帧数一致。随附的 inputs.json 记录已评分 Editto 实验六条视频各自的 SHA-256 和共同帧数。评测新输出时按相同结构提供该批次的清单。Release 中的原始素材用于选片，推理和评分使用另行准备的对齐片段与五档生成结果。

```text
experiment/
  person/
    source.mp4
    s-4.mp4
    s-2.mp4
    s+0.mp4
    s+2.mp4
    s+4.mp4
  flower/   … 同样的六个文件
```

`--videos` 指向上例中的 `experiment/`。[config.json](quantitative/config.json) 中的 groups 决定本次运行哪些组；各组的 positive 和 negative 是评分用的固定文本，第一条 positive 是五档共用的锚点。新批次在 [inputs.json](quantitative/inputs.json) 的同名组填写 frames 和 hashes，哈希键使用文件名去掉 .mp4 后的原文，例如 s+0。

CR 使用正反向文本集合评价两端的语义跨度。Mono 和 CSM 使用一条固定正向锚点的相邻增量，Mono 阈值为 0.0001，CSM 取总体标准差。LPIPS 逐帧对照外部源片并平均全部五档。综合分为 CR × Mono / (1 + CSM + LPIPS)。静态属性使用 CLIP 的五个采样帧，波峰速度使用 ViCLIP 的八个有序帧并单列。动态组使用全帧 LPIPS，合理的波峰位移也会增加该值。输出包括 scores.csv、per_level.csv 和 protocol.json。

## Gemini VLM 评测

使用 Python 3.11 或以上版本。按 [清单示例](vlm/manifest.example.json) 填写外部源视频及五档输出路径。先运行离线检查。正式评分时通过环境变量 GEMINI_API_KEY 提供凭据，并显式指定模型。

```bash
pip install -r vlm/requirements.txt
python vlm/gemini_tv2v_eval.py --manifest /path/to/manifest.json --dry-run
python vlm/gemini_tv2v_eval.py --manifest /path/to/manifest.json --out-dir results/vlm --model gemini-2.5-flash --num-frames 3 --resume
```

每个时间点提交源片和五档各一张图，对指令遵循、主体身份保持、背景一致性、强度递进及源片保持分别打 0–5 分。overall_4 汇总前四项，源片保持单列。静帧评分对于速度变化仅提供有限证据。

清单中的相对路径从清单所在目录解析。模型生成的零档设为 `zero_is_source_copy: false`；若直接复制源片作为零档，应如实标记，评测会在源片保持项中排除这份副本。使用同一输入与协议中断续跑时保留原输出目录及 `--resume` 参数。

## 输出文件速查

| 文件 | 内容 |
|---|---|
| `quantitative/scores.csv`（输出目录内为 `scores.csv`） | 每个样本一行，含组名、静态或动态类别、四项量化指标和 Overall。静态与动态的编码器不同，分别汇总。 |
| `per_level.csv` | 每个档位一行。A 是固定锚点匹配分，P、N 是正向、反向文本集合的平均匹配分，LPIPS 是相对源片的距离。 |
| 量化 `protocol.json` | 每组所用文本、语义采样帧索引、LPIPS 帧数和单调性阈值。 |
| VLM `scores.csv` | 每个样本的有效时间点数、五项平均分及 overall_4。 |
| VLM `scores.jsonl` | 每个时间点的帧索引、分项得分、理由及响应记录。 |
| VLM `protocol.json` | 模型、采样配置及视频、清单和评分脚本的哈希。 |
