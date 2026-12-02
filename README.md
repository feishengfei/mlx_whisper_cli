# mlx‑whisper‑cli
> Apple Silicon Mac 专用，基于 `mlx‑whisper` 的本地语音转字幕命令行工具。
> - 支持音频/视频输入，自动提取视频音频；
> - 内置字幕智能切分、英文单词边界保护、毫秒碎片降噪、重复文本片段合并；
> - 支持输出 `srt / vtt / txt / json / lrc`；
> - 两种运行模式：①直接传入媒体文件；②`batch_whisper_wrapper.py`递归扫描一个/多个目录批量处理。

## 依赖安装
```bash
pip install mlx‑whisper soundfile
```
> 视频文件处理需要系统安装 `ffmpeg`，并且加入PATH。

## 文件清单
```
├── mlx_whisper_cli.py        # 核心CLI，可直接运行，也支持import导入调用
├── batch_whisper_wrapper.py  # 包装脚本：目录递归扫描批量处理
└── README.md
```

## mlx_whisper_cli.py 直接调用（传入文件）
### 帮助
```bash
python3 mlx_whisper_cli.py -h
```

### 参数说明
```
positional arguments:
  audio_files           一个或多个音频/视频文件路径

options:
  -h, --help            show this help message and exit
  -m, --model-dir MODEL_DIR
                        mlx‑whisper本地HF模型目录，默认 /Users/felix/mlx/whisper‑large‑v3‑turbo
  -f, --out-format {txt,srt,vtt,json,lrc}
                        输出字幕格式，默认 srt
  -l, --language {auto,zh,en,ja,ko}
                        语言hint；auto自动检测
  --word‑timestamps     开启单词级时间戳（仅json输出保存words数组，默认开启）
  --no‑word‑timestamps  关闭单词粒度时间戳
  --verbose             打印mlx‑whisper内部详细日志
  --no‑split‑subtitle   关闭自动字幕切分；同时关闭降噪、重复片段合并，输出whisper原始segments，用于调试

LRC元标签参数（仅out‑format=lrc生效）:
  --lrc‑title           LRC ti标题
  --lrc‑artist          LRC ar艺术家
  --lrc‑album           LRC al专辑
  --lrc‑by              LRC by生成标识
```

### 使用示例
```bash
# 单个mkv视频，输出srt简体中文
python3 mlx_whisper_cli.py demo.mkv -l zh -f srt

# 多个媒体文件批量处理
python3 mlx_whisper_cli.py a.mp4 b.wav c.m4a -l en -f vtt

# 输出json，保留单词时间戳
python3 mlx_whisper_cli.py test.mp4 -l zh -f json

# 调试模式：关闭所有切分/降噪，输出原始识别segments
python3 mlx_whisper_cli.py demo.mkv --no-split-subtitle
```

### 内置字幕处理逻辑（非no‑split‑subtitle模式生效）
1. **`split_by_text_ratio_interpolate`**：字幕切分；英文优先按单词空格边界切分，避免单词从中间劈开；中文按字符切分。常量控制：
    - `SUBTITLE_MAX_CHARS = 70` 单条最大字符
    - `SUBTITLE_MAX_DURATION_S = 6.0` 单条最大时长
2. **`denoise_overlap_fragments` 碎片降噪**：合并时长很短、时间紧贴的毫秒抖动碎片，文本直接拼接。
    - `DENOISE_MIN_DUR = 0.25`；`DENOISE_MAX_GAP = 0.25`
3. **`merge_post_process` 重复文本合并**：连续、strip后文本完全相同、间隙小于阈值的片段合并时间区间。
    - `MERGE_POST_CONSECUTIVE_SAME = True`；`POST_MERGE_MAX_GAP = 0.8`

> 如果遇到真实极短人声被误合并，可以调大 `DENOISE_MIN_DUR`；不需要自动合并重复片段设置 `MERGE_POST_CONSECUTIVE_SAME = False`。

## batch_whisper_wrapper.py 目录递归批量处理
> 职责：只做目录扫描收集文件，**转写全部复用 mlx_whisper_cli.py 的业务逻辑**。
> - 位置参数接收**一个或者多个目录**；
> - 递归遍历子目录；
> - `--postfix` 指定文件后缀，不带`.`，默认值`mp4`；
> - 其余参数全部透传给底层CLI。

### 帮助
```bash
python3 batch_whisper_wrapper.py -h
```

### 示例
```bash
# 递归扫描单个目录，默认后缀mp4，输出srt，中文识别
python3 batch_whisper_wrapper.py ~/Videos -l zh -f srt

# 多个目录同时扫描，指定后缀 mkv，英文输出vtt
python3 batch_whisper_wrapper.py ~/video1 ~/video2 --postfix mkv -l en -f vtt

# 扫描音频wav文件，输出json
python3 batch_whisper_wrapper.py ~/audios --postfix wav -l zh -f json
```

## 作为Python库导入调用
### 直接批量处理文件列表
```python
from mlx_whisper_cli import batch_process_files
from pathlib import Path

file_list = [
    Path("./video1.mp4"),
    Path("./audio.wav")
]

succ, fail = batch_process_files(
    file_list=file_list,
    model_dir="/Users/felix/mlx/whisper-large-v3-turbo",
    out_format="srt",
    language="zh",
    word_timestamps=True,
    verbose=False,
    no_split_subtitle=False
)
print(f"成功 {succ}, 失败 {fail}")
```

## 输出行为说明
1. 输出字幕与输入媒体**同目录，同名不同后缀**；
2. 视频输入会在临时目录提取wav音频，处理结束自动删除临时文件；
3. `json`输出字段说明：
    - `full_text`：全部识别文本；
    - `segments`：经过切分、降噪、合并处理之后的字幕片段；
    - `raw_whisper_segments`：whisper原始输出segments，用于排查问题。

## 常见问题
1. **ffmpeg not found**：mac执行`brew install ffmpeg`安装。
2. **模型目录报错**：确认`model‑dir`指向mlx格式whisper模型，目录内必须包含`config.json`。
3. 文件名包含空格、中文：脚本全部使用`Path.expanduser().resolve()`处理，直接传入路径即可，不需要手动加引号。
4. Finder复制路径 / find命令批量获取文件：
    - shell脚本批量调用优先使用`find -print0 | xargs -0`；
    - 手动复制粘贴场景可以使用带单引号输出的find别名。

## 常量配置
打开`mlx_whisper_cli.py`头部常量区，可修改：
- 模型默认路径；
- 字幕最大字符、最大时长；
- 碎片降噪阈值；
- 重复文本合并开关与间隙阈值。
> 所有常量修改，对`mlx_whisper_cli.py`和`batch_whisper_wrapper.py`同时生效。
