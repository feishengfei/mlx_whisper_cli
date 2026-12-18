#!/usr/bin/env python3
"""
batch_whisper_wrapper.py
用法示例：
# 递归单个目录，默认后缀 mp4
python3 batch_whisper_wrapper.py /path/to/videos -l zh -f srt

# 多个目录递归，指定后缀 mkv
python3 batch_whisper_wrapper.py ~/video1 ~/video2 --postfix mkv -l en -f vtt

# 扫描wav音频
python3 batch_whisper_wrapper.py ~/audios --postfix wav -l zh -f json

Wrapper职责：
1.接收一个或多个目录作为位置参数；
2.递归 rglob 扫描指定后缀文件；
3.收集文件列表；
4.其余全部参数打包透传给 mlx_whisper_cli.batch_process_files
"""
import argparse
from pathlib import Path
from mlx_whisper_cli import batch_process_files, DEFAULT_MODEL_DIR

def main():
    parser = argparse.ArgumentParser(
        description="Wrapper：传入一个/多个目录，递归扫描指定后缀媒体，批量转写",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    # 位置参数：一个或多个目录
    parser.add_argument(
        "directories",
        nargs="+",
        help="一个或者多个目标目录，会递归扫描子文件夹"
    )

    # wrapper专属参数
    parser.add_argument(
        "--postfix",
        default="mp4",
        help="文件后缀，不带点，如 mp4/mkv/wav/mp3/m4a"
    )

    # -------- 全部透传给底层CLI的参数 --------
    parser.add_argument("-m", "--model-dir", default=DEFAULT_MODEL_DIR, help="mlx‑whisper本地HF模型目录")
    parser.add_argument("-f", "--out-format",
                        choices=["txt", "srt", "vtt", "json", "lrc"],
                        default="srt", help="输出字幕格式")
    parser.add_argument("-l", "--language",
                        choices=["auto", "zh", "en", "ja", "ko"],
                        default="zh", help="语言hint；auto自动检测")
    parser.add_argument("--word-timestamps", action="store_true", default=True)
    parser.add_argument("--no-word-timestamps", dest="word_timestamps", action="store_false")
    parser.add_argument("--verbose", action="store_true", default=False)
    parser.add_argument("--no-split-subtitle", action="store_true", default=False,
                        help="关闭自动字幕切分，输出原始ASR segment，调试用")
    parser.add_argument("--lrc-title", default="")
    parser.add_argument("--lrc-artist", default="")
    parser.add_argument("--lrc-album", default="")
    parser.add_argument("--lrc-by", default="MLX‑Whisper‑CLI")
    parser.add_argument(
        "-p", "--previous",
        action="store_true",
        default=False,
        help="开启 condition_on_previous_text(默认关闭False，带上此参数为True；长音频易引发文本幻觉重复)"
    )

    args = parser.parse_args()

    # 1.校验输入目录
    dir_paths: list[Path] = []
    for d_str in args.directories:
        p = Path(d_str).expanduser().resolve()
        if not p.is_dir():
            raise SystemExit(f"❌ 不是有效目录: {p}")
        dir_paths.append(p)

    suffix = args.postfix.strip().lower()
    glob_pattern = f"**/*.{suffix}"

    # 2.多目录递归收集文件
    all_files: list[Path] = []
    for scan_dir in dir_paths:
        print(f"\n🔍递归扫描目录：{scan_dir.resolve()}  pattern={glob_pattern}")
        items = scan_dir.rglob(glob_pattern)
        for item in items:
            if item.is_file():
                all_files.append(item)

    if not all_files:
        print("⚠️ 所有目录下没有匹配到任何文件，直接退出。")
        return

    print(f"\n✅ 一共收集到 {len(all_files)} 个待处理文件：")
    for f in all_files:
        print(f"   {f}")

    # 校验模型目录（和原cli保持一致）
    model_path = Path(args.model_dir)
    if not model_path.is_dir():
        raise NotADirectoryError(f"模型目录不存在：{model_path}")
    config_json = model_path / "config.json"
    if not config_json.exists():
        raise FileNotFoundError(f"模型目录缺少config.json，请检查：{config_json}")

    # 把所有业务参数打包，解包传给底层函数
    kwargs = dict(
        model_dir=model_path,
        out_format=args.out_format,
        language=args.language,
        word_timestamps=args.word_timestamps,
        verbose=args.verbose,
        no_split_subtitle=args.no_split_subtitle,
        condition_on_previous_text=args.previous,
        lrc_title=args.lrc_title,
        lrc_artist=args.lrc_artist,
        lrc_album=args.lrc_album,
        lrc_by=args.lrc_by
    )

    success_count, fail_count = batch_process_files(file_list=all_files,** kwargs)

    print(f"\n{'='*70}")
    print(f"🏁Wrapper批量全部结束；成功：{success_count} 个，失败：{fail_count} 个")
    print(f"{'='*70}")
    if fail_count > 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
