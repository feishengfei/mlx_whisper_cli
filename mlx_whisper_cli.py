#!/usr/bin/env python3
"""
MLX‑Whisper Single File CLI
Apple Silicon Mac only, MLX‑Whisper backend
输出字幕格式：txt / srt / vtt / json / lrc
✅支持视频mp4/mov/mkv（依赖系统已安装ffmpeg），自动提取音频临时wav
支持 word‑timestamps 单词粒度时间戳；自动字幕切分
✅支持批量传入多个音频/视频文件逐个处理
✅新增后置合并连续相同文本片段；新增短碎片降噪
"""
import argparse
import json
import tempfile
import subprocess
import gc
from pathlib import Path
import soundfile as sf
import mlx.core as mx
from mlx_whisper import transcribe

# 幻觉抑制硬编码参数（暂不暴露CLI，如需调参修改此处）
COMPRESSION_RATIO_THRESHOLD = 2.4
NO_SPEECH_THRESHOLD = 0.6
LOGPROB_THRESHOLD = -1.0

# ==== 短重复碎片过滤 ====
FILTER_SHORT_DUPLICATE_ENABLE = True
SHORT_DUP_MIN_DUR = 0.40        # 小于该时长才判定为候选短碎片
SHORT_DUP_MAX_GAP = 0.40        # 和上一条的间隙小于该值才触发过滤
DEBUG_SHORT_DUP_LOG = True     # 调试打印开关，观察过滤行为

# ==== Buffer缓冲区合并连续完全相同文本（长短片段都生效） ====
BUFFER_MERGE_SAME_ENABLE = True
DEBUG_BUFFER_MERGE_LOG = False

# === MLX 内存缓存控制 ===
MLX_CACHE_LIMIT = int(1.2 * 1024 ** 3)   # Metal缓存上限1.2GB
MLX_CLEAR_AFTER_FILE = True             # 每个文件结束强制清理缓存

# ====================== 字幕常量（与comfyui节点保持完全一致） ==================
SUBTITLE_MAX_CHARS = 70
SUBTITLE_MAX_DURATION_S = 6.0
SUBTITLE_SPLIT_PUNCT = "，。！？；"
SUBTITLE_SPLIT_PUNCT_EN = ",.!?;"
TRIM_PUNCT_EXCEPT = "！？!?"

# 后置合并配置：切分完成后合并连续相同文本片段
MERGE_POST_CONSECUTIVE_SAME = True
POST_MERGE_MAX_GAP = 0.8   # 两段之间间隙大于该秒数，即使文本相同也不合并

# 短碎片降噪配置
DENOISE_MIN_DUR = 0.25
DENOISE_MAX_GAP = 0.25

# 默认本地模型目录
#DEFAULT_MODEL_DIR = "/Users/felix/mlx/whisper-large-v3-turbo"
DEFAULT_MODEL_DIR = "/Users/felix/mlx/whisper-large-v3-mlx"

# 支持的视频后缀，ffmpeg提取音频
VIDEO_SUFFIXES = {".mp4", ".mov", ".mkv", ".avi", ".flv", ".webm"}
# 原生支持音频后缀
AUDIO_SUFFIXES = {".wav", ".mp3", ".m4a", ".flac"}
ALL_SUPPORTED = VIDEO_SUFFIXES.union(AUDIO_SUFFIXES)


def filter_zero_empty_segments(seg_list):
    """
    剔除零时长、strip后为空文本的seg，防止插入相同文本片段中间打断缓冲区合并逻辑
    """
    out = []
    for seg in seg_list:
        dur = seg["end"] - seg["start"]
        txt = seg["text"].strip()
        if dur < 1e-3 or len(txt) == 0:
            continue
        out.append(seg)
    return out


def filter_short_duplicate_fragments(seg_list,
                                     enable: bool,
                                     min_dur: float,
                                     max_gap: float):
    """
    过滤：连续、文本完全相同、时间极短的副本碎片
    逻辑：
        1. 当前seg时长 < min_dur
        2. 和上一条输出seg的text.strip()完全一致
        3. 当前start - 上一条end <= max_gap
        → 丢弃当前这个短重复碎片，保留第一条
    """
    if not enable:
        return seg_list
    if not seg_list:
        return []
    total_in = len(seg_list)
    dropped_cnt = 0
    out = []
    for seg in seg_list:
        s = seg["start"]
        e = seg["end"]
        txt = seg["text"].strip()
        dur = e - s
        if out:
            last = out[-1]
            last_txt = last["text"].strip()
            gap = s - last["end"]
            if dur < min_dur and txt == last_txt and gap <= max_gap:
                if DEBUG_SHORT_DUP_LOG:
                    print(f"[ShortDup DEBUG] DROP dup fragment | start={s:.2f} end={e:.2f} dur={dur:.2f} gap={gap:.2f} text={repr(txt)}")
                dropped_cnt += 1
                continue
        out.append(seg)
    if DEBUG_SHORT_DUP_LOG:
        print(f"[ShortDup STAT] in={total_in}, dropped_dup={dropped_cnt}, out={len(out)}")
    return out


def buffer_merge_same_text(seg_list, enable: bool):
    """
    缓冲区合并连续完全相同文本片段：
    - 文本strip相同就持续压入buffer，不输出
    - 遇到文本不一样，把buffer合并成单条输出：start取buffer第一条，end取buffer最后一条
    - 循环结束，刷出剩余buffer
    """
    if not enable:
        return seg_list
    if not seg_list:
        return []
    output = []
    buf = []  # 缓冲区，存放连续文本相同的seg

    def flush_buffer():
        nonlocal output
        if not buf:
            return
        first = buf[0]
        last = buf[-1]
        merged = {
            "start": first["start"],
            "end": last["end"],
            "text": first["text"]
        }
        if DEBUG_BUFFER_MERGE_LOG:
            print(f"[BufferMerge] flush count={len(buf)} | start={merged['start']:.2f} end={merged['end']:.2f} text={repr(merged['text'])}")
        output.append(merged)
        buf.clear()

    for seg in seg_list:
        current_txt = seg["text"].strip()
        if not buf:
            buf.append(seg)
        else:
            buf_head_txt = buf[0]["text"].strip()
            if current_txt == buf_head_txt:
                buf.append(seg)
            else:
                flush_buffer()
                buf.append(seg)
    # 循环结束刷剩余
    flush_buffer()
    return output


def check_ffmpeg_available() -> bool:
    """检查系统PATH是否存在ffmpeg"""
    try:
        subprocess.run(
            ["ffmpeg", "-version"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True
        )
        return True
    except (subprocess.CalledProcessError, FileNotFoundError):
        return False


def extract_audio_from_video(video_path: Path, out_wav: Path):
    """
    ffmpeg提取视频中的音频，输出16000Hz 单声道wav，whisper标准输入
    """
    cmd = [
        "ffmpeg",
        "-y",  # 覆盖输出，不交互询问
        "-i", str(video_path),
        "-vn",  # 关闭视频流，只输出音频
        "-acodec", "pcm_s16le",
        "-ar", "16000",  # 采样率16k
        "-ac", "1",  # 单声道
        str(out_wav)
    ]
    print(f"📽️  ffmpeg提取音频 → {out_wav.name}")
    result = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"ffmpeg提取音频失败!\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
        )


def split_by_text_ratio_interpolate(seg_items, max_chars: int, max_dur: float, puncts: str):
    out = []
    for seg in seg_items:
        if isinstance(seg, dict):
            seg_start = seg.get("start", 0.0)
            seg_end = seg.get("end", 0.0)
            full_text = seg.get("text", "").strip()
        else:
            seg_start = getattr(seg, "start", 0.0)
            seg_end = getattr(seg, "end", 0.0)
            full_text = getattr(seg, "text", "").strip()
        seg_total_dur = seg_end - seg_start
        if not full_text or seg_total_dur <= 1e-6:
            out.append({"start": seg_start, "end": seg_end, "text": full_text})
            continue
        pieces = []
        pos = 0
        text_len = len(full_text)
        while pos < text_len:
            end_pos = pos + max_chars
            if end_pos < text_len:
                space_idx = full_text.rfind(" ", pos, end_pos)
                if space_idx > pos:
                    end_pos = space_idx + 1
            chunk = full_text[pos:end_pos].strip()
            if chunk:
                pieces.append(chunk)
            pos = end_pos
        if len(pieces) == 0:
            out.append({"start": seg_start, "end": seg_end, "text": full_text})
            continue
        total_char = sum(len(p) for p in pieces)
        cur_t = seg_start
        for piece in pieces:
            char_cnt = len(piece)
            ratio = char_cnt / total_char
            piece_dur = seg_total_dur * ratio
            p_end = cur_t + piece_dur
            out.append({"start": cur_t, "end": p_end, "text": piece})
            cur_t = p_end
    return out


def denoise_overlap_fragments(seg_list, min_dur: float = 0.25, max_gap: float = 0.25):
    """
    降噪：吃掉whisper输出大量毫秒级重叠碎片段
    规则：片段时长<min_dur，且与上一条间隙<=max_gap，就合并文本，继承end时间；
    适合处理：一堆0.0x秒抖动碎片，文本不一定相同。
    """
    if not seg_list:
        return []
    res = []
    for seg in seg_list:
        s = seg["start"]
        e = seg["end"]
        txt = seg["text"]
        dur = e - s
        if not res:
            res.append({"start": s, "end": e, "text": txt})
            continue
        last = res[-1]
        gap = s - last["end"]
        if dur < min_dur and gap <= max_gap:
            last["end"] = e
            last["text"] = last["text"].strip() + " " + txt.strip()
        else:
            res.append({"start": s, "end": e, "text": txt})
    return res


def merge_post_process(seg_list, max_gap: float):
    """
    后置后处理：合并【连续、文本strip后完全一致、时间间隙小于max_gap】的片段
    后置模式：丢弃合并后片段的words字段；原始raw_whisper_segments会完整保存在json输出
    """
    if not seg_list:
        return []
    result = []
    for seg in seg_list:
        current_text = seg["text"].strip()
        current_start = seg["start"]
        current_end = seg["end"]
        if not result:
            result.append({
                "start": current_start,
                "end": current_end,
                "text": seg["text"],
            })
            continue
        last = result[-1]
        last_text = last["text"].strip()
        gap = current_start - last["end"]
        if last_text == current_text and gap <= max_gap:
            last["end"] = current_end
        else:
            result.append({
                "start": current_start,
                "end": current_end,
                "text": seg["text"],
            })
    return result


def format_timestamp(seconds: float) -> str:
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    sec = seconds % 60
    return f"{hours:02d}:{minutes:02d}:{sec:06.3f}".replace(".", ",")


def format_vtt_timestamp(seconds: float) -> str:
    return format_timestamp(seconds).replace(",", ".")


def format_lrc_timestamp(seconds: float) -> str:
    mm = int(seconds // 60)
    ss = seconds % 60
    return f"{mm:02d}:{ss:05.2f}"


def save_as_lrc(all_segments, output_path: Path, title: str = "", artist: str = "", album: str = "", lrc_by: str = ""):
    lrc_lines = []
    if title.strip():
        lrc_lines.append(f"[ti:{title.strip()}]")
    if artist.strip():
        lrc_lines.append(f"[ar:{artist.strip()}]")
    if album.strip():
        lrc_lines.append(f"[al:{album.strip()}]")
    if lrc_by.strip():
        lrc_lines.append(f"[by:{lrc_by.strip()}]")
    if lrc_lines:
        lrc_lines.append("")
    for seg in all_segments:
        seg_start = seg["start"]
        seg_end = seg["end"]
        seg_text = seg["text"].rstrip("%").strip()
        sub_lines = [ln.strip() for ln in seg_text.splitlines() if ln.strip()]
        if not sub_lines:
            continue
        dur_total = seg_end - seg_start
        line_cnt = len(sub_lines)
        if line_cnt == 1:
            t_str = format_lrc_timestamp(seg_start)
            lrc_lines.append(f"[{t_str}]{sub_lines[0]}")
        else:
            step = dur_total / line_cnt
            for idx, sub_text in enumerate(sub_lines):
                line_time = seg_start + step * idx
                t_str = format_lrc_timestamp(line_time)
                lrc_lines.append(f"[{t_str}]{sub_text}")
    lrc_content = "\n".join(lrc_lines)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(lrc_content)


def save_as_txt_merged(all_segments, output_path: Path):
    full_text = "\n".join(s["text"].strip() for s in all_segments)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(full_text)


def save_as_srt_merged(all_segments, output_path: Path):
    lines = []
    for idx, seg in enumerate(all_segments, start=1):
        s = format_timestamp(seg["start"])
        e = format_timestamp(seg["end"])
        lines.append(f"{idx}\n{s} --> {e}\n{seg['text'].strip()}\n")
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def save_as_vtt_merged(all_segments, output_path: Path):
    lines = ["WEBVTT", ""]
    for idx, seg in enumerate(all_segments, start=1):
        s = format_vtt_timestamp(seg["start"])
        e = format_vtt_timestamp(seg["end"])
        lines.append(f"{idx}\n{s} --> {e}\n{seg['text'].strip()}\n")
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def save_as_json_merged(raw_whisper_result, processed_segments, output_path: Path):
    payload = {
        "full_text": raw_whisper_result.get("text", "").strip(),
        "segments": processed_segments,
        "raw_whisper_segments": raw_whisper_result.get("segments", [])
    }
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def process_single_file(
    model_dir: str,
    audio_file: Path,
    out_format: str,
    language: str,
    word_timestamps: bool,
    verbose: bool,
    lrc_title: str,
    lrc_artist: str,
    lrc_album: str,
    lrc_by: str,
    no_split_subtitle: bool,
    condition_on_previous_text: bool
) -> Path:
    print(f"\n{'='*60}")
    print(f"🎵 处理输入文件: {audio_file.resolve()}")
    print(f"{'='*60}")
    if not audio_file.is_file():
        raise FileNotFoundError(f"文件不存在: {audio_file}")
    suffix = audio_file.suffix.lower()
    if suffix not in ALL_SUPPORTED:
        raise RuntimeError(f"不支持的文件后缀 {suffix}；支持音频{list(AUDIO_SUFFIXES)} 视频{list(VIDEO_SUFFIXES)}")
    original_stem = audio_file.stem
    original_parent = audio_file.parent
    work_audio_path: Path
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_dir = Path(tmpdir)
        if suffix in VIDEO_SUFFIXES:
            if not check_ffmpeg_available():
                raise RuntimeError("检测不到ffmpeg！解析视频需要系统安装ffmpeg并加入PATH")
            temp_wav = tmp_dir / "extracted_audio.wav"
            extract_audio_from_video(audio_file, temp_wav)
            work_audio_path = temp_wav
        else:
            work_audio_path = audio_file
        info_obj = sf.info(str(work_audio_path))
        dur = info_obj.duration
        print(f"⏱️ 媒体总时长 = {dur:.2f}s")
        lang_arg = None if language == "auto" else language
        print(
            f"🔧 调用mlx‑whisper推理，"
            f"word_timestamps={word_timestamps}, "
            f"condition_on_previous_text={condition_on_previous_text}, "
            f"compression_ratio_threshold={COMPRESSION_RATIO_THRESHOLD}, "
            f"no_speech_threshold={NO_SPEECH_THRESHOLD}, "
            f"logprob_threshold={LOGPROB_THRESHOLD}"
        )
        mx.set_cache_limit(MLX_CACHE_LIMIT)
        result = None
        try:
            result = transcribe(
                audio=str(work_audio_path),
                path_or_hf_repo=model_dir,
                word_timestamps=word_timestamps,
                language=lang_arg,
                verbose=verbose,
                condition_on_previous_text=condition_on_previous_text,
                compression_ratio_threshold=COMPRESSION_RATIO_THRESHOLD,
                no_speech_threshold=NO_SPEECH_THRESHOLD,
                logprob_threshold=LOGPROB_THRESHOLD
            )
        finally:
            if MLX_CLEAR_AFTER_FILE:
                gc.collect()
                mx.clear_cache()
                print(f"📊 MLX内存统计 | Active:{mx.get_active_memory()/1e9:.2f}GB "
                      f"Cache:{mx.get_cache_memory()/1e9:.2f}GB "
                      f"Peak:{mx.get_peak_memory()/1e9:.2f}GB")
        raw_segments = result.get("segments", [])
        if not no_split_subtitle:
            all_punct = SUBTITLE_SPLIT_PUNCT + SUBTITLE_SPLIT_PUNCT_EN
            local_segs = split_by_text_ratio_interpolate(
                raw_segments,
                max_chars=SUBTITLE_MAX_CHARS,
                max_dur=SUBTITLE_MAX_DURATION_S,
                puncts=all_punct
            )
            # 新增：剔除零时长、空文本碎片，保证数组相邻关系真实有效
            local_segs = filter_zero_empty_segments(local_segs)
            # 1.基础毛刺降噪
            local_segs = denoise_overlap_fragments(local_segs, min_dur=DENOISE_MIN_DUR, max_gap=DENOISE_MAX_GAP)
            # 2.丢弃极短重复副本碎片
            local_segs = filter_short_duplicate_fragments(
                local_segs,
                enable=FILTER_SHORT_DUPLICATE_ENABLE,
                min_dur=SHORT_DUP_MIN_DUR,
                max_gap=SHORT_DUP_MAX_GAP
            )
            # 3.缓冲区合并【数组直接相邻、文本完全相同】多条seg，取首条start、末条end
            local_segs = buffer_merge_same_text(local_segs, enable=BUFFER_MERGE_SAME_ENABLE)
            # 4.原有合并逻辑
            if MERGE_POST_CONSECUTIVE_SAME:
                all_segments = merge_post_process(local_segs, max_gap=POST_MERGE_MAX_GAP)
            else:
                all_segments = local_segs
        else:
            local_segs = []
            for seg in raw_segments:
                d = {
                    "start": seg.get("start", 0.0),
                    "end": seg.get("end", 0.0),
                    "text": seg.get("text", "").strip(),
                    "words": seg.get("words", [])
                }
                if d["text"]:
                    local_segs.append(d)
            all_segments = local_segs
        print(f"\n✅识别完成；有效字幕段：{len(all_segments)}")
    out_base = original_parent / original_stem
    if out_format == "txt":
        save_as_txt_merged(all_segments, Path(f"{out_base}.txt"))
    elif out_format == "srt":
        save_as_srt_merged(all_segments, Path(f"{out_base}.srt"))
    elif out_format == "vtt":
        save_as_vtt_merged(all_segments, Path(f"{out_base}.vtt"))
    elif out_format == "json":
        save_as_json_merged(result, all_segments, Path(f"{out_base}.json"))
    elif out_format == "lrc":
        save_as_lrc(
            all_segments,
            Path(f"{out_base}.lrc"),
            title=lrc_title,
            artist=lrc_artist,
            album=lrc_album,
            lrc_by=lrc_by
        )
    else:
        raise ValueError(f"不支持输出格式 {out_format}")
    final_out = Path(f"{out_base}.{out_format}")
    print(f"📄输出字幕文件: {final_out.resolve()}")
    return final_out


def batch_process_files(
    file_list,
    model_dir,
    out_format,
    language,
    word_timestamps,
    verbose,
    no_split_subtitle,
    condition_on_previous_text: bool,
    lrc_title="",
    lrc_artist="",
    lrc_album="",
    lrc_by="MLX‑Whisper‑CLI"
):
    """
    供外部wrapper导入调用
    file_list: list[Path|str] 文件路径列表
    返回 (success_count, fail_count)
    """
    success_count = 0
    fail_count = 0
    for file_item in file_list:
        audio_path = Path(file_item).expanduser().resolve()
        try:
            process_single_file(
                model_dir=str(model_dir),
                audio_file=audio_path,
                out_format=out_format,
                language=language,
                word_timestamps=word_timestamps,
                verbose=verbose,
                lrc_title=lrc_title,
                lrc_artist=lrc_artist,
                lrc_album=lrc_album,
                lrc_by=lrc_by,
                no_split_subtitle=no_split_subtitle,
                condition_on_previous_text=condition_on_previous_text
            )
            success_count += 1
        except Exception as e:
            print(f"\n❌ 文件处理失败 [{audio_path.name}] : {str(e)}")
            import traceback
            traceback.print_exc()
            fail_count += 1
    return success_count, fail_count


def main():
    parser = argparse.ArgumentParser(
        description="MLX‑Whisper CLI：本地ASR听写音频/视频（Apple Silicon only，视频依赖ffmpeg）；支持批量多个文件",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "audio_files",
        nargs="+",
        help="一个或多个输入音频/视频文件路径；支持wav/mp3/m4a；mp4/mov/mkv(需要ffmpeg)"
    )
    parser.add_argument(
        "-m", "--model-dir",
        default=DEFAULT_MODEL_DIR,
        help="mlx‑whisper本地HF模型目录"
    )
    parser.add_argument(
        "-f", "--out-format",
        choices=["txt", "srt", "vtt", "json", "lrc"],
        default="srt",
        help="输出字幕格式"
    )
    parser.add_argument(
        "-l", "--language",
        choices=["auto", "zh", "en", "ja", "ko"],
        default="zh",
        help="语言hint；auto自动检测"
    )
    parser.add_argument(
        "--word-timestamps",
        action="store_true",
        default=True,
        help="开启单词级时间戳，仅json输出保存words数组"
    )
    parser.add_argument(
        "--no-word-timestamps",
        dest="word_timestamps",
        action="store_false",
        help="关闭单词粒度时间戳"
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        default=False,
        help="打印mlx‑whisper内部详细日志"
    )
    parser.add_argument(
        "--no-split-subtitle",
        action="store_true",
        default=False,
        help="关闭自动字幕切分，输出原始ASR segment，调试用；同时跳过后置合并、降噪逻辑"
    )
    parser.add_argument(
        "-p", "--previous",
        action="store_true",
        default=False,
        help="开启 condition_on_previous_text(默认关闭False，带上此参数为True；长音频易引发文本幻觉重复)"
    )
    # LRC元标签
    parser.add_argument("--lrc-title", default="", help="LRC ti标题标签，仅‑‑out‑format=lrc生效")
    parser.add_argument("--lrc-artist", default="", help="LRC ar艺术家标签")
    parser.add_argument("--lrc-album", default="", help="LRC al专辑标签")
    parser.add_argument("--lrc-by", default="MLX‑Whisper‑CLI", help="LRC by生成工具标识")

    args = parser.parse_args()

    print(f"🚀 MLX‑Whisper CLI；共 {len(args.audio_files)} 个待处理文件")
    print(f"🔧 使用模型目录: {args.model_dir}")
    print(f"🔧 condition_on_previous_text = {args.previous}")
    if not args.no_split_subtitle:
        print(f"✂️ 字幕自动切分开启 max_chars={SUBTITLE_MAX_CHARS}, max_dur={SUBTITLE_MAX_DURATION_S}s")
        print(f"🔗 后置合并连续相同片段开启，最大间隙 {POST_MERGE_MAX_GAP}s，碎片降噪 min_dur={DENOISE_MIN_DUR}")
    else:
        print(f"⚠️ 字幕自动切分已关闭，输出原始segments，跳过后置合并与降噪")

    model_path = Path(args.model_dir)
    if not model_path.is_dir():
        raise NotADirectoryError(f"模型目录不存在：{model_path}")
    config_json = model_path / "config.json"
    if not config_json.exists():
        raise FileNotFoundError(f"模型目录缺少config.json，请检查：{config_json}")

    success_count, fail_count = batch_process_files(
        file_list=args.audio_files,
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

    print(f"\n{'='*70}")
    print(f"🏁批量任务结束；成功：{success_count} 个，失败：{fail_count} 个")
    print(f"{'='*70}")
    if fail_count > 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
