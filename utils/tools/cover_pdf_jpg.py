#!/usr/bin/env python3
"""
批量 PDF→图像转换（pdf2image/Poppler 容错版）
✅ 支持 PNG/JPG 双格式
✅ 自动处理语法错误/结构树损坏
✅ 支持多进程并行 + 断点续传
✅ 对齐 MMLongBench-Doc 官方配置 (144 DPI + PNG)
"""

from pathlib import Path
from pdf2image import convert_from_path, pdfinfo_from_path
from concurrent.futures import ProcessPoolExecutor, as_completed
import os, sys, logging, traceback, json
from typing import List, Tuple, Literal

# ================== 🔧 配置 ==================
PDF_ROOT_DIR = "/storage/lcm_lab/sora/lab/embedding/MMLongEmbed/data/instruction/docs_sum/images"
OUTPUT_BASE_DIR = "/storage/lcm_lab/sora/lab/embedding/MMLongEmbed/data/instruction/docs_sum/images_jpg"

# 🎨 图像输出配置
IMAGE_FORMAT: Literal["png", "jpg"] = "png"  # 🔥 官方推荐: "png"
DPI = 144                                      # 🔥 MMLongBench-Doc 官方: 144 DPI
JPG_QUALITY = 95                               # 仅 JPG 有效: 1-100
PNG_COMPRESS_LEVEL = 6                         # 仅 PNG 有效: 0(无压缩)~9(最大压缩)

# ⚙️ 并行配置
MAX_WORKERS = 8          # 并行进程数
THREADS_PER_PDF = 4      # 单个 PDF 内部渲染线程数
PROGRESS_INTERVAL = 50   # 进度打印间隔
# ============================================

# 根据格式设置文件扩展名
FILE_EXT = IMAGE_FORMAT.lower()
if FILE_EXT not in ["png", "jpg", "jpeg"]:
    raise ValueError(f"Unsupported format: {IMAGE_FORMAT}")

LOG_FILE = Path(OUTPUT_BASE_DIR) / "conversion.log"
FAILED_FILE = Path(OUTPUT_BASE_DIR) / f"failed_pdfs_{FILE_EXT}.json"
Path(OUTPUT_BASE_DIR).mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] [%(process)d] %(message)s',
    handlers=[
        logging.FileHandler(LOG_FILE, mode='a', encoding='utf-8'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)


def find_all_pdfs(root_dir: Path) -> List[Path]:
    """递归查找所有 PDF 文件"""
    return [p for p in root_dir.rglob("*.pdf") if p.is_file()]


def convert_single_pdf(args: Tuple[Path, Path, int, str, dict]) -> Tuple[bool, str, int]:
    """
    单进程任务：转换一个 PDF 为图像
    
    Args:
        args: (pdf_path, output_base, dpi, image_format, config)
    
    Returns:
        (success: bool, message: str, page_count: int)
    """
    pdf_path, output_base, dpi, image_format, config = args
    file_ext = config['file_ext']
    jpg_quality = config.get('jpg_quality', 95)
    png_compress = config.get('png_compress_level', 6)
    
    try:
        pdf_stem = pdf_path.stem
        pdf_output_dir = output_base / pdf_stem
        
        # 🔥 断点续传：检查首尾页是否存在
        try:
            info = pdfinfo_from_path(pdf_path)
            total_pages = info["Pages"]
        except Exception:
            total_pages = None
        
        if total_pages is not None:
            first = pdf_output_dir / f"{pdf_stem}_page0001.{file_ext}"
            last = pdf_output_dir / f"{pdf_stem}_page{total_pages:04d}.{file_ext}"
            if first.exists() and last.exists() and first.stat().st_size > 0:
                return (True, f"⏭️  跳过: {pdf_path.name} ({total_pages} 页)", total_pages)
        
        pdf_output_dir.mkdir(parents=True, exist_ok=True)
        
        # 🚀 Poppler 核心转换
        # 注意: pdf2image 的 convert_from_path 不直接支持 png_compress_level
        # 所以 PNG 质量由 Poppler 默认控制，通常已足够好
        convert_kwargs = {
            'pdf_path': pdf_path,
            'dpi': dpi,
            'output_folder': str(pdf_output_dir),
            'fmt': image_format,
            'output_file': f"{pdf_stem}_page",
            'thread_count': THREADS_PER_PDF,
            'paths_only': True,
            'use_pdftocairo': True,  # 更稳定的后端
        }
        
        # JPG 特有参数
        if image_format.lower() == "jpg":
            convert_kwargs['jpegopt'] = {'quality': jpg_quality}
        
        images = convert_from_path(**convert_kwargs)
        
        # 重命名/统一文件命名
        converted_count = 0
        for i, img_path in enumerate(images, 1):
            src = Path(img_path)
            dst = pdf_output_dir / f"{pdf_stem}_page{i:04d}.{file_ext}"
            if not dst.exists() and src.exists():
                src.rename(dst)
            converted_count += 1
            
        return (True, f"✅ {pdf_path.name}: {converted_count} 页 [{image_format.upper()}]", converted_count)
        
    except Exception as e:
        error_msg = str(e)
        # 🔍 识别常见错误
        if any(kw in error_msg for kw in ["PDFPageNotAvailableError", "PDFSyntaxError", "syntax error"]):
            return (False, f"⚠️  {pdf_path.name}: 页面损坏/缺失 (跳过)", 0)
        elif "command not found" in error_msg or "poppler" in error_msg.lower():
            return (False, f"❌ {pdf_path.name}: 未安装 poppler-utils", 0)
        else:
            logger.debug(f"[{os.getpid()}] {traceback.format_exc()}")
            return (False, f"❌ {pdf_path.name}: {error_msg[:100]}", 0)


def main():
    pdf_root = Path(PDF_ROOT_DIR)
    output_base = Path(OUTPUT_BASE_DIR)
    
    if not pdf_root.exists():
        logger.error(f"❌ 目录不存在: {pdf_root}")
        return
    
    pdf_files = find_all_pdfs(pdf_root)
    total = len(pdf_files)
    if total == 0:
        logger.warning("⚠️  未找到 PDF 文件")
        return
    
    # 配置字典（传递给子进程）
    config = {
        'file_ext': FILE_EXT,
        'jpg_quality': JPG_QUALITY,
        'png_compress_level': PNG_COMPRESS_LEVEL,
    }
    
    logger.info("=" * 80)
    logger.info(f"🚀 PDF→{FILE_EXT.upper()} 转换 (pdf2image/Poppler)")
    logger.info(f"📂 输入: {pdf_root}")
    logger.info(f"📂 输出: {output_base}")
    logger.info(f"📊 PDF 总数: {total}")
    logger.info(f"🎨 格式: {IMAGE_FORMAT.upper()} | DPI: {DPI} | 进程: {MAX_WORKERS}")
    if IMAGE_FORMAT.lower() == "jpg":
        logger.info(f"🗜️  JPG 质量: {JPG_QUALITY}/100")
    else:
        logger.info(f"🗜️  PNG 压缩级别: {PNG_COMPRESS_LEVEL}/9")
    logger.info("=" * 80)
    
    tasks = [(pdf, output_base, DPI, IMAGE_FORMAT, config) for pdf in pdf_files]
    
    success = fail = skip = 0
    total_pages = 0
    failed_list = []
    
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(convert_single_pdf, t): t[0] for t in tasks}
        
        for idx, fut in enumerate(as_completed(futures), 1):
            pdf_path = futures[fut]
            try:
                ok, msg, pages = fut.result()
                if ok:
                    if "跳过" in msg:
                        skip += 1
                        if idx % PROGRESS_INTERVAL == 0:
                            logger.info(f"[{idx}/{total}] {msg}")
                    else:
                        success += 1
                        total_pages += pages
                        logger.info(f"[{idx}/{total}] {msg}")
                else:
                    fail += 1
                    failed_list.append({"path": str(pdf_path), "error": msg})
                    logger.warning(f"[{idx}/{total}] {msg}")
            except Exception as e:
                fail += 1
                failed_list.append({"path": str(pdf_path), "error": f"Task Exception: {e}"})
                logger.error(f"[{idx}/{total}] 任务异常 {pdf_path.name}: {e}")
            
            if idx % PROGRESS_INTERVAL == 0 or idx == total:
                pct = idx / total * 100
                logger.info(f"📊 {idx}/{total} ({pct:.1f}%) | ✅{success} ⏭️{skip} ❌{fail} | 📄{total_pages:,} 页")
    
    # 保存失败记录
    if failed_list:
        with open(FAILED_FILE, "w", encoding="utf-8") as f:
            json.dump(failed_list, f, ensure_ascii=False, indent=2)
        logger.info(f"📋 失败文件已记录: {FAILED_FILE} ({len(failed_list)} 个)")
    
    # 最终报告
    logger.info("\n" + "=" * 80)
    logger.info(f"🎉 转换完成! ✅{success} ⏭️{skip} ❌{fail}")
    logger.info(f"📄 累计转换: {total_pages:,} 页")
    logger.info(f"📂 输出目录: {output_base}")
    logger.info(f"📋 日志: {LOG_FILE}")
    if failed_list:
        logger.info(f"❌ 失败列表: {FAILED_FILE}")
    logger.info("=" * 80)


if __name__ == "__main__":
    main()