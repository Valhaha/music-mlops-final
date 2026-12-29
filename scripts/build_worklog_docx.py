# ============================================================
# build_worklog_docx.py —— 生成期末專題 Word 版工作日誌
# ============================================================
# 對齊期中 D:\hw\database project\C113151114 工作日誌.docx 的清晰排版：
#   第 1 頁：封面頁（標題 / 專題名稱 / 學生學號姓名 / 驗收日期）
#   第 2~8 頁：7 天開發紀錄，每日一頁
# ------------------------------------------------------------

import shutil
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Pt, RGBColor, Inches

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MD_PATH = PROJECT_ROOT / "工作日誌.md"
OUT_MAIN = Path(r"D:\downloads\C113151114_期末專題工作日誌.docx")
OUT_COPY = PROJECT_ROOT / "C113151114_期末專題工作日誌.docx"

NAVY = RGBColor(0x1B, 0x36, 0x5D)
ACCENT = RGBColor(0x2B, 0x6C, 0xB0)
DARK = RGBColor(0x22, 0x22, 0x22)
MUTED = RGBColor(0x55, 0x55, 0x55)

FONT_NAME = "Microsoft JhengHei"


def set_run_font(run, size: int, bold: bool = False, color: RGBColor = DARK):
    run.font.name = FONT_NAME
    run.font.size = Pt(size)
    run.bold = bold
    run.font.color.rgb = color


def parse_md_entries(md_text: str) -> list[tuple[str, list[str]]]:
    sections = md_text.split("\n---\n")
    entries: list[tuple[str, list[str]]] = []
    for sec in sections[1:]:
        lines = [ln.rstrip() for ln in sec.strip().splitlines() if ln.strip()]
        if not lines:
            continue
        heading = lines[0].lstrip("#").strip()
        body = lines[1:]
        entries.append((heading, body))
    return entries


def build_docx() -> None:
    md_text = MD_PATH.read_text(encoding="utf-8")
    entries = parse_md_entries(md_text)

    doc = Document()

    # 頁面邊界
    for s in doc.sections:
        s.top_margin = Inches(0.85)
        s.bottom_margin = Inches(0.85)
        s.left_margin = Inches(0.9)
        s.right_margin = Inches(0.9)

    # ===== 第 1 頁：封面 =====
    for _ in range(5):
        doc.add_paragraph()

    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p_title.add_run("期末專題工作日誌")
    set_run_font(r, 30, bold=True, color=NAVY)

    doc.add_paragraph()

    p_sub = doc.add_paragraph()
    p_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p_sub.add_run("專題名稱：智慧音樂搜尋、推薦與曲風分類 MLOps 系統")
    set_run_font(r, 15, bold=True, color=ACCENT)

    p_tech = doc.add_paragraph()
    p_tech.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p_tech.add_run("（Render PostgreSQL + FastAPI + Qdrant Cloud + MLflow + Docker + BentoML）")
    set_run_font(r, 11.5, color=MUTED)

    for _ in range(4):
        doc.add_paragraph()

    meta_lines = [
        "學生：C113151114 馬嘉駿",
        "展示範圍：Chapter 7、Chapter 8、Chapter 9",
        "驗收日期：116 年 1 月 5 日 第 5~7 節",
        "紀錄期間：2026/12/23 ～ 2026/12/29",
    ]
    for line in meta_lines:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(8)
        r = p.add_run(line)
        set_run_font(r, 13, bold=False, color=DARK)

    # ===== 第 2~8 頁：每日紀錄 =====
    for heading, body_lines in entries:
        doc.add_page_break()

        p_h = doc.add_paragraph()
        p_h.paragraph_format.space_after = Pt(12)
        r_h = p_h.add_run(heading)
        set_run_font(r_h, 16, bold=True, color=NAVY)

        for raw in body_lines:
            stripped = raw.strip()
            if stripped.startswith("**") and stripped.endswith("**") and "：" not in stripped:
                p = doc.add_paragraph()
                p.paragraph_format.space_before = Pt(10)
                p.paragraph_format.space_after = Pt(4)
                r = p.add_run(stripped.strip("*"))
                set_run_font(r, 12.5, bold=True, color=ACCENT)
            elif stripped.startswith("**") and "**：" in stripped:
                label, rest = stripped.split("**：", 1)
                p = doc.add_paragraph()
                p.paragraph_format.space_before = Pt(10)
                p.paragraph_format.space_after = Pt(4)
                r1 = p.add_run(label.strip("*") + "：")
                set_run_font(r1, 12, bold=True, color=ACCENT)
                r2 = p.add_run(rest.replace("**", "").replace("`", ""))
                set_run_font(r2, 11.5, color=DARK)
            elif stripped.startswith("- "):
                content = stripped[2:].replace("**", "").replace("`", "")
                is_nested = raw.startswith("  -")
                p = doc.add_paragraph()
                p.paragraph_format.left_indent = Inches(0.5 if is_nested else 0.25)
                p.paragraph_format.space_after = Pt(4)
                bullet = "◦ " if is_nested else "• "
                r = p.add_run(bullet + content)
                set_run_font(r, 11.5, color=DARK)
            elif stripped[0].isdigit() and ". " in stripped[:4]:
                content = stripped.replace("**", "").replace("`", "")
                p = doc.add_paragraph()
                p.paragraph_format.left_indent = Inches(0.25)
                p.paragraph_format.space_after = Pt(4)
                r = p.add_run(content)
                set_run_font(r, 11.5, color=DARK)
            else:
                p = doc.add_paragraph()
                p.paragraph_format.space_after = Pt(4)
                r = p.add_run(stripped.replace("**", "").replace("`", ""))
                set_run_font(r, 11.5, color=DARK)

    OUT_MAIN.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUT_MAIN)
    shutil.copy2(OUT_MAIN, OUT_COPY)
    print(f"[DONE] 已生成 Word 工作日誌：\n  - {OUT_MAIN}\n  - {OUT_COPY}")


if __name__ == "__main__":
    build_docx()
