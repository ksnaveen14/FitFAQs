from pathlib import Path

def Audit_PyPDF():
    from pypdf import PdfReader

    for p in sorted(Path("data/OfficalNutritionGuidelines").glob("*.pdf")):
        try:
            reader = PdfReader(p)
            chars = [len((pg.extract_text() or "").strip()) for pg in reader.pages]
            empty = sum(c < 50 for c in chars)
            print(f"{p.name}: {len(chars)} pages, {empty} near-empty, avg {sum(chars)//max(len(chars),1)} chars/page")
        except Exception as e:
            print(f"Error reading {p.name}: {e}")
            continue
        # print(f"{p.name}")
def Audit_PyMuPDF():
    import pymupdf

    for p in sorted(Path("data/OfficalNutritionGuidelines").glob("*.pdf")):
        with pymupdf.open(p) as doc:
            chars = [len(pg.get_text().strip()) for pg in doc]
        empty = sum(c < 50 for c in chars)
        print(f"{p.name}: {len(chars)} pages, {empty} near-empty, avg {sum(chars)//max(len(chars),1)} chars/page")

# Audit_PyPDF()
Audit_PyMuPDF()