#!/usr/bin/env python3
"""Audit HARUSPEX Documentation PDF for formatting, pages, encoding, and cleanliness."""
import sys
import os

try:
    import pypdf
    use_pypdf = True
except ImportError:
    use_pypdf = False
    import fitz

def audit(pdf_path):
    if not os.path.exists(pdf_path):
        print(f"Error: {pdf_path} does not exist.")
        sys.exit(1)

    print(f"Auditing: {pdf_path}")
    size_mb = os.path.getsize(pdf_path) / (1024 * 1024)
    print(f"File Size: {size_mb:.2f} MB")

    if use_pypdf:
        reader = pypdf.PdfReader(pdf_path)
        total_pages = len(reader.pages)
        print(f"Total Pages: {total_pages}")

        replacement_issues = []
        em_dash_issues = []

        for idx, page in enumerate(reader.pages):
            text = page.extract_text()
            if '\ufffd' in text:
                replacement_issues.append(idx + 1)
            if '—' in text or '–' in text:
                em_dash_issues.append(idx + 1)

        print(f"U+FFFD Replacement Char Issues: {len(replacement_issues)} {replacement_issues}")
        print(f"Em / En Dash Issues: {len(em_dash_issues)} {em_dash_issues}")

        # Spot check key pages
        print("\n--- Cover Page (Page 1) Snippet ---")
        print(reader.pages[0].extract_text()[:300].strip())

        print("\n--- Table of Contents (Page 2) Snippet ---")
        print(reader.pages[1].extract_text()[:300].strip())

        if total_pages >= 10:
            print("\n--- Middle Page (Page 10) Snippet ---")
            print(reader.pages[9].extract_text()[:300].strip())

        print("\n--- Final Page Snippet ---")
        print(reader.pages[-1].extract_text()[:300].strip())

    else:
        doc = fitz.open(pdf_path)
        print(f"Total Pages: {doc.page_count}")
        bad = []
        for i, p in enumerate(doc):
            t = p.get_text()
            if '\ufffd' in t:
                bad.append((i + 1, "replacement_char"))
            if '—' in t or '–' in t:
                bad.append((i + 1, "em_dash"))
        print("Issues found:", bad)
        print("Last page text len:", len(doc[-1].get_text()))

if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "HARUSPEX_Documentation.pdf"
    audit(path)