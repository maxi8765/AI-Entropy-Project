"""Build virtual_qubit.pdf (LaTeX) and virtual_qubit.docx (pandoc) from virtual_qubit.tex."""
import os
import re
import subprocess
import tempfile

here = os.path.dirname(os.path.abspath(__file__))
os.chdir(here)
subprocess.run(["latexmk", "-pdf", "-interaction=nonstopmode", "-quiet", "virtual_qubit.tex"], check=False)
subprocess.run(["latexmk", "-c"], check=False)

s = open("virtual_qubit.tex").read()

# Word has no LaTeX cross-references: resolve equation and section numbers as plain text.
body = s[s.index(r"\begin{document}"):]
labels = {}
sec = sub = 0
tab = 0
for m in re.finditer(r"\\(section|subsection)\{|\\label\{([^}]+)\}|\\begin\{equation\}|\\begin\{table\}", body):
    if m.group(0).startswith(r"\begin{table}"):
        tab += 1
        cur = str(tab)
        continue
    if m.group(1) == "section" and not body[m.start():m.start() + 10].startswith(r"\section*"):
        sec, sub = sec + 1, 0
        cur = str(sec)
    elif m.group(1) == "subsection":
        sub += 1
        cur = f"{sec}.{sub}"
    elif m.group(2):
        labels[m.group(2)] = cur
    else:
        cur = None  # next label belongs to this equation
eqn = 0
def number_eq(m):
    global eqn
    eqn += 1
    inner = m.group(1)
    lab = re.search(r"\\label\{([^}]+)\}", inner)
    if lab:
        labels[lab.group(1)] = str(eqn)
    inner = re.sub(r"\\label\{[^}]+\}", "", inner).rstrip()
    return "\\begin{equation}" + inner + r" \qquad (" + str(eqn) + ")\n\\end{equation}"
s = re.sub(r"\\begin\{equation\}(.*?)\\end\{equation\}", number_eq, s, flags=re.S)
s = re.sub(r"\\eqref\{([^}]+)\}", lambda m: "(" + labels[m.group(1)] + ")", s)
s = re.sub(r"\\ref\{([^}]+)\}", lambda m: labels[m.group(1)], s)
# appendix: pandoc ignores \\appendix, so make its headings unnumbered with explicit letters
if r"\appendix" in s:
    head, tail = s.split(r"\appendix", 1)
    sub = [0]
    def appsub(m):
        sub[0] += 1
        return r"\subsection*{A." + str(sub[0]) + " " + m.group(1) + "}"
    tail = re.sub(r"\\section\{([^}]*)\}", lambda m: r"\section*{Appendix A. " + m.group(1) + "}", tail, count=1)
    tail = re.sub(r"\\subsection\{([^}]*)\}", appsub, tail)
    s = head + tail
# Word: pandoc numbers \\paragraph headings as level-4 sections (e.g. 2.1.0.1); render them as bold run-in text
s = re.sub(r"\\paragraph\{([^}]*)\}", lambda m: r"\textbf{" + m.group(1).rstrip(".") + ".} ", s)
# Word: pandoc moves \\title/\\author into document metadata; put them in the body as ordinary paragraphs
tm = re.search(r"\\title\{(.*?)\}\s*\\author", s, re.S)
title = re.sub(r"\\\\\s*", " ", tm.group(1)).strip()
s = re.sub(r"\\title\{.*?\}\s*(?=\\author)", "", s, flags=re.S)
s = re.sub(r"\\author\{.*?\}\s*(?=\\date)", "", s, flags=re.S)
s = re.sub(r"\\date\{[^}]*\}", "", s)
front = ("\\begin{center}\n{\\Large\\textbf{" + title + "}}\n\n"
         "Ian Andrew Maxwell\n\nEigensystems Pty Ltd, Brisbane, Australia\n\n"
         "ORCID 0000-0001-5058-6802\n\n29 November 2026\n\\end{center}\n")
s = s.replace(r"\maketitle", front, 1)
# pandoc also lifts the abstract into metadata, which Word places above the title; keep it in the body
s = s.replace(r"\begin{abstract}", "\\begin{center}\\textbf{Abstract}\\end{center}\n", 1).replace(r"\end{abstract}", "", 1)
# simple worked arithmetic as plain text so it survives copy and paste
s = s.replace(r"\[ \Delta = -0.313262939453125 - (-1.313262939453125) = 1.00. \]",
              "\n\nΔ = −0.313262939453125 − (−1.313262939453125) = 1.00.\n\n")
keys = re.findall(r"\\bibitem\{([^}]+)\}", s)
num = {k: i + 1 for i, k in enumerate(keys)}
s = re.sub(r"\\cite\{([^}]+)\}", lambda m: "[" + ", ".join(str(num[k.strip()]) for k in m.group(1).split(",")) + "]", s)
s = re.sub(r"\\bibitem\{([^}]+)\}", lambda m: f"\n\n{{[}}{num[m.group(1)]}{{]}} ", s)
s = s.replace(r"\begin{thebibliography}{99}", r"\section*{References}").replace(r"\end{thebibliography}", "")
s = s.replace(r"\newblock ", "")
s = re.sub(r"\\newcommand\{\\pending\}\[1\]\{[^\n]*\n", "", s)
s = re.sub(r"\\pending\{((?:[^{}]|\{[^{}]*\})*)\}",
           lambda m: r"\textbf{[PENDING" + (": " + m.group(1).strip() if m.group(1).strip() else "") + "]}", s)
with tempfile.NamedTemporaryFile("w", suffix=".tex", delete=False) as f:
    f.write(s)
subprocess.run(["pandoc", f.name, "-f", "latex", "-t", "docx", "--number-sections", "-o", "virtual_qubit.docx"], check=True)
subprocess.run(["zip", "-q", "-d", "virtual_qubit.docx", "*/"], check=False)
os.unlink(f.name)
print("built virtual_qubit.pdf and virtual_qubit.docx")

# Word: centre the title block and abstract heading, and give the title the Title style
import zipfile, shutil
src = "virtual_qubit.docx"
tmp = src + ".tmp"
with zipfile.ZipFile(src) as zin:
    doc = zin.read("word/document.xml").decode("utf8")
    parts = re.split(r"(<w:p>|<w:p [^>]*>)", doc)
    # parts: [pre, tag, body, tag, body, ...]; first 6 paragraphs are title, author, affiliation, ORCID, date, "Abstract"
    count = 0
    for k in range(1, len(parts), 2):
        if count >= 6:
            break
        body = parts[k + 1]
        m = re.match(r"<w:pPr>(.*?)</w:pPr>", body, re.S)
        ppr = m.group(1) if m else ""
        rest = body[m.end():] if m else body
        ppr = re.sub(r'<w:jc w:val="[a-zA-Z]+"\s*/>', "", ppr)
        if count == 0:
            ppr = re.sub(r'<w:pStyle w:val="[^"]*"\s*/>', "", ppr)
            ppr = '<w:pStyle w:val="Title"/>' + ppr
        # w:jc must precede w:rPr inside w:pPr
        ppr = ppr.replace("<w:rPr>", '<w:jc w:val="center"/><w:rPr>', 1) if "<w:rPr>" in ppr else ppr + '<w:jc w:val="center"/>'
        body = "<w:pPr>" + ppr + "</w:pPr>" + rest
        parts[k + 1] = body
        count += 1
    doc = "".join(parts)
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = doc.encode("utf8") if item.filename == "word/document.xml" else zin.read(item.filename)
            zout.writestr(item, data)
shutil.move(tmp, src)
print("centred title block")
