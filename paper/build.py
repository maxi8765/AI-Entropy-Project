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
