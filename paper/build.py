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
