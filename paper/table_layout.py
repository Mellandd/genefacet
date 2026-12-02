"""Typeset existing manuscript table cells without recomputing results."""

from __future__ import annotations

import re


LONG_WIDTHS = {
    "tab:supp-l5-fixed": ([.08, .40, .12, .12, .16, .12], {1}),
    "tab:supp-l5-v2-all": ([.17, .31, .07, .10, .10, .14, .11], {0, 1}),
    "tab:supp-l5-v2-stats": ([.15, .13, .16, .07, .27, .13, .09], {0, 1, 2}),
    "tab:supp-l5-v2-fractions": ([.10, .32, .08, .11, .11, .16, .12], {0, 1}),
    "tab:supp-context-grid": ([.15, .23, .06, .12, .10, .23, .11], {0, 1}),
}


def _columns(widths, left):
    assert abs(sum(widths) - 1) < 1e-9
    return "".join(
        rf">{{\{'raggedright' if i in left else 'raggedleft'}\arraybackslash}}"
        rf"p{{\dimexpr {width:.2f}\linewidth-2\tabcolsep\relax}}"
        for i, width in enumerate(widths)
    )


def _group_rows(body):
    lines, previous = [], None
    for line in body.splitlines():
        if " & " not in line:
            continue
        group = line.split(" & ", 1)[0]
        if previous is not None and group != previous:
            lines.append(r"\addlinespace[4pt]")
        lines.append(line)
        previous = group
    return "\n".join(lines)


def format_table(tex: str) -> str:
    """Constrain widths, wrap text columns, and separate notes from tables."""
    label = re.search(r"\\label\{([^}]+)\}", tex).group(1)
    if r"\begin{longtable}" not in tex:
        tex = tex.replace(r"\resizebox{\textwidth}", r"\resizebox{\linewidth}")
        tex = tex.replace(
            r"\begin{minipage}{0.98\textwidth}\footnotesize",
            r"\par\smallskip" + "\n" + r"\begin{minipage}{\linewidth}\footnotesize\raggedright",
        )
        if label == "tab:fixed-replication":
            tex = tex.replace(
                "\\resizebox{\\linewidth}{!}{%\n\\begin{tabular}{lrrrr}",
                "\\footnotesize\n\\setlength{\\tabcolsep}{3pt}\n"
                "\\renewcommand{\\arraystretch}{1.15}\n"
                "\\begin{tabularx}{\\linewidth}{@{}r>{\\raggedright\\arraybackslash}Xrrr@{}}",
            ).replace("\\end{tabular}%\n}", r"\end{tabularx}")
            start, body = tex.split("\\midrule\n", 1)
            body, end = body.split("\\bottomrule", 1)
            tex = start + "\\midrule\n" + _group_rows(body) + "\n\\bottomrule" + end
        return tex

    if label not in LONG_WIDTHS and label != "tab:analysis-records":
        raise ValueError(f"No width specification for {label}")
    prefix, body = tex.split("\\endfoot\n", 1)
    body, suffix = body.split("\\end{longtable}", 1)
    if label == "tab:analysis-records":
        widths, left = [.20, .25, .55], {0, 1, 2}
        rows = []
        for line in body.splitlines():
            if " & " not in line:
                continue
            claim, graph, checkpoint, directory, protocol, artifact = line.removesuffix(r" \\").split(" & ")
            def path(value):
                value = value.replace(r"\_", "_").replace(r"\%", "%")
                return r"\path{" + value + "}"
            records = r"\newline ".join(
                title + ": " + path(value)
                for title, value in [("Graph", graph), ("Checkpoint", checkpoint),
                                     ("Results", directory), ("Files", artifact)]
            )
            rows.append(" & ".join([claim, protocol, records]) + r" \\")
        body = "\n\\addlinespace[5pt]\n".join(rows) + "\n"
        prefix = prefix.replace(r"\tiny", r"\footnotesize")
        prefix = prefix.replace("Claim & Graph & Checkpoint & Result directory & Protocol & Raw artifact",
                                "Analysis & Protocol & Data and result files")
        prefix = prefix.replace(r"\multicolumn{6}", r"\multicolumn{3}")
    else:
        widths, left = LONG_WIDTHS[label]
        body = _group_rows(body) + "\n"
        # Allow long compositional names to wrap, without altering numbers.
        for name in ("Tissue+GO", "Tissue+cell", "GO+cell", "GO+tissue"):
            body = body.replace(name, name.replace("+", r"+\allowbreak{}"))
    prefix = re.sub(r"\\begin\{longtable\}\{[^\n]+\}",
                    lambda _: r"\begin{longtable}{" + _columns(widths, left) + "}", prefix)
    prefix = prefix.replace(r"\setlength{\tabcolsep}{3pt}", r"\setlength{\tabcolsep}{2.5pt}")
    prefix = prefix.replace(r"\begin{longtable}",
                            "\\setlength{\\LTcapwidth}{\\linewidth}\n"
                            "\\renewcommand{\\arraystretch}{1.12}\n\\begin{longtable}")
    prefix = prefix.replace("NDCG@100", r"NDCG@\allowbreak{}100")
    body = body.replace("NDCG@100", r"NDCG@\allowbreak{}100")
    return prefix + "\\endfoot\n" + body + r"\end{longtable}" + suffix
