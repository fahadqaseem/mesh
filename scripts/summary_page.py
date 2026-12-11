"""Meeting summary markdown -> one HTML page plus its figures, for publishing as a private artifact page.

Usage (system python3, which has the markdown module; the p2m env has not):
    python3 scripts/summary_page.py docs/results/2026-12-11_meeting_summary.md outputs/summary_page
Writes <out>/index.html and copies every figure the markdown names (figures/...) into <out>/figures/. The repo
markdown stays the record; this is a view of it.
"""
import re
import shutil
import sys
from pathlib import Path

import markdown

CSS = """
/* VOICE  a lab memo: calm, exact, tables first
   IDEA   the printed results sheet handed round at a group meeting
   PICTURE the c5 / a5 before-after figure carries the page
   COLOUR and TYPE  black on white, one blue for links; IBM Plex Sans, tabular figures
   LAYOUT one 1100px column, tables full width, figures full width */
:root{color-scheme:light dark;--bg:light-dark(#ffffff,#121417);--ink:light-dark(#16181d,#e8eaee);
 --mute:light-dark(#5b6270,#a3abb8);--rule:light-dark(#d9dce2,#30353d);--head:light-dark(#f3f4f7,#1b1f25);
 --link:light-dark(#1d5fd6,#7fb0ff);--key:light-dark(#f6f8fc,#171c24)}
:root[data-theme=light]{color-scheme:light}:root[data-theme=dark]{color-scheme:dark}
*{box-sizing:border-box;min-width:0}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 "IBM Plex Sans",system-ui,sans-serif;overflow-x:clip}
main{max-width:1100px;margin:0 auto;padding:clamp(20px,4vw,48px) max(4vw,16px) 64px}
h1{font-size:clamp(28px,4vw,40px);line-height:1.08;margin:0 0 6px;text-wrap:balance;font-weight:600}
h2{font-size:21px;line-height:1.25;margin:40px 0 10px;padding-top:14px;border-top:1px solid var(--rule);font-weight:600}
p,li{max-width:76ch}
em{color:var(--mute)}
a{color:var(--link)}
code{font:13.5px/1.4 "IBM Plex Mono",ui-monospace,monospace;overflow-wrap:anywhere}
.key{background:var(--key);border:1px solid var(--rule);border-radius:6px;padding:6px 22px 10px;margin:22px 0}
.key li{margin:6px 0}
.scroll{overflow-x:auto;margin:12px 0}
table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}
th{background:var(--head);text-align:left;font-weight:600;vertical-align:bottom}
th,td{padding:6px 9px;border-bottom:1px solid var(--rule)}
td.num{text-align:right;white-space:nowrap}
tr:hover td{background:var(--head)}
img{max-width:100%;height:auto;display:block;margin:12px 0;border:1px solid var(--rule);border-radius:4px}
@media(max-width:600px){table{font-size:13px}main{padding-inline:12px}}
"""

NUM = re.compile(r"^(?=.*(?:\d|pending))[\s\d.,+\-−%±x/]*(?:pending[\s\d.,+\-−%±x/]*)*$")


def main() -> None:
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    text = src.read_text()
    text = re.sub(r"<!-- /?interp -->", "", text)
    out.mkdir(parents=True, exist_ok=True)
    for fig in sorted(set(re.findall(r"\(figures/([^)]+)\)", text))):
        (out / "figures").mkdir(exist_ok=True)
        shutil.copy(src.parent / "figures" / fig, out / "figures" / fig)
    body = markdown.markdown(text, extensions=["tables"])
    body = re.sub(r"<td>([^<]*)</td>", lambda m: '<td class="num">%s</td>' % m.group(1)
                  if NUM.match(m.group(1)) else m.group(0), body)
    body = body.replace("<table>", '<div class="scroll"><table>').replace("</table>", "</table></div>")
    # the hand-written key points (first list after the title) get a box
    body = re.sub(r"(<ul>.*?</ul>)", r'<div class="key">\1</div>', body, count=1, flags=re.S)
    body = re.sub(r'<img alt="([^"]*)" src="([^"]+)" />', r'<a href="\2"><img alt="\1" src="\2"></a>', body)
    title = re.search(r"^# (.+)$", text, re.M).group(1)
    html = ("<!DOCTYPE html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">"
            "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">"
            "<title>%s</title>\n<meta name=\"claude:search\" content=\"A one-page research summary for a weekly group "
            "meeting on turning multi-view photos into lightweight textured meshes. Tables of point-cloud accuracy by "
            "camera rig, mesh refinement variants with image and geometry scores, a colour-edge test and a camera "
            "check, with before and after figures. Reads like a lab results sheet.\">"
            "<link rel=\"preconnect\" href=\"https://fonts.googleapis.com\">"
            "<link href=\"https://fonts.googleapis.com/css2?family=IBM+Plex+Mono&family=IBM+Plex+Sans:wght@400;600&"
            "display=swap\" rel=\"stylesheet\"><style>%s</style></head><body><main>\n%s\n</main></body></html>\n"
            % (title, CSS, body))
    (out / "index.html").write_text(html)
    print("[summary_page] -> %s (%d figures)" % (out / "index.html", len(list((out / "figures").glob("*")))
                                                 if (out / "figures").exists() else 0))


if __name__ == "__main__":
    main()
