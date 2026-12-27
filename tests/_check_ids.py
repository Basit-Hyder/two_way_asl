"""Quick static check: every DOM id referenced by the JS must exist in index.html."""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
html = (ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
ids = set(re.findall(r'id="([^"]+)"', html))

js = ""
for name in ("app.js", "voice.js", "avatar.js", "signplayer.js"):
    js += (ROOT / "frontend" / "js" / name).read_text(encoding="utf-8")

used = set(re.findall(r'\$\("([^"]+)"\)', js))
used |= set(re.findall(r'getElementById\("([^"]+)"\)', js))

print("used but missing in HTML :", sorted(used - ids))
print("HTML ids never referenced :", sorted(ids - used))
sys.exit(0)
