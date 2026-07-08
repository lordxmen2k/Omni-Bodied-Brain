"""Fix indentation: line 742 (@franka_router.get) needs 4-space indent."""
import re
from pathlib import Path

p = Path(r"G:\AI_Research_Only\Robot Brain\omnibrain\omnibrain\dashboard\app.py")
src = p.read_text(encoding="utf-8")
lines = src.splitlines(keepends=True)

# Find the line "@franka_router.get("/", response_class=HTMLResponse)"
# and the following 5 lines (the franka_index function body)
# Add 4 spaces of indent to the FIRST one
for i, line in enumerate(lines):
    if line.startswith('@franka_router.get("/", response_class=HTMLResponse)'):
        # Verify the next line is "    async def franka_index" (already 4-indented)
        # The current line is 0-indented
        if not line.startswith(' '):
            lines[i] = '    ' + line
            print(f"Fixed line {i+1}: now indented to 4 spaces")
        break

# Also check: there are two "    @app.on_event" — verify they're inside create_app
# Actually no need, since we didn't break create_app structure

p.write_text("".join(lines), encoding="utf-8")
print("File saved.")