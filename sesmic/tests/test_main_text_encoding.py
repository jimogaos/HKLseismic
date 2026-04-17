from __future__ import annotations

from pathlib import Path
import unittest


SUSPICIOUS_MOJIBAKE_MARKERS = (
    "鍦",
    "鎻",
    "瀵",
    "鍒",
    "鏁",
    "绐",
    "鍏",
    "缁",
    "杩",
    "娴",
    "妭",
    "璧",
)


class MainTextEncodingTests(unittest.TestCase):
    def test_main_py_has_no_common_mojibake_markers(self) -> None:
        text = Path("main.py").read_text(encoding="utf-8", errors="strict")
        offending_lines: list[str] = []
        for lineno, line in enumerate(text.splitlines(), start=1):
            if any(marker in line for marker in SUSPICIOUS_MOJIBAKE_MARKERS):
                offending_lines.append(f"{lineno}: {line}")
            if len(offending_lines) >= 10:
                break

        self.assertEqual(
            offending_lines,
            [],
            "main.py still contains suspicious mojibake markers:\n"
            + "\n".join(offending_lines),
        )


if __name__ == "__main__":
    unittest.main()
