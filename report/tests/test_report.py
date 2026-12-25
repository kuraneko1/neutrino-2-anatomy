"""Offline regression tests for both editions and the reference sizes."""

import csv
import json
import math
import re
import unittest
from pathlib import Path

from tools.baselines import fixed_shapes, scalar_example

ROOT = Path(__file__).resolve().parents[1]


def data(key):
    return json.loads((ROOT / "data" / f"{key}.json").read_text())


class ReportTests(unittest.TestCase):
    def test_source_shapes(self):
        src = data("inkling")
        a = data("analysis")
        self.assertEqual(src["embedding_shape"], src["head_shape"])
        rows, width = src["embedding_shape"]
        padding = (rows - a["vocab"]["embed"]["NV"]) * width * 2
        self.assertEqual(
            src["total_elements"] - src["vision_elements"] - padding, a["total_params"]
        )
        self.assertEqual(
            round(src["main_file_bytes"] / sum(a["bytes"].values()), 2), 4.07
        )
        self.assertEqual(round(src["text_elements_with_padding"] * 2 / 1e9, 2), 52.14)

    def test_size_estimates(self):
        self.assertEqual(
            fixed_shapes(data("analysis")), data("baselines")["expert_bytes"]
        )
        self.assertEqual(round(fixed_shapes(data("analysis"))["2"] / 1e9, 2), 6.50)

    def test_scalar_example(self):
        example = scalar_example()
        self.assertEqual(example, data("baselines")["scalar_example"])
        self.assertEqual(example["NF4"], [0.084, -0.096, 1.05, -1.05])
        self.assertEqual(example["INT4"], [0.07, -0.07, 0.91, -1.05])
        for file in (ROOT / "docs").glob("compare*.md"):
            text = file.read_text().replace("−", "-")
            rows = [
                line.split("|")[3:7]
                for line in text.splitlines()
                if line.startswith("| ") and line.count("|") == 7
            ]
            self.assertEqual(
                [[float(x) for x in row] for row in rows[1:]],
                [example[k] for k in ("input", "INT4", "NF4", "INT2", "sign")],
            )

    def test_comparison_scope(self):
        with (ROOT / "data/weight_diff.csv").open() as file:
            rows = list(csv.DictReader(file))
        n = sum(int(r["elements"]) for r in rows)
        a = data("analysis")
        self.assertEqual(
            n, sum(a["parameters"][k] for k in ("side_native", "side_q8_g64", "bias"))
        )
        self.assertEqual(round(100 * n / a["total_params"], 2), 0.15)

        def relative(group, count=None):
            sample = [
                r
                for r in rows
                if r["group"] == group
                and (count is None or int(r["elements"]) == count)
            ]
            ds = [int(r["elements"]) * float(r["rms_diff"]) ** 2 for r in sample]
            refs = [d / float(r["relative_l2"]) ** 2 for d, r in zip(ds, sample)]
            return math.sqrt(sum(ds) / sum(refs))

        self.assertEqual(round(relative("sink") / relative("attn_conv")), 178)
        self.assertEqual(round(relative("controller_q8", 294912) * 100, 3), 3.735)
        self.assertEqual(round(relative("controller_q8", 147456) * 100, 3), 0.678)

    def test_chapter_navigation(self):
        for ext in (".md", ".ja.md"):
            home = (ROOT / ("README" + ext)).read_text()
            previous = None
            for key in (
                "compare",
                "size",
                "trellis",
                "training",
                "cache",
                "weights",
                "kv",
                "reproduce",
                "glossary",
            ):
                file = key + ext
                body = (ROOT / "docs" / file).read_text()
                title = body.split("\n# ")[1].splitlines()[0]
                if key in {"compare", "size", "trellis", "training", "cache"}:
                    self.assertIn(f"[{title}](docs/{file})", home)
                if previous:
                    self.assertIn(f"[{title} →]({file})", previous.splitlines()[-1])
                if key != "glossary":
                    self.assertIn(f"(glossary{ext}#", body.split("\n\n", 3)[3])
                previous = body

    def test_kv_data_in_both_editions(self):
        results = data("kv")
        for ext in (".md", ".ja.md"):
            text = (ROOT / "docs" / ("kv" + ext)).read_text().replace("**", "")
            offset = 0
            for key in ("rotate", "center", "standard", "sqrt", "no_match"):
                row = " | ".join(
                    f"{results[key][metric] * 100:.2f}%"
                    for metric in ("K", "V", "attention")
                )
                offset = text.index(row, offset) + len(row)

    def test_bilingual_figure_inventory(self):
        used = set()
        for page in [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]:
            if page.name.endswith(".ja.md"):
                continue
            stems = []
            for f in (page, page.with_suffix(".ja.md")):
                images = re.findall(r"!\[([^\]]*)\]\(([^)]+)\)", f.read_text())
                names = []
                for alt, url in images:
                    self.assertTrue(alt.strip())
                    image = (f.parent / url).resolve()
                    self.assertEqual(image.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
                    names.append(image.stem.removesuffix("-ja"))
                    used.add(image)
                stems.append(names)
            self.assertEqual(*stems)
        self.assertEqual(used, set((ROOT / "figures").glob("*.png")))

    def test_detail_tables(self):
        for p in (ROOT / "docs").glob("*.md"):
            text = p.read_text()
            self.assertEqual(text.count("<details>"), text.count("</details>"), p)
            for detail in re.findall(r"<details>(.*?)</details>", text, re.S):
                rows = [line for line in detail.splitlines() if line.startswith("|")]
                if rows:
                    self.assertRegex(rows[1], r"^\|[-: |]+$", p)
                    self.assertEqual(len({row.count("|") for row in rows}), 1, p)

    def test_links(self):
        pages = [*ROOT.glob("README*.md"), *(ROOT / "docs").glob("*.md")]
        for p in pages:
            text = p.read_text()
            for url in re.findall(r"\]\(([^)]+)\)", text):
                if url.startswith("https://"):
                    continue
                file, _, anchor = url.partition("#")
                path = (p.parent / file).resolve() if file else p
                with self.subTest(page=p.name, link=url):
                    self.assertTrue(path.exists(), url)
                    if anchor:
                        self.assertIn(f'name="{anchor}"', path.read_text())
            for title in re.findall(r"^#+ (.*)$", text, re.MULTILINE):
                self.assertNotRegex(title, r"[,、，]")
            if p.parent.name == "docs" and "glossary" not in p.name:
                self.assertIn("(glossary", text.split("\n\n")[2])

    def test_language_pairs(self):
        for p in (ROOT / "docs").glob("*.md"):
            if ".ja." in p.name:
                continue
            ja = p.with_suffix(".ja.md")
            self.assertIn(f"]({ja.name})", p.read_text().splitlines()[0])
            self.assertIn(f"]({p.name})", ja.read_text().splitlines()[0])
            anchors = lambda f: re.findall('name="([^"]+)"', f.read_text())
            self.assertEqual(anchors(p), anchors(ja))
        self.assertIn(
            "](README.ja.md)", (ROOT / "README.md").read_text().splitlines()[0]
        )
