#!/usr/bin/env python3
"""Verify repository integrity, browser scripts and toolkit imports."""

from __future__ import annotations

import json
import pathlib
import re
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent


class TestPlatosToolkit(unittest.TestCase):
    """Check the repository, browser assets and standalone tools."""

    def test_zero_media_bytes_and_license_isolation(self) -> None:
        """Reject embedded audio or video in the source tree."""
        bad_exts = {".mp3", ".flac", ".wav", ".mp4", ".ogg", ".m4a"}
        media = [
            p
            for p in ROOT.rglob("*")
            if p.is_file() and p.suffix.lower() in bad_exts
        ]
        self.assertEqual(
            media,
            [],
            f"CC BY-NC / media files forbidden in Apache-2.0 toolkit: {media}",
        )

    def test_zero_local_paths_or_dash_leaks(self) -> None:
        """Check for local paths and dashes outside license notices."""
        bad_local = re.compile(
            r"/home/[a-z0-9_-]+/|/mnt/storage|C:\\\\Users\\\\", re.I
        )
        bad_dash = re.compile(r"[\u2014\u2013]")
        for p in ROOT.rglob("*"):
            if (
                not p.is_file()
                or p.name
                in ("LICENSE", "SHA256SUMS.txt", "test_platos_toolkit.py")
                or ".git" in p.parts
            ):
                continue
            txt = p.read_text(encoding="utf-8", errors="replace")
            self.assertIsNone(
                bad_local.search(txt),
                f"Local path hit in {p}: {bad_local.findall(txt)}",
            )
            prose_txt = re.sub(
                r"<!-- ATLAS-AXIOM0-NO-CLAUDE-BLOCK -->.*?<!-- /"
                r"ATLAS-AXIOM0-NO-CLAUDE-BLOCK -->",
                "",
                txt,
                flags=re.S,
            )
            self.assertIsNone(
                bad_dash.search(prose_txt), f"Unicode dash hit in {p}"
            )

    def test_tools_json_schema(self) -> None:
        """Check the catalog license and minimum collection sizes."""
        d = json.loads((ROOT / "docs/tools.json").read_text(encoding="utf-8"))
        license_id = (ROOT / "LICENSE").read_text().splitlines()[0].split()[-1]
        self.assertEqual(d["license"], license_id)
        self.assertGreaterEqual(len(d["plato_family"]), 4)
        self.assertGreaterEqual(len(d["atomic_tools"]), 4)
        self.assertGreaterEqual(len(d["upstream_inspirations"]), 5)

    def test_workbench_embedded_js_and_monkey_ball_collar(self) -> None:
        """Parse the workbench script and check both quotation outcomes."""
        html = (ROOT / "docs/folklore-workbench.html").read_text(
            encoding="utf-8"
        )
        m = re.search(r"<script>(.*)</script>", html, re.S)
        self.assertIsNotNone(m)
        with tempfile.NamedTemporaryFile(
            "w", suffix=".js", delete=False
        ) as tf:
            tf.write(m.group(1))
            jsp = pathlib.Path(tf.name)
        try:
            subprocess.run(["node", "--check", str(jsp)], check=True)
        finally:
            jsp.unlink()

        sys.path.insert(0, str(ROOT / "tools/folklore_atlas/windows_app"))
        import folklore_atlas_desktop as fad

        ctx = (
            "the clever girl untied the wool rope from her ankle and knotted "
            "it fast to a stout plum tree."
        )
        ok = fad.monkey_ball_verify_server(
            'She escapes: "the clever girl untied the wool rope from her '
            'ankle". However, Perrault is a counter-example.',
            ctx,
        )
        bad = fad.monkey_ball_verify_server(
            'She says: "a golden dragon saved her at midnight" everywhere.',
            ctx,
        )
        self.assertTrue(ok["monkey_ball_passed"])
        self.assertFalse(bad["monkey_ball_passed"])
        self.assertEqual(bad["quotes_unverified_flagged"], 1)

    def test_workbench_provider_boundary(self) -> None:
        """Ignore obsolete browser settings and reject unsupported proxy requests."""
        from unittest.mock import Mock, patch

        sys.path.insert(0, str(ROOT / "tools/folklore_atlas/windows_app"))
        import folklore_atlas_desktop as fad

        with patch.object(fad.urllib.request, "urlopen") as request:
            with self.assertRaisesRegex(ValueError, "Unsupported provider"):
                fad.call_provider("anthropic", "", "", "", "", "")
            request.assert_not_called()

        sys.path.insert(0, str(ROOT / "tools/folklore_atlas"))
        import build_global_folklore_workbench as builder

        output = Mock()
        builder.build_global_monkeyball_workbench_html(
            builder.build_global_rrh_analysis(),
            builder.analyze_corpus(builder.FMW_CORPUS),
            output,
        )
        html = (ROOT / "docs/folklore-workbench.html").read_text(encoding="utf-8")
        self.assertEqual(output.write_text.call_args.args[0], html)
        self.assertNotRegex(html, r"(?i)anthropic|claude")
        script = html[html.index("const DEFAULT_MODELS"):html.index("function saveAgentConfig")]
        subprocess.run(["node", "-e", """
            const assert = require("node:assert/strict");
            const localStorage = { getItem: k => k === "fa_provider" ? "anthropic" : null };
            const document = { getElementById: () => ({ classList: {toggle() {}} }) };
        """ + script + """
            selectProvider(selectedProvider);
            assert.equal(selectedProvider, "google");
            selectProvider("openai");
            assert.equal(selectedProvider, "openai");
        """], check=True)

    def test_composers_logic_and_folklore_imports(self) -> None:
        """Exercise the audio guard and the bundled folklore corpus."""
        sys.path.insert(0, str(ROOT / "tools"))
        from composers_logic_pack.layer4_lossless_prosody_seam import (
            assert_lossless_audio_path,
        )

        self.assertEqual(
            assert_lossless_audio_path("test.flac").suffix, ".flac"
        )
        with self.assertRaises(ValueError):
            assert_lossless_audio_path("test.mp3")

        sys.path.insert(0, str(ROOT / "tools/folklore_atlas"))
        import folklore_atlas_analyzer as faa

        res = faa.analyze_corpus(faa.CORPUS)
        self.assertEqual(res["n_texts"], 12)


if __name__ == "__main__":
    unittest.main()
