"""hongdp/LLM_Mahjong 适配器骨架的测试（不需要权重；权重不可得）。

验证 rh_table 的 spec 解析、create_agent 的“权重不可得/许可未澄清”错误，以及
骨架文档是否覆盖关键接入规格（56×34+29 / 46 与 83 槽 / HTTP 桥 / ShadowTable）。
"""
from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tools import ext_hongdp as hd


class TestParseSpec(unittest.TestCase):
    def test_valid_spec(self):
        sp = hd.parse_hongdp_spec({"kind": "g", "path": "/models/bc49.pt", "label": "g:bc49.pt"})
        self.assertEqual(sp["kind"], "g")
        self.assertEqual(sp["path"], "/models/bc49.pt")
        self.assertEqual(sp["label"], "g:bc49.pt")
        self.assertTrue(sp["repo"])

    def test_default_label_and_pathlike(self):
        sp = hd.parse_hongdp_spec({"kind": "g", "path": Path("/m/exp124.pt")})
        self.assertEqual(sp["path"], "/m/exp124.pt")
        self.assertEqual(sp["label"], "g:exp124.pt")

    def test_repo_override(self):
        sp = hd.parse_hongdp_spec({"kind": "g", "path": "/m/bc49.pt", "repo": "/src/LLM"})
        self.assertEqual(sp["repo"], "/src/LLM")
        with mock.patch.dict(os.environ, {"LLM_MAHJONG_ROOT": "/env/LLM"}):
            sp2 = hd.parse_hongdp_spec({"kind": "g", "path": "/m/bc49.pt"})
        self.assertEqual(sp2["repo"], "/env/LLM")

    def test_rejects_bad_specs(self):
        with self.assertRaises(ValueError):
            hd.parse_hongdp_spec("g:/x.pt")
        with self.assertRaises(ValueError):
            hd.parse_hongdp_spec({"kind": "m", "path": "/x.pt"})
        with self.assertRaises(ValueError):
            hd.parse_hongdp_spec({"kind": "g"})
        with self.assertRaises(ValueError):
            hd.parse_hongdp_spec({"kind": "g", "path": ""})
        with self.assertRaises(ValueError):
            hd.parse_hongdp_spec({"kind": "g", "path": 123})


class TestCreateAgentUnavailable(unittest.TestCase):
    def test_bad_seat(self):
        with self.assertRaises(ValueError):
            hd.create_agent(4, {"kind": "g", "path": "/x.pt"})
        with self.assertRaises(ValueError):
            hd.create_agent(True, {"kind": "g", "path": "/x.pt"})

    def test_missing_weights_error_explains_why(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "bc49.pt"
            with self.assertRaises(hd.HongdpUnavailableError) as cm:
                hd.create_agent(0, {"kind": "g", "path": str(p), "label": "g:bc49.pt"})
            msg = str(cm.exception)
        self.assertIn("权重不可得", msg)
        self.assertIn("403", msg)
        self.assertIn("LICENSE", msg)
        self.assertIn("g:bc49.pt", msg)  # 缺 label 时 parse 补的默认值也走同一路径
        self.assertIn("ext_hongdp_feasibility.md", msg)

    def test_tiny_dummy_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "dummy.pt"
            p.write_bytes(b"not a checkpoint")
            with self.assertRaises(hd.HongdpUnavailableError) as cm:
                hd.create_agent(1, {"kind": "g", "path": str(p)})
        self.assertIn("可疑", str(cm.exception))

    def test_plausible_file_still_not_implemented(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "dummy.pt"
            p.write_bytes(b"\0" * 16)
            with mock.patch.object(hd, "MIN_CHECKPOINT_BYTES", 4):
                with self.assertRaises(NotImplementedError) as cm:
                    hd.create_agent(2, {"kind": "g", "path": str(p)})
        msg = str(cm.exception)
        self.assertIn("骨架", msg)
        self.assertIn("ext_hongdp_feasibility.md", msg)


class TestSkeletonDocs(unittest.TestCase):
    def test_docstring_has_integration_spec(self):
        doc = hd.__doc__ or ""
        for needle in ("56", "29", "mortal46", "mortal83", "serve_mjai_bot.py",
                       "ShadowTable", "西场", "无 LICENSE"):
            self.assertIn(needle, doc)

    def test_public_urls(self):
        self.assertEqual(len(hd.PUBLIC_CHECKPOINT_URLS), 2)
        for u in hd.PUBLIC_CHECKPOINT_URLS:
            self.assertTrue(u.startswith("https://storage.googleapis.com/llm-mahjong-experiments/checkpoints/"))
        self.assertTrue(hd.REPO_URL.startswith("https://github.com/hongdp/LLM_Mahjong"))
        self.assertGreaterEqual(hd.MIN_CHECKPOINT_BYTES, 1 << 20)


if __name__ == "__main__":
    unittest.main()
