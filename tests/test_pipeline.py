import json
import tempfile
import unittest
from pathlib import Path

from ltx_forge.config import PipelineConfig
from ltx_forge.io import torch
from ltx_forge.pipeline import CompressionPipeline


@unittest.skipIf(torch is None, "torch is not installed")
class PipelineTests(unittest.TestCase):
    def test_runs_end_to_end_on_tiny_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            checkpoint_path = root / "tiny_core.pt"
            torch.save(
                {
                    "blocks.0.attn.to_q.weight": torch.randn(4, 4),
                    "blocks.0.attn.to_out.weight": torch.randn(4, 4),
                    "blocks.0.mlp.fc1.weight": torch.randn(4, 4),
                    "blocks.0.norm.weight": torch.ones(4),
                    "final.weight": torch.randn(2, 4),
                },
                checkpoint_path,
            )

            config = PipelineConfig.from_dict(
                {
                    "components": [
                        {
                            "name": "tiny-core",
                            "kind": "core",
                            "path": str(checkpoint_path),
                            "output_stem": "tiny_core_int4",
                        }
                    ],
                    "packaging": {
                        "output_dir": str(root / "artifacts"),
                        "prefer_safetensors": False,
                    },
                }
            )

            manifest = CompressionPipeline(config).run()

            self.assertEqual(len(manifest["components"]), 1)
            artifact_path = Path(manifest["components"][0]["artifact"]["artifact_path"])
            self.assertTrue(artifact_path.exists())
            self.assertTrue(Path(manifest["scheduler_config_path"]).exists())
            self.assertTrue(Path(manifest["runtime_config_path"]).exists())
            self.assertEqual(json.loads(Path(manifest["manifest_path"]).read_text())["format"], "ltx-forge.bundle.v1")


if __name__ == "__main__":
    unittest.main()
