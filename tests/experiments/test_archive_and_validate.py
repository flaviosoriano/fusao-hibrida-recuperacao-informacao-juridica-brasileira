import os
import tempfile
import unittest
from pathlib import Path

from hybrid_jus.experiments.archive import import_archive, pack_run
from hybrid_jus.experiments.config import RunSpec
from hybrid_jus.experiments.validate import validate_run


RUN_CONTENT = """query-id\tcorpus-id\trank\tscore\trun-name
q1\td1\t1\t1.0\ttest
"""


class ExperimentArchiveAndValidateTests(unittest.TestCase):
    def test_validate_run_reports_missing_and_accepts_valid_run(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            run = RunSpec(run_id="bm25", kind="bm25", dataset="br_taxqa", output=root / "outputs/runs/bm25")

            issues = validate_run(run, datasets=("br_taxqa",))
            self.assertEqual(len(issues), 1)
            self.assertEqual(issues[0].message, "missing run.tsv")

            run_file = root / "outputs/runs/bm25/br_taxqa/run.tsv"
            run_file.parent.mkdir(parents=True)
            run_file.write_text(RUN_CONTENT, encoding="utf-8")

            self.assertEqual(validate_run(run, datasets=("br_taxqa",)), [])

    def test_pack_and_import_round_trip(self):
        original_cwd = Path.cwd()
        with tempfile.TemporaryDirectory() as tmpdir:
            workspace = Path(tmpdir) / "workspace"
            workspace.mkdir()
            os.chdir(workspace)
            try:
                run = RunSpec(run_id="bm25", kind="bm25", dataset="br_taxqa", output=Path("outputs/runs/bm25"))
                run_file = Path("outputs/runs/bm25/br_taxqa/run.tsv")
                run_file.parent.mkdir(parents=True)
                run_file.write_text(RUN_CONTENT, encoding="utf-8")

                archive = pack_run(run, datasets=("br_taxqa",), export_dir=Path("exports"))
                self.assertTrue(archive.exists())

                destination = Path(tmpdir) / "imported"
                destination.mkdir()
                paths = import_archive(archive, destination=destination)

                self.assertTrue(destination.joinpath("outputs/runs/bm25/br_taxqa/run.tsv").exists())
                self.assertTrue(destination.joinpath("outputs/manifests/bm25.json").exists())
                self.assertTrue(paths)
            finally:
                os.chdir(original_cwd)


if __name__ == "__main__":
    unittest.main()
