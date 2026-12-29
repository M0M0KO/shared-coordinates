"""Check the historical five-figure inputs. Rendering requires an explicit flag."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "scripts/original/12_make_results.py"
FILES = """
shared_manifold.parquet shared_controls.parquet shared_manifold_llama_base_8b_layer_24.parquet
selected_shared.json private_rank.parquet cross_domain.parquet coordinate_recovery_confirmation.parquet
coordinate_recovery_summary.json selected_private.json retest_transfer.parquet primary_statistics.json
psych201_generalization.parquet psych201_mixed_effects.json jlens_access.parquet causal_interventions.parquet
intrinsic_dimension.parquet task_subspace_angles.parquet shared_trajectories.parquet
representation_sensitivities.parquet retained_information.parquet neural_validation_status.json
""".split()


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def verify(root):
    rows = json.loads((root / "manifests/file-manifest.json").read_text())["files"]
    paths = {}
    for name in FILES + ["12_make_results.py", "main.yaml"]:
        matches = [r for r in rows if Path(r["path"]).name == name]
        if len(matches) > 1:
            matches = [r for r in matches if Path(r["path"]).parent.name == "behavioral_8b"]
        if len(matches) != 1:
            raise ValueError("Missing or ambiguous archive member: " + name)
        row = matches[0]
        path = (root / row["path"]).resolve()
        if not path.is_relative_to(root) or not path.is_file() or path.stat().st_size != row["bytes"]:
            raise ValueError("Invalid archive member: " + name)
        if digest(path) != row["sha256"]:
            raise ValueError("Checksum differs: " + name)
        paths[name] = path
    for local in (SOURCE,):
        if local.read_bytes().replace(b"\r\n", b"\n") != paths[local.name].read_bytes().replace(b"\r\n", b"\n"):
            raise ValueError("Source version differs: " + local.name)
    if json.loads(paths["neural_validation_status.json"].read_text()).get("status") != "not_triggered":
        raise ValueError("Unexpected historical neural validation status")
    return paths


def render(paths, output):
    import matplotlib
    matplotlib.use("Agg")
    sys.path.insert(0, str(ROOT / "src"))
    spec = importlib.util.spec_from_file_location("legacy", SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    inputs = paths["shared_manifold.parquet"].parent
    for name in FILES:
        if name != "neural_validation_status.json" and paths[name].parent != inputs:
            raise ValueError("Expected a common original results directory")
    primary = json.loads(paths["primary_statistics.json"].read_text())
    module.CONFIG = paths["main.yaml"]
    module.RESULTS = inputs
    module.NEURAL_STATUS = paths["neural_validation_status.json"]
    module.REQUIRED_TABLES = {k: paths[p.name] for k, p in module.REQUIRED_TABLES.items()}
    module.FIGURES = output / "figures"
    module.SOURCE_DATA = output / "source_tables"
    output.mkdir(mode=0o700)
    module.make_figures(primary)
    if not all((module.FIGURES / f"Figure{i}.pdf").stat().st_size for i in range(1, 6)):
        raise RuntimeError("Incomplete figure export")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--render", type=Path)
    args = parser.parse_args()
    root = args.archive.resolve()
    paths = verify(root)
    print("Verified original sources and inputs for the historical layout only")
    if args.render:
        output = args.render.resolve()
        if output.is_relative_to(ROOT) or output.is_relative_to(root):
            parser.error("Select a fresh private directory outside both trees")
        render(paths, output)
