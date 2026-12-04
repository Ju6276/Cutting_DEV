"""Export the current real scene with portable assets, then verify it."""
from pathlib import Path
import argparse, json, shutil, sys
import mujoco
ROOT = Path(__file__).resolve().parents[1]
def build(output):
    output = Path(output).resolve()
    source = ROOT / "scene"
    if output == source.resolve() or source.resolve() in output.parents:
        raise ValueError("Export to a separate directory")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Output must be empty; do not mix old and current assets")
    shutil.copytree(source, output, dirs_exist_ok=True)
    sys.path.insert(0, str(ROOT))
    from verify_scene import verify
    result = verify(output)
    (output / "checks.json").write_text(json.dumps(result, indent=2) + "\n")
    model = mujoco.MjModel.from_xml_path(str(output / "scene.xml"))
    mujoco.mj_saveModel(model, str(output / "scene.mjb"))
    return result
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(json.dumps(build(parser.parse_args().output), indent=2))
