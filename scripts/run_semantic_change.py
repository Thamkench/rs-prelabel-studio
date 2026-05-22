from __future__ import annotations

import argparse
import json

from backend.services.pipelines.semantic_change_pipeline import load_pipeline_config, run_semantic_change_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Run semantic change pipeline from a generated runtime config.")
    parser.add_argument("config", help="Path to runtime pipeline_config.json")
    args = parser.parse_args()

    config = load_pipeline_config(args.config)
    result = run_semantic_change_pipeline(config)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
