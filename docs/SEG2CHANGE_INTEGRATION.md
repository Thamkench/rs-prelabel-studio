# Seg2Change Integration Notes

## Current State

- `seg2change/` remains in place and is not modified by this refactor.
- The web product layer has been split into:
  - `frontend/`
  - `backend/`
  - `adapters/`
  - `configs/`

## Adapter Boundary

- `adapters/segmentation.py`
- `adapters/building_change.py`
- `adapters/semantic_change.py`
- `adapters/alignment.py`

These adapters are defined by task capability, not by Seg2Change internals such as SAM3 or SegEarth-OV3 submodules.

## Semantic Change Execution

- The project no longer depends on user-authored scripts inside `seg2change/` such as `prelabel.py` or `infer_semantic_change_6cls.py`.
- A rewritten project-owned pipeline now lives at:
  - `backend/services/pipelines/semantic_change_pipeline.py`
- The CLI entry for this pipeline is:
  - `python scripts/run_semantic_change.py <pipeline_config.json>`
- This pipeline reuses upstream engine components from `seg2change/`:
  - `seg_model_sam3.py`
  - `model/backbone/dinov2.py`
  - `model/ovcd/change_head_fdr_dino.py`
- Runtime class files and pipeline configs are generated under each task directory:
  - `outputs/<task_id>/runtime/`

## Next Integration Steps

1. Add a project-owned single-image segmentation pipeline matching the same runtime model.
2. Add alignment and same-grid preprocessing before dual-temporal inference.
3. Expose task execution through an async job runner instead of manual CLI triggering.
4. Add overlap fusion so stride can differ from patch size.
