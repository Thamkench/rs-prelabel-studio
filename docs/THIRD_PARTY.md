# Third-Party Components

## Seg2Change

- Upstream project: `Seg2Change`
- Local engine source in this repository: [seg2change](/home/wxp/dataDisksda1/Ricardo/project/rs_prelabel_studio/seg2change)
- Current policy: keep upstream code untouched and integrate through task-level adapters.

## Integration Principle

- Business code depends on `adapters/`.
- Adapter implementations can call into `seg2change/` scripts or refactored helper functions.
- Avoid editing upstream files unless there is no stable extension point.
- If upstream modifications become necessary later, record them under `patches/seg2change/`.
