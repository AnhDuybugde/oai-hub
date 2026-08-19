# Competition Checklist

## DATA
- [ ] Train/test loaded correctly; IDs, target, and paths confirmed.
- [ ] No train/test mix-up; missing, corrupt, duplicate, and malformed samples checked.

## SPLIT
- [ ] Split strategy matches the data: stratified, grouped, or time-aware as needed.
- [ ] Leakage risks checked.

## MODEL / METRIC
- [ ] Quick baseline runs end-to-end and input/output shapes are correct.
- [ ] Competition metric, direction (higher/lower), and local implementation verified.

## TRAINING / INFERENCE
- [ ] QUICK_MODE works; best and last checkpoints are written.
- [ ] Best checkpoint restored; `model.eval()` and inference mode used.
- [ ] Test order is preserved.

## SUBMISSION
- [ ] Correct row count, exact columns, IDs, labels/ranges, and ordering.
- [ ] No NaN/Inf; boxes/masks/token records are valid.
- [ ] `submission.csv` opens and assert-based validation passes.
