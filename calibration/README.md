# Calibration Clips (Gitignored)

Store your personal calibration clips here, organized by exercise ID:

```text
calibration/
  bodyweight_squat/
    20261228-090000.mp4
    20261228-090000.poses.jsonl
    20261228-090000.truth.json
```

All `.mp4`, `.mov`, `.webm`, `.mkv`, `.poses.jsonl`, `.truth.json`, and `.overlay.mp4` files inside
`calibration/` are gitignored so personal gym footage is never committed accidentally.

Run `gym-tracker calibrate verify` to test your exercise config against all recorded truth files.
