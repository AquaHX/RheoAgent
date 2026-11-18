"""Readouts in the format of the earlier batches (readouts.csv per trial).
Stop = detected rotation start + 7.85 s (commanded duration); the motion after the stop (dripping, handling) makes
the motion-based end unreliable here, while the start is clean. OCR: first-pass seven-segment reader (ocr_raw.csv),
which read every frame of these videos; isolated transients flagged by a 7-sample median (> max(2 g, 3%))."""
import csv, json, sys
from pathlib import Path
import numpy as np
from scipy.ndimage import median_filter
ROOT = Path(sys.argv[1]); stops = json.loads((ROOT/'roi/motion_stops.json').read_text()); summary = {}
DUR = 7.85
for video, s in sorted(stops.items()):
    d = ROOT/s['material']/video; stop = round(s['start']+DUR, 2)
    rows = list(csv.DictReader((d/'ocr_raw.csv').open()))
    t = np.array([float(r['video_time_s']) for r in rows])
    mass = [None if r['mass_g'] in ('', 'None') else float(r['mass_g']) for r in rows]
    post = [i for i in range(len(rows)) if t[i] >= stop and mass[i] is not None]
    vals = np.array([mass[i] for i in post]); med = median_filter(vals, size=7, mode='nearest')
    transient = {post[j] for j in range(len(post)) if abs(vals[j]-med[j]) > max(2., .03*abs(med[j]))}
    out = []
    for i, r in enumerate(rows):
        note = 'before_stop' if t[i] < stop else 'unreadable' if mass[i] is None else \
            'isolated display/scale transient; retained in raw data' if i in transient else ''
        out.append(dict(material=s['material'], video=video, sample=i, video_time_s=t[i], time_after_stop_s=round(t[i]-stop, 6),
                        raw_mass_g=mass[i], mass_g=mass[i], readout_method='seven_segment_ocr', fit_included=int(note == ''), note=note))
    with (d/'readouts.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, out[0]); w.writeheader(); w.writerows(out)
    incl = [o for o in out if o['fit_included']]
    summary[video] = dict(material=s['material'], rotation_start_video_time_s=s['start'], stop_video_time_s=stop, stop_uncertainty_s=.4,
                          stop_method='rotation start from upper-band motion + 7.85 s command', motion_end_detected_s=s['stop'],
                          n_included=len(incl), n_transient=len(transient), last_included_time_after_stop_s=incl[-1]['time_after_stop_s'],
                          last_included_mass_g=incl[-1]['mass_g'])
    print(video, summary[video])
(ROOT/'readouts_summary.json').write_text(json.dumps(summary, indent=1))
