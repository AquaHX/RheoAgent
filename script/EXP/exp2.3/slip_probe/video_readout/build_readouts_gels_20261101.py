"""Readouts in the format of the 2026-10-24/27 batches: OCR, corrections read by eye, stop from cup motion."""
import csv, json, sys
from pathlib import Path
import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d

ROOT = Path(sys.argv[1])
stops = json.loads((ROOT/'roi/motion_stops.json').read_text()); runs = json.loads((ROOT/'roi/runs.json').read_text())
# Display values read by eye for runs of identical OCR output after the stop (run index -> value).
CORRECTIONS = {
    'IMG_5807': {14: 39.0, 16: 39.0, 18: 48.3},
    'IMG_5808': {10: 37.0, 11: 37.0, 12: 37.0, 13: 37.0, 14: 37.0, 16: 37.0, 18: 37.0, 22: 44.3},
    'IMG_5809': {8: 34.2, 9: 35.7, 11: 35.8},
    'IMG_5817': {2: 34.6, 5: 44.0, 13: 81.8, 17: 84.9, 18: 84.9, 19: 84.9, 21: 84.9, 23: 84.9, 25: 84.9, 26: 91.5, 27: 91.6},
    'IMG_5818': {0: 13.5, 1: 13.5, 2: 51.9, 4: 57.4, 6: 73.0, 8: 72.0, 12: 93.5, 13: 91.4, 15: 91.4, 17: 91.4, 18: 91.4,
                 19: 91.4, 23: 107.3, 25: 107.3},
    'IMG_5819': {8: 74.8, 10: 76.0, 11: 93.6, 14: 85.9, 18: 98.2, 19: 94.9, 20: 94.8, 21: 94.7, 22: 94.6, 23: 94.5, 25: 94.5},
}
TARE_G = {'IMG_5818': 13.5}   # receiver not tared: display read 13.5 g before the pour
# Display jumps 44.3 -> 45.0 -> 50.0 g after 51.7 s while the setup is handled.
END_CUTOFF_S = {'IMG_5808': 51.8}
summary = {}
for video, s in sorted(stops.items()):
    d = ROOT/s['material']/video
    rows = list(csv.DictReader((d/'ocr_v2.csv').open()))
    t = np.array([float(r['video_time_s']) for r in rows])
    raw = [None if r['mass_g'] in ('', 'None') else float(r['mass_g']) for r in rows]
    mass, method = list(raw), ['seven_segment_ocr']*len(rows)
    for k, value in CORRECTIONS.get(video, {}).items():
        for i in runs[video][k]:
            mass[i], method[i] = value, 'manual_review'
    # End of recording: handling at the end of the video shows as a motion rise in its last 6 s. Earlier
    # motion after the stop is gel falling from the lip (the cup is still) and is kept.
    tm, mo = np.loadtxt(d/'cup_motion_upper_10hz.csv', delimiter=',', skiprows=1).T
    sm = uniform_filter1d(mo, 3); quiet = np.median(sm[(tm > s['stop']+2) & (tm < s['stop']+8)])
    peak = np.percentile(sm[(tm > s['start']) & (tm < s['stop'])], 90)
    late = np.flatnonzero((tm > tm[-1]-6) & (sm > quiet+.5*(peak-quiet)))
    cutoff = float(tm[late[0]]-.5) if len(late) else float(t[-1]+1)
    cutoff = END_CUTOFF_S.get(video, cutoff)
    post = [i for i in range(len(rows)) if s['stop']-1e-6 <= t[i] <= cutoff and mass[i] is not None]
    vals = np.array([mass[i] for i in post])
    med = median_filter(vals, size=7, mode='nearest')
    transient = {post[j] for j in range(len(post)) if abs(vals[j]-med[j]) > max(2., .03*abs(med[j]))}
    out = []
    for i, r in enumerate(rows):
        if t[i] < s['stop']:
            inc, note = 0, 'before_stop'
        elif mass[i] is None:
            inc, note = 0, 'unreadable'
        elif t[i] > cutoff:
            inc, note = 0, 'after end-of-recording handling'
        elif i in transient:
            inc, note = 0, 'isolated display/scale transient; retained in raw data'
        else:
            inc, note = 1, ''
        out.append(dict(material=s['material'], video=video, sample=i, video_time_s=t[i], time_after_stop_s=round(t[i]-s['stop'], 6),
                        raw_mass_g=raw[i], mass_g=mass[i], readout_method=method[i], fit_included=inc, note=note))
    with (d/'readouts.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, out[0]); w.writeheader(); w.writerows(out)
    incl = [o for o in out if o['fit_included']]
    summary[video] = dict(material=s['material'], stop_video_time_s=s['stop'], stop_uncertainty_s=.4,
                          stop_method='cup motion (upper band, 10 Hz); rotation length checked against the command',
                          rotation_detected_s=round(s['dur'], 2), end_cutoff_video_time_s=round(cutoff, 2), tare_g=TARE_G.get(video, 0.),
                          n_included=len(incl), n_transient=len(transient), n_manual=sum(m == 'manual_review' for m in method),
                          last_included_time_after_stop_s=incl[-1]['time_after_stop_s'], last_included_mass_g=incl[-1]['mass_g'])
    print(video, summary[video])
(ROOT/'readouts_summary.json').write_text(json.dumps(summary, indent=1))
