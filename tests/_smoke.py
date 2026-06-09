# dynamics/_smoke.py  (临时验证,验证后删除)
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config_final import OUTPUT_DIR
import dynamics.lib_dyn_io as io
import dynamics.lib_dyn_features as ft

OUT = OUTPUT_DIR / "dynamics"; OUT.mkdir(parents=True, exist_ok=True)
L = []
def w(s): print(s); L.append(str(s))

df = io.index_segments()
w(f"index_segments: total={len(df)}  kinds={df['kind'].value_counts().to_dict()}")
trans = df[df.kind == "transition"].reset_index(drop=True)
w(f"transitions: {len(trans)}  directions(top)={trans.apply(lambda r: r['from_q']+'->'+r['to_q'], axis=1).value_counts().head().to_dict()}")

seg = io.load_segment(trans.iloc[0]["path"])
w(f"\nsample: {trans.iloc[0]['subject']} {trans.iloc[0]['session']} {seg['meta'].get('from_q')}->{seg['meta'].get('to_q')}")
for m in ("eeg", "ecg", "emg", "gsr"):
    d = seg[m]; w(f"  {m}: {d['data'].shape} sfreq={d['sfreq']} ch={d['ch_names']}")

t1, scl = ft.eda_tonic(seg)
w(f"\nEWS substrate SCL : len={len(scl)} range=[{np.nanmin(scl):.3f},{np.nanmax(scl):.3f}]")
t2, hr = ft.hr_tachogram(seg)
w(f"EWS substrate HR  : len={len(hr)} mean={np.nanmean(hr):.1f}bpm")
t3, al = ft.eeg_alpha_envelope(seg)
w(f"EWS substrate alpha: len={len(al)} mean={np.nanmean(al):.3f}")

wf = ft.window_features(seg)
w(f"\nwindow_features: shape={wf.shape}")
w("cols: " + ", ".join(wf.columns))
w(wf.head(3).round(3).to_string())
w("\nSMOKE_OK")
(OUT / "smoke.txt").write_text("\n".join(L), encoding="utf-8")
