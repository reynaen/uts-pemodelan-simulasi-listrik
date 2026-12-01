import io
import os
import json
import base64

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from flask import Flask, request, render_template

from model import run_ode

app = Flask(__name__)
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.json")

def load():
    with open(RES) as f:
        return json.load(f)


def num(form, key, default):
    try:
        return float(form.get(key, default))
    except (TypeError, ValueError):
        return float(default)


@app.route("/", methods=["GET", "POST"])
def index():
    if not os.path.exists(RES):
        return render_template("index.html", err="results.json belum ada. Jalankan notebook Colab lebih dulu dan letakkan hasilnya di folder ini.")
    R = load()
    pb = R["p_base"]
    last = R["meta"]["last_year"]
    d = dict(g=round(pb["g"] * 100, 3), m=pb["m"] * 100, m0=pb["m0"] * 100, tau=pb["tau"],
             delta=pb["delta"] * 100, LF=round(pb["LF"], 4), end=R["meta"]["end_year"], amb=R["meta"]["rm_aman"] * 100)
    if request.method == "POST":
        f = request.form
        d = {k: num(f, k, d[k]) for k in d}
    d["end"] = int(max(last + 2, min(2100, d["end"])))
    d["tau"] = max(0.5, d["tau"])
    d["LF"] = min(0.95, max(0.2, d["LF"]))
    p = dict(g=d["g"] / 100, m=d["m"] / 100, m0=d["m0"] / 100, tau=d["tau"], delta=d["delta"] / 100, LF=d["LF"])
    t = np.arange(0, d["end"] - last + 1, dtype=float)
    r = run_ode(p, R["E_last"], t)
    yrs = (last + r["t"]).astype(int)
    amb = d["amb"] / 100
    below = [int(y) for y, rm in zip(yrs, r["RM"]) if y > last and rm < amb]
    if below:
        status, cls = f"Margin cadangan turun di bawah {d['amb']:.1f}% mulai tahun {below[0]}.", "bad"
    else:
        status, cls = f"Margin cadangan tetap di atas {d['amb']:.1f}% sampai tahun {d['end']}.", "ok"

    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    ax[0].plot(yrs, r["D"] / 1000, "k-", label="Beban puncak D")
    ax[0].plot(yrs, r["K"] / 1000, "b--", label="Kapasitas K")
    ax[0].set_ylabel("GW"); ax[0].legend(); ax[0].grid(alpha=.3)
    ax[1].plot(yrs, r["RM"] * 100, "g-")
    ax[1].axhline(d["amb"], color="r", ls=":")
    ax[1].set_ylabel("Margin cadangan (%)"); ax[1].grid(alpha=.3)
    plt.tight_layout()
    buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=110); plt.close(fig)
    img = base64.b64encode(buf.getvalue()).decode()
    step = max(1, len(yrs) // 12)
    rows = [(int(y), f"{e:,.0f}", f"{dd:,.0f}", f"{k:,.0f}", f"{rm*100:.1f}")
            for y, e, dd, k, rm in list(zip(yrs, r["E"], r["D"], r["K"], r["RM"]))[::step]]
    return render_template("index.html", err=None, v=d, status=status, cls=cls, img=img, rows=rows)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
