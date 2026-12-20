"""別の実装 (vtracer) の出力を、vecfit score で同じ目標で採点するための manifest を作る。

使い方:
    vecfit eval-set --out-dir DIR ...         # DIR/images と DIR/manifest.tsv ができる
    pip install vtracer                       # 1.0 系 (Config / convert_file)
    python scripts/vtracer_manifest.py DIR    # DIR/vtracer/ と DIR/manifest_vt.tsv を書く
    vecfit score DIR/manifest_vt.tsv

手法は 2 つ:
- "vtracer 既定": 既定の設定 1 つ
- "vtracer 探索": 下の GRID の 48 通り。score が画像ごとに、目標を満たす最小の出力を選ぶ
"""

import itertools
import os
import sys

import vtracer

# mode, filter_speckle, color_precision, layer_difference, path_precision
GRID = list(itertools.product(["spline", "polygon"], [1, 4], [6, 8], [8, 16], [0, 1, 2]))


def main(d: str) -> None:
    rows = []
    with open(os.path.join(d, "manifest.tsv"), encoding="utf-8") as fh:
        base = fh.read()
    if base and not base.endswith("\n"):
        base += "\n"
    # 入力は今の manifest に載っている画像だけ (ディレクトリに前の実行の画像が残っていても拾わない)
    listed = [line.split("\t")[1] for line in base.splitlines()[1:] if line and not line.startswith("#")]
    images = sorted({os.path.basename(p) for p in listed if p.startswith("images/")})

    def convert(src: str, rel: str, cfg) -> None:
        os.makedirs(os.path.join(d, os.path.dirname(rel)), exist_ok=True)
        vtracer.convert_file(os.path.join(d, "images", src), os.path.join(d, rel), cfg)

    for f in images:
        stem = f[:-4]
        for gi, (mode, speckle, cp, ld, pp) in enumerate(GRID):
            rel = f"vtracer/{gi}/{stem}.svg"
            cfg = vtracer.Config(mode=mode, filter_speckle=speckle, color_precision=cp, layer_difference=ld, path_precision=pp)
            convert(f, rel, cfg)
            rows.append(("vtracer 探索", f"images/{f}", rel))
        rel = f"vtracer/default/{stem}.svg"
        convert(f, rel, None)
        rows.append(("vtracer 既定", f"images/{f}", rel))
    out = os.path.join(d, "manifest_vt.tsv")
    with open(out + ".tmp", "w", encoding="utf-8") as fh:
        fh.write(base + "".join("\t".join(r) + "\n" for r in rows))
    os.replace(out + ".tmp", out)
    print(f"-> {out} ({len(rows)} 行を追加)")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
