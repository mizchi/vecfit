#!/usr/bin/env bash
# 評価用の線画データを data/ (git には入れない) に取ってきて、PNG に描画する。
#
#   data/lucide/   Lucide の線アイコン (ISC)。元の SVG をそのまま使う
#   data/kanjivg/  KanjiVG の漢字の画 (CC BY-SA 3.0)。注釈・筆順の番号を除いた SVG
#   data/quickdraw/ Quick, Draw! の手描きの落書き (CC BY 4.0)。筆跡の点列を、太さ一定の線の SVG にしたもの
#
# Lucide と KanjiVG は版を固定し、決めた一覧だけを raw.githubusercontent.com から 1 つずつ取る。
# Quick, Draw! は 2017 年公開のまま変わらない ndjson (分類ごとに 1 ファイル、数十 MB) の先頭だけを
# storage.googleapis.com から取り、AI に認識された絵を先頭から決まった数だけ使う。
# 取り済みのファイルは取り直さない (描画は毎回やり直す)。評価は:
#
#   ./target/release/vecfit eval-set --n 0 --extra-dir data/lucide,data/kanjivg,data/quickdraw --strokes --out-dir /tmp/lineart
#
# 大きさは LUCIDE_SIZE / KANJIVG_SIZE / QUICKDRAW_SIZE で変えられる
# (線の太さは Lucide が 24 マス中 2、KanjiVG が 109 マス中 3、Quick, Draw! が 272 マス中 6)。
set -euo pipefail

cd "$(dirname "$0")/.."

LUCIDE_VERSION=1.94.0
KANJIVG_VERSION=r20260714
# 96px で線は 8px、160px で線は 4.4px ほど
LUCIDE_SIZE=${LUCIDE_SIZE:-96}
KANJIVG_SIZE=${KANJIVG_SIZE:-160}
# 192px で線は 4.2px ほど
QUICKDRAW_SIZE=${QUICKDRAW_SIZE:-192}

LUCIDE_ICONS="house search settings user heart star camera bell calendar cloud mail phone lock map-pin
list-music pencil trash shopping-cart sun moon umbrella coffee motorbike anchor feather key leaf scissors
face-slightly-smiling zap wifi globe"
# 画の少ないものから多いものまで、交わり・つながりの多い字を混ぜる。KanjiVG のファイル名 (Unicode の 5 桁) で書く:
# 水火木金土日月山川田人口目耳手足雨花空学校生先年気森林車音字糸竹
KANJI="06c34 0706b 06728 091d1 0571f 065e5 06708 05c71
05ddd 07530 04eba 053e3 076ee 08033 0624b 08db3
096e8 082b1 07a7a 05b66 06821 0751f 05148 05e74
06c17 068ee 06797 08eca 097f3 05b57 07cf8 07af9"
# 線の少ないもの (顔・魚) から、交わりと閉じた線の多いもの (自転車・時計) まで。分類ごとに QUICKDRAW_PER 枚
QUICKDRAW_CATEGORIES="cat house bicycle tree face fish flower clock"
QUICKDRAW_PER=${QUICKDRAW_PER:-4}

VECFIT=${VECFIT:-target/release/vecfit}
if [ ! -x "$VECFIT" ]; then
    cargo build --release
fi

fetch() { # URL 保存先
    if [ ! -s "$2" ]; then
        curl -fsSL --retry 3 -o "$2.tmp" "$1"
        mv "$2.tmp" "$2"
    fi
}

# --- Lucide
d=data/lucide
mkdir -p "$d"
base="https://raw.githubusercontent.com/lucide-icons/lucide/$LUCIDE_VERSION"
fetch "$base/LICENSE" "$d/LICENSE"
for name in $LUCIDE_ICONS; do
    fetch "$base/icons/$name.svg" "$d/$name.svg"
    "$VECFIT" render "$d/$name.svg" "$d/$name.png" --size "$LUCIDE_SIZE" >/dev/null
done
printf 'Lucide %s (https://lucide.dev, ISC License: LICENSE)\n%s px で描画\n' "$LUCIDE_VERSION" "$LUCIDE_SIZE" >"$d/SOURCE"
echo "$d: $(ls "$d"/*.png | wc -l) 枚 (${LUCIDE_SIZE}px)"

# --- KanjiVG
d=data/kanjivg
mkdir -p "$d/orig"
base="https://raw.githubusercontent.com/KanjiVG/kanjivg/$KANJIVG_VERSION"
fetch "$base/COPYING" "$d/COPYING"
for code in $KANJI; do
    fetch "$base/kanji/$code.svg" "$d/orig/$code.svg"
    # 描画に効かない部分 (著作権の注釈・DOCTYPE・kvg: の属性・id) と、筆順の番号 (灰色の文字) を除く。
    # 元の SVG の大きさ (bytes) を、描かれる線だけで比べるため
    perl -0777 -pe '
        s/<\?xml.*?\?>\s*//s;
        s/<!--.*?-->\s*//s;
        s/<!DOCTYPE.*?\]>\s*//s;
        s/<g id="kvg:StrokeNumbers.*?<\/g>\s*//s;
        s/ (?:kvg:\w+|id|xmlns:kvg)="[^"]*"//g;
    ' "$d/orig/$code.svg" >"$d/$code.svg"
    "$VECFIT" render "$d/$code.svg" "$d/$code.png" --size "$KANJIVG_SIZE" >/dev/null
done
printf 'KanjiVG %s (https://kanjivg.tagaini.net, CC BY-SA 3.0: COPYING)\n注釈・筆順の番号を除いたもの。元は orig/\n%s px で描画\n' \
    "$KANJIVG_VERSION" "$KANJIVG_SIZE" >"$d/SOURCE"
echo "$d: $(ls "$d"/*.png | wc -l) 枚 (${KANJIVG_SIZE}px)"

# --- Quick, Draw!
# simplified 版の点列は 0〜255 の正方形に収めてある。各筆跡を 1 つの subpath にし、
# 太さ 6 の丸い端・丸い継ぎ目の線で描く (viewBox は太さの分だけ広げる)
d=data/quickdraw
mkdir -p "$d/raw"
fetch https://raw.githubusercontent.com/googlecreativelab/quickdraw-dataset/master/LICENSE "$d/LICENSE"
: >"$d/SOURCE.tmp"
for cat in $QUICKDRAW_CATEGORIES; do
    raw="$d/raw/$cat.head.ndjson"
    if [ ! -s "$raw" ]; then
        # 先頭 128 KiB (認識された絵が数十枚入る)。最後の行は途中で切れるので、下で読み捨てる
        curl -fsSL --retry 3 -r 0-131071 -o "$raw.tmp" "https://storage.googleapis.com/quickdraw_dataset/full/simplified/$cat.ndjson"
        mv "$raw.tmp" "$raw"
    fi
    rm -f "$d/$cat"-*.svg "$d/$cat"-*.png
    CAT="$cat" PER="$QUICKDRAW_PER" OUT="$d" perl -MJSON::PP -ne '
        BEGIN { $k = 0 }
        my $j = eval { decode_json($_) } or next;
        next unless $j->{recognized};
        my $p = join "", map { my ($xs, $ys) = @$_; "M" . join(" ", map { "$xs->[$_] $ys->[$_]" } 0 .. $#$xs) } @{ $j->{drawing} };
        $k++;
        open my $fh, ">", "$ENV{OUT}/$ENV{CAT}-$k.svg" or die;
        print $fh qq{<svg xmlns="http://www.w3.org/2000/svg" viewBox="-8 -8 272 272"><path d="$p" fill="none" stroke="#000" stroke-width="6" stroke-linecap="round" stroke-linejoin="round"/></svg>\n};
        print "$ENV{CAT}-$k\t$j->{key_id}\n";
        exit if $k >= $ENV{PER};
    ' "$raw" >>"$d/SOURCE.tmp"
    for svg in "$d/$cat"-*.svg; do
        "$VECFIT" render "$svg" "${svg%.svg}.png" --size "$QUICKDRAW_SIZE" >/dev/null
    done
done
{
    printf "Quick, Draw! (https://github.com/googlecreativelab/quickdraw-dataset, CC BY 4.0: LICENSE)\n"
    printf "full/simplified/<分類>.ndjson の先頭から、認識された絵を %s 枚ずつ。%s px で描画\n" "$QUICKDRAW_PER" "$QUICKDRAW_SIZE"
    printf "ファイル名\tkey_id\n"
    cat "$d/SOURCE.tmp"
} >"$d/SOURCE"
rm "$d/SOURCE.tmp"
echo "$d: $(ls "$d"/*.png | wc -l) 枚 (${QUICKDRAW_SIZE}px)"
