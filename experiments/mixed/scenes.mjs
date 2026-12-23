// 写真・図形・文字が混ざった評価用の画像を、正解つきで作る。
//
//   node experiments/mixed/scenes.mjs [出力先 = data/mixed] [split ごとの枚数 = 24 (dev6〜dev9・glass・plate・test はその倍)] [作る split (, 区切り。無ければ全部)]
//
// HTML のレイアウトを Chromium (Playwright) で描き、PNG と JPEG (q=80) で保存する。
// 同じレイアウトを、写真 = 赤・図形 = 緑・文字 = 青で塗り直したものを正解にする (影と半透明の幕は消し、その下のものの種類とする)。
// 文字の行の枠 (x y 幅 高さ) は、描いた文字の枠を DOM から取る。
//
// 出力: <出力先>/<dev|dev2|…|dev9|glass|plate|test>/NN-<レイアウト>.{png,jpg,truth.png,lines.tsv}
// 写真は COCO val2017 のうち CC BY 2.0 と「No known copyright restrictions」のもの (photos.tsv に出典)。
// dev〜dev9 と glass (透ける面だけ)・plate (白黒の面だけ) は手法の調整用、test は評価用。写真・レイアウトの一部・字体を分けてある。
// dev2〜dev9 は、初めは評価用だった (README の「結果」)。
import { mkdirSync, existsSync, readFileSync, readdirSync, unlinkSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { createRequire } from "node:module";

const require = createRequire(import.meta.url);
const { chromium } = require("playwright");
const here = dirname(fileURLToPath(import.meta.url));
const out = process.argv[2] ?? join(here, "../../data/mixed");
const per = Number(process.argv[3] ?? 24);
const only = process.argv[4];

const photos = readFileSync(join(here, "photos.tsv"), "utf8").split("\n").filter((l) => l && !l.startsWith("#"))
  .map((l) => { const [id, split, license, source] = l.split("\t"); return { id, split, license, source }; });

mkdirSync(join(out, "photos"), { recursive: true });
await Promise.all(photos.map(async (p) => {
  p.path = join(out, "photos", `${p.id}.jpg`);
  if (existsSync(p.path)) return;
  // images.cocodataset.org の S3 のバケット
  const url = `https://s3.amazonaws.com/images.cocodataset.org/val2017/${p.id.padStart(12, "0")}.jpg`;
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: ${r.status}`);
  writeFileSync(p.path, Buffer.from(await r.arrayBuffer()));
}));
writeFileSync(join(out, "photos", "SOURCE"),
  "COCO val2017 (https://cocodataset.org) の写真\nid\tsplit\tlicense\tsource\n" + photos.map((p) => [p.id, p.split, p.license, p.source].join("\t")).join("\n") + "\n");
for (const p of photos) p.uri = "data:image/jpeg;base64," + readFileSync(p.path).toString("base64");

// splitmix64 の代わりの小さな乱数 (mulberry32)
function rng(seed) {
  let a = seed >>> 0;
  const next = () => { a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 2 ** 32; };
  return { f: (lo, hi) => lo + (hi - lo) * next(), i: (lo, hi) => Math.floor(lo + (hi - lo + 1) * next()), pick: (xs) => xs[Math.floor(next() * xs.length)], p: (q) => next() < q };
}

const FONTS = {
  dev: ["'IPAPGothic'", "'Liberation Sans', 'IPAPGothic'", "'DejaVu Sans', 'WenQuanYi Zen Hei'", "'Liberation Serif', 'IPAPGothic'"],
  dev2: ["'WenQuanYi Zen Hei'", "'Open Sans', 'Lato', 'WenQuanYi Zen Hei'", "'FreeSans', 'IPAGothic'", "'FreeSerif', 'IPAGothic'"],
  dev3: ["'Inter', 'IPAGothic'", "'Caladea', 'IPAPGothic'", "'Carlito', 'WenQuanYi Zen Hei'", "'Unifont'", "'DejaVu Serif', 'IPAGothic'"],
  dev4: ["'Bitstream Charter', 'IPAPGothic'", "'Inter', 'WenQuanYi Zen Hei'", "'Liberation Sans', 'IPAGothic'", "'Lato', 'Carlito', 'IPAPGothic'", "'FreeSans', 'WenQuanYi Zen Hei'"],
  dev5: ["'Loma', 'WenQuanYi Zen Hei'", "'Inter Display', 'IPAPGothic'", "'JetBrains Mono', 'IPAGothic'", "'Courier 10 Pitch', 'WenQuanYi Zen Hei'", "'FreeSerif', 'IPAPGothic'"],
  dev6: ["'Liberation Serif', 'IPAGothic'", "'DejaVu Sans', 'IPAPGothic'", "'Carlito', 'IPAGothic'", "'Inter', 'IPAPGothic'", "'Caladea', 'WenQuanYi Zen Hei'", "'Liberation Mono', 'IPAPGothic'"],
  glass: ["'Inter', 'IPAPGothic'", "'Liberation Sans', 'IPAGothic'", "'DejaVu Serif', 'WenQuanYi Zen Hei'"],
  dev7: ["'Inter Display', 'IPAGothic'", "'FreeSans', 'IPAPGothic'", "'Bitstream Charter', 'WenQuanYi Zen Hei'", "'Liberation Sans', 'IPAPGothic'", "'Loma', 'IPAGothic'", "'DejaVu Sans', 'WenQuanYi Zen Hei'"],
  plate: ["'DejaVu Sans', 'IPAPGothic'", "'Inter', 'WenQuanYi Zen Hei'", "'Liberation Serif', 'IPAGothic'"],
  dev8: ["'Caladea', 'IPAPGothic'", "'Carlito', 'IPAGothic'", "'FreeSerif', 'WenQuanYi Zen Hei'", "'JetBrains Mono', 'IPAPGothic'", "'Carlito', 'WenQuanYi Zen Hei'", "'Courier 10 Pitch', 'IPAGothic'"],
  dev9: ["'FreeMono', 'IPAPGothic'", "'Bitstream Charter', 'IPAGothic'", "'Loma', 'IPAPGothic'", "'Inter Display', 'WenQuanYi Zen Hei'", "'DejaVu Serif', 'IPAPGothic'", "'DejaVu Sans Mono', 'IPAGothic'"],
  test: ["'Liberation Mono', 'WenQuanYi Zen Hei'", "'Caladea', 'IPAGothic'", "'Open Sans', 'IPAPGothic'", "'Liberation Serif', 'WenQuanYi Zen Hei'", "'Lato', 'IPAGothic'", "'FreeMono', 'WenQuanYi Zen Hei'"],
};
const HEAD = ["高原の朝を歩く", "海辺のまちの記録", "Slow Morning", "野鳥の観察ノート", "Field Guide 2024", "冬の食卓", "町の地図をつくる", "Open Studio", "森とくらす", "旅の準備リスト", "Harvest Notes", "星を見る夜"];
const SUB = ["標高1200mの気温と湿度を一週間はかる", "A short walk through the northern valley", "全12回・土曜の午後に開催", "みんなで調べてまとめた小さな図鑑", "Photographs and drawings, volume three", "参加は無料です。持ち物は筆記用具だけ。"];
const BODY = ["朝の空気は冷たく、草の先に細かい露がついていた。道は東へゆるやかに下り、沢の音が近づいてくる。", "The path follows the river for two miles before turning toward the old mill and the orchard.", "観測は毎日同じ時刻に行い、気温・湿度・風向を記録用紙に書き込む。数字は最後に表にまとめる。"];
const TAG = ["第3回", "NEW", "10:30", "展示中", "Vol.7", "72%", "A-2", "+15"];
const LABEL = ["くわしく見る", "Read more", "次の章へ", "地図を開く"];
const PAL = [["#e8452c", "#fff4e0", "#1d2b3a"], ["#1463c8", "#ffffff", "#ffcf33"], ["#0b7a53", "#f3f8ee", "#e2562f"], ["#5b2a86", "#fdf7ff", "#f4a300"], ["#222222", "#f5f5f2", "#d0021b"], ["#ff7aa2", "#ffffff", "#2f3e6e"]];

/** 部品: class は正解の種類 (photo / graphic / text)。veil (半透明の幕) は、正解では消す */
const css = (o) => Object.entries(o).map(([k, v]) => `${k}:${v}`).join(";");
const box = (x, y, w, h, o = {}) => css({ position: "absolute", left: `${x}px`, top: `${y}px`, width: `${w}px`, height: `${h}px`, ...o });
const photo = (p, x, y, w, h, o = {}, pos = "50% 50%") => `<img class="photo" src="${p.uri}" style="${box(x, y, w, h, { "object-fit": "cover", "object-position": pos, ...o })}">`;
const rect = (x, y, w, h, bg, o = {}) => `<div class="graphic" style="${box(x, y, w, h, { background: bg, ...o })}"></div>`;
const veil = (x, y, w, h, bg, o = {}) => `<div class="veil" style="${box(x, y, w, h, { background: bg, ...o })}"></div>`;
const text = (s, x, y, w, size, color, o = {}) => `<div class="text" style="${css({ position: "absolute", left: `${x}px`, top: `${y}px`, width: `${w}px`, "font-size": `${size}px`, color, "line-height": 1.3, ...o })}">${s}</div>`;

const outline = (px, c) => ({ "-webkit-text-stroke": `${px}px ${c}`, "paint-order": "stroke fill" });
const shadow = (px, c) => ({ "text-shadow": `0 ${px}px ${2 * px}px ${c}` });

function bars(r, x, y, w, h, [c1, , c3], ink) {
  const n = r.i(4, 7), bw = w / n;
  let s = `<svg class="graphic" style="${box(x, y, w, h)}" viewBox="0 0 ${w} ${h}">`;
  for (let i = 0; i < n; i++) { const v = r.f(0.2, 0.95) * (h - 24); s += `<rect x="${i * bw + 4}" y="${h - 20 - v}" width="${bw - 8}" height="${v}" fill="${i % 3 == 2 ? c3 : c1}"/>`; }
  s += `<path d="M0 ${h - 20}H${w}" stroke="${ink}" stroke-width="2" fill="none"/></svg>`;
  for (let i = 0; i < n; i++) s += text(String(r.i(1, 12)), x + i * bw, y + h - 18, bw, 12, ink, { "text-align": "center" });
  return s;
}
function line(r, x, y, w, h, [c1, , c3], ink) {
  const pts = [...Array(8)].map((_, i) => `${(i * w) / 7} ${r.f(0.1, 0.9) * h}`);
  return `<svg class="graphic" style="${box(x, y, w, h)}" viewBox="0 0 ${w} ${h}"><path d="M0 ${h}H${w}M0 0V${h}" stroke="${ink}" stroke-width="2" fill="none"/><path d="M${pts.join("L")}" stroke="${c1}" stroke-width="4" fill="none" stroke-linejoin="round"/>${pts.map((p) => `<circle cx="${p.split(" ")[0]}" cy="${p.split(" ")[1]}" r="5" fill="${c3}"/>`).join("")}</svg>`;
}
/** 小さな 2D の絵: 山と太陽、家、葉 */
function picto(r, x, y, s, [c1, , c3]) {
  const k = r.i(0, 2);
  const g = [
    `<circle cx="70" cy="28" r="14" fill="${c3}"/><path d="M5 85L38 30L58 62L68 48L95 85z" fill="${c1}"/><path d="M38 30L48 46L40 52L32 44z" fill="#fff"/>`,
    `<path d="M50 12L92 50H80V88H20V50H8z" fill="${c1}"/><rect x="42" y="58" width="16" height="30" fill="${c3}"/><circle cx="50" cy="40" r="7" fill="#fff"/>`,
    `<path d="M15 85C10 35 45 10 90 12C92 60 65 92 25 78z" fill="${c1}"/><path d="M15 88C35 60 50 45 76 28" stroke="${c3}" stroke-width="5" fill="none" stroke-linecap="round"/>`,
  ][k];
  return `<svg class="graphic" style="${box(x, y, s, s)}" viewBox="0 0 100 100">${g}</svg>`;
}
const badge = (r, x, y, d, bg, fg) => rect(x, y, d, d, bg, { "border-radius": "50%" }) + text(r.pick(TAG), x, y + d / 2 - d * 0.17, d, d * 0.26, fg, { "text-align": "center", "font-weight": 700 });
const pill = (r, x, y, w, h, bg, fg) => rect(x, y, w, h, bg, { "border-radius": `${h / 2}px` }) + text(r.pick(LABEL), x, y + h * 0.2, w, h * 0.45, fg, { "text-align": "center", "font-weight": 700 });

const LAYOUTS = {
  // 写真を全面に敷き、縁取り・影つきの文字と丸を載せる
  full(r, p, pal) {
    const [w, h] = r.pick([[640, 420], [560, 560], [420, 600]]), big = r.i(38, 58);
    const deco = r.pick([outline(r.i(4, 8), pal[0]), shadow(3, "rgba(0,0,0,.7)"), {}]);
    let s = photo(p[0], 0, 0, w, h);
    if (r.p(0.5)) s += veil(0, h * 0.55, w, h * 0.45, "linear-gradient(transparent, rgba(0,0,0,.65))");
    s += text(r.pick(HEAD), 24, h - big * 2.6, w - 48, big, "#fff", { "font-weight": 700, "white-space": "nowrap", ...deco });
    s += text(r.pick(SUB), 24, h - big * 1.15, w - 48, 17, "#fff", { "white-space": "nowrap" });
    return [w, h, s + badge(r, w - 130, 20, 108, pal[0], "#fff")];
  },
  // 無地の面と写真を並べ、見出し・本文・角丸のラベルを置く
  split(r, p, pal) {
    const [w, h] = r.pick([[720, 400], [640, 480]]), left = r.p(0.5), pw = Math.round(w * r.f(0.4, 0.55));
    const x = left ? pw + 26 : 26, tw = w - pw - 52;
    let s = rect(0, 0, w, h, pal[1]) + photo(p[0], left ? 0 : w - pw, 0, pw, h);
    s += text(r.pick(HEAD), x, 40, tw, r.i(26, 34), pal[2] === "#ffcf33" ? pal[0] : pal[2], { "font-weight": 700 });
    s += text(r.pick(BODY), x, 150, tw, 15, "#333") + pill(r, x, h - 80, Math.min(190, tw), 44, pal[0], "#fff");
    return [w, h, s];
  },
  // 紙面: 写真 2 枚 (角丸・丸)、図、本文
  page(r, p, pal) {
    const w = 640, h = 640;
    let s = rect(0, 0, w, h, "#fff") + rect(0, 0, w, 92, pal[0]) + text(r.pick(HEAD), 28, 22, w - 56, 34, "#fff", { "font-weight": 700, "white-space": "nowrap" });
    s += photo(p[0], 28, 116, 350, 240, { "border-radius": "14px" }) + photo(p[1], 420, 116, 180, 180, { "border-radius": "50%" });
    s += text(r.pick(BODY), 28, 376, 300, 14, "#222") + bars(r, 370, 330, 240, 170, pal, "#333");
    s += picto(r, 28, 510, 100, pal) + text(r.pick(SUB), 150, 545, 460, 18, "#222", { "white-space": "nowrap" });
    return [w, h, s];
  },
  // 切り抜いた写真を、なめらかな勾配や模様のある無地の面に置く
  cutout(r, p, pal) {
    const w = r.pick([600, 720]), h = r.pick([400, 600]), d = Math.min(w, h) * 0.62;
    const bg = r.pick([`linear-gradient(${r.i(0, 180)}deg, ${pal[1]}, ${pal[0]})`, `radial-gradient(circle at 60% 50%, #fff, ${pal[0]})`, `repeating-linear-gradient(45deg, ${pal[1]} 0 24px, #e9e4d8 24px 48px)`]);
    const clip = r.pick(["ellipse(50% 42% at 50% 50%)", "polygon(50% 0, 100% 38%, 82% 100%, 18% 100%, 0 38%)", "path('M20 60C60 -20 180 0 230 60S260 230 150 235S-20 160 20 60z')"]);
    let s = rect(0, 0, w, h, bg) + photo(p[0], w - d - 24, (h - d) / 2, d, d, { "clip-path": clip });
    s += text(r.pick(HEAD), 28, 36, w * 0.6, 40, "#1c1c1c", { "font-weight": 700, "white-space": "nowrap", ...outline(6, "#fff") });
    s += pill(r, 28, h - 74, 200, 46, pal[2], pal[2] === "#ffcf33" ? "#222" : "#fff") + badge(r, 40, h / 2 - 50, 96, pal[0], "#fff");
    return [w, h, s];
  },
  // 帯: 写真の上に不透明の帯、縦書き
  band(r, p, pal) {
    const [w, h] = r.pick([[640, 360], [480, 640]]), by = Math.round(h * r.f(0.3, 0.6));
    let s = photo(p[0], 0, 0, w, h) + rect(0, by, w, 96, pal[0]) + text(r.pick(HEAD), 0, by + 12, w, 36, "#fff", { "text-align": "center", "font-weight": 700, "white-space": "nowrap" });
    s += text(r.pick(SUB), 0, by + 64, w, 15, "#fff", { "text-align": "center", "white-space": "nowrap" });
    s += rect(w - 74, 14, 54, Math.min(by - 28, 230), "#fff") + text(r.pick(["春の野原", "山のうた", "海の道"]), w - 65, 24, 36, 28, "#111", { "writing-mode": "vertical-rl", width: "36px" });
    return [w, h, s];
  },
  // 写真を格子に並べ、それぞれに見出しの帯
  grid(r, p, pal) {
    const w = 660, h = 520;
    let s = rect(0, 0, w, h, "#f2f0ea") + text(r.pick(HEAD), 20, 12, 600, 30, "#222", { "font-weight": 700, "white-space": "nowrap" });
    for (let i = 0; i < 6; i++) {
      const x = 20 + (i % 3) * 210, y = 70 + Math.floor(i / 3) * 222;
      s += photo(p[i % p.length], x, y, 200, 160) + rect(x, y + 160, 200, 44, i % 2 ? pal[0] : "#444") + text(r.pick(TAG) + " " + r.pick(LABEL), x + 10, y + 170, 180, 17, "#fff", { "white-space": "nowrap" });
    }
    return [w, h, s];
  },
  // 図だけ (写真なし): 折れ線・棒・絵
  chart(r, p, pal) {
    const w = 640, h = 420;
    let s = rect(0, 0, w, h, pal[1]) + text(r.pick(HEAD), 30, 20, 580, 30, "#222", { "font-weight": 700, "white-space": "nowrap" });
    s += line(r, 40, 90, 330, 220, pal, "#444") + bars(r, 410, 90, 200, 220, pal, "#444") + picto(r, 40, 325, 80, pal) + text(r.pick(SUB), 140, 350, 460, 17, "#333", { "white-space": "nowrap" });
    return [w, h, s];
  },
  // 写真だけ
  plain(r, p) { return [600, 420, photo(p[0], 0, 0, 600, 420)]; },
  // 斜めの面と傾けた写真 (dev には無い)
  slant(r, p, pal) {
    const w = 640, h = 440, a = r.f(-8, 8);
    let s = rect(0, 0, w, h, pal[1]) + rect(-40, 0, w * 0.62, h, pal[0], { "clip-path": "polygon(0 0, 100% 0, 72% 100%, 0 100%)" });
    s += photo(p[0], 330, 60, 270, 200, { border: "10px solid #fff", "box-sizing": "border-box", transform: `rotate(${a}deg)` }) + photo(p[1], 400, 250, 200, 150, { transform: `rotate(${-a}deg)` });
    s += text(r.pick(HEAD), 26, 50, 300, 38, "#fff", { "font-weight": 700, ...shadow(2, "rgba(0,0,0,.5)") }) + text(r.pick(BODY), 26, 190, 260, 14, "#fff") + badge(r, 30, 320, 92, pal[2], pal[2] === "#ffcf33" ? "#222" : "#fff");
    return [w, h, s];
  },
  // 写真の上に半透明に近い白い面と、枠線・小さな文字 (dev には無い)
  panel(r, p, pal) {
    const w = 600, h = 600;
    let s = photo(p[0], 0, 0, w, h) + rect(60, 330, 480, 220, "rgba(255,255,255,.94)", { "border-radius": "10px" }) + rect(74, 344, 452, 192, "transparent", { border: `3px solid ${pal[0]}`, "box-sizing": "border-box" });
    s += text(r.pick(HEAD), 74, 364, 452, 34, pal[0], { "text-align": "center", "font-weight": 700, "white-space": "nowrap" }) + text(r.pick(BODY), 104, 430, 392, 14, "#222");
    s += text(r.pick(HEAD), 40, 40, 520, 52, pal[2], { "font-weight": 700, "white-space": "nowrap", ...outline(8, "#fff") }) + picto(r, 450, 110, 110, pal);
    return [w, h, s];
  },
};
Object.assign(LAYOUTS, {
  // 波形の縁で切った写真と、2 行の見出し、二重の枠線 (dev と dev2 には無い)
  cover(r, p, pal) {
    const [w, h] = r.pick([[480, 680], [640, 480]]), ph = Math.round(h * r.f(0.5, 0.62));
    let s = rect(0, 0, w, h, pal[1]) + photo(p[0], 0, 0, w, ph, { "clip-path": `path('M0 0H${w}V${ph - 30}C${w * 0.75} ${ph + 10} ${w * 0.6} ${ph - 70} ${w * 0.45} ${ph - 30}S${w * 0.15} ${ph} 0 ${ph - 40}z')` });
    s += rect(14, 14, w - 28, h - 28, "transparent", { border: `4px double ${pal[0]}`, "box-sizing": "border-box" });
    s += text(r.pick(HEAD) + "<br>" + r.pick(HEAD), 36, ph + 6, w - 72, r.i(28, 36), pal[0], { "font-weight": 700, "white-space": "nowrap" });
    return [w, h, s + text(r.pick(SUB), 36, h - 50, w - 72, 14, "#444", { "white-space": "nowrap" }) + badge(r, w - 120, 34, 84, pal[2], pal[2] === "#ffcf33" ? "#222" : "#fff")];
  },
  // 縦に切った写真を並べ、下に色の違う面と数字 (dev〜dev3 には無い)
  strips(r, p, pal) {
    const w = 660, h = 460, n = r.i(3, 4), sw = w / n;
    let s = rect(0, 0, w, h, pal[1]);
    for (let i = 0; i < n; i++) {
      s += photo(p[i], i * sw, 0, sw - 6, 270) + rect(i * sw, 270, sw - 6, 70, i % 2 ? pal[2] : pal[0], { opacity: r.pick([1, 0.85]) });
      s += text(String(r.i(1, 99)).padStart(2, "0"), i * sw + 12, 280, 80, 38, "#fff", { "font-weight": 700 });
    }
    return [w, h, s + text(r.pick(HEAD), 20, 356, w - 40, 32, "#222", { "font-weight": 700, "white-space": "nowrap" }) + text(r.pick(SUB), 20, 412, w - 40, 16, "#555", { "white-space": "nowrap" })];
  },
  // 勾配の面に、丸く切った写真と大きな字、細い線の飾り (dev〜dev3 には無い)
  disc(r, p, pal) {
    const [w, h] = r.pick([[480, 660], [600, 600]]), d = w * 0.6, x = r.p(0.5) ? w - d * 0.8 : -d * 0.2;
    let s = rect(0, 0, w, h, `linear-gradient(${r.i(90, 270)}deg, ${pal[0]}, ${r.pick(["#ffffff", "#101820", pal[2]])})`) + photo(p[0], x, h * 0.3, d, d, { "border-radius": "50%" });
    s += `<svg class="graphic" style="${box(0, 0, w, h)}" viewBox="0 0 ${w} ${h}"><path d="M20 ${h - 90}H${w - 20}M20 ${h - 84}H${w - 20}" stroke="#fff" stroke-width="2" fill="none"/><circle cx="${x + d / 2}" cy="${h * 0.3 + d / 2}" r="${d / 2 + 10}" stroke="#fff" stroke-width="3" fill="none"/></svg>`;
    return [w, h, s + text(r.pick(HEAD), 22, 28, w - 44, r.i(40, 52), "#fff", { "font-weight": 700, "white-space": "nowrap", ...r.pick([{}, outline(5, "#222"), shadow(2, "rgba(0,0,0,.6)")]) }) + text(r.pick(SUB), 22, h - 66, w - 44, 17, "#fff", { "white-space": "nowrap", ...shadow(1, "rgba(0,0,0,.5)") })];
  },
  // 写真の上に、わずかに透ける斜めの帯と丸い写真を載せる (dev〜dev4 には無い)
  ribbon(r, p, pal) {
    const [w, h] = r.pick([[620, 440], [480, 640]]), y = h * r.f(0.45, 0.6), b = h * 0.24, c = r.pick([pal[0], pal[1]]), d = 130;
    let s = photo(p[0], 0, 0, w, h) + rect(0, y - 30, w, b + 60, c, { "clip-path": `polygon(0 60px, 100% 0, 100% ${b}px, 0 100%)`, opacity: r.pick([1, 0.96, 0.92]) });
    s += text(r.pick(HEAD), 28, y + b * 0.22, w - 56, r.i(30, 38), c === pal[0] ? "#fff" : "#222", { "font-weight": 700, "white-space": "nowrap" });
    s += rect(w - d - 28, 20, d + 12, d + 12, "#fff", { "border-radius": "50%" }) + photo(p[1], w - d - 22, 26, d, d, { "border-radius": "50%" });
    return [w, h, s + text(r.pick(SUB), 28, h - 40, w - 56, 16, "#fff", { "white-space": "nowrap", ...outline(3, "#222") })];
  },
  // 水玉の面に、少し傾けた白い縁の写真を 2 枚と、矢印・短い文を置く (dev〜dev4 には無い)
  memo(r, p, pal) {
    const [w, h] = r.pick([[640, 480], [520, 620]]), a = w * 0.42, y2 = h - a * 0.75 - 60;
    let s = rect(0, 0, w, h, `radial-gradient(circle at 10px 10px, ${r.pick(["#e4e4dc", pal[2]])} 3px, transparent 3.5px) 0 0/40px 40px, ${pal[1]}`);
    for (const [i, x, y] of [[0, 30, 90], [1, w - a - 40, y2]]) s += photo(p[i], x, y, a, a * 0.75, { border: "10px solid #fff", "box-sizing": "border-box", outline: "1px solid #ccc", transform: `rotate(${r.f(-6, 6).toFixed(1)}deg)` });
    s += `<svg class="graphic" style="${box(0, 0, w, h)}" viewBox="0 0 ${w} ${h}"><path d="M${a + 60} ${90 + a * 0.3}Q${w * 0.72} ${90 + a * 0.2} ${w * 0.74} ${y2 - 24}m-14 -12l14 12l8 -16" stroke="${pal[0]}" stroke-width="5" fill="none" stroke-linecap="round" stroke-linejoin="round"/></svg>`;
    return [w, h, s + text(r.pick(HEAD), 30, 22, w - 60, 34, pal[0], { "font-weight": 700, "white-space": "nowrap" }) + text(r.pick(BODY), 30, h - 130, w - a - 100, 14, "#333")];
  },
  // 写真の下側に、透ける色付きの面を端まで敷く (dev〜dev5 には無い)
  sheet(r, p, pal) {
    const [w, h] = r.pick([[640, 480], [440, 660], [600, 600]]), y = h * r.f(0.52, 0.68), dark = r.p(0.5), bg = dark ? r.pick([pal[0], "#14202c"]) : r.pick([pal[1], "#ffffff"]);
    let s = photo(p[0], 0, 0, w, h) + rect(0, y, w, h - y, bg, { opacity: r.pick([0.97, 0.92, 0.85]) });
    s += text(r.pick(HEAD), 26, y + 18, w - 52, r.i(30, 40), dark ? "#fff" : "#222", { "font-weight": 700, "white-space": "nowrap" });
    s += text(r.pick(BODY), 26, y + 78, w - 52, 15, dark ? "#fff" : "#444", { height: "44px", overflow: "hidden" });
    return [w, h, s + pill(r, 24, 24, 130, 40, pal[2], pal[2] === "#ffcf33" ? "#222" : "#fff")];
  },
  // 写真のますと、無地のますに大きな数字・小さな絵 (dev〜dev5 には無い)
  mosaic(r, p, pal) {
    const n = 3, c = r.i(170, 200), w = n * c, h = (r.p(0.5) ? 2 : 3) * c;
    let s = rect(0, 0, w, h, "#fff"), k = 0;
    for (let y = 0; y < h; y += c) for (let x = 0; x < w; x += c) {
      if (r.p(0.55) || k === 0) { s += photo(p[k++ % 6], x, y, c, c); continue; }
      const bg = r.pick(pal), fg = bg === pal[1] || bg === "#ffcf33" ? "#222" : "#fff";
      s += rect(x, y, c, c, bg) + (r.p(0.5) ? text(String(r.i(2, 98)), x, y + c * 0.22, c, c * 0.36, fg, { "text-align": "center", "font-weight": 700 }) : picto(r, x + c * 0.25, y + c * 0.25, c * 0.5, [fg, , fg]));
    }
    return [w, h, s];
  },
  // 写真の上の、強めに透ける単色の面: 端まで敷いた面・角の丸い長方形・斜めの帯。不透明度は 0.75〜0.95 (glass・dev7〜dev9・test だけ)
  glass(r, p, pal) {
    const [w, h] = r.pick([[640, 480], [440, 640], [600, 600]]), a = r.f(0.75, 0.95).toFixed(2), bg = r.pick([pal[0], pal[1], "#ffffff", "#14202c", "#000000"]);
    const light = [pal[1], "#ffffff"].includes(bg), fg = light ? "#222" : "#fff", kind = r.i(0, 3);
    let s = photo(p[0], 0, 0, w, h), x = 0, y = 0, bw = w, bh = h, o = { opacity: a };
    if (kind === 0) { bh = Math.round(h * r.f(0.3, 0.5)); y = r.p(0.7) ? h - bh : 0; }
    if (kind === 1) { bw = Math.round(w * r.f(0.4, 0.55)); x = r.p(0.5) ? w - bw : 0; }
    if (kind === 2) { bw = Math.round(w * r.f(0.55, 0.85)); bh = Math.round(h * r.f(0.3, 0.5)); x = r.i(16, w - bw - 16); y = r.i(16, h - bh - 16); o["border-radius"] = `${r.pick([0, 8, 24])}px`; }
    if (kind === 3) { bh = Math.round(h * 0.4); y = Math.round(h * r.f(0.2, 0.5)); const d = r.i(30, 70); o["clip-path"] = r.p(0.5) ? `polygon(0 ${d}px, 100% 0, 100% ${bh - d}px, 0 100%)` : `polygon(0 0, 100% ${d}px, 100% 100%, 0 ${bh - d}px)`; }
    s += rect(x, y, bw, bh, bg, o);
    const top = y + (kind === 3 ? bh * 0.32 : 22);
    s += text(r.pick(HEAD), x + 24, top, bw - 40, r.i(24, 32), fg, { "font-weight": 700, "white-space": "nowrap" });
    if (kind !== 3) s += text(r.pick(BODY), x + 24, top + 56, bw - 48, 14, fg, { height: "54px", overflow: "hidden" });
    return [w, h, s];
  },
  // 真っ黒・真っ白に近い不透明な面と写真: 紙面・下や横のパネル・斜めの帯・波形の縁・小さな札 (plate・dev8・dev9・test だけ)
  plate(r, p) {
    const [w, h] = r.pick([[640, 480], [440, 640], [600, 600]]), dark = r.p(0.55), bg = r.pick(dark ? ["#000000", "#000000", "#0a0a0a", "#141414"] : ["#ffffff", "#ffffff", "#fafafa", "#f6f6f4"]);
    const fg = dark ? r.pick(["#fff", "#ffcf33"]) : r.pick(["#111", "#d0021b"]), kind = r.i(0, 4), head = { "font-weight": 700, "white-space": "nowrap" };
    let s, x = 24, y;
    if (kind === 0) {
      const m = r.pick([0, 20, 36]), ph = Math.round(h * r.f(0.5, 0.68));
      s = rect(0, 0, w, h, bg) + photo(p[0], m, m, w - 2 * m, ph, { "border-radius": `${r.pick([0, 0, 20])}px` });
      y = m + ph + 14;
    } else {
      s = photo(p[0], 0, 0, w, h);
      const ph = Math.round(h * r.f(0.28, 0.42)), d = r.i(20, 50);
      y = h - ph + 20;
      if (kind === 1 && r.p(0.5)) { const pw = Math.round(w * r.f(0.38, 0.5)); x = r.p(0.5) ? w - pw + 20 : 20; y = 40; s += rect(x - 20, 0, pw, h, bg, { overflow: "hidden" }); }
      else if (kind === 1) s += rect(0, h - ph, w, ph, bg);
      else if (kind === 2) { y = h - ph + d + 6; s += rect(0, h - ph - d, w, ph + d, bg, { "clip-path": `polygon(0 ${r.p(0.5) ? d : 0}px, 100% ${d}px, 100% 100%, 0 100%)` }); }
      else if (kind === 3) { y = h - ph + 24; s += rect(0, h - ph - 40, w, ph + 40, bg, { "clip-path": `path('M0 40C${w * 0.25} ${40 - d} ${w * 0.4} ${40 + d * 0.6} ${w * 0.6} 36S${w * 0.9} 10 ${w} 34V${ph + 40}H0z')` }); }
      else for (let i = 0; i < 3; i++) s += rect(24, 40 + i * 70, r.i(150, 320), 46, bg) + text(r.pick(TAG), 36, 50 + i * 70, 120, 20, fg, head);
    }
    if (kind !== 4) s += text(r.pick(HEAD), x, y, w * 0.45, r.i(22, 28), fg, head) + text(r.pick(SUB).slice(0, 14), x, y + 46, w * 0.36, 14, fg, { "white-space": "nowrap" });
    return [w, h, s];
  },
  // 罫線の表: 行ごとに小さな写真・見出し・数字 (dev と dev2 には無い)
  table(r, p, pal) {
    const w = 640, n = r.i(3, 4), h = 90 + n * 110;
    let s = rect(0, 0, w, h, "#fff") + rect(0, 0, w, 66, pal[0]) + text(r.pick(HEAD), 24, 14, w - 48, 28, "#fff", { "white-space": "nowrap" });
    for (let i = 0; i < n; i++) {
      const y = 78 + i * 110;
      s += photo(p[i], 24, y + 8, 130, 88) + text(r.pick(LABEL), 176, y + 14, 280, 20, "#222", { "font-weight": 700 }) + text(r.pick(SUB), 176, y + 50, 330, 13, "#666", { "white-space": "nowrap", overflow: "hidden" });
      s += text(String(r.i(120, 9800)), 520, y + 26, 100, 30, pal[0], { "text-align": "right" }) + rect(24, y + 106, w - 48, 1, "#bbb");
    }
    return [w, h, s];
  },
});
const DEV = ["full", "split", "page", "cutout", "band", "full", "grid", "chart", "cutout", "plain", "full", "split"];
const DEV2 = ["full", "split", "page", "cutout", "band", "slant", "grid", "chart", "panel", "plain", "full", "slant", "cutout", "panel"];
const DEV3 = ["full", "cover", "page", "cutout", "band", "slant", "table", "chart", "panel", "plain", "full", "grid", "split", "cover", "cutout", "panel"];

const DEV4 = ["panel", "split", "cover", "full", "cutout", "table", "band", "cutout", "page", "strips", "slant", "chart", "disc", "grid", "full", "plain", "panel", "strips", "band", "disc", "cover", "cutout", "split", "page"];

const DEV5 = ["ribbon", "panel", "memo", "cover", "full", "strips", "cutout", "page", "disc", "slant", "ribbon", "table", "split", "panel", "grid", "memo", "band", "chart", "full", "cover", "plain", "disc", "page", "panel"];

const DEV6 = ["sheet", "mosaic", "full", "panel", "page", "ribbon", "cutout", "cover", "sheet", "split", "memo", "disc", "slant", "mosaic", "strips", "band", "chart", "table", "plain", "grid", "full", "panel", "ribbon", "sheet"];

const DEV7 = ["glass", "full", "page", "sheet", "cutout", "glass", "panel", "mosaic", "cover", "glass", "ribbon", "split", "glass", "slant", "memo", "strips", "glass", "disc", "band", "table", "glass", "grid", "plain", "chart"];

const DEV8 = ["plate", "full", "glass", "page", "sheet", "plate", "cutout", "panel", "glass", "mosaic", "plate", "cover", "ribbon", "split", "plate", "slant", "glass", "memo", "strips", "disc", "plate", "band", "grid", "chart"];

const DEV9 = ["glass", "page", "plate", "glass", "sheet", "cutout", "glass", "full", "panel", "glass", "ribbon", "mosaic", "glass", "cover", "strips", "glass", "disc", "sheet", "glass", "band", "memo", "glass", "grid", "slant"];

const TEST = ["glass", "cutout", "glass", "sheet", "page", "glass", "plate", "strips", "glass", "full", "glass", "panel", "sheet", "glass", "mosaic", "ribbon", "glass", "band", "cover", "glass", "disc", "plate", "slant", "glass"];

const TRUTH = `
  .photo{content:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='10' height='10'%3E%3Crect width='10' height='10' fill='%23f00'/%3E%3C/svg%3E")!important;object-fit:fill!important;border-color:#0f0!important;outline-color:#0f0!important}
  div.graphic{background:#0f0!important;border-color:#0f0!important}
  div.graphic[style*="background:transparent"]{background:transparent!important}
  svg.graphic [fill]:not([fill=none]){fill:#0f0!important} svg.graphic [stroke]{stroke:#0f0!important}
  .veil{display:none}
  .text{color:#00f!important;-webkit-text-stroke-color:#00f!important;text-shadow:none!important}`;

const browser = await chromium.launch();
const page = await browser.newPage();
for (const [split, order, base] of [["dev", DEV, 1000], ["dev2", DEV2, 5000], ["dev3", DEV3, 9000], ["dev4", DEV4, 20000], ["dev5", DEV5, 40000], ["dev6", DEV6, 70000], ["glass", ["glass"], 90000], ["dev7", DEV7, 120000], ["plate", ["plate"], 150000], ["dev8", DEV8, 180000], ["dev9", DEV9, 210000], ["test", TEST, 240000]]) {
  if (only && !only.split(",").includes(split)) continue;
  const dir = join(out, split);
  mkdirSync(dir, { recursive: true });
  // 前に作った画像が残っていると、レイアウトの並びを変えたときに混ざる
  for (const f of readdirSync(dir)) if (/^\d\d-\w+\.(png|jpg|truth\.png|lines\.tsv)$/.test(f)) unlinkSync(join(dir, f));
  // glass と plate の写真は、ほかの split から借りる
  const from = { glass: /^dev[2-6]$/, plate: /^dev[2-7]$/ }[split] ?? new RegExp(`^${split}$`);
  const ps = photos.filter((p) => from.test(p.split));
  const n = ["dev6", "dev7", "dev8", "dev9", "glass", "plate", "test"].includes(split) ? 2 * per : per;
  for (let k = 0; k < n; k++) {
    const r = rng(base + k), name = order[k % order.length];
    // 写真は順に使い、同じ画像の中では重ならないようにする
    // (k * 3 番目から取ると、48 枚の写真でも、主役になる写真は 16 枚だけになる。dev9 からは、画像ごとに主役を変える)
    const p = [...Array(6)].map((_, i) => ps[(["dev9", "test"].includes(split) ? k + 7 * i : k * 3 + i) % ps.length]);
    const [w, h, body] = LAYOUTS[name](r, p, r.pick(PAL));
    await page.setViewportSize({ width: w, height: h });
    await page.setContent(`<body style="margin:0;background:#fff;overflow:hidden;font-family:${r.pick(FONTS[split])}">${body}</body>`);
    await page.evaluate(() => Promise.all([...document.images].map((i) => i.decode())));
    const stem = join(dir, `${String(k).padStart(2, "0")}-${name}`);
    await page.screenshot({ path: `${stem}.png` });
    await page.screenshot({ path: `${stem}.jpg`, type: "jpeg", quality: 80 });
    const lines = await page.evaluate(() => [...document.querySelectorAll(".text")].flatMap((t) => {
      const g = document.createRange(); g.selectNodeContents(t);
      return [...g.getClientRects()].map((b) => [b.x, b.y, b.width, b.height].map((v) => v.toFixed(1)).join("\t"));
    }));
    writeFileSync(`${stem}.lines.tsv`, "x\ty\tw\th\n" + lines.map((l) => l + "\n").join(""));
    await page.addStyleTag({ content: TRUTH });
    await page.waitForTimeout(30);
    await page.screenshot({ path: `${stem}.truth.png` });
  }
  console.log(`${dir}: ${n} 枚`);
}
await browser.close();
