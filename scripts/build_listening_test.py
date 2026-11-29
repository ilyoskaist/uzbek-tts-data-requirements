"""Tinglash testi sahifalari: har bir guruh uchun bitta mustaqil HTML fayl (audio ichiga joylangan, internetsiz ishlaydi).

  python scripts/build_listening_test.py --set listening_set --out listening_test [--groups 4] [--n-trans 8] [--n-rep 3]

Dizayn (lotin kvadrati): guruh g dagi tinglovchi har bir gapni BIR marta eshitadi, gap i uchun tizim = S[(i+g) mod |S|].
Shunda har bir tinglovchi barcha tizimlarni deyarli teng sonda baholaydi, bir gapni ikki tizimda eshitmaydi.
  1-qism — tushunarlilik: n-trans ta klip (har tizimdan teng), ko'pi bilan 2 marta tinglab, eshitganini yozadi.
  2-qism — MOS: guruhdagi barcha N ta klip tasodifiy tartibda, 1–5 ball (tabiiylik); oxirida n-rep ta takroriy klip
           (izchillikni tekshirish uchun). Baho faqat klip oxirigacha eshitilgandan keyin beriladi.
Natija: tinglovchi oxirida natija_guruh<g>_<ism>.json faylini yuklab oladi va sizga yuboradi.
Tahlil: python scripts/analyze_listening.py --set listening_set --results natijalar/
"""
from __future__ import annotations

import argparse
import base64
import csv
import json
import os
import random
import sys

HTML = r"""<!doctype html>
<html lang="uz">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>O'zbek nutqi tinglash testi — __GROUP__-guruh</title>
<style>
:root { --bg:#f6f7f9; --card:#fff; --ink:#1d1d1f; --muted:#5f6368; --line:#dadce0; --acc:#1a5fb4; --ok:#1e7e34; }
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--ink); font:17px/1.5 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; }
main { max-width:720px; margin:0 auto; padding:24px 16px 48px; }
.card { background:var(--card); border:1px solid var(--line); border-radius:12px; padding:22px; margin-top:16px; }
h1 { font-size:24px; margin:0 0 6px; } h2 { font-size:20px; margin:0 0 10px; }
p { margin:8px 0; } .muted { color:var(--muted); font-size:15px; }
label { display:block; margin:12px 0 4px; font-weight:600; }
input[type=text], input[type=number], textarea { width:100%; padding:10px 12px; font:inherit; border:1px solid var(--line); border-radius:8px; }
textarea { min-height:90px; }
.row { display:flex; gap:10px; flex-wrap:wrap; }
.opt { display:flex; align-items:center; gap:8px; padding:8px 12px; border:1px solid var(--line); border-radius:8px; cursor:pointer; font-weight:400; margin:0; }
button { font:inherit; padding:11px 20px; border-radius:8px; border:0; background:var(--acc); color:#fff; cursor:pointer; }
button:disabled { background:#9aa0a6; cursor:not-allowed; }
button.sec { background:#e8eaed; color:var(--ink); }
.bar { height:8px; background:#e8eaed; border-radius:4px; overflow:hidden; margin:8px 0 4px; }
.bar > div { height:100%; background:var(--acc); width:0; transition:width .2s; }
.scale { display:grid; grid-template-columns:repeat(5,1fr); gap:8px; margin:14px 0; }
.scale label { margin:0; text-align:center; border:1px solid var(--line); border-radius:8px; padding:10px 4px; cursor:pointer; font-weight:400; }
.scale input { display:block; margin:0 auto 4px; }
.scale b { display:block; font-size:22px; }
.scale small { font-size:12.5px; color:var(--muted); }
.scale label.on { border-color:var(--acc); background:#e8f0fe; }
.play { display:flex; align-items:center; gap:12px; margin:12px 0; }
.big { font-size:18px; padding:14px 26px; }
.hidden { display:none; }
.done { color:var(--ok); font-weight:700; }
@media (max-width:520px) { .scale { grid-template-columns:repeat(5,1fr); gap:4px; } .scale small { display:none; } }
</style>
</head>
<body>
<main>
<h1>O'zbek nutqi tinglash testi</h1>
<p class="muted">__GROUP__-guruh · taxminan 20–25 daqiqa · quloqchin bilan, tinch joyda bajaring</p>

<section id="s-intro" class="card">
<h2>Xush kelibsiz!</h2>
<p>Siz sintez qilingan va haqiqiy o'zbekcha nutq yozuvlarini tinglaysiz. Ilmiy tadqiqot uchun ikki xil baho so'raladi:</p>
<p><b>1-qism.</b> __NTRANS__ ta yozuvni tinglab, eshitganingizni yozasiz (har birini ko'pi bilan 2 marta tinglash mumkin).</p>
<p><b>2-qism.</b> __NMOS__ ta yozuvning har biriga 1 dan 5 gacha baho berasiz: nutq qanchalik <b>tabiiy</b>, ya'ni haqiqiy inson nutqiga qanchalik o'xshaydi.</p>
<p class="muted">Yozuvlar orasida haqiqiy inson yozuvlari ham bor. To'g'ri yoki noto'g'ri javob yo'q — birinchi taassurotingiz muhim.
Ism ixtiyoriy; natijalar faqat umumlashtirilgan holda ishlatiladi.</p>
<label for="f-name">Ismingiz yoki taxallus (ixtiyoriy)</label><input id="f-name" type="text" autocomplete="off">
<label for="f-age">Yoshingiz</label><input id="f-age" type="number" min="18" max="99">
<p class="muted">Testda faqat 18 yoshdan katta ishtirokchilar qatnashadi.</p>
<label>Ona tilingiz o'zbek tilimi?</label>
<div class="row"><label class="opt"><input type="radio" name="native" value="ha"> Ha</label>
<label class="opt"><input type="radio" name="native" value="yo'q"> Yo'q</label></div>
<label>Quloqchin (naushnik) ishlatyapsizmi?</label>
<div class="row"><label class="opt"><input type="radio" name="hp" value="ha"> Ha</label>
<label class="opt"><input type="radio" name="hp" value="yo'q"> Yo'q</label></div>
<p style="margin-top:16px"><button id="b-start" disabled>Boshlash</button></p>
</section>

<section id="s-check" class="card hidden">
<h2>Ovozni sozlash</h2>
<p>Quyidagi yozuvni tinglang va ovoz balandligini qulay darajaga keltiring. Test davomida uni o'zgartirmang.</p>
<p><b>Bu yozuvni yozish yoki baholash shart emas</b> — u faqat ovozni sozlash uchun.</p>
<div class="play"><button id="b-check" class="sec">▶ Tinglash</button></div>
<p><button id="b-check-ok" disabled>Davom etish</button></p>
</section>

<section id="s-task" class="card hidden">
<div class="muted" id="t-part"></div>
<div class="bar"><div id="t-bar"></div></div>
<div class="muted" id="t-count"></div>
<h2 id="t-q" style="margin-top:14px"></h2>
<div class="play"><button id="b-play" class="big">▶ Tinglash</button><span class="muted" id="t-plays"></span></div>
<div id="t-trans" class="hidden"><label for="f-trans">Eshitganingizni yozing (imlo va tinish belgilari muhim emas)</label>
<textarea id="f-trans" autocomplete="off" spellcheck="false"></textarea></div>
<div id="t-mos" class="hidden"><div class="scale" id="scale"></div>
<p class="muted">1 — juda yomon (umuman tabiiy emas) · 2 — yomon · 3 — o'rtacha · 4 — yaxshi · 5 — a'lo (inson nutqidek)</p></div>
<p><button id="b-next" disabled>Keyingi</button></p>
</section>

<section id="s-done" class="card hidden">
<h2 class="done">Rahmat! Test tugadi.</h2>
<p>Natijalaringizni yuklab oling va faylni tadqiqotchiga yuboring (Telegram yoki elektron pochta orqali).</p>
<p><button id="b-dl" class="big">⬇ Natijani yuklab olish</button></p>
<p class="muted">Yuklab olish ishlamasa, quyidagi matnni to'liq nusxalab yuboring:</p>
<textarea id="f-json" readonly style="min-height:120px;font:13px monospace"></textarea>
</section>
</main>

<script>
const CFG = __CFG__;
const AUDIO = __AUDIO__;
const LABELS = ["Juda yomon", "Yomon", "O'rtacha", "Yaxshi", "A'lo"];
const STORE = "uztts_listen_" + CFG.group;
const $ = id => document.getElementById(id);
let S = null, audio = null;

function save() { try { localStorage.setItem(STORE, JSON.stringify(S)); } catch (e) {} }
function load() { try { return JSON.parse(localStorage.getItem(STORE) || "null"); } catch (e) { return null; } }
function shuffle(a) { for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; } return a; }
function show(id) { for (const s of ["s-intro", "s-check", "s-task", "s-done"]) $(s).classList.toggle("hidden", s !== id); window.scrollTo(0, 0); }

function plan() {
  const mos = shuffle(CFG.mos.slice()).map(c => ({clip: c, key: c}));
  const reps = shuffle(CFG.mos.slice()).slice(0, CFG.nrep);
  const third = Math.floor(mos.length * 2 / 3);
  reps.forEach(c => {          // takroriy klip oxirgi uchdan birga, asl nusxasidan kamida 3 qadam keyin
    const orig = mos.findIndex(m => m.clip === c);
    const lo = Math.max(third, orig + 3);
    const pos = lo + Math.floor(Math.random() * (mos.length - lo + 1));
    mos.splice(Math.min(pos, mos.length), 0, {clip: c, key: c + "_rep"});
  });
  return {trans: shuffle(CFG.trans.slice()).map(c => ({clip: c})), mos: mos};
}

function playClip(id, onEnd) {
  if (audio) { audio.pause(); }
  audio = new Audio(AUDIO[id]);
  audio.onended = onEnd || null;
  audio.play();
}

function renderTask() {
  const nT = S.plan.trans.length, nM = S.plan.mos.length, total = nT + nM;
  const inTrans = S.i < nT;
  const item = inTrans ? S.plan.trans[S.i] : S.plan.mos[S.i - nT];
  $("t-part").textContent = inTrans ? "1-qism: eshitganingizni yozing" : "2-qism: tabiiylik bahosi";
  $("t-bar").style.width = (100 * S.i / total) + "%";
  $("t-count").textContent = (inTrans ? (S.i + 1) + " / " + nT : (S.i - nT + 1) + " / " + nM);
  $("t-q").textContent = inTrans ? "Yozuvni tinglang va eshitgan gapingizni yozing" :
    "Bu nutq qanchalik tabiiy eshitiladi?";
  $("t-trans").classList.toggle("hidden", !inTrans);
  $("t-mos").classList.toggle("hidden", inTrans);
  const st = {plays: 0, heard: false, score: null};
  $("t-plays").textContent = "";
  $("b-next").disabled = true;
  $("b-play").disabled = false;
  if (inTrans) {
    $("f-trans").value = "";
    $("f-trans").oninput = () => { $("b-next").disabled = !(st.heard && $("f-trans").value.trim()); };
  } else {
    const sc = $("scale"); sc.innerHTML = "";
    LABELS.forEach((lab, k) => {
      const l = document.createElement("label");
      l.innerHTML = '<input type="radio" name="mos" value="' + (k + 1) + '" disabled><b>' + (k + 1) + '</b><small>' + lab + '</small>';
      l.querySelector("input").onchange = () => {
        st.score = k + 1;
        for (const x of sc.children) x.classList.remove("on");
        l.classList.add("on");
        $("b-next").disabled = false;
      };
      sc.appendChild(l);
    });
  }
  $("b-play").onclick = () => {
    if (inTrans && st.plays >= 2) return;
    st.plays++;
    $("b-play").disabled = true;
    playClip(item.clip, () => {
      st.heard = true;
      $("b-play").disabled = inTrans && st.plays >= 2;
      $("b-play").textContent = "↻ Qayta tinglash";
      if (inTrans) { $("t-plays").textContent = st.plays >= 2 ? "Boshqa tinglab bo'lmaydi" : "Yana 1 marta tinglash mumkin";
                     $("f-trans").oninput(); $("f-trans").focus(); }
      else { for (const x of document.querySelectorAll("#scale input")) x.disabled = false;
             $("t-plays").textContent = "Endi baho bering"; }
    });
  };
  $("b-play").textContent = "▶ Tinglash";
  $("b-next").onclick = () => {
    if (audio) audio.pause();
    if (inTrans) S.res.trans.push({clip: item.clip, text: $("f-trans").value.trim(), plays: st.plays});
    else S.res.mos.push({clip: item.clip, key: item.key, score: st.score, plays: st.plays});
    S.i++;
    save();
    if (S.i >= total) finish(); else renderTask();
  };
}

function finish() {
  S.res.finished = new Date().toISOString();
  save();
  const txt = JSON.stringify(S.res);
  $("f-json").value = txt;
  $("b-dl").onclick = () => {
    const who = (S.res.info.name || "anon").replace(/[^\wЀ-ӿ-]+/g, "_").slice(0, 30);
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([txt], {type: "application/json"}));
    a.download = "natija_guruh" + CFG.group + "_" + who + "_" + Date.now().toString(36) + ".json";
    document.body.appendChild(a); a.click(); a.remove();
  };
  show("s-done");
}

function startForm() {
  const ok = () => document.querySelector('input[name=native]:checked') && document.querySelector('input[name=hp]:checked')
                   && +$("f-age").value >= 18;
  for (const el of document.querySelectorAll("#s-intro input")) el.addEventListener("input", () => { $("b-start").disabled = !ok(); });
  for (const el of document.querySelectorAll("#s-intro input[type=radio]")) el.addEventListener("change", () => { $("b-start").disabled = !ok(); });
  $("b-start").onclick = () => {
    S = {i: 0, plan: plan(), res: {version: 1, group: CFG.group, started: new Date().toISOString(),
         info: {name: $("f-name").value.trim(), age: +$("f-age").value,
                native: document.querySelector('input[name=native]:checked').value,
                headphones: document.querySelector('input[name=hp]:checked').value, ua: navigator.userAgent},
         trans: [], mos: []}};
    save();
    show("s-check");
  };
  $("b-check").onclick = () => playClip(CFG.check, () => { $("b-check-ok").disabled = false; });
  $("b-check-ok").onclick = () => { if (audio) audio.pause(); show("s-task"); renderTask(); };
}

(function init() {
  startForm();
  const old = load();
  if (old && old.res && !old.res.finished && old.i > 0 &&
      confirm("Oldin boshlangan test topildi (" + old.i + "-savolgacha). Davom ettirasizmi?")) {
    S = old; show("s-task"); renderTask();
  } else if (old && old.res && old.res.finished) {
    S = old; finish();
  }
})();
</script>
</body>
</html>
"""


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", default="listening_set")
    ap.add_argument("--out", default="listening_test")
    ap.add_argument("--groups", type=int, default=0, help="standart: tizimlar soni")
    ap.add_argument("--n-trans", type=int, default=8, help="1-qismdagi klip soni (tizimlar soniga karrali)")
    ap.add_argument("--n-rep", type=int, default=3, help="2-qismdagi takroriy klip soni")
    ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args(argv)

    key = list(csv.DictReader(open(os.path.join(a.set, "key_private.csv"), encoding="utf-8")))
    systems = sorted({k["system"] for k in key}, key=lambda s: (s != "gt", s))
    n_sent = 1 + max(int(k["sentence"]) for k in key)
    by = {(k["system"], int(k["sentence"])): k["clip"] for k in key}
    groups = a.groups or len(systems)
    os.makedirs(a.out, exist_ok=True)
    rnd = random.Random(a.seed)
    gt_clips = [by[("gt", i)] for i in range(n_sent) if ("gt", i) in by]
    summary = []
    for g in range(groups):
        mos = [by[(systems[(i + g) % len(systems)], i)] for i in range(n_sent)]
        sysof = {by[(s, i)]: s for (s, i) in by}
        per_sys = {s: [c for c in mos if sysof[c] == s] for s in systems}
        k = max(1, a.n_trans // len(systems))
        trans = [c for s in systems for c in rnd.sample(per_sys[s], min(k, len(per_sys[s])))]
        check = rnd.choice([c for c in gt_clips if c not in mos] or gt_clips)   # ovoz sozlash: asl yozuv
        need = set(mos) | set(trans) | {check}
        audio = {}
        for c in sorted(need):
            with open(os.path.join(a.set, "audio", c + ".mp3"), "rb") as f:
                audio[c] = "data:audio/mpeg;base64," + base64.b64encode(f.read()).decode()
        cfg = {"group": g + 1, "mos": mos, "trans": trans, "nrep": a.n_rep, "check": check}
        html = (HTML.replace("__CFG__", json.dumps(cfg)).replace("__AUDIO__", json.dumps(audio))
                .replace("__GROUP__", str(g + 1)).replace("__NTRANS__", str(len(trans)))
                .replace("__NMOS__", str(len(mos) + a.n_rep)))
        path = os.path.join(a.out, f"tinglash_testi_guruh{g + 1}.html")
        open(path, "w", encoding="utf-8").write(html)
        counts = {s: len(per_sys[s]) for s in systems}
        summary.append(f"  {os.path.basename(path)}: {os.path.getsize(path) / 1e6:.1f} MB; MOS {len(mos)}+{a.n_rep} "
                       f"(tizimlar: {counts}), yozish {len(trans)}")
    print(f"{groups} guruh, {len(systems)} tizim: {systems}, {n_sent} gap")
    print("\n".join(summary))
    print("Tinglovchilarga navbat bilan tarqating: 1-tinglovchi 1-guruh, 2-tinglovchi 2-guruh, ... (har guruhga teng).")


if __name__ == "__main__":
    sys.exit(main())
