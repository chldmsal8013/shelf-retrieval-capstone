// 12-07 final presentation v3 (user request 12-06 night): v2 (build_v2.js, unchanged) with the 12-07 queue results read from data_v3.json
// (make_data_v3.py): 12-07 final table, J / I stages, all-RL three-gear demo. Cells / boxes that differ from v2 get a light-yellow border.
// Output: final_videos/final_1207/presentation_1207_v3.pptx (v1, v2 unchanged).
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");
const { applyTheme } = require("/home/choi/.claude/skills/synced/01d23c00-4681-4646-9485-3c3c78509fe1_9ebeab7e-3e20-4441-b68b-8fde746dec18/pptx/scripts/apply_theme.js");

const FV = "/home/choi/shelf_retrieval/final_videos";
const IMG = path.join(__dirname, "img");
const OUT = process.env.OUT_V3 || path.join(FV, "final_1207", "presentation_1207_v3b.pptx");
// v3b (user 12-07): small wording after S-grasp + videos without text (final_1207/presentation_media_notext, posters img_notext/)
const PMN = path.join(FV, "final_1207", "presentation_media_notext"), IMGN = path.join(__dirname, "img_notext");
const PAIR_K = { large: 3, medium: 4, small: 5 };
const D = JSON.parse(fs.readFileSync(process.env.DATA_V3 || path.join(__dirname, "data_v3.json")));
const FONT = "Malgun Gothic";

// colour rule (user): RL blue, cuRobo green, rule orange, script grey; yellow = may change after 12-06 20:00
const RL = "2F6FD0", CU = "2E9E4F", RULE = "E8871E", SCR = "8A8F98", YEL = "FFF2A8";
const INK = "1F2329", MUTED = "5F6670", LINE = "D5D9DF", TINT = "F3F5F8";

const THEME = {
  name: "Gear 1207",
  headFontFace: FONT,
  bodyFontFace: FONT,
  colors: { dk1: INK, lt1: "FFFFFF", dk2: "3A4048", lt2: TINT, accent1: RL, accent2: CU, accent3: RULE, accent4: SCR,
            accent5: "C9A400", accent6: "7A5CC2", hlink: RL, folHlink: "7A5CC2" },
};

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5 in
pres.theme = { headFontFace: FONT, bodyFontFace: FONT };
pres.title = "UR5 기어 집기·옮기기·꽂기 최종 발표";

const W = 13.333;
pres.defineSlideMaster({
  title: "TITLE",
  background: { color: "FFFFFF" },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.7, y: 2.0, w: 7.2, h: 1.9, fontFace: FONT, fontSize: 36, bold: true, color: INK, valign: "bottom", align: "left", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "sub", type: "body", x: 0.7, y: 4.1, w: 7.2, h: 1.4, fontFace: FONT, fontSize: 20, color: MUTED, valign: "top", align: "left", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: "FFFFFF" },
  margin: [0.5, 0.6, 0.6, 0.6],
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.3, w: 12.1, h: 0.8, fontFace: FONT, fontSize: 28, bold: true, color: INK, valign: "middle", align: "left", margin: 0 }, text: "" } },
    { text: { text: "12/7 최종 발표 · 256 env × 5시드 (42 / 7 / 123 / 1001 / 2002)", options: { x: 0.6, y: 7.05, w: 8, h: 0.3, fontFace: FONT, fontSize: 10, color: SCR, margin: 0 } } },
  ],
  slideNumber: { x: 12.2, y: 7.05, w: 0.5, h: 0.3, fontFace: FONT, fontSize: 10, color: SCR, align: "right" },
});


const T = (s, text, o) => s.addText(text, Object.assign({ isTextBox: true, fontFace: FONT, color: INK, margin: 0, valign: "top" }, o));
const b64 = (f) => fs.readFileSync(f).toString("base64");
function video(s, file, poster, x, y, w, h, name) {
  s.addMedia({ type: "video", path: file, x, y, w, h, cover: "image/jpeg;base64," + b64(poster), objectName: name });
}
function chip(s, x, y, w, color, label, name) { // small coloured label box
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h: 0.34, rectRadius: 0.06, fill: { color }, line: { color }, objectName: name });
  T(s, label, { x, y, w, h: 0.34, fontSize: 12, bold: true, color: "FFFFFF", align: "center", valign: "middle" });
}
// table cell; y = yellow (may change)
const c = (text, o = {}) => ({ text: String(text), options: Object.assign({ fontFace: FONT, fontSize: 13, color: INK, valign: "middle", align: "center", margin: [0.03, 0.06, 0.03, 0.06] }, o) });
const cy = c;
// ---- v3: data + "changed vs v2" marks (light-yellow border) ----
const YB = TINT; // v3b (user 12-07): no yellow "changed" marks
const ybord = () => [0, 1, 2, 3].map(() => ({ type: "solid", pt: 2.25, color: YB }));
function mark(s, x, y, w, h, name) {
  return; // v3b: no yellow marks
  s.addShape(pres.shapes.RECTANGLE, { x, y, w, h, fill: { color: "FFFFFF", transparency: 100 }, line: { color: YB, width: 2.25 }, objectName: name + " (v2 대비 바뀜)" });
}
const f1 = (v) => (Math.round(v * 10) / 10).toFixed(1);
const pct = (v) => f1(v) + " %";
const r1 = (v) => Math.round(v * 10) / 10;
const GEARS = ["large", "medium", "small"];
const FR = (F, g) => F[g]["all-RL"], FH = (F, g) => F[g]["hybrid"];
// v(fn): fn(F) -> string, evaluated on the 12-07 table (D.F) and the 12-06 one (D.F2 = v2)
const v = (fn) => fn(D.F), changedF = (fn) => fn(D.F) !== fn(D.F2);
const cv = (fn, o = {}) => c(fn(D.F), o); // table cell, border if changed
const cn = (text, o = {}) => c(text, o);   // new / changed text cell
const gapN = (F, g) => r1(FH(F, g).mean) - r1(FR(F, g).mean);
const gapS = (F, g) => (gapN(F, g) >= 0 ? "+" : "") + gapN(F, g).toFixed(1) + " %p";
const jerkS = (x) => Math.round(x).toLocaleString("en-US");
const n60 = (r) => Math.round(100 * r.bins[3][1] / r.bins.reduce((a, b) => a + b[1], 0)); // % handed off at 60°+
const ST = D.stages;
const BEFORE_RL = { large: 46.7, medium: 37.4, small: 29.3 }; // all-RL before tilt compensation (12-05 / 12-06 tables)
const realC = (st) => Object.entries(st.cands || {}).filter(([k, x]) => k !== st.k0 && x != null).map(([k, x]) => x);
function stageLine(st) { // one-line result of a 12-07 stage
  const g = st.gear;
  if (!st.ran) return `${g}: 진행 중`;
  if (st.skipped) return `${g}: 생략 (하이브리드에는 효과 없음)`;
  if (st.notrun) return `${g}: 시간 부족으로 미실행`;
  if (st.adopted) return `${g}: ${f1(st.m5_before)} → ${f1(st.m5_after)} % 채택`;
  const rc = realC(st);
  return `${g}: ${f1(st.m5_before)} % 유지` + (rc.length ? ` (학습 체크포인트 ${f1(Math.min(...rc))}–${f1(Math.max(...rc))} %)` : "");
}
const J = ["J_large", "J_medium", "J_small"].map((k) => ST[k]);
const jAdopted = J.filter((x) => x.adopted);
const jGain = jAdopted.map((x) => x.m5_after - x.m5_before);
const hybTiltVerdict = jAdopted.length === 0 ? "효과 없음" : (Math.max(...jGain) < 1.5 ? "효과 작음" : "일부 효과");
const smallRL = ST.I_small.adopted; // all-RL small with tilt compensation adopted
// tilt-compensation result per gear (small from the I-small stage itself: the table may also include the S-grasp carry)
const tiltAfter = (g) => (g === "small" ? r1(ST.I_small.m5_after) : r1(FR(D.F, g).mean));
const SG = D.S || { chains: {} }, SGc = SG.chains || {}, sgAdopted = Object.entries(SGc).filter(([, x]) => x.adopted);
const sgLine = () => sgAdopted.map(([ch, x]) => `${ch === "hybrid" ? "하이브리드" : "전체 RL"} small ${f1(x.m5_before)} → ${f1(x.m5_after)} % (넘길 때 60° 이상 ${Math.round(x.f60_before)} → ${Math.round(x.f60_after)} %)`).join(", ");
const ch = (text, color = INK, o = {}) => c(text, Object.assign({ bold: true, color, fill: { color: TINT } }, o));
const border = { type: "solid", pt: 0.75, color: LINE };
function table(s, rows, o) { s.addTable(rows, Object.assign({ border, fontFace: FONT }, o)); }
function stat(s, x, y, w, big, bigColor, label, yellow, name, fs = 30) { // big number callout; yellow = changed vs v2 (light-yellow border)
  if (yellow) mark(s, x - 0.06, y - 0.03, w + 0.12, 1.12, name);
  T(s, big, { x, y, w, h: 0.66, fontSize: fs, bold: true, color: bigColor, valign: "middle", objectName: name });
  T(s, label, { x, y: y + 0.68, w, h: 0.4, fontSize: 12, color: MUTED });
}
const chartText = { catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt", legendFontFace: "+mn-lt", titleFontFace: "+mn-lt" };
function bar(s, cats, series, colors, o) {
  s.addChart(pres.charts.BAR, series.map((v, i) => ({ name: v.name, labels: cats, values: v.values })), Object.assign({
    barDir: "col", barGrouping: "clustered", barGapWidthPct: 60, chartColors: colors,
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0", dataLabelFontSize: 11, dataLabelColor: INK,
    catAxisLabelColor: MUTED, catAxisLabelFontSize: 12, valAxisLabelColor: MUTED, valAxisLabelFontSize: 10,
    valGridLine: { color: "E6E9ED", size: 0.5 }, catGridLine: { style: "none" }, valAxisMinVal: 0,
    showLegend: true, legendPos: "b", legendFontSize: 11, legendColor: INK,
    showTitle: true, titleFontSize: 14, titleColor: INK,
  }, chartText, o));
}
const N = (s, text) => s.addNotes(text);
let slideNo = 0;
const add = (master, sec) => { slideNo++; return pres.addSlide({ masterName: master, sectionTitle: sec }); };

// =========================================================== 본문

pres.addSection({ title: "본문" });

// 1. title
{
  const s = add("TITLE", "본문");
  s.addText("UR5 기어 집기·옮기기·꽂기", { placeholder: "title" });
  s.addText([{ text: "전체 RL vs cuRobo+RL 하이브리드", options: { breakLine: true, bold: true, color: INK } },
             { text: "2026-12-07 최종 발표", options: { fontSize: 16 } }], { placeholder: "sub" });
  s.addImage({ path: path.join(IMG, "axle.png"), x: 8.2, y: 1.6, w: 4.6, h: 2.865, objectName: "3축 베이스와 기어 3종" });
  chip(s, 8.45, 4.85, 1.3, RL, "RL", "범례 RL");
  chip(s, 9.9, 4.85, 1.3, CU, "cuRobo", "범례 cuRobo");
  chip(s, 11.35, 4.85, 1.3, RULE, "규칙", "범례 규칙");
  N(s, "안녕하세요. 오늘은 UR5 로봇팔로 선반 안의 기어를 집어서, 옮기고, 축에 꽂는 과제의 최종 결과를 발표하겠습니다. " +
    "비교한 것은 두 가지 방식입니다. 처음부터 끝까지 강화학습 정책으로만 하는 전체 RL 방식과, 그중 옮기기와 세우기 구간만 cuRobo 경로계획으로 바꾼 하이브리드 방식입니다. " +
    "발표 내내 색을 통일했습니다. 파란색은 RL, 초록색은 cuRobo, 주황색은 규칙, 회색은 스크립트입니다. " +
    "결론부터 말씀드리면, 하이브리드가 세 기어 모두에서 성공률이 높았고 움직임도 훨씬 부드러웠지만, 성공률 차이는 기어마다 크게 달랐습니다. 왜 그런지가 오늘 발표의 중심입니다.");
}

// 2. what & why
{
  const s = add("CONTENT", "본문");
  s.addText("무엇을, 왜: 옮기기·세우기만 경로계획으로 바꾸면 나아질까", { placeholder: "title" });
  s.addImage({ path: path.join(IMG, "axle.png"), x: 0.6, y: 1.45, w: 4.3, h: 2.678, objectName: "3축 베이스" });
  T(s, "선반 안의 기어 3종(large / medium / small)을 집어 3축 베이스의 축에 꽂기", { x: 0.6, y: 4.3, w: 4.3, h: 0.8, fontSize: 15 });
  T(s, "UR5 + Robotiq 그리퍼 · Isaac Lab 시뮬레이션 · 256 env × 5시드", { x: 0.6, y: 5.15, w: 4.3, h: 0.6, fontSize: 12, color: MUTED });

  const x0 = 6.75, cw = 1.42, gap = 0.12, y1 = 2.05, y2 = 3.75, bh = 0.95;
  const stages = ["집기", "옮기기·세우기", "꽂기", "놓기"];
  stages.forEach((t, i) => T(s, t, { x: x0 + i * (cw + gap), y: 1.5, w: cw, h: 0.4, fontSize: 14, bold: true, color: MUTED, align: "center" }));
  const rows = [["전체 RL", y1, [[RL, "RL"], [RL, "RL"], [RL, "RL"], [RULE, "규칙\n자동 놓기"]]],
                ["하이브리드", y2, [[RL, "RL"], [CU, "cuRobo\n경로계획"], [RL, "RL"], [RULE, "규칙\n자동 놓기"]]]];
  rows.forEach(([lab, y, boxes]) => {
    T(s, lab, { x: 5.3, y, w: 1.4, h: bh, fontSize: 17, bold: true, valign: "middle" });
    boxes.forEach(([col, t], i) => {
      const x = x0 + i * (cw + gap);
      s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w: cw, h: bh, rectRadius: 0.08, fill: { color: col }, line: { color: col }, objectName: `${lab} ${stages[i]}` });
      T(s, t, { x, y, w: cw, h: bh, fontSize: 14, bold: true, color: "FFFFFF", align: "center", valign: "middle" });
    });
  });
  // highlight of the one changed stage
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: x0 + (cw + gap) - 0.08, y: y1 - 0.1, w: cw + 0.16, h: y2 + bh - y1 + 0.2, rectRadius: 0.1,
    fill: { color: "FFFFFF", transparency: 100 }, line: { color: CU, width: 2, dashType: "dash" }, objectName: "바뀐 구간 표시" });
  T(s, "바뀌는 곳은 이 구간 하나", { x: x0 + (cw + gap) - 0.4, y: y2 + bh + 0.18, w: cw + 0.8, h: 0.35, fontSize: 12, bold: true, color: CU, align: "center" });
  s.addShape(pres.shapes.RECTANGLE, { x: 5.3, y: 5.55, w: 7.4, h: 1.05, fill: { color: TINT }, line: { color: TINT }, objectName: "질문" });
  T(s, [{ text: "질문  ", options: { bold: true, color: CU } },
        { text: "옮기기·세우기를 경로계획으로 바꾸면 성공률과 움직임의 질이 좋아지는가? 기어 크기마다 효과가 다른가?" }],
    { x: 5.5, y: 5.6, w: 7.0, h: 0.95, fontSize: 15, valign: "middle" });
  N(s, "과제는 선반 안에 놓인 기어를 집어서 3축 베이스의 자기 축에 꽂는 것입니다. 기어는 large, medium, small 세 종류이고, 모두 Isaac Lab 시뮬레이션에서 256개 환경, 5개 시드로 평가했습니다. " +
    "과정은 집기, 옮기기와 세우기, 꽂기, 놓기의 네 단계입니다. 전체 RL은 앞의 세 단계를 모두 RL 정책이 합니다. 하이브리드는 집기와 꽂기는 그대로 RL이고, 가운데 옮기기와 세우기만 cuRobo 경로계획으로 바꿨습니다. " +
    "놓기는 두 방식 모두 같은 규칙입니다. 축 근처에서 충분히 곧게 들어가면 자동으로 손을 엽니다. " +
    "즉 두 방식의 차이는 가운데 초록 구간 하나뿐이고, 이 구간을 바꾼 효과가 기어 크기마다 어떻게 다른지를 보겠습니다.");
}

// 3-5. per-gear video slides (v3: success rates / gaps / drops from the 12-07 table)
const PAIR_CAP = "같은 시작 장면에서 둘 다 성공한 예시(영상은 12/3 모델로 촬영), 성공률은 6장 표 기준";
const RLs = (F, g) => pct(FR(F, g).mean), HYs = (F, g) => pct(FH(F, g).mean);
const maxGapGear = GEARS.reduce((a, g) => (gapN(D.F, g) > gapN(D.F, a) ? g : a), "large");
function gearSlide(g, title, stats, key, keyChanged, notes) {
  const s = add("CONTENT", "본문");
  s.addText(title, { placeholder: "title" });
  const vw = 9.6, vh = vw * 720 / 2576, vx = (W - vw) / 2, vy = 1.5, hw = vw * 1280 / 2576;
  chip(s, vx, 1.08, hw, RL, "전체 RL", `${g} 왼쪽 표시`); chip(s, vx + vw - hw, 1.08, hw, CU, "cuRobo + RL (하이브리드)", `${g} 오른쪽 표시`);
  video(s, path.join(PMN, `0${PAIR_K[g]}_${g}_success_pair.mp4`), path.join(IMGN, `${g}_pair.jpg`), vx, vy, vw, vh, `${g} 비교 영상`);
  T(s, PAIR_CAP, { x: vx, y: vy + vh + 0.04, w: vw, h: 0.28, fontSize: 11, color: MUTED });
  T(s, key, { x: 0.6, y: 5.32, w: 12.1, h: 0.45, fontSize: 17, bold: true, color: INK, valign: "middle", objectName: `${g} 핵심 문장` });
  if (keyChanged) mark(s, 0.55, 5.28, 12.2, 0.53, `${g} 핵심 문장`);
  const y = 5.9, ws = [2.4, 2.4, 3.3, 3.25];
  const items = [[v((F) => RLs(F, g)), RL, "전체 RL (5시드)", changedF((F) => RLs(F, g))], [v((F) => HYs(F, g)), CU, "하이브리드 (5시드)", changedF((F) => HYs(F, g))]]
    .concat(stats.map(([bb, l, yl]) => [bb, INK, l, !!yl]));
  let x = 0.6;
  items.forEach(([big, col, lab, yl], i) => { stat(s, x, y, ws[i], big, col, lab, yl, `${g} ${lab}`, 24); x += ws[i] + 0.25; });
  N(s, notes);
}
{
  const rl = v((F) => RLs(F, "large")), hy = v((F) => HYs(F, "large")), gp = v((F) => gapS(F, "large"));
  gearSlide("large", "large: 성공률 차이는 작아졌지만, 움직임은 훨씬 부드럽다",
    [["6.14 / 7.00 s", "삽입 시각 (RL / 하이브리드)"], ["5,812 vs 22", "jerk 최대 rad/s³, 이동·세우기"]],
    "꽂기를 개선하면 전체 RL도 성공률은 따라오지만, 움직임 차이(jerk)는 그대로", false,
    "먼저 large 기어입니다. 왼쪽이 전체 RL, 오른쪽이 하이브리드이고, 같은 시작 장면에서 둘 다 성공한 예시를 골랐습니다. 영상은 12월 3일 모델로 찍은 것이고, 성공률은 6장 표 기준입니다. " +
    "꽂힌 시각은 전체 RL 6.14초, 하이브리드 7.00초로 큰 차이가 없습니다. 하지만 옮기고 세우는 구간의 움직임을 보시면 차이가 분명합니다. 이 구간의 jerk, 즉 가속도의 변화량 최대값이 전체 RL은 5,812, 하이브리드는 22입니다. " +
    `실제 로봇이라면 이 정도 차이는 감속기와 그리퍼에 주는 충격으로 그대로 나타납니다. 5시드 성공률은 전체 RL ${rl}, 하이브리드 ${hy}입니다. 전체 RL은 꽂는 정책에 손목 기울기 보정을 더해 다시 학습하면서 45 %에서 54 %까지 올라와, 성공률 차이는 ${gp.replace("+", "")}로 줄었습니다. 이 과정은 7장에서 설명드리겠습니다. 꽂기를 개선하면 전체 RL도 성공률은 따라오지만, 움직임의 차이는 그대로입니다.`);
}
{
  const g = "medium", rl = v((F) => RLs(F, g)), hy = v((F) => HYs(F, g)), gp = v((F) => gapS(F, g));
  const dropS = (F) => `${pct(FR(F, g).drop)} vs ${pct(FH(F, g).drop)}`;
  const keyF = (F) => `${maxGapGear === g ? "성공률 차이가 가장 큰 기어" : "성공률 차이"} (${gapS(F, g)}): 전체 RL은 옮기는 중 ${pct(FR(F, g).drop)}를 떨어뜨림`;
  gearSlide(g, "medium: 빠르지만 거칠다 vs 느리지만 안정적이다",
    [["3.20 / 5.52 s", "삽입 시각 (RL / 하이브리드)"], [v(dropS), "떨어뜨림 (RL / 하이브리드)", changedF(dropS)]],
    v(keyF), changedF(keyF),
    "다음은 medium입니다. 이번에는 전체 RL이 더 빠릅니다. 꽂힌 시각이 3.20초 대 5.52초입니다. " +
    `하지만 전체 RL은 빠른 대신 거칩니다. 옮기는 중에 기어를 떨어뜨린 비율이 전체 RL은 ${pct(FR(D.F, g).drop)}, 하이브리드는 ${pct(FH(D.F, g).drop)}입니다. 전체 RL은 기어를 흔들며 빠르게 옮기다 놓치는 경우가 많고, 하이브리드는 느리지만 안정적으로 옮깁니다. ` +
    `그 결과 5시드 성공률은 ${rl} 대 ${hy}로, ${maxGapGear === g ? "세 기어 중 차이가 " + gp.replace("+", "") + "로 가장 큽니다" : "차이는 " + gp.replace("+", "") + "입니다"}. ` +
    "전체 RL도 꽂는 정책을 다시 학습해 37 %에서 45 %까지 올렸지만, 옮기는 중에 떨어뜨리는 문제는 꽂기 정책으로는 해결되지 않아 차이가 크게 남았습니다." +
    (ST.J_medium.adopted ? ` 하이브리드 medium은 12월 7일 꽂기 기울기 보정으로 ${f1(ST.J_medium.m5_before)} %에서 ${f1(ST.J_medium.m5_after)} %가 되었습니다.` : ""));
}
{
  const g = "small", rl = v((F) => RLs(F, g)), hy = v((F) => HYs(F, g)), gp = v((F) => gapS(F, g));
  const keyF = (F) => `집기를 똑바로 고치자 둘 다 올랐고, 하이브리드가 더 많이 올라 차이가 커졌다 (${gapS(F, g)}) → 8장`;
  gearSlide(g, `small: 집기를 고치자 차이가 커졌다 (${gp})`,
    [["5.64 / 5.66 s", "삽입 시각 (RL / 하이브리드)"], [gp, "성공률 차이", changedF((F) => gapS(F, g))]],
    v(keyF), changedF((F) => gapS(F, g)),
    `마지막으로 small입니다. 꽂힌 시각이 5.64초와 5.66초로 거의 같고, 5시드 성공률도 ${rl}와 ${hy}로 차이가 ${gp.replace("+", "")}입니다. ` +
    "영상은 12/3 모델이라 집기를 고치기 전 장면입니다. 처음에는 small 차이가 2.4 %p로 작았습니다. 작은 기어가 손 안에서 기울어진 채로 넘어오는 경우가 많아, 두 방식 모두 꽂기 단계에서 막혔기 때문입니다. " +
    "그래서 small 기어를 똑바로 잡도록 집기 정책을 추가 학습했더니 두 방식 모두 올랐고, 하이브리드가 더 많이 올라 차이가 커졌습니다. " +
    "이 부분은 8장에서 숫자로 설명드리겠습니다. 먼저 6장에서 세 기어를 한 번에 비교하고, 7장에서 꽂기 개선을 보겠습니다.");
}

// 6. performance by size
{
  const s = add("CONTENT", "본문");
  s.addText(`크기별 성능: 하이브리드가 모두 높고, 차이는 ${maxGapGear}이 가장 크다`, { placeholder: "title" });
  const cats = GEARS;
  bar(s, cats, [{ name: "전체 RL", values: GEARS.map((g) => r1(FR(D.F, g).mean)) }, { name: "하이브리드", values: GEARS.map((g) => r1(FH(D.F, g).mean)) }], [RL, CU],
    { x: 0.6, y: 1.15, w: 6.1, h: 3.0, title: "성공률 (%, 5시드 평균)", valAxisMaxVal: 70, objectName: "성공률 막대" });
  bar(s, cats, [{ name: "전체 RL", values: GEARS.map((g) => r1(FR(D.F, g).drop)) }, { name: "하이브리드", values: GEARS.map((g) => r1(FH(D.F, g).drop)) }], [RL, CU],
    { x: 6.9, y: 1.15, w: 5.8, h: 3.0, title: "떨어뜨림 (% 에피소드)", valAxisMaxVal: 25, objectName: "떨어뜨림 막대" });
  if (GEARS.some((g) => changedF((F) => RLs(F, g) + HYs(F, g)))) mark(s, 0.55, 1.1, 6.2, 3.1, "성공률 막대");
  if (GEARS.some((g) => changedF((F) => pct(FR(F, g).drop) + pct(FH(F, g).drop)))) mark(s, 6.85, 1.1, 5.9, 3.1, "떨어뜨림 막대");
  const both = (fn) => GEARS.flatMap((g) => [cv((F) => fn(FR(F, g))), cv((F) => fn(FH(F, g)))]);
  const rows = [
    [ch(""), ch("large RL", RL), ch("large 하이브리드", CU, { fontSize: 12 }), ch("medium RL", RL), ch("medium 하이브리드", CU, { fontSize: 12 }), ch("small RL", RL), ch("small 하이브리드", CU, { fontSize: 12 })],
    [ch("성공률 (5시드)", INK, { align: "left" })].concat(both((r) => pct(r.mean))),
    [ch("떨어뜨림", INK, { align: "left" })].concat(both((r) => pct(r.drop))),
    [ch("jerk p50 (이동·세우기)", INK, { align: "left" })].concat(both((r) => jerkS(r.jerk[0]))),
    [ch("삽입 시각 p50", INK, { align: "left" })].concat(both((r) => r.tseat[0].toFixed(2) + " s")),
  ];
  table(s, rows, { x: 0.6, y: 4.3, w: 12.1, colW: [2.3, 1.55, 1.75, 1.55, 1.75, 1.45, 1.75], rowH: 0.36, objectName: "크기별 표" });
  const adoptedNames = [["J_large", "large 하이브리드"], ["J_medium", "medium 하이브리드"], ["I_small", "small 전체 RL"], ["J_small", "small 하이브리드"]].filter(([k]) => ST[k].adopted).map(([, n]) => n);
  T(s, "계획기: large v1-first, medium·small v2 · 전체 RL 꽂기는 기울기 보정 추가 학습 반영 (large·medium" + (smallRL ? "·small" : "") + ") · " +
    "small 하이브리드 fine-tune은 확인용 시드(1001/2002)에서 변화 없음 (29.9 → 29.9 %) · " + (adoptedNames.length ? `12/7 기울기 보정 채택: ${adoptedNames.join(", ")}` : "12/7 하이브리드 꽂기 기울기 보정은 채택 없음") + " · jerk 단위 rad/s³",
    { x: 0.6, y: 6.5, w: 12.1, h: 0.45, fontSize: 11, color: MUTED });
  const gl = v((F) => gapS(F, "large")), gm = v((F) => gapS(F, "medium")), gs = v((F) => gapS(F, "small"));
  N(s, `세 기어를 한 표로 보겠습니다. 왼쪽 막대가 5시드 평균 성공률입니다. 파란색이 전체 RL, 초록색이 하이브리드입니다. 하이브리드가 세 기어 모두 높지만, 차이는 medium ${gm.replace("+", "")}, large ${gl.replace("+", "")}, small ${gs.replace("+", "")}입니다. ` +
    `오른쪽은 떨어뜨림 비율입니다. medium에서 전체 RL이 ${pct(FR(D.F, "medium").drop)}로 가장 많이 떨어뜨리고, 하이브리드는 ${pct(FH(D.F, "medium").drop)}입니다. 성공률 차이와 떨어뜨림 차이가 같은 순서라는 점이 중요합니다. ` +
    "아래 표에서 이동·세우기 구간 jerk는 하이브리드가 수십 배 작습니다. " +
    "계획기는 large에 v1-first, medium과 small에 v2를 썼습니다. 전체 RL 꽂기 정책은 손목 기울기 보정을 더해 다시 학습한 결과이고, 하이브리드 꽂기에도 같은 보정을 시험한 결과는 다음 장에서 말씀드리겠습니다.");
}

// 7. tilt compensation (all-RL: H / I; hybrid: J)
{
  const s = add("CONTENT", "본문");
  s.addText("손목 기울기 보정: 전체 RL에는 효과, 하이브리드에는 " + hybTiltVerdict, { placeholder: "title" });
  mark(s, 0.4, 0.35, 12.5, 0.75, "제목");
  s.addShape(pres.shapes.RECTANGLE, { x: 0.6, y: 1.2, w: 5.7, h: 1.5, fill: { color: TINT }, line: { color: TINT }, objectName: "문제" });
  T(s, "문제", { x: 0.85, y: 1.28, w: 5.2, h: 0.32, fontSize: 14, bold: true, color: MUTED });
  T(s, [{ text: "전체 RL 꽂기 실패 대부분이 손 안 기울기 10° 초과로 놓기 조건에 못 들어감", options: { bold: true, breakLine: true } },
        { text: "D5 진단: 삽입 실패의 66.9 %가 정렬 못 함, 그중 93 %가 10° 넘게 기울어 있음", options: { color: MUTED, fontSize: 12 } }],
    { x: 0.85, y: 1.6, w: 5.2, h: 1.05, fontSize: 14 });
  s.addShape(pres.shapes.RECTANGLE, { x: 0.6, y: 2.85, w: 5.7, h: 1.05, fill: { color: TINT }, line: { color: TINT }, objectName: "방법" });
  T(s, [{ text: "방법  ", options: { bold: true, color: MUTED } }, { text: "기어 기울기와 축 xy 거리가 줄어들수록 보상 (진척형)", options: { bold: true, color: RL, breakLine: true } },
        { text: "놓기 규칙은 그대로 10°", options: { bold: true, color: RULE } }], { x: 0.85, y: 2.9, w: 5.2, h: 0.95, fontSize: 14, valign: "middle" });
  s.addShape(pres.shapes.RECTANGLE, { x: 0.6, y: 4.05, w: 5.7, h: 0.65, fill: { color: "FFFFFF" }, line: { color: RL, width: 1.5 }, objectName: "한 줄 요약" });
  T(s, "전체 RL: 규칙을 바꾸지 않고 RL이 학습으로 해결", { x: 0.8, y: 4.05, w: 5.3, h: 0.65, fontSize: 16, bold: true, color: RL, valign: "middle" });
  // hybrid (J) box: new in v3
  s.addShape(pres.shapes.RECTANGLE, { x: 0.6, y: 4.85, w: 5.7, h: 1.6, fill: { color: TINT }, line: { color: YB, width: 2.25 }, objectName: "하이브리드 적용 결과 (v2 대비 바뀜)" });
  T(s, [{ text: "하이브리드 꽂기에도 적용 (12/7)", options: { bold: true, color: CU, breakLine: true } },
        ...J.map((st, i) => ({ text: stageLine(st), options: { breakLine: i < 2, fontSize: 12 } }))], { x: 0.85, y: 4.9, w: 5.2, h: 1.1, fontSize: 13 });
  T(s, `전체 RL에는 효과(+${Math.round([...["large", "medium"], ...(smallRL ? ["small"] : [])].reduce((a, g) => a + tiltAfter(g) - BEFORE_RL[g], 0) / (smallRL ? 3 : 2))} %p), cuRobo가 이미 세워서 넘기는 하이브리드에는 ${hybTiltVerdict}`,
    { x: 0.85, y: 5.98, w: 5.2, h: 0.45, fontSize: 12, bold: true, color: INK, valign: "middle" });
  const dropTxt = "떨어뜨림은 조금 늘어남 (large 12.7 → 14.7 %, medium 21.6 → 23.0 %" + (smallRL ? `, small ${f1(ST.I_small.drop_before)} → ${f1(ST.I_small.drop_after)} %` : "") + ")";
  T(s, dropTxt, { x: 0.6, y: 6.55, w: 5.7, h: 0.3, fontSize: 10, color: MUTED });

  const cats = smallRL ? GEARS : ["large", "medium"];
  bar(s, cats, [{ name: "보정 전", values: cats.map((g) => BEFORE_RL[g]) }, { name: "보정 후", values: cats.map(tiltAfter) }], ["A9C3EC", RL],
    { x: 6.7, y: 1.1, w: 6.0, h: smallRL ? 2.45 : 2.75, title: "전체 RL 성공률 (%, 5시드 평균)", valAxisMaxVal: 65, objectName: "보정 전후 막대" });
  if (smallRL) mark(s, 6.65, 1.05, 6.1, 2.55, "보정 전후 막대");
  const rows = [
    [ch(""), ch("보정 전"), ch("보정 후", RL)],
    [ch("확인용 시드 1001/2002: large", INK, { align: "left" }), c("45.1 %"), c("51.6 %", { bold: true })],
    [ch("확인용 시드 1001/2002: medium", INK, { align: "left" }), c("36.3 %"), c("42.6 %", { bold: true })],
  ];
  if (smallRL) rows.push([ch("확인용 시드 1001/2002: small", INK, { align: "left" }), cn(pct(ST.I_small.conf_before)), cn(pct(ST.I_small.conf_after), { bold: true })]);
  rows.push([ch("large, 손 안 15–30°", INK, { align: "left" }), c("60.7 %"), c("75.0 %", { bold: true })],
            [ch("large, 손 안 60° 이상", INK, { align: "left" }), c("13.0 %"), c("18.0 %", { bold: true })],
            [ch("medium, 손 안 30–60°", INK, { align: "left" }), c("59.3 %"), c("73.3 %", { bold: true })],
            [ch("medium, 손 안 60° 이상", INK, { align: "left" }), c("19.5 %"), c("27.8 %", { bold: true })]);
  if (smallRL && ST.I_small.bins_before) rows.push([ch("small, 손 안 60° 이상", INK, { align: "left" }), cn(pct(ST.I_small.bins_before[3])), cn(pct(ST.I_small.bins_after[3]), { bold: true })]);
  const ty = smallRL ? 3.7 : 4.0, rh = smallRL ? 0.31 : 0.36;
  table(s, rows, { x: 6.7, y: ty, w: 6.0, colW: [3.2, 1.4, 1.4], rowH: rh, fontSize: smallRL ? 11 : 12, objectName: "보정 전후 표" });
  T(s, "손 안 기울기 = 꽂기로 넘길 때 기어가 손 안에서 기운 각도, 값은 그 구간의 꽂기 성공률. 보정 전: large D5 model_8000, medium model_8800" + (smallRL ? ", small model_9000" : ""),
    { x: 6.7, y: 6.6, w: 6.0, h: 0.4, fontSize: 10, color: MUTED });
  N(s, "손목 기울기 보정 결과입니다. 전체 RL이 꽂기에서 실패하는 이유를 진단해 보니, 삽입 실패의 66.9 %가 축에 정렬하지 못한 경우였고, 그중 93 %는 기어가 손 안에서 10도 넘게 기울어 있었습니다. 놓기 규칙이 기울기 10도 이내를 요구하기 때문에, 기울어진 채로는 손을 열 수 없었던 것입니다. " +
    "그래서 규칙은 그대로 두고, 기어 기울기와 축까지의 거리가 줄어들 때마다 보상을 주는 진척형 보상을 더해 꽂기 정책을 다시 학습했습니다. " +
    `그 결과 전체 RL large는 46.7 %에서 ${pct(FR(D.F, "large").mean)}로, medium은 37.4 %에서 ${pct(FR(D.F, "medium").mean)}로 올랐고` + (smallRL ? `, small도 29.3 %에서 ${pct(tiltAfter("small"))}로 올랐습니다` : "") + ". 고르는 데 쓰지 않은 확인용 시드에서도 똑같이 올랐습니다. " +
    "같은 보정을 하이브리드 꽂기 정책에도 적용해 봤습니다. " + J.map(stageLine).join(", ") + ". " +
    (jAdopted.length === 0 ? "하이브리드에는 효과가 없었습니다. cuRobo가 이미 기어를 세워서 넘기기 때문에 이 보상이 고칠 여지가 작았던 것으로 봅니다. " : "하이브리드에서는 효과가 작았습니다. cuRobo가 이미 기어를 세워서 넘기기 때문입니다. ") +
    "정리하면 전체 RL에는 효과가 있었고, 하이브리드에는 " + hybTiltVerdict + "입니다.");
}

// 8. why small gains little
{
  const s = add("CONTENT", "본문");
  T(s, "small의 병목은 손 안 자세: 똑바로 잡기로 둘 다 상승, 하이브리드가 더 큼", { x: 0.6, y: 0.3, w: 12.1, h: 0.8, fontSize: 25, bold: true, valign: "middle", objectName: "제목" });
  const rows = [
    [ch(""), ch("large"), ch("medium"), ch("small")],
    [ch("성공률 차이 (하이브리드 − 전체 RL)", INK, { align: "left" })].concat(GEARS.map((g) => cv((F) => gapS(F, g), { bold: g !== "large" }))),
    [ch("꽂기까지 넘긴 비율 (RL → 하이브리드)", INK, { align: "left" }), c("86 → 97 %"), c("70 → 97 %", { bold: true }), c("57 → 82 %")],
    [ch("전체 RL: 옮기는 중 떨어뜨림", INK, { align: "left" }), c("7.3 %"), c("17.4 %", { bold: true }), c("7.2 %")],
    [ch("하이브리드: 넘길 때 손 안 기울기 60° 이상", INK, { align: "left" })].concat(GEARS.map((g) => cv((F) => n60(FH(F, g)) + " %", { bold: g === "small" }))),
    [ch("  그중 꽂기 성공 (하이브리드)", INK, { align: "left" })].concat(GEARS.map((g) => cv((F) => pct(FH(F, g).bins[3][0])))),
    [ch("주된 병목", INK, { align: "left" }), c("꽂기", { bold: true, color: RL }), c("옮기기", { bold: true, color: CU }), c("꽂기", { bold: true, color: RL })],
  ];
  table(s, rows, { x: 0.6, y: 1.2, w: 8.0, colW: [3.8, 1.4, 1.4, 1.4], rowH: 0.44, objectName: "병목 표" });
  if (sgAdopted.length) {
    T(s, "넘긴 비율: 12/3 표 기준 · 떨어뜨림: 12/4 전체 RL 실패 단계 분석 · 기울기: 채택 하이브리드, 꽂기 단계로 넘긴 에피소드 기준", { x: 0.6, y: 4.36, w: 8.0, h: 0.26, fontSize: 9, color: MUTED });
    T(s, [{ text: "똑바로 잡기 fine-tune (S-grasp)  ", options: { bold: true, color: RL } }, { text: sgLine() }], { x: 0.65, y: 4.58, w: 7.9, h: 0.4, fontSize: 9.5, valign: "middle", objectName: "S-grasp 결과" });
    mark(s, 0.55, 4.56, 8.1, 0.44, "S-grasp 결과");
  } else
  T(s, "넘긴 비율: 12/3 표 기준(집기·옮기기 정책은 그 뒤 그대로) · 떨어뜨림: 12/4 전체 RL 실패 단계 분석 · 기울기: 채택 하이브리드, 꽂기 단계로 넘긴 에피소드 기준",
    { x: 0.6, y: 4.42, w: 8.0, h: 0.45, fontSize: 10, color: MUTED });
  const evF = (F) => `전체 RL 꽂기를 개선하자 large 차이는 11 → ${gapS(F, "large").replace("+", "")}로 줄고 medium 차이만 크게 남음 (떨어뜨림 ${pct(FR(F, "medium").drop)} vs ${pct(FH(F, "medium").drop)}) → 옮기기가 병목`;
  T(s, [{ text: "근거  ", options: { bold: true, color: CU } }, { text: v(evF) }], { x: 0.6, y: 5.0, w: 12.1, h: 0.6, fontSize: 14, valign: "middle", objectName: "근거 문장" });
  if (changedF(evF)) mark(s, 0.55, 4.97, 12.2, 0.66, "근거 문장");
  const sh = FH(D.F, "small"), s60 = v((F) => n60(FH(F, "small")) + " %");
  s.addShape(pres.shapes.RECTANGLE, { x: 9.0, y: 1.2, w: 3.7, h: 3.65, fill: { color: TINT }, line: changedF((F) => n60(FH(F, "small")) + pct(FH(F, "small").bins[0][0]) + pct(FH(F, "small").bins[3][0])) ? { color: YB, width: 2.25 } : { color: TINT }, objectName: "small 근거" });
  T(s, "small 하이브리드", { x: 9.25, y: 1.45, w: 3.3, h: 0.4, fontSize: 14, bold: true, color: MUTED });
  T(s, s60, { x: 9.25, y: 1.85, w: 3.3, h: 0.9, fontSize: 44, bold: true, color: RL });
  T(s, "가 손 안에서 60° 이상 기울어진 채 꽂기로 넘어감", { x: 9.25, y: 2.75, w: 3.3, h: 0.7, fontSize: 14 });
  T(s, [{ text: "꽂기 성공 (하이브리드)", options: { color: MUTED, breakLine: true } }, { text: `0–15°: ${pct(sh.bins[0][0])}`, options: { bold: true, breakLine: true } }, { text: `60° 이상: ${pct(sh.bins[3][0])}`, options: { bold: true, color: RL } }],
    { x: 9.25, y: 3.5, w: 3.3, h: 1.3, fontSize: 15 });
  s.addShape(pres.shapes.RECTANGLE, { x: 0.6, y: 5.75, w: 12.1, h: 0.95, fill: { color: "FFFFFF" }, line: { color: CU, width: 1.5 }, objectName: "결론 문장" });
  T(s, "cuRobo는 옮기기가 병목일 때 크게 돕고, 넘어온 자세가 좋을수록 효과가 커진다.", { x: 0.85, y: 5.75, w: 11.6, h: 0.95, fontSize: 20, bold: true, valign: "middle" });
  N(s, "기어마다 병목이 어디인지 설명하겠습니다. " +
    `medium은 전체 RL이 옮기는 중에 많이 떨어뜨리고, 꽂기 단계까지 가져간 비율도 70 %에 그칩니다. 꽂기를 개선한 뒤에도 떨어뜨림은 ${pct(FR(D.F, "medium").drop)} 대 ${pct(FH(D.F, "medium").drop)}입니다. 하이브리드는 이것을 97 %까지 올립니다. 병목이 옮기기였기 때문에 cuRobo가 크게 도왔고, 꽂기 정책을 개선한 뒤에도 ${v((F) => gapS(F, "medium")).replace("+", "")} 차이가 남았습니다. 반면 large는 전체 RL의 꽂기 정책에 기울기 보정을 더하자 차이가 11 %p에서 ${v((F) => gapS(F, "large")).replace("+", "")}로 줄었습니다. large의 병목도 사실은 꽂기였다는 뜻입니다. ` +
    `small은 다릅니다. 하이브리드로 옮겨도 ${s60}가 손 안에서 60도 이상 기울어진 채로 꽂기 단계에 넘어옵니다. 이 경우 꽂기 성공률은 ${pct(sh.bins[3][0])}로, 곧게 잡힌 경우 ${pct(sh.bins[0][0])}와 비교하면 크게 낮습니다. 경로계획은 팔을 옮길 뿐 손 안의 기어 자세를 고치지는 못합니다. ` +
    (sgAdopted.length ? `small 기어를 똑바로 잡도록 집기 정책을 추가 학습한 결과도 반영했습니다. ${sgLine()}. ` : "") +
    "집기를 고치기 전에는 small 차이가 2.4 %p로 작았지만, 기어가 똑바로 넘어오자 하이브리드의 꽂기 성공이 크게 올라 차이가 커졌습니다. " +
    "그래서 결론은 이렇습니다. cuRobo는 옮기기가 병목일 때 크게 돕고, 넘어온 자세가 좋을수록 효과가 커집니다.");
}

// 9. three-gear demo (v3: all-RL vs hybrid if the all-RL demo ran)
const R3 = D.R3 && D.R3.allrl ? D.R3 : null;
if (!R3) {
  const s = add("CONTENT", "본문");
  s.addText("3개 연속 데모(하이브리드): 한 에피소드에 기어 3개", { placeholder: "title" });
  const vw = 5.4, vh = vw * 952 / 1280;
  video(s, path.join(FV, "final_1207/three_gears/three_gears_s42_env14.mp4"), path.join(IMG, "three.jpg"), 0.6, 1.2, vw, vh, "3개 연속 영상");
  T(s, "seed 42, env 14: 3개 모두 성공 (large → medium → small) · 순서 변경 장면은 부록 A8", { x: 0.6, y: 1.2 + vh + 0.05, w: vw, h: 0.3, fontSize: 11, color: MUTED });
  chip(s, 0.6, 5.95, 1.25, SCR, "스크립트", "단순화 표시");
  T(s, "단순화: 기어마다 축 위치를 맞춰 줌", { x: 1.95, y: 5.95, w: 4.0, h: 0.34, fontSize: 14, valign: "middle" });
  T(s, "성공 = 자기 차례 끝에 꽂혀 있고 마지막까지 축에 남은 것", { x: 0.6, y: 6.4, w: 5.4, h: 0.3, fontSize: 11, color: MUTED });
  s.addChart(pres.charts.BAR, [{ name: "기존 순서 (5시드)", labels: ["0개", "1개", "2개", "3개"], values: [19.5, 45.9, 29.8, 4.7] }], Object.assign({
    x: 6.4, y: 1.15, w: 3.6, h: 2.75, barDir: "col", chartColors: [CU], barGapWidthPct: 50,
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0", dataLabelFontSize: 11, dataLabelColor: INK,
    catAxisLabelColor: MUTED, catAxisLabelFontSize: 12, valAxisHidden: true, valGridLine: { style: "none" }, catGridLine: { style: "none" },
    valAxisMinVal: 0, valAxisMaxVal: 60, showLegend: false, showTitle: true, title: "꽂은 개수 분포 (% 에피소드, 5시드)", titleFontSize: 13, titleColor: INK, objectName: "꽂은 개수 분포",
  }, chartText));
  T(s, "평균 꽂은 개수", { x: 10.25, y: 1.4, w: 2.45, h: 0.35, fontSize: 13, color: MUTED });
  T(s, "1.20", { x: 10.25, y: 1.75, w: 2.45, h: 0.9, fontSize: 44, bold: true, color: CU });
  T(s, "/ 3개 (5시드, 1,280 에피소드) · 3개 모두 4.7 %", { x: 10.25, y: 2.65, w: 2.45, h: 0.6, fontSize: 12, color: MUTED });
  const rows = [
    [ch(""), ch("기존 L → M → S"), ch("순서 변경 M → L → S")],
    [ch("평균 꽂은 개수 (seed 42)", INK, { align: "left" }), c("1.09", { bold: true }), c("1.07", { bold: true })],
    [ch("0 / 1 / 2 / 3개 (%, seed 42)", INK, { align: "left" }), c("23.8 / 47.3 / 25.4 / 3.5"), c("28.9 / 38.7 / 28.5 / 3.9")],
    [ch("기어별 성공 L / M / S (%)", INK, { align: "left" }), c("58.6 / 34.4 / 15.6"), c("39.8 / 48.8 / 18.8")],
    [ch("먼저 집은 기어가 옆 기어를 밂", INK, { align: "left" }), c("medium 99.2 %"), c("large 65.6 %")],
  ];
  table(s, rows, { x: 6.4, y: 4.1, w: 6.3, colW: [2.4, 2.0, 1.9], rowH: 0.42, fontSize: 12, objectName: "순서 비교 표" });
  T(s, "순서를 바꾸면 이번엔 medium이 large를 66 % 밀어냄 → 어느 순서든 먼저 집는 기어가 옆 기어를 민다", { x: 6.4, y: 6.25, w: 6.3, h: 0.6, fontSize: 13, bold: true });
  N(s, "다음은 하이브리드로 기어 세 개를 한 에피소드에서 연속으로 옮겨 꽂는 데모입니다. 영상은 seed 42의 14번 환경으로, 세 개 모두 성공한 예시입니다. " +
    "성공은 엄격하게 셌습니다. 자기 차례가 끝났을 때 꽂혀 있고, 에피소드 끝까지 축에 남아 있는 것만 성공입니다. " +
    "5시드 1,280 에피소드에서 평균 1.20개를 꽂았고, 세 개 모두 꽂은 비율은 4.7 %입니다. 한 개만 꽂는 경우가 46 %로 가장 많습니다. " +
    "단순화가 하나 있습니다. 정책들이 모두 축이 같은 자리에 있을 때 학습됐기 때문에, 기어마다 베이스 위치를 맞춰 주었습니다. " +
    "오른쪽 표는 순서를 바꿔 medium부터 옮긴 결과입니다. 평균은 1.09와 1.07로 거의 같았습니다. 이번에는 먼저 옮긴 medium이 옆의 large를 66 % 밀어냈습니다. 즉 순서 문제가 아니라, 먼저 집는 기어가 옆 기어를 미는 집기 동작이 문제입니다.");
} else {
  const s = add("CONTENT", "본문");
  s.addText("3개 연속 데모: 전체 RL vs 하이브리드 (한 에피소드에 기어 3개)", { placeholder: "title" });
  mark(s, 0.4, 0.35, 12.5, 0.75, "제목");
  const A = R3.allrl, H = R3.hybrid_same, H5 = R3.hybrid5, same5 = A.seeds.length === 5;
  const vw = 4.15, vh = vw * 952 / 1280;
  const vidA = D.R3_video ? path.join(FV, "..", D.R3_video) : "", posterA = path.join(IMG, "three_allrl.jpg");
  if (vidA && fs.existsSync(vidA) && fs.existsSync(posterA)) video(s, vidA, posterA, 0.6, 1.2, vw, vh, "전체 RL 3개 연속 영상");
  else { s.addShape(pres.shapes.RECTANGLE, { x: 0.6, y: 1.2, w: vw, h: vh, fill: { color: TINT }, line: { color: TINT }, objectName: "전체 RL 영상 없음" });
         T(s, "전체 RL 영상 없음", { x: 0.6, y: 1.2, w: vw, h: vh, fontSize: 14, color: MUTED, align: "center", valign: "middle" }); }
  video(s, path.join(FV, "final_1207/three_gears/three_gears_s42_env14.mp4"), path.join(IMG, "three.jpg"), 0.85 + vw, 1.2, vw, vh, "하이브리드 3개 연속 영상");
  const envA = vidA ? (vidA.match(/env(\d+)\.mp4$/) || [])[1] : null;
  chip(s, 0.6, 1.2 + vh + 0.08, 1.3, RL, "전체 RL", "전체 RL 영상 라벨");
  T(s, envA != null ? `seed 42, env ${envA}` : "", { x: 2.0, y: 1.2 + vh + 0.08, w: 2.7, h: 0.34, fontSize: 11, color: MUTED, valign: "middle" });
  chip(s, 0.85 + vw, 1.2 + vh + 0.08, 1.3, CU, "하이브리드", "하이브리드 영상 라벨");
  T(s, "seed 42, env 14 (3개 모두 성공)", { x: 2.25 + vw, y: 1.2 + vh + 0.08, w: 2.7, h: 0.34, fontSize: 11, color: MUTED, valign: "middle" });
  // big numbers
  const bx = 9.45;
  T(s, "평균 꽂은 개수 (/ 3개)", { x: bx, y: 1.2, w: 3.3, h: 0.35, fontSize: 13, color: MUTED });
  T(s, [{ text: A.mean.toFixed(2), options: { color: RL } }, { text: "  vs  ", options: { color: MUTED, fontSize: 20 } }, { text: H.mean.toFixed(2), options: { color: CU } }],
    { x: bx, y: 1.55, w: 3.3, h: 0.85, fontSize: 38, bold: true, valign: "middle", objectName: "평균 꽂은 개수" });
  T(s, `전체 RL vs 하이브리드 (seed ${A.seeds.join(", ")})`, { x: bx, y: 2.4, w: 3.3, h: 0.35, fontSize: 11, color: MUTED });
  T(s, "3개 모두 꽂음", { x: bx, y: 2.9, w: 3.3, h: 0.35, fontSize: 13, color: MUTED });
  T(s, [{ text: pct(A.dist[3]), options: { color: RL } }, { text: "  vs  ", options: { color: MUTED, fontSize: 18 } }, { text: pct(H.dist[3]), options: { color: CU } }],
    { x: bx, y: 3.25, w: 3.3, h: 0.7, fontSize: 28, bold: true, valign: "middle", objectName: "3개 모두" });
  mark(s, bx - 0.1, 1.15, 3.45, 2.85, "숫자");
  const cols = [ch(""), ch(`전체 RL (${same5 ? "5시드" : "seed " + A.seeds.join(", ")})`, RL), ch(`하이브리드 (${same5 ? "5시드" : "같은 시드"})`, CU)].concat(same5 ? [] : [ch("하이브리드 (5시드)", CU)]);
  const set = [A, H].concat(same5 ? [] : [H5]);
  const row = (lab, fn, o = {}) => [ch(lab, INK, { align: "left" })].concat(set.map((x) => cn(fn(x), Object.assign({ fontSize: 11 }, o))));
  const rows = [cols,
    row("평균 꽂은 개수", (x) => x.mean.toFixed(2), { bold: true }),
    row("0 / 1 / 2 / 3개 (%)", (x) => x.dist.map(f1).join(" / ")),
    row("기어별 성공 L / M / S (%)", (x) => GEARS.map((g) => f1(x.per[g])).join(" / ")),
    row("large 차례에 medium을 밂", (x) => pct(x.push["large>medium"])),
  ];
  const tw = same5 ? [3.0, 2.95, 2.95] : [2.6, 2.1, 2.1, 2.05];
  table(s, rows, { x: 0.6, y: 4.65, w: tw.reduce((a, b) => a + b, 0), colW: tw, rowH: 0.34, objectName: "전체 RL vs 하이브리드 표" });
  chip(s, 9.75, 4.7, 1.25, SCR, "스크립트", "단순화 표시");
  T(s, "기어마다 축 위치를 맞춰 줌", { x: 9.75, y: 5.1, w: 3.0, h: 0.35, fontSize: 12, valign: "middle" });
  T(s, "성공 = 자기 차례 끝에 꽂혀 있고 마지막까지 축에 남은 것 · 순서 변경(M → L → S)은 부록 A8",
    { x: 9.75, y: 5.5, w: 3.0, h: 0.9, fontSize: 10, color: MUTED });
  const b3 = R3.both3_s42 || [];
  T(s, (b3.length ? `seed 42에서 두 방식 모두 3개 성공한 env: ${b3.slice(0, 8).join(", ")}${b3.length > 8 ? " 외" : ""}` : "seed 42에서 두 방식 모두 3개 성공한 env 없음") + (D.R3_status && !D.R3_status.startsWith("완료") ? ` · 전체 RL: ${D.R3_status}` : ""),
    { x: 0.6, y: 6.5, w: 9.0, h: 0.35, fontSize: 11, color: MUTED });
  const topFail = (x, g) => { const e = Object.entries(x.fail[g]); return e.length ? `${e[0][0]} ${f1(e[0][1])} %` : "없음"; };
  N(s, "기어 세 개를 한 에피소드에서 순서대로 옮겨 꽂는 데모를 전체 RL과 하이브리드로 비교했습니다. 학습은 하지 않고, 각 방식의 채택 모델로 평가만 했습니다. 왼쪽 영상이 전체 RL, 오른쪽이 하이브리드입니다. " +
    "성공은 자기 차례가 끝났을 때 꽂혀 있고, 에피소드 끝까지 축에 남아 있는 것만 셌습니다. " +
    `${same5 ? "5시드" : "seed " + A.seeds.join(", ")} 기준으로 평균 꽂은 개수는 전체 RL ${A.mean.toFixed(2)}개, 하이브리드 ${H.mean.toFixed(2)}개이고, 세 개 모두 꽂은 비율은 ${pct(A.dist[3])} 대 ${pct(H.dist[3])}입니다. ` +
    `기어별로는 전체 RL이 large ${pct(A.per.large)}, medium ${pct(A.per.medium)}, small ${pct(A.per.small)}, 하이브리드가 ${pct(H.per.large)}, ${pct(H.per.medium)}, ${pct(H.per.small)}입니다. ` +
    `가장 큰 실패는 전체 RL medium의 ${topFail(A, "medium")}, 하이브리드 medium의 ${topFail(H, "medium")}입니다. ` +
    `두 방식 모두 large를 집을 때 옆의 medium을 밀어냅니다(전체 RL ${pct(A.push["large>medium"])}, 하이브리드 ${pct(H.push["large>medium"])}). 집기 정책이 같기 때문입니다. ` +
    "단순화가 하나 있습니다. 정책들이 모두 축이 같은 자리에 있을 때 학습됐기 때문에, 기어마다 베이스 위치를 맞춰 주었습니다.");
}

// 10. limits
{
  const s = add("CONTENT", "본문");
  s.addText("한계와 다음 과제", { placeholder: "title" });
  const jBig = jAdopted.length ? "+" + f1(Math.max(...jGain)) + " %p" : "효과 없음";
  const cards = [
    [RL, "99.8 %", "먼저 집는 기어가 옆 기어를 밂", "large 차례 99.8 %, 순서 바꾸면 medium 차례 65.6 %" + (R3 ? `, 전체 RL도 ${pct(R3.allrl.push["large>medium"])}` : "") + " → 주변을 고려한 집기 필요", !!R3],
    [CU, "47–58 %", "cuRobo 계획 실패 1위: 목표 자세 충돌", "손목이 위 선반 바닥에 닿음 (실패 중 large 58 · medium 47 · small 52 %)", false],
    [RULE, "+4 %p", "놓기 규칙 10°", "20° 완화 시 large +4 %p, medium·small 거의 변화 없음, 차이는 유지", false],
    [RL, jBig, "기울기 보정: 하이브리드 꽂기에는 " + hybTiltVerdict, J.map(stageLine).join(" · ") + " → cuRobo가 세워서 넘기므로 고칠 여지가 작음", true],
    [RL, v((F) => n60(FH(F, "small")) + " %"), "꽂기 단계 개선", `small은 ${v((F) => n60(FH(F, "small")) + " %")}가 60° 이상 기울어진 채 넘어옴 → 기울어진 기어도 꽂는 정책, 다시 잡기` + (sgAdopted.length ? ` (똑바로 잡기 fine-tune 반영)` : ""), changedF((F) => n60(FH(F, "small")) + "") || sgAdopted.length > 0],
  ];
  cards.forEach(([col, big, head, body, chg], i) => {
    const top = i < 3, cw = top ? 3.9 : 5.95, chh = 2.6;
    const x = top ? 0.6 + i * (cw + 0.2) : 0.6 + (i - 3) * (cw + 0.2), y = top ? 1.2 : 4.0;
    s.addShape(pres.shapes.RECTANGLE, { x, y, w: cw, h: chh, fill: { color: TINT }, line: chg ? { color: YB, width: 2.25 } : { color: TINT }, objectName: `한계 ${i + 1}` + (chg ? " (v2 대비 바뀜)" : "") });
    T(s, big, { x: x + 0.25, y: y + 0.15, w: cw - 0.5, h: 0.75, fontSize: big.length > 8 ? 26 : 32, bold: true, color: col, valign: "middle" });
    T(s, head, { x: x + 0.25, y: y + 0.95, w: cw - 0.5, h: 0.65, fontSize: 16, bold: true, valign: "top" });
    T(s, body, { x: x + 0.25, y: y + 1.6, w: cw - 0.5, h: 0.9, fontSize: i === 3 ? 11 : 13, color: MUTED });
  });
  N(s, "한계와 다음 과제 다섯 가지입니다. " +
    "첫째, 3개 연속 데모에서 먼저 집는 기어가 옆 기어를 밀어냅니다. large 차례에 medium을 99.8 %, 순서를 바꾸면 medium 차례에 large를 65.6 % 밀었습니다." + (R3 ? ` 전체 RL로 해도 ${pct(R3.allrl.push["large>medium"])}로 같았습니다.` : "") + " 지금 집기 정책은 주변 물체를 고려하지 않으므로, 주변을 고려한 집기가 필요합니다. " +
    "둘째, cuRobo 계획 실패의 가장 큰 원인은 목표 자세 충돌입니다. 기울어진 기어를 세우려면 손목이 낮게 내려가야 하는데, 이때 위 선반 바닥과 부딪힙니다. 실패 중 47에서 58 %가 여기에 해당합니다. " +
    "셋째, 놓기 규칙의 기울기 10도는 large에서 보수적입니다. 20도로 완화하면 large는 두 방식 모두 약 4 %p 오르고, medium과 small은 거의 변화가 없습니다. 어느 경우든 두 방식의 차이는 유지됩니다. " +
    `넷째, 손목 기울기 보정을 하이브리드 꽂기에도 적용해 봤지만 ${hybTiltVerdict === "효과 없음" ? "효과가 없었습니다" : "효과가 작았습니다"}. ` + J.map(stageLine).join(", ") + ". cuRobo가 이미 기어를 세워서 넘기기 때문에, 하이브리드에서 남은 꽂기 실패는 기울기가 아닌 다른 원인을 봐야 합니다. " +
    `다섯째, 결국 남은 병목은 꽂기입니다. small은 ${v((F) => n60(FH(F, "small")) + " %")}가 60도 이상 기울어진 채 넘어오므로, 기울어진 기어도 꽂을 수 있는 정책이나 다시 잡는 동작이 필요합니다.`);
}

// 11. summary
{
  const s = add("CONTENT", "본문");
  s.addText("정리", { placeholder: "title" });
  const gM = maxGapGear, gapBig = "+" + Math.round(gapN(D.F, gM)) + " %p";
  const others = GEARS.filter((g) => g !== gM);
  const ratios = GEARS.map((g) => FR(D.F, g).jerk[0] / FH(D.F, g).jerk[0]);
  const jerkBig = `${Math.floor(Math.min(...ratios) / 10) * 10}–${Math.ceil(Math.max(...ratios) / 10) * 10}×`;
  const tg = ["large", "medium"].concat(smallRL ? ["small"] : []);
  const rlGain = Math.round(tg.reduce((a, g) => a + tiltAfter(g) - BEFORE_RL[g], 0) / tg.length);
  const allPos = GEARS.every((g) => gapN(D.F, g) > 0);
  const l1 = `차이는 ${gM}이 ${gapS(D.F, gM)}로 가장 크다. 하이브리드는 ${allPos ? "세 기어 모두 높지만" : "대부분 높지만"} ${others.join("·")}은 ${others.map((g) => gapS(D.F, g).replace(" %p", "")).join(" / ")} %p.`;
  const l3 = `손목 기울기 보정으로 전체 RL 성공률 상승 (` + tg.map((g) => `${g} ${f1(BEFORE_RL[g])} → ${f1(tiltAfter(g))} %`).join(", ") + `). 하이브리드에는 ${hybTiltVerdict}.`;
  const v2l1 = "차이는 medium이 +13.7 %p로 가장 크다. 하이브리드는 세 기어 모두 높지만 large·small은 +3.4 / +2.4 %p.";
  const v2l3 = "손목 기울기 보정으로 전체 RL 성공률 상승 (large 46.7 → 53.9 %, medium 37.4 → 44.6 %). 규칙은 그대로.";
  const lines = [
    [CU, gapBig, l1, gapBig !== "+14 %p" || l1 !== v2l1],
    [CU, jerkBig, "하이브리드는 이동·세우기 구간 jerk가 약 " + jerkBig.replace("×", "배") + " 작고, 떨어뜨림이 줄어든다.", jerkBig !== "40–90×"],
    [RL, `+${rlGain} %p`, l3, l3 !== v2l3],
    [RL, "꽂기", "남은 병목은 꽂기와 주변을 고려한 집기다. cuRobo는 옮기기가 병목일 때 가장 효과가 크다." + (R3 ? ` 3개 연속은 평균 ${R3.allrl.mean.toFixed(2)} vs ${R3.hybrid_same.mean.toFixed(2)}개.` : ""), !!R3],
  ];
  lines.forEach(([col, big, text, chg], i) => {
    const y = 1.25 + i * 1.38;
    T(s, big, { x: 0.7, y, w: 2.7, h: 1.2, fontSize: big.length > 6 ? 32 : 38, bold: true, color: col, valign: "middle" });
    T(s, text, { x: 3.6, y, w: 9.1, h: 1.2, fontSize: text.length > 80 ? 17 : 19, valign: "middle" });
    if (chg) mark(s, 0.55, y + 0.02, 12.2, 1.16, `정리 ${i + 1}`);
  });
  N(s, "정리하겠습니다. " +
    `첫째, 옮기기와 세우기만 cuRobo 경로계획으로 바꾼 하이브리드는 세 기어 모두에서 전체 RL보다 성공률이 높았습니다. 차이는 ${gM}이 ${gapS(D.F, gM).replace("+", "")}로 가장 컸고, ${others.join("와 ")}는 ${others.map((g) => gapS(D.F, g).replace("+", "")).join("와 ")}로 작았습니다. ` +
    `둘째, 성공률뿐 아니라 움직임의 질이 크게 좋아졌습니다. 옮기는 구간의 jerk가 약 ${jerkBig.replace("×", "배")} 작아지고, 떨어뜨림도 줄었습니다. 실제 로봇으로 옮길 때 이 점이 특히 중요합니다. ` +
    `셋째, 전체 RL도 손목 기울기 보정으로 평균 약 ${rlGain} %p 올랐습니다. 규칙을 바꾸지 않고 학습으로 해결했습니다. 같은 보정은 하이브리드에는 ${hybTiltVerdict === "효과 없음" ? "효과가 없었습니다" : "효과가 작았습니다"}. ` +
    "넷째, 남은 병목은 꽂기와 주변을 고려한 집기입니다. cuRobo는 옮기기가 병목일 때 가장 효과가 크고, small처럼 집기를 고쳐 기어가 똑바로 넘어오면 효과가 더 커졌습니다. " +
    (R3 ? `기어 세 개를 연속으로 할 때도 평균 ${R3.allrl.mean.toFixed(2)}개 대 ${R3.hybrid_same.mean.toFixed(2)}개였습니다. ` : "") +
    "들어 주셔서 감사합니다. 질문 받겠습니다.");
}

// =========================================================== 부록
pres.addSection({ title: "부록" });
GEARS.forEach((g, i) => {
  const s = add("CONTENT", "부록");
  s.addText(`부록 A${i + 1}. ${g}: 16 env 비교 (seed 42, 대표 프레임)`, { placeholder: "title" });
  const vw = 12.1, vh = vw * 566 / 1800;
  const v3 = D.v3video[g] && fs.existsSync(path.join(IMG, `${g}_n16_v3.jpg`));
  s.addImage({ path: path.join(IMG, v3 ? `${g}_n16_v3.jpg` : (g === "small" ? "small_n16.jpg" : `${g}_n16_v2.jpg`)), x: 0.6, y: 1.3, w: vw, h: vh, objectName: `${g} 16 env 대표 프레임` });
  if (v3) mark(s, 0.55, 1.25, vw + 0.1, vh + 0.1, `${g} 대표 프레임`);
  chip(s, 0.6, 1.3 + vh + 0.2, 1.6, RL, "왼쪽: 전체 RL", `${g} 왼쪽`);
  chip(s, 6.65, 1.3 + vh + 0.2, 1.8, CU, "오른쪽: 하이브리드", `${g} 오른쪽`);
  T(s, `영상: final_videos/${v3 ? "final_1207_v3" : "final_1207_v2"}/${g}_allrl_vs_hybrid.mp4 · 같은 칸 = 같은 env(0–15), 각 칸에 단계와 성공/실패 표시`, { x: 0.6, y: 1.3 + vh + 0.65, w: 12.1, h: 0.35, fontSize: 12, color: MUTED });
  table(s, [[ch("5시드 성공률"), ch("전체 RL", RL), ch("하이브리드", CU)], [ch(g), cv((F) => RLs(F, g)), cv((F) => HYs(F, g))]],
    { x: 0.6, y: 6.2, w: 5.0, colW: [1.8, 1.6, 1.6], rowH: 0.34, objectName: `${g} 성공률 표` });
  N(s, `${g} 기어의 seed 42에서 0번부터 15번까지 16개 환경을 나란히 놓은 영상의 한 장면입니다. 영상 파일은 따로 준비해 두었습니다. 왼쪽 4×4가 전체 RL, 오른쪽 4×4가 하이브리드이고, 같은 칸은 같은 시작 장면입니다. ` +
    "각 칸 위에 지금 단계와 축까지 거리, 기울기가 표시되고, 끝나면 성공인지 실패인지와 실패 이유가 나옵니다. 질문이 있을 때 특정 실패 장면을 보여 드리는 용도로 준비했습니다.");
});

// A4 sweep
{
  const s = add("CONTENT", "부록");
  s.addText("부록 A4. 놓기 조건 스윕 (평가만)", { placeholder: "title" });
  const sw = [["10° / 0.326 (기준)", 45.0, 55.7], ["15° / 0.326", 49.8, 61.2], ["20° / 0.326", 51.6, 62.0], ["10° / 0.318", 46.7, 56.7], ["15° / 0.318", 50.4, 61.8], ["20° / 0.318", 51.6, 62.4]];
  const rows = [[ch("기울기 한계 / z 하한"), ch("전체 RL (model_5700)", RL), ch("하이브리드 (model_9200)", CU), ch("차이 (%p)")]]
    .concat(sw.map(([k, a, b]) => [c(k, { align: "left", bold: k.includes("기준") }), c(a.toFixed(1) + " %"), c(b.toFixed(1) + " %"), c("+" + (b - a).toFixed(1))]));
  table(s, rows, { x: 0.6, y: 1.3, w: 6.6, colW: [2.1, 1.6, 1.7, 1.2], rowH: 0.4, objectName: "스윕 표" });
  T(s, "규칙 완화 시 두 방식 모두 상승, 차이는 유지 (+10.0 ~ +11.4 %p). 최종 표는 10° / 0.326 유지. 스윕 당시 모델이라 6장 숫자와 직접 비교하지 않음. 상세: experiments/2026-12-04_release_sweep.md",
    { x: 0.6, y: 4.3, w: 6.6, h: 1.0, fontSize: 12, color: MUTED });
  const g2 = [["large", "전체 RL"], ["large", "하이브리드"], ["medium", "전체 RL"], ["medium", "하이브리드"], ["small", "전체 RL"], ["small", "하이브리드"]];
  const base = { "large전체 RL": "53.9", "large하이브리드": "57.3", "medium전체 RL": "44.6", "medium하이브리드": "58.3", "small전체 RL": "29.3", "small하이브리드": "31.7" };
  const t20 = { "large전체 RL": "57.9", "large하이브리드": "61.6", "medium전체 RL": "45.2", "medium하이브리드": "58.6", "small전체 RL": "29.8", "small하이브리드": "31.7" };
  const dlt = { "large전체 RL": "+4.0", "large하이브리드": "+4.2", "medium전체 RL": "+0.5", "medium하이브리드": "+0.3", "small전체 RL": "+0.5", "small하이브리드": "+0.0" };
  const rows2 = [[ch("12/6 채택 모델"), ch("10° / 0.326"), ch("20° / 0.326"), ch("Δ")]]
    .concat(g2.map(([g, m]) => [c(`${g} ${m}`, { align: "left", color: m === "전체 RL" ? RL : CU }),
      c(base[g + m] + " %"), c(t20[g + m] + " %", { bold: true }), c(dlt[g + m])]));
  T(s, "채택 모델 기준 (12/6 채택, 5시드)", { x: 7.6, y: 1.3, w: 5.1, h: 0.35, fontSize: 14, bold: true });
  table(s, rows2, { x: 7.6, y: 1.75, w: 5.1, colW: [1.9, 1.15, 1.25, 0.8], rowH: 0.4, objectName: "채택 모델 스윕 표" });
  const ch7 = [["J_medium", "medium 하이브리드"], ["I_small", "small 전체 RL"], ["J_small", "small 하이브리드"]].filter(([k]) => ST[k].adopted).map(([, n]) => n);
  if (ch7.length) { T(s, `12/7에 바뀐 모델(${ch7.join(", ")})은 20° 조건 미평가`, { x: 7.6, y: 4.65, w: 5.1, h: 0.5, fontSize: 11, color: MUTED }); mark(s, 7.55, 4.62, 5.2, 0.56, "12/7 모델 주석"); }
  N(s, "놓기 규칙의 조건을 바꿔 평가만 다시 한 결과입니다. 기울기 한계를 10도에서 20도로 넓히면 두 방식 모두 약 6 %p 오르고, 하이브리드와 전체 RL의 차이는 10에서 11 %p로 유지됩니다. z 하한만 낮춘 효과는 1에서 2 %p로 작습니다. " +
    "오른쪽은 12월 6일 채택 모델 6개로 다시 평가한 결과입니다. large는 두 방식 모두 약 4 %p 오르고, medium과 small은 거의 변하지 않습니다. 하이브리드와 전체 RL의 차이는 어느 규칙에서도 유지됩니다. 최종 표는 기존 10도 규칙을 그대로 썼습니다.");
}

// A5 seeds & checkpoints
{
  const s = add("CONTENT", "부록");
  s.addText("부록 A5. 시드별 숫자와 체크포인트", { placeholder: "title" });
  const LG = "logs/rsl_rl/shelf_retrieval_ur5/";
  const ckV2 = { "large전체 RL": "2026-12-05_15-33-19_insert_tiltcomp_large/model_12000.pt", "large하이브리드": "2026-12-04_02-58-33_insert_e_E_large/model_12500.pt",
    "medium전체 RL": "2026-12-06_00-46-59_insert_tiltcomp_medium/model_12500.pt", "medium하이브리드": "2026-12-04_07-41-39_insert_e_E_medium/model_15350.pt",
    "small전체 RL": "2026-12-03_00-04-25_insert_small/model_9000.pt", "small하이브리드": "2026-12-03_22-47-28_insert_e_E_small_b/model_14750.pt" };
  const ckOf = (g, m) => { const p = D.ckpt[g][m === "전체 RL" ? "allrl" : "hybrid"]; return p ? p.replace(LG, "") : ckV2[g + m]; };
  const rows = [[ch("기어"), ch("방식"), ch("5시드"), ch("42 / 7 / 123 / 1001 / 2002 (%)"), ch("꽂기 체크포인트 (logs/rsl_rl/shelf_retrieval_ur5/)")]];
  GEARS.forEach((g) => ["전체 RL", "하이브리드"].forEach((m) => {
    const o = { fontSize: 11 }, r = (F) => (m === "전체 RL" ? FR(F, g) : FH(F, g));
    const ck = ckOf(g, m);
    rows.push([c(g, o), c(m, Object.assign({ color: m === "전체 RL" ? RL : CU, bold: true }, o)), cv((F) => pct(r(F).mean), o),
      cv((F) => r(F).per.map((x) => x.toFixed(1)).join(" / "), o), ck !== ckV2[g + m] ? cn(ck, Object.assign({ align: "left" }, o)) : c(ck, Object.assign({ align: "left" }, o))]);
  }));
  table(s, rows, { x: 0.6, y: 1.3, w: 12.1, colW: [0.9, 1.2, 0.9, 3.3, 5.8], rowH: 0.42, objectName: "시드별 표" });
  T(s, [{ text: "공통 체크포인트 ", options: { bold: true } },
        { text: "집기·carry: large carryfix3 model_8800, medium carryfix model_4600, small carryfix model_6500 · 전체 RL 세우기: reorient_v3 model_10600, reorient_medium model_14100, reorient_small model_14500 · 계획기: large v2 + V2_V1FIRST=1, medium·small v2" }],
    { x: 0.6, y: 4.6, w: 12.1, h: 0.75, fontSize: 11, color: MUTED });
  const conf7 = Object.values(ST).filter((x) => x.adopted).map((x) => `${x.gear} ${x.mode === "hybrid" ? "하이브리드" : "전체 RL"} ${f1(x.conf_before)} → ${f1(x.conf_after)} (12/7 기울기 보정)`);
  T(s, "선택은 시드 42/7/123, 확인은 1001/2002. 확인용 시드 평균: large 하이브리드 54.7 → 56.6, medium 하이브리드 54.3 → 57.2, small 하이브리드 29.9 → 29.9, large 전체 RL 43.2 → 51.6 (기울기 보정), medium 전체 RL 36.3 → 42.6 % (기울기 보정)" +
    (conf7.length ? ", " + conf7.join(", ") : "") + ". 12/7 하이브리드 기울기 보정: " + J.map(stageLine).join(", ") + ". 결과 파일: experiments/2026-12-07_final_comparison.md",
    { x: 0.6, y: 5.4, w: 12.1, h: 1.0, fontSize: 11, color: MUTED });
  mark(s, 0.55, 5.37, 12.2, 1.06, "확인용 시드 주석");
  N(s, "질문 대비용으로 시드별 성공률과 체크포인트 경로를 정리했습니다. 체크포인트는 시드 42, 7, 123으로 고르고, 1001과 2002로 확인했습니다. 5시드 평균이 높을 때만 채택했습니다. " +
    "12월 7일에 하이브리드 꽂기에도 기울기 보정을 시험했습니다. " + J.map(stageLine).join(", ") + ". " +
    "참고로, 학습을 이어서 시작한 run의 첫 체크포인트는 시작 모델과 사실상 같아서 후보에서 뺐습니다. 이전에 채택한 체크포인트는 모두 수천 iteration 학습한 것임을 가중치로 확인했습니다.");
}

// A6 all-RL failure stages (12/4 analysis, unchanged)
{
  const s = add("CONTENT", "부록");
  s.addText("부록 A6. 전체 RL 실패 단계 분류", { placeholder: "title" });
  const R = [["large", "45.0", "5.3", "7.3", "0.5", "39.8", "2.0"], ["medium", "37.4", "12.1", "17.4", "0.3", "31.6", "1.2"], ["small", "29.3", "23.0", "7.2", "1.1", "23.9", "15.5"]];
  const rows = [[ch("기어"), ch("성공"), ch("집기 실패"), ch("옮기는 중 낙하"), ch("세우기 실패"), ch("삽입 실패"), ch("시간 초과")]]
    .concat(R.map((r) => r.map((x, i) => c(i === 0 ? x : x + " %", { bold: i === 5 || (r[0] === "medium" && i === 3) }))));
  table(s, rows, { x: 0.6, y: 1.3, w: 9.0, colW: [1.2, 1.2, 1.3, 1.5, 1.3, 1.3, 1.2], rowH: 0.48, objectName: "전체 RL 실패 표" });
  bar(s, ["large", "medium", "small"], [{ name: "집기 실패", values: [5.3, 12.1, 23.0] }, { name: "옮기는 중 낙하", values: [7.3, 17.4, 7.2] }, { name: "삽입 실패", values: [39.8, 31.6, 23.9] }],
    ["B8BEC6", "7D8590", "3A4048"], { x: 0.6, y: 3.45, w: 9.0, h: 3.0, title: "주요 실패 단계 (% 에피소드)", valAxisMaxVal: 45, objectName: "실패 단계 막대" });
  T(s, "12/4 분석, 5시드 × 256 env = 기어당 1,280 에피소드. 기울기 보정 추가 학습 이전 모델 기준 (large 45.0 %, medium 37.4 %). 한 에피소드는 처음 실패한 단계 하나로 분류",
    { x: 9.9, y: 1.3, w: 2.8, h: 2.2, fontSize: 12, color: MUTED });
  N(s, "전체 RL이 어느 단계에서 실패하는지 나눈 표입니다. 세 기어 모두 가장 큰 실패는 삽입 실패입니다. medium은 옮기는 중 낙하가 17.4 %로 다른 기어보다 훨씬 많고, 이것이 하이브리드가 medium에서 크게 이긴 이유입니다. small은 집기 실패가 23 %로 많습니다. 집기는 두 방식이 같은 정책을 쓰므로 하이브리드로도 줄지 않습니다.");
}

// A7 cuRobo plan failures (from the 12-07 table's hybrid rows)
{
  const s = add("CONTENT", "부록");
  s.addText("부록 A7. cuRobo 계획 실패 원인 (채택 하이브리드)", { placeholder: "title" });
  const RS = ["goal collision", "goal floor margin", "path (trajopt)", "IK impossible"];
  const cell = (fn, i) => cv(fn, { fontSize: 12, bold: i === 2 });
  const rows = [[ch("기어"), ch("계획 실패 (계획한 것 중)"), ch("목표 자세 충돌", CU), ch("바닥 여유 부족"), ch("경로 최적화 실패"), ch("IK 없음"), ch("손 안 기울기별 실패율 (%) 0–15 / 15–30 / 30–60 / 60°+")]];
  GEARS.forEach((g) => {
    const r = (F) => FH(F, g);
    rows.push([c(g, { fontSize: 12 }), cell((F) => `${f1(100 * r(F).nfail / r(F).npl)} % (${r(F).nfail} / ${r(F).npl.toLocaleString("en-US")})`, 1)]
      .concat(RS.map((k, j) => cell((F) => `${r(F).reasons[k] || 0} (${Math.round(100 * (r(F).reasons[k] || 0) / r(F).nfail)} %)`, j + 2)))
      .concat([cell((F) => r(F).fail_bins.map(([a, n]) => f1(100 * a / n)).join(" / "), 6)]));
  });
  table(s, rows, { x: 0.6, y: 1.3, w: 12.1, colW: [1.0, 2.1, 1.6, 1.5, 1.6, 1.2, 3.1], rowH: 0.55, objectName: "계획 실패 표" });
  s.addShape(pres.shapes.RECTANGLE, { x: 0.6, y: 4.0, w: 12.1, h: 1.5, fill: { color: TINT }, line: { color: TINT }, objectName: "계획 실패 설명" });
  T(s, [{ text: "목표 자세 충돌", options: { bold: true, color: CU } },
        { text: ": 장면 없이는 IK 해가 있지만, 기어를 세운 목표 자세에서 로봇(주로 손목)이 위 선반 바닥이나 베이스에 닿음. 손 안 기울기가 클수록 손목이 기어 아래로 내려가야 해서 많아짐. " },
        { text: "바닥 여유 부족", options: { bold: true } }, { text: ": 충돌 없는 해는 있지만 바닥에서 20 mm 이상 떨어진 해가 없음." }],
    { x: 0.85, y: 4.1, w: 11.6, h: 1.3, fontSize: 13, valign: "middle" });
  T(s, "출처: experiments/2026-12-07_final_comparison.md 의 채택 하이브리드 (5시드 합계)", { x: 0.6, y: 5.7, w: 12.1, h: 0.3, fontSize: 11, color: MUTED });
  N(s, "cuRobo 계획이 실패한 원인입니다. 세 기어 모두 목표 자세 충돌이 1위로, 실패의 절반 정도입니다. 기어를 세운 최종 자세에서 손목이 위 선반 바닥에 닿는 경우가 대부분입니다. 손 안에서 기어가 많이 기울어 있을수록 손목이 아래로 내려가야 해서 이런 충돌이 많아집니다. " +
    `small은 계획 실패율이 ${f1(100 * FH(D.F, "small").nfail / FH(D.F, "small").npl)} %로 다른 기어보다 높습니다.`);
}

// A8 order-change video
{
  const s = add("CONTENT", "부록");
  s.addText("부록 A8. 3개 연속 데모: 순서 변경 (medium → large → small)", { placeholder: "title" });
  const vw = 6.2, vh = vw * 1190 / 1600;
  s.addImage({ path: path.join(IMG, "three_k2.jpg"), x: 0.6, y: 1.2, w: vw, h: vh, objectName: "순서 변경 대표 프레임" });
  T(s, "seed 42, env 21: 3개 모두 성공 · 영상: final_videos/final_1207/three_gears/order_mlS_s42_env21.mp4", { x: 0.6, y: 1.2 + vh + 0.05, w: vw, h: 0.5, fontSize: 11, color: MUTED });
  const rows = [[ch(""), ch("기존 L → M → S"), ch("변경 M → L → S")],
    [ch("평균 꽂은 개수", INK, { align: "left" }), c("1.09"), c("1.07")],
    [ch("3개 모두", INK, { align: "left" }), c("3.5 %"), c("3.9 %")],
    [ch("기어별 성공 L / M / S", INK, { align: "left" }), c("58.6 / 34.4 / 15.6"), c("39.8 / 48.8 / 18.8")],
    [ch("large 차례에 medium 밂", INK, { align: "left" }), c("99.2 %", { bold: true }), c("15.2 %")],
    [ch("medium 차례에 large 밂", INK, { align: "left" }), c("12.9 %"), c("65.6 %", { bold: true })]];
  table(s, rows, { x: 7.1, y: 1.2, w: 5.6, colW: [2.1, 1.75, 1.75], rowH: 0.45, fontSize: 12, objectName: "순서 비교 표" });
  T(s, "seed 42, 새 집계 기준 (기어별 성공 %). 먼저 집은 기어가 옆 기어를 밀어, 손해 보는 기어만 바뀜", { x: 7.1, y: 4.2, w: 5.6, h: 0.7, fontSize: 12, color: MUTED });
  N(s, "순서를 바꿔 medium부터 옮긴 seed 42의 21번 환경 장면입니다. 평균 꽂은 개수는 1.07로 기존 순서 1.09와 거의 같았습니다. 기존 순서에서는 large를 집을 때 medium을 밀었고, 바꾼 순서에서는 medium을 집을 때 large를 66 % 밀었습니다. 먼저 집는 기어가 옆 기어를 미는 문제라는 근거입니다.");
}

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  // Korean text: theme East Asian font = Malgun Gothic, Hangul charset (pptxgenjs writes the Chinese one)
  const JSZip = require("jszip");
  const z = await JSZip.loadAsync(fs.readFileSync(OUT));
  for (const f of Object.keys(z.files).filter((f) => /^ppt\/(theme|slides|slideLayouts|slideMasters|notesSlides|charts)\/[^/]+\.xml$/.test(f))) {
    let x = await z.file(f).async("string");
    const y = x.replace(/<a:ea typeface=""\/>/g, `<a:ea typeface="${FONT}"/>`).replace(/(typeface="Malgun Gothic"[^>]*?)charset="-122"/g, '$1charset="-127"');
    if (y !== x) z.file(f, y);
  }
  for (const f of Object.keys(z.files)) if (z.files[f].dir) delete z.files[f]; // folder entries only, not their files
  fs.writeFileSync(OUT, await z.generateAsync({ type: "nodebuffer", compression: "DEFLATE" }));
  console.log("wrote", OUT, slideNo, "slides");
})();
