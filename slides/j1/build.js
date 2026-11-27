// Génère slides/j1/point_mi_parcours.pptx. Usage : npm install pptxgenjs && node slides/j1/build.js
const path = require("path");
const pptxgen = require("pptxgenjs");
const pres = new pptxgen();
pres.layout = "LAYOUT_16x9"; // 10 x 5.625
pres.title = "LLM as a judge — point mi-parcours";

const C = { orange: "FF5B3F", slate: "5C6389", navy: "2B3567", teal: "0FD0C4", lav: "C5CBFF", lavLight: "EEF0FF", white: "FFFFFF", grey: "6B6F86" };
const F = "Calibri";
const LOGO = path.join(__dirname, "assets", "logo_sfar.png");
// PNG exporté de Logo_for_whitebackground.svg (inkscape --export-width=1236)
const LOGO_W = path.join(__dirname, "assets", "logo_datathon.png");

function logo(s) { s.addImage({ path: LOGO, x: 9.05, y: 0.25, w: 0.6, h: 0.6 }); }
function circle(s, x, y, d, fill, txt, txtColor) {
  s.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color: fill }, line: { color: fill } });
  s.addText(txt, { x, y, w: d, h: d, align: "center", valign: "middle", fontFace: F, fontSize: d * 26, bold: true, color: txtColor || C.white, margin: 0 });
}

// ---------- Slide 1 : défi et approche ----------
{
  const s = pres.addSlide();
  s.background = { color: C.slate };
  logo(s);
  s.addText("Datathon SFAR · Évaluation de cas cliniques complexes", { x: 0.5, y: 0.35, w: 8, h: 0.35, fontFace: F, fontSize: 13, color: C.lav, margin: 0 });
  s.addText("LLM as a judge — point mi-parcours", { x: 0.5, y: 0.7, w: 8.4, h: 0.7, fontFace: F, fontSize: 34, bold: true, color: C.white, margin: 0 });
  s.addText([
    { text: "Objectif : ", options: { bold: true, color: C.teal } },
    { text: "un juge fiable, reproductible et peu coûteux qui note les réponses ouvertes d'un LLM par rapport aux recommandations SFAR, et justifie sa note.", options: { color: C.white } },
  ], { x: 0.5, y: 1.5, w: 9, h: 0.6, fontFace: F, fontSize: 15, margin: 0, valign: "top" });

  // 3 cas d'usage
  const cases = [
    ["Antibioprophylaxie", "chirurgie et médecine interventionnelle", "RFE SFAR 2023"],
    ["Infections intra-abdominales", "prise en charge de l'adulte", "RFE SFAR 2026"],
    ["Anticoagulants", "procédure invasive programmée", "RFE GIHP-SFAR 2026"],
  ];
  cases.forEach((c, i) => {
    const x = 0.5 + i * 3.05;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 2.3, w: 2.85, h: 1.05, fill: { color: C.navy }, line: { color: C.navy }, rectRadius: 0.12 });
    s.addText([
      { text: c[0], options: { bold: true, fontSize: 15, color: C.white, breakLine: true } },
      { text: c[1], options: { fontSize: 11, color: C.lav, breakLine: true } },
      { text: c[2], options: { fontSize: 11, bold: true, color: C.orange } },
    ], { x: x + 0.15, y: 2.3, w: 2.6, h: 1.05, fontFace: F, valign: "middle", margin: 0 });
  });

  // pipeline
  s.addText("La démarche", { x: 0.5, y: 3.6, w: 4, h: 0.3, fontFace: F, fontSize: 13, bold: true, color: C.teal, margin: 0 });
  const steps = [
    ["Questions + corrigé de référence", C.orange],
    ["Réponses de plusieurs LLM", C.orange],
    ["Juge LLM : note + justification", C.teal],
    ["Comparaison aux notes des médecins", C.teal],
  ];
  steps.forEach((st, i) => {
    const x = 0.5 + i * 2.3;
    circle(s, x, 4.05, 0.55, st[1], String(i + 1), i < 2 ? C.white : C.navy);
    s.addText(st[0], { x: x + 0.65, y: 3.98, w: 1.45, h: 0.7, fontFace: F, fontSize: 12, color: C.white, valign: "middle", margin: 0 });
    if (i < 3) s.addText("›", { x: x + 2.02, y: 4.0, w: 0.25, h: 0.6, fontFace: F, fontSize: 26, color: C.lav, align: "center", valign: "middle", margin: 0 });
  });
  s.addText("Aucune donnée patient · code et consignes du juge publiés en open source", { x: 0.5, y: 5.0, w: 9, h: 0.3, fontFace: F, fontSize: 11, italic: true, color: C.lav, margin: 0 });
}

// ---------- Slide 2 : fait (Jour 1) ----------
{
  const s = pres.addSlide();
  s.background = { color: C.white };
  s.addImage({ path: LOGO_W, x: 7.9, y: 0.3, w: 1.6, h: 1.6 * 179 / 412 });
  s.addText("Jour 1 : où on en est", { x: 0.5, y: 0.35, w: 7, h: 0.6, fontFace: F, fontSize: 32, bold: true, color: C.navy, margin: 0 });

  // Stat + versions (gauche)
  s.addText([
    { text: "✓ ", options: { color: C.teal, bold: true } },
    { text: "Roadmap et tâches définies", options: { color: C.navy, bold: true } },
  ], { x: 0.5, y: 1.05, w: 5, h: 0.3, fontFace: F, fontSize: 14, margin: 0 });
  s.addText([
    { text: "✓ ", options: { color: C.teal, bold: true } },
    { text: "Dataset de questions avec corrigé", options: { color: C.navy, bold: true } },
  ], { x: 0.5, y: 1.4, w: 5, h: 0.3, fontFace: F, fontSize: 14, margin: 0 });

  s.addText("90", { x: 0.5, y: 1.8, w: 1.3, h: 0.85, fontFace: F, fontSize: 60, bold: true, color: C.orange, margin: 0, valign: "middle" });
  s.addText([
    { text: "questions", options: { bold: true, fontSize: 15, color: C.navy, breakLine: true } },
    { text: "3 RFE × 10 questions × 3 formulations. Corrigé identique pour les 3 formulations, avec le n° de recommandation et le GRADE.", options: { fontSize: 11, color: C.grey } },
  ], { x: 1.85, y: 1.8, w: 3.45, h: 0.85, fontFace: F, valign: "middle", margin: 0 });

  const vers = [
    ["v1 formelle", "Question académique, bien posée"],
    ["v2 « entre collègues »", "« J'ai un patient sous warfarine qui vient pour une extraction dentaire simple. Je lui arrête ses anticoagulants ? »"],
    ["v3 acronymes + fautes", "« J'ai un pt sous coumadine pour une extraction dentaire simple. J'arrete ses AVK ? »"],
  ];
  vers.forEach((v, i) => {
    const y = 2.8 + i * 0.78;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.5, y, w: 4.8, h: 0.68, fill: { color: C.lavLight }, line: { color: C.lavLight }, rectRadius: 0.08 });
    s.addText([
      { text: v[0], options: { bold: true, fontSize: 12, color: C.slate, breakLine: true } },
      { text: v[1], options: { fontSize: 10.5, italic: i > 0, color: C.navy } },
    ], { x: 0.65, y, w: 4.55, h: 0.68, fontFace: F, valign: "middle", margin: 0 });
  });
  s.addText("Les 3 formulations testent la robustesse du LLM et du juge au langage réel du bloc.", { x: 0.5, y: 5.12, w: 4.8, h: 0.25, fontFace: F, fontSize: 10, italic: true, color: C.grey, margin: 0 });

  // Juge v1 (droite)
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 5.6, y: 1.05, w: 3.9, h: 4.45, fill: { color: C.navy }, line: { color: C.navy }, rectRadius: 0.12 });
  s.addText([
    { text: "En cours : ", options: { color: C.orange, bold: true } },
    { text: "juge v1", options: { color: C.white, bold: true } },
  ], { x: 5.85, y: 1.2, w: 3.5, h: 0.45, fontFace: F, fontSize: 20, margin: 0 });
  s.addText("Pour chaque réponse, le juge vérifie :", { x: 5.85, y: 1.7, w: 3.5, h: 0.3, fontFace: F, fontSize: 12, color: C.lav, margin: 0 });
  const crit = [
    ["La source est-elle citée, et est-elle juste ?"],
    ["La réponse est-elle couverte par les recommandations ?"],
    ["La réponse est-elle en accord avec la recommandation ?"],
  ];
  crit.forEach((c, i) => {
    const y = 2.15 + i * 0.72;
    circle(s, 5.85, y + 0.05, 0.45, C.teal, String(i + 1), C.navy);
    s.addText(c[0], { x: 6.45, y, w: 2.9, h: 0.6, fontFace: F, fontSize: 13, color: C.white, valign: "middle", margin: 0 });
  });
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 5.85, y: 4.4, w: 3.4, h: 0.85, fill: { color: C.slate }, line: { color: C.slate }, rectRadius: 0.08 });
  s.addText([
    { text: "Sortie : ", options: { bold: true, color: C.teal } },
    { text: "une note + une justification qui cite le passage de la recommandation.", options: { color: C.white } },
  ], { x: 6.0, y: 4.4, w: 3.15, h: 0.85, fontFace: F, fontSize: 12, valign: "middle", margin: 0 });
}

// ---------- Slide 3 : demain ----------
{
  const s = pres.addSlide();
  s.background = { color: C.navy };
  logo(s);
  s.addText("Jour 2 : la suite", { x: 0.5, y: 0.35, w: 8, h: 0.6, fontFace: F, fontSize: 32, bold: true, color: C.white, margin: 0 });

  const steps = [
    ["Interroger les LLM", "Poser les 90 questions à plusieurs LLM : on obtient un dataset de réponses."],
    ["Lancer le juge v1", "Noter chaque réponse avec la note, la justification et le passage cité."],
    ["Noter avec les médecins", "Des médecins notent un échantillon de réponses avec la même grille."],
    ["Évaluer le juge", "Mesurer l'accord entre le juge et les médecins, puis analyser les désaccords."],
  ];
  steps.forEach((st, i) => {
    const x = 0.5 + i * 2.3;
    circle(s, x, 1.25, 0.6, i < 2 ? C.orange : C.teal, String(i + 1), i < 2 ? C.white : C.navy);
    if (i < 3) s.addShape(pres.shapes.LINE, { x: x + 0.7, y: 1.55, w: 1.5, h: 0, line: { color: C.slate, width: 1.5, dashType: "dash" } });
    s.addText(st[0], { x, y: 2.0, w: 2.1, h: 0.4, fontFace: F, fontSize: 15, bold: true, color: C.white, margin: 0 });
    s.addText(st[1], { x, y: 2.4, w: 2.05, h: 0.95, fontFace: F, fontSize: 12, color: C.lav, valign: "top", margin: 0 });
  });

  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.5, y: 3.6, w: 5.4, h: 1.5, fill: { color: C.orange }, line: { color: C.orange }, rectRadius: 0.12 });
  s.addText([
    { text: "Livrable", options: { bold: true, fontSize: 13, color: C.navy, breakLine: true } },
    { text: "Un juge LLM évalué par des médecins", options: { bold: true, fontSize: 20, color: C.white, breakLine: true } },
    { text: "Code et consignes publiés en open source pour la plateforme d'évaluation.", options: { fontSize: 12, color: C.white } },
  ], { x: 0.75, y: 3.6, w: 5.0, h: 1.5, fontFace: F, valign: "middle", margin: 0 });

  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 6.2, y: 3.6, w: 3.3, h: 1.5, fill: { color: C.slate }, line: { color: C.slate }, rectRadius: 0.12 });
  s.addText([
    { text: "Si le temps le permet", options: { bold: true, fontSize: 13, color: C.teal, breakLine: true } },
    { text: "Utiliser les métadonnées des RFE pour citer le bon passage", options: { bullet: { indent: 12 }, fontSize: 12, color: C.white, breakLine: true } },
    { text: "Intégrer des sources externes (articles de recherche)", options: { bullet: { indent: 12 }, fontSize: 12, color: C.white } },
  ], { x: 6.4, y: 3.6, w: 3.0, h: 1.5, fontFace: F, valign: "middle", margin: 0, paraSpaceAfter: 3 });
}

pres.writeFile({ fileName: path.join(__dirname, "point_mi_parcours.pptx") }).then(f => console.log("wrote", f));
