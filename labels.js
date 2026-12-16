// The model's classes, in output order (0 is background), with the colours used on the map and in the downloads.
// Descriptions follow xBD's Joint Damage Scale (Gupta et al. 2019, Fig. 4).
window.DS_CLASSES = [
  { n: "Background", col: null },
  { n: "No damage", col: "#22c55e", help: "undisturbed: no sign of water, structural or shingle damage, or burn marks" },
  { n: "Minor damage", col: "#facc15", help: "partly burnt, water around it, volcanic flow nearby, roof elements missing, or visible cracks (the least reliable level)" },
  { n: "Major damage", col: "#f97316", help: "partial wall or roof collapse, encroaching volcanic flow, or surrounded by water or mud" },
  { n: "Destroyed", col: "#ef4444", help: "scorched, completely collapsed, partly or fully covered with water or mud, or no longer there" },
];
window.DS_MODEL = {
  url: "https://huggingface.co/Ghongha007/damage-spotter-siamunet/resolve/main/damage_int8.onnx",
  bytes: 25729548, revision: "v1",
  // Official xBD test split, xView2 formula (0.3 x building F1 + 0.7 x harmonic mean of the four damage F1s).
  test: { pairs: 933, score: 0.754, loc_f1: 0.865, per_class: [0.889, 0.512, 0.726, 0.823] },
  // The 8-bit model used here, against the full model, on the same 150 test pairs.
  int8: { pairs: 150, score: 0.738, full_score: 0.743, same_pixels_pct: 99.8 },
  // a disaster it never saw: the Eaton fire, Los Angeles, January 2025, scored against CAL FIRE's damage inspections
  // (real-world/eaton.py; real-world/eaton_result.json)
  eaton: { structures: 3633, found_accuracy_pct: 97, false_destroyed: 15, undamaged: 1729, missed_destroyed_pct: 25, missed_undamaged_pct: 20 },
};
// Example pairs from xBD's test split, with the dataset's own building labels for comparison.
window.DS_EXAMPLES = [
  { id: "palu-tsunami_00000181", title: "Palu, Indonesia: 2018 tsunami", truth: [198, 0, 35, 357] },
  { id: "santa-rosa-wildfire_00000089", title: "Santa Rosa, California: 2017 wildfire", truth: [24, 0, 1, 170] },
  { id: "hurricane-matthew_00000345", title: "Hurricane Matthew, 2016 (mostly minor damage: the hardest case)", truth: [1, 519, 10, 14] },
];
