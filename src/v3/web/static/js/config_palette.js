/* Shared palette, UI config loader, and Italian natural-language formatters (synced with config/v3_web.yaml). */

export const DEFAULT_PALETTE = {
  red: "#C8102E",
  blue: "#2E66B2",
  black: "#333333",
  gtGhost: "#C8C8C8",
  explore: "#3b82f6",
  nav: "#0f766e",
  gold: "#f59e0b",
  nodeFill: ["#f3f4f6", "#dbeafe", "#fce7f3", "#dcfce7", "#fef3c7"],
  nodeVivid: ["#64748b", "#3b76c4", "#c44578", "#2d9a6a", "#c98a1c"],
  nodeDark: ["#334155", "#1e3a8a", "#9d174d", "#065f46", "#92400e"],
};

export const DEFAULT_EMPTY_COLOR = {
  soft: [226, 232, 240],
  vivid: [172, 186, 204],
  dark: "#475569",
};

export const DEFAULT_STATE_PALETTE = [
  { soft: [165, 203, 240], vivid: [74, 134, 212],  dark: "#26599c" },
  { soft: [242, 185, 160], vivid: [217, 118, 82],  dark: "#9c4728" },
  { soft: [152, 219, 185], vivid: [58, 168, 120],  dark: "#1e6e4b" },
  { soft: [204, 184, 232], vivid: [134, 98, 196],  dark: "#5b3a96" },
  { soft: [242, 218, 138], vivid: [204, 158, 42],  dark: "#8c6914" },
  { soft: [148, 214, 218], vivid: [46, 152, 164],  dark: "#19636c" },
  { soft: [238, 174, 196], vivid: [198, 88, 128],  dark: "#8c2f54" },
  { soft: [196, 219, 148], vivid: [122, 162, 62],  dark: "#4d6b20" },
  { soft: [176, 188, 235], vivid: [92, 110, 198],  dark: "#3b4c9e" },
  { soft: [226, 196, 168], vivid: [176, 126, 86],  dark: "#7a4f2c" },
];

export async function loadUiConfig() {
  try {
    const r = await fetch("/api/ui_config");
    if (!r.ok) return null;
    return await r.json();
  } catch (_err) {
    return null;
  }
}

export function applyPaletteConfig(paletteObj, cfgPalette) {
  if (!cfgPalette || typeof cfgPalette !== "object") return;
  if (cfgPalette.red) paletteObj.red = cfgPalette.red;
  if (cfgPalette.blue) paletteObj.blue = cfgPalette.blue;
  if (cfgPalette.black) paletteObj.black = cfgPalette.black;
  if (cfgPalette.gt_ghost) paletteObj.gtGhost = cfgPalette.gt_ghost;
  if (cfgPalette.explore) paletteObj.explore = cfgPalette.explore;
  if (cfgPalette.nav) paletteObj.nav = cfgPalette.nav;
  if (cfgPalette.gold) paletteObj.gold = cfgPalette.gold;
  if (Array.isArray(cfgPalette.node_fill)) paletteObj.nodeFill = cfgPalette.node_fill;
  if (Array.isArray(cfgPalette.node_vivid)) paletteObj.nodeVivid = cfgPalette.node_vivid;
  if (Array.isArray(cfgPalette.node_dark)) paletteObj.nodeDark = cfgPalette.node_dark;
}
