/**
 * Exact v3/IDRA tonal palette (soft/vivid/dark) for Tabs 1-2 & StateGraph,
 * plus 5-class QSR palette for Tabs 4-6.
 */
export const DEFAULT_PALETTE = {
  red: "#C8102E",
  blue: "#2E66B2",
  black: "#333333",
  gtGhost: "#C8C8C8",
  explore: "#3b82f6",
  nav: "#0f766e",
  gold: "#f59e0b",
  navy: "#1B365D",
  teal: "#007A87",
  crimson: "#C8102E",
  emerald: "#16803C",
  amber: "#D97706",
  slate: "#475569",
  nodeFill: ["#f3f4f6", "#dbeafe", "#fce7f3", "#dcfce7", "#fef3c7"],
  nodeVivid: ["#64748b", "#3b76c4", "#c44578", "#2d9a6a", "#c98a1c"],
  nodeDark: ["#334155", "#1e3a8a", "#9d174d", "#065f46", "#92400e"],
  landmarks: [
    "#C8102E",
    "#1B365D",
    "#007A87",
    "#D97706",
    "#16803C",
    "#6D28D9",
    "#BE185D",
    "#0F766E",
  ],
};

export const PALETTE = DEFAULT_PALETTE;

export const QSR_CLASS_COLORS = {
  CONF: "#16803C",
  CERT: "#007A87",
  HYP: "#D97706",
  IMP: "#94A3B8",
  BLK: "#C8102E",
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

export function stateColor(nid, level = 1) {
  if (level === 0 || nid === null || nid === undefined || nid < 0) {
    return DEFAULT_EMPTY_COLOR;
  }
  const idx = ((Math.abs(Math.floor(nid)) % DEFAULT_STATE_PALETTE.length) + DEFAULT_STATE_PALETTE.length) % DEFAULT_STATE_PALETTE.length;
  return DEFAULT_STATE_PALETTE[idx];
}

export function stateRgb(nid, level = 1) {
  return stateColor(nid, level).vivid;
}

export function rgbCss(rgb, a = 1) {
  return a >= 1 ? `rgb(${rgb[0]},${rgb[1]},${rgb[2]})` : `rgba(${rgb[0]},${rgb[1]},${rgb[2]},${a})`;
}

export function applyPaletteConfig(cfgPalette) {
  if (!cfgPalette || typeof cfgPalette !== "object") return;
  if (cfgPalette.red) DEFAULT_PALETTE.red = cfgPalette.red;
  if (cfgPalette.blue) DEFAULT_PALETTE.blue = cfgPalette.blue;
  if (cfgPalette.black) DEFAULT_PALETTE.black = cfgPalette.black;
  if (cfgPalette.gt_ghost) DEFAULT_PALETTE.gtGhost = cfgPalette.gt_ghost;
  if (cfgPalette.explore) DEFAULT_PALETTE.explore = cfgPalette.explore;
  if (cfgPalette.nav) DEFAULT_PALETTE.nav = cfgPalette.nav;
  if (cfgPalette.gold) DEFAULT_PALETTE.gold = cfgPalette.gold;
  if (Array.isArray(cfgPalette.node_fill)) DEFAULT_PALETTE.nodeFill = cfgPalette.node_fill;
  if (Array.isArray(cfgPalette.node_vivid)) DEFAULT_PALETTE.nodeVivid = cfgPalette.node_vivid;
  if (Array.isArray(cfgPalette.node_dark)) DEFAULT_PALETTE.nodeDark = cfgPalette.node_dark;
}
