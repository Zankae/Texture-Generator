export type TextureTabId = 'grass' | 'dirt';

export interface TextureTabDef {
  id: TextureTabId;
  label: string;
  shortLabel: string;
  assetPrefix: string;
  /** Default complementary material id when opening 2-Material Blend from this tab */
  defaultBlendPartner: TextureTabId;
  /** Subtle badge tint used in multi-material selectors & Blend HUD */
  accentHex: string;
}

export const TEXTURE_TABS: TextureTabDef[] = [
  {
    id: 'grass',
    label: 'Grass',
    shortLabel: 'Grass',
    assetPrefix: 'grass',
    defaultBlendPartner: 'dirt',
    accentHex: '#82d474',
  },
  {
    id: 'dirt',
    label: 'Dirt',
    shortLabel: 'Dirt',
    assetPrefix: 'dirt',
    defaultBlendPartner: 'grass',
    accentHex: '#d9a166',
  },
];

export const TEXTURE_TAB_BY_ID: Record<TextureTabId, TextureTabDef> = {
  grass: TEXTURE_TABS[0],
  dirt: TEXTURE_TABS[1],
};

export function getDefaultBlendPartner(id: TextureTabId): TextureTabId {
  return TEXTURE_TAB_BY_ID[id]?.defaultBlendPartner ?? (id === 'grass' ? 'dirt' : 'grass');
}
