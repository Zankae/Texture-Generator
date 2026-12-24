export type TextureTabId = 'grass';

export interface TextureTabDef {
  id: TextureTabId;
  label: string;
}

export const TEXTURE_TABS: TextureTabDef[] = [
  { id: 'grass', label: 'Grass' },
];
