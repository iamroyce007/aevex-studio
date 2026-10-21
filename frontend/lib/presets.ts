import type { ParamValue } from "./api";

type Preset = { id: string; label: string; modules: Record<string, Record<string, ParamValue>> | null };

export const PRESETS: Preset[] = [
  { id: "clear", label: "Original", modules: null },
  {
    id: "subtle", label: "Subtle refresh",
    modules: {
      age: { forehead: 50, crows_feet: 55, under_eye: 50, smile_lines: 40, cheek_texture: 35 },
      under_eye: { puffiness: 40, dark_circles: 40 },
      skin: { smoothing: 25, blemish_reduction: 40, pigmentation: 30 },
    },
  },
  {
    id: "strong", label: "Strong de-age",
    modules: {
      age: { forehead: 100, crows_feet: 100, under_eye: 100, smile_lines: 100, nasolabial: 100, cheek_texture: 90 },
      under_eye: { puffiness: 90, dark_circles: 80, hollows: 70, tightening: 80 },
      skin: { smoothing: 55, blemish_reduction: 80, pigmentation: 70, pore_preservation: 60 },
      firmness: { nasolabial_folds: 90, marionette_lines: 90, jowl_shadows: 90, volume: 70, loose_skin: 80, cheek_lift: 90,
                  jowls: 100, jawline: 90, lower_face: 80, double_chin: 80, neck_tightening: 70 },
      neck: { wrinkle_reduction: 90, smoothing: 60 },
    },
  },
  {
    id: "tighten", label: "Tighten & lift",
    modules: {
      firmness: { cheek_lift: 80, jowls: 90, jawline: 80, lower_face: 70, double_chin: 70, neck_tightening: 60, loose_skin: 60 },
      under_eye: { tightening: 70 },
    },
  },
  {
    id: "younger_lower_face", label: "Younger lower face",
    modules: {
      face_geometry: { mode: "hybrid", sagging_reduction: 70, volume_restoration: 60, midface_volume: 40, hollow_cheeks: -50,
                       chin_jaw_transition: 50, cheekbone_prominence: 30 },
    },
  },
  {
    id: "defined_jaw", label: "Defined jaw (V)",
    modules: { face_geometry: { mode: "hybrid", v_square: -60, chin_taper: 40, chin_jaw_transition: 60, cheek_contour: 40 } },
  },
];
