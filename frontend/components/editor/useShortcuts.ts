"use client";

import { useEffect } from "react";
import { useEditor } from "@/lib/store";

/** Editor keyboard shortcuts (ignored while typing in a field). */
export function useShortcuts(frameCount: number, onRender?: () => void) {
  useEffect(() => {
    const typing = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement | null;
      return !!t && (t.tagName === "INPUT" || t.tagName === "TEXTAREA" || t.tagName === "SELECT" || t.isContentEditable);
    };
    const down = (e: KeyboardEvent) => {
      if (typing(e)) return;
      const s = useEditor.getState();
      const mod = e.metaKey || e.ctrlKey;
      if (mod && e.key.toLowerCase() === "z") { e.preventDefault(); if (e.shiftKey) s.redo(); else s.undo(); return; }
      if (mod) return;
      if (e.key === " ") { e.preventDefault(); s.setPlaying(!s.playing); return; }
      if (s.playing && (e.key === "ArrowLeft" || e.key === "ArrowRight")) s.setPlaying(false);
      switch (e.key) {
        case "v": case "V": s.setTool("view"); break;
        case "b": case "B": s.setTool("brush"); break;
        case "c": case "C": s.setView("compare"); break;
        case "s": case "S": s.setView("side"); break;
        case "1": s.setView("before"); break;
        case "2": s.setView("after"); break;
        case "g": case "G": s.setView(s.view === "mesh" ? "compare" : "mesh"); break;
        case "m": case "M": s.setView(s.view === "masks" ? "compare" : "masks"); break;
        case "k": case "K": s.toggleOverlay("marks"); break;
        case "f": case "F": s.toggleOverlay("faces"); break;
        case "r": case "R": onRender?.(); break;
        case "e": case "E": s.setTool("brush"); s.setBrush({ effect: s.brush.effect === "erase" ? "smooth" : "erase" }); break;
        case "[": s.setBrush({ size: Math.max(0.02, +(s.brush.size - 0.01).toFixed(2)) }); break;
        case "]": s.setBrush({ size: Math.min(0.4, +(s.brush.size + 0.01).toFixed(2)) }); break;
        case "\\": s.setPeek(true); break;
        case "ArrowLeft": e.preventDefault(); s.setFrame(Math.max(0, s.frame - (e.shiftKey ? 10 : 1))); break;
        case "ArrowRight": e.preventDefault(); s.setFrame(Math.min(frameCount - 1, s.frame + (e.shiftKey ? 10 : 1))); break;
        case "Home": s.setFrame(0); break;
        case "End": s.setFrame(frameCount - 1); break;
      }
    };
    const up = (e: KeyboardEvent) => { if (e.key === "\\") useEditor.getState().setPeek(false); };
    window.addEventListener("keydown", down);
    window.addEventListener("keyup", up);
    return () => { window.removeEventListener("keydown", down); window.removeEventListener("keyup", up); };
  }, [frameCount, onRender]);
}
