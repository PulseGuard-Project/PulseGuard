/*
 * Shared state for the whole page. Modules read and write here
 * instead of passing values to each other directly.
 */

const state = {
  method: "face",       // "face" | "finger" | "upload"
  status: "idle",       // "idle" | "ready" | "recording" | "analysing"
  bpm: 72,              // beat rate used by the hero animations
  user: null,           // the signed-in Supabase user, or null for demo mode
};

export const getState = () => state;

export function setState(patch) {
  Object.assign(state, patch);
}
