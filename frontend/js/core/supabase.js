/*
 * Accounts and saved measurements, via Supabase.
 * The SDK is loaded only when accounts are configured, so a missing or
 * blocked CDN never stops the rest of the site from working.
 */
import { CONFIG, accountsConfigured } from "./config.js";

const SDK_URL = "https://cdn.jsdelivr.net/npm/@supabase/supabase-js@2/+esm";
let clientPromise = null;

function getClient() {
  if (!accountsConfigured()) return Promise.resolve(null);
  clientPromise ??= import(SDK_URL)
    .then(({ createClient }) =>
      createClient(CONFIG.supabaseUrl, CONFIG.supabaseAnonKey, {
        auth: { persistSession: true, autoRefreshToken: true },
      })
    )
    .catch(() => null);
  return clientPromise;
}

async function requireClient() {
  const client = await getClient();
  if (!client) throw new Error("Accounts are not set up yet. Demo data is shown instead.");
  return client;
}

// Calls back with the signed-in user, or null, now and after every change
export async function onAuthChange(callback) {
  const client = await getClient();
  if (!client) {
    callback(null);
    return;
  }
  const { data } = await client.auth.getSession();
  callback(data.session?.user ?? null);
  client.auth.onAuthStateChange((_event, session) => callback(session?.user ?? null));
}

export async function signIn(email, password) {
  const client = await requireClient();
  const { error } = await client.auth.signInWithPassword({ email, password });
  if (error) throw new Error(friendlyError(error));
}

// Resolves to true when the account is signed in straight away, false when email confirmation is needed
export async function signUp(email, password) {
  const client = await requireClient();
  const { data, error } = await client.auth.signUp({ email, password });
  if (error) throw new Error(friendlyError(error));
  return data.session !== null;
}

export async function signOut() {
  const client = await getClient();
  await client?.auth.signOut();
}

export async function fetchRecords(limit = 50) {
  const client = await requireClient();
  const { data, error } = await client
    .from(CONFIG.recordsTable)
    .select("id, created_at, mode, accepted, bpm, quality_label, result")
    .order("created_at", { ascending: false })
    .limit(limit);
  if (error) throw databaseError("Loading your history", error);
  return data;
}

export async function insertRecord({ mode, result }) {
  const client = await requireClient();
  const { data } = await client.auth.getSession();
  const user = data.session?.user;
  if (!user) throw new Error("Log in to save this measurement.");

  const { error } = await client.from(CONFIG.recordsTable).insert({
    user_id: user.id,
    mode,
    accepted: Boolean(result.accepted),
    bpm: result.accepted && Number.isFinite(result.bpm) ? Math.round(result.bpm) : null,
    quality_label: result.quality_label ?? "poor",
    result,
  });
  if (error) throw databaseError("Saving this measurement", error);
}

export async function deleteAllRecords() {
  const client = await requireClient();
  const { data } = await client.auth.getSession();
  const user = data.session?.user;
  if (!user) return;

  const { error } = await client.from(CONFIG.recordsTable).delete().eq("user_id", user.id);
  if (error) throw databaseError("Clearing your history", error);
}

// Database errors come back with a code. Turn the common ones into a fix the team can act on.
const DB_HINTS = {
  "42501": "The database blocked this request. Run the permission fix in supabase/schema.sql.",
  "42P01": "The table scan_records does not exist in this project. Run supabase/schema.sql.",
  "PGRST205": "The table is not visible to the API yet. Run supabase/schema.sql, then wait a minute and try again.",
  "23514": "The table rejected a value. Check the allowed modes in supabase/schema.sql.",
};

function databaseError(action, error) {
  console.error(`PulseGuard: ${action} failed`, error);
  const code = error?.code ?? "unknown";
  const hint = DB_HINTS[code] ?? "Open the browser console (F12) for the full error.";
  const failure = new Error(`${action} failed (code ${code}). ${hint}`);
  failure.code = code;
  return failure;
}

// Turn Supabase error messages into plain words for the user
function friendlyError(error) {
  const message = (error?.message ?? "").toLowerCase();
  if (message.includes("invalid login")) return "Email or password is not correct.";
  if (message.includes("already registered") || message.includes("already been registered")) {
    return "An account with this email already exists. Log in instead.";
  }
  if (message.includes("password")) return "Use a password of at least 6 characters.";
  if (message.includes("email")) return "Please enter a valid email address.";
  return "Something went wrong. Please try again.";
}
