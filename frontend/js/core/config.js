/*
 * Account and contact settings. Fill these in before you deploy.
 *
 *  - supabaseUrl and supabaseAnonKey: Supabase dashboard > Project Settings > API.
 *    The anon (public) key is safe in the browser, because row-level security
 *    limits every user to their own records. Never put the service_role key here.
 *  - recordsTable: the table created by supabase/schema.sql.
 *  - contactEmail: the address shown on the Contact section.
 */
export const CONFIG = {
  supabaseUrl: "https://qcuioxphvgeayvkklvwy.supabase.co",
  supabaseAnonKey: "sb_publishable_dlfOO_rG_06FHCvKz1G0ow_RA1oK0Bl",
  recordsTable: "scan_records",
  contactEmail: "pulseguard.project@gmail.com",
};

// Accounts only work once the placeholders above have been replaced
export function accountsConfigured() {
  return !CONFIG.supabaseUrl.includes("YOUR_PROJECT") && !CONFIG.supabaseAnonKey.startsWith("YOUR_");
}
