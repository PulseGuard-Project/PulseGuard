/*
 * Login, sign-out and the account menu. Signed-in users see their own history.
 * Everyone else sees demo data. Other modules react to the "pg:auth" event.
 */
import { accountsConfigured } from "../core/config.js";
import { getState, setState } from "../core/store.js";
import { $, toast } from "../core/utils.js";
import { onAuthChange, signIn, signOut, signUp } from "../core/supabase.js";

let mode = "login";

export function initAuth() {
  $("#authBtn").addEventListener("click", () => openAuthDialog("login"));
  $("#authClose").addEventListener("click", () => $("#authDialog").close());
  $("#tabLogin").addEventListener("click", () => setMode("login"));
  $("#tabSignup").addEventListener("click", () => setMode("signup"));
  $("#authForm").addEventListener("submit", handleSubmit);

  // Account menu: avatar opens a small menu with the email, history and sign-out
  $("#accountBtn").addEventListener("click", (event) => {
    event.stopPropagation();
    setAccountMenu($("#accountMenu").hidden);
  });
  $("#accountHistory").addEventListener("click", () => setAccountMenu(false));
  $("#signOutBtn").addEventListener("click", () => {
    setAccountMenu(false);
    handleSignOut();
  });
  document.addEventListener("click", (event) => {
    if (!$("#accountWrap").contains(event.target)) setAccountMenu(false);
  });
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape") setAccountMenu(false);
  });

  onAuthChange(applyUser);
}

export function openAuthDialog(initialMode = "login", reason = "Log in to see your own measurements, saved to your account.") {
  setMode(initialMode);
  $("#authReason").textContent = reason;
  $("#authError").hidden = true;
  $("#authNote").hidden = true;
  const dialog = $("#authDialog");
  if (!dialog.open) dialog.showModal();
  $("#authEmail").focus();
}

function setAccountMenu(open) {
  $("#accountMenu").hidden = !open;
  $("#accountBtn").setAttribute("aria-expanded", String(open));
}

function setMode(next) {
  mode = next;
  const isLogin = next === "login";
  $("#tabLogin").setAttribute("aria-selected", String(isLogin));
  $("#tabSignup").setAttribute("aria-selected", String(!isLogin));
  $("#authTitle").textContent = isLogin ? "Log in" : "Create your account";
  $("#authSubmit").textContent = isLogin ? "Log in" : "Create account";
  $("#authPassword").setAttribute("autocomplete", isLogin ? "current-password" : "new-password");
}

async function handleSubmit(event) {
  event.preventDefault();
  const email = $("#authEmail").value.trim();
  const password = $("#authPassword").value;

  if (!email || !password) {
    showError("Enter your email and password.");
    return;
  }
  if (!accountsConfigured()) {
    showError("Log in is not available right now. You can still explore the demo.");
    return;
  }

  setBusy(true);
  $("#authError").hidden = true;
  try {
    if (mode === "signup") {
      const signedIn = await signUp(email, password);
      if (signedIn) {
        $("#authDialog").close();
        toast("Account created. Your measurements will now be saved.");
      } else {
        showNote("Account created. Check your email to confirm it, then log in.");
      }
    } else {
      await signIn(email, password);
      $("#authDialog").close();
      toast("Logged in. Your own history is now shown.");
    }
    $("#authPassword").value = "";
  } catch (error) {
    showError(error.message);
  } finally {
    setBusy(false);
  }
}

async function handleSignOut() {
  try {
    await signOut();
    toast("Signed out. Demo data is shown.");
  } catch {
    toast("Could not sign out. Please try again.", 6000);
  }
}

function applyUser(user) {
  const signedInUser = user ?? null;
  setState({ user: signedInUser });

  // Signed out: a Log in button. Signed in: an avatar with the account menu.
  $("#authBtn").hidden = Boolean(signedInUser);
  $("#accountWrap").hidden = !signedInUser;
  if (signedInUser) {
    const email = signedInUser.email ?? "";
    $("#accountInitial").textContent = (email[0] ?? "P").toUpperCase();
    $("#accountEmail").textContent = email;
  }
  setAccountMenu(false);

  window.dispatchEvent(new CustomEvent("pg:auth", { detail: { user: signedInUser } }));
}

function setBusy(busy) {
  const submit = $("#authSubmit");
  submit.disabled = busy;
  submit.textContent = busy ? "Please wait…" : mode === "login" ? "Log in" : "Create account";
}

function showError(message) {
  const node = $("#authError");
  node.textContent = message;
  node.hidden = false;
  $("#authNote").hidden = true;
}

function showNote(message) {
  const node = $("#authNote");
  node.textContent = message;
  node.hidden = false;
  $("#authError").hidden = true;
}
