/**
 * auth.js - Google OAuth helpers for Marsh Warden
 */

const CLIENT_ID = import.meta.env.VITE_GOOGLE_CLIENT_ID || "";
const REDIRECT_URI = import.meta.env.VITE_REDIRECT_URI || "http://localhost:5173/auth/callback";
const AUTH_SERVER = import.meta.env.VITE_AUTH_SERVER_URL || "";

export const getGoogleAuthUrl = () => {
  const params = new URLSearchParams({
    client_id: CLIENT_ID,
    redirect_uri: REDIRECT_URI,
    response_type: "code",
    scope: [
      "https://www.googleapis.com/auth/userinfo.email",
      "https://www.googleapis.com/auth/userinfo.profile",
    ].join(" "),
    access_type: "offline",
    prompt: "consent",
  });

  return `https://accounts.google.com/o/oauth2/v2/auth?${params.toString()}`;
};

export const exchangeCodeForToken = async (code) => {
  const res = await fetch(`${AUTH_SERVER}/api/auth/exchange-token`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ code }),
  });

  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.error || "Token exchange failed");
  }

  return res.json();
};

export const getUserInfo = async (accessToken) => {
  const res = await fetch(`${AUTH_SERVER}/api/auth/userinfo`, {
    headers: { Authorization: `Bearer ${accessToken}` },
  });

  if (!res.ok) {
    throw new Error("Failed to get user info");
  }

  return res.json();
};

export const createGuestUser = () => ({
  id: `guest-${Date.now()}`,
  name: "Guest",
  email: "",
  picture: "",
  authProvider: "guest",
  isGuest: true,
});

const STORAGE_KEY = "marsh_warden_user";
const SESSION_TTL = 2 * 60 * 60 * 1000;

export const saveUser = (user) =>
  localStorage.setItem(STORAGE_KEY, JSON.stringify({ ...user, loginTime: Date.now() }));

export const loadUser = () => {
  const raw = localStorage.getItem(STORAGE_KEY);
  if (!raw) {
    return null;
  }

  const user = JSON.parse(raw);
  if (Date.now() - user.loginTime > SESSION_TTL) {
    logoutUser();
    return null;
  }

  return user;
};

export const logoutUser = () => localStorage.removeItem(STORAGE_KEY);
