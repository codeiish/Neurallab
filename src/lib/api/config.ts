export const CONTRACT_VERSION = "1" as const;

export function getApiBaseUrl(): string | null {
  const raw = import.meta.env["VITE_API_BASE_URL"];
  if (typeof raw !== "string") return null;
  const trimmed = raw.trim().replace(/\/+$/, "");
  return trimmed.length > 0 ? trimmed : null;
}
