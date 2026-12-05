import { useQuery } from "@tanstack/react-query";

import { getHealth } from "@/lib/api/cnn";
import { ApiError } from "@/lib/api/client";
import { getApiBaseUrl } from "@/lib/api/config";

export type BackendStatus =
  "unconfigured" | "checking" | "live" | "degraded" | "offline" | "invalid";

export function useBackendStatus() {
  const baseUrl = getApiBaseUrl();
  const query = useQuery({
    queryKey: ["backend-health", baseUrl],
    queryFn: ({ signal }) => getHealth(baseUrl ?? undefined, signal),
    enabled: baseUrl !== null,
    retry: false,
    staleTime: 30_000,
    refetchInterval: 60_000,
    refetchOnWindowFocus: true,
  });

  let status: BackendStatus = "checking";
  if (!baseUrl) status = "unconfigured";
  else if (query.isPending) status = "checking";
  else if (query.isError) {
    status =
      query.error instanceof ApiError && query.error.kind === "invalid-response"
        ? "invalid"
        : "offline";
  } else if (query.data.model_loaded && query.data.status === "ok") status = "live";
  else status = "degraded";

  return {
    status,
    health: query.data ?? null,
    isChecking: query.isFetching,
    retry: () => void query.refetch(),
  };
}
