import { QueryClient } from "@tanstack/react-query";
import { createRouter, rootRouteId } from "@tanstack/react-router";
import { describe, expect, it } from "vitest";

import { LEARNING_MODULES } from "@/modules/registry";
import { routeTree } from "@/routeTree.gen";

// Match routes without running loaders or rendering: loaders may need a server or
// network the test run lacks, and jsdom never loads the stylesheets React waits on.
describe("App routing", () => {
  it("matches a page for / instead of falling back to not found", () => {
    const router = createRouter({ routeTree, context: { queryClient: new QueryClient() } });

    const matches = router.matchRoutes("/");

    expect(matches.at(-1)?.routeId).not.toBe(rootRouteId);
  });

  it("matches /labs and /labs/cnn routes", () => {
    const router = createRouter({ routeTree, context: { queryClient: new QueryClient() } });

    expect(router.matchRoutes("/labs").at(-1)?.routeId).toBe("/labs/");
    expect(router.matchRoutes("/labs/cnn").at(-1)?.routeId).toBe("/labs/cnn");
  });

  it("exposes CNN Visualizer as active and 7 future modules as coming soon", () => {
    const active = LEARNING_MODULES.filter((m) => m.status === "available");
    const comingSoon = LEARNING_MODULES.filter((m) => m.status === "coming-soon");

    expect(active.map((m) => m.id)).toEqual(["cnn-visualizer"]);
    expect(comingSoon).toHaveLength(7);
    for (const mod of comingSoon) {
      expect(mod.route).toBeUndefined();
    }
  });
});
