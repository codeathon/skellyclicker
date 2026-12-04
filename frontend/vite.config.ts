import { execSync } from "node:child_process";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { defineConfig, type Plugin } from "vite";
import react from "@vitejs/plugin-react";

// Same string the server reports (`git describe --tags --always`), so the page
// can tell when it and the server came from different builds.
function appVersion(): string {
  try {
    return execSync("git describe --tags --always", {
      cwd: fileURLToPath(new URL("..", import.meta.url)),
      stdio: ["ignore", "pipe", "ignore"],
    })
      .toString()
      .trim();
  } catch {
    const pkg = JSON.parse(readFileSync(new URL("./package.json", import.meta.url), "utf8"));
    return `v${pkg.version}`;
  }
}

const APP_VERSION = appVersion();

// dist/version.json lets the server check which build it is serving.
function versionStamp(): Plugin {
  return {
    name: "skellyclicker-version-stamp",
    apply: "build",
    generateBundle() {
      this.emitFile({
        type: "asset",
        fileName: "version.json",
        source: JSON.stringify({ version: APP_VERSION }) + "\n",
      });
    },
  };
}

export default defineConfig({
  plugins: [react(), versionStamp()],
  define: {
    __APP_VERSION__: JSON.stringify(APP_VERSION),
  },
  server: {
    port: 5173,
    proxy: {
      "/api": "http://127.0.0.1:8765",
      "/ws": { target: "ws://127.0.0.1:8765", ws: true },
    },
  },
  build: {
    outDir: "dist",
  },
});
