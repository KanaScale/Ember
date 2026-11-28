import { cpSync, existsSync } from "node:fs";
import { resolve } from "node:path";
import { fileURLToPath } from "node:url";

const source = resolve(fileURLToPath(new URL(".", import.meta.url)), "..");
const root = resolve(source, "../..");
const target = resolve(root, "sites/ember-lab");
if (!existsSync(resolve(target, ".git"))) {
  throw new Error("Sites deployment checkout is missing: sites/ember-lab");
}
for (const name of [".openai", "dist", "scripts", "README.md"]) {
  cpSync(resolve(source, name), resolve(target, name), { recursive: true, force: true });
}
console.log(`Synced Site source to ${target}`);
