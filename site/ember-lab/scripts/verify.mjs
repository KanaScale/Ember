import { readFileSync, existsSync } from "node:fs";
import { resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { runInNewContext } from "node:vm";

const here = fileURLToPath(new URL(".", import.meta.url));
const root = resolve(here, "../../..");
const dist = resolve(here, "../dist");
for (const asset of ["index.html", "styles.css", "app.js", "data.js"]) {
  if (!existsSync(resolve(dist, asset))) throw new Error(`Missing site asset: ${asset}`);
}
const sandbox = { window: {} };
runInNewContext(readFileSync(resolve(dist, "data.js"), "utf8"), sandbox);
const data = sandbox.window.EMBER_DATA;
if (!/^\d{4}-\d{2}-\d{2}$/.test(data.updated)) throw new Error("Invalid update date");
if (!data.sourceOverrides || typeof data.sourceOverrides !== "object") throw new Error("Missing source overrides");
for (const [source, url] of Object.entries(data.sourceOverrides)) {
  if (!existsSync(resolve(root, source))) throw new Error(`Missing repository source: ${source}`);
  if (url !== `https://github.com/KanaScale/Ember/blob/8ffca48648165430a7cea6e227462f992c00a1a2/${source}`) {
    throw new Error(`Invalid GitHub source URL: ${source}`);
  }
}
const seen = new Set();
let count = 0;
for (const collection of ["experiments", "questions", "mechanisms", "decisions"]) {
  if (!Array.isArray(data[collection]) || data[collection].length === 0) {
    throw new Error(`Empty collection: ${collection}`);
  }
  for (const item of data[collection]) {
    const key = `${collection}/${item.id}`;
    if (seen.has(key)) throw new Error(`Duplicate ID: ${key}`);
    seen.add(key);
    if (!item.title || !item.summary || !item.source) throw new Error(`Incomplete record: ${key}`);
    if (!existsSync(resolve(root, item.source))) throw new Error(`Missing source: ${item.source}`);
    count += 1;
  }
}
console.log(`Verified ${count} records and their repository sources.`);
