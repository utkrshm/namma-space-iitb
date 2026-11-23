// Prints the value exports of viewer_kit/navkit.js and the methods of its NavKit class (and
// the same for navkit-three.js when it exists), for the .d.ts sync test.
import fs from "node:fs";

const names = {};
for (const file of ["navkit", "navkit-three"]) {
  const path = new URL(`../viewer_kit/${file}.js`, import.meta.url);
  if (!fs.existsSync(path)) continue;
  const module = await import(path);
  names[file] = {exports: Object.keys(module).sort(), classes: {}};
  for (const [key, value] of Object.entries(module)) {
    if (typeof value === "function" && /^class /.test(Function.prototype.toString.call(value)))
      names[file].classes[key] = Object.getOwnPropertyNames(value.prototype).filter((n) => n !== "constructor").sort();
  }
}
console.log(JSON.stringify(names));
