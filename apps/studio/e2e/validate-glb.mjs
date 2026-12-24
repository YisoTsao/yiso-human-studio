// Khronos 官方驗證器：bun e2e/validate-glb.mjs a.glb b.glb
import { readFileSync } from "node:fs";
import validator from "gltf-validator";

let bad = 0;
for (const f of process.argv.slice(2)) {
  const { issues } = await validator.validateBytes(new Uint8Array(readFileSync(f)));
  console.log(f.split("/").slice(-2).join("/"), `errors=${issues.numErrors} warnings=${issues.numWarnings} infos=${issues.numInfos}`);
  for (const m of issues.messages.slice(0, 5)) console.log("  ", m.code, m.pointer, m.message);
  bad += issues.numErrors + issues.numWarnings;
}
process.exit(bad ? 1 : 0);
