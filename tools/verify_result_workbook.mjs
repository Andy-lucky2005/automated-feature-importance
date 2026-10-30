import fs from "node:fs/promises";
import { FileBlob, SpreadsheetFile } from "@oai/artifact-tool";

const input = process.argv[2];
const outputDir = process.argv[3];
await fs.mkdir(outputDir, { recursive: true });
const workbook = await SpreadsheetFile.importXlsx(await FileBlob.load(input));
const sheets = await workbook.inspect({ kind: "sheet", include: "id,name", maxChars: 4000 });
process.stdout.write(`${sheets.ndjson}\n`);
const errors = await workbook.inspect({
  kind: "match",
  searchTerm: "#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A",
  options: { useRegex: true, maxResults: 100 },
  summary: "formula error scan",
});
process.stdout.write(`${errors.ndjson}\n`);
const names = ["Overview", "Models", "GA Ranks", "Importance", "Ascending Rankings", "GA Method Order", "Method Clusters", "Bootstrap"];
for (const name of names) {
  const preview = await workbook.render({ sheetName: name, autoCrop: "all", scale: 0.7, format: "png" });
  await fs.writeFile(`${outputDir}/${name.replaceAll(" ", "_")}.png`, new Uint8Array(await preview.arrayBuffer()));
}
